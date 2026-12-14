"""Configurable TTT attention used by ET5 for classification.

`ArchTTT` inherits the qkv / proj projections of a softmax teacher. Per head (head dim d, N tokens,
scale d^-1/2) the inner model takes one gradient step on the T5 inner loss L = sum_i f(k_i) . e_i with
e = -v / N * scale, W' = W - dL/dW, and is then read out at the queries, f_{W'}(q).

Architecture string: '<inner>-<knorm>-<loc>[-nat<k>][+flag...]'.
  inner  swiglu  f(x) = (silu(x W1) * (x W2)) W3   (T5)
         2layer  f(x) = silu(x W1) W2
         3layer  f(x) = silu(silu(x W1) W2) W3
         1gate   f(x) = silu(x W1) * (x W2)
         lin     f(x) = x W1                        (TTT-Linear)
         linear, linear_projqk   kernel linear attention with phi = elu + 1 (no inner update)
  knorm  in (instance norm over tokens, eps 1.0, as in T5) | none | rms | ln | in_nostd | in_nomean
  loc    none | dwcqk (depth-wise conv on q and k, as in T5) | dwcqk5 | dwcqkv | dwcv | cpe
  nat    0 | 3 | 5 | 7: output = 1/2 TTT + 1/2 neighborhood attention on the shared q, k, v (T5+)
  flags  e2 / eh   inner hidden width 2d / d/2
         2s        two inner steps
         mse       reconstruction inner loss 1/2 |f(k) - v|^2
         eta       learnable per-head inner step size
         qin       key normalization also applied to q
         og        zero-initialized output gate
         mix, mixc, mixt, mixtc   learnable TTT / NAT mixing (zero-initialized, equal to 1/2 at init)
         lepe3 / lepe7            locally enhanced positional encoding DWC_k(v), zero-initialized
         rpb       relative position bias on the NAT window, zero-initialized
         ew, ewt, rg, rgt, wt, qaw   write / erase gates, read-out gains and per-token write weights,
                                     all initialized so that the function is unchanged
         flin      first-order Taylor read-out f_W0(q) + J_W0(q)(W' - W0)
         w3z       W3 fixed to zero (linear attention with feature map silu(x W1) * (x W2))
  A flag may be restricted to blocks a..b with 'flag@a-b'.

Fit-time switches (forward values unchanged): `first_order` detaches the inner gradients;
`grad_path` = 'hess' keeps only the dependence of the inner gradient on W, 'mixed' only on (k, v).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nat import dense_qk, dense_av

INNERS = ('swiglu', '2layer', '3layer', '1gate', 'linear', 'linear_projqk', 'lin')
KNORMS = ('in', 'none', 'rms', 'ln', 'in_nostd', 'in_nomean')
LOCS = ('none', 'dwcqk', 'dwcv', 'cpe', 'dwcqk5', 'dwcqkv')
FLAGS = ('e2', '2s', 'mse', 'eta', 'qin', 'og', 'mix', 'mixc', 'mixt', 'mixtc', 'eh', 'lepe3', 'lepe7', 'rpb',
         'ew', 'ewt', 'rg', 'rgt', 'wt', 'qaw', 'flin', 'w3z')
READOUT_FLAGS = ('ew', 'ewt', 'rg', 'rgt', 'wt', 'qaw')
GATES = ('mix', 'mixc', 'mixt', 'mixtc')
N_MATS = {'swiglu': 3, '2layer': 2, '3layer': 3, '1gate': 2, 'linear': 0, 'linear_projqk': 0, 'lin': 1}


def dsilu(z, sig):
    return sig * (1.0 + z * (1.0 - sig))


def elu1(x):
    return F.elu(x) + 1.0


class ArchTTT(nn.Module):
    first_order = False  # detach the inner gradients (first-order fit)
    grad_path = None  # swiglu only: 'hess' builds the inner gradient from detached k, v; 'mixed' from detached W

    def __init__(self, dim, num_heads, qkv_bias=True, inner='swiglu', knorm='in', loc='dwcqk', nat=0, flags=()):
        super().__init__()
        flags = tuple(flags)
        assert inner in INNERS and knorm in KNORMS and loc in LOCS and nat in (0, 3, 5, 7) and set(flags) <= set(FLAGS)
        assert inner == 'swiglu' or not set(flags) & ({'e2', '2s', 'mse', 'eta', 'eh'} | set(READOUT_FLAGS)) or (inner == 'lin' and set(flags) & {'e2', '2s', 'mse', 'eta', 'eh'} <= {'2s', 'mse'} and not set(flags) & set(READOUT_FLAGS)), 'inner flags implemented for swiglu only (lin: mse, 2s)'
        assert not ({'ew', 'ewt'} <= set(flags)) and not ({'rg', 'rgt'} <= set(flags)) and not ({'wt', 'qaw'} <= set(flags)) and not ('mse' in flags and set(flags) & {'ew', 'ewt'})
        assert 'rpb' not in flags or nat, 'rpb needs a NAT branch'
        gates = [f for f in flags if f in GATES]
        assert len(gates) <= 1 and (not gates or nat), 'at most one TTT/NAT gate, and it needs a NAT branch'
        self.gate_kind = gates[0] if gates else None
        self.num_heads, self.inner, self.knorm, self.loc, self.nat, self.flags = num_heads, inner, knorm, loc, nat, flags
        d = dim // num_heads
        self.scale = d ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        hid = 2 * d if 'e2' in flags else (d // 2 if 'eh' in flags else d)
        shapes = {1: (d, hid), 2: (d, hid), 3: (hid, d)} if inner in ('swiglu', '1gate') else {1: (d, d), 2: (d, d), 3: (d, d)}  # lin: W1 d x d
        for i in range(1, N_MATS[inner] + 1):
            w = nn.Parameter(torch.zeros(1, num_heads, *shapes[i])); nn.init.trunc_normal_(w, std=.02)
            setattr(self, f'w{i}', w)
        if 'eta' in flags:
            self.eta = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        if 'mix' in flags:
            self.mix = nn.Parameter(torch.zeros(1, num_heads, 1, 1))
        if 'mixc' in flags:
            self.mix = nn.Parameter(torch.zeros(1, num_heads, 1, d))
        if self.gate_kind in ('mixt', 'mixtc'):
            self.gate = nn.Linear(dim, num_heads if self.gate_kind == 'mixt' else dim)
            nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        if 'og' in flags:
            self.og = nn.Linear(dim, dim); nn.init.zeros_(self.og.weight); nn.init.zeros_(self.og.bias)
        self.lepe_k = 7 if 'lepe7' in flags else (3 if 'lepe3' in flags else 0)
        if self.lepe_k:
            self.lepe = nn.Conv2d(dim, dim, self.lepe_k, padding=self.lepe_k // 2, groups=dim)
            nn.init.zeros_(self.lepe.weight); nn.init.zeros_(self.lepe.bias)
        if 'rpb' in flags:
            self.rpb = nn.Parameter(torch.zeros(1, num_heads, 1, 1, nat * nat))
        if 'ew' in flags:
            self.aw = nn.Parameter(torch.ones(1, num_heads, 1, d)); self.ae = nn.Parameter(torch.zeros(1, num_heads, 1, d))
        if 'ewt' in flags:
            self.ewg = nn.Linear(dim, 2 * dim); nn.init.zeros_(self.ewg.weight); nn.init.zeros_(self.ewg.bias)
        if 'rg' in flags:
            self.rg = nn.Parameter(torch.ones(1, num_heads, 1, d))
        if 'rgt' in flags:
            self.rgg = nn.Linear(dim, dim); nn.init.zeros_(self.rgg.weight); nn.init.zeros_(self.rgg.bias)
        if 'wt' in flags:
            self.wtg = nn.Linear(dim, num_heads); nn.init.zeros_(self.wtg.weight); nn.init.zeros_(self.wtg.bias)
        if 'qaw' in flags:
            self.qal = nn.Parameter(torch.zeros(1, num_heads, 1, 1))
        if inner == 'linear_projqk':
            self.pq = nn.Parameter(torch.zeros(1, num_heads, d, d)); nn.init.trunc_normal_(self.pq, std=.02)
            self.pk = nn.Parameter(torch.zeros(1, num_heads, d, d)); nn.init.trunc_normal_(self.pk, std=.02)
        conv = lambda ks=3: nn.Conv2d(dim, dim, ks, padding=ks // 2, groups=dim)
        if loc == 'dwcqk':
            self.q_conv2d, self.k_conv2d = conv(), conv()
        elif loc == 'dwcqk5':
            self.q_conv2d, self.k_conv2d = conv(5), conv(5)
        elif loc == 'dwcqkv':
            self.q_conv2d, self.k_conv2d, self.v_conv2d = conv(), conv(), conv()
        elif loc == 'dwcv':
            self.v_conv2d = conv()
        elif loc == 'cpe':
            self.x_conv2d = conv()

    def new_param_names(self):
        names = [f'w{i}' for i in range(1, N_MATS[self.inner] + 1)]
        if self.inner == 'linear_projqk':
            names += ['pq', 'pk']
        conv = {'dwcqk': ('q_conv2d', 'k_conv2d'), 'dwcv': ('v_conv2d',), 'cpe': ('x_conv2d',),
                'dwcqk5': ('q_conv2d', 'k_conv2d'), 'dwcqkv': ('q_conv2d', 'k_conv2d', 'v_conv2d')}.get(self.loc, ())
        for c in conv:
            names += [c + '.weight', c + '.bias']
        names += [n for n in ('eta',) if n in self.flags]
        if self.gate_kind in ('mix', 'mixc'):
            names += ['mix']
        if self.gate_kind in ('mixt', 'mixtc'):
            names += ['gate.weight', 'gate.bias']
        if 'og' in self.flags:
            names += ['og.weight', 'og.bias']
        if self.lepe_k:
            names += ['lepe.weight', 'lepe.bias']
        if 'rpb' in self.flags:
            names += ['rpb']
        for f, ns in (('ew', ['aw', 'ae']), ('ewt', ['ewg.weight', 'ewg.bias']), ('rg', ['rg']),
                      ('rgt', ['rgg.weight', 'rgg.bias']), ('wt', ['wtg.weight', 'wtg.bias']), ('qaw', ['qal'])):
            if f in self.flags:
                names += ns
        return names

    # ---- helpers -------------------------------------------------------------------------------------------
    @staticmethod
    def conv_heads(t, conv):
        """t: (B,H,N,d) -> t + DWC(t) over the full channel dim on the square token grid (T5 layout)."""
        b, h, n, d = t.shape; s = math.isqrt(n)
        x = t.transpose(1, 2).reshape(b, n, h * d).transpose(1, 2).reshape(b, h * d, s, s)
        x = (x + conv(x)).reshape(b, h * d, n).transpose(1, 2)
        return x.reshape(b, n, h, d).transpose(1, 2)

    def norm_k(self, k):
        """k: (B,N,C) -> normalised (B,N,C)."""
        if self.knorm == 'in':  # T5: instance norm over tokens per channel, eps=1.0
            return F.instance_norm(k.transpose(1, 2).unsqueeze(-1), eps=1.0).squeeze(-1).transpose(1, 2)
        if self.knorm == 'none':
            return k
        if self.knorm == 'rms':
            return k / (k.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        if self.knorm == 'ln':
            return F.layer_norm(k, k.shape[-1:], eps=1e-6)
        mu = k.mean(1, keepdim=True)
        if self.knorm == 'in_nostd':
            return k - mu
        var = (k - mu).pow(2).mean(1, keepdim=True)
        return k / (var + 1.0).sqrt()  # in_nomean

    def ttt(self, q, k, v, ew=None, wr=None, rg=None):
        """q,k,v: (B,H,N,d). One inner step, then read out at q.  Returns (B,H,N,d).
        ew = (a_w, a_e) write / erase gates, wr = per-token write weights (B,H,N,1), rg = read-out gain on q."""
        n = v.shape[2]; e = -v / float(n) * self.scale
        if self.inner == 'swiglu':
            w1, w2, w3 = self.w1, self.w2, (torch.zeros_like(self.w3) if 'w3z' in self.flags else self.w3)
            w10, w20, w30 = w1, w2, w3
            for _ in range(2 if '2s' in self.flags else 1):
                kk, vv, u1, u2, u3 = k, v, w1, w2, w3  # tensors the inner gradient is built from
                if self.grad_path == 'hess':
                    kk, vv = k.detach(), v.detach()
                elif self.grad_path == 'mixed':
                    u1, u2, u3 = w1.detach(), w2.detach(), w3.detach()
                elif self.grad_path is not None:
                    raise ValueError(self.grad_path)
                z1, z2 = kk @ u1, kk @ u2; sig = torch.sigmoid(z1); a1 = z1 * sig; a2 = a1 * z2
                es = (a2 @ u3 - vv) / float(n) * self.scale if 'mse' in self.flags else -vv / float(n) * self.scale
                if ew is not None:
                    es = (ew[1] * (a2 @ u3) - ew[0] * vv) / float(n) * self.scale
                if wr is not None:
                    es = es * wr
                da2 = es @ u3.transpose(-2, -1)
                g1 = kk.transpose(-2, -1) @ (da2 * z2 * dsilu(z1, sig))
                g2 = kk.transpose(-2, -1) @ (da2 * a1)
                g3 = a2.transpose(-2, -1) @ es
                if 'eta' in self.flags:
                    g1, g2, g3 = self.eta * g1, self.eta * g2, self.eta * g3
                if self.first_order:
                    g1, g2, g3 = g1.detach(), g2.detach(), g3.detach()
                w1, w2, w3 = w1 - g1, w2 - g2, w3 - g3
            if rg is not None:
                q = q * rg
            if 'flin' in self.flags:  # first-order Taylor read-out f_W0(q) + J_W0(q)(W' - W0)
                d1, d2, d3 = w1 - w10, w2 - w20, w3 - w30
                z1, z2 = q @ w10, q @ w20; sig = torch.sigmoid(z1); s1 = z1 * sig
                return (s1 * z2) @ w30 + ((dsilu(z1, sig) * (q @ d1)) * z2 + s1 * (q @ d2)) @ w30 + (s1 * z2) @ d3
            return (F.silu(q @ w1) * (q @ w2)) @ w3
        if self.inner == '2layer':
            w1, w2 = self.w1, self.w2
            z = k @ w1; sig = torch.sigmoid(z); s = z * sig
            g1 = k.transpose(-2, -1) @ ((e @ w2.transpose(-2, -1)) * dsilu(z, sig))
            g2 = s.transpose(-2, -1) @ e
            if self.first_order:
                g1, g2 = g1.detach(), g2.detach()
            return F.silu(q @ (w1 - g1)) @ (w2 - g2)
        if self.inner == '3layer':
            w1, w2, w3 = self.w1, self.w2, self.w3
            z1 = k @ w1; s1 = torch.sigmoid(z1); a1 = z1 * s1
            z2 = a1 @ w2; s2 = torch.sigmoid(z2); a2 = z2 * s2
            g3 = a2.transpose(-2, -1) @ e
            dz2 = (e @ w3.transpose(-2, -1)) * dsilu(z2, s2)
            g2 = a1.transpose(-2, -1) @ dz2
            dz1 = (dz2 @ w2.transpose(-2, -1)) * dsilu(z1, s1)
            g1 = k.transpose(-2, -1) @ dz1
            if self.first_order:
                g1, g2, g3 = g1.detach(), g2.detach(), g3.detach()
            w1, w2, w3 = w1 - g1, w2 - g2, w3 - g3
            return F.silu(F.silu(q @ w1) @ w2) @ w3
        if self.inner == '1gate':
            w1, w2 = self.w1, self.w2
            z1, z2 = k @ w1, k @ w2; sig = torch.sigmoid(z1); a1 = z1 * sig
            g1 = k.transpose(-2, -1) @ (e * z2 * dsilu(z1, sig))
            g2 = k.transpose(-2, -1) @ (e * a1)
            if self.first_order:
                g1, g2 = g1.detach(), g2.detach()
            return F.silu(q @ (w1 - g1)) * (q @ (w2 - g2))
        if self.inner == 'lin':  # TTT-Linear f(x) = x W1
            w1 = self.w1
            for _ in range(2 if '2s' in self.flags else 1):
                es = (k @ w1 - v) / float(n) * self.scale if 'mse' in self.flags else e
                g1 = k.transpose(-2, -1) @ es
                if self.first_order:
                    g1 = g1.detach()
                w1 = w1 - g1
            return q @ w1
        if self.inner == 'linear_projqk':
            q, k = q @ self.pq, k @ self.pk
        fq, fk = elu1(q), elu1(k)  # linear attention, eq.(2)
        kv = fk.transpose(-2, -1) @ v
        den = fq @ fk.sum(2, keepdim=True).transpose(-2, -1)
        return (fq @ kv) / den.clamp_min(1e-6)

    def nat_values(self, q, k, v):
        b, h, n, d = q.shape; s = math.isqrt(n)
        grid = lambda z: z.reshape(b, h, s, s, d)
        logits = dense_qk(grid(q), grid(k), self.nat) * self.scale
        if 'rpb' in self.flags:
            logits = logits + self.rpb
        w = logits.softmax(-1)
        return dense_av(w, grid(v), self.nat).reshape(b, h, n, d)

    def forward(self, x):
        B, N, C = x.shape; h = self.num_heads; d = C // h
        if self.loc == 'cpe':
            s = math.isqrt(N); g = x.transpose(1, 2).reshape(B, C, s, s)
            x = (g + self.x_conv2d(g)).reshape(B, C, N).transpose(1, 2)
        q, k, v = torch.chunk(self.qkv(x), 3, dim=-1)
        heads = lambda t: t.reshape(B, N, h, d).transpose(1, 2)
        qr, kr, vr = heads(q), heads(k), heads(v)
        qt, kt, vt = (heads(self.norm_k(q)) if 'qin' in self.flags else qr), heads(self.norm_k(k)), vr
        if self.loc in ('dwcqk', 'dwcqk5', 'dwcqkv'):
            qt, kt = self.conv_heads(qt, self.q_conv2d), self.conv_heads(kt, self.k_conv2d)
        if self.loc in ('dwcv', 'dwcqkv'):
            vt = self.conv_heads(vt, self.v_conv2d)
        ew = wr = rg = None
        if 'ew' in self.flags:
            ew = (self.aw, self.ae)
        if 'ewt' in self.flags:
            gw, ge = self.ewg(x).chunk(2, dim=-1)
            ew = (heads(2 * torch.sigmoid(gw)), heads(torch.tanh(ge)))
        if 'rg' in self.flags:
            rg = self.rg
        if 'rgt' in self.flags:
            rg = heads(2 * torch.sigmoid(self.rgg(x)))
        if 'wt' in self.flags:
            wr = (2 * torch.sigmoid(self.wtg(x))).transpose(1, 2).unsqueeze(-1)  # (B,H,N,1)
        if 'qaw' in self.flags:
            z = kt @ qt.mean(2, keepdim=True).transpose(-2, -1)  # (B,H,N,1)
            z = (z - z.mean(2, keepdim=True)) / (z.var(2, keepdim=True, unbiased=False) + 1e-6).sqrt()
            wr = 2 * torch.sigmoid(self.qal * z)
        out = self.ttt(qt, kt, vt, ew=ew, wr=wr, rg=rg) if (ew is not None or wr is not None or rg is not None) else self.ttt(qt, kt, vt)
        if 'og' in self.flags:
            out = out * heads(2 * torch.sigmoid(self.og(x)))
        if self.nat and self.gate_kind:
            if self.gate_kind in ('mix', 'mixc'):
                a = torch.sigmoid(self.mix)
            elif self.gate_kind == 'mixt':
                a = torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)  # (B,H,N,1)
            else:
                a = heads(torch.sigmoid(self.gate(x)))  # (B,H,N,d)
            out = a * out + (1 - a) * self.nat_values(qr, kr, vr)
        elif self.nat:
            out = .5 * out + .5 * self.nat_values(qr, kr, vr)
        if self.lepe_k:
            s = math.isqrt(N); g = v.transpose(1, 2).reshape(B, C, s, s)
            out = out + heads(self.lepe(g).reshape(B, C, N).transpose(1, 2))
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


def parse_arch(name):
    """'<inner>-<knorm>-<loc>[-nat<k>][+flag...]', e.g. 'swiglu-in-dwcqk', 'swiglu-in-dwcqk-nat5+mix'."""
    name, *flags = name.split('+')
    parts = name.split('-')
    nat = 0
    if parts[-1].startswith('nat'):
        nat = int(parts.pop()[3:])
    inner, knorm, loc = parts
    cfg = dict(inner=inner, knorm=knorm, loc=loc, nat=nat)
    if flags:
        cfg['flags'] = tuple(flags)
    return cfg


def convert(student, arch, seed=0):
    """Replace every T5 attention of `student` (from et5.vit.build_models) by ArchTTT(arch).
    qkv/proj and any same-named new tensors (w1..w3, q/k_conv2d) are copied from the T5 module, so
    'swiglu-in-dwcqk' is identical to the T5 student. Other new tensors are drawn from `seed`."""
    cfg = parse_arch(arch); new_keys = set()
    flags = cfg.pop('flags', ())

    def active(i):  # 'flag@a-b' applies to blocks a..b only; plain flags to all blocks
        act = []
        for f in flags:
            name, _, rng = f.partition('@')
            if rng:
                a, b = (int(z) for z in rng.split('-'))
                if not a <= i <= b:
                    continue
            act.append(name)
        return {'flags': tuple(act)} if act else {}
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        for i, blk in enumerate(student.blocks):
            old = blk.attn; dim = old.qkv.in_features
            new = ArchTTT(dim, old.num_heads, qkv_bias=old.qkv.bias is not None, **cfg, **active(i))
            own = new.state_dict(); src = old.state_dict()
            for key in own:
                if key in src and src[key].shape == own[key].shape:
                    own[key] = src[key].clone()
            new.load_state_dict(own, strict=True)
            new.to(old.qkv.weight.device)
            blk.attn = new
            new_keys.update(f'blocks.{i}.attn.{n}' for n in new.new_param_names())
    finally:
        torch.random.set_rng_state(gen_state)
    student.train(False)
    return new_keys
