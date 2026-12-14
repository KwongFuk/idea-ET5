"""ET5 layer-wise calibration.

Each TTT layer is fitted so that its output after the inner update matches the teacher's
softmax attention output on the teacher's own layer input (teacher forcing), with exact
autograd through the inner update. Teacher activations are captured once; with
``store='cpu'`` they stay in host memory and only the current layer's tensors are moved
to the GPU.
"""
import math

import torch

# New tensors fitted by ET5 (T5 attention and the ArchTTT variants).
NEW = ('w1', 'w2', 'w3', 'pq', 'pk', 'eta', 'mix', 'og.weight', 'og.bias', 'gate.weight', 'gate.bias',
       'lepe.weight', 'lepe.bias', 'rpb') + tuple(f'{c}_conv2d.{p}' for c in 'qkvx' for p in ('weight', 'bias'))
INHERITED_ATTN = ('qkv.weight', 'qkv.bias', 'proj.weight', 'proj.bias')


@torch.no_grad()
def teacher_io(teacher, images, device, batch=128, store=None):
    """Capture, per block, the residual input H, the attention input X and the attention output Y,
    plus the final block output (H[-1]) and the logits. ``store`` moves each captured batch to that
    device as it is produced (e.g. 'cpu' for host streaming)."""
    L = len(teacher.blocks)
    mv = (lambda t: t) if store is None else (lambda t: t.to(store))
    H = [[] for _ in range(L + 1)]; X = [[] for _ in range(L)]; Y = [[] for _ in range(L)]; logits = []
    hooks = []

    def block_hook(m, a, o, i):
        H[i].append(mv(a[0]))
        if i == L - 1:
            H[L].append(mv(o))

    def attn_hook(m, a, o, i):
        X[i].append(mv(a[0])); Y[i].append(mv(o))
    for i, blk in enumerate(teacher.blocks):
        hooks.append(blk.register_forward_hook(lambda m, a, o, i=i: block_hook(m, a, o, i)))
        hooks.append(blk.attn.register_forward_hook(lambda m, a, o, i=i: attn_hook(m, a, o, i)))
    for s in range(0, len(images), batch):
        logits.append(mv(teacher(images[s:s + batch].to(device))))
    for h in hooks:
        h.remove()

    def cat(z):
        out = []
        for i in range(len(z)):
            out.append(torch.cat(z[i])); z[i] = None
        return out
    return cat(H), cat(X), cat(Y), torch.cat(logits)


def rel(out, y):
    """Normalized alignment loss ||out - y||^2 / ||y||^2."""
    return (out - y).pow(2).sum() / y.pow(2).sum()


@torch.no_grad()
def attn_relerr(attn, X, Y, batch=128):
    num = den = 0.
    for s in range(0, len(X), batch):
        o = attn(X[s:s + batch]); y = Y[s:s + batch]
        num += (o - y).pow(2).sum().item(); den += y.pow(2).sum().item()
    return num / den


def lr_at(t, steps, lr):
    """Linear warm-up over 5% of the steps, then cosine decay to 1% of the base rate."""
    warm = max(1, steps // 20)
    return lr * min(1., (t + 1) / warm) * (.5 * (1 + math.cos(math.pi * t / steps)) * .99 + .01)


def param_groups(module, scope, lr_new, lr_inh, new=NEW, inherited=INHERITED_ATTN):
    """Trainable groups. scope 'at': new TTT tensors only; 'aa': also the inherited qkv / proj."""
    new_p, inh_p = [], []
    for n, p in module.named_parameters():
        leaf = n.split('attn.', 1)[-1]
        if '.attn.' in '.' + n and leaf in new:
            p.requires_grad_(True); new_p.append(p)
        elif scope == 'aa' and '.attn.' in '.' + n and leaf in inherited:
            p.requires_grad_(True); inh_p.append(p)
        else:
            p.requires_grad_(False)
    groups = [{'params': new_p, 'lr': lr_new, 'base': lr_new}]
    if inh_p:
        groups.append({'params': inh_p, 'lr': lr_inh, 'base': lr_inh})
    return groups


class GradClip:
    """Optional gradient-norm clipping; max_norm <= 0 disables it. Used only to refit a layer
    whose unclipped fit diverged."""

    def __init__(self, max_norm):
        self.max_norm = float(max_norm or 0.)
        self.steps = 0
        self._clipped = self._gmax = self._nonfinite = None

    def __call__(self, params):
        if self.max_norm <= 0:
            return
        gn = torch.nn.utils.clip_grad_norm_(params, self.max_norm).detach()
        fin = torch.isfinite(gn)
        c, nf = (gn > self.max_norm).to(torch.int64), (~fin).to(torch.int64)
        g = torch.where(fin, gn, torch.zeros_like(gn))
        self._clipped = c if self._clipped is None else self._clipped + c
        self._nonfinite = nf if self._nonfinite is None else self._nonfinite + nf
        self._gmax = g if self._gmax is None else torch.maximum(self._gmax, g)
        self.steps += 1

    def summary(self):
        if self.max_norm <= 0:
            return dict(grad_clip=0.)
        return dict(grad_clip=self.max_norm, clipped_steps=int(self._clipped.item()) if self._clipped is not None else 0,
                    grad_norm_max=float(self._gmax.item()) if self._gmax is not None else 0.,
                    nonfinite_steps=int(self._nonfinite.item()) if self._nonfinite is not None else 0)


def fit_layer(block, X, Y, steps, lr_new=1e-3, lr_inh=1e-4, batch=32, seed=0, scope='aa', clip=None,
              new=NEW, inherited=INHERITED_ATTN):
    """Fit ``block.attn`` on teacher inputs X and outputs Y with Adam. Returns the loss trace."""
    groups = param_groups(block, scope, lr_new, lr_inh, new, inherited)
    opt = torch.optim.Adam(groups)
    params = [p for g in groups for p in g['params']]
    gen = torch.Generator(device='cpu').manual_seed(seed); trace = []
    dev = next(block.parameters()).device
    for t in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(t, steps, g['base'])
        idx = torch.randint(len(X), (batch,), generator=gen).to(X.device)
        loss = rel(block.attn(X[idx].to(dev)), Y[idx].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        if clip is not None:
            clip(params)
        opt.step()
        if t % max(1, steps // 10) == 0 or t == steps - 1:
            trace.append((t, loss.item()))
    for p in block.parameters():
        p.requires_grad_(False)
    return trace


@torch.no_grad()
def propagate(block, H, device, batch=128):
    """Run the (fitted) block on a residual stream, keeping the result on H's device."""
    return torch.cat([block(H[s:s + batch].to(device)).to(H.device) for s in range(0, len(H), batch)])


def calibrate(student, Xc, Yc, device, steps=30000, lr_new=1e-3, lr_inh=1e-4, batch=32, scope='aa',
              grad_clip=0., holdout=None, log=print):
    """Fit every block of ``student`` on captured teacher activations (lists over layers).
    ``holdout`` = (Xh, Yh) adds per-layer held-out relative errors to the returned records."""
    records = []
    for l, blk in enumerate(student.blocks):
        rec = {'layer': l}
        if holdout is not None:
            rec['holdout_relerr_before'] = attn_relerr(blk.attn, holdout[0][l], holdout[1][l])
        clip = GradClip(grad_clip)
        with torch.enable_grad():
            rec['loss_trace'] = fit_layer(blk, Xc[l].to(device), Yc[l].to(device), steps, lr_new, lr_inh, batch,
                                          seed=1000 + l, scope=scope, clip=clip)
        rec.update(clip.summary())
        if holdout is not None:
            rec['holdout_relerr'] = attn_relerr(blk.attn, holdout[0][l], holdout[1][l])
        records.append(rec)
        log(f'layer {l}: ' + ', '.join(f'{k} {v:.4g}' for k, v in rec.items() if isinstance(v, float)))
    return records
