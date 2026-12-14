"""SD3.5-T5: TTT conversion of Stable Diffusion 3.5 Medium and its ET5 initialization.

Conversion (T5 replacement set): the image-token self-attention (``attn2``) of blocks 0-12 and the joint
attention (``attn``) of blocks 19-23 are replaced by a TTT layer. The layer inherits the Q/K/V/output
projections and the Q/K RMSNorm of the softmax module and adds, per module,

    w1, w2       (1, H, d, d)  two-layer SiLU inner model f_W(x) = silu(x w1) w2, trunc-normal 0.02
    qk_scale     (1, H, 1, d, 2)  per-channel affine of q and k (ones)
    qk_offset    (1, H, 1, d, 2)  (zeros)
    q_conv, k_conv               3x3 depth-wise convolutions on image tokens (residual)

Per head with N tokens and scale = d^-1/2 the keys are instance-normalised over the sequence (eps 1),
one inner gradient step is taken on L = scale / (2N) sum_n ||f_W(k_n) - v_n||^2, and the updated model
is read out at the queries: o = f_{W - dL/dW}(q).

ET5 initialization: every replaced module is fitted, block by block and teacher-forced, to the output of
the teacher softmax module on the teacher's own module input. The loss is the relative squared error
of the module output, and the gradient passes through the inner update by autograd. Teacher module
inputs/outputs are captured once into host memory; only the current module and its mini-batch live on
the accelerator.
"""
import copy
import hashlib
import io
import json
import math
import queue
import threading

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIRST_JOINT_BLOCK = 19
NUM_DUAL_BLOCKS = 13
TEXT_MAX_LENGTH = 256

# Tensors fitted by ET5: the new TTT tensors and the inherited projections of the replaced module.
NEW_PARAMS = ('processor.w1', 'processor.w2', 'processor.qk_scale', 'processor.qk_offset',
              'processor.q_conv.weight', 'processor.q_conv.bias', 'processor.k_conv.weight', 'processor.k_conv.bias')
INHERITED_PARAMS = tuple(f'{m}.{p}' for m in ('to_q', 'to_k', 'to_v', 'to_out.0', 'add_q_proj', 'add_k_proj',
                                               'add_v_proj', 'to_add_out') for p in ('weight', 'bias'))


# ----------------------------------------------------------------------------------------------- TTT layer
class TTTProcessor(nn.Module):
    """Attention processor that replaces softmax attention by a one-step TTT layer."""

    def __init__(self, heads, head_dim, reference):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.scale = head_dim ** -.5
        channels = heads * head_dim
        kw = {'device': reference.device, 'dtype': torch.float32}   # FP32 new tensors, also with a BF16 backbone
        self.w1 = nn.Parameter(torch.empty(1, heads, head_dim, head_dim, **kw))
        self.w2 = nn.Parameter(torch.empty_like(self.w1))
        nn.init.trunc_normal_(self.w1, std=.02)
        nn.init.trunc_normal_(self.w2, std=.02)
        self.qk_scale = nn.Parameter(torch.ones(1, heads, 1, head_dim, 2, **kw))
        self.qk_offset = nn.Parameter(torch.zeros_like(self.qk_scale))
        self.q_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, **kw)
        self.k_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, **kw)

    def gradient(self, key, value, w1, w2):
        """Closed-form gradient of the inner loss with respect to (w1, w2)."""
        z = key @ w1
        sig = z.sigmoid()
        feature = z * sig
        error = (feature @ w2 - value) * (self.scale / value.shape[-2])
        g1 = key.transpose(-1, -2) @ ((error @ w2.transpose(-1, -2)) * (sig * (1 + z * (1 - sig))))
        g2 = feature.transpose(-1, -2) @ error
        return g1, g2

    def _image_convolution(self, value, conv, image_tokens):
        b, h, _, d = value.shape
        side = math.isqrt(image_tokens)
        if side * side != image_tokens:
            raise ValueError('a square image token grid is required')
        image = value[:, :, :image_tokens].transpose(1, 2).reshape(b, image_tokens, h * d)
        image = image.transpose(1, 2).reshape(b, h * d, side, side)
        image = image + conv(image)
        image = image.flatten(2).transpose(1, 2).reshape(b, image_tokens, h, d).transpose(1, 2)
        return torch.cat((image, value[:, :, image_tokens:]), dim=2)   # text tokens are not convolved

    def operator(self, query, key, value, image_tokens):
        query = query * self.qk_scale[..., 0] + self.qk_offset[..., 0]
        key = key * self.qk_scale[..., 1] + self.qk_offset[..., 1]
        variance, mean = torch.var_mean(key, dim=2, correction=0, keepdim=True)   # instance norm over tokens
        key = (key - mean) * torch.rsqrt(variance + 1.)
        query = self._image_convolution(query, self.q_conv, image_tokens)
        key = self._image_convolution(key, self.k_conv, image_tokens)
        g1, g2 = self.gradient(key, value, self.w1, self.w2)
        return F.silu(query @ (self.w1 - g1)) @ (self.w2 - g2)

    def forward(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if attention_mask is not None:
            raise ValueError('attention masks are not supported')
        if hidden_states.ndim != 3:
            raise ValueError('expected tokenized hidden states')
        batch, image_tokens, _ = hidden_states.shape

        def shape(x):
            return x.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)

        query, key, value = [shape(proj(hidden_states)) for proj in (attn.to_q, attn.to_k, attn.to_v)]
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if encoder_hidden_states is not None:
            cq, ck, cv = [shape(proj(encoder_hidden_states)) for proj in
                          (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)]
            if attn.norm_added_q is not None:
                cq = attn.norm_added_q(cq)
            if attn.norm_added_k is not None:
                ck = attn.norm_added_k(ck)
            query, key, value = [torch.cat(pair, dim=2) for pair in ((query, cq), (key, ck), (value, cv))]
        output = self.operator(query, key, value, image_tokens)
        output = output.transpose(1, 2).reshape(batch, -1, self.heads * self.head_dim).to(query.dtype)
        image = attn.to_out[1](attn.to_out[0](output[:, :image_tokens]))
        if encoder_hidden_states is None:
            return image
        context = output[:, image_tokens:]
        if not attn.context_pre_only:
            context = attn.to_add_out(context)
        return image, context


def replacement_targets(model):
    """(name, attention module) of the T5 replacement set in forward order."""
    blocks = model.transformer_blocks
    if len(blocks) != 24:
        raise ValueError('expected the 24-block SD3.5 Medium layout')
    result = []
    for i, block in enumerate(blocks):
        if bool(block.use_dual_attention) != (i < NUM_DUAL_BLOCKS):
            raise ValueError('unexpected SD3.5 dual-attention layout')
        if i >= FIRST_JOINT_BLOCK:   # block.attn runs before block.attn2
            result.append((f'transformer_blocks.{i}.attn', block.attn))
        if i < NUM_DUAL_BLOCKS:
            result.append((f'transformer_blocks.{i}.attn2', block.attn2))
    return result


def convert_sd35(model, seed=0):
    """Install TTT processors in place; new tensors are drawn from a forked RNG seeded with `seed`.

    Convert while the model is on the CPU to obtain the T5 random initialization used in the paper.
    """
    reference = next(model.parameters())
    devices = [reference.device.index] if reference.is_cuda else []
    names = []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for name, attn in replacement_targets(model):
            if isinstance(attn.processor, TTTProcessor):
                raise ValueError('model is already converted')
            attn.set_processor(TTTProcessor(attn.heads, attn.inner_dim // attn.heads, reference))
            names.append(name)
    return names


def fitted_names(model):
    """Names of all tensors that ET5 may change (new TTT tensors and inherited projections)."""
    names = []
    for name, attn in replacement_targets(model):
        for n, _ in attn.named_parameters():
            if n in NEW_PARAMS or n in INHERITED_PARAMS:
                names.append(f'{name}.{n}')
    return names


@torch.no_grad()
def load_state(model, state, strict=True):
    """Copy tensors by name into a converted model (values are cast to the parameter dtype)."""
    params = dict(model.named_parameters())
    unknown = [k for k in state if k not in params]
    if unknown:
        raise KeyError(f'unknown tensors: {unknown[:5]}')
    if strict:
        missing = [k for k in fitted_names(model) if k not in state]
        if missing:
            raise KeyError(f'missing tensors: {missing[:5]}')
    for k, v in state.items():
        params[k].copy_(v)


# ------------------------------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """Frozen Linear plus a rank-r update b @ a (a: orthonormal rows, b: zeros; alpha / r = 1)."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        dtype = torch.float32 if base.weight.dtype in (torch.float16, torch.bfloat16) else base.weight.dtype
        # A throw-away Linear keeps the random stream identical to the reference initialization.
        nn.Linear(base.in_features, base.out_features, bias=False, device=base.weight.device, dtype=dtype)
        basis = torch.randn(base.in_features, rank, device=base.weight.device, dtype=dtype)
        self.lora_a = nn.Parameter(torch.linalg.qr(basis, mode='reduced').Q.T.contiguous())
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=dtype))
        self.train(base.training)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)


def inject_lora(model, rank, seed=117):
    """Rank-r LoRA on the inherited attention / feed-forward Linear layers of all transformer blocks.

    All other inherited tensors are frozen; the new TTT tensors stay trainable. The context query projection
    of the last block is skipped because its output is discarded.
    """
    targets = []
    for name, module in model.named_modules():
        if (name.startswith('transformer_blocks.') and isinstance(module, nn.Linear) and '.processor.' not in name
                and any(f'.{part}.' in name for part in ('attn', 'attn2', 'ff', 'ff_context'))):
            if name.endswith('.attn.add_q_proj') and model.transformer_blocks[int(name.split('.')[1])].context_pre_only:
                continue
            targets.append((name, module))
    model.requires_grad_(False)
    for _, attn in replacement_targets(model):
        if isinstance(attn.processor, nn.Module):
            attn.processor.requires_grad_(True)
    reference = next(model.parameters())
    devices = [reference.device.index] if reference.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for name, module in targets:
            parent, child = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), child, LoRALinear(module, rank))
    return [n for n, _ in targets]


def trainable_state(model):
    return {n: p.detach().float().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}


# ------------------------------------------------------------------------------------------ model loading
def load_pipeline(model_path, device, revision=None, transformer=None):
    """SD3.5 pipeline with BF16 text encoders and an FP32 VAE (the VAE requests force_upcast)."""
    from diffusers import AutoencoderKL, StableDiffusion3Pipeline
    vae = AutoencoderKL.from_pretrained(model_path, subfolder='vae', revision=revision, torch_dtype=torch.float32)
    pipe = StableDiffusion3Pipeline.from_pretrained(model_path, transformer=None, vae=vae, revision=revision,
                                                    torch_dtype=torch.bfloat16)
    for module in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        module.eval().requires_grad_(False).to(device)
    pipe.vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    if transformer is not None:
        pipe.register_modules(transformer=transformer)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_transformer(model_path, revision=None):
    """BF16 SD3.5 transformer on the CPU, loaded strictly."""
    from diffusers import SD3Transformer2DModel
    model, info = SD3Transformer2DModel.from_pretrained(model_path, subfolder='transformer', revision=revision,
                                                        torch_dtype=torch.bfloat16, low_cpu_mem_usage=False,
                                                        output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'strict load failed: {info}')
    return model.eval().requires_grad_(False)


def build_student(model_path, revision=None, et5_weights=None, lora_weights=None, lora_rank=8, seed=0):
    """BF16 SD3.5-T5 on the CPU: conversion, optional ET5 tensors, optional LoRA tensors."""
    from safetensors.torch import load_file
    model = load_transformer(model_path, revision)
    convert_sd35(model, seed)
    if et5_weights is not None:
        load_state(model, load_file(et5_weights))
    if lora_weights is not None:
        inject_lora(model, lora_rank)
        state = load_file(lora_weights)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        if set(state) != trainable:
            raise KeyError('LoRA file does not match the trainable tensors of the model')
        load_state(model, state, strict=False)
    return model.eval().requires_grad_(False)


# ------------------------------------------------------------------------------------------------- data
def read_manifest(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('repeated rows in manifest')
    return rows


def load_image(row, resolution=1024):
    """Resize the short side to `resolution` (bicubic), center crop, scale to [-1, 1]."""
    from PIL import Image, ImageOps
    with open(row['image'], 'rb') as f:
        raw = f.read()
    if row.get('sha256') and hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(f'image bytes changed: {row["id"]}')
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        image = ImageOps.exif_transpose(source).convert('RGB')
        w, h = image.size
        s = resolution / min(w, h)
        image = image.resize((round(w * s), round(h * s)), Image.Resampling.BICUBIC)
        w, h = image.size
        x, y = (w - resolution) // 2, (h - resolution) // 2
        array = np.array(image.crop((x, y, x + resolution, y + resolution)), copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1)


@torch.no_grad()
def encode_calibration_images(pipe, rows, device, seed, resolution=1024, text_batch=8):
    """VAE latents (posterior samples) and prompt / empty-prompt embeddings of the calibration rows."""
    torch.manual_seed(seed)
    latents = []
    for row in rows:
        dist = pipe.vae.encode(load_image(row, resolution)[None].to(device)).latent_dist
        latents.append(((dist.sample() - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float().cpu())
    latents = torch.cat(latents)
    prompts = [r['caption'] for r in rows]
    cs, ns, ps, nps = [], [], [], []
    for i in range(0, len(prompts), text_batch):
        chunk = prompts[i:i + text_batch]
        c, n, p, npool = pipe.encode_prompt(prompt=chunk, prompt_2=None, prompt_3=None, negative_prompt=[''] * len(chunk),
                                            device=torch.device(device), num_images_per_prompt=1,
                                            do_classifier_free_guidance=True, max_sequence_length=TEXT_MAX_LENGTH)
        cs.append(c.float().cpu()); ns.append(n.float().cpu()); ps.append(p.float().cpu()); nps.append(npool.float().cpu())
    context = torch.stack([torch.cat(cs), torch.cat(ns)], 1)
    pooled = torch.stack([torch.cat(ps), torch.cat(nps)], 1)
    sigmas = pipe.scheduler.sigmas[:1000].float().cpu()
    timesteps = pipe.scheduler.timesteps.float().cpu()
    return latents, context, pooled, sigmas, timesteps


def calibration_inputs(latents, context, pooled, sigmas, timesteps, generator):
    """Flow-matching transformer inputs: per image two timesteps (one from each half of the schedule),
    fresh noise per (image, timestep), each with the prompt and the empty prompt."""
    gen = generator
    xs, ts, cx, pl, recs = [], [], [], [], []
    for i in range(len(latents)):
        for lo, hi in ((0, 499), (500, 999)):
            idx = int(torch.randint(lo, hi + 1, (1,), generator=gen))
            noise = torch.randn(latents[i].shape, generator=gen)
            s = float(sigmas[idx])
            x = (1 - s) * latents[i] + s * noise
            for cond in (0, 1):   # 0: prompt, 1: empty prompt
                xs.append(x); ts.append(timesteps[idx]); cx.append(context[i, cond]); pl.append(pooled[i, cond])
                recs.append(dict(image=i, index=idx, sigma=s, negative=bool(cond)))
    data = dict(x=torch.stack(xs), t=torch.stack(ts).float(), ctx=torch.stack(cx), pooled=torch.stack(pl))
    return data, recs


# -------------------------------------------------------------------------------------- capture and fit
def lr_at(t, steps, lr):
    """Linear warm-up over 5% of the steps, then cosine decay to 1% of the peak."""
    warm = max(1, steps // 20)
    return lr * min(1., (t + 1) / warm) * (.5 * (1 + math.cos(math.pi * t / steps)) * .99 + .01)


class _Stop(Exception):
    pass


@torch.no_grad()
def block0_inputs(teacher, data, device, batch):
    """Inputs (hidden, context, temb) of the first transformer block, on the host in FP32."""
    got = {}

    def hook(mod, args, kwargs):
        got.update(h=kwargs.get('hidden_states', args[0] if args else None),
                   c=kwargs.get('encoder_hidden_states', args[1] if len(args) > 1 else None),
                   temb=kwargs.get('temb', args[2] if len(args) > 2 else None))
        raise _Stop
    handle = teacher.transformer_blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    H, C, T = [], [], []
    try:
        for s in range(0, len(data['x']), batch):
            try:
                teacher(hidden_states=data['x'][s:s + batch].to(device), timestep=data['t'][s:s + batch].to(device),
                        encoder_hidden_states=data['ctx'][s:s + batch].to(device),
                        pooled_projections=data['pooled'][s:s + batch].to(device), return_dict=False)
            except _Stop:
                pass
            H.append(got['h'].float().cpu()); C.append(got['c'].float().cpu()); T.append(got['temb'].float().cpu())
    finally:
        handle.remove()
    return torch.cat(H), torch.cat(C), torch.cat(T)


def _gather(D, idx, device):
    i = idx.cpu()
    return {k: (None if v is None else v[i].to(device)) for k, v in D.items()}


class _Prefetch:
    """Gathers host-resident fit batches in a background thread into a ring of pinned buffers."""

    def __init__(self, X, Y, idxs, device, ring=4):
        self.device = device
        self.cuda = torch.device(device).type == 'cuda'
        src = {('x', k): v for k, v in X.items() if v is not None}
        src.update({('y', k): v for k, v in Y.items() if v is not None})
        self.src, self.idxs = src, idxs
        b = len(idxs[0])
        self.bufs = [{k: torch.empty((b,) + tuple(v.shape[1:]), dtype=v.dtype, pin_memory=self.cuda)
                      for k, v in src.items()} for _ in range(ring)]
        self.events = [None] * ring
        self.free = queue.Queue()
        for r in range(ring):
            self.free.put(r)
        self.ready = queue.Queue(maxsize=2)
        self.err = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for idx in self.idxs:
                r = self.free.get()
                if self.events[r] is not None:
                    self.events[r].synchronize()
                for k, v in self.src.items():
                    torch.index_select(v, 0, idx, out=self.bufs[r][k])
                self.ready.put(r)
        except BaseException as e:
            self.err = e
            self.ready.put(None)

    def next(self):
        r = self.ready.get()
        if r is None:
            raise RuntimeError('batch prefetch failed') from self.err
        out = {k: v.to(self.device, non_blocking=True) for k, v in self.bufs[r].items()}
        if self.cuda:
            ev = torch.cuda.Event()
            ev.record()
            self.events[r] = ev
        else:
            out = {k: v.clone() for k, v in out.items()}
        self.free.put(r)
        return dict(h=out[('x', 'h')], c=out.get(('x', 'c'))), dict(h=out[('y', 'h')], c=out.get(('y', 'c')))


def _module_call(mod, X, idx):
    h = X['h'][idx]
    out = mod(hidden_states=h, encoder_hidden_states=X['c'][idx]) if X['c'] is not None else mod(hidden_states=h)
    return out if isinstance(out, tuple) else (out,)


def _parts_loss(outs, Y, idx):
    y = Y['h'][idx]
    num, den = (outs[0] - y).pow(2).sum(), y.pow(2).sum()
    if Y['c'] is not None:
        y = Y['c'][idx]
        num, den = num + (outs[1] - y).pow(2).sum(), den + y.pow(2).sum()
    return num, den


@torch.no_grad()
def relative_error(mod, X, Y, idx, batch, device):
    num = den = 0.
    for s in range(0, len(idx), batch):
        i = idx[s:s + batch]
        xb, yb = _gather(X, i, device), _gather(Y, i, device)
        ii = torch.arange(len(i), device=device)
        n, d = _parts_loss(_module_call(mod, xb, ii), yb, ii)
        num += float(n)
        den += float(d)
    return num / den


def fit_module(mod, X, Y, fit_idx, steps, lr_new, lr_inherited, batch, seed, grad_clip, device):
    """Adam on the new TTT tensors and the inherited projections of one module (relative squared error)."""
    new, inh = [], []
    for n, p in mod.named_parameters():
        if n in NEW_PARAMS:
            p.requires_grad_(True); new.append(p)
        elif n in INHERITED_PARAMS:
            p.requires_grad_(True); inh.append(p)
        else:
            p.requires_grad_(False)
    opt = torch.optim.Adam([{'params': new, 'lr': lr_new, 'base': lr_new},
                            {'params': inh, 'lr': lr_inherited, 'base': lr_inherited}])
    params = new + inh
    gen = torch.Generator(device='cpu').manual_seed(seed)
    fi = fit_idx.cpu()
    prefetch = _Prefetch(X, Y, [fi[torch.randint(len(fi), (batch,), generator=gen)] for _ in range(steps)], device)
    local = torch.arange(batch, device=device)
    trace, clipped = [], 0
    for t in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(t, steps, g['base'])
        xb, yb = prefetch.next()
        num, den = _parts_loss(_module_call(mod, xb, local), yb, local)
        loss = num / den
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite fit loss at step {t}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            clipped = clipped + (norm.detach() > grad_clip).long()   # stays on the device (no host sync)
        opt.step()
        if t % max(1, steps // 10) == 0 or t == steps - 1:
            trace.append((t, float(loss)))
    for p in mod.parameters():
        p.requires_grad_(False)
    return dict(loss_trace=trace, clipped_steps=int(clipped))


def fit_et5(teacher, student, data, num_fit, device, steps=3000, batch=8, lr_new=1e-3, lr_inherited=1e-4,
            grad_clip=1.0, capture_batch=8, modules=None, log=print):
    """Layer-wise ET5 fit of all replaced modules of `student` against `teacher`.

    teacher: unconverted SD3.5 transformer (FP32, on `device`). student: converted model (any device/dtype; it
    is not modified). data: output of `calibration_inputs`; the first `num_fit` samples are fitted, the rest held
    out. Returns ({name: fitted FP32 tensor}, per-module records).
    """
    H, C, T = block0_inputs(teacher, data, device, capture_batch)
    targets = dict(replacement_targets(student))
    order = list(targets)
    chosen = set(range(len(order))) if modules is None else set(modules)
    n_all = len(H)
    fit_idx = torch.arange(num_fit, device=device)
    hold_idx = torch.arange(num_fit, n_all, device=device)
    fitted, records = {}, []
    for b, tb in enumerate(teacher.transformer_blocks):
        names = [n for n in order if n.startswith(f'transformer_blocks.{b}.')]
        name = names[0] if names else None
        tmod = tb.get_submodule(name.split('.', 2)[2]) if name else None
        cap = {}
        if tmod is not None:
            def put(key, v):
                if key not in cap:
                    cap[key] = torch.empty((n_all,) + tuple(v.shape[1:]), dtype=torch.float32)
                cap[key][cap['_pos']:cap['_pos'] + len(v)].copy_(v)

            def hook(mod, args, kwargs, out):
                put('xh', kwargs['hidden_states'])
                if kwargs.get('encoder_hidden_states') is not None:
                    put('xc', kwargs['encoder_hidden_states'])
                o = out if isinstance(out, tuple) else (out,)
                put('yh', o[0])
                if len(o) > 1 and not tmod.context_pre_only:
                    put('yc', o[1])
            handle = tmod.register_forward_hook(hook, with_kwargs=True)
        with torch.no_grad():   # teacher-forced propagation to the next block
            for s in range(0, n_all, capture_batch):
                cap['_pos'] = s
                c_out, h_out = tb(hidden_states=H[s:s + capture_batch].to(device),
                                  encoder_hidden_states=C[s:s + capture_batch].to(device),
                                  temb=T[s:s + capture_batch].to(device))
                H[s:s + capture_batch] = h_out.float().cpu()
                if c_out is not None:
                    C[s:s + capture_batch] = c_out.float().cpu()
        if tmod is None:
            continue
        handle.remove()
        X = dict(h=cap['xh'], c=cap.get('xc'))
        Y = dict(h=cap['yh'], c=cap.get('yc'))
        del cap
        k = order.index(name)
        smod = copy.deepcopy(targets[name]).float().to(device)
        rec = dict(module=name, index=k, context_output_fitted=Y['c'] is not None,
                   holdout_relerr_before=relative_error(smod, X, Y, hold_idx, capture_batch, device))
        if k in chosen:
            with torch.enable_grad():
                rec.update(fit_module(smod, X, Y, fit_idx, steps, lr_new, lr_inherited, batch, 1000 + k,
                                      grad_clip, device))
            for n, p in smod.named_parameters():
                if n in NEW_PARAMS or n in INHERITED_PARAMS:
                    fitted[f'{name}.{n}'] = p.detach().float().cpu().clone()
        rec['holdout_relerr'] = relative_error(smod, X, Y, hold_idx, capture_batch, device)
        del X, Y, smod
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
        records.append(rec)
        log(json.dumps({x: v for x, v in rec.items() if x != 'loss_trace'}))
    return fitted, records


@torch.no_grad()
def predict(model, data, idx, device, batch):
    """Velocity predictions with BF16 autocast (the sampling numerics)."""
    out = []
    dev_type = torch.device(device).type
    for s in range(0, len(idx), batch):
        i = idx[s:s + batch]
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            p = model(hidden_states=data['x'][i].to(device), timestep=data['t'][i].to(device),
                      encoder_hidden_states=data['ctx'][i].to(device), pooled_projections=data['pooled'][i].to(device),
                      return_dict=False)[0]
        out.append(p.float().cpu())
    return torch.cat(out)


def velocity_relerr(pred, ref, recs, hold):
    res = {}
    for key, sel in (('all', lambda r: True), ('index_0_499', lambda r: r['index'] < 500),
                     ('index_500_999', lambda r: r['index'] >= 500)):
        k = [j for j, i in enumerate(hold) if sel(recs[i])]
        if k:
            res[key] = float((pred[k] - ref[k]).double().pow(2).sum() / ref[k].double().pow(2).sum())
    return res


# --------------------------------------------------------------------------------------- flow matching
def flow_inputs(z, scheduler):
    """Logit-normal timestep indices into the shift-3 schedule; target is the noise-minus-latent velocity."""
    indices = (torch.randn(len(z)).sigmoid() * scheduler.config.num_train_timesteps).long()
    sigmas = scheduler.sigmas[indices].to(device=z.device, dtype=torch.float32).view(-1, 1, 1, 1)
    times = scheduler.timesteps[indices].to(device=z.device, dtype=torch.float32)
    noise = torch.randn_like(z, dtype=torch.float32)
    x = (1 - sigmas) * z.float() + sigmas * noise
    return x, times, noise - z.float()


def flow_loss(model, x, t, target, context, pooled):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == 'cuda'):
        pred = model(hidden_states=x, timestep=t, encoder_hidden_states=context, pooled_projections=pooled,
                     return_dict=False)[0]
    return (pred.float() - target.float()).square().flatten(1).mean(1)


def lora_step(model, optimizer, params, x, t, target, context, pooled, micro, max_grad_norm):
    """One optimizer update on a global batch with gradient accumulation over micro-batches."""
    if len(x) % micro:
        raise ValueError('micro-batch must divide the global batch')
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for lo in range(0, len(x), micro):
        sl = slice(lo, lo + micro)
        loss = flow_loss(model, x[sl], t[sl], target[sl], context[sl], pooled[sl]).sum() / len(x)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite flow-matching loss')
        loss.backward()
        total += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return total


def lora_optimizer(model, lr, weight_decay, betas, eps):
    """AdamW with two groups (TTT tensors, LoRA factors) that share one learning rate and weight decay."""
    groups = []
    for is_lora in (False, True):
        params = [p for n, p in model.named_parameters() if p.requires_grad and ('.lora_' in n) == is_lora]
        groups.append({'params': params, 'lr': lr, 'weight_decay': weight_decay})
    opt = torch.optim.AdamW(groups, betas=tuple(betas), eps=eps, foreach=False)
    return opt, [p for g in opt.param_groups for p in g['params']]


@torch.no_grad()
def encode_training_batch(pipe, rows, device, resolution=1024, text_batch=8):
    """Posterior latents and prompt embeddings (no classifier-free branch) of a training batch."""
    latents = []
    for row in rows:
        dist = pipe.vae.encode(load_image(row, resolution)[None].to(device)).latent_dist
        latents.append((dist.sample() - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor)
    prompts = [r['caption'] for r in rows]
    contexts, pools = [], []
    for i in range(0, len(prompts), text_batch):
        c, _, p, _ = pipe.encode_prompt(prompts[i:i + text_batch], None, None, device=torch.device(device),
                                        do_classifier_free_guidance=False, max_sequence_length=TEXT_MAX_LENGTH)
        contexts.append(c); pools.append(p)
    return torch.cat(latents), torch.cat(contexts), torch.cat(pools)


# ------------------------------------------------------------------------------------------------ sampling
def noise_for(benchmark, item_id, replica, seed, channels=16, latent_size=128):
    """Initial latent defined only by (benchmark, prompt id, replica, seed): identical for every model."""
    key = {'benchmark': benchmark, 'id': item_id, 'replica': replica, 'seed': seed}
    image_seed = int(hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16], 16) % (2 ** 63 - 1)
    gen = torch.Generator(device='cpu').manual_seed(image_seed)
    return torch.randn(1, channels, latent_size, latent_size, generator=gen, dtype=torch.float32)


@torch.no_grad()
def encode_prompt(pipe, prompt, device, negative_prompt=''):
    c, n, p, npool = pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt=negative_prompt,
                                        device=torch.device(device), num_images_per_prompt=1,
                                        do_classifier_free_guidance=True, max_sequence_length=TEXT_MAX_LENGTH)
    return dict(prompt_embeds=c, negative_prompt_embeds=n, pooled_prompt_embeds=p, negative_pooled_prompt_embeds=npool)


@torch.no_grad()
def sample_image(pipe, embeddings, noise, resolution=1024, steps=28, guidance=3.5, device='cuda'):
    """BF16-autocast denoising, then FP32 VAE decoding; returns an RGB uint8 array."""
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        latents = pipe(**embeddings, height=resolution, width=resolution, num_inference_steps=steps,
                       guidance_scale=guidance, latents=noise.clone().to(device), max_sequence_length=TEXT_MAX_LENGTH,
                       output_type='latent', return_dict=False)[0]
    if not torch.isfinite(latents).all():
        raise FloatingPointError('non-finite latents')
    with torch.autocast(torch.device(device).type, enabled=False):
        decoded = pipe.vae.decode(latents.float() / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor,
                                  return_dict=False)[0]
    return np.asarray(pipe.image_processor.postprocess(decoded, output_type='pil')[0])
