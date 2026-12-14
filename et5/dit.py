"""ET5 for DiT: DiT-XL/2 teacher, DiT5 student, layer-wise fit, fine-tuning and sampling.

The student is the TTT-converted DiT of T5 (``DiT5/models.py``, MixedAttention: 1/2 TTT after one
inner gradient step + 1/2 neighborhood attention, shared qkv / proj). It inherits every teacher
weight; the eight TTT tensors per block (w1, w2, qk_scale_ttt, qk_offset_ttt, q/k depth-wise conv)
are new and keep their random initialization from the T5 code.

ET5 fits each block's MixedAttention, through the inner update (exact autograd), to the teacher's
softmax attention output on the teacher's attention input X = modulate(norm1(h), shift, scale),
with loss ||out - y||^2 / ||y||^2. The adaLN gate multiplies the output and is not fitted.

  standard fit   cached calibration set (512 images x 2 timesteps x {class, null} label),
                 3,000 Adam steps per block, one block after the other
  streamed fit   every step draws fresh samples from a pool of VAE latent distributions;
                 one teacher forward gives the inputs / targets of all blocks, which are fitted
                 in the same step with independent losses
"""
import ast
import importlib.util
import json
import math
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from .nat import dense_av, dense_qk
from .vit import SoftmaxAttention, t5_repo

NEW_TTT = ('w1', 'w2', 'qk_scale_ttt', 'qk_offset_ttt',
           'q_conv2d.weight', 'q_conv2d.bias', 'k_conv2d.weight', 'k_conv2d.bias')
INHERITED_ATTN = ('qkv.weight', 'qkv.bias', 'proj.weight', 'proj.bias')
DEFAULT_SEED = 9300617          # construction seed of the student (random TTT initialization)
LATENT_SCALE = 0.18215
NULL_LABEL = 1000


# ----------------------------------------------------------------------------- T5 code
_MODULES = {}


def _natten_available():
    try:
        import natten.functional  # noqa: F401
        return True
    except Exception:
        return False


def load_dit5(nat='auto'):
    """Import ``DiT5/models.py`` of the T5 repository.

    nat='natten' uses the NATTEN kernels imported by the original file; nat='reference' strips the
    NATTEN imports and uses the dense PyTorch reference (``et5.nat``); 'auto' picks NATTEN when it
    can be imported.
    """
    if nat == 'auto':
        nat = 'natten' if _natten_available() else 'reference'
    if nat not in ('natten', 'reference'):
        raise ValueError(f'unknown NAT backend {nat!r}')
    if nat in _MODULES:
        return _MODULES[nat]
    path = t5_repo() / 'DiT5' / 'models.py'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; run `git submodule update --init` or set ET5_T5_REPO')
    name = f'et5_dit5_models_{nat}'
    if nat == 'natten':
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        source = path.read_text()
        body = [node for node in ast.parse(source).body if not _is_natten_import(node)]
        module = types.ModuleType(name)
        module.__file__ = str(path)
        module.na2d_qk, module.na2d_av = dense_qk, dense_av
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), module.__dict__)
    _MODULES[nat] = module
    return module


def _is_natten_import(node):
    if isinstance(node, ast.ImportFrom):
        return (node.module or '').startswith('natten')
    if isinstance(node, ast.Import):
        return any(alias.name.startswith('natten') for alias in node.names)
    return False


def create_diffusion(respacing=''):
    """DiT5 Gaussian diffusion (``create_diffusion`` of ``DiT5/diffusion``); '' = 1,000 training steps."""
    name = 'et5_dit5_diffusion'
    if name not in sys.modules:
        root = t5_repo() / 'DiT5' / 'diffusion'
        spec = importlib.util.spec_from_file_location(name, root / '__init__.py', submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].create_diffusion(timestep_respacing=respacing)


# ----------------------------------------------------------------------------- models
def latent_size(image_size=256):
    if image_size % 16:
        raise ValueError(f'image size {image_size} must be a multiple of 16')
    return image_size // 8


def read_dit_state(path):
    """Tensor state dict from a DiT checkpoint (flat, {'model': ...} or {'ema': ...})."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt and isinstance(ckpt['model'], dict):
        ckpt = ckpt['model']
    elif isinstance(ckpt, dict) and 'ema' in ckpt and isinstance(ckpt['ema'], dict):
        ckpt = ckpt['ema']
    if not all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        raise ValueError(f'{path} does not contain a tensor state dict')
    return {k.removeprefix('module.'): v for k, v in ckpt.items()}


def _construct(arch, image_size, seed, nat):
    module = load_dit5(nat)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if isinstance(arch, dict):
            return module.DiT(**arch)
        return module.DiT_models[arch](input_size=latent_size(image_size), num_classes=1000)


def build_teacher(state, arch='DiT-XL/2', image_size=256, seed=DEFAULT_SEED, nat='auto'):
    """Softmax DiT teacher: DiT5 structure with every MixedAttention replaced by softmax attention."""
    model = _construct(arch, image_size, seed, nat)
    for block in model.blocks:
        block.attn = SoftmaxAttention(block.attn)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def new_keys(model):
    return {f'blocks.{i}.attn.{s}' for i in range(len(model.blocks)) for s in NEW_TTT}


def build_student(state, arch='DiT-XL/2', image_size=256, seed=DEFAULT_SEED, nat='auto'):
    """DiT5 student with every teacher weight; the new TTT tensors keep the T5 random initialization
    drawn under ``seed``."""
    model = _construct(arch, image_size, seed, nat)
    res = model.load_state_dict(state, strict=False)
    if set(res.missing_keys) != new_keys(model) or res.unexpected_keys:
        raise ValueError(f'teacher state does not match the DiT5 student: {res}')
    return model


def load_student_state(model, path):
    """Load a saved student state ({'model': state_dict, ...} or a flat state dict), strictly."""
    obj = torch.load(path, map_location='cpu', weights_only=False)
    state = obj['model'] if isinstance(obj, dict) and isinstance(obj.get('model'), dict) else obj
    model.load_state_dict(state, strict=True)
    return model


def save_state(path, state, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save({'model': {k: v.detach().cpu() for k, v in state.items()}, 'config': config}, tmp)
    tmp.replace(path)


# ----------------------------------------------------------------------------- data
def center_crop(image, size=256):
    """ADM center crop (as in DiT / DiT5 train.py)."""
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.Resampling.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.Resampling.BICUBIC)
    arr = np.array(image)
    cy, cx = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return Image.fromarray(arr[cy:cy + size, cx:cx + size])


def read_image_list(path, root=None):
    """List of (image path, label).

    ``.json`` (list of records) and ``.jsonl`` files hold records with 'path' and 'label';
    ``.txt`` files hold one '<relative path> <label>' per line, resolved against ``root``.
    """
    path = Path(path)
    if path.suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix == '.json':
        rows = json.loads(path.read_text())
    else:
        rows = []
        for line in path.read_text().splitlines():
            if line.strip():
                rel, label = line.split()
                rows.append(dict(path=rel, label=int(label)))
    out = []
    for r in rows:
        p = Path(r['path'])
        if root is not None and not p.is_absolute():
            p = Path(root) / p
        out.append((str(p), int(r['label'])))
    return out


class ImageList(Dataset):
    """Images in [-1, 1] after the ADM center crop; optional horizontal flip.

    Items are (image, label, index, draw). The flip of draw d is decided by a generator seeded with
    seed + 1000003 * d, so data order and augmentation do not depend on worker processes.
    """

    def __init__(self, items, image_size=256, flip=False, seed=0):
        self.items, self.image_size, self.flip, self.seed = list(items), image_size, flip, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        index, draw = key if isinstance(key, tuple) else (key, key)
        path, label = self.items[index]
        with Image.open(path) as im:
            image = center_crop(im.convert('RGB'), self.image_size)
        if self.flip:
            g = torch.Generator().manual_seed(self.seed + 1000003 * draw)
            if torch.rand(1, generator=g) < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.)
        return x.sub_(0.5).div_(0.5), label, index, draw


def load_vae(name_or_path, device):
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(name_or_path).to(device).eval().requires_grad_(False)


@torch.no_grad()
def calibration_data(dataset, vae, device, fit_images=512, holdout_images=64, timesteps_per_image=2,
                     data_seed=20261116, latent_scale=LATENT_SCALE, batch=32, workers=4):
    """Calibration samples for the standard fit.

    fit_images + holdout_images images are drawn from ``dataset`` with ``data_seed``. Each image
    gives ``timesteps_per_image`` noisy latents (one uniform timestep in each of that many equal bins
    of [0, 999], fresh noise), each used with its class label and with the null label.
    Returns x, t, y, noise, records, number of fit samples.
    """
    nimg = fit_images + holdout_images
    order = np.random.default_rng(data_seed).permutation(len(dataset))[:nimg]
    gen = torch.Generator(device=device).manual_seed(data_seed + 1)
    trng = np.random.default_rng(data_seed + 2)
    diffusion = create_diffusion('')
    width = 1000 // timesteps_per_image
    xs, ts, ys, ns, recs = [], [], [], [], []
    loader = DataLoader(Subset(dataset, order.tolist()), batch_size=batch, num_workers=workers)
    k = 0
    for images, labels, _, _ in loader:
        lat = vae.encode(images.to(device)).latent_dist.sample(generator=gen) * latent_scale
        for j in range(len(lat)):
            split = 'fit' if k < fit_images else 'holdout'
            for b in range(timesteps_per_image):
                t = int(b * width + trng.integers(0, width))
                noise = torch.randn(lat[j:j + 1].shape, generator=gen, device=device)
                noisy = diffusion.q_sample(lat[j:j + 1], torch.tensor([t], device=device), noise=noise)
                for mode, y in (('conditional', int(labels[j])), ('null', NULL_LABEL)):
                    xs.append(noisy); ns.append(noise); ts.append(t); ys.append(y)
                    recs.append(dict(split=split, image=int(order[k]), timestep=t, conditioning=mode))
            k += 1
    nfit = sum(r['split'] == 'fit' for r in recs)
    return (torch.cat(xs), torch.tensor(ts, device=device), torch.tensor(ys, device=device),
            torch.cat(ns), recs, nfit)


@torch.no_grad()
def encode_pool(dataset, vae, device, batch=64, workers=6, log=print):
    """VAE latent distributions (mean, std) and labels of every image of ``dataset``, in order."""
    loader = DataLoader(dataset, batch_size=batch, num_workers=workers)
    means, stds, labels = [], [], []
    for k, (im, lab, _, _) in enumerate(loader):
        d = vae.encode(im.to(device)).latent_dist
        means.append(d.mean.float().cpu()); stds.append(d.std.float().cpu()); labels.append(lab)
        if k % 50 == 0:
            log(json.dumps(dict(pool_batches=k)))
    return dict(mean=torch.cat(means), std=torch.cat(stds), labels=torch.cat(labels))


# ----------------------------------------------------------------------------- ET5 fit
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def lr_at(t, steps, lr):
    """5% linear warmup, then cosine decay to 1% of ``lr``."""
    warm = max(1, steps // 20)
    return lr * min(1., (t + 1) / warm) * (.5 * (1 + math.cos(math.pi * t / steps)) * .99 + .01)


@torch.no_grad()
def batched(fn, *xs, bs=64):
    out = None
    for s in range(0, len(xs[0]), bs):
        o = fn(*(x[s:s + bs] for x in xs))
        if out is None:
            out = torch.empty((len(xs[0]),) + tuple(o.shape[1:]), dtype=o.dtype, device=o.device)
        out[s:s + len(o)] = o
    return out


@torch.no_grad()
def relerr(attn, X, Y, bs=64):
    num = den = 0.
    for s in range(0, len(X), bs):
        o, y = attn(X[s:s + bs]), Y[s:s + bs]
        num += (o - y).double().pow(2).sum().item(); den += y.double().pow(2).sum().item()
    return num / den


def fit_params(attn, scope='aa'):
    """Set requires_grad on one MixedAttention; return (new, inherited) parameter lists.
    scope 'aa': new TTT tensors + this block's qkv / proj; 'new': new TTT tensors only."""
    if scope not in ('aa', 'new'):
        raise ValueError(f'unknown scope {scope!r}')
    new, inh = [], []
    for n, p in attn.named_parameters():
        if n in NEW_TTT:
            p.requires_grad_(True); new.append(p)
        elif scope == 'aa' and n in INHERITED_ATTN:
            p.requires_grad_(True); inh.append(p)
        else:
            p.requires_grad_(False)
    return new, inh


def fit_attention(attn, X, Y, steps=3000, lr_new=1e-3, lr_inh=1e-4, batch=32, seed=0, scope='aa'):
    """Fit one MixedAttention to (X, Y) with Adam; minibatches drawn with replacement."""
    new, inh = fit_params(attn, scope)
    groups = [{'params': new, 'lr': lr_new, 'base': lr_new}]
    if inh:
        groups.append({'params': inh, 'lr': lr_inh, 'base': lr_inh})
    opt = torch.optim.Adam(groups)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    trace = []
    for t in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(t, steps, g['base'])
        idx = torch.randint(len(X), (batch,), generator=gen).to(X.device)
        y = Y[idx]
        loss = (attn(X[idx]) - y).pow(2).sum() / y.pow(2).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite fit loss at step {t}')
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if t % max(1, steps // 10) == 0 or t == steps - 1:
            trace.append((t, loss.item()))
    for p in attn.parameters():
        p.requires_grad_(False)
    return trace


def fit_standard(teacher, student, x, t, y, nfit, steps=3000, lr_new=1e-3, lr_inh=1e-4, batch=32,
                 scope='aa', layers=None, seed_base=1000, log=print):
    """Layer-wise teacher-forced fit on cached calibration samples (rows [0, nfit) fit, rest holdout).

    Block l is fitted with minibatch seed ``seed_base + l``; teacher activations are propagated
    through the teacher blocks. Returns per-block records.
    """
    student.eval().requires_grad_(False)
    fs, hs = slice(0, nfit), slice(nfit, len(x))
    with torch.no_grad():
        H = batched(lambda xx: teacher.x_embedder(xx) + teacher.pos_embed, x)
        C = batched(lambda tt, yy: teacher.t_embedder(tt) + teacher.y_embedder(yy, False), t, y)
    layers = range(len(student.blocks)) if layers is None else layers
    records = []
    for l, (tb, sb) in enumerate(zip(teacher.blocks, student.blocks)):
        with torch.no_grad():
            mod = batched(lambda c: tb.adaLN_modulation(c), C)
            sh, sc = mod.chunk(6, dim=1)[0], mod.chunk(6, dim=1)[1]
            X = batched(lambda h, s1, s2: modulate(tb.norm1(h), s1, s2), H, sh, sc)
            Y = batched(lambda xx: tb.attn(xx), X)
        has_holdout = nfit < len(x)
        rec = dict(layer=l)
        if has_holdout:
            rec['holdout_relerr_before'] = relerr(sb.attn, X[hs], Y[hs])
        if l in layers:
            tick = time.time()
            with torch.enable_grad():
                rec['loss_trace'] = fit_attention(sb.attn, X[fs], Y[fs], steps, lr_new, lr_inh, batch, seed_base + l, scope)
            rec['fit_seconds'] = time.time() - tick
        if has_holdout:
            rec['holdout_relerr'] = relerr(sb.attn, X[hs], Y[hs])
        del X, Y, mod
        with torch.no_grad():
            H = batched(lambda h, c: tb(h, c), H, C)
        records.append(rec)
        log(json.dumps({k: v for k, v in rec.items() if k != 'loss_trace'}))
    return records


@torch.no_grad()
def teacher_layers(teacher, x, t, y):
    """Teacher forward; per block attention input X_l and softmax attention output Y_l."""
    h = teacher.x_embedder(x) + teacher.pos_embed
    c = teacher.t_embedder(t) + teacher.y_embedder(y, False)
    Xs, Ys = [], []
    for b in teacher.blocks:
        sm, scm, gm, sp, scp, gp = b.adaLN_modulation(c).chunk(6, dim=1)
        X = modulate(b.norm1(h), sm, scm)
        Y = b.attn(X)
        h = h + gm.unsqueeze(1) * Y
        h = h + gp.unsqueeze(1) * b.mlp(modulate(b.norm2(h), sp, scp))
        Xs.append(X); Ys.append(Y)
    return Xs, Ys, h, c


@torch.no_grad()
def holdout_eval(teacher, student, x, t, y, bs=64):
    """Teacher-forced per-block relative error and end-to-end epsilon relative L2 on held-out samples."""
    L = len(student.blocks)
    num, den = np.zeros(L), np.zeros(L)
    e_num = e_den = 0.
    for s in range(0, len(x), bs):
        xx, tt, yy = x[s:s + bs], t[s:s + bs], y[s:s + bs]
        Xs, Ys, h, c = teacher_layers(teacher, xx, tt, yy)
        for l in range(L):
            num[l] += (student.blocks[l].attn(Xs[l]) - Ys[l]).double().pow(2).sum().item()
            den[l] += Ys[l].double().pow(2).sum().item()
        te = teacher.unpatchify(teacher.final_layer(h, c))[:, :4].double()
        se = student(xx, tt, yy)[:, :4].double()
        e_num += (se - te).pow(2).sum().item(); e_den += te.pow(2).sum().item()
    rel = num / np.maximum(den, 1e-300)
    return dict(per_layer=rel.tolist(), layer_mean=float(rel.mean()), layer_max=float(rel.max()),
                eps_rel_l2=math.sqrt(e_num / e_den))


def fit_streamed(teacher, student, pool, out_dir, steps=30000, lr_new=1e-3, lr_inh=1e-4, batch=32,
                 seed=20261125, grad_clip=0., latent_scale=LATENT_SCALE, snapshots=(3000, 12000, 30000),
                 save_every=1000, stop_after=None, config=None, holdout=None, log=print):
    """Streamed fit of all blocks (scope 'aa').

    Each step draws ``batch`` pool entries with replacement, samples latent = mean + std * N(0, 1),
    t ~ U{0..999} and fresh noise; the first half keeps its class label, the second half gets the
    null label. One teacher forward gives X_l / Y_l of every block; each block has its own loss and
    backward (inputs are detached, so blocks are independent) and one Adam step updates all blocks.
    The cosine horizon is ``steps``; snapshots are states of this run. ``grad_clip`` > 0 clips each
    block's gradient norm. Resumable from ``out_dir/fit_state_latest.pt``.
    Returns a dict with the training-loss log and snapshot paths.
    """
    device = pool['mean'].device
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config or {})
    student.eval().requires_grad_(False)
    new, inh = [], []
    for b in student.blocks:
        n_, i_ = fit_params(b.attn, 'aa')
        new += n_; inh += i_
    opt = torch.optim.Adam([dict(params=new, lr=lr_new, base=lr_new), dict(params=inh, lr=lr_inh, base=lr_inh)])
    gen = torch.Generator(device=device).manual_seed(seed)
    fitted_keys = [k for k in student.state_dict() if '.attn.' in k and k.split('.attn.', 1)[1] in NEW_TTT + INHERITED_ATTN]
    core = [steps, lr_new, lr_inh, batch, grad_clip, seed]
    step = 0
    ck = out_dir / 'fit_state_latest.pt'
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        if st['core'] != core:
            raise ValueError(f'resume state was written with different settings: {st["core"]} vs {core}')
        own = student.state_dict()
        with torch.no_grad():
            for k, v in st['fitted'].items():
                own[k].copy_(v)
        opt.load_state_dict(st['opt']); gen.set_state(st['gen']); step = st['step']
        log(json.dumps(dict(resumed_at=step)))
    attns = [b.attn for b in student.blocks]
    block_params = [[p for p in m.parameters() if p.requires_grad] for m in attns]
    pm, ps, pl = pool['mean'], pool['std'], pool['labels']
    diffusion = create_diffusion('')
    limit = min(steps, stop_after or steps)
    half, nl = batch // 2, len(attns)
    run_loss, run_n, tick = np.zeros(nl), 0, time.time()
    result = dict(train_loss=[], snapshots={}, evals={})

    def save_fit_state():
        sd = student.state_dict()
        tmp = Path(str(ck) + '.tmp')
        torch.save(dict(step=step, fitted={k: sd[k].detach().cpu().clone() for k in fitted_keys}, opt=opt.state_dict(),
                        gen=gen.get_state(), core=core), tmp)
        tmp.replace(ck)

    while step < limit:
        for g in opt.param_groups:
            g['lr'] = lr_at(step, steps, g['base'])
        idx = torch.randint(len(pm), (batch,), generator=gen, device=device)
        z = pm[idx] + ps[idx] * torch.randn(pm[idx].shape, generator=gen, device=device)
        z = z * latent_scale
        t = torch.randint(0, 1000, (batch,), generator=gen, device=device)
        noise = torch.randn(z.shape, generator=gen, device=device)
        x = diffusion.q_sample(z, t, noise=noise)
        y = pl[idx].clone(); y[half:] = NULL_LABEL
        Xs, Ys, _, _ = teacher_layers(teacher, x, t, y)
        opt.zero_grad(set_to_none=True)
        for l in range(nl):
            loss = (attns[l](Xs[l]) - Ys[l]).pow(2).sum() / Ys[l].pow(2).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite fit loss at step {step} block {l}')
            loss.backward(); run_loss[l] += loss.item()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(block_params[l], grad_clip)
        del Xs, Ys
        opt.step(); step += 1; run_n += 1
        if step % 500 == 0 or step == limit:
            mean = run_loss / run_n
            result['train_loss'].append(dict(step=step, mean_loss_per_block=mean.tolist()))
            log(json.dumps(dict(step=step, loss_mean=float(mean.mean()), loss_max=float(mean.max()),
                                s_per_step=round((time.time() - tick) / run_n, 4))))
            run_loss[:] = 0; run_n = 0; tick = time.time()
        if step in snapshots:
            path = out_dir / f'dit5_et5_step{step:06d}.pt'
            save_state(path, student.state_dict(), dict(config, fit='streamed', fit_step=step))
            result['snapshots'][step] = str(path)
            if holdout is not None:
                ev = holdout_eval(teacher, student, *holdout)
                result['evals'][step] = ev
                log(json.dumps(dict(eval_step=step, layer_mean=ev['layer_mean'], layer_max=ev['layer_max'],
                                    eps_rel_l2=ev['eps_rel_l2'])))
        if step % save_every == 0 or step == limit:
            save_fit_state()
    for p in student.parameters():
        p.requires_grad_(False)
    result['step'] = step
    return result


# ----------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """Frozen Linear plus rank-r updates B A (alpha / r = 1), one per output chunk (q, k, v for qkv).
    A starts orthonormal (rows), B at zero."""

    def __init__(self, base, rank, chunks=1):
        super().__init__()
        if base.out_features % chunks:
            raise ValueError('output features must split evenly into chunks')
        self.base = base
        self.base.weight.requires_grad_(False)
        out = base.out_features // chunks
        if not 0 < rank <= min(out, base.in_features):
            raise ValueError('invalid LoRA rank')
        w = base.weight
        self.a = nn.ParameterList()
        self.b = nn.ParameterList()
        for _ in range(chunks):
            basis = torch.randn(base.in_features, rank, device=w.device, dtype=w.dtype)
            self.a.append(nn.Parameter(torch.linalg.qr(basis, mode='reduced').Q.T.contiguous()))
            self.b.append(nn.Parameter(w.new_zeros(out, rank)))

    def forward(self, x):
        return self.base(x) + torch.cat([F.linear(F.linear(x, a), b) for a, b in zip(self.a, self.b)], dim=-1)

    @torch.no_grad()
    def merged_weight(self):
        chunks = self.base.weight.chunk(len(self.a), dim=0)
        return torch.cat([w + b @ a for w, a, b in zip(chunks, self.a, self.b)], dim=0)


def add_lora(model, rank=8, seed=991):
    """Wrap attn.qkv (3 chunks), attn.proj, mlp.fc1 and mlp.fc2 of every block with LoRA.
    Returns the names of the LoRA factors."""
    ref = next(model.parameters())
    devices = [ref.device.index] if ref.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for block in model.blocks:
            for parent, name, chunks in ((block.attn, 'qkv', 3), (block.attn, 'proj', 1),
                                         (block.mlp, 'fc1', 1), (block.mlp, 'fc2', 1)):
                setattr(parent, name, LoRALinear(getattr(parent, name), rank, chunks))
    factors = {id(p) for m in model.modules() if isinstance(m, LoRALinear) for p in [*m.a, *m.b]}
    return [n for n, p in model.named_parameters() if id(p) in factors]


@torch.no_grad()
def merged_state(model, params=None):
    """Plain DiT5 state dict on CPU (LoRA folded into the base weights). ``params`` overrides
    parameters by name (e.g. EMA values) before merging."""
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for n, v in (params or {}).items():
        sd[n] = v.detach().to(sd[n].device, sd[n].dtype).clone()
    lora = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    out = {}
    for k, v in sd.items():
        prefix = next((p for p in lora if k.startswith(p + '.')), None)
        if prefix is None:
            out[k] = v.cpu()
            continue
        rest = k[len(prefix) + 1:]
        if rest == 'base.weight':
            chunks = len([n for n in sd if n.startswith(prefix + '.a.')])
            parts = zip(v.chunk(chunks, dim=0), (sd[f'{prefix}.a.{i}'] for i in range(chunks)),
                        (sd[f'{prefix}.b.{i}'] for i in range(chunks)))
            out[prefix + '.weight'] = torch.cat([w + b @ a for w, a, b in parts], dim=0).cpu()
        elif rest == 'base.bias':
            out[prefix + '.bias'] = v.cpu()
    return out


# ----------------------------------------------------------------------------- fine-tuning
TTT_NEW_PREFIX = ('w1', 'w2', 'qk_scale_ttt', 'qk_offset_ttt', 'q_conv2d.', 'k_conv2d.')
DOUBLE_LR = ('attn.w1', 'attn.w2')   # DiT5 train.py: TTT-specific tensors get 2x the base LR


def configure_trainable(model, update='full', rank=8, lora_seed=991):
    """'full': every parameter except the fixed sin-cos pos_embed. 'lora': LoRA factors on the 72
    inherited Q/K/V/O + MLP matrices plus the new TTT tensors; everything else frozen.
    Returns the trainable parameter names."""
    if update == 'full':
        for n, p in model.named_parameters():
            p.requires_grad_(n != 'pos_embed')
    elif update == 'lora':
        factors = set(add_lora(model, rank, lora_seed))
        for n, p in model.named_parameters():
            ttt = '.attn.' in n and n.split('.attn.', 1)[1].startswith(TTT_NEW_PREFIX)
            p.requires_grad_(n in factors or ttt)
        if sum('.attn.' in n and n.split('.attn.', 1)[1].startswith(TTT_NEW_PREFIX)
               for n, _ in model.named_parameters()) != len(NEW_TTT) * len(model.blocks):
            raise ValueError('unexpected number of new TTT tensors')
    else:
        raise ValueError(f'unknown update {update!r}')
    return [n for n, p in model.named_parameters() if p.requires_grad]


def make_optimizer(model, lr=1e-4, new_lr_scale=2.0):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    new = [p for n, p in named if any(s in n for s in DOUBLE_LR)]
    old = [p for n, p in named if not any(s in n for s in DOUBLE_LR)]
    return torch.optim.AdamW([dict(params=new, lr=lr * new_lr_scale), dict(params=old, lr=lr)],
                             weight_decay=0., betas=(.9, .999), eps=1e-8, foreach=False)


class EpochBatches(Sampler):
    """Shuffled epochs without replacement (randperm(seed + epoch)), drop_last, starting at ``start``."""

    def __init__(self, length, batch, start, stop, seed=0):
        self.length, self.batch, self.start, self.stop, self.seed = length, batch, start, stop, seed
        self.per_epoch = length // batch
        if self.per_epoch < 1:
            raise ValueError('too few images for one batch')

    def __iter__(self):
        epoch = order = None
        for step in range(self.start, self.stop):
            e, b = divmod(step, self.per_epoch)
            if e != epoch:
                order = torch.randperm(self.length, generator=torch.Generator().manual_seed(self.seed + e)); epoch = e
            yield [(int(order[j]), e * self.per_epoch * self.batch + j) for j in range(b * self.batch, (b + 1) * self.batch)]

    def __len__(self):
        return self.stop - self.start


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def finetune(model, encode, dataset, out_dir, steps, batch=128, microbatch=16, lr=1e-4, new_lr_scale=2.0,
             ema_decay=0.9999, seed=0, milestones=(), workers=3, autocast=None, device='cpu', save_every=500,
             stop_after=None, config=None, log=print):
    """DiT5 training recipe on the student: diffusion loss, AdamW (wd 0, constant LR, w1/w2 at
    ``new_lr_scale`` x LR), EMA updated after every step, global batch ``batch`` accumulated over
    ``microbatch`` images. ``encode(images) -> latents``. Trainable parameters must be configured
    beforehand (``configure_trainable``). At each milestone the EMA and raw weights are exported as
    plain DiT5 states (LoRA merged). Resumes from ``out_dir/checkpoint-latest.pt``.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config or {})
    diffusion = create_diffusion('')
    opt = make_optimizer(model, lr, new_lr_scale)
    params = [p for p in model.parameters() if p.requires_grad]
    lora = any(isinstance(m, LoRALinear) for m in model.modules())
    ema = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad or not lora}
    seed_all(seed + 1729)
    step = 0
    ck = out_dir / 'checkpoint-latest.pt'
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        own = dict(model.named_parameters())
        with torch.no_grad():
            for n, v in st['model'].items():
                own[n].copy_(v)
            for n, v in st['ema'].items():
                ema[n].copy_(v)
        opt.load_state_dict(st['optimizer']); _restore_rng(st['rng']); step = st['step']
        log(json.dumps(dict(resumed_at=step)))
    limit = min(steps, stop_after if stop_after is not None else steps)
    milestones = sorted(set(milestones) | {steps})

    def save():
        tmp = Path(str(ck) + '.tmp')
        torch.save(dict(model={n: p.detach().cpu().clone() for n, p in model.named_parameters()},
                        ema={n: v.detach().cpu().clone() for n, v in ema.items()},
                        optimizer=opt.state_dict(), rng=_capture_rng(), step=step), tmp)
        tmp.replace(ck)

    def export(at):
        for kind in ('ema', 'raw'):
            path = out_dir / f'{kind}-{at:07d}.pt'
            if not path.exists():
                save_state(path, merged_state(model, ema if kind == 'ema' else None),
                           dict(config, step=at, weights=kind))

    for m in milestones:
        if m <= step:
            export(m)
    if step >= limit:
        return step
    loader = DataLoader(dataset, batch_sampler=EpochBatches(len(dataset), batch, step, limit, seed),
                        num_workers=workers, pin_memory=device == 'cuda',
                        generator=torch.Generator().manual_seed(seed + 817))

    def pred(x, tt, **kw):
        with (autocast() if autocast else torch.autocast('cpu', enabled=False)):
            return model(x, tt, **kw).float()

    tick, logged = time.time(), step
    for images, labels, _, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.no_grad():
            z = torch.cat([encode(x) for x in images.split(microbatch)])
        t = torch.randint(0, diffusion.num_timesteps, (len(z),), device=device)
        opt.zero_grad(set_to_none=True)
        value = 0.
        for lo in range(0, len(z), microbatch):
            sl = slice(lo, lo + microbatch)
            loss = diffusion.training_losses(pred, z[sl], t[sl], dict(y=labels[sl]))['loss'].mean() * len(z[sl]) / len(z)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite diffusion loss')
            loss.backward(); value += float(loss.detach())
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise FloatingPointError('missing or nonfinite gradient')
        opt.step()
        with torch.no_grad():
            own = dict(model.named_parameters())
            for n, v in ema.items():
                v.mul_(ema_decay).add_(own[n].detach().float(), alpha=1 - ema_decay)
        step += 1
        if step % 25 == 0 or step in (1, 2):
            log(json.dumps(dict(step=step, loss=value, s_per_step=round((time.time() - tick) / (step - logged), 3))))
            tick, logged = time.time(), step
        if step % save_every == 0 or step in milestones or step == limit:
            save()
        if step in milestones:
            export(step)
    return step


# ----------------------------------------------------------------------------- sampling
def balanced_labels(samples, seed):
    """``samples`` / 1000 copies of every class, permuted with ``seed``."""
    if samples % 1000:
        raise ValueError('balanced labels need a multiple of 1000 samples')
    return np.random.default_rng(seed).permutation(np.tile(np.arange(1000, dtype=np.int64), samples // 1000))


def group_layout(samples, group_size=16, sample_seed=9301431, label_seed=9301432):
    """Groups of ``group_size`` images; group i uses the generator seed sample_seed + i."""
    labels = balanced_labels(samples, label_seed)
    return [dict(index=i, start=s, count=min(group_size, samples - s), seed=sample_seed + i,
                 labels=labels[s:s + group_size].tolist()) for i, s in enumerate(range(0, samples, group_size))]


@torch.no_grad()
def sample_groups(model, diffusion, groups, device, cfg_scale=1.5, latent=32, state_path=None, checkpoint_every=10,
                  log=print):
    """Ancestral DDPM sampling with classifier-free guidance (DiT ``forward_with_cfg``, guidance on the
    first three latent channels), several groups in one batch. Each group has its own generator, so
    its initial noise and every per-step noise draw do not depend on how groups are batched.
    Returns one latent tensor per group."""
    gens, zs, ys = [], [], []
    for gr in groups:
        gen = torch.Generator(device=device).manual_seed(gr['seed'])
        zs.append(torch.randn(gr['count'], 4, latent, latent, generator=gen, device=device))
        ys.append(torch.as_tensor(gr['labels'], device=device)); gens.append(gen)
    counts = [gr['count'] for gr in groups]
    total = sum(counts)
    yall = torch.cat(ys)
    y2 = torch.cat([yall, torch.full_like(yall, NULL_LABEL)])
    img = torch.cat([torch.cat(zs)] * 2)
    steps = list(range(diffusion.num_timesteps))[::-1]
    start = 0
    if state_path is not None and Path(state_path).exists():
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['groups'] != [gr['index'] for gr in groups]:
            raise ValueError('sampling state belongs to other groups')
        img = st['img'].to(device)
        for gen, s in zip(gens, st['gens']):
            gen.set_state(s)
        start = st['next_pos']
        log(json.dumps(dict(resumed_at_step=start)))

    def prediction(x, t, **kw):
        v = model.forward_with_cfg(x, t, **kw)
        if not torch.isfinite(v).all():
            raise FloatingPointError('nonfinite prediction')
        return v

    kwargs = dict(y=y2, cfg_scale=cfg_scale)
    for pos in range(start, len(steps)):
        i = steps[pos]
        t = torch.full((2 * total,), i, dtype=torch.long, device=device)
        out = diffusion.p_mean_variance(prediction, img, t, clip_denoised=False, model_kwargs=kwargs)
        parts = [torch.randn(2 * c, 4, latent, latent, generator=gen, device=device) for gen, c in zip(gens, counts)]
        noise = torch.cat([p[:c] for p, c in zip(parts, counts)] + [p[c:] for p, c in zip(parts, counts)])
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        img = out['mean'] + nonzero * torch.exp(0.5 * out['log_variance']) * noise
        done = pos + 1
        if state_path is not None and done % checkpoint_every == 0 and done < len(steps):
            tmp = Path(str(state_path) + '.tmp')
            torch.save(dict(groups=[gr['index'] for gr in groups], img=img.cpu(), gens=[g.get_state() for g in gens],
                            next_pos=done), tmp)
            tmp.replace(state_path)
        if done % 25 == 0:
            log(json.dumps(dict(step=done, of=len(steps))))
    result = img[:total]
    if not torch.isfinite(result).all():
        raise FloatingPointError('nonfinite sampled latent')
    return list(result.split(counts))


def pixel_array(decoded):
    """uint8 HWC pixels as in DiT sample_ddp.py."""
    return torch.clamp(127.5 * decoded + 128.0, 0, 255).permute(0, 2, 3, 1).to('cpu', dtype=torch.uint8).numpy()


def set_determinism(threads=4, tf32=False):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
