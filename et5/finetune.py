"""End-to-end fine-tuning of a converted TTT classifier.

Recipe (T5 fine-tuning with logit distillation from the softmax teacher):
  * DeiT/T5 training augmentation (RandomResizedCrop, flip, RandAugment rand-m9-mstd0.5-inc1,
    color jitter 0.3, random erasing 0.25), repeated augmentation (3 repeats), Mixup 0.8 / CutMix 1.0
    with label smoothing 0.1 applied per group of ``mixup_batch_size`` images;
  * AdamW with two parameter groups: inherited teacher weights at the base LR and the new TTT
    parameters at ``ttt_lr_multiplier`` times the base LR; the base LR is ``lr_at_batch512 * batch / 512``;
  * per-step cosine schedule with linear warm-up over ``warmup_fraction`` of the run;
  * loss = cross-entropy on the mixed soft targets + kd_weight * T^2 * KL(teacher || student) on the
    same mixed images;
  * FP16 autocast with a GradScaler on CUDA; a step whose gradients overflow is skipped and the scale
    is reduced, a non-finite loss stops training;
  * one global batch is processed as micro-batches with gradient accumulation; the sampler reproduces
    the repeated-augmentation order of ``virtual_world_size`` data-parallel ranks on one device.

Augmentation randomness is a function of (data_seed, draw index) only, so a run is reproducible and
resumes exactly from its latest checkpoint.
"""
import copy
import inspect
import json
import math
import os
import random
import signal
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import Mixup, create_transform
from timm.data.mixup import mixup_target
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import datasets

from .data import eval_transform

SPLIT_SEED = 20260927        # per-class shuffle that holds out one training image per class
REPEATS = 3                  # repeated augmentation
DRAW_STRIDE = 1000003        # augmentation seed = data_seed + DRAW_STRIDE * draw
TRAIN_SEED_OFFSET = 1729     # global RNG at step 0 is seeded with seed + TRAIN_SEED_OFFSET
INHERITED_ATTN = ('attn.qkv.weight', 'attn.qkv.bias', 'attn.proj.weight', 'attn.proj.bias')
STATE_KEYS = ('model', 'arch', 'seed', 'data_seed', 'batch_size', 'microbatch_size', 'mixup_batch_size',
              'virtual_world_size', 'lr_at_batch512', 'ttt_lr_multiplier', 'warmup_fraction', 'warmup_lr',
              'min_lr', 'weight_decay', 'betas', 'adam_eps', 'kd_weight', 'kd_temperature', 'mixup',
              'cutmix', 'mixup_switch_prob', 'label_smoothing', 'precision', 'image_size', 'steps', 'init')


# ----------------------------------------------------------------------------- data

def train_records(root):
    """(path, label) pairs of an ImageFolder train directory in the training order.

    Classes are sorted; inside class ``label`` the sorted ``*.JPEG`` files are shuffled with
    ``random.Random(SPLIT_SEED + label)``; the first file is held out (development split) and the rest
    form the training list. Returns (train, held_out)."""
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    train, held_out = [], []
    for label, wnid in enumerate(classes):
        files = sorted((root / wnid).glob('*.JPEG'))
        random.Random(SPLIT_SEED + label).shuffle(files)
        held_out.append((str(files[0]), label))
        train.extend((str(p), label) for p in files[1:])
    return train, held_out


@contextmanager
def augmentation_rng(seed):
    """Seed python, numpy and torch for one sample and restore the global state afterwards."""
    saved = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed); np.random.seed(seed % 2 ** 32)
    torch.random.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(saved[0]); np.random.set_state(saved[1]); torch.set_rng_state(saved[2])


def train_transform(image_size=224):
    """DeiT/T5 training augmentation."""
    return create_transform(input_size=image_size, is_training=True, color_jitter=.3,
                            auto_augment='rand-m9-mstd0.5-inc1', interpolation='bicubic',
                            re_prob=.25, re_mode='pixel', re_count=1)


class TrainImages(Dataset):
    """Training images indexed by (index, draw); the augmentation of a draw is deterministic."""

    def __init__(self, records, data_seed, image_size=224):
        self.records, self.seed = records, data_seed
        self.transform = train_transform(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        index, draw = key
        path, label = self.records[index]
        with augmentation_rng(self.seed + DRAW_STRIDE * draw):
            with Image.open(path) as source:
                image = self.transform(source.convert('RGB'))
        return image, label


class RepeatedAugBatches(Sampler):
    """Repeated-augmentation sampler of ``world`` ranks, merged into one global batch per step.

    Each epoch shuffles all indices with ``seed + epoch``, repeats every index three times and keeps
    floor(N / 256) * 256 draws; rank r takes every ``world``-th draw starting at r. A global batch is the
    concatenation of the per-rank batches. Iteration starts at ``start_step`` for exact resume."""

    def __init__(self, length, batch_size, start_step, stop_step, seed=0, world=1):
        if world < 1 or batch_size % world:
            raise ValueError('global batch must split evenly over the virtual ranks')
        self.length, self.start_step, self.stop_step, self.seed = length, start_step, stop_step, seed
        self.world, self.local_batch = world, batch_size // world
        self.selected = (length // 256) * 256
        self.steps_per_epoch = (self.selected // world) // self.local_batch
        if self.steps_per_epoch < 1:
            raise ValueError('not enough training images for one batch')

    def __iter__(self):
        cached, order = None, None
        for step in range(self.start_step, self.stop_step):
            epoch, batch = divmod(step, self.steps_per_epoch)
            if cached != epoch:
                order = torch.randperm(self.length, generator=torch.Generator().manual_seed(self.seed + epoch))
                cached = epoch
            start = batch * self.local_batch
            draws = [j * self.world + rank for rank in range(self.world) for j in range(start, start + self.local_batch)]
            yield [(int(order[j // REPEATS]), epoch * self.selected + j) for j in draws]

    def __len__(self):
        return self.stop_step - self.start_step


def val_loader(root, batch=64, workers=8, image_size=224, crop_pct=.875, pin_memory=False):
    """ImageNet validation images with the DeiT evaluation transform."""
    data = datasets.ImageFolder(root, eval_transform(image_size, crop_pct))
    return DataLoader(data, batch_size=batch, num_workers=workers, pin_memory=pin_memory)


_MIXUP_DEVICE_ARG = 'device' in inspect.signature(mixup_target).parameters


class BatchMixup(Mixup):
    """timm batch-mode Mixup/CutMix that keeps the targets on their device."""

    def __call__(self, images, target):
        assert self.mode == 'batch' and len(images) % 2 == 0
        lam = self._mix_batch(images)
        extra = dict(device=target.device) if _MIXUP_DEVICE_ARG else {}
        return images, mixup_target(target, self.num_classes, lam, self.label_smoothing, **extra)


def make_mixup(cfg, num_classes=1000):
    return BatchMixup(mixup_alpha=cfg['mixup'], cutmix_alpha=cfg['cutmix'], prob=1., switch_prob=cfg['mixup_switch_prob'],
                      mode='batch', label_smoothing=cfg['label_smoothing'], num_classes=num_classes)


# ----------------------------------------------------------------------------- optimization

def peak_lr(cfg):
    return cfg['lr_at_batch512'] * cfg['batch_size'] / 512


def learning_rates(cfg, step):
    """[base LR, TTT LR] for the update with index ``step``: linear warm-up then cosine to min_lr."""
    peaks = [peak_lr(cfg), peak_lr(cfg) * cfg['ttt_lr_multiplier']]
    horizon = cfg['steps']
    warmup = horizon * cfg['warmup_fraction']
    if step < warmup:
        return [cfg['warmup_lr'] + (p - cfg['warmup_lr']) * step / warmup for p in peaks]
    return [cfg['min_lr'] + .5 * (p - cfg['min_lr']) * (1 + math.cos(math.pi * min(step, horizon) / horizon)) for p in peaks]


def make_optimizer(model, new_keys, cfg):
    """AdamW over all parameters; group 0 = inherited weights, group 1 = new TTT parameters."""
    groups = []
    for is_new in (False, True):
        names = [n for n, _ in model.named_parameters() if (n in new_keys) == is_new]
        params = [p for n, p in model.named_parameters() if (n in new_keys) == is_new]
        groups.append(dict(params=params, names=names, weight_decay=cfg['weight_decay'],
                           lr=peak_lr(cfg) * (cfg['ttt_lr_multiplier'] if is_new else 1.)))
    for p in model.parameters():
        p.requires_grad_(True)
    return torch.optim.AdamW(groups, betas=tuple(cfg['betas']), eps=cfg['adam_eps'], foreach=False)


def autocast(cfg, device):
    if device == 'cuda' and cfg['precision'] == 'fp16':
        return torch.autocast('cuda', dtype=torch.float16)
    return nullcontext()


def train_step(model, teacher, optimizer, scaler, images, targets, cfg, device):
    """One optimizer update on a global batch of mixed images and soft targets.

    Returns (loss, cross_entropy, distillation, skipped)."""
    micro = cfg['microbatch_size']
    n = len(images)
    w, t = float(cfg['kd_weight']), float(cfg['kd_temperature'])
    optimizer.zero_grad(set_to_none=True)
    total = total_ce = total_kd = 0.
    for start in range(0, n, micro):
        x, y = images[start:start + micro], targets[start:start + micro]
        with autocast(cfg, device):
            logits = model(x)
            ce = -(y * F.log_softmax(logits.float(), dim=-1)).sum() / n
            with torch.no_grad():
                reference = teacher(x).float()
            soft = F.softmax(reference / t, dim=-1)
            divergence = (soft * (F.log_softmax(reference / t, dim=-1) - F.log_softmax(logits.float() / t, dim=-1))).sum()
            kd = w * t ** 2 * divergence / n
            loss = ce + kd
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        scaler.scale(loss).backward()
        total += float(loss.detach()); total_ce += float(ce.detach()); total_kd += float(kd.detach())
    scaler.unscale_(optimizer)
    finite = all(bool(torch.isfinite(p.grad).all()) for g in optimizer.param_groups for p in g['params'] if p.grad is not None)
    if not finite and not scaler.is_enabled():
        raise FloatingPointError('non-finite gradient')
    scaler.step(optimizer)       # skipped by the scaler when the gradients overflowed
    scaler.update()
    return total, total_ce, total_kd, not finite


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    """Top-1 / top-5 accuracy (%) of the raw model."""
    was_training = model.training
    model.eval()
    correct1 = correct5 = count = 0
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with autocast(cfg, device):
                out = model(images)
            if not torch.isfinite(out).all():
                raise FloatingPointError('non-finite evaluation logits')
            top = out.topk(5, dim=1).indices
            correct1 += int((top[:, 0] == labels).sum()); correct5 += int((top == labels[:, None]).any(1).sum())
            count += len(labels)
    finally:
        model.train(was_training)
    return dict(samples=count, top1=100 * correct1 / count, top5=100 * correct5 / count)


# ----------------------------------------------------------------------------- state

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_determinism():
    """Deterministic kernels, no TF32, single intra-op thread."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with tmp.open('wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_init(student, new_keys, path):
    """Load an ET5 checkpoint (from scripts/convert_vit.py) into the student.

    Only the new TTT parameters and the attention qkv/proj weights may differ from the teacher."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    reference = student.state_dict()
    if set(state) != set(reference):
        raise ValueError(f'{path}: parameter names do not match the student (wrong --model/--arch?)')
    for key, value in state.items():
        if value.shape != reference[key].shape or not torch.isfinite(value).all():
            raise ValueError(f'{path}: invalid tensor {key}')
        if key not in new_keys and not key.endswith(INHERITED_ATTN) and not torch.equal(value, reference[key]):
            raise ValueError(f'{path}: inherited tensor {key} differs from the teacher')
    student.load_state_dict(state, strict=True)
    return ckpt.get('config', {})


# ----------------------------------------------------------------------------- training loop

def finetune(cfg, teacher, student, new_keys, train_set, output, device='cuda', val=None, stop_after=None,
             log=print):
    """Fine-tune ``student`` in place. ``cfg['steps']`` must be set; returns the final evaluation (or None).

    Writes ``latest.pt`` (resume state, every ``save_every`` updates and on SIGTERM/SIGUSR1) and
    ``final.pt`` (weights) in ``output``; ``latest.pt`` is removed once ``final.pt`` exists."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    micro, mix = cfg['microbatch_size'], cfg['mixup_batch_size']
    if cfg['batch_size'] % micro or cfg['batch_size'] % mix or mix % 2:
        raise ValueError('batch_size must be divisible by microbatch_size and by an even mixup_batch_size')
    teacher = teacher.to(device).eval().requires_grad_(False)
    student.to(device).train()
    optimizer = make_optimizer(student, new_keys, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda' and cfg['precision'] == 'fp16')
    mixup = make_mixup(cfg)
    contract = {k: cfg[k] for k in STATE_KEYS if k in cfg}
    step, skipped = 0, 0
    seed_all(cfg['seed'] + TRAIN_SEED_OFFSET)
    latest = output / 'latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['contract'] != contract:
            raise ValueError(f'{latest} was written with a different configuration')
        student.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler']); restore_rng(state['rng'])
        step, skipped = state['step'], state['skipped']
        log(json.dumps({'event': 'resume', 'step': step}))

    def save():
        atomic_save(dict(model=student.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         rng=capture_rng(), step=step, skipped=skipped, contract=contract), latest)

    stop = [False]
    def on_signal(signum, frame):
        stop[0] = True
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, on_signal)

    limit = cfg['steps'] if stop_after is None else min(cfg['steps'], stop_after)
    sampler = RepeatedAugBatches(len(train_set), cfg['batch_size'], step, limit, cfg['data_seed'], cfg['virtual_world_size'])
    workers = cfg.get('workers', 0)
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=workers, pin_memory=device == 'cuda',
                        generator=torch.Generator().manual_seed(0), **({'prefetch_factor': 1} if workers else {}))
    eval_every = cfg.get('eval_every') or 0
    started = time.perf_counter()
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        soft = [mixup(images[i:i + mix], targets[i:i + mix])[1] for i in range(0, len(images), mix)]
        targets = torch.cat(soft)
        lrs = learning_rates(cfg, step)
        for group, lr in zip(optimizer.param_groups, lrs):
            group['lr'] = lr
        loss, ce, kd, was_skipped = train_step(student, teacher, optimizer, scaler, images, targets, cfg, device)
        step += 1; skipped += int(was_skipped)
        if step % cfg.get('log_every', 10) == 0 or step == limit:
            log(json.dumps({'event': 'train', 'step': step, 'loss': loss, 'ce': ce, 'kd': kd, 'lr': lrs,
                            'skipped': skipped, 'seconds': round(time.perf_counter() - started, 1)}))
        if val is not None and eval_every and step % eval_every == 0 and step < cfg['steps']:
            log(json.dumps({'event': 'eval', 'step': step, **evaluate(student, val, cfg, device)}))
        if step % cfg['save_every'] == 0 or stop[0]:
            save()
        if stop[0]:
            log(json.dumps({'event': 'interrupted', 'step': step}))
            return None
    if step < cfg['steps']:
        save()
        return None
    result = evaluate(student, val, cfg, device) if val is not None else None
    atomic_save(dict(model=student.state_dict(), config=copy.deepcopy(cfg), step=step, skipped=skipped,
                     evaluation=result), output / 'final.pt')
    latest.unlink(missing_ok=True)
    if result is not None:
        log(json.dumps({'event': 'final', 'step': step, **result}))
    return result
