"""Teacher and TTT student construction for DeiT classifiers.

The student inherits every pretrained weight of the teacher. Only the TTT parameters
(inner model W1, W2, W3 and the depth-wise convolutions on queries and keys) are new.

Supported model kinds
  t5_tiny            GAP DeiT-Tiny teacher released with T5, student built from the T5 code;
                     any ArchTTT architecture string can be given with ``arch``
  deit_small[_nat5]  public DeiT-Small with class token, T5 or T5+ (neighborhood attention)
  deit_base[_nat5]   public DeiT-Base with class token, T5 or T5+
"""
import copy
import importlib.util
import math
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .nat import dense_qk, dense_av

T5_COMMIT = '06493e427422c32a29e69333c038f91f64062b38'
REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_TTT_KEYS = ('w1', 'w2', 'w3', 'q_conv2d.weight', 'q_conv2d.bias', 'k_conv2d.weight', 'k_conv2d.bias')


def t5_repo():
    """Path of the T5 code (git submodule third_party/Transformer-to-TTT, or $ET5_T5_REPO)."""
    return Path(os.environ.get('ET5_T5_REPO', REPO_ROOT / 'third_party' / 'Transformer-to-TTT'))


def load_t5_classifier():
    """Import T5/models.py of the T5 repository."""
    name = 'et5_t5_classifier'
    if name in sys.modules:
        return sys.modules[name]
    path = t5_repo() / 'T5' / 'models.py'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; run `git submodule update --init` or set ET5_T5_REPO')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


class SoftmaxAttention(nn.Module):
    """Standard DeiT attention that shares the projections of a T5 attention module."""

    def __init__(self, ttt_attention):
        super().__init__()
        self.num_heads = ttt_attention.num_heads
        self.scale = ttt_attention.scale
        self.qkv = copy.deepcopy(ttt_attention.qkv)
        self.proj = copy.deepcopy(ttt_attention.proj)
        self.attn_drop = copy.deepcopy(ttt_attention.attn_drop)
        self.proj_drop = copy.deepcopy(ttt_attention.proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        weights = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(-1))
        return self.proj_drop(self.proj((weights @ v).transpose(1, 2).reshape(b, n, c)))


def read_state(path, state_key='model'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint[state_key] if state_key in checkpoint else checkpoint
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f'{path} does not contain a tensor state dict under {state_key!r}')
    return {k.removeprefix('module.'): v for k, v in state.items()}


def _inventory(teacher, student, new_keys):
    state = student.state_dict()
    return dict(new_keys=sorted(new_keys),
                teacher_parameters=sum(p.numel() for p in teacher.parameters()),
                student_parameters=sum(p.numel() for p in student.parameters()),
                new_parameters=sum(state[k].numel() for k in new_keys))


def _check_inherited(teacher, student, new_keys):
    state = student.state_dict()
    for key, value in teacher.state_dict().items():
        if key not in new_keys and not torch.equal(value, state[key]):
            raise ValueError('inherited tensor changed: ' + key)


def build_t5_tiny(checkpoint, seed=0, state_key='model', arch=None):
    """GAP DeiT-Tiny teacher and its T5 student; ``arch`` replaces the T5 attention by ArchTTT(arch)."""
    t5 = load_t5_classifier()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        student = t5.T5_tiny()
    state = read_state(checkpoint, state_key)
    if 'cls_token' in state or state['pos_embed'].shape[1] != 196:
        raise ValueError('expected the 224px GAP DeiT-Tiny checkpoint without class token')
    teacher = copy.deepcopy(student)
    for block in teacher.blocks:
        block.attn = SoftmaxAttention(block.attn)
    teacher.load_state_dict(state, strict=True)
    missing = student.load_state_dict(state, strict=False)
    new_keys = {f'blocks.{i}.attn.{k}' for i in range(len(student.blocks)) for k in NEW_TTT_KEYS}
    if set(missing.missing_keys) != new_keys or missing.unexpected_keys:
        raise ValueError(f'unexpected inheritance mapping: {missing}')
    if arch is not None:
        from .ttt import convert
        new_keys = convert(student, arch, seed=seed)
    _check_inherited(teacher, student, new_keys)
    return teacher.eval(), student.eval(), _inventory(teacher, student, new_keys)


def _prefix_attention_class():
    base = load_t5_classifier().Attention

    class PrefixAttention(base):
        """T5 attention for models with a class token. The depth-wise convolution acts on the patch
        tokens and its bias is added to the class token; the class token takes part in key
        normalization and in the inner update."""

        def __init__(self, *args, prefix_tokens=1, **kwargs):
            super().__init__(*args, **kwargs)
            if prefix_tokens not in (0, 1):
                raise ValueError('only zero or one prefix token is supported')
            self.prefix_tokens = prefix_tokens

        def convolve(self, value, conv):
            b, h, n, d = value.shape
            p = self.prefix_tokens
            side = math.isqrt(n - p)
            if side * side != n - p:
                raise ValueError('patch tokens must form a square grid')
            flat = value.transpose(1, 2).reshape(b, n, h * d)
            spatial = flat[:, p:].transpose(1, 2).reshape(b, h * d, side, side)
            spatial = (spatial + conv(spatial)).flatten(2).transpose(1, 2)
            if p:
                spatial = torch.cat((flat[:, :p] + conv.bias.view(1, 1, -1), spatial), 1)
            return spatial.reshape(b, n, h, d).transpose(1, 2)

        def ttt_values(self, x):
            b, n, c = x.shape
            q, k, v = self.qkv(x).chunk(3, -1)
            q = q.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)
            k = F.instance_norm(k.transpose(1, 2).unsqueeze(-1), eps=1.)
            k = k.reshape(b, self.num_heads, c // self.num_heads, n).transpose(2, 3)
            v = v.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)
            q, k = self.convolve(q, self.q_conv2d), self.convolve(k, self.k_conv2d)
            g1, g2, g3 = self.gradient_silu_glu(k, v, self.w1, self.w2, self.w3)
            out = (F.silu(q @ (self.w1 - g1)) * (q @ (self.w2 - g2))) @ (self.w3 - g3)
            return out.transpose(1, 2).reshape(b, n, c)

        def forward(self, x):
            return self.proj_drop(self.proj(self.ttt_values(x)))

    class HybridAttention(PrefixAttention):
        """T5+: output = 1/2 TTT + 1/2 neighborhood attention on the shared q, k, v. The class token
        attends globally in the neighborhood branch."""

        def __init__(self, *args, nat_kernel=5, **kwargs):
            super().__init__(*args, **kwargs)
            if nat_kernel < 1 or nat_kernel % 2 != 1:
                raise ValueError('odd NAT kernel required')
            self.nat_kernel = nat_kernel

        def nat_values(self, x):
            b, n, c = x.shape
            p = self.prefix_tokens
            q, k, v = [z.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)
                       for z in self.qkv(x).chunk(3, -1)]
            side = math.isqrt(n - p)
            h, d = self.num_heads, c // self.num_heads
            grid = lambda z: z[:, :, p:].reshape(b, h, side, side, d)
            weights = self.attn_drop((dense_qk(grid(q), grid(k), self.nat_kernel) * self.scale).softmax(-1))
            patches = dense_av(weights, grid(v), self.nat_kernel).reshape(b, h, side * side, d)
            if p:
                prefix = self.attn_drop(((q[:, :, :p] @ k.transpose(-2, -1)) * self.scale).softmax(-1)) @ v
                patches = torch.cat((prefix, patches), 2)
            return patches.transpose(1, 2).reshape(b, n, c)

        def forward(self, x):
            return self.proj_drop(self.proj(.5 * self.ttt_values(x) + .5 * self.nat_values(x)))

    return PrefixAttention, HybridAttention


CLS_MODELS = {'deit_small': ('deit_small_patch16_224', 384), 'deit_base': ('deit_base_patch16_224', 768)}


def build_deit_cls(checkpoint, kind='deit_small', seed=0, state_key='model', nat_kernel=None):
    """Public DeiT with class token and its T5 (nat_kernel=None) or T5+ student."""
    import timm
    name, dim = CLS_MODELS[kind]
    state = read_state(checkpoint, state_key)
    if state['cls_token'].shape != (1, 1, dim) or state['pos_embed'].shape != (1, 197, dim):
        raise ValueError(f'expected the public non-distilled {name} checkpoint')
    PrefixAttention, HybridAttention = _prefix_attention_class()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        teacher = timm.create_model(name, pretrained=False).eval()
        teacher.load_state_dict(state, strict=True)
        student = copy.deepcopy(teacher)
        new_keys = set()
        for i, block in enumerate(student.blocks):
            old = block.attn
            new = PrefixAttention(dim, old.num_heads, qkv_bias=True, attn_drop=old.attn_drop.p, proj_drop=old.proj_drop.p)
            missing = new.load_state_dict(old.state_dict(), strict=False)
            if set(missing.missing_keys) != set(NEW_TTT_KEYS) or missing.unexpected_keys:
                raise ValueError('unexpected inheritance mapping')
            block.attn = new
            new_keys.update(f'blocks.{i}.attn.{k}' for k in NEW_TTT_KEYS)
    if nat_kernel is not None:
        for block in student.blocks:
            old = block.attn
            new = HybridAttention(dim, old.num_heads, qkv_bias=True, attn_drop=old.attn_drop.p,
                                  proj_drop=old.proj_drop.p, nat_kernel=nat_kernel, prefix_tokens=1)
            new.load_state_dict(old.state_dict(), strict=True)
            block.attn = new
    student.eval()
    _check_inherited(teacher, student, new_keys)
    return teacher, student, _inventory(teacher, student, new_keys)


def build_models(kind, checkpoint, seed=0, arch=None, state_key='model'):
    """Return (teacher, student, inventory) for a model kind (see module docstring)."""
    if kind == 't5_tiny':
        return build_t5_tiny(checkpoint, seed, state_key, arch=arch)
    m = re.fullmatch(r'(deit_small|deit_base)(?:_nat(\d+))?', kind)
    if not m:
        raise ValueError('unknown model kind: ' + kind)
    if arch is not None:
        raise ValueError('arch is only supported for t5_tiny')
    return build_deit_cls(checkpoint, m.group(1), seed, state_key, int(m.group(2)) if m.group(2) else None)
