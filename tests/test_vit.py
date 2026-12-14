"""CPU tests for the TTT attention, the student builder and the layer-wise fit.

Run with:  pytest tests/test_vit.py   (needs the T5 submodule)
"""
import copy

import pytest
import torch

from et5.calibrate import NEW, fit_layer, rel
from et5.ttt import ArchTTT, convert
from et5.vit import NEW_TTT_KEYS, build_t5_tiny, load_t5_classifier


@pytest.fixture(scope='module')
def teacher_ckpt(tmp_path_factory):
    torch.manual_seed(0)
    model = load_t5_classifier().T5_tiny()
    state = {k: v for k, v in model.state_dict().items() if k.split('attn.')[-1] not in NEW_TTT_KEYS}
    path = tmp_path_factory.mktemp('ckpt') / 'teacher.pth'
    torch.save({'model': state}, path)
    return path


def test_student_inherits_teacher(teacher_ckpt):
    teacher, student, inv = build_t5_tiny(teacher_ckpt, arch='swiglu-in-dwcqk')
    t, s = teacher.state_dict(), student.state_dict()
    assert all(torch.equal(v, s[k]) for k, v in t.items())
    assert set(inv['new_keys']) == {k for k in s if k not in t}


def test_arch_matches_t5_attention(teacher_ckpt):
    _, ref, _ = build_t5_tiny(teacher_ckpt)
    arch = copy.deepcopy(ref)
    convert(arch, 'swiglu-in-dwcqk')
    x = torch.randn(2, 3, 224, 224)
    torch.testing.assert_close(ref(x), arch(x), rtol=0, atol=1e-5)


@pytest.mark.parametrize('arch', ['swiglu-in-dwcqk-nat5', '2layer-in-dwcqk', 'lin-in-dwcqk+mse',
                                  'swiglu-rms-none+lepe7', 'swiglu-in-dwcqk+w3z'])
def test_variants_forward(arch):
    torch.manual_seed(0)
    from et5.ttt import parse_arch
    attn = ArchTTT(192, 3, **parse_arch(arch))
    assert attn(torch.randn(2, 196, 192)).shape == (2, 196, 192)


def test_gradient_paths_add_up():
    torch.manual_seed(0)
    attn = ArchTTT(64, 2).double()
    x, y = torch.randn(2, 16, 64, dtype=torch.float64), torch.randn(2, 16, 64, dtype=torch.float64)
    params = list(attn.parameters())

    def grads(first_order=False, path=None):
        attn.first_order, attn.grad_path = first_order, path
        g = torch.autograd.grad(rel(attn(x), y), params, allow_unused=True)
        return torch.cat([(gi if gi is not None else torch.zeros_like(p)).flatten() for gi, p in zip(g, params)])
    exact, direct = grads(), grads(first_order=True)
    hess, mixed = grads(path='hess') - direct, grads(path='mixed') - direct
    torch.testing.assert_close(exact, direct + hess + mixed)


def test_linearized_readout_is_first_order():
    torch.manual_seed(0)
    a = ArchTTT(64, 2).double()
    b = copy.deepcopy(a); b.flags = ('flin',)
    x = torch.randn(1, 16, 64, dtype=torch.float64)
    errs = []
    for scale in (1., .1):
        with torch.no_grad():
            a.qkv.weight.mul_(scale); b.qkv.weight.copy_(a.qkv.weight)
        errs.append((a(x) - b(x)).abs().max().item())
    assert errs[1] < errs[0] * 0.1


def test_fit_reduces_error(teacher_ckpt):
    teacher, student, _ = build_t5_tiny(teacher_ckpt, arch='swiglu-in-dwcqk')
    x = torch.randn(16, 196, 192)
    with torch.no_grad():
        y = teacher.blocks[0].attn(x)
        before = rel(student.blocks[0].attn(x), y).item()
    fit_layer(student.blocks[0], x, y, steps=50, batch=8)
    with torch.no_grad():
        after = rel(student.blocks[0].attn(x), y).item()
    assert after < before
    assert set(NEW) >= set(NEW_TTT_KEYS)
