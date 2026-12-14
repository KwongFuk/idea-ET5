"""CPU tests of the SD3.5-T5 conversion, the ET5 fit and LoRA on a tiny randomly initialized SD3 transformer."""
import copy
import math

import pytest
import torch
from torch.nn import functional as F

from et5 import sd35

diffusers = pytest.importorskip('diffusers')


def tiny_sd3(seed=5, dtype=torch.float32):
    torch.manual_seed(seed)
    model = diffusers.SD3Transformer2DModel(
        sample_size=4, patch_size=2, in_channels=2, num_layers=24, attention_head_dim=4, num_attention_heads=2,
        joint_attention_dim=12, caption_projection_dim=8, pooled_projection_dim=8, out_channels=2,
        pos_embed_max_size=4, qk_norm='rms_norm', dual_attention_layers=tuple(range(13)))
    return model.to(dtype).eval().requires_grad_(False)


def tiny_inputs(n, seed=11):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 2, 4, 4, generator=g), torch.rand(n, generator=g) * 1000,
            torch.randn(n, 5, 12, generator=g), torch.randn(n, 8, generator=g))


def inner_loss(key, value, w1, w2, scale):
    return scale / (2 * key.shape[-2]) * (F.silu(key @ w1) @ w2 - value).pow(2).sum()


def test_gradient_matches_autograd():
    torch.manual_seed(0)
    proc = sd35.TTTProcessor(2, 8, torch.empty(1, dtype=torch.float64))
    key, value = torch.randn(3, 2, 10, 8, dtype=torch.float64), torch.randn(3, 2, 10, 8, dtype=torch.float64)
    w1 = torch.randn(1, 2, 8, 8, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(1, 2, 8, 8, dtype=torch.float64, requires_grad=True)
    g1, g2 = proc.gradient(key, value, w1, w2)
    for i in range(3):   # one inner problem per sequence
        a1, a2 = torch.autograd.grad(inner_loss(key[i], value[i], w1, w2, proc.scale), (w1, w2))
        torch.testing.assert_close(g1[i:i + 1], a1)
        torch.testing.assert_close(g2[i:i + 1], a2)


def test_zero_inner_update_when_values_are_fitted():
    torch.manual_seed(1)
    proc = sd35.TTTProcessor(2, 4, torch.empty(1))
    key = torch.randn(2, 2, 9, 4)
    value = F.silu(key @ proc.w1) @ proc.w2   # inner model already reproduces the values
    g1, g2 = proc.gradient(key, value, proc.w1, proc.w2)
    assert g1.abs().max() < 1e-7 and g2.abs().max() < 1e-7


def reference_attention(attn, proc, h, c=None):
    """Independent implementation of the TTT module (autograd inner step)."""
    b, n_img, _ = h.shape
    H, d = proc.heads, proc.head_dim

    def split(x):
        return x.reshape(b, -1, H, d).transpose(1, 2)
    q, k, v = split(attn.to_q(h)), split(attn.to_k(h)), split(attn.to_v(h))
    q, k = attn.norm_q(q), attn.norm_k(k)
    if c is not None:
        cq, ck, cv = split(attn.add_q_proj(c)), split(attn.add_k_proj(c)), split(attn.add_v_proj(c))
        q, k, v = torch.cat([q, attn.norm_added_q(cq)], 2), torch.cat([k, attn.norm_added_k(ck)], 2), torch.cat([v, cv], 2)
    q = q * proc.qk_scale[..., 0] + proc.qk_offset[..., 0]
    k = k * proc.qk_scale[..., 1] + proc.qk_offset[..., 1]
    k = (k - k.mean(2, keepdim=True)) / torch.sqrt(k.var(2, unbiased=False, keepdim=True) + 1.)
    side = int(math.isqrt(n_img))

    def conv(x, layer):
        img = x[:, :, :n_img].permute(0, 1, 3, 2).reshape(b, H * d, side, side)
        img = (img + layer(img)).reshape(b, H, d, n_img).permute(0, 1, 3, 2)
        return torch.cat([img, x[:, :, n_img:]], 2)
    q, k = conv(q, proc.q_conv), conv(k, proc.k_conv)
    outs = []
    for i in range(b):   # one inner gradient step per sequence
        w1, w2 = proc.w1.detach().requires_grad_(True), proc.w2.detach().requires_grad_(True)
        with torch.enable_grad():
            g1, g2 = torch.autograd.grad(inner_loss(k[i], v[i], w1, w2, d ** -.5), (w1, w2))
        outs.append(F.silu(q[i:i + 1] @ (proc.w1 - g1)) @ (proc.w2 - g2))
    o = torch.cat(outs).transpose(1, 2).reshape(b, -1, H * d)
    image = attn.to_out[1](attn.to_out[0](o[:, :n_img]))
    if c is None:
        return image
    return image, (o[:, n_img:] if attn.context_pre_only else attn.to_add_out(o[:, n_img:]))


@pytest.mark.parametrize('name', ['transformer_blocks.3.attn2', 'transformer_blocks.20.attn', 'transformer_blocks.23.attn'])
def test_processor_matches_reference(name):
    model = tiny_sd3()
    sd35.convert_sd35(model, 0)
    attn = model.get_submodule(name)
    with torch.no_grad():   # non-trivial new tensors
        for p in attn.processor.parameters():
            p.add_(torch.randn_like(p) * .1)
    g = torch.Generator().manual_seed(3)
    h, c = torch.randn(2, 4, 8, generator=g), torch.randn(2, 5, 8, generator=g)
    with torch.no_grad():
        if name.endswith('attn2'):
            torch.testing.assert_close(attn(hidden_states=h), reference_attention(attn, attn.processor, h))
        else:
            out, ref = attn(hidden_states=h, encoder_hidden_states=c), reference_attention(attn, attn.processor, h, c)
            for a, b in zip(out, ref):
                torch.testing.assert_close(a, b)


def test_conversion_keeps_inherited_weights():
    teacher = tiny_sd3()
    student = copy.deepcopy(teacher)
    names = sd35.convert_sd35(student, 0)
    assert len(names) == 18 and names[:2] == ['transformer_blocks.0.attn2', 'transformer_blocks.1.attn2']
    assert names[-5:] == [f'transformer_blocks.{i}.attn' for i in range(19, 24)]
    tp = dict(teacher.named_parameters())
    for n, p in student.named_parameters():
        if '.processor.' not in n:
            assert torch.equal(p, tp[n]), n
    assert len(sd35.fitted_names(student)) == 326
    other = copy.deepcopy(teacher)
    sd35.convert_sd35(other, 0)
    for (n, a), (_, b) in zip(student.named_parameters(), other.named_parameters()):
        assert torch.equal(a, b), n   # conversion is deterministic in the seed


def test_fit_reduces_holdout_error():
    student = tiny_sd3(dtype=torch.bfloat16)
    teacher = copy.deepcopy(student).float()
    sd35.convert_sd35(student, 0)
    n = 8
    gen = torch.Generator().manual_seed(0)
    z, ctx, pooled = torch.randn(n, 2, 4, 4, generator=gen), torch.randn(n, 2, 5, 12, generator=gen), torch.randn(n, 2, 8, generator=gen)
    sigmas = torch.linspace(1, 0, 1001)[:-1]
    data, recs = sd35.calibration_inputs(z, ctx, pooled, sigmas, sigmas * 1000, gen)
    assert data['x'].shape[0] == 4 * n
    fitted, records = sd35.fit_et5(teacher, student, data, 24, 'cpu', steps=60, batch=8, grad_clip=1.0,
                                   modules=[0, 13, 17], log=lambda s: None)
    fitted_records = [r for r in records if 'loss_trace' in r]
    assert len(fitted_records) == 3
    for r in fitted_records:
        assert r['holdout_relerr'] < r['holdout_relerr_before'], r['module']
    before = {k: v.clone() for k, v in student.state_dict().items()}
    sd35.load_state(student, fitted, strict=False)
    changed = [k for k, v in student.state_dict().items() if not torch.equal(v, before[k])]
    assert changed and all(k in fitted for k in changed)


def test_lora_starts_at_the_converted_model():
    model = tiny_sd3()
    sd35.convert_sd35(model, 0)
    x, t, c, p = tiny_inputs(2)
    with torch.no_grad():
        y0 = model(hidden_states=x, timestep=t, encoder_hidden_states=c, pooled_projections=p, return_dict=False)[0]
    targets = sd35.inject_lora(model, 2)
    assert 'transformer_blocks.23.attn.add_q_proj' not in targets
    with torch.no_grad():
        y1 = model(hidden_states=x, timestep=t, encoder_hidden_states=c, pooled_projections=p, return_dict=False)[0]
    torch.testing.assert_close(y0, y1)
    trainable = [n for n, q in model.named_parameters() if q.requires_grad]
    assert all('.processor.' in n or '.lora_' in n for n in trainable)
    opt, params = sd35.lora_optimizer(model, 1e-3, 1e-4, (.9, .999), 1e-8)
    sched = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.)
    torch.manual_seed(0)
    model.train()
    losses = []
    for _ in range(3):
        xt, tt, target = sd35.flow_inputs(x, sched)
        losses.append(sd35.lora_step(model, opt, params, xt, tt, target, c, p, 1, 1.0))
    assert all(math.isfinite(v) for v in losses)
    assert any(float(q.abs().max()) > 0 for n, q in model.named_parameters() if n.endswith('lora_b'))


def test_noise_depends_only_on_image_identity():
    a = sd35.noise_for('geneval', '00001', 2, 3401, 16, 8)
    assert torch.equal(a, sd35.noise_for('geneval', '00001', 2, 3401, 16, 8))
    assert not torch.equal(a, sd35.noise_for('geneval', '00001', 3, 3401, 16, 8))
    assert not torch.equal(a, sd35.noise_for('dpg', '00001', 2, 3401, 16, 8))


def test_saved_tensors_rebuild_the_model(tmp_path):
    from safetensors.torch import save_file
    tiny_sd3(dtype=torch.bfloat16).save_pretrained(tmp_path / 'sd3' / 'transformer')
    model = sd35.load_transformer(str(tmp_path / 'sd3'))
    sd35.convert_sd35(model, 0)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in set(sd35.fitted_names(model)):
                p.add_(torch.randn_like(p) * .01)
    et5_state = {n: p.detach().float().contiguous() for n, p in model.named_parameters()
                 if n in set(sd35.fitted_names(model))}
    save_file(et5_state, str(tmp_path / 'et5.safetensors'))
    sd35.inject_lora(model, 2)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith('lora_b'):
                p.normal_()
    save_file(sd35.trainable_state(model), str(tmp_path / 'lora.safetensors'))
    rebuilt = sd35.build_student(str(tmp_path / 'sd3'), et5_weights=str(tmp_path / 'et5.safetensors'),
                                 lora_weights=str(tmp_path / 'lora.safetensors'), lora_rank=2)
    ref = dict(model.named_parameters())
    for n, p in rebuilt.named_parameters():
        assert torch.equal(p, ref[n]), n
