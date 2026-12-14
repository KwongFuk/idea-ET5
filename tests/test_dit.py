"""CPU tests for the DiT part of ET5 (tiny DiT5 models, dense NAT reference).

    python tests/test_dit.py            # or: python -m pytest tests/test_dit.py

The parity tests compare against an earlier implementation of the same algorithms. They run only
when ET5_REFERENCE_SRC points to that source tree; the reference code is executed in a subprocess.
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TINY = dict(input_size=12, patch_size=2, in_channels=4, hidden_size=24, depth=2, num_heads=3, num_classes=1000)
PARITY_ARCH, PARITY_IMAGE = 'DiT-S/2', 96          # 6 x 6 tokens, smallest named DiT5 model


def _release():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from et5 import dit
    return dit


def _teacher_state(dit, arch, image_size=256, seed=0):
    """Random softmax-DiT state with nonzero adaLN / output layers (a stand-in for a trained teacher)."""
    model = dit._construct(arch, image_size, seed, 'reference')
    for b in model.blocks:
        b.attn = dit.SoftmaxAttention(b.attn)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n != 'pos_embed':
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    return {k: v.clone() for k, v in model.state_dict().items()}


def _inputs(n, latent, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, latent, latent, generator=g)
    t = torch.randint(0, 1000, (n,), generator=g)
    y = torch.randint(0, 1000, (n,), generator=g)
    y[1::2] = 1000
    return x, t, y


# ----------------------------------------------------------------------------- basic checks
def test_student_inherits_teacher():
    dit = _release()
    state = _teacher_state(dit, TINY)
    teacher = dit.build_teacher(state, TINY, nat='reference')
    student = dit.build_student(state, TINY, nat='reference')
    sd = student.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in state.items())
    assert set(sd) - set(state) == dit.new_keys(student)
    # softmax attention on the student's own projections recovers the teacher exactly
    swap = copy.deepcopy(student)
    for b in swap.blocks:
        b.attn = dit.SoftmaxAttention(b.attn)
    x, t, y = _inputs(4, 12)
    with torch.no_grad():
        assert torch.equal(swap.eval()(x, t, y), teacher(x, t, y))
        assert torch.isfinite(student.eval()(x, t, y)).all()
    # the random TTT initialization depends only on the construction seed
    again = dit.build_student(state, TINY, nat='reference')
    assert all(torch.equal(v, again.state_dict()[k]) for k, v in sd.items())


def test_fit_reduces_holdout_error():
    dit = _release()
    torch.manual_seed(0)
    state = _teacher_state(dit, TINY)
    teacher = dit.build_teacher(state, TINY, nat='reference')
    student = dit.build_student(state, TINY, nat='reference')
    init = {k: v.clone() for k, v in student.state_dict().items()}
    x, t, y = _inputs(48, 12)
    recs = dit.fit_standard(teacher, student, x, t, y, nfit=32, steps=30, batch=8, log=lambda s: None)
    for r in recs:
        assert r['holdout_relerr'] < r['holdout_relerr_before'], r
    changed = [k for k, v in student.state_dict().items() if not torch.equal(v, init[k])]
    allowed = tuple(f'.attn.{s}' for s in dit.NEW_TTT + dit.INHERITED_ATTN)
    assert changed and all(k.endswith(allowed) for k in changed)


def test_streamed_fit_resume():
    dit = _release()
    state = _teacher_state(dit, TINY)
    teacher = dit.build_teacher(state, TINY, nat='reference')
    g = torch.Generator().manual_seed(5)
    pool = dict(mean=torch.randn(16, 4, 12, 12, generator=g),
                std=torch.rand(16, 4, 12, 12, generator=g) * 0.1,
                labels=torch.randint(0, 1000, (16,), generator=g))
    kw = dict(steps=6, batch=4, snapshots=(6,), save_every=1, log=lambda s: None)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        s1 = dit.build_student(state, TINY, nat='reference')
        dit.fit_streamed(teacher, s1, pool, a, **kw)
        s2 = dit.build_student(state, TINY, nat='reference')
        dit.fit_streamed(teacher, s2, pool, b, stop_after=3, **kw)
        s3 = dit.build_student(state, TINY, nat='reference')
        dit.fit_streamed(teacher, s3, pool, b, **kw)
        for k, v in s1.state_dict().items():
            assert torch.equal(v, s3.state_dict()[k]), k
        saved = torch.load(Path(a) / 'dit5_et5_step000006.pt', weights_only=False)
        assert set(saved) == {'model', 'config'}


def test_lora_merge():
    dit = _release()
    state = _teacher_state(dit, TINY)
    model = dit.build_student(state, TINY, nat='reference').eval()
    x, t, y = _inputs(2, 12)
    x = x
    with torch.no_grad():
        ref = model(x, t, y)
    names = dit.configure_trainable(model, 'lora', rank=4)
    with torch.no_grad():
        assert torch.equal(model(x, t, y), ref)              # B = 0: identical function at start
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
        out = model(x, t, y)
    plain = dit.build_student(state, TINY, nat='reference').eval()
    plain.load_state_dict(dit.merged_state(model), strict=True)
    with torch.no_grad():
        assert torch.allclose(plain(x, t, y), out, atol=1e-5)
    assert sum('.attn.' in n and not ('.a.' in n or '.b.' in n) for n in names) == 8 * len(model.blocks)


# ----------------------------------------------------------------------------- parity with the reference
FIT_STEPS, FIT_BATCH, NFIT = 6, 8, 24
STREAM_STEPS, STREAM_BATCH = 8, 8
GROUPS = [dict(index=0, start=0, count=3, seed=5, labels=[1, 2, 3]), dict(index=1, start=3, count=2, seed=6, labels=[7, 999])]
FT = dict(batch=8, microbatch=4, optimizer_steps=3, epochs=1, milestones=[2, 3], lora_rank=8, seed=0, workers=0,
          ema_decay=0.9999, recovery_interval=500, learning_rate=1e-4, new_lr_scale=2.0, pretrained_lr_scale=1.0,
          sparse_checkpoints=True)


class LatentData(torch.utils.data.Dataset):
    """Items (latent, label, index, draw) from a saved tensor file (encode = identity)."""

    def __init__(self, path):
        d = torch.load(path, weights_only=False)
        self.z, self.labels = d['z'], d['labels']

    def __len__(self):
        return len(self.z)

    def __getitem__(self, key):
        index, draw = key if isinstance(key, tuple) else (key, key)
        return self.z[index], int(self.labels[index]), index, draw


def _make_parity_inputs(tmp):
    dit = _release()
    state = _teacher_state(dit, PARITY_ARCH, PARITY_IMAGE)
    ckpt = Path(tmp) / 'teacher.pt'
    torch.save(state, ckpt)
    x, t, y = _inputs(32, 12)
    g = torch.Generator().manual_seed(11)
    pool = dict(mean=torch.randn(20, 4, 12, 12, generator=g),
                std=torch.rand(20, 4, 12, 12, generator=g) * 0.2,
                labels=torch.randint(0, 1000, (20,), generator=g))
    ft = dict(z=torch.randn(32, 4, 12, 12, generator=g), labels=torch.randint(0, 1000, (32,), generator=g))
    torch.save(dict(x=x, t=t, y=y), Path(tmp) / 'calib.pt')
    torch.save(pool, Path(tmp) / 'pool.pt')
    torch.save(ft, Path(tmp) / 'ft.pt')
    return state


def _fake_natten(qk, av):
    import types
    natten = types.ModuleType('natten')
    functional = types.ModuleType('natten.functional')
    functional.na2d_qk, functional.na2d_av = qk, av
    natten.functional = functional
    natten.NeighborhoodAttention2D = object
    sys.modules['natten'], sys.modules['natten.functional'] = natten, functional


def reference_main(tmp):
    """Run the reference implementation (imported from ET5_REFERENCE_SRC) and save its results."""
    tmp = Path(tmp)
    torch.set_num_threads(1)
    from et5.nat_reference import dense_qk, dense_av
    _fake_natten(dense_qk, dense_av)
    from et5.gdn_dit_run import build_teacher, build_t5
    from et5.dit_training import native_diffusion
    from et5 import dit_full_ft
    from et5.io import sha256_file
    from scripts.et5_dit_zero import batched, fit_attn, modulate
    from scripts.et5_dit_fit2 import teacher_layers, lr_at, NEW, INH
    cfg = dict(checkpoint=str(tmp / 'teacher.pt'), checkpoint_sha256=sha256_file(tmp / 'teacher.pt'), teacher_state_key='flat',
               model=PARITY_ARCH, seed=9300617, image_size=PARITY_IMAGE)
    out = {}
    student0 = build_t5(cfg)
    out['init'] = {k: v.clone() for k, v in student0.state_dict().items()}
    teacher = build_teacher(cfg)

    # standard fit: the per-block loop of the reference fit script
    student = copy.deepcopy(student0).eval().requires_grad_(False)
    d = torch.load(tmp / 'calib.pt', weights_only=False)
    x, t, y = d['x'], d['t'], d['y']
    fs = slice(0, NFIT)
    with torch.no_grad():
        H = batched(lambda xx: teacher.x_embedder(xx) + teacher.pos_embed, x)
        C = batched(lambda tt, yy: teacher.t_embedder(tt) + teacher.y_embedder(yy, False), t, y)
    for l, (tb, sb) in enumerate(zip(teacher.blocks, student.blocks)):
        with torch.no_grad():
            mod = batched(lambda c: tb.adaLN_modulation(c), C)
            sh, sc = mod.chunk(6, dim=1)[0], mod.chunk(6, dim=1)[1]
            X = batched(lambda h, s1, s2: modulate(tb.norm1(h), s1, s2), H, sh, sc)
            Y = batched(lambda xx: tb.attn(xx), X)
        with torch.enable_grad():
            fit_attn(sb.attn, X[fs], Y[fs], 'aa', FIT_STEPS, 1e-3, 1e-4, FIT_BATCH, 1000 + l)
        with torch.no_grad():
            H = batched(lambda h, c: tb(h, c), H, C)
    out['standard'] = {k: v.clone() for k, v in student.state_dict().items()}

    # streamed fit: the training loop of the reference streamed-fit script
    student = copy.deepcopy(student0).eval().requires_grad_(False)
    pool = torch.load(tmp / 'pool.pt', weights_only=False)
    pm, ps, pl = pool['mean'], pool['std'], pool['labels']
    new, inh = [], []
    for b in student.blocks:
        for n, p in b.attn.named_parameters():
            if n in NEW:
                p.requires_grad_(True); new.append(p)
            elif n in INH:
                p.requires_grad_(True); inh.append(p)
    opt = torch.optim.Adam([dict(params=new, lr=1e-3, base=1e-3), dict(params=inh, lr=1e-4, base=1e-4)])
    gen = torch.Generator(device='cpu').manual_seed(20261125)
    attns = [b.attn for b in student.blocks]
    diff = native_diffusion()
    B, half = STREAM_BATCH, STREAM_BATCH // 2
    for step in range(STREAM_STEPS):
        for g in opt.param_groups:
            g['lr'] = lr_at(step, STREAM_STEPS, g['base'])
        idx = torch.randint(len(pm), (B,), generator=gen, device='cpu')
        z = pm[idx] + ps[idx] * torch.randn(pm[idx].shape, generator=gen, device='cpu')
        z = z * 0.18215
        tt = torch.randint(0, 1000, (B,), generator=gen, device='cpu')
        noise = torch.randn(z.shape, generator=gen, device='cpu')
        xx = diff.q_sample(z, tt, noise=noise)
        yy = pl[idx].clone(); yy[half:] = 1000
        Xs, Ys, _, _ = teacher_layers(teacher, xx, tt, yy)
        opt.zero_grad(set_to_none=True)
        for l in range(len(attns)):
            loss = (attns[l](Xs[l]) - Ys[l]).pow(2).sum() / Ys[l].pow(2).sum()
            loss.backward()
        opt.step()
    out['streamed'] = {k: v.detach().clone() for k, v in student.state_dict().items()}

    # sampling: grouped DDPM with classifier-free guidance
    from et5.gdn_dit_run import sample_groups
    from et5.dit_sample import sampling_diffusion
    lat, _, _ = sample_groups(student0.eval(), sampling_diffusion(10), GROUPS,
                              dict(image_size=PARITY_IMAGE, cfg_scale=1.5, checkpoint_every=10), 'cpu', log=lambda s: None)
    out['sample'] = {f'group{i}': v for i, v in enumerate(lat)}

    # fine-tuning (full and LoRA): the reference training loop
    data = LatentData(tmp / 'ft.pt')
    for update in ('full', 'lora'):
        recipe = dict(FT, update=update)
        model = copy.deepcopy(student0)
        flags = dit_full_ft.default_trainable(cfg, 't5_random')
        dit_full_ft.configure_trainable(model, flags, 't5_random')
        if update == 'lora':
            dit_full_ft.configure_lora(model, recipe)
        model.train()
        folder = tmp / f'ref_ft_{update}'
        dit_full_ft.run(model, lambda v: v, data, recipe, folder, 't5_random', 'parity', {}, tmp / f'ref_ft_{update}.json',
                        device='cpu')
        for kind in ('ema', 'raw'):
            out[f'ft_{update}_{kind}'] = torch.load(folder / f'{kind}-0000003.pt', weights_only=True)
    torch.save(out, tmp / 'reference_out.pt')


def _release_results(tmp, state):
    dit = _release()
    tmp = Path(tmp)
    out = {}
    student0 = dit.build_student(state, PARITY_ARCH, PARITY_IMAGE, nat='reference')
    out['init'] = {k: v.clone() for k, v in student0.state_dict().items()}
    teacher = dit.build_teacher(state, PARITY_ARCH, PARITY_IMAGE, nat='reference')

    student = copy.deepcopy(student0)
    d = torch.load(tmp / 'calib.pt', weights_only=False)
    dit.fit_standard(teacher, student, d['x'], d['t'], d['y'], NFIT, steps=FIT_STEPS, batch=FIT_BATCH, log=lambda s: None)
    out['standard'] = {k: v.clone() for k, v in student.state_dict().items()}

    student = copy.deepcopy(student0)
    pool = torch.load(tmp / 'pool.pt', weights_only=False)
    dit.fit_streamed(teacher, student, pool, tmp / 'rel_stream', steps=STREAM_STEPS, batch=STREAM_BATCH,
                     snapshots=(), save_every=3, stop_after=5, log=lambda s: None)
    student = copy.deepcopy(student0)           # resume from the step-5 state
    dit.fit_streamed(teacher, student, pool, tmp / 'rel_stream', steps=STREAM_STEPS, batch=STREAM_BATCH,
                     snapshots=(), save_every=3, log=lambda s: None)
    out['streamed'] = {k: v.clone() for k, v in student.state_dict().items()}

    lat = dit.sample_groups(copy.deepcopy(student0).eval(), dit.create_diffusion('10'), GROUPS, 'cpu', 1.5, 12,
                            log=lambda s: None)
    out['sample'] = {f'group{i}': v for i, v in enumerate(lat)}

    data = LatentData(tmp / 'ft.pt')
    for update in ('full', 'lora'):
        model = copy.deepcopy(student0)
        dit.configure_trainable(model, update, rank=FT['lora_rank'], lora_seed=FT['seed'] + 991)
        model.train()
        folder = tmp / f'rel_ft_{update}'
        dit.finetune(model, lambda v: v, data, folder, FT['optimizer_steps'], batch=FT['batch'], microbatch=FT['microbatch'],
                     lr=FT['learning_rate'], new_lr_scale=FT['new_lr_scale'], ema_decay=FT['ema_decay'], seed=FT['seed'],
                     milestones=FT['milestones'], workers=0, log=lambda s: None)
        for kind in ('ema', 'raw'):
            out[f'ft_{update}_{kind}'] = torch.load(folder / f'{kind}-0000003.pt', weights_only=False)['model']
    return out


def _compare(a, b):
    assert set(a) == set(b), sorted(set(a) ^ set(b))[:6]
    return max(float((a[k] - b[k]).abs().max()) if a[k].numel() else 0. for k in a)


def test_parity_with_reference():
    ref = os.environ.get('ET5_REFERENCE_SRC')
    if not ref:
        print('skip parity: ET5_REFERENCE_SRC not set')
        return {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)          # identical CPU reductions in both processes
    with tempfile.TemporaryDirectory() as tmp:
        state = _make_parity_inputs(tmp)
        env = dict(os.environ, PYTHONPATH=ref, PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--reference', tmp], cwd=ref, env=env, check=True)
        reference = torch.load(Path(tmp) / 'reference_out.pt', weights_only=False)
        release = _release_results(tmp, state)
    torch.set_num_threads(threads)
    report = {}
    for key in ('init', 'standard', 'streamed', 'sample', 'ft_full_ema', 'ft_full_raw', 'ft_lora_ema', 'ft_lora_raw'):
        diff = _compare(reference[key], release[key])
        moved = _compare(reference[key], reference['init']) if key in ('standard', 'streamed', 'ft_full_ema', 'ft_full_raw') else None
        report[key] = dict(max_abs_diff=diff, max_abs_change_from_init=moved)
        print(json.dumps({key: report[key]}))
        assert diff <= 1e-10, (key, diff)
    return report


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--reference':
        reference_main(sys.argv[2])
        sys.exit(0)
    torch.set_num_threads(4)
    for fn in (test_student_inherits_teacher, test_fit_reduces_holdout_error, test_streamed_fit_resume, test_lora_merge,
               test_parity_with_reference):
        fn()
        print('passed', fn.__name__, flush=True)
