"""CPU smoke tests for et5.finetune on a tiny synthetic ImageFolder (T5-Tiny student, random teacher)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from et5 import finetune as ft  # noqa: E402
from et5.vit import NEW_TTT_KEYS, build_models, load_t5_classifier, t5_repo  # noqa: E402

needs_t5 = pytest.mark.skipif(not (t5_repo() / 'T5' / 'models.py').exists(), reason='T5 code not available')
TINY = dict(model='t5_tiny', arch='swiglu-in-dwcqk', batch_size=4, microbatch_size=2, mixup_batch_size=2,
            virtual_world_size=2, lr_at_batch512=0.05, ttt_lr_multiplier=20.0, warmup_fraction=1 / 6, warmup_lr=1e-4,
            min_lr=1e-6, weight_decay=1e-8, betas=[0.9, 0.999], adam_eps=1e-8, kd_weight=1.0, kd_temperature=1.0,
            mixup=0.8, cutmix=1.0, mixup_switch_prob=0.5, label_smoothing=0.1, precision='fp16', image_size=224,
            crop_pct=0.875, eval_batch_size=4, seed=0, data_seed=0, save_every=1, log_every=1, epochs=1, init='random')


@pytest.fixture(scope='module')
def imagenet(tmp_path_factory):
    root = tmp_path_factory.mktemp('imagenet')
    rng = np.random.default_rng(0)
    for split, count in (('train', 66), ('val', 2)):
        for c in range(4):
            folder = root / split / f'n{c:08d}'
            folder.mkdir(parents=True)
            for i in range(count):
                h, w = rng.integers(40, 80, size=2)
                Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(folder / f'{c}_{i}.JPEG')
    return root


@pytest.fixture(scope='module')
def teacher_ckpt(tmp_path_factory):
    torch.manual_seed(0)
    model = load_t5_classifier().T5_tiny()
    with torch.no_grad():
        model.head.weight.normal_(0, .2)
    state = {k: v for k, v in model.state_dict().items() if k.split('attn.')[-1] not in NEW_TTT_KEYS}
    path = tmp_path_factory.mktemp('teacher') / 'teacher.pth'
    torch.save({'model': state}, path)
    return path


def test_train_records_hold_out_one_per_class(imagenet):
    train, held = ft.train_records(imagenet / 'train')
    assert len(held) == 4 and len(train) == 4 * 65
    assert not {p for p, _ in held} & {p for p, _ in train}
    assert ft.train_records(imagenet / 'train') == (train, held)


def test_sampler_repeats_and_resumes():
    full = list(ft.RepeatedAugBatches(1000, 16, 0, 40, seed=3, world=4))
    assert len(full) == 40 and all(len(b) == 16 for b in full)
    assert list(ft.RepeatedAugBatches(1000, 16, 25, 40, seed=3, world=4)) == full[25:]
    first_epoch = [i for b in full[:ft.RepeatedAugBatches(1000, 16, 0, 1, world=4).steps_per_epoch] for i, _ in b]
    counts = np.bincount(first_epoch)
    assert counts.max() <= 3
    draws = [d for b in full for _, d in b]
    assert len(set(draws)) == len(draws)


def test_learning_rates():
    cfg = dict(TINY, steps=60)
    first, mid, last = ft.learning_rates(cfg, 0), ft.learning_rates(cfg, 10), ft.learning_rates(cfg, 59)
    assert first == [cfg['warmup_lr']] * 2
    peaks = [ft.peak_lr(cfg), 20 * ft.peak_lr(cfg)]
    for value, peak in zip(mid, peaks):   # warm-up ends at step 10; cosine over the whole run
        assert value == pytest.approx(cfg['min_lr'] + .5 * (peak - cfg['min_lr']) * (1 + np.cos(np.pi * 10 / 60)))
    assert cfg['min_lr'] < last[0] < mid[0] and cfg['min_lr'] < last[1] < mid[1]


def _run(imagenet, teacher_ckpt, output, stop_after=None, init=None):
    cfg = dict(TINY, steps=3)
    ft.set_determinism()
    torch.set_num_threads(4)
    teacher, student, inv = build_models('t5_tiny', teacher_ckpt, seed=0, arch=cfg['arch'])
    new_keys = set(inv['new_keys'])
    if init is not None:
        ft.load_init(student, new_keys, init)
    records, _ = ft.train_records(imagenet / 'train')
    val = ft.val_loader(imagenet / 'val', 4, 0)
    result = ft.finetune(cfg, teacher, student, new_keys, ft.TrainImages(records, 0), output, 'cpu', val=val,
                         stop_after=stop_after, log=lambda line: None)
    return student, result


@needs_t5
def test_finetune_resume_is_exact(imagenet, teacher_ckpt, tmp_path):
    full, result = _run(imagenet, teacher_ckpt, tmp_path / 'full')
    assert result['samples'] == 8
    assert (tmp_path / 'full' / 'final.pt').exists() and not (tmp_path / 'full' / 'latest.pt').exists()
    _, partial = _run(imagenet, teacher_ckpt, tmp_path / 'split', stop_after=1)
    assert partial is None and (tmp_path / 'split' / 'latest.pt').exists()
    resumed, _ = _run(imagenet, teacher_ckpt, tmp_path / 'split')
    a, b = full.state_dict(), resumed.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


@needs_t5
def test_load_init_rejects_changed_inherited_tensor(teacher_ckpt, tmp_path):
    _, student, inv = build_models('t5_tiny', teacher_ckpt, seed=0, arch='swiglu-in-dwcqk')
    state = student.state_dict()
    state['blocks.0.attn.w1'] = state['blocks.0.attn.w1'] + 1
    state['blocks.0.attn.qkv.weight'] = state['blocks.0.attn.qkv.weight'] + 1
    torch.save({'model': state}, tmp_path / 'ok.pt')
    ft.load_init(student, set(inv['new_keys']), tmp_path / 'ok.pt')
    state['blocks.0.mlp.fc1.weight'] = state['blocks.0.mlp.fc1.weight'] + 1
    torch.save({'model': state}, tmp_path / 'bad.pt')
    with pytest.raises(ValueError):
        ft.load_init(student, set(inv['new_keys']), tmp_path / 'bad.pt')


@needs_t5
def test_cli(imagenet, teacher_ckpt, tmp_path):
    cfg = {k: v for k, v in TINY.items() if k not in ('model', 'init')}
    (tmp_path / 'recipe.json').write_text(json.dumps(cfg))
    out = tmp_path / 'run'
    cmd = [sys.executable, str(ROOT / 'scripts' / 'finetune_vit.py'), '--model', 't5_tiny', '--teacher', str(teacher_ckpt),
           '--init', 'random', '--imagenet', str(imagenet), '--output', str(out), '--config', str(tmp_path / 'recipe.json'),
           '--workers', '0', '--stop-after', '2', '--device', 'cpu']
    subprocess.run(cmd, check=True, capture_output=True)
    log = [json.loads(line) for line in (out / 'log.jsonl').read_text().splitlines()]
    assert log[0]['steps'] == 64 and log[0]['train_images'] == 260
    assert [r['step'] for r in log if r['event'] == 'train'] == [1, 2]
    assert (out / 'latest.pt').exists()
