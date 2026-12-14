"""ET5 initialization of SD3.5-T5 (SD3.5 Medium with TTT layers).

Fits every replaced attention module to the teacher softmax module output and writes only the fitted
tensors (new TTT tensors and the inherited projections of the replaced modules) to a safetensors file.

    python scripts/convert_sd35.py --config configs/sd35/fit.json \
        --manifest data/sd35/calibration.jsonl --out runs/sd35/et5.safetensors
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import sd35  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--manifest', required=True, help='jsonl rows {id, image, caption[, sha256]}')
    ap.add_argument('--out', required=True, help='output .safetensors (a .json report is written next to it)')
    ap.add_argument('--model', help='override the SD3.5 Medium path or hub id of the config')
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int)
    ap.add_argument('--fit-images', type=int); ap.add_argument('--hold-images', type=int)
    ap.add_argument('--grad-clip', type=float, help='0 disables clipping')
    ap.add_argument('--modules', help='comma-separated replaced-module indices 0..17 to fit (default: all)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for key in ('steps', 'batch', 'fit_images', 'hold_images', 'grad_clip'):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    model_path = a.model or cfg['model']
    revision = None if a.model else cfg.get('revision')
    device = a.device
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Calibration rows: the first fit_images are fitted, the next hold_images held out. A larger manifest is
    # subsampled with numpy default_rng(data_seed).choice without replacement.
    rows = sd35.read_manifest(a.manifest)
    n_img = cfg['fit_images'] + cfg['hold_images']
    if len(rows) > n_img:
        pick = np.random.default_rng(cfg['data_seed']).choice(len(rows), n_img, replace=False)
        rows = [rows[i] for i in pick]
    if len(rows) != n_img:
        raise ValueError(f'manifest has {len(rows)} rows, need {n_img}')

    student = sd35.load_transformer(model_path, revision)
    teacher = copy.deepcopy(student).float().to(device).eval()   # BF16 weights evaluated in FP32
    sd35.convert_sd35(student, cfg['seed'])

    pipe = sd35.load_pipeline(model_path, device, revision)
    enc = sd35.encode_calibration_images(pipe, rows, device, cfg['data_seed'], cfg['resolution'])
    del pipe
    if device == 'cuda':
        torch.cuda.empty_cache()
    data, recs = sd35.calibration_inputs(*enc, generator=torch.Generator().manual_seed(cfg['data_seed']))
    num_fit = 4 * cfg['fit_images']
    hold = list(range(num_fit, len(recs)))
    teacher_v = sd35.predict(teacher, data, hold, device, cfg['capture_batch'])
    report = dict(config=cfg, rows=[r['id'] for r in rows], samples=dict(fit=num_fit, holdout=len(hold)))

    modules = None if a.modules is None else [int(s) for s in a.modules.split(',')]
    fitted, records = sd35.fit_et5(teacher, student, data, num_fit, device, steps=cfg['steps'], batch=cfg['batch'],
                                   lr_new=cfg['lr_new'], lr_inherited=cfg['lr_inherited'], grad_clip=cfg['grad_clip'],
                                   capture_batch=cfg['capture_batch'], modules=modules,
                                   log=lambda s: print(s, flush=True))
    report['modules'] = records
    del teacher
    if device == 'cuda':
        torch.cuda.empty_cache()

    # End-to-end held-out velocity error against the teacher, before and after loading the fitted tensors.
    student = student.to(device).eval()
    rand_v = sd35.predict(student, data, hold, device, cfg['capture_batch'])
    sd35.load_state(student, fitted, strict=modules is None)
    et5_v = sd35.predict(student, data, hold, device, cfg['capture_batch'])
    report['holdout_velocity_relerr'] = dict(t5_random=sd35.velocity_relerr(rand_v, teacher_v, recs, hold),
                                             et5=sd35.velocity_relerr(et5_v, teacher_v, recs, hold))
    print(json.dumps(report['holdout_velocity_relerr']), flush=True)

    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in fitted.items()}, str(out))
    report['tensors'] = len(fitted)
    report['seconds'] = time.time() - t0
    out.with_suffix('.json').write_text(json.dumps(report, indent=1))
    print(f'wrote {out} ({len(fitted)} tensors)', flush=True)


if __name__ == '__main__':
    main()
