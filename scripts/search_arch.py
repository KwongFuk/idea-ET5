"""Rank TTT architectures without training: short ET5 fit of every candidate, scored by
zero-epoch ImageNet accuracy (or held-out KL divergence to the teacher).

  python scripts/search_arch.py --teacher deit_tiny_wo_cls.pth --imagenet /path/to/imagenet \
      --archs swiglu-in-dwcqk 2layer-in-dwcqk 3layer-in-dwcqk 1gate-in-dwcqk --out-dir search/

Each candidate is converted with scripts/convert_vit.py (1,024 calibration images and 3,000 steps
per layer by default, as in the paper screen) and the table is written to <out-dir>/ranking.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--imagenet', required=True)
    ap.add_argument('--archs', nargs='+', required=True)
    ap.add_argument('--calib', type=int, default=1024)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--scope', choices=('aa', 'at'), default='aa')
    ap.add_argument('--score', choices=('val_top1', 'holdout_kl_to_teacher'), default='val_top1')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in args.archs:
        ckpt = out / f'{arch}.pt'
        if not (out / f'{arch}.pt.json').exists():
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'convert_vit.py'), '--model', 't5_tiny', '--arch', arch,
                            '--teacher', args.teacher, '--imagenet', args.imagenet, '--calib', str(args.calib),
                            '--steps', str(args.steps), '--scope', args.scope, '--out', str(ckpt)]
                           + (['--no-val'] if args.score != 'val_top1' else []), check=True)
        rep = json.loads((out / f'{arch}.pt.json').read_text())
        rows.append({'arch': arch, 'val_top1': rep.get('val_top1'), 'holdout_kl_to_teacher': rep['holdout_kl_to_teacher'],
                     'new_parameters': rep['new_parameters'], 'fit_seconds': rep['fit_seconds']})
    rows.sort(key=lambda r: -r['val_top1'] if args.score == 'val_top1' else r['holdout_kl_to_teacher'])
    (out / 'ranking.json').write_text(json.dumps(rows, indent=1))
    for i, r in enumerate(rows, 1):
        print(f"{i:2d}. {r['arch']:32s} top-1 {r['val_top1']}  KL {r['holdout_kl_to_teacher']:.4f}")


if __name__ == '__main__':
    main()
