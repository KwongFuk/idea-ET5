"""ImageNet-1K top-1 of a converted or fine-tuned TTT model.

  python scripts/eval_vit.py --model t5_tiny --teacher deit_tiny_wo_cls.pth \
      --checkpoint t5_tiny_et5.pt --imagenet /path/to/imagenet
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5.data import top1, val_loader  # noqa: E402
from et5.vit import build_models, read_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='t5_tiny')
    ap.add_argument('--arch', default=None)
    ap.add_argument('--teacher', required=True, help='teacher checkpoint, used to build the architecture')
    ap.add_argument('--checkpoint', default=None, help='student checkpoint; omit to evaluate the teacher')
    ap.add_argument('--imagenet', required=True)
    ap.add_argument('--crop-pct', type=float, default=.875)
    args = ap.parse_args()
    if args.model == 't5_tiny' and args.arch is None:
        args.arch = 'swiglu-in-dwcqk'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    teacher, student, _ = build_models(args.model, args.teacher, arch=args.arch)
    model = teacher
    if args.checkpoint:
        student.load_state_dict(read_state(args.checkpoint), strict=True)
        model = student
    acc = top1(model.to(device).eval(), val_loader(Path(args.imagenet) / 'val', crop_pct=args.crop_pct), device)
    print(f'top-1 {acc:.2f}')


if __name__ == '__main__':
    main()
