"""Fine-tune a converted TTT classifier on ImageNet with the T5 recipe plus logit distillation.

The same recipe is used for the ET5 initialization (--init <checkpoint from scripts/convert_vit.py>) and
for the random initialization of the new TTT parameters (--init random). Single process; one global
batch is accumulated over micro-batches. The run resumes from <output>/latest.pt when it exists.

Examples (paper setting, 5 epochs):
  python scripts/finetune_vit.py --model t5_tiny --teacher deit_tiny_wo_cls.pth \
      --init t5_tiny_et5.pt --imagenet /path/to/imagenet --output runs/t5_tiny_et5
  python scripts/finetune_vit.py --model t5_tiny --arch swiglu-in-dwcqk-nat5 --teacher deit_tiny_wo_cls.pth \
      --init random --imagenet /path/to/imagenet --output runs/t5plus_tiny_random
  python scripts/finetune_vit.py --model deit_base_nat5 --teacher deit_base_patch16_224-b5f2ef4d.pth \
      --init deit_base_nat5_et5.pt --imagenet /path/to/imagenet --output runs/t5plus_base_et5
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from et5.finetune import (RepeatedAugBatches, TrainImages, finetune, load_init, seed_all,  # noqa: E402
                          set_determinism, train_records, val_loader)
from et5.vit import build_models  # noqa: E402

CONFIGS = ROOT / 'configs' / 'finetune'


def default_config(model, arch):
    base = model.split('_nat')[0]
    plus = '_nat' in model or (arch is not None and '-nat' in arch)
    name = {'t5_tiny': 'tiny', 'deit_small': 'small', 'deit_base': 'base'}[base]
    return CONFIGS / f"{'t5plus' if plus else 't5'}_{name}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='t5_tiny | deit_small[_nat5] | deit_base[_nat5]')
    ap.add_argument('--arch', default=None, help='ArchTTT architecture for t5_tiny (default from the config)')
    ap.add_argument('--teacher', required=True, help='softmax teacher checkpoint (.pth)')
    ap.add_argument('--init', required=True, help="ET5 checkpoint from scripts/convert_vit.py, or 'random'")
    ap.add_argument('--imagenet', required=True, help='ImageNet root with train/ and val/ class folders')
    ap.add_argument('--output', required=True, help='output directory (latest.pt, final.pt, log.jsonl)')
    ap.add_argument('--config', default=None, help='recipe JSON (default: configs/finetune/<recipe>.json)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch', type=int, default=None, help='global batch; the LR scales linearly with it')
    ap.add_argument('--microbatch', type=int, default=None, help='images per forward/backward pass')
    ap.add_argument('--seed', type=int, default=None, help='seed of the new TTT tensors, data order and augmentation')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--eval-every', type=int, default=0, help='also evaluate on val every N updates (0: final only)')
    ap.add_argument('--stop-after', type=int, default=None, help='stop (resumable) after this many updates')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    cfg = json.loads(Path(args.config or default_config(args.model, args.arch)).read_text())
    cfg['model'] = args.model
    if args.model != 't5_tiny':
        cfg['arch'] = None
    elif args.arch is not None:
        cfg['arch'] = args.arch
    for key, value in [('epochs', args.epochs), ('batch_size', args.batch), ('microbatch_size', args.microbatch)]:
        if value is not None:
            cfg[key] = value
    if args.seed is not None:
        cfg['seed'] = cfg['data_seed'] = args.seed
    cfg.update(init=args.init, workers=args.workers, eval_every=args.eval_every)

    set_determinism()
    seed_all(cfg['seed'])
    teacher, student, inventory = build_models(args.model, args.teacher, seed=cfg['seed'], arch=cfg['arch'])
    new_keys = set(inventory['new_keys'])
    if args.init != 'random':
        load_init(student, new_keys, args.init)

    records, _ = train_records(Path(args.imagenet) / 'train')
    train_set = TrainImages(records, cfg['data_seed'], cfg['image_size'])
    steps_per_epoch = RepeatedAugBatches(len(train_set), cfg['batch_size'], 0, 0, world=cfg['virtual_world_size']).steps_per_epoch
    cfg['steps'] = cfg['epochs'] * steps_per_epoch
    val = val_loader(Path(args.imagenet) / 'val', cfg['eval_batch_size'], args.workers, cfg['image_size'],
                     cfg['crop_pct'], pin_memory=args.device == 'cuda')

    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(cfg, indent=1))
    with (output / 'log.jsonl').open('a') as handle:
        def log(line):
            print(line, flush=True); handle.write(line + '\n'); handle.flush()
        log(json.dumps({'event': 'start', 'steps': cfg['steps'], 'steps_per_epoch': steps_per_epoch,
                        'train_images': len(train_set), 'new_parameters': inventory['new_parameters']}))
        result = finetune(cfg, teacher, student, new_keys, train_set, output, args.device, val=val,
                          stop_after=args.stop_after, log=log)
    if result is not None:
        (output / 'result.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
