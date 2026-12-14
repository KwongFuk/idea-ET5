"""Fine-tune a DiT5 student with the DiT5 training recipe (full fine-tuning or rank-8 LoRA).

Recipe: diffusion loss of DiT, AdamW (weight decay 0, betas 0.9 / 0.999), constant LR 1e-4 with
the TTT matrices w1 / w2 at 2x, EMA 0.9999 after every step, global batch 128 (gradient
accumulation over micro-batches of 16 on one GPU), ADM center crop + horizontal flip,
sd-vae-ft-mse latents (sampled) x 0.18215, FP32 weights with TF32 matmuls.

  --update lora   rank-8 LoRA (alpha / r = 1) on the 72 inherited Q/K/V/O + MLP matrices plus the
                  new TTT tensors; all other inherited tensors frozen
  --update full   every parameter except the fixed sin-cos position embedding

At every milestone the EMA and raw weights are written as plain DiT5 states (LoRA merged),
loadable by scripts/sample_dit.py --state. Training resumes from <out-dir>/checkpoint-latest.pt.

    python scripts/finetune_dit.py --config configs/dit/finetune_lora.json --checkpoint DiT-XL-2-256x256.pt \
        --init runs/dit_fit_scaled/dit5_et5_step012000.pt --train-list imagenet_train.txt \
        --imagenet-train /path/to/imagenet/train --out-dir runs/dit_lora_et5
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')    # deterministic cuBLAS

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import dit  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='JSON file with default values for any of the options below')
    ap.add_argument('--checkpoint', help='DiT-XL/2 teacher weights')
    ap.add_argument('--init', help='ET5 student state; omit for the random TTT initialization of DiT5')
    ap.add_argument('--arch', default='DiT-XL/2')
    ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=dit.DEFAULT_SEED, help='construction seed of the student')
    ap.add_argument('--nat', default='auto', choices=['auto', 'natten', 'reference'])
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse')
    ap.add_argument('--train-list', help="training images: .txt ('<relative path> <label>') or .json/.jsonl (path, label)")
    ap.add_argument('--imagenet-train', help='root for relative paths in --train-list')
    ap.add_argument('--update', default='lora', choices=['lora', 'full'])
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--steps', type=int, default=10001, help='optimizer steps (10,001 x 128 = one ImageNet epoch)')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--microbatch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--new-lr-scale', type=float, default=2.0)
    ap.add_argument('--ema-decay', type=float, default=0.9999)
    ap.add_argument('--train-seed', type=int, default=0, help='data order, augmentation, noise and LoRA seed')
    ap.add_argument('--milestones', default='5000,10001')
    ap.add_argument('--precision', default='fp32_tf32', choices=['fp32_tf32', 'fp32', 'bf16_autocast'])
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--save-every', type=int, default=500)
    ap.add_argument('--stop-after', type=int, help='stop after this step (resumable)')
    ap.add_argument('--out-dir', help='output directory')
    a, _ = ap.parse_known_args()
    if a.config:
        ap.set_defaults(**json.loads(Path(a.config).read_text()))
    a = ap.parse_args()
    for k in ('checkpoint', 'train_list', 'out_dir'):
        if not getattr(a, k):
            ap.error(f'--{k.replace("_", "-")} is required')
    return a


def main():
    a = parse()
    if not torch.cuda.is_available():
        raise RuntimeError('fine-tuning needs a GPU')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tf32 = a.precision == 'fp32_tf32'
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    dit.seed_all(a.train_seed)

    state = dit.read_dit_state(a.checkpoint)
    model = dit.build_student(state, a.arch, a.image_size, a.seed, a.nat)
    if a.init:
        dit.load_student_state(model, a.init)
    names = dit.configure_trainable(model, a.update, a.rank, lora_seed=a.train_seed + 991)
    model = model.cuda().train()
    print(json.dumps(dict(update=a.update, trainable_tensors=len(names),
                          trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))), flush=True)
    vae = dit.load_vae(a.vae, 'cuda')
    data = dit.ImageList(dit.read_image_list(a.train_list, a.imagenet_train), a.image_size, flip=True, seed=a.train_seed)
    autocast = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if a.precision == 'bf16_autocast' else None
    config = {k: v for k, v in vars(a).items() if k != 'config'}
    dit.finetune(model, lambda x: vae.encode(x).latent_dist.sample() * dit.LATENT_SCALE, data, a.out_dir, a.steps,
                 batch=a.batch, microbatch=a.microbatch, lr=a.lr, new_lr_scale=a.new_lr_scale, ema_decay=a.ema_decay,
                 seed=a.train_seed, milestones=[int(s) for s in a.milestones.split(',') if s], workers=a.workers,
                 autocast=autocast, device='cuda', save_every=a.save_every, stop_after=a.stop_after, config=config,
                 log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
