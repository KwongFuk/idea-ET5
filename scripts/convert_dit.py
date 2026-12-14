"""ET5 initialization of the DiT5 student from a DiT-XL/2 teacher.

Standard fit (512 calibration images x 2 timesteps, 3,000 Adam steps per block):
    python scripts/convert_dit.py --config configs/dit/fit_standard.json \
        --checkpoint DiT-XL-2-256x256.pt --imagenet-train /path/to/imagenet/train --out dit5_et5.pt

Scaled streamed fit (16,384-image latent pool, 30,000 steps, states at 3k / 12k / 30k):
    python scripts/convert_dit.py --config configs/dit/fit_scaled.json --scaled \
        --checkpoint DiT-XL-2-256x256.pt --imagenet-train /path/to/imagenet/train --out-dir runs/dit_fit_scaled
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import dit  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='JSON file with default values for any of the options below')
    ap.add_argument('--checkpoint', help='DiT-XL/2 teacher weights')
    ap.add_argument('--arch', default='DiT-XL/2')
    ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=dit.DEFAULT_SEED, help='construction seed of the random TTT tensors')
    ap.add_argument('--nat', default='auto', choices=['auto', 'natten', 'reference'])
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse')
    ap.add_argument('--imagenet-train', help='root of the ImageNet training images (<wnid>/<file>.JPEG)')
    ap.add_argument('--calib-list', default='configs/dit/calibration2048.txt')
    ap.add_argument('--fit-images', type=int, default=512)
    ap.add_argument('--holdout-images', type=int, default=64)
    ap.add_argument('--timesteps-per-image', type=int, default=2)
    ap.add_argument('--data-seed', type=int, default=20261116)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr-new', type=float, default=1e-3)
    ap.add_argument('--lr-inherited', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--scope', default='aa', choices=['aa', 'new'])
    ap.add_argument('--layers', default='all', help="'all' or a comma-separated list of blocks")
    ap.add_argument('--out', help='output state (standard fit)')
    ap.add_argument('--report', help='JSON report (default: next to the output)')
    # scaled fit
    ap.add_argument('--scaled', action='store_true', help='streamed fit on a latent pool')
    ap.add_argument('--pool-list', default='configs/dit/pool16384.txt')
    ap.add_argument('--pool-cache', help='encoded pool (.pt); built on first use (default: <out-dir>/pool_latents.pt)')
    ap.add_argument('--fit-seed', type=int, default=20261125)
    ap.add_argument('--snapshots', default='3000,12000,30000')
    ap.add_argument('--save-every', type=int, default=1000)
    ap.add_argument('--stop-after', type=int)
    ap.add_argument('--grad-clip', type=float, default=0.)
    ap.add_argument('--no-holdout', action='store_true', help='scaled fit: skip the holdout evaluation at snapshots')
    ap.add_argument('--out-dir', help='output directory (scaled fit)')
    a, _ = ap.parse_known_args()
    if a.config:
        ap.set_defaults(**json.loads(Path(a.config).read_text()))
    a = ap.parse_args()
    for k in ('checkpoint', 'imagenet_train'):
        if not getattr(a, k):
            ap.error(f'--{k.replace("_", "-")} is required')
    if not (a.out_dir if a.scaled else a.out):
        ap.error('--out-dir is required with --scaled' if a.scaled else '--out is required')
    return a


def main():
    a = parse()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False      # the fit runs in full FP32
    torch.backends.cudnn.allow_tf32 = False
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    state = dit.read_dit_state(a.checkpoint)
    teacher = dit.build_teacher(state, a.arch, a.image_size, a.seed, a.nat).to(device)
    student = dit.build_student(state, a.arch, a.image_size, a.seed, a.nat).to(device).eval().requires_grad_(False)
    vae = dit.load_vae(a.vae, device)
    calib = None
    if not (a.scaled and a.no_holdout):
        images = dit.ImageList(dit.read_image_list(a.calib_list, a.imagenet_train), a.image_size)
        calib = dit.calibration_data(images, vae, device, a.fit_images, a.holdout_images, a.timesteps_per_image,
                                     a.data_seed, workers=a.workers)
    config = {k: v for k, v in vars(a).items() if k not in ('config',)}
    report = dict(config=config)

    if not a.scaled:
        del vae
        x, t, y, _, _, nfit = calib
        layers = None if a.layers == 'all' else [int(s) for s in a.layers.split(',')]
        report['layers'] = dit.fit_standard(teacher, student, x, t, y, nfit, a.steps, a.lr_new, a.lr_inherited, a.batch,
                                            a.scope, layers, log=log)
        dit.save_state(a.out, student.state_dict(), dict(config, fit='standard'))
        out_report = Path(a.report or Path(a.out).with_suffix('.json'))
    else:
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pool_path = Path(a.pool_cache or out_dir / 'pool_latents.pt')
        if not pool_path.exists():
            pool_images = dit.ImageList(dit.read_image_list(a.pool_list, a.imagenet_train), a.image_size)
            pool = dit.encode_pool(pool_images, vae, device, workers=a.workers, log=log)
            tmp = pool_path.with_name(pool_path.name + '.tmp')
            torch.save(pool, tmp)
            tmp.replace(pool_path)
        del vae
        pool = {k: v.to(device) for k, v in torch.load(pool_path, map_location='cpu', weights_only=False).items()}
        holdout = None
        if calib is not None:
            x, t, y, _, _, nfit = calib
            holdout = (x[nfit:], t[nfit:], y[nfit:])
        snaps = tuple(int(s) for s in a.snapshots.split(',') if s)
        report['fit'] = dit.fit_streamed(teacher, student, pool, out_dir, a.steps, a.lr_new, a.lr_inherited, a.batch,
                                         a.fit_seed, a.grad_clip, snapshots=snaps, save_every=a.save_every,
                                         stop_after=a.stop_after, config=config, holdout=holdout, log=log)
        out_report = Path(a.report or out_dir / 'fit_report.json')
    report['seconds'] = time.time() - t0
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    log(f'done in {report["seconds"]:.0f} s; report {out_report}')


if __name__ == '__main__':
    main()
