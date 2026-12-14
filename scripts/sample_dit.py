"""Class-conditional DiT / DiT5 sampling for FID (DiT5 protocol).

250-step DDPM, classifier-free guidance 1.5 on the first three latent channels, class labels
balanced over the 1,000 classes, sd-vae-ft-mse decoder, uint8 pixels. Samples are generated in
groups of 16; group i uses its own generator seeded with sample_seed + i, so every image is fixed
by the seeds regardless of sharding. Work is split into shards (one process per shard, e.g. a job
array) and every finished group is written as its own .npz file, so shards can be resumed.

    # student (ET5 or fine-tuned state), 10,000 samples in 79 shards
    python scripts/sample_dit.py --checkpoint DiT-XL-2-256x256.pt --state dit5_et5.pt \
        --samples 10000 --num-shards 79 --shard $SLURM_ARRAY_TASK_ID --out samples/et5
    # teacher: omit --state
    # pack all groups into one file for the ADM evaluator
    python scripts/sample_dit.py --merge --samples 10000 --out samples/et5
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import dit  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='JSON file with default values for any of the options below')
    ap.add_argument('--checkpoint', help='DiT-XL/2 teacher weights (structure and inherited weights)')
    ap.add_argument('--state', help='DiT5 student state; omit to sample the softmax teacher')
    ap.add_argument('--arch', default='DiT-XL/2')
    ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=dit.DEFAULT_SEED, help='construction seed (only used before loading --state)')
    ap.add_argument('--nat', default='auto', choices=['auto', 'natten', 'reference'])
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse')
    ap.add_argument('--samples', type=int, default=10000)
    ap.add_argument('--group-size', type=int, default=16)
    ap.add_argument('--sample-seed', type=int, default=9301431)
    ap.add_argument('--label-seed', type=int, default=9301432)
    ap.add_argument('--cfg-scale', type=float, default=1.5)
    ap.add_argument('--sampling-steps', type=int, default=250)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--no-tf32', action='store_true', help='disable TF32 matmuls (default: FP32 weights with TF32)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--merge', action='store_true', help='pack all group files into <out>/samples.npz')
    a, _ = ap.parse_known_args()
    if a.config:
        ap.set_defaults(**json.loads(Path(a.config).read_text()))
    a = ap.parse_args()
    if not a.merge and not a.checkpoint:
        ap.error('--checkpoint is required for sampling')
    return a


def merge(a, groups):
    out = Path(a.out)
    images, labels = [], []
    for gr in groups:
        with np.load(out / f'batch-{gr["index"]:06d}.npz') as f:
            if list(f['labels']) != gr['labels']:
                raise ValueError(f'group {gr["index"]} was sampled with other labels')
            images.append(f['arr_0']); labels.append(f['labels'])
    arr = np.concatenate(images)
    np.savez(out / 'samples.npz', arr_0=arr, labels=np.concatenate(labels))
    print(f'{out / "samples.npz"}: {arr.shape}')


def main():
    a = parse()
    groups = dit.group_layout(a.samples, a.group_size, a.sample_seed, a.label_seed)
    if a.merge:
        return merge(a, groups)
    if not torch.cuda.is_available():
        raise RuntimeError('sampling needs a GPU')
    device = 'cuda'
    dit.set_determinism(a.threads, tf32=not a.no_tf32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mine = [groups[int(i)] for i in np.array_split(np.arange(len(groups)), a.num_shards)[a.shard]]
    todo = [gr for gr in mine if not (out / f'batch-{gr["index"]:06d}.npz').exists()]
    if not todo:
        print('shard complete'); return
    state = dit.read_dit_state(a.checkpoint)
    if a.state:
        model = dit.build_student(state, a.arch, a.image_size, a.seed, a.nat)
        dit.load_student_state(model, a.state)
    else:
        model = dit.build_teacher(state, a.arch, a.image_size, a.seed, a.nat)
    model = model.to(device).eval().requires_grad_(False)
    vae = dit.load_vae(a.vae, device)
    diffusion = dit.create_diffusion(str(a.sampling_steps))
    latents = dit.sample_groups(model, diffusion, todo, device, a.cfg_scale, dit.latent_size(a.image_size),
                                state_path=out / f'shard-{a.shard:03d}-state.pt', log=lambda s: print(s, flush=True))
    with torch.no_grad():
        for gr, lat in zip(todo, latents):
            decoded = vae.decode(lat / dit.LATENT_SCALE).sample
            if not torch.isfinite(decoded).all():
                raise FloatingPointError('nonfinite decoded image')
            path = out / f'batch-{gr["index"]:06d}.npz'
            tmp = path.with_name(path.name + '.tmp')
            with tmp.open('wb') as f:
                np.savez(f, arr_0=dit.pixel_array(decoded), labels=np.asarray(gr['labels'], dtype=np.int64))
            tmp.replace(path)
    state_file = out / f'shard-{a.shard:03d}-state.pt'
    if state_file.exists():
        state_file.unlink()
    print(f'shard {a.shard}: {len(todo)} groups written')


if __name__ == '__main__':
    main()
