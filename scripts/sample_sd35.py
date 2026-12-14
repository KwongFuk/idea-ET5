"""Generate the DPG-Bench or GenEval image set with SD3.5 Medium, SD3.5-T5, ET5 or ET5 + LoRA.

1024x1024, 28 Euler steps of the pipeline's flow-matching scheduler, guidance 3.5, empty negative prompt,
4 images per prompt. The initial noise of every image depends only on (benchmark, prompt id, replica, seed),
so all models see the same noise. Work is split with --shard/--shards; finished images are skipped.

Output layout
  geneval: <out>/<00000>/metadata.jsonl, <out>/<00000>/samples/0000.png ... 0003.png
  dpg:     <out>/individual/<id>/samples/000k.png and the 2x2 grid <out>/dpg/<id>.png (evaluator input)

    python scripts/sample_sd35.py --benchmark geneval --prompts /path/to/geneval/prompts/evaluation_metadata.jsonl \
        --et5-weights runs/sd35/et5.safetensors --out samples/et5/geneval --shard 0 --shards 8
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import sd35  # noqa: E402


def load_prompts(benchmark, path):
    """GenEval: evaluation_metadata.jsonl (ids 00000...). DPG-Bench: the dpg_bench/prompts directory (id = file stem)."""
    path = Path(path)
    if benchmark == 'geneval':
        meta = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [dict(id=f'{i:05d}', prompt=m['prompt'], metadata=m) for i, m in enumerate(meta)]
    files = sorted(path.glob('*.txt'), key=lambda p: p.stem)
    return [dict(id=p.stem, prompt=p.read_text().strip()) for p in files]


def save_png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(pixels).save(tmp, format='PNG')
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--benchmark', required=True, choices=['geneval', 'dpg'])
    ap.add_argument('--prompts', required=True, help='GenEval evaluation_metadata.jsonl or DPG-Bench prompts directory')
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/sd35/sampling.json'))
    ap.add_argument('--model', help='override the SD3.5 Medium path or hub id of the config')
    ap.add_argument('--teacher', action='store_true', help='sample the unconverted SD3.5 Medium')
    ap.add_argument('--et5-weights', help='ET5 tensors (omit for SD3.5-T5 at its random initialization)')
    ap.add_argument('--lora-weights', help='trainable tensors from finetune_sd35_lora.py')
    ap.add_argument('--lora-rank', type=int, default=8)
    ap.add_argument('--conversion-seed', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    model_path = a.model or cfg['model']
    revision = None if a.model else cfg.get('revision')
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA device is required')
    device = 'cuda'
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    rows = load_prompts(a.benchmark, a.prompts)
    mine = np.array_split(np.arange(len(rows)), a.shards)[a.shard]
    out = Path(a.out)
    todo = []
    for i in mine:
        row = rows[i]
        base = out / (row['id'] if a.benchmark == 'geneval' else f'individual/{row["id"]}')
        pngs = [base / 'samples' / f'{r:04d}.png' for r in range(cfg['images_per_prompt'])]
        todo.append((row, base, pngs))
    if all(p.exists() for _, _, pngs in todo for p in pngs) and a.benchmark == 'geneval':
        print('shard complete')
        return

    if a.teacher:
        model = sd35.load_transformer(model_path, revision)
    else:
        model = sd35.build_student(model_path, revision, et5_weights=a.et5_weights, lora_weights=a.lora_weights,
                                   lora_rank=a.lora_rank, seed=a.conversion_seed)
    model.to(device).eval()
    pipe = sd35.load_pipeline(model_path, device, revision, transformer=model)
    latent_size = cfg['resolution'] // 8

    for row, base, pngs in todo:
        if a.benchmark == 'geneval':
            base.mkdir(parents=True, exist_ok=True)
            (base / 'metadata.jsonl').write_text(json.dumps(row['metadata'], ensure_ascii=False) + '\n')
        embeddings = None
        for replica, png in enumerate(pngs):
            if png.exists():
                continue
            if embeddings is None:
                embeddings = sd35.encode_prompt(pipe, row['prompt'], device, cfg['negative_prompt'])
            noise = sd35.noise_for(a.benchmark, row['id'], replica, cfg['seed'], 16, latent_size)
            pixels = sd35.sample_image(pipe, embeddings, noise, cfg['resolution'], cfg['steps'], cfg['guidance_scale'],
                                       device)
            save_png(png, pixels)
        if a.benchmark == 'dpg':
            grid = out / 'dpg' / f'{row["id"]}.png'
            if not grid.exists():
                arrays = [np.asarray(Image.open(p).convert('RGB')) for p in pngs]
                save_png(grid, np.concatenate([np.concatenate(arrays[:2], 1), np.concatenate(arrays[2:], 1)], 0))
        print(f'{a.benchmark} {row["id"]} done', flush=True)


if __name__ == '__main__':
    main()
