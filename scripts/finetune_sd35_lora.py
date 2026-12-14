"""Rank-8 LoRA fine-tuning of SD3.5-T5 with the flow-matching loss.

Starts from the ET5 tensors (--et5-weights) or, without them, from the T5 random initialization. LoRA is
applied to the inherited attention and feed-forward Linear layers; the new TTT tensors are trained directly.
Rows are consumed in manifest order, `global_batch` per update. Writes the trainable tensors (TTT tensors and
LoRA factors) to a safetensors file; a rolling resume state is kept next to it.

    python scripts/finetune_sd35_lora.py --config configs/sd35/lora.json --manifest data/sd35/lora/manifest.jsonl \
        --et5-weights runs/sd35/et5.safetensors --out runs/sd35/et5_lora.safetensors
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5 import sd35  # noqa: E402


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng_state(s):
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--manifest', required=True, help='jsonl rows {id, image, caption[, sha256]}')
    ap.add_argument('--out', required=True, help='output .safetensors with the trainable tensors')
    ap.add_argument('--et5-weights', help='ET5 tensors from convert_sd35.py (omit for the T5 random start)')
    ap.add_argument('--model', help='override the SD3.5 Medium path or hub id of the config')
    ap.add_argument('--steps', type=int)
    ap.add_argument('--micro-batch', type=int, help='gradient accumulation micro-batch (does not change the update)')
    ap.add_argument('--save-every', type=int, default=100, help='update interval of the rolling resume state')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.micro_batch is not None:
        cfg['micro_batch'] = a.micro_batch
    model_path = a.model or cfg['model']
    revision = None if a.model else cfg.get('revision')
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA device is required')
    device = 'cuda'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    resume_path = out.with_suffix('.resume.pt')

    seed_all(cfg['seed'])
    model = sd35.build_student(model_path, revision, et5_weights=a.et5_weights, seed=cfg['conversion_seed'])
    sd35.inject_lora(model, cfg['rank'], cfg['adapter_seed'])
    model.to(device).train()
    if cfg.get('gradient_checkpointing', True):
        model.enable_gradient_checkpointing()
    pipe = sd35.load_pipeline(model_path, device, revision)
    scheduler = pipe.scheduler
    optimizer, params = sd35.lora_optimizer(model, cfg['learning_rate'], cfg['weight_decay'], cfg['betas'], cfg['eps'])
    rows = sd35.read_manifest(a.manifest)
    gb = cfg['global_batch']
    if len(rows) < cfg['steps'] * gb:
        raise ValueError(f'manifest has {len(rows)} rows, need {cfg["steps"] * gb}')

    step, history = 0, []
    seed_all(cfg['seed'] + 1729)
    if resume_path.exists():
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        sd35.load_state(model, state['model'], strict=False)
        optimizer.load_state_dict(state['optimizer'])
        step, history = state['step'], state['history']
        set_rng_state(state['rng'])
        print(f'resumed at update {step}', flush=True)

    def save_resume():
        tmp = resume_path.with_suffix('.tmp')
        torch.save(dict(model=sd35.trainable_state(model), optimizer=optimizer.state_dict(), step=step,
                        history=history, rng=rng_state()), tmp)
        tmp.replace(resume_path)

    while step < cfg['steps']:
        tick = time.perf_counter()
        batch_rows = rows[step * gb:(step + 1) * gb]
        z, context, pooled = sd35.encode_training_batch(pipe, batch_rows, device, cfg['resolution'], cfg['text_batch'])
        x, t, target = sd35.flow_inputs(z, scheduler)
        loss = sd35.lora_step(model, optimizer, params, x, t, target, context, pooled, cfg['micro_batch'],
                              cfg['max_grad_norm'])
        step += 1
        history.append(dict(step=step, loss=loss, seconds=time.perf_counter() - tick))
        print(json.dumps(history[-1]), flush=True)
        if step % a.save_every == 0 and step < cfg['steps']:
            save_resume()

    from safetensors.torch import save_file
    save_file(sd35.trainable_state(model), str(out))
    out.with_suffix('.json').write_text(json.dumps(dict(config=cfg, et5_weights=a.et5_weights, history=history), indent=1))
    resume_path.unlink(missing_ok=True)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
