# ET5 for DiT (DiT-XL/2 → DiT5)

The student is DiT5, the TTT-converted DiT of T5: every attention layer becomes MixedAttention
(1/2 TTT after one inner gradient step + 1/2 neighborhood attention with a 5 × 5 window, shared
`qkv` / `proj`). The student inherits every DiT-XL/2 weight. The eight TTT tensors per block
(`w1`, `w2`, `qk_scale_ttt`, `qk_offset_ttt`, `q_conv2d`, `k_conv2d`) are new. They start from the
random initialization of the T5 code, drawn under a fixed construction seed.

ET5 fits each block's MixedAttention, including the inner update, to the teacher's softmax
attention output. The block input is the teacher's attention input
`modulate(norm1(h), shift, scale)` (teacher forcing). The loss is `||out - y||^2 / ||y||^2`, and
gradients go through the inner update by exact autograd. The fitted tensors are the new TTT
tensors plus the block's inherited `qkv` / `proj` (scope `aa`), trained with Adam at LR 1e-3 for
new tensors and 1e-4 for inherited ones. The schedule is 5% warmup followed by cosine decay, with
batch 32 in FP32.

| | standard fit | scaled fit |
|---|---|---|
| data | 512 ImageNet train images × 2 timesteps (stratified) × {class, null} label, cached | pool of 16,384 ImageNet train images (VAE latent mean / std); fresh latent, timestep, noise every step; half class, half null label |
| holdout | 64 images × 2 × 2 | the same 256 holdout samples |
| schedule | 3,000 steps per block, one block after the other | 30,000 steps, all blocks in the same step (independent losses) |
| outputs | one state | states at 3k / 12k / 30k (one cosine horizon of 30k) |
| config | `configs/dit/fit_standard.json` | `configs/dit/fit_scaled.json` |

The image lists `configs/dit/calibration2048.txt` (calibration + holdout candidates) and
`configs/dit/pool16384.txt` (pool, disjoint from the calibration list) give paths relative to the
ImageNet training folder, together with their labels.

## Setup

```bash
git submodule update --init third_party/Transformer-to-TTT   # T5 code, commit 06493e4
pip install torch torchvision timm==0.4.12 diffusers numpy pillow
pip install natten==0.17.5   # optional, GPU kernels for neighborhood attention
```

The DiT5 model and diffusion code are imported from `third_party/Transformer-to-TTT/DiT5`. You
can set `ET5_T5_REPO` to use a checkout somewhere else. With NATTEN installed, the original
NATTEN kernels are used. Without it, a dense PyTorch reference of the same neighborhood attention
is used instead; pass `--nat reference` or `--nat natten` to choose one explicitly.

Downloads:

| file | source |
|---|---|
| DiT-XL/2 256 × 256 teacher | `https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt` (sha256 `9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`) |
| VAE | `stabilityai/sd-vae-ft-mse` (Hugging Face, loaded with `diffusers`) |
| ImageNet-1K train images | `<root>/<wnid>/<file>.JPEG` |
| ADM reference batch (FID) | `https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz` |

## ET5 initialization

Run every command from the repository root.

```bash
# standard fit (about 0.6 A100 hours)
python scripts/convert_dit.py --config configs/dit/fit_standard.json \
    --checkpoint DiT-XL-2-256x256.pt --imagenet-train /data/imagenet/train --out runs/dit_fit/dit5_et5.pt

# scaled fit (about 5 H200 hours for 30k steps; resumable, rerun the same command)
python scripts/convert_dit.py --config configs/dit/fit_scaled.json \
    --checkpoint DiT-XL-2-256x256.pt --imagenet-train /data/imagenet/train --out-dir runs/dit_fit_scaled
```

States are saved as `{'model': state_dict, 'config': {...}}`. The scaled fit writes
`dit5_et5_step{003000,012000,030000}.pt`, a rolling resume state `fit_state_latest.pt` and the
encoded pool `pool_latents.pt`. For a block whose fit diverges (holdout relative error > 0.2 or
non-finite), refit with `--grad-clip 1.0`.

## Fine-tuning

```bash
# rank-8 LoRA from the 12k scaled-fit state, one ImageNet epoch (10,001 steps x 128)
python scripts/finetune_dit.py --config configs/dit/finetune_lora.json --checkpoint DiT-XL-2-256x256.pt \
    --init runs/dit_fit_scaled/dit5_et5_step012000.pt \
    --train-list imagenet_train.txt --imagenet-train /data/imagenet/train --out-dir runs/dit_lora_et5

# random-TTT baseline: omit --init; full fine-tuning: configs/dit/finetune_full.json
```

`--train-list` holds lines of the form `<wnid>/<file>.JPEG <label>` (or `.json` / `.jsonl`
records with `path` and `label`). The data order is `randperm(seed + epoch)` over the list, so
results depend on the list order. Our runs used ImageNet-1K train minus one development image per
class, which leaves 1,280,167 images. The recipe follows DiT5 `train.py`: AdamW with weight decay
0 and constant LR 1e-4, with `w1` / `w2` at 2× LR, EMA 0.9999, center crop + flip, global batch
128. We trained on one GPU with micro-batches of 16, deterministic kernels and FP32 with TF32.
The milestone weights `ema-XXXXXXX.pt` and `raw-XXXXXXX.pt` are plain DiT5 states with the LoRA
merged in.

## Sampling and FID

We follow the DiT5 protocol: 250 DDPM steps, classifier-free guidance 1.5 on the first three
latent channels, labels balanced over the 1,000 classes, and FP32 weights with TF32. Images are
generated in groups of 16, and each group has its own seeded generator. Every image is therefore
fixed by `--sample-seed` / `--label-seed`, however the work is sharded.

```bash
# one task per shard (e.g. a Slurm array 0-78 for 10k samples); --state omitted = teacher
python scripts/sample_dit.py --config configs/dit/sample_fid10k.json --checkpoint DiT-XL-2-256x256.pt \
    --state runs/dit_lora_et5/ema-0010001.pt --shard $SLURM_ARRAY_TASK_ID --out samples/lora_et5
python scripts/sample_dit.py --config configs/dit/sample_fid10k.json --merge --out samples/lora_et5
```

FID and IS come from the standard ADM evaluator suite, which is not vendored here:

```bash
git clone https://github.com/openai/guided-diffusion
pip install -r guided-diffusion/evaluations/requirements.txt     # TensorFlow 2
python guided-diffusion/evaluations/evaluator.py VIRTUAL_imagenet256_labeled.npz samples/lora_et5/samples.npz
```

Use `configs/dit/sample_fid50k.json` for FID-50K. FID-10K and FID-50K values are not comparable to
each other.

## Tests

```bash
ET5_T5_REPO=third_party/Transformer-to-TTT python tests/test_dit.py
```

The tests run on CPU with tiny DiT5 models. They check that the student inherits the teacher
exactly, that the fit lowers the held-out error, that the streamed fit resumes exactly, and that
LoRA merging is correct.
