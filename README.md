<div align="center">

<img src="docs/static/logo.png" height="72" alt="ET5 logo">

# ET⁵: Efficient Initialization for Linearizing Vision Transformers with Test-Time Training

Guangfu Guo<sup>1,5,*</sup>, Xiaoqian Lu<sup>2,*</sup>, Linsey Pang<sup>3</sup>, Weiran Yao<sup>4</sup>, Haolin Chen<sup>4</sup>, Long Cheng<sup>1</sup>, Kunpeng Liu<sup>1,5</sup>

<sup>1</sup>Clemson University &nbsp; <sup>2</sup>University of Ottawa &nbsp; <sup>3</sup>PayPal &nbsp; <sup>4</sup>actAVA AI &nbsp; <sup>5</sup>CLAIM Lab
<br><sup>*</sup>Equal contribution

[Project page](https://kwongfuk.github.io/idea-ET5/) &nbsp;|&nbsp; [Paper (PDF)](docs/static/ET5_paper.pdf) &nbsp;|&nbsp; [Model Zoo](#model-zoo)

</div>

<p align="center">
  <img src="docs/static/method.png" width="100%" alt="ET5 overview">
</p>

Test-Time Training (TTT) lets a pretrained Vision Transformer be linearized while inheriting all of its
weights, as shown by [T⁵](https://github.com/LeapLabTHU/Transformer-to-TTT). The parameters that TTT
introduces are initialized randomly, however, so the converted model starts close to chance and needs
long fine-tuning. **ET⁵** initializes each TTT layer by the operator it becomes after its inner update:

- **Post-update operator alignment.** The output of every TTT layer after its input-dependent inner update
  is aligned with the softmax attention output of the pretrained teacher.
- **Exact differentiation through the inner update**, so that the fit shapes both the initial parameters
  and the adaptation they induce.
- **Memory-efficient layer-wise calibration.** Each layer is fitted on the teacher's own activations, which
  are captured once on a few thousand unlabeled images and streamed from host memory.

The converted models are close to their teachers without any end-to-end fine-tuning, and a short
fine-tuning reaches the accuracy of the original T⁵ recipe at a fraction of its cost.

## Results

**ImageNet-1K classification** (top-1, zero epochs = after the ET⁵ fit only)

| Model | Teacher | Random, 0 ep | ET⁵, 0 ep | Random, 5 ep | ET⁵, 5 ep | T⁵, 30 ep |
|---|---|---|---|---|---|---|
| T⁵-Tiny | 72.05 | 0.34 | 70.41 | 69.84 | 71.12 | 71.19 |
| T⁵⁺-Tiny | 72.05 | 38.67 | 71.32 | 71.25 | 71.62 | 72.06 |
| T⁵-Small | 79.83 | 0.10 | 78.10 | 77.71 | 78.95 | – |
| T⁵⁺-Small | 79.83 | 56.05 | 78.93 | 78.68 | 79.05 | – |
| T⁵-Base | 81.80 | 0.10 | 80.74 | 80.24 | 81.15 | – |
| T⁵⁺-Base | 81.80 | 67.57 | 81.25 | 80.95 | 81.24 | – |

**Generation**

| Model | Setting | Result |
|---|---|---|
| DiT-XL/2, ImageNet 256² | ET⁵ + 5 epochs | FID-50K 2.50 (DiT⁵, 8 epochs: 2.48) |
| SD3.5-Medium, 1024² | ET⁵, no fine-tuning | DPG-Bench 84.23 (teacher 84.16), 2.3 H100 GPU-hours |
| SD3.5-Medium, 1024² | ET⁵ + 800 LoRA steps | DPG-Bench 85.46, GenEval 0.71 |

ET⁵ also converts DeiT-III-L, DINOv2-L, CLIP-L, SigLIP-L and DINOv3-7B close to their teachers without
fine-tuning, and it ranks TTT architectures without training them (see the paper).

## Installation

```bash
git clone --recursive https://github.com/KwongFuk/idea-ET5.git et5 && cd et5
conda create -n et5 python=3.10 -y && conda activate et5
pip install -r requirements.txt            # classification
pip install -r requirements-generation.txt # DiT and SD3.5 (optional)
```

The T⁵ model code is used as a git submodule in `third_party/Transformer-to-TTT`
(run `git submodule update --init` if you cloned without `--recursive`).

## Classification

Prepare ImageNet in the standard `train/` and `val/` class-folder layout and download the teacher
checkpoints: the GAP DeiT-Tiny released with [T⁵](https://github.com/LeapLabTHU/Transformer-to-TTT) and the
public [DeiT](https://github.com/facebookresearch/deit) Small and Base checkpoints.

**Convert without fine-tuning.** The calibration images of the paper are listed in
`configs/imagenet/calib8192.txt`.

```bash
# T5-Tiny and T5+-Tiny
python scripts/convert_vit.py --model t5_tiny --arch swiglu-in-dwcqk \
    --teacher deit_tiny_wo_cls.pth --imagenet /path/to/imagenet --holdout 1024 --out t5_tiny_et5.pt
python scripts/convert_vit.py --model t5_tiny --arch swiglu-in-dwcqk-nat5 \
    --teacher deit_tiny_wo_cls.pth --imagenet /path/to/imagenet --holdout 1024 --out t5p_tiny_et5.pt

# T5-Small and T5+-Base, teacher activations kept in host memory
python scripts/convert_vit.py --model deit_small --teacher deit_small_patch16_224-cd65a155.pth \
    --imagenet /path/to/imagenet --host-capture --out t5_small_et5.pt
python scripts/convert_vit.py --model deit_base_nat5 --teacher deit_base_patch16_224-b5f2ef4d.pth \
    --imagenet /path/to/imagenet --host-capture --out t5p_base_et5.pt
```

Useful options: `--inner-grad fo|hess|mixed` fits with the first-order gradient or with a single
gradient path, `--grad-diag` decomposes the exact gradient, and `--scope at` fits only the new TTT
parameters.

**Evaluate** and **fine-tune**. Fine-tuning uses the T⁵ recipe with logit distillation from the teacher; the per-model settings are in `configs/finetune/`, and `--init random` gives the random-initialization baseline with the same recipe:

```bash
python scripts/eval_vit.py --model t5_tiny --arch swiglu-in-dwcqk --teacher deit_tiny_wo_cls.pth \
    --checkpoint t5_tiny_et5.pt --imagenet /path/to/imagenet
python scripts/finetune_vit.py --model t5_tiny --arch swiglu-in-dwcqk --teacher deit_tiny_wo_cls.pth \
    --init t5_tiny_et5.pt --imagenet /path/to/imagenet --epochs 5 --output runs/t5_tiny
```

**Architecture search without training.** Every candidate gets a short ET⁵ fit and is scored by its
zero-epoch accuracy:

```bash
python scripts/search_arch.py --teacher deit_tiny_wo_cls.pth --imagenet /path/to/imagenet \
    --archs swiglu-in-dwcqk 2layer-in-dwcqk 3layer-in-dwcqk swiglu-in-dwcqk+lepe7 --out-dir search/
```

The architecture string is `<inner>-<knorm>-<loc>[-nat<k>][+flag...]`; all options are listed in
[`et5/ttt.py`](et5/ttt.py).

## Image generation

- DiT-XL/2 → DiT⁵: [docs/DIT.md](docs/DIT.md)
- Stable Diffusion 3.5 Medium → SD3.5-T⁵: [docs/SD35.md](docs/SD35.md)

## Model Zoo

Released weights will be listed here.

| Model | Initialization | Fine-tuning | Top-1 / metric | Download |
|---|---|---|---|---|
| T⁵-Tiny | ET⁵ | 0 / 5 epochs | 70.41 / 71.12 | coming soon |
| T⁵⁺-Tiny | ET⁵ | 0 / 5 epochs | 71.32 / 71.62 | coming soon |
| T⁵-Small, T⁵⁺-Small | ET⁵ | 0 / 5 epochs | see table above | coming soon |
| T⁵-Base, T⁵⁺-Base | ET⁵ | 0 / 5 epochs | see table above | coming soon |
| DiT⁵-XL/2 | ET⁵ | 0 / 5 epochs | FID-50K 2.50 at 5 epochs | coming soon |
| SD3.5-T⁵ Medium | ET⁵ | 0 / 800 LoRA steps | DPG-Bench 84.23 / 85.46 | coming soon |

## Repository structure

```text
et5/
  ttt.py         TTT attention with configurable inner model, key normalization and locality
  vit.py         DeiT teachers and T5 / T5+ students that inherit all pretrained weights
  calibrate.py   activation capture and the layer-wise ET5 fit
  finetune.py    fine-tuning recipe with knowledge distillation
  dit.py, sd35.py   conversion and calibration for DiT-XL/2 and SD3.5 Medium
scripts/         command-line entry points
configs/         calibration image lists and training recipes
docs/            project page and generation guides
third_party/     T5 code (git submodule)
```

## Acknowledgements

This code builds on [T⁵](https://github.com/LeapLabTHU/Transformer-to-TTT), [DeiT](https://github.com/facebookresearch/deit),
[DiT](https://github.com/facebookresearch/DiT), [NATTEN](https://github.com/SHI-Labs/NATTEN) and
[diffusers](https://github.com/huggingface/diffusers).

## Citation

```bibtex
@article{guo2026et5,
  title   = {{ET$^5$}: Efficient Initialization for Linearizing Vision Transformers with Test-Time Training},
  author  = {Guo, Guangfu and Lu, Xiaoqian and Pang, Linsey and Yao, Weiran and Chen, Haolin and Cheng, Long and Liu, Kunpeng},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). Model weights derived from third-party models follow the licenses of those
models. The SD3.5 files contain the new TTT parameters and the refitted attention projections of the
replaced blocks, which fall under the Stability AI Community License of SD3.5 Medium.
