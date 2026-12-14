"""Convert a pretrained DeiT into a TTT model with ET5, without end-to-end fine-tuning.

Example (T5-Tiny, paper setting):
  python scripts/convert_vit.py --model t5_tiny --teacher deit_tiny_wo_cls.pth \
      --imagenet /path/to/imagenet --steps 30000 --out t5_tiny_et5.pt

  --model t5_tiny --arch swiglu-in-dwcqk-nat5      T5+-Tiny
  --model deit_small_nat5 --host-capture          T5+-Small (activations kept in host memory)
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et5.calibrate import INHERITED_ATTN, NEW, GradClip, attn_relerr, fit_layer, rel, teacher_io  # noqa: E402
from et5.data import load_images, top1, val_loader  # noqa: E402
from et5.ttt import ArchTTT  # noqa: E402
from et5.vit import build_models  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'imagenet'


def grad_diag(attn, X, Y, batches=4, batch=32):
    """Split the exact outer gradient into direct (first-order), Hessian and mixed parts."""
    names = [n for n, _ in attn.named_parameters()]
    params = [p for _, p in attn.named_parameters()]
    req = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
    gen = torch.Generator(device='cpu').manual_seed(4242)
    acc = {m: [torch.zeros_like(p) for p in params] for m in ('exact', 'fo', 'hess', 'mixed')}
    dev = params[0].device
    for _ in range(batches):
        idx = torch.randint(len(X), (batch,), generator=gen).to(X.device)
        x, y = X[idx].to(dev), Y[idx].to(dev)
        for m in acc:
            attn.first_order = m == 'fo'; attn.grad_path = m if m in ('hess', 'mixed') else None
            for a, g in zip(acc[m], torch.autograd.grad(rel(attn(x), y), params, allow_unused=True)):
                if g is not None:
                    a += g / batches
    attn.first_order = False; attn.grad_path = None
    for p, r in zip(params, req):
        p.requires_grad_(r)
    out = {}
    groups = {'all': lambda n: True, 'new': lambda n: n in NEW, 'qkv': lambda n: n.startswith('qkv.'),
              'inherited': lambda n: n in INHERITED_ATTN}
    for gname, sel in groups.items():
        ix = [i for i, n in enumerate(names) if sel(n)]
        if not ix:
            continue
        flat = {m: torch.cat([acc[m][i].flatten() for i in ix]).double() for m in acc}
        d, h, mx, ex = flat['fo'], flat['hess'] - flat['fo'], flat['mixed'] - flat['fo'], flat['exact']
        cos = lambda a, b: float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))
        out[gname] = {'norm_exact': float(ex.norm()), 'norm_direct': float(d.norm()), 'norm_hess': float(h.norm()),
                      'norm_mixed': float(mx.norm()), 'cos_exact_direct': cos(ex, d), 'cos_exact_hess': cos(ex, h),
                      'cos_exact_mixed': cos(ex, mx)}
    return out


@torch.no_grad()
def kl_to_teacher(model, images, t_logits, batch=128):
    tot = 0.
    for s in range(0, len(images), batch):
        tot += F.kl_div(F.log_softmax(model(images[s:s + batch]), -1), F.log_softmax(t_logits[s:s + batch], -1),
                        log_target=True, reduction='sum').item()
    return tot / len(images)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='t5_tiny', help='t5_tiny | deit_small[_nat5] | deit_base[_nat5]')
    ap.add_argument('--arch', default=None, help='ArchTTT architecture for t5_tiny, e.g. swiglu-in-dwcqk-nat5')
    ap.add_argument('--teacher', required=True, help='teacher checkpoint (.pth)')
    ap.add_argument('--imagenet', required=True, help='ImageNet root with train/ and val/')
    ap.add_argument('--calib-list', default=str(CONFIGS / 'calib8192.txt'))
    ap.add_argument('--holdout-list', default=str(CONFIGS / 'holdout1024.txt'))
    ap.add_argument('--calib', type=int, default=8192, help='number of calibration images')
    ap.add_argument('--holdout', type=int, default=128, help='number of held-out images for layer errors')
    ap.add_argument('--steps', type=int, default=30000, help='Adam steps per layer')
    ap.add_argument('--scope', choices=('aa', 'at'), default='aa', help='aa: new + inherited qkv/proj; at: new only')
    ap.add_argument('--lr-new', type=float, default=1e-3)
    ap.add_argument('--lr-inherited', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--grad-clip', type=float, default=0., help='0 = unclipped (default); 1.0 to refit a diverged fit')
    ap.add_argument('--inner-grad', choices=('exact', 'fo', 'hess', 'mixed'), default='exact',
                    help='exact differentiation through the inner update, first-order, or a single gradient path')
    ap.add_argument('--grad-diag', action='store_true', help='gradient decomposition at layers 0/5/11 (ArchTTT only)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the randomly initialized new tensors')
    ap.add_argument('--host-capture', action='store_true', help='keep teacher activations in host memory')
    ap.add_argument('--crop-pct', type=float, default=.875)
    ap.add_argument('--no-val', action='store_true')
    ap.add_argument('--out', required=True, help='output checkpoint')
    ap.add_argument('--report', default=None, help='JSON report (default: <out>.json)')
    args = ap.parse_args()
    if args.model == 't5_tiny' and args.arch is None:
        args.arch = 'swiglu-in-dwcqk'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    teacher, student0, inventory = build_models(args.model, args.teacher, seed=args.seed, arch=args.arch)
    teacher, student0 = teacher.to(device).eval(), student0.to(device).eval()
    new_keys = set(inventory['new_keys'])

    train = Path(args.imagenet) / 'train'
    store = 'cpu' if args.host_capture else None
    Ic = load_images(train, args.calib_list, args.calib, 'cpu' if args.host_capture else device, crop_pct=args.crop_pct)
    Ih = load_images(train, args.holdout_list, args.holdout, device, crop_pct=args.crop_pct)
    _, Xc, Yc, _ = teacher_io(teacher, Ic, device, store=store)
    _, Xh, Yh, Lh = teacher_io(teacher, Ih, device)
    del Ic
    report = dict(model=args.model, arch=args.arch, args=vars(args), new_parameters=inventory['new_parameters'],
                  capture_seconds=time.time() - t0)

    model = copy.deepcopy(student0)
    arch_blocks = [b.attn for b in model.blocks if isinstance(b.attn, ArchTTT)]
    if args.inner_grad != 'exact' and len(arch_blocks) != len(model.blocks):
        raise SystemExit('--inner-grad other than exact needs an ArchTTT model (--model t5_tiny)')
    diag_layers = (0, 5, 11)
    if args.grad_diag:
        with torch.enable_grad():
            report['grad_diag_init'] = {l: grad_diag(student0.blocks[l].attn, Xc[l], Yc[l]) for l in diag_layers}
    for a in arch_blocks:
        a.first_order = args.inner_grad == 'fo'
        a.grad_path = args.inner_grad if args.inner_grad in ('hess', 'mixed') else None
    ts = time.time(); layers = []
    for l, blk in enumerate(model.blocks):
        rec = {'layer': l, 'holdout_relerr_before': attn_relerr(blk.attn, Xh[l], Yh[l])}
        clip = GradClip(args.grad_clip)
        with torch.enable_grad():
            rec['loss_trace'] = fit_layer(blk, Xc[l].to(device), Yc[l].to(device), args.steps, args.lr_new,
                                          args.lr_inherited, args.batch, seed=1000 + l, scope=args.scope, clip=clip)
        rec.update(clip.summary())
        rec['holdout_relerr'] = attn_relerr(blk.attn, Xh[l], Yh[l])
        layers.append(rec)
        print(f'layer {l}: held-out relative error {rec["holdout_relerr_before"]:.4f} -> {rec["holdout_relerr"]:.4f}', flush=True)
    report['fit_seconds'] = time.time() - ts
    if args.grad_diag:
        with torch.enable_grad():
            report['grad_diag_fitted'] = {l: grad_diag(model.blocks[l].attn, Xc[l], Yc[l]) for l in diag_layers}
    for a in arch_blocks:
        a.first_order = False; a.grad_path = None
    model.eval()

    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ref = student0.state_dict()
    for k in state:
        if k not in new_keys and not torch.equal(state[k], ref[k].cpu()):
            if args.scope != 'aa' or not any(k.endswith('attn.' + s) for s in INHERITED_ATTN):
                raise RuntimeError('tensor outside the fitted scope changed: ' + k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': state, 'config': {'model': args.model, 'arch': args.arch, 'seed': args.seed}}, args.out)
    report['layers'] = layers
    report['holdout_kl_to_teacher'] = kl_to_teacher(model, Ih, Lh)
    if not args.no_val:
        report['val_top1'] = top1(model, val_loader(Path(args.imagenet) / 'val', crop_pct=args.crop_pct), device)
        print(f'ImageNet val top-1: {report["val_top1"]:.2f}', flush=True)
    report['wall_seconds'] = time.time() - t0
    Path(args.report or args.out + '.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
