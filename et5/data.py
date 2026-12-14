"""ImageNet loading with the DeiT evaluation transform."""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


def eval_transform(size=224, crop_pct=.875):
    return transforms.Compose([
        transforms.Resize(int(size / crop_pct), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225))])


class ImageList(Dataset):
    """Images listed by path relative to ``root`` (one per line), with the evaluation transform."""

    def __init__(self, root, list_file, size=224, crop_pct=.875):
        self.root = Path(root)
        self.paths = [l.strip() for l in Path(list_file).read_text().splitlines() if l.strip()]
        self.transform = eval_transform(size, crop_pct)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            return self.transform(im.convert('RGB')), 0


def load_images(root, list_file, limit=None, device='cpu', workers=6, size=224, crop_pct=.875):
    """Stack the listed images into one tensor (N, 3, size, size)."""
    ds = ImageList(root, list_file, size, crop_pct)
    if limit:
        ds = torch.utils.data.Subset(ds, range(limit))
    return torch.cat([x for x, _ in DataLoader(ds, batch_size=64, num_workers=workers)]).to(device)


def val_loader(root, batch=128, workers=8, size=224, crop_pct=.875):
    """ImageNet validation set in the standard class-folder layout."""
    return DataLoader(datasets.ImageFolder(root, eval_transform(size, crop_pct)), batch_size=batch, num_workers=workers)


@torch.no_grad()
def top1(model, loader, device):
    correct = total = 0
    for images, labels in loader:
        correct += (model(images.to(device)).argmax(-1).cpu() == labels).sum().item(); total += len(labels)
    return 100 * correct / total
