"""Torch Dataset + transform pipelines for wafer maps.

Rendering ({0,1,2} map -> 224x224x3 uint8) is done lazily here so we never have to
cache tens of GB of images. Augmentation (train only) implements the paper's §3.1 set:
RandomRotation, RandomCrop(+Resize), GaussianBlur, RandomHorizontal/VerticalFlip,
RandomErasing. Class balancing to 10k/class is handled upstream by an oversampled
index list (see splits.oversample_to_target), not here.
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset

from .preprocess import render


def build_transforms(cfg: dict, train: bool):
    """Compose the transform pipeline from config. Returns a callable PIL->tensor."""
    from torchvision import transforms as T

    size = cfg["render"]["size"]
    mean = cfg["render"]["normalize_mean"]
    std = cfg["render"]["normalize_std"]
    normalize = cfg["models"].get("pretrained", False)  # only normalize when using ImageNet weights

    if train:
        a = cfg["augment"]
        ops = [
            T.RandomRotation(a["random_rotation_deg"], fill=0),
            T.RandomResizedCrop(size, scale=tuple(a["random_crop_scale"]), antialias=True),
            T.RandomHorizontalFlip(a["random_horizontal_flip"]),
            T.RandomVerticalFlip(a["random_vertical_flip"]),
            T.GaussianBlur(a["gaussian_blur_kernel"], sigma=tuple(a["gaussian_blur_sigma"])),
            T.ToTensor(),
        ]
        if normalize:
            ops.append(T.Normalize(mean, std))
        ops.append(T.RandomErasing(p=a["random_erasing_p"]))  # operates on tensors
        return T.Compose(ops)

    ops = [T.ToTensor()]
    if normalize:
        ops.append(T.Normalize(mean, std))
    return T.Compose(ops)


class WaferDataset(Dataset):
    """Indexable view over (maps, labels) for a given set of (possibly oversampled) indices."""

    def __init__(self, maps, labels, indices, cfg: dict, train: bool):
        self.maps = maps
        self.labels = labels
        self.indices = np.asarray(indices)
        self.cfg = cfg
        self.train = train
        self.transform = build_transforms(cfg, train)
        self._size = cfg["render"]["size"]
        self._encoding = cfg["render"]["encoding"]
        self._interp = cfg["render"]["resize_interp"]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        from PIL import Image

        real = self.indices[i]
        img = render(self.maps[real], size=self._size, encoding=self._encoding, interp=self._interp)
        pil = Image.fromarray(img, mode="RGB")
        x = self.transform(pil)
        y = int(self.labels[real])
        return x, y
