"""CSV-based dataset for KidGuard training (no folder copies).

Rows come from data/metadata.csv; images are read from their `path`.
Nudity images are only decoded into tensors here; nothing is ever saved or
shown (CLAUDE.md).

Transforms:
  train      RandomResizedCrop -> flip -> ColorJitter -> rotation -> JPEG
             re-compression -> occasional GaussianBlur -> mean/std
  composite  (v2) with probability p the image is first pasted into a square
             region of a train-split UI screenshot, then resized (no crop)
             and augmented like train
  crop       Resize(256) + CenterCrop(224)          (val during training)
  letterbox  pad to square with black + Resize(224)  (extra eval at the end)
"""

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


def read_rows(metadata: str | Path, split: str, classes: list[str]) -> list[dict]:
    with open(metadata, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split and r["label"] in classes]


def sample_per_class(rows: list[dict], classes: list[str], per_class: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for c in classes:
        rc = sorted((r for r in rows if r["label"] == c), key=lambda r: r["path"])
        out += rng.sample(rc, min(per_class, len(rc)))
    return out


class MetadataDataset(Dataset):
    def __init__(self, rows: list[dict], classes: list[str], transform):
        self.paths = [r["path"] for r in rows]
        self.targets = [classes.index(r["label"]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.targets[i]


def paste_into_frame(img: Image.Image, frame: Image.Image, scale, rng=random) -> Image.Image:
    """Screen composite: a random square region of a UI screenshot (side = the frame's shorter side,
    like the center crop the app sees) with `img` pasted at a random size and position."""
    w_f, h_f = frame.size
    s = min(w_f, h_f)
    top = rng.randint(0, h_f - s) if h_f > s else 0
    left = rng.randint(0, w_f - s) if w_f > s else 0
    square = frame.crop((left, top, left + s, top + s))
    w, h = img.size
    k = rng.uniform(*scale) * s / max(w, h)
    nw, nh = max(1, min(s, round(w * k))), max(1, min(s, round(h * k)))
    square.paste(img.resize((nw, nh), Image.BILINEAR), (rng.randint(0, s - nw), rng.randint(0, s - nh)))
    return square


class CompositeDataset(MetadataDataset):
    """Training set where, with probability p, the image is pasted into a train-split UI screenshot
    (paste_into_frame) and keeps its own label: teaches content INSIDE an app screen. Composites are
    built in memory only and never saved."""

    def __init__(self, rows, classes, transform, comp_transform, frame_paths: list[str], p: float, scale,
                 safe_pool: list[str] | None = None, safe_pool_p: float = 0.0):
        super().__init__(rows, classes, transform)
        self.comp_transform, self.frames, self.p, self.scale = comp_transform, frame_paths, p, tuple(scale)
        # safe composites: paste a safe photo of people (pool) instead of the sample itself, with prob safe_pool_p
        self.safe_idx = classes.index("safe")
        self.safe_pool, self.safe_pool_p = safe_pool or [], safe_pool_p

    def __getitem__(self, i: int):
        if self.frames and random.random() < self.p:
            path = self.paths[i]
            if self.targets[i] == self.safe_idx and self.safe_pool and random.random() < self.safe_pool_p:
                path = random.choice(self.safe_pool)  # still safe: label unchanged
            with Image.open(path) as im:
                img = im.convert("RGB")
            with Image.open(random.choice(self.frames)) as fr:
                frame = fr.convert("RGB")
            return self.comp_transform(paste_into_frame(img, frame, self.scale)), self.targets[i]
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.targets[i]


class PadToSquare(torch.nn.Module):
    """Pad a CHW uint8 image with black to a centred square (letterbox)."""

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h, w = img.shape[-2:]
        s = max(h, w)
        left, top = (s - w) // 2, (s - h) // 2
        return F.pad(img, (left, s - w - left, top, s - h - top), value=0)


def _finish(mean, std) -> list:
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=list(mean), std=list(std))]


def train_transform(cfg: dict, mean, std) -> v2.Compose:
    a, size = cfg["augment"], cfg["model"]["img_size"]
    return v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(size, scale=tuple(a["rrc_scale"]), antialias=True),
        v2.RandomHorizontalFlip(a["hflip"]),
        v2.ColorJitter(*a["color_jitter"]),
        v2.RandomRotation(a["rotation"]),
        v2.JPEG(tuple(a["jpeg_quality"])),
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=tuple(a["blur_sigma"]))], p=a["blur_p"]),
        *_finish(mean, std),
    ])


def composite_transform(cfg: dict, mean, std) -> v2.Compose:
    """For screen composites: no RandomResizedCrop (it could cut the pasted content away)."""
    a, size = cfg["augment"], cfg["model"]["img_size"]
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((size, size), antialias=True),
        v2.RandomHorizontalFlip(a["hflip"]),
        v2.ColorJitter(*a["color_jitter"]),
        v2.RandomRotation(a["rotation"]),
        v2.JPEG(tuple(a["jpeg_quality"])),
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=tuple(a["blur_sigma"]))], p=a["blur_p"]),
        *_finish(mean, std),
    ])


def crop_transform(cfg: dict, mean, std) -> v2.Compose:
    return v2.Compose([v2.ToImage(), v2.Resize(cfg["eval"]["resize"], antialias=True),
                       v2.CenterCrop(cfg["model"]["img_size"]), *_finish(mean, std)])


def letterbox_transform(cfg: dict, mean, std) -> v2.Compose:
    size = cfg["model"]["img_size"]
    return v2.Compose([v2.ToImage(), PadToSquare(), v2.Resize((size, size), antialias=True), *_finish(mean, std)])


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds: Dataset, cfg: dict, train: bool, seed: int) -> DataLoader:
    lc = cfg["loader"]
    nw = int(lc["num_workers"])
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        drop_last=train,
        num_workers=nw,
        pin_memory=bool(lc["pin_memory"]),
        persistent_workers=bool(lc["persistent_workers"]) and nw > 0,
        prefetch_factor=int(lc["prefetch_factor"]) if nw > 0 else None,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
