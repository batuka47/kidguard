"""Run a KidGuard checkpoint (training/train.py) in the desktop prototype.

    from own_model import OwnModel
    m = OwnModel("models/mnv3_v1/best.pt")   # uses thresholds.json next to the checkpoint
    probs = m.predict(pil_image)             # {"safe": .., "nudity": .., "violence": ..} (softmax)
    level = m.level(probs)                   # 0 Low (log only), 1 Medium (blur), 2 High (block)

Preprocessing is the training eval transform: shorter side -> 256, center crop
224, the checkpoint's mean/std. On a desktop monitor that is the middle ~half
of the screen width. Risk level per class c: Medium if p_c >= t_medium,
High if p_c >= t_high (thresholds.json, fitted on val); the frame's level is
the max over the unsafe classes. thresholds.json also holds the window rule
(act only if >= 3 of the last 5 frames are at that level), used by main.py.

Demo:
    python prototype/own_model.py prototype/test_images/safe/IMG_4905.PNG --model models/mnv3_v1/best.pt
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import timm  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

LEVELS = ("Low", "Medium", "High")
DEFAULT_MODEL = Path("models/mnv3_v1/best.pt")


class OwnModel:
    def __init__(self, checkpoint: str | Path, thresholds: str | Path | None = None, device: str = "auto"):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise SystemExit(f"checkpoint not found: {checkpoint} (train it first, see training/train.py)")
        th_path = Path(thresholds) if thresholds else checkpoint.with_name("thresholds.json")
        if not th_path.is_file():
            raise SystemExit(f"thresholds not found: {th_path} (run training/thresholds.py)")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.classes = list(ck["classes"])
        self.name, self.epoch = checkpoint.parent.name, ck["epoch"]
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        self.model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(self.classes),
                                       drop_rate=float(cfg["model"]["drop_rate"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        th = json.loads(th_path.read_text(encoding="utf-8"))
        self.thresholds = th["classes"]
        self.window = th.get("window", {"size": 5, "trigger_count": 3, "clear_count": 3})
        self.tf = v2.Compose([v2.ToImage(), v2.Resize(int(cfg["eval"]["resize"]), antialias=True),
                              v2.CenterCrop(int(ck["img_size"])), v2.ToDtype(torch.float32, scale=True),
                              v2.Normalize(mean=list(ck["mean"]), std=list(ck["std"]))])
        self.backend = f"{self.name} (epoch {self.epoch})"
        self.frames, self.total_ms = 0, 0.0
        self.predict(Image.new("RGB", (640, 360), (128, 128, 128)))  # warm-up (CUDA / cuDNN set-up)
        self.frames, self.total_ms = 0, 0.0

    @torch.inference_mode()
    def predict(self, img: Image.Image) -> dict:
        t0 = time.perf_counter()
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            p = torch.softmax(self.model(x).float(), -1)[0].cpu().tolist()
        self.total_ms += (time.perf_counter() - t0) * 1000
        self.frames += 1
        return dict(zip(self.classes, p))

    def level(self, probs: dict) -> int:
        lvl = 0
        for c, t in self.thresholds.items():
            if probs[c] >= t["t_high"]:
                lvl = max(lvl, 2)
            elif probs[c] >= t["t_medium"]:
                lvl = max(lvl, 1)
        return lvl

    def describe(self) -> str:
        th = ", ".join(f"{c} {t['t_medium']:.3f}/{t['t_high']:.3f}" for c, t in self.thresholds.items())
        w = self.window
        return (f"model {self.name} epoch {self.epoch} on {self.device}; thresholds (blur/block) {th}; "
                f"window {w['trigger_count']} of {w['size']}, clear after {w['clear_count']} Low frames")

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.frames if self.frames else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a KidGuard checkpoint on image files.")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()
    m = OwnModel(args.model)
    print(m.describe())
    for p in args.images:
        with Image.open(p) as im:
            probs = m.predict(im)
        print(f"{p.name}: {LEVELS[m.level(probs)]:6s} " + "  ".join(f"{c}={v:.3f}" for c, v in probs.items()))
    print(f"Summary: {m.frames} images, average {m.avg_ms:.1f} ms per image (inference incl. preprocessing)")


if __name__ == "__main__":
    main()
