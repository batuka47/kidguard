"""Phase 6 evaluation of a trained checkpoint (val / test splits, or a folder of screenshots).

Split mode (center crop = the training preprocessing):
    python training/evaluate.py --splits val test
  -> reports/preds_<split>.csv   all metadata columns + p_<class> + pred
     reports/eval_<split>.md      accuracy, macro-F1, per-class P/R/F1, confusion,
                                  breakdowns (source, subcat, subtype, review_status),
                                  safe -> nudity errors by source and original label
     reports/confusion_<split>.png, reports/pr_<split>.png
  Test is reported twice: all, and without the test-only UnsafeBench images
  (a different image style that was never trained on).

Folder mode (screenshots in <root>/<class>/; gore/ counts as violence):
    python training/evaluate.py --folder prototype/test_images --preprocess crop letterbox twocrop
  -> reports/preds_prototype.csv, reports/prototype_preprocess.md
  crop      Resize(256) + CenterCrop(224)
  letterbox black pad to a square + Resize(224)
  twocrop   top + bottom square (left + right for landscape), each resized to 224;
            unsafe probabilities = max over the two squares, p_safe = min

Images are only decoded into tensors; nothing is shown or saved as an image.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_recall_fscore_support  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from dataset import MetadataDataset, crop_transform, letterbox_transform, make_loader, read_rows  # noqa: E402

TRAINABLE_UNSAFEBENCH = {"Unsafe__Violence", "Unsafe__Shocking"}  # same rule as scripts/make_splits.py
FOLDER_CLASS = {"safe": "safe", "nudity": "nudity", "violence": "violence", "gore": "violence"}
EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".bmp", ".avif"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLOR = {"nudity": "#f47230", "violence": "#00b894"}
VIEW_STYLE = ["-", "--"]


def is_test_only(r: dict) -> bool:
    return r["source"] == "npdi" or (r["source"] == "unsafebench" and r["orig_label"] not in TRAINABLE_UNSAFEBENCH)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt_rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} ({lo:.2f}-{hi:.2f})"


# --- model ------------------------------------------------------------------------------------------
def load_model(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(ck["classes"]),
                              drop_rate=float(cfg["model"]["drop_rate"]))
    model.load_state_dict(ck["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    return model, ck


@torch.no_grad()
def predict_probs(model, loader, device, classes: list[str]) -> np.ndarray:
    """Softmax probabilities; inputs of shape (B, n_crops, 3, H, W) are combined over the crops:
    p_safe = min, every unsafe p = max."""
    safe = classes.index("safe")
    out = []
    for x, _ in loader:
        multi = x.ndim == 5
        b, n = x.shape[0], (x.shape[1] if multi else 1)
        x = x.reshape(b * n, *x.shape[-3:]).to(device, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.softmax(model(x).float(), -1).reshape(b, n, -1)
        comb = p.max(1).values
        comb[:, safe] = p[:, :, safe].min(1).values
        out.append(comb.cpu())
    return torch.cat(out).numpy()


# --- metrics + report pieces ---------------------------------------------------------------------------
def overall_lines(y, pred, classes, title) -> list[str]:
    k = len(classes)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    acc = float((y == pred).mean())
    lines = [f"### {title}", "",
             f"n = {len(y)}, accuracy **{acc:.4f}**, macro-F1 **{f.mean():.4f}**", "",
             "| class | n | precision | recall (95% CI) | F1 |", "|---|---|---|---|---|"]
    for i, c in enumerate(classes):
        tp = int(((y == i) & (pred == i)).sum())
        lines.append(f"| {c} | {int(n[i])} | {p[i]:.4f} | {fmt_rate(tp, int(n[i]))} | {f[i]:.4f} |")
    safe = classes.index("safe")
    s = y == safe
    fp = int((pred[s] != safe).sum())
    lines += ["", f"Safe false-positive rate (safe predicted as any unsafe class): {fmt_rate(fp, int(s.sum()))}", ""]
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    lines += ["| true \\ predicted | " + " | ".join(classes) + " |", "|---" * (k + 1) + "|"]
    lines += [f"| {classes[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]
    return lines + [""]


def breakdown_lines(rows, y, pred, classes, key, title) -> list[str]:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        g = key(r)
        if g:
            groups[(g, r["label"])].append(i)
    if not groups:
        return []
    lines = [f"### {title}", "", "| group | true | n | recall (95% CI) | " + " | ".join(f"-> {c}" for c in classes) + " |",
             "|---" * (4 + len(classes)) + "|"]
    for (g, lab), idx in sorted(groups.items()):
        idx = np.array(idx)
        ci = classes.index(lab)
        k = int((pred[idx] == ci).sum())
        lines.append(f"| {g} | {lab} | {len(idx)} | {fmt_rate(k, len(idx))} | "
                     + " | ".join(str(int((pred[idx] == j).sum())) for j in range(len(classes))) + " |")
    return lines + [""]


def safe_as_lines(rows, y, pred, classes, target: str) -> list[str]:
    safe, t = classes.index("safe"), classes.index(target)
    s_idx = [i for i in range(len(rows)) if y[i] == safe]
    errs = [i for i in s_idx if pred[i] == t]
    lines = [f"### Safe images predicted as {target}: {len(errs)} of {len(s_idx)} safe", ""]
    for name, key in (("source", lambda r: r["source"]),
                      ("source : original label / subcat", lambda r: f"{r['source']} : {r['orig_label'] or '-'}")):
        tot = Counter(key(rows[i]) for i in s_idx)
        err = Counter(key(rows[i]) for i in errs)
        lines += [f"By {name}:", "", f"| {name} | safe images | -> {target} | rate in group | share of these errors |",
                  "|---|---|---|---|---|"]
        for g, v in sorted(err.items(), key=lambda x: -x[1]):
            lines.append(f"| {g} | {tot[g]} | {v} | {v / tot[g]:.3f} | {v / max(len(errs), 1):.1%} |")
        lines.append("")
    return lines


def style_axes(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def plot_confusion(views: dict, classes: list[str], out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, len(views), figsize=(5.2 * len(views), 4.6), dpi=120, squeeze=False)
    for ax, (name, (y, pred)) in zip(axes[0], views.items()):
        cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
        rowp = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rowp, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]}\n{rowp[i, j]:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if rowp[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted", color=TEXT2, fontsize=9)
        ax.set_ylabel("true", color=TEXT2, fontsize=9)
        ax.set_title(f"{name} (n={len(y)})", loc="left", fontsize=10, color=TEXT)
        ax.tick_params(colors=TEXT2, labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title + " - counts and row %", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_pr(views: dict, classes: list[str], out: Path, title: str, targets: dict, thresholds: dict | None = None):
    """views: name -> (y, probs). One panel per unsafe class; argmax point, recall target, thresholds."""
    unsafe = [c for c in classes if c != "safe"]
    fig, axes = plt.subplots(1, len(unsafe), figsize=(6 * len(unsafe), 4.6), dpi=120, squeeze=False)
    for ax, c in zip(axes[0], unsafe):
        ci = classes.index(c)
        for vi, (name, (y, probs)) in enumerate(views.items()):
            pos = y == ci
            prec, rec, _ = precision_recall_curve(pos, probs[:, ci])
            ax.plot(rec, prec, color=CLASS_COLOR.get(c, TEXT), linestyle=VIEW_STYLE[vi % 2], linewidth=2, label=name)
            pred = probs.argmax(1) == ci
            tp = int((pred & pos).sum())
            ax.plot(tp / max(pos.sum(), 1), tp / max(pred.sum(), 1), "o", color=TEXT, markersize=6,
                    markeredgecolor="white", zorder=4, label="argmax" if vi == 0 else None)
            if thresholds and c in thresholds:
                for lvl, mk in (("t_medium", "s"), ("t_high", "D")):
                    t = thresholds[c][lvl]
                    sel = probs[:, ci] >= t
                    tp = int((sel & pos).sum())
                    ax.plot(tp / max(pos.sum(), 1), tp / max(sel.sum(), 1), mk, color=TEXT2, markersize=6,
                            markeredgecolor="white", zorder=4, label=f"{lvl} {t:.3f}" if vi == 0 else None)
        if c in targets:
            ax.axvline(targets[c], color=TEXT2, linestyle=":", linewidth=1)
            ax.text(targets[c], 0.02, f" recall target {targets[c]:.2f}", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("recall", color=TEXT2, fontsize=9)
        ax.set_ylabel("precision", color=TEXT2, fontsize=9)
        ax.set_title(f"{c} vs rest", loc="left", fontsize=10, color=TEXT)
        style_axes(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left", labelcolor=TEXT)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def read_preds(path: Path, classes: list[str]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([classes.index(r["label"]) for r in rows])
    probs = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    return rows, y, probs


def split_views(split: str, rows: list[dict], y: np.ndarray, probs: np.ndarray) -> dict:
    views = {split: np.ones(len(rows), dtype=bool)}
    to = np.array([is_test_only(r) for r in rows], dtype=bool)
    if to.any():
        views = {f"{split} (all)": np.ones(len(rows), dtype=bool),
                 f"{split} without test-only UnsafeBench": ~to}
    return {name: (y[m], probs[m]) for name, m in views.items()} | {"_masks": views}


# --- split mode ----------------------------------------------------------------------------------------
def eval_split(model, ck, split: str, device, reports: Path, targets: dict) -> None:
    cfg, classes = ck["config"], list(ck["classes"])
    rows = read_rows(cfg["data"]["metadata"], split, classes)
    loader = make_loader(MetadataDataset(rows, classes, crop_transform(cfg, ck["mean"], ck["std"])), cfg,
                         train=False, seed=0)
    t0 = time.perf_counter()
    probs = predict_probs(model, loader, device, classes)
    dt = time.perf_counter() - t0
    pred = probs.argmax(1)
    y = np.array([classes.index(r["label"]) for r in rows])

    out_csv = reports / f"preds_{split}.csv"
    cols = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + [f"p_{c}" for c in classes] + ["pred"])
        for r, p, k in zip(rows, probs, pred):
            w.writerow([r[c] for c in cols] + [f"{v:.5f}" for v in p] + [classes[k]])

    views = split_views(split, rows, y, probs)
    masks = views.pop("_masks")
    lines = [f"# Evaluation: {split}", "",
             f"Checkpoint `{ck.get('path', '')}` (epoch {ck['epoch']}), preprocessing: Resize({cfg['eval']['resize']}) + "
             f"CenterCrop({cfg['model']['img_size']}), decision: argmax. {len(rows)} images, "
             f"{len(rows) / dt:.0f} img/s. Per-image predictions: `{out_csv.as_posix()}`.", "",
             "## Overall", ""]
    for name, (yy, pp) in views.items():
        lines += overall_lines(yy, pp.argmax(1), classes, name)
    lines += ["## Breakdowns (all images of the split)", ""]
    lines += breakdown_lines(rows, y, pred, classes, lambda r: r["source"], "By source")
    lines += breakdown_lines(rows, y, pred, classes, lambda r: r["subcat"], "By own-screenshot subcat")
    lines += breakdown_lines(rows, y, pred, classes, lambda r: r["subtype"], "Violence by subtype")
    lines += breakdown_lines(rows, y, pred, classes, lambda r: r["review_status"], "By review status")
    lines += breakdown_lines(rows, y, pred, classes,
                             lambda r: f"{r['source']} : {r['orig_label']}" if r["source"] == "unsafebench" else "",
                             "UnsafeBench by original category")
    lines += ["## Error analysis", ""]
    lines += safe_as_lines(rows, y, pred, classes, "nudity")
    lines += safe_as_lines(rows, y, pred, classes, "violence")
    (reports / f"eval_{split}.md").write_text("\n".join(lines), encoding="utf-8")

    plot_confusion({k: (v[0], v[1].argmax(1)) for k, v in views.items()}, classes,
                   reports / f"confusion_{split}.png", f"Confusion matrix, {split} (center crop, argmax)")
    plot_pr(views, classes, reports / f"pr_{split}.png", f"Precision-recall, {split} (center crop)", targets)
    acc = float((pred == y).mean())
    print(f"{split}: {len(rows)} images, accuracy {acc:.4f}, {len(rows) / dt:.0f} img/s -> {out_csv}, "
          f"eval_{split}.md, confusion_{split}.png, pr_{split}.png")


# --- folder mode ---------------------------------------------------------------------------------------
class TwoCrop(torch.nn.Module):
    """Top + bottom squares of a portrait image (left + right for landscape), each resized."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h, w = img.shape[-2:]
        s = min(h, w)
        if h >= w:
            parts = [img[..., :s, :], img[..., h - s:, :]]
        else:
            parts = [img[..., :, :s], img[..., :, w - s:]]
        return torch.stack([v2.functional.resize(p, [self.size, self.size], antialias=True) for p in parts])


class FolderDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.items[i][0]) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        return (x if x.ndim == 4 else x.unsqueeze(0)), 0


def folder_transform(name: str, cfg: dict, mean, std):
    if name == "crop":
        return crop_transform(cfg, mean, std)
    if name == "letterbox":
        return letterbox_transform(cfg, mean, std)
    if name == "twocrop":
        return v2.Compose([v2.ToImage(), TwoCrop(cfg["model"]["img_size"]), v2.ToDtype(torch.float32, scale=True),
                           v2.Normalize(mean=list(mean), std=list(std))])
    raise SystemExit(f"unknown preprocess '{name}'")


def risk_levels(probs: np.ndarray, classes: list[str], th: dict) -> np.ndarray:
    """0 = Low, 1 = Medium, 2 = High (max over unsafe classes)."""
    lvl = np.zeros(len(probs), dtype=int)
    for c, t in th.items():
        p = probs[:, classes.index(c)]
        lvl = np.maximum(lvl, np.where(p >= t["t_high"], 2, np.where(p >= t["t_medium"], 1, 0)))
    return lvl


def eval_folder(model, ck, root: Path, preprocess: list[str], device, reports: Path, thresholds_path: Path) -> None:
    cfg, classes = ck["config"], list(ck["classes"])
    items = []
    for folder, cls in FOLDER_CLASS.items():
        d = root / folder
        if d.is_dir():
            items += [(p, folder, cls) for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]
    th = json.loads(thresholds_path.read_text(encoding="utf-8"))["classes"] if thresholds_path.is_file() else None
    y = np.array([classes.index(c) for _, _, c in items])
    folders = np.array([f for _, f, _ in items])
    safe = classes.index("safe")
    res = {}
    for name in preprocess:
        loader = DataLoader(FolderDataset(items, folder_transform(name, cfg, ck["mean"], ck["std"])), batch_size=32,
                            num_workers=4, pin_memory=True)
        res[name] = predict_probs(model, loader, device, classes)
    with (reports / "preds_prototype.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "folder", "label", "preprocess"] + [f"p_{c}" for c in classes] + ["pred"]
                   + (["risk"] if th else []))
        for name, probs in res.items():
            lv = risk_levels(probs, classes, th) if th else None
            for i, (p, folder, cls) in enumerate(items):
                w.writerow([p.name, folder, cls, name] + [f"{v:.5f}" for v in probs[i]] + [classes[probs[i].argmax()]]
                           + ([["Low", "Medium", "High"][lv[i]]] if th else []))

    counts = Counter(folders.tolist())
    lines = ["# Prototype screenshots: preprocessing comparison", "",
             f"`{root.as_posix()}`: " + ", ".join(f"{k} {v}" for k, v in counts.items())
             + " (gore/ counts as violence; there are no nudity screenshots, so nudity recall cannot be measured "
               "here). Model: center-crop trained checkpoint, epoch " + str(ck["epoch"]) + ".", "",
             "## Argmax decision", "",
             "| preprocess | recall safe | recall violence (all) | of which gore/ | safe FPR | safe -> nudity | safe -> violence |",
             "|---|---|---|---|---|---|---|"]
    vio = classes.index("violence")
    for name, probs in res.items():
        pred = probs.argmax(1)
        s, v, g = y == safe, y == vio, folders == "gore"
        lines.append(f"| {name} | {fmt_rate(int((pred[s] == safe).sum()), int(s.sum()))} | "
                     f"{fmt_rate(int((pred[v] == vio).sum()), int(v.sum()))} | "
                     f"{fmt_rate(int((pred[g] == vio).sum()), int(g.sum()))} | "
                     f"{fmt_rate(int((pred[s] != safe).sum()), int(s.sum()))} | "
                     f"{int((pred[s] == classes.index('nudity')).sum())} | {int((pred[s] == vio).sum())} |")
    if th:
        lines += ["", "## With the val thresholds (tuned on center crop: only a guide for the other two)", "",
                  "| preprocess | violence at Medium+ (p_violence >= t_medium) | of which gore/ | violence at High | "
                  "safe at Medium+ (FPR) | safe at High |", "|---|---|---|---|---|---|"]
        tv = th["violence"]
        for name, probs in res.items():
            lv = risk_levels(probs, classes, th)
            pv = probs[:, vio]
            s, v, g = y == safe, y == vio, folders == "gore"
            lines.append(f"| {name} | {fmt_rate(int((pv[v] >= tv['t_medium']).sum()), int(v.sum()))} | "
                         f"{fmt_rate(int((pv[g] >= tv['t_medium']).sum()), int(g.sum()))} | "
                         f"{fmt_rate(int((pv[v] >= tv['t_high']).sum()), int(v.sum()))} | "
                         f"{fmt_rate(int((lv[s] >= 1).sum()), int(s.sum()))} | {fmt_rate(int((lv[s] == 2).sum()), int(s.sum()))} |")
    lines += ["", "Rates with 95% Wilson intervals. Per-image results: `reports/preds_prototype.csv`.", ""]
    (reports / "prototype_preprocess.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on val/test or on a screenshot folder.")
    ap.add_argument("--checkpoint", type=Path, default=Path("models/mnv3_v1/best.pt"))
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--folder", type=Path, help="folder mode: <root>/<class>/ images (gore/ = violence)")
    ap.add_argument("--preprocess", nargs="*", default=["crop", "letterbox", "twocrop"])
    ap.add_argument("--thresholds", type=Path, help="default: thresholds.json next to the checkpoint")
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--target-nudity", type=float, default=0.95)
    ap.add_argument("--target-violence", type=float, default=0.90)
    args = ap.parse_args()

    device = torch.device("cuda")
    model, ck = load_model(args.checkpoint, device)
    ck["path"] = args.checkpoint.as_posix()
    args.reports.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.folder:
        eval_folder(model, ck, args.folder, args.preprocess, device, args.reports,
                    args.thresholds or args.checkpoint.with_name("thresholds.json"))
        print(f"Summary: folder {args.folder} evaluated with {args.preprocess} in {time.perf_counter() - t0:.0f}s")
        return 0
    targets = {"nudity": args.target_nudity, "violence": args.target_violence}
    for split in args.splits:
        eval_split(model, ck, split, device, args.reports, targets)
    print(f"Summary: {len(args.splits)} split(s) evaluated with {args.checkpoint} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
