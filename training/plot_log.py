"""Plot a training log -> reports/<run>_curves.png (line charts only, never images).

Panels: (a) train / val loss, (b) val recall per class + macro-F1,
(c) val recall on the slices, (d) val false-positive rate on safe images
(all safe, own screenshots, hard-safe screenshots). Dotted line = start of
stage 2, grey band = best epoch.

    python training/plot_log.py --run smoke
    python training/plot_log.py --log models/<run>/log.csv --out reports/<run>_curves.png
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed colour per entity (validated palette slots; direct labels because some are < 3:1 contrast)
COLORS = {
    "safe": "#257de0", "nudity": "#f47230", "violence": "#00b894",
    "violence_gore": "#f2a600", "violence_clip_unverified": "#ee7fac",
    "safe_own": "#008a17", "safe_hard_safe": "#6a4ce2",
}
EXTRA = ["#ec4647", "#257de0", "#f47230", "#00b894"]  # for slices not listed above


def num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def direct_labels(ax, items, x_last, lo, hi) -> None:
    """Label each line at its last point; nudge labels apart so they never overlap."""
    gap = (hi - lo) * 0.055
    items = sorted((y, t) for y, t in items if y == y)
    placed = []
    for y, _ in items:  # push up to keep a minimum gap ...
        placed.append(max(y, placed[-1] + gap) if placed else y)
    over = placed[-1] - (hi - gap * 0.5) if placed else 0
    if over > 0:  # ... then shift the stack down so it stays inside the plot
        placed = [y - over for y in placed]
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - gap)
    for (_, text), y in zip(items, placed):
        ax.annotate(text, (x_last, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT, annotation_clip=False)


def recall_ylim(series) -> tuple[float, float]:
    """Recall axes start just below the lowest value (line charts need no zero baseline)."""
    vals = [v for ys, _, _ in series.values() for v in ys if v == v]
    return (max(0.0, math.floor((min(vals) - 0.05) * 10) / 10) if vals else 0.0, 1.01)


def panel(ax, title, epochs, series, ylim=None, stage2=None, best=None, legend=True) -> None:
    for name, (ys, color, style) in series.items():
        ax.plot(epochs, ys, color=color, linestyle=style, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
    if ylim:
        ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    if stage2:
        ax.axvline(stage2 - 0.5, color=TEXT2, linestyle=":", linewidth=1, zorder=1)
        ax.text(stage2 - 0.45, hi - (hi - lo) * 0.02, "stage 2", fontsize=7.5, color=TEXT2, va="top", zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    if best:
        ax.axvspan(best - 0.25, best + 0.25, color="#000000", alpha=0.06, zorder=0, linewidth=0)
    direct_labels(ax, [(ys[-1], name) for name, (ys, _, _) in series.items()], epochs[-1], lo, hi)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    ax.set_xlabel("epoch", fontsize=8.5, color=TEXT2)
    ax.set_xticks(epochs if len(epochs) <= 30 else epochs[:: max(1, len(epochs) // 15)])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlim(epochs[0] - 0.4, epochs[-1] + max(1.2, len(epochs) * 0.18))
    if legend and len(series) > 1:
        ax.legend(fontsize=7.5, loc="best", labelcolor=TEXT, frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.9)


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot models/<run>/log.csv as line charts.")
    ap.add_argument("--run", help="run name (reads models/<run>/log.csv)")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not (args.run or args.log):
        raise SystemExit("give --run or --log")
    log = args.log or Path("models") / args.run / "log.csv"
    run = args.run or log.parent.name
    out = args.out or Path("reports") / f"{run}_curves.png"
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{log} has no rows")

    epochs = [int(r["epoch"]) for r in rows]
    col = {k: [num(r.get(k)) for r in rows] for k in rows[0]}
    classes = [k[len("recall_"):] for k in rows[0] if k.startswith("recall_") and k[7:] in ("safe", "nudity", "violence")]
    slices = [k[len("recall_"):] for k in rows[0] if k.startswith("recall_") and k[7:] not in classes]
    stage2 = next((e for e, r in zip(epochs, rows) if r["stage"] == "2"), None)
    best = [e for e, r in zip(epochs, rows) if r.get("best") == "*"]
    best = best[-1] if best else None

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=120)
    fig.patch.set_facecolor("white")
    panel(axes[0, 0], "(a) Loss", epochs,
          {"train": (col["train_loss"], TEXT2, "--"), "val": (col["val_loss"], TEXT, "-")},
          stage2=stage2, best=best)
    rec = {c: (col[f"recall_{c}"], COLORS.get(c, EXTRA[i % 4]), "-") for i, c in enumerate(classes)}
    rec["macro-F1"] = (col["val_macro_f1"], TEXT, "--")
    panel(axes[0, 1], "(b) Val recall per class, macro-F1", epochs, rec, ylim=recall_ylim(rec), stage2=stage2, best=best)
    sl = {s: (col[f"recall_{s}"], COLORS.get(s, EXTRA[i % 4]), "-") for i, s in enumerate(slices)}
    panel(axes[1, 0], "(c) Val recall on slices", epochs, sl, ylim=recall_ylim(sl), stage2=stage2, best=best)
    fpr = {"all safe": (col["fpr_safe"], COLORS["safe"], "-")}
    for s in (s for s in slices if s.startswith("safe_")):
        label = {"safe_own": "own screenshots", "safe_hard_safe": "hard_safe + animated"}.get(s, s)
        fpr[label] = ([1 - v for v in col[f"recall_{s}"]], COLORS.get(s, TEXT2), "-")
    top = max([v for ys, _, _ in fpr.values() for v in ys if v == v] + [0.05])
    panel(axes[1, 1], "(d) Val false-positive rate on safe (predicted unsafe)", epochs, fpr,
          ylim=(0, min(1.02, top * 1.25 + 0.02)), stage2=stage2, best=best)

    fig.suptitle(f"{run}: training curves" + (f" (best epoch {best})" if best else ""), x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"Summary: {len(rows)} epochs from {log} -> {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
