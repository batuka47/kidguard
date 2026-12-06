"""Review page for metadata rows, ordered by a model's score (lowest first).

    python training/model_review.py --source own_recording --label violence --status pending
    python training/model_review.py --source own_recording --label violence --checkpoint models/mnv3_v2/best.pt

Scores every matching row with the checkpoint (center crop) and builds
data/interim/review/<name>/index.html with the rows sorted by p(--sort-class)
ASCENDING: the images the model finds least like their label come first
(for recordings: scrolling, search results, menus). Each image starts at its
current label (pre-selected) and shows the model's probabilities. Export ->
scripts/apply_review.py as usual. Never builds a page for nudity rows.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

from dataset import MetadataDataset, crop_transform, make_loader, read_rows
from evaluate import load_model, predict_probs
from review import build_page, page_name  # scripts/ is on sys.path via evaluate

CLASSES = ["safe", "nudity", "violence"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Review page sorted by a model's score.")
    ap.add_argument("--checkpoint", type=Path, default=Path("models/mnv3_v2/best.pt"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--label", required=True, choices=[c for c in CLASSES if c != "nudity"])
    ap.add_argument("--status", help="only rows with this review_status (e.g. pending)")
    ap.add_argument("--sort-class", help="sort by this class's probability (default: --label)")
    ap.add_argument("--name", help="page name (default: <source>_<label>[_<status>])")
    ap.add_argument("--out-root", type=Path, default=Path("data/interim/review"))
    ap.add_argument("--dry-run", action="store_true", help="score and print only, write no page")
    args = ap.parse_args()

    rows = [r for r in read_rows(args.metadata, "", CLASSES) + [r for s in ("train", "val", "test", "train_unused")
                                                                for r in read_rows(args.metadata, s, CLASSES)]
            if r["source"] == args.source and r["label"] == args.label
            and (args.status is None or r["review_status"] == args.status)]
    if not rows:
        print("Summary: no rows match; nothing written")
        return 1
    model, ck = load_model(args.checkpoint, torch.device("cuda"))
    cfg = ck["config"]
    probs = predict_probs(model, make_loader(MetadataDataset(rows, CLASSES, crop_transform(cfg, ck["mean"], ck["std"])),
                                             cfg, train=False, seed=0), torch.device("cuda"), CLASSES)
    k = CLASSES.index(args.sort_class or args.label)
    order = sorted(range(len(rows)), key=lambda i: (probs[i, k], rows[i]["path"]))
    run = args.checkpoint.parent.name
    items = [{**rows[i], "tag": f"{run} p_{CLASSES[k]} {probs[i, k]:.2f}",
              "note": " · ".join(f"{c} {probs[i, j]:.2f}" for j, c in enumerate(CLASSES)) + f" · {rows[i]['group_id']}"}
             for i in order]
    name = page_name(args.name or "_".join(x for x in (args.source, args.label, args.status) if x))
    out_dir = args.out_root / name
    bins = Counter(min(int(probs[i, k] * 10), 9) for i in range(len(rows)))
    print(f"{len(rows)} rows; p_{CLASSES[k]} ({run}) by tenth: " + ", ".join(f"{b / 10:.1f}+: {bins[b]}" for b in range(10)))
    groups = Counter(r["group_id"] for r in rows)
    print(f"{len(groups)} recordings / groups; largest: " + ", ".join(f"{g} {v}" for g, v in groups.most_common(10)))
    intro = (f"{len(rows)} {args.label} images from {args.source}"
             + (f" ({args.status})" if args.status else "") + f", sorted by {run}'s p_{CLASSES[k]}, LOWEST first "
             f"(least like {CLASSES[k]}). Each starts as {args.label} (keep); mark scrolling / menus / search results "
             "as safe or reject; g = gore.")
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "index.html").write_text(build_page(items, name, out_dir, intro), encoding="utf-8")
    print(f"Summary: {len(rows)} images scored with {args.checkpoint}"
          + (" (dry run, nothing written)" if args.dry_run else f"; open {(out_dir / 'index.html').resolve()}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
