"""Safe screenshots that run B flags but run A did not.

    python training/flag_diff.py --a mnv3_v1 --b mnv3_v2

Sets (safe phone screenshots only):
  own test    source=own, label safe, split test, in neither run's train/val
  prototype   prototype/test_images/safe/
"Flagged" = Medium or High (blurred or blocked) with each run's own
thresholds.json, center crop. Prints counts by set/subcat and by B's flagged
class, writes reports/<b>_new_safe_flags.csv and a review page of the newly
flagged images: data/interim/review/<b>_new_safe_flags/index.html (gitignored).
Images are only decoded into tensors; the page links the files.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from compare_runs import seen_paths
from dataset import MetadataDataset, crop_transform, make_loader, read_rows
from evaluate import EXTS, FolderDataset, load_model, predict_probs, risk_levels
from review import build_page  # scripts/ is on sys.path via evaluate

CLASSES = ["safe", "nudity", "violence"]
LEVEL = ["Low", "Medium", "High"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe screenshots newly flagged by run B (vs run A).")
    ap.add_argument("--a", default="mnv3_v1")
    ap.add_argument("--b", default="mnv3_v2")
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--prototype", type=Path, default=Path("prototype/test_images/safe"))
    ap.add_argument("--notes", type=Path, default=Path("prototype/test_labels.csv"))
    ap.add_argument("--review-root", type=Path, default=Path("data/interim/review"))
    args = ap.parse_args()

    seen = seen_paths(args.models / args.a) | seen_paths(args.models / args.b)
    own = [r for r in read_rows(args.metadata, "test", CLASSES)
           if r["source"] == "own" and r["label"] == "safe" and r["path"] not in seen]
    proto = sorted(p for p in args.prototype.iterdir() if p.suffix.lower() in EXTS)
    notes = {}
    if args.notes.is_file():
        notes = {r["file"]: r.get("note", "") for r in csv.DictReader(args.notes.open(encoding="utf-8"))}
    items = ([{"set": "own test", "path": r["path"], "group": r["subcat"]} for r in own]
             + [{"set": "prototype", "path": p.as_posix(), "group": "prototype"} for p in proto])

    device = torch.device("cuda")
    res = {}
    for run in (args.a, args.b):
        model, ck = load_model(args.models / run / "best.pt", device)
        th = json.loads((args.models / run / "thresholds.json").read_text(encoding="utf-8"))["classes"]
        tf = crop_transform(ck["config"], ck["mean"], ck["std"])
        p_own = predict_probs(model, make_loader(MetadataDataset(own, CLASSES, tf), ck["config"], train=False, seed=0),
                              device, CLASSES)
        p_pro = predict_probs(model, DataLoader(FolderDataset([(p, "safe", "safe") for p in proto], tf), batch_size=32,
                                                num_workers=4), device, CLASSES)
        probs = np.concatenate([p_own, p_pro])
        res[run] = {"probs": probs, "level": risk_levels(probs, CLASSES, th), "th": th}
        del model
        torch.cuda.empty_cache()

    a, b = res[args.a], res[args.b]
    fa, fb = a["level"] >= 1, b["level"] >= 1
    new, gone, both = fb & ~fa, fa & ~fb, fa & fb

    def b_class(i) -> str:
        hit = [c for c in ("nudity", "violence") if b["probs"][i, CLASSES.index(c)] >= b["th"][c]["t_medium"]]
        return "+".join(hit) or "-"

    print(f"safe screenshots: own test {len(own)}, prototype {len(proto)}")
    print(f"flagged by {args.a}: {int(fa.sum())}, by {args.b}: {int(fb.sum())}; new in {args.b}: {int(new.sum())}, "
          f"no longer flagged: {int(gone.sum())}, flagged by both: {int(both.sum())}")
    groups = Counter((it["set"], it["group"]) for it in items)
    lines = [f"| set | subcat | images | flagged {args.a} | flagged {args.b} | new in {args.b} | "
             f"new: as nudity | new: as violence |", "|---|---|---|---|---|---|---|---|"]
    for (s, g), n in sorted(groups.items()):
        idx = [i for i, it in enumerate(items) if (it["set"], it["group"]) == (s, g)]
        nc = Counter(b_class(i) for i in idx if new[i])
        lines.append(f"| {s} | {g} | {n} | {int(fa[idx].sum())} | {int(fb[idx].sum())} | {int(new[idx].sum())} | "
                     f"{nc['nudity'] + nc['nudity+violence']} | {nc['violence'] + nc['nudity+violence']} |")
    print("\n".join(lines))

    out_csv = Path("reports") / f"{args.b}_new_safe_flags.csv"
    rows = []
    for i, it in enumerate(items):
        if not (fa[i] or fb[i]):
            continue
        rows.append({"set": it["set"], "file": Path(it["path"]).name, "subcat": it["group"],
                     "change": "new" if new[i] else ("gone" if gone[i] else "both"),
                     f"{args.a}_p_nudity": f"{a['probs'][i, 1]:.3f}", f"{args.a}_p_violence": f"{a['probs'][i, 2]:.3f}",
                     f"{args.a}_level": LEVEL[a["level"][i]],
                     f"{args.b}_p_nudity": f"{b['probs'][i, 1]:.3f}", f"{args.b}_p_violence": f"{b['probs'][i, 2]:.3f}",
                     f"{args.b}_level": LEVEL[b["level"][i]], f"{args.b}_flagged_as": b_class(i),
                     "note": notes.get(Path(it["path"]).name, "")})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    order = sorted(np.flatnonzero(new), key=lambda i: -b["probs"][i, 1:].max())
    page_items = [{"path": items[i]["path"], "label": "safe", "orig_label": items[i]["group"], "split": "",
                   "tag": items[i]["set"],
                   "note": f"{args.a}: n {a['probs'][i, 1]:.2f} v {a['probs'][i, 2]:.2f} {LEVEL[a['level'][i]]} -> "
                           f"{args.b}: n {b['probs'][i, 1]:.2f} v {b['probs'][i, 2]:.2f} {LEVEL[b['level'][i]]}"}
                  for i in order]
    name = f"{args.b}_new_safe_flags"
    page_dir = args.review_root / name
    page_dir.mkdir(parents=True, exist_ok=True)
    intro = (f"Safe phone screenshots that {args.b} blurs or blocks but {args.a} did not ({len(page_items)}), "
             f"highest {args.b} unsafe probability first. For looking only; prototype images are not in "
             "metadata.csv, so an export of them cannot be applied.")
    (page_dir / "index.html").write_text(build_page(page_items, name, page_dir, intro), encoding="utf-8")
    print(f"Summary: {int(new.sum())} safe screenshots newly flagged by {args.b} ({int(gone.sum())} no longer flagged); "
          f"wrote {out_csv} and {(page_dir / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
