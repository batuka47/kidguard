"""Compare trained runs on the SAME images that none of them has seen.

    python training/compare_runs.py --runs mnv3_v1 mnv3_v2

"Common test" = rows with split == test in the current metadata.csv that are
in no run's train or val set (models/<run>/splits_used.csv, or for runs
trained before that file existed, models/<run>/metadata_at_training.csv).
Each run is scored with argmax and with its OWN thresholds.json (fitted on its
own val). Groups: common test, without the test-only UnsafeBench half, the
test-only UnsafeBench half, phone screenshots in test (own + own_violence),
and prototype/test_images (center crop). Writes reports/<a>_vs_<b>.md.
Images are only decoded into tensors.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import MetadataDataset, crop_transform, make_loader, read_rows
from evaluate import (EXTS, FOLDER_CLASS, FolderDataset, fmt_rate, is_test_only, load_model, predict_probs,
                      risk_levels)

CLASSES = ["safe", "nudity", "violence"]


def seen_paths(run_dir: Path) -> set[str]:
    f = run_dir / "splits_used.csv"
    if not f.is_file():
        f = run_dir / "metadata_at_training.csv"
    if not f.is_file():
        raise SystemExit(f"{run_dir}: neither splits_used.csv nor metadata_at_training.csv")
    with f.open(newline="", encoding="utf-8") as fh:
        return {r["path"] for r in csv.DictReader(fh) if r["split"] in ("train", "val")}


def scores(y, probs, th, extra_masks: dict) -> dict:
    """metric -> (k, n)"""
    safe, nud, vio = (CLASSES.index(c) for c in CLASSES)
    pred = probs.argmax(1)
    lv = risk_levels(probs, CLASSES, th)
    out = {}
    s = y == safe
    for ci, c in enumerate(CLASSES):
        pos = y == ci
        if pos.any():
            out[f"argmax recall {c}"] = (int((pred[pos] == ci).sum()), int(pos.sum()))
    if s.any():
        out["argmax safe FPR"] = (int((pred[s] != safe).sum()), int(s.sum()))
    for c in ("nudity", "violence"):
        ci, pos = CLASSES.index(c), y == CLASSES.index(c)
        if pos.any():
            out[f"thr recall {c} (p >= t_medium)"] = (int((probs[pos, ci] >= th[c]["t_medium"]).sum()), int(pos.sum()))
    for name, m in extra_masks.items():
        m = m & (y == vio)
        if m.any():
            out[f"thr recall violence, {name}"] = (int((probs[m, vio] >= th["violence"]["t_medium"]).sum()), int(m.sum()))
    if s.any():
        out["thr safe FPR (blurred or blocked)"] = (int((lv[s] >= 1).sum()), int(s.sum()))
        out["thr safe blocked (High)"] = (int((lv[s] == 2).sum()), int(s.sum()))
    return out


def macro_f1(y, probs) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, probs.argmax(1), labels=list(range(len(CLASSES))), average="macro", zero_division=0))


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare runs on images none of them has seen.")
    ap.add_argument("--runs", nargs="+", default=["mnv3_v1", "mnv3_v2"])
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--screens", type=Path, default=Path("prototype/test_images"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or Path("reports") / f"{'_vs_'.join(args.runs)}.md"
    device = torch.device("cuda")
    t0 = time.perf_counter()

    seen = set().union(*(seen_paths(args.models / r) for r in args.runs))
    test = [r for r in read_rows(args.metadata, "test", CLASSES) if r["path"] not in seen]
    y = np.array([CLASSES.index(r["label"]) for r in test])
    to = np.array([is_test_only(r) for r in test])
    screen = np.array([r["source"] in ("own", "own_violence") for r in test])
    gore = np.array([r["subtype"] == "gore" for r in test])
    clipu = np.array([r["review_status"] == "clip_unverified" for r in test])
    groups = {"common test (all)": np.ones(len(test), dtype=bool), "without test-only UnsafeBench": ~to,
              "test-only UnsafeBench half": to, "phone screenshots in test (own, own_violence)": screen}
    items = []
    for folder, cls in FOLDER_CLASS.items():
        d = args.screens / folder
        if d.is_dir():
            items += [(p, folder, cls) for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]
    ys = np.array([CLASSES.index(c) for _, _, c in items])
    gore_s = np.array([f == "gore" for _, f, _ in items])

    res = {}
    for run in args.runs:
        model, ck = load_model(args.models / run / "best.pt", device)
        th = json.loads((args.models / run / "thresholds.json").read_text(encoding="utf-8"))["classes"]
        cfg = ck["config"]
        tf = crop_transform(cfg, ck["mean"], ck["std"])
        p_test = predict_probs(model, make_loader(MetadataDataset(test, CLASSES, tf), cfg, train=False, seed=0),
                               device, CLASSES)
        p_scr = predict_probs(model, DataLoader(FolderDataset(items, tf), batch_size=32, num_workers=4), device, CLASSES)
        res[run] = {"th": th, "epoch": ck["epoch"],
                    "groups": {g: (scores(y[m], p_test[m], th, {"gore": gore[m], "clip_unverified": clipu[m]}),
                                   macro_f1(y[m], p_test[m]) if len(set(y[m].tolist())) > 1 else None)
                               for g, m in groups.items() if m.any()},
                    "screens": scores(ys, p_scr, th, {"gore": gore_s})}
        del model
        torch.cuda.empty_cache()

    a, b = args.runs[0], args.runs[-1]  # "change" column = last run - first run
    lines = [f"# {' vs '.join(args.runs)}", "",
             "All numbers on images that **no compared run trained or tuned on**: common test = test rows outside "
             f"every run's train/val ({len(test)} images; {int(to.sum())} of them the test-only UnsafeBench half), "
             f"plus the {len(items)} prototype phone screenshots (center crop). Each run uses its own val-fitted "
             "thresholds (t_medium = blur, t_high = block). Rates with 95% Wilson intervals.", "",
             "| run | epoch | nudity t_medium / t_high | violence t_medium / t_high |", "|---|---|---|---|"]
    for run in args.runs:
        th = res[run]["th"]
        lines.append(f"| {run} | {res[run]['epoch']} | {th['nudity']['t_medium']:.3f} / {th['nudity']['t_high']:.3f} | "
                     f"{th['violence']['t_medium']:.3f} / {th['violence']['t_high']:.3f} |")
    lines.append("")

    def block(title, per_run: dict) -> list[str]:
        keys = [k for k in per_run[a] if all(k in per_run[r] for r in args.runs)]
        out_lines = [f"## {title}", "", "| metric | n | " + " | ".join(args.runs) + f" | change {b} - {a} |",
                     "|---" * (len(args.runs) + 3) + "|"]
        for k in keys:
            ka, na = per_run[a][k]
            kb, nb = per_run[b][k]
            out_lines.append(f"| {k} | {na} | " + " | ".join(fmt_rate(*per_run[r][k]) for r in args.runs)
                             + f" | {kb / nb - ka / na:+.3f} |")
        return out_lines + [""]

    lines += block(f"Prototype phone screenshots ({len(items)}: safe {int((ys == 0).sum())}, violence "
                   f"{int((ys == 2).sum())} of which gore {int(gore_s.sum())})",
                   {r: res[r]["screens"] for r in args.runs})
    for g in groups:
        if g in res[a]["groups"]:
            f1 = [res[r]["groups"][g][1] for r in args.runs]
            title = g + (" - macro-F1 " + " -> ".join(f"{v:.3f}" for v in f1) if f1[0] is not None else "")
            lines += block(title, {r: res[r]["groups"][g][0] for r in args.runs})
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Summary: {len(args.runs)} runs on {len(test)} common test images + {len(items)} screenshots -> {out} "
          f"in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
