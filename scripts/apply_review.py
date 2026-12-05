"""Apply a review export (path,old_label,new_label) to data/metadata.csv.

For every row of --decisions:
- new_label == old_label: nothing changes (counted as kept).
- new_label is another class: relabel. The file moves to
  data/interim/images/<new_label>/ (same name, never overwrites); in
  metadata.csv `label` and `path` change, `split` is cleared (re-run
  make_splits.py), and source, group_id, orig_label, subcat, collector stay
  (orig_label keeps the dataset's own label, e.g. Unsafe__Violence).
- new_label == reject: the file moves to data/interim/rejected/review/<old>/
  and the row leaves metadata.csv.
Skipped and counted: paths not in metadata.csv, missing files, rows whose
current label is not old_label (stale export), unknown labels, and paths that
two decision files decide differently.

Moved files keep their phash: their key in the hash cache is updated.
Writes a full log to data/interim/review/applied_<time>.csv and appends the
counts (no file names) to reports/review.md.

    python scripts/apply_review.py --decisions review_gore.csv --dry-run
    python scripts/apply_review.py --decisions review_gore.csv
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from kg_common import CLASSES, IMAGES, move_to_rejected, read_metadata, rel, write_metadata

ACTIONS = ("kept", "relabel", "reject")


def read_decisions(files: list[Path]) -> tuple[dict[str, tuple[str, str]], int, list[str]]:
    out: dict[str, tuple[str, str]] = {}
    conflicts: set[str] = set()
    total = 0
    for f in files:
        with f.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            need = {"path", "old_label", "new_label"}
            if not need <= set(reader.fieldnames or []):
                raise SystemExit(f"{f}: needs columns {sorted(need)}, has {reader.fieldnames}")
            for r in reader:
                total += 1
                p, old, new = r["path"].strip(), r["old_label"].strip(), r["new_label"].strip()
                if p in out and out[p] != (old, new):
                    conflicts.add(p)
                out[p] = (old, new)
    for p in conflicts:
        out.pop(p, None)
    return out, total, sorted(conflicts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply review decisions (relabel / reject) to metadata.csv.")
    ap.add_argument("--decisions", type=Path, nargs="+", required=True, help="CSV export(s) from the review page")
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--log-dir", type=Path, default=Path("data/interim/review"))
    ap.add_argument("--report", type=Path, default=Path("reports/review.md"))
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, move and write nothing")
    args = ap.parse_args()

    decisions, total, conflicts = read_decisions(args.decisions)
    rows = read_metadata()
    by_path = {r["path"]: r for r in rows}
    actions, skipped = Counter(), Counter()
    changes = Counter()  # (source, orig_label, old, new)
    log, moved, rejected = [], {}, set()

    for path, (old, new) in sorted(decisions.items()):
        r = by_path.get(path)
        if r is None:
            skipped["not_in_metadata"] += 1
            continue
        if not Path(path).is_file():
            skipped["missing_file"] += 1
            continue
        if r["label"] != old:
            skipped["stale (label changed since export)"] += 1
            continue
        if new not in CLASSES and new != "reject":
            skipped[f"unknown label '{new}'"] += 1
            continue
        if new == old:
            actions["kept"] += 1
            continue
        changes[(r["source"], r["orig_label"], old, new)] += 1
        if new == "reject":
            dest = move_to_rejected(Path(path), "review", old, args.dry_run)
            rejected.add(path)
            actions["reject"] += 1
        else:
            dest = IMAGES / new / Path(path).name
            stem, k = dest.stem, 1
            while dest.exists():
                dest = dest.with_name(f"{stem}_{k}{dest.suffix}")
                k += 1
            if not args.dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, dest)
                r["label"], r["path"], r["split"] = new, rel(dest), ""
            moved[path] = rel(dest)
            actions["relabel"] += 1
        log.append({"path": path, "old_label": old, "new_label": new,
                    "action": "reject" if new == "reject" else "relabel", "new_path": rel(dest)})

    if not args.dry_run and (moved or rejected):
        write_metadata([r for r in rows if r["path"] not in rejected], dry_run=False)
        if moved and args.cache.is_file():
            df = pd.read_parquet(args.cache)
            df["path"] = df["path"].replace(moved)
            df.to_parquet(args.cache, index=False)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = args.log_dir / f"applied_{stamp}.csv"
        with log_file.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["path", "old_label", "new_label", "action", "new_path"])
            w.writeheader()
            w.writerows(log)
        lines = [] if args.report.is_file() else ["# Review decisions applied", "",
                                                  "Written by `scripts/apply_review.py`. Counts only.", ""]
        lines += [f"## {datetime.now():%Y-%m-%d %H:%M} ({', '.join(f.name for f in args.decisions)})", "",
                  f"Decisions {total}; kept {actions['kept']}, relabelled {actions['relabel']}, "
                  f"rejected {actions['reject']}, skipped {sum(skipped.values())}"
                  + (f" ({', '.join(f'{k} {v}' for k, v in skipped.items())})" if skipped else "")
                  + (f", conflicting {len(conflicts)}" if conflicts else "") + ".", "",
                  "| source | original label | from | to | images |", "|---|---|---|---|---|"]
        lines += [f"| {s} | {o} | {a} | {b} | {v} |" for (s, o, a, b), v in sorted(changes.items())]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n\n")
        print(f"log: {log_file}; report: {args.report}")

    for (s, o, a, b), v in sorted(changes.items()):
        print(f"  {v:6d}  {s}:{o}  {a} -> {b}")
    for k, v in skipped.items():
        print(f"  skipped {v}: {k}")
    if conflicts:
        print(f"  skipped {len(conflicts)}: decided differently in two files")
    print(f"Summary: {total} decisions for {len(decisions) + len(conflicts)} images; kept {actions['kept']}, "
          f"relabelled {actions['relabel']}, rejected {actions['reject']}, "
          f"skipped {sum(skipped.values()) + len(conflicts)}"
          + (" (dry run, nothing moved)" if args.dry_run else
             ("; re-run scripts/make_splits.py" if moved or rejected else "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
