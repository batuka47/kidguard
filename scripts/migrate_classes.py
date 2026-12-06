"""Bring data/metadata.csv in line with the current classes and subtypes.

1. Rows whose label is a merged old class (kg_common.MERGED; today: gore ->
   violence) move to data/interim/images/<new class>/, get the new label, the
   merged subtype (gore) and an empty split (re-run make_splits.py).
2. Violence rows without a subtype get one from label_map.yaml `subtypes:`
   (rlvs Violence -> fight), else "unknown".
3. Rows of other classes lose any subtype.
4. Empty data/interim/images/<old class>/ folders are removed (only if empty).

Moves files (never deletes or overwrites), backs up metadata.csv, updates the
hash cache keys of moved files.

    python scripts/migrate_classes.py --dry-run
    python scripts/migrate_classes.py
"""

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from kg_common import CLASSES, IMAGES, MERGED, load_label_map, read_metadata, rel, subtype_for, write_metadata


def main() -> int:
    ap = argparse.ArgumentParser(description="Migrate metadata.csv to the current classes / subtypes.")
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    label_map = load_label_map()
    rows = read_metadata()
    moved, counts = {}, Counter()
    for r in rows:
        if r["label"] in MERGED:
            cls, sub = MERGED[r["label"]]
            dest = IMAGES / cls / Path(r["path"]).name
            stem, k = dest.stem, 1
            while dest.exists():
                dest = dest.with_name(f"{stem}_{k}{dest.suffix}")
                k += 1
            if not args.dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(r["path"], dest)
            moved[r["path"]] = rel(dest)
            counts[f"{r['label']} -> {cls}/{r['subtype'] or sub}"] += 1
            r.update(label=cls, path=rel(dest), split="", subtype=r["subtype"] or sub)
        if r["label"] == "violence" and not r["subtype"]:
            r["subtype"] = subtype_for(label_map.get(r["source"]) or {}, r["orig_label"], "violence")
            counts[f"subtype set: {r['source']}:{r['orig_label']} -> {r['subtype']}"] += 1
        elif r["label"] != "violence" and r["subtype"]:
            counts[f"subtype cleared: {r['label']}"] += 1
            r["subtype"] = ""
    unknown = Counter(r["label"] for r in rows if r["label"] not in CLASSES)

    if not args.dry_run and counts:
        write_metadata(rows, dry_run=False)
        if moved and args.cache.is_file():
            df = pd.read_parquet(args.cache)
            df["path"] = df["path"].replace(moved)
            df.to_parquet(args.cache, index=False)
    removed_dirs = []
    for old in MERGED:
        d = IMAGES / old
        if d.is_dir() and not any(d.iterdir()):
            if not args.dry_run:
                d.rmdir()
            removed_dirs.append(rel(d))

    for k, v in sorted(counts.items()):
        print(f"  {v:6d}  {k}")
    if unknown:
        print(f"  ! labels that are not classes: {dict(unknown)}")
    final = Counter((r["label"], r["subtype"]) for r in rows)
    print("  now: " + ", ".join(f"{c}{'/' + s if s else ''} {v}" for (c, s), v in sorted(final.items())))
    print(f"Summary: {len(rows)} rows; moved {len(moved)} files, {sum(counts.values())} rows changed, "
          f"empty old class folders removed: {removed_dirs or 'none'}"
          + (" (dry run, nothing written)" if args.dry_run else ""))
    return 1 if unknown else 0


if __name__ == "__main__":
    sys.exit(main())
