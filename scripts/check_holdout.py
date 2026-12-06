"""Check that a held-out test folder does not leak into data/metadata.csv.

Compares the phash of every image in --holdout (default: the prototype test
screenshots) with every image in metadata.csv (hashes from the dedup cache)
and reports pairs at Hamming distance <= 5 (near-identical) and <= --max-dist
(very similar). Images are never shown; nudity-class rows are listed by file
name only (content-hash names).

By default it only reports. With --reject-sources, metadata rows from THOSE
sources that are within --max-dist of any holdout image are moved to
data/interim/rejected/holdout_leak/<class>/ and removed from metadata.csv
(--dry-run first). Rows of other sources are never touched.

    python scripts/check_holdout.py
    python scripts/check_holdout.py --reject-sources own_violence --dry-run
    python scripts/check_holdout.py --reject-sources own_violence
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from kg_common import move_to_rejected, read_metadata, write_metadata

EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".avif", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Report (or reject) near-duplicates between a held-out folder and metadata.csv.")
    ap.add_argument("--holdout", type=Path, nargs="+", default=[Path("prototype/test_images")])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--max-dist", type=int, default=8)
    ap.add_argument("--reject-sources", nargs="*", default=[],
                    help="move rows of these sources within --max-dist of a holdout image to rejected/holdout_leak/")
    ap.add_argument("--report", type=Path, default=Path("reports/holdout_check.md"))
    ap.add_argument("--dry-run", action="store_true", help="move nothing, do not write the report")
    args = ap.parse_args()

    rows = read_metadata()
    cache = pd.read_parquet(args.cache).set_index("path")["phash"]
    have = [r for r in rows if r["path"] in cache.index]
    if len(have) < len(rows):
        print(f"  ! {len(rows) - len(have)} metadata rows have no cached hash; run scripts/dedup.py --dry-run first")
    mh = np.array([np.int64(cache[r["path"]]) for r in have], dtype=np.int64).view(np.uint64)

    hold = sorted(p for d in args.holdout for p in d.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    pairs = []
    for p in tqdm(hold, desc="holdout", unit="img"):
        with Image.open(p) as im:
            h = np.uint64(int(str(imagehash.phash(im.convert("RGB"))), 16))
        d = np.bitwise_count(np.bitwise_xor(mh, h))
        for j in np.flatnonzero(d <= args.max_dist):
            pairs.append((p, have[j], int(d[j])))

    by_dist = Counter(d for *_, d in pairs)
    near = [x for x in pairs if x[2] <= 5]
    reject = {r["path"]: r for _, r, _ in pairs if r["source"] in set(args.reject_sources)}
    lines = ["# Holdout leak check", "",
             f"Holdout: {', '.join(d.as_posix() for d in args.holdout)} ({len(hold)} images) vs "
             f"metadata.csv ({len(have)} images).", "",
             f"Pairs at distance <= {args.max_dist}: {len(pairs)} (by distance: {dict(sorted(by_dist.items()))}); "
             f"<= 5: {len(near)}.", ""]
    if args.reject_sources:
        lines += [f"Rejected (sources {', '.join(args.reject_sources)}, distance <= {args.max_dist}): {len(reject)} "
                  f"images moved to `data/interim/rejected/holdout_leak/` and removed from metadata.csv.", ""]
    if pairs:
        lines += ["| holdout image | metadata image | label | source | subcat | distance | action |",
                  "|---|---|---|---|---|---|---|"]
        for p, r, d in sorted(pairs, key=lambda x: (x[2], str(x[0]))):
            lines.append(f"| `{p.as_posix()}` | `{Path(r['path']).name}` | {r['label']} | {r['source']} | "
                         f"{r['subcat'] or r['collector'] or '-'} | {d} | {'rejected' if r['path'] in reject else '-'} |")
    print("\n".join(lines))

    if reject and not args.dry_run:
        for path, r in reject.items():
            move_to_rejected(Path(path), "holdout_leak", r["label"], dry_run=False)
        write_metadata([r for r in rows if r["path"] not in reject], dry_run=False)
    if not args.dry_run:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    per_source = Counter(r["source"] for r in reject.values())
    print(f"Summary: {len(hold)} holdout images vs {len(have)} metadata images; {len(near)} pairs <= 5, "
          f"{len(pairs)} pairs <= {args.max_dist}; "
          + (f"{'would reject' if args.dry_run else 'rejected'} {len(reject)} rows {dict(per_source)}"
             if args.reject_sources else "report only")
          + ("" if args.dry_run else f"; wrote {args.report}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
