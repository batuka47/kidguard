"""Check that a held-out test folder does not leak into data/metadata.csv.

Compares the phash of every image in --holdout (default: the prototype test
screenshots) with every image in metadata.csv (hashes from the dedup cache)
and reports pairs at Hamming distance <= 5 (near-identical) and <= 8 (very
similar). Report only: nothing is moved or changed. Images are never shown;
nudity-class rows are listed by file name only (content-hash names).

    python scripts/check_holdout.py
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

from kg_common import read_metadata

EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".avif", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Report near-duplicates between a held-out folder and metadata.csv.")
    ap.add_argument("--holdout", type=Path, nargs="+", default=[Path("prototype/test_images")])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--max-dist", type=int, default=8)
    ap.add_argument("--report", type=Path, default=Path("reports/holdout_check.md"))
    ap.add_argument("--dry-run", action="store_true", help="print only, do not write the report")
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
    lines = ["# Holdout leak check", "",
             f"Holdout: {', '.join(d.as_posix() for d in args.holdout)} ({len(hold)} images) vs "
             f"metadata.csv ({len(have)} images). Report only, nothing moved.", "",
             f"Pairs at distance <= {args.max_dist}: {len(pairs)} (by distance: {dict(sorted(by_dist.items()))}); "
             f"<= 5: {len(near)}.", ""]
    if pairs:
        lines += ["| holdout image | metadata image | label | source | subcat | distance |", "|---|---|---|---|---|---|"]
        for p, r, d in sorted(pairs, key=lambda x: (x[2], str(x[0]))):
            lines.append(f"| `{p.as_posix()}` | `{Path(r['path']).name}` | {r['label']} | {r['source']} | "
                         f"{r['subcat'] or '-'} | {d} |")
    print("\n".join(lines))
    if not args.dry_run:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary: {len(hold)} holdout images vs {len(have)} metadata images; {len(near)} pairs <= 5, "
          f"{len(pairs)} pairs <= {args.max_dist}" + ("" if args.dry_run else f"; wrote {args.report}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
