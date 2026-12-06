"""Most confident mistakes per (true, predicted) class pair.

    python training/error_gallery.py                       # val (default: fixes are chosen on val)
    python training/error_gallery.py --preds reports/preds_test.csv

-> reports/errors.csv: the top --top mistakes per pair, sorted by p(predicted),
   with file name, source, original label, subcat, subtype, review_status.
-> reports/errors/<true>_as_<pred>_<split>.png: contact sheets ONLY for pairs
   where neither the true nor the predicted class is nudity, and ONLY for
   images from datasets that are not marked sensitive in scripts/label_map.yaml
   (nsfw_detect, adult_content, unsafebench, ... could hold a mislabelled
   explicit image). Everything else is listed by file name only (CLAUDE.md).
   reports/errors/ is gitignored: thumbnails of dataset images are data.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

CELL, COLS, CAPTION = 170, 10, 34


def sensitive_sources(label_map: Path) -> tuple[set[str], set[str]]:
    ds = (yaml.safe_load(label_map.read_text(encoding="utf-8")) or {}).get("datasets", {})
    return {k for k, v in ds.items() if (v or {}).get("sensitive", True)}, set(ds)


def may_render(r: dict, sensitive: set[str], known: set[str]) -> bool:
    return (r["label"] != "nudity" and r["pred"] != "nudity" and "/nudity/" not in r["path"].replace("\\", "/")
            and r["source"] in known and r["source"] not in sensitive)


def contact_sheet(items: list[dict], out: Path, title: str) -> None:
    rows = (len(items) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL, 40 + rows * (CELL + CAPTION)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    draw.text((8, 12), title, fill="#191919", font=ImageFont.load_default(size=16))
    for k, r in enumerate(items):
        x, y = (k % COLS) * CELL, 40 + (k // COLS) * (CELL + CAPTION)
        with Image.open(r["path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((CELL - 8, CELL - 8))
            sheet.paste(im, (x + (CELL - im.width) // 2, y + (CELL - im.height) // 2))
        draw.text((x + 4, y + CELL), f"#{r['rank']} p={float(r['p_pred']):.2f}", fill="#191919", font=font)
        draw.text((x + 4, y + CELL + 15), f"{r['source']}:{r['orig_label'] or r['subcat']}"[:26], fill="#666666",
                  font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Top confident mistakes per class pair (+ safe contact sheets).")
    ap.add_argument("--preds", type=Path, default=Path("reports/preds_val.csv"))
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("reports/errors.csv"))
    ap.add_argument("--sheets", type=Path, default=Path("reports/errors"))
    ap.add_argument("--label-map", type=Path, default=Path("scripts/label_map.yaml"))
    args = ap.parse_args()

    split = args.preds.stem.replace("preds_", "")
    with args.preds.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sensitive, known = sensitive_sources(args.label_map)
    pairs = defaultdict(list)
    for r in rows:
        if r["pred"] != r["label"]:
            pairs[(r["label"], r["pred"])].append(r)

    out_rows, sheets = [], Counter()
    for (t, p), errs in sorted(pairs.items()):
        errs.sort(key=lambda r: -float(r[f"p_{p}"]))
        top = errs[: args.top]
        renderable = []
        for k, r in enumerate(top, 1):
            ok = may_render(r, sensitive, known)
            row = {"split": split, "true": t, "pred": p, "rank": k, "errors_in_pair": len(errs),
                   "file": Path(r["path"]).name, "source": r["source"], "orig_label": r["orig_label"],
                   "subcat": r["subcat"], "subtype": r["subtype"], "review_status": r["review_status"],
                   "p_true": r[f"p_{t}"], "p_pred": r[f"p_{p}"], "on_contact_sheet": "yes" if ok else "no"}
            out_rows.append(row)
            if ok:
                renderable.append({**row, "path": r["path"]})
        if renderable and "nudity" not in (t, p):
            sheet = args.sheets / f"{t}_as_{p}_{split}.png"
            contact_sheet(renderable, sheet, f"{split}: true {t}, predicted {p} - top {len(top)} of {len(errs)} "
                                              f"(shown: {len(renderable)} from non-sensitive datasets)")
            sheets[sheet.name] = len(renderable)
        print(f"  {t:8s} -> {p:8s}: {len(errs):4d} errors, top {len(top)} listed, {len(renderable)} on a sheet; "
              f"sources of the top {len(top)}: {dict(Counter(r['source'] for r in top).most_common())}")

    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Summary: {split}: {sum(len(v) for v in pairs.values())} errors in {len(pairs)} pairs; {len(out_rows)} "
          f"listed in {args.out}; contact sheets: {dict(sheets) or 'none'} in {args.sheets}/ (gitignored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
