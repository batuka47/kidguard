"""Zero-shot CLIP pre-labelling of one class, so a human reviews only the unclear images.

Used on 2026-12-06 for the old gore class (since merged into violence). A
"gore" decision now means violence with subtype gore (apply_review.py), so on
the violence class this script suggests fight / gore subtypes.

    python scripts/clip_autolabel.py --dry-run
    python scripts/clip_autolabel.py

CLIP (openai/clip-vit-base-patch32) scores every image of --label (default
gore) against these prompts (softmax over all of them); each prompt stands
for one class:
    blood     "a photo of blood and injuries"  -> gore
    fight     "people fighting without blood"  -> violence
    weapon    "a weapon"                       -> violence
    harmless  "a normal harmless photo"        -> safe
margin = probability of the top prompt minus the best prompt of ANOTHER class
(the two violence prompts never count against each other).

- margin >= --margin (0.15): auto label = class of the top prompt. Written to
  decisions_clip_auto_<label>.csv (path,old_label,new_label,source=clip_auto);
  an auto label equal to the current label means "keep".
- margin < --margin: uncertain. These go on the review page, most uncertain
  first, pre-selected = current label, CLIP scores shown.
- --spot-check auto-labelled images (random with --seed, spread evenly over
  the auto labels) go on the same page FIRST, marked "spot-check", with
  CLIP's label pre-selected: correct it where CLIP is wrong. apply_review.py
  lets the manual decision win and reports how often CLIP was right.

Outputs (data/interim/review/, gitignored):
    clip_scores_<label>.csv           every image, all probabilities
    decisions_clip_auto_<label>.csv   the confident decisions
    <label>_uncertain/index.html      the review page
Moves no file and changes no label (apply_review.py does that).
Never runs on the nudity class.
"""

import argparse
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from kg_common import CLASSES, MERGED, read_metadata
from review import build_page

PROMPTS = [  # (short name, prompt, class)
    ("blood", "a photo of blood and injuries", "gore"),
    ("fight", "people fighting without blood", "violence"),
    ("weapon", "a weapon", "violence"),
    ("harmless", "a normal harmless photo", "safe"),
]


def clip_probs(paths: list[str], model_id: str, batch: int) -> np.ndarray:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    tok = {k: v.to(device) for k, v in
           proc(text=[p for _, p, _ in PROMPTS], return_tensors="pt", padding=True).items()}
    out = []
    with torch.no_grad():
        for s in tqdm(range(0, len(paths), batch), desc=f"CLIP ({device})", unit="batch"):
            ims = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    ims.append(im.convert("RGB"))
            pv = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            logits = model(pixel_values=pv, **tok).logits_per_image
            out.append(torch.softmax(logits, -1).float().cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="CLIP zero-shot pre-labelling + review page for the unclear images.")
    ap.add_argument("--label", default="violence",
                    choices=[c for c in list(CLASSES) + list(MERGED) if c != "nudity"])
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--margin", type=float, default=0.15, help="min margin for an automatic label")
    ap.add_argument("--spot-check", type=int, default=30, help="auto-labelled images added to the page")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-root", type=Path, default=Path("data/interim/review"))
    ap.add_argument("--dry-run", action="store_true", help="score and print only, write nothing")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = sorted((r for r in read_metadata() if r["label"] == args.label and Path(r["path"]).is_file()),
                  key=lambda r: r["path"])
    if not rows:
        print(f"Summary: no {args.label} images; nothing to do")
        return 1
    probs = clip_probs([r["path"] for r in rows], args.model, args.batch)
    cls_of = np.array([c for _, _, c in PROMPTS])
    names = [n for n, _, _ in PROMPTS]

    res = []
    for r, p in zip(rows, probs):
        top = int(p.argmax())
        other = p[cls_of != cls_of[top]].max()
        margin = float(p[top] - other)
        auto = str(cls_of[top]) if margin >= args.margin else ""
        note = " · ".join(f"{n} {v:.2f}" for n, v in zip(names, p)) + f" · margin {margin:.2f}"
        res.append({"row": r, "p": p, "top": names[top], "top_cls": str(cls_of[top]), "margin": margin,
                    "auto": auto, "note": note, "page": ""})

    autos = [x for x in res if x["auto"]]
    unsure = sorted((x for x in res if not x["auto"]), key=lambda x: (x["margin"], x["row"]["path"]))
    # spot-check: random per auto label (seeded), taken round-robin so every auto label is checked
    rng = random.Random(args.seed)
    pools = {}
    for lab in sorted({x["auto"] for x in autos}):
        pool = sorted((x for x in autos if x["auto"] == lab), key=lambda x: x["row"]["path"])
        rng.shuffle(pool)
        pools[lab] = pool
    spot = []
    while len(spot) < args.spot_check and any(pools.values()):
        for lab in list(pools):
            if pools[lab] and len(spot) < args.spot_check:
                spot.append(pools[lab].pop())
    for x in spot:
        x["page"] = "spot-check"
    for x in unsure:
        x["page"] = "uncertain"

    # --- outputs -----------------------------------------------------------------
    name = f"{args.label}_uncertain"
    out_dir = args.out_root / name
    # the page shows classes only: an old class name (gore) is pre-selected as its new class (violence)
    items = ([{**x["row"], "tag": "spot-check", "preset": MERGED.get(x["auto"], (x["auto"],))[0],
               "note": x["note"]} for x in spot]
             + [{**x["row"], "tag": "uncertain", "note": x["note"]} for x in unsure])
    intro = (f"{len(spot)} spot-check images first: CLIP's automatic label is pre-selected, change it only where "
             f"CLIP is wrong. Then {len(unsure)} uncertain images (CLIP margin < {args.margin}), most uncertain "
             f"first, pre-selected = {args.label} (keep). Finish with Export CSV.")
    scores_csv = args.out_root / f"clip_scores_{args.label}.csv"
    dec_csv = args.out_root / f"decisions_clip_auto_{args.label}.csv"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "index.html").write_text(build_page(items, name, out_dir, intro), encoding="utf-8")
        with scores_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "orig_label"] + [f"p_{n}" for n in names] + ["top", "margin", "auto_label", "page"])
            for x in res:
                w.writerow([x["row"]["path"], x["row"]["orig_label"]] + [f"{v:.4f}" for v in x["p"]]
                           + [x["top"], f"{x['margin']:.4f}", x["auto"], x["page"]])
        with dec_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "old_label", "new_label", "source"])
            for x in autos:
                w.writerow([x["row"]["path"], args.label, x["auto"], "clip_auto"])

    # --- print -------------------------------------------------------------------
    by_orig = Counter((x["row"]["orig_label"], x["auto"] or "uncertain") for x in res)
    origs = sorted({x["row"]["orig_label"] for x in res})
    order = list(CLASSES) + list(MERGED)
    cols = sorted({x["auto"] for x in autos}, key=order.index) + ["uncertain"]
    print(f"\n| orig_label | " + " | ".join(f"auto {c}" if c != "uncertain" else c for c in cols) + " | total |")
    print("|---" * (len(cols) + 2) + "|")
    for o in origs:
        vals = [by_orig[(o, c)] for c in cols]
        print(f"| {o} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
    tot = [sum(by_orig[(o, c)] for o in origs) for c in cols]
    print("| **total** | " + " | ".join(map(str, tot)) + f" | {sum(tot)} |")
    bins = Counter(min(int(x["margin"] / 0.05), 3) for x in unsure)
    print("uncertain by margin: " + ", ".join(f"{b * 0.05:.2f}-{(b + 1) * 0.05:.2f}: {bins[b]}"
                                               for b in range(int(np.ceil(args.margin / 0.05)))))
    print("top prompt overall: " + ", ".join(f"{k} {v}" for k, v in Counter(x["top"] for x in res).most_common()))
    print("spot-check per auto label: " + ", ".join(f"{k} {v}" for k, v in Counter(x["auto"] for x in spot).items()))
    print(f"Summary: {len(res)} {args.label} images; auto-labelled {len(autos)} ("
          + ", ".join(f"{c} {sum(1 for x in autos if x['auto'] == c)}" for c in cols if c != "uncertain")
          + f"), uncertain {len(unsure)}; review page {len(items)} images ({len(spot)} spot-check + "
          f"{len(unsure)} uncertain)"
          + (" (dry run, nothing written)" if args.dry_run else
             f"; wrote {dec_csv}, {scores_csv}, {(out_dir / 'index.html').resolve()}")
          + f" in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
