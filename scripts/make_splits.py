"""Assign train / val / test in data/metadata.csv (column `split`).

Units (images that must share one split): same group_id, or phash Hamming
distance <= --link-dist (default 8). Linking only groups images; nothing is
removed (deletion stays in dedup.py at <= 5).

Rules, in this order:
1. Test-only: a unit that contains a test-only row goes to test as a whole.
   Test-only rows (kg_common.is_test_only): source npdi, and the held-back
   half of UnsafeBench (all categories except Unsafe__Violence/Unsafe__Shocking,
   which are always trainable; the half is chosen by a hash of the group_id,
   --unsafebench-train-fraction, default 0.5 since v2). The trainable half
   goes through the normal split.
2. Holdout: a unit within --link-dist of any image in prototype/test_images
   goes to test (the prototype test set must never be trained on).
3. All other units: 80/10/10 by image count inside each stratum
   (majority label, majority source; for source=own also the subcat, so every
   own subcat lands in train, val AND test; for violence also the subtype, so
   fight and gore both land in train, val AND test). Units are ordered by
   sha1("<seed>:<first path of the unit>").
4. Training cap: inside train, safe and nudity keep at most --cap rows each
   (order sha1("<seed>:<path>")); every row with source own or unsafebench
   or an own hard-safe subcat is always kept. Rows left out get
   split=train_unused: they stay on the train side (never val/test) and are
   not trained on. Val and test keep their natural class mix.
5. Top-up (v2, error-driven): after the cap, up to TOPUP[label][group] more
   rows of the groups the model confuses most come back from train_unused
   (nsfw_detect drawings / neutral for safe, hentai for nudity). --no-topup
   turns it off.

Checks: no group_id and no <= --link-dist pair crosses sides (train_unused
counts as train), every test-only/holdout row is in test, every own subcat
has train, val and test.

Rows with review_status=pending (imported, not reviewed yet) get no split and
take no part in the units: they are never trained on until reviewed.

Reads metadata and phash values only (hash cache from dedup.py); never shows
an image. Writes metadata.csv (with backup) and reports/splits.md.

    python scripts/make_splits.py --dry-run
    python scripts/make_splits.py
"""

import argparse
import hashlib
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from dedup import load_hashes
from functools import partial

from kg_common import (CLASSES, SPLIT_SEED, UNSAFEBENCH_TRAIN_FRACTION, read_metadata, write_metadata)
from kg_common import is_test_only as kg_is_test_only

SPLITS = ("train", "train_unused", "val", "test")
CAP_LABELS = ("safe", "nudity")
KEEP_SOURCES = {"own", "unsafebench"}
KEEP_SUBCATS = {"hard_safe", "animated hard safe"}
# Phase 6 errors: drawings / neutral photos -> nudity (safe side), drawn nudity missed (nudity side).
# v3: drawings 1500 -> 3000 to balance the hentai top-up (mnv3_v2 flagged more safe drawings).
TOPUP = {"safe": {("nsfw_detect", "drawings"): 3000, ("nsfw_detect", "neutral"): 1500},
         "nudity": {("nsfw_detect", "hentai"): 1500}}
HOLDOUT_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".avif", ".bmp"}


def rank(seed: int, key: str) -> str:
    return hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()


def near_pairs(h: np.ndarray, max_dist: int, chunk: int = 512) -> np.ndarray:
    """All index pairs (i < j) with Hamming distance <= max_dist, as an (n, 2) array.

    Pigeonhole: split the 64 bits into max_dist + 1 blocks; two hashes within
    max_dist bits agree exactly on at least one block, so comparing inside
    equal-block buckets finds every pair."""
    n = len(h)
    edges = np.linspace(0, 64, max_dist + 2).round().astype(int)
    codes = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        key = (h >> np.uint64(lo)) & np.uint64((1 << int(hi - lo)) - 1)
        order = np.argsort(key, kind="stable")
        cuts = np.flatnonzero(np.diff(key[order])) + 1
        for grp in np.split(order, cuts):
            if len(grp) < 2:
                continue
            hv = h[grp]
            for s in range(0, len(grp), chunk):
                d = np.bitwise_count(hv[s:s + chunk, None] ^ hv[None, :])
                ii, jj = np.nonzero(d <= max_dist)
                ii += s
                keep = jj > ii
                a, b = grp[ii[keep]], grp[jj[keep]]
                codes.append(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
    if not codes:
        return np.zeros((0, 2), dtype=np.int64)
    u = np.unique(np.concatenate(codes))
    return np.stack([u // n, u % n], axis=1)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def majority(values) -> str:
    c = Counter(values)
    return sorted(c.items(), key=lambda x: (-x[1], x[0]))[0][0]


def holdout_hashes(dirs: list[Path]) -> np.ndarray:
    files = sorted(p for d in dirs if d.is_dir() for p in d.rglob("*")
                   if p.is_file() and p.suffix.lower() in HOLDOUT_EXTS)
    out = []
    for p in files:
        with Image.open(p) as im:
            out.append(int(str(imagehash.phash(im.convert("RGB"))), 16))
    return np.array(out, dtype=np.uint64)


def md_table(head: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
            + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""])


def main() -> int:
    ap = argparse.ArgumentParser(description="Assign train/val/test splits (group- and near-duplicate-safe).")
    ap.add_argument("--link-dist", type=int, default=8, help="phash distance that ties images to one split")
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=int, default=10000, help="max train rows for safe and nudity (0 = no cap)")
    ap.add_argument("--no-topup", action="store_true", help="skip the error-driven top-up after the cap")
    ap.add_argument("--unsafebench-train-fraction", type=float, default=UNSAFEBENCH_TRAIN_FRACTION,
                    help="share of the non-gore UnsafeBench images that may be trained on (rest: test-only)")
    ap.add_argument("--holdout", type=Path, nargs="*", default=[Path("prototype/test_images")])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--report", type=Path, default=Path("reports/splits.md"))
    ap.add_argument("--workers", type=int, default=4, help="for hashing files missing from the cache")
    ap.add_argument("--dry-run", action="store_true", help="write neither metadata.csv nor the report")
    args = ap.parse_args()
    is_test_only = partial(kg_is_test_only, fraction=args.unsafebench_train_fraction, seed=SPLIT_SEED)
    if not 0 <= args.link_dist <= 16:
        raise SystemExit("--link-dist must be 0..16")
    f_train, f_val, f_test = args.fractions
    if abs(f_train + f_val + f_test - 1) > 1e-6:
        raise SystemExit("--fractions must add up to 1")

    t0 = time.perf_counter()
    rows = sorted(read_metadata(), key=lambda r: r["path"])
    bad_labels = Counter(r["label"] for r in rows if r["label"] not in CLASSES)
    if bad_labels:
        raise SystemExit(f"labels that are not classes: {dict(bad_labels)}; run scripts/migrate_classes.py first")
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} metadata rows point to missing files (e.g. {missing[0]}); fix first")
    h_all, cached = load_hashes([r["path"] for r in rows], args.cache, args.workers)  # cache keeps every row
    is_pending = np.array([r["review_status"] == "pending" for r in rows], dtype=bool)
    pending = [r for r, p in zip(rows, is_pending) if p]  # not reviewed yet: no split, never trained on
    rows = [r for r, p in zip(rows, is_pending) if not p]
    h = h_all[~is_pending]
    n = len(rows)
    paths = [r["path"] for r in rows]
    print(f"rows: {n} (+ {len(pending)} pending review, left without a split); hashes: {cached} cached, "
          f"{len(h_all) - cached} computed")

    # --- units ---------------------------------------------------------------
    uf = UnionFind(n)
    first_of_group: dict[str, int] = {}
    for i, r in enumerate(rows):
        g = r["group_id"] or r["path"]
        if g in first_of_group:
            uf.union(first_of_group[g], i)
        else:
            first_of_group[g] = i
    pairs = near_pairs(h, args.link_dist)
    cross_group = 0
    for a, b in pairs.tolist():
        if rows[a]["group_id"] != rows[b]["group_id"]:
            cross_group += 1
        uf.union(a, b)
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        members[uf.find(i)].append(i)
    units = list(members.values())
    sizes = Counter(len(u) for u in units)
    print(f"near pairs <= {args.link_dist}: {len(pairs)} ({cross_group} across groups); "
          f"units: {len(units)} (largest {max(sizes)})")

    # --- forced test ------------------------------------------------------------
    hold = holdout_hashes(args.holdout)
    near_hold = np.zeros(n, dtype=bool)
    for hv in hold:
        near_hold |= np.bitwise_count(h ^ hv) <= args.link_dist
    split = [""] * n
    reason: dict[int, str] = {}  # unit index -> why it is forced to test
    strata: dict[tuple, list[int]] = defaultdict(list)
    for k, u in enumerate(units):
        if any(is_test_only(rows[i]) for i in u):
            reason[k] = "test_only"
        elif near_hold[u].any():
            reason[k] = "holdout"
        else:
            lab = majority(rows[i]["label"] for i in u)
            src = majority(rows[i]["source"] for i in u)
            if src == "own":
                sub = majority(rows[i]["subcat"] for i in u if rows[i]["source"] == src)
            else:
                sub = majority(rows[i]["subtype"] for i in u if rows[i]["label"] == lab)
            strata[(lab, src, sub)].append(k)
    for k, why in reason.items():
        for i in units[k]:
            split[i] = "test"
    pulled = Counter((rows[i]["label"], rows[i]["source"]) for k, why in reason.items() if why == "test_only"
                     for i in units[k] if not is_test_only(rows[i]))

    # --- 80/10/10 inside each stratum ------------------------------------------
    for key, ks in strata.items():
        ks.sort(key=lambda k: rank(args.seed, rows[units[k][0]]["path"]))
        total = sum(len(units[k]) for k in ks)
        acc = 0
        for k in ks:
            mid = (acc + len(units[k]) / 2) / total
            s = "train" if mid < f_train else "val" if mid < f_train + f_val else "test"
            for i in units[k]:
                split[i] = s
            acc += len(units[k])

    # --- training cap -----------------------------------------------------------
    capped = Counter()
    if args.cap:
        for lab in CAP_LABELS:
            idx = [i for i in range(n) if split[i] == "train" and rows[i]["label"] == lab]
            keep = {i for i in idx if rows[i]["source"] in KEEP_SOURCES or rows[i]["subcat"] in KEEP_SUBCATS}
            rest = sorted((i for i in idx if i not in keep), key=lambda i: rank(args.seed, rows[i]["path"]))
            room = max(0, args.cap - len(keep))
            for i in rest[room:]:
                split[i] = "train_unused"
            capped[lab] = len(rest[room:])
    topped = Counter()
    if args.cap and not args.no_topup:
        for lab, groups in TOPUP.items():
            for (src, orig), extra in groups.items():
                pool = sorted((i for i in range(n) if split[i] == "train_unused" and rows[i]["label"] == lab
                               and rows[i]["source"] == src and rows[i]["orig_label"] == orig),
                              key=lambda i: rank(args.seed, rows[i]["path"]))
                for i in pool[:extra]:
                    split[i] = "train"
                topped[f"{lab} {src}:{orig}"] = len(pool[:extra])

    # --- checks ----------------------------------------------------------------
    side = ["train" if s.startswith("train") else s for s in split]
    g_sides = defaultdict(set)
    for i, r in enumerate(rows):
        g_sides[r["group_id"] or r["path"]].add(side[i])
    leak_groups = sum(1 for v in g_sides.values() if len(v) > 1)
    leak_pairs = sum(1 for a, b in pairs.tolist() if side[a] != side[b])
    bad_test_only = sum(1 for i in range(n) if is_test_only(rows[i]) and split[i] != "test")
    bad_holdout = int(sum(1 for i in range(n) if near_hold[i] and split[i] != "test"))
    own_sub = defaultdict(Counter)
    for i, r in enumerate(rows):
        if r["source"] == "own":
            own_sub[r["subcat"]][side[i]] += 1
    own_missing = [sc for sc, c in own_sub.items() if not all(c[s] for s in ("train", "val", "test"))]
    unassigned = sum(1 for s in split if not s)
    ok = not (leak_groups or leak_pairs or bad_test_only or bad_holdout or own_missing or unassigned)

    # --- write -------------------------------------------------------------------
    changed = 0
    for i, r in enumerate(rows):
        changed += r["split"] != split[i]
        r["split"] = split[i]
    for r in pending:
        changed += r["split"] != ""
        r["split"] = ""
    if ok:
        write_metadata(rows + pending, args.dry_run)

    # --- report ------------------------------------------------------------------
    cs = Counter((r["label"], split[i]) for i, r in enumerate(rows))
    ss = Counter((r["source"], split[i]) for i, r in enumerate(rows))
    labels = [c for c in CLASSES if any(r["label"] == c for r in rows)]
    sources = sorted({r["source"] for r in rows})

    def split_rows(keys, counter):
        out = []
        for key in keys:
            vals = [counter[(key, s)] for s in SPLITS]
            out.append([key] + vals + [sum(vals)])
        tot = [sum(counter[(key, s)] for key in keys) for s in SPLITS]
        return out + [["**total**"] + tot + [sum(tot)]]

    train_cls = {c: cs[(c, "train")] for c in labels}
    t_all = sum(train_cls.values())
    forced = Counter(why for k, why in reason.items() for _ in units[k])
    big = sorted(units, key=len, reverse=True)[:5]
    lines = [
        "# Splits", "",
        f"Generated by `scripts/make_splits.py` (seed {args.seed}). Units = same group_id or phash distance "
        f"<= {args.link_dist} (grouping only). Fractions {f_train:.0%}/{f_val:.0%}/{f_test:.0%} by image count "
        f"inside strata (label, source; own also per subcat, violence also per subtype). Test-only: npdi and "
        f"{1 - args.unsafebench_train_fraction:.0%} of UnsafeBench outside Unsafe__Violence/Unsafe__Shocking "
        f"(hash of group_id). Holdout: units within {args.link_dist} of "
        f"{', '.join(d.as_posix() for d in args.holdout)} ({len(hold)} images) go to test.", "",
        f"Training cap: {', '.join(CAP_LABELS)} at {args.cap} train rows each (all of "
        f"{', '.join(sorted(KEEP_SOURCES))} and {', '.join(sorted(KEEP_SUBCATS))} kept); the rest is `train_unused` "
        f"(train side, not trained on). Top-up after the cap: "
        + (", ".join(f"{k} +{v}" for k, v in topped.items()) if topped else "none")
        + ". Val/test keep the natural distribution.", "",
        "## Per class", ""]
    lines += md_table(["class"] + list(SPLITS) + ["total"], split_rows(labels, cs))
    lines += ["## Per source", ""]
    lines += md_table(["source"] + list(SPLITS) + ["total"], split_rows(sources, ss))
    lines += ["## Own screenshots per subcat", ""]
    lines += md_table(["subcat", "train", "val", "test", "total"],
                      [[sc, c["train"], c["val"], c["test"], sum(c.values())] for sc, c in sorted(own_sub.items())])
    vt = Counter((r["subtype"], split[i]) for i, r in enumerate(rows) if r["label"] == "violence")
    lines += ["## Violence per subtype", ""]
    lines += md_table(["subtype"] + list(SPLITS) + ["total"], split_rows(sorted({k for k, _ in vt}), vt))
    rs = Counter((r["review_status"] or "-", split[i]) for i, r in enumerate(rows) if r["review_status"])
    if rs:
        lines += ["## Review status (reviewed / auto-labelled rows only)", ""]
        lines += md_table(["review_status"] + list(SPLITS) + ["total"], split_rows(sorted({k for k, _ in rs}), rs))
    inv = {c: t_all / (len(labels) * train_cls[c]) for c in labels if train_cls[c]}
    sq = {c: inv[c] ** 0.5 for c in inv}
    sq_mean = sum(sq[c] * train_cls[c] for c in sq) / t_all  # normalise: mean weight per training image = 1
    lines += ["## Training mix (split = train)", "",
              "Phase 5 plan: sqrt(inverse frequency) class weights; plain inverse only if violence recall is low.", ""]
    lines += md_table(["class", "images", "share", "weight sqrt-inverse (planned)", "weight inverse"],
                      [[c, train_cls[c], f"{100 * train_cls[c] / t_all:.1f}%",
                        f"{sq[c] / sq_mean:.2f}" if c in sq else "-",
                        f"{inv[c]:.2f}" if c in inv else "-"] for c in labels])
    lines += ["## Units and forced test", "",
              f"- near pairs <= {args.link_dist}: {len(pairs)} ({cross_group} between different group_ids)",
              f"- units: {len(units)}; size distribution: "
              + ", ".join(f"{k}:{v}" for k, v in sorted(sizes.items())[:10])
              + (f", ... largest {max(sizes)}" if len(sizes) > 10 else ""),
              "- largest units: " + "; ".join(
                  f"{len(u)} images ({', '.join(f'{k} {v}' for k, v in Counter(rows[i]['label'] + '/' + rows[i]['source'] for i in u).most_common(3))})"
                  for u in big),
              f"- forced to test: test_only {forced['test_only']} images, holdout {forced['holdout']} images",
              f"- trainable rows pulled into test because their unit holds a test-only row: "
              + (", ".join(f"{lab}/{src} {v}" for (lab, src), v in pulled.most_common()) or "none"),
              f"- training cap moved to train_unused: " + ", ".join(f"{k} {v}" for k, v in capped.items()),
              f"- top-up back into train: " + (", ".join(f"{k} {v}" for k, v in topped.items()) or "none"), "",
              f"- pending review (review_status=pending, no split): {len(pending)} "
              + (f"({', '.join(f'{k} {v}' for k, v in Counter(r['source'] for r in pending).items())})" if pending else ""),
              "",
              "## Leak checks", "",
              f"- group_ids on more than one side: {leak_groups}",
              f"- pairs <= {args.link_dist} on different sides: {leak_pairs}",
              f"- test-only rows outside test: {bad_test_only}",
              f"- rows near a holdout image outside test: {bad_holdout}",
              f"- own subcats missing train, val or test: {', '.join(own_missing) or 'none'}",
              f"- rows without a split: {unassigned}", ""]
    text = "\n".join(lines)
    print(text)
    if not args.dry_run:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    verdict = "all checks passed" if ok else "CHECKS FAILED, metadata.csv not written"
    print(f"Summary: {n} rows in {len(units)} units; "
          + ", ".join(f"{s} {sum(1 for x in split if x == s)}" for s in SPLITS)
          + f"; {changed} rows changed split; {verdict}"
          + (" (dry run, nothing written)" if args.dry_run else f"; wrote {args.report}")
          + f" in {time.perf_counter() - t0:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
