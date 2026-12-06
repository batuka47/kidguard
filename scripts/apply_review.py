"""Apply review decisions (path,old_label,new_label[,source]) to data/metadata.csv.

Several decision files can be given. `source` says who decided: "manual"
(the review page; also the default when the column is missing) or an
automatic source such as "clip_auto". When one image has both, the manual
decision wins, and the overlap is reported as agreement with the automatic
source, per automatic label (the spot-check). Different decisions from the
same level = conflict (skipped).

Labels: a class, "reject", or a merged old class name: "gore" means
violence with subtype gore. "violence" for an image that was gore means
subtype fight (the reviewer said: violent, but not gore).

For every decided image (review_status becomes "manual", or
"clip_unverified" for clip_auto / "<source>_unverified" for other automatic
sources):
- same class as now: the file stays; subtype / review_status are updated
  (counted as kept).
- another class: relabel. The file moves to data/interim/images/<class>/
  (same name, never overwrites); in metadata.csv `label`, `path`, `subtype`
  and `review_status` change, `split` is cleared (re-run make_splits.py), and
  source, group_id, orig_label, subcat, collector stay (orig_label keeps the
  dataset's own label, e.g. Unsafe__Violence).
- new_label == reject: the file moves to data/interim/rejected/review/<old>/
  and the row leaves metadata.csv.
- --drop-label X: a new label X (from any decider) is not applied as a
  relabel; the file moves to data/interim/rejected/<--drop-reason>/<old>/
  instead (gore review: "safe" -> rejected/clip_safe/).
- --hold-if-disagree X=N: if the manual review disagrees with more than N
  automatic X labels on the spot-check, NO automatic X decision is applied;
  they are written to data/interim/review/held_<source>_<X>.csv for review
  (python scripts/review.py --label <old> --from-csv <that file>).
- --relabel-set "X:col=value,col=value": when an image is relabelled TO
  class X, also set these columns (source, subcat, collector, orig_label).
  own_violence review: "safe:source=own,subcat=hard_safe,orig_label=violence"
  (game / cartoon fights become hard-safe own screenshots).
Skipped and counted: paths not in metadata.csv, missing files, rows whose
current label is not old_label (stale export), unknown labels, conflicts.

Moved files keep their phash: their key in the hash cache is updated.
Writes a full log to data/interim/review/applied_<time>.csv and appends the
counts (no file names) to reports/review.md.

    python scripts/apply_review.py --decisions review_gore.csv --dry-run
    python scripts/apply_review.py --decisions data/interim/review/decisions_clip_auto_gore.csv \\
        <Downloads>/review_gore_uncertain.csv --drop-label safe --drop-reason clip_safe \\
        --hold-if-disagree violence=1 --dry-run
"""

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from kg_common import CLASSES, IMAGES, MERGED, move_to_rejected, read_metadata, rel, write_metadata

ACTIONS = ("kept", "relabel", "drop", "reject", "held")
LABELS = set(CLASSES) | set(MERGED)
STATUS = {"manual": "manual", "clip_auto": "clip_unverified"}


def level(source: str) -> int:
    return 2 if source == "manual" else 1


def resolve(old: str, new: str, subtype: str) -> tuple[str, str]:
    """Decision label -> (class, subtype)."""
    if new in MERGED:
        return MERGED[new]
    if new == "violence":
        return "violence", "fight" if old in MERGED else (subtype or "unknown")
    return new, ""


def read_decisions(files: list[Path]):
    """-> ({path: (old, new, decider)}, rows read, conflicting paths,
           Counter((auto source, auto label, manual label)) for images decided by both)."""
    seen: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    total = 0
    for f in files:
        with f.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            need = {"path", "old_label", "new_label"}
            if not need <= set(reader.fieldnames or []):
                raise SystemExit(f"{f}: needs columns {sorted(need)}, has {reader.fieldnames}")
            for r in reader:
                total += 1
                src = (r.get("source") or "").strip() or "manual"
                seen[r["path"].strip()].append((r["old_label"].strip(), r["new_label"].strip(), src))
    out, conflicts, overlap = {}, [], Counter()
    for p, ds in seen.items():
        best = max(level(s) for _, _, s in ds)
        top = {(o, n) for o, n, s in ds if level(s) == best}
        if len(top) > 1:
            conflicts.append(p)
            continue
        (old, new), = top
        out[p] = (old, new, next(s for _, _, s in ds if level(s) == best))
        for o, n, s in ds:
            if level(s) < best:
                overlap[(s, n, new)] += 1
    return out, total, sorted(conflicts), overlap


def parse_holds(items: list[str]) -> dict[str, int]:
    holds = {}
    for it in items or []:
        lab, _, n = it.partition("=")
        if lab not in LABELS or not n.isdigit():
            raise SystemExit(f"--hold-if-disagree expects LABEL=N with LABEL in {sorted(LABELS)}, got '{it}'")
        holds[lab] = int(n)
    return holds


SETTABLE = ("source", "subcat", "collector", "orig_label")


def parse_sets(items: list[str]) -> dict[str, dict[str, str]]:
    out = {}
    for it in items or []:
        lab, _, rest = it.partition(":")
        if lab not in CLASSES or not rest:
            raise SystemExit(f"--relabel-set expects 'CLASS:col=value,...' with CLASS in {CLASSES}, got '{it}'")
        kv = {}
        for pair in rest.split(","):
            col, eq, val = pair.partition("=")
            if col.strip() not in SETTABLE or not eq:
                raise SystemExit(f"--relabel-set: column must be one of {SETTABLE}, got '{pair}'")
            kv[col.strip()] = val.strip()
        out[lab] = kv
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply review decisions (relabel / drop / reject) to metadata.csv.")
    ap.add_argument("--decisions", type=Path, nargs="+", required=True, help="decision CSV file(s)")
    ap.add_argument("--drop-label", nargs="*", default=[], choices=sorted(LABELS),
                    help="new labels that are not applied; those files go to rejected/<--drop-reason>/")
    ap.add_argument("--drop-reason", default="dropped", help="rejected/ subfolder for --drop-label")
    ap.add_argument("--hold-if-disagree", nargs="*", default=[], metavar="LABEL=N",
                    help="hold all automatic LABEL decisions if the spot-check disagrees with more than N")
    ap.add_argument("--relabel-set", nargs="*", default=[], metavar="CLASS:col=value,...",
                    help="extra columns to set on images relabelled to CLASS")
    ap.add_argument("--cache", type=Path, default=Path("data/interim/hashes.parquet"))
    ap.add_argument("--log-dir", type=Path, default=Path("data/interim/review"))
    ap.add_argument("--report", type=Path, default=Path("reports/review.md"))
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, move and write nothing")
    args = ap.parse_args()
    holds = parse_holds(args.hold_if_disagree)
    sets = parse_sets(args.relabel_set)
    drop = set(args.drop_label)

    decisions, total, conflicts, overlap = read_decisions(args.decisions)

    # --- spot-check agreement per automatic label (labels as decided, before --drop-label) ---------
    spot = defaultdict(Counter)  # (auto source, auto label) -> agree / disagree
    for (s, a, m), v in overlap.items():
        spot[(s, a)]["agree" if a == m else "disagree"] += v
    held_keys = {(s, a) for (s, a), c in spot.items() if a in holds and c["disagree"] > holds[a]}
    for lab in holds:
        if not any(a == lab for _, a in spot):
            print(f"  ! --hold-if-disagree {lab}: no spot-checked automatic '{lab}' decisions found")

    rows = read_metadata()
    by_path = {r["path"]: r for r in rows}
    actions, skipped = Counter(), Counter()
    changes = Counter()  # (dataset source, orig_label, old, result, decided by)
    by_decider = Counter()  # (decided by, action)
    log, moved, removed, held = [], {}, set(), defaultdict(list)
    meta_changed = 0
    result_counts = Counter()  # (class, subtype, review_status) after this run, for applied decisions

    for path, (old, new, who) in sorted(decisions.items()):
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
        if new not in LABELS and new != "reject":
            skipped[f"unknown label '{new}'"] += 1
            continue
        status = STATUS.get(who, f"{who}_unverified")
        src_before, orig_before = r["source"], r["orig_label"]  # --relabel-set may change them
        if (who, new) in held_keys:
            held[(who, new)].append((path, old, new))
            act, dest, result = "held", None, f"{new} (held)"
        elif new == "reject" or new in drop:
            reason = "review" if new == "reject" else args.drop_reason
            dest = move_to_rejected(Path(path), reason, old, args.dry_run)
            removed.add(path)
            act, result = ("reject", "reject") if new == "reject" else ("drop", f"{new} -> rejected/{reason}")
        else:
            cls, sub = resolve(old, new, r["subtype"])
            result = cls + (f"/{sub}" if sub else "")
            result_counts[(cls, sub, status)] += 1
            if cls == r["label"]:
                act, dest = "kept", None
                if (r["subtype"], r["review_status"]) != (sub, status):
                    meta_changed += 1
                    if not args.dry_run:
                        r["subtype"], r["review_status"] = sub, status
            else:
                extra = sets.get(cls, {})
                if extra:
                    result += " (" + ", ".join(f"{k}={v}" for k, v in extra.items()) + ")"
                dest = IMAGES / cls / Path(path).name
                stem, k = dest.stem, 1
                while dest.exists():
                    dest = dest.with_name(f"{stem}_{k}{dest.suffix}")
                    k += 1
                if not args.dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, dest)
                    r.update(label=cls, path=rel(dest), split="", subtype=sub, review_status=status, **extra)
                moved[path] = rel(dest)
                act = "relabel"
        actions[act] += 1
        by_decider[(who, act)] += 1
        if act != "kept":
            changes[(src_before, orig_before, old, result, who)] += 1
        if dest is not None:
            log.append({"path": path, "old_label": old, "new_label": new, "source": who,
                        "action": act, "new_path": rel(dest)})

    # --- summary lines -------------------------------------------------------------------------
    info = []
    if spot:
        n_over = sum(sum(c.values()) for c in spot.values())
        agree = sum(c["agree"] for c in spot.values())
        info.append(f"Spot-check (decided both automatically and manually): manual agreed on {agree} of "
                    f"{n_over} ({100 * agree / n_over:.0f}%). Per automatic label: "
                    + ", ".join(f"{s} {a} {c['agree']}/{sum(c.values())}" for (s, a), c in sorted(spot.items()))
                    + ".")
        info += [f"- {s} said {a}, manual said {m}: {v}" for (s, a, m), v in sorted(overlap.items()) if a != m]
    for (s, a) in sorted(held_keys):
        info.append(f"HELD: {len(held[(s, a)])} automatic '{a}' decisions from {s} were NOT applied "
                    f"(spot-check disagreed {spot[(s, a)]['disagree']} times > {holds[a]}).")
    for (s, a) in sorted(k for k in spot if k[1] in holds and k not in held_keys):
        info.append(f"Hold rule {a}: spot-check disagreed {spot[(s, a)]['disagree']} times "
                    f"(limit {holds[a]}), so the automatic '{a}' decisions are applied.")
    if drop:
        info.append(f"Drop rule: new label {', '.join(sorted(drop))} -> data/interim/rejected/{args.drop_reason}/ "
                    f"({actions['drop']} images).")
    if result_counts:
        info.append("Applied labels (class/subtype, review_status): " + ", ".join(
            f"{c}{'/' + s if s else ''} {st} {v}" for (c, s, st), v in sorted(result_counts.items())) + ".")
    if meta_changed:
        info.append(f"Same class, subtype/review_status updated in place: {meta_changed} images.")
    deciders = sorted({w for w, _ in by_decider})
    decider_line = "; ".join(f"{w}: " + ", ".join(f"{a} {by_decider[(w, a)]}" for a in ACTIONS if by_decider[(w, a)])
                             for w in deciders)

    # --- write -----------------------------------------------------------------------------------
    if not args.dry_run:
        for (s, a), items in held.items():
            f = args.log_dir / f"held_{s}_{a}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["path", "old_label", "new_label", "source"])
                w.writerows([p, o, n, s] for p, o, n in items)
            print(f"held decisions written to {f}")
    if not args.dry_run and (moved or removed or meta_changed):
        write_metadata([r for r in rows if r["path"] not in removed], dry_run=False)
        if moved and args.cache.is_file():
            df = pd.read_parquet(args.cache)
            df["path"] = df["path"].replace(moved)
            df.to_parquet(args.cache, index=False)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = args.log_dir / f"applied_{stamp}.csv"
        with log_file.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["path", "old_label", "new_label", "source", "action", "new_path"])
            w.writeheader()
            w.writerows(log)
        lines = [] if args.report.is_file() else ["# Review decisions applied", "",
                                                  "Written by `scripts/apply_review.py`. Counts only.", ""]
        lines += [f"## {datetime.now():%Y-%m-%d %H:%M} ({', '.join(f.name for f in args.decisions)})", "",
                  f"Decision rows {total} for {len(decisions) + len(conflicts)} images; "
                  + ", ".join(f"{a} {actions[a]}" for a in ACTIONS)
                  + f", skipped {sum(skipped.values())}"
                  + (f" ({', '.join(f'{k} {v}' for k, v in skipped.items())})" if skipped else "")
                  + (f", conflicting {len(conflicts)}" if conflicts else "") + ".", "",
                  f"By decider: {decider_line}.", ""]
        lines += info + ([""] if info else [])
        lines += ["| source | original label | from | result | decided by | images |", "|---|---|---|---|---|---|"]
        lines += [f"| {s} | {o} | {a} | {b} | {w} | {v} |" for (s, o, a, b, w), v in sorted(changes.items())]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n\n")
        print(f"log: {log_file}; report: {args.report}")

    for (s, o, a, b, w), v in sorted(changes.items()):
        print(f"  {v:6d}  {s}:{o}  {a} -> {b}  ({w})")
    for k, v in skipped.items():
        print(f"  skipped {v}: {k}")
    if conflicts:
        print(f"  skipped {len(conflicts)}: conflicting decisions at the same level")
    for line in info:
        print(f"  {line}")
    if decider_line:
        print(f"  by decider: {decider_line}")
    print(f"Summary: {total} decision rows for {len(decisions) + len(conflicts)} images; "
          + ", ".join(f"{a} {actions[a]}" for a in ACTIONS)
          + f", skipped {sum(skipped.values()) + len(conflicts)}"
          + (" (dry run, nothing moved)" if args.dry_run else
             ("; re-run scripts/make_splits.py" if moved or removed else "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
