"""Shared helpers for the KidGuard data scripts (metadata.csv, label map, names)."""

import csv
import fnmatch
import hashlib
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import yaml

try:  # folder names can be Mongolian; Windows consoles default to cp1252
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

CLASSES = ("safe", "nudity", "violence")
# Gore was merged into violence on 2026-12-06: violence = fights AND blood/gore.
# The old class name is still accepted where labels come in (review decisions,
# old rows) and becomes (class, subtype).
MERGED = {"gore": ("violence", "gore")}
SUBTYPES = ("fight", "gore", "unknown")  # `subtype` is set for violence rows only
METADATA = Path("data/metadata.csv")
COLUMNS = ["path", "label", "source", "group_id", "split", "orig_label", "subcat", "collector",
           "subtype", "review_status"]
IMAGES = Path("data/interim/images")
REJECTED = Path("data/interim/rejected")
BACKUPS = Path("data/interim/metadata_backups")
LABEL_MAP = Path("scripts/label_map.yaml")


def load_label_map(path: Path = LABEL_MAP) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("datasets", {})


def lookup(labels: dict, folder: str) -> str | None:
    """Our class for an original label folder; exact keys win over glob patterns."""
    if folder in labels:
        return labels[folder]
    for key, cls in labels.items():
        if any(ch in key for ch in "*?[") and fnmatch.fnmatchcase(folder, key):
            return cls
    return None


SPLIT_SEED = 42
TRAINABLE_UNSAFEBENCH = {"Unsafe__Violence", "Unsafe__Shocking"}  # old gore folders: always trainable
# Data keeper, 2026-12-06 (v2): half of the other UnsafeBench images may be trained on; the other
# half stays a test-only benchmark. Chosen by a hash of the group_id, so it never changes.
UNSAFEBENCH_TRAIN_FRACTION = 0.5


def is_test_only(r: dict, fraction: float = UNSAFEBENCH_TRAIN_FRACTION, seed: int = SPLIT_SEED) -> bool:
    """True for rows that may only ever be in test (npdi; the held-back half of UnsafeBench)."""
    if r["source"] == "npdi":
        return True
    if r["source"] == "unsafebench" and r["orig_label"] not in TRAINABLE_UNSAFEBENCH:
        key = f"{seed}:unsafebench_half:{r['group_id'] or r['path']}".encode("utf-8")
        return int(hashlib.sha1(key).hexdigest()[:8], 16) / 0xFFFFFFFF >= fraction
    return False


def source_for(name: str, entry: dict) -> str:
    """`source` value for a dataset: label_map `source:` override, else the dataset (folder) name."""
    return (entry or {}).get("source", name)


def status_for(entry: dict, folder: str) -> str:
    """review_status for a new row: label_map `review_status:` as one value or per label folder."""
    rs = (entry or {}).get("review_status", "")
    return (lookup(rs, folder) or "") if isinstance(rs, dict) else rs


def subtype_for(entry: dict, folder: str, cls: str) -> str:
    """Violence subtype for an original label folder (label_map `subtypes:`), else unknown."""
    if cls != "violence":
        return ""
    return lookup(entry.get("subtypes") or {}, folder) or "unknown"


def safe_name(text: str) -> str:
    """File-name-safe version of a stem: anything but letters, digits, '.', '-' becomes '_'."""
    out = re.sub(r"[^A-Za-z0-9.\-]+", "_", text).strip("_")
    return out or "unnamed"


def read_metadata(path: Path = METADATA) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{c: r.get(c, "") or "" for c in COLUMNS} for r in csv.DictReader(f)]


def write_metadata(rows: list[dict], dry_run: bool, path: Path = METADATA) -> None:
    """Back up the current file, then write rows sorted by path (atomic replace)."""
    if dry_run:
        return
    if path.is_file():
        BACKUPS.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, BACKUPS / f"metadata_{datetime.now():%Y%m%d_%H%M%S}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["path"]))
    os.replace(tmp, path)


def upsert(existing: list[dict], new: list[dict]) -> tuple[list[dict], int, int]:
    """Merge rows by path. Returns (rows, added, updated)."""
    by_path = {r["path"]: r for r in existing}
    added = updated = 0
    for r in new:
        r = {c: r.get(c, "") or "" for c in COLUMNS}
        if r["path"] in by_path:
            if by_path[r["path"]] != r:
                updated += 1
            by_path[r["path"]] = r
        else:
            added += 1
            by_path[r["path"]] = r
    return list(by_path.values()), added, updated


def move_to_rejected(path: Path, reason: str, label: str, dry_run: bool) -> Path:
    """Move a file to data/interim/rejected/<reason>/<label>/ (never deletes, never overwrites)."""
    dest = REJECTED / reason / label / path.name
    if dry_run:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem, n = dest.stem, 1
    while dest.exists():
        dest = dest.with_name(f"{stem}_{n}{dest.suffix}")
        n += 1
    shutil.move(str(path), dest)
    return dest


def rel(path: Path) -> str:
    return Path(path).as_posix()
