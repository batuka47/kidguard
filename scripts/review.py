"""Build an HTML page to review (and relabel) the images of one class.

    python scripts/review.py --label gore
    python scripts/review.py --label gore --orig-label Unsafe__Violence

Writes data/interim/review/<name>/index.html (gitignored). Images are linked
from data/interim/images/, not copied. Open the page in a browser:
  - every image starts as "keep" (its current label)
  - click a button under an image, or select a tile and press
    s safe, v violence, g gore, n nudity, r reject, k keep
    (the next tile is selected automatically; arrow keys move)
  - click an image (or press Enter) to see it large; Esc closes
  - your choices are kept in the browser between visits
  - "Export CSV" saves review_<name>.csv (path,old_label,new_label) to your
    Downloads folder
Then:
    python scripts/apply_review.py --decisions <Downloads>/review_<name>.csv --dry-run
    python scripts/apply_review.py --decisions <Downloads>/review_<name>.csv
    python scripts/make_splits.py

The nudity class is refused: CLAUDE.md forbids rendering nudity images, and
this page is a rendering of the images.
"""

import argparse
import html
import json
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from kg_common import CLASSES, read_metadata

OPTIONS = list(CLASSES) + ["reject"]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review __TITLE__</title>
<style>
:root{--bg:#1c1e22;--panel:#26292f;--text:#e9e9ea;--muted:#9da3ab;--line:#3a3f47;--focus:#5b9bff;
--safe:#3d9d64;--nudity:#a865c9;--violence:#d98a2b;--gore:#cf4444;--reject:#7b7f86}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);
padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center}
h1{font-size:16px;margin:0}
.counts span{margin-right:10px;white-space:nowrap}
.keys{color:var(--muted);font-size:12px}
button,select{font:inherit;color:var(--text);background:#30343b;border:1px solid var(--line);
border-radius:6px;padding:4px 10px;cursor:pointer}
button:hover{border-color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;padding:16px}
.tile{background:var(--panel);border:3px solid transparent;border-radius:8px;overflow:hidden;outline:none}
.tile:focus{box-shadow:0 0 0 3px var(--focus)}
.tile img{width:100%;height:210px;object-fit:contain;background:#000;display:block;cursor:zoom-in}
.meta{padding:6px 8px 4px;font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.btns{display:flex;flex-wrap:wrap;gap:4px;padding:0 8px 8px}
.btns button{flex:1 1 auto;padding:3px 4px;font-size:12px}
.btns button.on{background:var(--c);border-color:var(--c);color:#fff;font-weight:600}
.hidden{display:none}
#big{position:fixed;inset:0;z-index:5;background:rgba(0,0,0,.92);display:none;flex-direction:column;
align-items:center;justify-content:center;gap:10px;padding:16px}
#big.open{display:flex}
#big img{max-width:100%;max-height:80vh;object-fit:contain}
#bigcap{color:var(--muted);text-align:center}
</style></head><body>
<header>
  <h1>Review: __TITLE__</h1>
  <div class="counts" id="counts"></div>
  <select id="filter" aria-label="Show">
    <option value="all">show all</option><option value="changed">show changed only</option>
  </select>
  <button id="export">Export CSV</button>
  <button id="clear">Clear choices</button>
  <div class="keys">keys: s safe · v violence · g gore · n nudity · r reject · k keep · arrows move · Enter large</div>
</header>
<main class="grid" id="grid"></main>
<div id="big" role="dialog" aria-label="Large view"><img id="bigimg" alt=""><div id="bigcap"></div></div>
<script>
const ITEMS = __ITEMS__;
const NAME = __NAME__;
const OPTS = __OPTS__;
const HOT = {s:"safe", n:"nudity", v:"violence", g:"gore", r:"reject"};
const STORE = "kg_review_" + NAME;
let dec = {};
try { dec = JSON.parse(localStorage.getItem(STORE) || "{}") || {}; } catch (e) { dec = {}; }
function save() { try { localStorage.setItem(STORE, JSON.stringify(dec)); } catch (e) {} }
const choice = i => dec[ITEMS[i].p] || ITEMS[i].l;
const grid = document.getElementById("grid");
const tiles = [];
ITEMS.forEach((it, i) => {
  const t = document.createElement("div");
  t.className = "tile"; t.tabIndex = 0; t.dataset.i = i;
  const img = document.createElement("img");
  img.loading = "lazy"; img.src = it.src; img.alt = it.name;
  img.addEventListener("click", () => openBig(i));
  const meta = document.createElement("div");
  meta.className = "meta"; meta.textContent = it.name + " · " + it.o + (it.s ? " · " + it.s : "");
  meta.title = it.p;
  const btns = document.createElement("div");
  btns.className = "btns";
  OPTS.forEach(o => {
    const b = document.createElement("button");
    b.textContent = o === it.l ? o + " (keep)" : o;
    b.dataset.o = o; b.style.setProperty("--c", "var(--" + o + ")");
    b.addEventListener("click", () => setChoice(i, o));
    btns.appendChild(b);
  });
  t.append(img, meta, btns);
  t.addEventListener("focus", () => { cur = i; });
  grid.appendChild(t); tiles.push(t);
  paint(i);
});
let cur = 0, bigOpen = false;
function paint(i) {
  const c = choice(i), t = tiles[i];
  t.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.o === c));
  t.style.borderColor = c === ITEMS[i].l ? "transparent" : "var(--" + c + ")";
  applyFilter(i);
}
function applyFilter(i) {
  const f = document.getElementById("filter").value;
  tiles[i].classList.toggle("hidden", f === "changed" && choice(i) === ITEMS[i].l);
}
function counts() {
  const c = {}; let changed = 0;
  ITEMS.forEach((it, i) => { const v = choice(i); c[v] = (c[v] || 0) + 1; if (v !== it.l) changed++; });
  document.getElementById("counts").innerHTML = "";
  const parts = [ITEMS.length + " images", changed + " changed"].concat(OPTS.filter(o => c[o]).map(o => o + " " + c[o]));
  parts.forEach(p => { const s = document.createElement("span"); s.textContent = p; document.getElementById("counts").appendChild(s); });
}
function setChoice(i, o) {
  if (o === ITEMS[i].l) delete dec[ITEMS[i].p]; else dec[ITEMS[i].p] = o;
  save(); paint(i); counts(); if (bigOpen) caption();
}
function visible() { return tiles.map((t, i) => i).filter(i => !tiles[i].classList.contains("hidden")); }
function move(step) {
  const v = visible(); if (!v.length) return;
  let k = v.indexOf(cur); if (k < 0) k = 0; else k = Math.max(0, Math.min(v.length - 1, k + step));
  cur = v[k];
  if (bigOpen) showBig(); else { tiles[cur].focus({preventScroll: true}); tiles[cur].scrollIntoView({block: "nearest"}); }
}
function columns() {
  const v = visible(); if (v.length < 2) return 1;
  const top = tiles[v[0]].offsetTop; let n = 0;
  for (const i of v) { if (tiles[i].offsetTop !== top) break; n++; }
  return Math.max(1, n);
}
function caption() {
  const it = ITEMS[cur];
  document.getElementById("bigcap").textContent = (cur + 1) + "/" + ITEMS.length + " · " + it.name + " · " + it.o +
    " · now: " + choice(cur) + (choice(cur) === it.l ? " (keep)" : "") + " · s v g n r k, arrows, Esc";
}
function showBig() { document.getElementById("bigimg").src = ITEMS[cur].src; caption(); }
function openBig(i) { cur = i; bigOpen = true; document.getElementById("big").classList.add("open"); showBig(); }
function closeBig() { bigOpen = false; document.getElementById("big").classList.remove("open"); tiles[cur].focus(); }
document.getElementById("big").addEventListener("click", closeBig);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (HOT[k] || k === "k") { setChoice(cur, k === "k" ? ITEMS[cur].l : HOT[k]); move(1); e.preventDefault(); }
  else if (k === "arrowright") { move(1); e.preventDefault(); }
  else if (k === "arrowleft") { move(-1); e.preventDefault(); }
  else if (k === "arrowdown" && !bigOpen) { move(columns()); e.preventDefault(); }
  else if (k === "arrowup" && !bigOpen) { move(-columns()); e.preventDefault(); }
  else if (k === "enter" && !bigOpen) { openBig(cur); e.preventDefault(); }
  else if (k === "escape" && bigOpen) { closeBig(); e.preventDefault(); }
});
document.getElementById("filter").addEventListener("change", () => ITEMS.forEach((_, i) => applyFilter(i)));
document.getElementById("export").addEventListener("click", () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ["path,old_label,new_label"].concat(ITEMS.map((it, i) => [it.p, it.l, choice(i)].map(q).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "review_" + NAME + ".csv"; document.body.appendChild(a); a.click(); a.remove();
});
document.getElementById("clear").addEventListener("click", () => {
  if (!confirm("Forget all choices on this page?")) return;
  dec = {}; save(); ITEMS.forEach((_, i) => paint(i)); counts();
});
counts();
if (tiles.length) tiles[0].focus({preventScroll: true});
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="HTML review page for one class (never nudity).")
    ap.add_argument("--label", required=True, choices=[c for c in CLASSES if c != "nudity"],
                    help="class to review (nudity is refused, see CLAUDE.md)")
    ap.add_argument("--source", help="only this source")
    ap.add_argument("--orig-label", help="only this original label")
    ap.add_argument("--subcat", help="only this subcat")
    ap.add_argument("--split", help="only this split")
    ap.add_argument("--limit", type=int, default=0, help="at most this many images (0 = all)")
    ap.add_argument("--name", help="page name (default: from the filters)")
    ap.add_argument("--out-root", type=Path, default=Path("data/interim/review"))
    ap.add_argument("--dry-run", action="store_true", help="count only, write no page")
    args = ap.parse_args()

    rows = [r for r in read_metadata() if r["label"] == args.label]
    for col, val in (("source", args.source), ("orig_label", args.orig_label),
                     ("subcat", args.subcat), ("split", args.split)):
        if val:
            rows = [r for r in rows if r[col] == val]
    rows.sort(key=lambda r: r["path"])
    missing = [r for r in rows if not Path(r["path"]).is_file()]
    rows = [r for r in rows if Path(r["path"]).is_file()]
    if args.limit:
        rows = rows[: args.limit]
    name = args.name or "_".join(x for x in (args.label, args.source, args.orig_label, args.subcat, args.split) if x)
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    out_dir = args.out_root / name
    by = Counter((r["source"], r["orig_label"]) for r in rows)
    for (src, orig), v in by.most_common():
        print(f"  {v:6d}  {src}:{orig}")
    if len(rows) > 3000:
        print(f"  ! {len(rows)} images on one page is slow; consider --limit or a filter")
    if not rows:
        print("Summary: no images match; nothing written")
        return 1

    items = [{"p": r["path"], "l": r["label"], "o": r["orig_label"] or r["source"], "s": r["split"],
              "name": Path(r["path"]).name,
              "src": quote(Path(os.path.relpath(r["path"], out_dir)).as_posix())} for r in rows]
    page = (PAGE.replace("__TITLE__", html.escape(name))
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__NAME__", json.dumps(name))
            .replace("__OPTS__", json.dumps(OPTIONS)))
    out = out_dir / "index.html"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
    print(f"Summary: {len(rows)} images of class {args.label} ({len(missing)} missing files skipped)"
          + (" (dry run, nothing written)" if args.dry_run else f"; open {out.resolve()}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
