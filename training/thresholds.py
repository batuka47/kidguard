"""Phase 6: fit risk thresholds on VAL, apply them ONCE to TEST.

Per image, for each unsafe class c (nudity, violence):
  Medium if p_c >= t_medium_c, High if p_c >= t_high_c.
Risk = the highest level over the unsafe classes:
  Low = log only, Medium = blur, High = block + notify parent.

t_medium_c  the highest threshold whose val recall for class c (p_c >= t on the
            class-c images) still meets its target: highest threshold = lowest
            safe false-positive rate for that recall.
t_high_c    the lowest threshold (never below t_medium_c) with val precision
            >= --high-precision for class c (positives: p_c >= t over all val
            images). If that precision is never reached: the threshold with the
            highest precision among those that keep class-c recall >= 0.50
            (the json says which rule was used).
Safe FPR    val safe images at Medium or High. If it is above --target-fpr, the
            report also gives the best recalls reachable at FPR <= target
            (grid search; informational, not used).
Window      copied from prototype/config.yaml: act at a level only if >= 3 of the
            last 5 analysed frames are at that level or higher.

Writes models/<run>/thresholds.json and reports/thresholds.md, and redraws
reports/pr_{val,test}.png with the threshold points. The test split is
evaluated once: a second run refuses (thresholds.json already holds test
results) unless --refit is given.

    python training/thresholds.py
"""

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from evaluate import fmt_rate, plot_pr, read_preds, risk_levels, split_views

LEVELS = ["Low", "Medium", "High"]


def t_for_recall(p_pos: np.ndarray, target: float) -> float:
    """Highest t with mean(p_pos >= t) >= target."""
    s = np.sort(p_pos)[::-1]
    k = math.ceil(target * len(s))
    return float(s[k - 1])


def t_high_for(p: np.ndarray, pos: np.ndarray, t_min: float, precision: float) -> tuple[float, str]:
    order = np.argsort(-p, kind="stable")
    ps, tp = p[order], np.cumsum(pos[order])
    n_sel = np.arange(1, len(p) + 1)
    # candidate cut after each distinct value: threshold = that value
    last = np.r_[ps[1:] != ps[:-1], True]
    ts, prec, rec = ps[last], (tp / n_sel)[last], (tp / pos.sum())[last]
    ok = ts >= t_min
    hit = ok & (prec >= precision)
    if hit.any():
        return float(ts[hit].min()), f"lowest threshold with val precision >= {precision}"
    keep = ok & (rec >= 0.5)
    if not keep.any():
        return t_min, "fallback: no threshold keeps recall >= 0.50; t_high = t_medium"
    best = prec[keep].max()
    t = float(ts[keep & (prec == best)].min())
    return t, (f"fallback: precision {precision} unreachable; highest precision ({best:.3f}) among thresholds "
               f"that keep recall >= 0.50")


def metrics(rows, y, probs, classes, th) -> dict:
    """Counts (k, n) for everything the report needs."""
    lv = risk_levels(probs, classes, th)
    safe = classes.index("safe")
    s = y == safe
    m = {"safe_fpr_medium_plus": (int((lv[s] >= 1).sum()), int(s.sum())),
         "safe_at_high": (int((lv[s] == 2).sum()), int(s.sum()))}
    own = np.array([r["source"] == "own" for r in rows])
    if (s & own).any():
        m["own_safe_fpr_medium_plus"] = (int((lv[s & own] >= 1).sum()), int((s & own).sum()))
    for c, t in th.items():
        ci = classes.index(c)
        pos, pc = y == ci, probs[:, ci]
        m[f"recall_{c}"] = (int((pc[pos] >= t["t_medium"]).sum()), int(pos.sum()))
        m[f"caught_any_{c}"] = (int((lv[pos] >= 1).sum()), int(pos.sum()))
        m[f"high_recall_{c}"] = (int((pc[pos] >= t["t_high"]).sum()), int(pos.sum()))
        for lvl in ("t_medium", "t_high"):
            sel = pc >= t[lvl]
            m[f"precision_{c}_{lvl}"] = (int((sel & pos).sum()), int(sel.sum()))
    for name, key in (("gore", lambda r: r["subtype"] == "gore"),
                      ("clip_unverified", lambda r: r["review_status"] == "clip_unverified")):
        msk = np.array([key(r) for r in rows]) & (y == classes.index("violence"))
        if msk.any():
            pv = probs[msk, classes.index("violence")]
            m[f"recall_violence_{name}"] = (int((pv >= th["violence"]["t_medium"]).sum()), int(msk.sum()))
    m["levels"] = {classes[i]: {LEVELS[l]: int(((y == i) & (lv == l)).sum()) for l in range(3)}
                   for i in range(len(classes))}
    return m


def rate(kn) -> float:
    return kn[0] / kn[1] if kn[1] else float("nan")


def frontier(y, probs, classes, targets, fpr_max) -> dict | None:
    """Best recalls at safe FPR <= fpr_max (maximise the worse of recall / target)."""
    safe = classes.index("safe")
    s = y == safe
    unsafe = list(targets)
    a, b = (classes.index(c) for c in unsafe)
    grid = {c: np.unique(np.quantile(probs[y == classes.index(c), classes.index(c)], np.linspace(0, 0.995, 400)))
            for c in unsafe}
    pa_pos, pb_pos = probs[y == a, a], probs[y == b, b]
    ra = np.array([(pa_pos >= t).mean() for t in grid[unsafe[0]]])
    rb = np.array([(pb_pos >= t).mean() for t in grid[unsafe[1]]])
    sa, sb = probs[s, a], probs[s, b]
    best = None
    flag_b = sb[:, None] >= grid[unsafe[1]][None, :]
    for i, ta in enumerate(grid[unsafe[0]]):
        fpr = ((sa >= ta)[:, None] | flag_b).mean(0)
        okj = np.flatnonzero(fpr <= fpr_max)
        if not len(okj):
            continue
        score = np.minimum(ra[i] / targets[unsafe[0]], rb[okj] / targets[unsafe[1]])
        j = okj[int(score.argmax())]
        cand = (float(score.max()), float(ta), float(grid[unsafe[1]][j]), float(ra[i]), float(rb[j]), float(fpr[j]))
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return None
    return {f"t_{unsafe[0]}": best[1], f"t_{unsafe[1]}": best[2], f"recall_{unsafe[0]}": best[3],
            f"recall_{unsafe[1]}": best[4], "safe_fpr": best[5]}


def table(title, views_metrics: dict, classes, th) -> list[str]:
    names = list(views_metrics)
    lines = [f"### {title}", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    keys = [("safe FPR (Medium+ = blurred or blocked)", "safe_fpr_medium_plus"),
            ("safe blocked (High)", "safe_at_high"), ("own screenshots FPR (Medium+)", "own_safe_fpr_medium_plus")]
    for c in th:
        keys += [(f"{c} recall (p_{c} >= t_medium)", f"recall_{c}"),
                 (f"{c} caught as any unsafe (Medium+)", f"caught_any_{c}"),
                 (f"{c} at High (blocked)", f"high_recall_{c}"),
                 (f"{c} precision at t_medium", f"precision_{c}_t_medium"),
                 (f"{c} precision at t_high", f"precision_{c}_t_high")]
    keys += [("violence gore recall (Medium+)", "recall_violence_gore"),
             ("violence clip_unverified recall (Medium+)", "recall_violence_clip_unverified")]
    for label, k in keys:
        if any(k in vm for vm in views_metrics.values()):
            lines.append(f"| {label} | " + " | ".join(fmt_rate(*vm[k]) if k in vm else "-" for vm in views_metrics.values())
                         + " |")
    lines += ["", "Risk level per true class (count):", "",
              "| view | true | Low | Medium | High |", "|---|---|---|---|---|"]
    for name, vm in views_metrics.items():
        for c in classes:
            lv = vm["levels"][c]
            if sum(lv.values()):
                lines.append(f"| {name} | {c} | {lv['Low']} | {lv['Medium']} | {lv['High']} |")
    return lines + [""]


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit risk thresholds on val, apply once to test.")
    ap.add_argument("--run", type=Path, default=Path("models/mnv3_v1"))
    ap.add_argument("--val", type=Path, default=Path("reports/preds_val.csv"))
    ap.add_argument("--test", type=Path, default=Path("reports/preds_test.csv"))
    ap.add_argument("--target-nudity", type=float, default=0.95)
    ap.add_argument("--target-violence", type=float, default=0.90)
    ap.add_argument("--target-fpr", type=float, default=0.03)
    ap.add_argument("--high-precision", type=float, default=0.98)
    ap.add_argument("--prototype-config", type=Path, default=Path("prototype/config.yaml"))
    ap.add_argument("--report", type=Path, default=Path("reports/thresholds.md"))
    ap.add_argument("--refit", action="store_true", help="overwrite thresholds that were already applied to test")
    args = ap.parse_args()

    out = args.run / "thresholds.json"
    if out.is_file() and "test" in json.loads(out.read_text(encoding="utf-8")) and not args.refit:
        raise SystemExit(f"{out} was already applied to test; use --refit only for a new model or new targets")
    targets = {"nudity": args.target_nudity, "violence": args.target_violence}
    classes = ["safe", "nudity", "violence"]
    vrows, vy, vp = read_preds(args.val, classes)

    th = {}
    for c, tgt in targets.items():
        ci = classes.index(c)
        pos = vy == ci
        t_med = math.floor(t_for_recall(vp[pos, ci], tgt) * 1e5) / 1e5
        t_high, rule = t_high_for(vp[:, ci], pos, t_med, args.high_precision)
        th[c] = {"t_medium": t_med, "t_high": t_high, "t_high_rule": rule, "recall_target": tgt}
    vm = metrics(vrows, vy, vp, classes, th)
    fpr = rate(vm["safe_fpr_medium_plus"])
    alt = frontier(vy, vp, classes, targets, args.target_fpr) if fpr > args.target_fpr else None

    trows, ty, tp = read_preds(args.test, classes)
    tviews = split_views("test", trows, ty, tp)
    tmasks = tviews.pop("_masks")
    tm = {name: metrics([r for r, k in zip(trows, msk) if k], ty[msk], tp[msk], classes, th)
          for name, msk in tmasks.items()}

    dec = (yaml.safe_load(args.prototype_config.read_text(encoding="utf-8")) or {}).get("decision", {})
    window = {"size": int(dec.get("window", 5)), "trigger_count": int(dec.get("trigger_count", 3)),
              "clear_count": int(dec.get("clear_count", 3)),
              "rule": "act at a level (Medium = blur, High = block + notify) only if >= trigger_count of the last "
                      "`size` analysed frames are at that level or higher; while active it may escalate Medium -> "
                      "High, never step down; clear after clear_count Low frames in a row"}
    import torch  # only for the checkpoint metadata

    ck = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    result = {
        "model": {"checkpoint": (args.run / "best.pt").as_posix(), "name": ck["model_name"], "epoch": ck["epoch"],
                  "classes": list(ck["classes"])},
        "input": {"preprocess": "resize_shorter_then_center_crop", "resize": cfg["eval"]["resize"],
                  "crop": ck["img_size"], "mean": list(ck["mean"]), "std": list(ck["std"]), "output": "softmax"},
        "levels": {"Low": "log only", "Medium": "blur", "High": "block + notify parent"},
        "decision": "per unsafe class c: Medium if p_c >= t_medium, High if p_c >= t_high; risk = max over classes",
        "classes": th,
        "targets": {**{f"recall_{c}": v for c, v in targets.items()}, "safe_fpr": args.target_fpr},
        "window": window,
        "fitted_on": {"split": "val", "file": args.val.as_posix(), "n": len(vrows),
                      "at": datetime.now().isoformat(timespec="seconds")},
        "val": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vm.items()},
        "alternative_at_fpr_target": alt,
        "test": {name: {k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()} for name, m in tm.items()},
        "test_applied_at": datetime.now().isoformat(timespec="seconds"),
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    met = {"nudity recall >= %.2f" % targets["nudity"]: rate(vm["recall_nudity"]) >= targets["nudity"],
           "violence recall >= %.2f" % targets["violence"]: rate(vm["recall_violence"]) >= targets["violence"],
           "safe FPR <= %.2f" % args.target_fpr: fpr <= args.target_fpr}
    lines = ["# Risk thresholds", "",
             f"Fitted on **val only** (`{args.val.as_posix()}`, {len(vrows)} images), then applied **once** to test. "
             f"Saved to `{out.as_posix()}`. Model `{ck['model_name']}` epoch {ck['epoch']}, center crop.", "",
             "| class | t_medium (blur) | t_high (block + notify) | t_high rule |", "|---|---|---|---|"]
    lines += [f"| {c} | {t['t_medium']:.5f} | {t['t_high']:.5f} | {t['t_high_rule']} |" for c, t in th.items()]
    lines += ["", f"Window (from the prototype): {window['trigger_count']} of the last {window['size']} frames, "
                  f"clear after {window['clear_count']} Low frames.", "",
              "Val targets: " + ", ".join(f"{k}: {'met' if v else '**not met**'}" for k, v in met.items()) + ".", ""]
    if alt:
        lines += [f"Safe FPR {fpr:.3f} > {args.target_fpr} at the recall targets. Best reachable on val at FPR <= "
                  f"{args.target_fpr}: nudity recall {alt['recall_nudity']:.3f} (t {alt['t_nudity']:.4f}), violence "
                  f"recall {alt['recall_violence']:.3f} (t {alt['t_violence']:.4f}), FPR {alt['safe_fpr']:.3f}. "
                  "Not used (recall targets come first).", ""]
    lines += table("Val (fit)", {"val": vm}, classes, th)
    lines += table("Test (applied once)", tm, classes, th)
    args.report.write_text("\n".join(lines), encoding="utf-8")

    vv = split_views("val", vrows, vy, vp)
    vv.pop("_masks")
    pr_val, pr_test = args.val.parent / "pr_val.png", args.test.parent / "pr_test.png"
    plot_pr(vv, classes, pr_val, "Precision-recall, val (center crop)", targets, th)
    plot_pr(tviews, classes, pr_test, "Precision-recall, test (center crop)", targets, th)
    print("\n".join(lines))
    print(f"Summary: thresholds {', '.join(f'{c} {t['t_medium']:.4f}/{t['t_high']:.4f}' for c, t in th.items())}; "
          f"val safe FPR {fpr:.3f}; wrote {out}, {args.report}, {pr_val}, {pr_test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
