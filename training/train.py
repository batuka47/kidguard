"""KidGuard Phase 5: train MobileNetV3-Large on data/metadata.csv (safe / nudity / violence).

Stage 1: backbone frozen, head only (conv_head + classifier), lr stage1_lr.
Stage 2: last `unfreeze_blocks` of model.blocks + head; lr stage2_lr with a
         per-step cosine decay to min_lr.
AdamW (no weight decay on norm/bias), class-weighted cross-entropy with label
smoothing (weights from the train counts, sqrt inverse frequency by default),
bf16 autocast. Frozen BatchNorm layers stay in eval mode. Early stopping on
val macro-F1 (patience counted in stage 2 only).

Outputs in models/<run_name>/ (gitignored):
  config.yaml                 config used (+ run info)
  log.csv                     one row per epoch: losses, acc, macro-F1, per-class
                              recall, slice recalls, safe FPR, throughput
  best.pt / last.pt           best weights / full state for --resume
  val_confusion.csv           best epoch, rows = true, cols = predicted
  slices.json                 slice sizes in train / val
  eval_crop_vs_letterbox.csv  best checkpoint on val with both preprocessings,
                              per group (all / own / others)

Never shows an image; slices come from metadata columns only.

    python training/train.py --smoke --run-name smoke
    python training/train.py --run-name smoke --resume --stage2-epochs 2
    python training/train.py --run-name mnv3_v1
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without Developer Mode

import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from dataset import (CompositeDataset, MetadataDataset, composite_transform, crop_transform,  # noqa: E402
                     letterbox_transform, make_loader, read_rows,
                     sample_per_class, train_transform)

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


# --- setup helpers -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(targets: list[int], k: int, mode: str) -> tuple[torch.Tensor, np.ndarray]:
    n = np.bincount(targets, minlength=k).astype(float)
    if mode == "none":
        w = np.ones(k)
    elif mode in ("inverse", "sqrt_inverse"):
        w = n.sum() / (k * np.maximum(n, 1))
        if mode == "sqrt_inverse":
            w = np.sqrt(w)
    else:
        raise SystemExit(f"unknown class_weights mode '{mode}'")
    w = w / ((w * n).sum() / n.sum())  # mean weight per training image = 1
    return torch.tensor(w, dtype=torch.float32), n


def slice_masks(rows: list[dict], slices: dict) -> dict[str, np.ndarray]:
    out = {}
    for name, cond in (slices or {}).items():
        m = np.ones(len(rows), dtype=bool)
        for col, val in cond.items():
            vals = set(val) if isinstance(val, list) else {val}
            m &= np.array([r[col] in vals for r in rows], dtype=bool)
        out[name] = m
    return out


def head_modules(model: nn.Module) -> list[nn.Module]:
    return [model.conv_head, getattr(model, "norm_head", nn.Identity()), model.get_classifier()]


def setup_stage(model: nn.Module, stage: int, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    for p in model.parameters():
        p.requires_grad_(False)
    mods = head_modules(model)
    if stage == 2:
        mods += list(model.blocks[-int(t["unfreeze_blocks"]):])
    params = [p for m in mods for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": float(t["weight_decay"])},
                              {"params": no_decay, "weight_decay": 0.0}], lr=float(t[f"stage{stage}_lr"]))


def set_train_mode(model: nn.Module) -> None:
    """Train mode, except BatchNorm layers whose parameters are frozen (keep their running stats)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def lr_at(cfg: dict, stage: int, step: int, steps_per_epoch: int) -> float:
    t = cfg["train"]
    if stage == 1:
        return float(t["stage1_lr"])
    total = max(1, int(t["stage2_epochs"]) * steps_per_epoch)
    prog = min(1.0, step / total)
    lo, hi = float(t["min_lr"]), float(t["stage2_lr"])
    return lo + (hi - lo) * 0.5 * (1 + math.cos(math.pi * prog))


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --- train / eval ------------------------------------------------------------------------------
def train_one_epoch(model, loader, opt, crit, cfg, epoch, stage, device, amp_dtype, cl) -> dict:
    set_train_mode(model)
    steps = len(loader)
    s1 = int(cfg["train"]["stage1_epochs"])
    first_step = (epoch - 1 - (s1 if stage == 2 else 0)) * steps
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    n = 0
    t0 = time.perf_counter()
    lr = 0.0
    for i, (x, y) in enumerate(loader):
        lr = lr_at(cfg, stage, first_step + i, steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x = x.to(device, non_blocking=True, memory_format=cl)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            out = model(x)
        loss = crit(out.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_sum += loss.detach() * len(y)
        correct += (out.argmax(1) == y).sum()
        n += len(y)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"lr": lr, "train_loss": loss_sum.item() / max(n, 1), "train_acc": correct.item() / max(n, 1),
            "train_img_s": n / dt, "train_s": dt}


@torch.no_grad()
def predict(model, loader, crit, device, amp_dtype, cl) -> tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    logits, ys = [], []
    loss_sum, n = 0.0, 0
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=cl)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            out = model(x).float()
        loss_sum += crit(out, y).item() * len(y)
        n += len(y)
        logits.append(out.cpu())
        ys.append(y.cpu())
    dt = time.perf_counter() - t0
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), loss_sum / max(n, 1), n / dt


def metrics(logits: np.ndarray, y: np.ndarray, classes: list[str], masks: dict) -> dict:
    pred = logits.argmax(1)
    k = len(classes)
    m = {"val_acc": float((pred == y).mean()),
         "val_macro_f1": float(f1_score(y, pred, labels=list(range(k)), average="macro", zero_division=0))}
    for ci, c in enumerate(classes):
        sel = y == ci
        m[f"recall_{c}"] = float((pred[sel] == ci).mean()) if sel.any() else float("nan")
    for name, mask in masks.items():
        m[f"recall_{name}"] = float((pred[mask] == y[mask]).mean()) if mask.any() else float("nan")
    safe = classes.index("safe")
    sel = y == safe
    m["fpr_safe"] = float((pred[sel] != safe).mean()) if sel.any() else float("nan")
    return m


def group_metrics(logits, y, classes, masks, sel) -> dict[str, tuple[int, float]]:
    """metric -> (n, value) for the rows in `sel`; metrics with n = 0 are left out."""
    pred, k, safe = logits.argmax(1), len(classes), classes.index("safe")
    yy, pp = y[sel], pred[sel]
    out = {"accuracy": (len(yy), float((pp == yy).mean()) if len(yy) else float("nan"))}
    if len(set(yy.tolist())) > 1:
        out["macro_f1"] = (len(yy), float(f1_score(yy, pp, labels=list(range(k)), average="macro", zero_division=0)))
    for ci, c in enumerate(classes):
        s = yy == ci
        if s.any():
            out[f"recall_{c}"] = (int(s.sum()), float((pp[s] == ci).mean()))
    s = yy == safe
    if s.any():
        out["fpr_safe"] = (int(s.sum()), float((pp[s] != safe).mean()))
    for name, mask in masks.items():
        ms = mask[sel]
        if ms.any():
            out[f"recall_{name}"] = (int(ms.sum()), float((pp[ms] == yy[ms]).mean()))
    return out


# --- main --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the KidGuard classifier (Phase 5).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-name", help="models/<run-name>/ (default: mnv3_<date_time>[_smoke])")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--smoke", action="store_true", help="smoke test: few images per class, 1 + 1 epochs")
    ap.add_argument("--resume", action="store_true", help="continue models/<run-name>/last.pt")
    ap.add_argument("--stage1-epochs", type=int)
    ap.add_argument("--stage2-epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    args = ap.parse_args()

    # --- config + run dir --------------------------------------------------------------------
    if args.resume:
        if not args.run_name:
            raise SystemExit("--resume needs --run-name")
        run_dir = args.models_dir / args.run_name
        if not (run_dir / "last.pt").is_file():
            raise SystemExit(f"nothing to resume: {run_dir / 'last.pt'} not found")
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        smoke = bool(cfg["_run"]["smoke"])
    else:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        smoke = args.smoke
        name = args.run_name or f"mnv3_{datetime.now():%Y%m%d_%H%M}" + ("_smoke" if smoke else "")
        run_dir = args.models_dir / name
        if (run_dir / "last.pt").exists():
            raise SystemExit(f"{run_dir} already has a run; use --resume or another --run-name")
        if smoke:
            cfg["train"]["stage1_epochs"] = cfg["smoke"]["stage1_epochs"]
            cfg["train"]["stage2_epochs"] = cfg["smoke"]["stage2_epochs"]
        cfg["_run"] = {"name": name, "smoke": smoke, "started": datetime.now().isoformat(timespec="seconds"),
                       "command": " ".join(sys.argv)}
    for key, val in (("stage1_epochs", args.stage1_epochs), ("stage2_epochs", args.stage2_epochs),
                     ("batch_size", args.batch_size)):
        if val is not None:
            cfg["train"][key] = val
    if args.num_workers is not None:
        cfg["loader"]["num_workers"] = args.num_workers
    if args.resume:
        cfg["_run"].setdefault("resumed", []).append(datetime.now().isoformat(timespec="seconds"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    seed = int(cfg["seed"])
    set_seed(seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if cfg["train"]["amp"] == "bf16" and torch.cuda.is_bf16_supported() else None
    cl = torch.channels_last if cfg["train"]["channels_last"] else torch.contiguous_format

    # --- data ------------------------------------------------------------------------------------
    classes = list(cfg["data"]["classes"])
    if "safe" not in classes:
        raise SystemExit("classes must contain 'safe'")
    train_rows = read_rows(cfg["data"]["metadata"], cfg["data"]["train_split"], classes)
    if smoke:
        train_rows = sample_per_class(train_rows, classes, int(cfg["smoke"]["per_class"]), seed)
    val_rows = read_rows(cfg["data"]["metadata"], cfg["data"]["val_split"], classes)
    train_masks = slice_masks(train_rows, cfg.get("slices"))
    val_masks = slice_masks(val_rows, cfg.get("slices"))
    (run_dir / "slices.json").write_text(json.dumps(
        {name: {"train": int(train_masks[name].sum()), "val": int(val_masks[name].sum())} for name in val_masks},
        indent=2), encoding="utf-8")
    if not args.resume:  # exactly which images this run trained / validated on (for fair comparisons later)
        with (run_dir / "splits_used.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["path", "label", "split"])
            wr.writerows([r["path"], r["label"], "train"] for r in train_rows)
            wr.writerows([r["path"], r["label"], "val"] for r in val_rows)
    comp = cfg.get("composite") or {}
    frames = []
    if float(comp.get("p", 0)) > 0:
        frames = [r["path"] for r in read_rows(cfg["data"]["metadata"], cfg["data"]["train_split"], classes)
                  if r["label"] == "safe" and r["source"] in set(comp.get("frame_sources", []))]

    mc = cfg["model"]
    model = timm.create_model(mc["name"], pretrained=bool(mc["pretrained"]) and not args.resume,
                              num_classes=len(classes), drop_rate=float(mc["drop_rate"]))
    if not args.resume:
        # timm initialises MobileNet classifiers with U(+-1/sqrt(num_classes)): +-0.58 for 3 classes,
        # which starts at logits ~ +-5 and loss ~ 6. Small normal init starts at loss ~ ln(3).
        head = model.get_classifier()
        nn.init.normal_(head.weight, std=float(mc.get("head_init_std", 0.01)))
        nn.init.zeros_(head.bias)
    dc = timm.data.resolve_model_data_config(model)
    mean, std = tuple(dc["mean"]), tuple(dc["std"])
    model.to(device, memory_format=cl)

    safe_pool = []
    if frames and comp.get("safe_content_pool"):
        all_train = read_rows(cfg["data"]["metadata"], cfg["data"]["train_split"], classes)
        sel = slice_masks(all_train, {f"p{k}": {"label": "safe", **c} for k, c in enumerate(comp["safe_content_pool"])})
        safe_pool = [r["path"] for i, r in enumerate(all_train) if any(m[i] for m in sel.values())]
    if frames:
        train_ds = CompositeDataset(train_rows, classes, train_transform(cfg, mean, std),
                                    composite_transform(cfg, mean, std), frames, float(comp["p"]), comp["scale"],
                                    safe_pool, float(comp.get("safe_content_p", 0.0)))
    else:
        train_ds = MetadataDataset(train_rows, classes, train_transform(cfg, mean, std))
    val_ds = MetadataDataset(val_rows, classes, crop_transform(cfg, mean, std))
    train_loader = make_loader(train_ds, cfg, train=True, seed=seed)
    val_loader = make_loader(val_ds, cfg, train=False, seed=seed)
    w, counts = class_weights(train_ds.targets, len(classes), cfg["train"]["class_weights"])
    crit = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=float(cfg["train"]["label_smoothing"]))

    val_counts = Counter(val_ds.targets)
    print(f"run: {run_dir}  ({'SMOKE' if smoke else 'full'}{', resume' if args.resume else ''})")
    print(f"device: {torch.cuda.get_device_name(0)}, amp: {amp_dtype}, channels_last: {cl == torch.channels_last}, "
          f"workers: {cfg['loader']['num_workers']}, batch: {cfg['train']['batch_size']}")
    print("train: " + ", ".join(f"{c} {int(counts[i])}" for i, c in enumerate(classes))
          + f" | val: " + ", ".join(f"{c} {val_counts[i]}" for i, c in enumerate(classes)))
    print(f"class weights ({cfg['train']['class_weights']}): "
          + ", ".join(f"{c} {w[i]:.2f}" for i, c in enumerate(classes)))
    print("val slices: " + ", ".join(f"{k} n={int(v.sum())}" for k, v in val_masks.items()))
    print(f"model: {mc['name']} pretrained={mc['pretrained']}, mean {mean}, std {std}")
    print(f"screen composites: p={comp.get('p', 0)}, scale {comp.get('scale')}, {len(frames)} train-split frames "
          f"from {comp.get('frame_sources')}; safe composites paste a people photo with p={comp.get('safe_content_p', 0)} "
          f"(pool {len(safe_pool)})" if frames else "screen composites: off")

    # --- state / resume ---------------------------------------------------------------------------
    s1, s2 = int(cfg["train"]["stage1_epochs"]), int(cfg["train"]["stage2_epochs"])
    total_epochs = s1 + s2
    start_epoch, best_f1, best_epoch, bad, stopped = 1, -1.0, 0, 0, False
    ckpt = None
    log_path = run_dir / "log.csv"
    if args.resume:
        ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt["epoch"] + 1
        best_f1, best_epoch, bad, stopped = ckpt["best_f1"], ckpt["best_epoch"], ckpt["bad"], ckpt["stopped"]
        torch.set_rng_state(ckpt["rng"]["torch"])
        torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
        np.random.set_state(ckpt["rng"]["numpy"])
        random.setstate(ckpt["rng"]["python"])
        if log_path.is_file():  # drop rows of epochs that were logged but not checkpointed
            with log_path.open(newline="", encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if int(r["epoch"]) <= ckpt["epoch"]]
            if old:
                with log_path.open("w", newline="", encoding="utf-8") as f:
                    wr = csv.DictWriter(f, fieldnames=list(old[0].keys()))
                    wr.writeheader()
                    wr.writerows(old)
        print(f"resuming after epoch {ckpt['epoch']} (stage {ckpt['stage']}), best macro-F1 {best_f1:.4f} "
              f"at epoch {best_epoch}, {'stopped early' if stopped else f'{bad} epochs without improvement'}")

    # --- epochs ------------------------------------------------------------------------------------
    t_run = time.perf_counter()
    cur_stage, opt = None, None
    epochs_run = 0
    for epoch in range(start_epoch, total_epochs + 1):
        if stopped:
            break
        stage = 1 if epoch <= s1 else 2
        if stage != cur_stage:
            opt = setup_stage(model, stage, cfg)
            if ckpt is not None and ckpt["stage"] == stage and epoch == start_epoch:
                opt.load_state_dict(ckpt["optimizer"])
            cur_stage = stage
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"stage {stage}: {n_train:,} trainable of {sum(p.numel() for p in model.parameters()):,} parameters")
        train_loader.generator.manual_seed(seed * 1000 + epoch)  # same shuffle order after a resume
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, crit, cfg, epoch, stage, device, amp_dtype, cl)
        logits, y, val_loss, val_img_s = predict(model, val_loader, crit, device, amp_dtype, cl)
        m = metrics(logits, y, classes, val_masks)
        improved = m["val_macro_f1"] > best_f1 + 1e-6
        if improved:
            best_f1, best_epoch = m["val_macro_f1"], epoch
            atomic_save({"model": model.state_dict(), "classes": classes, "mean": mean, "std": std,
                         "img_size": int(mc["img_size"]), "model_name": mc["name"], "config": cfg,
                         "epoch": epoch, "metrics": m}, run_dir / "best.pt")
            cm = confusion_matrix(y, logits.argmax(1), labels=list(range(len(classes))))
            with (run_dir / "val_confusion.csv").open("w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["true \\ predicted"] + classes)
                wr.writerows([classes[i]] + row.tolist() for i, row in enumerate(cm))
        if stage == 2:
            bad = 0 if improved else bad + 1
            stopped = bad >= int(cfg["train"]["patience"])
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "stage": stage,
                     "best_f1": best_f1, "best_epoch": best_epoch, "bad": bad, "stopped": stopped,
                     "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                             "numpy": np.random.get_state(), "python": random.getstate()}},
                    run_dir / "last.pt")
        row = {"epoch": epoch, "stage": stage, "lr": f"{tr['lr']:.2e}",
               "train_loss": f"{tr['train_loss']:.4f}", "train_acc": f"{tr['train_acc']:.4f}",
               "val_loss": f"{val_loss:.4f}", **{k: f"{v:.4f}" for k, v in m.items()},
               "best": "*" if improved else "", "train_img_s": f"{tr['train_img_s']:.0f}",
               "val_img_s": f"{val_img_s:.0f}", "epoch_s": f"{time.perf_counter() - t0:.1f}"}
        new_file = not log_path.is_file()
        with log_path.open("a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                wr.writeheader()
            wr.writerow(row)
        epochs_run += 1
        print(f"epoch {epoch:2d}/{total_epochs} s{stage} lr {tr['lr']:.1e} | train loss {tr['train_loss']:.3f} "
              f"| val loss {val_loss:.3f} acc {m['val_acc']:.3f} F1 {m['val_macro_f1']:.3f} | recall "
              + " ".join(f"{c} {m['recall_' + c]:.3f}" for c in classes)
              + f" | fpr_safe {m['fpr_safe']:.3f} | {tr['train_img_s']:.0f} img/s train, {val_img_s:.0f} val, "
              f"{time.perf_counter() - t0:.0f}s" + (" *" if improved else "")
              + (f" | early stop (no improvement for {bad} epochs)" if stopped else ""))

    # --- final: best checkpoint, crop vs letterbox on val ------------------------------------------
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    results = {}
    for name, tf in (("crop", crop_transform(cfg, mean, std)), ("letterbox", letterbox_transform(cfg, mean, std))):
        loader = make_loader(MetadataDataset(val_rows, classes, tf), cfg, train=False, seed=seed)
        logits, y, _, _ = predict(model, loader, crit, device, amp_dtype, cl)
        results[name] = (logits, y)
    own = np.array([r["source"] == "own" for r in val_rows], dtype=bool)
    groups = {"all": np.ones(len(val_rows), dtype=bool), "own": own, "others": ~own}
    out_rows = []
    for g, sel in groups.items():
        a = group_metrics(*results["crop"], classes, val_masks, sel)
        b = group_metrics(*results["letterbox"], classes, val_masks, sel)
        for k in a:
            out_rows.append({"group": g, "metric": k, "n": a[k][0], "crop": f"{a[k][1]:.4f}",
                             "letterbox": f"{b[k][1]:.4f}", "letterbox_minus_crop": f"{b[k][1] - a[k][1]:+.4f}"})
    with (run_dir / "eval_crop_vs_letterbox.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"\nbest checkpoint (epoch {best['epoch']}) on val, crop vs letterbox:")
    print(f"  {'group':7s} {'metric':32s} {'n':>5s} {'crop':>7s} {'letterbox':>9s} {'diff':>7s}")
    for r in out_rows:
        print(f"  {r['group']:7s} {r['metric']:32s} {r['n']:5d} {r['crop']:>7s} {r['letterbox']:>9s} "
              f"{r['letterbox_minus_crop']:>7s}")

    bm = best["metrics"]
    print(f"Summary: {run_dir.name}: {epochs_run} epochs this session (stopped early: {stopped}), best epoch "
          f"{best['epoch']} macro-F1 {bm['val_macro_f1']:.4f}, "
          + ", ".join(f"recall {c} {bm['recall_' + c]:.3f}" for c in classes)
          + f", fpr_safe {bm['fpr_safe']:.3f}; {time.perf_counter() - t_run:.0f}s; files in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
