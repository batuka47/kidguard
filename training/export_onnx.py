"""Export a trained run to ONNX (fp32 + int8) and verify it with onnxruntime.

    python training/export_onnx.py --run mnv3_v1
    python training/export_onnx.py --run mnv3_v1 --limit 500      # quick check (random sample)

Writes models/<run>/export/ (gitignored):
  model_fp32.onnx         opset 17; input "input" float32 [N, 3, 224, 224] (NCHW, RGB,
                          normalised); output "probs" = softmax probabilities in class order
  model_int8_dynamic.onnx onnxruntime dynamic quantization (as asked; on MobileNetV3 it
                          breaks accuracy and is slower than fp32 on CPU - see the report)
  model_int8_static.onnx  static QDQ quantization, per-channel int8 weights, activations
                          calibrated on --calib random TRAIN images (percentile ranges; the
                          usual way for CNNs). MobileNetV3 still loses accuracy (hard-swish /
                          squeeze-excite outliers): int8 is only recommended in labels.json
                          if it matches PyTorch's risk level on >= 99% of images
  labels.json             classes, preprocessing, thresholds (t_medium = blur, t_high =
                          block), the 3-of-5 window, and which file is recommended
and reports/<run>_export.md:
  - PyTorch vs ONNX fp32 vs ONNX int8 on the test rows this run never trained or
    tuned on: argmax / risk-level agreement, probability differences, metrics
  - plain PIL + numpy preprocessing (what an app writes) vs the torchvision
    pipeline used in training: same predictions?
  - file sizes and CPU latency (batch 1)
Images are only decoded into tensors.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn

from compare_runs import seen_paths
from dataset import MetadataDataset, crop_transform, make_loader, read_rows
from evaluate import risk_levels

CLASSES = ["safe", "nudity", "violence"]


class WithSoftmax(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


def pil_preprocess(path: str, resize: int, crop: int, mean, std) -> np.ndarray:
    """Reference preprocessing without torch (as an app would write it)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    w, h = im.size
    if w <= h:
        nw, nh = resize, int(resize * h / w)
    else:
        nw, nh = int(resize * w / h), resize
    im = im.resize((nw, nh), Image.BILINEAR)
    top, left = int(round((nh - crop) / 2.0)), int(round((nw - crop) / 2.0))
    im = im.crop((left, top, left + crop, top + crop))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1)


class Calib(CalibrationDataReader):
    """Feeds preprocessed TRAIN images (center crop, as at inference) to the static quantizer."""

    def __init__(self, loader):
        self.it = iter(loader)

    def get_next(self):
        try:
            x, _ = next(self.it)
        except StopIteration:
            return None
        return {"input": x.numpy()}


def mean_or_nan(a) -> float:
    return float(a.mean()) if a.size else float("nan")


def metrics(y, probs, th) -> dict:
    pred = probs.argmax(1)
    lv = risk_levels(probs, CLASSES, th)
    s = y == 0
    out = {"accuracy": mean_or_nan(pred == y),
           "macro-F1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))}
    for i, c in enumerate(CLASSES):
        out[f"recall {c}"] = mean_or_nan(pred[y == i] == i)
    for c in ("nudity", "violence"):
        i = CLASSES.index(c)
        out[f"thr recall {c}"] = mean_or_nan(probs[y == i, i] >= th[c]["t_medium"])
    out["thr safe FPR"] = mean_or_nan(lv[s] >= 1)
    return out


def latency_ms(sess: ort.InferenceSession, x: np.ndarray, runs: int = 100) -> float:
    for _ in range(10):
        sess.run(None, {"input": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t0) * 1000 / runs


def main() -> int:
    ap = argparse.ArgumentParser(description="Export a run to ONNX (fp32 + int8) and verify with onnxruntime.")
    ap.add_argument("--run", default="mnv3_v1")
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="verify on a random sample of this many images (0 = all)")
    ap.add_argument("--calib", type=int, default=512, help="random TRAIN images to calibrate static int8")
    ap.add_argument("--pil-check", type=int, default=300, help="images for the PIL+numpy preprocessing check")
    ap.add_argument("--calib-method", choices=["minmax", "percentile", "entropy"], default="percentile",
                    help="static int8 activation ranges (mnv3_v1, 1000 test images: minmax 0.78, percentile 0.88 "
                         "risk-level agreement with PyTorch)")
    ap.add_argument("--out-dir", type=Path, help="default: models/<run>/export")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    run_dir = args.models / args.run
    out_dir = args.out_dir or run_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = args.report or Path("reports") / f"{args.run}_export.md"
    t0 = time.perf_counter()

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    th_all = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
    th = th_all["classes"]
    size, resize = int(ck["img_size"]), int(cfg["eval"]["resize"])
    mean, std = list(ck["mean"]), list(ck["std"])
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(CLASSES),
                              drop_rate=float(cfg["model"]["drop_rate"]))
    model.load_state_dict(ck["model"])
    wrapped = WithSoftmax(model).eval()
    tf = crop_transform(cfg, mean, std)
    rng = random.Random(0)

    # --- export: fp32, dynamic int8, static int8 ------------------------------------------------
    fp32 = out_dir / "model_fp32.onnx"
    dyn, sta = out_dir / "model_int8_dynamic.onnx", out_dir / "model_int8_static.onnx"
    torch.onnx.export(wrapped, torch.zeros(1, 3, size, size), str(fp32), opset_version=args.opset,
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(onnx.load(str(fp32)))
    # dynamic: uint8 weights (onnxruntime's CPU ConvInteger kernel has no int8-weight version)
    quantize_dynamic(str(fp32), str(dyn), weight_type=QuantType.QUInt8)
    # static QDQ: per-channel int8 weights, uint8 activations calibrated on train images; softmax kept in float
    prep = out_dir / "_prep.onnx"
    quant_pre_process(str(fp32), str(prep))
    train_rows = read_rows(args.metadata, "train", CLASSES)
    calib_rows = rng.sample(train_rows, min(args.calib, len(train_rows)))
    calib_cfg = {**cfg, "loader": {**cfg["loader"], "num_workers": 4, "persistent_workers": False},
                 "train": {**cfg["train"], "batch_size": 32}}
    softmax = [n.name for n in onnx.load(str(prep)).graph.node if n.op_type == "Softmax"]
    quantize_static(str(prep), str(sta),
                    Calib(make_loader(MetadataDataset(calib_rows, CLASSES, tf), calib_cfg, train=False, seed=0)),
                    quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8,
                    calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                                      "entropy": CalibrationMethod.Entropy}[args.calib_method],
                    nodes_to_exclude=softmax)
    prep.unlink(missing_ok=True)
    for f in (dyn, sta):
        onnx.checker.check_model(onnx.load(str(f)))
    files = {"fp32": fp32, "int8_dynamic": dyn, "int8_static": sta}
    print("exported " + ", ".join(f"{f.name} ({f.stat().st_size / 1e6:.1f} MB)" for f in files.values()))

    # --- verify on unseen test rows (random sample with --limit) --------------------------------
    seen = seen_paths(run_dir)
    rows = [r for r in read_rows(args.metadata, args.split, CLASSES) if r["path"] not in seen]
    if args.limit and args.limit < len(rows):
        rows = rng.sample(rows, args.limit)
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    loader = make_loader(MetadataDataset(rows, CLASSES, tf), cfg, train=False, seed=0)
    sess = {k: ort.InferenceSession(str(f), ort.SessionOptions(), providers=["CPUExecutionProvider"])
            for k, f in files.items()}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = WithSoftmax(timm.create_model(ck["model_name"], pretrained=False, num_classes=len(CLASSES))).eval()
    ref.model.load_state_dict(ck["model"])
    ref.to(dev)
    p_pt, out, secs = [], {k: [] for k in files}, {k: 0.0 for k in files}
    with torch.no_grad():
        for x, _ in loader:
            p_pt.append(ref(x.to(dev)).float().cpu().numpy())  # fp32, no autocast: the reference
            xn = x.numpy()
            for k, s in sess.items():
                t = time.perf_counter()
                out[k].append(s.run(None, {"input": xn})[0])
                secs[k] += time.perf_counter() - t
    p_pt = np.concatenate(p_pt)
    probs = {k: np.concatenate(v) for k, v in out.items()}
    lv_pt = risk_levels(p_pt, CLASSES, th)

    def agree(p):
        d = np.abs(p - p_pt)
        return {"argmax agreement": float((p.argmax(1) == p_pt.argmax(1)).mean()),
                "risk-level agreement": float((risk_levels(p, CLASSES, th) == lv_pt).mean()),
                "max |prob diff|": float(d.max()), "mean |prob diff|": float(d.mean())}

    ag = {k: agree(p) for k, p in probs.items()}
    met = {"PyTorch": metrics(y, p_pt, th)} | {k: metrics(y, p, th) for k, p in probs.items()}
    usable = [k for k in ("int8_static", "int8_dynamic") if ag[k]["risk-level agreement"] >= 0.99]
    recommended = usable[0] if usable else "fp32"

    # --- PIL + numpy preprocessing vs torchvision ------------------------------------------------
    n_pil = min(args.pil_check, len(rows))
    xp = np.stack([pil_preprocess(r["path"], resize, size, mean, std) for r in rows[:n_pil]])
    pp = np.concatenate([sess["fp32"].run(None, {"input": xp[i:i + 64]})[0] for i in range(0, n_pil, 64)])
    ref32 = probs["fp32"][:n_pil]
    pil = {"argmax agreement": float((pp.argmax(1) == ref32.argmax(1)).mean()),
           "risk-level agreement": float((risk_levels(pp, CLASSES, th) == risk_levels(ref32, CLASSES, th)).mean()),
           "max |prob diff|": float(np.abs(pp - ref32).max()), "mean |prob diff|": float(np.abs(pp - ref32).mean())}

    # --- latency (CPU, batch 1) ----------------------------------------------------------------------
    lat = {}
    for threads in (1, 4):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        for k, f in files.items():
            lat[(k, threads)] = latency_ms(ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"]), xp[:1])

    # --- labels.json ---------------------------------------------------------------------------------
    labels = {
        "model": {"run": args.run, "architecture": ck["model_name"], "epoch": ck["epoch"],
                  "checkpoint": (run_dir / "best.pt").as_posix(), "exported": datetime.now().isoformat(timespec="seconds"),
                  "opset": args.opset},
        "files": {k: f.name for k, f in files.items()},
        "recommended": files[recommended].name,
        "verification": {k: {"risk_level_agreement_vs_pytorch": round(v["risk-level agreement"], 4),
                             "argmax_agreement_vs_pytorch": round(v["argmax agreement"], 4)} for k, v in ag.items()}
                        | {"images": len(rows), "split": args.split},
        "classes": CLASSES,
        "input": {"name": "input", "shape": ["batch", 3, size, size], "dtype": "float32", "layout": "NCHW",
                  "color": "RGB"},
        "output": {"name": "probs", "meaning": "softmax probabilities, one per class in `classes` order"},
        "preprocessing": {
            "steps": ["decode the screenshot as RGB (drop alpha)",
                      f"resize so the SHORTER side is {resize} px, keep the aspect ratio (bilinear, antialiased); "
                      f"longer side = floor({resize} * long / short)",
                      f"center crop {size} x {size} (offsets round((side - {size}) / 2))",
                      "scale pixel values to [0, 1]",
                      "normalize per channel: (x - mean) / std",
                      "HWC -> CHW, add the batch dimension"],
            "resize_shorter_side": resize, "center_crop": size, "mean": mean, "std": std},
        "levels": th_all.get("levels", {"Low": "log only", "Medium": "blur", "High": "block + notify parent"}),
        "decision": "per unsafe class c: Medium if probs[c] >= t_medium, High if probs[c] >= t_high; "
                    "frame level = max over the unsafe classes",
        "thresholds": {c: {"t_medium": t["t_medium"], "t_high": t["t_high"]} for c, t in th.items()},
        "window": th_all["window"],
        "fitted_on": th_all.get("fitted_on"),
    }
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    # --- report ----------------------------------------------------------------------------------------
    names = list(files)
    lines = [f"# ONNX export: {args.run}", "",
             "Files in `" + out_dir.as_posix() + "`: " + ", ".join(f"`{f.name}` ({f.stat().st_size / 1e6:.1f} MB)"
                                                                 for f in files.values())
             + f", `labels.json`. Opset {args.opset}; input `input` float32 [N, 3, {size}, {size}] NCHW RGB "
             f"normalised; output `probs` (softmax: {', '.join(CLASSES)}). int8_static = QDQ, per-channel int8 "
             f"weights, uint8 activations calibrated on {len(calib_rows)} random train images ({args.calib_method}; softmax kept float). "
             f"onnxruntime {ort.__version__}, CPU. **Recommended: `{files[recommended].name}`** (int8 is only "
             "recommended if its risk level agrees with PyTorch on >= 99% of images).", "",
             f"Verified on {len(rows)} {args.split} images this run never trained or tuned on"
             + (" (random sample)" if args.limit else "") + f"; PyTorch fp32 on {dev.type} is the reference. "
             "Metrics are only to compare the formats; model quality is in the evaluation / compare reports.", "",
             "## Agreement with PyTorch", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k in ag["fp32"]:
        fmt = "{:.4f}" if "agreement" in k else "{:.5f}"
        lines.append(f"| {k} | " + " | ".join(fmt.format(ag[n][k]) for n in names) + " |")
    lines += ["", "## Metrics (same images)", "", "| metric | " + " | ".join(met) + " |", "|---" * (len(met) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(f"{met[m][k]:.4f}" for m in met) + " |" for k in met["PyTorch"]]
    lines += ["", f"## Plain PIL + numpy preprocessing vs torchvision ({n_pil} images, fp32)", "",
              "| | value |", "|---|---|"]
    lines += [f"| {k} | {v:.4f} |" if "agreement" in k else f"| {k} | {v:.5f} |" for k, v in pil.items()]
    lines += ["", "## CPU latency, batch 1 (this laptop; a phone is slower)", "",
              "| threads | " + " | ".join(f"{n} ms" for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {t} | " + " | ".join(f"{lat[(n, t)]:.2f}" for n in names) + " |" for t in (1, 4)]
    lines += ["", "Batched throughput over the check (default threads): "
              + ", ".join(f"{n} {len(rows) / secs[n]:.0f} img/s" for n in names) + ".", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Summary: exported {args.run} to {out_dir} (fp32, int8 dynamic, int8 static, labels.json); verified on "
          f"{len(rows)} images; risk-level agreement fp32 {ag['fp32']['risk-level agreement']:.4f}, int8 static "
          f"{ag['int8_static']['risk-level agreement']:.4f}, int8 dynamic {ag['int8_dynamic']['risk-level agreement']:.4f}; "
          f"recommended {files[recommended].name}; report {report} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
