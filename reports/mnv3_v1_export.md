# ONNX export: mnv3_v1

Files in `models/mnv3_v1/export`: `model_fp32.onnx` (16.8 MB), `model_int8_dynamic.onnx` (4.4 MB), `model_int8_static.onnx` (4.7 MB), `labels.json`. Opset 17; input `input` float32 [N, 3, 224, 224] NCHW RGB normalised; output `probs` (softmax: safe, nudity, violence). int8_static = QDQ, per-channel int8 weights, uint8 activations calibrated on 512 random train images (percentile; softmax kept float). onnxruntime 1.32.0, CPU. **Recommended: `model_fp32.onnx`** (int8 is only recommended if its risk level agrees with PyTorch on >= 99% of images).

Verified on 9647 test images this run never trained or tuned on; PyTorch fp32 on cuda is the reference. Metrics are only to compare the formats; model quality is in the evaluation / compare reports.

## Agreement with PyTorch

| | fp32 | int8_dynamic | int8_static |
|---|---|---|---|
| argmax agreement | 0.9995 | 0.7190 | 0.9364 |
| risk-level agreement | 0.9996 | 0.6214 | 0.8790 |
| max |prob diff| | 0.00520 | 0.97069 | 0.86730 |
| mean |prob diff| | 0.00021 | 0.18237 | 0.05134 |

## Metrics (same images)

| metric | PyTorch | fp32 | int8_dynamic | int8_static |
|---|---|---|---|---|
| accuracy | 0.8747 | 0.8749 | 0.7426 | 0.8758 |
| macro-F1 | 0.7936 | 0.7941 | 0.5013 | 0.7963 |
| recall safe | 0.8563 | 0.8562 | 0.9117 | 0.8816 |
| recall nudity | 0.9116 | 0.9127 | 0.4656 | 0.8667 |
| recall violence | 0.8998 | 0.8998 | 0.0788 | 0.8496 |
| thr recall nudity | 0.8956 | 0.8960 | 0.2829 | 0.8438 |
| thr recall violence | 0.8807 | 0.8807 | 0.0430 | 0.8138 |
| thr safe FPR | 0.1086 | 0.1086 | 0.0439 | 0.0908 |

## Plain PIL + numpy preprocessing vs torchvision (300 images, fp32)

| | value |
|---|---|
| argmax agreement | 1.0000 |
| risk-level agreement | 1.0000 |
| max |prob diff| | 0.00133 |
| mean |prob diff| | 0.00004 |

## CPU latency, batch 1 (this laptop; a phone is slower)

| threads | fp32 ms | int8_dynamic ms | int8_static ms |
|---|---|---|---|
| 1 | 4.75 | 16.83 | 4.58 |
| 4 | 2.26 | 15.59 | 2.79 |

Batched throughput over the check (default threads): fp32 625 img/s, int8_dynamic 66 img/s, int8_static 697 img/s.
