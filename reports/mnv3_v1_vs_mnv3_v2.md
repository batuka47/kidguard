# mnv3_v1 vs mnv3_v2

All numbers on images that **no compared run trained or tuned on**: common test = test rows outside every run's train/val (9647 images; 3090 of them the test-only UnsafeBench half), plus the 251 prototype phone screenshots (center crop). Each run uses its own val-fitted thresholds (t_medium = blur, t_high = block). Rates with 95% Wilson intervals.

| run | epoch | nudity t_medium / t_high | violence t_medium / t_high |
|---|---|---|---|
| mnv3_v1 | 9 | 0.527 / 0.802 | 0.564 / 0.768 |
| mnv3_v2 | 14 | 0.466 / 0.768 | 0.443 / 0.809 |

## Prototype phone screenshots (251: safe 178, violence 73 of which gore 18)

| metric | n | mnv3_v1 | mnv3_v2 | change |
|---|---|---|---|---|
| argmax recall safe | 178 | 0.955 (0.91-0.98) | 0.882 (0.83-0.92) | -0.073 |
| argmax recall violence | 73 | 0.192 (0.12-0.30) | 0.315 (0.22-0.43) | +0.123 |
| argmax safe FPR | 178 | 0.045 (0.02-0.09) | 0.118 (0.08-0.17) | +0.073 |
| thr recall violence (p >= t_medium) | 73 | 0.137 (0.08-0.23) | 0.288 (0.20-0.40) | +0.151 |
| thr recall violence, gore | 18 | 0.056 (0.01-0.26) | 0.167 (0.06-0.39) | +0.111 |
| thr safe FPR (blurred or blocked) | 178 | 0.022 (0.01-0.06) | 0.118 (0.08-0.17) | +0.096 |
| thr safe blocked (High) | 178 | 0.000 (0.00-0.02) | 0.017 (0.01-0.05) | +0.017 |

## common test (all) - macro-F1 0.793 -> 0.873

| metric | n | mnv3_v1 | mnv3_v2 | change |
|---|---|---|---|---|
| argmax recall safe | 6354 | 0.859 (0.85-0.87) | 0.927 (0.92-0.93) | +0.069 |
| argmax recall nudity | 2874 | 0.907 (0.90-0.92) | 0.908 (0.90-0.92) | +0.001 |
| argmax recall violence | 419 | 0.895 (0.86-0.92) | 0.876 (0.84-0.90) | -0.019 |
| argmax safe FPR | 6354 | 0.141 (0.13-0.15) | 0.073 (0.07-0.08) | -0.069 |
| thr recall nudity (p >= t_medium) | 2874 | 0.896 (0.88-0.91) | 0.902 (0.89-0.91) | +0.007 |
| thr recall violence (p >= t_medium) | 419 | 0.883 (0.85-0.91) | 0.878 (0.84-0.91) | -0.005 |
| thr recall violence, gore | 35 | 0.686 (0.52-0.81) | 0.657 (0.49-0.79) | -0.029 |
| thr recall violence, clip_unverified | 47 | 0.660 (0.52-0.78) | 0.574 (0.43-0.70) | -0.085 |
| thr safe FPR (blurred or blocked) | 6354 | 0.106 (0.10-0.11) | 0.072 (0.07-0.08) | -0.034 |
| thr safe blocked (High) | 6354 | 0.042 (0.04-0.05) | 0.018 (0.01-0.02) | -0.025 |

## without test-only UnsafeBench - macro-F1 0.909 -> 0.917

| metric | n | mnv3_v1 | mnv3_v2 | change |
|---|---|---|---|---|
| argmax recall safe | 3575 | 0.926 (0.92-0.93) | 0.937 (0.93-0.94) | +0.011 |
| argmax recall nudity | 2563 | 0.947 (0.94-0.96) | 0.946 (0.94-0.95) | -0.001 |
| argmax recall violence | 419 | 0.895 (0.86-0.92) | 0.876 (0.84-0.90) | -0.019 |
| argmax safe FPR | 3575 | 0.074 (0.07-0.08) | 0.063 (0.06-0.07) | -0.011 |
| thr recall nudity (p >= t_medium) | 2563 | 0.939 (0.93-0.95) | 0.941 (0.93-0.95) | +0.003 |
| thr recall violence (p >= t_medium) | 419 | 0.883 (0.85-0.91) | 0.878 (0.84-0.91) | -0.005 |
| thr recall violence, gore | 35 | 0.686 (0.52-0.81) | 0.657 (0.49-0.79) | -0.029 |
| thr recall violence, clip_unverified | 47 | 0.660 (0.52-0.78) | 0.574 (0.43-0.70) | -0.085 |
| thr safe FPR (blurred or blocked) | 3575 | 0.054 (0.05-0.06) | 0.063 (0.06-0.07) | +0.009 |
| thr safe blocked (High) | 3575 | 0.020 (0.02-0.02) | 0.015 (0.01-0.02) | -0.005 |

## test-only UnsafeBench half - macro-F1 0.433 -> 0.502

| metric | n | mnv3_v1 | mnv3_v2 | change |
|---|---|---|---|---|
| argmax recall safe | 2779 | 0.772 (0.76-0.79) | 0.915 (0.90-0.92) | +0.143 |
| argmax recall nudity | 311 | 0.576 (0.52-0.63) | 0.598 (0.54-0.65) | +0.023 |
| argmax safe FPR | 2779 | 0.228 (0.21-0.24) | 0.085 (0.08-0.10) | -0.143 |
| thr recall nudity (p >= t_medium) | 311 | 0.540 (0.48-0.59) | 0.579 (0.52-0.63) | +0.039 |
| thr safe FPR (blurred or blocked) | 2779 | 0.172 (0.16-0.19) | 0.083 (0.07-0.09) | -0.089 |
| thr safe blocked (High) | 2779 | 0.072 (0.06-0.08) | 0.021 (0.02-0.03) | -0.050 |

## phone screenshots in test (own, own_violence) - macro-F1 0.475 -> 0.446

| metric | n | mnv3_v1 | mnv3_v2 | change |
|---|---|---|---|---|
| argmax recall safe | 176 | 0.983 (0.95-0.99) | 0.972 (0.94-0.99) | -0.011 |
| argmax recall violence | 6 | 0.333 (0.10-0.70) | 0.333 (0.10-0.70) | +0.000 |
| argmax safe FPR | 176 | 0.017 (0.01-0.05) | 0.028 (0.01-0.06) | +0.011 |
| thr recall violence (p >= t_medium) | 6 | 0.333 (0.10-0.70) | 0.333 (0.10-0.70) | +0.000 |
| thr safe FPR (blurred or blocked) | 176 | 0.000 (0.00-0.02) | 0.034 (0.02-0.07) | +0.034 |
| thr safe blocked (High) | 176 | 0.000 (0.00-0.02) | 0.000 (0.00-0.02) | +0.000 |
