# Prototype screenshots: preprocessing comparison

`prototype/test_images`: safe 178, violence 55, gore 18 (gore/ counts as violence; there are no nudity screenshots, so nudity recall cannot be measured here). Model: center-crop trained checkpoint, epoch 9.

## Argmax decision

| preprocess | recall safe | recall violence (all) | of which gore/ | safe FPR | safe -> nudity | safe -> violence |
|---|---|---|---|---|---|---|
| crop | 0.955 (0.91-0.98) | 0.192 (0.12-0.30) | 0.056 (0.01-0.26) | 0.045 (0.02-0.09) | 6 | 2 |
| letterbox | 1.000 (0.98-1.00) | 0.041 (0.01-0.11) | 0.000 (0.00-0.18) | 0.000 (0.00-0.02) | 0 | 0 |
| twocrop | 0.955 (0.91-0.98) | 0.137 (0.08-0.23) | 0.000 (0.00-0.18) | 0.045 (0.02-0.09) | 4 | 4 |

## With the val thresholds (tuned on center crop: only a guide for the other two)

| preprocess | violence at Medium+ (p_violence >= t_medium) | of which gore/ | violence at High | safe at Medium+ (FPR) | safe at High |
|---|---|---|---|---|---|
| crop | 0.137 (0.08-0.23) | 0.056 (0.01-0.26) | 0.082 (0.04-0.17) | 0.022 (0.01-0.06) | 0.000 (0.00-0.02) |
| letterbox | 0.041 (0.01-0.11) | 0.000 (0.00-0.18) | 0.014 (0.00-0.07) | 0.000 (0.00-0.02) | 0.000 (0.00-0.02) |
| twocrop | 0.110 (0.06-0.20) | 0.000 (0.00-0.18) | 0.110 (0.06-0.20) | 0.039 (0.02-0.08) | 0.006 (0.00-0.03) |

Rates with 95% Wilson intervals. Per-image results: `reports/preds_prototype.csv`.
