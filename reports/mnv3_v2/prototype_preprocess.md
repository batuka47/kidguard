# Prototype screenshots: preprocessing comparison

`prototype/test_images`: safe 178, violence 55, gore 18 (gore/ counts as violence; there are no nudity screenshots, so nudity recall cannot be measured here). Model: center-crop trained checkpoint, epoch 14.

## Argmax decision

| preprocess | recall safe | recall violence (all) | of which gore/ | safe FPR | safe -> nudity | safe -> violence |
|---|---|---|---|---|---|---|
| crop | 0.882 (0.83-0.92) | 0.315 (0.22-0.43) | 0.167 (0.06-0.39) | 0.118 (0.08-0.17) | 10 | 11 |
| letterbox | 0.949 (0.91-0.97) | 0.123 (0.07-0.22) | 0.000 (0.00-0.18) | 0.051 (0.03-0.09) | 4 | 5 |
| twocrop | 0.893 (0.84-0.93) | 0.247 (0.16-0.36) | 0.056 (0.01-0.26) | 0.107 (0.07-0.16) | 9 | 10 |

## With the val thresholds (tuned on center crop: only a guide for the other two)

| preprocess | violence at Medium+ (p_violence >= t_medium) | of which gore/ | violence at High | safe at Medium+ (FPR) | safe at High |
|---|---|---|---|---|---|
| crop | 0.288 (0.20-0.40) | 0.167 (0.06-0.39) | 0.123 (0.07-0.22) | 0.118 (0.08-0.17) | 0.017 (0.01-0.05) |
| letterbox | 0.123 (0.07-0.22) | 0.000 (0.00-0.18) | 0.041 (0.01-0.11) | 0.045 (0.02-0.09) | 0.011 (0.00-0.04) |
| twocrop | 0.233 (0.15-0.34) | 0.000 (0.00-0.18) | 0.096 (0.05-0.18) | 0.118 (0.08-0.17) | 0.011 (0.00-0.04) |

Rates with 95% Wilson intervals. Per-image results: `reports/preds_prototype.csv`.
