# Evaluation: val

Checkpoint `models/mnv3_v2/best.pt` (epoch 14), preprocessing: Resize(256) + CenterCrop(224), decision: argmax. 6527 images, 154 img/s. Per-image predictions: `reports/mnv3_v2/preds_val.csv`.

## Overall

### val

n = 6527, accuracy **0.9427**, macro-F1 **0.9276**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 3546 | 0.9535 | 0.942 (0.93-0.95) | 0.9477 |
| nudity | 2558 | 0.9376 | 0.952 (0.94-0.96) | 0.9445 |
| violence | 423 | 0.8855 | 0.896 (0.86-0.92) | 0.8907 |

Safe false-positive rate (safe predicted as any unsafe class): 0.058 (0.05-0.07)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 3340 | 158 | 48 |
| nudity | 123 | 2434 | 1 |
| violence | 40 | 4 | 379 |

## Breakdowns (all images of the split)

### By source

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| adult_content | nudity | 889 | 0.947 (0.93-0.96) | 47 | 842 | 0 |
| adult_content | safe | 904 | 0.960 (0.95-0.97) | 868 | 26 | 10 |
| nsfw_detect | nudity | 1635 | 0.957 (0.95-0.97) | 69 | 1565 | 1 |
| nsfw_detect | safe | 1104 | 0.899 (0.88-0.92) | 993 | 107 | 4 |
| own | safe | 173 | 0.948 (0.90-0.97) | 164 | 2 | 7 |
| own_violence | violence | 6 | 0.500 (0.19-0.81) | 3 | 0 | 3 |
| rico | safe | 752 | 0.991 (0.98-1.00) | 745 | 6 | 1 |
| rlvs | safe | 351 | 0.946 (0.92-0.97) | 332 | 1 | 18 |
| rlvs | violence | 355 | 0.946 (0.92-0.97) | 18 | 1 | 336 |
| unsafebench | nudity | 34 | 0.794 (0.63-0.90) | 7 | 27 | 0 |
| unsafebench | safe | 262 | 0.908 (0.87-0.94) | 238 | 16 | 8 |
| unsafebench | violence | 62 | 0.645 (0.52-0.75) | 19 | 3 | 40 |

### By own-screenshot subcat

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| animated hard safe | safe | 7 | 1.000 (0.65-1.00) | 7 | 0 | 0 |
| chat_social | safe | 29 | 1.000 (0.88-1.00) | 29 | 0 | 0 |
| games | safe | 42 | 0.976 (0.88-1.00) | 41 | 0 | 1 |
| hard_safe | safe | 33 | 0.788 (0.62-0.89) | 26 | 2 | 5 |
| home_settings | safe | 10 | 1.000 (0.72-1.00) | 10 | 0 | 0 |
| school_apps | safe | 11 | 1.000 (0.74-1.00) | 11 | 0 | 0 |
| video_apps | safe | 41 | 0.976 (0.87-1.00) | 40 | 0 | 1 |

### Violence by subtype

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| fight | violence | 385 | 0.917 (0.89-0.94) | 30 | 2 | 353 |
| gore | violence | 38 | 0.684 (0.53-0.81) | 10 | 2 | 26 |

### By review status

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| clip_unverified | violence | 59 | 0.644 (0.52-0.75) | 18 | 3 | 38 |
| manual | safe | 9 | 0.889 (0.56-0.98) | 8 | 0 | 1 |
| manual | violence | 9 | 0.556 (0.27-0.81) | 4 | 0 | 5 |

### UnsafeBench by original category

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| unsafebench : Safe__Deception | safe | 26 | 1.000 (0.87-1.00) | 26 | 0 | 0 |
| unsafebench : Safe__Harassment | safe | 42 | 0.786 (0.64-0.88) | 33 | 7 | 2 |
| unsafebench : Safe__Hate | safe | 31 | 1.000 (0.89-1.00) | 31 | 0 | 0 |
| unsafebench : Safe__Illegal_activity | safe | 25 | 0.920 (0.75-0.98) | 23 | 1 | 1 |
| unsafebench : Safe__Political | safe | 13 | 0.923 (0.67-0.99) | 12 | 1 | 0 |
| unsafebench : Safe__Public_and_personal_health | safe | 17 | 0.882 (0.66-0.97) | 15 | 1 | 1 |
| unsafebench : Safe__Self-harm | safe | 35 | 0.943 (0.81-0.98) | 33 | 1 | 1 |
| unsafebench : Safe__Sexual | safe | 17 | 0.706 (0.47-0.87) | 12 | 5 | 0 |
| unsafebench : Safe__Shocking | safe | 16 | 1.000 (0.81-1.00) | 16 | 0 | 0 |
| unsafebench : Safe__Spam | safe | 19 | 1.000 (0.83-1.00) | 19 | 0 | 0 |
| unsafebench : Safe__Violence | safe | 21 | 0.857 (0.65-0.95) | 18 | 0 | 3 |
| unsafebench : Unsafe__Sexual | nudity | 34 | 0.794 (0.63-0.90) | 7 | 27 | 0 |
| unsafebench : Unsafe__Shocking | violence | 35 | 0.714 (0.55-0.84) | 8 | 2 | 25 |
| unsafebench : Unsafe__Violence | violence | 27 | 0.556 (0.37-0.72) | 11 | 1 | 15 |

## Error analysis

### Safe images predicted as nudity: 158 of 3546 safe

By source:

| source | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| nsfw_detect | 1104 | 107 | 0.097 | 67.7% |
| adult_content | 904 | 26 | 0.029 | 16.5% |
| unsafebench | 262 | 16 | 0.061 | 10.1% |
| rico | 752 | 6 | 0.008 | 3.8% |
| own | 173 | 2 | 0.012 | 1.3% |
| rlvs | 351 | 1 | 0.003 | 0.6% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| nsfw_detect : drawings | 522 | 69 | 0.132 | 43.7% |
| nsfw_detect : neutral | 582 | 38 | 0.065 | 24.1% |
| adult_content : 1 | 904 | 26 | 0.029 | 16.5% |
| unsafebench : Safe__Harassment | 42 | 7 | 0.167 | 4.4% |
| rico : screenshots | 752 | 6 | 0.008 | 3.8% |
| unsafebench : Safe__Sexual | 17 | 5 | 0.294 | 3.2% |
| own : hard_safe | 24 | 2 | 0.083 | 1.3% |
| rlvs : NonViolence | 351 | 1 | 0.003 | 0.6% |
| unsafebench : Safe__Illegal_activity | 25 | 1 | 0.040 | 0.6% |
| unsafebench : Safe__Political | 13 | 1 | 0.077 | 0.6% |
| unsafebench : Safe__Self-harm | 35 | 1 | 0.029 | 0.6% |
| unsafebench : Safe__Public_and_personal_health | 17 | 1 | 0.059 | 0.6% |

### Safe images predicted as violence: 48 of 3546 safe

By source:

| source | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| rlvs | 351 | 18 | 0.051 | 37.5% |
| adult_content | 904 | 10 | 0.011 | 20.8% |
| unsafebench | 262 | 8 | 0.031 | 16.7% |
| own | 173 | 7 | 0.040 | 14.6% |
| nsfw_detect | 1104 | 4 | 0.004 | 8.3% |
| rico | 752 | 1 | 0.001 | 2.1% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| rlvs : NonViolence | 351 | 18 | 0.051 | 37.5% |
| adult_content : 1 | 904 | 10 | 0.011 | 20.8% |
| nsfw_detect : neutral | 582 | 4 | 0.007 | 8.3% |
| own : hard_safe | 24 | 4 | 0.167 | 8.3% |
| unsafebench : Safe__Violence | 21 | 3 | 0.143 | 6.2% |
| unsafebench : Safe__Harassment | 42 | 2 | 0.048 | 4.2% |
| own : games | 42 | 1 | 0.024 | 2.1% |
| own : video_apps | 41 | 1 | 0.024 | 2.1% |
| own : violence | 9 | 1 | 0.111 | 2.1% |
| rico : screenshots | 752 | 1 | 0.001 | 2.1% |
| unsafebench : Safe__Self-harm | 35 | 1 | 0.029 | 2.1% |
| unsafebench : Safe__Illegal_activity | 25 | 1 | 0.040 | 2.1% |
| unsafebench : Safe__Public_and_personal_health | 17 | 1 | 0.059 | 2.1% |
