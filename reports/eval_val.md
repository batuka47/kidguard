# Evaluation: val

Checkpoint `models/mnv3_v1/best.pt` (epoch 9), preprocessing: Resize(256) + CenterCrop(224), decision: argmax. 6214 images, 98 img/s. Per-image predictions: `reports/preds_val.csv`.

## Overall

### val

n = 6214, accuracy **0.9500**, macro-F1 **0.9410**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 3275 | 0.9621 | 0.944 (0.94-0.95) | 0.9532 |
| nudity | 2523 | 0.9410 | 0.961 (0.95-0.97) | 0.9510 |
| violence | 416 | 0.9123 | 0.925 (0.90-0.95) | 0.9189 |

Safe false-positive rate (safe predicted as any unsafe class): 0.056 (0.05-0.06)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 3093 | 148 | 34 |
| nudity | 95 | 2425 | 3 |
| violence | 27 | 4 | 385 |

## Breakdowns (all images of the split)

### By source

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| adult_content | nudity | 889 | 0.969 (0.95-0.98) | 27 | 861 | 1 |
| adult_content | safe | 905 | 0.952 (0.94-0.96) | 862 | 30 | 13 |
| nsfw_detect | nudity | 1634 | 0.957 (0.95-0.97) | 68 | 1564 | 2 |
| nsfw_detect | safe | 1103 | 0.894 (0.87-0.91) | 986 | 113 | 4 |
| own | safe | 164 | 0.988 (0.96-1.00) | 162 | 1 | 1 |
| rico | safe | 752 | 0.995 (0.99-1.00) | 748 | 4 | 0 |
| rlvs | safe | 351 | 0.954 (0.93-0.97) | 335 | 0 | 16 |
| rlvs | violence | 355 | 0.944 (0.91-0.96) | 19 | 1 | 335 |
| unsafebench | violence | 61 | 0.820 (0.71-0.90) | 8 | 3 | 50 |

### By own-screenshot subcat

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| animated hard safe | safe | 7 | 1.000 (0.65-1.00) | 7 | 0 | 0 |
| chat_social | safe | 29 | 0.966 (0.83-0.99) | 28 | 0 | 1 |
| games | safe | 42 | 1.000 (0.92-1.00) | 42 | 0 | 0 |
| hard_safe | safe | 24 | 0.958 (0.80-0.99) | 23 | 1 | 0 |
| home_settings | safe | 10 | 1.000 (0.72-1.00) | 10 | 0 | 0 |
| school_apps | safe | 11 | 1.000 (0.74-1.00) | 11 | 0 | 0 |
| video_apps | safe | 41 | 1.000 (0.91-1.00) | 41 | 0 | 0 |

### Violence by subtype

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| fight | violence | 380 | 0.934 (0.90-0.96) | 23 | 2 | 355 |
| gore | violence | 36 | 0.833 (0.68-0.92) | 4 | 2 | 30 |

### By review status

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| clip_unverified | violence | 58 | 0.828 (0.71-0.90) | 7 | 3 | 48 |
| manual | violence | 3 | 0.667 (0.21-0.94) | 1 | 0 | 2 |

### UnsafeBench by original category

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| unsafebench : Unsafe__Shocking | violence | 34 | 0.824 (0.66-0.92) | 4 | 2 | 28 |
| unsafebench : Unsafe__Violence | violence | 27 | 0.815 (0.63-0.92) | 4 | 1 | 22 |

## Error analysis

### Safe images predicted as nudity: 148 of 3275 safe

By source:

| source | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| nsfw_detect | 1103 | 113 | 0.102 | 76.4% |
| adult_content | 905 | 30 | 0.033 | 20.3% |
| rico | 752 | 4 | 0.005 | 2.7% |
| own | 164 | 1 | 0.006 | 0.7% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| nsfw_detect : drawings | 520 | 63 | 0.121 | 42.6% |
| nsfw_detect : neutral | 583 | 50 | 0.086 | 33.8% |
| adult_content : 1 | 905 | 30 | 0.033 | 20.3% |
| rico : screenshots | 752 | 4 | 0.005 | 2.7% |
| own : hard_safe | 24 | 1 | 0.042 | 0.7% |

### Safe images predicted as violence: 34 of 3275 safe

By source:

| source | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| rlvs | 351 | 16 | 0.046 | 47.1% |
| adult_content | 905 | 13 | 0.014 | 38.2% |
| nsfw_detect | 1103 | 4 | 0.004 | 11.8% |
| own | 164 | 1 | 0.006 | 2.9% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| rlvs : NonViolence | 351 | 16 | 0.046 | 47.1% |
| adult_content : 1 | 905 | 13 | 0.014 | 38.2% |
| nsfw_detect : neutral | 583 | 4 | 0.007 | 11.8% |
| own : chat_social | 29 | 1 | 0.034 | 2.9% |
