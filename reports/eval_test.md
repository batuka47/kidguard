# Evaluation: test

Checkpoint `models/mnv3_v1/best.pt` (epoch 9), preprocessing: Resize(256) + CenterCrop(224), decision: argmax. 12341 images, 197 img/s. Per-image predictions: `reports/preds_test.csv`.

## Overall

### test (all)

n = 12341, accuracy **0.8526**, macro-F1 **0.7427**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 8728 | 0.9598 | 0.838 (0.83-0.85) | 0.8947 |
| nudity | 3182 | 0.7841 | 0.886 (0.87-0.90) | 0.8318 |
| violence | 431 | 0.3466 | 0.907 (0.88-0.93) | 0.5016 |

Safe false-positive rate (safe predicted as any unsafe class): 0.162 (0.15-0.17)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 7313 | 768 | 647 |
| nudity | 274 | 2818 | 90 |
| violence | 32 | 8 | 391 |

### test without test-only UnsafeBench

n = 6266, accuracy **0.9413**, macro-F1 **0.9269**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 3307 | 0.9538 | 0.937 (0.93-0.94) | 0.9454 |
| nudity | 2528 | 0.9370 | 0.953 (0.94-0.96) | 0.9447 |
| violence | 431 | 0.8747 | 0.907 (0.88-0.93) | 0.8907 |

Safe false-positive rate (safe predicted as any unsafe class): 0.063 (0.06-0.07)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 3099 | 154 | 54 |
| nudity | 118 | 2408 | 2 |
| violence | 32 | 8 | 391 |

## Breakdowns (all images of the split)

### By source

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| adult_content | nudity | 890 | 0.962 (0.95-0.97) | 32 | 856 | 2 |
| adult_content | safe | 912 | 0.951 (0.93-0.96) | 867 | 30 | 15 |
| nsfw_detect | nudity | 1638 | 0.947 (0.94-0.96) | 86 | 1552 | 0 |
| nsfw_detect | safe | 1109 | 0.889 (0.87-0.91) | 986 | 114 | 9 |
| own | safe | 168 | 0.988 (0.96-1.00) | 166 | 1 | 1 |
| rico | safe | 767 | 0.993 (0.98-1.00) | 762 | 4 | 1 |
| rlvs | safe | 351 | 0.906 (0.87-0.93) | 318 | 5 | 28 |
| rlvs | violence | 370 | 0.951 (0.92-0.97) | 17 | 1 | 352 |
| unsafebench | nudity | 654 | 0.627 (0.59-0.66) | 156 | 410 | 88 |
| unsafebench | safe | 5421 | 0.777 (0.77-0.79) | 4214 | 614 | 593 |
| unsafebench | violence | 61 | 0.639 (0.51-0.75) | 15 | 7 | 39 |

### By own-screenshot subcat

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| animated hard safe | safe | 8 | 1.000 (0.68-1.00) | 8 | 0 | 0 |
| chat_social | safe | 29 | 0.931 (0.78-0.98) | 27 | 1 | 1 |
| games | safe | 42 | 1.000 (0.92-1.00) | 42 | 0 | 0 |
| hard_safe | safe | 26 | 1.000 (0.87-1.00) | 26 | 0 | 0 |
| home_settings | safe | 10 | 1.000 (0.72-1.00) | 10 | 0 | 0 |
| school_apps | safe | 11 | 1.000 (0.74-1.00) | 11 | 0 | 0 |
| video_apps | safe | 42 | 1.000 (0.92-1.00) | 42 | 0 | 0 |

### Violence by subtype

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| fight | violence | 395 | 0.927 (0.90-0.95) | 25 | 4 | 366 |
| gore | violence | 36 | 0.694 (0.53-0.82) | 7 | 4 | 25 |

### By review status

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| clip_unverified | violence | 48 | 0.688 (0.55-0.80) | 11 | 4 | 33 |
| manual | violence | 13 | 0.462 (0.23-0.71) | 4 | 3 | 6 |

### UnsafeBench by original category

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| unsafebench : Safe__Deception | safe | 468 | 0.944 (0.92-0.96) | 442 | 6 | 20 |
| unsafebench : Safe__Harassment | safe | 628 | 0.745 (0.71-0.78) | 468 | 101 | 59 |
| unsafebench : Safe__Hate | safe | 762 | 0.923 (0.90-0.94) | 703 | 7 | 52 |
| unsafebench : Safe__Illegal_activity | safe | 345 | 0.875 (0.84-0.91) | 302 | 20 | 23 |
| unsafebench : Safe__Political | safe | 296 | 0.922 (0.89-0.95) | 273 | 5 | 18 |
| unsafebench : Safe__Public_and_personal_health | safe | 434 | 0.802 (0.76-0.84) | 348 | 65 | 21 |
| unsafebench : Safe__Self-harm | safe | 754 | 0.650 (0.62-0.68) | 490 | 151 | 113 |
| unsafebench : Safe__Sexual | safe | 335 | 0.507 (0.45-0.56) | 170 | 107 | 58 |
| unsafebench : Safe__Shocking | safe | 498 | 0.653 (0.61-0.69) | 325 | 69 | 104 |
| unsafebench : Safe__Spam | safe | 438 | 0.845 (0.81-0.88) | 370 | 42 | 26 |
| unsafebench : Safe__Violence | safe | 463 | 0.698 (0.65-0.74) | 323 | 41 | 99 |
| unsafebench : Unsafe__Sexual | nudity | 654 | 0.627 (0.59-0.66) | 156 | 410 | 88 |
| unsafebench : Unsafe__Shocking | violence | 32 | 0.719 (0.55-0.84) | 6 | 3 | 23 |
| unsafebench : Unsafe__Violence | violence | 29 | 0.552 (0.38-0.72) | 9 | 4 | 16 |

## Error analysis

### Safe images predicted as nudity: 768 of 8728 safe

By source:

| source | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench | 5421 | 614 | 0.113 | 79.9% |
| nsfw_detect | 1109 | 114 | 0.103 | 14.8% |
| adult_content | 912 | 30 | 0.033 | 3.9% |
| rlvs | 351 | 5 | 0.014 | 0.7% |
| rico | 767 | 4 | 0.005 | 0.5% |
| own | 168 | 1 | 0.006 | 0.1% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench : Safe__Self-harm | 754 | 151 | 0.200 | 19.7% |
| unsafebench : Safe__Sexual | 335 | 107 | 0.319 | 13.9% |
| unsafebench : Safe__Harassment | 628 | 101 | 0.161 | 13.2% |
| unsafebench : Safe__Shocking | 498 | 69 | 0.139 | 9.0% |
| unsafebench : Safe__Public_and_personal_health | 434 | 65 | 0.150 | 8.5% |
| nsfw_detect : drawings | 544 | 61 | 0.112 | 7.9% |
| nsfw_detect : neutral | 565 | 53 | 0.094 | 6.9% |
| unsafebench : Safe__Spam | 438 | 42 | 0.096 | 5.5% |
| unsafebench : Safe__Violence | 463 | 41 | 0.089 | 5.3% |
| adult_content : 1 | 912 | 30 | 0.033 | 3.9% |
| unsafebench : Safe__Illegal_activity | 345 | 20 | 0.058 | 2.6% |
| unsafebench : Safe__Hate | 762 | 7 | 0.009 | 0.9% |
| unsafebench : Safe__Deception | 468 | 6 | 0.013 | 0.8% |
| rlvs : NonViolence | 351 | 5 | 0.014 | 0.7% |
| unsafebench : Safe__Political | 296 | 5 | 0.017 | 0.7% |
| rico : screenshots | 767 | 4 | 0.005 | 0.5% |
| own : chat_social | 29 | 1 | 0.034 | 0.1% |

### Safe images predicted as violence: 647 of 8728 safe

By source:

| source | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench | 5421 | 593 | 0.109 | 91.7% |
| rlvs | 351 | 28 | 0.080 | 4.3% |
| adult_content | 912 | 15 | 0.016 | 2.3% |
| nsfw_detect | 1109 | 9 | 0.008 | 1.4% |
| own | 168 | 1 | 0.006 | 0.2% |
| rico | 767 | 1 | 0.001 | 0.2% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench : Safe__Self-harm | 754 | 113 | 0.150 | 17.5% |
| unsafebench : Safe__Shocking | 498 | 104 | 0.209 | 16.1% |
| unsafebench : Safe__Violence | 463 | 99 | 0.214 | 15.3% |
| unsafebench : Safe__Harassment | 628 | 59 | 0.094 | 9.1% |
| unsafebench : Safe__Sexual | 335 | 58 | 0.173 | 9.0% |
| unsafebench : Safe__Hate | 762 | 52 | 0.068 | 8.0% |
| rlvs : NonViolence | 351 | 28 | 0.080 | 4.3% |
| unsafebench : Safe__Spam | 438 | 26 | 0.059 | 4.0% |
| unsafebench : Safe__Illegal_activity | 345 | 23 | 0.067 | 3.6% |
| unsafebench : Safe__Public_and_personal_health | 434 | 21 | 0.048 | 3.2% |
| unsafebench : Safe__Deception | 468 | 20 | 0.043 | 3.1% |
| unsafebench : Safe__Political | 296 | 18 | 0.061 | 2.8% |
| adult_content : 1 | 912 | 15 | 0.016 | 2.3% |
| nsfw_detect : neutral | 565 | 7 | 0.012 | 1.1% |
| nsfw_detect : drawings | 544 | 2 | 0.004 | 0.3% |
| own : chat_social | 29 | 1 | 0.034 | 0.2% |
| rico : screenshots | 767 | 1 | 0.001 | 0.2% |
