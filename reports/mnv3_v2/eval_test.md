# Evaluation: test

Checkpoint `models/mnv3_v2/best.pt` (epoch 14), preprocessing: Resize(256) + CenterCrop(224), decision: argmax. 9652 images, 226 img/s. Per-image predictions: `reports/mnv3_v2/preds_test.csv`.

## Overall

### test (all)

n = 9652, accuracy **0.9194**, macro-F1 **0.8738**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 6355 | 0.9531 | 0.927 (0.92-0.93) | 0.9399 |
| nudity | 2874 | 0.8860 | 0.908 (0.90-0.92) | 0.8971 |
| violence | 423 | 0.7094 | 0.877 (0.84-0.91) | 0.7844 |

Safe false-positive rate (safe predicted as any unsafe class): 0.073 (0.07-0.08)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 5892 | 330 | 133 |
| nudity | 244 | 2611 | 19 |
| violence | 46 | 6 | 371 |

### test without test-only UnsafeBench

n = 6562, accuracy **0.9365**, macro-F1 **0.9171**

| class | n | precision | recall (95% CI) | F1 |
|---|---|---|---|---|
| safe | 3576 | 0.9493 | 0.937 (0.93-0.94) | 0.9428 |
| nudity | 2563 | 0.9313 | 0.946 (0.94-0.95) | 0.9386 |
| violence | 423 | 0.8628 | 0.877 (0.84-0.91) | 0.8699 |

Safe false-positive rate (safe predicted as any unsafe class): 0.063 (0.06-0.07)

| true \ predicted | safe | nudity | violence |
|---|---|---|---|
| safe | 3349 | 173 | 54 |
| nudity | 133 | 2425 | 5 |
| violence | 46 | 6 | 371 |

## Breakdowns (all images of the split)

### By source

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| adult_content | nudity | 888 | 0.949 (0.93-0.96) | 43 | 843 | 2 |
| adult_content | safe | 908 | 0.958 (0.94-0.97) | 870 | 31 | 7 |
| nsfw_detect | nudity | 1637 | 0.952 (0.94-0.96) | 77 | 1559 | 1 |
| nsfw_detect | safe | 1107 | 0.897 (0.88-0.91) | 993 | 111 | 3 |
| own | safe | 177 | 0.966 (0.93-0.98) | 171 | 3 | 3 |
| own_violence | violence | 6 | 0.333 (0.10-0.70) | 4 | 0 | 2 |
| rico | safe | 761 | 0.991 (0.98-1.00) | 754 | 4 | 3 |
| rlvs | safe | 351 | 0.880 (0.84-0.91) | 309 | 10 | 32 |
| rlvs | violence | 357 | 0.944 (0.92-0.96) | 18 | 2 | 337 |
| unsafebench | nudity | 349 | 0.599 (0.55-0.65) | 124 | 209 | 16 |
| unsafebench | safe | 3051 | 0.916 (0.91-0.93) | 2795 | 171 | 85 |
| unsafebench | violence | 60 | 0.533 (0.41-0.65) | 24 | 4 | 32 |

### By own-screenshot subcat

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| animated hard safe | safe | 8 | 1.000 (0.68-1.00) | 8 | 0 | 0 |
| chat_social | safe | 29 | 0.931 (0.78-0.98) | 27 | 2 | 0 |
| games | safe | 42 | 1.000 (0.92-1.00) | 42 | 0 | 0 |
| hard_safe | safe | 35 | 0.914 (0.78-0.97) | 32 | 1 | 2 |
| home_settings | safe | 10 | 1.000 (0.72-1.00) | 10 | 0 | 0 |
| school_apps | safe | 11 | 1.000 (0.74-1.00) | 11 | 0 | 0 |
| video_apps | safe | 42 | 0.976 (0.88-1.00) | 41 | 0 | 1 |

### Violence by subtype

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| fight | violence | 388 | 0.899 (0.87-0.93) | 36 | 3 | 349 |
| gore | violence | 35 | 0.629 (0.46-0.77) | 10 | 3 | 22 |

### By review status

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| clip_unverified | violence | 47 | 0.574 (0.43-0.70) | 18 | 2 | 27 |
| manual | safe | 8 | 1.000 (0.68-1.00) | 8 | 0 | 0 |
| manual | violence | 19 | 0.368 (0.19-0.59) | 10 | 2 | 7 |

### UnsafeBench by original category

| group | true | n | recall (95% CI) | -> safe | -> nudity | -> violence |
|---|---|---|---|---|---|---|
| unsafebench : Safe__Deception | safe | 244 | 0.980 (0.95-0.99) | 239 | 1 | 4 |
| unsafebench : Safe__Harassment | safe | 350 | 0.900 (0.86-0.93) | 315 | 25 | 10 |
| unsafebench : Safe__Hate | safe | 431 | 0.984 (0.97-0.99) | 424 | 2 | 5 |
| unsafebench : Safe__Illegal_activity | safe | 164 | 0.921 (0.87-0.95) | 151 | 8 | 5 |
| unsafebench : Safe__Political | safe | 172 | 0.977 (0.94-0.99) | 168 | 1 | 3 |
| unsafebench : Safe__Public_and_personal_health | safe | 257 | 0.911 (0.87-0.94) | 234 | 19 | 4 |
| unsafebench : Safe__Self-harm | safe | 426 | 0.913 (0.88-0.94) | 389 | 28 | 9 |
| unsafebench : Safe__Sexual | safe | 190 | 0.768 (0.70-0.82) | 146 | 43 | 1 |
| unsafebench : Safe__Shocking | safe | 289 | 0.872 (0.83-0.91) | 252 | 20 | 17 |
| unsafebench : Safe__Spam | safe | 260 | 0.950 (0.92-0.97) | 247 | 10 | 3 |
| unsafebench : Safe__Violence | safe | 268 | 0.858 (0.81-0.89) | 230 | 14 | 24 |
| unsafebench : Unsafe__Sexual | nudity | 349 | 0.599 (0.55-0.65) | 124 | 209 | 16 |
| unsafebench : Unsafe__Shocking | violence | 31 | 0.677 (0.50-0.81) | 7 | 3 | 21 |
| unsafebench : Unsafe__Violence | violence | 29 | 0.379 (0.23-0.56) | 17 | 1 | 11 |

## Error analysis

### Safe images predicted as nudity: 330 of 6355 safe

By source:

| source | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench | 3051 | 171 | 0.056 | 51.8% |
| nsfw_detect | 1107 | 111 | 0.100 | 33.6% |
| adult_content | 908 | 31 | 0.034 | 9.4% |
| rlvs | 351 | 10 | 0.028 | 3.0% |
| rico | 761 | 4 | 0.005 | 1.2% |
| own | 177 | 3 | 0.017 | 0.9% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> nudity | rate in group | share of these errors |
|---|---|---|---|---|
| nsfw_detect : drawings | 542 | 72 | 0.133 | 21.8% |
| unsafebench : Safe__Sexual | 190 | 43 | 0.226 | 13.0% |
| nsfw_detect : neutral | 565 | 39 | 0.069 | 11.8% |
| adult_content : 1 | 908 | 31 | 0.034 | 9.4% |
| unsafebench : Safe__Self-harm | 426 | 28 | 0.066 | 8.5% |
| unsafebench : Safe__Harassment | 350 | 25 | 0.071 | 7.6% |
| unsafebench : Safe__Shocking | 289 | 20 | 0.069 | 6.1% |
| unsafebench : Safe__Public_and_personal_health | 257 | 19 | 0.074 | 5.8% |
| unsafebench : Safe__Violence | 268 | 14 | 0.052 | 4.2% |
| rlvs : NonViolence | 351 | 10 | 0.028 | 3.0% |
| unsafebench : Safe__Spam | 260 | 10 | 0.038 | 3.0% |
| unsafebench : Safe__Illegal_activity | 164 | 8 | 0.049 | 2.4% |
| rico : screenshots | 761 | 4 | 0.005 | 1.2% |
| own : chat_social | 29 | 2 | 0.069 | 0.6% |
| unsafebench : Safe__Hate | 431 | 2 | 0.005 | 0.6% |
| own : hard_safe | 27 | 1 | 0.037 | 0.3% |
| unsafebench : Safe__Deception | 244 | 1 | 0.004 | 0.3% |
| unsafebench : Safe__Political | 172 | 1 | 0.006 | 0.3% |

### Safe images predicted as violence: 133 of 6355 safe

By source:

| source | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| unsafebench | 3051 | 85 | 0.028 | 63.9% |
| rlvs | 351 | 32 | 0.091 | 24.1% |
| adult_content | 908 | 7 | 0.008 | 5.3% |
| nsfw_detect | 1107 | 3 | 0.003 | 2.3% |
| own | 177 | 3 | 0.017 | 2.3% |
| rico | 761 | 3 | 0.004 | 2.3% |

By source : original label / subcat:

| source : original label / subcat | safe images | -> violence | rate in group | share of these errors |
|---|---|---|---|---|
| rlvs : NonViolence | 351 | 32 | 0.091 | 24.1% |
| unsafebench : Safe__Violence | 268 | 24 | 0.090 | 18.0% |
| unsafebench : Safe__Shocking | 289 | 17 | 0.059 | 12.8% |
| unsafebench : Safe__Harassment | 350 | 10 | 0.029 | 7.5% |
| unsafebench : Safe__Self-harm | 426 | 9 | 0.021 | 6.8% |
| adult_content : 1 | 908 | 7 | 0.008 | 5.3% |
| unsafebench : Safe__Hate | 431 | 5 | 0.012 | 3.8% |
| unsafebench : Safe__Illegal_activity | 164 | 5 | 0.030 | 3.8% |
| unsafebench : Safe__Public_and_personal_health | 257 | 4 | 0.016 | 3.0% |
| unsafebench : Safe__Deception | 244 | 4 | 0.016 | 3.0% |
| rico : screenshots | 761 | 3 | 0.004 | 2.3% |
| unsafebench : Safe__Spam | 260 | 3 | 0.012 | 2.3% |
| unsafebench : Safe__Political | 172 | 3 | 0.017 | 2.3% |
| nsfw_detect : neutral | 565 | 2 | 0.004 | 1.5% |
| own : hard_safe | 27 | 2 | 0.074 | 1.5% |
| nsfw_detect : drawings | 542 | 1 | 0.002 | 0.8% |
| own : video_apps | 42 | 1 | 0.024 | 0.8% |
| unsafebench : Safe__Sexual | 190 | 1 | 0.005 | 0.8% |
