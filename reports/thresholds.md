# Risk thresholds

Fitted on **val only** (`reports/preds_val.csv`, 6214 images), then applied **once** to test. Saved to `models/mnv3_v1/thresholds.json`. Model `mobilenetv3_large_100` epoch 9, center crop.

| class | t_medium (blur) | t_high (block + notify) | t_high rule |
|---|---|---|---|
| nudity | 0.52718 | 0.80158 | lowest threshold with val precision >= 0.98 |
| violence | 0.56360 | 0.76787 | lowest threshold with val precision >= 0.98 |

Window (from the prototype): 3 of the last 5 frames, clear after 3 Low frames.

Val targets: nudity recall >= 0.95: met, violence recall >= 0.90: met, safe FPR <= 0.03: **not met**.

Safe FPR 0.039 > 0.03 at the recall targets. Best reachable on val at FPR <= 0.03: nudity recall 0.933 (t 0.6036), violence recall 0.885 (t 0.6716), FPR 0.029. Not used (recall targets come first).

### Val (fit)

| metric | val |
|---|---|
| safe FPR (Medium+ = blurred or blocked) | 0.039 (0.03-0.05) |
| safe blocked (High) | 0.015 (0.01-0.02) |
| own screenshots FPR (Medium+) | 0.000 (0.00-0.02) |
| nudity recall (p_nudity >= t_medium) | 0.950 (0.94-0.96) |
| nudity caught as any unsafe (Medium+) | 0.951 (0.94-0.96) |
| nudity at High (blocked) | 0.844 (0.83-0.86) |
| nudity precision at t_medium | 0.954 (0.94-0.96) |
| nudity precision at t_high | 0.980 (0.97-0.99) |
| violence recall (p_violence >= t_medium) | 0.901 (0.87-0.93) |
| violence caught as any unsafe (Medium+) | 0.909 (0.88-0.93) |
| violence at High (blocked) | 0.841 (0.80-0.87) |
| violence precision at t_medium | 0.954 (0.93-0.97) |
| violence precision at t_high | 0.980 (0.96-0.99) |
| violence gore recall (Medium+) | 0.778 (0.62-0.88) |
| violence clip_unverified recall (Medium+) | 0.793 (0.67-0.88) |

Risk level per true class (count):

| view | true | Low | Medium | High |
|---|---|---|---|---|
| val | safe | 3146 | 80 | 49 |
| val | nudity | 124 | 268 | 2131 |
| val | violence | 38 | 28 | 350 |

### Test (applied once)

| metric | test (all) | test without test-only UnsafeBench |
|---|---|---|
| safe FPR (Medium+ = blurred or blocked) | 0.120 (0.11-0.13) | 0.047 (0.04-0.05) |
| safe blocked (High) | 0.047 (0.04-0.05) | 0.016 (0.01-0.02) |
| own screenshots FPR (Medium+) | 0.000 (0.00-0.02) | 0.000 (0.00-0.02) |
| nudity recall (p_nudity >= t_medium) | 0.872 (0.86-0.88) | 0.944 (0.93-0.95) |
| nudity caught as any unsafe (Medium+) | 0.890 (0.88-0.90) | 0.945 (0.94-0.95) |
| nudity at High (blocked) | 0.734 (0.72-0.75) | 0.831 (0.82-0.85) |
| nudity precision at t_medium | 0.823 (0.81-0.84) | 0.949 (0.94-0.96) |
| nudity precision at t_high | 0.927 (0.92-0.94) | 0.982 (0.98-0.99) |
| violence recall (p_violence >= t_medium) | 0.893 (0.86-0.92) | 0.893 (0.86-0.92) |
| violence caught as any unsafe (Medium+) | 0.903 (0.87-0.93) | 0.903 (0.87-0.93) |
| violence at High (blocked) | 0.835 (0.80-0.87) | 0.835 (0.80-0.87) |
| violence precision at t_medium | 0.432 (0.40-0.46) | 0.919 (0.89-0.94) |
| violence precision at t_high | 0.589 (0.55-0.63) | 0.963 (0.94-0.98) |
| violence gore recall (Medium+) | 0.667 (0.50-0.80) | 0.667 (0.50-0.80) |
| violence clip_unverified recall (Medium+) | 0.646 (0.50-0.77) | 0.646 (0.50-0.77) |

Risk level per true class (count):

| view | true | Low | Medium | High |
|---|---|---|---|---|
| test (all) | safe | 7684 | 636 | 408 |
| test (all) | nudity | 351 | 469 | 2362 |
| test (all) | violence | 42 | 28 | 361 |
| test without test-only UnsafeBench | safe | 3151 | 104 | 52 |
| test without test-only UnsafeBench | nudity | 140 | 286 | 2102 |
| test without test-only UnsafeBench | violence | 42 | 28 | 361 |
