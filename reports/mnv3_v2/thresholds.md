# Risk thresholds

Fitted on **val only** (`reports/mnv3_v2/preds_val.csv`, 6527 images), then applied **once** to test. Saved to `models/mnv3_v2/thresholds.json`. Model `mobilenetv3_large_100` epoch 14, center crop.

| class | t_medium (blur) | t_high (block + notify) | t_high rule |
|---|---|---|---|
| nudity | 0.46592 | 0.76817 | lowest threshold with val precision >= 0.98 |
| violence | 0.44286 | 0.80942 | lowest threshold with val precision >= 0.98 |

Window (from the prototype): 3 of the last 5 frames, clear after 3 Low frames.

Val targets: nudity recall >= 0.95: met, violence recall >= 0.90: met, safe FPR <= 0.03: **not met**.

Safe FPR 0.057 > 0.03 at the recall targets. Best reachable on val at FPR <= 0.03: nudity recall 0.903 (t 0.6422), violence recall 0.853 (t 0.6046), FPR 0.030. Not used (recall targets come first).

### Val (fit)

| metric | val |
|---|---|
| safe FPR (Medium+ = blurred or blocked) | 0.057 (0.05-0.07) |
| safe blocked (High) | 0.014 (0.01-0.02) |
| own screenshots FPR (Medium+) | 0.052 (0.03-0.10) |
| nudity recall (p_nudity >= t_medium) | 0.950 (0.94-0.96) |
| nudity caught as any unsafe (Medium+) | 0.951 (0.94-0.96) |
| nudity at High (blocked) | 0.847 (0.83-0.86) |
| nudity precision at t_medium | 0.939 (0.93-0.95) |
| nudity precision at t_high | 0.980 (0.97-0.99) |
| violence recall (p_violence >= t_medium) | 0.901 (0.87-0.93) |
| violence caught as any unsafe (Medium+) | 0.908 (0.88-0.93) |
| violence at High (blocked) | 0.759 (0.72-0.80) |
| violence precision at t_medium | 0.884 (0.85-0.91) |
| violence precision at t_high | 0.982 (0.96-0.99) |
| violence gore recall (Medium+) | 0.684 (0.53-0.81) |
| violence clip_unverified recall (Medium+) | 0.661 (0.53-0.77) |

Risk level per true class (count):

| view | true | Low | Medium | High |
|---|---|---|---|---|
| val | safe | 3344 | 154 | 48 |
| val | nudity | 126 | 266 | 2166 |
| val | violence | 39 | 61 | 323 |

### Test (applied once)

| metric | test (all) | test without test-only UnsafeBench |
|---|---|---|
| safe FPR (Medium+ = blurred or blocked) | 0.072 (0.07-0.08) | 0.063 (0.06-0.07) |
| safe blocked (High) | 0.018 (0.01-0.02) | 0.015 (0.01-0.02) |
| own screenshots FPR (Medium+) | 0.040 (0.02-0.08) | 0.040 (0.02-0.08) |
| nudity recall (p_nudity >= t_medium) | 0.902 (0.89-0.91) | 0.941 (0.93-0.95) |
| nudity caught as any unsafe (Medium+) | 0.908 (0.90-0.92) | 0.943 (0.93-0.95) |
| nudity at High (blocked) | 0.782 (0.77-0.80) | 0.836 (0.82-0.85) |
| nudity precision at t_medium | 0.892 (0.88-0.90) | 0.936 (0.93-0.94) |
| nudity precision at t_high | 0.964 (0.96-0.97) | 0.981 (0.97-0.99) |
| violence recall (p_violence >= t_medium) | 0.879 (0.84-0.91) | 0.879 (0.84-0.91) |
| violence caught as any unsafe (Medium+) | 0.891 (0.86-0.92) | 0.891 (0.86-0.92) |
| violence at High (blocked) | 0.778 (0.74-0.81) | 0.778 (0.74-0.81) |
| violence precision at t_medium | 0.693 (0.65-0.73) | 0.844 (0.81-0.87) |
| violence precision at t_high | 0.916 (0.88-0.94) | 0.959 (0.93-0.98) |
| violence gore recall (Medium+) | 0.657 (0.49-0.79) | 0.657 (0.49-0.79) |
| violence clip_unverified recall (Medium+) | 0.574 (0.43-0.70) | 0.574 (0.43-0.70) |

Risk level per true class (count):

| view | true | Low | Medium | High |
|---|---|---|---|---|
| test (all) | safe | 5899 | 343 | 113 |
| test (all) | nudity | 264 | 363 | 2247 |
| test (all) | violence | 46 | 47 | 330 |
| test without test-only UnsafeBench | safe | 3351 | 171 | 54 |
| test without test-only UnsafeBench | nudity | 145 | 275 | 2143 |
| test without test-only UnsafeBench | violence | 46 | 47 | 330 |
