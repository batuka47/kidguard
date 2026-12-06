# Phase 6 summary: mnv3_v1 evaluation and thresholds

Model `models/mnv3_v1/best.pt` (MobileNetV3-Large, epoch 9, center crop 224).
Thresholds fitted on **val only** and applied **once** to test
(`models/mnv3_v1/thresholds.json`, details in `reports/thresholds.md`).
Rates with 95% Wilson intervals.

| class | t_medium (blur) | t_high (block + notify) |
|---|---|---|
| nudity | 0.527 | 0.802 (val precision 0.980) |
| violence | 0.564 | 0.768 (val precision 0.980) |

Window for the app: act only if >= 3 of the last 5 frames are at that level;
clear after 3 Low frames.

## Final test table (with the thresholds)

"Test (all)" includes 6,075 UnsafeBench images that were never trained on
(a different image style, test-only by design); the middle column leaves them
out. Phone screenshots = the 251 prototype test screenshots (no nudity among them).

| metric | val (fit) | test (all) | test without test-only UnsafeBench | phone screenshots |
|---|---|---|---|---|
| nudity recall (p >= t_medium) | 0.950 (0.94-0.96) | 0.872 (0.86-0.88) | 0.944 (0.93-0.95) | n/a (0 images) |
| violence recall (p >= t_medium) | 0.901 (0.87-0.93) | 0.893 (0.86-0.92) | 0.893 (0.86-0.92) | **0.137 (10/73)** |
| violence caught as any unsafe | 0.909 | 0.903 | 0.903 | 0.233 (17/73) |
| of which gore (Medium+) | 0.778 (28/36) | 0.667 (24/36) | 0.667 (24/36) | 0.056 (1/18) |
| safe FPR (blurred or blocked) | 0.039 (0.03-0.05) | 0.120 (0.11-0.13) | 0.047 (0.04-0.05) | 0.022 (4/178) |
| safe blocked (High) | 0.015 | 0.047 | 0.016 | 0.000 |
| own screenshots FPR | 0.000 (0/164) | 0.000 (0/168) | 0.000 (0/168) | - |
| nudity / violence precision at t_high | 0.980 / 0.980 | 0.927 / 0.589 | 0.982 / 0.963 | - |

For reference, argmax (no thresholds) on test without test-only UnsafeBench:
accuracy 0.941, macro-F1 0.927, nudity recall 0.953, violence 0.907, safe FPR 0.063.

## Targets

| target | val | test without test-only UnsafeBench | test (all) | phone screenshots |
|---|---|---|---|---|
| nudity recall >= 0.95 | met (0.950, by construction) | **not met** (0.944; interval includes 0.95) | not met (0.872) | not measurable |
| violence recall >= 0.90 | met (0.901, by construction) | **not met** (0.893; interval includes 0.90) | not met (0.893) | **far off (0.137)** |
| safe FPR <= 0.03 | **not met** (0.039) | not met (0.047) | not met (0.120) | met (0.022) |

On val, FPR <= 0.03 is only reachable by giving up recall: nudity 0.933 and
violence 0.885 at FPR 0.029. Recall came first, so this is not used.

## Top 3 failure patterns (from the numbers)

1. **Violence on real phone screens is mostly missed.** Violence recall is
   0.137 (10/73) on the prototype screenshots and 1/18 on gore screenshots,
   against 0.90 on val/test. A bug is ruled out: the same folder code scores
   0.95 on 100 RLVS val frames. The cause is the training data: 2,847 of 3,330
   violence training images are RLVS video frames (fights), and there are **zero
   violent screenshots** in training (all 1,316 own screenshots are safe).
   The Phase 1 zero-shot CLIP detector caught 69/73 of the same screenshots,
   but it also flagged 28/178 safe ones (15.7%).
2. **Drawings and neutral photos of people are confused with nudity.**
   - nsfw_detect accounts for 113 of the 148 safe -> nudity val errors (76%):
     drawings 12.1% of their group, neutral photos 8.6%.
   - adult_content "1" adds 30 (3.3%).
   - The opposite direction is also weak: drawn nudity (hentai) recall is 0.876
     on val and 0.884 on test, against 0.96-0.98 for photos.
   - App screens are clean: Rico 0.5%, own 0.6% safe -> nudity.
   - Most of the val false-positive rate comes from this one group.
3. **New image styles break the model (UnsafeBench).**
   - Unsafe__Sexual nudity recall: 0.592 at t_medium (0.627 argmax).
   - UnsafeBench safe images flagged: 22% with argmax. Borderline
     categories are worst: Safe__Sexual 32% -> nudity, Safe__Self-harm 20%,
     Safe__Violence and Safe__Shocking 21% -> violence.
   - UnsafeBench violence recall: 0.64; gore: 0.67 on test.
   - The clip_unverified violence labels score lower than the rest: 0.646 on
     test, 0.793 on val.

## 3 fixes, ranked by expected gain

1. **Teach violence in the screen context. This closes the largest gap
   (0.14 -> 0.90 on real screens).**
   - (a) Add violent and gore phone screenshots to training. The team's
     top-level Drive `violence/` folder was skipped on purpose; reconsider it,
     or capture new ones. Keep `prototype/test_images` as a pure holdout.
   - (b) Screen-composite augmentation: paste training images (RLVS, UnsafeBench
     violence, nudity and safe photos) into own UI screenshots (video-player
     area, chat bubbles, feeds) at random size and position. The model then
     learns content *inside* an app UI. This needs no new data.
   - Measure on the prototype screenshots, with the crop / letterbox / 2-crop
     comparison redone after training.
2. **Hard negatives for drawings and people photos. Targets the val FPR
   (0.039 -> <= 0.03 needs about 25% fewer safe false positives).**
   - The safe cap of 10,000 is filled at random, but `train_unused` already
     holds 2,770 nsfw_detect drawings, 2,825 neutral and 4,689 adult_content "1"
     safe images. Train has 1,630 drawings and 1,594 neutral.
   - Re-sample the cap toward these groups (or raise it to 13-14k for them).
     Do the same for hentai on the nudity side.
   - This is free data already on the train side, so it creates no leak.
3. **Cover more image styles. Targets nudity recall on new styles (0.59 vs
   0.95) and gore.**
   - Option A (needs your decision): move half of UnsafeBench safe/nudity to
     the train side and keep the other half as the test-only benchmark.
   - Option B: keep UnsafeBench test-only and add other varied data instead.
   - In both cases, check the 539 clip_unverified violence labels by
     confidence: start with the ones the model now calls safe.

## Preprocessing (prototype screenshots, argmax)

| preprocess | violence recall | safe FPR |
|---|---|---|
| center crop | 14/73 (0.192) | 8/178 (0.045) |
| letterbox | 3/73 (0.041) | 0/178 (0.000) |
| 2-crop (top + bottom) | 10/73 (0.137) | 8/178 (0.045) |

The model was trained on crops, so center crop is the only fair option for
now. Letterbox removes the false positives only because it barely flags
anything. Decide again after fix 1.

## Files

- `reports/eval_val.md`, `reports/eval_test.md`: overall metrics plus
  breakdowns by source, subcat, subtype, review_status and UnsafeBench
  category; safe -> nudity / violence errors by source and original label.
- `reports/confusion_{val,test}.png`, `reports/pr_{val,test}.png`
  (with threshold points).
- `reports/thresholds.md`, `models/mnv3_v1/thresholds.json`.
- `reports/prototype_preprocess.md`, `reports/preds_prototype.csv`.
- `reports/preds_{val,test}.csv`: per-image predictions.
- `reports/errors.csv` (168 rows, val).
- Contact sheets for safe <-> violence (RLVS and own images only) are in
  `reports/errors/`, which is gitignored.
