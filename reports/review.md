# Review decisions applied

Written by `scripts/apply_review.py`. Counts only.

## 2026-12-06 16:49 (decisions_clip_auto_gore.csv, review_gore_uncertain.csv)

Decision rows 982 for 952 images; kept 0, relabel 605, drop 296, reject 51, held 0, skipped 0.

By decider: clip_auto: relabel 539, drop 284; manual: relabel 66, drop 12, reject 51.

Spot-check (decided both automatically and manually): manual agreed on 23 of 30 (77%). Per automatic label: clip_auto gore 7/10, clip_auto safe 10/10, clip_auto violence 6/10.
- clip_auto said gore, manual said reject: 3
- clip_auto said violence, manual said gore: 1
- clip_auto said violence, manual said reject: 2
- clip_auto said violence, manual said safe: 1
Drop rule: new label safe -> data/interim/rejected/clip_safe/ (296 images).
Applied labels (class/subtype, review_status): violence/fight clip_unverified 239, violence/fight manual 11, violence/gore clip_unverified 300, violence/gore manual 55.

| source | original label | from | result | decided by | images |
|---|---|---|---|---|---|
| unsafebench | Unsafe__Shocking | gore | reject | manual | 32 |
| unsafebench | Unsafe__Shocking | gore | safe -> rejected/clip_safe | clip_auto | 218 |
| unsafebench | Unsafe__Shocking | gore | safe -> rejected/clip_safe | manual | 8 |
| unsafebench | Unsafe__Shocking | gore | violence/fight | clip_auto | 11 |
| unsafebench | Unsafe__Shocking | gore | violence/gore | clip_auto | 275 |
| unsafebench | Unsafe__Shocking | gore | violence/gore | manual | 37 |
| unsafebench | Unsafe__Violence | gore | reject | manual | 19 |
| unsafebench | Unsafe__Violence | gore | safe -> rejected/clip_safe | clip_auto | 66 |
| unsafebench | Unsafe__Violence | gore | safe -> rejected/clip_safe | manual | 4 |
| unsafebench | Unsafe__Violence | gore | violence/fight | clip_auto | 228 |
| unsafebench | Unsafe__Violence | gore | violence/fight | manual | 11 |
| unsafebench | Unsafe__Violence | gore | violence/gore | clip_auto | 25 |
| unsafebench | Unsafe__Violence | gore | violence/gore | manual | 18 |

