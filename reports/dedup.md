# dedup report

phash 64-bit, near duplicate = Hamming distance <= 5; max 4 near-identical frames per group.

Near pairs found: 508 (by distance: {0: 23, 2: 204, 4: 281}).

| class | label_conflict | dup | dup_in_group | kept | total |
|---|---|---|---|---|---|
| safe | 0 | 39 | 0 | 38179 | 38218 |
| nudity | 0 | 0 | 0 | 25901 | 25901 |
| violence | 0 | 0 | 0 | 3572 | 3572 |
| gore | 0 | 0 | 0 | 952 | 952 |
| **total** | 0 | 39 | 0 | 68604 | 68643 |

| source | label_conflict | dup | dup_in_group | kept |
|---|---|---|---|---|
| adult_content | 0 | 0 | 0 | 17960 |
| nsfw_detect | 0 | 0 | 0 | 27372 |
| own | 0 | 39 | 0 | 1648 |
| rico | 0 | 0 | 0 | 7526 |
| rlvs | 0 | 0 | 0 | 7071 |
| unsafebench | 0 | 0 | 0 | 7027 |

## Label conflicts: 0 pairs, 0 images moved


metadata.csv: 68643 rows before, 68604 after.
