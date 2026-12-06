# dedup report

phash 64-bit, near duplicate = Hamming distance <= 5; max 4 near-identical frames per group.

Near pairs found: 464 (by distance: {2: 195, 4: 269}).

| class | label_conflict | dup | dup_in_group | kept | total |
|---|---|---|---|---|---|
| safe | 0 | 0 | 0 | 38179 | 38179 |
| nudity | 0 | 0 | 0 | 25901 | 25901 |
| violence | 0 | 0 | 0 | 4334 | 4334 |
| **total** | 0 | 0 | 0 | 68414 | 68414 |

| source | label_conflict | dup | dup_in_group | kept |
|---|---|---|---|---|
| adult_content | 0 | 0 | 0 | 17960 |
| nsfw_detect | 0 | 0 | 0 | 27372 |
| own | 0 | 0 | 0 | 1648 |
| own_violence | 0 | 0 | 0 | 157 |
| rico | 0 | 0 | 0 | 7526 |
| rlvs | 0 | 0 | 0 | 7071 |
| unsafebench | 0 | 0 | 0 | 6680 |

## Label conflicts: 0 pairs, 0 images moved


metadata.csv: 68414 rows before, 68414 after.
