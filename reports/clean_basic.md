# clean_basic report

Rules: PIL verify, RGB conversion, short side >= 128 px, grayscale std >= 5.0. Kept files re-saved as RGB JPEG q=92, long side <= 512 px.

| class | verify_failed | not_rgb | too_small | single_colour | missing | keep | reencode (convert) | reencode (resize) | total |
|---|---|---|---|---|---|---|---|---|---|
| safe | 0 | 0 | 0 | 0 | 0 | 38179 | 0 | 0 | 38179 |
| nudity | 0 | 0 | 0 | 0 | 0 | 25901 | 0 | 0 | 25901 |
| violence | 0 | 0 | 0 | 0 | 0 | 4181 | 1 | 152 | 4334 |
| **total** | 0 | 0 | 0 | 0 | 0 | 68261 | 1 | 152 | 68414 |

Rejected per source:

- none

metadata.csv: 68414 rows before, 68414 after (this run).

## All runs: files in data/interim/rejected/

| class | verify_failed | not_rgb | too_small | single_colour | total |
|---|---|---|---|---|---|
| safe | 0 | 0 | 825 | 17 | 842 |
| nudity | 0 | 3 | 263 | 3 | 269 |
| gore | 0 | 0 | 33 | 0 | 33 |
| **total** | 0 | 3 | 1121 | 20 | 1144 |
