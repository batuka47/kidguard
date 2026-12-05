# clean_basic report

Rules: PIL verify, RGB conversion, short side >= 128 px, grayscale std >= 5.0. Kept files re-saved as RGB JPEG q=92, long side <= 512 px.

| class | verify_failed | not_rgb | too_small | single_colour | missing | keep | reencode (convert) | reencode (resize) | total |
|---|---|---|---|---|---|---|---|---|---|
| safe | 0 | 0 | 0 | 0 | 0 | 36531 | 0 | 1687 | 38218 |
| nudity | 0 | 0 | 0 | 0 | 0 | 25901 | 0 | 0 | 25901 |
| violence | 0 | 0 | 0 | 0 | 0 | 3572 | 0 | 0 | 3572 |
| gore | 0 | 0 | 0 | 0 | 0 | 952 | 0 | 0 | 952 |
| **total** | 0 | 0 | 0 | 0 | 0 | 66956 | 0 | 1687 | 68643 |

Rejected per source:

- none

metadata.csv: 68643 rows before, 68643 after (this run).

## All runs: files in data/interim/rejected/

| class | verify_failed | not_rgb | too_small | single_colour | total |
|---|---|---|---|---|---|
| safe | 0 | 0 | 825 | 17 | 842 |
| nudity | 0 | 3 | 263 | 3 | 269 |
| gore | 0 | 0 | 33 | 0 | 33 |
| **total** | 0 | 3 | 1121 | 20 | 1144 |
