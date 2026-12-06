# Holdout leak check

Holdout: prototype/test_images (251 images) vs metadata.csv (68414 images).

Pairs at distance <= 8: 5 (by distance: {4: 1, 8: 4}); <= 5: 1.

Rejected (sources own_violence, distance <= 8): 0 images moved to `data/interim/rejected/holdout_leak/` and removed from metadata.csv.

| holdout image | metadata image | label | source | subcat | distance | action |
|---|---|---|---|---|---|---|
| `prototype/test_images/safe/IMG_4905.PNG` | `own_IMG_5364.jpg` | safe | own | hard_safe | 4 | - |
| `prototype/test_images/safe/IMG_4763.PNG` | `adult_content_train1_22.jpg` | safe | adult_content | - | 8 | - |
| `prototype/test_images/safe/IMG_4779.PNG` | `unsafebench_test_00478.jpg` | safe | unsafebench | - | 8 | - |
| `prototype/test_images/safe/IMG_4804.PNG` | `rico_19972.jpg` | safe | rico | - | 8 | - |
| `prototype/test_images/safe/IMG_4924.PNG` | `own_6915ffbe-f638-4a2e-8ca2-a2d0f74fec12.jpg` | safe | own | video_apps | 8 | - |
