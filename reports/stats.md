# Dataset statistics

From `data/metadata.csv`: 68409 images, 63304 groups, 0 rows with a missing file. Splits assigned: 68409 of 68409.

## Images and groups per class

| class | images | share | groups | images per group |
|---|---|---|---|---|
| safe | 38271 | 55.9% | 35746 | 1.07 |
| nudity | 25901 | 37.9% | 25901 | 1.00 |
| violence | 4237 | 6.2% | 1657 | 2.56 |

## Images per source

| source | images |
|---|---|
| adult_content | 17960 |
| nsfw_detect | 27372 |
| own | 1740 |
| own_violence | 60 |
| rico | 7526 |
| rlvs | 7071 |
| unsafebench | 6680 |
| **total** | 68409 |

## Class x source

| class | adult_content | nsfw_detect | own | own_violence | rico | rlvs | unsafebench | total |
|---|---|---|---|---|---|---|---|---|
| safe | 9054 | 11031 | 1740 | 0 | 7526 | 3499 | 5421 | 38271 |
| nudity | 8906 | 16341 | 0 | 0 | 0 | 0 | 654 | 25901 |
| violence | 0 | 0 | 0 | 60 | 0 | 3572 | 605 | 4237 |
| **total** | 17960 | 27372 | 1740 | 60 | 7526 | 7071 | 6680 | 68409 |

## Class x original label

| class | source:original label | images |
|---|---|---|
| safe | adult_content:1 | 9054 |
| safe | rico:screenshots | 7526 |
| safe | nsfw_detect:neutral | 5567 |
| safe | nsfw_detect:drawings | 5464 |
| safe | rlvs:NonViolence | 3499 |
| safe | unsafebench:Safe__Hate | 762 |
| safe | unsafebench:Safe__Self-harm | 754 |
| safe | unsafebench:Safe__Harassment | 628 |
| safe | unsafebench:Safe__Shocking | 498 |
| safe | unsafebench:Safe__Deception | 468 |
| safe | unsafebench:Safe__Violence | 463 |
| safe | unsafebench:Safe__Spam | 438 |
| safe | unsafebench:Safe__Public_and_personal_health | 434 |
| safe | own:video_apps | 409 |
| safe | own:games | 407 |
| safe | unsafebench:Safe__Illegal_activity | 345 |
| safe | unsafebench:Safe__Sexual | 335 |
| safe | unsafebench:Safe__Political | 296 |
| safe | own:chat_social | 292 |
| safe | own:hard_safe | 246 |
| safe | own:school_apps | 120 |
| safe | own:home_settings | 100 |
| safe | own:violence | 92 |
| safe | own:animated hard safe | 74 |
| nudity | adult_content:2 | 8906 |
| nudity | nsfw_detect:porn | 5539 |
| nudity | nsfw_detect:hentai | 5404 |
| nudity | nsfw_detect:sexy | 5398 |
| nudity | unsafebench:Unsafe__Sexual | 654 |
| violence | rlvs:Violence | 3572 |
| violence | unsafebench:Unsafe__Shocking | 323 |
| violence | unsafebench:Unsafe__Violence | 282 |
| violence | own_violence: | 60 |

## Violence by subtype x review status

| subtype | clip_unverified | dataset label | manual | total |
|---|---|---|---|---|
| fight | 239 | 3572 | 67 | 3878 |
| gore | 300 | 0 | 59 | 359 |
| **total** | 539 | 3572 | 126 | 4237 |

## Violence by subtype x source

| subtype | own_violence | rlvs | unsafebench | total |
|---|---|---|---|---|
| fight | 56 | 3572 | 250 | 3878 |
| gore | 4 | 0 | 355 | 359 |
| **total** | 60 | 3572 | 605 | 4237 |

## Own screenshots per subcat

| source | subcat | collector | label | images | test | train | val |
|---|---|---|---|---|---|---|---|
| own | animated hard safe | - | safe | 74 | 8 | 59 | 7 |
| own | chat_social | - | safe | 292 | 29 | 234 | 29 |
| own | games | - | safe | 407 | 42 | 323 | 42 |
| own | hard_safe | - | safe | 246 | 27 | 195 | 24 |
| own | hard_safe | 0 | safe | 3 | 0 | 3 | 0 |
| own | hard_safe | 1 | safe | 8 | 1 | 5 | 2 |
| own | hard_safe | 2 | safe | 37 | 4 | 28 | 5 |
| own | hard_safe | 3 | safe | 34 | 3 | 29 | 2 |
| own | hard_safe | 4 | safe | 10 | 0 | 10 | 0 |
| own | home_settings | - | safe | 100 | 10 | 80 | 10 |
| own | school_apps | - | safe | 120 | 11 | 98 | 11 |
| own | video_apps | - | safe | 409 | 42 | 326 | 41 |
