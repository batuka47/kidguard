# Dataset statistics

From `data/metadata.csv`: 68257 images, 63152 groups, 0 rows with a missing file. Splits assigned: 68257 of 68257.

## Images and groups per class

| class | images | share | groups | images per group |
|---|---|---|---|---|
| safe | 38179 | 55.9% | 35654 | 1.07 |
| nudity | 25901 | 37.9% | 25901 | 1.00 |
| violence | 4177 | 6.1% | 1597 | 2.62 |

## Images per source

| source | images |
|---|---|
| adult_content | 17960 |
| nsfw_detect | 27372 |
| own | 1648 |
| rico | 7526 |
| rlvs | 7071 |
| unsafebench | 6680 |
| **total** | 68257 |

## Class x source

| class | adult_content | nsfw_detect | own | rico | rlvs | unsafebench | total |
|---|---|---|---|---|---|---|---|
| safe | 9054 | 11031 | 1648 | 7526 | 3499 | 5421 | 38179 |
| nudity | 8906 | 16341 | 0 | 0 | 0 | 654 | 25901 |
| violence | 0 | 0 | 0 | 0 | 3572 | 605 | 4177 |
| **total** | 17960 | 27372 | 1648 | 7526 | 7071 | 6680 | 68257 |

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
| safe | own:animated hard safe | 74 |
| nudity | adult_content:2 | 8906 |
| nudity | nsfw_detect:porn | 5539 |
| nudity | nsfw_detect:hentai | 5404 |
| nudity | nsfw_detect:sexy | 5398 |
| nudity | unsafebench:Unsafe__Sexual | 654 |
| violence | rlvs:Violence | 3572 |
| violence | unsafebench:Unsafe__Shocking | 323 |
| violence | unsafebench:Unsafe__Violence | 282 |

## Violence by subtype x review status

| subtype | clip_unverified | dataset label | manual | total |
|---|---|---|---|---|
| fight | 239 | 3572 | 11 | 3822 |
| gore | 300 | 0 | 55 | 355 |
| **total** | 539 | 3572 | 66 | 4177 |

## Violence by subtype x source

| subtype | rlvs | unsafebench | total |
|---|---|---|---|
| fight | 3572 | 250 | 3822 |
| gore | 0 | 355 | 355 |
| **total** | 3572 | 605 | 4177 |

## Own screenshots per subcat

| source | subcat | collector | label | images | test | train | val |
|---|---|---|---|---|---|---|---|
| own | animated hard safe | - | safe | 74 | 8 | 59 | 7 |
| own | chat_social | - | safe | 292 | 29 | 234 | 29 |
| own | games | - | safe | 407 | 42 | 323 | 42 |
| own | hard_safe | - | safe | 246 | 26 | 196 | 24 |
| own | home_settings | - | safe | 100 | 10 | 80 | 10 |
| own | school_apps | - | safe | 120 | 11 | 98 | 11 |
| own | video_apps | - | safe | 409 | 42 | 326 | 41 |
