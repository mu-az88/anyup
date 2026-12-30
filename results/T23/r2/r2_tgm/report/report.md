# Training report: r2_tgm

**WORKING: keep this setup; look at: not frozen, not flickering**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2503 → last fifth 0.2464 (-1.6 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| PASS | every loss term matters (≥ 1 %) | rec 76.1 %, inp 1.6 %, sc 1.2 %, temporal 13.1 %, tgm_mag 7.9 % |
| PASS | not waiting for data | mean wait 0.01 s vs 7.23 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2443 (-6.8 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2443; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -6.7 %, val clips -6.8 % |
| PASS | temporal loss better (val) | 0.4021 → 0.4010 (-0.3 %) |
| LOOK | not frozen, not flickering | change over time is 0.61× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +8.9 % with another video's frames |
| PASS | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0017 |
| PASS | every part of the model trained | image_encoder 13.9 %, query_encoder 14.2 %, key_encoder 11.1 %, key_features_encoder 9.8 %, aggregation 19.6 %, cross_decode 10.6 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2478 | 0.7536 | 0.3950 | 0.2302 | 0.4663 | 0.0118 | 0.0137 |
| 1000 | 0.2485 | 0.7530 | 0.4038 | 0.5091 | 0.3144 | 0.0104 | 0.0139 |
| 1500 | 0.2467 | 0.7547 | 0.4079 | 0.6165 | 0.2700 | 0.0101 | 0.0140 |
| 1750 | 0.2461 | 0.7553 | 0.4075 | 0.6169 | 0.2699 | 0.0102 | 0.0140 |
| 2250 | 0.2451 | 0.7563 | 0.4045 | 0.6157 | 0.2704 | 0.0101 | 0.0140 |
| 2500 | 0.2448 | 0.7566 | 0.4039 | 0.6112 | 0.2715 | 0.0101 | 0.0139 |
| 3000 | 0.2443 | 0.7571 | 0.4010 | 0.6063 | 0.2752 | 0.0101 | 0.0139 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
