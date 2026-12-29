# Training report: r1_lr4e-4

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2499 → last fifth 0.2424 (-3.0 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 74.1 %, inp 2.0 %, sc 0.2 %, temporal 23.7 %, tgm_mag 0.0 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.01 s vs 7.24 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2416 (-7.8 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2416; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -7.7 %, val clips -7.8 % |
| PASS | temporal loss better (val) | 0.4021 → 0.3722 (-7.4 %) |
| LOOK | not frozen, not flickering | change over time is 0.36× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.9 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0026 |
| PASS | every part of the model trained | image_encoder 19.9 %, query_encoder 20.0 %, key_encoder 16.9 %, key_features_encoder 15.2 %, aggregation 31.6 %, cross_decode 15.6 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2473 | 0.7541 | 0.3917 | 0.1721 | 0.4920 | 0.0122 | 0.0136 |
| 1000 | 0.2461 | 0.7553 | 0.3874 | 0.2026 | 0.4744 | 0.0119 | 0.0136 |
| 1500 | 0.2435 | 0.7578 | 0.3769 | 0.3677 | 0.4021 | 0.0109 | 0.0134 |
| 1750 | 0.2428 | 0.7586 | 0.3753 | 0.3548 | 0.4112 | 0.0110 | 0.0134 |
| 2250 | 0.2421 | 0.7593 | 0.3734 | 0.3641 | 0.4064 | 0.0110 | 0.0133 |
| 2500 | 0.2418 | 0.7596 | 0.3730 | 0.3678 | 0.4020 | 0.0109 | 0.0133 |
| 3000 | 0.2416 | 0.7598 | 0.3722 | 0.3618 | 0.4062 | 0.0109 | 0.0133 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
