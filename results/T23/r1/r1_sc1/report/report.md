# Training report: r1_sc1

**WORKING: keep this setup; look at: not frozen, not flickering**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2504 → last fifth 0.2439 (-2.6 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| PASS | every loss term matters (≥ 1 %) | rec 73.4 %, inp 2.0 %, sc 1.1 %, temporal 23.5 %, tgm_mag 0.0 % |
| PASS | not waiting for data | mean wait 0.01 s vs 7.51 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2428 (-7.4 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2428; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -7.3 %, val clips -7.4 % |
| PASS | temporal loss better (val) | 0.4021 → 0.3743 (-6.9 %) |
| LOOK | not frozen, not flickering | change over time is 0.34× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.3 % with another video's frames |
| PASS | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0017 |
| PASS | every part of the model trained | image_encoder 13.0 %, query_encoder 12.7 %, key_encoder 10.5 %, key_features_encoder 9.8 %, aggregation 19.3 %, cross_decode 10.1 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2480 | 0.7534 | 0.3955 | 0.1251 | 0.5194 | 0.0126 | 0.0137 |
| 1000 | 0.2477 | 0.7537 | 0.3939 | 0.1422 | 0.5094 | 0.0124 | 0.0137 |
| 1500 | 0.2463 | 0.7551 | 0.3908 | 0.1723 | 0.4941 | 0.0122 | 0.0136 |
| 1750 | 0.2457 | 0.7557 | 0.3887 | 0.1854 | 0.4859 | 0.0120 | 0.0136 |
| 2250 | 0.2436 | 0.7578 | 0.3773 | 0.3382 | 0.4140 | 0.0110 | 0.0134 |
| 2500 | 0.2431 | 0.7583 | 0.3760 | 0.3285 | 0.4186 | 0.0111 | 0.0134 |
| 3000 | 0.2428 | 0.7586 | 0.3743 | 0.3382 | 0.4159 | 0.0110 | 0.0133 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
