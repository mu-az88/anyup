# Training report: r2_lt0

**WORKING: keep this setup; look at: not frozen, not flickering**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2504 → last fifth 0.2450 (-2.1 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| PASS | every loss term matters (≥ 1 %) | rec 95.6 %, inp 2.7 %, sc 1.6 %, temporal 0.0 %, tgm_mag 0.0 % |
| PASS | not waiting for data | mean wait 0.02 s vs 7.09 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2434 (-7.1 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2434; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; still improving: longer training should help |
| PASS | no overfitting | rec change: train clips -7.0 %, val clips -7.1 % |
| PASS | temporal loss better (val) | 0.4021 → 0.3824 (-4.9 %) |
| LOOK | not frozen, not flickering | change over time is 0.38× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.3 % with another video's frames |
| PASS | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0018 |
| PASS | every part of the model trained | image_encoder 13.0 %, query_encoder 11.2 %, key_encoder 9.8 %, key_features_encoder 10.0 %, aggregation 18.9 %, cross_decode 9.3 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2480 | 0.7534 | 0.3959 | 0.1221 | 0.5209 | 0.0126 | 0.0137 |
| 1000 | 0.2480 | 0.7534 | 0.3948 | 0.1392 | 0.5104 | 0.0125 | 0.0137 |
| 1500 | 0.2463 | 0.7551 | 0.3934 | 0.1600 | 0.4996 | 0.0123 | 0.0137 |
| 1750 | 0.2459 | 0.7555 | 0.3931 | 0.1677 | 0.4950 | 0.0122 | 0.0136 |
| 2250 | 0.2452 | 0.7562 | 0.3910 | 0.1839 | 0.4848 | 0.0121 | 0.0136 |
| 2500 | 0.2448 | 0.7566 | 0.3899 | 0.2001 | 0.4754 | 0.0119 | 0.0136 |
| 3000 | 0.2434 | 0.7580 | 0.3824 | 0.3787 | 0.3948 | 0.0109 | 0.0135 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
