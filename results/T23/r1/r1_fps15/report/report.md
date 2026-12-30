# Training report: r1_fps15

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2515 → last fifth 0.2428 (-3.4 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 71.9 %, inp 1.9 %, sc 0.2 %, temporal 26.0 %, tgm_mag 0.0 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.04 s vs 7.26 s per step |
| PASS | better than before training (val) | rec 0.2577 → 0.2375 (-7.8 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2668, trained 0.2375; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -7.4 %, val clips -7.8 % |
| PASS | temporal loss better (val) | 0.4573 → 0.4232 (-7.5 %) |
| LOOK | not frozen, not flickering | change over time is 0.38× the teacher's (before training 0.14×) |
| PASS | uses the image | rec is +10.9 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0019 → 0.0023 |
| PASS | every part of the model trained | image_encoder 14.3 %, query_encoder 13.6 %, key_encoder 11.5 %, key_features_encoder 9.8 %, aggregation 19.4 %, cross_decode 10.6 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2668 | 0.7348 | 0.5313 | 0.7519 | 0.2159 | 0.0111 | 0.0161 |
| init | 0.2577 | 0.7438 | 0.4573 | 0.1416 | 0.5490 | 0.0135 | 0.0148 |
| 750 | 0.2429 | 0.7586 | 0.4438 | 0.2085 | 0.5037 | 0.0130 | 0.0146 |
| 1000 | 0.2422 | 0.7592 | 0.4418 | 0.2196 | 0.4970 | 0.0128 | 0.0146 |
| 1500 | 0.2405 | 0.7609 | 0.4354 | 0.2759 | 0.4610 | 0.0124 | 0.0145 |
| 1750 | 0.2396 | 0.7619 | 0.4286 | 0.3448 | 0.4290 | 0.0119 | 0.0144 |
| 2250 | 0.2384 | 0.7630 | 0.4245 | 0.3737 | 0.4172 | 0.0117 | 0.0143 |
| 2500 | 0.2378 | 0.7636 | 0.4241 | 0.3871 | 0.4068 | 0.0116 | 0.0143 |
| 3000 | 0.2375 | 0.7639 | 0.4232 | 0.3813 | 0.4126 | 0.0117 | 0.0143 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
