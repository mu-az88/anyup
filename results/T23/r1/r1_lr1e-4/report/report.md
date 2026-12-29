# Training report: r1_lr1e-4

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2510 → last fifth 0.2455 (-2.2 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 73.6 %, inp 2.2 %, sc 0.2 %, temporal 23.9 %, tgm_mag 0.0 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.01 s vs 7.53 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2449 (-6.6 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2449; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -6.5 %, val clips -6.6 % |
| PASS | temporal loss better (val) | 0.4021 → 0.3873 (-3.7 %) |
| LOOK | not frozen, not flickering | change over time is 0.20× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.6 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0025 |
| PASS | every part of the model trained | image_encoder 8.7 %, query_encoder 8.2 %, key_encoder 6.8 %, key_features_encoder 7.0 %, aggregation 12.4 %, cross_decode 6.8 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2486 | 0.7528 | 0.3960 | 0.1171 | 0.5232 | 0.0126 | 0.0137 |
| 1000 | 0.2482 | 0.7533 | 0.3951 | 0.1296 | 0.5161 | 0.0125 | 0.0137 |
| 1500 | 0.2467 | 0.7547 | 0.3936 | 0.1461 | 0.5073 | 0.0124 | 0.0137 |
| 1750 | 0.2462 | 0.7552 | 0.3927 | 0.1521 | 0.5037 | 0.0123 | 0.0136 |
| 2250 | 0.2459 | 0.7555 | 0.3908 | 0.1723 | 0.4924 | 0.0122 | 0.0136 |
| 2500 | 0.2454 | 0.7560 | 0.3902 | 0.1809 | 0.4878 | 0.0121 | 0.0136 |
| 3000 | 0.2449 | 0.7565 | 0.3873 | 0.1986 | 0.4781 | 0.0119 | 0.0136 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
