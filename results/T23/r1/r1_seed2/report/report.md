# Training report: r1_seed2

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2510 → last fifth 0.2421 (-3.5 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 74.5 %, inp 2.0 %, sc 0.2 %, temporal 23.3 %, tgm_mag 0.0 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.01 s vs 7.26 s per step |
| PASS | better than before training (val) | rec 0.2628 → 0.2431 (-7.5 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2731, trained 0.2431; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -7.5 %, val clips -7.5 % |
| PASS | temporal loss better (val) | 0.4019 → 0.3739 (-7.0 %) |
| LOOK | not frozen, not flickering | change over time is 33669.58× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.6 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0022 |
| PASS | every part of the model trained | image_encoder 14.0 %, query_encoder 13.5 %, key_encoder 11.1 %, key_features_encoder 9.9 %, aggregation 19.2 %, cross_decode 10.2 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2731 | 0.7285 | 0.4776 | 42241.7458 | 0.2059 | 0.0104 | 0.0152 |
| init | 0.2628 | 0.7387 | 0.4019 | 0.0908 | 0.5377 | 0.0128 | 0.0138 |
| 750 | 0.2485 | 0.7529 | 0.3945 | 8962.6448 | 0.5094 | 0.0124 | 0.0137 |
| 1000 | 0.2475 | 0.7539 | 0.3923 | 11921.2781 | 0.4977 | 0.0122 | 0.0136 |
| 1500 | 0.2463 | 0.7551 | 0.3884 | 12506.8846 | 0.4803 | 0.0120 | 0.0136 |
| 1750 | 0.2459 | 0.7555 | 0.3815 | 18958.4567 | 0.4449 | 0.0114 | 0.0134 |
| 2250 | 0.2437 | 0.7577 | 0.3764 | 34721.7332 | 0.4121 | 0.0110 | 0.0134 |
| 2500 | 0.2435 | 0.7579 | 0.3749 | 36929.0064 | 0.4204 | 0.0111 | 0.0133 |
| 3000 | 0.2431 | 0.7582 | 0.3739 | 33669.5769 | 0.4061 | 0.0110 | 0.0133 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
