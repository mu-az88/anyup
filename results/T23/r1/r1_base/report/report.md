# Training report: r1_base

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.2501 → last fifth 0.2431 (-2.8 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 74.1 %, inp 2.0 %, sc 0.2 %, temporal 23.7 %, tgm_mag 0.0 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.01 s vs 7.70 s per step |
| PASS | better than before training (val) | rec 0.2621 → 0.2421 (-7.6 %); 100 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.2725, trained 0.2421; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -7.5 %, val clips -7.6 % |
| PASS | temporal loss better (val) | 0.4021 → 0.3741 (-6.9 %) |
| LOOK | not frozen, not flickering | change over time is 0.36× the teacher's (before training 0.09×) |
| PASS | uses the image | rec is +9.8 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0018 → 0.0026 |
| PASS | every part of the model trained | image_encoder 14.3 %, query_encoder 13.3 %, key_encoder 11.2 %, key_features_encoder 9.9 %, aggregation 19.2 %, cross_decode 10.3 % |

Means over the val clips:

| model | rec | cos | tmp | motion | tgm_mag | tgm_abs | tgm_signed |
|---|---|---|---|---|---|---|---|
| bilinear | 0.2725 | 0.7291 | 0.4780 | 0.7747 | 0.2072 | 0.0104 | 0.0152 |
| init | 0.2621 | 0.7394 | 0.4021 | 0.0902 | 0.5381 | 0.0128 | 0.0138 |
| 750 | 0.2477 | 0.7537 | 0.3947 | 0.1362 | 0.5128 | 0.0125 | 0.0137 |
| 1000 | 0.2472 | 0.7542 | 0.3928 | 0.1595 | 0.4998 | 0.0123 | 0.0136 |
| 1500 | 0.2458 | 0.7557 | 0.3890 | 0.1934 | 0.4814 | 0.0120 | 0.0136 |
| 1750 | 0.2451 | 0.7563 | 0.3866 | 0.2106 | 0.4707 | 0.0118 | 0.0135 |
| 2250 | 0.2430 | 0.7584 | 0.3776 | 0.3428 | 0.4128 | 0.0111 | 0.0134 |
| 2500 | 0.2426 | 0.7588 | 0.3765 | 0.3372 | 0.4180 | 0.0111 | 0.0134 |
| 3000 | 0.2421 | 0.7593 | 0.3741 | 0.3579 | 0.4094 | 0.0110 | 0.0133 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
