# Training report: t15_check_01

**WORKING: keep this setup; look at: every loss term matters (≥ 1 %), not frozen, not flickering, robust to image changes**

| | check | result |
|---|---|---|
| PASS | run finished | about 3000 of 3000 steps in the log |
| PASS | no NaN / infinite values | 0 bad steps |
| PASS | train rec goes down | first fifth 0.1164 → last fifth 0.1123 (-3.5 %) |
| PASS | gradients rarely clipped | 0 % of steps clipped |
| LOOK | every loss term matters (≥ 1 %) | rec 73.8 %, inp 2.0 %, sc 0.1 %, temporal 24.1 %; almost no effect: ['sc'] |
| PASS | not waiting for data | mean wait 0.01 s vs 7.77 s per step |
| PASS | better than before training (val) | rec 0.1183 → 0.1100 (-7.1 %); 99 % of clips improved |
| PASS | better than bilinear (val) | rec bilinear 0.1286, trained 0.1100; 100 % of clips |
| PASS | no late damage (val) | best at step 3000, last is +0.0 % from it; flat at the end |
| PASS | no overfitting | rec change: train clips -8.2 %, val clips -7.1 % |
| PASS | temporal loss better (val) | 0.1889 → 0.1673 (-11.4 %) |
| LOOK | not frozen, not flickering | change over time is 0.37× the teacher's (before training 0.06×) |
| PASS | uses the image | rec is +12.7 % with another video's frames |
| LOOK | robust to image changes | output change under colour / blur / JPEG: 0.0005 → 0.0006 |
| PASS | every part of the model trained | image_encoder 12.7 %, query_encoder 13.6 %, key_encoder 10.9 %, key_features_encoder 9.1 %, aggregation 23.6 %, cross_decode 11.9 % |

Means over the val clips:

| model | rec | cos | tmp | motion |
|---|---|---|---|---|
| bilinear | 0.1286 | 0.8718 | 0.2257 | 0.7957 |
| init | 0.1183 | 0.8820 | 0.1889 | 0.0621 |
| 750 | 0.1129 | 0.8874 | 0.1813 | 0.1569 |
| 1000 | 0.1112 | 0.8891 | 0.1705 | 0.3630 |
| 1500 | 0.1107 | 0.8896 | 0.1687 | 0.3685 |
| 1750 | 0.1105 | 0.8898 | 0.1683 | 0.3721 |
| 2250 | 0.1103 | 0.8900 | 0.1678 | 0.3632 |
| 2500 | 0.1101 | 0.8901 | 0.1680 | 0.3922 |
| 3000 | 0.1100 | 0.8903 | 0.1673 | 0.3707 |

Limits are rules of thumb. FAIL = stop and find out why; LOOK = check the graph before deciding.
