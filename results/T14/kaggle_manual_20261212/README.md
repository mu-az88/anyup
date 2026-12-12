# T14 run 4: what fits on a Kaggle T4 (crop-as-target, AnyUp 2D resolutions)

Run by hand in the Kaggle editor, 2 × Tesla T4 (14.56 GiB each), commit `1d9a59a`, bf16 autocast, teacher VideoMAE-base at 224 (sdpa).
Files: `sweep_results.csv` (all 501 configs), `table_chosen.csv` (first fitting rung per method / sc / T), `table_upgrades.csv`, `ddp_results.csv`, `summary.json` (environment + config).

## Chosen for the next (check) training run: T = 4, gradient checkpointing (D-047)

## Options that keep every AnyUp 2D resolution (view 448, crops 224 → 14², output 28², guide 224, self-consistency at 224²)

One GPU, sc = feat (sc = guide is within 5 %). Time per step includes all K crops.

| T | method | clips/GPU (batch) | K | s/step | peak GiB | frames/s/GPU |
|---|---|---|---|---|---|---|
| 2 | ckpt (exact AnyUp 2D) | 4 | 4 | 10.50 | 7.6 | 0.76 |
| 2 | normal | 2 | 4 | 4.64 | 12.9 | 0.86 |
| **4** | **ckpt (chosen)** | **2** | **4** | **8.33** | **8.5** | **0.96** |
| 4 | normal | 1 | 2 | 3.57 | 13.5 | 1.12 |

T = 8 and 16 do not fit at these resolutions (every batch/K rung OOMs, ckpt included).

## If the resolution is lowered (to change our mind later)

| T | method | batch | K | sc | guide | s/step | peak GiB | frames/s/GPU |
|---|---|---|---|---|---|---|---|---|
| 8 | ckpt | 2 | 4 | 112 | 224 | 12.88 | 10.5 | 1.24 |
| 16 | ckpt | 1 | 4 | 56 | 224 | 11.85 | 9.2 | 1.35 |
| 8 | normal | 1 | 4 | 28 | 224 | 3.55 | 11.2 | 2.26 |
| 16 | normal | 1 | 4 | 28 | 112 | 2.99 | 8.2 | 5.35 |

## Other findings

- 2-GPU DDP (only normal T = 8 / 16 measured): step time +3–5 % vs one GPU, same memory per GPU, total ≈ 1.9×. Not measured for ckpt T = 4 (S25).
- Upgrades: r3 / r4 ≈ free with ckpt (≤ 1.7 GiB more, same time); guide 448 and teacher 448 OOM in every config.
- teacher on GPU 1: same speed, ≤ 0.5 GiB saved. Offload to GPU 1: 1.5–2× slower than normal, fewer clips/s than ckpt. CPU offload: no data (S25).
- Time split, normal T = 2 batch 2 (4.64 s): teacher 1.82 s, backward 1.64 s, sc pass 0.55 s.
