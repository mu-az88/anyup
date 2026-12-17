# T10_training — T15 Review Fixes: Bad-Batch Logging on Every GPU (C8, no hang) + Stale `REPO_BRANCH` (C9)

| Field | Value |
|---|---|
| Task ID | T10_training |
| Plan | P1_training Training pipeline (`plan.md`) |
| Branch | `fix/t15-review-fixes`, from `main` `9a13a37` (created locally by the assistant; Muaaz pushes and merges) |
| Status | done (2026-12-17; local tests only, Kaggle check skipped → S31); merged into `main` (`55ea74d`) |
| Depends on | T15 (Monzir, P2_optimization: the code being fixed); D-059 (Monzir assigned findings 1 and 3 of Muaaz's review to Muaaz) |
| Blocks | — (C8 turned out not to block the long run: no hang; C9 should be merged before the next notebook run) |

## Goal

Fix the two findings from the T15 code review that Monzir assigned to Muaaz (D-059): (1) a 2-GPU training run hangs when one GPU's whole batch fails to decode; (3) three notebooks still clone the merged `training_notebook` branch.

**Outcome (2026-12-17):** finding 1 was wrong: there is no hang (the test below shows it). What was real: bad chunks on GPU 1 were never printed or counted. T10 fixes that logging, keeps the test as proof, and fixes (3).

## Scope

- In scope: bad-chunk logging on every GPU in `anyup/data/training/crop_train.py` `run()` (changed from "the bad-batch skip", Q5), a new 2-process CPU test, `REPO_BRANCH` → `main` in `training/Train_3D_crop.ipynb`, `experiments/exp3_label_propagation.ipynb`, `experiments/exp3_vjepa_upsampling.ipynb`.
- Out of scope: other review findings (2, 4, 5, 6: done or not applicable, D-058 / D-059); the existing torchrun test (unchanged); `experiments/diagnostics/exp3_vjepa_diagnosis.ipynb` and `results/T15/…/notebook5611c98a83.ipynb` (saved run records, not re-runnable as is, D-055); `Train_3D_full.ipynb` (single process, no DDP).

## Findings (verified in code, `main` `9a13a37`)

- `crop_train.py:407-409` (line numbers at `d03152e`): when `collate_chunks` drops every chunk of a batch, `batch["video"] is None` and the loop `continue`s on that rank only. ~~The other rank runs forward / backward and blocks in DDP's gradient all-reduce; the process group times out and the run dies.~~ **Wrong (checked by the test, 2026-12-17):** the skipping rank takes its next batch at once and joins the same step's all-reduce. Every collective in `run()` (DDP backward, `_gather` at log / save, `_barrier`, validation sums) is keyed on `step`, which only counts processed batches, so the ranks stay paired; the skipping rank just uses one extra batch.
- Real gap: `say` prints on rank 0 only and `bad_chunks` counts rank 0 only, so bad chunks on rank 1 are invisible (also partly bad batches on rank 0 were never printed).
- A partly bad batch (1 of 2 chunks bad) is fine: DDP allows different batch sizes per rank.
- Epoch ends stay aligned: `DistributedSampler(drop_last=True)` + `DataLoader(drop_last=True)` give every rank the same number of batches, and a skipped batch still counts in `done_in_epoch`.
- `validate` has no collective inside its loop, so its own `continue` on a bad batch is safe.
- The three notebooks set `REPO_BRANCH = "training_notebook"`; that branch equals `main` today (`d03152e`) but is merged and no longer updated (D-059, issues v2 C9).

## Q&A (decisions agreed before implementation)

| # | Question | Answer |
|---|---|---|
| 1 | One task or two? | **One task, one branch** (Muaaz, 2026-12-17) |
| 2 | Who creates the branch? | **The assistant, locally from `main`** `9a13a37`; Muaaz pushes and merges (Muaaz, 2026-12-17) |
| 3 | How to test fix 1? (The existing torchrun test runs only on Linux; on this Windows PyTorch build torchrun fails on libuv even with `USE_LIBUV=0`, checked 2026-12-17.) | **A new 2-process CPU test without torchrun** (gloo, file store) that forces an all-bad batch on one rank; existing torchrun test unchanged (Muaaz, 2026-12-17) |
| 4 | Check on real GPUs (Kaggle smoke test, NCCL) before merging? | **No, local tests only** (Muaaz, 2026-12-17) → **S31** |
| 5 | (Asked during implementation, after the test passed on the old code.) Finding 1 was wrong; what should fix 1 do? | **Logging fix + keep the test** (Muaaz, 2026-12-17): no all-reduce; the GPU with bad chunks prints them; bad-chunk counts summed over GPUs at log points; tell Monzir C8 was a false alarm |

## Design

**Fix 1 (C8), as built (Q5):** no change to the skip; logging only.
- Every rank prints its own bad chunks when a batch has any (`log`, not the rank-0-only `say`): `[train] rank R step S: N bad chunk(s) (whole batch, skipped): [(name, start, error), …]`.
- At log points the per-rank `bad_chunks` counts are gathered with the existing `_gather` (no new collective) and shown as `bad chunks [r0, r1]` in the step line; TensorBoard gets `data/bad_chunks_all_ranks` (sum); `data/bad_chunks_rank0` is kept for older dashboards.
- Cost: one extra number in an existing gather every `log_every` steps. No GPU memory.

~~Original design (dropped, Q5): every rank tells the others whether its batch has any valid chunk; if any rank has none, all ranks skip the step together:~~

```python
def _all_ranks_ok(ok: bool, device, world) -> bool:
    """True if every rank has a valid batch. One 1-value all-reduce (MIN) per step; the tensor lives on
    `device` because NCCL only reduces GPU tensors."""
    if world == 1:
        return ok
    t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())
```

- Loop: `ok = batch["video"] is not None`; `if not _all_ranks_ok(ok, device, world): …; continue`.
- `step` is not incremented on a skip (as today on 1 GPU); `done_in_epoch` and `bad_chunks` are counted as today, so resume and epoch ends stay aligned.
- Log: the rank whose batch was bad prints its bad chunks with its rank number (today only rank 0 prints, so a bad batch on rank 1 is never shown); rank 0 also prints that the step was skipped on all ranks.
- 1 GPU: unchanged behaviour (no all-reduce).
- Cost: one 4-byte all-reduce per step (≈ 7.8 s per step today). No GPU memory cost.

**Fix 3 (C9).** In the three notebooks: `REPO_BRANCH = "main"   # base branch (T15 merged into main, D-059)`. The notebooks already fetch + check out an existing clone (CLAUDE.md branch rule), so nothing else changes.

## Steps

1. Write the new test first; confirm it **fails on today's code** (a hang turned into a short process-group timeout). **Result: it passed (no hang) → Q5.**
2. Implement fix 1 (logging, Q5); the new test passes, and its log checks fail on the old code; run the existing `test_crop_train.py` suite (the torchrun test is expected to fail on Windows only, as before).
3. Fix 3 in the three notebooks; check each notebook still parses as JSON and the edited cell compiles.
4. `docs/DECISIONS.md` entry; T15 log / issues v2 C8, C9 status (Monzir's files: a short status line only); this file's log.

## Tests / Regression Checks

- **New** `tests/test_crop_train.py::test_ddp_bad_batch_on_one_rank` (name as built): 2 processes started with `torch.multiprocessing` (gloo, `file://` store, process-group timeout ≈ 20 s), tiny teacher, the tiny synthetic videos, `num_workers=0`. In each child, the loader is wrapped so that **rank 1's 2nd batch** comes back with every chunk bad. Expect: both processes exit 0 within the timeout; both reach `stop_at_step` 4; the step-4 checkpoint exists; rank 1 used 5 training batches (4 steps + the skipped one); rank 1's log has `rank 1 … whole batch, skipped … forced by the test`; rank 0's step line shows `bad chunks [0, 2]`.
- **Before the fix:** the hang part passes (no hang exists); the log checks fail (rank 1 printed nothing).
- **Unchanged paths:** the other `test_crop_train.py` tests pass as before (1 GPU: no all-reduce).
- Notebooks: JSON loads; the Cell 1 source compiles (`compile()`, IPython `!` lines excluded).

## Done When

- New test passes here; its log checks fail on the old code.
- Existing `test_crop_train.py` results unchanged (except the Linux-only torchrun test, which fails here for libuv as before).
- The three notebooks clone `main`.
- DECISIONS entry written; this file's log, Task Index row and S31 up to date.

## Implementation Log

- 2026-12-17 — Task created after Muaaz's review of T15 (findings 1 and 3, assigned by Monzir in D-059). Q&A Q1–Q4 answered. Branch `fix/t15-review-fixes` created locally from `main` `9a13a37`; it also carries the uncommitted D-060 / T08 / T09 docs from `main` (not part of this task's commit unless Muaaz decides otherwise). Kaggle smoke test skipped → **S31**. Checked: the existing torchrun DDP test can't run here (libuv error, also with `USE_LIBUV=0`).
- 2026-12-17 — **Step 1: the new test passes on today's code: review finding 1 was wrong (no hang).** Added `tests/test_crop_train.py::test_ddp_bad_batch_on_one_rank` (2 processes, spawn, gloo, file store, 30 s process-group timeout; rank 1's 2nd training batch forced all-bad; even val split 2 videos). Result on unfixed `crop_train.py`: **1 passed in 52.9 s**; both ranks reached step 4, checkpoint written; rank 1 used **5** training batches for 4 steps. Why: the skipping rank does not wait, it takes its next batch at once and joins the same step's all-reduce; every collective in `run()` (DDP backward, `_gather` at log / save, `_barrier`, validation sums) is keyed on `step`, which only counts processed batches, so both ranks stay paired. The review assumed the skipping rank stops; it doesn't. **What is real:** a bad batch on rank ≠ 0 is invisible: `say` prints on rank 0 only, and `bad_chunks` (TensorBoard `data/bad_chunks_rank0`) counts rank 0 only. Implementation of fix 1 stopped; asked Muaaz how to proceed.
- 2026-12-17 — **Step 3 (fix 3, C9) done.** `REPO_BRANCH = "main"   # base branch (T15 merged into main, D-059)` in `training/Train_3D_crop.ipynb` (cell 1), `experiments/exp3_label_propagation.ipynb`, `experiments/exp3_vjepa_upsampling.ipynb` (1 line each, 3 files changed, 3+ / 3−). Checked: each notebook loads as JSON and the edited cell compiles (IPython `!` / `%` lines excluded); no `training_notebook` left in the three. Their clone logic (fetch + `checkout -B`) is unchanged.
- 2026-12-17 — **Q5 answered** (Muaaz): logging fix + keep the test; tell Monzir C8 was a false alarm. Design / Scope / Steps / Tests / Done When updated in place (old all-reduce design struck through).
- 2026-12-17 — **Step 2 (fix 1, logging) done.** `crop_train.py` (+11 / −7): every rank prints its own bad chunks (`log`), also for partly bad batches; `_gather` at log points carries `bad_chunks` too → step line `bad chunks [r0, r1]`, TensorBoard `data/bad_chunks_all_ranks`; `data/bad_chunks_rank0` kept; comment on the `continue` says why it is safe under DDP. Test tightened (5 batches on rank 1; rank 1 log line; rank 0 `bad chunks [0, 2]`). Results (Windows, CPU): new test **passed (15.3 s)**; on the old `crop_train.py` it **fails** at the rank-1 log check (15.5 s). `test_crop_train.py`: 7 passed, 1 failed = `test_ddp_two_processes_cpu` (torchrun / libuv, Linux-only, as before; its `peak GiB [0.0, 0.0]` check still matches the longer line). `test_crop_step.py` + `test_crop_report.py` + `test_clip_dataset.py`: 31 passed, 2 failed = the two `forkserver` tests (Linux-only, files untouched, as before).
- 2026-12-17 — **Close-out.** D-061 written; S31 reworded for the logging change; Task Index row updated; short status lines in Monzir's issues v2 (C8, C9) and T15 log. Left for Muaaz: push `fix/t15-review-fixes`, merge into `main`, tell Monzir that C8 was a false alarm. Not verified: the Kaggle / NCCL path (S31).
- 2026-12-17 — **Pushed and merged** at Muaaz's request ("you push the branch and merge"): `fix/t15-review-fixes` (`b20e5e8`) pushed; merged into `main` with `--no-ff` (`55ea74d`), `main` pushed. Branch kept (not deleted).
