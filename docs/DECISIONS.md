# Decisions & Modifications Log

One entry per modification, newest last. Before adding an entry, check earlier ones for anything it overrides or contradicts, and note it under **Affects**.

From D-009 on, this log is used together with the task files in `docs/plan/<plan>/TNN_*.md` and `docs/skipped_and_future_concerns.md`. A task file holds that task's Q&A and Implementation Log. This file holds the decision record across tasks and branches. Entries name their task ID in **Where** when they belong to a task.

<!--
Entry format:

## D-NNN — Short title
- **Date:** YYYY-MM-DD
- **Branch:** branch name
- **Decision:** what was changed and why
- **Where:** file(s) / function(s) / cell(s)
- **Affects:** earlier decisions or code it overrides, interacts with, or depends on
-->

## D-001 — Teacher clips use a configurable frame stride, default 4
- **Date:** 2026-10-28
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** The teacher's 16-frame clip is sampled at `cfg.frame_stride` (default 4, matching VideoMAE-base pretraining) instead of consecutive frames. Short videos fall back to the largest stride that fits, then pad with the last frame. Consecutive frames gave the teacher about 4× less motion than it was pretrained on. Exp 2's linspace sampling was rejected because its spacing varies from video to video.
- **Where:** `sample_clip_indices` / `assemble_clip` in `anyup/data/training/teacher.py`, `UCF101TopNDataset._sample_frames` / `build_loader` (notebook cell 9), `TrainConfig.frame_stride` (cell 3). Implemented in D-006; plan: `docs/plan/P1_training_pipeline/teacher_16frame_plan.md`.
- **Affects:** Changes what every training clip contains, so runs before this are not comparable to runs after it. Exp 2 still samples with linspace, so a smaller train/eval sampling mismatch remains (see the plan's Follow-ups).

## D-002 — Student T gap is documented, not fixed
- **Date:** 2026-10-28
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Keep the curriculum at T = 2→4→8 (at most 4 tubelets), even though Exp 2 runs the student on 8 tubelets. Adding a T=16 stage was deferred to keep the teacher fix small; it needs about A100-class VRAM.
- **Where:** `cfg.t_schedule` (notebook cell 3), unchanged; recorded under Follow-ups in `docs/plan/P1_training_pipeline/teacher_16frame_plan.md`.
- **Affects:** Exp 2 results still include extrapolation to a temporal length the student never trained on. Revisit when evaluating the teacher fix.

## D-003 — Temporal-loss fix goes on its own branch, after the teacher fix
- **Date:** 2026-10-28
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Implement `docs/plan/P1_training_pipeline/T01_training_temporal_dynamics_loss.md` on `fix/temporal-dynamics-loss`, branched from `3Dconv` after `fix/teacher-full-16frame-clips` is merged into it. Both plans edit the same training-step code, and keeping them separate lets each change be evaluated on its own.
- **Where:** branch workflow only; no code.
- **Affects:** The temporal-loss plan assumes `gt_feats` / `T_tok` come from the teacher fix's window slicing.

## D-004 — Plan clarifications before execution
- **Date:** 2026-10-29
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Five changes after reviewing the plans against the code: (1) the loader skips frame indices that were never decoded and pads instead, so a short video doesn't silently become an all-zero clip through the catch-all `except`; (2) validation explicitly slices frames and teacher features with `take_window` on the fixed centered window, and the validation pass is timed; (3) the temporal plan's λ tuning at step ≈ 10000 happens after merging and isn't a "Done when" condition; (4) the teacher plan must update D-001's "Not implemented yet"; (5) the training-step snippet keeps the `torch.no_grad()` around `sample_tube_crop`.
- **Where:** `docs/plan/P1_training_pipeline/teacher_16frame_plan.md` (log rule, cell 9, cell 13 training + validation, Done when), `docs/plan/P1_training_pipeline/T01_training_temporal_dynamics_loss.md` (Step 5, Done when). Docs only; no code.
- **Affects:** Refines D-001 (the short-video padding behavior is unchanged, just made explicit for missing frames). Consistent with D-002 and D-003.

## D-005 — Frame selection moves into `teacher.py` so it can be tested
- **Date:** 2026-10-29
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** The teacher plan adds `assemble_clip(got, idxs)` to `anyup/data/training/teacher.py`, with 3 tests. Cell 9 calls it instead of building the frame list inline, so the short-video fix from D-004 is covered by pytest rather than only by the Colab debug run. It puts frames in index order, skips indices that were never decoded and repeats the last decoded frame; it returns `[]` if nothing was decoded, and the notebook's padding loop then fills zeros.
- **Where:** `docs/plan/P1_training_pipeline/teacher_16frame_plan.md`: the `teacher.py` code block, cell 9 and cell 12 steps, `tests/test_teacher_16frame.py`. Docs only; no code.
- **Affects:** Implements D-004 point (1) as a function instead of inline notebook code; the behavior is the same.

## D-006 — Teacher always sees 16 native-stride frames (implemented)
- **Date:** 2026-10-29
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Implemented `docs/plan/P1_training_pipeline/teacher_16frame_plan.md`. VideoMAE now always runs on 16 frames at `cfg.frame_stride` (4) with its position table untouched. The student trains on a random tubelet-aligned T-frame window, and its GT and guidance features are the matching slice of the 16-frame teacher pass. The old `extract_teacher_features`, which interpolated position embeddings for short clips, is deleted. Validation uses a fixed centered 4-tubelet window at batch 1. The run is renamed `run_03` and `resume` is set to `None`.
- **Where:** new `anyup/data/training/teacher.py` + `tests/test_teacher_16frame.py`; `Train_3D_full.ipynb` cells 2 (`REPO_BRANCH`), 3 (`frame_stride`, overrides), 6 (`TEACHER_T`), 9 (dataset/loader), 12 (imports), 13 (training step, all `build_loader` calls, validation). Notebook outputs cleared.
- **Affects:** Implements D-001 and D-004/D-005. run_02 checkpoints and `loss/val_rec` values aren't comparable with run_03 (different GT, clip sampling and validation window). D-002's student-T gap still applies. D-003's temporal-loss branch can start once this is merged into `3Dconv`. The Colab Step 0 check and the GPU debug run (VRAM, it/s, validation time) are still to do.

## D-007 — Munther's `3Dconv` work merged into the teacher-fix branch
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Merged `origin/3Dconv` @ `6eff213` into the fix branch as merge commit `eb270d3`. That is Munther's P1 experiment tasks T01–T09 (29 Oct to 10 Nov): the new `anyup/` modules for backbones, video, upsamplers, metrics, DAVIS and ADE20K, the new `experiments/` notebooks, thesis edits, `CLAUDE.md`, the task template and the skipped-concerns file. This keeps the branch current before the teacher fix is committed. There were no conflicts: none of his files overlap the teacher-fix files. After the merge, `test_teacher_16frame.py` + `test_losses.py` pass (39/39, local CPU).
- **Where:** branch history only (merge `eb270d3`); teacher fix committed on top as `c6d1036`.
- **Affects:** D-006 is unchanged. Munther moved the `.pth` weights from the repo root to `weights/`. `Train_3D_full.ipynb` loads weights from `DRIVE_ROOT`, so it isn't affected. The test defaults are fixed in D-011. The teacher plan's Follow-up "Exp 2 sampling (linspace)" refers to the old `results/exp2_temporal_consistency.ipynb`, while the new `experiments/exp2_temporal_consistency.ipynb` reads all frames in chunks (T02). Deferred, as skipped item S12.

## D-008 — `main` becomes the base branch
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Work targets `main`. Each fix is developed, tested and committed on its own `fix/...` branch and merged into `main` only after its Colab debug pass. `main` (`cb4dc52`, 2026-04-13) has one commit that `3Dconv` lacks: a merge of `fa2e910` + `0a60d95`. `3Dconv` contains both parents and an equivalent merge (`9d59c1d`). The two differ only in `tests/conftest.py`: `main`'s version defines `pytest_addoption` twice, and the second definition drops `--manifest_dir` / `--imagenet_val_dir`. `3Dconv`'s version is the correct one. So `3Dconv` → `main` has one conflict, in `tests/conftest.py`, and the resolution is to take `3Dconv`'s version. Not merged yet.
- **Where:** branch workflow; `docs/working rules/notebooks_version_control.md` (base branch example), `docs/plan/P1_training_pipeline/plan.md`, the Branch field of T01_training.
- **Affects:** Overrides D-003's base branch: `fix/temporal-dynamics-loss` branches from `main` after the teacher fix is merged into `main`, not from `3Dconv`. D-003's order (teacher fix first, temporal loss on its own branch) still holds. The teacher plan still says it was branched from `3Dconv` @ `e696743`; that is historically correct and is left as is (D-009). D-011 edits `tests/conftest.py` on this branch, on top of `3Dconv`'s version, so the `main` merge resolution stays "take `3Dconv`'s side."

## D-009 — Adopt Munther's task template alongside this log; one plan folder; separate numbering
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:**
  - New tasks use Munther's workflow: a task file from `docs/plan/_templates/task_template.md`, the plan's Task Index, and `docs/skipped_and_future_concerns.md`. `docs/DECISIONS.md` is kept and used alongside them (see the note at the top).
  - **One plan folder:** `docs/Plans/` is removed, and everything lives in `docs/plan/<plan>/`.
  - **Separate numbering:** Muaaz's plans are `P1_training`, `P2_training`, … and his tasks `T01_training`, `T02_training`, …. Munther's `P1` / `T01…T09` and his own later numbers stay unchanged. The S-IDs in the skipped file remain one shared sequence.
  - The teacher plan is kept unchanged except for a header note marking it as the plan used, and moved to `docs/plan/P1_training_pipeline/teacher_16frame_plan.md`.
  - The temporal-loss plan is converted to the template as **T01_training** in **P1_training (Training pipeline)**. It was briefly T10 in `P2_training_pipeline` before the numbering was separated. Its content is unchanged except the base branch (D-008).
  - D-002 (student T gap) is added to the skipped file as S11, and the file's rules now name both Monzir and Muaaz.
- **Where:** `docs/plan/P1_training_pipeline/plan.md` (new), `docs/plan/P1_training_pipeline/T01_training_temporal_dynamics_loss.md` (moved from `docs/Plans/temporal_dynamics_loss_plan.md` and rewritten), `docs/plan/P1_training_pipeline/teacher_16frame_plan.md` (moved from `docs/Plans/`, header note only), `docs/skipped_and_future_concerns.md` (S11, rules wording), this file (top note, plan paths in D-001–D-006 updated to the new location).
- **Affects:** D-003 and D-004 point (3) are now recorded as T01_training Q&A rows 1 and 3. Munther's `CLAUDE.md` still describes only his `P1, P2, …` / global `T` numbering. Muaaz's `_training` numbering is documented in `docs/plan/P1_training_pipeline/plan.md`.

## D-010 — `CLAUDE.md`: decisions log + explicit-commit rule
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Three changes to Munther's `CLAUDE.md`, at Muaaz's request:
  1. `docs/DECISIONS.md` is added to the docs tree, with a rule: every modification gets an entry, and earlier entries are checked for contradictions.
  2. Muaaz's separate numbering (D-009) is added to the docs tree and the numbering rules: `P<N>_training_<name>/` plans, `TNN_training_<name>.md` tasks, never sharing numbers with Munther's sequence.
  3. The commit rule. Old: "I create, commit, push and merge the branch myself … You don't commit; you tell me what to commit". New: the assistant does not commit until the developer explicitly says so ("commit the changes", "go ahead and commit"); the word "commit" must be in the request, and the context must mean committing now. Push and merge stay with the developer.
- **Where:** `CLAUDE.md`, "Docs Structure" section.
- **Affects:** D-009 (makes the decisions log and the `_training` numbering part of the shared rules). Munther's sessions now follow the same commit rule; he should be told.

## D-011 — Test checkpoint defaults point to `weights/`
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** `tests/conftest.py` defaults to `weights/anyup_multi_backbone.pth` and `weights/anyup3d_init.pth` (new `_WEIGHTS_DIR`) instead of the repo root, following Munther's move of the `.pth` files. The usage examples in `scripts/load_2d_weights.py` and `tests/test_weight_loading.py` are updated to match. Before this, `test_weight_loading.py` skipped silently.
- **Where:** `tests/conftest.py` (`_WEIGHTS_DIR`, `_DEFAULT_CKPT_2D/3D`, docstring, skip message), docstrings of `scripts/load_2d_weights.py` and `tests/test_weight_loading.py`.
- **Affects:** D-007. With the checkpoints found, `test_weight_loading.py` now **errors** (7/7). The tracked `weights/anyup3d_init.pth` (unchanged since `d3ad91b`, 2026-04-13) has `t_k=1` kernels (e.g. `aggregation.0.conv.weight` (128, 256, 1, 3, 3)). `AnyUp()` defaults to `t_k=3` since `d96010c` (2026-04-27; the default was `t_k=1` before). That mismatch predates this change, and the same file sat in the repo root before the move. Only this test uses `anyup3d_init.pth`: `Train_3D_full.ipynb` (cell 7, `build_3d_state_dict`) and `train_3d.py` (`load_2d_weights_into_3d`, `t_k=3`) inflate the 2D weights at `t_k=3` themselves, and the experiments load trained checkpoints. Not fixed here (fixed in D-013).

## D-012 — Colab export tracked as `train_3d_full.py`
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** The untracked `train_3d_full (1).py` (Colab "Download .py" export of `Train 3D full.ipynb`, 2026-10-18) is renamed to `train_3d_full.py` and staged, at Muaaz's request. **Purpose: a read-only reference for the assistant**, a flat view of the training notebook's structure and contents. It isn't meant to be run, edited or used as a training entry point.
- **Where:** `train_3d_full.py` (repo root).
- **Affects:** It predates the teacher fix (D-006): it still has `REPO_BRANCH = "3Dconv"`, `experiment_name`/`resume` for run_02, consecutive-frame loading in cell 9, and the old `extract_teacher_features` with position-embedding interpolation. So it shows the notebook **before** D-006, not the current cells 2, 3, 6, 9, 12 and 13. It also contains `!pip` / `!tar` lines, so it isn't valid Python. `docs/working rules/notebooks_version_control.md` names this file as an example of a drifting copy; here it is kept on purpose, as reference only. `Train_3D_full.ipynb` remains the training entry point.

## D-013 — `weights/anyup3d_init.pth` rebuilt at `t_k=3`
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Rebuilt the tracked 3D init checkpoint with `scripts/load_2d_weights.py --checkpoint weights/anyup_multi_backbone.pth --output weights/anyup3d_init.pth --t_k 3`, so it matches `AnyUp()`'s default `t_k=3`. Summary: 46 tensors copied, 26 Conv2d→Conv3d center-init, 1 RoPE (2,d)→(3,d), 0 zero-init, 0 skipped, 0 mismatch. SHA-256 old `14e59b8b…` (`t_k=1`, `aggregation.0.conv.weight` (128, 256, 1, 3, 3)) → new `8d14bbf6…` ((128, 256, 3, 3, 3)). `test_weight_loading.py`: 7 errors → **7 passed**. (Windows note: the script's summary print needs `PYTHONIOENCODING=utf-8`, or it crashes on `→` before saving.)
- **Where:** `weights/anyup3d_init.pth`.
- **Affects:** Fixes the mismatch found in D-011. Training and the experiments don't read this file (D-011), so no trained or measured result changes. `weights/anyup_multi_backbone.pth` and `weights/anyup_2d.pth` are byte-identical (SHA-256 `b6cc407d…`). `anyup_2d.pth` is the 2D checkpoint the notebook loads (from Drive), so the test now checks the same 2D weights training starts from, assuming the Drive copy is that file too.

## D-014 — Empty TensorBoard log deleted
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Deleted the untracked `checkpoints/anyup3d/logs/events.out.tfevents.1793195517.LAPTOP-A4DTS5PG.13688.0`. It was 88 bytes, only the event-file header and no logged values. It was created on this laptop on 2026-10-28 15:51, most likely by a local `train_3d.py` run (the only code that writes to `<checkpoint_dir>/logs` with `checkpoint_dir: checkpoints/anyup3d/`) that stopped before logging. It held no information.
- **Where:** `checkpoints/anyup3d/logs/` (the six tracked April log files are untouched).
- **Affects:** None. No `.gitignore` rule was added for `checkpoints/`, so new local logs will still show up as untracked.

## D-015 — `window_t` never reached the model: logged (S13), fix planned (T02_training)
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** `Train_3D_full.ipynb` cell 3 sets `window_t = 4`, but cell 7 never passes it to `AnyUp(...)`, in every notebook version in git. The model therefore used its default: `None` until `d96010c` (2026-04-27 12:54 UTC), 3 after. **Training is unaffected:** the mask allows `|Δ tubelet| ≤ window_t`, and training has at most 4 tubelets, so 3, 4 and `None` give the same mask. Evaluation with 8-tubelet chunks is affected. Munther's wrapper uses `window_t=4` ("training used 4"), a value the model was never constrained by, and how much Exp 0–3 change with it is unmeasured. Logged as S13. The fix is planned as T02_training (status Q&A, 3 open questions), and Munther is to be told.
- **Where:** `docs/skipped_and_future_concerns.md` (S13), `docs/plan/P1_training_pipeline/T02_training_window_t_passthrough.md` (new), `docs/plan/P1_training_pipeline/plan.md` (Task Index). No code changed.
- **Affects:** Munther's T03 (`anyup/upsamplers.py:40,47`) and `docs/context/project_context.md:28` state "training used 4", which is not what happened. Every checkpoint's saved `cfg` records `window_t=4`, not the value actually used. Related to D-002 / S11: a T=16 stage is where `window_t` would first affect training. Corrects my earlier claim in this session that step6500 was evaluated "with a different window than it was trained with": it was trained with no effective window, not a different one.

## D-016 — `window_t` answers (T02_training Q1–Q3); notes corrected now
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Muaaz answered T02_training:
  - **Q1:** training uses `window_t = 3`.
  - **Q2:** correct the "training used 4" notes now.
  - **Q3:** cell 7 prints the model's real `window_t`.

  Q2 is done on this branch, ahead of the rest of T02, and touches only comments and notes:
  - `anyup/upsamplers.py`: the `ANYUP3D_ARCH` comment and the `window_t` line comment; the unit is "tubelets", not "frames".
  - `docs/context/project_context.md:28`.
  - `docs/experiments/doc_content.py`: the Exp 1 protocol line.
  - `docs/plan/P1_experiments/plan.md:32`: an inline correction.

  The wrapper's `window_t=4` value is unchanged. `tests/test_upsamplers.py` 34 passed. `docs/experiments/experiments.html` was rebuilt with `build_docs.py` after committing (it refuses a dirty tree); it documents commit `99ff830`.
- **Where:** the files above; `docs/plan/P1_training_pipeline/T02_training_window_t_passthrough.md` (Q&A, Design, Steps, Log); S13 "how to check" updated.
- **Affects:** D-015. Changes Munther's code comments and docs (T03's `ANYUP3D_ARCH` note, `project_context.md`) at Muaaz's request; Munther's closed task files T01/T03/T06 are left as historical records. Cells 3/7 of the notebook are unchanged until T02_training is implemented on its own branch.

## D-017 — T03_training planned: retire `train_3d.py`
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Task file for making `Train_3D_full.ipynb` the only 3D training entry point and retiring `train_3d.py`, its 3 test files (74 tests), `config/anyup3d_train.yaml`, and possibly the smoke-run files in `checkpoints/anyup3d/`. Status Q&A with 6 open questions; Q1 is Munther's agreement. Nothing moved yet.
- **Where:** `docs/plan/P1_training_pipeline/T03_training_retire_train_3d_script.md` (new), `plan.md` Task Index.
- **Affects:** Would answer Munther's P1 open question "which training entry point is canonical". Must not touch `train.py` (2D, hydra), `anyup/data/video_dataset.py` / `dataloader.py` (used elsewhere) or `train_3d_full.py` (D-012).

## D-018 — T03_training answers
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Muaaz answered T03_training:
  - **Q1:** Munther agreed that `Train_3D_full.ipynb` is the only 3D training entry point.
  - **Q2:** move `train_3d.py` and `config/anyup3d_train.yaml` to `trash can/`.
  - **Q3:** delete its 3 test files (74 tests).
  - **Q4:** retire the reusable pieces with the file.
  - **Q5:** keep the smoke-run files in `checkpoints/anyup3d/`.
  - **Q6:** add a "retired" note to `docs/training_guide.md`.

  Nothing is moved yet. Implementation waits for the OK, on its own branch.
- **Where:** `docs/plan/P1_training_pipeline/T03_training_retire_train_3d_script.md` (Q&A, Scope, Design, Log), `plan.md` Task Index.
- **Affects:** D-017. Q5 keeps the `checkpoints/anyup3d/` files tracked, consistent with D-014 (no `.gitignore` rule).

## D-019 — Teacher fix Step 0 passed on Colab
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips (pushed at `fa2f7fd`)
- **Decision:** Ran the teacher plan's Step 0 on Colab, after cells 1–6 in a scratch cell that wasn't saved. Result:
  - `transformers` 5.22.1 (local venv: 5.5.4);
  - `encoder.embeddings.position_embeddings` is a plain `Tensor`, not an `nn.Parameter`, of shape `(1, 1568, 768)`;
  - `VideoMAEEmbeddings.forward` contains no interpolation path. It adds `self.position_embeddings.detach().type_as(...)` directly to the patch embeddings, then applies the optional `bool_masked_pos` mask.

  Same behavior as 5.5.4, as the plan expected, so the fix's assumption holds on Colab: the teacher needs exactly 16 frames × 224² (1568 tokens), and the table is never modified.
- **Where:** Colab only; no code changed. `teacher_16frame_plan.md` header note and `plan.md` Task Index updated.
- **Affects:** D-006 "Done when": Step 0 done; the GPU debug run (T=2/4/8 peak VRAM, it/s, validation time) is still open.

## D-020 — UCF101 top-10 archive rebuilt on Drive
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips (no code change)
- **Decision:** `MyDrive/anyup3d/ucf101_top10.tar.gz` had been deleted by accident, so cell 9 raised `FileNotFoundError`. It was rebuilt in a separate Colab session with the steps of the original `Data_Preparation_UCF101.ipynb` (deleted in `b42d019`; it came from sayakpaul/Action-Recognition-in-TensorFlow):
  - official UCF101 + `trainlist01` / `testlist01`;
  - the 10 classes with the most training videos.

  Three fixes, so the archive matches what cell 9 expects:
  - the files sit inside a top-level `ucf101_top10/` folder (cell 9 extracts to `/content/` and reads `/content/ucf101_top10/`);
  - real gzip (`tar czf`; the old notebook used `tar cf` under a `.gz` name, which cell 9's `tar -xzf` would reject);
  - a pandas ≥ 2 fix for reading the top-10 class names.

  Result: 10 classes (BoxingPunchingBag, CricketShot, Drumming, HorseRiding, PlayingCello, PlayingDhol, PlayingGuitar, Punch, ShavingBeard, TennisSwing), **1171 train / 459 test videos**, 965 MB. These counts equal the original notebook's saved output `((1171, 2), (459, 2))`, and the only class names saved from the original data (`PlayingCello`, `BoxingPunchingBag`, in the training notebook's old cell 9 output) are both in the list. The files can't be proven byte-identical to the deleted archive.
- **Where:** Google Drive only. The rebuild cell is not in the repo.
- **Affects:** run_03 data. It should be the same as the data run_02 used. run_02 and run_03 aren't comparable anyway (D-006). The validation timing in the teacher debug run uses this test split (459 clips).

## D-021 — Teacher fix GPU debug run (T4): T=2 and T=4 pass, T=8 runs out of memory
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips (pushed at `fa2f7fd`; no code change)
- **Decision:** Ran the debug pass on a Colab **Tesla T4 (14.6 GiB)**, with temporary scratch cells 12.5/13.5 that weren't saved. The run used 15 steps, 5 per stage, start steps 0/5/10. The plan says 1 step per stage (start steps 0/1/2); 5 steps were used so the speed isn't dominated by start-up. Debug output went to the `debug_teacher` folders on Drive.
  - Cell 9: archive extracted (the rebuilt one, D-020); loader batch `(2, 16, 3, 256, 256)`.
  - **T=2, batch 2:** 5 steps, all losses finite; median 2.87 s/step (0.35 it/s); first step 6.0 s; peak 9.91 GiB allocated / 10.06 GiB reserved (69%).
  - **T=4, batch 1:** 5 steps, all losses finite; median 2.45 s/step (0.41 it/s); first step 3.0 s; peak 9.94 / 10.16 GiB (70%).
  - Curriculum switches T=2→4 at step 5 and 4→8 at step 10, as configured. `loss/temporal` = 0 (warmup), as expected.
  - **T=8, batch 1: `CUDA out of memory` on its first step** (step 10), in the self-consistency forward `pred_aug = anyup(crop_high_5d, gt_aug_low, …)` (cell 13), inside `query_encoder`'s Conv3d. 14.28 GiB allocated by PyTorch at the time.
  - Validation was not reached, so its time is unmeasured.
- **Where:** Colab only. `teacher_16frame_plan.md` header and `plan.md` Task Index updated.
- **Affects:**
  - D-006 "Done when" is **not met** for T=8 (OOM) or the validation time. T=2/4 meet it.
  - Inference, not measured: peak memory tracks the student's frames per step (T=2 × B2 and T=4 × B1 are both 4 frames, with equal peaks; T=8 × B1 is 8 frames), and the self-consistency pass runs the whole student a second time on the same image, keeping its activations for backward. The teacher runs under `no_grad`. So the OOM is most likely the existing memory budget of the training step at 8 frames, not the teacher fix. run_02 stopped near step 6500, before the T=8 stage (`start_step=15000`), so T=8 had probably never run on a T4.
  - As configured, run_03 on a T4 would crash at step 15000. At ≈ 0.4 it/s, 50k steps ≈ 35 h or more. Related to D-002 / S11 (student T gap).

## D-022 — T=8 OOM handled separately: teacher fix accepted on T=2/4; T04_training planned; validation timing rerun
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Muaaz approved all three recommendations after D-021:
  1. The teacher fix counts as working on T=2/4. Its T=8 debug check moves to T04_training (skipped item S14).
  2. **T04_training** (task file written, Q&A with 5 questions): compute AnyUp's image half (image encoder + RoPE, `query_encoder`, `key_encoder`) once per training step and reuse it for the main and self-consistency passes. It is **not an architecture change**: same layers, weights, checkpoint format and outputs; gradients equal in math, with only rounding-level differences.
  3. Rerun the debug pass with validation at the end of the T=4 stage (`val_every_n_steps=10`), so the validation time is measured before T=8 runs out of memory.
- **Where:** `docs/plan/P1_training_pipeline/T04_training_shared_image_encoding.md` (new), `plan.md` Task Index, `teacher_16frame_plan.md` header note, `docs/skipped_and_future_concerns.md` (S14).
- **Affects:** Changes D-006's "Done when" for merging the teacher fix: T=8 is no longer required there (it's S14 / T04_training). The validation time is still required. T04_training would change `anyup/model.py`, which Munther's experiments use through `forward` (Q2). `forward`'s outputs must stay equal.

## D-023 — Validation time measured; teacher fix "Done when" met
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips (no code change)
- **Decision:** Reran the T4 debug pass with validation after step 9 (end of the T=4 stage), per D-022, with temporary cells 12.5/13.5 that weren't saved. Results:
  - **Validation:** 50 of 459 test clips in 42 s = **0.83 s/clip → full pass ≈ 6.4 min**. Batch 1, fixed centred 4-tubelet window, no gradients. Peak during validation 1.31 GiB allocated (10.16 GiB reserved, cached from training). `val_rec` = 0.1230 at step 10.
  - T=2: median 2.93 s/step (0.34 it/s), peak 9.91 / 10.06 GiB. T=4: 2.44 s/step (0.41 it/s), peak 9.94 / 10.16 GiB. Both match D-021.
  - **All 10 training-step losses are identical to D-021's run** (same seed), so these steps are reproducible run to run on this setup.
  - T=8 ran out of memory again at step 10, as expected (S14 → T04_training).
  
  With this, every remaining item of the teacher plan's "Done when" is met, except T=8, which D-022 moved out:
  - Step 0 (D-019);
  - pytest 20/20;
  - no position-embedding interpolation;
  - all loaders give 16 frames;
  - finite losses at T=2/4 with VRAM and it/s reported;
  - validation time;
  - log entries.
  
  The teacher fix is **done** and ready to merge into `main` (after `3Dconv` → `main`, D-008).
- **Where:** Colab only; `teacher_16frame_plan.md` header note and `plan.md` Task Index updated.
- **Affects:** Not changed in this branch (the plan says to report, not change): with `val_every_n_steps=1000`, a 50k-step run does about 50 validation passes ≈ 5.3 h, on top of ≈ 35 h of training at ≈ 0.4 it/s. It is a candidate for a later task (fewer or smaller validation passes) if run time matters. Relates to D-021 (T4 throughput) and T04_training (T=8 memory).

## D-024 — Colab saves of the notebook merged, then reverted; debug cells saved as a file
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** Two Colab "Save a copy in GitHub" commits (`c3a242e` 13:25, `0a179db` 14:20, author `mu-az88`) had changed `Train_3D_full.ipynb` on the remote branch, so pushing `5e01baa` was rejected. They added:
  - a "Cell 0" heading and an empty last cell;
  - the Step 0 check cell 6.5 and debug cells 12.5/13.5 (first-run version);
  - saved outputs in 17 cells, plus widget metadata;
  - `window_t: int = 4` → `3` in cell 3.

  Muaaz chose to keep them in history but not in the notebook:
  1. Merged them (`ae88541`, no force push).
  2. Restored the notebook to the reviewed `fa2f7fd` in a new commit (`dc63e01`). The Colab version stays in history as the record of the D-021/D-023 runs.
  3. `window_t = 3` is done in T02_training (with cell 7 passing it).
  4. The debug cells (validation-rerun version, D-023) are saved as `scripts/debug/teacher_debug_cells.py`. It's not importable (it wraps notebook globals); you paste it in, and it keeps the measurement method the same for later runs (T04_training before/after).
- **Where:** branch history (`ae88541`, `dc63e01`); `scripts/debug/teacher_debug_cells.py` (new); `T02_training_window_t_passthrough.md` (log).
- **Affects:**
  - The notebook rules (`docs/working rules/notebooks_version_control.md`: no fixes in Colab, clear outputs) are upheld. The notebook equals the version that the debug runs actually tested.
  - D-012 (`train_3d_full.py`, reference only) is unchanged.
  - Muaaz wants debugging and monitoring in the real training run as a habit, if it costs no memory and little time. A pluggable module that replaces these pasted cells is to be planned as a task.

## D-025 — Debugging as a habit: rule in `CLAUDE.md`; T05_training (training monitor) planned
- **Date:** 2026-11-15
- **Branch:** fix/teacher-full-16frame-clips
- **Decision:** At Muaaz's request:
  - **`CLAUDE.md` Coding Rules, two new rules:**
    1. Whenever useful debugging code can be added (checks, measurements, clear error messages), add it, so every problem is easy to isolate and detect. It must cost no GPU memory and little time, measured.
    2. Such checks live in importable modules with tests (training: `anyup/data/training/monitor.py`), never as temporary cells saved in a notebook.
  - **Working rules:** the same rule added to `docs/working rules/notebooks_version_control.md`.
  - **T05_training planned:** a `TrainMonitor` used in every real training run. It records per-stage it/s, peak allocated/reserved memory, validation time and time left; stops on NaN or infinite losses with context; and explains out-of-memory crashes. One config switch. Status Q&A, 8 questions. It is to be done **before** T04_training, which now measures its before/after through it.
- **Where:** `CLAUDE.md`, `docs/working rules/notebooks_version_control.md`, `docs/plan/P1_training_pipeline/T05_training_train_monitor.md` (new), `T04_training_shared_image_encoding.md` (Depends on, Step 4), `plan.md` Task Index.
- **Affects:** It replaces the paste-in debug cells for future runs. `scripts/debug/teacher_debug_cells.py` (D-024) stays as the historical method behind D-021/D-023. D-010 (`CLAUDE.md` edits) is extended. Munther's sessions read the same `CLAUDE.md` rule.

## D-026 — `3Dconv` and the teacher fix merged into `main`
- **Date:** 2026-11-15
- **Branch:** main
- **Decision:** Muaaz approved both merges (D-008 workflow):
  1. **`3Dconv` → `main`** as `9685b13`. The one conflict, `tests/conftest.py`, was resolved with `3Dconv`'s version (`main`'s defined `pytest_addoption` twice). The merged tree equals `origin/3Dconv` (`6eff213`) exactly.
  2. **`fix/teacher-full-16frame-clips` → `main`** (this merge commit; branch head `a0c3ac6`). No conflicts, and the merged tree equals the fix branch's tree.

  Tests on the merged `main` (local CPU venv, `pytest tests -m "not slow"`): **361 passed, 6 skipped, 1 failed, 2 collection errors**.
  - The failure is `test_smoke_train3d.py::test_train3d_debug_smoke`: `train_3d.py` crashes printing `λ` on the Windows console (cp1256 `UnicodeEncodeError`). It predates both merges, is local to Windows, and the script is being retired (T03_training).
  - The 2 collection errors are `test_davis.py` and `test_metrics.py`: `anyup/metrics.py` imports `cv2`, which the local venv lacks; Colab has OpenCV. A local environment gap, not a code change.
  - The smoke test also wrote two empty 88-byte TensorBoard files into `checkpoints/anyup3d/logs/` (removed). That confirms D-014's guess about where the 2026-10-28 file came from.
- **Where:** `main` history (`9685b13` + this merge).
- **Affects:**
  - `main` now holds Munther's P1 work and the teacher fix (D-006), so new branches start from `main` (T01–T05_training).
  - `main` is **not pushed yet** at the time of writing.
  - Munther should know that `main` is now the base. `3Dconv` stays as it is on GitHub.

## D-027 — OOM-risk warning rule in `CLAUDE.md`; T05_training design approved
- **Date:** 2026-11-16
- **Branch:** main (working tree; `feat/train-monitor` to be created by Muaaz)
- **Decision:** At Muaaz's request:
  - **`CLAUDE.md` Coding Rules, new rule "Warn before OOM risk":** before anything that could measurably add GPU memory, the assistant states the estimated cost, the headroom it uses and the OOM likelihood, and waits for an OK. Not for things with no measurable GPU-memory cost.
  - **T05_training task file approved** (Q1–Q11): one `TrainMonitor` in `anyup/data/training/monitor.py`; on by default; per-step NaN check (falls back to logging points if overhead ≥ 1 %) plus a check before every checkpoint save; out-of-memory context message; grad norm, GradScaler scale and skipped-step count logged; PNG dashboard + `monitor_history.csv` on Drive (`cfg.log_dir`), reloaded on resume.
  - **S15 logged:** bf16 autocast with an unneeded `GradScaler`, which silently skips steps with inf/NaN gradients. Not changed in T05.
- **Where:** `CLAUDE.md`, `docs/plan/P1_training_pipeline/T05_training_train_monitor.md`, `plan.md` Task Index, `docs/skipped_and_future_concerns.md` (S15).
- **Affects:** Extends D-025 (debugging rules) and D-010 (`CLAUDE.md` edits). Munther's sessions read the same rule. T05_training's Colab run (step 4) falls under the new rule: it must stay in the T ≤ 4 stages (T=8 OOMs on a T4, S14).

## D-028 — T05_training monitor tested on a T4; time-left fix; old debug cells superseded
- **Date:** 2026-11-17
- **Branch:** `feat/train-monitor` (`423f61f` pushed; the fix and docs below are on top, not committed yet)
- **Decision:**
  - **Monitor run 1 accepted** (Tesla T4, code `423f61f`, 300 steps, T=2 → T=4 at step 150, one validation at step 200): monitor overhead 0.013 % of step time (target < 1 %), so the per-step NaN check stays on (no fallback to logging points). T=2 0.33 it/s, 9.91 / 10.10 GiB; T=4 0.40 it/s, 9.98 / 10.20 GiB; validation 459 clips in 6.4 min; 0 GradScaler skips. Same memory and validation time as D-021 / D-023 (+0.04 GiB at most); steps 3–5 % slower, not from the monitor (its own time 0.11 s in total), cause not separated. Dashboards, `monitor_history.csv` and the 10 TensorBoard tags checked; the tags equal the CSV.
  - **Q7 measured by self-timing within one run**, not two runs on vs off (run-to-run noise > 1 %).
  - **Time-left fix (option a):** before the first validation, the estimate printed "validation 0 h 00 min". It now prints "validation not timed yet" and marks the total "≥". One new test; 18 pass.
  - **Old paste-in debug cells superseded:** new debug runs (T04_training first) use the monitor. `scripts/debug/teacher_debug_cells.py` stays only as the historical method behind D-021 / D-023 (header says so).
- **Where:** `anyup/data/training/monitor.py`, `tests/test_train_monitor.py`, `scripts/debug/teacher_debug_cells.py` (header), `docs/plan/P1_training_pipeline/T04_training_shared_image_encoding.md` (step 4), `T05_training_train_monitor.md` (log).
- **Affects:** Overrides D-024's "kept so later runs (e.g. T04_training) are measured the same way": T04 now measures through the monitor, comparable to D-021 within 0.04 GiB. Completes D-025 (monitor replaces the debug cells) and confirms D-027's per-step NaN check. S15 (GradScaler) stays open: 0 skips in 300 steps, too short to settle it.
- **Follow-up (2026-11-17, `main`):** `feat/train-monitor` merged into `main` (`547977c`, pushed). After the merge: notebook cell 2 `REPO_BRANCH` set back to `"main"`; `plan.md` stale "not merged yet" notes corrected (teacher fix → merged in D-026; T05 → merged).

## D-029 — Merged branches deleted; `project_context.md` repo branch corrected
- **Date:** 2026-11-17
- **Branch:** `main`
- **Decision:** At Muaaz's request, after the T05_training merge (`547977c`, `c168576`):
  - **Deleted, local + GitHub:** `feat/train-monitor` (`d1e8b7b`), `fix/teacher-full-16frame-clips` (`a0c3ac6`), `Person-b` (`0a60d95`), `modelpy` (`b78cfde`). **Local only:** `chaniging-anyup` (`bee184c`), `modify-architecture` (`669f0c4`), and the local copies of Munther's `3Dconv` (`6eff213`) and `person-bb` (`07f4df5`). Every one was an ancestor of `main` (safe `git branch -d`; nothing lost). Tip hashes kept here so any branch can be recreated.
  - **Kept on GitHub (Munther's):** `experiments-task02` and `experiments-backbone-loader`, because his notebooks on `main` clone them by name (`experiments/exp0–exp3*.ipynb`, `tests/T02–T04_*_check.ipynb` → `experiments-task02`; `tests/T01_backbone_loader_check.ipynb` → `experiments-backbone-loader`). Deleting them would break those notebooks in Colab. `monzir`, `person-bb` are unused but his to delete (deleted 2026-11-24, follow-up below).
  - _**Correction (2026-11-24):** `3Dconv` is **not** unused, as first written here. These files on `main` clone it by name (`REPO_BRANCH = "3Dconv"`), so deleting it on GitHub breaks them in Colab:_
    - `results/exp1_spatial_upsampling_quality.ipynb` (line 1154, `git clone -b`)
    - `results/exp2_temporal_consistency.ipynb` (line 1118, `git clone --branch … --depth 1`)
    - `results/exp3_product_in_action_FIXED.ipynb` (line 110, `subprocess.run(["git", "clone", "-b", …])`; its saved output also holds an old failed `git clone -b 3Dconv`)
    - `results/exp3/exp3_product_in_action_old.ipynb` (line 74, same clone call)
    - `results/exp3/exp3_product_in_action with swin_old.ipynb` (line 75, same clone call)
    - not a notebook: `train_3d_full.py` (line 30; the read-only script export of the training notebook)
    - _The `results/` notebooks are the old thesis code that Munther's P1 plan keeps as the regression reference (T05 Q2), so `3Dconv` stays until their `REPO_BRANCH` is switched to `main`. (`tests/conftest.py:27` only mentions `3Dconv` in a comment.)_
  - Kept: the local stash `stash@{0}` (2026-04-02, WIP on `3Dconv`, one line in `tests/test_rope3d.py`, not on `main`).
  - **`docs/context/project_context.md`:** repo branch `3Dconv` → base branch `main`; notes that task notebooks clone their own branch via `REPO_BRANCH` and that the P1 experiment notebooks still clone `experiments-task02`.
- **Where:** git refs (local + `origin`); `docs/context/project_context.md` (Environment).
- **Follow-up (2026-11-24):** at Muaaz's request, Munther's `monzir` (`fa2e910`) and `person-bb` (`07f4df5`) **deleted on GitHub**. Both were ancestors of `main`, and no notebook on `main` references them. Munther not asked first (Muaaz's decision).
- **Affects:** Follows D-008 (`main` is the base) and D-026 (`3Dconv` merged). Corrects the stale `3Dconv` line in Munther's always-loaded context. If Munther switches his notebooks' `REPO_BRANCH` to `main`, `experiments-task02` and `experiments-backbone-loader` can be deleted too; the same holds for `3Dconv` and the `results/` notebooks + `train_3d_full.py` (correction above).

## D-030 — T04_training: AnyUp image half computed once per training step
- **Date:** 2026-11-17
- **Branch:** fix/shared-image-encoding (from `main` `9e43ba2`; committed `293d667`, pushed; corrected 2026-11-24)
- **Decision:** At Muaaz's request (T04_training Q1–Q5, Step 2 answers):
  - **`anyup/model.py`:** `AnyUp.upsample()` removed; `forward` is now `decode(encode_image(image, features.shape, output_size), features, …)`, same signature and bit-equal outputs (pytest, T_tok 1/2/4, batch 2, `q_chunk_size`, `vis_attn`). `decode` raises a `ValueError` when the features' grid differs from the encoded one. No weights, layers or checkpoint keys change.
  - **`Train_3D_full.ipynb` cell 13:** the main and self-consistency passes share one `encode_image` result (shape `assert` before the second `decode`). Validation keeps `forward`.
  - **Q4 amended:** the gradient tolerance (rtol 1e-5, atol 1e-7) is checked in fp32. Under the notebook's bf16 autocast, losses are bit-equal but image-half gradients differ by one bf16 rounding of the summed gradient (≤ 1.0e-2 per-tensor relative L2, CPU dry run); accepted.
  - **S17 logged:** CPU bf16-autocast `grad_norm` ≈ 1000× the fp32 value (157–609 vs 0.15–0.24), old and new code alike; check on the GPU.
  - **Step 4 setup:** `REPO_BRANCH = "fix/shared-image-encoding"` in cell 2 until the merge, and a commented T04 debug-run block in cell 3 (90 steps, T=2/4/8 at steps 0/30/60, validation off), as T05 did.
- **Where:** `anyup/model.py`, new `tests/test_shared_image_encoding.py`, `Train_3D_full.ipynb` cells 2 / 3 / 13, `docs/plan/P1_training_pipeline/T04_training_shared_image_encoding.md`, `plan.md` Task Index, `docs/skipped_and_future_concerns.md` (S16, S17).
- **Affects:** Implements D-022's plan for S14. Munther's Exp 0–3 call `forward` through `anyup/upsamplers.py`, unchanged in output (`test_upsamplers.py` 34 passed); he is told after the merge (Q2). `REPO_BRANCH` departs from D-028's `main` until T04 merges, then goes back. A run that trains with this code instead of the old one gives bf16-rounding-level different weights; run_03 has not started, so no existing checkpoint is affected.

## D-031 — T04_training T4 run: T=8 fits (10.26 GiB); S14 checked; T04_training done
- **Date:** 2026-11-24
- **Branch:** fix/shared-image-encoding (code `293d667`, pushed; close-out committed on top)
- **Decision:** At Muaaz's request ("log the results and close out"):
  - **Step 4 run accepted** (Tesla T4, code `293d667`, 90 steps, T=2/4/8 from steps 0/30/60, validation off, no OOM). Peak reserved T=2 5.79 GiB, T=4 5.79 GiB, **T=8 10.26 GiB (70 %)**, vs D-021 10.06 / 10.16 / OOM; within Q5's ≤ 13.5 GiB. Speed 0.44 / 0.53 / 0.35 it/s (D-021: 0.35 / 0.41). 0 skipped steps; monitor overhead 0.021 %.
  - **Finite losses shown by the monitor's per-step NaN check**, not by logged values: with `log_every_n_steps = 50`, no loss row exists at T=8. No re-run with a shorter interval (Muaaz).
  - **S14 → checked.** Q3 (next memory measure) not needed.
  - T04_training → done, not merged yet. `REPO_BRANCH` back to `"main"` on the branch, before the merge (D-030 said after it), so `main` needs no follow-up commit. After the merge, Muaaz sends the drafted message to Munther (Step 5, in the task file).
  - **Follow-up (2026-11-24, `main`):** merged into `main` at Muaaz's request (`726dd0c`, merge commit, pushed; 31 tests passed on the merged tree). `fix/shared-image-encoding` then **deleted, local + GitHub** (2026-11-24, at Muaaz's request; tip `d0ba307`, an ancestor of `main`, so it can be recreated from that hash).
  - D-030's Branch line corrected (it said "not yet committed").
- **Where:** `Train_3D_full.ipynb` cell 2 (`REPO_BRANCH`), `docs/plan/P1_training_pipeline/T04_training_shared_image_encoding.md` (log, status), `plan.md` (Task Index, teacher-fix line), `teacher_16frame_plan.md` (header note), `docs/skipped_and_future_concerns.md` (S14), this file (D-030).
- **Affects:** Completes D-022's plan for S14; with D-023 (validation time), closes D-021's open items of D-006's "Done when". D-021's "run_03 on a T4 would crash at step 15000" no longer holds for memory. T=8 runs at 0.35 it/s on a T4 (D-021's ≈ 35 h estimate for 50k steps assumed 0.4 it/s). S15 / S17 stay open: this run logged `grad_scale` / `grad_norm` only at steps 0 and 50 (GPU bf16 grad_norm 0.0905 / 0.0691, scale 65536 both, 0 skips; the S17 CPU inflation doesn't show on the GPU there; both rows updated with this data point).

## D-032 — T01_training: temporal loss matches the teacher's change over time
- **Date:** 2026-11-24
- **Branch:** fix/temporal-dynamics-loss (from `main` `ee17ef0`; code `c48f00e`, close-out after it)
- **Decision:** At Muaaz's request (T01_training file approved; Q6, Q7):
  - **T04_training merged into `main` first** (Q6; `726dd0c`, see D-031 follow-up), then this branch created from it.
  - **New loss** `anyup/data/training/temporal_dynamics_loss.py`: `mean ‖Δ norm(pred) − Δ norm(gt)‖²` over tubelet pairs, unit-normalized, float32. Replaces the inline `feat_diff.pow(2) * gate` loss in `Train_3D_full.ipynb` cell 13, which penalized any change and so rewarded frozen features. The RGB-diff gate is no longer used by training (`get_rgb_diff_gate` kept for an ablation, Q5).
  - **λ warmup** (cell 8) starts at `TEMP_START_STEP`, the first stage with ≥ 2 tubelets (5000 by default), instead of step 0.
  - **New scalar** `loss/temp_over_rec` (TensorBoard) for λ tuning after the merge (Step 6, Q3/Q4).
  - Debug run (Q7): `REPO_BRANCH` = this branch until the merge; commented 90-step block in cell 3 with `log_every_n_steps = 10` and a 20-step warmup.
  - **Debug run accepted** (Tesla T4, code `c48f00e`, 90 steps; run twice after a disconnect, same final losses): `loss/temporal` 0 at T=2 and at step 30, non-zero and finite at T=4 / T=8; λ 0.1 at step 40, full 0.2 from step 50; `loss/temp_over_rec` at full λ 0.76 (T=4) and 0.52 → 0.36 (T=8). Reserved 5.79 / 5.79 / 10.26 GiB, the same as D-031; 0 skipped steps.
  - **Close-out:** T01_training → done, not merged yet. `REPO_BRANCH` back to `"main"` on the branch, before the merge (as D-031).
  - **Follow-up (2026-11-24, `main`):** merged into `main` at Muaaz's request (`f8136d6`, merge commit; 59 tests passed on the merged tree). Step 6 (λ tuning) deferred by Muaaz to later, not skipped; λ stays 0.2 until then.
  - `fix/temporal-dynamics-loss` then **deleted, local + GitHub** (2026-11-24, at Muaaz's request; tip `fc0e1da`, an ancestor of `main`, so it can be recreated from that hash).
- **Where:** new `anyup/data/training/temporal_dynamics_loss.py`, new `tests/test_temporal_dynamics_loss.py`, `Train_3D_full.ipynb` cells 2 / 3 / 8 / 12 / 13, `docs/plan/P1_training_pipeline/T01_training_temporal_dynamics_loss.md`, `plan.md` Task Index.
- **Affects:** Replaces the RGB-gated `feat_diff` loss. **Changes the meaning of `lambda_temporal_consistency`** (0.2 kept for now): it now weighs a scale-free loss in [0, 16] per location, not raw feature-difference energy, so values from run_01 / run_02 don't carry over (retune in Step 6, after the merge). Changes when the warmup runs (D-004 point 3: retuning is after the merge). Training with this code is not comparable step for step with run_01 / run_02 or with T04's debug run. `losses.py` (`temporal_consistency_loss`, used by `combined_loss`) unchanged. S16 (cell 27 uses `get_rgb_diff_gate`) is unaffected: the gate function still exists. `REPO_BRANCH` departed from `main` for the debug run, as in D-030, and is back to `"main"` before the merge (as D-031). The debug-run ratio (0.36–0.76) is above Step 6's 0.1–0.3 target; λ stays 0.2 until Step 6.

## D-033 — T02_training: training passes `cfg.window_t = 3` to the model
- **Date:** 2026-11-26
- **Branch:** fix/window-t-passthrough (from `main` `b6dac9c`; code `5155d9f`, close-out after it)
- **Decision:** At Muaaz's request (T02_training Q1, Q3–Q5):
  - `Train_3D_full.ipynb` cell 3: `window_t = 3` (was 4, never used). Cell 7: `AnyUp(..., window_t=cfg.window_t)`; it was never passed before, so every run used the model default (`None` before 2026-04-27, 3 after). New print `AnyUp3D: t_k=…  window_t=…` from `anyup.cross_decode.window_t` (Q3).
  - New `tests/test_window_t.py` (5 tests, CPU): at ≤ 4 tubelets, `window_t` 3 / 4 / `None` give equal outputs (max |Δ| 0.0); at 8 tubelets they differ (vs 3: 4 → 0.627, `None` → 1.183).
  - Colab check (Q5, replaces the planned T=8 debug step): cells 1–7 on a Tesla T4, code `5155d9f`, print `window_t=3`, 1,540,736 params.
  - `REPO_BRANCH` = this branch for the check, back to `"main"` on the branch before the merge (as D-031 / D-032).
- **Where:** `Train_3D_full.ipynb` cells 2 / 3 / 7, new `tests/test_window_t.py`, `docs/plan/P1_training_pipeline/T02_training_window_t_passthrough.md`, `plan.md` Task Index, S13 note in `docs/skipped_and_future_concerns.md`.
- **Affects:** Training at T ≤ 8 is unchanged (same mask as the default 3; tests prove equal outputs), so D-031 / D-032 runs stay comparable. The `cfg` saved in checkpoints now matches the model (`window_t=3`); run_01 / run_02 checkpoints still say 4 but used `None` / 3 (D-015, D-016). A future T=16 stage (S11) will mask at 3. The evaluation wrapper (`anyup/upsamplers.py`, `window_t=4`, Munther's T03) is unchanged; which value evaluation should use stays open in S13. `train_3d.py` still builds `AnyUp()` with defaults (T03_training retires it).
- **Follow-up (2026-11-26, `main`):** merged into `main` at Muaaz's request (`dfb14dc`, merge commit; 98 tests passed on the merged tree). `docs/context/project_context.md:28` updated (training passes 3 since D-033). `fix/window-t-passthrough` deleted, local + GitHub (tip `b6a6934`, an ancestor of `main`). Munther told by email (drafted for Muaaz).

## D-034 — T03_training: `train_3d.py` retired; `Train_3D_full.ipynb` is the one 3D training entry point
- **Date:** 2026-11-26
- **Branch:** chore/retire-train-3d-script (from `main` `1cec4e7`)
- **Decision:** At Muaaz's request ("do T03"; Q1–Q6 from D-017 / D-018, Munther agreed):
  - `train_3d.py` → `trash can/train_3d.py`, `config/anyup3d_train.yaml` → `trash can/anyup3d_train.yaml` (`git mv`).
  - Deleted `tests/test_smoke_train3d.py`, `tests/test_train_infrastructure.py`, `tests/test_gt_extractor_integration.py` (74 tests of retired code only).
  - Notes: `docs/training_guide.md` (retired, use `Train_3D_full.ipynb`); `docs/plan/P1_experiments/plan.md:39` (answer to Munther's "decide in P2 which training entry point is canonical").
  - Full `pytest` (local CPU): 415 passed / 5 skipped / 2 errors before → 341 / 5 / 2 after; only the 74 IDs of the deleted files removed. The 2 errors are the known `cv2` collection errors.
- **Where:** the files above, `docs/plan/P1_training_pipeline/T03_training_retire_train_3d_script.md`, `plan.md` Task Index.
- **Affects:** Answers the open question in Munther's P1 plan ("Issues for P2"). D-017 / D-018 (plan) carried out as answered. The reusable pieces of `train_3d.py` (atomic checkpoint write, best-checkpoint tracking, `t_k` expansion on resume) are retired with it (Q4); take them from `trash can/` or git history if needed. `checkpoints/anyup3d/` smoke-run files kept (Q5), but a full local `pytest` no longer rewrites them (the smoke test was the cause, D-031 note). Memory note "`test_smoke_train3d.py` fails on Windows" no longer applies. `train.py` (2D) and `train_3d_full.py` (read-only reference, D-012) unchanged. Closed task files that still name `train_3d.py` / `config/anyup3d_train.yaml` stay as historical records.
- **Follow-up (2026-11-26, `main`):** merged into `main` at Muaaz's request (`7820013`, merge commit; full `pytest` 341 passed / 5 skipped / 2 `cv2` errors on the merged tree). `chore/retire-train-3d-script` deleted locally (tip `9973d07`, an ancestor of `main`; never pushed).

## D-035 — Issues-file triage; A4 becomes T06_training (crop-as-target), task file only
- **Date:** 2026-11-26
- **Branch:** main (docs only)
- **Decision:** At Muaaz's request:
  - New `docs/issues & improvements/training_pipeline_issues_triage.md` checks each item of `training_pipeline_issues.md` (unverified list) against `main` `c4e6fcf`.
  - Items are now turned into tasks one by one, each confirmed by Muaaz in chat. Items that match the code exactly become tasks; items whose md text is wrong get the md fixed first.
  - First item, A4 → **T06_training** (`T06_training_crop_as_target.md`), status `todo`. The file records the discussion: the current 2× scheme, what AnyUp 2D does (fixed r = 2, guide at 224, 4 crops per image), the tunables (r and the others), the minimum source size per r (224·r px short side), and paper memory estimates (nothing measured).
  - Issues-file corrections in A4:
    - Exp 3 is 7×7 → 56×56 (8×), not 14 → 56 (4×).
    - "r = 4 (matching Exp 3)" was wrong.
    - Added a Notes bullet: AnyUp 2D trains only at r = 2; r = 4 needs ≥ 896 px, which 720p doesn't have.
- **Where:** `docs/issues & improvements/training_pipeline_issues.md` (A4), the triage file, `docs/plan/P1_training_pipeline/T06_training_crop_as_target.md`, `plan.md` Task Index.
- **Affects:** No code changed. The issues file stays an unverified list apart from the corrected lines. T06's Q&A (dataset, r, guide resolution, K crops, validation r) is open; any run at r ≥ 2 needs an OOM estimate and Muaaz's OK first.

## D-036 — One change per training run (R1 → R2 → R3); T01 Step 6 (R1) settings
- **Date:** 2026-12-02
- **Branch:** `run/t01-lambda-tune` (from `main` `aabe057`)
- **Decision:** At Muaaz's request ("we changed two things at the same time and we want to see if both work"):
  - Each training run changes one thing:
    - R1 = T01_training Step 6: UCF-101, current 2× scheme, λ tuned.
    - R2 = new high-res data, 2× scheme, λ fixed from R1.
    - R3 = new data, crop-as-target (T06_training), λ fixed. R2 is also T06's ablation baseline.
  - R1 settings (T01 Q8–Q11): T4; real defaults (λ 0.2, warmup 5000, T=2 bs 2 / T=4 bs 1 from 0 / 5000, validation every 1000); `max_steps` stays 50,000 (it is the cosine LR `T_max`) and the run is stopped by hand after step 11,000; after λ is chosen, later runs start fresh from the 2D initialization.
  - Exp 2 on the R1 checkpoint skipped (S21).
  - Commented "T01 Step 6" block in `Train_3D_full.ipynb` cell 3 (`experiment_name = "t01_lambda_tune"`). `REPO_BRANCH` stays `"main"`: no `anyup/` code changes.
- **Where:** `Train_3D_full.ipynb` cell 3; `T01_training_temporal_dynamics_loss.md` (Q8–Q11, Step 6, log); `docs/skipped_and_future_concerns.md` (S21); `plan.md` Task Index.
- **Affects:** D-032 (T01's Step 6 is no longer deferred). T06_training's "Depends on" order: real T06 runs come after R1 and after the dataset (A5); implementing T06 needs neither. D-008 branch rule kept (own branch per task).
- **Follow-up (2026-12-02, `run/t01-lambda-tune`):** run renamed `lambda_tuning_run`, with one Drive folder per run (`{DRIVE_ROOT}/lambda_tuning_run/checkpoints` and `.../logs`) instead of `checkpoints/<name>` + `runs/<name>` (Muaaz). Only this run's cell 3 block; other runs keep the old layout.

## D-037 — One Drive folder per run, for all coming runs (both developers)
- **Date:** 2026-12-02
- **Branch:** `run/t01-lambda-tune`
- **Decision:** At Muaaz's request ("I want this one run folder approach in all coming runs … so Munther uses it too"): every run, by either developer, writes all of its output into one Drive folder named after the run, `<DRIVE_ROOT>/<run name>/`.
  - Training (`Train_3D_full.ipynb` cell 3): `cfg.checkpoint_dir = f"{DRIVE_ROOT}/{cfg.experiment_name}/checkpoints"` and `cfg.log_dir = f"{DRIVE_ROOT}/{cfg.experiment_name}/logs"` (TensorBoard, `monitor_history.csv`, dashboards). Old layout: `{DRIVE_ROOT}/checkpoints/<name>` + `{DRIVE_ROOT}/runs/<name>`.
  - Changed in the COLAB OVERRIDES default and in every commented test block that recomputes the paths (T05, T04, T01 debug, T01 Step 6), so uncommenting a block can't bring the old layout back.
  - Experiment notebooks: already one `OUT_DIR` per `RUN_NAME` (and per backbone in Exp 3, T13); no change.
  - Recorded as a rule in `docs/context/project_context.md` (loaded in both developers' sessions).
- **Where:** `Train_3D_full.ipynb` cell 3 (8 lines); `docs/context/project_context.md` (Environment).
- **Affects:** D-036 follow-up (the Step 6 run's folder is now the default layout, not a one-off). Existing Drive folders are not moved: run_01/run_02 checkpoints and the T04/T05/T01 debug runs stay in `checkpoints/<name>/` and `runs/<name>/`, so paths already written in task files, `project_context.md` (run_02 / run_01 checkpoints) and Munther's evaluation notebooks stay valid. New checkpoints (from `lambda_tuning_run` on) are at `<DRIVE_ROOT>/<name>/checkpoints/anyup3d_step….pth`; evaluation code that builds checkpoint paths for them must use that. The local (non-Colab) `TrainConfig` defaults (`checkpoints/anyup3d`, `runs/anyup3d`) are unchanged; every Colab run overrides them.

## D-038 — T07_training: Inter4K is the only training set; all of A5 in one task
- **Date:** 2026-12-03
- **Branch:** `main` (planning only; task branch `fix/training-data-augmentation` not created yet)
- **Decision:** Q&A rounds 1–2 of T07_training: (Q1) all A5 sub-items a–e in this task; unchecked items go to `docs/skipped_and_future_concerns.md` (S22, S23) instead of blocking it; (Q2) branch `fix/training-data-augmentation`; (Q3) **Inter4K** (train split) is the only training set; **UCF-101 is no longer used** (no UCF run or ablation row); DAVIS-2017 is used for the experiments. Train from a downscaled copy on Drive, never decode 4K online. Inter4K facts are unverified (S22); a Colab download-and-analysis notebook will measure them. The temporal stride becomes fps-aware (stride set: Q8); (Q11) dataset code moves to `anyup/data/training/clip_dataset.py` with CPU tests, notebook cell 17 imports it; the notebook clones the repo normally. Rejected: YouTube-VOS 2019 (6 fps train frames), Kinetics-400 (corrupt videos), UCF-101 (low-res, narrow). _(Round 1 kept UCF top-10 as a second dataset; revised the same day, before commit.)_
- **Where:** `docs/plan/P1_training_pipeline/T07_training_data_and_augmentation.md` (Q&A, Dataset section), `plan.md` Task Index, S22–S23.
- **Affects:** Renumbered at the merge with Muaaz's `main` (was D-035; the task was T06_training, now T07_training; S21/S22 → S22/S23). D-036 (Muaaz's run plan): R2 "new high-res data" is this dataset; R1 (T01 Step 6) still trains on UCF-101, which this decision drops for later runs. D-035 / T06_training (crop-as-target) is the A4 task this dataset enables. D-020 (UCF-101 top-10 archive on Drive): no longer used for training. D-001 (stride 4): defined at ~25 fps; to be expressed fps-aware. Training validation currently uses the UCF test split, so it needs a new source (Q10). Opens A4 crop-as-target at r=4 (needs 1080p+). ≈ 800 training clips (< 1,171 UCF top-10) is an overfitting risk to watch in the T05 monitor (D-028). Inter4K licence is CC BY-NC-SA 4.0 (non-commercial).

## D-039 — T07_training step 1: Inter4K probe module + download / analysis / conversion notebook
- **Date:** 2026-12-03
- **Branch:** `fix/training-data-augmentation` (to be created by Monzir; code committed on `main` as `39c5320`, then merged with `origin/main`)
- **Decision:** New `anyup/data/training/video_probe.py` (PyAV + FFmpeg, no torch) with CPU tests `tests/test_video_probe.py`, and `experiments/diagnostics/inter4k_prepare.ipynb`: download the 4K zip once to Drive, probe every clip, seeded 80/10/10 split, an encoding trial (3 H.264 candidates at 1080p: size, PSNR/SSIM, training-like read time), then a one-time resumable conversion saved to Drive every 10 clips. Our own FFmpeg command replaces Inter4K's `resolution_changes.py` (unchecked return codes, likely crash). Tests run on Colab (Cell 2).
- **Where:** the three files above; T07_training task file (Design step 1, Implementation Log).
- **Affects:** D-038 (Inter4K as the training set). `decode_check` is meant to back the loader's failure logging (A5 item d). The encoder is chosen only after the trial numbers come back.

## D-040 — T07_training step 1 simplified: download → 1080p 30 fps → Drive → load check

- **Date:** 2026-12-05
- **Branch:** `fix/training-data-augmentation` (edited on local `main`, uncommitted)
- **Decision:** Monzir: the Inter4K notebook only downloads, converts every clip to 1080p **30 fps** (CRF 18, `slow`, default GOP), saves to Drive in resumable batches of 10, and checks that every converted clip loads from Drive. The 4K probe, the seeded split and the encoding trial are removed from the notebook (module functions and tests stay). `ffmpeg_downscale_cmd` gains `fps=` (60 → 30 keeps every second frame).
- **Where:** `experiments/diagnostics/inter4k_prepare.ipynb` (6 cells), `anyup/data/training/video_probe.py`, `tests/test_video_probe.py`.
- **Affects:** D-039 (no encoding trial; the encoder is fixed without measurement; no split file written yet: Q14's split must be made elsewhere before training). Q8 stride: the data is now 30 fps, so a stride defined at ~25 fps converts with 30 fps.

## D-041 — Inter4K conversion: optional NVIDIA GPU encode + parallel jobs

- **Date:** 2026-12-06
- **Branch:** `fix/training-data-augmentation` (edited on local `main`, uncommitted)
- **Decision:** Monzir: use the GPU when available and run conversions in parallel. `ffmpeg_downscale_cmd(gpu=...)`: `full_lanczos` / `full` (NVDEC + `scale_cuda` + NVENC) or `encode` (CPU decode + Lanczos, NVENC encode); NVENC `p7`, `-cq` = CRF (18). Cell 4 tries the GPU modes in that order on a real clip and uses the first that gives 1080p 30 fps, else the CPU; a clip that fails on the GPU is retried on the CPU. `N_WORKERS` parallel ffmpeg jobs (default 3 on GPU, cores // 2 ≥ 2 on CPU); Drive saves stay in the main thread. Each clip records its `encoder` in the manifest; GPU and CPU clips may share the output folder (same size, fps, codec; manifest config unchanged, so the folder from D-040 resumes).
- **Where:** `anyup/data/training/video_probe.py`, `tests/test_video_probe.py`, `experiments/diagnostics/inter4k_prepare.ipynb` (Cells 2, 4).
- **Affects:** D-040 (encoder no longer always libx264 CRF 18 `slow`; NVENC files at the same quality number are bigger, estimated 1.3–2×, unmeasured). GPU memory estimate ~0.3–0.5 GB per job (unmeasured; Cell 4 prints `nvidia-smi` usage every batch).

## D-042 — T07_training loader: whole videos as consecutive chunks; flip only; work on main

- **Date:** 2026-12-06
- **Branch:** `main` (T07_training moved to `main`; `fix/training-data-augmentation` was never created)
- **Decision:** Monzir: the Inter4K loader brings each video to `data_fps` (default 30), cuts it into consecutive chunks of 16 frames (`TEACHER_T`), drops the leftover, and shuffles all chunks across videos each epoch (seeded). Frames: short side → 256 (aspect kept), random 256×256 crop, horizontal flip p = 0.5 per chunk; no colour jitter. Bad chunks are counted, logged and skipped (no zero padding). Validation: val split, center crop, no flip, fixed order. Training copies the 1080p folder from Drive to local disk first. Colab check skipped (S24).
- **Where:** T07_training task file (Q4–Q10, Q12, Q13); loader module to come (`anyup/data/training/clip_dataset.py`, Q11); `inter4k_prepare.ipynb` `REPO_BRANCH = "main"`.
- **Affects:** D-038 (no random stride: the A5 "random temporal stride" item (c) is replaced by fixed consecutive chunks at a chosen fps; `cfg.frame_stride` and `sample_clip_indices` are no longer used by training); teacher 16-frame fix (D-004–D-006: the teacher still gets 16 frames, now consecutive at 30 fps instead of stride 4 at 25 fps, i.e. 0.53 s instead of 2.4 s of video per clip); T01_training temporal loss (less motion per chunk); A5 colour jitter dropped.

## D-043 — Old UCF loader deleted; Inter4K chunk loader in the training notebook

- **Date:** 2026-12-06
- **Branch:** `main`
- **Decision:** Monzir: "just delete the old loader we dont need that old design anymore, and no need for comparison". `UCF101TopNDataset` / old `build_loader` (Train_3D_full cell 9), `cfg.frame_stride`, and `teacher.sample_clip_indices` / `teacher.assemble_clip` (+ tests) are deleted. Cell 9 now copies the Inter4K 1080p copy to local disk and builds the D-042 chunk loader (`anyup/data/training/clip_dataset.py`); validation uses the Inter4K val split. Q16 regression check dropped.
- **Where:** `anyup/data/training/clip_dataset.py` (new), `tests/test_clip_dataset.py` (new), `anyup/data/training/teacher.py`, `tests/test_teacher_16frame.py`, `Train_3D_full.ipynb` (cells 3, 9, 13).
- **Affects:** teacher 16-frame fix (D-004–D-006): its clip sampler is gone, the 16-frame teacher input stays. `train_3d_full.py` (D-012, read-only export) still shows the old loader; not edited, by D-012. Validation loss is not comparable with earlier runs (other data, ~2× the clips). S24 (no Colab check).

## D-044 — P2_optimization opened; T14 training-step diagnosis; target grid before guide

- **Date:** 2026-12-12
- **Branch:** `optimization`
- **Decision:** Monzir opens P2 (Optimization, his numbering, from T14). Precision changes and the attention rewrite are deferred until a trained model exists to compare against. Direction for training resolution: raise the **target grid** first, input = target / 2; the guide only has to stay bigger than the target and can shrink to fit memory; raise the batch where the frames allow it; use Kaggle's 2 × T4. T14 measures the limits with the real training step on random video (`anyup/data/training/step_profiler.py`, `training/diagnostics/`). Monzir owns this; Muaaz's T06_training (crop-as-target) becomes "review what Monzir did" at T14 close-out.
- **Where:** `docs/plan/P2_optimization/` (plan + T14), `anyup/data/training/step_profiler.py`, `tests/test_step_profiler.py`, `training/diagnostics/T14_step_memory_diag.ipynb`, `training/diagnostics/ddp_step.py`.
- **Affects:** T06_training (ownership, after T14). D-031 / T04_training numbers are the reference for the smoke step. Training geometry in `Train_3D_full.ipynb` (guide 224 → 14², 2×) is unchanged until a run is chosen from T14's results. `CLAUDE.md` says Colab + Drive; Kaggle is now also used for T14 (the notebook supports both).

## D-045 — Training pipeline = crop-as-target (AnyUp 2D scheme); T14 re-targeted; T06_training taken over by Monzir

- **Date:** 2026-12-12
- **Branch:** `optimization`
- **Decision:** Monzir, after comparing our training with AnyUp 2D's code (`train.py`, `BatchMultiCrop`): the 3D training uses the **crop-as-target scheme**. Input = teacher features of the whole view shrunk to the teacher size (real, sharp). Targets = teacher features of K full-detail crops of the view, compared with the output window at each crop. Output (g·r)². This replaces the synthetic blur-2× scheme (blurred 112 px → 7² input, 14² target). T14 measures its limits: r ∈ {2, 3, 4}, guide 224 / 448, teacher 224 / 448 (448 only at r = 2, since Inter4K is 1080p), K ∈ {1, 2, 4}, self-consistency `feat` (ours) vs `guide` (AnyUp 2D's), T, batch, memory methods, DDP. The final values are agreed from the Kaggle results. Multi-backbone training and photometric data augmentation (the other AnyUp 2D differences) are later tasks. T06_training's Q2–Q5 and Q7 are changed (old → new) and its status is "review what Monzir did".
- **Where:** `docs/plan/P2_optimization/T14_training_step_memory_diagnosis.md`, `docs/plan/P1_training_pipeline/T06_training_crop_as_target.md`, both Task Index tables, `anyup/data/training/step_profiler.py`, `tests/test_step_profiler.py`, `training/diagnostics/`.
- **Affects:** D-044 (T14's geometry "target grid N, teacher at 16·N px, input N/2" is dropped the same day; that notebook was never run). D-035 / D-038 (T06's provisional answers Q2–Q5, Q7). D-036 run order: R3 was "T06 after R1 and R2"; whether R1 / R2 still run first is not decided here.

## D-046 — T14: AnyUp 2D's resolutions are the baseline; downgrade batch → K → resolution

- **Date:** 2026-12-12
- **Branch:** `optimization`
- **Decision:** Monzir: treat AnyUp 2D as the best case and downgrade only where it does not fit. The baseline matches AnyUp 2D in resolutions and comparison sizes only: view 448, input 14×14, 4 crops → 14×14 GT, output 28×28, guide 224, self-consistency at 224×224, batch 4. Our augmentation and training settings are kept. When it does not fit, memory methods are tried first, then batch 4 → 2 → 1, then K 4 → 2 → 1, then resolution (self-consistency 224² → 112² → 56² → 28², then guide 224 → 112; that reading of "resolution" is to confirm). The settings beyond AnyUp 2D (r 3 / 4, guide 448, teacher 448) are tried only on top of what fits.
- **Where:** `anyup/data/training/step_profiler.py` (`EXACT_2D`, `ladder`, `ladder_sweep`, `upgrade_sweep`), `tests/test_step_profiler.py`, `training/diagnostics/T14_step_memory_diag.ipynb`, `training/diagnostics/ddp_step.py`, T14 task file.
- **Affects:** D-045 (T14's grid sweep over r / guide / teacher / K becomes the ladder + upgrades; the test values stay the same, the order and baseline change). T06_training Q2–Q5 / Q7 ("chosen from T14's numbers") unchanged.

## D-047 — T14 result: train at AnyUp 2D resolutions with T = 4 and gradient checkpointing

- **Date:** 2026-12-12
- **Branch:** `optimization`
- **Decision:** Monzir, from the T14 Kaggle run (2 × T4): keep every AnyUp 2D resolution (view 448, crops 224 → 14², output 28², guide 224, self-consistency at 224², teacher 224, r 2) and train with **T = 4 frames, gradient checkpointing, batch 2 per GPU, K = 4** (8.33 s/step, 8.5 GiB on a T4). T = 8 / 16 do not fit at these resolutions. This setup is for checking the loss and monitoring progress on Kaggle T4s; if nothing looks wrong, the real run moves to a paid GPU. All measured options are kept in `results/T14/kaggle_manual_20261212/README.md`.
- **Where:** `results/T14/kaggle_manual_20261212/`, `docs/plan/P2_optimization/T14_training_step_memory_diagnosis.md`.
- **Affects:** D-046 (the ladder's result: only the batch is downgraded, 4 → 2, with checkpointing). D-045 / T06_training Q2–Q5, Q7 (now answered: r 2, guide 224, teacher 224, K 4; the sc variant feat vs guide is still open). D-036 run order (R1 / R2 before T06) still not decided.

## D-048 — T15: crop-as-target training as a DDP script + Kaggle notebook; sc = guide with AnyUp 2D's augmentation list

- **Date:** 2026-12-12
- **Branch:** `training_notebook`
- **Decision:** Monzir (T15 Q&A):
  - **Code layout:** the crop-as-target step moves into `anyup/data/training/crop_step.py`. Training runs as a `torchrun` DDP script (`training/train_crop.py`), launched from a new Kaggle notebook (`training/Train_3D_crop.ipynb`). `Train_3D_full.ipynb` stays as the old baseline.
  - **Where it runs:** on Kaggle, with outputs in `/kaggle/working/<run>/`. Inter4K is uploaded once from Colab as a private Kaggle Dataset.
  - **Self-consistency:** configurable, default `guide`: AnyUp 2D's method on our model, with AnyUp 2D's exact augmentation list, one draw per clip.
  - **Windows per clip:** configurable (1 or 2 windows from the 16-frame teacher pass); both are to be compared as a result.
  - **Training settings:** the current loss weights; initialisation from AnyUp 2D's weights.
  - **Check run:** ~3000 steps. Validation uses the same loss on fixed val crops.
  - **Tuning:** all hyperparameter tuning is listed in the P2 plan, for after the check run.
  - **T06_training:** T15 implements it.
- **Implementation note:** the cross-attention's `out_proj` (weight, bias) is frozen in T15 training (`crop_step.freeze_unused`). AnyUp uses only the attention weights of `nn.MultiheadAttention`, so these two tensors never get a gradient (checked by a test). Freezing them changes nothing in training and lets DDP run without `find_unused_parameters`.
- **Where:** `docs/plan/P2_optimization/T15_crop_training_notebook.md`, `docs/plan/P2_optimization/plan.md` (follow-ups); code: `anyup/data/training/crop_step.py`, `crop_train.py`, `clip_dataset.py`, `training/train_crop.py`, `training/Train_3D_crop.ipynb`, `training/upload_inter4k_kaggle.ipynb`.
- **Affects:** D-047 (implements it). D-045 / T06_training (T15 implements it; T06 is closed when T15 is done). D-028 (the monitor runs on rank 0 only). D-037 (the run-folder layout on Kaggle is `/kaggle/working/<run>/`). D-036 (R1 λ tuning moves into the P2 tuning follow-up). CLAUDE.md's "Colab + Drive" rule (T15 runs on Kaggle, with a Colab path switch).

## D-049 — Data loader workers start by `forkserver`, not `fork`

- **Date:** 2026-12-13
- **Branch:** `training_notebook`
- **Decision:** Monzir approved. With `fork` (default before Python 3.14, so on Kaggle), loader workers hang forever if the same process has already decoded a video itself. This hit the tests, not training. `clip_dataset.worker_context` now selects `forkserver`. Same data; ≈ 1 s more per loader start.
- **Where:** T15; `anyup/data/training/clip_dataset.py`, `crop_train.py`, `tests/test_clip_dataset.py`.
- **Affects:** Muaaz's loader (T07_training), so also `Train_3D_full.ipynb`. A script that builds a loader needs an `if __name__ == "__main__":` guard.

## D-050 — T15 runs end with an automatic report (graphs, checkpoint tests, verdict)

- **Date:** 2026-12-13
- **Branch:** `training_notebook`
- **Decision:** Monzir asked for graphs and tests that show whether the training works and the setup should be kept. Notebook cell 8 runs `training/crop_report.py`: it tests the checkpoints on fixed clips against the AnyUp 2D start and bilinear. Every training step is logged to `logs/steps.csv`. The check limits are rules of thumb chosen by the assistant, not tuned.
- **Where:** T15; `anyup/data/training/crop_report.py`, `crop_train.py`, `training/Train_3D_crop.ipynb`, `tests/test_crop_report.py`.
- **Affects:** D-048 (adds to the check run; no change to the training step). D-028 (the monitor and its dashboard stay as they are).

## D-051 — Exp 3 runs on Kaggle with the T15 step-3000 checkpoint (VideoMAE only)

- **Date:** 2026-12-14
- **Branch:** `training_notebook`
- **Decision:** Monzir: test the step-3000 weights with Exp 3 before trying any training change. The notebook gets a Kaggle path next to the Colab one; results go to `/kaggle/working/exp3_<checkpoint name>/`. `BACKBONES` is set to VideoMAE only to keep the run short (assistant's choice; add `"swin_t"` back for the zero-shot run). Protocol settings unchanged (T13).
- **Where:** T15; `experiments/exp3_label_propagation.ipynb` (cells 0–3, 6).
- **Affects:** T13 (same Exp 3 settings; its first full GPU run). D-029 (Exp 3 now clones `training_notebook`).

## D-052 — Exp 3 moves to a dense video backbone: V-JEPA 2.1 ViT-L

- **Date:** 2026-12-14
- **Branch:** `training_notebook`
- **Decision:** Monzir: the Exp 3 backbone must be a video encoder that works for segmentation; V-JEPA 2.1 ViT-L chosen over RVM (JAX weights), ReferFormer's Video Swin (fine-tuned for text-prompted segmentation) and DINOv2 (image model). Frozen VideoMAE is weak at this task in the literature too (RVM paper: ViT-B 50.6 J&F vs DINOv2-S 62.4). First run: 5 clips, same 448² → 112² setting as VideoMAE.
- **Where:** T16; `anyup/backbones.py` (`vjepa21`), `tests/test_vjepa21_adapter.py`, `experiments/exp3_label_propagation.ipynb`.
- **Affects:** D-051 (the notebook's default backbone is now `vjepa21`, on 5 clips). T13 (VideoMAE and Swin-T stay selectable). The training backbone (VideoMAE) is unchanged; whether to change it is decided after this run.

## D-053 — Exp 3 at V-JEPA 2.1's own input size, upsampled beyond its grid

- **Date:** 2026-12-14
- **Branch:** `training_notebook`
- **Decision:** Monzir: use the best input resolution for the backbone and test the upsamplers beyond the backbone's own output grid. Stage 1: backbone alone with the paper's settings on 30 clips (target 0.687), fed per frame and as 16-frame clips. Stage 2: bilinear / AnyUp 2D / AnyUp3D at 4× the grid on 5 clips, AnyUp3D 4 feature frames per call, two GPUs. New notebook (assistant's choice) because the matching protocol differs from T13's.
- **Where:** T16; `experiments/exp3_vjepa_upsampling.ipynb`, `anyup/exp3_highres.py`, `anyup/davis.py` (`propagate_labels_local`), `anyup/backbones.py`, `tests/test_exp3_highres.py`.
- **Affects:** D-052 (its 448² setting stays in `exp3_label_propagation.ipynb`; scores of the two notebooks are not comparable). If stage 1 reproduces the paper, this can replace the T13 protocol (to decide).

## D-054 — Exp 3 diagnosis: first-mask labels were read at the cell corner; controls with published scores

- **Date:** 2026-12-14
- **Branch:** `training_notebook`
- **Decision:** Monzir asked for a diagnosis notebook instead of the full experiment. It runs two models with published scores through our matching, the published DINOv3 matching code, and V-JEPA 2.1 one change at a time. While writing it, a bug was found: `_label_maps_frame0` reads the top-left pixel of each grid cell, so every mask is shifted by half a cell. The corrected sampling is an option for now (default unchanged). Making it the default is decided after the run.
- **Where:** T16; `anyup/exp3_diagnosis.py`, `anyup/davis.py` (`label_sampling`), `tests/test_exp3_diagnosis.py`, `experiments/diagnostics/exp3_vjepa_diagnosis.ipynb`.
- **Affects:** D-053 and every Exp 3 result so far (T05, T11 incl. its grid ceilings, T13, T16): all used the shifted labels. The shift is smaller on finer grids, so native grid vs upsampled comparisons favoured upsampling; methods on the same grid shared the same shift.

## D-055 — Frame-0 labels at the cell centre only; upsampling test on per-frame V-JEPA features

- **Date:** 2026-12-15
- **Branch:** `training_notebook`
- **Decision:** The T16 diagnosis (30 clips) showed that the corner sampling caused the whole gap to the paper: with centre sampling V-JEPA 2.1 gives 0.684 (each frame alone) to 0.693 (`context_fullrate`), paper 0.687; the controls match their published scores (DINOv2-g −0.006, DINOv3-S −0.015). Monzir: forget the old results, use the published way forever. The corner option is removed: `_label_maps_frame0` always reads the cell centre (nearest-exact), in `propagate_labels` and `propagate_labels_local` alike; the diagnosis module loses its `…_oldlabels` runs. The upsampling notebook now feeds `context_fullrate` features (one per frame) to every upsampler; AnyUp3D is run with the guide (f, f) per feature frame (2:1, as in training) and (f) (1:1); 2 clips first (Monzir).
- **Where:** T16; `anyup/davis.py`, `anyup/exp3_diagnosis.py`, `anyup/exp3_highres.py` (`frame_chunks`, `upsample_clip(repeat_guide=)`), `tests/test_davis.py`, `tests/test_exp3_diagnosis.py`, `tests/test_exp3_highres.py`, `experiments/exp3_vjepa_upsampling.ipynb`.
- **Affects:** overrides D-054's "default unchanged". `propagate_labels` (Exp 3 of T05/T13) no longer reproduces the old Exp 3 code: its regression test now uses centre labels in the reference. Every earlier Exp 3 number (T05, T11, T13, T16 stage 2, and anything reported from them) is superseded and must be rerun before use. The saved `exp3_vjepa_diagnosis.ipynb` is a run record; rerunning it as is would fail at the `_oldlabels` lines.

## D-056 — T16 closed: evaluation fixed, AnyUp3D training is the next stage; branch to `main`

- **Date:** 2026-12-15
- **Branch:** `training_notebook` (Monzir merges it into `main` so that Muaaz continues from there)
- **Decision:** T16 is closed. Findings: (1) with centre labels (D-055) our Exp 3 matching reproduces published scores (DINOv2-g, DINOv3-S, V-JEPA 2.1 ViT-L 0.684–0.693 vs 0.687); (2) on V-JEPA 2.1 480p → 120×216 (28 clips, mean of per-clip J&F) native 0.751, bilinear 0.740, AnyUp 2D 0.766, AnyUp3D step 3000 0.680 (below AnyUp 2D on 26/28 clips, mostly at boundaries); (3) so the evaluation and the backbone are no longer the problem; AnyUp3D's training is. Next stage: AnyUp3D training (T15, P2_optimization), with `experiments/exp3_vjepa_upsampling.ipynb` as the check for each new checkpoint (target: above AnyUp 2D).
- **Where:** T16 (Summary section), `docs/plan/P1_experiments/plan.md` (T16 row, Immediate Next Step), `docs/context/project_context.md` (Exp 3 line, label gotcha), T15 log; S27–S29.
- **Affects:** P1 plan's target "beat AnyUp2D on VideoMAE 448 → 112²" gets a second, trusted target on V-JEPA 2.1 (the VideoMAE numbers need a rerun first, S29). Open: S27 (official 30-clip numbers), S28 (AnyUp3D collapse on some clips).

## D-057 — Training docs brought up to date; training issues list v2

- **Date:** 2026-12-17
- **Branch:** `main` (docs only, no code)
- **Decision:** Monzir asked to update Muaaz's training task files with what was done since 2026-12-06, check which questions in them are still valid, and write a new issues list. No new technical decision is made here; this records the status:
  - New `docs/issues & improvements/training_pipeline_issues_v2.md`: status of every v1 item against `main` `d03152e`, open issues that likely cause the gap to AnyUp 2D (B1–B8: one training backbone, temporally blurred 2D start, self-consistency without effect, λ and motion, 0.13 s windows, which 2D weights, r = 2 only, early saturation), open bugs / housekeeping (C1–C7), the questions table (D) and a suggested order (E, not decided). The v1 list and its triage stay as history.
  - Muaaz's `plan.md` (status paragraph, Task Index rows T01 / T06 / T07), T01_training (Step 6 / R1 no longer applies), T06_training (final values as built by T15; which Q&A answers still apply), T07_training (loader used by T15; split done; S24 partly checked).
  - Skipped items: S17 checked (T15 GPU `grad_norm` median 0.063, max 1.13); notes on S11, S12, S15 (no skipped steps), S21 (no longer applies), S22 (split written), S24 (data wait 0.01 s on Kaggle).
- **Where:** the files above; `docs/skipped_and_future_concerns.md`.
- **Affects:** D-036 (R1 → R2 → R3 order) no longer applies: R1 / R2 never ran, T15 went straight to crop-as-target on Inter4K. D-034 ("one training entry point") was already overridden by D-048. T01_training Q8–Q11 and T06_training's provisional Q&A are superseded (recorded in their logs, answers not edited). Still open for Monzir: which 2D weights to use for init and baseline (T15 log, v2 B6); judging the T15 loss curves (T15 Done When). For Muaaz: the T15 code review that closes T06_training.

## D-058 — AnyUp 2D paper checkpoint is the only 2D weights file

- **Date:** 2026-12-17
- **Branch:** `main` (uncommitted)
- **Decision:** Monzir: use the original AnyUp 2D paper weights (`weights/anyup_paper.pth`, SHA-256 `9d035c0f…022901b2`, release `checkpoint`) for everything, and drop the other files. Deleted (`git rm`): `weights/anyup_2d.pth` and `weights/anyup_multi_backbone.pth` (byte-identical, `b6cc407d…`, release `checkpoint_v2`), and `weights/anyup3d_init.pth` (built from multi-backbone, D-013; `tests/conftest.py` regenerates it from the 2D default when missing). References switched to `anyup_paper.pth`: `anyup/data/training/crop_train.py` (default init), `training/train_crop.py` (comment), `training/Train_3D_crop.ipynb` cell 2, `Train_3D_full.ipynb` (default and Colab path, now the repo copy `/content/anyup/weights/anyup_paper.pth`), `tests/conftest.py`, docstrings of `tests/test_weight_loading.py` and `scripts/load_2d_weights.py`, `docs/colab_training_guide.md`. Both checkpoints have the same 73 tensor names and shapes (checked from the pickles, without torch), so the init loader is unchanged.
- **Not changed:** history (earlier DECISIONS entries, task logs, `results/`), `train_3d_full.py` (read-only snapshot, D-012), `trash can/`, and `README.md` (upstream AnyUp's text about its torch.hub models).
- **Where:** the files above; `docs/issues & improvements/training_pipeline_issues_v2.md` B6; T15 log.
- **Affects:** D-013 (the init test file is regenerated from the paper weights). D-011 (test default 2D file). T15 / D-048 Q8 (init file): `t15_check_01` started from the multi-backbone weights, the next run from the paper weights, which are also the Exp 0–3 AnyUp 2D baseline (`anyup/upsamplers.py`). Not run here: pytest and an init load (no torch on this machine); the next Kaggle smoke test (cell 5) loads the new init.

## D-059 — Muaaz's T15 code review applied; T06_training closed

- **Date:** 2026-12-17
- **Branch:** `main` (committed as `9a13a37`, also on `new-experiments`)
- **Decision:** Muaaz reviewed T15's code at `d03152e` (geometry, ordering, augmentation list, `out_proj` freeze, training loop: correct). Monzir's answers to the six findings: (1) DDP bad-batch hang and (3) stale `REPO_BRANCH` in three notebooks: **Muaaz fixes them** (his branch). (2) init ≠ baseline: already resolved by D-058; the two-file comparison is skipped (S30) and `t15_check_01` is a development / debug run only. (4) per-item re-seed with `num_workers=0`: not applicable, training always uses loader workers; no change. (5) odd val count on 2 GPUs: **fixed** (startup error; warning in `validate`). (6) `RandomSolarize(0.9)`: kept, identical to AnyUp 2D. T06_training → done. Also from Muaaz: R1 (T01_training Step 6) cancelled; he opens T08_training (temporal loss review) and T09_training (λ tuning, after T08); λ tuning comes later, its owner is not decided yet.
- **Where:** `anyup/data/training/crop_train.py`; T15 log; T06_training; T01_training log; Muaaz's `plan.md`; P2 `plan.md` (tuning list); `docs/issues & improvements/training_pipeline_issues_v2.md` (B4, B6, C8–C11, D, E); S30.
- **Affects:** D-057 (the open "T15 code review that closes T06_training" is done). D-058 (finding 2 confirms it; S30 added). D-036 / D-048: R1 is now cancelled, not only "no longer applies". Not run: pytest (no torch on this machine).

## D-060 — T08_training / T09_training task files; R1 and T06 branches deleted; TGM feasibility analysis

- **Date:** 2026-12-17
- **Branch:** `main` (docs only, uncommitted; no task branches yet)
- **Decision:** Muaaz. Adds what D-059 (Monzir's record of the same decisions: R1 cancelled, T08 / T09 opened) does not cover:
  - Branches deleted locally and on GitHub: `run/t01-lambda-tune` (`0402abd`, already in `main` via `f6b3527`) and `feat/t06-crop-as-target` (`39fd3eb`: T06 provisional Q&A and draft design, superseded by D-045 / D-047 / D-048). Muaaz reports the R1 Colab run had already stopped; Drive `lambda_tuning_run/` left as is.
  - Task files written: `T08_training_temporal_loss_review.md` (status Q&A) and `T09_training_lambda_tuning.md` (todo, after T08).
  - T08's first related work, Temporal Gradient Matching (Video Depth Anything, CVPR 2025), analysed against the code (no code changed). Main findings: the current temporal dynamics loss (D-032) is already signed feature-space TGM (L2² on unit-normalized features); the RGB-gated loss is not in the objective (removed by T01); at T = 4 there is one tubelet pair per window; a vector-magnitude term targets the measured under-motion (0.37×) but must stay next to a signed term.
- **Where:** `docs/plan/P1_training_pipeline/` (`plan.md` Task Index, T08, T09).
- **Affects:** D-059 (same decisions; this entry only adds the branch deletions, the task files and the analysis). D-058: `t15_check_01` started from the multi-backbone weights, so it cannot be the E0 baseline of T08's ablations. D-032 (the temporal loss may change under T08). D-048 / P2 tuning list (T09 overlap, owner open). This entry was first written as D-057 locally; renumbered because Monzir's D-057 – D-059 landed first.

## D-061 — T10_training: review finding 1 was a false alarm (no DDP hang); bad-chunk logging on every GPU; `REPO_BRANCH` → `main`

- **Date:** 2026-12-17
- **Branch:** `fix/t15-review-fixes` (from `main` `9a13a37`; not pushed)
- **Decision:** Muaaz. (1) The DDP bad-batch hang from his T15 review (finding 1, issues v2 C8) does not exist: a new 2-process CPU test (`tests/test_crop_train.py::test_ddp_bad_batch_on_one_rank`: spawn, gloo, file store; rank 1's 2nd batch forced all-bad) passes on the unchanged code; the skipping rank takes its next batch and joins the same step, since every collective in `run()` is keyed on `step`. The planned per-step all-reduce is dropped (T10 Q5). Fixed instead: bad chunks are printed by the rank that had them (also partly bad batches) and summed over ranks at log points (step line `bad chunks [r0, r1]`, TensorBoard `data/bad_chunks_all_ranks`; `data/bad_chunks_rank0` kept). (3) `REPO_BRANCH = "main"` in `training/Train_3D_crop.ipynb`, `experiments/exp3_label_propagation.ipynb`, `experiments/exp3_vjepa_upsampling.ipynb`.
- **Where:** `anyup/data/training/crop_train.py` (`run`), `tests/test_crop_train.py`, the three notebooks; T10_training; issues v2 C8 / C9; T15 log; S31.
- **Affects:** D-059 (findings 1 and 3 assigned to Muaaz; finding 1's premise was wrong, so C8 no longer has to be "in before the long run"). D-048 (T15 code: logging only, training computation unchanged). D-051 / D-052 (the Exp 3 notebooks cloned `training_notebook`; now `main`). Not verified on Kaggle / NCCL (S31).


## D-062 — T08_training Q&A round 1: keep the current temporal loss and add A' (vector-magnitude matching); 3 runs after Monzir's order

- **Date:** 2026-12-17
- **Branch:** `main` (docs only); planned code branch `feat/t08-temporal-loss`, created after Monzir answers
- **Decision:** Muaaz. TGM is not ported as written. (Q2) Free test first: A, A', C as extra metrics in `crop_report._metrics`, inference only. (Q3/Q4) Runs: E0 = new baseline from `anyup_paper.pth`, E−1 = λ_temporal 0 (a measurement, not a candidate), E1 = E0 + A' on top of the kept signed temporal loss; B, C, E4/E5 dropped for now. (Q5) Temporal share stays ≈ 24 %, split 12 / 12 between the current loss and A'; λ values calibrated on E0's final checkpoint; A' uses the same 1000-step ramp. (Q6) Main score Exp 3 J&F on V-JEPA 2.1 (F separately), guardrails motion / temporal error / rec / Exp 2; motion wins if the J&F drop is within noise (noise threshold not fixed yet). (Q7) Kaggle 2 × T4, 3000 steps, one seed. (Q8) Message Monzir before any code. (Q10) Follow Monzir's order (issues v2 E): T08 runs in his step 3. (Q11) `data_fps` stays on his tuning list. (Q1) Muaaz picks further related work himself.
- **Where:** `docs/plan/P1_training_pipeline/T08_training_temporal_loss_review.md` (Q&A).
- **Affects:** D-060 (T08 scope: now a concrete run plan). D-032 (the T01 temporal loss stays; in E1 only, `lambda_temporal` 0.2 → ≈ 0.1). D-059 (temporal λ ownership still open; asked in the message to Monzir). D-058 (E0 must start from `anyup_paper.pth`). Monzir's issues v2 B2 / B4 / B5 / E (order followed; fps left to him).

## D-063 — T08_training: related-work review closed at TGM; Monzir's answers on E0, λ, Kaggle, file edits

- **Date:** 2026-12-21
- **Branch:** `main` (docs only, uncommitted)
- **Decision:** Muaaz (Q8 points relayed from Monzir). (Q1) No other papers for now; T08's related-work review ends with TGM. (Q8) E0 is one shared baseline run on Kaggle 2 × T4, run by Monzir; Monzir owns the temporal λ; Monzir handles the Kaggle account; Muaaz may edit Monzir's T15 files (`crop_step.py`, `crop_train.py`, `crop_report.py`, `Train_3D_crop.ipynb`) on `feat/t08-temporal-loss`. Follow-ups (Muaaz, same day): Monzir's B2 row goes into `crop_report.py` on `main` first, then the T08 branch; E1's λ values are computed by Muaaz on E0's final checkpoint and approved by Monzir; T09_training is kept and handed to Monzir; A' is named `tgm_mag` in code and logs. Module `anyup/data/training/tgm_loss.py`, plain vector norm (no smooth eps); `lambda_tgm_mag` defaults to 0 and the term is not computed at λ = 0. Design approved by Muaaz; Monzir runs E0, E−1, E1 and the free-test report. T08 status → blocked until Monzir's B2 row is on `main`. On the T08 branch `Train_3D_crop.ipynb` clones `feat/t08-temporal-loss` (back to `main` at merge); Monzir names the runs; E0's teacher / `data_fps` to be confirmed with him. E0 runs from the T08 branch with `tgm_mag` λ = 0, so E0, E−1 and E1 share one code version (E0 waits for the T08 code + λ = 0 regression check). Correction: the TGM analysis's "smooth norm fixes the zero gradient at a frozen output" is wrong (torch check: zero gradient at Δ = 0 either way); the kept signed loss covers that case. Housekeeping: merged branch `fix/t15-review-fixes` deleted locally and on GitHub.
- **Where:** `docs/plan/P1_training_pipeline/T08_training_temporal_loss_review.md` (Q1, Q8, log).
- **Affects:** D-062 (Q1 "Muaaz picks papers" → closed; Q8 answered except the `crop_report` order). D-059 / D-060 (temporal λ owner, open there → Monzir; T09_training handed to him; E1's λ 0.2 → ≈ 0.1 needs his approval). D-061 (T10 branch now deleted). D-064 (merged from `new-experiments` later, see D-075): its "λ tuning not assigned" is overridden; Monzir owns it.

## D-064 — Training docs gaps fixed; V-JEPA teacher on hold; λ tuning unassigned

- **Date:** 2026-12-17
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: (1) the V-JEPA 2.1 teacher run (issues v2 B1, option b) stays the next step, but **waits for the new temporal loss** (from Muaaz's T08_training); it cannot be done before that. (2) λ tuning is for later and is **not assigned to anyone** (neither Muaaz's T09_training nor the P2 tuning list). Doc gaps fixed: the B1 "next step" line from commit `2368ab4` was lost when `9a13a37` was built on `4a962ba` and is restored; T15 log said solarize is C12, it is C11; D-059 Branch said uncommitted; T08_training row added to Muaaz's Task Index (T09_training gets no row while λ tuning is unassigned); issues v2 header now names `9a13a37`.
- **Where:** `docs/issues & improvements/training_pipeline_issues_v2.md` (header, B1, B4, E); T15 log; D-059; Muaaz's `plan.md` (status paragraph, Task Index); P2 `plan.md` (tuning list); T01_training log.
- **Affects:** D-059 (the T09_training ownership of λ tuning no longer holds; its Branch field corrected). D-057's suggested order (issues v2 E, step 2) is now on hold. _(Part (2) overridden by D-063, see D-075.)_

## D-065 — T15 closed: loss curves judged, the loss function is too random

- **Date:** 2026-12-17
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir judged the `t15_check_01` loss curves (T15's last open Done When item): the loss function is too random; AnyUp3D is trained again after it is fixed, with the new temporal loss from Muaaz's T08_training. The crop-as-target pipeline (T15 code) stays. T15 → done.
- **Where:** T15 (status, Done When, log); P2 `plan.md` Task Index; `docs/issues & improvements/training_pipeline_issues_v2.md` (D table).
- **Affects:** D-056 / D-057 (T15 open items closed). D-064: the V-JEPA teacher run and the next training run both wait for T08_training. Still not run: pytest on the D-059 code change (`9a13a37`).

## D-066 — Per-frame AnyUp 2D row in the training report dropped

- **Date:** 2026-12-17
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: the proposed per-frame AnyUp 2D reference row in `crop_report.py` (issues v2 B2, §E step 1; proposed as T17, never opened) is not needed. Removed from the suggestions; T17 stays unused.
- **Where:** `docs/issues & improvements/training_pipeline_issues_v2.md` (B2, E).
- **Affects:** D-057's suggested order (§E step 1). The `window_t = 0` warm-up check in B2 stays as a suggestion.

## D-067 — DDP test fixed for the odd-val-split check; T15 reopened

- **Date:** 2026-12-17
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Kaggle pytest on `12fa1e8`: 34 passed, `test_ddp_two_processes_cpu` failed, because the D-059 startup check refuses the test's 1-video val split over 2 processes. Monzir: give the DDP test its own 20-video fixture (val 2), test the check itself in the same test (10-video set must fail with the check's message), and reopen T15 until the fixed tests pass on Kaggle.
- **Where:** `tests/test_crop_train.py` (`videos_even_val`, `_torchrun_2`, `test_ddp_two_processes_cpu`); T15 (status, Done When, log); P2 `plan.md`; issues v2 (C10, D table).
- **Affects:** D-059 (finding 5's check is now tested). D-065 (T15 → in progress again; the curve verdict stands).
- **Result (same day):** Kaggle pytest on `ab027b7` (contains the fix): 35 passed in 122 s. T15 → done.

## D-068 — New benchmarks: three video backbones on three tasks (T18)

- **Date:** 2026-12-18
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir picked three published benchmarks beyond Exp 3, each with a different video backbone and task. (A) VideoMAE-B, label propagation on JHMDB (PCK@0.1) and VIP (mIoU), plus DAVIS. Protocol and published numbers from the RVM paper; the official propagation code is vendored. The propagation radius is scaled with the grid. (B) CogVideoX-2B, zero-shot point tracking on TAP-Vid (DiffTrack). (C) 4DS-B-dist-e, ScanNet depth with the released readout. First deliverable: one smoke-test notebook on a Kaggle T4 that matches the official code on a small subset. The team writes the full notebooks.
- **Where:** `docs/plan/P3_new_benchmarks/` (moved there by D-069).
- **Affects:** P1 Phase C "backbone generality" (now has concrete benchmarks). _(The note that C needs a retrained readout was wrong, see D-069.)_

## D-069 — New plan P3 for the new benchmarks; check notebook first

- **Date:** 2026-12-19
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: the new benchmarks get their own plan. First one check notebook in `experiments/diagnostics/` that runs all three pipelines in one go, then one final notebook per experiment (T19–T21). Without AnyUp, each setup must be the paper's: same resolution, test set and settings. After reading the official code in full: benchmark C has a published number for the released checkpoint (AbsRel x10 = 1.21), and its readout takes upsampled features without retraining.
- **Where:** `docs/plan/P3_new_benchmarks/plan.md`, `T18_new_benchmarks_check.md`; T18 row removed from the P1 Task Index.
- **Affects:** D-068 (placement, notebook location, the two facts about C). `CLAUDE.md` still calls P3 "scaling data and backbones"; that plan was never opened and takes the next free number.

## D-070 — New benchmarks: ViT-L only, T4 for everything; check notebook written

- **Date:** 2026-12-19
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: benchmark A uses VideoMAE ViT-L only (the checkpoint in the official code, with published results). Every run, the final ones included, is on a T4; a gap to the paper in B can then come from the missing native bf16 or from the setup, and is reported that way. GPU memory estimates approved. The paper's exact ScanNet clips were asked for; they are not published, so C's clip choice stays open for T21.
- **Where:** `anyup/benchmarks/`, `tests/test_benchmarks.py`, `experiments/diagnostics/new_benchmarks_check.ipynb`, T18 (Q&A, design, log), P3 `plan.md`. Nothing has been run yet.
- **Affects:** D-068 (VideoMAE-B → ViT-L).

## D-071 — First check run of the new benchmarks: two check bugs fixed

- **Date:** 2026-12-19
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Both failures of the first Kaggle run came from the check code, not from the pipelines. JHMDB checks now use all 5 clips (one clip alone can give NaN in the official PCK); the report initialises CUDA before it resets the memory counters (this stopped C). Not rerun yet.
- **Where:** `anyup/benchmarks/check_a.py`, `anyup/benchmarks/report.py`; results in T18's log.
- **Affects:** D-070 (nothing there changes).

## D-072 — New benchmarks stay at 4×; faster matching; one-frame AnyUp3D test in B

- **Date:** 2026-12-19
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: keep the 4× grid (comparable with Exp 3) and speed up the matching of benchmark A (both GPUs, only cells within the search radius, same result); add AnyUp3D with one frame per call to B to find the cause of the tracking drop. Not run yet.
- **Where:** `anyup/benchmarks/rvm_label_prop.py` (`propagate_fast`), `check_a.py` (A8), `check_b.py`, `tests/test_benchmarks.py`, `new_benchmarks_check.ipynb`, T18 log.
- **Affects:** D-070, D-071 (nothing there changes).

## D-073 — Benchmark A reproduces the paper; old matching removed

- **Date:** 2026-12-20
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** On the full test sets without AnyUp, benchmark A gives the RVM paper's numbers (DAVIS 54.36 / 54.3, JHMDB 45.09 / 45.1, VIP 18.90 / 18.9). The faster matching passed its check against the old one (99.9994 % equal labels, 3× faster), so `propagate_blocks` is removed, as planned in D-072. The fp16 shortlist stays off until Monzir decides.
- **Where:** `anyup/benchmarks/rvm_label_prop.py`, `check_a.py`, `tests/test_benchmarks.py`; results in T18's log.
- **Affects:** D-072 (its open check is done).

## D-074 — P3 paused: three final notebooks written, back after training on these backbones

- **Date:** 2026-12-20
- **Branch:** `new-experiments` (uncommitted)
- **Decision:** Monzir: write down what is missing, write the three final notebooks, close T18, and come back after AnyUp is trained on these backbones. The notebooks save each clip and continue over several Kaggle sessions; a new checkpoint only adds its own row. They have not been run.
- **Where:** `experiments/benchA_label_propagation.ipynb`, `benchB_point_tracking.ipynb`, `benchC_scannet_depth.ipynb`; `anyup/benchmarks/` (`results.py`, `run_b.py`, `run_c.py`, `prepare_scannet.py`, extended `rvm_label_prop.py`, `videomae_official.py`, `difftrack.py`); `docs/plan/P3_new_benchmarks/` (`next_steps.md`, T18–T21, `plan.md`); S32–S34.
- **Affects:** P2 (a training run on these backbones is now planned; which ones and how is open, see `next_steps.md`). D-072, D-073 (their open choices moved to `next_steps.md`).

## D-075 — Merge `new-experiments` into `main`: IDs renumbered; Monzir owns λ tuning

- **Date:** 2026-12-23
- **Branch:** `main` (merge of `new-experiments`)
- **Decision:** Both branches had used D-060–D-063 and S31. Monzir: keep `main`'s (pushed); `new-experiments`' D-060…D-070 → D-064…D-074 and S31…S33 → S32…S34, with every reference on that side updated. Monzir confirms he owns λ tuning (D-063 over D-064 (2)). Conflicts: issues v2 C8 / C9 from `main`, C10 from `new-experiments`; T15 log keeps both sides; Muaaz's Task Index from `main`.
- **Where:** `docs/DECISIONS.md`, `docs/skipped_and_future_concerns.md`, P3 docs, T15, T01_training log, P2 `plan.md`, Muaaz's `plan.md`, issues v2.
- **Affects:** D-064 (part (2) overridden). Any message or note outside the repo that quotes the old `new-experiments` IDs (D-060–D-070, S31–S33).

## D-076 — V-JEPA 2.1 becomes the training teacher; tuning plan T23; T08 / T09 moved to Monzir's T22 / T23

- **Date:** 2026-12-23
- **Branch:** `main` (docs only; code on `feat/t22-vjepa-teacher`, runs on `run/t23-tuning`)
- **Decision:** Monzir: (1) the training teacher is **V-JEPA 2.1 ViT-L** (224 px, `clip` mode, encoder weights as a Kaggle dataset), not VideoMAE-base (T22). (2) Tuning starts now, as **T23**: one factor at a time, full 3000-step runs, 3 rounds × up to 6 parallel Kaggle sessions (≤ 12 h each), a seed-2 repeat for the noise floor, winners picked by Exp 3 J&F (V-JEPA 2.1 480p) on **20 DAVIS-2017 train clips**, so the reported val clips are not used for selection. (3) Monzir does the remaining work alone until training starts: T08_training's A′ (`tgm_mag`, approved design, no code yet) is implemented in T22, its runs E0 / E−1 / E1 become T23 runs; T09_training (λ tuning) is T23's round R2. Both close as moved.
- **Where:** `docs/plan/P2_optimization/` (T22, T23, `plan.md`); Muaaz's `plan.md` (T08 / T09 rows); T08_training, T09_training (status, log); issues v2 B1.
- **Affects:** D-064 (B1 "V-JEPA teacher on hold until T08" → done now, before tuning). D-062 / D-063 (T08 runs and λ ownership → T23; the λ calibration rule is kept). D-058 (init stays `anyup_paper.pth`). D-047 (teacher px 224 kept; memory re-measured by T22's smoke run). T08's blocker (B2 row) had been dropped by D-066.

## D-077 — V-JEPA teacher runs in fp16 on its own (student precision unchanged)

- **Date:** 2026-12-23
- **Branch:** `t22-vjepa-teacher`
- **Decision:** Monzir: the frozen V-JEPA teacher runs under its own fp16 autocast. T4 measurement (T22): fp16 0.20 s/pass vs bf16 1.11 s, and fp16 is closer to fp32 (cos 0.999997 vs 0.999879). The student keeps `amp = "bf16"`. `teacher_amp` config field (None = fp16 for V-JEPA; VideoMAE unchanged).
- **Where:** `anyup/data/training/crop_step.py` (`VJEPATeacher`, `teacher_from_name`), `crop_train.py`, `crop_report.py`, `training/Train_3D_crop.ipynb` cell 2, `tests/test_crop_step.py`; T22 log.
- **Affects:** P2 `plan.md` "Deferred: fp16 / bf16 … per-GPU training precision" (still deferred for the student; this covers only the frozen teacher, which has no gradients and needs no GradScaler). T23 Q3 (3000 steps now expected to fit 12 h, est. 6.5–7.5 h). D-076.

## D-078 — Training folder layout; T23 run outputs in `results/T23/<run>/`

- **Date:** 2026-12-26
- **Branch:** `t22-vjepa-teacher`
- **Decision:** downloaded tuning-run notebooks go to `results/T23/<run>/` and are committed (no checkpoints). The selection notebook moves to `training/tuning/t23_select_exp3.ipynb`; the Inter4K upload notebook to `training/data_prep/`. `training/train_crop.py`, `training/crop_report.py` and `training/Train_3D_crop.ipynb` keep their paths.
- **Where:** `training/`, `results/T23/README.md`, `anyup/tuning.py` (docstring), `docs/plan/P2_optimization/T23_hyperparameter_tuning.md`, `T15_crop_training_notebook.md`.
- **Affects:** D-076 (T23 file paths): only the selection notebook's path changes. Follows the `results/T14`, `results/T15` convention. Nothing in code reads these paths at run time (the selection notebook clones the repo and imports `anyup`).

## D-079 — T23 closed after R1; provisional lr 4e-4; Exp 3 selection becomes T24

- **Date:** 2026-12-26
- **Branch:** `t22-vjepa-teacher`
- **Decision:** Monzir closed T23 after round 1 (six 3000-step runs). Provisional picks from the training-side numbers only: lr 4e-4, `data_fps` 30, `lambda_sc` 0.1; lr 1e-4 rejected. The Exp 3 selection is deferred to T24 (S35); R2 / R3 not run (S36). `R1_WINNERS` stays `None` until T24.
- **Where:** `docs/experiments/T23_r1_tuning_report.md`, `docs/plan/P2_optimization/T23_hyperparameter_tuning.md`, `T24_r1_exp3_selection.md`, P2 `plan.md` Task Index, `results/T23/`.
- **Affects:** D-076 (T23 plan: 3 rounds, selection by Exp 3 J&F, T23 Q4): the picks are not yet made by Exp 3, as Q4 requires; T24 checks them. Training defaults in `crop_train.py` are unchanged.

## D-080 — Kaggle training runs are saved to Google Drive and resume from it

- **Date:** 2026-12-28
- **Branch:** `t25-drive-sync`
- **Decision:** Monzir: `Train_3D_crop.ipynb` uploads the run folder with rclone (login in the Kaggle Secret `RCLONE_CONF`, scope `drive.file`) every 500 steps and at the end, and resumes automatically from the newest checkpoint on Drive if the training settings match. `RUN_TAG` starts a new folder. Reason: the `r1_fps15` outputs were lost when a browser session ended.
- **Where:** `anyup/drive_sync.py`, `tests/test_drive_sync.py`, `training/Train_3D_crop.ipynb`; `docs/plan/P2_optimization/T25_drive_sync.md`.
- **Affects:** D-037 (one folder per run: kept, now also on Drive under `anyup3d_kaggle/`). T15's manual resume (add the output as an input, set `RESUME`) still works but is no longer needed. T24 needs `r1_fps15` run again if it stays in the selection.

## D-081 — T24: all six R1 runs on Exp 3, inputs and results through private Drive; motion = median

- **Date:** 2026-12-28
- **Branch:** `t24-exp3-selection`
- **Decision:** Monzir: score all 6 R1 runs on 20 DAVIS train clips; Exp 3 decides the winner (gain above the noise floor, more clips better than worse). The runs reach Kaggle through the private Drive folder, not a public one, and per-clip results are saved there so a session can resume. The round summary's `motion` is the median over clips, because one static clip explodes the mean.
- **Where:** `training/tuning/t23_select_exp3.ipynb`, `anyup/tuning.py`, `anyup/drive_sync.py`; `docs/plan/P2_optimization/T24_r1_exp3_selection.md`.
- **Affects:** D-079 (T24's open questions answered). D-080 (Drive also carries the selection's inputs and results). `motion` values quoted in the T23 report are means and are not comparable with the new column.

## D-082 — R1 winner: `lambda_sc` 1.0; step-0 test before R2

- **Date:** 2026-12-29
- **Branch:** `t24-exp3-selection`
- **Decision:** Monzir: `lambda_sc` 1.0 (`r1_sc1`) is the R1 winner, as the highest Exp 3 J&F of the six runs (0.7678; base 0.7585, AnyUp 2D 0.7721; 20 DAVIS train clips). Uncorrected p 0.048 vs base, so the evidence is weak. lr stays 2e-4, `data_fps` 30. AnyUp3D at step 0 is scored on the same clips first; its result decides which R2 runs matter.
- **Where:** `anyup/tuning.py` (`R1_WINNERS`, `check_store`), `anyup/data/training/crop_train.py` (`save_init_checkpoint`), `training/tuning/t23_select_exp3.ipynb`, T24.
- **Affects:** D-079 (provisional lr 4e-4 and `lambda_sc` 0.1 are replaced; closes S35). S36 (R2 not run): R2 is planned again after the step-0 result. `r2_base` needs no training (= `r1_sc1`).

## D-083 — `results/T23/` organized by round

- **Date:** 2026-12-29
- **Branch:** `t24-exp3-selection`
- **Decision:** Monzir moved the R1 runs into `results/T23/r1/<run>/` and asked for the folder to be organized. Exp 3 scoring sessions get their own folders next to the runs (`r1/exp3_select/`, `r1/exp3_step0/`); R2 will use `r2/`. Kaggle zips are unpacked into the run folder and deleted; only the step-3000 checkpoint is kept, locally (`*.zip`, `*.pth` ignored by git).
- **Where:** `results/T23/`, `.gitignore`, `docs/experiments/T23_r1_tuning_report.md`, T24.
- **Affects:** D-078 (`results/T23/<run>/` becomes `results/T23/<round>/<run>/`). Other `results/` folders are unchanged.

## D-084 — R2 starts with two runs: `r2_lt0` and `r2_tgm`

- **Date:** 2026-12-29
- **Branch:** `t24-exp3-selection`
- **Decision:** Monzir: after the step-0 result (0.7695 J&F, above all six R1 runs, no difference significant), run `r2_lt0` (temporal loss off) and `r2_tgm` (A′ added) on top of `lambda_sc` 1.0. `R2_TGM_LAMBDAS` = λ_temporal 0.100, λ_tgm_mag 0.091 (`calibrate_tgm` on `r1_base`, step 3000). They are compared with `r1_sc1` (= `r2_base`) and step 0. The other R2 runs and the long run wait for this result.
- **Where:** `anyup/tuning.py`, `tests/test_tuning.py`, `training/Train_3D_crop.ipynb` (`RUN`, `REPO_BRANCH`), T24.
- **Affects:** S36 (R2 partly run now). D-082 (its step-0 test is done). The λs were calibrated at `lambda_sc` 0.1; `r1_sc1`'s last validation temporal term is almost the same (0.0744 vs 0.0743).

## D-085 — R2 selection: reuse R1's scores, win needs p < 0.05

- **Date:** 2026-12-29
- **Branch:** `t24-exp3-selection`
- **Decision:** Monzir: score only `r2_lt0` and `r2_tgm` on Exp 3; `r1_sc1` (baseline), step 0, `native`, bilinear and AnyUp 2D reuse their R1 scores (same clips, settings and checkpoints, checked). R2 has no seed-2 run, so a win needs a J&F gain above R1's floor (0.0007), more clips better than worse, and a two-sided Wilcoxon p < 0.05. Reason: 0.0007 alone is easy to pass by luck.
- **Where:** `anyup/tuning.py` (`reuse_scores`, `summarize_round`), `tests/test_tuning.py`, `training/tuning/t23_select_exp3.ipynb`; T24; `results/T23/r2/`.
- **Affects:** D-081 (win rule: stricter for R2; R1's results and rule unchanged). D-084 (both runs are trained). D-083 (`r2/` now follows the same layout).

## D-086 — T24 closed: investigate before more training; milestone report; folders

- **Date:** 2026-12-30
- **Branch:** `t24-exp3-selection` → `main`
- **Decision:** Monzir: close T24, merge, and write a full report for the supervisor before choosing the next step. No trained run (six R1, two R2) beats AnyUp3D before training (0.7695) or AnyUp 2D (0.7721) on the mean J&F of the 20 selection clips. The long run and further λ tuning are on hold. `lambda_temporal` 0.2 and `lambda_sc` 1.0 stay the best known values; A′ (`lambda_tgm_mag`) stays off.
- **Where:** `docs/reports/2026-12-30_milestone/` (report, PDF, builder); `docs/reports/T23_r1_tuning_report.md` (moved from `docs/experiments/`); `results/thesis/` (the thesis-era notebooks and outputs, moved from `results/`); `results/README.md`.
- **Affects:** D-084, D-085 (R2 scored, no win). D-083 (`results/T23/` unchanged). Older entries of this file keep the old paths of the moved files.
