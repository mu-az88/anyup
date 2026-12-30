# T23 / T24 tuning rounds: downloaded outputs

One folder per round. Inside it, one folder per training run (named exactly as `RUN` in
`training/Train_3D_crop.ipynb` cell 2) and one folder per Exp 3 scoring session.

```
results/T23/
  r1/
    r1_sc1/                 ← one folder per training run (r1_base, r1_seed2, ...)
      r1_sc1.ipynb          ← executed training notebook
      cfg.json  env.json  train.log
      checkpoints/anyup3d_step3000.pth   ← final checkpoint only (local, not in git)
      logs/  report/  smoke/
    exp3_select/            ← Exp 3 on the six R1 runs (2026-12-28)
      t23_select_exp3.ipynb  round_summary_*  settings.json  per_clip/<method>/<clip>.json
    exp3_step0/             ← same notebook, re-run with the step-0 checkpoint added; same layout
  r2/                       ← r2_lt0/, r2_tgm/ (2026-12-29), same layout; baseline = r1/r1_sc1
    exp3_select/            ← Exp 3 on both (2026-12-30): summary files only, per-clip scores are on Drive (S38)
```

- Unpack Kaggle zips into the run's folder, keep only the step-3000 checkpoint, delete the zip.
- `*.zip`, `*.pth` and `*.log` are ignored by git. The step-3000 checkpoints and `train.log` are also on Drive,
  `anyup3d_kaggle/<run>/`. Drive also has every checkpoint of `r1_fps15`.

Plans: `docs/plan/P2_optimization/T23_hyperparameter_tuning.md`, `T24_r1_exp3_selection.md`.
