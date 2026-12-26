# T23 tuning runs: downloaded outputs

One folder per run, named exactly as `RUN` in `training/Train_3D_crop.ipynb` cell 2 (`anyup/tuning.py`):

```
results/T23/
  r1_base/r1_base.ipynb          ← the executed Kaggle notebook (outputs included)
  r1_seed2/r1_seed2.ipynb
  ...
  select_r1/t23_select_exp3.ipynb ← the executed selection notebook of round R1 (+ round_summary.csv / .json)
```

Optional per run, if downloaded from the Kaggle output: `report/` (report.md, PNGs), `logs/monitor_history.csv`,
`train.log`. Checkpoints (`*.pth`) stay on Kaggle; do not add them to git.

Plan and decisions: `docs/plan/P2_optimization/T23_hyperparameter_tuning.md`.
