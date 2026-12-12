# Running a diagnostics notebook on Kaggle from this machine

`training/diagnostics/kaggle_run.sh` does the whole cycle:
1. Pushes the notebook to Kaggle.
2. Runs it on **GPU T4 ×2** (`--accelerator NvidiaTeslaT4`).
3. Checks the status every 5 min.
4. When the run ends, downloads the executed notebook (with outputs) and everything it wrote in `/kaggle/working`
   into `results/<task>/kaggle_<UTC time>/`.

## One-time setup
1. Install the Kaggle CLI: `pipx install kaggle` (or `pip install --user kaggle six`). The CLI needs `six`, which the CLI 2.2.5 package does not install.
2. On kaggle.com, go to Settings → API → **Create New Token**. Then:
   `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
3. Phone-verify the Kaggle account. Kaggle gives GPU and Internet only to verified accounts.

## Run
1. Commit and push the branch the notebook clones (`REPO_BRANCH`). The run uses GitHub's copy of the code, not your local files.
2. Start the script:
   ```bash
   training/diagnostics/kaggle_run.sh                      # T14_step_memory_diag.ipynb -> <you>/t14-step-memory-diag
   training/diagnostics/kaggle_run.sh <notebook.ipynb> <kaggle-slug>
   ```

The run continues on Kaggle even if the script stops. You can then download the results later with:
```bash
kaggle kernels output <you>/t14-step-memory-diag -p results/T14/
```

Kaggle limit: 12 h per run.

## Resume
Each run starts with an empty `/kaggle/working`, so a new run does **not** reuse the rows of an earlier one. To resume after
a 12 h cut, copy the earlier `sweep_results.csv` into `OUT_DIR` before Cell 4. This needs the earlier version's output added
as an input on Kaggle.
