"""T15 after-training report (anyup/data/training/crop_report.py): graphs, checkpoint tests, verdict.

    python training/crop_report.py --run /kaggle/working/<run> --data-root /kaggle/input/<dataset>
    python training/crop_report.py --run results/T15/<run> --curves-only        # logs only: no GPU, no videos
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":                                  # needed: the loader workers re-import this file
    from anyup.data.training.crop_report import make_report
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--n-val", type=int, default=100)       # val clips; ↓ faster (time ∝ clips × checkpoints), noisier
    ap.add_argument("--n-train", type=int, default=50)      # train clips for the overfitting check; 0 = skip
    ap.add_argument("--curves-only", action="store_true")
    a = ap.parse_args()
    make_report(a.run, a.out, a.data_root, n_val=a.n_val, n_train=a.n_train, test_models=not a.curves_only,
                log=lambda *x: print(*x, flush=True))
