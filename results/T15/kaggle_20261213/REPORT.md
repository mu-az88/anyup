# T15 check run: does the crop-as-target training work?

**For:** Muaaz · **Run:** `t15_check_01`, 2026-12-13 · **Code:** branch `training_notebook`, commit `25a290c`

## Short answer

**Yes, the training works, but it is not ready for the long run yet.** In 3000 steps the model got better on 99 of 100 validation clips, with no NaNs, no memory problems and no real sign of overfitting.

Three things need a decision first:

1. **The output is too static.** It changes over time only 0.37× as much as the teacher's features.
2. **The self-consistency loss does almost nothing** (0.1 % of the total loss).
3. **Most of the gain came early.** 85 % of the improvement was there by step 1000.

This run also **does not show that we beat AnyUp 2D**. That comparison was not part of it (see [What this run does not prove](#what-this-run-does-not-prove)).

![Bilinear, before training and trained, on 100 validation clips](figures/summary.png)

| Mean over 100 validation clips | Bilinear | Before training | Trained (step 3000) | Trained vs before |
|---|---|---|---|---|
| Reconstruction loss ↓ | 0.1286 | 0.1183 | **0.1100** | −7.1 %, better on 99 / 100 clips |
| Cosine to teacher ↑ | 0.8718 | 0.8820 | **0.8903** | +0.0083, better on 99 / 100 clips |
| Temporal loss ↓ | 0.2257 | 0.1889 | **0.1673** | −11.4 %, better on 100 / 100 clips |
| Motion vs teacher (1 = same) | **0.80** | 0.06 | 0.37 | closer to 1 on 100 / 100 clips |

- **Bilinear:** the low-resolution features simply enlarged. No learning.
- **Before training:** our 3D model at step 0, loaded with AnyUp 2D's weights.
- **Trained:** the same model after 3000 steps.

## What the run was

The goal was a short check before paying for a long run: do the losses go down, does validation follow, and does it fit on the GPUs?

It is the first real run of the **crop-as-target** scheme, the one planned in your T06_training and implemented in T15.

### The idea

We want sharp high-resolution features, but VideoMAE only gives a coarse 14 × 14 grid. So we get a sharper target by zooming in: a crop of the video goes through the same VideoMAE, and its 14 × 14 features now cover a smaller area in more detail. The model sees only the coarse features of the full view, plus the RGB frames, and must predict what the zoomed crop would give.

```mermaid
flowchart LR
    V["Video view<br/>16 frames, 448 px"] -->|"shrink to 224 px"| T1["VideoMAE<br/>(frozen)"]
    T1 --> F["Coarse features<br/>14 × 14"]
    V -->|"4 of the frames, 224 px"| G["RGB guide"]
    F --> A["AnyUp3D<br/>(trained)"]
    G --> A
    A --> P["Prediction<br/>28 × 28"]
    V -->|"4 crops of 224 px,<br/>full detail"| T2["VideoMAE<br/>(frozen)"]
    T2 --> Y["Target per crop<br/>14 × 14"]
    P -->|"cut out the same area"| L(("Loss"))
    Y --> L
```

### The four losses

| Loss | Weight | What it asks for | Share of the total at the end |
|---|---|---|---|
| Reconstruction (`rec`) | 1.0 | Match the zoomed crop's features | 73.8 % |
| Temporal (`temporal`) | 0.2, ramped up over steps 0–1000 | Change over time the way the teacher does | 24.1 % |
| Input consistency (`inp`) | 0.1 | Shrinking the output must give back the input | 2.0 % |
| Self-consistency (`sc`) | 0.1 | Same output when the guide's colours, blur or JPEG quality change | **0.1 %** |

The reconstruction loss is almost exactly 1 − cosine similarity. **It cannot reach 0:** the target comes from VideoMAE seeing only the crop, while the model's input comes from VideoMAE seeing the whole view.

### Setup

| | |
|---|---|
| Hardware | Kaggle, 2 × T4, one process per GPU (DDP), gradient checkpointing, bf16 |
| Data | Inter4K, 1080p, 30 fps: 800 train / 100 validation / 100 test videos |
| Teacher | `MCG-NJU/videomae-base`, always 16 frames |
| Model input | 4 frames (= 2 time steps of features), 14 × 14 features, 224 px guide |
| Model output | 28 × 28 features (2× zoom), compared on 4 crops per clip |
| Batch | 2 clips per GPU, 4 in total |
| Start weights | `weights/anyup_2d.pth` |
| Optimiser | AdamW, learning rate 2e-4, weight decay 1e-4, gradient clip 1.0 |
| Length | 3000 steps of a 50,000-step schedule, so the learning rate barely moved |
| Time | 7.77 s per step; about 6.7 h of training with validation, 7.0 h for the whole notebook |
| Memory per GPU | 7.88 GiB used at peak, 10.63 GiB reserved, of 14.56 GiB |

## How it went

### Most of the gain came in the first 1000 steps

![Temporal loss weight, reconstruction loss and motion over the run](figures/progress.png)

*The reconstruction axis is zoomed in and does not start at 0. Step 0 is the model before training.*

- **Reconstruction** was still improving at step 3000, but slowly: −1.1 % over the last 2000 steps.
- **Motion** rose while the temporal loss was being switched on, then stayed flat once its weight reached 0.2. That suggests this loss drives it, but we have no run without it to confirm.

### Training was stable

![Training curves](t15_check_01/report/1_curves.png)

- **The training loss looks noisy and almost flat.** That is expected: each step sees only 4 random clips, and clips differ a lot in difficulty. The validation curve (middle) uses the same clips every time, so it is the one to trust.
- **Gradients are healthy.** Only 1 step out of 3000 reached the clipping limit.
- **The GPUs did not wait for data,** apart from one 40 s pause around step 1800.
- **No real overfitting.** Reconstruction improved 8.2 % on training clips and 7.1 % on validation clips.

### What the features look like

![Features and error maps on four validation clips](t15_check_01/report/3_features.png)

Each row is one validation clip. Similar colours mean similar features, so closer to the "teacher" column is better. In the error maps on the right, darker is better, and the number below each is the mean error.

The trained model has the lowest error in all four rows. The gain is clearest on `390.mp4`, where the starting model was worse than bilinear (0.138 vs 0.121) and training fixed it (0.116). The output is still visibly smoother than the teacher.

<details>
<summary>More graphs: every tested checkpoint</summary>

![Checkpoints tested on the same clips](t15_check_01/report/2_checkpoints.png)

The bottom-middle plot has one dot per validation clip; below the line means it improved. The one clip that did not (`597.mp4`) is also the hardest, and it is practically unchanged (0.2265 → 0.2266).

</details>

### All automatic checks

The notebook ends with an automatic report. Its verdict was **"WORKING: keep this setup"**, with three points to look at. Its limits are rules of thumb that nobody has tuned.

| Result | Check | Measured |
|---|---|---|
| ✅ | Run finished | 3000 of 3000 steps |
| ✅ | No NaN or infinite values | 0 bad steps |
| ✅ | Training loss goes down | −3.5 % (first fifth vs last fifth of the run) |
| ✅ | Gradients rarely clipped | 1 step of 3000 |
| ✅ | Not waiting for data | 0.01 s of 7.77 s per step |
| ✅ | Better than before training | −7.1 %, 99 of 100 clips |
| ✅ | Better than bilinear | −14.5 %, 100 of 100 clips |
| ✅ | No late damage | Last checkpoint is the best one |
| ✅ | No overfitting | Train −8.2 %, validation −7.1 % |
| ✅ | Temporal loss better | −11.4 % |
| ✅ | Uses the image | 12.7 % worse when given another video's frames (6.4 % before training) |
| ✅ | Every part of the model trained | Weights moved 9–24 % per module |
| ⚠️ | Every loss term matters (≥ 1 %) | Self-consistency is 0.1 % |
| ⚠️ | Not frozen, not flickering (0.7–1.3) | Motion 0.37 |
| ⚠️ | Robust to image changes | Output change 0.0005 → 0.0006: tiny, but not improved |

## What needs attention

### 1. The output is too static

"Motion" is how much the features change from one time step to the next, divided by how much the teacher's change. 1 is ideal, below 1 is too static, above 1 is flicker. We are at 0.37, and plain bilinear is at 0.80.

**Why it starts near 0.** The model's output is a weighted average of its input features, and each position can look at both time steps. AnyUp 2D's weights were never trained to tell time steps apart, so the starting model most likely mixes them about equally, which gives both the same output. Training is partly undoing this.

**Why it matters.**
- **The temporal loss can look good for the wrong reason.** The almost frozen starting model already beats bilinear on it (0.1889 vs 0.2257). A lower value is therefore not enough on its own; motion has to be read next to it.
- **The same may apply to our DAVIS temporal-cosine results (Exp 2).** That metric compares neighbouring frames, so a frozen output would score perfectly. It is worth measuring motion there too.

### 2. The self-consistency loss has no effect

At 0.1 % of the total it barely influences training. The model was already very stable to guide changes before training (0.0005), so there is little for this loss to correct. Raising its weight, making the guide changes stronger, or dropping it would all be reasonable. Dropping it would also save the time of its extra passes.

### 3. The long run is expensive

At 7.77 s per step, the planned 50,000 steps would take **about 108 hours** on this hardware, so at least nine 12-hour Kaggle sessions. With the gain already slowing after step 1000, it makes sense to settle the settings in short runs first.

## What this run does not prove

- **That we beat AnyUp 2D.** "Before training" is *not* AnyUp 2D. It has the same weights, but mixes time steps as described above. The fair baseline is the real AnyUp 2D run on each frame separately, on these same clips.
- **That segmentation (J&F) or the other DAVIS results improve.** Only the training losses and feature similarity were measured.
- **That it works for other backbones or higher resolutions.** This is VideoMAE only, 14 → 28.
- **That the result is repeatable.** It is one run with one seed.

## Suggested next steps

These are suggestions, nothing is decided yet.

1. **Add AnyUp 2D per frame to the report,** on the same 100 clips. It needs no training and answers the most important open question.
2. **Run Exp 3 on DAVIS with the step-3000 checkpoint,** to see whether the better losses turn into better J&F.
3. **Try short runs on the temporal side.** About 1000–1500 steps was enough to see the effect here. Candidates: a higher temporal weight, and a smaller `window_t`, which limits how far apart in time the model can mix.
4. **Decide what to do with the self-consistency loss.**
5. **Then start the long run.**

### Questions for you, Muaaz

- Does this match what you had in mind for T06_training? It should be reviewed before we close that task.
- The temporal loss is yours (T01_training). Did you see the same low motion in your runs, and would you raise the weight or change the loss?
- Which AnyUp 2D weights should we start from? This run used `anyup_2d.pth`, which is identical to `anyup_multi_backbone.pth`. Exp 0–3 use a different file, `anyup_paper.pth`.

## Files

| File | Content |
|---|---|
| [`t15_check_01/report/`](t15_check_01/report/) | The automatic report: graphs, `report.md`, per-clip numbers in `report.json` |
| [`t15_check_01/logs/steps.csv`](t15_check_01/logs/steps.csv) | Every loss at every step |
| [`t15_check_01/cfg.json`](t15_check_01/cfg.json) | All settings of the run |
| [`notebook5611c98a83.ipynb`](notebook5611c98a83.ipynb) | The notebook that ran on Kaggle (without cell outputs) |
| [`figures/make_figures.py`](figures/make_figures.py) | Draws the first two graphs of this page |

The step-3000 checkpoint (18 MB) and the raw `.log` files are not in git. Ask Monzir for them. The other 11 checkpoints are only on Kaggle.
