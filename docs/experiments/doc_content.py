"""Hand-written text for docs/experiments/experiments.html (T09). Read by build_docs.py.

Everything generated (code, config values, helper signatures, links, results) comes from the notebooks
and the source. This file holds only what the code cannot say: purpose, data flow with shapes, a short
description per notebook cell, calls the parser cannot see (`implicit`), protocol changes vs the thesis,
thesis reference values, and known issues. Facts here were checked against the code at T09 (see the task log).

Inline markup: `code` → <code>; nothing else.
"""

TITLE = "AnyUp3D experiments"
SUBTITLE = ("Documentation of the four evaluation notebooks (Exp 0–3): what each measures, how it runs, "
            "and the shared code it calls.")

OVERVIEW = [
    ("All experiments share one pipeline: a frozen backbone produces low-resolution features and an "
     "ImageNet-normalized guide image (`anyup.backbones`); an upsampler maps the features to the guide "
     "resolution (`anyup.upsamplers`); a metric scores the result (`anyup.metrics`). Every comparison uses the "
     "same backbone output for all upsamplers, so the upsampler is the only variable."),
    ("Three upsamplers are compared throughout: bilinear interpolation, the published AnyUp (2D), applied "
     "frame by frame, and AnyUp3D, applied to a chunk of frames in one call. AnyUp3D was trained on VideoMAE "
     "features only; results on DINOv2 (Exp 1) and Video Swin-T (one of the two Exp 3 backbones) are therefore "
     "zero-shot. The T11 / T12 diagnostics (section Diagnostics) set the Exp 3 resolution and frames per call and "
     "showed that the backbone matters: AnyUp3D ties AnyUp2D on VideoMAE but loses clearly on DINOv2."),
]

OVERVIEW_TABLE = {
    "columns": ["", "Question", "Backbone", "Data", "Metric", "Conditions"],
    "rows": [
        ["exp0", "Inference cost", "none (synthetic VideoMAE-shaped inputs)", "—",
         "time (ms), peak GPU memory (MiB), parameters", "bilinear, AnyUp2D, AnyUp3D"],
        ["exp1", "Spatial quality on single images (no regression)", "DINOv2-base (timm), T = 1",
         "ADE20K, 20,210 train / 2,000 val", "linear-probe mIoU, 150 classes", "bilinear, AnyUp2D, AnyUp3D"],
        ["exp2", "Temporal consistency", "VideoMAE-base", "DAVIS-2017 val, 30 clips, all frames",
         "adjacent-frame cosine similarity", "raw, bilinear, AnyUp2D, AnyUp3D"],
        ["exp3", "Downstream video task, no training", "VideoMAE-base 448 and Video Swin-T 448 (per frame), one run each",
         "DAVIS-2017 val, 30 clips, all frames", "official J&F (label propagation at 112²)", "bilinear, AnyUp2D, AnyUp3D"],
    ],
}

REPRODUCIBILITY = [
    ("Each notebook clones the repository at a fixed branch on Colab (Cell 1), sets "
     "`CUBLAS_WORKSPACE_CONFIG` before CUDA starts, and seeds Python, NumPy and PyTorch with deterministic "
     "kernels (`set_seed`). Exp 0 also measures a non-deterministic `fast` mode."),
    ("Exp 1–3 each end with an optional visual check (`RUN_VISUALS`, T10) built on `anyup.viz`. It reads the saved "
     "results, so it runs without the main loop, picks the items with the largest AnyUp3D gains plus the worst one, "
     "and writes figures (and, for Exp 2 and 3, MP4 and GIF videos) to `visuals/` next to the results."),
    ("Results are written by `save_results`: a per-item CSV (clip, image or measurement) and a summary JSON "
     "holding the summary, the full config and the environment (git commit and dirty flag, GPU, CUDA, package "
     "versions, checkpoint SHA-256)."),
]

EXPERIMENTS = {
    # ── Exp 0 ────────────────────────────────────────────────────────────────
    "exp0": {
        "title": "Exp 0 · Efficiency",
        "nav": "Exp 0 · Efficiency",
        "provenance": "T08 (renamed from Exp 4)",
        "purpose": [
            ("Exp 0 measures the inference cost of each upsampler: parameter count, weight size, run time and "
             "peak GPU memory of one forward pass under `no_grad`. The cost does not depend on image content, so "
             "the inputs are synthetic tensors of the shapes used in Exp 2, and no dataset or backbone is loaded."),
            ("The main row is the Exp 2 setting (224² output, 8 feature frames, AnyUp3D query chunk 4096), "
             "measured once with non-deterministic kernels (`fast`) and once with the deterministic seeding of "
             "Exp 1–3. A sweep over output size, frames and query chunk shows how the cost scales; rows that run "
             "out of memory are recorded as OOM."),
        ],
        "flow": [
            ("synthetic features", "(T, 768, 14, 14)"),
            ("synthetic guide", "(T, 3, S, S)"),
            ("upsampler", "one call per chunk"),
            ("output", "(T, 768, S, S)"),
            ("CUDA events + peak memory", "median, IQR, MiB"),
        ],
        "flow_note": "Main row: T = 8, S = 224, q = 4096. Sweep: S ∈ {56, 112, 224}, T ∈ {4, 8, 16}, AnyUp3D q ∈ {None, 1024, 4096}.",
        "steps": {
            1: "Sets `CUBLAS_WORKSPACE_CONFIG`, mounts Drive, clones or switches `/content/anyup` to `REPO_BRANCH` and installs the package. Identical in all four notebooks except `REPO_BRANCH` (Exp 1–3 clone `experiments-in-action-test` since T10).",
            2: "GPU profile (warm-up and repeat counts), the main setting, the sweep grid and the thesis reference values.",
            3: "Loads the three upsamplers, counts parameters (fp32 size) and checks the AnyUp3D count against the thesis value of 1,540,736. `set_mode` switches between `fast` and `deterministic` seeding.",
            4: "Builds synthetic inputs from a fixed seed and times one call: warm-up calls, then repeated calls timed with CUDA events. Peak memory is read after resetting the peak counter; the extra peak is the peak minus the memory in use before the calls. An out-of-memory error is recorded as `OOM`.",
            5: "Runs the main row (`fast`), the sweep from small to large inputs, and the main row again (`deterministic`). Checks that every output has shape (T, 768, S, S) and that the extra memory of bilinear is within 10 % of its output tensor.",
            6: "Computes the AnyUp3D / AnyUp2D ratios (time, extra and total peak memory, parameters) per mode, prints them next to the thesis claims, and saves `exp0_per_item.csv` and `exp0_summary.json`.",
            7: "Optional plot of per-frame time against output size, one panel per frame count.",
        },
        "implicit": {
            4: ["Upsampler.forward", "BilinearUpsampler._upsample", "AnyUp2DUpsampler._upsample",
                "AnyUp3DUpsampler._upsample", "AnyUp2D.forward", "AnyUp.forward"],
        },
        "protocol": [
            "The thesis settings for the time and memory ratios (GPU, resolution, frames, query chunk) were not recorded; Exp 0 re-measures them under documented settings, so the thesis ratios are shown for reference only.",
            "Timing uses CUDA events with warm-up, reported as median and interquartile range. Memory is reported as total peak and as extra peak over the memory in use before the call; ratios use the extra peak.",
        ],
        "thesis": [
            ("AnyUp3D parameters", "1,540,736 (5.88 MB)"),
            ("Parameters vs AnyUp2D", "+75.5 %"),
            ("Run time vs AnyUp2D", "≈ 2.7×"),
            ("Memory vs AnyUp2D", "≈ 10.5×"),
        ],
        "issues": [
            ("S07", "Only the T4 run is planned; the A100 run (the GPU of the full Exp 1 run) is skipped for now."),
            ("S06", "The checkpoint is step6500; the choice of the paper's canonical checkpoint is open."),
        ],
        "results_note": "Measured on a Colab T4 (the run name says A100 because of the config flag; the A100 run is S07).",
        "results_files": ["exp0_summary.json", "exp0_per_item.csv"],
        "drive_dir": "results/T08/exp0/<RUN_NAME>/  (e.g. T4_main_s224_f8_q4096_sweep)",
    },
    # ── Exp 1 ────────────────────────────────────────────────────────────────
    "exp1": {
        "title": "Exp 1 · ADE20K linear probe",
        "nav": "Exp 1 · ADE20K probe",
        "provenance": "T06 refactor, T07 clean-up, T10 visual cell",
        "purpose": [
            ("Exp 1 checks that AnyUp3D does not lose spatial quality on single images. DINOv2-base features of "
             "ADE20K images (T = 1) are upsampled to 224², and a linear 1×1 convolution is trained on them for each "
             "upsampler; the metric is mIoU over the 150 classes at 224²."),
            ("The probe is deliberately weak, so differences in mIoU reflect the upsampled features rather than "
             "the head. Each seed gives every upsampler the same head initialization and the same data order. "
             "AnyUp3D never saw DINOv2 features or still images in training, so this test is zero-shot."),
        ],
        "flow": [
            ("image", "resized to 224² (squashed)"),
            ("DINOv2-base", "(B, 768, 16, 16), fp16 cache"),
            ("upsampler.forward_images", "(B, 768, 224, 224)"),
            ("1×1 conv head", "(B, 150, 224, 224)"),
            ("mIoU", "label 0 ignored"),
        ],
        "flow_note": "Masks are resized with nearest neighbour to 224². `forward_images` treats the batch as unrelated images (each a one-frame clip), never as consecutive frames.",
        "steps": {
            1: "Same setup cell as the other notebooks.",
            2: "GPU profile (A100 = full protocol; T4 = a small test profile whose numbers are not for reporting), data subset, image size and optimizer settings, and the optional visual cell (`RUN_VISUALS`, `VIZ_RUN_DIR`, `VIZ_ITEMS`, `N_EXAMPLES`, `PCA_SAMPLE`).",
            3: "Extracts ADE20K from the Drive zip and lists image–mask pairs. DINOv2-base features are extracted once into an fp16 cache, built on local disk, mirrored to Drive and reused across sessions; the backbone is then freed and the three upsamplers are loaded.",
            4: "Defines the probe: a 1×1 convolution from 768 channels to 150 classes, trained with AdamW and a step learning-rate schedule. Each (condition, seed) run evaluates on the validation set after every epoch, checkpoints the head to Drive so a disconnected run resumes, and records per-image mIoU in the last epoch.",
            5: "Loops over conditions and seeds; finished runs are skipped when the cell is re-run.",
            6: "Per condition: mIoU per seed, mean ± std and mean per-image mIoU. Paired statistics of AnyUp3D against each baseline over images (per-image mIoU averaged over seeds; images without labelled pixels dropped) and over seeds. Saves `exp1_per_item.csv` and `exp1_summary.json`.",
            7: "Optional visual check, runnable after Cells 1–4 without the main loop. Images are chosen from the per-image mIoU of the first seed (from Cell 5 or the saved CSV): the largest AnyUp3D − AnyUp2D gains plus the worst image, marked in red; without scores, the first validation images. Figure A shows the image, the 16² DINOv2 features and the three upsampled feature maps as PCA colours (one basis per image, fitted jointly on all columns, colour scale fixed per method), so sharpness and edge alignment can be compared without any trained head. Figure B shows the linear-probe segmentation next to the ground truth, with per-image mIoU; it runs only if the head checkpoints exist and warns when they come from the T4 test profile. Unlabelled pixels are black. Outputs go to `visuals/` with `visuals_selection.json`.",
        },
        "implicit": {
            3: ["BackboneAdapter.forward", "DINOv2Adapter._extract"],
            4: ["BilinearUpsampler._upsample", "AnyUp2DUpsampler._upsample_images",
                "AnyUp3DUpsampler._upsample_images", "AnyUp2D.forward", "AnyUp.forward"],
        },
        "protocol": [
            "The thesis run used the step500 checkpoint; Exp 1 now uses step6500.",
            "DINOv2 is loaded through the repository's timm wrapper instead of Hugging Face, and the training data order is seeded.",
            "The thesis run set `window_t=3` (the wrapper now uses 4; training never set it, S13); this has no effect at T = 1, since `window_t` only enters the temporal attention mask (verified in T06).",
            "Three seeds of three epochs each, with paired statistics over images and over seeds.",
        ],
        "thesis": [
            ("mIoU, bilinear", "39.54"),
            ("mIoU, AnyUp2D", "42.36"),
            ("mIoU, AnyUp3D (step500)", "41.93"),
        ],
        "issues": [
            ("S02", "The full A100 run of the current protocol has not been done yet."),
            ("S05", "The integrity of the ADE20K zip is not checked against a pinned hash."),
            ("S04", "The regression checks against the old code ran before the deterministic seeding of T07 and were not repeated after it."),
            ("S06", "The checkpoint is step6500; the choice of the paper's canonical checkpoint is open."),
        ],
        "results_note": "The table below is the small T4 test profile (256 train / 64 val images, 1 epoch), not for reporting; the full A100 run is pending (S02).",
        "results_files": ["exp1_summary.json"],
        "drive_dir": "results/T06/exp1/<RUN_NAME>/  (e.g. A100_step6500_s224_b16_q4096_trall_vaall_e3)",
    },
    # ── Exp 2 ────────────────────────────────────────────────────────────────
    "exp2": {
        "title": "Exp 2 · Temporal consistency",
        "nav": "Exp 2 · Temporal consistency",
        "provenance": "T05 refactor, T07 clean-up, T10 visual cell",
        "purpose": [
            ("Exp 2 measures temporal consistency: for each pair of adjacent feature frames, the cosine "
             "similarity between the two feature vectors at each pixel, averaged over pixels and then over the "
             "pairs of a clip. A temporally stable upsampler should not add flicker to the features it "
             "upsamples. The raw low-resolution VideoMAE features are reported as a reference."),
            ("VideoMAE accepts exactly 16 frames, so long clips are processed in chunks. Pairs that cross a "
             "chunk boundary are reported separately (`cross`) from pairs inside a chunk (`within`), since "
             "AnyUp3D sees each chunk independently."),
        ],
        "flow": [
            ("clip, all N frames", "(N, 3, 480, W)"),
            ("chunks of 16, overlap 8", "backbone context only"),
            ("VideoMAE-base", "(t, 768, 14, 14) + guide (t, 3, 224, 224)"),
            ("upsampler", "(t, 768, 224, 224)"),
            ("TemporalCosineStream", "float64, per pixel"),
            ("per clip", "all / within / cross"),
        ],
        "flow_note": "t ≤ 8 feature frames per chunk (VideoMAE tubelet 2). Overlapping outputs are kept from the earlier chunk, so a clip of N frames gives ⌈N/2⌉ feature frames, frames 0, 2, 4, … (checked per clip).",
        "steps": {
            1: "Same setup cell as the other notebooks.",
            2: "Clips, checkpoint, conditions, guide size, chunking and AnyUp3D query chunk, and the optional visual cell (`RUN_VISUALS`, `VIZ_RUN_DIR`, `VIZ_ITEMS`, `N_VIZ_CLIPS`, `VIZ_N_FRAMES`, `PCA_SAMPLE`, `VIDEO_FPS`).",
            3: "Seeds the run, downloads DAVIS-2017, lists the 30 validation clips, and loads VideoMAE (guide at `GUIDE_SIZE`) and the upsamplers.",
            4: "For each clip the backbone runs once: `iter_backbone_chunks` splits all frames into chunks of 16 with 8 frames of overlap. Each condition then streams over the chunks into a `TemporalCosineStream`, which marks the first pair of every later chunk as a cross-boundary pair, so no full-clip upsampled tensor is held in memory. A check confirms the kept feature frames are exactly frames 0, 2, 4, … of the clip.",
            5: "Mean ± std over clips of `all`, `within` and `cross` per condition, and paired statistics of AnyUp3D against each other condition on per-clip `all`. Saves `exp2_per_item.csv` and `exp2_summary.json`.",
            6: "Optional visual check, runnable after Cells 1–3 without the main loop. Clips are chosen from the per-clip temporal cosine (from Cell 4 or the saved CSV): the largest AnyUp3D − AnyUp2D gains plus the smallest. Each chosen clip is run again chunk by chunk; only PCA colours and flicker maps are kept. The PCA basis is fitted jointly on the first chunk of all upsamplers and its colour scale is fixed for the whole clip, so colour changes in the video come from the features, not from the plot. The flicker map is 1 − the per-pixel cosine between consecutive feature frames (dark = stable); its mean is checked against the saved temporal cosine of the clip (PASS below 1e-6). Per clip: a figure (input frames, then a PCA row and a flicker row per upsampler), a curve of the per-pair cosine with chunk starts marked, and an MP4 (H.264) and GIF of the whole clip.",
        },
        "implicit": {
            4: ["BackboneAdapter.forward", "VideoMAEAdapter._extract", "Upsampler.forward",
                "BilinearUpsampler._upsample", "AnyUp2DUpsampler._upsample", "AnyUp3DUpsampler._upsample",
                "AnyUp2D.forward", "AnyUp.forward", "TemporalCosineStream.update", "TemporalCosineStream.result"],
        },
        "protocol": [
            "All frames of each clip are used; the thesis sampled 16 frames per clip (`linspace`).",
            "Clips are processed in VideoMAE chunks of 16 with 8 frames of backbone-only overlap, and the boundary pairs are reported separately.",
            "Frames are resized as tensors (the thesis used PIL; feature cosine ≈ 0.993 between the two), and the cosine is computed per pixel in float64.",
            "On the old protocol, the refactored code reproduced the old Exp 2 code exactly (T05 regression check), so the differences to the thesis come from the protocol changes above rather than from the implementation.",
        ],
        "thesis": [
            ("AnyUp3D − AnyUp2D, temporal cosine", "+0.081 (30 clips)"),
        ],
        "issues": [
            ("Phase B", "AnyUp3D's similarity drops at chunk boundaries (mean within − cross ≈ 0.032 in the T05 run) because each chunk is upsampled without context from the previous one. Whether to give AnyUp3D an upsampler-side overlap is open."),
            ("S04", "The regression checks against the old code ran before the deterministic seeding of T07 and were not repeated after it."),
            ("S06", "The checkpoint is step6500; the choice of the paper's canonical checkpoint is open."),
        ],
        "results_note": "The table below is a 2-clip smoke run. The full T05 run (30 clips) gave temporal cosine raw 0.8795, bilinear 0.9136, AnyUp2D 0.9188, AnyUp3D 0.9694 (+0.0506 vs AnyUp2D, 30/30 clips).",
        "results_files": ["exp2_summary.json"],
        "drive_dir": "results/T05/exp2/<RUN_NAME>/  (e.g. g224_c16_o8_q4096_n30)",
    },
    # ── Exp 3 ────────────────────────────────────────────────────────────────
    "exp3": {
        "title": "Exp 3 · Label propagation (video object segmentation)",
        "nav": "Exp 3 · Label propagation",
        "provenance": "T05 refactor, T07 clean-up, T10 visual cell, T13 two backbones at 448 → 112²",
        "purpose": [
            ("Exp 3 tests whether better upsampled features help a downstream video task without any training. "
             "In semi-supervised video object segmentation by non-parametric label propagation (Jabri et al. "
             "2020; DINO protocol), the ground-truth mask of frame 0 is carried to every later frame through "
             "feature affinities with frame 0 and the six preceding frames. The predictions are scored with the "
             "official DAVIS-2017 J&F (region similarity J and boundary accuracy F)."),
            ("Two backbones run one after the other, each into its own run folder: VideoMAE, AnyUp3D's training "
             "backbone, and Video Swin-T, run frame by frame and never seen in AnyUp3D training. Both take 448² inputs "
             "and propagate on a 112² grid, the setting the T11 / T12 diagnostics showed to be usable (see Diagnostics). "
             "The propagation has no learned component, so the comparison between upsamplers on identical backbone "
             "features is the result."),
        ],
        "flow": [
            ("clip, all T frames", "(T, 3, 480, W)"),
            ("VideoMAE 448, chunks of 16", "(8, 768, 28, 28) per chunk; guide (8, 3, 112, 112)"),
            ("Swin-T 448 per frame, chunks of 8", "(8, 768, 14, 14) per chunk; guide (8, 3, 112, 112)"),
            ("upsampler", "(8, 768, 112, 112) per chunk"),
            ("concatenate chunks", "(K, 768, 112, 112); K = ⌈T/2⌉ VideoMAE, T Swin-T"),
            ("propagate_labels, query blocks of 1024", "τ 0.07, top-k 7, frame 0 + last 6"),
            ("PNG at native size", "(T, 480, W)"),
            ("eval_clip_jf → summarize_jf", "J, F, J&F"),
        ],
        "flow_note": ("VideoMAE: 16 frames give 8 feature frames (tubelet 2), its fixed position table is resized from 14² to 28², "
                      "and AnyUp3D gets both video frames of each tubelet as guide (2:1, as in training), so 16 guide frames for "
                      "8 feature frames. Propagation runs on the feature frames with 6 feature frames of context, and feature frame "
                      "k predicts video frames 2k and 2k+1. Swin-T: one feature frame per video frame. AnyUp3D always sees 8 "
                      "frames per call (`q_chunk` 1024), which fits a T4 at 112². The first and last frames are not scored "
                      "(official protocol)."),
        "steps": {
            1: "Same setup cell as the other notebooks.",
            2: "Clips, checkpoint, conditions, the backbones and their settings (`BACKBONES`, `BB_SPECS`: input size, frames per call, context frames), propagation grid, AnyUp3D and propagation query chunks, and the optional visual cell (`RUN_VISUALS`, `VIZ_BACKBONE`, `VIZ_RUN_DIR`, `VIZ_ITEMS`, `N_VISUAL_CLIPS`, `VISUAL_FRAME_FRAC`, `VISUAL_FPS`, `VISUAL_SIZE`).",
            3: "Seeds the run, downloads DAVIS-2017, names one run folder per backbone, loads the three upsamplers, and defines the helpers: `load_backbone` (VideoMAE with the resized position table, or Swin-T per frame with Kinetics normalization, guide at 112²), `anyup3d_guide_2to1` (AnyUp3D on a VideoMAE chunk with both frames of each tubelet as guide) and `upsample` (picks that path or the shared wrapper).",
            4: "For each backbone in turn: load it, then for each clip run it once in chunks and check that the kept feature frames are every frame (Swin-T) or frames 0, 2, 4, … (VideoMAE). Each condition upsamples every chunk to 112², concatenates them and propagates the frame-0 labels with `propagate_labels` in query blocks. Predictions are written as palette PNGs at native resolution, holding each VideoMAE prediction for its two video frames, and read back, so the score is computed on exactly what the DAVIS toolkit would read. The backbone is freed before the next one loads.",
            5: "Per backbone: `summarize_jf` aggregates over objects as the official toolkit does; paired statistics of AnyUp3D against each baseline use per-clip J&F. Saves `exp3_<backbone>_per_item.csv`, `exp3_<backbone>_summary.json` and the zipped masks to the backbone's run folder, then prints one J&F line per backbone.",
            6: "Optional visual check of one backbone's run (`VIZ_BACKBONE`), runnable after Cells 1–3 without the main loop: it reads the per-clip J&F (from Cell 4 or the saved CSV) and the predicted masks (local, or unzipped from the saved `masks.zip`). Clips are the largest AnyUp3D − AnyUp2D J&F gains plus the worst clip, marked in red. The stills show, per clip, frame 0 with the given mask, the ground truth at 80 % of the clip (propagation errors grow over time) and the three predictions with their J&F. Each chosen clip also gets an MP4 (H.264) and GIF of the ground truth and the three predictions side by side.",
        },
        "implicit": {
            4: ["BackboneAdapter.forward", "VideoMAEAdapter._extract", "SwinTAdapter._extract", "Upsampler.forward",
                "BilinearUpsampler._upsample", "AnyUp2DUpsampler._upsample", "AnyUp3DUpsampler._upsample",
                "AnyUp2D.forward", "AnyUp.forward"],
        },
        "protocol": [
            "Backbones: VideoMAE 448 and Video Swin-T 448 (T13); the thesis used Swin-T at 224 only (7² tokens), where small objects vanish for every upsampler (T11).",
            "Propagation grid 112² (J&F ceiling 0.86 with perfect features); the thesis used 56² (ceiling 0.71).",
            "AnyUp3D sees 8 frames per call (the thesis used 16, which does not fit a T4 at 112²); on VideoMAE its guide has two frames per feature frame, as in training.",
            "All frames of each clip are used; the thesis used every 12th frame.",
            "AnyUp3D receives the ImageNet-normalized guide it was trained with; the thesis passed raw [0, 1] frames.",
            "Swin-T inputs use the Kinetics statistics of its weights; the thesis used ImageNet statistics.",
            "Scoring follows the official DAVIS toolkit: first and last frame not scored, per-object aggregation, toolkit boundaries. On the same masks the thesis metric gave about +0.02 J&F more.",
            "Propagation runs on float32 features in query blocks; the blocks give the same labels as the full affinity (tests/test_davis.py), and at the old settings the notebook reproduces the T05 per-clip scores exactly (T13 local check).",
        ],
        "thesis": [
            ("J&F, bilinear → AnyUp3D (Swin-T 224, 56²)", "0.266 → 0.347 (+0.081)"),
            ("Clips improved", "27 / 30"),
        ],
        "issues": [
            ("P2", "The step6500 checkpoint only ties AnyUp2D on VideoMAE and loses on other backbones (T12). The next step is retraining; Exp 3 is the test for the new checkpoint."),
            ("S08", "On `drift-straight`, propagation with AnyUp3D features collapsed in the old setting (J&F 0.033 vs 0.297 for bilinear, T05 run); to be re-checked with the new setting and checkpoint."),
            ("S17", "The T12 diagnosis used 3 clips; its small differences (AnyUp3D vs AnyUp2D on VideoMAE, the temporal window) are indicative only."),
            ("S06", "The checkpoint is step6500; the choice of the paper's canonical checkpoint is open."),
        ],
        "results_note": "The T13 runs (two backbones at 448 → 112²) have not been run yet. For reference, the previous setup (T05 run: Swin-T 224 → 56², 16 frames per call, 30 clips) gave J&F bilinear 0.127, AnyUp2D 0.154, AnyUp3D 0.231; at that resolution every upsampler loses small objects (Diagnostics), so those numbers are not comparable.",
        "results_sets": [
            ("exp3_videomae_summary.json", "VideoMAE 448 → 112² (T13)"),
            ("exp3_swin_t_summary.json", "Swin-T 448 → 112² (T13)"),
        ],
        "results_files": ["exp3_videomae_summary.json", "exp3_swin_t_summary.json"],
        "drive_dir": "results/T13/exp3/<RUN_NAME>/",
    },
}


# ── Diagnostics (T11, T12): why Exp 3 changed, and what is wrong with AnyUp3D ─
DIAGNOSTICS = {
    "title": "Diagnostics (Exp 3)",
    "provenance": "T11 Exp 3 debug, T12 AnyUp3D diagnosis; notebooks in experiments/diagnostics/",
    "findings": "docs/experiments/exp3_debug_findings.md",
    "intro": [
        ("The first runs of the refactored Exp 3 (T05: Swin-T 224 → 56²) gave low J&F for every upsampler. Two diagnosis "
         "tasks looked for the cause: T11 for the low scores of all methods, T12 for why AnyUp3D falls below AnyUp2D once "
         "the resolution is usable. All J&F values are official DAVIS-2017 J&F, measured on a Colab T4."),
    ],
    "applied": ("The Exp 3 notebook now uses 448² inputs and a 112² propagation grid, runs VideoMAE and Swin-T one after the "
                "other, gives AnyUp3D 8 frames per call (`q_chunk` 1024, fits a T4) and, on VideoMAE, the 2:1 guide it was "
                "trained with. Propagation uses query blocks so the 112² affinity fits in memory."),
    "blocks": [
        dict(id="diag-resolution", heading="1 · Low J&F for every method: the resolution",
             paragraphs=[
                 ("Swin-T at 224 has a 7×7 token grid, and the 56² propagation grid caps J&F at 0.71 even with perfect "
                  "features. Objects smaller than a token vanish for every upsampler. Raising the backbone input and the "
                  "grid together fixes it; the DINO reference protocol (no upsampler) gives 0.581, the order of the "
                  "published 0.623, so the propagation and scoring code are sound."),
             ],
             table=(["Input → grid (DINOv2-B, 5 clips)", "Ceiling", "Bilinear", "AnyUp2D", "AnyUp3D"],
                    [["224² → 56²", "0.71", "0.311", "0.398", "0.326"],
                     ["448² → 112²", "0.86", "0.590", "0.763", "0.562"],
                     ["448×798 → 112×200", "0.89", "0.663", "0.791", "0.595"]]),
             note="Ceiling = ground-truth masks resized to the grid and back. A spatial window in propagation had no effect (±0.001)."),
        dict(id="diag-anyup3d", heading="2 · AnyUp3D below AnyUp2D: the backbone and the training",
             paragraphs=[
                 ("T12 compared AnyUp3D and AnyUp2D on the same features, at 448 → 112² on 3 clips (parkour, bmx-trees, "
                  "blackswan), on DINOv2 and on VideoMAE, AnyUp3D's training backbone. The step6500 checkpoint was trained "
                  "on VideoMAE features only, with 1–2 feature frames per call."),
             ],
             table=(["J&F (lost object-frames)", "DINOv2 448", "VideoMAE 224", "VideoMAE 448"],
                    [["AnyUp2D", "0.735 (0 %)", "0.267 (53 %)", "0.551 (12 %)"],
                     ["AnyUp3D, 8 per call", "0.514 (15 %)", "0.385 (24 %)", "0.534 (12 %)"],
                     ["AnyUp3D, 1 per call", "0.617 (13 %)", "—", "0.492 (13 %)"],
                     ["AnyUp3D, temporal attention off", "0.602 (8 %)", "—", "0.494 (15 %)"],
                     ["AnyUp3D − AnyUp2D", "−0.220", "+0.118", "−0.017"]]),
             note=("Lost object-frames: the object is in the ground truth but has no predicted pixel. VideoMAE 224 has only 14² "
                   "tokens and fails like Swin-T 224; its numbers are not usable.")),
        dict(id="diag-findings", heading="What the diagnosis shows",
             paragraphs=[
                 ("The backbone affects the results strongly: the same checkpoint is 0.220 below AnyUp2D on DINOv2 and only "
                  "0.017 below it on VideoMAE. AnyUp3D scores about the same on both backbones, while AnyUp2D gains from "
                  "DINOv2's better features, so AnyUp3D does not exploit features it was not trained on."),
                 ("It is most likely the backbone and weak training together: even on its own backbone AnyUp3D only ties "
                  "AnyUp2D, and without its temporal part it is 0.060 below. The temporal window is not what breaks it: on "
                  "VideoMAE, switching the temporal attention off changes J&F by only −0.04, and the frames per call are "
                  "not the cause either."),
                 ("Next step: proper training of AnyUp3D (P2), with the goal of clearly beating AnyUp2D on VideoMAE at 448 → 112²."),
             ]),
        dict(id="diag-memory", heading="3 · AnyUp3D memory",
             paragraphs=[
                 ("AnyUp3D builds its full boolean attention mask, (T·H·W) × (T·h·w), on the CPU and copies it to the GPU on "
                  "every call; `q_chunk_size` chunks only the attention. On a T4 at 112² one call peaks at 6.5 GiB for 8 frames "
                  "and 12.7 GiB for 16, which is why Exp 3 uses 8 frames per call. Building the mask per query chunk is the "
                  "planned fix."),
             ]),
    ],
    "notebooks": [
        ("experiments/diagnostics/exp3_debug.ipynb", "T11", "resolution ceiling, spatial window in propagation, DINOv2 instead of Swin-T, Swin-T at 448"),
        ("experiments/diagnostics/exp3_debug_E.ipynb", "T11", "resolution ladder with DINOv2-B and the DINO reference protocol (Test E)"),
        ("experiments/diagnostics/exp3_anyup3d_mem.ipynb", "T11", "AnyUp3D peak memory per grid, frames per call and query chunk"),
        ("experiments/diagnostics/exp3_anyup3d_diag.ipynb", "T12", "AnyUp3D vs AnyUp2D: frames per call, temporal attention off, VideoMAE 224 and 448, feature diagnostics, visuals"),
        ("experiments/diagnostics/exp3_video_mae_hr.ipynb", "T12", "saved run 2 of the T12 notebook (VideoMAE 448) with its outputs"),
    ],
}
