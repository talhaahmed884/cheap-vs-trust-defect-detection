# Mini Project 3 — Can we trust it?

Is each rung of the ladder right for the right reasons? Every trained MP1 / MP2 model
(5 folds × 3 seeds; the SVM 5 folds) is re-examined on its own test fold, so no
model is explained on a photo it was trained on.

## 1. Heatmap in the label boxes

| Method | Rungs | What it shows |
|---|---|---|
| Grad-CAM | small CNN, MobileNetV3-Small, ResNet-18 | last conv stage, gradients of the evidence for the true class (+logit Defective, −logit Normal) |
| EigenCAM | the three CNNs and YOLO11n | first principal component of a layer's activations; no gradients or class (YOLO: layer 22, the P5 input of the Detect head, on a 640×416 resize without letterbox padding) |
| Occlusion | every rung, including the SVM | grey out a 96 px patch (stride 48 px) and record how much the evidence for the true class drops |

Occlusion is the one method that works on the whole ladder, so it is the like-for-like
comparison. EigenCAM does not know the class: it shows the layer's strongest pattern,
which on YOLO is sometimes the crossarm or the lower image edge rather than the box. Grad-CAM (classifiers) and EigenCAM (YOLO) are the ones in the proposal.

Per test photo, at 192 × 128:
- **energy**: share of the heatmap inside the boxes. Defective photos use their
  defect boxes; Normal photos their component boxes ("is it looking at the insulator
  at all, or at the sky / the camera's look?").
- **area**: share of the image the boxes cover. A heatmap spread evenly would get
  energy = area, so **lift** = energy / area (1 = no better than chance).
- **hit** (pointing game): is the heatmap's peak inside a box?

Checks: our Grad-CAM matches `pytorch-grad-cam` (correlation 1.0); our YOLO image
score (best class-0 box, computed without NMS) matches ultralytics' `predict` to 4
decimals; the scores reproduce MP1 / MP2's stored predictions (agreement in `run.json`).

## 2. Masking

Every model re-scores its test photos with:

| Condition | What changes | Tests |
|---|---|---|
| `sky_masked` | HSV sky (blue, or bright and colourless) + morphology, filled grey, **outside the label boxes** | does the model need the sky? |
| `components_removed` | every labelled box inpainted from its surroundings | does a Defective photo stay "defective" with its defects gone? |
| `components_only` | everything outside the boxes filled grey | can the model decide from the components alone? |

Two findings shaped these choices (`src/ladder/masking.py`):
- **HSV alone erases white insulators.** White / light-grey porcelain and polymer
  insulators look like bright sky in HSV; on the plain mask a median 38% of the
  Canon normals' component pixels are "sky", and some insulators vanish (A_G (1),
  (35), (70), (106)). So the sky mask is not applied inside label boxes.
- **A grey box is not "removed".** YOLO detects a flat grey rectangle where a
  defective insulator was as a "defective component" (0.86–0.91 on A_F (1), (11),
  (111)), so it would measure the patch's shape. Inpainting leaves no object shape
  (YOLO's score on those photos drops to ≤ 0.02).

Not every component is labelled (e.g. the lower insulators of A_G (44)); those stay in
`components_removed`. The box-based conditions use the labels, so they are
diagnostics, not something a deployed system could do.

## How to run

```bash
python experiments/mp3_trust/run_trust.py          # every MP1 + MP2 run of the grouped folds
python experiments/mp3_trust/summarize.py          # results/mp3/summary.md (+ summary_*.csv)
python experiments/mp3_trust/show_heatmaps.py      # results/mp3/figures/heatmaps.png
```

Subsets: `--models svm resnet18 yolo11n --variants raw --methods occlusion`.
Quick test: `--folds 0 --seeds 0 --max-images 6 --tag smoke --results-dir <folder>`.
On Polaris: `sbatch cluster/polaris/mp3.sbatch` (needs `results/mp1/` and `results/mp2/`
with their `weights/`).

The SVM is not saved by MP1, so it is refitted per fold with the same features, grid
and seed (it reproduces MP1's predictions exactly).

Outputs: `results/mp3/<model>_<variant>/heat.csv` (one row per photo × method × model),
`masking.csv` (one row per photo × condition × model), `run.json`. Column meanings are
in `summarize.py`.

## 3. Stability

Std across folds and seeds is in every MP1 / MP2 / MP3 table (`mean ± std`).
