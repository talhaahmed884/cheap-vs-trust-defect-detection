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

**Background-only AUC.** "Still defective after removal" mixes what the background says
with what a model does when it sees no insulator. So the `components_removed` photos of
**both** classes are also scored: `auc_background` is the AUC on them (0.5 = the
background alone tells the model nothing), next to `auc_original` on the same photos.
On the Polaris run the SVM and small CNN keep their full AUC without any insulator
(0.96 / 0.96 raw), ResNet-18 nearly (0.95 vs 0.97), MobileNet 0.88, YOLO11n 0.66.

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

## 3. Controls: why is YOLO the trustworthy rung?

YOLO11n differs from the classifiers in three ways at once: box labels, a detector,
and 640 px input (the classifiers see 336 × 224). `run_controls.py` trains ResNet-18
runs that each change one thing, everything else as in MP1, and MP3 scores them like
any rung (`results/mp3_controls/`, then the same MP3 tables):

| Control | Changes | Question |
|---|---|---|
| `resnet18_swap` | training photos keep their label boxes and get a random other training photo's background (components inpainted away), "Mixed-Rand" (Xiao et al. 2021); test time is an ordinary ResNet-18 | does box information during training make a classifier read the insulator? |
| `resnet18_640` | plain training at 640 × 427 | could the classifiers simply not see the defect at 336 × 224? |
| `resnet18_random` | untrained, random weights (Adebayo et al. 2018) | do the heatmap scores come from what a model learned? A method that scores this model like the trained ones does not |

Limits of the swap: a box is a rectangle, so some of the photo's own sky stays inside
it, and the camera's colour / sharpness is in the insulator's pixels too; swapping
removes the background, not the camera. A first attempt, penalising the input
gradient outside the boxes ("right for the right reasons", Ross et al. 2017), fitted
the 190 training photos (outside share 0.70 → 0.26) without changing new ones (~0.75
on validation) and was dropped (see the `run_controls.py` docstring).

```bash
python experiments/mp3_trust/run_controls.py                       # 3 controls x 5 folds x 3 seeds
python experiments/mp1_cheap_ladder/summarize.py --project mp3_controls   # their accuracy and cost
python experiments/mp3_trust/run_trust.py --models resnet18_swap resnet18_640 resnet18_random
python experiments/mp3_trust/summarize.py                          # MP3 tables, ladder + controls
```
On Polaris: `sbatch cluster/polaris/mp3_controls.sbatch` (quick test: `SMOKE=1 sbatch ...`).

## 4. Stability

Std across folds and seeds is in every MP1 / MP2 / MP3 table (`mean ± std`).
