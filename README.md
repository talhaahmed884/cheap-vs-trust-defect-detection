# How Cheap Can a Defect Detector Be? Cost vs. Trust for Power Grid Inspection

CS 5190 group project: Francisco Gomez Hernandez, Talha Ahmed, Trung Vong. Instructor: Dr. Sai Kosaraju.

**Question:** with only 240 images, how cheap can a defect detection model be and still give an answer we can trust?

We compare a ladder of models, from HOG/LBP/HSV + SVM up to YOLO, on **accuracy**, **cost** and **trust**.
See [docs/proposal.pdf](docs/proposal.pdf).

## Repo layout

```
configs/default.yaml   shared settings (paths, folds, seeds)
Dataset/               InspectionDataSet as released (do not edit)
data/                  generated, small: index.csv, folds.csv (+ folds_camera/random.csv)
src/ladder/            library code
  data.py              index + label parsing (polygons -> boxes)
  splits.py            grouped stratified 5-fold (+ camera-balanced / random variants)
  preprocess.py        CLAHE / Retinex
  masking.py           HSV sky masking + label-box controls (MP3)
  features.py          HOG + LBP + HSV histogram
  models/              classical, small_cnn, pretrained, yolo
  metrics.py           accuracy/F1, timing, model size
  report.py            summary-table rows (camera rule, accuracy by camera)
  explain.py           Grad-CAM / EigenCAM / occlusion, heatmap-in-box (MP3)
  trust.py             one scoring + heatmap interface over every rung (MP3)
scripts/               one-off data prep (build_index, make_folds)
experiments/           one folder per mini project (MP1, MP2, MP3)
notebooks/             exploration
results/               run outputs (git-ignored)
report/                final IEEE report
```

## Setup

```bash
conda create -n cheap-vs-trust-defect-detection python=3.12
conda activate cheap-vs-trust-defect-detection
pip install -r requirements.txt
pip install --force-reinstall --no-deps "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132
pip install -e .
python scripts/build_index.py
python scripts/cache_images.py
python scripts/make_folds.py
```

`requirements.txt` installs the CPU build of PyTorch; the second line swaps in the CUDA
13.2 build so the deep models train on an NVIDIA GPU (tested on an RTX 5060 Laptop GPU,
driver 621.47). Check with `python -c "import torch; print(torch.cuda.is_available())"`.

## Running on Polaris (CPP HPC)

Scripts are in `cluster/polaris/`. Work from the AI directory (`~/ai`), which is on a
separate file server meant for ML jobs.

```bash
cd ~/ai && git clone https://github.com/talhaahmed884/cheap-vs-trust-defect-detection.git && cd cheap-vs-trust-defect-detection
srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=4G --time=01:00:00 --pty bash   # interactive GPU node
nvidia-smi                                    # read "CUDA Version"
bash cluster/polaris/setup_env.sh cu132       # cu132 / cu130 / cu128, <= that version
exit
sbatch cluster/polaris/mp1.sbatch --folds 0 --seeds 0 --epochs 2 --tag smoke      # quick test
sbatch cluster/polaris/mp1.sbatch             # full MP1: cache, SVM, 135 deep runs, summary
squeue -u $USER                               # watch; log in logs/mp1_<jobid>.out
SPLIT=camera sbatch cluster/polaris/mp1.sbatch   # optional other fold scheme -> results/mp1_camera/
sbatch cluster/polaris/mp2.sbatch             # MP2: YOLO11n on the same folds -> results/mp2/
SPLIT=authors sbatch cluster/polaris/mp2.sbatch  # YOLO on the authors' train/val split
sbatch cluster/polaris/mp3.sbatch             # MP3: heatmaps + masking for every MP1/MP2 model -> results/mp3/
sbatch cluster/polaris/mp3_controls.sbatch    # MP3 controls: ResNet-18 with swapped backgrounds / 640 px / untrained
```

The job script asks for what the default `basic` account allows (1 GPU, 4 CPUs, 4 GB RAM);
the basic and student-advanced accounts can only use one GPU at a time.

## Dataset notes

- 240 images: `Defective/A_F (n).JPG` and `Normal/A_G (n).JPG`, 120 each.
- Labels are YOLO **segmentation polygons**, not boxes. `ladder.data.polygon_to_box` converts them.
- YOLO class 0 = defective component, class 1 = normal component (opposite of our image labels, where defective = 1).
- `A_F (80)` has no label file and is not in the authors' split. Authors' split: 191 train / 48 val (87 val objects).
- `Dataset/ComputerVision.py` is the authors' preprocessing script; kept for reference only.
- **Shortcuts in the data:** 96/120 Normal photos come from one Canon camera (2021) and no
  Defective photo does ("Canon → normal" alone scores 0.90). Aspect ratio and orientation
  follow the camera, so every image is centre-cropped to 3:2 landscape
  (`ladder.data.prepare_image`). Defective photos are also mostly close-ups while many
  Normal photos are wide shots. See `experiments/mp1_cheap_ladder/README.md`.

## Plan

- [x] MP1: cheap end of the ladder (SVM, small CNN, MobileNetV3/ResNet-18; with and without CLAHE/Retinex)
- [x] MP2: YOLO reference (5 folds x seeds, mAP + image-level accuracy)
- [ ] MP3: trust (heatmap-in-box, background masking, stability)
- [ ] Final IEEE report
