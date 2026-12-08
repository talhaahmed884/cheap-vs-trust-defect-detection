#!/bin/bash
# Mini Project 3 on one Polaris GPU: heatmaps and masking for every MP1 / MP2 model,
# then the summary tables and the example-heatmap figure.
#
# Needs the MP1 and MP2 runs of the same split (results/mp1/, results/mp2/ and their
# weights/ folders). Submit from the repo root:
#   sbatch cluster/polaris/mp3.sbatch                                       # everything
#   sbatch cluster/polaris/mp3.sbatch --models resnet18 yolo11n --variants raw
#   sbatch cluster/polaris/mp3.sbatch --folds 0 --seeds 0 --max-images 6 --tag smoke   # quick test
#
# Arguments go to run_trust.py. Resources match the "basic" QOS (4 CPU, 1 GPU, 4 GB).
#SBATCH --job-name=mp3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source cluster/polaris/env.sh
SPLIT="${SPLIT:-grouped}"   # grouped | camera | random (needs MP1 / MP2 runs of that split)

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date), split=${SPLIT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -d data/cache/raw ] || [ "$(ls data/cache/raw | wc -l)" -lt 240 ]; then
    python scripts/cache_images.py
fi

export PYTHONWARNINGS=ignore   # sklearn's StratifiedGroupKFold warning on every SVM refit
# SVM feature / occlusion workers: 3, not 4. Each is a separate process (~0.5 GB);
# with 4 the laptop measured 3.0 GB unique memory in total, too close to the 4 GB limit.
export LOKY_MAX_CPU_COUNT=3
python experiments/mp3_trust/run_trust.py --split "$SPLIT" "$@"
python experiments/mp3_trust/summarize.py --split "$SPLIT"
python experiments/mp3_trust/show_heatmaps.py --split "$SPLIT"
echo "done at $(date)"
