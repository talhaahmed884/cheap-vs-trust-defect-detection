#!/bin/bash
# Mini Project 1 on one Polaris GPU: cache images (if needed), SVM, deep models, summary.
#
# Submit from the repo root (logs/ must exist, it is in the repo):
#   sbatch cluster/polaris/mp1.sbatch                          # full grid (135 deep runs)
#   sbatch cluster/polaris/mp1.sbatch --models resnet18        # arguments go to run_dl.py
#   sbatch cluster/polaris/mp1.sbatch --folds 0 --seeds 0 --epochs 2 --tag smoke   # quick test
#   SPLIT=camera sbatch cluster/polaris/mp1.sbatch               # other fold scheme -> results/mp1_camera/
#   SPLIT=random sbatch cluster/polaris/mp1.sbatch               # no burst grouping -> results/mp1_random/
#
# Resources match the "basic" QOS (max 4 CPU, 1 GPU, 4 GB RAM per job). A full run
# peaked at ~1.8 GB RAM on a laptop.
#SBATCH --job-name=mp1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source cluster/polaris/env.sh
SPLIT="${SPLIT:-grouped}"   # grouped | camera | random (see src/ladder/splits.py)

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date), split=${SPLIT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -d data/cache/retinex ] || [ "$(ls data/cache/retinex | wc -l)" -lt 240 ]; then
    python scripts/cache_images.py
fi

# The SVM is cheap (~1-2 min); running it here too keeps every model's CPU
# latency measured on the same hardware. Skip with SKIP_SVM=1.
if [ "${SKIP_SVM:-0}" != "1" ]; then
    python experiments/mp1_cheap_ladder/run_svm.py --split "$SPLIT"
fi

python experiments/mp1_cheap_ladder/run_dl.py --split "$SPLIT" "$@"
python experiments/mp1_cheap_ladder/summarize.py --split "$SPLIT"
echo "done at $(date)"
