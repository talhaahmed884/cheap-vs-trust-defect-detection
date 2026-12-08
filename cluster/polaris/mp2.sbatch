#!/bin/bash
# Mini Project 2 on one Polaris GPU: YOLO11n on the MP1 folds, then the summary table.
#
# Submit from the repo root:
#   sbatch cluster/polaris/mp2.sbatch                                  # 5 grouped folds x 3 seeds
#   SPLIT=authors sbatch cluster/polaris/mp2.sbatch                    # authors' train/val split
#   SPLIT=camera sbatch cluster/polaris/mp2.sbatch                     # other MP1 fold schemes
#   sbatch cluster/polaris/mp2.sbatch --folds 0 --seeds 0 --epochs 2 --tag smoke   # quick test
#
# Arguments go to run_yolo.py. Resources match the "basic" QOS (4 CPU, 1 GPU, 4 GB);
# with 0 data-loading workers (configs/default.yaml) a run peaked at ~3.5 GB on a laptop.
#SBATCH --job-name=mp2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source cluster/polaris/env.sh
SPLIT="${SPLIT:-grouped}"   # grouped | camera | random | authors

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date), split=${SPLIT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -d data/cache/raw ] || [ "$(ls data/cache/raw | wc -l)" -lt 240 ]; then
    python scripts/cache_images.py
fi
if [ ! -f weights/yolo11n.pt ]; then
    echo "weights/yolo11n.pt missing: run cluster/polaris/setup_env.sh (or download it on a login node)" >&2
    exit 1
fi

python experiments/mp2_yolo/run_yolo.py --split "$SPLIT" "$@"
python experiments/mp2_yolo/summarize.py --split "$SPLIT"
echo "done at $(date)"
