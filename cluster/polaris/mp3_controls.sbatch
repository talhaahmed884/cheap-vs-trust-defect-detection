#!/bin/bash
# MP3 controls on one Polaris GPU: train the three ResNet-18 controls (background swap,
# 640 px, untrained), score them like every other rung (heatmaps + masking), and
# rebuild the MP3 tables with them included. See experiments/mp3_trust/run_controls.py.
#
# Needs results/mp3/ from mp3.sbatch only for the combined tables; the controls
# themselves need nothing but the cached images. Submit from the repo root:
#   sbatch cluster/polaris/mp3_controls.sbatch                                   # everything
#   sbatch cluster/polaris/mp3_controls.sbatch --controls swap                   # arguments go to run_controls.py
#   SMOKE=1 sbatch cluster/polaris/mp3_controls.sbatch                           # quick test (fold 0, seed 0,
#                                                                                # 2 epochs, 6 photos) -> results/smoke/
#
# Resources match the "basic" QOS (4 CPU, 1 GPU, 4 GB). On the laptop a 640 px run
# held ~200 MB of images; training each model takes seconds to a minute.
#SBATCH --job-name=mp3c
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source cluster/polaris/env.sh
SPLIT="${SPLIT:-grouped}"   # grouped | camera | random
MODELS="resnet18_swap resnet18_640 resnet18_random"

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date), split=${SPLIT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -d data/cache/raw ] || [ "$(ls data/cache/raw | wc -l)" -lt 240 ]; then
    python scripts/cache_images.py
fi
export PYTHONWARNINGS=ignore
export LOKY_MAX_CPU_COUNT=3

if [ "${SMOKE:-0}" = "1" ]; then   # untagged runs in a separate folder, so MP3 finds them
    python experiments/mp3_trust/run_controls.py --split "$SPLIT" --folds 0 --seeds 0 --epochs 2 --results-dir results/smoke
    python experiments/mp3_trust/run_trust.py --split "$SPLIT" --models $MODELS --folds 0 --seeds 0 --max-images 6 \
        --results-dir results/smoke
    python experiments/mp3_trust/summarize.py --split "$SPLIT" --results-dir results/smoke
    echo "smoke test done at $(date)"
    exit 0
fi

python experiments/mp3_trust/run_controls.py --split "$SPLIT" "$@"
python experiments/mp1_cheap_ladder/summarize.py --split "$SPLIT" --project mp3_controls   # accuracy and cost
python experiments/mp3_trust/run_trust.py --split "$SPLIT" --models $MODELS
python experiments/mp3_trust/summarize.py --split "$SPLIT"                                 # ladder + controls
python experiments/mp3_trust/show_heatmaps.py --split "$SPLIT" \
    --runs resnet18_raw resnet18_swap_raw resnet18_640_raw resnet18_random_raw --methods gradcam occlusion \
    --out "results/mp3$([ "$SPLIT" = grouped ] || echo "_$SPLIT")/figures/controls.png"
echo "done at $(date)"
