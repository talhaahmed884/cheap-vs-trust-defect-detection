#!/bin/bash
# One-time setup of the conda env on Polaris. Run from the repo root, inside an
# interactive GPU session so the GPU check at the end works:
#
#   srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=4G --time=01:00:00 --pty bash
#   nvidia-smi                                  # note "CUDA Version" (top right)
#   bash cluster/polaris/setup_env.sh cu132     # CUDA tag <= that version (see below)
#
# PyTorch's CUDA wheels bundle the CUDA runtime, so no `module load cuda` is needed;
# the only requirement is a driver that supports the wheel's CUDA version:
#   nvidia-smi CUDA Version >= 13.2  -> cu132
#                           >= 13.0  -> cu130
#                           >= 12.8  -> cu128
# All of these support H200 (Hopper) GPUs.
set -euo pipefail

CUDA_TAG="${1:?usage: setup_env.sh <cuda tag, e.g. cu132>}"
ENV_NAME="${ENV_NAME:-cheap-vs-trust-defect-detection}"

eval "$(conda shell.bash hook)"
if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -y -n "$ENV_NAME" python=3.12
fi
conda activate "$ENV_NAME"

# CUDA build of PyTorch first, so requirements.txt finds torch already installed
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
pip install -r requirements.txt
pip install -e .

# Download the ImageNet weights now, in case compute nodes cannot reach the internet
python -c "from torchvision import models; models.mobilenet_v3_small(weights='DEFAULT'); models.resnet18(weights='DEFAULT')"
mkdir -p weights   # YOLO11n for MP2 (configs/default.yaml: mp2.model)
python -c "from ultralytics import YOLO; YOLO('weights/yolo11n.pt')"

python - <<'EOF'
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("GPU matmul OK:", float((x @ x).abs().mean()) > 0)
EOF
