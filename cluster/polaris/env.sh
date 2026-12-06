# Sourced by the Polaris job scripts: activate the project's conda env and keep
# CPU libraries within the cores Slurm gave the job.

ENV_NAME="${ENV_NAME:-cheap-vs-trust-defect-detection}"

# Conda is set up automatically in interactive Polaris shells; batch jobs may not
# read ~/.bashrc, so hook it in explicitly.
if ! command -v conda >/dev/null 2>&1; then
    module load anaconda3 2>/dev/null || module load anaconda 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1   # print progress lines to the log as they happen
