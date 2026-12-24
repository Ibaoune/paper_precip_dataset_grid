#!/bin/bash
#SBATCH --job-name=preprocessing
#SBATCH --output=outputs/logs/preprocessing_%j.out
#SBATCH --error=outputs/logs/preprocessing_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -eo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/outputs/logs"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda was not found in PATH."
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gridded_dataset

# Enable undefined-variable checking only after Conda is initialized
set -u

echo "============================================================"
echo "PREPROCESSING JOB"
echo "Project: ${PROJECT_DIR}"
echo "Start time: $(date)"
echo "============================================================"

echo "1/2 Checking required project inputs..."
python scripts/preprocessing/check_project_inputs.py

echo "2/2 Running station quality control..."
python scripts/preprocessing/clean_explore_data.py

echo "============================================================"
echo "PREPROCESSING COMPLETED SUCCESSFULLY"
echo "End time: $(date)"
echo "============================================================"
