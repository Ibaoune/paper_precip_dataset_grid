#!/bin/bash
#SBATCH --job-name=postprocessing
#SBATCH --output=outputs/logs/postprocessing_%j.out
#SBATCH --error=outputs/logs/postprocessing_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/outputs/logs" "${PROJECT_DIR}/outputs/logs/analysis"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda was not found in PATH."
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

echo "============================================================"
echo "POSTPROCESSING JOB"
echo "Project: ${PROJECT_DIR}"
echo "Start time: $(date)"
echo "============================================================"

echo "1/4 Assembling training outputs..."
conda run --no-capture-output -n gridded_dataset python -u scripts/postprocessing/assemble_training_outputs.py

echo "2/4 Regridding to MSWEP..."
conda run --no-capture-output -n xesmf_env python -u scripts/postprocessing/regrid_to_mswep.py

echo "3/4 Applying station-month completeness filter..."
conda run --no-capture-output -n gridded_dataset python -u scripts/postprocessing/clean_station_months.py

echo "4/4 Running analysis suite..."
bash scripts/postprocessing/run_all_analysis.sh

echo "============================================================"
echo "POSTPROCESSING COMPLETED SUCCESSFULLY"
echo "============================================================"
