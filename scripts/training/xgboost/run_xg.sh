#!/bin/bash
#SBATCH --job-name=xg
#SBATCH --output=outputs/logs/xgboost/xg_%A_%a.out
#SBATCH --error=outputs/logs/xgboost/xg_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=1979-2014%4

set -euo pipefail

# ==========================================================
# PROJECT DIRECTORY
# ==========================================================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_DIR}"

# ==========================================================
# YEAR
# ==========================================================

YEAR="${SLURM_ARRAY_TASK_ID}"

# ==========================================================
# PATHS
# ==========================================================

PYTHON_SCRIPT="${PROJECT_DIR}/scripts/training/xgboost/main.py"

# ==========================================================
# JOB INFORMATION
# ==========================================================

echo "=============================================="
echo "XGBOOST"
echo "=============================================="
echo "Project:    ${PROJECT_DIR}"
echo "Year:       ${YEAR}"
echo "Script:     ${PYTHON_SCRIPT}"
echo "Start time: $(date)"
echo "=============================================="

# ==========================================================
# THREAD SETTINGS
# ==========================================================

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ==========================================================
# RUN XGBOOST
# ==========================================================

conda run --no-capture-output \
    -n gridded_dataset \
    python -u "${PYTHON_SCRIPT}" "${YEAR}"

echo "=============================================="
echo "XGBOOST COMPLETED SUCCESSFULLY"
echo "Year: ${YEAR}"
echo "End time: $(date)"
echo "=============================================="
