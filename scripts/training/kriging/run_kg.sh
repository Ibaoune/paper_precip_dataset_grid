#!/bin/bash
#SBATCH --job-name=kg
#SBATCH --output=outputs/logs/kriging/kg_%j.out
#SBATCH --error=outputs/logs/kriging/kg_%j.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail

# ==========================================================
# PROJECT DIRECTORY
# ==========================================================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_DIR}"

# ==========================================================
# PATHS
# ==========================================================

PYTHON_SCRIPT="${PROJECT_DIR}/scripts/training/kriging/kriging.py"

OUTPUT_FILE="${KRIGING_OUTPUT_FILE:-${PROJECT_DIR}/data/generated/interpolation_output/kriging.nc}"

# ==========================================================
# JOB INFORMATION
# ==========================================================

echo "=============================================="
echo "KRIGING"
echo "=============================================="
echo "Project:    ${PROJECT_DIR}"
echo "Script:     ${PYTHON_SCRIPT}"
echo "Output:     ${OUTPUT_FILE}"
echo "Start time: $(date)"
echo "=============================================="

# ==========================================================
# THREAD SETTINGS
# ==========================================================

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ==========================================================
# RUN KRIGING
# ==========================================================

conda run --no-capture-output \
    -n gridded_dataset \
    python -u "${PYTHON_SCRIPT}" \
    --start_date 1979-01-01 \
    --end_date 2014-12-31 \
    --output_file "${OUTPUT_FILE}"

echo "=============================================="
echo "KRIGING COMPLETED SUCCESSFULLY"
echo "End time: $(date)"
echo "=============================================="
