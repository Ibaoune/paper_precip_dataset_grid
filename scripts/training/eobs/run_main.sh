#!/bin/bash
#SBATCH --job-name=gam_tps_monthly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-431%4
#SBATCH --output=outputs/logs/eobs/gam_tps_%A_%a.out
#SBATCH --error=outputs/logs/eobs/gam_tps_%A_%a.err

set -euo pipefail

# ==========================================================
# PROJECT DIRECTORY
# ==========================================================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_DIR}"

# ==========================================================
# PATHS
# ==========================================================

PYTHON_SCRIPT="${PROJECT_DIR}/scripts/training/eobs/main.py"

STATION_FILE="${PROJECT_DIR}/data/intermediate/stations/ABH_cleaned.csv"

OUTPUT_DIR="${GAM_TPS_OUTPUT_DIR:-${PROJECT_DIR}/data/generated/interpolation_output/gam_tps_daily}"

# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================

mkdir -p "${OUTPUT_DIR}"

# ==========================================================
# YEAR / MONTH FROM ARRAY INDEX
# ==========================================================

YEAR=$((1979 + SLURM_ARRAY_TASK_ID / 12))
MONTH=$((SLURM_ARRAY_TASK_ID % 12 + 1))

# ==========================================================
# JOB INFORMATION
# ==========================================================

echo "=============================================="
echo "E-OBS / GAM-TPS INTERPOLATION"
echo "=============================================="
echo "Project:    ${PROJECT_DIR}"
echo "SLURM task: ${SLURM_ARRAY_TASK_ID}"
echo "Year:       ${YEAR}"
echo "Month:      ${MONTH}"
echo "Input:      ${STATION_FILE}"
echo "Output:     ${OUTPUT_DIR}"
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
# RUN MODEL
# ==========================================================

conda run --no-capture-output \
    -n gridded_dataset \
    python -u "${PYTHON_SCRIPT}" \
    --file_path "${STATION_FILE}" \
    --output_file "${OUTPUT_DIR}" \
    --year "${YEAR}" \
    --month "${MONTH}"

echo "=============================================="
echo "E-OBS task completed successfully"
echo "Year:  ${YEAR}"
echo "Month: ${MONTH}"
echo "End time: $(date)"
echo "=============================================="
