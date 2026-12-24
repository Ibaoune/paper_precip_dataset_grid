#!/bin/bash
#SBATCH --job-name=training
#SBATCH --output=outputs/logs/training_%j.out
#SBATCH --error=outputs/logs/training_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/outputs/logs"

submit_job() {
    local result
    result=$(sbatch --parsable "$@")
    echo "${result%%;*}"
}

echo "============================================================"
echo "TRAINING JOB"
echo "Project: ${PROJECT_DIR}"
echo "Start time: $(date)"
echo "============================================================"

echo "Submitting Random Forest training..."
RF_ID=$(submit_job scripts/training/rfsi/run_rfsi.sh)

echo "Submitting XGBoost training..."
XGB_ID=$(submit_job scripts/training/xgboost/run_xg.sh)

echo "Submitting Kriging training..."
KG_ID=$(submit_job scripts/training/kriging/run_kg.sh)

echo "Submitting E-OBS interpolation training..."
EOBS_ID=$(submit_job scripts/training/eobs/run_main.sh)

echo "============================================================"
echo "Training jobs submitted:"
echo "RF:      ${RF_ID}"
echo "XGBoost: ${XGB_ID}"
echo "Kriging: ${KG_ID}"
echo "E-OBS:   ${EOBS_ID}"
echo "============================================================"
