#!/bin/bash
#SBATCH --job-name=all-analysis
#SBATCH --output=outputs/logs/analysis/all_analysis_%j.out
#SBATCH --error=outputs/logs/analysis/all_analysis_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -uo pipefail


# ==========================================================
# PROJECT DIRECTORY
# ==========================================================

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"

ENV_NAME="${ANALYSIS_ENV:-gridded_dataset}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

LOG_DIR="${PROJECT_DIR}/outputs/logs/analysis"
mkdir -p "${LOG_DIR}"

JOB_ID="${SLURM_JOB_ID:-manual}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
MASTER_LOG="${LOG_DIR}/run_all_analysis_${JOB_ID}_${TIMESTAMP}.log"

exec > >(tee -a "${MASTER_LOG}") 2>&1


# ==========================================================
# JOB INFORMATION
# ==========================================================

echo "============================================================"
echo "RUN ALL ANALYSES"
echo "Job ID:       ${JOB_ID}"
echo "Node:         $(hostname)"
echo "Project:      ${PROJECT_DIR}"
echo "Environment:  ${ENV_NAME}"
echo "CPUs:         ${CPUS}"
echo "Start time:   $(date)"
echo "Master log:   ${MASTER_LOG}"
echo "============================================================"


# ==========================================================
# THREAD SETTINGS
# ==========================================================

export OMP_NUM_THREADS="${CPUS}"
export OPENBLAS_NUM_THREADS="${CPUS}"
export MKL_NUM_THREADS="${CPUS}"
export NUMEXPR_NUM_THREADS="${CPUS}"

# Prevent Matplotlib from trying to open a GUI
export MPLBACKEND="Agg"


# ==========================================================
# CHECK CONDA
# ==========================================================

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda was not found in PATH."
    exit 1
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    echo "ERROR: Conda environment '${ENV_NAME}' was not found."
    exit 1
fi


# ==========================================================
# ANALYSIS SCRIPTS
# ==========================================================

ANALYSES=(
    "scripts/postprocessing/climatology/average_daily_precip.py"
    "scripts/postprocessing/climatology/daily_precipitation_std.py"
    "scripts/postprocessing/climatology/interannual_coefficient_of_variation.py"
    "scripts/postprocessing/climatology/seasonal_mean_daily_precipitation.py"

    "scripts/postprocessing/extreme_indices/cdd_climatology.py"
    "scripts/postprocessing/extreme_indices/r95p_days_climatology.py"

    "scripts/postprocessing/evaluation/annual_cycle.py"
    "scripts/postprocessing/evaluation/qqplot.py"
    "scripts/postprocessing/evaluation/seasonal_rmse_bias.py"
    "scripts/postprocessing/evaluation/taylor_diagram.py"

    "scripts/postprocessing/ensemble/ensemble_mean_spread_relative_uncertainty.py"
)

FAILED=()
TOTAL="${#ANALYSES[@]}"


# ==========================================================
# RUN ANALYSES
# ==========================================================

for i in "${!ANALYSES[@]}"; do

    REL_SCRIPT="${ANALYSES[$i]}"
    ABS_SCRIPT="${PROJECT_DIR}/${REL_SCRIPT}"

    NUMBER=$((i + 1))
    NAME="$(basename "${REL_SCRIPT}" .py)"

    STEP_LOG="${LOG_DIR}/$(printf '%02d' "${NUMBER}")_${NAME}_${JOB_ID}.log"

    echo
    echo "============================================================"
    echo "[${NUMBER}/${TOTAL}] ${REL_SCRIPT}"
    echo "Step log: ${STEP_LOG}"
    echo "============================================================"

    if [[ ! -f "${ABS_SCRIPT}" ]]; then
        echo "ERROR: Script not found: ${REL_SCRIPT}"
        FAILED+=("${REL_SCRIPT}")

        if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
            exit 1
        fi

        continue
    fi

    START_TIME="$(date +%s)"

    conda run \
        --no-capture-output \
        -n "${ENV_NAME}" \
        python -u "${ABS_SCRIPT}" \
        2>&1 | tee "${STEP_LOG}"

    STATUS=${PIPESTATUS[0]}

    END_TIME="$(date +%s)"
    ELAPSED=$((END_TIME - START_TIME))

    if [[ "${STATUS}" -eq 0 ]]; then
        echo "SUCCESS: ${REL_SCRIPT} (${ELAPSED} s)"
    else
        echo "FAILED: ${REL_SCRIPT} (exit ${STATUS}, ${ELAPSED} s)"
        FAILED+=("${REL_SCRIPT}")

        if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
            echo "Stopping at first failed analysis."
            exit "${STATUS}"
        fi
    fi

done


# ==========================================================
# SUMMARY
# ==========================================================

echo
echo "============================================================"
echo "ANALYSIS RUN SUMMARY"
echo "============================================================"

if (( ${#FAILED[@]} == 0 )); then
    echo "All ${TOTAL} analyses completed successfully."
    echo "End time: $(date)"
    exit 0
fi

echo "${#FAILED[@]} of ${TOTAL} analyses failed:"

for script in "${FAILED[@]}"; do
    echo "  - ${script}"
done

echo "End time: $(date)"

exit 1
