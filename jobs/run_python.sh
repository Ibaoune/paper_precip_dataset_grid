#!/bin/bash
#SBATCH --job-name=python-job
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch jobs/run_python.sbatch <conda_env> <python_script> [args...]"
    exit 1
fi

ENV_NAME="$1"
PYTHON_SCRIPT="$2"
shift 2

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda was not found in PATH."
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "Environment: ${ENV_NAME}"
echo "Script:      ${PYTHON_SCRIPT}"
echo "Args:        $*"
python "${PYTHON_SCRIPT}" "$@"
