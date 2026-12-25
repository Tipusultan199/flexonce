#!/usr/bin/env bash
#SBATCH --job-name=flexonce
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# If your cluster needs them, remove one "#" from these lines and fill them in:
##SBATCH --partition=gpu
##SBATCH --account=your_account
#
# The whole study: fetch the recordings, signals and fingerprints, the closed-form method, all comparison networks, statistics,
# figures, and results_<name>.zip in this folder. Finished parts are skipped when it is started again.
#
#   sbatch hpc/run.sbatch                                 on a SLURM cluster
#   CONFIG=configs/quick.yaml sbatch hpc/run.sbatch       a first look with 24 people
#   bash hpc/run_here.sh                                  on a machine you are already logged in to
# One { ... } block: bash reads all of it first, so replacing this file cannot change a run that has started.
{
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f configs/main.yaml ]; then echo "Start this from the project folder."; exit 1; fi
mkdir -p logs
unset PYTHONPATH
CONFIG=${CONFIG:-configs/main.yaml}
# one thread per process for the numerical libraries: the stages start their own processes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/cache/matplotlib}
mkdir -p "$MPLCONFIGDIR"

echo "$CONFIG on $(hostname) at $(date), GPU ${CUDA_VISIBLE_DEVICES:-any}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv || true
.venv/bin/flexonce check
.venv/bin/flexonce run -c "$CONFIG" ${WORKERS:+--workers "$WORKERS"} ${EXTRA:-}
echo "finished at $(date)"
exit
}
