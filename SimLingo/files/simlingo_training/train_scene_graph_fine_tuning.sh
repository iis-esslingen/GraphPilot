#!/bin/bash
#SBATCH --job-name=train_simlingo_scene_graph_ft
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --partition=gpu8
#SBATCH --output=train_logs/%x_%j.out
#SBATCH --error=train_logs/%x_%j.err

# [GraphPilot] Generic single/multi-node SLURM launcher for SimLingo fine-tuning
source ~/.bashrc
conda activate simlingo # TODO: update conda environment name if needed

set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ "$(basename "$SUBMIT_DIR")" == "simlingo_training" ]]; then
    REPO_ROOT="$(cd "$SUBMIT_DIR/.." && pwd)"
else
    REPO_ROOT="$SUBMIT_DIR"
fi

mkdir -p "$REPO_ROOT/train_logs" "$SUBMIT_DIR/train_logs"

EXPERIMENT="${1:-scene_graph_fine_tuning}"

echo "REPO_ROOT: $REPO_ROOT"
echo "EXPERIMENT: $EXPERIMENT"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}  NODES: ${SLURM_JOB_NUM_NODES:-1}"

export CARLA_ROOT="${CARLA_ROOT:-$REPO_ROOT/carla}"
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/:${PYTHONPATH:-}:${REPO_ROOT}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export NCCL_DEBUG=WARN
export WANDB_MODE="${WANDB_MODE:-offline}"
export HYDRA_FULL_ERROR=1
export WANDB__SERVICE_WAIT=300

cd "$REPO_ROOT"

start_ts=$(date +%s)
echo "[INFO] Job ${SLURM_JOB_ID:-N/A} started at $(date)"

if [[ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]]; then
    unset MASTER_ADDR
    srun python -u simlingo_training/train.py \
        experiment="$EXPERIMENT" \
        num_nodes="${SLURM_JOB_NUM_NODES}"
else
    export MASTER_ADDR="${MASTER_ADDR:-localhost}"
    env -u SLURM_JOB_ID -u SLURM_NTASKS python -u simlingo_training/train.py \
        experiment="$EXPERIMENT"
fi

end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

printf "[INFO] Job %s finished at %s\n" "${SLURM_JOB_ID:-N/A}" "$(date)"
printf "[INFO] Elapsed wall time: %02dh:%02dm:%02ds\n" \
        $((elapsed/3600)) $((elapsed%3600/60)) $((elapsed%60))
