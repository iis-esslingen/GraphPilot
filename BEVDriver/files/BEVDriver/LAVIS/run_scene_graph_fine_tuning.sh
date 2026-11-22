#!/bin/bash
#SBATCH --job-name=bevdriver_graphpilot_ft
#SBATCH --nodes=8
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=../train_logs/%x_%j.out
#SBATCH --error=../train_logs/%x_%j.err

# [GraphPilot] Example multi-node SLURM training script for BEVDriver
set -euo pipefail

LAVIS_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO_ROOT="$(cd "$LAVIS_DIR/.." && pwd)"

mkdir -p "$REPO_ROOT/train_logs"

export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/BEV_encoder"

CONFIG_BASE_PATH="$LAVIS_DIR/lavis/projects/bevdriver"
CONFIG_PATH="${1:-$CONFIG_BASE_PATH/scene_graph_fine_tuning.yaml}"

echo "REPO_ROOT: $REPO_ROOT"
echo "CONFIG_PATH: $CONFIG_PATH"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}  NODES: ${SLURM_JOB_NUM_NODES:-1}"

cd "$LAVIS_DIR"

start_ts=$(date +%s)
echo "[INFO] Job ${SLURM_JOB_ID:-N/A} started at $(date)"

srun python -m torch.distributed.run \
    --nnodes="${SLURM_JOB_NUM_NODES:-1}" \
    --nproc_per_node="${NPROC_PER_NODE:-1}" \
    --node_rank="${SLURM_NODEID:-0}" \
    --rdzv_id="${SLURM_JOB_ID:-0}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$(scontrol show hostname "$SLURM_JOB_NODELIST" | head -n1):29500" \
    train.py --cfg-path "$CONFIG_PATH"

end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

printf "[INFO] Job %s finished at %s\n" "${SLURM_JOB_ID:-N/A}" "$(date)"
printf "[INFO] Elapsed wall time: %02dh:%02dm:%02ds\n" \
        $((elapsed/3600)) $((elapsed%3600/60)) $((elapsed%60))
