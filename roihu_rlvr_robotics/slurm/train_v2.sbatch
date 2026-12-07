#!/bin/bash
#SBATCH --job-name=boom-v2-train
#SBATCH --partition=gpumedium
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/v2_train_%j.out
#SBATCH --error=logs/v2_train_%j.err
#
# Resumable v2 RLVR training (DAPO / Dr. GRPO + dynamic sampling + curriculum + tightened 0.9x limits)
# on 1x NVIDIA GH200 (96 GiB HBM3, 72 Grace CPU cores).
#
# Submit from roihu-gpu.csc.fi AFTER build_manifests_v2.sbatch and calibrate_v2.sbatch:
#   # 7B medium (recommended):
#   MODEL_NAME=Qwen2.5-Coder-7B-Instruct SEED=42 SNAPSHOT_EVERY=25 \
#     sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/train_v2.sbatch
#
#   # 3B with 50% initial easy mix:
#   MODEL_NAME=Qwen2.5-Coder-3B-Instruct EASY_FRACTION=0.5 LR=2e-5 SEED=42 SNAPSHOT_EVERY=25 \
#     sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/train_v2.sbatch
#
#   # Resume an interrupted/wall-limited run seamlessly:
#   RESUME_RUN_DIR=/scratch/project_2022968/roihu_rlvr_robotics/runs/v2_train_XXXX \
#     MODEL_NAME=Qwen2.5-Coder-7B-Instruct \
#     sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/train_v2.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
BASE_MODULE="${BASE_MODULE:-python-vllm}"
VENV_DIR="${VENV_DIR:-/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv}"
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"

MANIFEST_DIR="${MANIFEST_DIR:-${SCRATCH_DIR}/manifests_v2}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-Coder-7B-Instruct}"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${SCRATCH_DIR}/models/${MODEL_NAME}}"

# Reuse RESUME_RUN_DIR as OUT_DIR when resuming so logs, metrics, and checkpoints stay contiguous.
if [[ -n "${RESUME_RUN_DIR:-}" ]]; then
  OUT_DIR="${RESUME_RUN_DIR}"
  RESUME_ARGS=(--resume-from "${RESUME_RUN_DIR}/checkpoint_latest")
else
  OUT_DIR="${OUT_DIR:-${SCRATCH_DIR}/runs/v2_train_${MODEL_NAME}_s${SEED:-42}_${SLURM_JOB_ID}}"
  RESUME_ARGS=()
fi

# Training hyperparameters (override any via env vars).
BATCH_TICKETS="${BATCH_TICKETS:-64}"
GROUP_SIZE="${GROUP_SIZE:-16}"
HARD_GROUP_SIZE="${HARD_GROUP_SIZE:-32}"
OVERSAMPLE="${OVERSAMPLE:-1.5}"
MAX_STEPS="${MAX_STEPS:-200}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1e-5}"
KL_BETA="${KL_BETA:-0.0}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_TARGETS="${LORA_TARGETS:-all}"
MICROBATCH_SIZE="${MICROBATCH_SIZE:-2}"
LIMIT_SCALE="${LIMIT_SCALE:-0.9}"
OLD_LOGPS_SOURCE="${OLD_LOGPS_SOURCE:-sampler}"
EASY_FRACTION="${EASY_FRACTION:-0.0}"
EASY_FLOOR_BINS="${EASY_FLOOR_BINS:-}"
DEV_EVAL_EVERY="${DEV_EVAL_EVERY:-25}"
DEV_DRAWS="${DEV_DRAWS:-2}"
PATIENCE="${PATIENCE:-4}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-25}"
SEED="${SEED:-42}"
WORKERS="${WORKERS:-48}"
VLLM_TRAIN_GPU_MEM="${VLLM_TRAIN_GPU_MEM:-0.30}"
TRAIN_WALL_MIN="${TRAIN_WALL_MIN:-330}"

mkdir -p "${OUT_DIR}" logs

module purge
module load "${BASE_MODULE}"
source "${VENV_DIR}/bin/activate"

export HF_HOME="${SCRATCH_DIR}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== v2 Train ${SLURM_JOB_ID} | model=${MODEL_NAME} | batch=${BATCH_TICKETS}x${GROUP_SIZE} (hard=${HARD_GROUP_SIZE}) | steps=${MAX_STEPS} | lr=${LR} | easy=${EASY_FRACTION} | floors=${EASY_FLOOR_BINS:-none} | seed=${SEED} | workers=${WORKERS} ==="
echo "Output dir: ${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA_ARGS=()
if [[ -n "${EASY_FLOOR_BINS}" ]]; then
  EXTRA_ARGS+=(--easy-floor-bins "${EASY_FLOOR_BINS}")
fi
if [[ "${NO_CURRICULUM:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-curriculum)
fi

srun python3 -m roihu_rlvr_robotics.run train-v2 \
  --manifest-dir "${MANIFEST_DIR}" \
  --backend vllm \
  --vllm-gpu-mem "${VLLM_TRAIN_GPU_MEM}" \
  --vllm-max-model-len 4096 \
  --model-path "${MODEL_LOCAL_DIR}" \
  --out-dir "${OUT_DIR}" \
  --batch-tickets "${BATCH_TICKETS}" \
  --group-size "${GROUP_SIZE}" \
  --hard-group-size "${HARD_GROUP_SIZE}" \
  --oversample "${OVERSAMPLE}" \
  --max-steps "${MAX_STEPS}" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --kl-beta "${KL_BETA}" \
  --lora-r "${LORA_R}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-targets "${LORA_TARGETS}" \
  --microbatch-size "${MICROBATCH_SIZE}" \
  --limit-scale "${LIMIT_SCALE}" \
  --old-logps-source "${OLD_LOGPS_SOURCE}" \
  --easy-fraction "${EASY_FRACTION}" \
  --dev-eval-every "${DEV_EVAL_EVERY}" \
  --dev-draws "${DEV_DRAWS}" \
  --patience "${PATIENCE}" \
  --checkpoint-every "${CHECKPOINT_EVERY}" \
  --snapshot-every "${SNAPSHOT_EVERY}" \
  --max-wall-minutes "${TRAIN_WALL_MIN}" \
  --workers "${WORKERS}" \
  --seed "${SEED}" \
  "${EXTRA_ARGS[@]}" \
  "${RESUME_ARGS[@]}"

echo "=== Done ==="
echo "Summary      : ${OUT_DIR}/train_summary.json"
echo "Best adapter : ${OUT_DIR}/adapter_best"
echo "Final adapter: ${OUT_DIR}/adapter_final"
