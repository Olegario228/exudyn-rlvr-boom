#!/bin/bash
#SBATCH --job-name=rlvr-boom-prod
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/prod_%j.out
#SBATCH --error=logs/prod_%j.err
#
# Submit from roihu-gpu.csc.fi AFTER checking smoke_report.json and dev calibration:
#   mkdir -p logs
#   TIER=medium MAX_GROUPS=24 TRAIN_WALL_MIN=60 sbatch --account=project_200xxxx roihu_rlvr_robotics/slurm/production.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_200xxxx to sbatch}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_EVAL_GPU_MEM="${VLLM_EVAL_GPU_MEM:-0.78}"
VLLM_TRAIN_GPU_MEM="${VLLM_TRAIN_GPU_MEM:-0.40}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
  BACKEND="vllm"
  EVAL_EXTRA="--vllm-gpu-mem ${VLLM_EVAL_GPU_MEM}"
  TRAIN_EXTRA="--vllm-gpu-mem ${VLLM_TRAIN_GPU_MEM}"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
  BACKEND="hf"
  EVAL_EXTRA=""
  TRAIN_EXTRA=""
fi
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${SCRATCH_DIR}/models/Qwen2.5-Coder-3B-Instruct}"
# Set RUN_DIR to the original run directory when resubmitting under a new job ID.
RUN_DIR="${RUN_DIR:-${SCRATCH_DIR}/runs/prod_${SLURM_JOB_ID}}"

TIER="${TIER:-medium}"
MAX_GROUPS="${MAX_GROUPS:-24}"
GROUPS_PER_STEP="${GROUPS_PER_STEP:-2}"
MICROBATCH_SIZE="${MICROBATCH_SIZE:-2}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LR="${LR:-2e-5}"
KL_BETA="${KL_BETA:-0.0}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-0}"
EVAL_SNAPSHOTS="${EVAL_SNAPSHOTS:-0}"
EXTRA_EVAL_TIERS="${EXTRA_EVAL_TIERS:-}"
TRAIN_WALL_MIN="${TRAIN_WALL_MIN:-60}"
GROUP_SIZE="${GROUP_SIZE:-4}"
EVAL_DRAWS="${EVAL_DRAWS:-4}"
WORKERS="${WORKERS:-8}"

mkdir -p "${RUN_DIR}" logs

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

echo "=== Production run ${SLURM_JOB_ID} | model=$(basename "${MODEL_LOCAL_DIR}") | backend=${BACKEND} | tier=${TIER} | max_groups=${MAX_GROUPS} (groups/step=${GROUPS_PER_STEP}, G=${GROUP_SIZE}) | kl_beta=${KL_BETA} | snapshot_every=${SNAPSHOT_EVERY} | train_wall_min=${TRAIN_WALL_MIN} ==="

# 1. Frozen-harness BASELINE evaluation on locked held-out test split (and separately labeled stress split).
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --split test \
  --tier "${TIER}" \
  --label base \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 2026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_test_base.jsonl"

# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --split stress \
  --tier "${TIER}" \
  --label base \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 3026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_stress_base.jsonl"

# 2. Online single-update group-relative LoRA training on TRAIN split (wall-clock guarded to protect eval time).
resume_args=()
checkpoint="${RUN_DIR}/train/checkpoint_latest"
if [[ -d "${checkpoint}" ]]; then
  resume_args=(--resume-from "${checkpoint}")
elif [[ -d "${checkpoint}.previous" ]]; then
  # A hard kill between the two directory renames leaves the prior checkpoint here.
  resume_args=(--resume-from "${checkpoint}.previous")
fi
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run train \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${TRAIN_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --tier "${TIER}" \
  --group-size "${GROUP_SIZE}" \
  --groups-per-step "${GROUPS_PER_STEP}" \
  --max-groups "${MAX_GROUPS}" \
  --microbatch-size "${MICROBATCH_SIZE}" \
  --lora-r "${LORA_R}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lr "${LR}" \
  --kl-beta "${KL_BETA}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --checkpoint-every 2 \
  --snapshot-every "${SNAPSHOT_EVERY}" \
  --max-wall-minutes "${TRAIN_WALL_MIN}" \
  --workers "${WORKERS}" \
  --seed 42 \
  "${resume_args[@]}" \
  --out-dir "${RUN_DIR}/train"

# 3. Frozen-harness ADAPTER evaluation on identical locked test & stress splits (identical seeds & decoding).
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --adapter-path "${RUN_DIR}/train/adapter_final" \
  --split test \
  --tier "${TIER}" \
  --label adapter \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 2026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_test_adapter.jsonl"

# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --adapter-path "${RUN_DIR}/train/adapter_final" \
  --split stress \
  --tier "${TIER}" \
  --label adapter \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 3026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_stress_adapter.jsonl"

# 4. Generate held-out Markdown reports, pure-Python SVG matched traces, and train-only dataset export.
srun python3 -m roihu_rlvr_robotics.run report \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --split test \
  --tier "${TIER}" \
  --base-jsonl "${RUN_DIR}/eval_test_base.jsonl" \
  --adapter-jsonl "${RUN_DIR}/eval_test_adapter.jsonl" \
  --train-traj "${RUN_DIR}/train/train_trajectories.jsonl" \
  --expected-draws "${EVAL_DRAWS}" \
  --out-dir "${RUN_DIR}/report_test"

srun python3 -m roihu_rlvr_robotics.run report \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --split stress \
  --tier "${TIER}" \
  --base-jsonl "${RUN_DIR}/eval_stress_base.jsonl" \
  --adapter-jsonl "${RUN_DIR}/eval_stress_adapter.jsonl" \
  --expected-draws "${EVAL_DRAWS}" \
  --out-dir "${RUN_DIR}/report_stress"

# 5. Optional: evaluate every saved intermediate checkpoint snapshot & build progression leaderboard.
if [[ "${EVAL_SNAPSHOTS}" == "1" ]] && compgen -G "${RUN_DIR}/train/snapshots/step_*" > /dev/null; then
  echo "=== Evaluating intermediate checkpoint snapshots on locked test & stress (${TIER}) ==="
  CKPT_EVAL_DIR="${RUN_DIR}/checkpoint_evals"
  mkdir -p "${CKPT_EVAL_DIR}"
  TEST_ARGS=(--model-jsonl "step_0000_base=${RUN_DIR}/eval_test_base.jsonl")
  STRESS_ARGS=(--model-jsonl "step_0000_base=${RUN_DIR}/eval_stress_base.jsonl")
  for snap in "${RUN_DIR}"/train/snapshots/step_*; do
    sname="$(basename "${snap}")"
    # shellcheck disable=SC2086
    srun python3 -m roihu_rlvr_robotics.run eval \
      --manifest-dir roihu_rlvr_robotics/manifests \
      --backend "${BACKEND}" \
      ${EVAL_EXTRA} \
      --model-path "${MODEL_LOCAL_DIR}" \
      --adapter-path "${snap}" \
      --split test \
      --tier "${TIER}" \
      --label "${sname}" \
      --draws "${EVAL_DRAWS}" \
      --max-new-tokens 192 \
      --temperature 1.0 \
      --seed 2026 \
      --workers "${WORKERS}" \
      --out-jsonl "${CKPT_EVAL_DIR}/eval_test_${TIER}_${sname}.jsonl"

    # shellcheck disable=SC2086
    srun python3 -m roihu_rlvr_robotics.run eval \
      --manifest-dir roihu_rlvr_robotics/manifests \
      --backend "${BACKEND}" \
      ${EVAL_EXTRA} \
      --model-path "${MODEL_LOCAL_DIR}" \
      --adapter-path "${snap}" \
      --split stress \
      --tier "${TIER}" \
      --label "${sname}" \
      --draws "${EVAL_DRAWS}" \
      --max-new-tokens 192 \
      --temperature 1.0 \
      --seed 3026 \
      --workers "${WORKERS}" \
      --out-jsonl "${CKPT_EVAL_DIR}/eval_stress_${TIER}_${sname}.jsonl"

    TEST_ARGS+=(--model-jsonl "${sname}=${CKPT_EVAL_DIR}/eval_test_${TIER}_${sname}.jsonl")
    STRESS_ARGS+=(--model-jsonl "${sname}=${CKPT_EVAL_DIR}/eval_stress_${TIER}_${sname}.jsonl")
  done

  srun python3 -m roihu_rlvr_robotics.run benchmark-summary \
    --manifest-dir roihu_rlvr_robotics/manifests \
    --split test \
    --tier "${TIER}" \
    "${TEST_ARGS[@]}" \
    --out-dir "${RUN_DIR}/checkpoints_leaderboard_test"

  srun python3 -m roihu_rlvr_robotics.run benchmark-summary \
    --manifest-dir roihu_rlvr_robotics/manifests \
    --split stress \
    --tier "${TIER}" \
    "${STRESS_ARGS[@]}" \
    --out-dir "${RUN_DIR}/checkpoints_leaderboard_stress"
fi

# 6. Optional: cross-tier transfer evaluation (e.g., EXTRA_EVAL_TIERS="easy" after training on medium).
for etier in ${EXTRA_EVAL_TIERS}; do
  if [[ "${etier}" == "${TIER}" ]]; then
    continue
  fi
  echo "=== Cross-tier transfer eval on tier=${etier} ==="
  # shellcheck disable=SC2086
  srun python3 -m roihu_rlvr_robotics.run eval \
    --manifest-dir roihu_rlvr_robotics/manifests \
    --backend "${BACKEND}" \
    ${EVAL_EXTRA} \
    --model-path "${MODEL_LOCAL_DIR}" \
    --split test \
    --tier "${etier}" \
    --label "base_${etier}" \
    --draws "${EVAL_DRAWS}" \
    --max-new-tokens 192 \
    --temperature 1.0 \
    --seed 2026 \
    --workers "${WORKERS}" \
    --out-jsonl "${RUN_DIR}/eval_test_${etier}_base.jsonl"

  # shellcheck disable=SC2086
  srun python3 -m roihu_rlvr_robotics.run eval \
    --manifest-dir roihu_rlvr_robotics/manifests \
    --backend "${BACKEND}" \
    ${EVAL_EXTRA} \
    --model-path "${MODEL_LOCAL_DIR}" \
    --adapter-path "${RUN_DIR}/train/adapter_final" \
    --split test \
    --tier "${etier}" \
    --label "adapter_${etier}" \
    --draws "${EVAL_DRAWS}" \
    --max-new-tokens 192 \
    --temperature 1.0 \
    --seed 2026 \
    --workers "${WORKERS}" \
    --out-jsonl "${RUN_DIR}/eval_test_${etier}_adapter.jsonl"

  srun python3 -m roihu_rlvr_robotics.run report \
    --manifest-dir roihu_rlvr_robotics/manifests \
    --split test \
    --tier "${etier}" \
    --base-jsonl "${RUN_DIR}/eval_test_${etier}_base.jsonl" \
    --adapter-jsonl "${RUN_DIR}/eval_test_${etier}_adapter.jsonl" \
    --expected-draws "${EVAL_DRAWS}" \
    --out-dir "${RUN_DIR}/report_test_${etier}"
done

echo "=== Done ==="
echo "Main held-out report: ${RUN_DIR}/report_test/report.md"
echo "Matched Exudyn trace: ${RUN_DIR}/report_test/matched_trace.svg"
echo "Train-only export   : ${RUN_DIR}/report_test/verified_train_repairs.jsonl"
if [[ "${EVAL_SNAPSHOTS}" == "1" ]]; then
  echo "Checkpoint progress : ${RUN_DIR}/checkpoints_leaderboard_test/leaderboard.md"
fi
