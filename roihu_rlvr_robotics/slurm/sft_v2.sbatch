#!/bin/bash
#SBATCH --job-name=boom-v2-sft
#SBATCH --partition=gpumedium
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/v2_sft_%j.out
#SBATCH --error=logs/v2_sft_%j.err
#
# Option B SFT pipeline on 1x NVIDIA GH200:
#   1. Harvest Exudyn-verified `train.jsonl` completions using 32B 3-shot (+ 3B 3-shot on integrator_dt)
#      paired with ZERO-SHOT `medium` prompts (context distillation; strictly train-only).
#   2. Train assistant-only LoRA SFT + `merge_and_unload()` for 3B and 7B into /scratch/.../models/.
#   3. Evaluate both merged SFT models zero-shot across all 4 locked held-out splits (+ trace-shuffle).
#
# Submit from roihu-gpu.csc.fi:
#   sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/sft_v2.sbatch
#
# Optional overrides:
#   STUDENT_MODELS="Qwen2.5-Coder-7B-Instruct"  (default: 3B and 7B)
#   SKIP_HARVEST=1 SFT_DATA_DIR=/scratch/project_2022968/roihu_rlvr_robotics/sft_v2_data
#   SFT_EPOCHS=1 SFT_LR=5e-5 MAX_PER_FAMILY=200 MAX_PAIRS=600

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
BASE_MODULE="${BASE_MODULE:-python-vllm}"
VENV_DIR="${VENV_DIR:-/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv}"
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"

MANIFEST_DIR="${MANIFEST_DIR:-${SCRATCH_DIR}/manifests_v2}"
MODELS_ROOT="${MODELS_ROOT:-${SCRATCH_DIR}/models}"
SFT_DATA_DIR="${SFT_DATA_DIR:-${SCRATCH_DIR}/sft_v2_data}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_DIR}/runs/v2_sft_${SLURM_JOB_ID}}"
WORKERS="${WORKERS:-48}"
SKIP_HARVEST="${SKIP_HARVEST:-0}"
RUN_EVAL="${RUN_EVAL:-1}"

HARVEST_32B_TICKETS="${HARVEST_32B_TICKETS:-1000}"
HARVEST_32B_DRAWS="${HARVEST_32B_DRAWS:-4}"
HARVEST_DT_TICKETS="${HARVEST_DT_TICKETS:-250}"
HARVEST_DT_DRAWS="${HARVEST_DT_DRAWS:-8}"

SFT_EPOCHS="${SFT_EPOCHS:-1}"
SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-16}"
SFT_MICROBATCH="${SFT_MICROBATCH:-4}"
SFT_LR="${SFT_LR:-5e-5}"
MAX_PER_FAMILY="${MAX_PER_FAMILY:-200}"
MAX_PAIRS="${MAX_PAIRS:-600}"
SFT_SEED="${SFT_SEED:-42}"
EVAL_DRAWS="${EVAL_DRAWS:-8}"

if [[ -n "${STUDENT_MODELS:-}" ]]; then
  read -r -a STUDENTS_ARR <<< "${STUDENT_MODELS}"
else
  STUDENTS_ARR=(
    "Qwen2.5-Coder-3B-Instruct"
    "Qwen2.5-Coder-7B-Instruct"
  )
fi

mkdir -p "${SFT_DATA_DIR}" "${OUT_ROOT}" logs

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

echo "=== v2 Option-B Verified SFT ${SLURM_JOB_ID} | students=${STUDENTS_ARR[*]} | data=${SFT_DATA_DIR} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Harvest Exudyn-verified train-only trajectories (skipped if already present and SKIP_HARVEST=1).
HARVEST_32B="${SFT_DATA_DIR}/verified_32b_3shot.jsonl"
HARVEST_DT="${SFT_DATA_DIR}/verified_3b_3shot_integrator_dt.jsonl"

if [[ "${SKIP_HARVEST}" != "1" ]] || [[ ! -s "${HARVEST_32B}" ]]; then
  echo "=== [1a] Harvesting 32B 3-shot verified train completions (${HARVEST_32B_TICKETS} tickets x ${HARVEST_32B_DRAWS}) ==="
  srun python3 -m roihu_rlvr_robotics.run harvest-sft-v2 \
    --manifest-dir "${MANIFEST_DIR}" \
    --backend vllm \
    --vllm-gpu-mem 0.85 \
    --vllm-enforce-eager \
    --vllm-max-model-len 12288 \
    --model-path "${MODELS_ROOT}/Qwen2.5-Coder-32B-Instruct" \
    --source-label "Qwen2.5-Coder-32B-Instruct-3shot" \
    --shots 3 \
    --limit-tickets "${HARVEST_32B_TICKETS}" \
    --draws "${HARVEST_32B_DRAWS}" \
    --temperature 0.7 \
    --max-new-tokens 192 \
    --batch-tickets 128 \
    --workers "${WORKERS}" \
    --seed 42 \
    --out-jsonl "${HARVEST_32B}"
fi

if [[ "${SKIP_HARVEST}" != "1" ]] || [[ ! -s "${HARVEST_DT}" ]]; then
  echo "=== [1b] Harvesting 3B 3-shot supplement on integrator_dt (${HARVEST_DT_TICKETS} tickets x ${HARVEST_DT_DRAWS}) ==="
  srun python3 -m roihu_rlvr_robotics.run harvest-sft-v2 \
    --manifest-dir "${MANIFEST_DIR}" \
    --backend vllm \
    --vllm-gpu-mem 0.85 \
    --vllm-enforce-eager \
    --vllm-max-model-len 12288 \
    --model-path "${MODELS_ROOT}/Qwen2.5-Coder-3B-Instruct" \
    --source-label "Qwen2.5-Coder-3B-Instruct-3shot" \
    --filter-families "integrator_dt" \
    --shots 3 \
    --limit-tickets "${HARVEST_DT_TICKETS}" \
    --draws "${HARVEST_DT_DRAWS}" \
    --temperature 0.7 \
    --max-new-tokens 192 \
    --batch-tickets 128 \
    --workers "${WORKERS}" \
    --seed 142 \
    --out-jsonl "${HARVEST_DT}"
fi

# 2. Train assistant-only LoRA SFT + merge_and_unload() for each student model.
for mname in "${STUDENTS_ARR[@]}"; do
  base_path="${MODELS_ROOT}/${mname}"
  sft_name="${mname%-Instruct}-SFT-v2"
  merged_dir="${MODELS_ROOT}/${sft_name}"
  sft_run_dir="${OUT_ROOT}/sft_${sft_name}"

  echo "=== [2] SFT + Merge: ${mname} -> ${merged_dir} ==="
  srun python3 -m roihu_rlvr_robotics.run sft-v2 \
    --model-path "${base_path}" \
    --dataset-jsonl "${HARVEST_32B}" \
    --dataset-jsonl "${HARVEST_DT}" \
    --out-dir "${sft_run_dir}" \
    --merged-out-dir "${merged_dir}" \
    --epochs "${SFT_EPOCHS}" \
    --batch-size "${SFT_BATCH_SIZE}" \
    --microbatch-size "${SFT_MICROBATCH}" \
    --lr "${SFT_LR}" \
    --lora-r 32 \
    --lora-alpha 64 \
    --lora-targets all \
    --max-per-family "${MAX_PER_FAMILY}" \
    --max-pairs "${MAX_PAIRS}" \
    --seed "${SFT_SEED}"

  # 3. Evaluate merged SFT checkpoint zero-shot across all 4 locked held-out splits (+ trace-shuffle).
  if [[ "${RUN_EVAL}" == "1" ]]; then
    eval_dir="${OUT_ROOT}/eval_${sft_name}"
    mkdir -p "${eval_dir}"
    for split in test_seen test_unseen_combo test_unseen_family stress; do
      case "${split}" in
        test_seen)          sval=2026 ;;
        test_unseen_combo)  sval=3026 ;;
        test_unseen_family) sval=4026 ;;
        stress)             sval=5026 ;;
      esac
      echo "--- Eval ${sft_name} zero-shot on ${split} ---"
      srun python3 -m roihu_rlvr_robotics.run eval \
        --manifest-dir "${MANIFEST_DIR}" \
        --backend vllm \
        --vllm-gpu-mem 0.85 \
        --vllm-enforce-eager \
        --model-path "${merged_dir}" \
        --split "${split}" \
        --tier medium \
        --label "${sft_name}-sample" \
        --draws "${EVAL_DRAWS}" \
        --temperature 0.7 \
        --max-new-tokens 192 \
        --seed "${sval}" \
        --workers "${WORKERS}" \
        --out-jsonl "${eval_dir}/eval_${split}_medium_${sft_name}-sample.jsonl"
    done

    echo "--- Causal ablation trace-shuffle for ${sft_name} on test_unseen_combo ---"
    srun python3 -m roihu_rlvr_robotics.run eval \
      --manifest-dir "${MANIFEST_DIR}" \
      --backend vllm \
      --vllm-gpu-mem 0.85 \
      --vllm-enforce-eager \
      --model-path "${merged_dir}" \
      --split test_unseen_combo \
      --tier medium \
      --ablation trace-shuffle \
      --label "${sft_name}-trace-shuffle" \
      --draws "${EVAL_DRAWS}" \
      --temperature 0.7 \
      --max-new-tokens 192 \
      --seed 3026 \
      --workers "${WORKERS}" \
      --out-jsonl "${eval_dir}/eval_test_unseen_combo_medium_${sft_name}-trace-shuffle.jsonl"
  fi
done

echo "=== Option B SFT pipeline complete ==="
echo "Verified data  : ${SFT_DATA_DIR}"
echo "Merged models  : ${MODELS_ROOT}/Qwen2.5-Coder-{3B,7B}-SFT-v2"
echo "SFT logs/evals : ${OUT_ROOT}"
