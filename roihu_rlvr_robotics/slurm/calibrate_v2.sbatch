#!/bin/bash
#SBATCH --job-name=boom-v2-calib
#SBATCH --partition=gpumedium
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/v2_calib_%j.out
#SBATCH --error=logs/v2_calib_%j.err
#
# Pre-training v2 calibration on the 2.4x dev split: evaluates base models on 20 single-fault
# tickets per family (16 draws each, medium tier) and prints per-family pass@16, diagnosis accuracy,
# and format-error rates to guide `--easy-fraction` and `--easy-floor-bins`.
#
# Submit from roihu-gpu.csc.fi AFTER build_manifests_v2.sbatch finishes:
#   sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/calibrate_v2.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
BASE_MODULE="${BASE_MODULE:-python-vllm}"
VENV_DIR="${VENV_DIR:-/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv}"
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"

CAL_DIR="${CAL_DIR:-${SCRATCH_DIR}/manifests_v2_cal}"
MODELS_ROOT="${MODELS_ROOT:-${SCRATCH_DIR}/models}"
OUT_DIR="${OUT_DIR:-${SCRATCH_DIR}/runs/v2_calib_${SLURM_JOB_ID}}"
TIER="${TIER:-medium}"
PER_FAMILY="${PER_FAMILY:-20}"
DRAWS="${DRAWS:-16}"
WORKERS="${WORKERS:-48}"
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.82}"

if [[ -n "${MODEL_NAMES:-}" ]]; then
  read -r -a MODELS_ARR <<< "${MODEL_NAMES}"
else
  MODELS_ARR=(
    "Qwen2.5-Coder-3B-Instruct"
    "Qwen2.5-Coder-7B-Instruct"
  )
fi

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

echo "=== v2 Calibration ${SLURM_JOB_ID} | cal_dir=${CAL_DIR} | tier=${TIER} | per_family=${PER_FAMILY} | draws=${DRAWS} ==="

for mname in "${MODELS_ARR[@]}"; do
  mpath="${MODELS_ROOT}/${mname}"
  if [[ ! -d "${mpath}" ]]; then
    echo "SKIP: ${mpath} not found"
    continue
  fi
  out_jsonl="${OUT_DIR}/calib_${TIER}_${mname}.jsonl"
  echo "--- Calibrating ${mname} ---"
  srun python3 -m roihu_rlvr_robotics.run eval \
    --manifest-dir "${CAL_DIR}" \
    --backend vllm \
    --vllm-gpu-mem "${VLLM_GPU_MEM}" \
    --vllm-max-model-len 4096 \
    --model-path "${mpath}" \
    --split dev \
    --tier "${TIER}" \
    --per-family "${PER_FAMILY}" \
    --label "base_${mname}" \
    --draws "${DRAWS}" \
    --max-new-tokens 192 \
    --temperature 1.0 \
    --seed 2026 \
    --workers "${WORKERS}" \
    --out-jsonl "${out_jsonl}" \
    | tee "${OUT_DIR}/summary_${TIER}_${mname}.json"
done

echo "=== Calibration complete: ${OUT_DIR} ==="
