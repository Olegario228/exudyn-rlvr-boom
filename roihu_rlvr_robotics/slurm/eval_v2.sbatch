#!/bin/bash
#SBATCH --job-name=boom-v2-eval
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/v2_eval_%j.out
#SBATCH --error=logs/v2_eval_%j.err
#
# Full v2 held-out evaluation + causal evidence ablations on 1x GH200.
#
# Mode A — Evaluate a trained adapter across all held-out splits + causal ablations:
#   MODEL_NAME=Qwen2.5-Coder-7B-Instruct \
#   ADAPTER_PATH=/scratch/project_2022968/roihu_rlvr_robotics/runs/v2_train_.../adapter_best \
#   ADAPTER_LABEL=7B-v2-RLVR-s42 \
#   sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/eval_v2.sbatch
#
# Mode B — Evaluate untuned base baselines (3B/7B/14B/32B: sampling, greedy, 3-shot, constrained-json):
#   sbatch --account=project_2022968 --export=ALL,RUN_BASELINES=1,MODEL_NAMES=Qwen2.5-Coder-7B-Instruct \
#     roihu_rlvr_robotics/slurm/eval_v2.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
BASE_MODULE="${BASE_MODULE:-python-vllm}"
VENV_DIR="${VENV_DIR:-/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv}"
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"

MANIFEST_DIR="${MANIFEST_DIR:-${SCRATCH_DIR}/manifests_v2}"
MODELS_ROOT="${MODELS_ROOT:-${SCRATCH_DIR}/models}"
OUT_DIR="${OUT_DIR:-${SCRATCH_DIR}/runs/v2_eval_${SLURM_JOB_ID}}"
TIER="${TIER:-medium}"
SPLITS="${SPLITS:-test_seen test_unseen_combo test_unseen_family stress}"
DRAWS="${DRAWS:-8}"
TEMP="${TEMP:-0.7}"
WORKERS="${WORKERS:-48}"
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.85}"
RUN_BASELINES="${RUN_BASELINES:-0}"
REASONING="${REASONING:-0}"          # 1 = ask for an ungraded "reasoning" field before the answer
if [[ "${REASONING}" == "1" ]]; then
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"; REASONING_FLAG="--reasoning"; TAG="-reason"
else
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"; REASONING_FLAG=""; TAG=""
fi
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"
ABLATION_SPLIT="${ABLATION_SPLIT:-test_unseen_combo}"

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

seed_for_split() {
  case "$1" in
    test_seen)          echo 2026 ;;
    test_unseen_combo)  echo 3026 ;;
    test_unseen_family) echo 4026 ;;
    stress)             echo 5026 ;;
    private_test)       echo 6026 ;;
    *)                  echo 7026 ;;
  esac
}

echo "=== v2 Eval ${SLURM_JOB_ID} | tier=${TIER} | splits=${SPLITS} | draws=${DRAWS} | T=${TEMP} | reasoning=${REASONING} | max_new_tokens=${MAX_NEW_TOKENS} ==="
echo "    RUN_BASELINES=${RUN_BASELINES} MODEL_NAMES=${MODEL_NAMES:-<all 4>} ADAPTER_PATH=${ADAPTER_PATH:-<none>} MANIFEST_DIR=${MANIFEST_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "${RUN_BASELINES}" != "1" && -z "${ADAPTER_PATH:-}" ]]; then
  echo "ERROR: nothing to evaluate. Set RUN_BASELINES=1 and/or ADAPTER_PATH, e.g. sbatch --export=ALL,RUN_BASELINES=1 ..." >&2
  exit 2
fi
[[ -d "${MANIFEST_DIR}" ]] || { echo "ERROR: manifest dir not found: ${MANIFEST_DIR}" >&2; exit 2; }

# One failing condition (e.g. 3-shot on one split) must not abort the remaining evaluations of the job.
FAILED_RUNS=()
run_eval() {
  if ! srun python3 -m roihu_rlvr_robotics.run eval "$@"; then
    echo "FAILED eval run: $*" >&2
    FAILED_RUNS+=("$*")
  fi
}

if [[ "${RUN_BASELINES}" == "1" ]]; then
  if [[ -n "${MODEL_NAMES:-}" ]]; then
    read -r -a MODELS_ARR <<< "${MODEL_NAMES}"
  else
    MODELS_ARR=(
      "Qwen2.5-Coder-3B-Instruct"
      "Qwen2.5-Coder-7B-Instruct"
      "Qwen2.5-Coder-14B-Instruct"
      "Qwen2.5-Coder-32B-Instruct"
    )
  fi

  for split in ${SPLITS}; do
    sval="$(seed_for_split "${split}")"
    for mname in "${MODELS_ARR[@]}"; do
      mpath="${MODELS_ROOT}/${mname}"
      [[ -d "${mpath}" ]] || { echo "SKIP: ${mpath} not found" >&2; continue; }

      # 1. Standard sampling (T=0.7, 8 draws)
      echo "--- ${mname} [sample T=${TEMP}] on ${split} ---"
      run_eval \
        --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" --vllm-enforce-eager \
        --model-path "${mpath}" --split "${split}" --tier "${TIER}" \
        --label "${mname}${TAG}-sample" --draws "${DRAWS}" --temperature "${TEMP}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
        --out-jsonl "${OUT_DIR}/eval_${split}_${TIER}_${mname}${TAG}-sample.jsonl"

      # 2. Greedy (T=0, 1 draw)
      echo "--- ${mname} [greedy] on ${split} ---"
      run_eval \
        --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" --vllm-enforce-eager \
        --model-path "${mpath}" --split "${split}" --tier "${TIER}" \
        --label "${mname}${TAG}-greedy" --draws 1 --temperature 0.0 \
        --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
        --out-jsonl "${OUT_DIR}/eval_${split}_${TIER}_${mname}${TAG}-greedy.jsonl"

      # 3. 3-shot train-only demonstrations (12288 context: 3 demos + ticket is ~8.3k tokens)
      if [[ "${INCLUDE_3SHOT:-1}" == "1" ]]; then
        echo "--- ${mname} [3-shot] on ${split} ---"
        run_eval \
          --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" --vllm-enforce-eager \
          --vllm-max-model-len 12288 \
          --model-path "${mpath}" --split "${split}" --tier "${TIER}" --shots 3 \
          --label "${mname}${TAG}-3shot" --draws "${DRAWS}" --temperature "${TEMP}" \
          --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
          --out-jsonl "${OUT_DIR}/eval_${split}_${TIER}_${mname}${TAG}-3shot.jsonl"
      fi

      # 4. Grammar-constrained JSON decoding
      if [[ "${INCLUDE_CONSTRAINED:-1}" == "1" ]]; then
        echo "--- ${mname} [constrained-json] on ${split} ---"
        run_eval \
          --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" --vllm-enforce-eager \
          --model-path "${mpath}" --split "${split}" --tier "${TIER}" --constrained-json \
          --label "${mname}${TAG}-json" --draws "${DRAWS}" --temperature "${TEMP}" \
          --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
          --out-jsonl "${OUT_DIR}/eval_${split}_${TIER}_${mname}${TAG}-json.jsonl"
      fi
    done
  done
fi

if [[ -n "${ADAPTER_PATH:-}" ]]; then
  MODEL_NAME="${MODEL_NAME:-Qwen2.5-Coder-7B-Instruct}"
  MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${MODELS_ROOT}/${MODEL_NAME}}"
  ADAPTER_LABEL="${ADAPTER_LABEL:-${MODEL_NAME}-v2-RLVR}${TAG}"

  for split in ${SPLITS}; do
    sval="$(seed_for_split "${split}")"
    echo "--- Adapter ${ADAPTER_LABEL} on ${split} (tier=${TIER}) ---"
    run_eval \
      --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" \
      --model-path "${MODEL_LOCAL_DIR}" --adapter-path "${ADAPTER_PATH}" \
      --split "${split}" --tier "${TIER}" \
      --label "${ADAPTER_LABEL}" --draws "${DRAWS}" --temperature "${TEMP}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
      --out-jsonl "${OUT_DIR}/eval_${split}_${TIER}_${ADAPTER_LABEL}.jsonl"
  done

  if [[ "${RUN_ABLATIONS}" == "1" ]]; then
    sval="$(seed_for_split "${ABLATION_SPLIT}")"
    mkdir -p "${OUT_DIR}/ablations"
    ABL_ARGS=(--model-jsonl "none=${OUT_DIR}/eval_${ABLATION_SPLIT}_${TIER}_${ADAPTER_LABEL}.jsonl")
    for cond in trace-shuffle raw-trace-shuffle features-removed calibration-hidden; do
      echo "--- Ablation ${cond} on ${ABLATION_SPLIT} ---"
      out_f="${OUT_DIR}/ablations/eval_${ABLATION_SPLIT}_${TIER}_${ADAPTER_LABEL}_${cond}.jsonl"
      run_eval \
        --manifest-dir "${MANIFEST_DIR}" --backend vllm --vllm-gpu-mem "${VLLM_GPU_MEM}" \
        --model-path "${MODEL_LOCAL_DIR}" --adapter-path "${ADAPTER_PATH}" \
        --split "${ABLATION_SPLIT}" --tier "${TIER}" --ablation "${cond}" \
        --label "${ADAPTER_LABEL}-${cond}" --draws "${DRAWS}" --temperature "${TEMP}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" ${REASONING_FLAG} --seed "${sval}" --workers "${WORKERS}" \
        --out-jsonl "${out_f}"
      ABL_ARGS+=(--model-jsonl "${cond}=${out_f}")
    done

    srun python3 -m roihu_rlvr_robotics.run benchmark-summary \
      --manifest-dir "${MANIFEST_DIR}" --split "${ABLATION_SPLIT}" --tier "${TIER}" \
      "${ABL_ARGS[@]}" \
      --out-dir "${OUT_DIR}/ablations_${ABLATION_SPLIT}_${TIER}"
  fi
fi

# Build per-split leaderboards (covering baselines, adapter, or both when run together).
for split in ${SPLITS}; do
  if compgen -G "${OUT_DIR}/eval_${split}_${TIER}_*.jsonl" > /dev/null; then
    srun python3 -m roihu_rlvr_robotics.run benchmark-summary \
      --manifest-dir "${MANIFEST_DIR}" --split "${split}" --tier "${TIER}" \
      --results-dir "${OUT_DIR}" \
      --out-dir "${OUT_DIR}/leaderboard_${split}_${TIER}"
  fi
done

if ! compgen -G "${OUT_DIR}/eval_*.jsonl" > /dev/null; then
  echo "ERROR: no eval_*.jsonl was written to ${OUT_DIR} (see SKIP lines above)." >&2
  exit 3
fi
if (( ${#FAILED_RUNS[@]} > 0 )); then
  echo "=== Eval finished with ${#FAILED_RUNS[@]} failed run(s); completed results are in ${OUT_DIR} ===" >&2
  printf '  FAILED: %s\n' "${FAILED_RUNS[@]}" >&2
  exit 4
fi
echo "=== Eval complete: ${OUT_DIR} ==="
