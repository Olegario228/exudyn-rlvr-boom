#!/bin/bash
#SBATCH --job-name=boom-v2-manifests
#SBATCH --partition=gpumedium
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/v2_manifests_%j.out
#SBATCH --error=logs/v2_manifests_%j.err
#
# Build all public v2 benchmark splits in parallel on 64 Grace ARM64 cores (matching the staged
# python-vllm ARM64 venv), merge shards, build the 2.4x dev calibration manifest, and run the
# full <=10% fixed-patch shortcut gate.
#
# Submit from roihu-gpu.csc.fi:
#   mkdir -p logs
#   sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/build_manifests_v2.sbatch
#
# Optional quick smoke build:
#   SCALE=0.05 N_SHARDS=8 REPORT_ONLY=1 sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/build_manifests_v2.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
BASE_MODULE="${BASE_MODULE:-python-vllm}"
VENV_DIR="${VENV_DIR:-/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv}"
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"

MANIFEST_DIR="${MANIFEST_DIR:-${SCRATCH_DIR}/manifests_v2}"
CAL_DIR="${CAL_DIR:-${SCRATCH_DIR}/manifests_v2_cal}"
SCALE="${SCALE:-1.0}"
N_SHARDS="${N_SHARDS:-64}"
WORKERS="${WORKERS:-64}"
FALSIFY_BUDGET="${FALSIFY_BUDGET:-24}"
REPORT_ONLY="${REPORT_ONLY:-0}"

mkdir -p "${MANIFEST_DIR}" "${CAL_DIR}" logs

module purge
module load "${BASE_MODULE}"
source "${VENV_DIR}/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

echo "=== v2 Manifest Build ${SLURM_JOB_ID} | arch=$(uname -m) | scale=${SCALE} | shards=${N_SHARDS} | workers=${WORKERS} ==="
echo "Manifest dir : ${MANIFEST_DIR}"
echo "Calib dir    : ${CAL_DIR}"

# 1. Build all public splits (train, dev, dev_unseen_combo, test_seen, test_unseen_combo, test_unseen_family, stress) in parallel.
seq 0 $((N_SHARDS - 1)) | xargs -P "${WORKERS}" -I '{}' \
  python3 -m roihu_rlvr_robotics.run build-manifests-v2 \
    --manifest-dir "${MANIFEST_DIR}" \
    --scale "${SCALE}" \
    --n-shards "${N_SHARDS}" \
    --shard '{}' \
    --falsify-budget "${FALSIFY_BUDGET}"

# 2. Merge shards into deterministic ordered split JSONLs.
python3 -m roihu_rlvr_robotics.run build-manifests-v2 \
  --manifest-dir "${MANIFEST_DIR}" \
  --scale "${SCALE}" \
  --merge-shards "${N_SHARDS}"

# 3. Build 2.4x dev-only calibration manifest (guarantees >=20 single-fault tickets per family).
CAL_SHARDS=16
seq 0 $((CAL_SHARDS - 1)) | xargs -P "${CAL_SHARDS}" -I '{}' \
  python3 -m roihu_rlvr_robotics.run build-manifests-v2 \
    --manifest-dir "${CAL_DIR}" \
    --splits dev \
    --scale 2.4 \
    --n-shards "${CAL_SHARDS}" \
    --shard '{}' \
    --falsify-budget "${FALSIFY_BUDGET}"

python3 -m roihu_rlvr_robotics.run build-manifests-v2 \
  --manifest-dir "${CAL_DIR}" \
  --splits dev \
  --scale 2.4 \
  --merge-shards "${CAL_SHARDS}"

# 4. Run full simulator shortcut gate across every public split (must be <= 10.0%).
GATE_EXTRA=""
if [[ "${REPORT_ONLY}" == "1" ]]; then
  GATE_EXTRA="--report-only"
fi
# shellcheck disable=SC2086
python3 scripts/shortcut_gate.py \
  --manifest-dir "${MANIFEST_DIR}" \
  --workers "${WORKERS}" \
  ${GATE_EXTRA} \
  --out "${MANIFEST_DIR}/shortcut_gate.json"

echo "=== Done ==="
echo "Manifests     : ${MANIFEST_DIR}"
echo "Calib dev     : ${CAL_DIR}"
echo "Shortcut gate : ${MANIFEST_DIR}/shortcut_gate.json"
