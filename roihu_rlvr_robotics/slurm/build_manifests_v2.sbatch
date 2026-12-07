#!/usr/bin/env bash
#SBATCH --job-name=boom-manifests-v2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-31
set -euo pipefail

# Activate the environment and submit from the repository root.
manifest_dir=${1:?pass the manifest output directory as the first argument}
shift
python -m roihu_rlvr_robotics.run build-manifests-v2 \
    --manifest-dir "$manifest_dir" \
    --shard "${SLURM_ARRAY_TASK_ID:?submit as a zero-based array}" \
    --n-shards "${SLURM_ARRAY_TASK_COUNT:?submit as a contiguous array}" \
    "$@"
