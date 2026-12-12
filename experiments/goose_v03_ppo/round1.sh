#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
runtime=/home/ethan/ProjectBackups/2026-10-07/Sai_Lab
upstream="$runtime/goose_native_discrete_admission_001/upstream315"
mjlab="$runtime/goose_discrete_mjlab_admission_001/mjlab160"
python=/home/ethan/models/unitree_g1/envs/arena_spark_cu13/bin/python
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$repo:$upstream:$mjlab"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/goose_v03r3_warp}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$repo"
exec "$python" -u -m experiments.goose_v03_ppo.round1 "$@"
