#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if [[ -n "${STORM_TEMP:-}" ]]; then
  TMP_BASE="$STORM_TEMP"
elif [[ -d /content ]]; then
  TMP_BASE="/content/stormeye_temp"
else
  TMP_BASE="${TMPDIR:-/tmp}/stormeye_temp"
fi

export TMPDIR="$TMP_BASE/tmp"
export XDG_CACHE_HOME="$TMP_BASE/cache"
export CUDA_CACHE_PATH="$TMP_BASE/cuda"
export OPTIX_CACHE_PATH="$TMP_BASE/optix"
export BLENDER_USER_RESOURCES="$TMP_BASE/blender"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH" "$BLENDER_USER_RESOURCES"

PRESET="${PRESET:-ultra_4k}"
MODE="${MODE:-photoreal}"
OUT_DIR="${OUT_DIR:-$PWD/renders/$PRESET}"

exec python3 -u cloud_pipeline.py \
  --preset "$PRESET" \
  --mode "$MODE" \
  --backend "${FIELD_BACKEND:-cupy}" \
  --cycles-backend "${CYCLES_BACKEND:-CUDA}" \
  --out "$OUT_DIR" \
  --resume \
  "$@"
