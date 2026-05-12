#!/bin/bash

# Gemma4-4b streamed C4 smoke test for a single-host TPU VM.
#
# This is the second bring-up step after the synthetic smoke test succeeds.
# It verifies the Hugging Face streaming pipeline with real C4 examples.
#
# Required flags:
# OUTPUT_PATH=<gcs-or-local-output-path>
#
# Optional flags:
# RUN_NAME=<run-name>
# STEPS=<default: 5>
# PER_DEVICE_BATCH_SIZE=<default: 1>
# MAX_TARGET_LENGTH=<default: 512>
# SHARDING_TOLERANCE=<default: 0.05>
# HF_TOKEN=<optional hugging face token>
# EXECUTABLE=train|train_compile
# RUN_PREFLIGHT=true|false
#
# Example:
# HF_TOKEN=... bash src/maxtext/configs/tpu/v4/gemma4_4b_c4_hf_smoke.sh \
#   OUTPUT_PATH=gs://my-bucket/maxtext-c4-smoke \
#   RUN_NAME=gemma4_4b_c4_smoke

set -euo pipefail

export EXECUTABLE="${EXECUTABLE:-train}"
export RUN_PREFLIGHT="${RUN_PREFLIGHT:-true}"
export STEPS="${STEPS:-5}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-512}"
export SHARDING_TOLERANCE="${SHARDING_TOLERANCE:-0.05}"
export GCS_METRICS="${GCS_METRICS:-false}"

for ARGUMENT in "$@"; do
  IFS='=' read -r KEY VALUE <<< "$ARGUMENT"
  export "$KEY"="$VALUE"
done

: "${OUTPUT_PATH:?OUTPUT_PATH is required}"

if [ -z "${RUN_NAME:-}" ]; then
  export RUN_NAME="gemma4_4b_c4_hf_smoke_$(date +%Y-%m-%d-%H-%M)"
fi

if [ "$RUN_PREFLIGHT" = "true" ]; then
  bash src/dependencies/scripts/preflight.sh
fi

HF_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  HF_ARGS+=("hf_access_token=${HF_TOKEN}")
fi

export LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true TPU_MEGACORE=MEGACORE_DENSE"

python3 -m maxtext.trainers.pre_train."${EXECUTABLE}" \
  "${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT:-$PWD}/src/maxtext/configs}"/base.yml \
  model_name=gemma4-4b \
  run_name="${RUN_NAME}" \
  base_output_directory="${OUTPUT_PATH}" \
  dataset_type=hf \
  hf_path=allenai/c4 \
  hf_data_dir=en \
  train_split=train \
  tokenizer_type=huggingface \
  tokenizer_path=google/gemma-4-26b-a4b-it \
  steps="${STEPS}" \
  per_device_batch_size="${PER_DEVICE_BATCH_SIZE}" \
  max_target_length="${MAX_TARGET_LENGTH}" \
  enable_checkpointing=false \
  async_checkpointing=false \
  remat_policy=full \
  ici_fsdp_parallelism=-1 \
  ici_tensor_parallelism=1 \
  sharding_tolerance="${SHARDING_TOLERANCE}" \
  gcs_metrics="${GCS_METRICS}" \
  "${HF_ARGS[@]}"
