#!/bin/bash

# Gemma4-4b streamed C4 pretraining launcher for a single-host TPU VM.
#
# This is the first "real" pretraining entrypoint after the smoke tests pass.
# It keeps defaults conservative for the local TPU topology and supports both:
#   1. a production GCS-backed run with checkpointing and metrics, and
#   2. a local dry run for verification before launching a longer job.
#
# Required flags:
# OUTPUT_PATH=<gs://bucket/path-or-local-path>
#
# Optional flags:
# RUN_NAME=<run-name>
# STEPS=<default: 180000>
# PER_DEVICE_BATCH_SIZE=<default: 1>
# MAX_TARGET_LENGTH=<default: 512>
# CHECKPOINT_PERIOD=<default: 18000>
# MAX_NUM_CHECKPOINTS_TO_KEEP=<default: 10>
# LOG_PERIOD=<default: 10>
# SHARDING_TOLERANCE=<default: 0.05>
# EVAL_INTERVAL=<default: -1>
# EVAL_STEPS=<default: 10>
# HF_TOKEN=<optional hugging face token>
# HF_PATH=<default: allenai/c4>
# HF_DATA_DIR=<default: en>
# TRAIN_SPLIT=<default: train>
# HF_EVAL_SPLIT=<default: validation>
# TOKENIZER_PATH=<default: google/gemma-4-26b-a4b-it>
# RUN_PREFLIGHT=true|false
#
# Examples:
# bash src/maxtext/configs/tpu/v4/gemma4_4b_c4_hf_pretrain.sh \
#   OUTPUT_PATH=gs://my-bucket/maxtext-runs/gemma4-4b
#
# HF_TOKEN=... bash src/maxtext/configs/tpu/v4/gemma4_4b_c4_hf_pretrain.sh \
#   OUTPUT_PATH=/tmp/gemma4-4b-pretrain-dryrun \
#   STEPS=2 CHECKPOINT_PERIOD=1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAXTEXT_REPO_ROOT_DEFAULT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
WORKSPACE_ROOT_DEFAULT="$(dirname "${MAXTEXT_REPO_ROOT_DEFAULT}")"

export MAXTEXT_REPO_ROOT="${MAXTEXT_REPO_ROOT:-${MAXTEXT_REPO_ROOT_DEFAULT}}"
export PYTHONPATH="${MAXTEXT_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [ -d "${WORKSPACE_ROOT_DEFAULT}/.venv/bin" ]; then
  export PATH="${WORKSPACE_ROOT_DEFAULT}/.venv/bin:${PATH}"
fi

export RUN_PREFLIGHT="${RUN_PREFLIGHT:-true}"
export STEPS="${STEPS:-180000}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-512}"
export CHECKPOINT_PERIOD="${CHECKPOINT_PERIOD:-18000}"
export MAX_NUM_CHECKPOINTS_TO_KEEP="${MAX_NUM_CHECKPOINTS_TO_KEEP:-10}"
export LOG_PERIOD="${LOG_PERIOD:-10}"
export SHARDING_TOLERANCE="${SHARDING_TOLERANCE:-0.05}"
export EVAL_INTERVAL="${EVAL_INTERVAL:--1}"
export EVAL_STEPS="${EVAL_STEPS:-10}"
export HF_PATH="${HF_PATH:-allenai/c4}"
export HF_DATA_DIR="${HF_DATA_DIR:-en}"
export TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
export HF_EVAL_SPLIT="${HF_EVAL_SPLIT:-validation}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-google/gemma-4-26b-a4b-it}"

for ARGUMENT in "$@"; do
  IFS='=' read -r KEY VALUE <<< "$ARGUMENT"
  export "$KEY"="$VALUE"
done

: "${OUTPUT_PATH:?OUTPUT_PATH is required}"

if [ -z "${RUN_NAME:-}" ]; then
  export RUN_NAME="gemma4_4b_c4_hf_pretrain_$(date +%Y-%m-%d-%H-%M)"
fi

if [[ "${OUTPUT_PATH}" == gs://* ]]; then
  OUTPUT_IS_GCS=true
else
  OUTPUT_IS_GCS=false
fi

if [ -z "${ENABLE_CHECKPOINTING:-}" ]; then
  export ENABLE_CHECKPOINTING=true
fi

if [ -z "${ASYNC_CHECKPOINTING:-}" ]; then
  if [ "${OUTPUT_IS_GCS}" = true ]; then
    export ASYNC_CHECKPOINTING=true
  else
    export ASYNC_CHECKPOINTING=false
  fi
fi

if [ -z "${GCS_METRICS:-}" ]; then
  if [ "${OUTPUT_IS_GCS}" = true ]; then
    export GCS_METRICS=true
  else
    export GCS_METRICS=false
  fi
fi

if [ -z "${SAVE_CONFIG_TO_GCS:-}" ]; then
  if [ "${OUTPUT_IS_GCS}" = true ]; then
    export SAVE_CONFIG_TO_GCS=true
  else
    export SAVE_CONFIG_TO_GCS=false
  fi
fi

if [ "$RUN_PREFLIGHT" = "true" ]; then
  bash "${MAXTEXT_REPO_ROOT}/src/dependencies/scripts/preflight.sh"
fi

HF_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  HF_ARGS+=("hf_access_token=${HF_TOKEN}")
fi

EVAL_ARGS=()
if [ "${EVAL_INTERVAL}" -gt 0 ]; then
  EVAL_ARGS+=(
    "eval_interval=${EVAL_INTERVAL}"
    "eval_steps=${EVAL_STEPS}"
    "hf_eval_split=${HF_EVAL_SPLIT}"
  )
fi

export LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true TPU_MEGACORE=MEGACORE_DENSE"

python3 -m maxtext.trainers.pre_train.train \
  "${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT}/src/maxtext/configs}"/base.yml \
  model_name=gemma4-4b \
  run_name="${RUN_NAME}" \
  base_output_directory="${OUTPUT_PATH}" \
  dataset_type=hf \
  hf_path="${HF_PATH}" \
  hf_data_dir="${HF_DATA_DIR}" \
  train_split="${TRAIN_SPLIT}" \
  tokenizer_type=huggingface \
  tokenizer_path="${TOKENIZER_PATH}" \
  steps="${STEPS}" \
  per_device_batch_size="${PER_DEVICE_BATCH_SIZE}" \
  max_target_length="${MAX_TARGET_LENGTH}" \
  enable_checkpointing="${ENABLE_CHECKPOINTING}" \
  async_checkpointing="${ASYNC_CHECKPOINTING}" \
  checkpoint_period="${CHECKPOINT_PERIOD}" \
  max_num_checkpoints_to_keep="${MAX_NUM_CHECKPOINTS_TO_KEEP}" \
  log_period="${LOG_PERIOD}" \
  remat_policy=full \
  ici_fsdp_parallelism=-1 \
  ici_tensor_parallelism=1 \
  sharding_tolerance="${SHARDING_TOLERANCE}" \
  gcs_metrics="${GCS_METRICS}" \
  save_config_to_gcs="${SAVE_CONFIG_TO_GCS}" \
  "${EVAL_ARGS[@]}" \
  "${HF_ARGS[@]}" \
  ${EXTRA_ARGS:-}
