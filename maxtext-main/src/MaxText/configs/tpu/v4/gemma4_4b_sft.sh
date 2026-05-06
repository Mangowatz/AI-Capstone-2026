#!/bin/bash

# Gemma4-4b SFT (Supervised Fine-Tuning) launcher for v4-8 TPU.
#
# Fine-tunes the pretrained Gemma4-4B (5.098B params, 180K steps on C4)
# using a curated 100K-row SFT mixture dataset:
#   - 60% PrimeIntellect/SYNTHETIC-2-SFT-verified (reasoning, math, code)
#   - 30% Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered (conversational)
#   - 10% allenai/WildChat-4.8M non-toxic English (real-world prompts)
#
# The mixture is hosted at: https://huggingface.co/datasets/TeamClaude/sft-100k-mixture
#
# Required flags:
#   OUTPUT_PATH=<gs://bucket/path>
#
# Optional flags:
#   RUN_NAME=<run-name>
#   STEPS=<default: 10000>
#   MAX_TARGET_LENGTH=<default: 2048>
#   LEARNING_RATE=<default: 2.e-5>
#   CHECKPOINT_PERIOD=<default: 1000>
#   MAX_NUM_CHECKPOINTS_TO_KEEP=<default: 10>
#   LOAD_PARAMETERS_PATH=<default: auto-detected latest pretrained checkpoint>
#   HF_TOKEN=<huggingface token>
#   EVAL_INTERVAL=<default: 500>
#   EVAL_STEPS=<default: 10>
#
# Examples:
#   # Standard SFT run
#   bash src/maxtext/configs/tpu/v4/gemma4_4b_sft.sh \
#     OUTPUT_PATH=gs://my-bucket/runs/gemma4-4b-sft
#
#   # Dry run (2 steps) to verify pipeline
#   bash src/maxtext/configs/tpu/v4/gemma4_4b_sft.sh \
#     OUTPUT_PATH=/tmp/gemma4-4b-sft-dryrun \
#     STEPS=2 CHECKPOINT_PERIOD=1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAXTEXT_REPO_ROOT_DEFAULT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
WORKSPACE_ROOT_DEFAULT="$(dirname "${MAXTEXT_REPO_ROOT_DEFAULT}")"

export MAXTEXT_REPO_ROOT="${MAXTEXT_REPO_ROOT:-${MAXTEXT_REPO_ROOT_DEFAULT}}"
export PYTHONPATH="${MAXTEXT_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [ -d "${WORKSPACE_ROOT_DEFAULT}/.venv/bin" ]; then
  export PATH="${WORKSPACE_ROOT_DEFAULT}/.venv/bin:${PATH}"
fi

# ── Defaults ──
export RUN_PREFLIGHT="${RUN_PREFLIGHT:-true}"
export STEPS="${STEPS:-10000}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-2048}"
export LEARNING_RATE="${LEARNING_RATE:-2.e-5}"
export CHECKPOINT_PERIOD="${CHECKPOINT_PERIOD:-1000}"
export MAX_NUM_CHECKPOINTS_TO_KEEP="${MAX_NUM_CHECKPOINTS_TO_KEEP:-10}"
export LOG_PERIOD="${LOG_PERIOD:-10}"
export SHARDING_TOLERANCE="${SHARDING_TOLERANCE:-0.05}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-500}"
export EVAL_STEPS="${EVAL_STEPS:-10}"

# Dataset: our curated 100K SFT mixture
export HF_PATH="${HF_PATH:-TeamClaude/sft-100k-mixture}"
export TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
export HF_EVAL_SPLIT="${HF_EVAL_SPLIT:-train}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-google/gemma-4-26b-a4b-it}"

# Pretrained checkpoint to load params from
export LOAD_PARAMETERS_PATH="${LOAD_PARAMETERS_PATH:-gs://ml-capstone-2026-maxtext-richj-20260412/runs/gemma4-4b-pretrain/gemma4_4b_c4_hf_pretrain_2026-04-29-16-49/checkpoints/179999/items/}"

# Parse KEY=VALUE args
for ARGUMENT in "$@"; do
  IFS='=' read -r KEY VALUE <<< "$ARGUMENT"
  export "$KEY"="$VALUE"
done

: "${OUTPUT_PATH:?OUTPUT_PATH is required}"

if [ -z "${RUN_NAME:-}" ]; then
  export RUN_NAME="gemma4_4b_sft_$(date +%Y-%m-%d-%H-%M)"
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

# HuggingFace token
HF_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  HF_ARGS+=("hf_access_token=${HF_TOKEN}")
fi

# Evaluation args
EVAL_ARGS=()
if [ "${EVAL_INTERVAL}" -gt 0 ]; then
  EVAL_ARGS+=(
    "eval_interval=${EVAL_INTERVAL}"
    "eval_steps=${EVAL_STEPS}"
    "hf_eval_split=${HF_EVAL_SPLIT}"
  )
fi

export LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true TPU_MEGACORE=MEGACORE_DENSE"

echo "============================================================"
echo "  Gemma 4 4B — SFT Post-Training"
echo "  Dataset:    ${HF_PATH}"
echo "  Steps:      ${STEPS}"
echo "  Seq Length:  ${MAX_TARGET_LENGTH}"
echo "  LR:         ${LEARNING_RATE}"
echo "  Load from:  ${LOAD_PARAMETERS_PATH}"
echo "  Output:     ${OUTPUT_PATH}/${RUN_NAME}"
echo "============================================================"

python3 -m maxtext.trainers.pre_train.train \
  "${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT}/src/maxtext/configs}"/base.yml \
  model_name=gemma4-4b \
  run_name="${RUN_NAME}" \
  base_output_directory="${OUTPUT_PATH}" \
  use_sft=True \
  sft_train_on_completion_only=True \
  packing=True \
  dataset_type=hf \
  hf_path="${HF_PATH}" \
  train_split="${TRAIN_SPLIT}" \
  train_data_columns="['messages']" \
  tokenizer_type=huggingface \
  tokenizer_path="${TOKENIZER_PATH}" \
  learning_rate="${LEARNING_RATE}" \
  steps="${STEPS}" \
  per_device_batch_size="${PER_DEVICE_BATCH_SIZE}" \
  max_target_length="${MAX_TARGET_LENGTH}" \
  load_parameters_path="${LOAD_PARAMETERS_PATH}" \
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
  "${HF_ARGS[@]}"
