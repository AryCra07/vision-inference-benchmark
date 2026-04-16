#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-flowers102}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-512}"
WARMUP_STEPS="${WARMUP_STEPS:-10}"
MEASURE_STEPS="${MEASURE_STEPS:-20}"
MIN_MEASURE_SECONDS="${MIN_MEASURE_SECONDS:-60}"
GPU_ID="${GPU_ID:-0}"
CPU_CORES="${CPU_CORES:-}"
CPU_CORE_OFFSET="${CPU_CORE_OFFSET:-0}"
NUM_WORKERS="${NUM_WORKERS:-}"

MODELS=(
  ShuffleNet
  MobileNetV2
  EfficientNetB0
  GoogLeNet
  ResNet18
  EfficientNetB4
  ResNet34
  ResNet50
  ResNet101
  ResNet152
  EfficientNetB7
  ViTB16
  VGG16BN
)

for model in "${MODELS[@]}"; do
  echo "======================================================"
  echo "Running benchmark for model=${model}"
  echo "======================================================"

  CMD=(python benchmark_flowers102.py
    --dataset "${DATASET}"
    --network "${model}"
    --batch_size "${BATCH_SIZE}"
    --max_samples "${MAX_SAMPLES}"
    --warmup_steps "${WARMUP_STEPS}"
    --measure_steps "${MEASURE_STEPS}"
    --min_measure_seconds "${MIN_MEASURE_SECONDS}"
    --gpu "${GPU_ID}"
  )

  if [[ -n "${CPU_CORES}" ]]; then
    CMD+=(--cpu_cores "${CPU_CORES}" --cpu_core_offset "${CPU_CORE_OFFSET}")
  fi

  if [[ -n "${NUM_WORKERS}" ]]; then
    CMD+=(--num_workers "${NUM_WORKERS}")
  fi

  CUDA_VISIBLE_DEVICES="${GPU_ID}" conda run -n imagenet-bench "${CMD[@]}"
done
