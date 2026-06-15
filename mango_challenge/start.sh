#!/usr/bin/env bash
set -euo pipefail

# ===== Edit these parameters =====
ENGINE="vllm"          # transformers or vllm
START_INDEX=0        # 0-based video index
LIMIT_VIDEOS=0         # 0 means all remaining videos
FPS=0.25
MAX_PIXELS=151200      # 360 * 420
MAX_NEW_TOKENS=512
TAG="test"

# vLLM-only parameters. Ignored when ENGINE="transformers".
GPU_MEMORY_UTILIZATION=0.95
MAX_MODEL_LEN=4096
ENFORCE_EAGER=1
# ================================

cd /root/mango_challenge
source /root/qwen35env/bin/activate

mkdir -p logs outputs

# Stop old services/jobs that may occupy GPU memory.
pkill -f "unsloth studio" 2>/dev/null || true
pkill -f llama-server 2>/dev/null || true

if [[ "${ENGINE}" == "vllm" ]]; then
  SCRIPT="scripts/infer_csv_vllm.py"
  OUT_CSV="outputs/qwen35_9b_vllm_${TAG}.csv"
  OUT_RAW="outputs/qwen35_9b_vllm_${TAG}_raw.jsonl"
  LOG_FILE="logs/infer_vllm_${TAG}.log"
elif [[ "${ENGINE}" == "transformers" ]]; then
  SCRIPT="scripts/infer_csv.py"
  OUT_CSV="outputs/qwen35_9b_transformers_${TAG}.csv"
  OUT_RAW="outputs/qwen35_9b_transformers_${TAG}_raw.jsonl"
  LOG_FILE="logs/infer_transformers_${TAG}.log"
else
  echo "ENGINE must be transformers or vllm, got: ${ENGINE}" >&2
  exit 1
fi

echo "ENGINE=${ENGINE}"
echo "SCRIPT=${SCRIPT}"
echo "START_INDEX=${START_INDEX}"
echo "LIMIT_VIDEOS=${LIMIT_VIDEOS}"
echo "FPS=${FPS}"
echo "MAX_PIXELS=${MAX_PIXELS}"
echo "MAX_NEW_TOKENS=${MAX_NEW_TOKENS}"
if [[ "${ENGINE}" == "vllm" ]]; then
  echo "GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
  echo "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
  echo "ENFORCE_EAGER=${ENFORCE_EAGER}"
fi
echo "OUT_CSV=${OUT_CSV}"
echo "OUT_RAW=${OUT_RAW}"
echo "LOG_FILE=${LOG_FILE}"

if [[ "${ENGINE}" == "vllm" ]]; then
  nohup env \
    START_INDEX="${START_INDEX}" \
    LIMIT_VIDEOS="${LIMIT_VIDEOS}" \
    FPS="${FPS}" \
    MAX_PIXELS="${MAX_PIXELS}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
    MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
    ENFORCE_EAGER="${ENFORCE_EAGER}" \
    OUT_CSV="/root/mango_challenge/${OUT_CSV}" \
    OUT_RAW="/root/mango_challenge/${OUT_RAW}" \
    python "${SCRIPT}" \
    > "${LOG_FILE}" 2>&1 &
else
  nohup env \
    START_INDEX="${START_INDEX}" \
    LIMIT_VIDEOS="${LIMIT_VIDEOS}" \
    FPS="${FPS}" \
    MAX_PIXELS="${MAX_PIXELS}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    OUT_CSV="/root/mango_challenge/${OUT_CSV}" \
    OUT_RAW="/root/mango_challenge/${OUT_RAW}" \
    python "${SCRIPT}" \
    > "${LOG_FILE}" 2>&1 &
fi

echo "Started PID=$!"
echo "Watch log:"
echo "tail -f ${LOG_FILE}"
