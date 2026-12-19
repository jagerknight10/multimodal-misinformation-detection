#!/bin/bash
#SBATCH --job-name=dsva_train
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=logs/dsva_train_%j.out
#SBATCH --error=logs/dsva_train_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

export HF_HOME="${HF_HOME:-${SLURM_SUBMIT_DIR}/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

TRAIN_MANIFEST="${1:?Pass training JSONL as arg 1}"
VAL_MANIFEST="${2:?Pass validation JSONL as arg 2}"
OUTPUT_DIR="${3:-output/dsva_qwen25vl_7b}"
BANNER_CLF="${4:-}"
BASE_MODEL="${5:-Qwen/Qwen2.5-VL-7B-Instruct}"
RESUME_FROM="${6:-}"

CMD=(python3 -m mmmisinfo.learning train
  --train-manifest "${TRAIN_MANIFEST}"
  --val-manifest "${VAL_MANIFEST}"
  --model "${BASE_MODEL}"
  --output-dir "${OUTPUT_DIR}"
  --num-frames 16
  --image-size 224
  --adapter-dim 512
  --num-context-queries 16
  --no-forensic-stream
  --use-temporal-selector
  --lora-rank 16
  --lora-alpha 32.0
  --lambda-attrib 0.5
  --lambda-visual-evidence 0.5
  --lambda-banner-inv 0.0
  --lambda-orth 0.0
  --lambda-temp 0.3
  --context-dropout-prob 0.0
  --banner-aug-prob 0.0
  --batch-size 1
  --grad-accum-steps 8
  --epochs 3
  --precision bf16
  --eval-every 200)

if [[ -n "${BANNER_CLF}" ]]; then
  [[ -f "${BANNER_CLF}" ]] || { echo "Missing banner classifier: ${BANNER_CLF}" >&2; exit 2; }
  CMD+=(--banner-classifier "${BANNER_CLF}")
fi
if [[ -n "${RESUME_FROM}" ]]; then
  CMD+=(--resume-from "${RESUME_FROM}")
fi

"${CMD[@]}"
