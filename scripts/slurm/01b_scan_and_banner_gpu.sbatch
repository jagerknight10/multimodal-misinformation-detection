#!/bin/bash
#SBATCH --job-name=dsva_scan
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=logs/dsva_scan_%j.out
#SBATCH --error=logs/dsva_scan_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00

set -euo pipefail

# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

export HF_HOME="${HF_HOME:-${SLURM_SUBMIT_DIR}/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Usage:
#   sbatch scripts/slurm/01b_scan_and_banner_gpu.sbatch \
#     train_frozen.jsonl train_scanned.jsonl data/video/scan_cache output/banner_clf.pt

IN_MANIFEST="${1:?Pass input manifest JSONL as arg 1}"
OUT_MANIFEST="${2:?Pass output scanned manifest JSONL as arg 2}"
CACHE_DIR="${3:?Pass scan cache directory as arg 3}"
BANNER_CLF="${4:-output/banner_clf.pt}"
OCR_BACKEND="${5:-easyocr}"
BASE_MODEL="${6:-Qwen/Qwen2.5-VL-7B-Instruct}"

if [[ ! -f "${BANNER_CLF}" ]]; then
  echo "Missing banner classifier. Train it explicitly with train-banner-clf on the training split first." >&2
  exit 2
fi

echo "Running native-res OCR + banner-free scan cache with the fixed training classifier..."
python3 -m mmmisinfo.learning scan-videos \
  --manifest "${IN_MANIFEST}" \
  --output "${OUT_MANIFEST}" \
  --cache-dir "${CACHE_DIR}" \
  --model "${BASE_MODEL}" \
  --banner-classifier "${BANNER_CLF}" \
  --ocr-backend "${OCR_BACKEND}" \
  --scan-fps 1.0 \
  --max-scan-frames 300 \
  --precision bf16
