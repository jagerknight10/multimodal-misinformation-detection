#!/bin/bash
#SBATCH --job-name=dsva_prep
#SBATCH --partition=long
#SBATCH --output=logs/dsva_prep_%j.out
#SBATCH --error=logs/dsva_prep_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

# Activate your cluster Python environment and move to repo root
# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# Usage:
#   Train split (optional teacher + calibration):
#     sbatch scripts/slurm/01_prepare_and_distill.sbatch \
#       train.jsonl train_prepared.jsonl train_frozen.jsonl \
#       train_distill.jsonl teacher_train_dir reliability.json
#   Val / Test split (omit args 4-6; stops cleanly after filter-evidence):
#     sbatch scripts/slurm/01_prepare_and_distill.sbatch \
#       val.jsonl val_prepared.jsonl val_frozen.jsonl

RAW_MANIFEST="${1:?Pass raw manifest path as arg 1}"
PREPARED_MANIFEST="${2:?Pass prepared manifest path as arg 2}"
FROZEN_MANIFEST="${3:?Pass frozen-evidence manifest path as arg 3}"
DISTILL_MANIFEST="${4:-}"
TEACHER_DIR="${5:-}"
CALIBRATION_JSON="${6:-}"
UNFILTERED_MANIFEST="${FROZEN_MANIFEST%.jsonl}.unfiltered.jsonl"

echo "[1/3] Preparing frames, Whisper ASR, and visible-text OCR..."
python3 -m mmmisinfo.video prepare \
  --manifest "${RAW_MANIFEST}" \
  --output "${PREPARED_MANIFEST}" \
  --sample-video --sampling adjacent-pairs-v1 --frames 16 --transcribe --read-text --rpm 4

echo "[2/3] Freezing web search + article passages, then filtering before model use..."
python3 -m mmmisinfo.video freeze-evidence \
  --manifest "${PREPARED_MANIFEST}" \
  --output "${UNFILTERED_MANIFEST}"

python3 -m mmmisinfo.learning filter-evidence \
  --manifest "${UNFILTERED_MANIFEST}" --output "${FROZEN_MANIFEST}"

if [[ -n "${TEACHER_DIR}" ]]; then
  echo "[3a/3] Running 32B v2 routed specialist teacher on filtered training split..."
  python3 -m mmmisinfo.video run \
    --manifest "${FROZEN_MANIFEST}" \
    --output-dir "${TEACHER_DIR}" \
    --model qwen3-vl:32b --condition routed \
    --skill-version v2 --max-tools 0 --rpm 4 --teacher-supervision
fi

if [[ -n "${DISTILL_MANIFEST}" ]]; then
  echo "[3b/3] Exporting training distillation manifest..."
  CMD=(python3 -m mmmisinfo.learning export-distill --manifest "${FROZEN_MANIFEST}" --output "${DISTILL_MANIFEST}")
  if [[ -n "${TEACHER_DIR}" ]]; then
    CMD+=(--teacher-jsonl "${TEACHER_DIR}/routed.jsonl")
  fi
  if [[ -n "${CALIBRATION_JSON}" ]]; then
    CMD+=(--calibration "${CALIBRATION_JSON}")
  elif [[ -n "${TEACHER_DIR}" ]]; then
    echo "NOTE: No calibration JSON passed (arg 6). Audit >=5 train examples/group and re-run export-distill --calibration reliability.json to enable teacher explanation/mechanism weights."
  fi
  "${CMD[@]}"
fi
