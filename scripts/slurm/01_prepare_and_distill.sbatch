#!/bin/bash
#SBATCH --job-name=dsva_prep
#SBATCH --output=logs/dsva_prep_%j.out
#SBATCH --error=logs/dsva_prep_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

# 1. Activate your cluster Python environment and move to repo root
# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# Usage:
#   sbatch scripts/slurm/01_prepare_and_distill.sbatch \
#     data/video/FakeTT/splits/train.jsonl \
#     data/video/FakeTT/splits/train_prepared.jsonl \
#     data/video/FakeTT/splits/train_frozen.jsonl \
#     data/video/FakeTT/splits/train_distill.jsonl \
#     results/video/fakett_train_routed_32b
# Optional arguments 6 and 7: calibration JSON and per-example human audit JSONL.
# Without either review file, teacher generation completes but export waits for review.

RAW_MANIFEST="${1:?Pass raw manifest path as arg 1}"
PREPARED_MANIFEST="${2:?Pass prepared manifest path as arg 2}"
FROZEN_MANIFEST="${3:?Pass frozen-evidence manifest path as arg 3}"
DISTILL_MANIFEST="${4:?Pass output distillation manifest path as arg 4}"
TEACHER_DIR="${5:-}"
CALIBRATION_FILE="${6:-}"
TEACHER_AUDIT_FILE="${7:-}"
UNFILTERED_MANIFEST="${FROZEN_MANIFEST%.jsonl}.unfiltered.jsonl"

if [[ -n "${CALIBRATION_FILE}${TEACHER_AUDIT_FILE}" && -z "${TEACHER_DIR}" ]]; then
  echo "Review files require a teacher output directory (argument 5)." >&2
  exit 2
fi
for review_file in "${CALIBRATION_FILE}" "${TEACHER_AUDIT_FILE}"; do
  if [[ -n "${review_file}" && ! -f "${review_file}" ]]; then
    echo "Review file does not exist: ${review_file}" >&2
    exit 2
  fi
done

echo "[1/4] Preparing frames, Whisper ASR, and visible-text OCR..."
python3 -m mmmisinfo.video prepare \
  --manifest "${RAW_MANIFEST}" \
  --output "${PREPARED_MANIFEST}" \
  --sample-video --sampling adjacent-pairs-v1 --frames 16 --transcribe --read-text --rpm 4

echo "[2/4] Freezing Serper web search and extracted article passages..."
python3 -m mmmisinfo.video freeze-evidence \
  --manifest "${PREPARED_MANIFEST}" \
  --output "${UNFILTERED_MANIFEST}"

python3 -m mmmisinfo.learning filter-evidence \
  --manifest "${UNFILTERED_MANIFEST}" --output "${FROZEN_MANIFEST}"

if [[ -n "${TEACHER_DIR}" ]]; then
  echo "[3/4] Running 32B v2 routed specialist teacher on training split..."
  python3 -m mmmisinfo.video run \
    --manifest "${FROZEN_MANIFEST}" \
    --output-dir "${TEACHER_DIR}" \
    --model qwen3-vl:32b --condition routed \
    --skill-version v2 --max-tools 0 --rpm 4 --teacher-supervision

  if [[ -z "${CALIBRATION_FILE}${TEACHER_AUDIT_FILE}" ]]; then
    echo "[4/4] Teacher outputs are ready for a human sample review."
    echo "No distillation manifest was written by this job."
    echo "Run calibrate-teacher, then export-distill with --calibration; see mmmisinfo/learning/README.md."
    exit 0
  fi

  echo "[4/4] Exporting reviewed teacher supervision..."
  export_args=(--manifest "${FROZEN_MANIFEST}" --teacher-jsonl "${TEACHER_DIR}/routed.jsonl"
               --output "${DISTILL_MANIFEST}")
  if [[ -n "${CALIBRATION_FILE}" ]]; then
    export_args+=(--calibration "${CALIBRATION_FILE}")
  fi
  if [[ -n "${TEACHER_AUDIT_FILE}" ]]; then
    export_args+=(--teacher-audit "${TEACHER_AUDIT_FILE}")
  fi
  python3 -m mmmisinfo.learning export-distill "${export_args[@]}"
else
  echo "[3-4/4] Exporting ground-truth structured & 3-way mechanism targets (no teacher JSONL passed)..."
  python3 -m mmmisinfo.learning export-distill \
    --manifest "${FROZEN_MANIFEST}" \
    --output "${DISTILL_MANIFEST}"
fi
