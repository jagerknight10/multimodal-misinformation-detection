#!/bin/bash
#SBATCH --job-name=dsva_check
#SBATCH --output=logs/dsva_check_%j.out
#SBATCH --error=logs/dsva_check_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Cluster-only. Stage model weights and prepare split-audited manifests first.
# Make logs/ before sbatch. These settings run two real-backbone training steps.
export HF_HOME="${HF_HOME:-${SLURM_SUBMIT_DIR}/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

TRAIN_MANIFEST="${1:?Pass the training manifest}"
VAL_MANIFEST="${2:?Pass the validation manifest}"
OUTPUT_DIR="${3:?Pass a new output directory}"
BASE_MODEL="${4:-Qwen/Qwen2.5-VL-7B-Instruct}"

python3 - "${TRAIN_MANIFEST}" "${VAL_MANIFEST}" "${OUTPUT_DIR}" <<'PYSMOKE'
import sys
from pathlib import Path
from mmmisinfo.video.data import read_rows, write_rows
root = Path(sys.argv[3])
for name, source in [('train', sys.argv[1]), ('val', sys.argv[2])]:
    rows = read_rows(source)[:2]
    if len(rows) < 2:
        raise ValueError('The GPU check needs at least two examples in each split')
    write_rows(root / ('smoke_' + name + '.jsonl'), rows)
PYSMOKE

python3 -m mmmisinfo.learning preflight \
  --train-manifest "${OUTPUT_DIR}/smoke_train.jsonl" --val-manifest "${OUTPUT_DIR}/smoke_val.jsonl" \
  --output "${OUTPUT_DIR}/preflight.json"

python3 -m mmmisinfo.learning train \
  --train-manifest "${OUTPUT_DIR}/smoke_train.jsonl" --val-manifest "${OUTPUT_DIR}/smoke_val.jsonl" \
  --model "${BASE_MODEL}" --output-dir "${OUTPUT_DIR}" \
  --batch-size 1 --grad-accum-steps 1 --epochs 1 --max-steps 2 \
  --precision bf16 --eval-every 1 --checkpoint-every 1 --log-every 1

python3 -m mmmisinfo.learning eval \
  --manifest "${OUTPUT_DIR}/smoke_val.jsonl" --checkpoint-dir "${OUTPUT_DIR}/final" \
  --model "${BASE_MODEL}" --output "${OUTPUT_DIR}/validation_predictions.jsonl"
