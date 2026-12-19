#!/bin/bash
#SBATCH --job-name=dsva_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=logs/dsva_check_%j.out
#SBATCH --error=logs/dsva_check_%j.err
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
BANNER_CLF="${5:-}"
EXTRA_ARGS=(--precision bf16)
if [[ -n "${BANNER_CLF}" ]]; then
  [[ -f "${BANNER_CLF}" ]] || { echo "Missing banner classifier: ${BANNER_CLF}" >&2; exit 2; }
  EXTRA_ARGS+=(--banner-classifier "${BANNER_CLF}")
fi

# These tests construct only tiny offline models. They run on the cluster.
DSVA_RUN_CLUSTER_TESTS=1 python3 -m pytest -q -p no:cacheprovider \
  mmmisinfo/learning/test_revision_wiring.py mmmisinfo/learning/test_v2_components.py \
  mmmisinfo/learning/test_supervision.py::test_partial_accumulation_and_checkpoint_resume_are_exact

python3 - "${TRAIN_MANIFEST}" "${VAL_MANIFEST}" "${OUTPUT_DIR}" <<'PYSMOKE'
import sys
from pathlib import Path
import torch
from mmmisinfo.video.data import read_rows, write_rows
root = Path(sys.argv[3])
for name, source in [('train', sys.argv[1]), ('val', sys.argv[2])]:
    rows = []
    for row in read_rows(source):
        if name == 'train':
            cache = torch.load(row['scan_cache_path'], map_location='cpu', weights_only=True)
            if len(cache['times']) <= 8:
                continue
        rows.append(row)
        if len(rows) == 2:
            break
    if len(rows) < 2:
        raise ValueError('The GPU check needs two examples per split and more than eight scan candidates per training example')
    write_rows(root / ('smoke_' + name + '.jsonl'), rows)
PYSMOKE

python3 -m mmmisinfo.learning preflight \
  --train-manifest "${OUTPUT_DIR}/smoke_train.jsonl" --val-manifest "${OUTPUT_DIR}/smoke_val.jsonl" \
  --output "${OUTPUT_DIR}/preflight.json"

python3 -m mmmisinfo.learning train \
  --train-manifest "${OUTPUT_DIR}/smoke_train.jsonl" --val-manifest "${OUTPUT_DIR}/smoke_val.jsonl" \
  --model "${BASE_MODEL}" --output-dir "${OUTPUT_DIR}" \
  --no-forensic-stream --use-temporal-selector --lambda-banner-inv 0.0 --context-dropout-prob 0.0 \
  --check-gradients \
  --batch-size 1 --grad-accum-steps 1 --epochs 1 --max-steps 2 \
  --eval-every 1 --checkpoint-every 1 --log-every 1 "${EXTRA_ARGS[@]}"

python3 -m mmmisinfo.learning eval \
  --manifest "${OUTPUT_DIR}/smoke_val.jsonl" --checkpoint-dir "${OUTPUT_DIR}/final" \
  --model "${BASE_MODEL}" --output "${OUTPUT_DIR}/validation_predictions.jsonl" "${EXTRA_ARGS[@]}"

# Evaluation records failures in JSONL. Turn any failure into a failed smoke job.
python3 - "${OUTPUT_DIR}" <<'PYVERIFY'
import json
import math
import sys
from pathlib import Path
from mmmisinfo.video.data import read_rows
root = Path(sys.argv[1])
summary = json.loads((root / 'train_summary.json').read_text())
if summary['completed_steps'] != 2 or not summary.get('gradient_checks_enabled'):
    raise RuntimeError('The two-step gradient check did not complete')
if not summary.get('peak_gpu_bytes') or not math.isfinite(summary['elapsed_sec']):
    raise RuntimeError('Missing GPU memory or elapsed-time measurement')
rows = read_rows(root / 'validation_predictions.jsonl')
if len(rows) != 2 or any(row.get('error') or not row['decision'].get('parsed_ok')
                         or row['decision'].get('verdict') not in ('real', 'fake')
                         or not row.get('selected_source_indices') for row in rows):
    raise RuntimeError('GPU evaluation failed. Inspect validation_predictions.jsonl')
print('GPU check passed: component tests, gradients, checkpoint reload and generation')
PYVERIFY
