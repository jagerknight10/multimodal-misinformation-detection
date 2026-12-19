#!/bin/bash
#SBATCH --job-name=dsva_eval
#SBATCH --output=logs/dsva_eval_%j.out
#SBATCH --error=logs/dsva_eval_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
## #SBATCH --partition=gpu

set -euo pipefail

# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

export HF_HOME="${HF_HOME:-${SLURM_SUBMIT_DIR}/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

TEST_MANIFEST="${1:?Pass test JSONL manifest as arg 1}"
CHECKPOINT_DIR="${2:?Pass DSVA checkpoint dir (e.g. output/dsva_qwen25vl_7b/best) as arg 2}"
OUTPUT_JSONL="${3:?Pass output predictions.jsonl path as arg 3}"
BASE_MODEL="${4:-Qwen/Qwen2.5-VL-7B-Instruct}"

python3 -m mmmisinfo.learning eval \
  --manifest "${TEST_MANIFEST}" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --model "${BASE_MODEL}" \
  --output "${OUTPUT_JSONL}" \
  --batch-size 1 \
  --precision bf16
