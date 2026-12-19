#!/bin/bash
#SBATCH --job-name=dsva_train
#SBATCH --output=logs/dsva_train_%j.out
#SBATCH --error=logs/dsva_train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
## Uncomment and set your cluster GPU partition / constraint (profile peak VRAM before selecting a GPU, e.g. A100/H100/L40S/A6000):
## #SBATCH --partition=gpu

set -euo pipefail

# source /path/to/your/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# Point Hugging Face cache to shared cluster scratch so compute nodes reuse Qwen2.5-VL-7B weights:
export HF_HOME="${HF_HOME:-${SLURM_SUBMIT_DIR}/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

TRAIN_MANIFEST="${1:?Pass training distill/frozen JSONL as arg 1}"
VAL_MANIFEST="${2:?Pass validation frozen/prepared JSONL as arg 2}"
OUTPUT_DIR="${3:-output/dsva_qwen25vl_7b}"
BASE_MODEL="${4:-Qwen/Qwen2.5-VL-7B-Instruct}"

python3 -m mmmisinfo.learning train \
  --train-manifest "${TRAIN_MANIFEST}" \
  --val-manifest "${VAL_MANIFEST}" \
  --model "${BASE_MODEL}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-frames 16 \
  --image-size 224 \
  --adapter-dim 512 \
  --num-forensic-queries 16 \
  --num-context-queries 16 \
  --lora-rank 16 \
  --lora-alpha 32.0 \
  --lambda-attrib 0.5 \
  --lambda-orth 0.0 \
  --lambda-temp 0.3 \
  --splice-prob 0.0 \
  --batch-size 1 \
  --grad-accum-steps 8 \
  --epochs 3 \
  --precision bf16 \
  --eval-every 200
