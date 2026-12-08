#!/bin/bash
#SBATCH --job-name=lv-llm
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
# One big language model on one A100, the full language pipeline used for Pythia-1.4B on the Mac:
#   1. LASER sweep (second half of layers x mlp_in/mlp_out x rho 0.1/0.01 x top/shrink), chosen on the select half
#   2. logit adjustment vs LASER          3. rank x Pile-frequency analysis          4. vocabulary shift
# Submit:  sbatch --export=ALL,MODEL=EleutherAI/gpt-j-6b,TAG=gptj slurm/llm_big.sbatch
# Resumable: resubmitting skips finished sweep entries. Needs results/pile_counts.json (copied from the Mac).
set -euo pipefail
: "${MODEL:?set MODEL}"; : "${TAG:?set TAG}"; BATCH="${BATCH:-32}"
source "$HOME/laser-vision/slurm/env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$REPO"; mkdir -p results; test -s results/pile_counts.json || { echo "missing results/pile_counts.json"; exit 1; }
S=results/llm_${TAG}.jsonl
incontainer python scripts/llm_laser.py --model "$MODEL" --n 8000 --batch "$BATCH" --modes top,shrink --out "$S"
incontainer python scripts/llm_logitadj.py --model "$MODEL" --n 8000 --batch "$BATCH" --sweep "$S" --out results/logitadj_${TAG}
incontainer python scripts/llm_rank.py     --model "$MODEL" --n 8000 --batch "$BATCH" --sweep "$S" --out results/rank_${TAG}
incontainer python scripts/llm_vocab.py    --model "$MODEL" --n 8000 --batch "$BATCH" --sweep "$S" --out results/vocab_${TAG}
echo "LLM_BIG_OK $TAG"
