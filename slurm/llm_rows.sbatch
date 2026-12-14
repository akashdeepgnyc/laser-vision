#!/bin/bash
#SBATCH --job-name=lv-rows
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"; cd "$REPO"; mkdir -p results
export PYTHONUNBUFFERED=1
incontainer python scripts/llm_rows.py --model EleutherAI/pythia-1.4b --target layers.23.mlp_in --rho 0.1 | tee results/rows_pythia14b.txt
incontainer python scripts/llm_rows.py --model EleutherAI/gpt-j-6b --target layers.27.mlp_in --rho 0.01 | tee results/rows_gptj.txt
