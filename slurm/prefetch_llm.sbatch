#!/bin/bash
#SBATCH --job-name=lv-prefetch
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# CPU only, no GPU hours: download GPT-J 6B, Pythia-6.9B, Pythia-12B and CounterFact into $HF_HOME.
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"
incontainer python scripts/prefetch_llm.py EleutherAI/gpt-j-6b EleutherAI/pythia-6.9b EleutherAI/pythia-12b
du -sh "$HF_HOME"
