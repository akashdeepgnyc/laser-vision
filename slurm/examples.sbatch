#!/bin/bash
#SBATCH --job-name=lv-examples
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
incontainer python scripts/vision_examples.py --c10n "$WORK/cifar10n_vitb16" --lt "$WORK/lt/full_s0" \
    --data-root "$WORK/cifar10" --out results/examples
