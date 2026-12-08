#!/bin/bash
#SBATCH --job-name=lv-c10n
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Staff-suggested denoising test: fine-tune ViT-B/16 on CIFAR-10N "worse" labels (~40% wrong),
# then check whether LASER / cutting dW / shrinking flips MEMORIZED noisy labels back to the true label.
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
D="$WORK/cifar10n_vitb16"
test -s "$D/model.pt" || incontainer python scripts/finetune_lt.py --dataset cifar10n --noise worse \
    --data-root "$WORK/cifar10" --epochs 10 --batch 64 --save-every 2 --out "$D"
incontainer python scripts/noisy_flip.py --dir "$D" --data-root "$WORK/cifar10" --out results/noisy_flip
echo "C10N_OK"
