#!/bin/bash
#SBATCH --job-name=lv-infull
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
# Staff suggestions on the FULL ImageNet validation set (25,000 select + 25,000 report images):
#  1. every ViT-B/16 matrix x rho {0.5,0.2,0.1,0.05,0.01} x {top (LASER), shrink (same-size control)}, both halves
#  2. random-subspace control with 5 seeds at rho {0.1, 0.01}, both halves
#  3. temperature control (one softmax temperature fitted on select)
#  4. fc2 / fc1 zero- vs mean-ablation of the top-k directions
# Resumable: resubmitting skips finished sweep rows.
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
D="$WORK/prepared/imagenet_val/s224_c0.9_bicubic"; R="$WORK/results/imagenet_full"; mkdir -p "$R"
for SPLIT in select report; do
  incontainer python scripts/sweep.py --model vit_b16 --data "$D" --split $SPLIT --cache-gb 14 \
      --rhos 0.5,0.2,0.1,0.05,0.01 --modes top,shrink --out "$R/sweep_$SPLIT.jsonl"
  for S in 0 1 2 3 4; do
    incontainer python scripts/sweep.py --model vit_b16 --data "$D" --split $SPLIT --cache-gb 14 \
        --rhos 0.1,0.01 --modes random --seed $S --out "$R/random_s${S}_$SPLIT.jsonl"
  done
done
incontainer python scripts/temperature.py --model vit_b16 --data "$D" --split select --results "$R/sweep_select.jsonl" \
    | tee "$R/temperature.txt"
incontainer python scripts/mean_ablate.py --model vit_b16 --data "$D" --out "$R/mean_ablate"
echo INFULL_OK
