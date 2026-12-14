#!/bin/bash
#SBATCH --job-name=lv-lorahi
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
# Seeds for the CIFAR-100-LT update-size results, all on the same hardware:
#   full fine-tune, pull-to-pretrained g=10, LoRA rank 4 / 16 / 64 (alpha = 2 x rank), seeds 0-2,
#   then shrink x logit adjustment with the tau grid extended to 4 (the old grid stopped at 2.5).
# Set LORA_LR / FULL_LR to the learning rates used on the Mac. Resumable: finished runs are skipped.
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"; cd "$REPO"; mkdir -p results
export PYTHONUNBUFFERED=1
: "${FULL_LR:?set FULL_LR}"; : "${LORA_LR:?set LORA_LR}"; SEEDS="${SEEDS:-0 1 2}"
nvidia-smi --query-gpu=name --format=csv
declare -A CFG=( [full]="--lr $FULL_LR" [dp10]="--lr $FULL_LR --decay-to-pretrained 10"
                 [lora4]="--lr $LORA_LR --lora 4" [lora16]="--lr $LORA_LR --lora 16" [lora64]="--lr $LORA_LR --lora 64" )
for S in $SEEDS; do for T in lora4 lora16 lora64; do
  D="$WORK/lt/${T}_lr${LORA_LR}_s$S"
  test -s "$D/model.pt" || incontainer python scripts/finetune_lt.py --data-root "$WORK/cifar100" --seed $S --batch 32 ${CFG[$T]} --out "$D"
  test -s "results/lt_${T}_lr${LORA_LR}_s$S.csv" || incontainer python scripts/interpolate.py --dir "$D" \
      --scales 0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 --taus 0,0.5,1,1.5,2,2.5,3,3.5,4 --out "results/lt_${T}_lr${LORA_LR}_s$S.csv" \
      | tee "results/log_lt_${T}_lr${LORA_LR}_s$S.txt"
done; done
echo LTSEEDS_OK
