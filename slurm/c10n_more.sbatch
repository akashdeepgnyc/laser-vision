#!/bin/bash
#SBATCH --job-name=lv-c10n2
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# CIFAR-10N robustness: two more seeds on "worse" labels (40% wrong) and one run on "aggre" labels (9% wrong).
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"; cd "$REPO"; mkdir -p results
export PYTHONUNBUFFERED=1
for RUN in "worse 1" "worse 2" "aggre 0"; do
  set -- $RUN; N=$1; S=$2; D="$WORK/cifar10n_vitb16_${N}_s$S"
  test -s "$D/model.pt" || incontainer python scripts/finetune_lt.py --dataset cifar10n --noise $N --seed $S \
      --data-root "$WORK/cifar10" --epochs 10 --batch 64 --save-every 2 --out "$D"
  test -s "results/noisy_flip_${N}_s${S}_summary.json" || incontainer python scripts/noisy_flip.py --dir "$D" \
      --data-root "$WORK/cifar10" --out "results/noisy_flip_${N}_s$S" | tee "results/log_noisy_flip_${N}_s$S.txt"
done
echo C10N2_OK
