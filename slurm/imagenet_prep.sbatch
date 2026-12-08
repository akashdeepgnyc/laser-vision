#!/bin/bash
#SBATCH --job-name=lv-inprep
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# CPU only: download ImageNet-1k validation (50,000 images, needs the HF token + accepted terms)
# and decode it once into the ViT-B/16 preprocessing (uint8 arrays + select/report halves).
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"
export PYTHONUNBUFFERED=1
test -s "$HF_HOME/token" || { echo "no Hugging Face token at $HF_HOME/token"; exit 1; }
V="$WORK/data/imagenet/val"
[ "$(ls "$V" 2>/dev/null | wc -l)" -ge 1000 ] || incontainer python scripts/get_imagenet_val.py --out "$V"
incontainer python scripts/prep_images.py --src "$V" --model vit_b16 --out "$WORK/prepared/imagenet_val" --workers 22
ls -lh "$WORK/prepared/imagenet_val"/*
echo INPREP_OK
