#!/bin/bash
#SBATCH --job-name=lv-tasks
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
source "$HOME/laser-vision/slurm/env.sh"; cd "$REPO"; mkdir -p results
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
test -s results/habit_gptj.json || incontainer python scripts/llm_habit.py --model EleutherAI/gpt-j-6b --target layers.27.mlp_in --rho 0.01 --out results/habit_gptj
test -s results/habit_pythia14b.json || incontainer python scripts/llm_habit.py --model EleutherAI/pythia-1.4b --target layers.23.mlp_in --rho 0.1 --out results/habit_pythia14b
declare -A PAPER=( [fever]=layers.24.mlp_in:0.01 [bios_prof]=layers.18.mlp_in:0.01 [bios_gender]=layers.14.mlp_in:0.01 )
for T in fever bios_prof bios_gender; do
  O="results/tasks_gptj_$T"
  test -s "$O.json" || incontainer python scripts/llm_tasks.py --model EleutherAI/gpt-j-6b --task $T --paper-edit ${PAPER[$T]} \
      --data-dir "$WORK/data" --batch 32 --out "$O"
done
echo TASKS_ALL_OK
