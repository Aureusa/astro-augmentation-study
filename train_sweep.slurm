#!/bin/bash
#SBATCH --job-name=gzd5_fraction_sweep
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu-a100-80g
#SBATCH --output=slurm_output/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:a100:1

# Training-set-size sweep: SWEEP_EXPERIMENTS (experiments.py) x SEEDS x FRACTIONS, run through train.py.
# Runs are queued cheapest first (fraction-major, then experiment priority, then seed) and PARALLEL of them
# share the GPU. Every run resumes from its latest checkpoint and a finished run (DONE.json) is skipped, so
# if the 7 days run out, `sbatch train_sweep.slurm` again simply continues where it stopped.
#
# Several jobs can share the sweep: train.py skips a run whose log.log was written in the last 15 minutes
# (being trained by another job), and the queue is run a second time at the end to pick up runs that were
# skipped that way but have stopped since. REVERSE=1 works through the queue from the end, so a second job
# started next to a running one meets it only at the end, e.g.
#     FRACTIONS="0.2 0.5" REVERSE=1 sbatch train_sweep.slurm

set -u

module purge
module load ALICE/default
module load Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"   # override with VENV=/path/to/venv

cd "${SLURM_SUBMIT_DIR:-.}"                  # sbatch from the repository root
echo "## $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}"
nvidia-smi
export CUDA_VISIBLE_DEVICES=0

read -ra FRACTIONS <<< "${FRACTIONS:-0.01 0.05 0.2 0.5}"
SEEDS=(42 123 456 789 101112)
PARALLEL=${PARALLEL:-8}          # concurrent trainings on the one GPU (~6 GB each; 64 CPUs for data loading)
WORKERS=${WORKERS:-6}            # DataLoader workers per training
VAL_SIZE=${VAL_SIZE:-5000}       # fixed val subset for early stopping; final numbers use the full test split
EXPERIMENTS=($(python -c "from experiments import SWEEP_EXPERIMENTS; print(' '.join(SWEEP_EXPERIMENTS))"))

LOG_DIR="slurm_output/sweep_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
JOBS="$LOG_DIR/jobs.txt"
: > "$JOBS"
for f in "${FRACTIONS[@]}"; do
  for e in "${EXPERIMENTS[@]}"; do
    for s in "${SEEDS[@]}"; do
      echo "python train.py --experiment $e --seed $s --train-fraction $f --val-size $VAL_SIZE --num-workers $WORKERS >> $LOG_DIR/f${f}_${e}_${s}.out 2>&1; rc=\$?; echo \"\$(date '+%F %T') exit=\$rc f=$f $e $s\"" >> "$JOBS"
    done
  done
done
echo "## ${#EXPERIMENTS[@]} experiments x ${#SEEDS[@]} seeds x ${#FRACTIONS[@]} fractions = $(wc -l < "$JOBS") runs, $PARALLEL in parallel"
echo "## experiments: ${EXPERIMENTS[*]}"

# START_DELAY (s): wait before starting, e.g. for a job queued with --dependency right behind another sweep
# job, so that runs killed at its time limit count as stopped (log.log older than 15 min) and are resumed.
sleep "${START_DELAY:-0}"
[ "${REVERSE:-0}" = 1 ] && { tac "$JOBS" > "$JOBS.tmp" && mv "$JOBS.tmp" "$JOBS"; echo "## queue reversed"; }

for pass in 1 2; do
  echo "## $(date)  pass $pass"
  xargs -d '\n' -P "$PARALLEL" -I{} bash -c '{}' < "$JOBS"
done

echo "## $(date)  all queued runs returned"
echo "## finished runs per fraction:"
for f in "${FRACTIONS[@]}"; do
  echo "   frac $f: $(ls runs/sweep/frac_${f}/*/DONE.json 2>/dev/null | wc -l) / $(( ${#EXPERIMENTS[@]} * ${#SEEDS[@]} ))"
done
