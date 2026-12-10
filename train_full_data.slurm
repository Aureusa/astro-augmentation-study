#!/bin/bash
#SBATCH --job-name=gzd5_full_data
#SBATCH --partition=gpu-mig-40g
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_output/%x_%j.out

# Full-data runs with the protocol of the original full-data runs (100-epoch warmup-cosine, evaluation on
# the full validation split every epoch, patience 10), written to runs/<experiment>_<seed> next to them.
# Then the best checkpoints are evaluated on the clean test split (TEST.json, read by the analysis notebook)
# and on Test-C (TEST-C.json). Rerunning resumes unfinished runs and skips finished ones.
# Default: every configuration of the paper (SWEEP_EXPERIMENTS in experiments.py, 15 x 5 seeds = 75 runs).
#     EXPERIMENTS="baseline_rc" sbatch train_full_data.slurm          (only these)

set -u
module purge
module load ALICE/default
module load Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"   # override with VENV=/path/to/venv

cd "${SLURM_SUBMIT_DIR:-.}"                  # sbatch from the repository root
echo "## $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}"
nvidia-smi

read -ra EXPS <<< "${EXPERIMENTS:-$(python -c "from experiments import SWEEP_EXPERIMENTS; print(' '.join(SWEEP_EXPERIMENTS))")}"
SEEDS=(42 123 456 789 101112)
PARALLEL=${PARALLEL:-5}          # ~7 GB of GPU memory each
WORKERS=${WORKERS:-5}
DATA_DIR="${GZD5_DATA_DIR:-$HOME/project_data/aa_gz_decals}"
LOG_DIR="slurm_output/full_data_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
JOBS="$LOG_DIR/jobs.txt"
: > "$JOBS"
RUNS=()
for e in "${EXPS[@]}"; do
  for s in "${SEEDS[@]}"; do
    RUNS+=("${e}_${s}")
    echo "python train.py --experiment $e --seed $s --train-fraction 1 --output-dir runs/${e}_${s} --schedule cosine --cosine-epochs 100 --max-epochs 100 --num-workers $WORKERS >> $LOG_DIR/${e}_${s}.out 2>&1; rc=\$?; echo \"\$(date '+%F %T') exit=\$rc $e $s\"" >> "$JOBS"
  done
done
echo "## $(wc -l < "$JOBS") runs, $PARALLEL in parallel: ${RUNS[*]}"
xargs -d '\n' -P "$PARALLEL" -I{} bash -c '{}' < "$JOBS"

echo "## $(date)  training returned; evaluating the best checkpoints"
python evaluate.py --only "${RUNS[@]}" --splits test --num-workers 30 --table "slurm_output/full_data_${SLURM_JOB_ID:-local}_test.csv"
python evaluate.py --only "${RUNS[@]}" --splits test --test-root "$DATA_DIR/test_c" --tag=-C --cache --num-workers 30 \
    --table "slurm_output/full_data_${SLURM_JOB_ID:-local}_test-C.csv"
echo "## $(date) done"
