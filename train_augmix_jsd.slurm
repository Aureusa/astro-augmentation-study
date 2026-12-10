#!/bin/bash
#SBATCH --job-name=gzd5_augmix_jsd
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu-a100-80g
#SBATCH --output=slurm_output/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=180G
#SBATCH --gres=gpu:a100:1

# AugMix with the Jensen-Shannon consistency loss (task/gz_decals_augmix.py), in both crop modalities, wt
# (on top of H/V flip + rotation + random crop) first, then rc (after a random crop); MODALITIES="wt" runs one.
# 25 runs per modality (5 seeds each): the standard preset at 1, 5, 20 and 50% with the sweep protocol of train_sweep.slurm (constant LR,
#      early stopping on a 5000-image val subset), and at 100% with the protocol of the old full-data runs
#      it is compared with (100-epoch warmup-cosine, patience 10, full val split).
# (experiments.py also registers weak / strong presets; they are not used in the paper and not queued here.)
# One A100 runs 4 of these trainings (the GPU, not the CPUs, is the limit: ~15-18 GB each), so the two
# modalities are best run as two jobs at 48 CPUs each, which fits the 96-CPU per-user limit. 180 GB lets the
# page cache hold the 98 GB of image zips; with 120 GB the 50%/100% runs re-read every image from NFS:
#     MODALITIES=wt sbatch train_augmix_jsd.slurm;  MODALITIES=rc sbatch train_augmix_jsd.slurm
# Continue after the 7-day limit with a chained copy:
#     MODALITIES=wt START_DELAY=1200 sbatch --dependency=afterany:<jobid> train_augmix_jsd.slurm
# Output in runs/augmix_jsd/. Each run sees 3 views per image (3x the GPU work and ~3x the memory of a plain
# run), so 4 runs share the GPU. Finished runs (DONE.json) are skipped and unfinished ones resume, so
# `sbatch train_augmix_jsd.slurm` again continues where it stopped.

set -u

module purge
module load ALICE/default
module load Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"   # override with VENV=/path/to/venv

cd "${SLURM_SUBMIT_DIR:-.}"                  # sbatch from the repository root
echo "## $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}"
nvidia-smi
export CUDA_VISIBLE_DEVICES=0

read -ra MODALITIES <<< "${MODALITIES:-wt rc}"   # wt: on top of H/V flip + rotation + random crop; rc: after a random crop
SWEEP_FRACTIONS=(0.01 0.05 0.2 0.5)
SEEDS=(42 123 456 789 101112)
PARALLEL=${PARALLEL:-4}          # concurrent trainings on the one GPU (~15 GB each with 3 views)
WORKERS=${WORKERS:-8}            # DataLoader workers per training (two AugMix views per image); 4 x 8 fits 48 CPUs
VAL_SIZE=${VAL_SIZE:-5000}
RUNS_ROOT=runs/augmix_jsd

LOG_DIR="slurm_output/augmix_jsd_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
JOBS="$LOG_DIR/jobs.txt"
: > "$JOBS"
queue() {   # queue <fraction> <experiment> <seed> <extra train.py args...>
  local f=$1 e=$2 s=$3; shift 3
  echo "python train.py --experiment $e --seed $s --train-fraction $f --runs-root $RUNS_ROOT --num-workers $WORKERS $* >> $LOG_DIR/f${f}_${e}_${s}.out 2>&1; rc=\$?; echo \"\$(date '+%F %T') exit=\$rc f=$f $e $s\"" >> "$JOBS"
}
# Runs are started in this order, for each modality in turn: 1, 5, 20, 50 and 100 per cent, 5 seeds each.
FULL_DATA_ARGS="--schedule cosine --cosine-epochs 100 --max-epochs 100"
for m in "${MODALITIES[@]}"; do
  for f in "${SWEEP_FRACTIONS[@]}"; do
    for s in "${SEEDS[@]}"; do queue "$f" "augmix_jsd_$m" "$s" --val-size "$VAL_SIZE"; done
  done
  for s in "${SEEDS[@]}"; do queue 1 "augmix_jsd_$m" "$s" $FULL_DATA_ARGS; done
done
echo "## $(wc -l < "$JOBS") runs, $PARALLEL in parallel"

# START_DELAY (s): wait before starting, for a job queued with --dependency right behind another one, so runs
# killed at its time limit count as stopped (train.py skips runs whose log.log changed in the last 15 min).
sleep "${START_DELAY:-0}"
# Two passes: the second picks up runs that pass 1 skipped as "being trained elsewhere" but have stopped since.
for pass in 1 2; do
  echo "## $(date)  pass $pass"
  xargs -d '\n' -P "$PARALLEL" -I{} bash -c '{}' < "$JOBS"
done

echo "## $(date)  all queued runs returned"
for f in "${SWEEP_FRACTIONS[@]}" 1; do
  echo "   frac $f: $(ls $RUNS_ROOT/frac_${f}/*/DONE.json 2>/dev/null | wc -l) finished"
done
