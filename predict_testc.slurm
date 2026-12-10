#!/bin/bash
#SBATCH --job-name=gzd5_testc_preds
#SBATCH --partition=gpu-mig-40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_output/%x_%j.out
#
# Per-galaxy clean / Test-C predictions for the per-corruption table (paper_figures.ipynb,
# testc_loss_by_corruption.tex), then rerun the notebook. Runs already saved are skipped and
# unfinished runs (no DONE.json) are left for a later call, so this job can be resubmitted any time:
#   sbatch predict_testc.slurm
#   sbatch --dependency=afterany:<eval job> predict_testc.slurm
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module purge
module load ALICE/default Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"

EXPERIMENTS="${EXPERIMENTS:-walmsley_transforms baseline_rc baseline_B \
  rand_augment_all_ops_wt auto_augment_wt trivial_augment_wt augmix_wt cutmix_wt mixup_wt \
  rand_augment_all_ops_rc auto_augment_rc trivial_augment_rc augmix_rc cutmix_rc mixup_rc \
  augmix_jsd_wt augmix_jsd_rc}"
FRACTIONS="${FRACTIONS:-0.01 1.0}"

python testc_artifact_check.py --predict-only --num-workers 22 --experiments $EXPERIMENTS --fractions $FRACTIONS
rc=$?
export MPLBACKEND=module://matplotlib_inline.backend_inline
python run_notebook.py notebooks/paper_figures.ipynb > slurm_output/paper_figures_${SLURM_JOB_ID:-local}.log 2>&1 || rc=1
tail -3 slurm_output/paper_figures_${SLURM_JOB_ID:-local}.log
echo "exit $rc"
exit $rc
