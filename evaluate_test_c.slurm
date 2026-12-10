#!/bin/bash
#SBATCH --job-name=gzd5_eval_test_c
#SBATCH --partition=gpu-mig-40g
#SBATCH --time=1-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_output/%x_%j.out

# Every trained model on the Test-C set, through evaluate.py: the full-data runs (runs/), every finished
# AugMix + Jensen-Shannon run (runs/augmix_jsd/frac_*/) and every
# finished sweep run (runs/sweep/frac_*/). Writes <run>/TEST-C.json next to the untouched TEST.json /
# DONE.json, and results/tables/all_runs_test-C.csv. Test-C is decoded once and held in memory (--cache),
# so each checkpoint costs only its forward pass. Finished runs are skipped: resubmit to add sweep runs
# that finish later. With RUN_NOTEBOOKS=1 it then reruns augmentation_results.ipynb and paper_figures.ipynb.

set -u
module purge
module load ALICE/default
module load Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"   # override with VENV=/path/to/venv

cd "${SLURM_SUBMIT_DIR:-.}"                  # sbatch from the repository root
DATA_DIR="${GZD5_DATA_DIR:-$HOME/project_data/aa_gz_decals}"
TEST_C="${TEST_C_DIR:-$DATA_DIR/test_c}"
echo "## $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}  Test-C: $TEST_C"
nvidia-smi
[ -f "$TEST_C/manifest.json" ] || { echo "no Test-C set in $TEST_C (manifest.json missing)"; exit 1; }

WORKERS="$(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))"

# Gate: the in-memory cache must not change results. One old run and one sweep run are evaluated on the
# CLEAN test set twice on this GPU, from disk and with --cache; the two must agree. The difference from the
# recorded TEST.json / DONE.json (other GPUs, other batch sizes, bf16) is printed for information.
CHK=(--runs-root runs runs/sweep/frac_0.01 --only walmsley_transforms_42 --splits test --test-root "$DATA_DIR"
     --num-workers "$WORKERS" --table "slurm_output/chk_${SLURM_JOB_ID:-local}.csv")
python evaluate.py "${CHK[@]}" --tag=_chk_disk
python evaluate.py "${CHK[@]}" --tag=_chk_cache --cache
python - <<'PY' || { echo "## gate FAILED: not evaluating Test-C"; exit 1; }
import json
ok = True
for d, ref in (("runs/walmsley_transforms_42", "TEST.json"), ("runs/sweep/frac_0.01/walmsley_transforms_42", "DONE.json")):
    disk, cache, rec = (json.load(open(f"{d}/{f}"))["test"] for f in ("TEST_chk_disk.json", "TEST_chk_cache.json", ref))
    diff = max(abs(disk[k] - cache[k]) for k in disk)
    print(f"gate: {d}: disk {disk['total_loss']:.6f}, cache {cache['total_loss']:.6f} (max |diff| {diff:.1e}); "
          f"recorded {rec['total_loss']:.6f} ({ref}, other hardware)")
    ok &= diff < 1e-3
raise SystemExit(0 if ok else 1)
PY
rm -f runs/walmsley_transforms_42/TEST_chk_*.json runs/sweep/frac_0.01/walmsley_transforms_42/TEST_chk_*.json \
      "slurm_output/chk_${SLURM_JOB_ID:-local}.csv"

python evaluate.py --runs-root runs runs/sweep/frac_* runs/augmix_jsd/frac_* --splits test --test-root "$TEST_C" --tag=-C --cache \
    --num-workers "$WORKERS" --batch-size 256 --table results/tables/all_runs_test-C.csv
rc=$?
echo "## $(date) evaluation done (exit $rc)"

# RUN_NOTEBOOKS=1: then refresh the analysis and the paper figures with the new results
if [ "${RUN_NOTEBOOKS:-0}" = 1 ]; then
  export MPLBACKEND=module://matplotlib_inline.backend_inline
  for nb in augmentation_results.ipynb paper_figures.ipynb; do
    echo "## $(date) running $nb"
    log="slurm_output/nb_${SLURM_JOB_ID:-local}_${nb%.ipynb}.log"
    python run_notebook.py "notebooks/$nb" > "$log" 2>&1 || rc=1
    grep -E "^done:|ERROR|C1: |not shown yet|finished sweep runs|sweep runs:|^ +[0-9]+%:" "$log"
  done
fi
echo "## $(date) done (exit $rc)"
exit $rc
