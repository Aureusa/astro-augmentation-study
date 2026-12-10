#!/bin/bash
#SBATCH --job-name=gzd5_make_test_c
#SBATCH --partition=cpu-zen4
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=slurm_output/%x_%j.out

# Builds the frozen Test-C set once (testc/README.md): one corrupted copy of the test split (each galaxy 1-5
# random corruptions at random severities), ~8 GB, in $GZD5_DATA_DIR/test_c. make_test_c.py refuses to
# write over an existing Test-C set (manifest.json).

set -u
module purge
module load ALICE/default
module load Python/3.12.3-GCCcore-13.3.0
source "${VENV:-$HOME/.envs/astro_augment}/bin/activate"   # override with VENV=/path/to/venv

cd "${SLURM_SUBMIT_DIR:-.}"                  # sbatch from the repository root
DATA_DIR="${GZD5_DATA_DIR:-$HOME/project_data/aa_gz_decals}"
OUT="${TEST_C_DIR:-$DATA_DIR/test_c}"
echo "## $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}  -> $OUT"
df -h "$DATA_DIR" | tail -1

python make_test_c.py --data-dir "$DATA_DIR" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"
rc=$?
echo "## $(date) done (exit $rc)"; du -sh "$OUT" 2>/dev/null
exit $rc
