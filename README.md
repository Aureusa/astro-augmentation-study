# A Systematic Study of Data Augmentations for Astronomical Computer Vision

Code for the paper *A Systematic Study of Data Augmentations for Astronomical Computer Vision*
(P. I. Penchev Et. al., , MNRAS, in preparation). Everything needed to reproduce its results,
figures and tables is in this repository.

Astronomical deep learning usually restricts data augmentation to "physics-preserving" transformations:
flips, rotations and crops. Natural-image computer vision instead trains with strong photometric and mixing policies that deliberately produce unrealistic images. The paper tests whether those policies help galaxy morphology classification on Galaxy Zoo DECaLS (GZD-5), across training-set sizes, and whether they make the models more robust to realistic observational corruptions.

**The experiment.** An EfficientNet-B0 is trained on the GZD-5 volunteer vote counts with the
Dirichlet-multinomial loss of Walmsley et al. (2022, hereafter W22), and scored on the ten GZD-5 questions. The paper compares 15 configurations:

- **Reference configurations:** the centre crop without augmentation (`baseline_B`), a random crop
  (`baseline_rc`), and the symmetry pipeline of W22, H/V flip + rotation + random crop
  (`walmsley_transforms`);
- **Augmentation policies:** RandAugment, AutoAugment, TrivialAugment, AugMix, CutMix and MixUp, each stacked
  on top of the symmetry pipeline (`<policy>_wt`) and after the random crop alone (`<policy>_rc`).

Each configuration is trained on 1, 5, 20, 50 and 100% of the training split, with 5 seeds: 375 networks.
Every model is evaluated on the clean test split and on **Test-C**, a frozen corrupted copy of the test split
(see [testc/README.md](testc/README.md)). An appendix adds AugMix with its Jensen-Shannon consistency loss
(`augmix_jsd_wt`, `augmix_jsd_rc`; 50 more networks).

The training framework (models, tasks, transforms, trainer) is
[optastra](https://github.com/Aureusa/optastra). This repository contains what is specific to the study.

## Repository layout

```
train.py                  single entrypoint for every training run (one run = experiment x seed x fraction)
experiments.py            registry: experiment name -> train/val transforms, batch transforms, task
evaluate.py               evaluate the best checkpoints of finished runs on the test split or on Test-C
make_splits.py            the fixed 80/10/10 train/val/test split
make_test_c.py            build the frozen Test-C benchmark once, offline
testc_artifact_check.py   per-galaxy clean / Test-C predictions, and how often corrupted images flip to `artifact`
run_notebook.py           execute a notebook top to bottom on a fresh kernel (used by the Slurm scripts)
data/                     DECaLSDataset (reads the PNGs straight from the zip archives), collate functions
task/                     GZD-5 decision tree, Dirichlet-multinomial task, AugMix + Jensen-Shannon task
transforms/               W22 transforms, CutMix/MixUp on vote counts, policy presets, AugMix views
model/                    EfficientNet-B0 built with optastra
testc/                    Test-C corruptions (design, parameters and limitations in testc/README.md)
tests/                    pytest unit tests (loss functions, Test-C corruptions)
*.slurm                   the Slurm jobs that produced the paper's results (see "Reproducing the paper")

notebooks/                analysis and figures (each first moves to the repository root):
  augmentation_results.ipynb  aggregates every run, statistics (writes results/tables/)
  paper_figures.ipynb         the paper's figures and appendix tables (reads results/tables/)
  dataset_overview.ipynb      split sizes, and how representative the training subsets are
  test_c_corruptions.ipynb    every Test-C corruption at every severity; quantisation check
```

Outputs go to `runs/` (checkpoints and logs), `results/` (tables, figures, predictions) and `slurm_output/`.
None of these are under version control.

## Setup

### 1. Environment

Python >= 3.10 and PyTorch >= 2.1. Training needs a GPU; on a cluster, install inside a job or an interactive
session, not on a login node. astro_augment imports optastra, so install it first, at the commit used for the
paper:

```bash
python -m venv ~/.envs/astro_augment
source ~/.envs/astro_augment/bin/activate

git clone https://github.com/Aureusa/optastra.git
git -C optastra checkout 23305c0            # the optastra version used for the paper
pip install -e optastra

git clone https://github.com/Aureusa/astro-augmentation-study.git
cd astro-augmentation-study
pip install -r requirements.txt
pytest                                      # unit tests, CPU only, no data needed
python train.py --list                      # every registered experiment
```

### 2. Data

Download the Galaxy Zoo DECaLS release of W22 from Zenodo
([doi:10.5281/zenodo.4573248](https://doi.org/10.5281/zenodo.4573248)): the GZD-5 volunteer table and the
four DR5 PNG zip archives (~98 GB). Put them in one directory:

```
$GZD5_DATA_DIR/
    gz_decals_volunteers_5.parquet      # the volunteer table (convert the released CSV with pandas)
    gz_decals_dr5_png_part1.zip ... gz_decals_dr5_png_part4.zip
```

The PNGs are read directly from the zip archives; they do not need to be extracted.

```bash
export GZD5_DATA_DIR=/path/to/gz_decals     # default: ~/project_data/aa_gz_decals
python make_splits.py                       # -> decals_split_{train,val,test}.parquet in $GZD5_DATA_DIR
```

The split keeps the 249,581 galaxies with at least 3 votes on the first question and divides them
80/10/10 (199,664 / 24,958 / 24,959), stratified by the majority answer to the first question and seeded, so
it is identical on every machine. `python make_splits.py --check` compares it with existing split files.

## Reproducing the paper

The steps below run in this order. Every job is resumable: finished runs (`DONE.json`) are skipped and
unfinished ones continue from their latest checkpoint, so a job that hits its time limit is simply submitted
again. Submit everything from the repository root.

The Slurm scripts were written for the ALICE cluster (Leiden): they load ALICE modules and activate
`~/.envs/astro_augment`. On another cluster, edit the `module load` and `#SBATCH` lines, and set
`VENV=/path/to/venv`. The commands inside each script also run without Slurm.

### Step 1: build Test-C

```bash
mkdir -p slurm_output
sbatch make_test_c.slurm          # CPU only -> $GZD5_DATA_DIR/test_c (~8 GB)
```

Each test galaxy receives 1-5 random corruptions (extra sky noise, PSF broadening, sky-background residual, foreground star, satellite trail), each at one of three severities. The set is seeded, built once and never overwritten. Details: [testc/README.md](testc/README.md).

### Step 2: train the training-set-size sweep (1, 5, 20 and 50%)

```bash
sbatch train_sweep.slurm          # 15 configurations x 5 seeds x 4 fractions = 300 runs
```

Runs go to `runs/sweep/frac_<f>/<experiment>_<seed>/`. Protocol: constant learning rate after a short warmup, early stopping (patience 10) on a fixed 5000-galaxy validation subset, then evaluation of the best checkpoint on the full test split (`DONE.json`). Training subsets are fixed (`--subset-seed 0`), nested across fractions, and the same for every configuration and seed; the seeds change the initialisation and the random draws during training. Eight runs share one A100 by default (`PARALLEL`); `FRACTIONS="0.2 0.5"` restricts a job to some fractions.

### Step 3: train on the full training set (100%)

```bash
sbatch train_full_data.slurm      # 15 configurations x 5 seeds = 75 runs
```

Runs go to `runs/<experiment>_<seed>/`. Protocol: 100-epoch warmup-cosine schedule, evaluation on the full validation split every epoch, patience 10. At the end, the job evaluates the best checkpoints on the clean test split (`TEST.json`) and on Test-C (`TEST-C.json`).

### Step 4 (appendix): AugMix with the Jensen-Shannon loss

```bash
MODALITIES=wt sbatch train_augmix_jsd.slurm
MODALITIES=rc sbatch train_augmix_jsd.slurm    # 2 x 25 runs, in runs/augmix_jsd/frac_<f>/
```

The same five fractions and protocols as steps 2 and 3, with three views per image (about 3 times the GPU
cost of a plain run).

### Step 5: evaluate every model on Test-C

```bash
sbatch evaluate_test_c.slurm      # -> <run>/TEST-C.json and results/tables/all_runs_test-C.csv
```

This evaluates every finished run of steps 2-4 on Test-C, holding Test-C in memory. It first checks, on the
clean test split, that the in-memory path gives the same results as reading from disk.

### Step 6: per-galaxy predictions and the `artifact` analysis

```bash
sbatch predict_testc.slurm                                      # -> results/testc_predictions/
python testc_artifact_check.py --analyse-only --fractions 0.01 1.0
```

The first command saves per-galaxy clean and Test-C predictions of every configuration at 1 and 100%, which the per-corruption figure and table need. The second writes the appendix table on answers that switch to `artifact` (`results/tables/testc_artifact_flips.tex`).

### Step 7: tables and figures

Run the notebooks in this order, in Jupyter or with `python run_notebook.py notebooks/<name>.ipynb`:

1. `notebooks/augmentation_results.ipynb`: reads every run and writes the aggregated tables to `results/tables/`;
2. `notebooks/paper_figures.ipynb`: writes the paper's figures to `results/figures/paper/` and the appendix tables to `results/tables/`;
3. `notebooks/dataset_overview.ipynb` and `notebooks/test_c_corruptions.ipynb`: the numbers on the splits, the training subsets and Test-C quoted in the data section.

### Where each result comes from

| In the paper | Produced by | Output |
|---|---|---|
| Example images under every augmentation | `paper_figures.ipynb` | `fig1_augmentations` |
| Test-C examples | `paper_figures.ipynb` | `fig_testc_examples` |
| Accuracy against training-set size; difference from the symmetry pipeline | `paper_figures.ipynb` | `fig4b_sweep_absolute`, `fig4_sweep_delta` |
| Differences with significance (Welch $t$-test, Holm) | `paper_figures.ipynb` | `sweep_delta_accuracy.tex` |
| Test-C accuracy; accuracy lost on Test-C | `paper_figures.ipynb` | `fig6b_testc_absolute`, `fig7_testc_robustness` |
| Accuracy lost per corruption family | `paper_figures.ipynb` (needs step 6) | `fig8_testc_by_corruption`, `testc_loss_by_corruption.tex` |
| Per-question analysis at 1% (appendix) | `paper_figures.ipynb` | `low_label_per_question.tex` |
| AugMix with and without the JS loss (appendix) | `paper_figures.ipynb` | `augmix_jsd_comparison.tex` |
| Answers switching to `artifact` (appendix) | `testc_artifact_check.py` | `testc_artifact_flips.tex` |
| Split sizes and subset representativeness | `dataset_overview.ipynb` | `results/tables/dataset/` |
| Test-C quantisation against sky noise | `test_c_corruptions.ipynb` | printed in the notebook |

Figures are in `results/figures/paper/` (PDF and PNG), tables in `results/tables/`.

### Notes

- **Numerical reproducibility.** Runs use bf16 mixed precision and non-deterministic GPU kernels, so a rerun gives slightly different numbers for each seed. Means over the five seeds, and the conclusions, are stable.
- **Other registered experiments.** `experiments.py` also registers configurations that are not in the paper (weak and strong policy presets, grey-scale and older baselines). The Slurm scripts above queue only those of the paper.

## Citation

If you use this code, please cite:

- P. I. Penchev Et al., *A Systematic Study of Data Augmentations for Astronomical Computer Vision*,
  MNRAS (in preparation);
