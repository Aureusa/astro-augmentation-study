# Test-C: a corrupted copy of the GZ DECaLS test split

Test-C measures how robust a morphology classifier is to observing and imaging effects. It is one
corrupted copy of the held-out test split, generated **once, offline** by `make_test_c.py` and then frozen.
This file records what was implemented, the assumptions
behind it, and its limitations.

**The images are image-space approximations, not detector simulations.** Only the released 8-bit RGB PNGs
are available, not per-band coadds with inverse-variance maps or PSF models. Every corruption therefore:

1. maps the PNG back to approximately linear g, r, z flux with an assumed display model;
2. applies the effect there;
3. renders the result again with the same model.

## Code

Everything lives in `testc/` and `make_test_c.py`. optastra is not modified; `testc/transforms.py` only
subclasses its `Transform`, so a corruption can also be used inside a normal pipeline.

| file | content |
|---|---|
| `testc/rendering.py` | display model of the PNGs and its inverse (linearisation) |
| `testc/context.py` | per-image calibration: sky level and noise, pixel scale, half-light radius, galaxy flux |
| `testc/corruptions.py` | the five families; `Compose`, `RandomApply`, `OneOf`, `SomeOf`, `RandomCombination` (the Test-C recipe) |
| `testc/api.py` | `corrupt(image, spec, seed)`, spec strings, `derive_seed` |
| `testc/benchmark.py` | writes the frozen Test-C set |
| `testc/transforms.py` | optional optastra `Transform` adapter (`test_c_corrupt`) |
| `testc/synthetic.py` | synthetic galaxies, for the tests |
| `make_test_c.py` | command-line builder |
| `notebooks/test_c_corruptions.ipynb` | every corruption at every severity, sampling, composition, reproducibility |
| `tests/test_testc.py` | unit tests |

## Building and using it

Test-C is **one** corrupted copy of the test split. Every galaxy is corrupted with the `random` recipe
(`RandomCombination`):

- a random number of distinct families, uniform from 1 to all 5, so one galaxy gets a single corruption
  and another gets all of them;
- each family at a severity drawn uniformly from mild, moderate and severe;
- applied in physical order;
- noise and PSF restricted to one random band 30% of the time.

```bash
python make_test_c.py --estimate --workers 32       # time / disk estimate, writes nothing
sbatch make_test_c.slurm                            # the full set -> $GZD5_DATA_DIR/test_c
python make_test_c.py --out /tmp/tc --n-galaxies 50 # pilot
```

The builder refuses to write into a directory that already holds a Test-C set (`manifest.json`). Output:

```
<out>/gz_decals_dr5_png_part{1-4}.zip   corrupted 424x424 PNGs, same entry names as the originals
<out>/corruptions.parquet               one row per (galaxy, applied corruption)
<out>/manifest.json                     spec, base seed, code hash, counts per family/severity, assumptions
```

**Cost**, measured: about 0.45 s per galaxy on one core, so about 0.1 h on 32 cores for the 24,959 test
galaxies, and **about 8 GB**, the same size as the clean test images.

**Evaluation** reuses `evaluate.py`. It points the test split at Test-C, keeping the original parquet and
labels, and writes `<run>/TEST-C.json` next to the untouched `<run>/TEST.json`, plus
`results/tables/old_runs_test-C.csv`:

```bash
python evaluate.py --splits test --test-root $GZD5_DATA_DIR/test_c --tag -C
sbatch evaluate_test_c.slurm      # the 70 full-data runs of the paper, ~8 h on one T4
```

Results per family or severity come from grouping the per-galaxy predictions on `corruptions.parquet`.
Each galaxy also has a clean counterpart, so paired per-galaxy comparisons are possible.

To corrupt a single image directly:

```python
from testc import corrupt, SkyNoise, Compose, StarInjection
image_c, records = corrupt(image, "random", seed=123, petro_th50=4.2)               # the Test-C recipe
image_c, records = corrupt(image, "trail:severe", seed=123, petro_th50=4.2)         # one family
image_c, records = corrupt(image, Compose([StarInjection("mild"), SkyNoise("severe", bands="z")]), seed=1)
```

The input `image` is a (3, H, W) RGB array, uint8 or float in [0, 1], as numpy or torch. The output has the
same shape, dtype and type.

## Recorded metadata

`corruptions.parquet` has one row per galaxy and applied corruption. Every galaxy has at least one row.

| column | meaning |
|---|---|
| `test_id` | row of the test split (the `DECaLSDataset` index) |
| `iauname` | galaxy identifier |
| `n_corruptions` | how many corruptions this galaxy received (1-5) |
| `corruption` | the family (`noise`, `psf`, `background`, `star` or `trail`) |
| `severity` | the preset used |
| `params` | JSON: every drawn parameter and the derived ones (pixels, fluxes, magnitudes) |
| `seed` | the image's seed: `derive_seed(base_seed, iauname)` (SHA-256; independent of order and workers) |
| `bands_affected` | the bands the corruption changed |
| `overlap_target` | stars and trails: whether the source lies within 2 r50 of the target; empty for global effects |
| `source_type` | always `image-space approximation (linearised 8-bit RGB)` |
| `source_release` | the input data release |
| `label_reviewed` | always False: no label was re-checked |
| `pipeline_version` | hash of the `testc` source code |

Every image can be regenerated exactly from its seed. `corrupt` never sees labels, and the builder never
reads or writes them.

## Representation and calibration

**Display model** (`testc/rendering.py`). We assume the `dr2_style_rgb` rendering used for GZ DECaLS:

- divide each band's flux by its scale: g 0.008, r 0.014, z 0.019 nanomaggies;
- apply `asinh`;
- map the range [asinh(−0.5), asinh(300)] to [0, 1] and clip;
- assign (R, G, B) = (z, r, g).

These parameters were **not** taken from the original pipeline code. They are consistent with the data: a
pilot on 60 test images measured a sky grey level of 16.5–17/255 against a predicted 17.8/255, and about
3% of pixels clipped to black, which matches sky noise of 0.28 sitting 0.5 above the black point.

The inverse is exact for unclipped pixels: pixels a corruption leaves unchanged come back identical, and
the tests check this. Its limitations:

- pixels clipped to 0 or 255 cannot be recovered;
- any colour desaturation in the original rendering is not inverted;
- 8-bit quantisation remains.

**Pixel scale** (`testc/context.py`). The cutouts are resampled per galaxy. In the pilot, the measured
half-light radius was about 25 px whenever `petro_th50` ≳ 3″, so we assume
`pixscale = max(0.04 × petro_th50, 0.1)` arcsec/px. The 0.1″ floor is estimated, not known.

**Sky noise and level.** These are measured robustly on a border frame 10% of the image wide. This assumes
the border is mostly blank sky, which is false for galaxies that fill the cutout.

**Noise correlation.** The added noise is correlated over one native 0.262″ pixel. In the notebook, its
lag-1 and lag-3 autocorrelation (0.80–0.85 and 0.16–0.26) match the real blank sky (0.81–0.87 and 0.11–0.35).

## The corruptions

The parameter ranges for each severity are in the class `PRESETS` and printed as tables in the notebook.
One value per parameter is drawn for each image.

| family | models | main parameters (mild / moderate / severe) | main assumptions and caveats |
|---|---|---|---|
| `noise` (`SkyNoise`) | shallower imaging | total sky noise = 1.3–1.6 / 1.8–2.2 / 2.7–3.3 × measured, i.e. exposure ≈ 0.4–0.6 / 0.25 / 0.1 × | Gaussian, independent per band, correlated over a native pixel. Sky-dominated: the galaxy's own photon noise is not raised. |
| `psf` (`PSFBlur`) | worse seeing | extra Gaussian FWHM 0.3–0.6 / 0.7–1.1 / 1.2–1.8″, ±10% per band | A Gaussian, not a DECam PSF model. Lost sky noise is restored. Typical seeing assumed to be 1.3″ (only used for the recorded effective FWHM). |
| `background` (`SkyResidual`) | sky-subtraction residuals | smooth plane / large-scale field, peak 0.3–0.6 / 0.8–1.2 / 1.6–2.4 × sky noise, either sign | Not calibrated against real residual maps. |
| `star` (`StarInjection`) | foreground star | r-flux 0.05–0.2 / 0.2–0.6 / 0.6–2 × galaxy; separation 4–8 / 2–4 / 0.3–1.5 r50 | Analytic Moffat (FWHM 1.0–1.6″, β 2.5–3.5), approximate stellar-locus colours. No spikes, bleed trails or saturation model. Severe stars overlap the target. |
| `trail` (`SatelliteTrail`) | satellite / aircraft trail | peak 2–5 / 5–15 / 15–40 × sky noise; offset 3–6 / 1–3 / 0–1 r50 | One band by default (one exposure, one filter). FWHM 1–3″, slow brightness modulation. Coadds usually mask trails, so these model residuals. Amplitudes are not calibrated. |

Band-specific variants work by passing `bands="z"`, `"one"` or `"all"`. Compositions apply the effects in
physical order: sources (star, trail), then PSF, then background, then noise.

## Not implemented, and why

These families from the design note are left out:

- **Nearby-galaxy blends:** these change the scene, and possibly the correct label. They belong in a
  separate scene-confusion test.
- **Saturation and bright-star wings:** these cannot be modelled from already clipped 8-bit images.
- **Cosmic rays, bad pixels, coadd seams:** these are mostly masked or rejected in coadds. They should be
  based on real examples first.
- **Resampling artefacts:** the coadd pipeline is not available.
- **Colour-calibration and stretch changes:** these test preprocessing, not observing. They would be a
  separate group, and are best applied to linear data.

Adding a family means subclassing `Corruption`: give it a `name`, a `stage`, `PRESETS` and an `apply`, then
add it to `CORRUPTIONS`. It then works with the spec strings, the compositions and the builder.

## Known limitations and open checks

- **No calibration against real artefacts.** The parameter ranges are physically motivated but have not
  been compared with real DECaLS artefacts. The design note recommends building a small gallery of real
  trails, stars and residuals first. Calibrate on a separate development subset, never on Test-C results.
- **Unverified assumptions.** The display parameters, the pixel-scale formula and the typical seeing are
  all assumed. Each is documented where it is used.
- **Labels are unchanged.** That is reasonable for noise, blur, background and distant sources. For severe
  stars and trails over the galaxy (`overlap_target = True`), report results separately; the label may no
  longer describe the image.
- **Per-family analysis is not written yet.** `evaluate.py` gives each run's overall Test-C metrics. A
  breakdown by family and severity needs per-galaxy predictions joined with `corruptions.parquet`, and
  galaxies with several corruptions confound the families.
