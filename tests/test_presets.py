"""The registered experiments, and the CutMix / MixUp presets the paper's runs used."""
import pytest

import transforms  # noqa: F401  (registers the presets)
from experiments import AUGMIX_JSD_SWEEP_EXPERIMENTS, EXPERIMENTS, SWEEP_EXPERIMENTS, get_experiment
from optastra import Task
from optastra.transforms import BatchTransform, Transform
from task import gz_decals, gz_decals_augmix  # noqa: F401

PRESETS = {"mixup_decals": (0.2, 0.5), "cutmix_decals": (1.0, 0.5)}


@pytest.mark.parametrize("name", PRESETS)
def test_mixing_presets(name):
    alpha, p = PRESETS[name]
    cfg = BatchTransform.create(name).cfg
    assert (cfg.alpha, cfg.p) == (alpha, p)
    assert BatchTransform.create(name, p=0.33).cfg.p == 0.33


def test_the_registered_experiments():
    policies = ["rand_augment_all_ops", "auto_augment", "trivial_augment", "augmix", "cutmix", "mixup", "augmix_jsd"]
    baselines = {"baseline_A", "baseline_B", "baseline_rc", "walmsley_transforms", "walmsley_transforms_gray"}
    assert set(EXPERIMENTS) == baselines | {f"{p}_{m}" for p in policies for m in ("rc", "wt")}
    assert len(SWEEP_EXPERIMENTS) == 15 and set(SWEEP_EXPERIMENTS + AUGMIX_JSD_SWEEP_EXPERIMENTS) <= set(EXPERIMENTS)
    assert get_experiment("cutmix_wt").batch == ("cutmix_decals",)
    with pytest.raises(KeyError, match="unknown experiment"):
        get_experiment("cutmix_wc")


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_can_be_built(name):
    exp = EXPERIMENTS[name]
    for t in (*exp.train, *exp.val):
        Transform.create(t)
    for t in exp.batch:
        BatchTransform.create(t)
    Task.create(exp.task)
