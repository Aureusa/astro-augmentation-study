"""The strength presets: the values the paper's runs used, and options passed on top of them."""
import pytest

import transforms  # noqa: F401  (registers the presets)
from optastra.transforms import BatchTransform, Transform
from optastra.transforms.ops import ALL_OP_NAMES

BATCH = {
    "mixup_decals": (0.2, 0.5), "mixup_decals_weak": (0.05, 0.25), "mixup_decals_strong": (1.0, 0.8),
    "cutmix_decals": (1.0, 0.5), "cutmix_decals_weak": (0.5, 0.25), "cutmix_decals_strong": (2.0, 0.8),
}
RANDAUGMENT = {"randaugment_weak": 2, "randaugment_moderate": 5}


@pytest.mark.parametrize("name", BATCH)
def test_mixing_presets(name):
    alpha, p = BATCH[name]
    cfg = BatchTransform.create(name).cfg
    assert (cfg.alpha, cfg.p) == (alpha, p)
    changed = BatchTransform.create(name, p=0.33).cfg
    assert (changed.alpha, changed.p) == (alpha, 0.33)
    assert BatchTransform.create(name, alpha=0.7).cfg.alpha == 0.7
    assert BatchTransform.create(name).cfg.p == p       # the preset itself is untouched


@pytest.mark.parametrize("name", RANDAUGMENT)
def test_randaugment_presets(name):
    cfg = Transform.create(name).cfg
    assert cfg.magnitude == RANDAUGMENT[name] and list(cfg.ops) == list(ALL_OP_NAMES)
    changed = Transform.create(name, magnitude=3, ops=["Rotate"]).cfg
    assert changed.magnitude == 3 and list(changed.ops) == ["Rotate"]
    assert Transform.create(name).cfg.magnitude == RANDAUGMENT[name]
