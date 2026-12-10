"""Test-C: physically motivated corruptions of the GZ DECaLS test images, built once offline.

    rendering.py    display model of the PNGs and its approximate inverse (linearisation)
    context.py      per-image calibration: sky noise, pixel scale, galaxy size and flux
    corruptions.py  noise, PSF, sky residual, star, trail; Compose / RandomApply / OneOf / SomeOf
    api.py          corrupt(image, spec, seed) and spec strings
    benchmark.py    build the frozen benchmark (used by make_test_c.py)
    transforms.py   optastra Transform adapter (optional)
    synthetic.py    synthetic galaxies for tests

See README.md in this folder for the design, the parameters and the limitations.
"""
from .api import corrupt, derive_seed, parse_spec
from .corruptions import (CORRUPTIONS, SEVERITIES, Compose, Identity, OneOf, PSFBlur, RandomApply,
                          RandomCombination, SatelliteTrail, SkyNoise, SkyResidual, SomeOf, StarInjection)
from .rendering import GZD5_DISPLAY, DisplayModel
from .synthetic import synthetic_galaxy
