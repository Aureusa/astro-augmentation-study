"""Synthetic galaxy images rendered with the same display model, for tests and as a labelled fallback
when the real GZ DECaLS images are not available. They are *not* real galaxies."""
from __future__ import annotations

import numpy as np

from .rendering import GZD5_DISPLAY

__all__ = ["synthetic_galaxy"]


def synthetic_galaxy(size: int = 424, r50_px: float = 25.0, axis_ratio: float = 0.6, angle_deg: float = 30.0,
                     sky_sigma: float = 0.3, seed: int = 0) -> np.ndarray:
    """(3, size, size) uint8 RGB: an exponential disc plus a small bulge, redder in the centre, on a sky
    with white noise of `sky_sigma` (scaled flux units, ~ the measured DECaLS value)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    a = np.radians(angle_deg)
    u = xx * np.cos(a) + yy * np.sin(a)
    v = (-xx * np.sin(a) + yy * np.cos(a)) / axis_ratio
    r = np.hypot(u, v)
    disc = np.exp(-1.678 * r / r50_px)
    bulge = np.exp(-7.67 * ((np.hypot(xx, yy) / (0.3 * r50_px)) ** 0.25 - 1)) * 1e-3
    linear = np.stack([60 * disc + 3 * bulge, 40 * disc + 2 * bulge, 25 * disc + bulge])   # z, r, g
    linear += sky_sigma * rng.standard_normal(linear.shape)
    return np.rint(GZD5_DISPLAY.to_display(linear) * 255).astype(np.uint8)
