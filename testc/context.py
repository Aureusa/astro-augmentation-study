"""Per-image quantities the corruptions are calibrated against, measured on the linearised image itself.

* `pixscale` (arcsec / px): the GZ DECaLS cutouts are resampled per galaxy. A pilot on 60 test images
  found the measured half-light radius to be ~25 px whenever petro_th50 >~ 3 arcsec, i.e.
  pixscale = 0.04 * petro_th50, with a floor near 0.1 arcsec/px for smaller galaxies. We therefore assume
  pixscale = max(0.04 * petro_th50, 0.1). Without petro_th50 the floor value is used.
* `r50_px`: target half-light radius in pixels, petro_th50 / pixscale (25 px for most galaxies).
* `sky`, `sigma`: per-channel sky level and sky noise (robust median / MAD, 3-sigma clipped) of a border
  frame of width 10% of the image -- the blank-sky calibration that sets the noise, trail and background
  amplitudes. This assumes the border is mostly blank sky, which holds for most cutouts.
* `galaxy_flux`: per-channel sky-subtracted flux within 2 r50 of the centre, used to set star brightness.
* `noise_corr_px`: the coadd noise is correlated over one native 0.262 arcsec DECam pixel, i.e.
  0.262 / pixscale output pixels; added noise is given the same correlation length.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ImageContext", "NATIVE_PIXSCALE", "TYPICAL_SEEING", "pixscale_from_petro"]

NATIVE_PIXSCALE = 0.262      # arcsec / px, DECam / Legacy Surveys coadds
TYPICAL_SEEING = 1.3         # arcsec, assumed typical DECaLS PSF FWHM -- not measured here; check against the DR5 PSF sizes
PIXSCALE_FLOOR = 0.1
PIXSCALE_PER_TH50 = 0.04


def pixscale_from_petro(petro_th50: float | None) -> float:
    if petro_th50 is None or not np.isfinite(petro_th50):
        return PIXSCALE_FLOOR
    return max(PIXSCALE_PER_TH50 * float(petro_th50), PIXSCALE_FLOOR)


def _robust_stats(values: np.ndarray, n_iter: int = 3) -> tuple[float, float]:
    v = values
    for _ in range(n_iter):
        med = np.median(v)
        sig = 1.4826 * np.median(np.abs(v - med))
        if sig == 0:
            break
        v = v[np.abs(v - med) < 3 * sig]
    return float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v))))


@dataclass
class ImageContext:
    shape: tuple[int, int]
    pixscale: float
    r50_px: float
    sky: np.ndarray = field(repr=False)            # (3,) per channel
    sigma: np.ndarray = field(repr=False)          # (3,) per channel
    galaxy_flux: np.ndarray = field(repr=False)    # (3,) per channel, scaled flux units
    seeing_arcsec: float = TYPICAL_SEEING

    @property
    def center(self) -> tuple[float, float]:
        return (self.shape[0] - 1) / 2.0, (self.shape[1] - 1) / 2.0

    @property
    def noise_corr_px(self) -> float:
        return NATIVE_PIXSCALE / self.pixscale

    def arcsec_to_px(self, arcsec: float) -> float:
        return arcsec / self.pixscale

    @classmethod
    def measure(cls, linear: np.ndarray, petro_th50: float | None = None, border: float = 0.1) -> "ImageContext":
        _, h, w = linear.shape
        b = max(2, int(round(border * min(h, w))))
        frame = np.ones((h, w), bool)
        frame[b:h - b, b:w - b] = False
        stats = [_robust_stats(linear[c][frame]) for c in range(3)]
        sky = np.array([s[0] for s in stats])
        sigma = np.array([max(s[1], 1e-6) for s in stats])
        pixscale = pixscale_from_petro(petro_th50)
        r50 = (petro_th50 / pixscale) if petro_th50 is not None and np.isfinite(petro_th50) else 0.06 * min(h, w)
        yy, xx = np.mgrid[:h, :w]
        inside = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) < 2 * r50
        flux = np.array([(linear[c][inside] - sky[c]).sum() for c in range(3)])
        return cls(shape=(h, w), pixscale=pixscale, r50_px=float(r50), sky=sky, sigma=sigma, galaxy_flux=flux)
