"""The display model of the GZ DECaLS PNGs, and its approximate inverse.

The released images are 8-bit RGB renderings, not linear flux. To apply a corruption where it physically
happens, each PNG is mapped back to approximately linear per-band flux, corrupted there, and rendered
again with the same forward model:

    x_b      = flux_b / scale_b                 (flux in nanomaggies; scale g 0.008, r 0.014, z 0.019)
    display  = clip((asinh(Q x_b) / sqrt(Q) - lo) / (hi - lo), 0, 1),   lo = f(-0.5), hi = f(300), Q = 1
    channels = (R, G, B) = (z, r, g)

These are the parameters of the `dr2_style_rgb` rendering we *assume* was used for GZ DECaLS (Walmsley et
al. 2022). They were not read from the original pipeline code; they reproduce the measured sky level
(predicted 17.8/255, measured 16.5-17/255 in a pilot on 60 test images) and the fraction of pixels clipped
to black (~3%). Known limitations of the inverse:

* pixels clipped to 0 (deep negative noise) or 255 (bright cores) cannot be recovered; they map back to
  the clipping boundary;
* any colour desaturation applied in the original rendering is not inverted;
* 8-bit quantisation (about 0.03 flux units per grey level at sky level, ~10% of the sky noise).

Pixels a corruption does not change round-trip exactly (up to quantisation), so a zero-strength
corruption returns the input image.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BANDS", "CHANNEL", "DisplayModel", "GZD5_DISPLAY"]

BANDS = ("g", "r", "z")
CHANNEL = {"z": 0, "r": 1, "g": 2}          # RGB channel holding each band


@dataclass(frozen=True)
class DisplayModel:
    scales: tuple[float, float, float] = (0.019, 0.014, 0.008)   # nanomaggies per unit, in channel order z, r, g
    q: float = 1.0                                                 # arcsinh softening
    lo: float = -0.5                                               # display black point (scaled flux)
    hi: float = 300.0                                              # display white point (scaled flux)

    def _f(self, x):
        return np.arcsinh(self.q * x) / np.sqrt(self.q)

    def to_linear(self, display: np.ndarray) -> np.ndarray:
        """(3, H, W) display values in [0, 1] -> scaled linear flux x (channel order z, r, g)."""
        lo, hi = self._f(self.lo), self._f(self.hi)
        return np.sinh(np.sqrt(self.q) * (np.asarray(display, np.float64) * (hi - lo) + lo)) / self.q

    def to_display(self, linear: np.ndarray) -> np.ndarray:
        """Scaled linear flux (3, H, W) -> display values in [0, 1] (clipped)."""
        lo, hi = self._f(self.lo), self._f(self.hi)
        return np.clip((self._f(linear) - lo) / (hi - lo), 0.0, 1.0)

    def to_nanomaggies(self, linear: np.ndarray) -> np.ndarray:
        return linear * np.asarray(self.scales)[:, None, None]

    def from_nanomaggies(self, flux: np.ndarray) -> np.ndarray:
        return flux / np.asarray(self.scales)[:, None, None]


GZD5_DISPLAY = DisplayModel()
