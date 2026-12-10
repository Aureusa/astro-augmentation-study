"""Corruptions of linearised DECaLS images (see rendering.py) and ways to combine them.

Every corruption works on scaled linear flux in channel order (z, r, g), shape (3, H, W), and is
calibrated against the image's own `ImageContext` (sky noise, pixel scale, galaxy size and flux). Calling
one returns the corrupted array and a list of records -- one per corruption actually applied -- with the
drawn parameters, so every image in Test-C can be reproduced and audited. Corruptions never see labels.

A corruption is configured by a severity preset (`mild`, `moderate`, `severe`), each of which is a range
per parameter; one value is drawn per image. Any parameter can be overridden with a number (fixed) or a
(low, high) range. Bands: `"all"`, `"one"` (one band drawn at random) or explicit band letters, e.g. "z".

All of this is an *image-space approximation*: the corruptions act on linear flux recovered from 8-bit
display images, not on calibrated per-band coadds with inverse-variance maps. Parameter ranges are
physically motivated (documented per class) but have not been calibrated against a gallery of real
DECaLS artefacts.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Sequence

import numpy as np
import torch

from .context import ImageContext, _robust_stats
from .rendering import BANDS, CHANNEL, GZD5_DISPLAY

__all__ = [
    "SEVERITIES", "SOURCE_TYPE", "Op", "Corruption", "SkyNoise", "PSFBlur", "SkyResidual", "StarInjection",
    "SatelliteTrail", "Identity", "Compose", "RandomApply", "OneOf", "SomeOf", "RandomCombination", "CORRUPTIONS",
]

SEVERITIES = ("mild", "moderate", "severe")
SOURCE_TYPE = "image-space approximation (linearised 8-bit RGB)"
Range = tuple[float, float]


# ---------------------------------------------------------------------------------------------- helpers

def gaussian_blur(channel: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur of one (H, W) channel, reflect-padded at the edges."""
    if sigma_px <= 0:
        return channel
    radius = max(1, int(math.ceil(4 * sigma_px)))
    radius = min(radius, min(channel.shape) - 1)
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / sigma_px) ** 2)
    k = k / k.sum()
    t = torch.from_numpy(np.ascontiguousarray(channel, np.float64))[None, None]
    t = torch.nn.functional.pad(t, (radius, radius, radius, radius), mode="reflect")
    t = torch.nn.functional.conv2d(t, k.view(1, 1, 1, -1))
    t = torch.nn.functional.conv2d(t, k.view(1, 1, -1, 1))
    return t[0, 0].numpy()


def correlated_noise(shape: tuple[int, int], corr_px: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance Gaussian noise correlated over ~`corr_px` pixels (white if corr_px <= 1)."""
    white = rng.standard_normal(shape)
    if corr_px <= 1:
        return white
    smooth = gaussian_blur(white, 0.5 * corr_px)
    return smooth / smooth.std()


def smooth_field(shape: tuple[int, int], scale_px: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean Gaussian random field with structure on ~`scale_px`, normalised to max |field| = 1."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    spectrum = np.exp(-0.5 * (np.hypot(ky, kx) * scale_px * 2 * np.pi) ** 2)
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * spectrum).real
    field -= field.mean()
    return field / np.abs(field).max()


def moffat(shape: tuple[int, int], y0: float, x0: float, fwhm_px: float, beta: float) -> np.ndarray:
    """Moffat profile normalised to unit total flux."""
    alpha = fwhm_px / (2 * math.sqrt(2 ** (1 / beta) - 1))
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r2 = ((yy - y0) ** 2 + (xx - x0) ** 2) / alpha ** 2
    return (beta - 1) / (math.pi * alpha ** 2) * (1 + r2) ** (-beta)


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in v]
    return v


# ------------------------------------------------------------------------------------------- interfaces

class Op(ABC):
    """Anything that maps (linear image, context, rng) -> (linear image, records)."""

    @abstractmethod
    def __call__(self, linear: np.ndarray, ctx: ImageContext, rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
        raise NotImplementedError

    stage: int = 0


class Corruption(Op):
    """One corruption family. Subclasses define `name`, `stage` (physical order: sources, then PSF, then
    background, then noise), `default_bands`, `PRESETS` (severity -> parameter ranges), `COMMON`
    (severity-independent ranges) and `apply`."""

    name: ClassVar[str]
    default_bands: ClassVar[str] = "all"
    allowed_bands: ClassVar[tuple[str, ...]] = ("all", "one", "explicit")
    PRESETS: ClassVar[dict[str, dict[str, Range]]]
    COMMON: ClassVar[dict[str, Range]] = {}
    NONNEGATIVE: ClassVar[tuple[str, ...]] = ()

    def __init__(self, severity: str = "moderate", bands: str | Sequence[str] | None = None, **overrides):
        if severity not in self.PRESETS:
            raise ValueError(f"{self.name}: severity must be one of {list(self.PRESETS)}, got {severity!r}")
        self.severity = severity
        self.ranges: dict[str, Range] = {**self.COMMON, **self.PRESETS[severity]}
        for key, value in overrides.items():
            if key not in self.ranges:
                raise ValueError(f"{self.name}: unknown parameter {key!r}; known: {sorted(self.ranges)}")
            lo, hi = (value, value) if np.isscalar(value) else tuple(value)
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
                raise ValueError(f"{self.name}: {key} must be a number or a (low, high) range, got {value!r}")
            if key in self.NONNEGATIVE and lo < 0:
                raise ValueError(f"{self.name}: {key} must be >= 0, got {value!r}")
            self.ranges[key] = (float(lo), float(hi))
        self.bands = self._check_bands(self.default_bands if bands is None else bands)

    def _check_bands(self, bands) -> str | tuple[str, ...]:
        if bands in ("all", "one"):
            if bands not in self.allowed_bands:
                raise ValueError(f"{self.name}: bands={bands!r} is not supported")
            return bands
        letters = tuple(bands)
        if not letters or any(b not in BANDS for b in letters) or len(set(letters)) != len(letters):
            raise ValueError(f"{self.name}: bands must be 'all', 'one' or distinct letters of 'grz', got {bands!r}")
        if "explicit" not in self.allowed_bands:
            raise ValueError(f"{self.name}: explicit bands are not supported")
        return letters

    def _draw_bands(self, rng) -> tuple[str, ...]:
        if self.bands == "all":
            return BANDS
        if self.bands == "one":
            return (BANDS[rng.integers(3)],)
        return self.bands

    def sample(self, rng: np.random.Generator, ctx: ImageContext) -> dict[str, Any]:
        params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in self.ranges.items()}
        params["bands"] = "".join(self._draw_bands(rng))
        return params

    @abstractmethod
    def apply(self, linear: np.ndarray, params: dict, ctx: ImageContext, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def overlaps_target(self, params: dict, ctx: ImageContext) -> bool | None:
        return None                                            # None: not a localised source

    def __call__(self, linear, ctx, rng):
        params = self.sample(rng, ctx)
        out = self.apply(linear.copy(), params, ctx, rng)
        record = {"corruption": self.name, "severity": self.severity, "bands_affected": params["bands"],
                  "overlap_target": self.overlaps_target(params, ctx), "source_type": SOURCE_TYPE,
                  "params": {k: _jsonable(v) for k, v in params.items() if k != "bands"}}
        return out, [record]


# ------------------------------------------------------------------------------------------ corruptions

class SkyNoise(Corruption):
    """Shallower imaging: extra sky noise so the total sky noise is `depth_factor` times the measured one,
    i.e. the depth of an exposure time 1 / depth_factor^2 of the original. Added noise is Gaussian,
    independent per band and correlated over one native DECam pixel, like the coadd noise. Sky-dominated
    regime: the source photon noise of the galaxy itself is not increased."""

    name, stage = "noise", 4
    allowed_bands = ("all", "one", "explicit")
    NONNEGATIVE = ("depth_factor",)
    PRESETS = {"mild": {"depth_factor": (1.3, 1.6)}, "moderate": {"depth_factor": (1.8, 2.2)},
               "severe": {"depth_factor": (2.7, 3.3)}}

    def __init__(self, severity="moderate", bands=None, **overrides):
        super().__init__(severity, bands, **overrides)
        if self.ranges["depth_factor"][0] < 1:
            raise ValueError("noise: depth_factor must be >= 1 (noise can only be added)")

    def sample(self, rng, ctx):
        p = super().sample(rng, ctx)
        p["exposure_fraction"] = 1 / p["depth_factor"] ** 2
        p["sigma_added"] = [float(ctx.sigma[CHANNEL[b]] * math.sqrt(p["depth_factor"] ** 2 - 1)) for b in p["bands"]]
        p["noise_corr_px"] = ctx.noise_corr_px
        return p

    def apply(self, linear, params, ctx, rng):
        for b, s in zip(params["bands"], params["sigma_added"]):
            linear[CHANNEL[b]] += s * correlated_noise(ctx.shape, ctx.noise_corr_px, rng)
        return linear


class PSFBlur(Corruption):
    """Worse seeing: convolution with a Gaussian of FWHM `extra_fwhm_arcsec` (per band, scattered by
    `band_scatter`), so the effective PSF FWHM grows from the assumed typical seeing to
    sqrt(seeing^2 + extra^2). Blurring also smooths the sky noise; with `restore_noise` (default) the lost
    noise is added back, since worse seeing does not lower the sky noise. A Gaussian is an approximation to
    the change of the DECam PSF."""

    name, stage = "psf", 2
    NONNEGATIVE = ("extra_fwhm_arcsec", "band_scatter")
    COMMON = {"band_scatter": (0.0, 0.1)}
    PRESETS = {"mild": {"extra_fwhm_arcsec": (0.3, 0.6)}, "moderate": {"extra_fwhm_arcsec": (0.7, 1.1)},
               "severe": {"extra_fwhm_arcsec": (1.2, 1.8)}}

    def __init__(self, severity="moderate", bands=None, restore_noise: bool = True, **overrides):
        super().__init__(severity, bands, **overrides)
        self.restore_noise = restore_noise

    def sample(self, rng, ctx):
        p = super().sample(rng, ctx)
        fwhm = [p["extra_fwhm_arcsec"] * (1 + p["band_scatter"] * rng.uniform(-1, 1)) for _ in p["bands"]]
        p["extra_fwhm_per_band"] = fwhm
        p["sigma_px"] = [f / 2.3548 / ctx.pixscale for f in fwhm]
        p["effective_fwhm_arcsec"] = [math.hypot(ctx.seeing_arcsec, f) for f in fwhm]
        p["pixscale"] = ctx.pixscale
        return p

    def apply(self, linear, params, ctx, rng):
        h, w = ctx.shape
        b = max(2, int(round(0.1 * min(h, w))))
        frame = np.ones((h, w), bool)
        frame[b:h - b, b:w - b] = False
        for band, s in zip(params["bands"], params["sigma_px"]):
            c = CHANNEL[band]
            linear[c] = gaussian_blur(linear[c], s)
            if self.restore_noise:
                lost = ctx.sigma[c] ** 2 - _robust_stats(linear[c][frame])[1] ** 2
                if lost > 0:
                    linear[c] += math.sqrt(lost) * correlated_noise(ctx.shape, ctx.noise_corr_px, rng)
        return linear


class SkyResidual(Corruption):
    """Imperfect sky subtraction: a smooth additive field (a mix of a plane and a large-scale random field,
    structure on `scale_frac` of the image size) with peak amplitude `amplitude_sigma` times the sky noise.
    One field shape for all bands, with an independent amplitude factor per band in [0.5, 1]; both signs.
    Not calibrated against real DECaLS residual maps."""

    name, stage = "background", 3
    NONNEGATIVE = ("amplitude_sigma", "scale_frac", "plane_weight")
    COMMON = {"scale_frac": (0.2, 0.6), "plane_weight": (0.0, 1.0), "angle_deg": (0.0, 360.0)}
    PRESETS = {"mild": {"amplitude_sigma": (0.3, 0.6)}, "moderate": {"amplitude_sigma": (0.8, 1.2)},
               "severe": {"amplitude_sigma": (1.6, 2.4)}}

    def sample(self, rng, ctx):
        p = super().sample(rng, ctx)
        p["sign"] = int(rng.choice((-1, 1)))
        p["band_factor"] = [float(rng.uniform(0.5, 1.0)) for _ in p["bands"]]
        return p

    def apply(self, linear, params, ctx, rng):
        h, w = ctx.shape
        yy, xx = np.mgrid[:h, :w]
        a = math.radians(params["angle_deg"])
        plane = ((xx - (w - 1) / 2) * math.cos(a) + (yy - (h - 1) / 2) * math.sin(a))
        plane = plane / np.abs(plane).max()
        blob = smooth_field(ctx.shape, params["scale_frac"] * min(h, w), rng)
        field = params["plane_weight"] * plane + (1 - params["plane_weight"]) * blob
        field = field / np.abs(field).max()
        for band, f in zip(params["bands"], params["band_factor"]):
            c = CHANNEL[band]
            linear[c] += params["sign"] * params["amplitude_sigma"] * f * ctx.sigma[c] * field
        return linear


class StarInjection(Corruption):
    """A foreground star: a Moffat PSF (FWHM `fwhm_arcsec`, index `beta`) with r-band flux `flux_ratio`
    times the target's r-band flux, at `separation_r50` half-light radii from the centre. Colours follow an
    approximate stellar locus: g-r drawn in [0.3, 1.4] mag, r-z = 0.75 (g-r) - 0.05 +- 0.05. No
    diffraction spikes, bleed trails or saturation model; bright cores simply clip when re-rendered, as in
    the original display images. Analytic, not an empirical DECam PSF stamp."""

    name, stage = "star", 0
    allowed_bands = ("all",)
    NONNEGATIVE = ("flux_ratio", "separation_r50", "fwhm_arcsec")
    COMMON = {"fwhm_arcsec": (1.0, 1.6), "beta": (2.5, 3.5), "angle_deg": (0.0, 360.0), "g_r": (0.3, 1.4),
              "locus_scatter": (-0.05, 0.05)}
    PRESETS = {"mild": {"flux_ratio": (0.05, 0.2), "separation_r50": (4.0, 8.0)},
               "moderate": {"flux_ratio": (0.2, 0.6), "separation_r50": (2.0, 4.0)},
               "severe": {"flux_ratio": (0.6, 2.0), "separation_r50": (0.3, 1.5)}}

    def __init__(self, severity="moderate", bands=None, **overrides):
        super().__init__(severity, bands, **overrides)
        if self.ranges["beta"][0] <= 1:
            raise ValueError("star: beta must be > 1")

    def sample(self, rng, ctx):
        p = super().sample(rng, ctx)
        cy, cx = ctx.center
        a = math.radians(p["angle_deg"])
        sep = p["separation_r50"] * ctx.r50_px
        margin = 2.0
        p["y"] = float(np.clip(cy + sep * math.sin(a), margin, ctx.shape[0] - 1 - margin))
        p["x"] = float(np.clip(cx + sep * math.cos(a), margin, ctx.shape[1] - 1 - margin))
        p["r_z"] = 0.75 * p["g_r"] - 0.05 + p["locus_scatter"]
        r_nmgy = GZD5_DISPLAY.scales[CHANNEL["r"]]
        galaxy_r = max(ctx.galaxy_flux[CHANNEL["r"]], 100 * ctx.sigma[CHANNEL["r"]]) * r_nmgy
        p["flux_r_nmgy"] = p["flux_ratio"] * galaxy_r
        p["mag_r"] = 22.5 - 2.5 * math.log10(p["flux_r_nmgy"]) if p["flux_r_nmgy"] > 0 else None
        p["fwhm_px"] = p["fwhm_arcsec"] / ctx.pixscale
        return p

    def apply(self, linear, params, ctx, rng):
        profile = moffat(ctx.shape, params["y"], params["x"], params["fwhm_px"], params["beta"])
        f_r = params["flux_r_nmgy"]
        flux = {"r": f_r, "g": f_r * 10 ** (-0.4 * params["g_r"]), "z": f_r * 10 ** (0.4 * params["r_z"])}
        for band in BANDS:
            c = CHANNEL[band]
            linear[c] += flux[band] / GZD5_DISPLAY.scales[c] * profile
        return linear

    def overlaps_target(self, params, ctx):
        cy, cx = ctx.center
        return bool(math.hypot(params["y"] - cy, params["x"] - cx) < 2 * ctx.r50_px)


class SatelliteTrail(Corruption):
    """A satellite or aircraft trail left by one exposure: a straight line across the image with a Gaussian
    cross-section of FWHM `width_arcsec` (satellites are out of focus, so wider than the PSF) and peak
    surface brightness `peak_sigma` times the sky noise, passing `impact_r50` half-light radii from the
    centre (at most 45% of the image size, so it always crosses the image). By default it is in one band only, because each DECam exposure is taken in one filter.
    Brightness varies slowly along the trail (glints, `modulation`). Amplitudes are in coadd units and
    were not calibrated against real trail residuals."""

    name, stage = "trail", 1
    NONNEGATIVE = ("peak_sigma", "width_arcsec", "impact_r50", "modulation")
    default_bands = "one"
    COMMON = {"width_arcsec": (1.0, 3.0), "angle_deg": (0.0, 180.0), "modulation": (0.0, 0.3),
              "modulation_period_frac": (0.2, 1.0), "phase": (0.0, 2 * math.pi)}
    PRESETS = {"mild": {"peak_sigma": (2.0, 5.0), "impact_r50": (3.0, 6.0)},
               "moderate": {"peak_sigma": (5.0, 15.0), "impact_r50": (1.0, 3.0)},
               "severe": {"peak_sigma": (15.0, 40.0), "impact_r50": (0.0, 1.0)}}

    def sample(self, rng, ctx):
        p = super().sample(rng, ctx)
        p["side"] = int(rng.choice((-1, 1)))
        p["width_px"] = p["width_arcsec"] / ctx.pixscale
        # the trail always crosses the image: offset at most 45% of the image size from the centre
        p["impact_px"] = min(p["impact_r50"] * ctx.r50_px, 0.45 * min(ctx.shape))
        return p

    def apply(self, linear, params, ctx, rng):
        h, w = ctx.shape
        cy, cx = ctx.center
        a = math.radians(params["angle_deg"])
        ny, nx = math.cos(a), -math.sin(a)                     # unit normal to the trail
        yy, xx = np.mgrid[:h, :w]
        d = (yy - cy) * ny + (xx - cx) * nx - params["side"] * params["impact_px"]
        t = (yy - cy) * math.sin(a) + (xx - cx) * math.cos(a)  # position along the trail
        s = params["width_px"] / 2.3548
        along = 1 + params["modulation"] * np.sin(2 * math.pi * t / (params["modulation_period_frac"] * max(h, w))
                                                   + params["phase"])
        profile = np.exp(-0.5 * (d / s) ** 2) * along
        for band in params["bands"]:
            c = CHANNEL[band]
            linear[c] += params["peak_sigma"] * ctx.sigma[c] * profile
        return linear

    def overlaps_target(self, params, ctx):
        return bool(params["impact_px"] < 2 * ctx.r50_px + params["width_px"])


# ------------------------------------------------------------------------------------------ combinators

class Identity(Op):
    """No corruption (the control set): the image only goes through linearisation and re-rendering."""

    def __call__(self, linear, ctx, rng):
        return linear, []


class Compose(Op):
    """Apply several ops in turn; by default sorted into physical order (sources, PSF, background, noise)."""

    def __init__(self, ops: Sequence[Op], sort_by_stage: bool = True):
        if not ops:
            raise ValueError("Compose needs at least one op")
        self.ops = sorted(ops, key=lambda o: o.stage) if sort_by_stage else list(ops)

    def __call__(self, linear, ctx, rng):
        records = []
        for op in self.ops:
            linear, rec = op(linear, ctx, rng)
            records += rec
        return linear, records


class RandomApply(Op):
    """Apply `op` with probability `p`."""

    def __init__(self, op: Op, p: float):
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.op, self.p, self.stage = op, p, op.stage

    def __call__(self, linear, ctx, rng):
        return self.op(linear, ctx, rng) if rng.random() < self.p else (linear, [])


class OneOf(Op):
    """Apply exactly one of `ops`, chosen with the given weights (uniform by default)."""

    def __init__(self, ops: Sequence[Op], weights: Sequence[float] | None = None):
        if not ops:
            raise ValueError("OneOf needs at least one op")
        w = np.ones(len(ops)) if weights is None else np.asarray(weights, float)
        if len(w) != len(ops) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be non-negative, one per op, and not all zero")
        self.ops, self.weights = list(ops), w / w.sum()

    def __call__(self, linear, ctx, rng):
        return self.ops[rng.choice(len(self.ops), p=self.weights)](linear, ctx, rng)


class SomeOf(Op):
    """Apply each op independently with probability `p`, at least `min_count` of them, in physical order."""

    def __init__(self, ops: Sequence[Op], p: float = 0.5, min_count: int = 1):
        if not ops:
            raise ValueError("SomeOf needs at least one op")
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not 0 <= min_count <= len(ops):
            raise ValueError(f"min_count must be in [0, {len(ops)}], got {min_count}")
        self.ops, self.p, self.min_count = list(ops), p, min_count

    def __call__(self, linear, ctx, rng):
        chosen = [i for i in range(len(self.ops)) if rng.random() < self.p]
        if len(chosen) < self.min_count:
            rest = [i for i in range(len(self.ops)) if i not in chosen]
            chosen += list(rng.choice(rest, self.min_count - len(chosen), replace=False))
        return Compose([self.ops[i] for i in sorted(chosen)])(linear, ctx, rng)


CORRUPTIONS: dict[str, type[Corruption]] = {c.name: c for c in (SkyNoise, PSFBlur, SkyResidual, StarInjection,
                                                                 SatelliteTrail)}


class RandomCombination(Op):
    """The Test-C recipe: a random number of distinct families per image, uniform in 1..len(families) (so
    one image gets a single corruption and another all of them), each at a severity drawn uniformly from
    `severities`, applied in physical order. Families that support it (noise, psf) are restricted to one
    random band with probability `p_one_band`, the band-specific case."""

    def __init__(self, families: Sequence[str] | None = None, severities: Sequence[str] = SEVERITIES,
                 p_one_band: float = 0.3):
        families = list(CORRUPTIONS) if families is None else list(families)
        unknown = [f for f in families if f not in CORRUPTIONS]
        if not families or unknown or len(set(families)) != len(families):
            raise ValueError(f"families must be distinct names from {sorted(CORRUPTIONS)}, got {families}")
        if not severities or any(s not in SEVERITIES for s in severities):
            raise ValueError(f"severities must be from {SEVERITIES}, got {severities}")
        if not 0 <= p_one_band <= 1:
            raise ValueError(f"p_one_band must be in [0, 1], got {p_one_band}")
        self.families, self.severities, self.p_one_band = families, list(severities), p_one_band
        self._ops = {(f, s, b): CORRUPTIONS[f](s, bands=b) for f in families for s in self.severities
                     for b in (None, "one") if b is None or "one" in CORRUPTIONS[f].allowed_bands}

    def __call__(self, linear, ctx, rng):
        k = int(rng.integers(1, len(self.families) + 1))
        chosen = [self.families[i] for i in sorted(rng.choice(len(self.families), k, replace=False))]
        ops = []
        for family in chosen:
            severity = self.severities[rng.integers(len(self.severities))]
            one = (family, severity, "one") in self._ops and rng.random() < self.p_one_band
            ops.append(self._ops[(family, severity, "one" if one else None)])
        return Compose(ops)(linear, ctx, rng)
