"""Image-level entry point: corrupt one image reproducibly from an explicit seed.

    from testc import corrupt, parse_spec
    image_c, records = corrupt(image, parse_spec("trail:severe"), seed=123, petro_th50=4.2)

`image` is (3, H, W) RGB, uint8 or float in [0, 1], numpy or torch; the result has the same shape, dtype
and type. `records` lists each applied corruption with its parameters and the seed.

Spec strings (used by the benchmark and the CLI):

    "<corruption>:<severity>[:<bands>]"   e.g. "noise:severe", "psf:moderate:one", "noise:mild:z"
    "mixed:<severity>"                    each of the five families with p = 0.5 (at least one), physical order
    "random"                              the Test-C recipe: 1-5 random families, random severities (RandomCombination)
    "control"                             no corruption, only linearisation and re-rendering
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from .context import ImageContext
from .corruptions import CORRUPTIONS, SEVERITIES, Compose, Identity, Op, RandomCombination, SomeOf
from .rendering import GZD5_DISPLAY, DisplayModel

__all__ = ["corrupt", "parse_spec", "derive_seed"]


def derive_seed(*parts) -> int:
    """A stable 63-bit seed from any parts (base seed, galaxy id, set name, ...), independent of
    processing order, worker count and Python's hash randomisation."""
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def parse_spec(spec: str) -> Op:
    parts = spec.split(":")
    if parts == ["control"]:
        return Identity()
    if parts == ["random"]:
        return RandomCombination()
    if len(parts) not in (2, 3):
        raise ValueError(f"spec must be 'control', 'random', 'mixed:<severity>' or '<corruption>:<severity>[:<bands>]', "
                         f"got {spec!r}")
    name, severity = parts[:2]
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    if name == "mixed":
        if len(parts) == 3:
            raise ValueError("mixed takes no bands")
        return SomeOf([cls(severity) for cls in CORRUPTIONS.values()], p=0.5, min_count=1)
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption {name!r}; known: {sorted(CORRUPTIONS)} or 'mixed'")
    return CORRUPTIONS[name](severity, bands=parts[2] if len(parts) == 3 else None)


def corrupt(image, op: Op | str, seed: int, petro_th50: float | None = None,
            display: DisplayModel = GZD5_DISPLAY) -> tuple[object, list[dict]]:
    if isinstance(op, str):
        op = parse_spec(op)
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    is_torch = torch.is_tensor(image)
    arr = image.detach().cpu().numpy() if is_torch else np.asarray(image)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"expected a (3, H, W) RGB image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        display_in = arr.astype(np.float64) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        display_in = arr.astype(np.float64)
    else:
        raise TypeError(f"image must be uint8 or float, got {arr.dtype}")

    linear = display.to_linear(display_in)
    ctx = ImageContext.measure(linear, petro_th50)
    linear, records = Compose([op], sort_by_stage=False)(linear, ctx, np.random.default_rng(int(seed)))
    out = display.to_display(linear)
    for r in records:
        r["seed"] = int(seed)

    if arr.dtype == np.uint8:
        out = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    else:
        out = out.astype(np.float32 if arr.dtype != np.float64 else np.float64)
    return (torch.from_numpy(out) if is_torch else out), records
