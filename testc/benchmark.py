"""Build the frozen Test-C set: ONE corrupted copy of the held-out test split, written once to disk.

Every test galaxy is corrupted with the `random` recipe (corruptions.RandomCombination): a random number of
distinct families (1 to all 5), each at a random severity, in physical order. Layout of the output, readable
by `data.dataset.DECaLSDataset` together with the *original* test parquet (so the labels are unchanged):

    <out>/gz_decals_dr5_png_part{1-4}.zip   corrupted 424x424 PNGs, same entry names as the originals
    <out>/corruptions.parquet               one row per (galaxy, applied corruption)
    <out>/manifest.json                     spec, base seed, code hash, counts, assumptions

Each image's seed is derive_seed(base_seed, iauname), so any single image can be regenerated exactly.
"""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torchvision

from .api import corrupt, derive_seed, parse_spec

__all__ = ["TEST_C_SPEC", "Galaxy", "build_test_c", "code_version", "zip_part"]

TEST_C_SPEC = "random"


@dataclass
class Galaxy:
    test_id: int              # row index in the test split (DECaLSDataset index)
    iauname: str
    path: str                 # zip entry name, e.g. J112/J112953.88-000427.4.png
    image: np.ndarray         # (3, H, W) uint8
    petro_th50: float | None


def zip_part(path: str) -> int:
    """The GZ DECaLS zip part (1-4) holding an image, by its J-prefix (as in DECaLSDataset)."""
    n = int(path[1:4])
    for part, (lo, hi) in enumerate(((0, 100), (101, 120), (121, 150), (151, 235)), start=1):
        if lo <= n <= hi:
            return part
    raise KeyError(f"no zip part for {path!r}")


def code_version() -> str:
    """sha256 of the testc source, recorded with every image as `pipeline_version`."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def _encode_png(image: np.ndarray) -> bytes:
    return bytes(torchvision.io.encode_png(torch.from_numpy(np.ascontiguousarray(image))).numpy())


def process(galaxy: Galaxy, spec: str, base_seed: int) -> tuple[Galaxy, bytes, list[dict], int]:
    seed = derive_seed(base_seed, galaxy.iauname)
    image, records = corrupt(galaxy.image, parse_spec(spec), seed=seed, petro_th50=galaxy.petro_th50)
    return galaxy, _encode_png(image), records, seed


_LOADER = None


def _init_worker(loader):
    global _LOADER
    _LOADER = loader


def _load_and_process(args):
    index, spec, base_seed = args
    galaxy, png, records, seed = process(_LOADER(index), spec, base_seed)
    galaxy.image = None                                    # do not send the clean image back
    return galaxy, png, records, seed


def build_test_c(n: int, loader: Callable[[int], Galaxy], out_dir: str | Path, spec: str = TEST_C_SPEC,
                 base_seed: int = 0, workers: int = 1, indices: Sequence[int] | None = None,
                 source_release: str = "GZ DECaLS DR5 PNG (Walmsley et al. 2022)", log: Callable = print) -> dict:
    """Corrupt galaxies `indices` (default 0..n-1) with `spec` and write the Test-C set to `out_dir`.

    `loader(i)` returns the i-th test `Galaxy`; it is called inside the worker processes. Existing output
    is never overwritten: the call fails if `out_dir` already holds a manifest."""
    parse_spec(spec)                                       # validate before any work
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists():
        raise FileExistsError(f"{out_dir} already contains a Test-C set (manifest.json); not overwriting")
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = list(range(n)) if indices is None else list(indices)
    version = code_version()

    tmp = lambda part: out_dir / f"gz_decals_dr5_png_part{part}.zip.tmp"
    zips = {part: zipfile.ZipFile(tmp(part), "w", compression=zipfile.ZIP_STORED) for part in range(1, 5)}
    rows = []

    def write(galaxy, png, records, seed):
        zips[zip_part(galaxy.path)].writestr(galaxy.path, png)
        for r in records:
            rows.append({"test_id": galaxy.test_id, "iauname": galaxy.iauname, "n_corruptions": len(records), **r,
                         "params": json.dumps(r["params"]), "source_release": source_release,
                         "label_reviewed": False, "pipeline_version": version})

    t0 = time.time()
    jobs = [(i, spec, base_seed) for i in indices]

    def progress(k):
        if k % 1000 == 0 or k == len(jobs):
            log(f"{k}/{len(jobs)} galaxies, {time.time() - t0:.0f} s")

    if workers > 1:
        with get_context("fork").Pool(workers, initializer=_init_worker, initargs=(loader,)) as pool:
            for k, res in enumerate(pool.imap(_load_and_process, jobs, chunksize=8), 1):
                write(*res)
                progress(k)
    else:
        _init_worker(loader)
        for k, job in enumerate(jobs, 1):
            write(*_load_and_process(job))
            progress(k)

    for part, zf in zips.items():
        zf.close()
        tmp(part).rename(tmp(part).with_suffix(""))
    table = pd.DataFrame(rows)
    table.to_parquet(out_dir / "corruptions.parquet", index=False)

    per_galaxy = table.groupby("test_id")["n_corruptions"].first()
    manifest = {"spec": spec, "base_seed": base_seed, "n_galaxies": len(indices), "pipeline_version": version,
                "source_release": source_release, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "seconds": round(time.time() - t0, 1),
                "seed_rule": "derive_seed(base_seed, iauname) -- testc.api.derive_seed",
                "n_corruptions_per_galaxy": {int(k): int(v) for k, v in per_galaxy.value_counts().sort_index().items()},
                "applied": {f"{c}/{s}": int(v) for (c, s), v in table.groupby(["corruption", "severity"]).size().items()},
                "assumptions": ["image-space approximation on linearised 8-bit RGB (testc/rendering.py)",
                                "pixscale = max(0.04 * petro_th50, 0.1) arcsec/px (testc/context.py)",
                                "sky noise / level measured on a 10% border frame of each image",
                                "parameter ranges not calibrated against a gallery of real DECaLS artefacts"]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"wrote Test-C ({len(indices)} galaxies) to {out_dir} in {time.time() - t0:.0f} s")
    return manifest
