"""Build the Test-C set once: one corrupted copy of the GZ DECaLS test split (see testc/README.md).

    python make_test_c.py --estimate                       # time and disk estimate from 20 galaxies, writes nothing
    python make_test_c.py --out $GZD5_DATA_DIR/test_c --workers 32
    python make_test_c.py --out /tmp/tc --n-galaxies 50    # small pilot

Every galaxy gets 1-5 randomly chosen corruptions at random severities (spec "random"). Run the full split
as a Slurm job (make_test_c.slurm), not on a login node. Evaluate it with the unchanged loader and the
original test parquet -- `python evaluate.py --test-root <out> --tag -C --splits test` writes TEST-C.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.dataset import DECaLSDataset
from testc.benchmark import TEST_C_SPEC, Galaxy, build_test_c, process

DATA_DIR = Path(os.environ.get("GZD5_DATA_DIR", Path.home() / "project_data" / "aa_gz_decals"))


class DecalsTestLoader:
    """Picklable loader of test galaxies; the dataset (and its zip handles) is opened lazily per process."""

    def __init__(self, parquet: Path, data_root: Path):
        self.parquet, self.data_root = Path(parquet), Path(data_root)
        meta = pd.read_parquet(self.parquet, columns=["iauname", "png_loc", "petro_th50"])
        meta = meta[meta["png_loc"].notna()].reset_index(drop=True)    # the same filter as DECaLSDataset
        self.iauname = meta["iauname"].tolist()
        self.petro_th50 = meta["petro_th50"].astype(float).tolist()
        self._ds = None

    def __len__(self):
        return len(self.iauname)

    def __call__(self, i: int) -> Galaxy:
        if self._ds is None:
            self._ds = DECaLSDataset(parquet_path=self.parquet, data_root=self.data_root)
        return Galaxy(test_id=i, iauname=self.iauname[i], path=self._ds.paths[i],
                      image=self._ds[i].image.numpy(), petro_th50=self.petro_th50[i])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=None, help="default: <data-dir>/test_c")
    p.add_argument("--n-galaxies", type=int, default=None, help="first N galaxies of the split (default: all)")
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--estimate", action="store_true", help="time and size estimate from 20 galaxies; writes nothing")
    args = p.parse_args(argv)

    loader = DecalsTestLoader(args.data_dir / f"decals_split_{args.split}.parquet", args.data_dir)
    n = len(loader) if args.n_galaxies is None else min(args.n_galaxies, len(loader))

    if args.estimate:
        idx = np.random.default_rng(0).choice(len(loader), 20, replace=False)
        t0, nbytes = time.time(), 0
        for i in idx:
            nbytes += len(process(loader(int(i)), TEST_C_SPEC, args.base_seed)[1])
        per = (time.time() - t0) / len(idx)
        print(f"Test-C, {n} galaxies: ~{per:.2f} s per galaxy on one core "
              f"(~{per * n / 3600 / max(args.workers, 1):.1f} h with {args.workers} workers), "
              f"~{nbytes / len(idx) * n / 1e9:.1f} GB on disk")
        return 0

    out = args.out or args.data_dir / "test_c"
    build_test_c(n, loader, out, spec=TEST_C_SPEC, base_seed=args.base_seed, workers=args.workers,
                 log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
