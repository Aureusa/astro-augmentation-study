"""optastra Transform adapter, so a corruption can also sit in an ordinary astro_augment pipeline
(`Compose([Transform.create("to_float"), Corrupt(...), Transform.create("crop")])`). Test-C itself is built
offline by make_test_c.py and does not use this.

Labels are untouched. With `record=True` the applied corruptions are appended to
`sample.meta["corruptions"]` (with their seed); nothing else in `meta` is changed. The seed is `seed` if
given -- combined with `sample.meta["test_id"]` when present, so each galaxy gets its own stream -- or drawn
from optastra's seedable transform generator (and recorded), so `seed_transforms` makes runs reproducible.
`sample.meta["petro_th50"]`, if present, sets the pixel scale.
"""
from __future__ import annotations

from dataclasses import dataclass

from optastra.transforms import Transform, rng

from .api import corrupt, derive_seed, parse_spec

__all__ = ["Corrupt", "CorruptConfig"]


@dataclass
class CorruptConfig:
    spec: str = "noise:moderate"
    seed: int | None = None
    record: bool = True


class Corrupt(Transform):
    def __init__(self, cfg: CorruptConfig = CorruptConfig()):
        self.cfg = cfg
        self.op = parse_spec(cfg.spec)          # validates the spec at construction

    def __call__(self, sample):
        if self.cfg.seed is None:
            seed = rng.randint(0, 2**62)
        elif "test_id" in sample.meta:
            seed = derive_seed(self.cfg.seed, sample.meta["test_id"], self.cfg.spec)
        else:
            seed = int(self.cfg.seed)
        sample.image, records = corrupt(sample.image, self.op, seed=seed, petro_th50=sample.meta.get("petro_th50"))
        if self.cfg.record:
            sample.meta.setdefault("corruptions", []).extend(records)
        return sample


@Transform.register(config=CorruptConfig())
def test_c_corrupt(cfg: CorruptConfig) -> Corrupt: return Corrupt(cfg)
