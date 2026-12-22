from optastra.transforms.randaugment import RandAugmentConfig, RandAugment
from optastra.transforms.ops import ALL_OP_NAMES     # all 14 ops (photometric + geometric); was `_OPS` before the 28 Sep refactor
from optastra.transforms import Transform


# The strength is in the registered config, so that `{"name": "randaugment_weak", "magnitude": 3}` works.
@Transform.register(config=RandAugmentConfig(ops=list(ALL_OP_NAMES), magnitude=5))
def randaugment_moderate(cfg):
    return RandAugment(cfg)


@Transform.register(config=RandAugmentConfig(ops=list(ALL_OP_NAMES), magnitude=2))
def randaugment_weak(cfg):
    return RandAugment(cfg)
