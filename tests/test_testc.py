"""Test-C corruptions: parameter validation, reproducibility, shape/dtype, composition, records, the
rendering round trip and the benchmark writer. Synthetic galaxies only -- no data needed."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from optastra.data.sample import Sample
from testc import (CORRUPTIONS, GZD5_DISPLAY, Compose, OneOf, PSFBlur, RandomApply, RandomCombination,
                   SatelliteTrail, SkyNoise, SomeOf, StarInjection, corrupt, derive_seed, parse_spec,
                   synthetic_galaxy)
from testc.benchmark import Galaxy, build_test_c
from testc.context import ImageContext
from testc.transforms import Corrupt, CorruptConfig

SPECS = [f"{c}:{s}" for c in CORRUPTIONS for s in ("mild", "moderate", "severe")] + ["mixed:moderate", "random",
                                                                                     "control"]


@pytest.fixture(scope="module")
def galaxy():
    return synthetic_galaxy(size=128, r50_px=10, seed=1)


# ------------------------------------------------------------------------------------------- rendering

def test_display_round_trip_is_exact_after_quantisation(galaxy):
    d = galaxy.astype(np.float64) / 255
    back = GZD5_DISPLAY.to_display(GZD5_DISPLAY.to_linear(d))
    assert np.array_equal(np.rint(back * 255).astype(np.uint8), galaxy)


def test_control_returns_the_input(galaxy):
    out, records = corrupt(galaxy, "control", seed=0)
    assert np.array_equal(out, galaxy) and records == []


def test_zero_strength_corruption_is_identity(galaxy):
    out, _ = corrupt(galaxy, SatelliteTrail("moderate", peak_sigma=0.0), seed=3)
    assert np.array_equal(out, galaxy)


def test_context_recovers_sky_noise():
    img = synthetic_galaxy(size=256, sky_sigma=0.3, seed=2)
    ctx = ImageContext.measure(GZD5_DISPLAY.to_linear(img / 255.0))
    assert np.allclose(ctx.sigma, 0.3, rtol=0.15)


# ----------------------------------------------------------------------------------- shape, dtype, seeds

@pytest.mark.parametrize("spec", SPECS)
def test_shape_dtype_and_reproducibility(galaxy, spec):
    a, ra = corrupt(galaxy, spec, seed=11, petro_th50=3.0)
    b, rb = corrupt(galaxy, spec, seed=11, petro_th50=3.0)
    assert a.shape == galaxy.shape and a.dtype == np.uint8
    assert np.array_equal(a, b) and ra == rb
    if spec != "control":
        c, _ = corrupt(galaxy, spec, seed=12, petro_th50=3.0)
        assert not np.array_equal(a, c)


def test_float_and_torch_inputs_keep_their_type(galaxy):
    f = galaxy.astype(np.float32) / 255
    out, _ = corrupt(f, "noise:mild", seed=0)
    assert out.dtype == np.float32 and out.shape == f.shape and 0 <= out.min() and out.max() <= 1
    t = torch.from_numpy(galaxy)
    out_t, _ = corrupt(t, "noise:mild", seed=0)
    assert torch.is_tensor(out_t) and out_t.dtype == torch.uint8
    assert np.array_equal(out_t.numpy(), corrupt(galaxy, "noise:mild", seed=0)[0])


def test_input_is_not_modified(galaxy):
    before = galaxy.copy()
    corrupt(galaxy, "mixed:severe", seed=5)
    assert np.array_equal(galaxy, before)


def test_derive_seed_is_stable_and_distinct():
    assert derive_seed(0, "J1", "noise_mild") == derive_seed(0, "J1", "noise_mild")
    assert len({derive_seed(0, g, s) for g in ("J1", "J2") for s in ("a", "b")}) == 4
    assert 0 <= derive_seed("x") < 2**63


# ------------------------------------------------------------------------------------------ validation

@pytest.mark.parametrize("bad", [
    lambda: SkyNoise("extreme"),
    lambda: SkyNoise("mild", depth_factor=0.5),
    lambda: SkyNoise("mild", bands="xyz"),
    lambda: SkyNoise("mild", bands="gg"),
    lambda: SkyNoise("mild", unknown=1.0),
    lambda: PSFBlur("mild", extra_fwhm_arcsec=(1.0, 0.5)),
    lambda: PSFBlur("mild", extra_fwhm_arcsec=-1.0),
    lambda: StarInjection("mild", bands="one"),
    lambda: StarInjection("mild", beta=1.0),
    lambda: RandomApply(SkyNoise(), p=1.5),
    lambda: OneOf([]),
    lambda: OneOf([SkyNoise()], weights=[0.0]),
    lambda: SomeOf([SkyNoise()], min_count=2),
    lambda: RandomCombination(families=["noise", "noise"]),
    lambda: RandomCombination(families=["blur"]),
    lambda: RandomCombination(severities=["huge"]),
    lambda: RandomCombination(p_one_band=2.0),
    lambda: parse_spec("noise"),
    lambda: parse_spec("noise:huge"),
    lambda: parse_spec("blur:mild"),
    lambda: parse_spec("mixed:mild:z"),
])
def test_invalid_parameters_raise(bad):
    with pytest.raises(ValueError):
        bad()


def test_invalid_images_raise(galaxy):
    with pytest.raises(ValueError):
        corrupt(galaxy[:1], "noise:mild", seed=0)
    with pytest.raises(TypeError):
        corrupt(galaxy.astype(np.int32), "noise:mild", seed=0)
    with pytest.raises(ValueError):
        corrupt(galaxy, "noise:mild", seed=-1)


# ----------------------------------------------------------------------------------- bands and records

def test_band_specific_noise_only_touches_that_band(galaxy):
    out, rec = corrupt(galaxy, SkyNoise("severe", bands="z"), seed=0)
    assert rec[0]["bands_affected"] == "z"
    assert not np.array_equal(out[0], galaxy[0])                       # R channel holds z
    assert np.array_equal(out[1:], galaxy[1:])


def test_trail_defaults_to_one_band(galaxy):
    _, rec = corrupt(galaxy, "trail:severe", seed=0)
    assert len(rec[0]["bands_affected"]) == 1


def test_records_are_complete_and_json_serialisable(galaxy):
    _, records = corrupt(galaxy, "mixed:severe", seed=9, petro_th50=4.0)
    assert records
    for r in records:
        assert {"corruption", "severity", "params", "seed", "bands_affected", "overlap_target",
                "source_type"} <= r.keys()
        assert r["seed"] == 9
        json.dumps(r)


def test_overlap_flag_follows_separation(galaxy):
    _, near = corrupt(galaxy, StarInjection("severe", separation_r50=0.5), seed=0, petro_th50=3.0)
    _, far = corrupt(galaxy, StarInjection("mild", separation_r50=5.0), seed=0, petro_th50=3.0)
    assert near[0]["overlap_target"] is True and far[0]["overlap_target"] is False


def test_noise_reaches_the_requested_depth():
    img = synthetic_galaxy(size=256, sky_sigma=0.3, seed=4)
    out, rec = corrupt(img, SkyNoise("moderate", depth_factor=2.0), seed=0)
    s0 = ImageContext.measure(GZD5_DISPLAY.to_linear(img / 255.0)).sigma
    s1 = ImageContext.measure(GZD5_DISPLAY.to_linear(out / 255.0)).sigma
    assert np.allclose(s1 / s0, 2.0, rtol=0.15)


def test_psf_blur_restores_the_sky_noise():
    img = synthetic_galaxy(size=256, sky_sigma=0.3, seed=5)
    out, _ = corrupt(img, PSFBlur("severe"), seed=0, petro_th50=3.0)
    s0 = ImageContext.measure(GZD5_DISPLAY.to_linear(img / 255.0)).sigma
    s1 = ImageContext.measure(GZD5_DISPLAY.to_linear(out / 255.0)).sigma
    assert np.allclose(s1, s0, rtol=0.15)


# ----------------------------------------------------------------------------------------- composition

def test_compose_sorts_into_physical_order(galaxy):
    _, rec = corrupt(galaxy, Compose([SkyNoise("mild"), StarInjection("mild"), PSFBlur("mild")]), seed=0)
    assert [r["corruption"] for r in rec] == ["star", "psf", "noise"]


def test_random_apply_probability_extremes(galaxy):
    assert corrupt(galaxy, RandomApply(SkyNoise(), p=0.0), seed=0)[1] == []
    assert len(corrupt(galaxy, RandomApply(SkyNoise(), p=1.0), seed=0)[1]) == 1


def test_one_of_applies_exactly_one(galaxy):
    op = OneOf([SkyNoise("mild"), PSFBlur("mild"), SatelliteTrail("mild")])
    names = {corrupt(galaxy, op, seed=s)[1][0]["corruption"] for s in range(20)}
    assert all(len(corrupt(galaxy, op, seed=s)[1]) == 1 for s in range(5))
    assert len(names) > 1


def test_some_of_respects_min_count(galaxy):
    op = SomeOf([SkyNoise("mild"), PSFBlur("mild")], p=0.0, min_count=1)
    assert all(len(corrupt(galaxy, op, seed=s)[1]) == 1 for s in range(5))


def test_random_combination_draws_one_to_all_distinct_families(galaxy):
    op = RandomCombination()
    counts, severities = set(), set()
    for s in range(60):
        rec = corrupt(galaxy, op, seed=s, petro_th50=3.0)[1]
        names = [r["corruption"] for r in rec]
        assert 1 <= len(names) <= 5 and len(set(names)) == len(names)
        stages = [{"star": 0, "trail": 1, "psf": 2, "background": 3, "noise": 4}[n] for n in names]
        assert stages == sorted(stages)                                 # physical order
        counts.add(len(names))
        severities |= {r["severity"] for r in rec}
    assert counts == {1, 2, 3, 4, 5} and severities == {"mild", "moderate", "severe"}


# ------------------------------------------------------------------------------------ pipeline adapter

def test_transform_adapter_keeps_labels_and_records(galaxy):
    target = {"bar": torch.tensor([1.0, 2.0, 3.0])}
    sample = Sample(image=torch.from_numpy(galaxy), target={k: v.clone() for k, v in target.items()},
                    meta={"test_id": 7, "petro_th50": 3.0})
    out = Corrupt(CorruptConfig(spec="star:moderate", seed=0))(sample)
    assert torch.equal(out.target["bar"], target["bar"])
    assert out.meta["test_id"] == 7 and out.meta["corruptions"][0]["corruption"] == "star"
    assert out.image.shape == galaxy.shape


# ------------------------------------------------------------------------------------------- benchmark

def test_build_test_c_writes_one_reproducible_set(tmp_path):
    paths = ["J000/J000001.00+000001.0.png", "J112/J112953.88-000427.4.png", "J200/J200000.00+100000.0.png"]
    images = [synthetic_galaxy(size=96, r50_px=8, seed=i) for i in range(3)]
    loader = lambda i: Galaxy(test_id=i, iauname=paths[i][5:-4], path=paths[i], image=images[i].copy(), petro_th50=3.0)

    m1 = build_test_c(3, loader, tmp_path / "a", base_seed=1, log=lambda *_: None)
    build_test_c(3, loader, tmp_path / "b", base_seed=1, log=lambda *_: None)
    assert m1["n_galaxies"] == 3 and m1["spec"] == "random"
    assert sorted(f.name for f in (tmp_path / "a").iterdir()) == [
        "corruptions.parquet", *[f"gz_decals_dr5_png_part{p}.zip" for p in range(1, 5)], "manifest.json"]
    for p in range(1, 5):
        za = zipfile.ZipFile(tmp_path / "a" / f"gz_decals_dr5_png_part{p}.zip")
        zb = zipfile.ZipFile(tmp_path / "b" / f"gz_decals_dr5_png_part{p}.zip")
        assert za.namelist() == zb.namelist()
        assert all(za.read(n) == zb.read(n) for n in za.namelist())
    assert zipfile.ZipFile(tmp_path / "a" / "gz_decals_dr5_png_part2.zip").namelist() == [paths[1]]
    rows = pd.read_parquet(tmp_path / "a" / "corruptions.parquet")
    assert set(rows["test_id"]) == {0, 1, 2}
    assert (rows.groupby("test_id").size() == rows.groupby("test_id")["n_corruptions"].first()).all()
    assert (rows["seed"] == rows["iauname"].map(lambda n: derive_seed(1, n))).all()
    with pytest.raises(FileExistsError):
        build_test_c(3, loader, tmp_path / "a", log=lambda *_: None)
