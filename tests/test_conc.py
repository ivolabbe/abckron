"""Concentration feature conc = log10 f(D) / f(conc_factor x D), measured by abckron (method v4.1)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from abckron.config import Config, FieldConfig, PhotometryConfig
from abckron.measure import conc_columns, extra_aperture_items, photometry, photometry_mask


def _cfg(method: str = "v4.1", **phot) -> Config:
    return Config(field=FieldConfig(method_version=method), photometry=PhotometryConfig(**phot))


def test_conc_apertures_are_parameters_not_the_aperture_set():
    assert conc_columns(_cfg()) == ("f_d020", "f_d040")
    assert extra_aperture_items(_cfg()) == [("f_d040", pytest.approx(5.0))]      # 0.40" / 2 / 0.04" per px
    assert conc_columns(_cfg(conc_diameter_arcsec=0.16, conc_factor=2.5)) == ("f_d016", "f_d040")
    # an aperture set whose two smallest apertures are 0.20" and 0.21" does not change the feature
    cfg = _cfg(aperture_diameters_arcsec=(0.20, 0.21, 0.32, 0.48, 0.70, 1.00, 1.40))
    assert conc_columns(cfg) == ("f_d020", "f_d040") and [c for c, _ in extra_aperture_items(cfg)] == ["f_d040"]
    # inside the set: nothing extra to measure
    assert extra_aperture_items(_cfg(aperture_diameters_arcsec=(0.20, 0.32, 0.40, 0.70, 1.00, 1.40))) == []


def test_models_before_v41_keep_apertures_one_and_three():
    assert conc_columns(_cfg("v4.0")) == ("f_d020", "f_d048") and extra_aperture_items(_cfg("v4.0")) == []
    assert conc_columns(Config()) == ("f_d020", "f_d048")                         # default method v2.1


def test_conc_settings_are_validated_and_hashed_only_when_changed():
    with pytest.raises(ValueError):
        PhotometryConfig(conc_factor=1.0)
    with pytest.raises(ValueError):
        PhotometryConfig(conc_diameter_arcsec=0.0)
    base = Config()
    assert base.sha256() == dataclasses.replace(base, photometry=PhotometryConfig()).sha256()
    assert base.sha256() != dataclasses.replace(base, photometry=PhotometryConfig(conc_factor=2.5)).sha256()
    assert base.measurement_sha256() != dataclasses.replace(
        base, photometry=PhotometryConfig(conc_factor=2.5)).measurement_sha256()


def test_photometry_measures_the_outer_concentration_aperture():
    import sep
    rng = np.random.default_rng(0)
    img = rng.normal(0, 0.01, (61, 61)).astype(np.float32)
    yy, xx = np.mgrid[:61, :61]
    img += (np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / (2 * 2.0 ** 2))).astype(np.float32)
    err = np.full_like(img, 0.01)
    seg = np.zeros(img.shape, np.int32)
    seg[(xx - 30) ** 2 + (yy - 30) ** 2 < 100] = 1
    x, y = np.array([30.0]), np.array([30.0])
    out = photometry(img, err, photometry_mask(err), seg, np.array([1], np.int32), x, y, np.array([2.0]),
                     np.array([2.0]), np.array([0.0]), _cfg())
    want, _, _ = sep.sum_circle(img, x, y, 5.0, err=err, subpix=0)
    assert out["f_d040"] == pytest.approx(want, rel=1e-9) and "f_d020" in out
    assert out["f_d020"] / out["f_d040"] < 1
