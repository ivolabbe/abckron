"""A multi-band detection image (positive chi-mean, `[detection] image = "chi_pos"`) on mock bands: prepare, the
stamp rebuild against the full image, the source in the Kron image, measure and injection trials."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

pytest.importorskip("onecat")

from abckron.config import (
    Config,
    DetectionConfig,
    ImagesConfig,
    InjectConfig,
    MultibandConfig,
    NoiseConfig,
    PrepareConfig,
    RDesignConfig,
)

BANDS = ("f814w", "f150w", "f277w", "f444w")
N, SIGMA, RMS, UNIT = 700, 1.7, 0.05, 10.0          # px, PSF sigma (px), pixel rms (band unit), band unit (nJy)
STARS = [(x, y) for x in range(150, N - 100, 130) for y in range(150, N - 100, 130)]
STAR_FLUX = 200.0                                    # band unit: 2000 nJy in every band


def _gauss(n: int, x0: float, y0: float) -> np.ndarray:
    y, x = np.mgrid[:n, :n]
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * SIGMA**2)) / (2 * np.pi * SIGMA**2)


def _config(root: Path, sed: str = "population") -> Config:
    return dataclasses.replace(
        Config(), base_dir=str(root), images=ImagesConfig(dir="prepared", detect_sci="chi_pos.fits"),
        detection=DetectionConfig(image="chi_pos", thresh=6.0),
        multiband=MultibandConfig(dir=".", bands=BANDS, psf="psf.fits", unit_njy=UNIT, sed=sed),
        prepare=PrepareConfig(erode_pix=21), noise=NoiseConfig(n_apertures=3000),
        inject=InjectConfig(block_pix=175, R=RDesignConfig(mag=(24.0, 26.5))))


@pytest.fixture(scope="module")
def field(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """Mock bands (white noise, 16 point sources with flat f_nu), prepared for the positive chi-mean."""
    from abckron.prepare import prepare

    root = tmp_path_factory.mktemp("multiband")
    rng = np.random.default_rng(11)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-0.04 / 3600, 0.04 / 3600]
    w.wcs.crval, w.wcs.crpix = [34.0, -5.0], [N / 2, N / 2]
    hdr = w.to_header()
    stars = sum(STAR_FLUX * _gauss(N, x + 0.3, y - 0.2) for x, y in STARS)
    for b in BANDS:
        fits.PrimaryHDU((stars + rng.normal(0, RMS, (N, N))).astype(np.float32), header=hdr).writeto(root / f"{b}_sci.fits")
        fits.PrimaryHDU(np.full((N, N), 1 / RMS**2, np.float32), header=hdr).writeto(root / f"{b}_wht.fits")
    fits.PrimaryHDU(_gauss(41, 20, 20).astype(np.float32)).writeto(root / "psf.fits")
    cfg = _config(root)
    prepare(cfg)
    return cfg


def test_prepare_writes_the_detection_and_kron_images(field: Config) -> None:
    from abckron.images import check_prepared
    from abckron.prepare import prepare

    out, im = field.path(field.images.dir), field.images
    for name in (im.kron, im.kron_err, im.detect_sci, "chi_pos_meta.json", im.valid, im.psf_matched, im.psf_native,
                 im.segmap_noise, "prepare.json"):
        assert (out / name).exists(), name
    assert not (out / im.detect_err).exists() and not any("[images]" in p for p in check_prepared(field))
    kron, kerr = fits.getdata(out / im.kron), fits.getdata(out / im.kron_err)
    assert np.median(kerr) == pytest.approx(RMS * UNIT / np.sqrt(3), rel=1e-4)       # three bands redward of 1 micron
    assert kron.sum() == pytest.approx(len(STARS) * STAR_FLUX * UNIT, rel=0.02)
    assert fits.getdata(out / im.segmap_noise).max() == len(STARS) and fits.getdata(out / im.valid).mean() > 0.8
    with pytest.raises(FileExistsError):
        prepare(field)


def test_stamp_rebuild_equals_the_full_detection_image(field: Config) -> None:
    from abckron.multiband import Multiband

    m = Multiband.open(field)
    full = fits.getdata(field.image_path("detect_sci"))
    sl = (slice(150, 471), slice(120, 441))
    scis, rmss = m.window(sl)
    before, after = m.detection_pair(scis, rmss, np.zeros(len(BANDS)), np.zeros((321, 321)))
    e = 8                                             # the smoothing kernel reaches 6 px from the stamp edge
    assert np.allclose(before[e:-e, e:-e], full[sl][e:-e, e:-e], atol=1e-4)
    assert np.array_equal(before, after)
    assert before[10, 30] == pytest.approx(full[160, 150], abs=1e-4) and full.max() > 100


def test_source_in_the_kron_image_and_band_fluxes(field: Config) -> None:
    from abckron.multiband import Multiband, stack_flux

    m = Multiband.open(field)
    sl = (slice(150, 471), slice(120, 441))
    _, rmss = m.window(sl)
    prof = _gauss(321, 160.3, 159.6)
    ivar = np.full(len(BANDS), 1 / (RMS * UNIT) ** 2)
    for sed_u in (0.05, 0.5, 0.97):
        fluxes, k = m.band_fluxes(300.0, rmss, 160, 160, sed_u, 31.4)
        assert 0 <= k < 15 and stack_flux(fluxes, ivar, m.weights) == pytest.approx(300.0)
        assert fluxes / fluxes[-1] == pytest.approx(m.seds[k] / m.seds[k][-1])
        model = m.kron_model(rmss, fluxes, prof)
        assert model == pytest.approx(300.0 * prof, rel=1e-5, abs=1e-9)             # uniform depth: total x profile
    assert m.band_fluxes(300.0, rmss, 160, 160, 0.0, 31.4)[1] != m.band_fluxes(300.0, rmss, 160, 160, 0.999, 31.4)[1]
    flat = Multiband.open(_config(Path(field.base_dir), sed="flat"))
    fluxes, k = flat.band_fluxes(300.0, rmss, 160, 160, 0.3, 31.4)
    assert k == -1 and fluxes == pytest.approx(np.full(len(BANDS), 300.0))


def test_measure_and_injection_trials(field: Config, tmp_path: Path) -> None:
    from abckron.inject.design import make_design
    from abckron.inject.run import design_for, run_trials, scored_mask
    from abckron.measure import measure
    from abckron.noise import load_noise, run_noise

    noise = load_noise(run_noise(field, tmp_path / "runs", "test") / "noise_model.json")
    t, seg = measure(field, noise)
    assert len(t) == len(STARS) and seg.max() == len(STARS) and np.all(t["det_peak"] > 100)
    assert np.asarray(t["f_d070"], float) == pytest.approx(STAR_FLUX * UNIT, rel=0.05)     # 0.7" holds a PSF of 1.7 px

    valid = fits.getdata(field.image_path("valid"))
    design = design_for("R", 24, 5, valid, field)
    plain = make_design("R", 24, 5, valid, field.inject)
    same = [np.array_equal(np.asarray(design[c]), np.asarray(plain[c]), equal_nan=design[c].dtype.kind == "f")
            for c in plain.colnames]                  # sed_u is drawn last: the other columns do not change
    assert "sed_u" in design.colnames and all(same)
    out = run_trials(design, field, noise)
    ok = scored_mask(out)
    assert ok.sum() >= 20 and np.all(out["sed_class"][out["detected"]] >= 0) and "sed_u" in out.colnames
    assert len(set(out["sed_class"].tolist())) > 3 and np.all(out["det_peak"][ok] > field.detection.thresh)
    ratio = np.asarray(out["f_auto"], float)[ok] / np.asarray(out["true_total_njy"], float)[ok]
    assert np.median(ratio) == pytest.approx(0.9, abs=0.12)
    point = ok & (np.asarray(out["kind"]) == "point")
    big = np.asarray(out["f_d070"], float) / np.asarray(out["true_total_njy"], float)
    assert not point.any() or np.all(np.abs(big[point] - 1) < 0.1)

    flat = _config(Path(field.base_dir), sed="flat")
    d_flat = design_for("R", 6, 5, valid, flat)
    o_flat = run_trials(d_flat, flat, noise)
    assert "sed_u" not in d_flat.colnames and np.all(o_flat["sed_class"] == -1) and o_flat["detected"].sum() >= 5


def test_config_guards_and_hashes() -> None:
    base = Config()
    multi = dataclasses.replace(base, detection=DetectionConfig(image="chi_pos"), multiband=MultibandConfig(bands=BANDS))
    assert multi.sha256() != base.sha256() and multi.measurement_sha256() != base.measurement_sha256()
    moved = dataclasses.replace(multi, multiband=MultibandConfig(bands=BANDS, dir="elsewhere"))
    assert moved.sha256() == multi.sha256() and moved.measurement_sha256() == multi.measurement_sha256()
    with pytest.raises(ValueError, match="needs the bands"):
        dataclasses.replace(base, detection=DetectionConfig(image="chi_pos"))
    with pytest.raises(ValueError, match="image must be one of"):
        DetectionConfig(image="chi")
    with pytest.raises(ValueError, match="kron_weights"):
        MultibandConfig(bands=BANDS, kron_weights=(1.0, 1.0))
