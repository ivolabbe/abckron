"""onecat's detection image G as ABC-Kron's detection (`[detection] image = "onecat"`): an injection rebuilds G in its
stamp from the native bands, each with its own PSF, and equals G of the full image with the same source added; the
source's band fluxes add up to its total in the Kron image (the stack of the PSF-matched Kron bands)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

pytest.importorskip("onecat")

from abckron.config import Config, DetectionConfig, ImagesConfig, MultibandConfig

BANDS = ("f150w", "f277w", "f444w")
KRON = ("f277w", "f444w")
SIGMAS = {"f150w": 1.0, "f277w": 1.6, "f444w": 2.0}          # native PSF sigma (px); the Kron bands are matched to 2.0
N, RMS, UNIT = 300, 0.05, 10.0


def _gauss(n: int, sigma: float) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - n // 2
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()


@pytest.fixture(scope="module")
def field(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, object]:
    """Native bands (white noise, three point sources, PSF per band), onecat's G with its meta, the Kron bands."""
    from onecat import Bands, DetectConfig, DetectionImage, default_bank
    from onecat.io import write_detection
    from scipy.signal import fftconvolve

    root = tmp_path_factory.mktemp("onecat_det")
    rng = np.random.default_rng(5)
    point = np.zeros((N, N))
    for x, y in ((80, 90), (200, 120), (150, 230)):
        point[y, x] = 30.0
    regions = np.zeros((N, N), np.int32)
    regions[:, N // 2:] = 1
    scis, whts = {}, {}
    for b in BANDS:
        psf = _gauss(41, SIGMAS[b])
        fits.PrimaryHDU(psf.astype(np.float32)).writeto(root / f"{b}_psf.fits")
        scis[b] = (fftconvolve(point, psf, mode="same") + rng.normal(0, RMS, (N, N))).astype(np.float32)
        whts[b] = np.full((N, N), 1 / RMS**2, np.float32)
        fits.PrimaryHDU(scis[b]).writeto(root / f"{b}_sci.fits")
        fits.PrimaryHDU(whts[b]).writeto(root / f"{b}_wht.fits")
        np.save(root / f"{b}_regions.npy", regions)
        if b in KRON:
            fits.PrimaryHDU(fftconvolve(point, _gauss(41, 2.0), mode="same").astype(np.float32)).writeto(
                root / f"{b}_matched_sci.fits")
            fits.PrimaryHDU(whts[b] * 0.8).writeto(root / f"{b}_matched_wht.fits")
    bands = Bands.from_arrays(scis, whts=whts, regions={b: regions for b in BANDS})
    det = DetectionImage.build(bands, default_bank(list(BANDS)), DetectConfig(null_draws=100, region_min_pixels=3000))
    (root / "prepared").mkdir()
    write_detection(det, root / "prepared" / "g.fits")
    cfg = dataclasses.replace(
        Config(), base_dir=str(root), images=ImagesConfig(dir="prepared", detect_sci="g.fits"),
        detection=DetectionConfig(image="onecat", thresh=float(det.thresh_sigma)),
        multiband=MultibandConfig(dir=".", bands=BANDS, psf="{band}_psf.fits", regions="{band}_regions.npy",
                                  kron_bands=KRON, kron_sci="{band}_matched_sci.fits",
                                  kron_wht="{band}_matched_wht.fits", unit_njy=UNIT, sed="flat"))
    return cfg, bands


def test_stamp_rebuild_of_g_equals_the_full_image_with_the_source(field) -> None:
    from onecat import Bands, DetectionImage
    from onecat.inject import render_unit_bands

    from abckron.multiband import OnecatMultiband, open_multiband

    cfg, bands = field
    multi = open_multiband(cfg)
    assert isinstance(multi, OnecatMultiband) and list(multi.kron_idx) == [1, 2]
    h, xc, yc = 40, 120, 160                                       # stamp half size and center (in the full image)
    sl = (slice(yc - h, yc + h + 1), slice(xc - h, xc + h + 1))
    native, rmss = multi.window(sl)
    total = 50.0                                                   # Kron image unit (nJy)
    fluxes, k = multi.band_fluxes(total, rmss, h, h, 0.0, 28.9)
    assert k == -1 and np.allclose(fluxes, total)                  # flat f_nu: every band carries the total
    source = ("sersic", 2.0, 1.0, 0.7, 0.4, h + 0.3, h - 0.2)
    before, after = multi.detection_pair(native, rmss, fluxes, None, source=source)
    # the same source in the full bands, G rebuilt everywhere
    full = render_unit_bands(*source[:5], xc + 0.3, yc - 0.2, (N, N), multi.psfs)
    scis = {b: bands.read_band(i)[0] + np.float32(fluxes[i] / UNIT) * full[i] for i, b in enumerate(BANDS)}
    whts = {b: bands.read_band(i)[1] for i, b in enumerate(BANDS)}
    g_full = DetectionImage.build(Bands.from_arrays(scis, whts=whts, regions=bands.regions), multi.det.bank,
                                  like=multi.det).g
    inner = (slice(10, -10), slice(10, -10))
    assert np.allclose(after[inner], g_full[sl][inner], atol=1e-4)
    g_data = fits.getdata(cfg.image_path("detect_sci"))
    assert np.allclose(before[inner], g_data[sl][inner], atol=1e-4)
    assert after[h, h] - before[h, h] > 3                          # the source is detected at its position


def test_kron_model_is_the_stack_of_the_matched_bands(field) -> None:
    from abckron.multiband import open_multiband

    cfg, _ = field
    multi = open_multiband(cfg)
    h = 30
    _, rmss = multi.window((slice(100, 100 + 2 * h + 1), slice(100, 100 + 2 * h + 1)))
    fluxes, _ = multi.band_fluxes(80.0, rmss, h, h, 0.0, 28.9)
    profile = np.zeros((2 * h + 1, 2 * h + 1))
    profile[h, h] = 1.0
    model = multi.kron_model(rmss, fluxes, profile)
    assert model.sum() == pytest.approx(80.0)                      # the total in the Kron image


def test_config_rejects_a_threshold_other_than_the_catalogs(field) -> None:
    from abckron.multiband import open_multiband

    cfg, _ = field
    bad = dataclasses.replace(cfg, detection=DetectionConfig(image="onecat", thresh=cfg.detection.thresh + 1))
    with pytest.raises(ValueError, match="threshold on G"):
        open_multiband(bad)
