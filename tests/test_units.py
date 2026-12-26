"""Units of the band images, the Kron image and the catalog: an injection of magnitude m adds to every band the
flux of a real source of magnitude m, whatever unit the Kron image is in (`[field] zeropoint_ab`), and a BUNIT
header that disagrees with the configuration stops the run."""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

pytest.importorskip("onecat")

from abckron.config import CatalogConfig, Config, DetectionConfig, FieldConfig, ImagesConfig, MultibandConfig

BANDS = ("f150w", "f277w", "f444w")
KRON = ("f277w", "f444w")
SIGMAS = {"f150w": 1.0, "f277w": 1.6, "f444w": 2.0}          # native PSF sigma (px); the Kron bands are matched to 2.0
N, RMS = 200, 0.05                                            # image side (px), noise per pixel (band unit)
BAND_UNIT = "10nJy"                                           # DJA mosaics; aperpy writes this BUNIT


def _gauss(n: int, sigma: float) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - n // 2
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()


def _write(path: Path, data: np.ndarray, bunit: str | None) -> None:
    hdu = fits.PrimaryHDU(np.asarray(data, np.float32))
    if bunit:
        hdu.header["BUNIT"] = bunit
    hdu.writeto(path)


@pytest.fixture(scope="module")
def field(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, object]:
    """Native bands in 10 nJy (white noise, one point source, PSF per band), onecat's G with its meta, the matched
    Kron bands and their stack (aperpy's Kron image, also in 10 nJy)."""
    from onecat import Bands, DetectConfig, DetectionImage, default_bank
    from onecat.io import write_detection
    from scipy.signal import fftconvolve

    root = tmp_path_factory.mktemp("units")
    rng = np.random.default_rng(7)
    point = np.zeros((N, N))
    point[60, 50] = 30.0
    scis, whts = {}, {}
    for b in BANDS:
        psf = _gauss(41, SIGMAS[b])
        _write(root / f"{b}_psf.fits", psf, None)
        scis[b] = (fftconvolve(point, psf, mode="same") + rng.normal(0, RMS, (N, N))).astype(np.float32)
        whts[b] = np.full((N, N), 1 / RMS**2, np.float32)
        _write(root / f"{b}_sci.fits", scis[b], BAND_UNIT)
        _write(root / f"{b}_wht.fits", whts[b], None)
        if b in KRON:
            _write(root / f"{b}_matched_sci.fits", fftconvolve(point, _gauss(41, 2.0), mode="same"), BAND_UNIT)
            _write(root / f"{b}_matched_wht.fits", whts[b], None)
    det = DetectionImage.build(Bands.from_arrays(scis, whts=whts), default_bank(list(BANDS)),
                               DetectConfig(null_draws=100))
    (root / "prepared").mkdir()
    write_detection(det, root / "prepared" / "g.fits")
    kron = np.mean([fits.getdata(root / f"{b}_matched_sci.fits") for b in KRON], axis=0)
    _write(root / "prepared" / "kron.fits", kron, BAND_UNIT)
    _write(root / "prepared" / "kron_nounit.fits", kron, None)
    return root, Bands.from_arrays(scis, whts=whts)


def _config(root: Path, zeropoint: float, unit_njy: float = 10.0, kron: str = "kron.fits") -> Config:
    import onecat.io

    thresh = onecat.io.read_detection(root / "prepared" / "g.fits", images=False).thresh_sigma
    return dataclasses.replace(
        Config(), base_dir=str(root), field=FieldConfig(zeropoint_ab=zeropoint),
        images=ImagesConfig(dir="prepared", detect_sci="g.fits", kron=kron),
        detection=DetectionConfig(image="onecat", thresh=float(thresh)),
        multiband=MultibandConfig(dir=".", bands=BANDS, psf="{band}_psf.fits", kron_bands=KRON,
                                  kron_sci="{band}_matched_sci.fits", kron_wht="{band}_matched_wht.fits",
                                  unit_njy=unit_njy, sed="flat"))


@pytest.mark.parametrize("zeropoint", [28.9, 31.4])            # Kron image in 10 nJy (aperpy's) or in nJy
def test_an_injection_adds_the_flux_of_a_real_source_of_its_magnitude(field, zeropoint: float) -> None:
    """[multiband] unit_njy is the bands' unit in nJy, [field] zeropoint_ab that of the Kron image: an injection of
    magnitude m in the Kron image raises G as a real point source of magnitude m in the bands does."""
    from onecat import Bands, DetectionImage
    from onecat.inject import render_unit_bands

    from abckron.multiband import open_multiband

    root, bands = field
    multi = open_multiband(_config(root, zeropoint))
    h, xc, yc = 30, 130, 120                                       # stamp half size and center (full image, px)
    sl = (slice(yc - h, yc + h + 1), slice(xc - h, xc + h + 1))
    native, rmss = multi.window(sl)
    mag = 24.0
    fluxes, _ = multi.band_fluxes(10 ** (-0.4 * (mag - zeropoint)), rmss, h, h, 0.0, zeropoint)
    source = ("point", 0.0, 1.0, 1.0, 0.0, float(h), float(h))
    before, after = multi.detection_pair(native, rmss, fluxes, None, source=source)
    # a real point source of the same magnitude in the full bands (band unit 10 nJy: AB zero point 28.9)
    real = 10 ** (-0.4 * (mag - 28.9))
    full = render_unit_bands("point", 0.0, 1.0, 1.0, 0.0, float(xc), float(yc), (N, N), multi.psfs)
    scis = {b: bands.read_band(i)[0] + np.float32(real) * full[i] for i, b in enumerate(BANDS)}
    whts = {b: bands.read_band(i)[1] for i, b in enumerate(BANDS)}
    g_real = DetectionImage.build(Bands.from_arrays(scis, whts=whts), multi.det.bank, like=multi.det).g
    assert after[h, h] - before[h, h] > 100                         # a bright source
    assert after[h, h] == pytest.approx(float(g_real[yc, xc]), rel=0.02)


def test_band_units_from_the_headers_must_match_the_configuration(field) -> None:
    from abckron.multiband import open_multiband

    root, _ = field
    with pytest.raises(ValueError, match="BUNIT"):
        open_multiband(_config(root, 28.9, unit_njy=1.0))           # the bands say 10 nJy


def test_kron_image_unit_from_its_header_must_match_the_zero_point(field, caplog) -> None:
    from abckron.images import load_images

    root, _ = field
    assert load_images(_config(root, 28.9), {"kron": np.float32})["kron"].shape == (N, N)
    with pytest.raises(ValueError, match="BUNIT"):
        load_images(_config(root, 31.4), {"kron": np.float32})     # 10 nJy read as nJy: 2.5 mag off
    with caplog.at_level(logging.WARNING):
        load_images(_config(root, 31.4, kron="kron_nounit.fits"), {"kron": np.float32})
    assert "no BUNIT" in caplog.text


@pytest.mark.parametrize(("zeropoint", "factor"), [(31.4, 10.0), (28.9, 1.0)])
def test_catalog_fluxes_in_the_kron_image_unit(zeropoint: float, factor: float) -> None:
    """aperpy's catalog (10 nJy) in the Kron image's unit, for check-catalog."""
    from abckron.images import catalog_to_kron

    cfg = dataclasses.replace(Config(), field=FieldConfig(zeropoint_ab=zeropoint),
                              catalog=CatalogConfig(flux_unit_njy=10.0))
    assert catalog_to_kron(cfg) == pytest.approx(factor)


@pytest.mark.parametrize(("zeropoint", "label"), [(31.4, "nJy"), (28.9, "10 nJy")])
def test_output_unit_is_the_kron_image_unit(zeropoint: float, label: str) -> None:
    import astropy.units as u

    from abckron.images import kron_unit

    unit = kron_unit(dataclasses.replace(Config(), field=FieldConfig(zeropoint_ab=zeropoint)))
    assert unit.to(u.nJy) == pytest.approx(10 ** (-0.4 * (zeropoint - 31.4)))
    assert unit.to_string() == label
