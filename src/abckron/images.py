"""Prepared images of a field: reading and consistency checks.

The prepared images (`[images]` of the config) are FITS files on one pixel grid: the Kron image and
its error, the detection image and its error, the valid-pixel mask, the release segmentation (noise
model only) and the PSFs. Images are read into C-contiguous arrays in native byte order, which SEP
needs; FITS data are big-endian.
"""
from __future__ import annotations

import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from abckron.config import Config
from abckron.detect import native

log = logging.getLogger(__name__)

PIXEL_SCALE_RTOL = 1e-3       # tolerance of the config pixel scale against the WCS
UNIT_RTOL = 1e-3              # tolerance of a configured unit against BUNIT
AB_NJY = 31.4                 # AB zero point of 1 nJy


def kron_unit_njy(cfg: Config) -> float:
    """Unit of the Kron image in nJy, from `[field] zeropoint_ab` (1 for 31.4, 10 for 28.9): the unit of every flux
    that abckron measures and writes."""
    return float(10 ** (-0.4 * (cfg.field.zeropoint_ab - AB_NJY)))


def kron_unit(cfg: Config) -> u.UnitBase:
    """The Kron image unit as an astropy unit (nJy, 10 nJy, ...) for BUNIT and output columns."""
    v = kron_unit_njy(cfg)
    return u.nJy if np.isclose(v, 1.0, rtol=UNIT_RTOL) else u.Unit(f"{v:.6g} nJy")


def catalog_to_kron(cfg: Config) -> float:
    """The release catalog's flux unit (`[catalog] flux_unit_njy`) in the Kron image unit."""
    return float(cfg.catalog.flux_unit_njy) / kron_unit_njy(cfg)


def bunit_njy(path: str | Path) -> float | None:
    """Unit of a FITS image in nJy from its BUNIT, or None if it has none.

    Raises:
        ValueError: BUNIT is not a flux density per pixel.
    """
    bunit = fits.getheader(Path(path)).get("BUNIT")
    if bunit is None or not str(bunit).strip():
        return None
    try:
        return float(u.Unit(bunit).to(u.nJy))
    except (ValueError, u.UnitConversionError) as e:
        raise ValueError(f"{path}: BUNIT {bunit!r} is not a flux density per pixel") from e


def check_unit(path: str | Path, unit_njy: float, key: str) -> None:
    """Compare the unit that the configuration gives an image (`key`, in nJy) with its BUNIT.

    Raises:
        ValueError: BUNIT differs by more than UNIT_RTOL (relative); an image without BUNIT is logged.
    """
    have = bunit_njy(path)
    if have is None:
        log.warning("%s has no BUNIT: its unit, %g nJy from %s, is not checked", path, unit_njy, key)
        return
    if not np.isclose(have, unit_njy, rtol=UNIT_RTOL, atol=0):
        raise ValueError(f"{path}: BUNIT {fits.getheader(Path(path))['BUNIT']!r} is {have:g} nJy, but {key} gives "
                         f"{unit_njy:g} nJy")


def read_image(path: str | Path, dtype: type = np.float32, slices: tuple[slice, slice] | None = None) -> np.ndarray:
    """First image HDU of a FITS file (or its `slices`) as a C-contiguous native-order array of `dtype`."""
    data = fits.getdata(Path(path), memmap=True)
    if slices is not None:
        if slices[0].stop is not None and (slices[0].stop > data.shape[0] or slices[1].stop > data.shape[1]):
            raise ValueError(f"[images] section {slices} leaves {Path(path).name} ({data.shape[1]} x {data.shape[0]} px)")
        data = data[slices]
    return native(data, dtype)


def image_wcs(path: str | Path, slices: tuple[slice, slice] | None = None) -> WCS | None:
    """Celestial WCS of a FITS image (of its `slices`), or None if its header has none."""
    w = WCS(fits.getheader(Path(path)))
    if not w.has_celestial:
        return None
    return w.celestial[slices] if slices is not None and slices[0].stop is not None else w.celestial


def check_pixel_scale(path: str | Path, pixel_scale_arcsec: float) -> None:
    """Compare the configured pixel scale with the image WCS.

    Raises:
        ValueError: the WCS pixel scale differs by more than PIXEL_SCALE_RTOL (relative).
    """
    w = image_wcs(path)
    if w is None:
        log.warning("%s has no celestial WCS: pixel scale %.4f arcsec not checked", path, pixel_scale_arcsec)
        return
    scales = proj_plane_pixel_scales(w) * 3600.0
    if not np.allclose(scales, pixel_scale_arcsec, rtol=PIXEL_SCALE_RTOL, atol=0):
        raise ValueError(f"{path}: WCS pixel scale {scales} arcsec differs from [field] pixel_scale_arcsec "
                         f"{pixel_scale_arcsec}")


def load_images(cfg: Config, names: dict[str, type]) -> dict[str, np.ndarray]:
    """Read images of `[images]` and check that they share one shape and the configured pixel scale.

    Args:
        cfg: configuration.
        names: image key of `[images]` (e.g. "kron") -> dtype of the returned array.

    Returns:
        image key -> array.
    """
    out: dict[str, np.ndarray] = {}
    for name, dtype in names.items():
        path = cfg.image_path(name)
        out[name] = read_image(path, dtype, cfg.images.slices)
        log.info("read %s: %s %s", name, path, out[name].shape)
    shapes = {k: v.shape for k, v in out.items()}
    if len(set(shapes.values())) > 1:
        raise ValueError(f"prepared images differ in shape: {shapes}")
    check_pixel_scale(cfg.image_path(next(iter(names))), cfg.field.pixel_scale_arcsec)
    if "kron" in names:
        check_unit(cfg.image_path("kron"), kron_unit_njy(cfg), "[field] zeropoint_ab")
    return out


PREPARED_IMAGES = ("kron", "kron_err", "detect_sci", "detect_err", "valid", "segmap_noise")
PSF_IMAGES = ("psf_matched", "psf_native")


def check_prepared(cfg: Config) -> list[str]:
    """Problems of a configuration's files (`abckron config --check`); an empty list if none.

    Checks: every prepared image and PSF exists; the images share one shape (FITS headers only); the WCS
    pixel scale of the Kron image equals `[field] pixel_scale_arcsec`; the PSFs are odd squares; `ee_floors`
    is given for `ee_norm = "floors"`; the catalog has the columns `measure` reads; a frozen kernel file exists.
    """
    from abckron.measure import open_catalog, catalog_columns

    problems: list[str] = []
    shapes = {}
    for name in PREPARED_IMAGES + PSF_IMAGES:
        if name == "detect_err" and cfg.detection.image != "linear":      # a multi-band detection image has none
            continue
        path = cfg.image_path(name)
        if not path.is_file():
            problems.append(f"[images] {name}: {path} does not exist")
            continue
        hdr = fits.getheader(path)
        shape = tuple(hdr.get(f"NAXIS{i}") for i in (2, 1))
        if name in PSF_IMAGES:
            if shape[0] != shape[1] or not shape[0] or shape[0] % 2 == 0:
                problems.append(f"[images] {name}: PSF must be an odd square, got {shape}")
        else:
            shapes[name] = shape
    if len(set(shapes.values())) > 1:
        problems.append(f"prepared images differ in shape: {shapes}")
    if "kron" in shapes:
        try:
            check_pixel_scale(cfg.image_path("kron"), cfg.field.pixel_scale_arcsec)
        except ValueError as e:
            problems.append(str(e))
    p = cfg.photometry
    if p.ee_norm == "floors" and len(p.ee_floors) != len(p.aperture_diameters_arcsec):
        problems.append("[photometry] ee_norm = 'floors' needs ee_floors, one per aperture (abckron floors --catalog)")
    if cfg.catalog.path:
        path = cfg.path(cfg.catalog.path)
        if not path.is_file():
            problems.append(f"[catalog] path: {path} does not exist")
        else:
            lacking = [c for c in catalog_columns(cfg) if c not in open_catalog(path).colnames]
            if lacking:
                problems.append(f"[catalog] {path.name} lacks the columns {lacking}")
    if cfg.kernel.mode == "frozen" and not cfg.path(cfg.kernel.path).is_file():
        problems.append(f"[kernel] path: {cfg.path(cfg.kernel.path)} does not exist (mode 'frozen')")
    return problems
