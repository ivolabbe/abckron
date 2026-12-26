"""Prepared images from per-band science and weight images (`abckron prepare`, `[prepare]`).

The input is one science and one inverse-variance weight image per band on a common pixel grid (for example the
DJA mosaic sections written by examples/primer_uds/get_dja_cutout.py). The steps follow the preparation of the
MINERVA, UNCOVER and GLIMPSE images (docs/inputs.md):

1. Units: science times `unit_njy`, weight divided by `unit_njy`**2; pixels without finite science or a positive
   weight get 0.
2. Background: SEP background (mesh `background_mesh_pix`, 3 x 3 filter) on pixels outside the dilated SEP
   segments, subtracted per band (0 disables).
3. PSFs from the field: sources in the reference band (the last of `bands`) with f(2 px) / f(5 px) in
   `star_concentration`, magnitudes in `star_mag`, S/N within 10 pixels of at least `star_min_snr`, no
   neighbor brighter than 5% of the star within `star_isolation_pix` and full coverage around them are taken as
   unsaturated, isolated stars. Their stamps in each band are recentered (SEP windowed centroid, cubic-spline
   shift), normalized by the flux within 10 pixels and median-combined with sigma clipping, with the pixels of
   other sources' segments (reference band, dilated by 3 pixels) masked; the PSF is normalized to unit sum in a
   (2 `psf_half_pix` + 1) pixel square. Faint stars and unmasked neighbors bias the PSF wings.
4. Matching: every band is convolved with the Wiener kernel (photutils `make_wiener_kernel`, regularization
   `match_regularization`, Laplacian penalty) that takes its PSF to the reference band's; matched weights are
   1 / (kernel convolved with the error)**2.
5. Stacks: detection image = inverse-variance mean of the native bands, Kron image = inverse-variance mean of the
   matched bands, with their 1-sigma errors; their PSFs are the weighted means of the band PSFs.
6. Valid pixels: all bands with data and a binned median reference-band weight of at least `valid_weight_fraction`
   of its 99th percentile, eroded by `erode_pix`.
7. Segmentation map: SEP detection on the detection image with the `[detection]` settings, used to mask sources
   when the empty-aperture noise is measured.

Writes the files named in `[images]` into `[images] dir`, plus <band>_psf.fits and prepare.json; refuses to
overwrite.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import sep
from astropy.io import fits
from astropy.stats import mad_std, sigma_clip
from scipy.ndimage import binary_dilation, minimum_filter
from scipy.ndimage import shift as nd_shift
from scipy.signal import oaconvolve

from abckron.config import Config

log = logging.getLogger(__name__)

NORM_RADIUS_PIX = 10.0          # star stamps are normalized by their flux within this radius
STAR_BOX_HALF = 60              # full coverage required within this half size around a star


def band_paths(cfg: Config, band: str) -> tuple[Path, Path]:
    p = cfg.prepare
    root = cfg.path(p.input_dir)
    return root / p.input_pattern.format(band=band, kind="sci"), root / p.input_pattern.format(band=band, kind="wht")


def read_band(cfg: Config, band: str) -> tuple[np.ndarray, np.ndarray, fits.Header]:
    """Science (nJy) and weight (nJy^-2) of one band; invalid pixels set to 0. The science image's BUNIT, if it
    has one, must agree with `[prepare] unit_njy`."""
    from abckron.images import check_unit

    sp, wp = band_paths(cfg, band)
    check_unit(sp, cfg.prepare.unit_njy, "[prepare] unit_njy")
    with fits.open(sp) as h:
        sci = np.asarray(h[0].data, np.float64) * cfg.prepare.unit_njy
        hdr = h[0].header
    with fits.open(wp) as h:
        wht = np.asarray(h[0].data, np.float64) / cfg.prepare.unit_njy**2
    ok = np.isfinite(sci) & np.isfinite(wht) & (wht > 0)
    if not ok.any():
        raise ValueError(f"{band}: no pixel with finite science and positive weight in {sp.name}, {wp.name}")
    return np.where(ok, sci, 0.0), np.where(ok, wht, 0.0), hdr


def subtract_background(sci: np.ndarray, wht: np.ndarray, mesh: int) -> tuple[np.ndarray, dict[str, float]]:
    if mesh <= 0:
        return sci, {"background_p1": 0.0, "background_p99": 0.0}
    err = np.where(wht > 0, 1 / np.sqrt(np.where(wht > 0, wht, 1)), 0.0)
    _, seg = sep.extract(sci.astype(np.float32), thresh=1.5, err=err.astype(np.float32), minarea=5,
                         segmentation_map=True)
    mask = binary_dilation(seg > 0, iterations=7) | (wht <= 0)
    back = sep.Background(sci.astype(np.float32), mask=mask, bw=mesh, bh=mesh, fw=3, fh=3).back()
    good = wht > 0
    return np.where(good, sci - back, 0.0), {"background_p1": float(np.percentile(back[good], 1)),
                                            "background_p99": float(np.percentile(back[good], 99))}


def find_stars(cfg: Config, sci: np.ndarray, wht: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Unsaturated isolated stars on the f(2 px) / f(5 px) locus of the reference band, and the segmentation map
    (SEP, 1.5 sigma) whose other segments are masked in the star stamps."""
    p = cfg.prepare
    err = np.where(wht > 0, 1 / np.sqrt(np.where(wht > 0, wht, 1)), 0.0)
    obj = sep.extract(sci.astype(np.float32), thresh=5, err=err.astype(np.float32), minarea=10, deblend_cont=1e-3)
    _, seg = sep.extract(sci.astype(np.float32), thresh=1.5, err=err.astype(np.float32), minarea=5,
                         segmentation_map=True)
    x, y = obj["x"], obj["y"]
    f2, _, _ = sep.sum_circle(sci, x, y, 2.0, subpix=5)
    f5, _, _ = sep.sum_circle(sci, x, y, 5.0, subpix=5)
    f10, e10, _ = sep.sum_circle(sci, x, y, NORM_RADIUS_PIX, err=err, subpix=5)
    f12, _, _ = sep.sum_circle(sci, x, y, 12.0, subpix=5)
    mag = cfg.field.zeropoint_ab - 2.5 * np.log10(np.clip(f12, 1e-3, None))
    conc = f2 / np.clip(f5, 1e-9, None)
    snr = f10 / np.where(e10 > 0, e10, np.inf)
    on = ((conc > p.star_concentration[0]) & (conc < p.star_concentration[1]) & (mag > p.star_mag[0])
          & (mag < p.star_mag[1]) & (snr >= p.star_min_snr))
    ny, nx = sci.shape
    h, b = max(p.psf_half_pix + 6, STAR_BOX_HALF), STAR_BOX_HALF
    keep = []
    for i in np.flatnonzero(on):
        d = np.hypot(x - x[i], y - y[i])
        if np.any((d > 0) & (d < p.star_isolation_pix) & (f12 > 0.05 * f12[i])):
            continue
        xi, yi = int(round(x[i])), int(round(y[i]))
        if not (h <= xi < nx - h and h <= yi < ny - h):
            continue
        if np.all(wht[yi - b:yi + b + 1, xi - b:xi + b + 1] > 0):
            keep.append(i)
    keep = np.array(keep, int)
    return ({"x": x[keep], "y": y[keep], "mag": mag[keep], "snr": snr[keep], "n_detected": int(len(obj)),
             "n_locus": int(on.sum())}, seg)


def build_psf(sci: np.ndarray, stars: dict[str, Any], half: int, seg: np.ndarray) -> tuple[np.ndarray, int]:
    """Recentered, normalized, sigma-clipped median of the star stamps with other segments masked (unit sum)."""
    stamps, masks = [], []
    m = half + 5
    for x, y in zip(stars["x"], stars["y"], strict=True):
        xi, yi = int(round(x)), int(round(y))
        big = np.ascontiguousarray(sci[yi - m:yi + m + 1, xi - m:xi + m + 1], dtype=np.float64)
        s = seg[yi - m:yi + m + 1, xi - m:xi + m + 1]
        other = binary_dilation((s > 0) & (s != s[m, m]), iterations=3).astype(np.float64)
        cx, cy, _ = sep.winpos(big, np.array([x - xi + m]), np.array([y - yi + m]), np.array([1.5]))
        d = (m - cy[0], m - cx[0])
        sh = nd_shift(big, d, order=3, mode="constant", cval=0.0)[5:-5, 5:-5]
        mask = nd_shift(other, d, order=0, mode="constant", cval=0.0)[5:-5, 5:-5] > 0.5
        norm, _, _ = sep.sum_circle(np.ascontiguousarray(sh), np.array([float(half)]), np.array([float(half)]),
                                    np.array([NORM_RADIUS_PIX]), subpix=5)
        if norm[0] > 0:
            stamps.append(sh / norm[0])
            masks.append(mask)
    if not stamps:
        raise ValueError("no star stamp for the PSF")
    cube = np.ma.array(np.array(stamps), mask=np.array(masks))
    med = np.ma.median(sigma_clip(cube, sigma=3.0, axis=0, maxiters=3), axis=0).filled(0.0)
    return med / med.sum(), len(stamps)


def write_image(path: Path, data: np.ndarray, header: fits.Header, unit: str, note: str) -> None:
    hdu = fits.PrimaryHDU(data, header=header)
    hdu.header["BUNIT"] = unit
    hdu.header["COMMENT"] = note
    hdu.writeto(path)


def prepare(cfg: Config) -> Path:
    """Write the prepared images of `[images]` from the band images of `[prepare]`; return the output directory."""
    if cfg.detection.image != "linear":         # a multi-band detection image: built from the [multiband] bands
        from abckron.multiband import prepare_multiband
        return prepare_multiband(cfg)
    from astropy.wcs import WCS
    from photutils.psf_matching import make_wiener_kernel

    p, im = cfg.prepare, cfg.images
    if not p.bands:
        raise ValueError("[prepare] bands is empty")
    out = cfg.path(im.dir)
    names = [im.kron, im.kron_err, im.detect_sci, im.detect_err, im.valid, im.psf_matched, im.psf_native,
             im.segmap_noise] + [f"{b}_psf.fits" for b in p.bands] + ["prepare.json"]
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise FileExistsError(f"{out} already holds {existing}; choose a new [images] dir")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sep.set_extract_pixstack(20_000_000)
    sep.set_sub_object_limit(4096)
    ref = p.bands[-1]
    bands: dict[str, dict[str, Any]] = {}
    log.info("prepare: %d bands %s -> %s; reference band %s", len(p.bands), list(p.bands), out, ref)
    sci_ref, wht_ref, hdr = read_band(cfg, ref)
    header = WCS(hdr).celestial.to_header()
    sci_ref, bg = subtract_background(sci_ref, wht_ref, p.background_mesh_pix)
    stars, star_seg = find_stars(cfg, sci_ref, wht_ref)
    log.info("PSF stars: %d detections, %d on the locus, %d isolated", stars["n_detected"], stars["n_locus"],
             len(stars["x"]))
    if len(stars["x"]) < p.min_stars:
        raise ValueError(f"only {len(stars['x'])} PSF stars (min_stars = {p.min_stars}); adjust star_mag, "
                         "star_concentration or star_isolation_pix")
    psfs, data = {}, {}
    for b in p.bands:
        if b == ref:
            sci, wht, info = sci_ref, wht_ref, bg
        else:
            sci, wht, _ = read_band(cfg, b)
            sci, info = subtract_background(sci, wht, p.background_mesh_pix)
        psf, n_used = build_psf(sci, stars, p.psf_half_pix, star_seg)
        psfs[b], data[b] = psf, (sci, wht)
        fits.PrimaryHDU(psf.astype(np.float32)).writeto(out / f"{b}_psf.fits")
        c = float(p.psf_half_pix)
        ee25 = float(sep.sum_circle(np.ascontiguousarray(psf, np.float64), np.array([c]), np.array([c]), np.array([25.0]),
                                    subpix=5)[0][0])
        bands[b] = info | {"psf_stars": n_used, "weight_median": float(np.median(wht[wht > 0])), "psf_ee_25pix": ee25}
        log.info("%s: PSF from %d stars, EE(25 px) %.3f; background p1/p99 %.4g / %.4g nJy", b, n_used, ee25,
                 info["background_p1"], info["background_p99"])
    log.info("prepare: matching the bands to the %s PSF and stacking (%.0f s so far)", ref, time.time() - t0)
    target = psfs[ref]
    shape = sci_ref.shape
    num_n, den_n, num_m, den_m = (np.zeros(shape) for _ in range(4))
    cover = np.ones(shape, bool)
    w_native, w_matched, matched_psfs = [], [], {}
    for b in p.bands:
        sci, wht = data[b]
        good = wht > 0
        cover &= good
        num_n += np.where(good, sci * wht, 0.0)
        den_n += wht
        if b == ref:
            kernel = np.zeros_like(target)
            kernel[p.psf_half_pix, p.psf_half_pix] = 1.0
        else:
            kernel = make_wiener_kernel(psfs[b], target, regularization=p.match_regularization, penalty="laplacian")
        matched_psfs[b] = oaconvolve(psfs[b], kernel, mode="same")
        msci = oaconvolve(sci, kernel, mode="same")
        sigma = np.where(good, 1 / np.sqrt(np.where(good, wht, 1)), 0.0)
        prop = oaconvolve(sigma, kernel, mode="same")
        mw = np.where(good & (prop > 0), 1 / np.where(prop > 0, prop, 1) ** 2, 0.0)
        num_m += mw * np.where(good, msci, 0.0)
        den_m += mw
        w_native.append(float(np.median(wht[good])))
        w_matched.append(float(np.median(mw[good])))
        bands[b]["kernel_sum"] = float(kernel.sum())
        data[b] = None
    optavg = np.where(den_n > 0, num_n / np.where(den_n > 0, den_n, 1), 0.0)
    opterr = np.where(den_n > 0, 1 / np.sqrt(np.where(den_n > 0, den_n, 1)), 0.0)
    mavg = np.where(den_m > 0, num_m / np.where(den_m > 0, den_m, 1), 0.0)
    merr = np.where(den_m > 0, 1 / np.sqrt(np.where(den_m > 0, den_m, 1)), 0.0)
    for name, arr, note in ((im.detect_sci, optavg, "inverse-variance mean of the native bands"),
                            (im.detect_err, opterr, "1-sigma error of the detection image"),
                            (im.kron, mavg, f"inverse-variance mean of the bands matched to {ref}"),
                            (im.kron_err, merr, "1-sigma error of the Kron image")):
        write_image(out / name, arr.astype(np.float32), header, "nJy", note)
    wn, wm = np.array(w_native), np.array(w_matched)
    native_psf = sum(a * psfs[b] for a, b in zip(wn, p.bands, strict=True)) / wn.sum()
    matched_psf = sum(a * matched_psfs[b] for a, b in zip(wm, p.bands, strict=True)) / wm.sum()
    fits.PrimaryHDU((native_psf / native_psf.sum()).astype(np.float32)).writeto(out / im.psf_native)
    fits.PrimaryHDU((matched_psf / matched_psf.sum()).astype(np.float32)).writeto(out / im.psf_matched)
    log.info("prepare: valid-pixel mask and segmentation map (%.0f s so far)", time.time() - t0)
    # valid pixels: binned median reference-band weight, so that weight dips at bright cores punch no holes
    bn = p.valid_bin_pix
    ny, nx = shape
    nyb, nxb = -(-ny // bn), -(-nx // bn)
    pad = np.full((nyb * bn, nxb * bn), np.nan)
    pad[:ny, :nx] = np.where(wht_ref > 0, wht_ref, np.nan)
    wbin = np.nanmedian(pad.reshape(nyb, bn, nxb, bn).transpose(0, 2, 1, 3).reshape(nyb, nxb, bn * bn), axis=2)
    wsmooth = np.repeat(np.repeat(np.nan_to_num(wbin, nan=0.0), bn, 0), bn, 1)[:ny, :nx]
    p99 = float(np.percentile(wht_ref[wht_ref > 0], 99))
    deep = cover & (wsmooth >= p.valid_weight_fraction * p99)
    valid = minimum_filter(deep, size=p.erode_pix, mode="constant", cval=0).astype(np.uint8)
    write_image(out / im.valid, valid, header, "1", f"all bands, binned weight >= {p.valid_weight_fraction} x p99, "
                f"eroded {p.erode_pix} px")
    # segmentation map for the noise model
    from abckron.detect import detect, detection_image
    _, seg = detect(detection_image(optavg.astype(np.float32), opterr.astype(np.float32)), cfg.detection)
    write_image(out / im.segmap_noise, seg.astype(np.int32), header, "label", "SEP detection on the detection image")
    clean = (valid > 0) & ~binary_dilation(seg > 0, iterations=5)
    snr = np.where(opterr > 0, optavg / np.where(opterr > 0, opterr, 1), 0.0)
    record = {"config": cfg.to_dict()["prepare"], "bands": bands, "reference_band": ref, "stars": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                               for k, v in stars.items()},
              "valid_fraction": float(valid.mean()), "detection_pixel_noise_ratio": float(mad_std(snr[clean])),
              "kron_err_median_valid": float(np.median(merr[valid > 0])) if valid.any() else float("nan"),
              "seconds": round(time.time() - t0, 1)}
    (out / "prepare.json").write_text(json.dumps(record, indent=1, default=float))
    log.info("prepared images in %s (%.0f s); valid fraction %.2f", out, time.time() - t0, record["valid_fraction"])
    return out


def add_prepare_parser(sub: Any) -> None:
    p = sub.add_parser("prepare", help="prepared images from per-band science and weight images ([prepare])")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.set_defaults(func=_cmd_prepare)


def _cmd_prepare(args: Any) -> int:
    from abckron.config import load_config
    prepare(load_config(args.config, args.local))
    return 0
