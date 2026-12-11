"""A mock field for the positive chi-mean route: PSF-matched bands with a known galaxy population.

    python make_mock.py OUT_DIR [--psf PSF.fits] [--size 2048] [--n 8000] [--seed 1]

Writes OUT_DIR/bands/<band>_sci.fits and <band>_wht.fits (unit 10 nJy, white noise on a sky level of exactly zero),
bands/psf.fits and truth.fits.
Every source is a Sersic profile or a point source convolved with the one PSF (the renderer of the injections),
with an SED class drawn at its magnitude from onecat's population mix. Magnitudes and total fluxes are those of
the Kron image, the inverse-variance flux stack of the bands redward of 1 micron.

Then it scans the threshold on the positive chi-mean of the bands: detections in the data and in the negated data
(false detections of the noise), to choose `[detection] thresh` of chi_pos_mock.toml.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from abckron.inject.render import render_unit_pair

log = logging.getLogger("make_mock")

PIXEL_RMS_NJY = {"f814w": 0.8, "f090w": 0.6, "f115w": 0.5, "f150w": 0.45, "f200w": 0.4, "f277w": 0.3, "f356w": 0.3,
                 "f444w": 0.4}
UNIT_NJY = 10.0
ZEROPOINT = 31.4                       # nJy
MAG = (21.0, 31.0)                     # Kron-image AB magnitude
COUNT_SLOPE = 0.3                      # p(m) ~ 10**(COUNT_SLOPE m)
POINT_FRAC = 0.05
RE27_ARCSEC, RE_SLOPE, RE_SCATTER = 0.13, -0.1, 0.25      # median r_e at 27 AB, dex per mag, scatter (dex)
PIXEL = 0.04


def gaussian_psf(fwhm_pix: float = 4.0, half: int = 50) -> np.ndarray:
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    psf = np.exp(-(x**2 + y**2) / (2 * (fwhm_pix / 2.3548) ** 2))
    return psf / psf.sum()


def population(rng: np.random.Generator, n: int, size: int) -> Table:
    """Positions, Kron-image magnitudes, profiles and SED classes of the mock sources."""
    from onecat import PopulationMix

    a, (lo, hi) = COUNT_SLOPE * np.log(10), MAG
    mag = np.log(np.exp(a * lo) + rng.uniform(size=n) * (np.exp(a * hi) - np.exp(a * lo))) / a
    point = rng.uniform(size=n) < POINT_FRAC
    re = RE27_ARCSEC * 10 ** (RE_SLOPE * (mag - 27.0) + rng.normal(0, RE_SCATTER, n))
    t = Table({"x": rng.uniform(0, size, n), "y": rng.uniform(0, size, n), "mag": mag,
               "kind": np.where(point, "point", "sersic"), "re_arcsec": np.where(point, 0.0, np.clip(re, 0.01, 2.0)),
               "n_sersic": np.where(point, 0.0, rng.choice([1.0, 2.0, 4.0], n, p=[0.6, 0.25, 0.15])),
               "q": np.where(point, 1.0, rng.uniform(0.25, 1.0, n)), "pa": rng.uniform(0, np.pi, n)})
    t["sed_class"] = PopulationMix.load().draw(rng, mag)
    t["flux_njy"] = 10 ** (-0.4 * (mag - ZEROPOINT))
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--psf", type=Path, help="PSF image (odd square); default: a Gaussian of FWHM 4 px")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from onecat import Bands, ChiMeanImage, PopulationMix, nircam_1_5um_weights, segment

    bdir = args.out / "bands"
    bdir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    psf = fits.getdata(args.psf).astype(float) if args.psf else gaussian_psf()
    psf = psf / psf.sum()
    bands = list(PIXEL_RMS_NJY)
    rms = np.array([PIXEL_RMS_NJY[b] for b in bands])
    weights = nircam_1_5um_weights(bands)
    seds = PopulationMix.load().seds(bands)
    truth = population(rng, args.n, args.size)
    ivar = weights / rms**2
    unit_flux = seds @ ivar / ivar.sum()                    # Kron-image flux of each class for unit flux in F444W
    band_flux = truth["flux_njy"][:, None] * seds[truth["sed_class"]] / unit_flux[truth["sed_class"]][:, None]
    for i, b in enumerate(bands):
        truth[f"f_{b}"] = band_flux[:, i]
    images = np.zeros((len(bands), args.size, args.size), np.float32)
    for row, fluxes in zip(truth, band_flux, strict=True):
        half = int(np.clip(12 * row["re_arcsec"] / PIXEL + 30, 40, 250))
        xi, yi = round(float(row["x"])), round(float(row["y"]))
        _, prof = render_unit_pair(str(row["kind"]), row["re_arcsec"] / PIXEL, float(row["n_sersic"]), float(row["q"]),
                                   float(row["pa"]), row["x"] - xi + half, row["y"] - yi + half,
                                   (2 * half + 1, 2 * half + 1), psf, psf)
        y0, y1, x0, x1 = max(0, yi - half), min(args.size, yi + half + 1), max(0, xi - half), min(args.size, xi + half + 1)
        cut = prof[y0 - (yi - half):y1 - (yi - half), x0 - (xi - half):x1 - (xi - half)].astype(np.float32)
        images[:, y0:y1, x0:x1] += fluxes[:, None, None].astype(np.float32) * cut
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-PIXEL / 3600, PIXEL / 3600]
    w.wcs.crval, w.wcs.crpix = [34.0, -5.0], [args.size / 2 + 0.5, args.size / 2 + 0.5]
    hdr = w.to_header()
    for i, b in enumerate(bands):
        sci = (images[i] + rng.normal(0, rms[i], images[i].shape)) / UNIT_NJY           # true sky level: zero
        fits.PrimaryHDU(sci.astype(np.float32), header=hdr).writeto(bdir / f"{b}_sci.fits")
        fits.PrimaryHDU(np.full(sci.shape, (UNIT_NJY / rms[i]) ** 2, np.float32), header=hdr).writeto(bdir / f"{b}_wht.fits")
    fits.PrimaryHDU(psf.astype(np.float32)).writeto(bdir / "psf.fits")
    truth.write(args.out / "truth.fits")
    log.info("wrote %d bands (%d x %d px), psf.fits and truth.fits (%d sources) to %s", len(bands), args.size, args.size,
             len(truth), args.out)

    data = Bands.from_fits({b: (bdir / f"{b}_sci.fits", bdir / f"{b}_wht.fits") for b in bands})
    chi = ChiMeanImage.build(data)
    neg = ChiMeanImage.build(data, negate=True, like=chi)
    log.info("threshold on the positive chi-mean: detections in the data, in the negated data, their ratio")
    for t in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
        n_data, n_neg = len(segment(chi.image, t)), len(segment(neg.image, t))
        log.info("  %.1f: %6d %6d  %.3f", t, n_data, n_neg, n_neg / max(n_data, 1))


if __name__ == "__main__":
    main()
