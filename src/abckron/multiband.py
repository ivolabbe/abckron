"""A multi-band, non-linear detection image: the positive chi-mean (`[detection] image = "chi_pos"`, `[multiband]`).

The positive chi-mean C (onecat.ChiMeanImage: every band's S/N smoothed, negatives set to zero, squared, summed) is
not linear in the data, so no flux is measured on it and a source cannot be added to it. The roles are split:

    C            detection: which sources exist, their segments, centroids and shapes (SEP without a filter)
    Kron image   the flux stack of the same bands (weights t_b, inverse-variance weighted per pixel):
                 Kron radius, fluxes, depth and every feature, as with a linear detection image

An injection adds its source to every band, scaled by an SED, and both images are rebuilt in the stamp from the
bands (`Multiband.detection_pair`, `Multiband.kron_model`): the same functions that `abckron prepare` uses for the
full images. Every band's smoothed S/N is linear in the data, so the source's own term is added to that of the data
before the non-linear steps; the Kron image is linear, so the source adds its noiseless model.

Magnitudes and totals refer to the Kron image. For band fluxes f_b its flux at a pixel is

    F = sum_b t_b f_b / rms_b^2 / sum_b t_b^2 / rms_b^2          (bands with data at that pixel)

and an injected source of total F in the Kron image gets f_b = F sed_b / F(sed), with the rms of the stamp center.
The SED is flat in f_nu or drawn by magnitude from the static population mix (onecat.PopulationMix; the design column
sed_u is the uniform number of the draw).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from abckron.config import Config

log = logging.getLogger(__name__)


def is_multiband(cfg: Config) -> bool:
    """True if the detection image is built from the bands of `[multiband]`."""
    return cfg.detection.image != "linear"


def image_keys(cfg: Config) -> tuple[str, ...]:
    """Prepared images that detection and photometry read (no detect_err for a multi-band detection image)."""
    return ("detect_sci", "kron", "kron_err") if is_multiband(cfg) else ("detect_sci", "detect_err", "kron", "kron_err")


def band_files(cfg: Config) -> dict[str, tuple[Path, Path]]:
    """band -> (science, weight) file of `[multiband]`."""
    m = cfg.multiband
    root = cfg.path(m.dir)
    return {b: (root / m.sci.format(band=b), root / m.wht.format(band=b)) for b in m.bands}


def kron_weights(cfg: Config) -> np.ndarray:
    """Weight t_b of each band in the Kron image: `[multiband] kron_weights`, or 1 for every band redward of 1 micron."""
    from onecat import nircam_1_5um_weights

    m = cfg.multiband
    w = np.asarray(m.kron_weights, float) if m.kron_weights else nircam_1_5um_weights(list(m.bands))
    if not np.any(w > 0):
        raise ValueError("[multiband]: no band redward of 1 micron; set kron_weights")
    return w


def band_to_kron(cfg: Config) -> float:
    """The bands' science unit (`[multiband] unit_njy`, nJy) in the Kron image unit (`[field] zeropoint_ab`)."""
    from abckron.images import kron_unit_njy

    return float(cfg.multiband.unit_njy) / kron_unit_njy(cfg)


def check_band_units(cfg: Config, paths: list[Path]) -> None:
    """Every band science image's BUNIT against `[multiband] unit_njy` (abckron.images.check_unit)."""
    from abckron.images import check_unit

    for p in paths:
        check_unit(p, cfg.multiband.unit_njy, "[multiband] unit_njy")


def stack_flux(fluxes: np.ndarray, ivar: np.ndarray, weights: np.ndarray) -> float:
    """Flux in the Kron image of band fluxes at one pixel: sum t f ivar / sum t^2 ivar (0 without data)."""
    den = float(np.sum(weights * weights * ivar))
    return float(np.sum(weights * fluxes * ivar)) / den if den > 0 else 0.0


@dataclass
class Multiband:
    """The bands, the detection image's meta and the SEDs of one field, shared by the trials of a process."""

    bands: Any                       # onecat.Bands (memory-mapped)
    chi: Any                         # onecat.ChiMeanImage (noise factors, s_b, kernel; its image is not used)
    weights: np.ndarray              # t_b of the Kron image
    unit: float                      # band science unit in the Kron image's unit
    slices: tuple[slice, slice]      # [images] section
    mix: Any = None                  # onecat.PopulationMix, or None for flat f_nu
    seds: np.ndarray | None = None   # (classes, bands) for unit flux in the mix's reference band

    @classmethod
    def open(cls, cfg: Config) -> Multiband:
        """Memory-map the bands and read the detection image's meta (written by `abckron prepare`)."""
        from onecat import Bands, ChiMeanImage, PopulationMix

        files = band_files(cfg)
        missing = [str(p) for pair in files.values() for p in pair if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"[multiband]: missing band images {missing}")
        chi = ChiMeanImage.read(cfg.image_path("detect_sci"))
        if chi.bands != [b.lower() for b in cfg.multiband.bands]:
            raise ValueError(f"{cfg.image_path('detect_sci')} was built from the bands {chi.bands}, [multiband] lists "
                             f"{list(cfg.multiband.bands)}")
        if not np.isclose(chi.kernel_fwhm, cfg.detection.filter_fwhm_pix) or not chi.positive:
            raise ValueError(f"{cfg.image_path('detect_sci')}: positive {chi.positive}, kernel FWHM {chi.kernel_fwhm} px; "
                             f"[detection] asks for a positive chi-mean with filter_fwhm_pix {cfg.detection.filter_fwhm_pix}")
        check_band_units(cfg, [sci for sci, _ in files.values()])
        mix = seds = None
        if cfg.multiband.sed == "population":
            mix = PopulationMix.load()
            seds = mix.seds(cfg.multiband.bands)
        return cls(bands=Bands.from_fits(files), chi=chi, weights=kron_weights(cfg), unit=band_to_kron(cfg),
                   slices=cfg.images.slices, mix=mix, seds=seds)

    def window(self, sl: tuple[slice, slice]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Science (Kron image unit) and rms (inf without data) of every band in a stamp `sl` of the prepared images."""
        r0, c0 = self.slices[0].start or 0, self.slices[1].start or 0
        scis, whts = self.bands.read_window(r0 + sl[0].start, r0 + sl[0].stop, c0 + sl[1].start, c0 + sl[1].stop)
        return [s * np.float32(self.unit) for s in scis], [r * np.float32(self.unit) for r in self.chi.rms(whts)]

    def band_fluxes(self, total: float, rmss: list[np.ndarray], iy: int, ix: int, sed_u: float,
                    zeropoint: float) -> tuple[np.ndarray | None, int]:
        """Total flux per band of a source with flux `total` in the Kron image at stamp pixel (iy, ix).

        Returns:
            (fluxes, SED class): the class is the index into the population mix (drawn with the uniform number
            `sed_u` at the source's magnitude), or -1 for flat f_nu. fluxes is None if the SED has no flux in the
            Kron image there (no band with data).
        """
        k = -1
        sed = np.ones(len(rmss))
        if self.mix is not None:
            cdf = np.cumsum(self.mix.fractions(zeropoint - 2.5 * np.log10(total)))
            k = int(min(np.searchsorted(cdf, sed_u, side="right"), len(cdf) - 1))
            sed = self.seds[k]
        r = np.array([rm[iy, ix] for rm in rmss], float)
        ivar = np.where(np.isfinite(r), 1.0 / np.where(np.isfinite(r), r, 1.0) ** 2, 0.0)
        unit = stack_flux(sed, ivar, self.weights)
        return (total * sed / unit if unit > 0 else None), k

    def detection_pair(self, scis: list[np.ndarray], rmss: list[np.ndarray], fluxes: np.ndarray,
                       profile: np.ndarray, source: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The detection image of a stamp without and with the source (`profile`: unit-total image of the source, the
        same in every band; `source` is not used)."""
        from onecat import chi_mean, gaussian_kernel, smoothed_snr

        kernel = gaussian_kernel(self.chi.kernel_fwhm)
        prof = np.asarray(profile, np.float32)
        y0 = smoothed_snr(scis, rmss, kernel)
        ys = smoothed_snr([np.float32(f) * prof for f in fluxes], rmss, kernel)
        s = self.chi.sigmas
        before = chi_mean([y / sb for y, sb in zip(y0, s, strict=True)], self.chi.positive)[0]
        after = chi_mean([(y + d) / sb for y, d, sb in zip(y0, ys, s, strict=True)], self.chi.positive)[0]
        return before.astype(np.float64), after.astype(np.float64)

    def kron_model(self, rmss: list[np.ndarray], fluxes: np.ndarray, profile: np.ndarray) -> np.ndarray:
        """Noiseless model of the source in the Kron image of a stamp (float64; 0 without data)."""
        from onecat import flux_stack

        model = flux_stack([f * np.asarray(profile, float) for f in fluxes], rmss, self.weights)
        return np.nan_to_num(model.astype(np.float64), nan=0.0)


def open_multiband(cfg: Config) -> Multiband | OnecatMultiband:
    """The bands of the multi-band detection image of `[detection] image` (chi_pos or onecat)."""
    return OnecatMultiband.open(cfg) if cfg.detection.image == "onecat" else Multiband.open(cfg)


@dataclass
class OnecatMultiband:
    """onecat's detection image G of the native bands (`[detection] image = "onecat"`), shared by the trials of a
    process: the same interface as Multiband, so that an injection is detected as the catalog was.

    G (onecat.DetectionImage, the exact filter) is a maximum over templates of every band's matched-filter S/N and
    so not linear in the data; each band's S/N is. An injection renders its source in every native band with that
    band's PSF and rebuilds G in its stamp with the catalog's noise factors, sky, kernels, null table and threshold
    (DetectionImage.build(..., like=det)): the result equals G of the full image with the source added, away from
    the stamp edge by more than the kernel half-width. The Kron image is the flux stack of the PSF-matched Kron
    bands with their raw weights (aperpy's noise-equal stack for weights 1), to which the source adds its noiseless
    model with the matched PSF. Bad native pixels that onecat removed from the full bands are not removed in the
    stamps (about 3 in 10^6 pixels on MINERVA-UDS).
    """

    bands: Any                       # onecat.Bands of the native detection bands (memory-mapped, with region maps)
    det: Any                         # onecat.DetectionImage of the catalog (meta only; its images are not used)
    kron: Any                        # onecat.Bands of the PSF-matched Kron bands (memory-mapped)
    kron_idx: np.ndarray             # position of each Kron band among the detection bands
    psfs: list[np.ndarray]           # native PSF of each detection band (unit sum)
    weights: np.ndarray              # t_b of the Kron image, per Kron band
    unit: float                      # band science unit in the Kron image's unit
    slices: tuple[slice, slice]      # [images] section
    mix: Any = None                  # onecat.PopulationMix, or None for flat f_nu
    seds: np.ndarray | None = None   # (classes, detection bands) for unit flux in the mix's reference band

    @classmethod
    def open(cls, cfg: Config) -> OnecatMultiband:
        """Memory-map the native and Kron bands and read G's meta (written by onecat next to G)."""
        from onecat import Bands, PopulationMix
        from onecat.io import read_detection

        m = cfg.multiband
        root = cfg.path(m.dir)
        names = [b.lower() for b in m.bands]
        det = read_detection(cfg.image_path("detect_sci"), images=False)     # meta only: G is not needed here
        if det.bands != names:
            raise ValueError(f"{cfg.image_path('detect_sci')} was built from the bands {det.bands}, [multiband] lists "
                             f"{names}")
        if det.filter != "exact" or det.kernels is None:
            raise ValueError(f"{cfg.image_path('detect_sci')}: onecat's exact filter is needed, got {det.filter!r}")
        if not np.isclose(det.thresh_sigma, cfg.detection.thresh):
            raise ValueError(f"[detection] thresh {cfg.detection.thresh} differs from the catalog's threshold on G, "
                             f"{det.thresh_sigma}")
        if "{band}" not in m.psf or not m.kron_bands:
            raise ValueError("[multiband] for onecat: psf with {band} (each band's PSF) and kron_bands are needed")
        files = band_files(cfg)
        kfiles = {b: (root / m.kron_sci.format(band=b), root / m.kron_wht.format(band=b)) for b in m.kron_bands}
        missing = [str(p) for pair in (*files.values(), *kfiles.values()) for p in pair if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"[multiband]: missing band images {missing}")
        check_band_units(cfg, [sci for sci, _ in (*files.values(), *kfiles.values())])
        regions = None
        if m.regions:
            regions = {b: np.load(root / m.regions.format(band=b), mmap_mode="r") for b in m.bands}
        psfs = []
        for b in m.bands:
            psf = np.asarray(fits.getdata(root / m.psf.format(band=b)), float)
            if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or psf.shape[0] % 2 == 0:
                raise ValueError(f"[multiband] psf of {b}: an odd square image is needed, got {psf.shape}")
            psfs.append(psf / psf.sum())
        weights = np.asarray(m.kron_weights, float) if m.kron_weights else np.ones(len(m.kron_bands))
        mix = seds = None
        if m.sed == "population":
            mix = PopulationMix.load()
            seds = mix.seds(m.bands)
        return cls(bands=Bands.from_fits(files, regions=regions), det=det, kron=Bands.from_fits(kfiles),
                   kron_idx=np.array([list(m.bands).index(b) for b in m.kron_bands]), psfs=psfs, weights=weights,
                   unit=band_to_kron(cfg), slices=cfg.images.slices, mix=mix, seds=seds)

    def window(self, sl: tuple[slice, slice]) -> tuple[tuple, list[np.ndarray]]:
        """The native bands in a stamp `sl` of the prepared images ((science, weights, region maps), band units), and
        the rms of every Kron band there (Kron image unit; inf without data)."""
        r0, c0 = self.slices[0].start or 0, self.slices[1].start or 0
        y0, y1, x0, x1 = r0 + sl[0].start, r0 + sl[0].stop, c0 + sl[1].start, c0 + sl[1].stop
        scis, whts = self.bands.read_window(y0, y1, x0, x1)
        regs = [self.bands.region_window(i, y0, y1, x0, x1) for i in range(len(self.bands.names))]
        _, kwhts = self.kron.read_window(y0, y1, x0, x1)
        rmss = [np.where(w > 0, 1.0 / np.sqrt(np.where(w > 0, w, 1.0)), np.inf).astype(np.float32) * np.float32(self.unit)
                for w in kwhts]
        return (scis, whts, regs), rmss

    def band_fluxes(self, total: float, rmss: list[np.ndarray], iy: int, ix: int, sed_u: float,
                    zeropoint: float) -> tuple[np.ndarray | None, int]:
        """Total flux per detection band (Kron image unit) of a source with flux `total` in the Kron image at stamp
        pixel (iy, ix); as Multiband.band_fluxes, with the Kron image the stack of the Kron bands."""
        k = -1
        sed = np.ones(len(self.psfs))
        if self.mix is not None:
            cdf = np.cumsum(self.mix.fractions(zeropoint - 2.5 * np.log10(total)))
            k = int(min(np.searchsorted(cdf, sed_u, side="right"), len(cdf) - 1))
            sed = self.seds[k]
        r = np.array([rm[iy, ix] for rm in rmss], float)
        ivar = np.where(np.isfinite(r), 1.0 / np.where(np.isfinite(r), r, 1.0) ** 2, 0.0)
        unit = stack_flux(sed[self.kron_idx], ivar, self.weights)
        return (total * sed / unit if unit > 0 else None), k

    def kron_model(self, rmss: list[np.ndarray], fluxes: np.ndarray, profile: np.ndarray) -> np.ndarray:
        """Noiseless model of the source in the Kron image of a stamp (float64; 0 without data)."""
        from onecat import flux_stack

        model = flux_stack([fluxes[k] * np.asarray(profile, float) for k in self.kron_idx], rmss, self.weights)
        return np.nan_to_num(model.astype(np.float64), nan=0.0)

    def detection_pair(self, native: tuple, rmss: list[np.ndarray], fluxes: np.ndarray, profile: np.ndarray,
                       source: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """G of a stamp without and with the source; `source` = (kind, re_pix, n, q, theta, x, y) renders it in every
        band with that band's PSF (`profile`, the matched model, is not used)."""
        from onecat import Bands, DetectionImage
        from onecat.inject import render_unit_bands

        if source is None:
            raise ValueError("onecat detection needs the source's shape to render it in every band")
        scis, whts, regs = native
        names = self.bands.names
        shape = scis[0].shape
        profiles = render_unit_bands(*source, shape, self.psfs)
        reg = None if regs[0] is None else dict(zip(names, regs, strict=True))

        def g(images: list[np.ndarray]) -> np.ndarray:
            win = Bands.from_arrays(dict(zip(names, images, strict=True)), whts=dict(zip(names, whts, strict=True)),
                                    regions=reg)
            return DetectionImage.build(win, self.det.bank, like=self.det).g.astype(np.float64)

        with_source = [(s + np.float32(f / self.unit) * p).astype(np.float32)
                       for s, f, p in zip(scis, fluxes, profiles, strict=True)]
        return g(scis), g(with_source)


def read_detection_image(cfg: Config) -> np.ndarray:
    """The detection image of the field (`[images] detect_sci`, its section) as native float32."""
    from abckron.images import load_images

    return load_images(cfg, {"detect_sci": np.float32})["detect_sci"]


def _valid_mask(ivar: np.ndarray, cover: np.ndarray, cfg: Config) -> np.ndarray:
    """Valid pixels as `abckron prepare` defines them, with the Kron image's inverse variance as the reference:
    covered, binned median inverse variance at least valid_weight_fraction of its 99th percentile, eroded."""
    from scipy.ndimage import minimum_filter

    p = cfg.prepare
    bn = p.valid_bin_pix
    ny, nx = ivar.shape
    nyb, nxb = -(-ny // bn), -(-nx // bn)
    pad = np.full((nyb * bn, nxb * bn), np.nan)
    pad[:ny, :nx] = np.where(ivar > 0, ivar, np.nan)
    with np.errstate(all="ignore"):
        wbin = np.nanmedian(pad.reshape(nyb, bn, nxb, bn).transpose(0, 2, 1, 3).reshape(nyb, nxb, bn * bn), axis=2)
    wsmooth = np.repeat(np.repeat(np.nan_to_num(wbin, nan=0.0), bn, 0), bn, 1)[:ny, :nx]
    p99 = float(np.percentile(ivar[ivar > 0], 99))
    deep = cover & (wsmooth >= p.valid_weight_fraction * p99)
    return minimum_filter(deep, size=p.erode_pix, mode="constant", cval=0).astype(np.uint8)


def prepare_multiband(cfg: Config) -> Path:
    """`abckron prepare` for a multi-band detection image: the prepared images from the bands of `[multiband]`.

    Writes into `[images] dir` (nothing is overwritten): detect_sci (the positive chi-mean, with its _meta.json:
    noise factors, s_b, kernel), kron and kron_err (flux stack of the bands with the Kron weights, and its 1-sigma
    error), valid (Kron image with data, binned inverse variance at least `[prepare] valid_weight_fraction` of its
    99th percentile, eroded by `[prepare] erode_pix`), segmap_noise (SEP on the detection image), psf_matched and
    psf_native (both the one PSF of the bands) and prepare.json. No detect_err: the detection image is used as it is.
    The bands must be background-subtracted and PSF-matched already.
    """
    from astropy.wcs import WCS
    from onecat import Bands, ChiMeanImage, DetectConfig, total_image

    from abckron.detect import detect
    from abckron.images import kron_unit
    from abckron.prepare import write_image

    m, im, d = cfg.multiband, cfg.images, cfg.detection
    if im.section:
        raise ValueError("abckron prepare builds whole images: remove [images] section")
    if not m.psf:
        raise ValueError("[multiband] psf is empty: give the one PSF of the bands")
    out = cfg.path(im.dir)
    names = [im.kron, im.kron_err, im.detect_sci, im.valid, im.psf_matched, im.psf_native, im.segmap_noise,
             "prepare.json"]
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise FileExistsError(f"{out} already holds {existing}; choose a new [images] dir")
    files = band_files(cfg)
    missing = [str(p) for pair in files.values() for p in pair if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"[multiband]: missing band images {missing}")
    check_band_units(cfg, [sci for sci, _ in files.values()])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    weights = kron_weights(cfg)
    log.info("prepare (multiband, %s): %d bands %s -> %s; Kron weights %s", d.image, len(m.bands), list(m.bands), out,
             weights.tolist())
    bands = Bands.from_fits(files)
    header = WCS(fits.getheader(next(iter(files.values()))[0])).celestial.to_header()
    chi = ChiMeanImage.build(bands, DetectConfig(kernel_fwhm=d.filter_fwhm_pix, thresh_sigma=d.thresh), positive=True)
    chi.write(out / im.detect_sci, header=header)
    flux, err = total_image(bands, chi, weights)
    has = np.isfinite(flux) & np.isfinite(err)
    unit, bunit = band_to_kron(cfg), kron_unit(cfg).to_string()        # Kron image in the unit of [field] zeropoint_ab
    kron = np.where(has, flux * unit, 0.0).astype(np.float32)
    kerr = np.where(has, err * unit, 0.0).astype(np.float32)
    write_image(out / im.kron, kron, header, bunit, f"flux stack of {','.join(b for b, w in zip(m.bands, weights) if w > 0)}")
    write_image(out / im.kron_err, kerr, header, bunit, "1-sigma error of the Kron image")
    ivar = np.where(has & (kerr > 0), 1.0 / np.where(kerr > 0, kerr, 1.0) ** 2, 0.0)
    valid = _valid_mask(ivar, has, cfg)
    write_image(out / im.valid, valid, header, "1", f"Kron image with data, binned inverse variance >= "
                f"{cfg.prepare.valid_weight_fraction} x p99, eroded {cfg.prepare.erode_pix} px")
    objs, seg = detect(np.ascontiguousarray(chi.image), d)
    write_image(out / im.segmap_noise, seg.astype(np.int32), header, "label", "SEP detection on the detection image")
    psf = fits.getdata(cfg.path(m.dir) / m.psf).astype(np.float64)
    if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or psf.shape[0] % 2 == 0:
        raise ValueError(f"[multiband] psf: an odd square image is needed, got {psf.shape}")
    for name in dict.fromkeys((im.psf_matched, im.psf_native)):      # one file if both keys name the same
        fits.PrimaryHDU((psf / psf.sum()).astype(np.float32)).writeto(out / name)
    record = {"multiband": cfg.to_dict()["multiband"], "detection_image": d.image, "kron_weights": weights.tolist(),
              "smoothed_noise_s_b": dict(zip(chi.bands, [float(s) for s in chi.sigmas], strict=True)),
              "n_detections": len(objs), "valid_fraction": float(valid.mean()),
              "kron_err_median_valid": float(np.median(kerr[valid > 0])) if valid.any() else float("nan"),
              "seconds": round(time.time() - t0, 1)}
    (out / "prepare.json").write_text(json.dumps(record, indent=1, default=float))
    log.info("prepared images in %s (%.0f s): %d detections at %.2f, valid fraction %.2f", out, time.time() - t0,
             len(objs), d.thresh, record["valid_fraction"])
    return out
