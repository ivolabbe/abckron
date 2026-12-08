"""`abckron run`: total fluxes for a field in one command, from its images or from a configuration file.

    abckron run IMAGES [--catalog CATALOG.fits] [--out DIR]
    abckron run -c CONFIG.toml [--local LOCAL.toml] [--runs runs]

IMAGES is a directory with either the prepared images of docs/inputs.md under their default names (for example the
products of an aperpy run) or one science and one weight image per band, whose file names differ only in the band
(f444w, f410m, ...) and in sci / wht. The configuration is written from the `abckron init` template and the data:

- per-band images: `[prepare]` with the bands found (the reddest is the PSF-matching target); the images are
  prepared into DIR/prepared;
- with a catalog (an aperpy SUPER catalog): `[photometry] ee_floors` from its point-source rows (as `abckron
  floors`), positions matched through the WCS; without one: `ee_norm` = 0.96, the fraction of a point source's flux
  inside a 101-pixel NIRCam LW PSF image;
- `[inject] block_pix`: a quarter of the shorter image side, at most 1500;
- `[inject.R] mag`: up to the 5-sigma point-source depth in the smallest aperture plus 2.2 mag, from the noise model.

All steps (`pipeline.run_all`) then calibrate, validate and apply the model into DIR/runs. DIR/<name>.toml is the
configuration used and DIR/totals.fits a copy of the totals. A second run with the same inputs reuses the
injections. With `-c CONFIG` the configuration file gives every setting (`abckron init` writes a template); the
images are prepared first if `[prepare] bands` is set and they do not exist yet.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import time
import tomllib
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from abckron.config import Config, config_from_dict, dump_toml

log = logging.getLogger(__name__)

BAND_RE = re.compile(r"f(\d{3,4})[wmnl]\d?", re.IGNORECASE)
NO_CATALOG_EE_NORM = 0.96         # point-source flux inside a 101-pixel NIRCam LW PSF image (MINERVA LW: 0.95942)
MAX_BLOCK_PIX = 1500
DEPTH_MARGIN_MAG = 2.2            # [inject.R] mag reaches the 5-sigma point-source depth plus this


def find_band_images(directory: Path) -> tuple[str, list[str]]:
    """The file-name pattern and the bands of per-band science / weight images in `directory`.

    Returns:
        (input_pattern with {band} and {kind}, bands sorted by wavelength).

    Raises:
        FileNotFoundError: no science image with a band in its name, or a band without its weight image.
        ValueError: the science images do not share one pattern.
    """
    patterns, bands = set(), []
    for f in sorted(directory.glob("*.fits")):
        name = f.name
        m = list(BAND_RE.finditer(name))
        k = name.rfind("sci")
        if not m or k < 0:
            continue
        b = m[-1]
        if b.end() <= k:
            pattern = name[:b.start()] + "{band}" + name[b.end():k] + "{kind}" + name[k + 3:]
        else:
            pattern = name[:k] + "{kind}" + name[k + 3:b.start()] + "{band}" + name[b.end():]
        patterns.add(pattern)
        bands.append(b.group(0).lower())
    if not bands:
        raise FileNotFoundError(f"{directory}: no prepared images and no per-band science images (*<band>*sci*.fits)")
    if len(patterns) != 1:
        raise ValueError(f"{directory}: the science images follow several name patterns: {sorted(patterns)}")
    pattern = patterns.pop()
    missing = [b for b in bands if not (directory / pattern.format(band=b, kind="wht")).exists()]
    if missing:
        raise FileNotFoundError(f"{directory}: no weight image for {missing} ({pattern.format(band=missing[0], kind='wht')})")
    bands = sorted(set(bands), key=lambda b: int(BAND_RE.match(b).group(1)))
    return pattern, bands


def image_unit_and_scale(path: Path) -> tuple[float, float]:
    """(unit of the image in nJy from BUNIT, pixel scale in arcsec from the WCS) of a FITS image.

    Raises:
        ValueError: no BUNIT, or a BUNIT that is not a spectral flux density.
    """
    import astropy.units as u
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    hdr = fits.getheader(path)
    if "BUNIT" not in hdr:
        raise ValueError(f"{path.name}: no BUNIT; abckron run needs the image unit (e.g. '10.0*nanoJansky')")
    try:
        unit_njy = float(u.Unit(hdr["BUNIT"]).to(u.nJy))
    except (ValueError, u.UnitConversionError) as e:
        raise ValueError(f"{path.name}: BUNIT {hdr['BUNIT']!r} is not a flux density per pixel") from e
    scale = float(np.mean(proj_plane_pixel_scales(WCS(hdr).celestial)) * 3600)
    return unit_njy, scale


def template_config(base_dir: Path) -> Config:
    """The configuration of the `abckron init` template."""
    text = (resources.files("abckron") / "templates" / "config_template.toml").read_text()
    return config_from_dict(tomllib.loads(text), base_dir=base_dir)


def build_config(images: Path, out: Path, name: str, catalog: Path | None, bands: list[str] | None,
                 workers: int, catalog_format: str = "auto") -> tuple[Config, bool]:
    """Configuration for `images` (and `catalog`) before the depth is known; True if the images need preparing.

    The catalog may be an aperpy SUPER catalog, a SExtractor or a DJA/grizli catalog (`abckron.catalogs`); the
    format is detected from its columns unless `catalog_format` names it. Other formats are converted to
    `out/catalog_abckron.fits` and give no point-source floors (ee_norm as without a catalog)."""
    cfg = template_config(out)
    prepared_names = [getattr(cfg.images, k) for k in ("kron", "kron_err", "detect_sci", "detect_err", "valid",
                                                       "psf_matched", "psf_native", "segmap_noise")]
    have = [n for n in prepared_names if (images / n).exists()]
    if len(have) == len(prepared_names):
        needs_prepare = False
        cfg = dataclasses.replace(cfg, images=dataclasses.replace(cfg.images, dir=str(images)))
        log.info("prepared images found in %s", images)
    elif have:
        raise FileNotFoundError(f"{images} holds some prepared images but lacks {sorted(set(prepared_names) - set(have))}")
    else:
        needs_prepare = True
        pattern, found = find_band_images(images)
        use = bands or found
        unknown = [b for b in use if b not in found]
        if unknown:
            raise FileNotFoundError(f"bands {unknown} not found in {images} (found {found})")
        unit_njy, scale = image_unit_and_scale(images / pattern.format(band=use[-1], kind="sci"))
        if abs(scale - cfg.field.pixel_scale_arcsec) > 1e-3:
            raise ValueError(f"pixel scale {scale:.4f} arcsec; abckron run uses the 0.04 arcsec settings of the template "
                             f"(other scales: abckron init and docs/config.md, 'Other pixel scales')")
        log.info("per-band images in %s: bands %s (PSF-matching target %s), pattern %s, unit %g nJy, %.3f arcsec/px",
                 images, use, use[-1], pattern, unit_njy, scale)
        cfg = dataclasses.replace(cfg, images=dataclasses.replace(cfg.images, dir=str(out / "prepared")),
                                  prepare=dataclasses.replace(cfg.prepare, input_dir=str(images), input_pattern=pattern,
                                                              bands=tuple(use), unit_njy=unit_njy))
    fmt = None
    if catalog is not None:
        from abckron.catalogs import prepare_catalog
        catalog, fmt = prepare_catalog(catalog, out, catalog_format)
    if fmt == "aperpy":
        from abckron.measure import open_catalog
        from abckron.psf import release_floors
        floors = release_floors(open_catalog(catalog), cfg.photometry.aperture_diameters_arcsec, allow_missing=True)
        log.info("catalog %s: point-source floors 1/EE %s", catalog.name, np.round(floors, 5).tolist())
        phot = dataclasses.replace(cfg.photometry, ee_norm="floors", ee_floors=tuple(float(f) for f in floors))
        cat = dataclasses.replace(cfg.catalog, path=str(catalog), xy_offset="wcs")
    elif fmt is not None:
        log.info("%s catalog: ee_norm = %.2f (no point-source floors); selected = use_phot == 1", fmt, NO_CATALOG_EE_NORM)
        phot = dataclasses.replace(cfg.photometry, ee_norm=NO_CATALOG_EE_NORM, ee_floors=())
        cat = dataclasses.replace(cfg.catalog, path=str(catalog), xy_offset="wcs", select="use_phot == 1")
    else:
        log.info("no catalog: ee_norm = %.2f; every detection with a finite depth is selected", NO_CATALOG_EE_NORM)
        phot = dataclasses.replace(cfg.photometry, ee_norm=NO_CATALOG_EE_NORM, ee_floors=())
        cat = dataclasses.replace(cfg.catalog, path="")
    cfg = dataclasses.replace(cfg, field=dataclasses.replace(cfg.field, name=name), photometry=phot, catalog=cat,
                              pipeline=dataclasses.replace(cfg.pipeline, workers=workers))
    return cfg, needs_prepare


def set_image_dependent(cfg: Config, depth_mag: float) -> Config:
    """Block size from the image size and the R magnitude range from the point-source depth."""
    from astropy.io import fits
    hdr = fits.getheader(cfg.image_path("kron"))
    nx, ny = (cfg.images.section[2], cfg.images.section[3]) if cfg.images.section else (hdr["NAXIS1"], hdr["NAXIS2"])
    block = int(min(MAX_BLOCK_PIX, min(nx, ny) // 4 // 100 * 100))
    mag_hi = round(depth_mag + DEPTH_MARGIN_MAG, 1)
    log.info("image %d x %d px: block_pix %d; 5-sigma point-source depth %.2f AB -> [inject.R] mag up to %.1f",
             nx, ny, block, depth_mag, mag_hi)
    inject = dataclasses.replace(cfg.inject, block_pix=block,
                                 R=dataclasses.replace(cfg.inject.R, mag=(cfg.inject.R.mag[0], mag_hi)))
    return dataclasses.replace(cfg, inject=inject)


def point_source_depth(cfg: Config, noise: Any) -> float:
    """5-sigma point-source depth (AB) in the smallest aperture at the reference depth of the noise model."""
    from abckron.psf import GrowthCurve
    growth = GrowthCurve.from_psf(cfg.image_path("psf_matched"), cfg.aperture_radii_pix, cfg.photometry.ee_norm,
                                  cfg.photometry.ee_floors)
    r0 = float(cfg.aperture_radii_pix[0])
    return float(cfg.field.zeropoint_ab - 2.5 * np.log10(5 * float(noise.sig(r0)) / float(growth(r0))))


def run_field(images: str | Path, catalog: str | Path | None = None, out: str | Path = "abckron_run",
              name: str | None = None, bands: list[str] | None = None, workers: int | None = None,
              command: str = "abckron run", catalog_format: str = "auto") -> Path:
    """Prepare (if needed), configure, calibrate, validate and apply for one field; return DIR/totals.fits."""
    from abckron.noise import load_noise, run_noise
    from abckron.pipeline import run_all
    t0 = time.time()
    images, out = Path(images).resolve(), Path(out).resolve()
    catalog = Path(catalog).resolve() if catalog else None
    name = name or images.name
    workers = workers or min(8, os.cpu_count() or 1)
    out.mkdir(parents=True, exist_ok=True)
    log.info("[1/4] configuration for %s (out: %s, %d workers)", images, out, workers)
    cfg, needs_prepare = build_config(images, out, name, catalog, bands, workers, catalog_format)
    if needs_prepare:
        record = cfg.image_path("kron").parent / "prepare.json"
        if record.exists():
            if json.loads(record.read_text()).get("config") != cfg.to_dict()["prepare"]:
                raise ValueError(f"{record.parent} was prepared with other [prepare] settings; use a new --out")
            log.info("[2/4] prepared images exist in %s; reused", cfg.path(cfg.images.dir))
        else:
            from abckron.prepare import prepare
            log.info("[2/4] preparing the images (PSFs from stars in the field, PSF matching, stacks)")
            prepare(cfg)
    else:
        log.info("[2/4] images already prepared")
    runs = out / "runs"
    log.info("[3/4] noise model and depth")
    noise_path = run_noise(cfg, runs, command) / "noise_model.json"
    cfg = set_image_dependent(cfg, point_source_depth(cfg, load_noise(noise_path)))
    cfg_path = out / f"{name}.toml"
    cfg_path.write_text(dump_toml(cfg))
    log.info("configuration written to %s", cfg_path)
    log.info("[4/4] measure, injections, calibration, validation, totals, report (%.0f s so far)", time.time() - t0)
    run_dir = run_all(cfg, runs, command, uses={"noise": noise_path})
    steps = json.loads((run_dir / "state.json").read_text())["steps"]
    totals = out / "totals.fits"
    shutil.copy2(steps["apply"]["product"], totals)
    log.info("done in %.1f min: totals %s (copy of %s), model %s, report %s", (time.time() - t0) / 60, totals,
             steps["apply"]["product"], steps["calibrate"]["product"], steps["report"]["product"])
    return totals


def run_config(cfg: Config, runs: str | Path, command: str, **run_all_kw: Any) -> Path:
    """Prepare the images if `[prepare] bands` is set and they do not exist, then run every step; the run directory."""
    from abckron.pipeline import run_all
    if cfg.prepare.bands and not cfg.image_path("kron").exists():
        from abckron.prepare import prepare
        log.info("preparing the images from the bands %s", list(cfg.prepare.bands))
        prepare(cfg)
    return run_all(cfg, runs, command, **run_all_kw)


def add_run_parser(sub: Any) -> None:
    from abckron.pipeline import SKIPPABLE, STEPS
    p = sub.add_parser("run", help="totals for a field: from an image directory (configuration written) or from -c CONFIG")
    p.add_argument("images", type=Path, nargs="?", default=None,
                   help="directory of prepared images or of per-band sci / wht images (without -c)")
    p.add_argument("-c", "--config", type=Path, default=None, help="configuration file (instead of IMAGES)")
    p.add_argument("--local", type=Path, default=None, help="with -c: machine-local overrides (paths)")
    p.add_argument("--catalog", type=Path, default=None,
                   help="with IMAGES: release catalog: aperpy SUPER, SExtractor (FITS, FITS_LDAC, ASCII_HEAD) or "
                        "DJA/grizli; the format is detected from the columns")
    p.add_argument("--catalog-format", choices=("auto", "aperpy", "sextractor", "dja"), default="auto",
                   help="format of --catalog (default: detected)")
    p.add_argument("--out", type=Path, default=Path("abckron_run"), help="with IMAGES: output directory")
    p.add_argument("--name", default=None, help="with IMAGES: field name (default: the image directory's name)")
    p.add_argument("--bands", nargs="+", default=None, help="with IMAGES: the bands to use, reddest last")
    p.add_argument("--workers", type=int, default=None, help="injection processes (default: the config, or min(8, cores))")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="with -c: root of the versioned run directories")
    p.add_argument("--use", action="append", default=[], metavar="STEP=PATH",
                   help=f"with -c: use an existing product instead of running STEP ({', '.join(STEPS)})")
    p.add_argument("--skip", action="append", default=[], choices=SKIPPABLE, help="with -c: do not run this step")
    p.add_argument("--resume", type=Path, default=None, help="with -c: continue runs/run-all/vNN")
    p.add_argument("--kernel", default=None, help="with -c: [kernel] mode for calibrate: fit, gaussian or frozen:PATH")
    p.add_argument("--no-reuse", action="store_true", help="inject every set again even if an identical set exists")
    p.set_defaults(func=_cmd_run)


def _cmd_run(args: Any) -> int:
    from abckron.cli import command_line
    from abckron.config import load_config
    from abckron.pipeline import _parse_uses
    if (args.images is None) == (args.config is None):
        raise SystemExit("abckron run: give either an image directory or -c CONFIG")
    if args.config is None:
        run_field(args.images, args.catalog, args.out, args.name, args.bands, args.workers, command_line(args),
                  args.catalog_format)
        return 0
    cfg = load_config(args.config, args.local)
    if args.workers:
        cfg = dataclasses.replace(cfg, pipeline=dataclasses.replace(cfg.pipeline, workers=args.workers))
    run_dir = run_config(cfg, args.runs, command_line(args), uses=_parse_uses(args.use), skips=set(args.skip),
                         resume=args.resume, kernel_spec=args.kernel, reuse=not args.no_reuse)
    log.info("finished: %s", run_dir)
    return 0
