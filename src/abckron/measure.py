"""Measurement of detections: aperpy-emulating photometry on the Kron image, local depth, nearest
neighbor, contamination and halo features, and the match to the release catalog.

Ported from the v03b study (MINERVA UDS study code): `common.photometry`,
`common.measure_target` (matching fix `is_absorbed_match`), `measure_real.main`, and the joins of
`halo_select_v04.real_rows`. The study's half-pixel-offset photometry (`p_` columns), the
segmentation-masked circular fluxes (`fm_`) and the band-split photometry are not ported (package
plan D6, D8); `f_auto` (area-filled Kron flux) is kept for the emulation check.

`measure` returns one row per detection with the columns
- det_id: detection number (its value in the segmentation map);
- x, y, a, b, theta, tnpix, sep_flag: SEP detection (zero-based pixels; theta <= pi/2 as aperpy);
- f_d020 ...: circular fluxes on the Kron image, centered, invalid pixels masked (area-corrected),
  no segment mask;
- kron_factor: kron_fact times the SEP Kron radius (other segments and invalid pixels masked),
  floored at kron_min;
- f_auto: Kron-ellipse flux, other segments and invalid pixels masked, masked area filled;
- f_auto_nofill: Kron-ellipse flux with other segments left out (no fill), no invalid-pixel mask;
- kron_flag: SEP flags of the Kron radius and the ellipse sum;
- kron_area_masked_frac: fraction of the Kron ellipse covered by other segments;
- r_kron_circ: circularized Kron radius kron_factor sqrt(a b) (pixels);
- depth: local depth factor (noise.local_depth_factor);
- nn_dist_pix: distance to the nearest other detection;
- zeta_px, zeta_n, d_seg, mfrac_iso2, zamp_iso, zown: features (abckron.features); zamp_iso and
  mfrac_iso2 only when the method's crowding rules read them;
- cat_id: id of the release-catalog row within match_radius_pix (-1: none);
- cat_<col>: catalog columns named in `[catalog] select` (NaN without a match);
- cat_match_dist: distance to the matched catalog position (pixels; NaN without a match);
- selected: matched, passes `[catalog] select`, finite depth (the sources the calibration uses).

Fluxes are in the unit of the Kron image (nJy for MINERVA).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import sep
from astropy.table import Table
from scipy.spatial import cKDTree

from abckron.config import LEGACY_CONC_METHODS, Config, parse_select
from abckron.detect import detect, detection_image, native
from abckron.features import FEATURE_COLUMNS, measure_features
from abckron.inputs import required_columns, use_aper_index
from abckron.multiband import image_keys, is_multiband, read_detection_image
from abckron.noise import NoiseModel, load_noise, local_depth, noise_meta

log = logging.getLogger(__name__)

# aperpy SUPER catalog column names
CATALOG_ID = "id"
CATALOG_XY = ("x", "y")          # zero-based mosaic pixels; image pixels = mosaic - [catalog] xy_offset
CATALOG_RADEC = ("ra", "dec")    # degrees, for xy_offset = "wcs"
THETA_MAX = np.pi / 2            # aperpy's angle convention: theta = min(theta, pi / 2)


# ------------------------------------------------------------------------------------------------
# photometry
# ------------------------------------------------------------------------------------------------
def conc_columns(cfg: Config) -> tuple[str, str]:
    """Columns of the concentration f(D) / f(conc_factor x D) (lookup feature conc): from method v4.1 the
    [photometry] conc_diameter_arcsec and conc_factor, before it the first and third apertures of the set."""
    if cfg.field.method_version in LEGACY_CONC_METHODS:
        ap = cfg.aperture_columns
        return ap[0], ap[2]
    d = cfg.photometry.conc_diameter_arcsec
    c_in, c_out = (f"f_d{int(round(x * 100)):03d}" for x in (d, d * cfg.photometry.conc_factor))
    return c_in, c_out


def extra_aperture_items(cfg: Config) -> list[tuple[str, float]]:
    """Concentration apertures outside the aperture set, measured as well: (column, radius in pixels)."""
    if cfg.field.method_version in LEGACY_CONC_METHODS:
        return []
    d = cfg.photometry.conc_diameter_arcsec
    items = [(c, x / 2.0 / cfg.field.pixel_scale_arcsec)
             for c, x in zip(conc_columns(cfg), (d, d * cfg.photometry.conc_factor), strict=True)]
    return [(c, r) for c, r in items if c not in cfg.aperture_columns]


def photometry_mask(kerr: np.ndarray) -> np.ndarray:
    """SEP mask (float32, 1 = masked) of Kron-image pixels without a positive finite error."""
    mask = np.zeros(kerr.shape, np.float32)
    mask[~(kerr > 0) | ~np.isfinite(kerr)] = 1.0
    return mask


def photometry(kimg: np.ndarray, kerr: np.ndarray, photmask: np.ndarray, seg: np.ndarray, seg_id: np.ndarray,
               x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, theta: np.ndarray,
               cfg: Config) -> dict[str, np.ndarray]:
    """Vectorized aperpy photometry on the Kron image at (x, y).

    Args:
        kimg, kerr: Kron image and error (float32, native byte order).
        photmask: `photometry_mask(kerr)`.
        seg: detection segmentation (int32); seg_id: segment id of each source (int32).
        x, y, a, b, theta: SEP shape of each source (theta already capped at pi/2).
        cfg: aperture set (`[photometry]`, `[field] pixel_scale_arcsec`) and Kron definition.

    Returns:
        Circular fluxes (`cfg.aperture_columns`), kron_factor, f_auto, f_auto_nofill, kron_flag,
        kron_area_masked_frac, r_kron_circ.
    """
    p = cfg.photometry
    out: dict[str, np.ndarray] = {}
    for col, r in [*zip(cfg.aperture_columns, cfg.aperture_radii_pix, strict=True), *extra_aperture_items(cfg)]:
        out[col], _, _ = sep.sum_circle(kimg, x, y, r, err=kerr, mask=photmask, subpix=0)
    kr, kflag = sep.kron_radius(kimg, x, y, a, b, theta, p.kron_param, mask=photmask, segmap=seg, seg_id=seg_id)
    kr = np.maximum(np.nan_to_num(kr, nan=0.0) * p.kron_fact, p.kron_min)
    f, _, fflag = sep.sum_ellipse(kimg, x, y, a, b, theta, kr, err=kerr, mask=photmask, subpix=0, segmap=seg,
                                  seg_id=seg_id)
    fn, _, _ = sep.sum_ellipse(kimg, x, y, a, b, theta, kr, subpix=0, segmap=seg, seg_id=seg_id)
    ones = np.ones_like(kimg)
    tot, _, _ = sep.sum_ellipse(ones, x, y, a, b, theta, kr, subpix=0)
    unm, _, _ = sep.sum_ellipse(ones, x, y, a, b, theta, kr, subpix=0, segmap=seg, seg_id=seg_id)
    out["kron_factor"] = kr
    out["f_auto"] = f
    out["f_auto_nofill"] = fn
    out["kron_flag"] = kflag | fflag
    with np.errstate(divide="ignore", invalid="ignore"):
        out["kron_area_masked_frac"] = 1 - unm / tot
    out["r_kron_circ"] = kr * np.sqrt(a * b)
    return out


def nearest_neighbor_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from each detection to the nearest other one (pixels; inf if alone)."""
    xy = np.c_[x, y]
    if len(xy) < 2:
        return np.full(len(xy), np.inf)
    dd, _ = cKDTree(xy).query(xy, k=2)
    return dd[:, 1]


def is_absorbed_match(pre_dist: np.ndarray | float, pre_flux: np.ndarray | float, match_radius_pix: float,
                      flux_share: float) -> np.ndarray:
    """Matching fix (study v04): the detection matched to an injection is an existing object.

    True where a detection of the image without the injection lies within `match_radius_pix` of the
    matched detection (`pre_dist`) and carries more than `flux_share` of its detection flux
    (`pre_flux`): an injection 2-3 px from an existing object pulls the blended centroid within the
    match radius, and the matched detection is then the existing object.
    """
    return (np.asarray(pre_dist, float) <= match_radius_pix) & (np.asarray(pre_flux, float) > flux_share)


def feature_names(cfg: Config) -> tuple[str, ...]:
    """Features the method reads (`inputs.required_columns`), plus zeta_n with zeta_px."""
    need = set(required_columns(cfg))
    names = tuple(c for c in FEATURE_COLUMNS if c in need)
    return names + ("zeta_n",) if "zeta_px" in names else names


# ------------------------------------------------------------------------------------------------
# one image
# ------------------------------------------------------------------------------------------------
def measure_image(kimg: np.ndarray, kerr: np.ndarray, det: np.ndarray, noise: NoiseModel,
                  cfg: Config) -> tuple[Table, np.ndarray]:
    """Detect on `det` and measure every detection on the Kron image (no catalog match).

    Args:
        kimg, kerr: Kron image and error (converted to native float32).
        det: detection image sci / err (`detect.detection_image`).
        noise: noise model (its err_ref sets the depth factor).
        cfg: configuration.

    Returns:
        The measured table (one row per detection) and the segmentation map.
    """
    t0 = time.time()
    objs, seg = detect(det, cfg.detection)
    n = len(objs)
    log.info("detected %d objects in %.1f s", n, time.time() - t0)
    kimg, kerr = native(kimg), native(kerr)
    photmask = photometry_mask(kerr)
    x, y, a, b = objs["x"], objs["y"], objs["a"], objs["b"]
    theta = np.minimum(objs["theta"], THETA_MAX)
    ids = np.arange(1, n + 1, dtype=np.int32)
    t = Table({"det_id": ids, "x": x, "y": y, "a": a, "b": b, "theta": theta, "tnpix": objs["tnpix"],
               "sep_flag": objs["flag"]})
    if is_multiband(cfg):
        t["det_peak"] = objs["peak"]            # peak of the detection image in the segment
    for k, v in photometry(kimg, kerr, photmask, seg, ids, x, y, a, b, theta, cfg).items():
        t[k] = v
    del photmask
    t["depth"] = local_depth(kerr, x, y, noise.err_ref, cfg.noise.depth_radius_pix)
    t["nn_dist_pix"] = nearest_neighbor_distance(x, y)
    log.info("photometry and depth in %.1f s", time.time() - t0)
    names = feature_names(cfg)
    r_a = cfg.aperture_radii_pix[use_aper_index(np.asarray(t["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                                                cfg.field.pixel_scale_arcsec)]
    valid = (kerr > 0) & np.isfinite(kerr)
    feats = measure_features(kimg, seg, valid, ids, np.asarray(x), np.asarray(y), np.asarray(t["tnpix"], float),
                             np.asarray(t["r_kron_circ"], float), r_a, cfg.features, names, cfg.inject.stamp_half_pix)
    for k in names:
        t[k] = feats[k]
    log.info("features %s in %.1f s", list(names), time.time() - t0)
    return t, seg


# ------------------------------------------------------------------------------------------------
# release catalog
# ------------------------------------------------------------------------------------------------
_OPS = {"==": np.equal, "!=": np.not_equal, ">=": np.greater_equal, "<=": np.less_equal, ">": np.greater, "<": np.less}


def select_mask(columns: dict[str, np.ndarray], clauses: list[tuple[str, str, float]], n: int) -> np.ndarray:
    """Rows passing every clause (NaN fails every comparison except !=)."""
    ok = np.ones(n, bool)
    for col, op, val in clauses:
        with np.errstate(invalid="ignore"):
            ok &= _OPS[op](np.asarray(columns[col], float), val)
    return ok


def catalog_columns(cfg: Config) -> list[str]:
    """Release-catalog columns `measure` reads: id, positions (x, y or ra, dec) and the `select` columns."""
    sel_cols = [c for c, _, _ in parse_select(cfg.catalog.select)]
    pos_cols = list(CATALOG_RADEC if isinstance(cfg.catalog.xy_offset, str) else CATALOG_XY)
    return list(dict.fromkeys([CATALOG_ID, *pos_cols, *sel_cols]))


def check_measure_inputs(cfg: Config, noise_path: str | Path) -> None:
    """Fail before any work (and before a run directory exists): images, noise model and catalog columns.

    Raises:
        FileNotFoundError: a file is missing.
        KeyError: the catalog lacks a column `measure` reads.
        ValueError: the noise file is neither a noise model nor a model file.
    """
    files = [cfg.image_path(k) for k in image_keys(cfg)] + [Path(noise_path)]
    if cfg.catalog.path:
        files.append(cfg.path(cfg.catalog.path))
    missing = [str(p) for p in files if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"measure: missing input files {missing}")
    load_noise(noise_path)
    if cfg.catalog.path:
        path = cfg.path(cfg.catalog.path)
        lacking = [c for c in catalog_columns(cfg) if c not in open_catalog(path).colnames]
        if lacking:
            raise KeyError(f"catalog {path} lacks the columns {lacking} ([catalog] select and xy_offset)")


def open_catalog(path: Path) -> Table:
    """The release catalog (FITS tables memory-mapped)."""
    return Table.read(path, memmap=True) if path.suffix.lower() in (".fits", ".fit", ".fts") else Table.read(path)


def read_catalog(path: Path, columns: list[str]) -> dict[str, np.ndarray]:
    """Named columns of the release catalog as arrays (FITS tables are memory-mapped)."""
    cat = open_catalog(path)
    missing = [c for c in columns if c not in cat.colnames]
    if missing:
        raise KeyError(f"catalog {path} lacks the columns {missing}")
    out = {}
    for c in columns:
        col = cat[c]
        out[c] = np.array(col.filled(np.nan) if np.ma.isMaskedArray(col) and col.dtype.kind == "f" else col)
    return out


def catalog_pixels(cols: dict[str, np.ndarray], cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Catalog positions in the zero-based pixels of the prepared images.

    `[catalog] xy_offset` = [x0, y0]: catalog x, y minus the offset (the cutout origin in the mosaic) and minus the
    origin of `[images] section`; "wcs": catalog ra, dec through the WCS of the Kron image (of its section).
    """
    if isinstance(cfg.catalog.xy_offset, str):
        from abckron.images import image_wcs

        w = image_wcs(cfg.image_path("kron"), cfg.images.slices)
        if w is None:
            raise ValueError("[catalog] xy_offset = 'wcs' but the Kron image has no celestial WCS")
        cx, cy = w.all_world2pix(cols[CATALOG_RADEC[0]], cols[CATALOG_RADEC[1]], 0)
        return np.asarray(cx, float), np.asarray(cy, float)
    x0, y0 = cfg.catalog.xy_offset
    if cfg.images.section:
        x0, y0 = x0 + cfg.images.section[0], y0 + cfg.images.section[1]
    return np.asarray(cols[CATALOG_XY[0]], float) - x0, np.asarray(cols[CATALOG_XY[1]], float) - y0


def match_catalog(t: Table, cfg: Config, shape: tuple[int, int]) -> None:
    """Add the release-catalog match (cat_id, cat_<select columns>, cat_match_dist) and `selected` to `t`.

    Each detection takes the nearest catalog position within `[catalog] match_radius_pix`. With an
    empty `[catalog] path` nothing is matched and `selected` is finite depth alone.
    """
    clauses = parse_select(cfg.catalog.select)
    finite_depth = np.isfinite(np.asarray(t["depth"], float))
    if not cfg.catalog.path:
        log.warning("no release catalog ([catalog] path empty): selected = finite depth only")
        t["cat_id"] = np.full(len(t), -1, dtype=np.int64)
        t["selected"] = finite_depth
        return
    path = cfg.path(cfg.catalog.path)
    sel_cols = list(dict.fromkeys(c for c, _, _ in clauses))
    cols = read_catalog(path, catalog_columns(cfg))
    cx, cy = catalog_pixels(cols, cfg)
    r = cfg.catalog.match_radius_pix
    ny, nx = shape
    # catalog rows that can lie within r of a detection (detections lie in -0.5 .. n - 0.5)
    inside = (cx > -1 - r) & (cx < nx + r) & (cy > -1 - r) & (cy < ny + r)
    near = np.flatnonzero(np.isfinite(cx) & np.isfinite(cy) & inside)
    n = len(t)
    idx = np.full(n, -1)
    dist = np.full(n, np.nan)
    if near.size:
        d, j = cKDTree(np.c_[cx[near], cy[near]]).query(np.c_[t["x"], t["y"]], distance_upper_bound=r)
        ok = np.isfinite(d)
        idx[ok], dist[ok] = near[j[ok]], d[ok]
    matched = idx >= 0
    cat_id = np.full(n, -1, dtype=np.int64)
    cat_id[matched] = np.asarray(cols[CATALOG_ID])[idx[matched]]
    t["cat_id"] = cat_id
    sel_vals = {}
    for c in sel_cols:
        v = np.full(n, np.nan)
        v[matched] = np.asarray(cols[c], float)[idx[matched]]
        t[f"cat_{c}"] = sel_vals[c] = v
    t["cat_match_dist"] = dist
    t["selected"] = matched & select_mask(sel_vals, clauses, n) & finite_depth
    log.info("catalog %s: %d rows near the image; %d of %d detections matched within %.1f px; %d selected (%s)",
             path.name, near.size, int(matched.sum()), n, r, int(t["selected"].sum()), cfg.catalog.select or "all")


# ------------------------------------------------------------------------------------------------
# field level
# ------------------------------------------------------------------------------------------------
def measure(cfg: Config, noise: NoiseModel) -> tuple[Table, np.ndarray]:
    """Detect and measure the prepared images of a field and match the release catalog.

    Returns:
        The measured table and the detection segmentation map.
    """
    from abckron.images import load_images

    if is_multiband(cfg):
        det = read_detection_image(cfg)
    else:
        im = load_images(cfg, {"detect_sci": np.float32, "detect_err": np.float32})
        det = detection_image(im.pop("detect_sci"), im.pop("detect_err"))
        del im
    k = load_images(cfg, {"kron": np.float32, "kron_err": np.float32})
    if k["kron"].shape != det.shape:
        raise ValueError(f"Kron image {k['kron'].shape} and detection image {det.shape} differ in shape")
    t, seg = measure_image(k["kron"], k["kron_err"], det, noise, cfg)
    match_catalog(t, cfg, det.shape)
    t.meta["CFGSHA"] = cfg.sha256()[:16]
    t.meta["MEASSHA"] = cfg.measurement_sha256()
    t.meta.update(noise_meta(noise))
    return t, seg


def run_measure(cfg: Config, noise_path: str | Path, runs_root: str | Path, command: str,
                save_segmap: bool = False) -> Path:
    """`abckron measure`: measure a field into a new `runs_root/measure/vNN`.

    Writes measured.fits (and segmap.fits with `save_segmap`), config.resolved.toml, MANIFEST.json,
    README.md and measure.log. `noise_path` is a noise_model.json or a model.json (its noise model:
    a table to apply a model to must be measured with the model's own noise model).
    """
    from astropy.io import fits

    from abckron.io import write_table
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    check_measure_inputs(cfg, noise_path)
    run_dir = next_version_dir(Path(runs_root) / "measure")
    with run_log(run_dir, "measure"):
        t0 = time.time()
        log.info("abckron measure -> %s", run_dir)
        noise = load_noise(noise_path)
        t, seg = measure(cfg, noise)
        out = {"measured": write_table(t, run_dir / "measured.fits")}
        products = {"measured.fits": "one row per detection: detection, photometry, depth, features, catalog match"}
        if save_segmap:
            out["segmap"] = run_dir / "segmap.fits"
            fits.writeto(out["segmap"], seg)
            products["segmap.fits"] = "detection segmentation (detection det_id has value det_id)"
        inputs = {k: cfg.image_path(k) for k in image_keys(cfg)}
        inputs["noise_model"] = Path(noise_path)
        if cfg.catalog.path:
            inputs["catalog"] = cfg.path(cfg.catalog.path)
        params = {"n_detections": len(t), "n_selected": int(np.sum(t["selected"])),
                  "seconds": round(time.time() - t0, 1)}
        write_manifest(run_dir, command, cfg, inputs, out, params)
        write_readme(run_dir, "abckron measure", command, cfg, products)
        log.info("measured %d detections in %.1f s", len(t), time.time() - t0)
    return run_dir
