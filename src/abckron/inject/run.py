"""Injection runner: one render pass per trial with every column the calibration and validation need.

Fuses the study's four passes (MINERVA UDS study code): `inject.run_trial` with
`common.measure_target` (detect with and without the source, match, catalog photometry), then
`remeasure_model.run` (noiseless-model fluxes in the measured apertures, zeta_K), `contam_features.run`
(r_iso, d_seg, mfrac_iso2, zamp_iso) and `halo_features_v03.run` (zown, pre_dist, pre_flux). The study
re-rendered and re-detected every trial in each pass; detection is deterministic for a given stamp, so one
pass gives the same numbers (REVIEW R9, PKG-12; tests/test_inject_run.py compares with the study's files).
New per trial (REVIEW Section 5): the noiseless model and the noisy Kron image in every aperture at the true
position, for the references ideal_tc and ref_true. Detection, photometry, depth and features are the
functions of `abckron.detect`, `abckron.measure`, `abckron.noise` and `abckron.features` (one implementation for
real and injected sources).

Output columns (one row per trial; float NaN, int -1 or False where a column does not apply):

- design: trial, set, x, y (true image position), block, split, target_snr, mag_total, kind, re_arcsec,
  n_sersic, q, pa;
- truth: true_total_njy, true_depth, true_snr (target aperture), stamp_fraction, true_frac_dXXX (unit model,
  unmasked), x_stamp_offset, y_stamp_offset;
- true-position fluxes: model_true_f_dXXX (noiseless model) and noisy_true_f_dXXX (Kron image with the
  source), invalid pixels masked;
- detection: detected, n_objects, match_dist, preexisting (an earlier detection within the match radius of the
  true position), pre_dist, pre_flux, absorbed_match (matching fix);
- catalog photometry: meas_x, meas_y (stamp pixels; image = meas + stamp offset), a, b, theta, tnpix, sep_flag,
  f_dXXX, f_auto, f_auto_nofill, kron_factor, kron_flag, kron_area_masked_frac, r_kron_circ, depth,
  nn_dist_pix, nn_flux_ratio;
- model and features: model_f_dXXX (noiseless model at the measured centroid), model_f_auto,
  model_f_auto_nofill, zeta_px, zeta_n, r_iso, d_seg, mfrac_iso2, zamp_iso, zown.

`preexisting` keeps the study's original definition; the study's later `measure_target` folded the matching
fix into it, here it is the separate column `absorbed_match`. A trial is scored when it is detected, not
preexisting, not an absorbed match and has a finite depth (`scored_mask`).
"""
from __future__ import annotations

import hashlib
import logging
import multiprocessing as mp
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sep
from astropy.io import fits
from astropy.table import Table, vstack

from abckron.config import Config, config_from_dict
from abckron.detect import detect, native
from abckron.features import iso_radius, own_segment_dipole, segment_neighbors, window_half, zamp_iso, zeta_kron
from abckron.inject.design import make_design
from abckron.inject.render import render_unit_pair
from abckron.inputs import use_aper_index
from abckron.measure import extra_aperture_items, is_absorbed_match, photometry, photometry_mask
from abckron.multiband import Multiband, OnecatMultiband, image_keys, is_multiband, open_multiband
from abckron.noise import NoiseModel, load_noise, local_depth_factor, noise_meta

log = logging.getLogger(__name__)

IMAGE_KEYS = ("detect_sci", "detect_err", "kron", "kron_err")
PROGRESS_EVERY_S = 20.0          # injection progress is logged at most this often (and at the end)
DESIGN_COLUMNS = ("trial", "set", "x", "y", "block", "split", "target_snr", "mag_total", "kind", "re_arcsec",
                  "n_sersic", "q", "pa")


def output_schema(cfg: Config) -> dict[str, tuple[str, Any]]:
    """Measured output columns (name -> (numpy dtype, fill value)), in table order."""
    ap = cfg.aperture_columns
    f8, i8, b1 = "f8", "i8", "?"
    cols: dict[str, tuple[str, Any]] = {}
    for name in ("true_total_njy", "true_depth", "true_snr", "stamp_fraction"):
        cols[name] = (f8, np.nan)
    cols |= {f"true_frac_{c.removeprefix('f_')}": (f8, np.nan) for c in ap}
    cols |= {"x_stamp_offset": (i8, -1), "y_stamp_offset": (i8, -1)}
    cols |= {f"model_true_{c}": (f8, np.nan) for c in ap}
    cols |= {f"noisy_true_{c}": (f8, np.nan) for c in ap}
    cols |= {"detected": (b1, False), "n_objects": (i8, 0), "match_dist": (f8, np.nan), "preexisting": (b1, False),
             "pre_dist": (f8, np.nan), "pre_flux": (f8, np.nan), "absorbed_match": (b1, False)}
    for name in ("meas_x", "meas_y", "a", "b", "theta"):
        cols[name] = (f8, np.nan)
    cols |= {"tnpix": (i8, -1), "sep_flag": (i8, -1)}
    cols |= {c: (f8, np.nan) for c in [*ap, *(c for c, _ in extra_aperture_items(cfg))]}
    cols |= {"f_auto": (f8, np.nan), "f_auto_nofill": (f8, np.nan), "kron_factor": (f8, np.nan), "kron_flag": (i8, -1)}
    for name in ("kron_area_masked_frac", "r_kron_circ", "depth", "nn_dist_pix", "nn_flux_ratio"):
        cols[name] = (f8, np.nan)
    cols |= {f"model_{c}": (f8, np.nan) for c in ap}
    cols |= {"model_f_auto": (f8, np.nan), "model_f_auto_nofill": (f8, np.nan), "zeta_px": (f8, np.nan),
             "zeta_n": (i8, -1)}
    for name in ("r_iso", "d_seg", "mfrac_iso2", "zamp_iso", "zown"):
        cols[name] = (f8, np.nan)
    if is_multiband(cfg):       # SED class of the source (-1: flat f_nu) and the detection image's peak in its segment
        cols |= {"sed_class": (i8, -1), "det_peak": (f8, np.nan)}
    return cols


def scored_mask(table: Table) -> np.ndarray:
    """Trials that enter calibration and validation: detected, not preexisting, not an absorbed match
    (matching fix), finite depth."""
    return (np.asarray(table["detected"], bool) & ~np.asarray(table["preexisting"], bool)
            & ~np.asarray(table["absorbed_match"], bool) & np.isfinite(np.asarray(table["depth"], float)))


# ------------------------------------------------------------------------------------------------
# per-process context
# ------------------------------------------------------------------------------------------------
@dataclass
class TrialContext:
    """Images (memory-mapped), PSFs and noise model shared by the trials of one process."""

    cfg: Config
    noise: NoiseModel
    images: dict[str, np.ndarray]
    psf_native: np.ndarray
    psf_matched: np.ndarray
    templates: Any = None                    # TemplateRenderer when [inject.T] library is set (design T)
    multi: Multiband | OnecatMultiband | None = None   # bands of a multi-band detection image ([detection] image)

    @classmethod
    def open(cls, cfg: Config, noise: NoiseModel) -> TrialContext:
        """Memory-map the four prepared images, read both PSFs (float64) and open the template library if set."""
        keys = ("kron", "kron_err") if is_multiband(cfg) else IMAGE_KEYS     # multi-band: detection from the bands
        images = {k: fits.getdata(cfg.image_path(k), memmap=True)[cfg.images.slices] for k in keys}
        shapes = {k: v.shape for k, v in images.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f"prepared images differ in shape: {shapes}")
        psf_nat = native(fits.getdata(cfg.image_path("psf_native")), np.float64)
        psf_mat = native(fits.getdata(cfg.image_path("psf_matched")), np.float64)
        from abckron.inject.templates import TemplateLibrary, TemplateRenderer, library_path
        lib = library_path(cfg)
        renderer = TemplateRenderer(TemplateLibrary.load(lib), psf_nat, psf_mat) if lib is not None else None
        if is_multiband(cfg) and lib is not None:
            raise ValueError("template injections (design T) are not implemented for a multi-band detection image")
        return cls(cfg, noise, images, psf_nat, psf_mat, renderer, open_multiband(cfg) if is_multiband(cfg) else None)


_CTX: dict[str, TrialContext] = {}


def _worker_init(cfg_dict: dict, base_dir: str, noise_dict: dict) -> None:
    _CTX["ctx"] = TrialContext.open(config_from_dict(cfg_dict, base_dir), NoiseModel.from_dict(noise_dict))


def _worker_run(row: dict) -> dict:
    return run_trial(row, _CTX["ctx"])


# ------------------------------------------------------------------------------------------------
# one trial
# ------------------------------------------------------------------------------------------------
def stamp_detection_image(sci: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Detection image sci / err of a stamp (float64, as the study): 0 where err <= 0 or the ratio is not finite
    (a NaN science pixel with a positive error), as `detect.detection_image` gives for real sources."""
    with np.errstate(divide="ignore", invalid="ignore"):
        det = np.where(err > 0, sci / err, 0.0)
    det[~np.isfinite(det)] = 0.0
    return det


def run_trial(row: Mapping[str, Any], ctx: TrialContext) -> dict[str, Any]:
    """Render, detect, match and measure one injection (one render pass).

    Dtypes follow the study: detection and catalog photometry on float32 copies, model fluxes and
    features on float64 (SEP sums in float32 internally either way).

    Args:
        row: one design row (`make_design` columns).
        ctx: images, PSFs and noise model.

    Returns:
        The columns of `output_schema` that apply to this trial (the rest are filled by `results_table`).
    """
    cfg, nm = ctx.cfg, ctx.noise
    h = cfg.inject.stamp_half_pix
    radii = cfg.aperture_radii_pix
    ap_cols = cfg.aperture_columns
    n_ap = radii.size
    rmin = cfg.features.min_radius_pix
    xi, yi = int(round(float(row["x"]))), int(round(float(row["y"])))
    ny, nx = ctx.images["kron"].shape
    if not (h <= xi < nx - h and h <= yi < ny - h):
        raise ValueError(f"trial {row['trial']}: stamp at ({xi}, {yi}) leaves the image; raise edge_margin_pix")
    sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
    multi = ctx.multi
    if multi is None:
        opt, oerr = native(ctx.images["detect_sci"][sl], np.float64), native(ctx.images["detect_err"][sl], np.float64)
    kimg, kerr = native(ctx.images["kron"][sl], np.float64), native(ctx.images["kron_err"][sl], np.float64)
    tx, ty = float(row["x"]) - xi + h, float(row["y"]) - yi + h
    re_pix = float(row["re_arcsec"]) / cfg.field.pixel_scale_arcsec
    if str(row["kind"]) == "template":
        if ctx.templates is None:
            raise ValueError("a template trial needs [inject.T] library")
        s_nat, s_mat = ctx.templates.render(int(row["n_sersic"]), float(row["q"]), int(row["pa"]), tx, ty, kimg.shape)
    else:
        s_nat, s_mat = render_unit_pair(str(row["kind"]), re_pix, float(row["n_sersic"]), float(row["q"]),
                                        float(row["pa"]), tx, ty, kimg.shape, ctx.psf_native, ctx.psf_matched)

    # truth: flux normalization (G: target S/N in the target aperture at the local depth; R: magnitude)
    frac, _, _ = sep.sum_circle(native(s_mat, np.float64), np.full(n_ap, tx), np.full(n_ap, ty), radii, subpix=0)
    true_depth = local_depth_factor(kerr, tx, ty, nm.err_ref, cfg.noise.depth_radius_pix)
    j = cfg.inject.G.snr_aperture_idx
    sig_t = float(nm.sig(radii[j])) * true_depth
    if str(row["set"]) == "G":
        total = float(row["target_snr"]) * sig_t / frac[j]
    else:
        total = 10 ** (-0.4 * (float(row["mag_total"]) - cfg.field.zeropoint_ab))
    out: dict[str, Any] = {"true_total_njy": total, "true_depth": true_depth, "true_snr": total * frac[j] / sig_t,
                           "stamp_fraction": float(s_mat.sum()), "x_stamp_offset": xi - h, "y_stamp_offset": yi - h}
    for c, f in zip(ap_cols, frac, strict=True):
        out[f"true_frac_{c.removeprefix('f_')}"] = float(f)

    # the source on the Kron image; fluxes at the true position (invalid pixels masked)
    if multi is None:
        model = native(total * s_mat, np.float64)
        kimg_src = kimg + total * s_mat
    else:                       # the source goes into every band; the Kron image gets its noiseless model
        scis, rmss = multi.window(sl)
        fluxes, out["sed_class"] = multi.band_fluxes(total, rmss, h, h, float(row["sed_u"]) if multi.mix is not None else 0.0,
                                                     cfg.field.zeropoint_ab)
        if fluxes is None:      # no band of the Kron image has data at the position
            return out
        model = multi.kron_model(rmss, fluxes, s_mat)
        kimg_src = kimg + model
    photmask = photometry_mask(kerr)
    valid = (kerr > 0) & np.isfinite(kerr)
    xs, ys = np.full(n_ap, tx), np.full(n_ap, ty)
    fm_t, _, _ = sep.sum_circle(model, xs, ys, radii, mask=photmask, subpix=0)
    fn_t, _, _ = sep.sum_circle(kimg_src, xs, ys, radii, mask=photmask, subpix=0)
    for c, a_, b_ in zip(ap_cols, fm_t, fn_t, strict=True):
        out[f"model_true_{c}"], out[f"noisy_true_{c}"] = float(a_), float(b_)

    if multi is None:
        det_before = stamp_detection_image(opt, oerr)
        det = stamp_detection_image(opt + total * s_nat, oerr)
    else:
        shape = (str(row["kind"]), re_pix, float(row["n_sersic"]), float(row["q"]), float(row["pa"]), tx, ty)
        det_before, det = multi.detection_pair(scis, rmss, fluxes, s_mat, source=shape)

    # detection and match (study common.measure_target)
    objs, seg = detect(det, cfg.detection)
    out["n_objects"] = len(objs)
    if len(objs) == 0:
        return out
    d = np.hypot(objs["x"] - tx, objs["y"] - ty)
    i = int(np.argmin(d))
    r_match = cfg.inject.match_radius_pix
    if d[i] > r_match:
        return out
    o = objs[i]
    out.update(detected=True, match_dist=float(d[i]), meas_x=float(o["x"]), meas_y=float(o["y"]), a=float(o["a"]),
               b=float(o["b"]), theta=float(min(o["theta"], np.pi / 2)), tnpix=int(o["tnpix"]), sep_flag=int(o["flag"]))
    if multi is not None:
        out["det_peak"] = float(o["peak"])
    ob, _ = detect(det_before, cfg.detection)
    out["preexisting"] = bool(len(ob) and np.min(np.hypot(ob["x"] - tx, ob["y"] - ty)) <= r_match)
    out["pre_dist"], out["pre_flux"] = np.inf, 0.0
    if len(ob):
        dm = np.hypot(ob["x"] - o["x"], ob["y"] - o["y"])
        jb = int(np.argmin(dm))
        out["pre_dist"], out["pre_flux"] = float(dm[jb]), float(ob["flux"][jb] / o["flux"])
    out["absorbed_match"] = bool(is_absorbed_match(out["pre_dist"], out["pre_flux"], r_match,
                                                   cfg.inject.absorbed_flux_share))

    # catalog photometry and depth on float32 copies
    ki, ke = native(kimg_src), native(kerr)
    sid = np.array([i + 1], dtype=np.int32)
    x, y = np.array([out["meas_x"]]), np.array([out["meas_y"]])
    a, b, th = np.array([out["a"]]), np.array([out["b"]]), np.array([out["theta"]])
    for k, v in photometry(ki, ke, photometry_mask(ke), seg, sid, x, y, a, b, th, cfg).items():
        out[k] = float(v[0])
    out["kron_flag"] = int(out["kron_flag"])
    out["depth"] = local_depth_factor(ke, out["meas_x"], out["meas_y"], nm.err_ref, cfg.noise.depth_radius_pix)
    others = np.arange(len(objs)) != i
    if others.any():
        dd = np.hypot(objs["x"][others] - out["meas_x"], objs["y"][others] - out["meas_y"])
        out["nn_dist_pix"] = float(dd.min())
        out["nn_flux_ratio"] = float(objs["flux"][others][np.argmin(dd)] / max(o["flux"], 1e-9))
    else:
        out["nn_dist_pix"], out["nn_flux_ratio"] = np.inf, 0.0

    # noiseless model in the measured apertures (study remeasure_model)
    xs, ys = np.full(n_ap, out["meas_x"]), np.full(n_ap, out["meas_y"])
    fm, _, _ = sep.sum_circle(model, xs, ys, radii, mask=photmask, subpix=0)
    for c, v in zip(ap_cols, fm, strict=True):
        out[f"model_{c}"] = float(v)
    kf = np.array([out["kron_factor"]])
    fk, _, _ = sep.sum_ellipse(model, x, y, a, b, th, kf, mask=photmask, subpix=0, segmap=seg, seg_id=sid)
    fkn, _, _ = sep.sum_ellipse(model, x, y, a, b, th, kf, subpix=0, segmap=seg, seg_id=sid)
    out["model_f_auto"], out["model_f_auto_nofill"] = float(fk[0]), float(fkn[0])

    # features on the float64 Kron image with the source (remeasure_model, contam_features, halo_features_v03)
    mx, my, tnpix = out["meas_x"], out["meas_y"], out["tnpix"]
    out["zeta_px"], out["zeta_n"] = zeta_kron(kimg_src, seg, valid, mx, my, out["r_kron_circ"], rmin)
    out["r_iso"] = iso_radius(tnpix)
    out["d_seg"], out["mfrac_iso2"] = segment_neighbors(seg, i + 1, mx, my, tnpix, window_half(cfg.features), rmin)
    out["zamp_iso"] = zamp_iso(kimg_src, seg, valid, mx, my, tnpix, rmin, cfg.features.annulus_width_pix)
    r_a = float(radii[use_aper_index(np.array([tnpix]), cfg.photometry.aperture_diameters_arcsec,
                                     cfg.field.pixel_scale_arcsec)[0]])
    out["zown"] = own_segment_dipole(kimg_src, seg, valid, i + 1, mx, my, r_a, rmin)
    return out


def results_table(design: Table, results: list[dict[str, Any]], cfg: Config) -> Table:
    """Design rows joined with the trial results, columns typed and filled by `output_schema`."""
    if len(design) != len(results):
        raise ValueError("one result per design row expected")
    schema = output_schema(cfg)
    unknown = sorted({k for r in results for k in r} - set(schema))
    if unknown:
        raise KeyError(f"trial results carry columns outside the schema: {unknown}")
    t = Table({c: design[c] for c in (*DESIGN_COLUMNS, *(c for c in ("sed_u",) if c in design.colnames))})
    for name, (dtype, fill) in schema.items():
        t[name] = np.array([r.get(name, fill) for r in results], dtype=dtype)
    return t


def design_sha256(design: Table) -> str:
    """SHA-256 of a design's columns (the trials a chunk file belongs to)."""
    h = hashlib.sha256()
    for c in design.colnames:
        h.update(c.encode())
        h.update(np.ascontiguousarray(np.asarray(design[c]).astype(str if design[c].dtype.kind in "US" else float))
                 .tobytes())
    return h.hexdigest()


def run_trials(design: Table, cfg: Config, noise: NoiseModel, workers: int = 1, chunk: int = 500,
               chunk_dir: Path | None = None) -> Table:
    """Run every trial of a design and return the joined table (the same for any workers or chunk).

    Args:
        design: `make_design` table.
        cfg: configuration (`[images]`, `[inject]`, `[detection]`, `[photometry]`, `[noise]`, `[features]`).
        noise: empty-aperture noise model.
        workers: processes (1 = in this process; more use a spawn pool, each with one numerical thread
            when the environment sets the thread variables, as the CLI does).
        chunk: trials per chunk (each chunk is logged and, with chunk_dir, written and reused on resume).
        chunk_dir: directory for chunk files; existing chunk files are read instead of recomputed if they carry
            the same design, configuration (with paths) and noise model, otherwise it is an error.

    Raises:
        ValueError: a chunk file of chunk_dir belongs to another design, configuration or noise model.
    """
    if workers < 1 or chunk < 1:
        raise ValueError("workers and chunk must be positive")
    stamp = {"DESSHA": design_sha256(design), "CFGFULL": cfg.sha256(include_paths=True),
             "NOISESHA": noise.fingerprint()}
    rows = [{c: (v.item() if hasattr(v, "item") else v) for c, v in zip(design.colnames, r, strict=True)}
            for r in design.iterrows()]
    pieces: list[Table] = []
    t0 = time.time()
    last_log, n_run = 0.0, 0
    pool, ctx = None, None
    if workers > 1:
        pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init,
                                            initargs=(cfg.to_dict(), cfg.base_dir, noise.to_dict()))
    else:
        ctx = TrialContext.open(cfg, noise)
    try:
        for c0 in range(0, len(rows), chunk):
            sub = design[c0:c0 + chunk]
            cpath = chunk_dir / f"chunk_{c0 // chunk:05d}.fits" if chunk_dir is not None else None
            if cpath is not None and cpath.exists():
                tc = Table.read(cpath)
                tc.convert_bytestring_to_unicode()
                if not np.array_equal(np.asarray(tc["trial"]), np.asarray(sub["trial"])):
                    raise ValueError(f"{cpath} does not hold trials {sub['trial'][0]}..{sub['trial'][-1]}")
                bad = [k for k, v in stamp.items() if tc.meta.get(k) != v]
                if bad:
                    raise ValueError(f"{cpath} was computed with another {', '.join(bad)} (design, configuration "
                                     f"or noise model); cannot resume from it")
                tc.meta.clear()
                pieces.append(tc)
                continue
            part = rows[c0:c0 + chunk]
            res = pool.map(_worker_run, part, chunksize=8) if pool is not None else [run_trial(r, ctx) for r in part]
            tc = results_table(sub, res, cfg)
            if cpath is not None:
                tc.meta.update(stamp)
                tc.write(cpath)
                tc.meta.clear()
            pieces.append(tc)
            n_run += len(part)
            n_done, elapsed = min(c0 + chunk, len(rows)), time.time() - t0
            if elapsed - last_log >= PROGRESS_EVERY_S or n_done == len(rows):
                rate = n_run / max(elapsed, 1e-9)
                log.info("%d/%d trials done (%.0f%%), %.0f trials/s, %.0f s elapsed, about %.0f s left", n_done,
                         len(rows), 100 * n_done / len(rows), rate, elapsed, (len(rows) - n_done) / max(rate, 1e-9))
                last_log = elapsed
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    out = vstack(pieces, metadata_conflicts="silent") if len(pieces) > 1 else pieces[0]
    out.meta.clear()
    out.meta.update(design.meta)
    return out


# ------------------------------------------------------------------------------------------------
# command
# ------------------------------------------------------------------------------------------------
def run_inject(cfg: Config, noise_path: str | Path, kind: str, n: int, seed: int, runs_root: str | Path,
               command: str, workers: int = 1, chunk: int = 500, resume: Path | None = None) -> Path:
    """`abckron inject`: design, run every trial and write `inject_<kind>_s<seed>.fits` into a new
    `runs_root/inject/vNN` (or continue the run directory `resume` from its chunk files).

    Writes the design, the chunk files, the table, config.resolved.toml, MANIFEST.json, README.md and
    inject.log; nothing is overwritten.
    """
    from abckron.io import write_table
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    inputs = {k: cfg.image_path(k) for k in image_keys(cfg) + ("valid", "psf_native", "psf_matched")}
    missing = [str(p) for p in [*inputs.values(), Path(noise_path)] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"inject: missing input files {missing}")
    noise = load_noise(noise_path)
    valid = np.asarray(fits.getdata(cfg.image_path("valid"), memmap=True)[cfg.images.slices])
    design = design_for(kind, n, seed, valid, cfg)
    if kind == "T":
        from abckron.inject.templates import library_path
        inputs["template_library"] = library_path(cfg) / "meta.json"
    if resume is None:
        run_dir = next_version_dir(Path(runs_root) / "inject")
    else:
        run_dir = Path(resume)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"--resume {run_dir}: no such run directory")
        if (run_dir / "MANIFEST.json").exists():
            raise FileExistsError(f"--resume {run_dir}: the run is complete (MANIFEST.json exists); start a new run "
                                  f"for another design or seed")
    final = run_dir / f"inject_{kind}_s{seed}.fits"
    if final.exists():
        raise FileExistsError(f"{final} exists; refusing to overwrite")
    dpath = run_dir / f"design_{kind}_s{seed}.fits"
    with run_log(run_dir, "inject"):
        t0 = time.time()
        log.info("abckron inject %s n=%d seed=%d -> %s", kind, n, seed, run_dir)
        if dpath.exists():
            old = Table.read(dpath)
            old.convert_bytestring_to_unicode()
            # NaN = NaN: R designs carry target_snr = NaN in every row
            if not all(np.array_equal(np.asarray(old[c]), np.asarray(design[c]),
                                      equal_nan=np.asarray(design[c]).dtype.kind in "fc") for c in design.colnames):
                raise ValueError(f"{dpath} differs from the design of this config and seed; cannot resume")
        else:
            design.write(dpath)
        chunk_dir = run_dir / f"chunks_{kind}_s{seed}"
        chunk_dir.mkdir(exist_ok=True)
        t = run_trials(design, cfg, noise, workers=workers, chunk=chunk, chunk_dir=chunk_dir)
        t.meta["CFGSHA"] = cfg.sha256()[:16]
        t.meta["MEASSHA"] = cfg.measurement_sha256()
        t.meta.update(noise_meta(noise))
        write_table(t, final)
        sel = scored_mask(t)
        counts = {"n_trials": len(t), "n_detected": int(np.sum(t["detected"])),
                  "n_preexisting": int(np.sum(t["preexisting"])), "n_absorbed_match": int(np.sum(t["absorbed_match"])),
                  "n_scored": int(sel.sum())}
        inputs["noise_model"] = Path(noise_path)
        params = {"design": kind, "n": n, "seed": seed, "workers": workers, "chunk": chunk,
                  "seconds": round(time.time() - t0, 1)} | counts
        write_manifest(run_dir, command, cfg, inputs, {"design": dpath, "injections": final}, params)
        write_readme(run_dir, "abckron inject", command, cfg, {
            dpath.name: f"design {kind}: trial parameters (seed {seed})",
            final.name: "one row per trial: truth, detection, catalog photometry, model fluxes, features, "
                        "true-position fluxes",
            f"{chunk_dir.name}/": "per-chunk tables (resume)"})
        log.info("%s: %s (%.0f s)", final.name, counts, time.time() - t0)
    return run_dir


def design_for(kind: str, n: int, seed: int, valid: np.ndarray, cfg: Config) -> Table:
    """The design of a G or R set (`make_design`) or of a template set T (`make_template_design`)."""
    if kind != "T":
        return make_design(kind, n, seed, valid, cfg.inject,
                           sed_draw=is_multiband(cfg) and cfg.multiband.sed == "population")
    from abckron.inject.templates import TemplateLibrary, library_path, make_template_design
    lib = library_path(cfg)
    if lib is None:
        raise ValueError("design T needs [inject.T] library (build one with abckron templates)")
    return make_template_design(n, seed, valid, cfg, TemplateLibrary.load(lib),
                                native(fits.getdata(cfg.image_path("psf_native")), np.float64),
                                native(fits.getdata(cfg.image_path("psf_matched")), np.float64))


def find_reusable_injection(cfg: Config, noise: Any, kind: str, n: int, seed: int, runs_root: str | Path) -> Path | None:
    """An earlier `inject_{kind}_s{seed}.fits` under `runs_root/inject` that equals a new run of this field.

    Reused only if the table was measured with the same noise model (NOISESHA) and measurement settings (MEASSHA)
    and its design columns equal the design regenerated from this config, n, seed and valid mask (so the images'
    valid area and every `[inject]` setting agree). Returns the newest such table, or None.
    """
    from abckron.io import read_table
    from abckron.noise import NoiseModel, load_noise
    cands = sorted(Path(runs_root).glob(f"inject/v*/inject_{kind}_s{seed}.fits"))
    if not cands:
        return None
    nm = noise if isinstance(noise, NoiseModel) else load_noise(noise)
    valid = np.asarray(fits.getdata(cfg.image_path("valid"), memmap=True)[cfg.images.slices])
    design = design_for(kind, n, seed, valid, cfg)
    for path in reversed(cands):
        t = read_table(path)
        if t.meta.get("NOISESHA") != nm.fingerprint() or t.meta.get("MEASSHA") != cfg.measurement_sha256() \
                or len(t) != len(design):
            continue
        from abckron.inputs import required_columns
        if any(c not in t.colnames for c in required_columns(cfg)):     # a table from an older package version
            log.info("%s matches but lacks columns this config reads; not reused", path)
            continue
        t.convert_bytestring_to_unicode()
        same = True
        for c in design.colnames:
            if c not in t.colnames:
                same = False
                break
            a, b = np.asarray(t[c]), np.asarray(design[c])
            same = bool(np.array_equal(a, b)) if a.dtype.kind in "USbiu" or b.dtype.kind in "USbiu" else \
                bool(np.allclose(a.astype(float), b.astype(float), rtol=1e-12, atol=0, equal_nan=True))
            if not same:
                break
        if same:
            return path
    return None


def add_inject_parser(sub: Any) -> None:
    """Register `abckron inject` on the CLI's subparsers."""
    p = sub.add_parser("inject", help="inject, detect and measure sources, one render pass per trial "
                                      "(new runs/inject/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--noise", required=True, type=Path, help="noise_model.json of the Kron image")
    p.add_argument("--design", required=True, choices=["G", "R", "T"],
                   help="G profile grid, R realistic Sersic, T real-galaxy templates ([inject.T] library)")
    p.add_argument("--n", required=True, type=int, help="number of trials")
    p.add_argument("--seed", required=True, type=int, help="design seed (a new seed for every set)")
    p.add_argument("--workers", type=int, default=1, help="processes (one numerical thread each)")
    p.add_argument("--chunk", type=int, default=500, help="trials per chunk file")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.add_argument("--resume", type=Path, default=None,
                   help="continue this unfinished run directory (same design, seed, config and noise) from its chunks")
    p.add_argument("--force-new", action="store_true",
                   help="inject even if an identical earlier set of this field exists under --runs (default: reuse it)")
    p.set_defaults(func=_cmd_inject)


def _cmd_inject(args: Any) -> int:
    from abckron.cli import command_line
    from abckron.config import load_config
    cfg = load_config(args.config, args.local)
    if not args.force_new and args.resume is None:
        prev = find_reusable_injection(cfg, args.noise, args.design, args.n, args.seed, args.runs)
        if prev is not None:
            log.info("reusing %s: same noise model, measurement settings and design (--force-new to inject again)", prev)
            print(prev)
            return 0
    run_dir = run_inject(cfg, args.noise, args.design, args.n, args.seed, args.runs,
                         command_line(args), args.workers, args.chunk, args.resume)
    log.info("injections in %s", run_dir)
    return 0
