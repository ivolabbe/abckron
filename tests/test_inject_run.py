"""Injection runner: schema and physics on a synthetic field, chunk and resume invariance, the CLI, and the
fused one-pass runner against the study's four passes on MINERVA (slow)."""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table, join
from conftest import CONFIGS, DATA, max_rel
from scipy.signal import fftconvolve

from abckron.cli import main as cli_main
from abckron.config import Config, config_from_dict
from abckron.inject.design import make_design
from abckron.inject.run import DESIGN_COLUMNS, output_schema, run_inject, run_trials, scored_mask, stamp_detection_image
from abckron.inputs import use_aper_index
from abckron.model import EBModel
from abckron.noise import NoiseModel

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
SMALL_INJECT = {"stamp_half_pix": 40, "edge_margin_pix": 50, "block_pix": 100}


def _gauss_psf(size: int = 25, sigma: float = 1.5) -> np.ndarray:
    y, x = np.indices((size, size)) - size // 2
    p = np.exp(-(x * x + y * y) / (2 * sigma**2))
    return p / p.sum()


def _white_noise_model(radii: tuple[float, ...]) -> NoiseModel:
    """Empty-aperture model of unit white noise: sigma = sqrt(pi r^2), nested-circle correlation r1 / r2."""
    r = np.asarray(radii, float)
    corr = np.minimum.outer(r, r) / np.maximum.outer(r, r)
    return NoiseModel(r, np.sqrt(np.pi) * r, corr, 1.0, 1.0, float(np.sqrt(np.pi)))


@pytest.fixture(scope="module")
def field(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, NoiseModel, Path]:
    """300 x 400 px field: unit white noise, three existing point sources, one masked corner."""
    d = tmp_path_factory.mktemp("field")
    rng = np.random.default_rng(1)
    ny, nx = 300, 400
    psf = _gauss_psf()
    sci = rng.normal(0.0, 1.0, (ny, nx))
    stars = np.zeros((ny, nx))
    for x, y, f in ((120, 90, 400.0), (260, 200, 150.0), (330, 80, 60.0)):
        stars[y, x] = f
    sci += fftconvolve(stars, psf, mode="same")
    err = np.ones((ny, nx))
    err[:20, :20] = 0.0                                 # invalid corner (no error)
    valid = (err > 0).astype(np.uint8)
    for name, arr in (("sci", sci), ("err", err)):
        fits.writeto(d / f"{name}.fits", arr.astype(np.float32))
    fits.writeto(d / "valid.fits", valid)
    fits.writeto(d / "psf.fits", psf.astype(np.float32))
    images = {"dir": str(d), "kron": "sci.fits", "kron_err": "err.fits", "detect_sci": "sci.fits",
              "detect_err": "err.fits", "valid": "valid.fits", "psf_matched": "psf.fits", "psf_native": "psf.fits",
              "segmap_noise": "valid.fits"}
    data = tomllib.loads((CONFIGS / "minerva_uds_lw_v21.toml").read_text())
    data["images"] = images
    data["inject"] = SMALL_INJECT
    cfg = config_from_dict(data, base_dir=d)
    local = d / "local.toml"
    local.write_text("[images]\n" + "".join(f'{k} = "{v}"\n' for k, v in images.items())
                     + "\n[inject]\n" + "".join(f"{k} = {v}\n" for k, v in SMALL_INJECT.items()))
    noise = _white_noise_model(cfg.noise.radii_pix)
    noise.to_json(d / "noise_model.json")
    return cfg, noise, d


def _valid(cfg: Config) -> np.ndarray:
    return np.asarray(fits.getdata(cfg.image_path("valid")))


def test_schema_and_physics(field: tuple[Config, NoiseModel, Path]) -> None:
    cfg, noise, _ = field
    g = run_trials(make_design("G", 24, 3, _valid(cfg), cfg.inject), cfg, noise)
    r = run_trials(make_design("R", 12, 4, _valid(cfg), cfg.inject), cfg, noise)
    assert g.colnames == list(DESIGN_COLUMNS) + list(output_schema(cfg))
    # G: the flux is set by the target S/N; R: by the magnitude
    np.testing.assert_allclose(g["true_snr"], g["target_snr"], rtol=1e-12)
    np.testing.assert_allclose(r["true_total_njy"], 10 ** (-0.4 * (np.asarray(r["mag_total"]) - 31.4)), rtol=1e-12)
    for t in (g, r):
        det = np.asarray(t["detected"])
        assert np.all(np.isnan(np.asarray(t["meas_x"])[~det])) and np.all(np.asarray(t["tnpix"])[~det] == -1)
        # no masked pixel in the stamps: the masked model flux at the true position is the unmasked one (SEP
        # sums in float32, so to 1e-6)
        np.testing.assert_allclose(t["model_true_f_d140"], t["true_total_njy"] * t["true_frac_d140"], rtol=1e-6)
    det = np.asarray(g["detected"])
    assert det.sum() >= 8
    sig_a = noise.sig(cfg.aperture_radii_pix[0])
    # the noisy flux at the true position is the model plus noise, so is the catalog flux at the centroid
    z_true = (np.asarray(g["noisy_true_f_d020"]) - np.asarray(g["model_true_f_d020"])) / sig_a
    z_meas = (np.asarray(g["f_d020"]) - np.asarray(g["model_f_d020"]))[det] / sig_a
    assert np.median(np.abs(z_true)) < 2 and np.median(np.abs(z_meas)) < 2
    # bright detections: measured position within a pixel of the truth
    bright = det & (np.asarray(g["true_snr"]) > 30)
    xs = np.asarray(g["meas_x"]) + np.asarray(g["x_stamp_offset"])
    assert bright.any() and np.all(np.abs(xs[bright] - np.asarray(g["x"])[bright]) < 1.0)
    assert np.all(np.isfinite(np.asarray(g["zown"])[det])) and np.all(np.asarray(g["zeta_n"])[det] > 0)
    assert scored_mask(g).sum() <= det.sum()


def test_closure_fit_branch(field: tuple[Config, NoiseModel, Path]) -> None:
    """prepare_set with closure = "fit": production-total observables of the R injections and of a real table."""
    import dataclasses

    from abckron.psf import GrowthCurve
    from abckron.validate import prepare_set
    cfg, noise, _ = field
    r = run_trials(make_design("R", 40, 31, _valid(cfg), cfg.inject), cfg, noise)
    fit = dataclasses.replace(cfg, validate=dataclasses.replace(cfg.validate, closure="fit"))
    growth = GrowthCurve(np.array([0.0, 50.0]), np.array([0.0, 1.0]), 1.0)
    with pytest.raises(ValueError, match="real catalog"):
        prepare_set(r, fit, noise, growth, name="R")
    real = r[scored_mask(r)]
    real["selected"] = True
    s = prepare_set(r, fit, noise, growth, name="R", real=real)
    assert s.closure["mode"] == "fit" and set(s.closure["best"]) == {"alpha", "r27_arcsec", "sigma_dex", "f_point"}
    assert np.all(np.isfinite(s.w)) and np.all(s.w > 0)


def test_chunks_and_resume_do_not_change_results(field: tuple[Config, NoiseModel, Path], tmp_path: Path) -> None:
    cfg, noise, _ = field
    des = make_design("G", 11, 8, _valid(cfg), cfg.inject)
    one = run_trials(des, cfg, noise, chunk=11)
    chunked = run_trials(des, cfg, noise, chunk=4, chunk_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chunk_00000.fits", "chunk_00001.fits", "chunk_00002.fits"]
    resumed = run_trials(des, cfg, noise, chunk=4, chunk_dir=tmp_path)      # read back from the chunk files
    for t in (chunked, resumed):
        for c in one.colnames:
            a, b = np.asarray(one[c]), np.asarray(t[c])
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), c


def test_resume_refuses_other_design_config_or_noise(field: tuple[Config, NoiseModel, Path], tmp_path: Path) -> None:
    """Q1: chunk files are reused only for the same design, configuration and noise model; a finished run directory
    is never resumed (another design or seed would overwrite its MANIFEST)."""
    import dataclasses
    cfg, noise, d = field
    des = make_design("G", 8, 8, _valid(cfg), cfg.inject)
    run_trials(des, cfg, noise, chunk=4, chunk_dir=tmp_path)
    other_seed = make_design("G", 8, 9, _valid(cfg), cfg.inject)
    other_kind = make_design("R", 8, 8, _valid(cfg), cfg.inject)
    thresh = dataclasses.replace(cfg, detection=dataclasses.replace(cfg.detection, thresh=1.5))
    noise2 = NoiseModel(noise.r_pix, 1.1 * noise.sigma, noise.corr, noise.err_ref, noise.slope, noise.amp)
    for args in ((other_seed, cfg, noise), (other_kind, cfg, noise), (des, thresh, noise), (des, cfg, noise2)):
        with pytest.raises(ValueError, match="cannot resume"):
            run_trials(*args, chunk=4, chunk_dir=tmp_path)
    runs = tmp_path / "runs"
    run_dir = run_inject(cfg, d / "noise_model.json", "G", 6, 11, runs, "test", chunk=4)
    assert (run_dir / "chunks_G_s11" / "chunk_00001.fits").exists()
    with pytest.raises(FileExistsError, match="complete"):
        run_inject(cfg, d / "noise_model.json", "R", 6, 12, runs, "test", chunk=4, resume=run_dir)
    t = Table.read(run_dir / "inject_G_s11.fits")
    assert t.meta["NOISESHA"] == noise.fingerprint() and t.meta["MEASSHA"] == cfg.measurement_sha256()


def test_interrupted_R_run_resumes(field: tuple[Config, NoiseModel, Path], tmp_path: Path) -> None:
    """An R design has target_snr = NaN in every row: resuming its run must still recognise the saved design."""
    from abckron.inject.run import design_for
    cfg, _, d = field
    run_dir = tmp_path / "runs" / "inject" / "v01"
    run_dir.mkdir(parents=True)
    des = design_for("R", 6, 12, _valid(cfg), cfg)
    assert np.isnan(np.asarray(des["target_snr"], float)).all()
    des.write(run_dir / "design_R_s12.fits")                    # the state an interrupted run leaves behind
    out = run_inject(cfg, d / "noise_model.json", "R", 6, 12, tmp_path / "runs", "test", chunk=4, resume=run_dir)
    assert (out / "inject_R_s12.fits").exists()


def test_stamp_detection_image_zeroes_nonfinite() -> None:
    """Q13: a NaN science pixel with a positive error gives 0 on the stamp's detection image, as for real sources."""
    sci = np.array([[1.0, np.nan], [2.0, 3.0]])
    err = np.array([[0.5, 1.0], [0.0, -1.0]])
    assert stamp_detection_image(sci, err).tolist() == [[2.0, 0.0], [0.0, 0.0]]


def test_cli_inject_and_validate(field: tuple[Config, NoiseModel, Path], tmp_path: Path) -> None:
    _, _, d = field
    cfg_args = ["-c", str(CONFIGS / "minerva_uds_lw_v21.toml"), "--local", str(d / "local.toml")]
    runs = tmp_path / "runs"
    for kind, seed in (("G", 21), ("R", 22)):
        assert cli_main(["inject", *cfg_args, "--noise", str(d / "noise_model.json"), "--design", kind, "--n", "30",
                         "--seed", str(seed), "--chunk", "16", "--runs", str(runs)]) == 0
    g_dir, r_dir = runs / "inject" / "v01", runs / "inject" / "v02"
    for f in ("inject_G_s21.fits", "design_G_s21.fits", "MANIFEST.json", "README.md", "inject.log",
              "config.resolved.toml", "chunks_G_s21/chunk_00001.fits"):
        assert (g_dir / f).exists(), f
    man = json.loads((g_dir / "MANIFEST.json").read_text())
    assert man["params"]["seed"] == 21 and man["params"]["n_trials"] == 30 and "sha256" in man["inputs"]["kron"]
    # a finished run is never overwritten
    assert cli_main(["inject", *cfg_args, "--noise", str(d / "noise_model.json"), "--design", "G", "--n", "30",
                     "--seed", "21", "--runs", str(runs), "--resume", str(g_dir)]) == 2
    sets = [str(g_dir / "inject_G_s21.fits"), str(r_dir / "inject_R_s22.fits")]
    with pytest.raises(ValueError, match="noise model"):           # U1: the MINERVA model's noise is not this field's
        EBModel.load(DATA / "minerva_v21_ebmodel.json").apply(Table.read(sets[0]))
    m = EBModel.load(DATA / "minerva_v21_ebmodel.json")
    m.noise = NoiseModel.from_json(d / "noise_model.json")
    model = str(m.save(tmp_path / "model_field_noise.json"))
    assert cli_main(["validate", *cfg_args, "--model", model, "--model", model, "--sets", *sets, "--runs", str(runs),
                     "--n-boot", "20"]) == 0
    rep = json.loads((runs / "validate" / "v01" / "validation.json").read_text())
    assert set(rep["scores"]) >= {"model0", "model1", "psf", "ideal@use_aper", "ideal_tc@estimator", "ref_true@d020"}
    assert {"pooled", "G", "R"} <= set(rep["scores"]["model0"])
    boot = rep["paired"]["bootstrap"]["b2_5"]
    assert boot["diff"] == 0 and boot["lo"] == 0 and boot["hi"] == 0      # a model against itself
    assert Table.read(runs / "validate" / "v01" / "binned.ecsv", format="ascii.ecsv")["n"].sum() > 0


# ------------------------------------------------------------------------------------------------
# MINERVA: the fused runner against the study's four passes (slow; needs the study data)
# ------------------------------------------------------------------------------------------------
STUDY_COLUMNS = {   # package column: study column of results_<S>.fits
    "n_objects": "n_objects", "match_dist": "match_dist", "meas_x": "x", "meas_y": "y", "a": "a", "b": "b",
    "theta": "theta", "tnpix": "tnpix", "sep_flag": "sep_flag", "f_d020": "f_d020", "f_d032": "f_d032",
    "f_d048": "f_d048", "f_d070": "f_d070", "f_d100": "f_d100", "f_d140": "f_d140", "f_auto": "f_auto",
    "f_auto_nofill": "f_auto_nofill", "kron_factor": "kron_factor", "kron_flag": "kron_flag",
    "kron_area_masked_frac": "kron_area_masked_frac", "r_kron_circ": "r_kron_circ", "depth": "depth",
    "nn_dist_pix": "nn_dist_pix", "nn_flux_ratio": "nn_flux_ratio", "true_total_njy": "true_total_njy",
    "true_frac_d020": "true_frac020", "true_frac_d032": "true_frac032", "stamp_fraction": "stamp_fraction",
    "true_depth": "true_depth", "true_snr": "true_snr020"}
TRUTH_COLUMNS = ("n_objects", "true_total_njy", "true_frac_d020", "true_frac_d032", "stamp_fraction", "true_depth",
                 "true_snr")


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
@pytest.mark.parametrize("kind,seed,n", [("G", 6101, 30), ("R", 6102, 30)])
def test_fused_runner_matches_study(kind: str, seed: int, n: int, tmp_path: Path) -> None:
    """The first trials of G'''/R''' (design from the seed) reproduce the study's results, model, features
    and halo files and the review's true-position fluxes to 1e-6 relative (in practice exactly)."""
    runs = Path(V03B) / "runs"
    local = tmp_path / "local.toml"
    local.write_text(f'[images]\ndir = "{Path(V03B).parent / "v03" / "prepared" / "v01"}"\n')
    data = tomllib.loads((CONFIGS / "minerva_uds_lw_v21.toml").read_text())
    data["images"]["dir"] = str(Path(V03B).parent / "v03" / "prepared" / "v01")
    cfg = config_from_dict(data, base_dir=CONFIGS)
    noise = NoiseModel.from_json(runs / "v01" / "noise" / "noise_model.json")
    design = make_design(kind, 12000, seed, _valid(cfg), cfg.inject)[:n]
    t = run_trials(design, cfg, noise)
    ref = Table.read(runs / "v03" / "confirm3" / "inject" / f"results_{kind}.fits")[:n]
    assert np.array_equal(np.asarray(ref["trial"]), np.asarray(t["trial"]))
    det = np.asarray(ref["detected"], bool)
    assert np.array_equal(det, np.asarray(t["detected"])) and det.sum() >= 5
    assert np.array_equal(np.asarray(ref["preexisting"], float)[det] == 1, np.asarray(t["preexisting"])[det])
    for mine, theirs in STUDY_COLUMNS.items():
        m = np.ones(n, bool) if mine in TRUTH_COLUMNS else det
        assert max_rel(np.asarray(t[mine], float)[m], np.asarray(ref[theirs], float)[m]) <= 1e-6, mine
    pos = {int(tr): i for i, tr in enumerate(t["trial"])}
    files = {"model": (runs / "v03" / "confirm3" / "model" / f"model_{kind}.fits",
                       ("model_f_auto", "model_f_auto_nofill", "zeta_px", "zeta_n", "model_f_aper")),
             "features": (runs / "v03" / "confirm3" / "features" / f"features_{kind}.fits",
                          ("r_iso", "d_seg", "mfrac_iso2", "zamp_iso")),
             "halo": (runs / "v03" / "halo" / f"halo_{kind}_confirm3.fits", ("zown", "pre_dist", "pre_flux"))}
    for name, (path, cols) in files.items():
        s = join(Table({"trial": t["trial"]}), Table.read(path), keys="trial")
        ii = np.array([pos[int(x)] for x in s["trial"]])
        assert len(s) >= 5, name
        for c in cols:
            if c == "model_f_aper":      # study: the model in the uncapped use_aper at the measured centroid
                idx = use_aper_index(np.asarray(t["tnpix"], float)[ii], cfg.photometry.aperture_diameters_arcsec,
                                     cfg.field.pixel_scale_arcsec)
                mine = np.stack([np.asarray(t[f"model_{a}"], float)[ii] for a in cfg.aperture_columns], 1)
                mine = mine[np.arange(ii.size), idx]
            else:
                mine = np.asarray(t[c], float)[ii]
            assert np.array_equal(np.isfinite(mine), np.isfinite(np.asarray(s[c], float))), (name, c)
            assert max_rel(mine, s[c]) <= 1e-6, (name, c)
    fl = join(Table({"trial": t["trial"]}),
              Table.read(runs / "v05" / "review" / "verify_r1" / f"fluxes_{kind}_confirm3.fits"), keys="trial")
    ii = np.array([pos[int(x)] for x in fl["trial"]])
    for prefix, col in (("model_true_", "fm_true"), ("noisy_true_", "fn_true"), ("model_", "fm_meas"), ("", "fn_meas")):
        mine = np.stack([np.asarray(t[f"{prefix}{a}"], float)[ii] for a in cfg.aperture_columns], 1)
        assert max_rel(mine.ravel(), np.asarray(fl[col], float).ravel()) <= 1e-6, col
