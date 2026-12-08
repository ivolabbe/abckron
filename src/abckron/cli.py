"""`abckron` command line.

Commands:
    abckron apply --model model.json --catalog measured.fits --out totals.fits [--keep det_id,cat_id]
    abckron info model.json
    abckron config CONFIG.toml [--local local.toml] [--check]
    abckron floors --catalog SUPER_CATALOG.fits [-c CONFIG.toml]             -> [photometry] ee_floors
    abckron init NAME [--out DIR]                                            -> DIR/NAME.toml, DIR/NAME.local.toml
    abckron noise -c CONFIG.toml [--local local.toml] [--runs runs]          -> runs/noise/vNN
    abckron measure -c CONFIG.toml --noise N.json|M.json [--runs runs] [--save-segmap]  -> runs/measure/vNN
    abckron check-catalog -c CONFIG.toml --measured measured.fits [--offset-pix 1]   -> runs/check-catalog/vNN
    abckron inject -c CONFIG.toml --noise N.json --design G --n N --seed S [--workers W]  -> runs/inject/vNN
    abckron calibrate -c CONFIG.toml --noise N.json --real measured.fits [--inject-G G.fits] [--inject-R R.fits]
                     [--kernel frozen:PATH|fit|gaussian] [--runs runs]       -> runs/calibrate/vNN
    abckron validate -c CONFIG.toml --model M.json [--model M2.json] --sets I1.fits I2.fits  -> runs/validate/vNN
    abckron run IMAGES_DIR [--catalog CAT.fits] [--out DIR]                 -> DIR/totals.fits, DIR/runs
    abckron completeness -c CONFIG.toml --model M.json --sets R.fits --measured measured.fits [--re27 R] [--lf L] --out DIR
    abckron run -c CONFIG.toml [--use STEP=PATH] [--skip STEP] [--resume runs/run-all/vNN]  -> runs/run-all/vNN
    abckron plot-prior --model M.json [--real measured.fits] [--compare M2.json] --out FIG.png
    abckron build-model -c CONFIG.toml --noise N.json --kernel K.json --prior P.json --catalog real.fits --out M.json

One numerical thread by default: the thread variables below are set (unless already set) before
numpy is imported.
"""
from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _var in THREAD_VARS:
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shlex  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from abckron import __version__  # noqa: E402
from abckron.config import ConfigError, PhotometryConfig, dump_toml, load_config  # noqa: E402
from abckron.inputs import build_inputs  # noqa: E402
from abckron.io import file_sha256, read_table, write_table  # noqa: E402
from abckron.measure import run_measure  # noqa: E402
from abckron.model import EBModel, EBPrior, ErrorKernel, kron_used_n_eff, kron_used_support, resolve_calibrated  # noqa: E402
from abckron.noise import load_noise, run_noise  # noqa: E402
from abckron.pipeline import KEEP_COLUMNS  # noqa: E402
from abckron.psf import GrowthCurve  # noqa: E402

log = logging.getLogger("abckron")


def cmd_apply(args: argparse.Namespace) -> int:
    from datetime import UTC, datetime

    from abckron.rundir import software_versions

    t0 = time.time()
    sidecar = Path(f"{args.out}.manifest.json")
    for p in (Path(args.out), sidecar):
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite (choose a new versioned name)")
    model = EBModel.load(args.model)
    cat = read_table(args.catalog)
    if args.keep is None:                       # default: the identifier columns that are present
        keep = [c for c in KEEP_COLUMNS if c in cat.colnames]
    else:
        keep = [c for c in args.keep.split(",") if c]
        missing = [c for c in keep if c not in cat.colnames]
        if missing:
            raise KeyError(f"--keep columns not in the catalog: {missing}")
    res = model.apply(cat)
    for i, c in enumerate(keep):
        res.add_column(cat[c], index=i, name=c)
    cat_sha = file_sha256(args.catalog)
    res.meta["CATALOG"] = Path(args.catalog).name
    res.meta["CATSHA"] = cat_sha[:16]
    write_table(res, args.out)
    if not args.no_report:
        from abckron.report import write_report
        write_report(Path(args.out).with_name(Path(args.out).stem + "_report"), model.config, model, cat, res)
    counts = {"n_rows": len(res)} | {f"n_{c.removeprefix('flag_')}": int(np.sum(res[c])) for c in res.colnames
                                      if c.startswith("flag_")}
    manifest = {"command": command_line(args), "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "model": {"path": str(Path(args.model).resolve()), "sha256": file_sha256(args.model),
                          "field": model.config.field.name, "method": model.config.field.method_version},
                "catalog": {"path": str(Path(args.catalog).resolve()), "sha256": cat_sha},
                "output": {"path": str(Path(args.out).resolve()), "sha256": file_sha256(args.out),
                           "kept_columns": keep},
                "versions": software_versions(), "params": counts | {"seconds": round(time.time() - t0, 1)}}
    sidecar.write_text(json.dumps(manifest, indent=1))
    log.info("applied %s to %d rows of %s in %.1f s: %s and %s (flags %s)", Path(args.model).name, len(res),
             args.catalog, time.time() - t0, args.out, sidecar.name, {k: v for k, v in counts.items() if k != "n_rows"})
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    model = EBModel.load(args.model)
    sys.stdout.write(f"{model.summary()}\nfile sha256 {file_sha256(args.model)}\n")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, args.local)
    sys.stdout.write(dump_toml(cfg))
    if args.check:
        from abckron.images import check_prepared
        problems = check_prepared(cfg)
        for p in problems:
            log.error("config --check: %s", p)
        if problems:
            return 2
        log.info("config --check: prepared images, PSFs, catalog and kernel file found and consistent")
    return 0


def cmd_floors(args: argparse.Namespace) -> int:
    from abckron.measure import read_catalog
    from abckron.psf import release_floors

    phot = load_config(args.config, args.local).photometry if args.config else PhotometryConfig()
    diam = phot.aperture_diameters_arcsec
    cols = read_catalog(Path(args.catalog), ["use_aper", "use_circle", "tot_cor"])
    floors = release_floors(cols, diam, allow_missing=True)
    sys.stdout.write(f"ee_floors = [{', '.join('nan' if not np.isfinite(f) else f'{f:.6f}' for f in floors)}]   # {Path(args.catalog).name}, "
                     f"apertures {list(diam)} arcsec\n")
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    from abckron.catalogs import prepare_catalog

    out = Path(args.out)
    path, fmt = prepare_catalog(Path(args.catalog), out.parent, args.format, out.name)
    sys.stdout.write(f"# {Path(args.catalog).name}: {fmt} catalog\n[catalog]\npath = \"{path}\"\n"
                     f"select = \"use_phot == 1\"\nxy_offset = \"wcs\"\n")
    if fmt != "aperpy":
        sys.stdout.write("# and in [photometry]: ee_norm = 0.96 (no point-source floors in this catalog)\n")
    return 0


def _read_prior(path: Path) -> EBPrior:
    """Prior JSON in abckron (EBPrior.to_dict) or the study format (no Kron-used n_eff)."""
    d = json.loads(path.read_text())
    d.setdefault("n_eff_kron_used", None)
    return EBPrior.from_dict(d)


def cmd_build_model(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, args.local)
    psf = Path(args.psf) if args.psf else cfg.image_path("psf_matched")
    growth = GrowthCurve.from_psf(psf, cfg.aperture_radii_pix, cfg.photometry.ee_norm, cfg.photometry.ee_floors)
    noise = load_noise(args.noise)
    if cfg.kernel.mode == "gaussian":
        kernel, kpath = ErrorKernel.gaussian(cfg.kernel.size_edges_pix), None
    elif cfg.kernel.mode == "frozen":
        kpath = Path(args.kernel) if args.kernel else cfg.path(cfg.kernel.path)
        kernel = ErrorKernel.from_legacy_json(kpath)
    else:
        raise NotImplementedError("kernel mode 'fit' needs injections (abckron calibrate, a later milestone)")
    prior = _read_prior(Path(args.prior))
    files = {"noise": Path(args.noise), "prior": Path(args.prior), "psf": psf}
    if kpath is not None:
        files["kernel"] = kpath
    f_err = np.array([float(x) for x in args.f_err.split(",")]) if args.f_err else None
    if prior.n_eff_kron_used is None or args.catalog:
        if not args.catalog:
            raise ValueError("the prior file has no Kron-used n_eff: pass the catalog it was fitted on (--catalog)")
        cat = read_table(args.catalog)
        files["catalog"] = Path(args.catalog)
        zeta, beta = resolve_calibrated(cfg, args.zeta_k_crit, args.beta)
        d, _ = build_inputs(cat, cfg, growth, noise, zeta, beta)
        prior.n_eff_kron_used = kron_used_n_eff(d, prior)
        prior.support_kron_used = kron_used_support(d, prior)
        log.info("Kron-used n_eff from %d catalog rows (%d Kron used); cells below %.0f: %d", len(d),
                 int(np.sum(d.kron_used)), cfg.flags.prior_sparse_n_eff,
                 int(np.sum(prior.n_eff_kron_used < cfg.flags.prior_sparse_n_eff)))
    prov = {"command": " ".join(shlex.quote(a) for a in sys.argv), "config_file": str(args.config),
            "files": {k: {"path": str(p), "sha256": file_sha256(p)} for k, p in files.items()}}
    if args.note:
        prov["note"] = args.note
    if kpath is not None:
        kd = json.loads(kpath.read_text())
        prov["kernel_fit_f_sys"] = [kd.get("f_sys_u"), kd.get("f_sys_v")]
    model = EBModel.build(cfg, growth, noise, kernel, prior, args.zeta_k_crit, args.beta, f_err, prov)
    model.save(args.out)
    return 0


def command_line(args: argparse.Namespace) -> str:
    """The command line (for MANIFEST files): sys.argv, or `abckron` plus the argv given to `main`."""
    argv = sys.argv if args.argv is None else ["abckron", *args.argv]
    return " ".join(shlex.quote(a) for a in argv)


def cmd_noise(args: argparse.Namespace) -> int:
    run_dir = run_noise(load_config(args.config, args.local), args.runs, command_line(args))
    log.info("noise model in %s", run_dir)
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, args.local)
    run_dir = run_measure(cfg, args.noise, args.runs, command_line(args), args.save_segmap)
    log.info("measured table in %s", run_dir)
    return 0


def cmd_check_catalog(args: argparse.Namespace) -> int:
    from abckron.emulation import emulation_check
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    cfg = load_config(args.config, args.local)
    if not cfg.catalog.path or not cfg.path(cfg.catalog.path).is_file():
        raise FileNotFoundError(f"check-catalog needs the release catalog: [catalog] path {cfg.catalog.path!r}")
    measured = read_table(args.measured)
    run_dir = next_version_dir(Path(args.runs) / "check-catalog")
    with run_log(run_dir, "check-catalog"):
        res = emulation_check(cfg, measured, args.band, args.offset_pix)
        out = run_dir / "emulation.json"
        out.write_text(json.dumps(res, indent=1))
        inputs = {"measured": Path(args.measured), "catalog": cfg.path(cfg.catalog.path)}
        if args.offset_pix:
            inputs |= {k: cfg.image_path(k) for k in ("kron", "kron_err")}
        write_manifest(run_dir, command_line(args), cfg, inputs, {"emulation": out},
                       {"band": args.band, "offset_pix": args.offset_pix})
        write_readme(run_dir, "abckron check-catalog", command_line(args), cfg,
                     {"emulation.json": "positions, use_aper agreement and flux, Kron and size ratios against the "
                                        "release catalog (quantiles 5, 16, 50, 84, 95%)"},
                     results=[f"{k}: {v}" for k, v in res.items() if k not in ("quantiles", "not_checkable")])
    log.info("emulation check in %s", run_dir)
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="abckron", description="Empirical-Bayes Kron total fluxes")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging and tracebacks")
    ap.add_argument("--version", action="version", version=f"abckron {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("apply", help="totals, errors and flags for a measured catalog")
    p.add_argument("--model", required=True, type=Path, help="model.json")
    p.add_argument("--catalog", required=True, type=Path, help="measured table with the input columns")
    p.add_argument("--out", required=True, type=Path, help="output table (never overwritten)")
    p.add_argument("--keep", default=None,
                   help=f"comma-separated catalog columns to copy (default: those of {','.join(KEEP_COLUMNS)} present; "
                        "'' for none)")
    p.add_argument("--no-report", action="store_true", help="skip the diagnostic report (default: OUT_report/)")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("info", help="describe a model file")
    p.add_argument("model", type=Path)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("config", help="validate a config and print it resolved")
    p.add_argument("config", type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--check", action="store_true",
                   help="also check that the files exist and agree (shapes, WCS pixel scale, PSFs, catalog columns)")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("catalog", help="detect a release catalog's format (aperpy, SExtractor, DJA) and write the "
                                       "columns abckron reads; prints the [catalog] lines")
    p.add_argument("catalog", help="catalog file: FITS, FITS_LDAC, SExtractor ASCII_HEAD, ECSV, ...")
    p.add_argument("--out", default="catalog_abckron.fits", help="converted catalog (not written for aperpy)")
    p.add_argument("--format", choices=("auto", "aperpy", "sextractor", "dja"), default="auto")
    p.set_defaults(func=cmd_catalog)

    p = sub.add_parser("floors", help="release point-source floors 1/EE for [photometry] ee_floors")
    p.add_argument("--catalog", required=True, type=Path, help="release SUPER catalog (use_aper, use_circle, tot_cor)")
    p.add_argument("-c", "--config", type=Path, default=None, help="config for the aperture set (default: aperpy's)")
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.set_defaults(func=cmd_floors)

    p = sub.add_parser("build-model", help="assemble an EBModel file from existing products")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--noise", required=True, type=Path, help="noise_model.json")
    p.add_argument("--kernel", type=Path, default=None, help="kernel JSON (default: [kernel] path)")
    p.add_argument("--prior", required=True, type=Path, help="prior JSON (abckron or v03b format)")
    p.add_argument("--catalog", type=Path, default=None, help="real measured table the prior was fitted on")
    p.add_argument("--psf", type=Path, default=None, help="matched PSF (default: [images] psf_matched)")
    p.add_argument("--zeta-k-crit", type=float, default=None, help="value for zeta_k_crit = 'calibrate'")
    p.add_argument("--beta", type=float, default=None, help="value for beta = 'calibrate'")
    p.add_argument("--f-err", default="", help="four comma-separated values for inflation = 'calibrate'")
    p.add_argument("--note", default="", help="free text stored in the provenance")
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(func=cmd_build_model)

    p = sub.add_parser("noise", help="empty-aperture noise model of the Kron image (new runs/noise/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.set_defaults(func=cmd_noise)

    p = sub.add_parser("measure", help="detect, measure, features, catalog match (new runs/measure/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--noise", required=True, type=Path,
                   help="noise_model.json, or the model.json to apply later (its noise model; err_ref sets depth)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.add_argument("--save-segmap", action="store_true", help="also write the detection segmentation (large)")
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("check-catalog", help="emulation check: measured table against the release catalog "
                                             "(new runs/check-catalog/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--measured", required=True, type=Path, help="abckron measure table")
    p.add_argument("--band", default="KRON", help="suffix of the catalog flux columns (faper_BAND, fauto_BAND)")
    p.add_argument("--offset-pix", type=float, default=0.0,
                   help="production offset of the release photometry in x and y (MINERVA v1.2: 1)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.set_defaults(func=cmd_check_catalog)

    # parsers and handlers that live in their modules
    from abckron.auto import add_run_parser
    from abckron.calibrate import add_calibrate_parser
    from abckron.completeness import add_completeness_parser
    from abckron.inject.run import add_inject_parser
    from abckron.inject.templates import add_templates_parser
    from abckron.prepare import add_prepare_parser
    from abckron.pipeline import add_pipeline_parsers
    from abckron.plot import add_plot_parser
    from abckron.report import add_report_parser
    from abckron.validate import add_validate_parser
    add_inject_parser(sub)
    add_templates_parser(sub)
    add_prepare_parser(sub)
    add_calibrate_parser(sub)
    add_validate_parser(sub)
    add_plot_parser(sub)
    add_report_parser(sub)
    add_pipeline_parsers(sub)
    add_run_parser(sub)
    add_completeness_parser(sub)
    for p in sub.choices.values():          # -v also after the command (SUPPRESS: only set when given)
        p.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS, help="debug logging")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.argv = argv
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return args.func(args)
    except (ConfigError, FileExistsError, FileNotFoundError, KeyError, ValueError, NotImplementedError) as e:
        log.error("%s: %s%s", type(e).__name__, e, "" if args.verbose else " (-v for the traceback)",
                  exc_info=args.verbose)
        return 2


if __name__ == "__main__":
    sys.exit(main())
