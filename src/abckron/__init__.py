"""abckron: total magnitudes we trust.

ABC-Kron total fluxes for JWST catalogs, learned from injections into the same images.

Public API (loaded on first use, so that `abckron.cli` can set thread limits before numpy loads):

    import abckron
    totals = abckron.catalog_totals("field.toml", "model.json", local="field.local.toml")   # measure + apply, one call

    cfg = abckron.load_config("configs/minerva_uds_lw.toml")
    model = abckron.load_model("model.json")
    totals = abckron.apply(measured_table, model)

    # recalibration (each step also exists as a command writing a versioned run directory)
    noise, _ = abckron.build_noise(kron, kron_err, valid, segmap, cfg.noise)
    table, segmap = abckron.measure(cfg, noise)
    inj = abckron.run_trials(abckron.make_design("G", 12000, 101, valid, cfg.inject), cfg, noise)
    cal = abckron.calibrate(cfg, noise, table, g_tables=[inj], r_tables=[inj_r])     # cal.model, cal.report
    report, binned = abckron.validate_sets(cfg, [model_path], set_paths)
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.6.1"

_API = {
    "Config": "abckron.config", "ConfigError": "abckron.config", "load_config": "abckron.config",
    "config_from_dict": "abckron.config", "dump_toml": "abckron.config",
    "EBData": "abckron.inputs", "build_inputs": "abckron.inputs", "required_columns": "abckron.inputs",
    "EBModel": "abckron.model", "load_model": "abckron.model", "EBPrior": "abckron.model", "ErrorKernel": "abckron.model", "apply": "abckron.model",
    "fit_prior": "abckron.model", "posterior": "abckron.model", "log_likelihood": "abckron.model",
    "GrowthCurve": "abckron.psf", "NoiseModel": "abckron.noise", "build_noise": "abckron.noise",
    "measure": "abckron.measure", "make_design": "abckron.inject.design", "run_trials": "abckron.inject.run",
    "fit_kernel": "abckron.model", "calibrate": "abckron.calibrate", "Calibration": "abckron.calibrate",
    "calibrate_zeta_k_crit": "abckron.calibrate", "fit_beta": "abckron.calibrate", "calibrate_f_err": "abckron.calibrate",
    "prepare_set": "abckron.validate", "score_totals": "abckron.validate", "validate_sets": "abckron.validate",
    "init_config": "abckron.pipeline", "run_all": "abckron.pipeline", "catalog_totals": "abckron.pipeline",
    "LookupTable": "abckron.lookup",
}
__all__ = sorted(_API) + ["__version__"]


def __getattr__(name: str) -> Any:
    if name in _API:
        return getattr(import_module(_API[name]), name)
    raise AttributeError(f"module 'abckron' has no attribute {name!r}")
