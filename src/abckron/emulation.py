"""Emulation check: the measured table against the release catalog (`abckron check-catalog`).

abckron emulates the release's aperpy detection and photometry. Before anything is calibrated, the
measured table (`abckron measure`) should reproduce the release catalog for the matched sources: positions,
`use_aper`, the aperture flux in `use_aper`, the Kron radius, the Kron flux and the semi-major axis. Port of
the study's `validate_emulation.py` (MINERVA UDS study code), whose MINERVA v1.2
results are `runs/v01/validation/emulation_validation.json`.

The MINERVA v1.2 release measured its photometry 1 px off the detection centroid, at (x + 1, y + 1) in
zero-based pixels (an index convention of the production run; its catalog positions themselves agree with the
detections). The package measures at the centroid. With `offset_pix` the aperture flux of `use_aper` is also
measured at (x + offset, y + offset) on the Kron image, which reproduces the release's `faper` exactly (MINERVA:
median ratio 1.000, 5% quantile 0.98); at the centroid the ratio scatters (MINERVA sub-region 5/50/95%: 0.99,
1.09, 1.23).

A SUPER catalog has no isophotal area (`tnpix`) and no per-aperture fluxes, only the flux in `use_aper`
(`faper_<band>`), so `use_aper` (from `tnpix`) and that flux are the aperture checks it allows.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import sep
from astropy.table import Table

from abckron.config import Config
from abckron.inputs import use_aper_index
from abckron.measure import CATALOG_ID, catalog_pixels, open_catalog, photometry_mask

log = logging.getLogger(__name__)

QUANTILES = (5, 16, 50, 84, 95)
# catalog column templates (aperpy SUPER catalog; {band} is the Kron band, e.g. KRON)
CATALOG_COLUMNS = {"use_aper": "use_aper", "faper": "faper_{band}", "fauto": "fauto_{band}",
                   "kron_radius": "kron_radius", "a_image": "a_image"}


def _q(x: np.ndarray) -> list[float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.percentile(x, QUANTILES).round(4).tolist() if x.size else []


def emulation_check(cfg: Config, measured: Table, band: str = "KRON", offset_pix: float = 0.0,
                    kron: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Compare matched rows of a measured table with the release catalog.

    Args:
        cfg: configuration (`[catalog]` path, offset and `flux_unit_njy`, the aperture set).
        measured: `abckron measure` table (cat_id, x, y, tnpix, a, f_dXXX, f_auto, kron_factor).
        band: suffix of the catalog's flux columns (`faper_<band>`, `fauto_<band>`).
        offset_pix: production offset of the release photometry (MINERVA v1.2: 1.0); 0 measures nothing new.
        kron: Kron image and error (native float32) for offset_pix != 0 (default: read `[images]`).

    Returns:
        Match counts, quantiles (5, 16, 50, 84, 95%) of positions and ratios, use_aper agreement, and the
        checks the catalog does not allow.
    """
    if not cfg.catalog.path:
        raise ValueError("check-catalog needs a release catalog ([catalog] path)")
    m = measured[np.asarray(measured["cat_id"]) >= 0]
    if "selected" in m.colnames:
        m = m[np.asarray(m["selected"], bool)]
    cat = open_catalog(cfg.path(cfg.catalog.path))
    names = {k: v.format(band=band) for k, v in CATALOG_COLUMNS.items()}
    present = {k: v for k, v in names.items() if v in cat.colnames}
    ids = np.asarray(cat[CATALOG_ID])
    order = np.argsort(ids)
    j = order[np.searchsorted(ids, np.asarray(m["cat_id"]), sorter=order)]
    wanted = {CATALOG_ID, *present.values(), "x", "y", "ra", "dec"} & set(cat.colnames)
    cols = {c: np.asarray(cat[c])[j] for c in wanted}
    cx, cy = catalog_pixels(cols, cfg)
    x, y = np.asarray(m["x"], float), np.asarray(m["y"], float)
    out: dict[str, Any] = {"n_measured": len(measured), "n_matched_selected": len(m), "band": band,
                           "flux_unit_njy": cfg.catalog.flux_unit_njy, "offset_pix": offset_pix,
                           "quantiles": list(QUANTILES), "dx_pix": _q(x - cx), "dy_pix": _q(y - cy),
                           "catalog_columns_missing": sorted(set(names.values()) - set(present.values())),
                           "not_checkable": ["tnpix (no isophotal area in a SUPER catalog)",
                                             "per-aperture fluxes (only the use_aper flux)"]}
    diam = np.asarray(cfg.photometry.aperture_diameters_arcsec, float)
    idx = use_aper_index(np.asarray(m["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    from abckron.images import catalog_to_kron

    unit = catalog_to_kron(cfg)                    # catalog flux unit in the Kron image unit
    if "use_aper" in present:
        cidx = np.argmin(np.abs(diam[None, :] - np.asarray(cols[present["use_aper"]], float)[:, None]), axis=1)
        out["use_aper_agreement"] = float(np.mean(idx == cidx))
        if "faper" in present:
            fap = np.stack([np.asarray(m[c], float) for c in cfg.aperture_columns], 1)[np.arange(len(m)), cidx]
            ref = np.asarray(cols[present["faper"]], float) * unit
            out["faper_ratio_centroid"] = _q(fap / ref)
            if offset_pix:
                if kron is None:
                    from abckron.images import load_images
                    im = load_images(cfg, {"kron": np.float32, "kron_err": np.float32})
                    kron = (im["kron"], im["kron_err"])
                r = cfg.aperture_radii_pix[cidx]
                f, _, _ = sep.sum_circle(kron[0], x + offset_pix, y + offset_pix, r, err=kron[1],
                                         mask=photometry_mask(kron[1]), subpix=0)
                out["faper_ratio_offset"] = _q(f / ref)
    if "fauto" in present:
        out["fauto_ratio_centroid"] = _q(np.asarray(m["f_auto"], float) / (np.asarray(cols[present["fauto"]], float)
                                                                          * unit))
    if "kron_radius" in present:
        out["kron_factor_ratio"] = _q(np.asarray(m["kron_factor"], float) / np.asarray(cols[present["kron_radius"]],
                                                                                       float))
    if "a_image" in present:
        out["a_ratio"] = _q(np.asarray(m["a"], float) / np.asarray(cols[present["a_image"]], float))
    for k, v in out.items():
        if k not in ("quantiles", "not_checkable"):
            log.info("check-catalog %s: %s", k, v)
    return out
