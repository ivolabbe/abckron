"""Injection designs G and R and their sky blocks.

Ported from the study's `inject.design` (MINERVA UDS study code). The random
draws are made in the same order, so the same seed and valid mask give the same design as the study
(tests/test_inject_design.py checks seeds 3101 and 3102 against runs/v01/confirm/inject).

Design G (profile grid): 20% point sources, otherwise single Sersic profiles with log-uniform r_e
(0.02-1 arcsec), uniform n (1-4) and q (0.3-1), sampled in the true S/N of the D020 circle: 60% log-uniform
on 1.5-20, the rest log-uniform on 1.5-500. Design R (realistic proposal): total magnitudes from
p(m) ~ 10**(0.25 m) on 21-31.5, 7% points, r_e log-normal around 0.15 arcsec 10**(-0.1 (m - 27)) with
0.35 dex, a three-part n mixture and q uniform on 0.25-1. All numbers are `[inject.G]`, `[inject.R]` keys.

Bug fix B4 (REVIEW 3.1): the study's block id `(y // 1500) * 5 + x // 1500` assumes five blocks per row,
so block ids collide on images wider than 7500 px. Here the id is row * n_columns + column with
n_columns = ceil(width / block_pix); on the 7500 px MINERVA cutout both give the same ids.

The `split` column (the study's TRAIN/TEST checkerboard of sky blocks) is kept so that designs stay equal to
the study's and to earlier injection tables; nothing in the package reads it since calibration uses every
block (2026-12-07).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np
from astropy.table import Table

from abckron.config import GDesignConfig, InjectConfig, RDesignConfig

log = logging.getLogger(__name__)

DESIGNS = ("G", "R")
MIN_BLOCKS = 8                 # fewer sky blocks in a design: WARNING (the paired block bootstrap needs many;
                               # choose block_pix so that the image holds at least 4 x 4 blocks)
POSITION_ROUNDS = 100          # _positions gives up after this many rounds of 4 n draws


from onecat.inject.design import block_ids, n_block_columns, train_test_split, uniform_positions  # noqa: E402,F401


def _positions(rng: np.random.Generator, n: int, valid: np.ndarray, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform positions on valid pixels at least `margin` px from the edges: onecat.inject.design.uniform_positions
    (moved there 2026-12-11; same draws)."""
    return uniform_positions(rng, n, valid, margin, POSITION_ROUNDS)


def _profiles_g(rng: np.random.Generator, n: int, g: GDesignConfig) -> dict[str, np.ndarray]:
    point = rng.uniform(size=n) < g.point_frac
    re = np.where(point, 0.0, np.exp(rng.uniform(np.log(g.re_arcsec[0]), np.log(g.re_arcsec[1]), n)))
    sersic_n = np.where(point, 0.0, rng.uniform(g.n_sersic[0], g.n_sersic[1], n))
    faint = rng.uniform(size=n) < g.faint_frac
    lo, mid, hi = g.snr
    snr = np.where(faint, np.exp(rng.uniform(np.log(lo), np.log(mid), n)),
                   np.exp(rng.uniform(np.log(lo), np.log(hi), n)))
    return {"point": point, "re": re, "sersic_n": sersic_n, "target_snr": snr, "mag_total": np.full(n, np.nan)}


def _profiles_r(rng: np.random.Generator, n: int, r: RDesignConfig) -> dict[str, np.ndarray]:
    # p(m) ~ 10**(count_slope m) on [mag low, mag high]: inverse-CDF sampling
    a, lo, hi = r.count_slope * np.log(10), r.mag[0], r.mag[1]
    u = rng.uniform(size=n)
    m = np.log(np.exp(a * lo) + u * (np.exp(a * hi) - np.exp(a * lo))) / a
    point = rng.uniform(size=n) < r.point_frac
    rmed = r.re_at_pivot_arcsec * 10 ** (r.re_mag_slope * (m - r.re_pivot_mag))
    re = np.where(point, 0.0, np.clip(rmed * 10 ** rng.normal(0, r.re_scatter_dex, n), *r.re_clip_arcsec))
    pick = rng.uniform(size=n)
    draws = [rng.uniform(lo_n, hi_n, n) for lo_n, hi_n in r.n_sersic_ranges]
    comp = np.searchsorted(np.cumsum(r.n_sersic_weights)[:-1], pick, side="right")
    sersic_n = np.choose(comp, draws)
    sersic_n = np.where(point, 0.0, sersic_n)
    if r.large_frac > 0:        # large-galaxy component: log-uniform r_e (drawn last, so other designs are unchanged)
        big = ~point & (rng.uniform(size=n) < r.large_frac)
        lo_re, hi_re = np.log10(r.large_re_arcsec)
        re = np.where(big, 10 ** rng.uniform(lo_re, hi_re, n), re)
    return {"point": point, "re": re, "sersic_n": sersic_n, "target_snr": np.full(n, np.nan), "mag_total": m}


def make_design(kind: str, n: int, seed: int, valid: np.ndarray, cfg: InjectConfig, sed_draw: bool = False) -> Table:
    """Draw the trial parameters of one injection set.

    Args:
        kind: "G" (profile grid in true S/N) or "R" (realistic magnitudes and sizes).
        n: number of trials.
        seed: seed of numpy's default generator (the whole design follows from it).
        valid: valid-pixel mask of the images (positions are drawn where valid > 0).
        cfg: `[inject]` configuration.
        sed_draw: add the column sed_u, a uniform number in [0, 1) per trial from which the trial's SED class is
            drawn at its magnitude (multi-band detection image with the population mix; abckron.multiband).

    Returns:
        One row per trial: trial, set, x, y (zero-based image pixels), block, split, target_snr (G),
        mag_total (R), kind ("point" or "sersic"), re_arcsec, n_sersic, q, pa (radians), and sed_u with
        `sed_draw`. The meta records the design parameters, seed, image shape and block layout.
    """
    if kind not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, got {kind!r}")
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    x, y = _positions(rng, n, valid, cfg.edge_margin_pix)
    t = Table({"trial": np.arange(n), "set": np.full(n, kind), "x": x, "y": y})
    t["block"] = block_ids(x, y, valid.shape[1], cfg.block_pix)
    t["split"] = train_test_split(x, y, cfg.block_pix)
    prof = _profiles_g(rng, n, cfg.G) if kind == "G" else _profiles_r(rng, n, cfg.R)
    point = prof["point"]
    t["target_snr"] = prof["target_snr"]
    t["mag_total"] = prof["mag_total"]
    t["kind"] = np.where(point, "point", "sersic")
    t["re_arcsec"] = prof["re"]
    t["n_sersic"] = prof["sersic_n"]
    q_lo, q_hi = cfg.G.q if kind == "G" else cfg.R.q
    t["q"] = np.where(point, 1.0, rng.uniform(q_lo, q_hi, n))
    t["pa"] = rng.uniform(0, np.pi, n)
    if sed_draw:                # drawn last: every other column equals that of a design without it
        t["sed_u"] = rng.uniform(size=n)
    params = asdict(cfg.G if kind == "G" else cfg.R)
    t.meta.update({"DESIGN": kind, "SEED": int(seed), "NTRIAL": int(n), "IMGSHAPE": json.dumps(list(valid.shape)),
                   "BLOCKPIX": int(cfg.block_pix), "BLOCKCOL": n_block_columns(valid.shape[1], cfg.block_pix),
                   "MARGIN": int(cfg.edge_margin_pix), "DESPAR": json.dumps(params)})
    n_blocks = len(np.unique(t["block"]))
    log.info("design %s: %d trials, seed %d, %d point sources, %d blocks (%d per row)", kind, n, seed,
             int(point.sum()), n_blocks, n_block_columns(valid.shape[1], cfg.block_pix))
    if n_blocks < MIN_BLOCKS:
        log.warning("design %s: only %d sky blocks of %d px: the paired block bootstrap of validate has no power; "
                    "choose [inject] block_pix so the image holds at least 4 x 4 blocks (here at most %d px)", kind,
                    n_blocks, cfg.block_pix, min(valid.shape) // 4)
    return t


def design_params(table: Table) -> dict | None:
    """Design parameters stored in an injection table's meta (None for tables without them)."""
    s = table.meta.get("DESPAR")
    return json.loads(s) if s else None
