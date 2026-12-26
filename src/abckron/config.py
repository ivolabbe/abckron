"""Field and method configuration.

A TOML file is loaded into frozen dataclasses, one per section. Every key of the file is read: an
unknown key or a value of the wrong type raises `ConfigError`. Defaults equal the MINERVA v2.1
configuration of record except paths and release-specific values (`[photometry] ee_floors`,
`[catalog] path`). The resolved configuration (defaults filled) can be written back to TOML, and its
SHA-256 identifies it in every product.

Units are part of the key names (`_pix`, `_arcsec`, `_njy`, `_dex`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import re
import tomllib
import types
import typing
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class ConfigError(ValueError):
    """Invalid configuration: unknown key, wrong type or inconsistent values."""


# ------------------------------------------------------------------------------------------------
# [catalog] select
# ------------------------------------------------------------------------------------------------
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_CLAUSE = re.compile(rf"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|>=|<=|>|<)\s*({_NUMBER})\s*$")


def parse_select(expr: str) -> list[tuple[str, str, float]]:
    """Parse `[catalog] select`: comparisons `column op number` joined by `and`; "" selects every row.

    Raises:
        ValueError: anything else (for example `or`).
    """
    if not expr.strip():
        return []
    clauses = []
    for part in re.split(r"\s+and\s+", expr.strip()):
        m = _CLAUSE.match(part)
        if not m:
            raise ValueError(f"[catalog] select: cannot parse {part!r}; use 'column op number' joined by 'and'")
        clauses.append((m.group(1), m.group(2), float(m.group(3))))
    return clauses


# ------------------------------------------------------------------------------------------------
# sections
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """Evenly spaced grid start, start + step, ..., stop (inclusive)."""

    start: float
    stop: float
    step: float

    def __post_init__(self) -> None:
        if not self.step > 0 or self.stop < self.start:
            raise ValueError(f"grid needs step > 0 and stop >= start, got {self}")

    def values(self) -> np.ndarray:
        return np.arange(self.start, self.stop + 0.5 * self.step, self.step)


@dataclass(frozen=True)
class FieldConfig:
    """Field identity, pixel scale and flux zero point of the prepared images."""

    name: str = "field"
    method_version: str = "v2.1"
    pixel_scale_arcsec: float = 0.04
    zeropoint_ab: float = 31.4          # AB zero point of the Kron image unit (31.4 for nJy, 28.9 for 10 nJy)

    def __post_init__(self) -> None:
        if not self.pixel_scale_arcsec > 0:
            raise ValueError("pixel_scale_arcsec must be positive")


@dataclass(frozen=True)
class ImagesConfig:
    """Prepared images; file names are relative to `dir`, `dir` relative to the config file."""

    dir: str = "."
    kron: str = "matched_optavg.fits"
    kron_err: str = "matched_opterr.fits"
    detect_sci: str = "optavg.fits"
    detect_err: str = "opterr.fits"
    valid: str = "valid_pixels.fits"
    psf_matched: str = "matched_psf.fits"
    psf_native: str = "native_effective_psf.fits"
    segmap_noise: str = "segmap.fits"
    section: tuple[int, ...] = ()           # [x0, y0, nx, ny]: use only this part of the images (zero-based); () all

    def __post_init__(self) -> None:
        if self.section and (len(self.section) != 4 or min(self.section[:2]) < 0 or min(self.section[2:]) < 1):
            raise ValueError("[images] section must be [] or [x0, y0, nx, ny] with x0, y0 >= 0 and nx, ny >= 1")

    @property
    def slices(self) -> tuple[slice, slice]:
        """(rows, columns) of the section; the whole image without one."""
        if not self.section:
            return slice(None), slice(None)
        x0, y0, nx, ny = self.section
        return slice(y0, y0 + ny), slice(x0, x0 + nx)


@dataclass(frozen=True)
class CatalogConfig:
    """Release catalog used for the selection and the emulation check."""

    path: str = ""
    select: str = "use_phot == 1"
    xy_offset: str | tuple[float, float] = "wcs"
    match_radius_pix: float = 2.0
    flux_unit_njy: float = 10.0

    def __post_init__(self) -> None:
        if isinstance(self.xy_offset, str) and self.xy_offset != "wcs":
            raise ValueError("xy_offset must be 'wcs' or [x0, y0]")
        parse_select(self.select)
        if not self.match_radius_pix > 0 or not self.flux_unit_njy > 0:
            raise ValueError("match_radius_pix and flux_unit_njy must be positive")


@dataclass(frozen=True)
class PhotometryConfig:
    """aperpy aperture set, Kron definition and the encircled-energy normalization."""

    aperture_diameters_arcsec: tuple[float, ...] = (0.20, 0.32, 0.48, 0.70, 1.00, 1.40)
    ee_norm: float | str = "floors"     # a number, or "floors": fit to ee_floors (release 1/EE)
    ee_floors: tuple[float, ...] = ()   # required by ee_norm = "floors" (checked where the curve is built)
    kron_param: float = 6.0
    kron_fact: float = 2.5
    kron_min: float = 1.0
    conc_diameter_arcsec: float = 0.20  # concentration (lookup feature conc): f(D) / f(conc_factor x D), measured
    conc_factor: float = 2.0            # by abckron whatever the aperture set; methods before v4.1 used apertures 1 and 3

    def __post_init__(self) -> None:
        if not self.conc_diameter_arcsec > 0 or not self.conc_factor > 1:
            raise ValueError("conc_diameter_arcsec must be positive and conc_factor larger than 1")
        d = np.asarray(self.aperture_diameters_arcsec, float)
        if d.size == 0 or np.any(d <= 0) or np.any(np.diff(d) <= 0):
            raise ValueError("aperture_diameters_arcsec must be positive and increasing")
        if isinstance(self.ee_norm, str):
            if self.ee_norm != "floors":
                raise ValueError("ee_norm must be a number or 'floors'")
            if self.ee_floors and len(self.ee_floors) != d.size:
                raise ValueError("ee_floors needs one value per aperture")
        elif not self.ee_norm > 0:
            raise ValueError("ee_norm must be positive")


DETECTION_IMAGES = ("linear", "chi_pos", "onecat")
MULTIBAND_SEDS = ("population", "flat")


@dataclass(frozen=True)
class DetectionConfig:
    """SEP detection emulating the release's aperpy run.

    image: "linear" (default): the noise-equalized image detect_sci / detect_err, filtered by SEP with a Gaussian of
    FWHM filter_fwhm_pix. "chi_pos": detect_sci is the positive chi-mean of the bands of `[multiband]`, each smoothed
    with that Gaussian before they are combined (onecat.ChiMeanImage); SEP runs without a filter and `thresh` is
    the threshold on that image (abckron.multiband). "onecat": detect_sci is onecat's detection image G (written with
    its meta by onecat, e.g. through aperpy's method 'onecat') of the native bands of `[multiband]`; SEP runs on it
    without a filter, `thresh` is onecat's catalog threshold on G, and an injection rebuilds G in its stamp from the
    bands with the catalog's noise model (abckron.multiband.OnecatMultiband).
    """

    image: str = "linear"
    thresh: float = 1.2
    minarea: int = 3
    filter_fwhm_pix: float = 3.5
    deblend_nthresh: int = 32
    deblend_cont: float = 1e-4
    clean: bool = False
    pixstack: int = 5_000_000
    sub_object_limit: int = 4096
    tile_pix: int = 0                    # reserved: tiled detection is not implemented (must stay 0)
    tile_margin_pix: int = 400           # reserved for tiled detection (must stay 400)

    def __post_init__(self) -> None:
        if not (self.thresh > 0 and self.minarea >= 1 and self.filter_fwhm_pix > 0 and self.deblend_nthresh >= 1
                and self.deblend_cont > 0 and self.pixstack >= 1 and self.sub_object_limit >= 1):
            raise ValueError("detection: thresh, filter_fwhm_pix and deblend_cont must be positive; minarea, "
                             "deblend_nthresh, pixstack and sub_object_limit at least 1")
        if self.tile_pix != 0 or self.tile_margin_pix != 400:
            raise ValueError("tiled detection is not implemented: keep tile_pix = 0 and tile_margin_pix = 400 "
                             "(reserved keys); measure a large mosaic in cutouts")
        if self.image not in DETECTION_IMAGES:
            raise ValueError(f"detection: image must be one of {DETECTION_IMAGES}, got {self.image!r}")


@dataclass(frozen=True)
class NoiseConfig:
    """Empty-aperture noise model on the Kron image."""

    radii_pix: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.75, 10.0, 12.5, 15.0, 17.5, 20.0,
                                    25.0, 30.0, 35.0, 40.0)
    n_apertures: int = 30000
    seed: int = 20261205
    edge_pix: int = 60
    mask_dilate_iter: int = 3
    powerlaw_from_pix: float = 10.0
    depth_radius_pix: float = 10.0
    err_ref_stride: int = 97
    clip_nmad: float = 5.0

    def __post_init__(self) -> None:
        r = np.asarray(self.radii_pix, float)
        if r.size < 2 or np.any(r <= 0) or np.any(np.diff(r) <= 0):
            raise ValueError("noise: radii_pix must be positive and strictly increasing (at least two)")
        if not (self.n_apertures >= 2 and self.edge_pix >= 0 and self.mask_dilate_iter >= 0
                and self.powerlaw_from_pix > 0 and self.depth_radius_pix > 0 and self.err_ref_stride >= 1
                and self.clip_nmad > 0):
            raise ValueError("noise: n_apertures >= 2, edge_pix >= 0, mask_dilate_iter >= 0, err_ref_stride >= 1; "
                             "powerlaw_from_pix, depth_radius_pix and clip_nmad positive")


@dataclass(frozen=True)
class FeaturesConfig:
    """Geometry of the contamination features."""

    annulus_width_pix: float = 10.0
    min_radius_pix: float = 2.5
    window_pix: float = 40.0


CROWD_RULES = ("d_seg", "zeta_iso", "mfrac_iso2")


@dataclass(frozen=True)
class MethodConfig:
    """How u, v, the environment, the Kron-free switch and the halo guard are built (REVIEW 8.2, 9.2).

    v2.1 is the default. v3 sets crowd_rules = ["d_seg"], kron_floor_pix = 0, f_sys = [0, 0] and
    depth_floor = 0.3.
    """

    nofill: bool = True                      # Kron flux without masked-area fill
    kron_floor_pix: float = 2.5              # 0: no floor; else one of the aperture radii
    max_aper_idx: int = 2                    # cap of the reference aperture (2 = D048)
    switch_max_snr: float = 20.0             # Kron-free switch only below u/su
    crowd_rules: tuple[str, ...] = CROWD_RULES
    crowd_d_seg_pix: float = 8.0
    crowd_zeta_iso_crit: float = 2.0
    crowd_mfrac_iso2_min: float = 0.05
    crowd_norm_radius_pix: float = 8.75      # zeta_iso in noise units of this circle (D070)
    zeta_k_crit: float | str = 1.8938012839175369   # or "calibrate"
    zeta_k_percentile: float = 99.0
    halo_crit: float = 0.53
    halo_cap_idx: int = 3                    # flagged sources: aperture and area capped here (D070)
    halo_u: str = "use_aper"                 # denominator of zown/u: "use_aper" (uncapped) or "reference"
    f_sys: tuple[float, float] = (0.01, 0.02)  # fractional systematics of u and v
    depth_floor: float = 0.0                 # depth_eff = max(depth, depth_floor); 0 disables
    env_isolated_nn_rk: float = 3.0          # kernel env 0 (isolated): nearest detection beyond this many Kron radii
    max_aper_snr: float = float("inf")       # cap the reference aperture only below this S/N in the uncapped use_aper
    ref_aper_iso_div: float = 0.0            # > 0: reference radius r_iso / this (Labbe et al. 2003), no max_aper_idx cap
    ref_aper_iso_scope: str = "all"          # rows with the iso reference aperture: "all" or "crowded" (Kron-free rule)
    estimator: str = "eb"                    # "eb": EB-Kron v2 posterior; "lookup": ABC-Kron v4 injection lookup ([lookup])

    def __post_init__(self) -> None:
        bad = set(self.crowd_rules) - set(CROWD_RULES)
        if bad:
            raise ValueError(f"crowd_rules: unknown rules {sorted(bad)}; allowed {list(CROWD_RULES)}")
        if len(set(self.crowd_rules)) != len(self.crowd_rules):
            raise ValueError("crowd_rules: duplicate rule")
        if isinstance(self.zeta_k_crit, str) and self.zeta_k_crit != "calibrate":
            raise ValueError("zeta_k_crit must be a number or 'calibrate'")
        if self.halo_u not in ("use_aper", "reference"):
            raise ValueError("halo_u must be 'use_aper' or 'reference'")
        if any(f < 0 for f in self.f_sys):
            raise ValueError("f_sys must be non-negative")
        if self.depth_floor < 0 or self.kron_floor_pix < 0:
            raise ValueError("depth_floor and kron_floor_pix must be non-negative")
        if not self.max_aper_snr > 0:
            raise ValueError("max_aper_snr must be positive (inf: cap every row)")
        if self.ref_aper_iso_div < 0 or (0 < self.ref_aper_iso_div < 1):
            raise ValueError("ref_aper_iso_div must be 0 (off) or at least 1")
        if self.estimator not in ("eb", "lookup"):
            raise ValueError("estimator must be 'eb' or 'lookup'")
        if self.ref_aper_iso_scope not in ("all", "crowded"):
            raise ValueError("ref_aper_iso_scope must be 'all' or 'crowded'")
        if not self.env_isolated_nn_rk >= 1.5:
            raise ValueError("env_isolated_nn_rk must be at least 1.5 (the crowded class's nearest-detection limit)")


BETA_RULES = ("binned_slope", "region_ratio")


@dataclass(frozen=True)
class BetaFitConfig:
    """Rule of `abckron calibrate` for beta = "calibrate" (REVIEW 4.1, 4.5), on the real catalog only.

    "binned_slope" (new fields): lg A_iso minus the median of its 0.5 mag bin, binned in lg depth_eff
    (n_depth_bins quantile bins), beta = minus the weighted slope of the bin medians. "region_ratio"
    (MINERVA, bimodal depth): median over 0.5 mag bins of the deep-minus-shallow difference of median
    lg A_iso over the difference of median lg depth, regions split at depth_split (MINERVA 0.528).
    Both use m_u in mag_range and catalog S/N >= snr_min.
    """

    rule: str = "binned_slope"
    mag_range: tuple[float, float] = (22.75, 26.75)
    snr_min: float = 5.0
    depth_split: float = 0.8                 # region_ratio only
    n_depth_bins: int = 10                   # binned_slope only

    def __post_init__(self) -> None:
        if self.rule not in BETA_RULES:
            raise ValueError(f"beta_fit.rule must be one of {BETA_RULES}")
        if not self.mag_range[0] < self.mag_range[1] or self.n_depth_bins < 2 or not self.depth_split > 0:
            raise ValueError("beta_fit: mag_range low < high, n_depth_bins >= 2, depth_split > 0")


@dataclass(frozen=True)
class PriorConfig:
    """NPMLE prior g(c | m_u, lg A) and its conditioning area (REVIEW 8.2 item 7).

    `mag_centers` and `area_centers_log10pix` are grids or "auto": from the 0.1 and 99.9 percentiles
    of the field's real catalog, steps 0.5 mag and 0.25 dex, rounded outward (`abckron calibrate`).
    """

    mag_centers: Grid | str = Grid(19.0, 31.5, 0.5)
    area_centers_log10pix: Grid | str = Grid(0.5, 3.75, 0.25)
    kernel_mag: float = 0.4
    kernel_area_dex: float = 0.15
    n_iter: int = 250
    tol_gap: float = 0.0                     # stop a cell when the duality gap is below; 0 = n_iter always
    area: str = "iso"                        # "iso": A_iso; "isodep": A_iso * depth_eff**beta
    beta: float | str = 0.0                  # number or "calibrate" (isodep only)
    halo_area_cap: str = "before_rescale"    # halo rows: A_iso capped before the rescaling always; "after_rescale"
                                             # caps lg A' again after it (v3, as the scored review code)
    em_init: str = "uniform"                 # "uniform" (v2.1) or "mag_marginal" (v3)
    em_exclude_flat: bool = False            # leave Kron-dropped rows out of the EM
    start_floor: float = 1e-12               # floor of the mag_marginal EM start (0: none, as the review)
    beta_fit: BetaFitConfig = BetaFitConfig()  # rule for beta = "calibrate"

    def __post_init__(self) -> None:
        for name in ("mag_centers", "area_centers_log10pix"):
            v = getattr(self, name)
            if isinstance(v, str) and v != "auto":
                raise ValueError(f"{name} must be a grid {{ start, stop, step }} or 'auto'")
        if self.area not in ("iso", "isodep"):
            raise ValueError("area must be 'iso' or 'isodep'")
        if self.area == "iso" and self.beta != 0.0:
            raise ValueError("beta must be 0 with area = 'iso'")
        if isinstance(self.beta, str) and self.beta != "calibrate":
            raise ValueError("beta must be a number or 'calibrate'")
        if self.halo_area_cap not in ("before_rescale", "after_rescale"):
            raise ValueError("halo_area_cap must be 'before_rescale' or 'after_rescale'")
        if self.em_init not in ("uniform", "mag_marginal"):
            raise ValueError("em_init must be 'uniform' or 'mag_marginal'")
        if self.n_iter < 1 or self.tol_gap < 0:
            raise ValueError("n_iter must be >= 1 and tol_gap >= 0")
        if not 0 <= self.start_floor < 1e-3:
            raise ValueError("start_floor must be in [0, 1e-3)")


KERNEL_CELL_KINDS = ("mixture", "gaussian_moments")


@dataclass(frozen=True)
class KernelCells:
    """Form of the error kernel per environment class (v3: K5m for env 0 and 1)."""

    env0: str = "mixture"
    env1: str = "mixture"
    env2: str = "mixture"

    def __post_init__(self) -> None:
        for k in (self.env0, self.env1, self.env2):
            if k not in KERNEL_CELL_KINDS:
                raise ValueError(f"kernel cell kind must be one of {KERNEL_CELL_KINDS}, got {k!r}")

    def moment_envs(self) -> tuple[int, ...]:
        """Environment classes whose mixture is replaced by one Gaussian with its mean and sd."""
        return tuple(i for i, k in enumerate((self.env0, self.env1, self.env2)) if k == "gaussian_moments")


@dataclass(frozen=True)
class KernelConfig:
    """Error kernel: source, size cells and EM settings of a fit."""

    mode: str = "frozen"                     # "frozen", "fit" or "gaussian"
    path: str = ""                           # frozen kernel file (relative to the config file)
    size_edges_pix: tuple[float, ...] = (0.0, 8.0, 16.0)
    n_comp: int = 3
    n_iter: int = 500
    min_n: int = 100
    max_sys_ratio: float = 0.5
    cells: KernelCells = KernelCells()

    def __post_init__(self) -> None:
        if self.mode not in ("frozen", "fit", "gaussian"):
            raise ValueError("kernel mode must be 'frozen', 'fit' or 'gaussian'")
        e = np.asarray(self.size_edges_pix, float)
        if e.size == 0 or e[0] != 0.0 or np.any(np.diff(e) <= 0):
            raise ValueError("size_edges_pix must start at 0 and increase")


@dataclass(frozen=True)
class ErrorsConfig:
    """Error inflation f_err per class (env 0, env 1, env 2 with Kron used, Kron dropped)."""

    inflation: str | tuple[float, ...] = "none"   # "none", "calibrate" or four numbers

    def __post_init__(self) -> None:
        if isinstance(self.inflation, str):
            if self.inflation not in ("none", "calibrate"):
                raise ValueError("inflation must be 'none', 'calibrate' or four numbers")
        elif len(self.inflation) != 4 or any(not f > 0 for f in self.inflation):
            raise ValueError("inflation needs four positive numbers")


@dataclass(frozen=True)
class FlagsConfig:
    """Thresholds of the output flags (they do not change any total)."""

    kron_masked_d_seg_pix: float = 2.5       # flag_kron_masked: d_seg below ...
    kron_masked_frac: float = 0.5            # ... or Kron masked fraction at least this
    depth_below: float = 0.3                 # flag_depth
    prior_sparse_n_eff: float = 5.0          # flag_prior_sparse: Kron-used n_eff below


# ------------------------------------------------------------------------------------------------
# [inject] and [validate] (milestone 3b: injection and validation side; read by abckron.inject and
# abckron.validate). Defaults are the MINERVA study values (v03b inject.py, analysis.py, frozen closure
# runs/v01/frozen_eb_kron_v1/closure.json). One key reaches the real totals: `[inject] stamp_half_pix`
# is also the stamp of the zown feature of real sources (abckron measure), as in the study.
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GDesignConfig:
    """Design G (profile grid): points and single Sersic profiles sampled in true S/N."""

    point_frac: float = 0.2
    re_arcsec: tuple[float, float] = (0.02, 1.0)        # log-uniform half-light radius
    n_sersic: tuple[float, float] = (1.0, 4.0)          # uniform
    q: tuple[float, float] = (0.3, 1.0)                 # uniform axis ratio
    snr: tuple[float, float, float] = (1.5, 20.0, 500.0)  # log-uniform S/N: low, faint-branch high, high
    faint_frac: float = 0.6                             # fraction drawn on the faint branch (low..faint high)
    snr_aperture_idx: int = 0                           # aperture of the target S/N (0 = D020)

    def __post_init__(self) -> None:
        lo, mid, hi = self.snr
        if not (0 < lo < mid <= hi) or not (0 < self.re_arcsec[0] < self.re_arcsec[1]):
            raise ValueError("G design: need 0 < snr low < faint high <= high and 0 < re low < re high")
        if not (0 <= self.point_frac <= 1 and 0 <= self.faint_frac <= 1 and 0 < self.q[0] <= self.q[1] <= 1):
            raise ValueError("G design: fractions in [0, 1] and 0 < q low <= q high <= 1")


@dataclass(frozen=True)
class RDesignConfig:
    """Design R (realistic proposal): steep counts and a broad size-magnitude relation."""

    mag: tuple[float, float] = (21.0, 31.5)             # total AB magnitude range
    count_slope: float = 0.25                           # p(m) ~ 10**(count_slope m)
    point_frac: float = 0.07
    re_pivot_mag: float = 27.0
    re_at_pivot_arcsec: float = 0.15                    # median r_e at the pivot magnitude
    re_mag_slope: float = -0.1                          # dex per magnitude
    re_scatter_dex: float = 0.35
    re_clip_arcsec: tuple[float, float] = (0.01, 2.0)
    n_sersic_weights: tuple[float, ...] = (0.55, 0.30, 0.15)
    n_sersic_ranges: tuple[tuple[float, float], ...] = ((0.8, 1.5), (1.5, 2.5), (2.5, 4.0))
    q: tuple[float, float] = (0.25, 1.0)
    large_frac: float = 0.0                             # galaxies drawn instead from log-uniform r_e in large_re_arcsec
    large_re_arcsec: tuple[float, float] = (0.3, 1.5)   # (oversamples large galaxies; closure weights undo it)

    def __post_init__(self) -> None:
        if not (0 <= self.large_frac < 1 and 0 < self.large_re_arcsec[0] < self.large_re_arcsec[1]):
            raise ValueError("R design: 0 <= large_frac < 1 and 0 < large_re low < high")
        if len(self.n_sersic_weights) != len(self.n_sersic_ranges) or not np.isclose(sum(self.n_sersic_weights), 1.0):
            raise ValueError("R design: one n_sersic range per weight, weights summing to 1")
        if not (self.mag[0] < self.mag[1] and 0 <= self.point_frac < 1 and 0 < self.q[0] <= self.q[1] <= 1):
            raise ValueError("R design: mag low < high, point_frac in [0, 1), 0 < q low <= q high <= 1")


@dataclass(frozen=True)
class PrepareConfig:
    """`abckron prepare`: prepared images from per-band science and weight images (abckron.prepare)."""

    input_dir: str = ""                                 # directory of the band images (relative to the config)
    input_pattern: str = "{band}_{kind}.fits"           # file names; kind is "sci" or "wht"
    bands: tuple[str, ...] = ()                         # the last band is the PSF-matching target (reddest)
    unit_njy: float = 10.0                              # science unit in nJy (DJA mosaics: 10 nJy)
    background_mesh_pix: int = 256                      # SEP background mesh; 0: no background subtraction
    valid_weight_fraction: float = 0.2                  # valid: binned reference weight >= this x its 99th percentile
    valid_bin_pix: int = 16
    erode_pix: int = 101                                # erosion of the valid mask (pixels)
    psf_half_pix: int = 50                              # PSF side 2 psf_half_pix + 1
    star_mag: tuple[float, float] = (20.0, 26.0)        # PSF stars: AB magnitude range (12 px radius)
    star_concentration: tuple[float, float] = (0.47, 0.53)   # PSF stars: f(2 px) / f(5 px) range
    star_min_snr: float = 50.0                          # PSF stars: S/N within 10 px at least this
    star_isolation_pix: float = 40.0                    # PSF stars: no neighbor brighter than 5% within this
    min_stars: int = 5
    match_regularization: float = 1e-4                  # Wiener kernel (Laplacian penalty)

    def __post_init__(self) -> None:
        if not (self.unit_njy > 0 and self.background_mesh_pix >= 0 and self.erode_pix >= 1 and self.psf_half_pix >= 10
                and self.min_stars >= 1 and 0 < self.valid_weight_fraction < 1 and self.valid_bin_pix >= 1):
            raise ValueError("prepare: unit_njy > 0, background_mesh_pix >= 0, erode_pix >= 1, psf_half_pix >= 10, "
                             "min_stars >= 1, 0 < valid_weight_fraction < 1, valid_bin_pix >= 1")


LOOKUP_FEATURES = ("m_u", "lsn", "lc", "zeta", "mfrac", "ldseg", "zown", "conc")   # abckron.lookup.features
LEGACY_CONC_METHODS = ("v2.1", "v2.1.1", "v2.1.2", "v3", "v4.0")   # conc = apertures 1 / 3 of the set


@dataclass(frozen=True)
class LookupConfig:
    """ABC-Kron v4 injection lookup (abckron.lookup): log10(true / u) learned from the calibration R injections."""

    features: tuple[str, ...] = ("m_u", "lsn", "lc", "zeta", "mfrac", "ldseg", "zown", "conc")
    k: int = 100                                        # neighbors
    local_linear: bool = True                           # local-linear correction of the neighbors' offsets
    sparse_reach: float = 1.0                           # flag_lookup_sparse: k-th neighbor beyond this x the
                                                        # training rows' 99th-percentile reach

    def __post_init__(self) -> None:
        bad = set(self.features) - set(LOOKUP_FEATURES)
        if bad or not self.features or len(set(self.features)) != len(self.features):
            raise ValueError(f"lookup.features: unknown or duplicate names {sorted(bad)}; allowed {list(LOOKUP_FEATURES)}")
        if self.k < 5 or not self.sparse_reach > 0:
            raise ValueError("lookup: k >= 5 and sparse_reach > 0")


@dataclass(frozen=True)
class TDesignConfig:
    """Design T (option): real-galaxy templates from a library built by `abckron templates` (abckron.inject.templates).

    Library parents are real galaxies of the listed fields: kernel environment class at most `env_max`, Kron used,
    no halo flag, S/N of u at least `snr_min` and R_K at most `r_kron_max_pix`; truth F(r) / EE(r) in a circle of
    r = max(truth_rk R_K, truth_min_pix). A trial dims a parent by a factor f, shrinks it by f**(-size_slope) at
    fixed flux, re-matches the PSF and turns it to one of `orientations`.
    """

    library: str = ""                                   # library directory; "" = no template design
    factors: tuple[float, ...] = (2.0, 4.0, 8.0)        # dimming factors f
    size_slope: float = 0.25                            # r ~ L**size_slope: shrink by f**(-size_slope); 0 = none
    orientations: int = 8                               # 1, 4 (90-degree rotations) or 8 (with a flip)
    snr_min: float = 20.0
    env_max: int = 1                                    # 0 isolated, 1 mild
    r_kron_max_pix: float = 25.0
    truth_rk: float = 2.0
    truth_min_pix: float = 6.0
    n_max_per_field: int = 3000

    def __post_init__(self) -> None:
        if not self.factors or min(self.factors) < 1:
            raise ValueError("T design: dimming factors must be at least 1")
        if self.orientations not in (1, 4, 8) or not 0 <= self.size_slope < 1:
            raise ValueError("T design: orientations 1, 4 or 8 and 0 <= size_slope < 1")
        if not (self.snr_min > 0 and self.truth_rk > 0 and self.truth_min_pix > 0 and self.r_kron_max_pix > 0
                and self.n_max_per_field > 0 and self.env_max in (0, 1, 2)):
            raise ValueError("T design: snr_min, truth_rk, truth_min_pix, r_kron_max_pix, n_max_per_field > 0 and "
                             "env_max in 0, 1, 2")


@dataclass(frozen=True)
class MultibandConfig:
    """The bands behind a multi-band detection image (`[detection] image = "chi_pos"` or "onecat"; abckron.multiband).

    chi_pos: the bands share one PSF (psf) and the pixel grid of the prepared images; `abckron prepare` builds the
    detection image and the Kron image from them; every injection adds its source to each band and rebuilds both in
    its stamp. onecat: the bands are the native detection bands, each with its own PSF (psf with {band}) and overlap
    region map (regions, the maps onecat's noise model was measured on); the Kron image is the flux stack of the
    PSF-matched kron_bands (kron_sci, kron_wht, weights kron_weights or 1 each), as aperpy builds it. An injection
    renders its source in every band with that band's PSF and rebuilds G in its stamp, and adds the source's
    noiseless model, with the matched PSF, to the Kron image.
    """

    dir: str = ""                                       # directory of the band images (relative to the config)
    bands: tuple[str, ...] = ()
    sci: str = "{band}_sci.fits"                        # science image of a band, in dir
    wht: str = "{band}_wht.fits"                        # inverse-variance weight of a band, in dir
    psf: str = ""                                       # the one PSF of the bands (file in dir; odd square); onecat:
                                                        # each band's PSF, a pattern with {band}
    regions: str = ""                                   # onecat: overlap region map of a band (.npy, {band}), or ""
    kron_bands: tuple[str, ...] = ()                    # onecat: the PSF-matched bands of the Kron image
    kron_sci: str = ""                                  # onecat: science image of a Kron band ({band}, in dir)
    kron_wht: str = ""                                  # onecat: inverse-variance weight of a Kron band
    unit_njy: float = 1.0                               # science unit of the bands in nJy
    kron_weights: tuple[float, ...] = ()                # weight of each band in the Kron image (flux stack); (): 1 for
                                                        # every band redward of 1 micron, else 0; onecat: one weight
                                                        # per kron_bands entry, (): 1 each
    sed: str = "population"                             # SED of an injected source: "population" (drawn from
                                                        # onecat.PopulationMix by its magnitude) or "flat" (flat f_nu)

    def __post_init__(self) -> None:
        if self.sed not in MULTIBAND_SEDS or not self.unit_njy > 0:
            raise ValueError(f"multiband: sed must be one of {MULTIBAND_SEDS} and unit_njy positive")
        n_kron = len(self.kron_bands) if self.kron_bands else len(self.bands)
        if self.kron_weights and (len(self.kron_weights) != n_kron or min(self.kron_weights) < 0
                                  or max(self.kron_weights) <= 0):
            raise ValueError("multiband: kron_weights needs one non-negative weight per band of the Kron image "
                             "(kron_bands if given), not all zero")
        if self.kron_bands and not set(self.kron_bands) <= set(self.bands):
            raise ValueError(f"multiband: kron_bands {sorted(set(self.kron_bands) - set(self.bands))} are not bands")
        if self.kron_bands and not (self.kron_sci and self.kron_wht):
            raise ValueError("multiband: kron_bands needs kron_sci and kron_wht")
        if len(set(self.bands)) != len(self.bands):
            raise ValueError("multiband: bands must be unique")


@dataclass(frozen=True)
class InjectConfig:
    """Source injection into the prepared images (one source per 2 stamp_half_pix + 1 stamp)."""

    stamp_half_pix: int = 160
    edge_margin_pix: int = 170                          # positions at least this far from the image edge
    block_pix: int = 1500                               # sky tiles: bootstrap unit of validate
    match_radius_pix: float = 3.0
    # matching fix (v04): the matched detection is an existing object if an earlier detection within
    # match_radius_pix of it carries more than this share of its detection flux
    absorbed_flux_share: float = 0.5
    G: GDesignConfig = GDesignConfig()
    R: RDesignConfig = RDesignConfig()
    T: TDesignConfig = TDesignConfig()

    def __post_init__(self) -> None:
        if self.edge_margin_pix <= self.stamp_half_pix or self.block_pix < 1 or self.match_radius_pix <= 0:
            raise ValueError("inject: edge_margin_pix > stamp_half_pix, block_pix >= 1, match_radius_pix > 0")


@dataclass(frozen=True)
class ClosureParams:
    """Target population of the R closure weights (analysis.closure_weights): counts slope alpha, median
    r_e at m = 27 (arcsec), size scatter (dex) and point-source fraction."""

    alpha: float = 0.25
    r27_arcsec: float = 0.13
    sigma_dex: float = 0.25
    f_point: float = 0.03


@dataclass(frozen=True)
class ClosureGrid:
    """Grid searched by closure = "fit" (analysis.closure_weights)."""

    alpha: tuple[float, ...] = (0.15, 0.2, 0.25, 0.3, 0.35)
    r27_arcsec: tuple[float, ...] = (0.05, 0.07, 0.1, 0.13, 0.16, 0.2)
    sigma_dex: tuple[float, ...] = (0.15, 0.2, 0.25, 0.3)
    f_point: tuple[float, ...] = (0.03, 0.07, 0.15)


@dataclass(frozen=True)
class ValidateConfig:
    """Scoring of injection sets (common_review.score_totals definitions) and the R closure weights."""

    snr_bins: tuple[float, ...] = (5.0, 7.0, 10.0, 20.0, 50.0, 100.0, 1e9)   # per-bin rates and medians
    snr_thresholds: tuple[float, ...] = (5.0, 20.0)                            # headline rates at S/N >= t
    size_classes_arcsec: tuple[float, float] = (0.1, 0.3)   # compact r_e <= 0.1 < intermediate <= 0.3 < large
    closure: str = "frozen"                                 # "frozen" (closure_params), "fit" or "none"
    closure_params: ClosureParams = ClosureParams()
    closure_grid: ClosureGrid = ClosureGrid()
    n_boot: int = 2000                                      # paired block bootstrap draws
    boot_seed: int = 7

    def __post_init__(self) -> None:
        if self.closure not in ("frozen", "fit", "none"):
            raise ValueError("closure must be 'frozen', 'fit' or 'none'")
        b = np.asarray(self.snr_bins, float)
        if b.size < 2 or np.any(np.diff(b) <= 0) or self.n_boot < 0:
            raise ValueError("snr_bins must increase (at least two edges) and n_boot >= 0")


@dataclass(frozen=True)
class PipelineConfig:
    """Injection sets of `abckron run`: counts and seeds (calibration and fresh validation sets)."""

    n_inject_G: int = 12000
    n_inject_R: int = 12000
    seeds_calibrate: tuple[int, int] = (101, 102)   # G, R; G (all blocks): zeta_k_crit and kernel; R: f_err
    seeds_validate: tuple[int, int] = (201, 202)    # G, R; fresh seeds, never used for calibration
    workers: int = 1

    def __post_init__(self) -> None:
        if self.n_inject_G < 1 or self.n_inject_R < 1 or self.workers < 1:
            raise ValueError("pipeline: n_inject_G, n_inject_R and workers must be positive")
        if len({*self.seeds_calibrate, *self.seeds_validate}) != 4:
            raise ValueError("pipeline: the four injection seeds must differ")


# Sections and keys added after the first frozen model files (milestone 1) enter the config hash only when
# they differ from their defaults, so that model files written before they existed keep their stored hash
# (EBModel.from_dict compares it with Config.sha256()). Sections: [inject], [validate] (milestone 3) and
# [pipeline] (milestone 2); keys [prior] beta_fit (only for beta = "calibrate") and start_floor (only for
# em_init = "mag_marginal"). A non-default value always enters the hash; [inject] stamp_half_pix changes the
# zown of real sources and therefore real totals.
HASH_OPTIONAL_SECTIONS = ("inject", "validate", "pipeline", "lookup", "prepare", "multiband")
HASH_OPTIONAL_KEYS = {"images": ("section",), "detection": ("image",),
                      "photometry": ("conc_diameter_arcsec", "conc_factor"),
                      "prior": ("beta_fit", "start_floor"), "method": ("env_isolated_nn_rk", "max_aper_snr", "ref_aper_iso_div",
                                                                      "ref_aper_iso_scope", "estimator")}
# Keys removed on 2026-12-06 with the shared-prior and injection-free calibration code (MINERVA UDS study
# v06-v08, where that code is kept). Model files and resolved configs written before store them at these defaults:
# they are dropped on load (they never entered the hash at their defaults); any other value is an error.
RETIRED_KEYS = {"prior": {"err_ref_common_njy": 0.0, "gamma": 0.0, "q_floor": 1.05, "min_snr": 0.0}}
# Machine paths: left out of Config.sha256() (recorded with their file SHA-256 in every MANIFEST), so the same
# method settings have the same hash on every machine and with or without --local.
PATH_KEYS = {"images": ("dir",), "catalog": ("path",), "kernel": ("path",), "multiband": ("dir",)}
# Settings that define the measured columns of real and injected detections (Config.measurement_sha256):
# a measured table is only valid with a config that agrees on them.
MEASUREMENT_KEYS = {"field": ("pixel_scale_arcsec",),
                    "catalog": ("select", "xy_offset", "match_radius_pix"),
                    "photometry": ("aperture_diameters_arcsec", "kron_param", "kron_fact", "kron_min",
                                   "conc_diameter_arcsec", "conc_factor"),
                    "detection": None, "noise": ("depth_radius_pix",), "features": None,
                    "inject": ("stamp_half_pix",)}


@dataclass(frozen=True)
class Config:
    """The full configuration; `base_dir` (directory of the config file) resolves relative paths."""

    field: FieldConfig = FieldConfig()
    images: ImagesConfig = ImagesConfig()
    catalog: CatalogConfig = CatalogConfig()
    photometry: PhotometryConfig = PhotometryConfig()
    detection: DetectionConfig = DetectionConfig()
    noise: NoiseConfig = NoiseConfig()
    features: FeaturesConfig = FeaturesConfig()
    method: MethodConfig = MethodConfig()
    prior: PriorConfig = PriorConfig()
    kernel: KernelConfig = KernelConfig()
    errors: ErrorsConfig = ErrorsConfig()
    flags: FlagsConfig = FlagsConfig()
    prepare: PrepareConfig = PrepareConfig()          # abckron prepare (images from band mosaics)
    lookup: LookupConfig = LookupConfig()            # v4 estimator (abckron.lookup), with [method] estimator = "lookup"
    multiband: MultibandConfig = MultibandConfig()   # bands of a multi-band detection image (abckron.multiband)
    inject: InjectConfig = InjectConfig()            # milestone 3b (abckron.inject)
    validate: ValidateConfig = ValidateConfig()      # milestone 3b (abckron.validate)
    pipeline: PipelineConfig = PipelineConfig()      # abckron run
    base_dir: str = dataclasses.field(default=".", compare=False, metadata={"toml": False})

    def __post_init__(self) -> None:
        n_ap = len(self.photometry.aperture_diameters_arcsec)
        m = self.method
        if self.detection.image != "linear" and not self.multiband.bands:
            raise ValueError(f"[detection] image = {self.detection.image!r} needs the bands of [multiband]")
        if not (0 <= m.max_aper_idx < n_ap and 0 <= m.halo_cap_idx < n_ap):
            raise ValueError(f"max_aper_idx and halo_cap_idx must index the {n_ap} apertures")
        radii = self.aperture_radii_pix
        if m.kron_floor_pix > 0 and not np.any(np.isclose(radii, m.kron_floor_pix, rtol=0, atol=1e-6)):
            raise ValueError(f"kron_floor_pix {m.kron_floor_pix} is not one of the aperture radii {radii.round(3)} "
                             f"(pixels at pixel_scale_arcsec {self.field.pixel_scale_arcsec}); at a pixel scale other "
                             f"than 0.04 arcsec rescale the pixel keys (docs/config.md, 'Other pixel scales')")

    @property
    def aperture_radii_pix(self) -> np.ndarray:
        return np.asarray(self.photometry.aperture_diameters_arcsec, float) / 2.0 / self.field.pixel_scale_arcsec

    @property
    def aperture_columns(self) -> list[str]:
        """Measured column names of the circular fluxes, e.g. f_d020 for 0.20 arcsec."""
        return [f"f_d{int(round(d * 100)):03d}" for d in self.photometry.aperture_diameters_arcsec]

    def path(self, p: str) -> Path:
        """Resolve a path from the config relative to the config file's directory."""
        q = Path(p).expanduser()
        return q if q.is_absolute() else Path(self.base_dir) / q

    def image_path(self, name: str) -> Path:
        """Absolute path of one image of `[images]` (e.g. 'psf_matched')."""
        return self.path(self.images.dir) / getattr(self.images, name)

    def to_dict(self) -> dict[str, Any]:
        """Resolved configuration as plain TOML/JSON types (base_dir excluded)."""
        return _to_plain(self)

    def sha256(self, include_paths: bool = False) -> str:
        """SHA-256 of the canonical JSON of the resolved configuration (the method settings).

        Sections in HASH_OPTIONAL_SECTIONS and keys in HASH_OPTIONAL_KEYS are left out while they equal
        their defaults. The machine paths of PATH_KEYS are left out unless `include_paths` (model files
        written before 2026-12-06 stored that full hash; `EBModel` accepts either).
        """
        d = self.to_dict()
        default = Config()
        for name in HASH_OPTIONAL_SECTIONS:
            if getattr(self, name) == getattr(default, name):
                d.pop(name)
        for section, keys in HASH_OPTIONAL_KEYS.items():
            for key in keys:
                if getattr(getattr(self, section), key) == getattr(getattr(default, section), key):
                    d[section].pop(key)
        if "inject" in d and self.inject.T == default.inject.T:     # optional template design (2026-12-08)
            d["inject"].pop("T")
        if "inject" in d and self.inject.R.large_frac == 0.0 and \
                self.inject.R.large_re_arcsec == default.inject.R.large_re_arcsec:      # added 2026-12-08
            d["inject"]["R"].pop("large_frac")
            d["inject"]["R"].pop("large_re_arcsec")
        if not include_paths:
            for section, keys in PATH_KEYS.items():
                for key in keys:
                    if section in d:                    # an optional section at its defaults is already left out
                        d[section].pop(key)
        s = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(s.encode()).hexdigest()

    def paths(self) -> dict[str, str]:
        """The machine paths of PATH_KEYS ("section.key" -> value), recorded next to the hash."""
        return {f"{s}.{k}": getattr(getattr(self, s), k) for s, keys in PATH_KEYS.items() for k in keys}

    def measurement_sha256(self) -> str:
        """SHA-256 of the settings in MEASUREMENT_KEYS (the measured columns depend on nothing else but the
        images and the noise model, which are checked separately)."""
        d = self.to_dict()
        sub = {s: (d[s] if keys is None else {k: d[s][k] for k in keys}) for s, keys in MEASUREMENT_KEYS.items()}
        if self.detection.image == "linear":            # key added 2026-12-12: tables measured before keep their hash
            sub["detection"].pop("image")
        else:                                           # a multi-band detection image: its bands define the columns
            sub["multiband"] = {k: v for k, v in d["multiband"].items() if k not in PATH_KEYS["multiband"]}
        s = json.dumps(sub, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(s.encode()).hexdigest()


def check_measurement_meta(meta: Any, cfg: Config, what: str = "table") -> bool:
    """Warn if a measured or injection table was measured with other measurement settings than `cfg`.

    Tables written by abckron carry MEASSHA (`Config.measurement_sha256`); tables without it are not checked.

    Returns:
        False if the settings differ (a WARNING is logged), else True.
    """
    stored = (meta or {}).get("MEASSHA")
    if stored is None or stored == cfg.measurement_sha256():
        return True
    log.warning("%s was measured with other measurement settings (MEASSHA %s, this config %s; keys %s): its columns "
                "may not match what this configuration expects", what, str(stored)[:12], cfg.measurement_sha256()[:12],
                {s: ("all" if k is None else list(k)) for s, k in MEASUREMENT_KEYS.items()})
    return False


# ------------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------------
def _is_union(tp: Any) -> bool:
    return typing.get_origin(tp) in (typing.Union, types.UnionType)


def _convert(value: Any, tp: Any, where: str) -> Any:
    """Convert a TOML value to the annotated type, or raise ConfigError."""
    if _is_union(tp):
        errors = []
        for arg in typing.get_args(tp):
            try:
                return _convert(value, arg, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{where}: {value!r} matches none of {tp} ({'; '.join(errors)})")
    if is_dataclass(tp):
        return _build(tp, value, where)
    origin = typing.get_origin(tp)
    if origin is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(v, args[0], f"{where}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        return tuple(_convert(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args, strict=True)))
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true or false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported type {tp}")


def _toml_fields(cls: type) -> dict[str, Any]:
    hints = typing.get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls) if f.metadata.get("toml", True)}


def _build(cls: type, data: Any, where: str) -> Any:
    """Build dataclass `cls` from a dict; unknown keys raise ConfigError."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a table, got {data!r}")
    allowed = _toml_fields(cls)
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown key(s) in [{where}]: {unknown}; allowed: {sorted(allowed)}")
    kwargs = {k: _convert(v, allowed[k], f"{where}.{k}" if where else k) for k, v in data.items()}
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"[{where or 'config'}]: {e}") from e


def _merge(base: dict, over: dict) -> dict:
    """Deep merge of two TOML dicts (`over` wins)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _drop_retired(data: dict[str, Any]) -> dict[str, Any]:
    """`data` without the RETIRED_KEYS at their defaults; ConfigError for a retired key with another value."""
    out = dict(data)
    for section, keys in RETIRED_KEYS.items():
        sec = out.get(section)
        if not isinstance(sec, dict):
            continue
        bad = {k: sec[k] for k in keys if k in sec and sec[k] != keys[k]}
        if bad:
            raise ConfigError(f"[{section}] {bad}: these keys were removed on 2026-12-06 (shared priors, min_snr); "
                              f"only their defaults {keys} are accepted")
        out[section] = {k: v for k, v in sec.items() if k not in keys}
    return out


def config_from_dict(data: dict[str, Any], base_dir: str | Path = ".") -> Config:
    """Validate a configuration dict (as read from TOML) and fill defaults."""
    cfg = _build(Config, _drop_retired(data), "")
    return Config(**{f: getattr(cfg, f) for f in _toml_fields(Config)}, base_dir=str(base_dir))


def load_config(path: str | Path, local: str | Path | None = None) -> Config:
    """Load a TOML configuration, optionally deep-merged with a machine-local TOML (paths).

    Args:
        path: configuration file.
        local: optional machine-local overrides (e.g. `[images] dir`), never committed.

    Raises:
        ConfigError: unknown key, wrong type or inconsistent values.
    """
    path = Path(path)
    data = tomllib.loads(path.read_text())
    if local is not None:
        data = _merge(data, tomllib.loads(Path(local).read_text()))
    return config_from_dict(data, base_dir=path.resolve().parent)


# ------------------------------------------------------------------------------------------------
# resolved dump
# ------------------------------------------------------------------------------------------------
def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f: _to_plain(getattr(obj, f)) for f in _toml_fields(type(obj))}
    if isinstance(obj, tuple):
        return [_to_plain(v) for v in obj]
    return obj


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"cannot write {v!r} as TOML")


def dump_toml(cfg: Config) -> str:
    """The resolved configuration as TOML (sub-tables inline); `load` of the result gives `cfg`."""
    lines = [f"# resolved abckron configuration, sha256 {cfg.sha256()}"]
    for section, values in cfg.to_dict().items():
        lines.append(f"\n[{section}]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in values.items()]
    return "\n".join(lines) + "\n"
