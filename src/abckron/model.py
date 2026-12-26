"""EB-Kron model: error kernel, likelihood, NPMLE prior, posterior and the EBModel file.

The arithmetic reproduces the MINERVA UDS study code, so v2.1 totals agree to the last bit. The c grid,
kernel size edges and fractional systematics F_SYS are values of the model; the prior fit can start the EM
from the magnitude-marginal prior and exclude Kron-dropped rows; the kernel can replace the mixture of chosen
environment classes by one Gaussian with the mixture's mean and standard deviation; errors can be inflated
per class (f_err).

Model (per source): u = s + e_u; v = c s + b e_u + k0 w + f_v v eps, with b = rho sv/su,
k0 = sv sqrt(1 - rho^2), w drawn from the kernel mixture sum_j pi_j N(mu_j, s_j^2) of the source's
(environment, Kron size) cell. Integrating s with a flat prior gives the closed form in
`log_likelihood`. The prior g(c | m, lg A) is an NPMLE on the c grid fitted to the real catalog, and
the total is the posterior mean of T = c s.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from abckron.config import Config, check_measurement_meta, config_from_dict
from abckron.constants import CONSTANTS, N_ENV, default_c_grid
from abckron.images import kron_unit
from abckron.inputs import EBData, InputFlags, build_inputs
from abckron.noise import NoiseModel, check_table_noise
from abckron.psf import GrowthCurve

log = logging.getLogger(__name__)

MODEL_FORMAT = "ebkron.EBModel/2"
MODEL_FORMAT_LOOKUP = "ebkron.EBModel/3"       # an EBModel/2 with the v4 injection lookup table
N_ERR_CLASSES = 4   # env 0, env 1, env 2 (Kron used), Kron dropped


# ------------------------------------------------------------------------------------------------
# error kernel
# ------------------------------------------------------------------------------------------------
@dataclass
class ErrorKernel:
    """Mixture for the Kron residual in noise units per (environment, Kron-size) cell.

    The conditional residual w = ((v - v_model) - b (u - u_model)) / k0 follows
    sum_j pi_j N(mu_j, s_j^2). Arrays have shape (N_ENV, n_size, J).

    Attributes:
        pi, mu, s: mixture weights, means and widths.
        size_edges_pix: lower edges of the Kron-radius classes (first 0; the last class is open).
    """

    pi: np.ndarray
    mu: np.ndarray
    s: np.ndarray
    size_edges_pix: np.ndarray

    def __post_init__(self) -> None:
        self.pi, self.mu, self.s = (np.asarray(a, float) for a in (self.pi, self.mu, self.s))
        self.size_edges_pix = np.asarray(self.size_edges_pix, float)
        if not (self.pi.shape == self.mu.shape == self.s.shape) or self.pi.ndim != 3:
            raise ValueError("kernel pi, mu, s must have the same shape (N_ENV, n_size, J)")
        if self.pi.shape[0] != N_ENV or self.pi.shape[1] != self.size_edges_pix.size:
            raise ValueError(f"kernel shape {self.pi.shape} does not match {N_ENV} environments and "
                             f"{self.size_edges_pix.size} size classes")

    @classmethod
    def gaussian(cls, size_edges_pix: tuple[float, ...] = (0.0, 8.0, 16.0)) -> ErrorKernel:
        """Unit Gaussian in every cell (pure correlated aperture noise)."""
        b = len(size_edges_pix)
        return cls(np.ones((N_ENV, b, 1)), np.zeros((N_ENV, b, 1)), np.ones((N_ENV, b, 1)), np.array(size_edges_pix))

    def with_gaussian_moments(self, envs: tuple[int, ...]) -> ErrorKernel:
        """Replace the mixture of the given environment classes by one Gaussian with its mean and sd (K5m).

        The first component gets weight 1, the mixture mean and the mixture sd; the others weight 0.
        Idempotent: a cell that is already a single Gaussian is unchanged.
        """
        pi, mu, s = self.pi.copy(), self.mu.copy(), self.s.copy()
        for e in envs:
            m = (self.pi[e] * self.mu[e]).sum(-1)
            sd = np.sqrt((self.pi[e] * (self.s[e] ** 2 + self.mu[e] ** 2)).sum(-1) - m**2)
            pi[e], mu[e], s[e] = 0.0, 0.0, 1.0
            pi[e, :, 0], mu[e, :, 0], s[e, :, 0] = 1.0, m, sd
        return ErrorKernel(pi, mu, s, self.size_edges_pix.copy())

    def for_rows(self, r_kron: np.ndarray, env: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mixture parameters (N, J) of each row's cell."""
        edges = np.append(self.size_edges_pix, np.inf)
        b = np.clip(np.searchsorted(edges, np.asarray(r_kron, float), side="right") - 1, 0, self.pi.shape[1] - 1)
        e = np.clip(np.asarray(env, int), 0, self.pi.shape[0] - 1)
        return self.pi[e, b], self.mu[e, b], self.s[e, b]

    def to_dict(self) -> dict:
        return {"size_edges_pix": self.size_edges_pix.tolist(), "pi": self.pi.tolist(), "mu": self.mu.tolist(),
                "s": self.s.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> ErrorKernel:
        return cls(np.array(d["pi"]), np.array(d["mu"]), np.array(d["s"]), np.array(d["size_edges_pix"], float))

    @classmethod
    def from_legacy_json(cls, path: str | Path) -> ErrorKernel:
        """Read a kernel file in the study format (size edges stored as strings including 'inf')."""
        d = json.loads(Path(path).read_text())
        edges = np.array([float(x) for x in d["size_edges_pix"]])
        if not np.isinf(edges[-1]):
            raise ValueError(f"{path}: expected the last size edge to be inf")
        return cls(np.array(d["pi"]), np.array(d["mu"]), np.array(d["s"]), edges[:-1])

    @classmethod
    def load(cls, path: str | Path) -> ErrorKernel:
        """Read a kernel file in abckron format (`to_dict`) or the study format (last edge 'inf')."""
        d = json.loads(Path(path).read_text())
        if str(d["size_edges_pix"][-1]) == "inf":
            return cls.from_legacy_json(path)
        return cls.from_dict(d)

    def tail_probability(self, t: float) -> np.ndarray:
        """P(w > t) of every (environment, size) cell under the mixture, shape (N_ENV, n_size)."""
        from scipy.special import ndtr
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (t - self.mu) / self.s
        return np.sum(np.where(self.pi > 0, self.pi * ndtr(-z), 0.0), axis=-1)


# kernel fit (study `eb.fit_kernel`): EM start per cell, residual clip and width floor
KERNEL_INIT = {"pi": (0.7, 0.2, 0.1), "mu": (0.0, 1.5, 5.0), "s": (1.0, 2.0, 8.0)}
KERNEL_CLIP = (-50.0, 200.0)
KERNEL_SIGMA_FLOOR = 0.5


def size_class(r_kron: np.ndarray, size_edges_pix: np.ndarray) -> np.ndarray:
    """Kron-size class of each row (lower edges `size_edges_pix`, the last class open)."""
    edges = np.append(np.asarray(size_edges_pix, float), np.inf)
    return np.clip(np.searchsorted(edges, np.asarray(r_kron, float), side="right") - 1, 0, edges.size - 2)


def conditional_residual(d: EBData, u_model: np.ndarray, v_model: np.ndarray) -> np.ndarray:
    """Noise-unit Kron residual w = ((v - v_model) - b (u - u_model)) / k0 against noiseless-model totals.

    b = rho sv / su and k0 = sv sqrt(1 - rho^2) with rho clipped as in the likelihood (study
    `eb.conditional_residual`).
    """
    rho = np.clip(d.rho, -CONSTANTS.rho_clip, CONSTANTS.rho_clip)
    k0 = d.sv * np.sqrt(1 - rho**2)
    return ((d.v - v_model) - rho * d.sv / d.su * (d.u - u_model)) / k0


def fit_kernel(w: np.ndarray, r_kron: np.ndarray, env: np.ndarray, size_edges_pix: tuple[float, ...] | np.ndarray,
               n_comp: int = 3, n_iter: int = 500, min_n: int = 100, info: dict[str, Any] | None = None
               ) -> ErrorKernel:
    """EM fit of a Gaussian mixture to conditional residuals w in each (environment, Kron-size) cell.

    Port of the study's `eb.fit_kernel`: a cell with fewer than `min_n` residuals is widened to the
    adjacent size classes of the same environment until it holds `min_n` (all sizes at most);
    residuals are clipped to KERNEL_CLIP, widths floored at KERNEL_SIGMA_FLOOR, components sorted by
    mean. The EM starts from the first `n_comp` components of KERNEL_INIT (renormalized). A cell that
    still holds fewer than `min_n` residuals after widening is fitted anyway and logged as a WARNING.

    Args:
        info: if given, filled with "cells" (env, size, n residuals fitted, widened, sparse) and
            "sparse_cells" (the cells below min_n after widening).

    Raises:
        ValueError: n_comp outside 1-3, or an environment class without any residual.
    """
    if not 1 <= n_comp <= len(KERNEL_INIT["pi"]):
        raise ValueError(f"n_comp must be 1-{len(KERNEL_INIT['pi'])}")
    edges = np.asarray(size_edges_pix, float)
    nb = edges.size
    w, env = np.asarray(w, float), np.asarray(env, int)
    zc = size_class(r_kron, edges)
    pi, mu, sd = (np.zeros((N_ENV, nb, n_comp)) for _ in range(3))
    p0 = np.array(KERNEL_INIT["pi"][:n_comp])
    p0 = p0 / p0.sum()
    m0, s0 = np.array(KERNEL_INIT["mu"][:n_comp]), np.array(KERNEL_INIT["s"][:n_comp])
    cells: list[dict[str, Any]] = []
    for e in range(N_ENV):
        for b in range(nb):
            for width in range(nb):
                sel = (env == e) & (np.abs(zc - b) <= width) & np.isfinite(w)
                if sel.sum() >= min_n:
                    break
            if not sel.any():
                raise ValueError(f"kernel fit: no residuals in environment class {e}")
            x = np.clip(w[sel], *KERNEL_CLIP)
            p, m, s = p0.copy(), m0.copy(), s0.copy()
            for _ in range(n_iter):
                r = p * np.exp(-0.5 * ((x[:, None] - m) / s) ** 2) / s
                r /= r.sum(1, keepdims=True)
                nk = r.sum(0) + 1e-9
                p = nk / nk.sum()
                m = (r * x[:, None]).sum(0) / nk
                s = np.sqrt(np.maximum((r * (x[:, None] - m) ** 2).sum(0) / nk, KERNEL_SIGMA_FLOOR**2))
            o = np.argsort(m)
            pi[e, b], mu[e, b], sd[e, b] = p[o], m[o], s[o]
            sparse = x.size < min_n
            cells.append({"env": e, "size": b, "n": int(x.size), "widened": width > 0, "sparse": sparse})
            log.log(logging.WARNING if sparse else logging.INFO,
                    "kernel env %d size %d (n=%d%s): pi %s mu %s s %s", e, b, x.size,
                    ", widened" if width > 0 else "", p[o].round(3), m[o].round(2), s[o].round(2))
    sparse_cells = [(c["env"], c["size"]) for c in cells if c["sparse"]]
    if sparse_cells:
        log.warning("kernel fit: %d of %d cells hold fewer than min_n = %d residuals even with all size classes of "
                    "their environment: %s; their mixtures rest on few injections (inject more G trials)",
                    len(sparse_cells), len(cells), min_n, sparse_cells)
    if info is not None:
        info.update(cells=cells, sparse_cells=sparse_cells)
    return ErrorKernel(pi, mu, sd, edges)


# ------------------------------------------------------------------------------------------------
# likelihood
# ------------------------------------------------------------------------------------------------
def log_likelihood(d: EBData, kernel: ErrorKernel, c_grid: np.ndarray, f_sys: tuple[float, float]
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-component log L (N, K, J) on the c grid, with E[s | c, j] and Var[s | c, j].

    Integrating s with a flat prior gives L_j(c) = N(v; alpha u + beta_j, gamma_j^2 + alpha^2 su_t^2)
    with alpha = c - b, beta_j = b u + mu_j k0, gamma_j^2 = s_j^2 k0^2 + (f_v v)^2,
    su_t^2 = su^2 + (f_u u)^2. Log-likelihoods include log(pi_j); components with pi_j = 0 give -inf.
    For a unit Gaussian kernel and f_sys = 0 this equals the bivariate-normal marginal of v - c u.
    """
    f_sys_u, f_sys_v = f_sys
    rho = np.clip(d.rho, -CONSTANTS.rho_clip, CONSTANTS.rho_clip)
    su_t2 = d.su**2 + (f_sys_u * d.u) ** 2
    bcoef = rho * d.sv / d.su
    k0 = d.sv * np.sqrt(1 - rho**2)
    pi, mu, sj = kernel.for_rows(d.r_kron, d.env)
    c = c_grid[None, :, None]
    alpha = c - bcoef[:, None, None]
    beta = (mu * k0[:, None])[:, None, :] + (bcoef * d.u)[:, None, None]
    gam2 = ((sj * k0[:, None]) ** 2 + ((f_sys_v * d.v) ** 2)[:, None])[:, None, :]
    u, v, su2 = d.u[:, None, None], d.v[:, None, None], su_t2[:, None, None]
    var = gam2 + alpha**2 * su2
    resid = v - alpha * u - beta
    with np.errstate(divide="ignore"):
        logpi = np.log(pi)
    logl = logpi[:, None, :] - 0.5 * np.log(var) - 0.5 * resid**2 / var
    prec = 1 / su2 + alpha**2 / gam2
    s_mean = (u / su2 + alpha * (v - beta) / gam2) / prec
    return logl, s_mean, 1 / prec


# ------------------------------------------------------------------------------------------------
# prior
# ------------------------------------------------------------------------------------------------
@dataclass
class EBPrior:
    """Nonparametric prior g(c | m, lg A) on the c grid at a grid of centers (each row sums to one).

    Attributes:
        c_grid: grid of c (K,).
        mag_centers, area_centers: cell centers (Nm,), (Na,).
        g: prior per cell (Nm, Na, K).
        kernel_mag, kernel_area: Gaussian cell-kernel widths (mag, dex).
        n_eff: effective number of catalog rows per cell, all rows (as in v2.1).
        n_eff_kron_used: the same from rows whose Kron measurement is used (B8); None if unknown.
        support_kron_used: absolute support per cell, the sum of the Gaussian cell weights (1 at the center) of the
            Kron-used rows, i.e. the number of rows effectively at the cell center (v08). n_eff is scale-free: a cell far
            from every row gets a large n_eff from distant rows of similar tiny weight. None in older model files.
        fit_info: diagnostics of the fit (duality gaps, start floor); not written to the model file.
    """

    c_grid: np.ndarray
    mag_centers: np.ndarray
    area_centers: np.ndarray
    g: np.ndarray
    kernel_mag: float
    kernel_area: float
    n_eff: np.ndarray
    n_eff_kron_used: np.ndarray | None = None
    support_kron_used: np.ndarray | None = None
    fit_info: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)   # not stored in files

    def at(self, mag: np.ndarray, lg_area: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of the prior at (mag, lg_area); returns (N, K)."""
        return _bilinear(self.mag_centers, self.area_centers, self.g, mag, lg_area)

    def coverage(self, mag: np.ndarray, lg_area: np.ndarray) -> np.ndarray:
        """Kron-used support (rows at the cell center) interpolated at (mag, lg_area); older model files: Kron-used n_eff."""
        cov = self.support_kron_used if self.support_kron_used is not None else self.n_eff_kron_used
        if cov is None:
            raise ValueError("this prior has no Kron-used support or n_eff")
        return _bilinear(self.mag_centers, self.area_centers, cov[:, :, None], mag, lg_area)[:, 0]

    def to_dict(self) -> dict:
        return {"c_grid": self.c_grid.tolist(), "mag_centers": self.mag_centers.tolist(),
                "area_centers": self.area_centers.tolist(), "g": self.g.tolist(), "kernel_mag": self.kernel_mag,
                "kernel_area": self.kernel_area, "n_eff": self.n_eff.tolist(),
                "n_eff_kron_used": None if self.n_eff_kron_used is None else self.n_eff_kron_used.tolist()} | \
            ({} if self.support_kron_used is None else {"support_kron_used": self.support_kron_used.tolist()})

    @classmethod
    def from_dict(cls, d: dict) -> EBPrior:
        nk, sk = d.get("n_eff_kron_used"), d.get("support_kron_used")
        return cls(np.array(d["c_grid"], float), np.array(d["mag_centers"], float), np.array(d["area_centers"], float),
                   np.array(d["g"], float), float(d["kernel_mag"]), float(d["kernel_area"]),
                   np.array(d["n_eff"], float),
                   None if nk is None else np.array(nk, float), None if sk is None else np.array(sk, float))


def _bilinear(cm: np.ndarray, ca: np.ndarray, g: np.ndarray, mag: np.ndarray, lg_area: np.ndarray) -> np.ndarray:
    def frac(x: np.ndarray, cen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip(x, cen[0], cen[-1])
        if cen.size == 1:
            return np.zeros(x.size, int), np.zeros(x.size)
        j = np.clip(np.searchsorted(cen, x) - 1, 0, cen.size - 2)
        return j, (x - cen[j]) / (cen[j + 1] - cen[j])

    mag = np.atleast_1d(np.asarray(mag, float))
    jm, fm = frac(mag, cm)
    ja, fa = frac(np.atleast_1d(np.asarray(lg_area, float)), ca)
    jm1 = np.minimum(jm + 1, cm.size - 1)
    ja1 = np.minimum(ja + 1, ca.size - 1)
    fm, fa = fm[:, None], fa[:, None]
    return ((1 - fm) * (1 - fa) * g[jm, ja] + fm * (1 - fa) * g[jm1, ja]
            + (1 - fm) * fa * g[jm, ja1] + fm * fa * g[jm1, ja1])


def _gap(lw: np.ndarray, ww: np.ndarray, g: np.ndarray) -> float:
    """NPMLE duality gap max_c D(c) - 1 of g; it bounds the log-likelihood shortfall from the NPMLE."""
    return float((ww @ (lw / (lw @ g)[:, None])).max() - 1)


def _em(lw: np.ndarray, ww: np.ndarray, g: np.ndarray, n_iter: int, tol_gap: float) -> tuple[np.ndarray, int, float]:
    """NPMLE EM on fixed rows: lw (n, K) likelihoods, ww (n,) normalized weights, start g (K,).

    Returns g, iterations done and the duality gap of the returned g (computed once more after the last
    iteration; with tol_gap > 0 it also stops the iterations).
    """
    for it in range(n_iter):
        if tol_gap > 0:
            gap = _gap(lw, ww, g)
            if gap < tol_gap:
                return g, it, gap
        post = lw * g
        post /= post.sum(axis=1, keepdims=True)
        g = ww @ post
    return g, n_iter, _gap(lw, ww, g)


def _cell_weights(mag: np.ndarray, lg_area: np.ndarray, base: np.ndarray, m0: float, a0: float, kernel_mag: float,
                  kernel_area: float, use_area: bool) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian cell weights and the rows above the weight cut (as in v2.1)."""
    wm = base * np.exp(-0.5 * ((mag - m0) / kernel_mag) ** 2)
    w = wm * (np.exp(-0.5 * ((lg_area - a0) / kernel_area) ** 2) if use_area else 1.0)
    sel = w > CONSTANTS.em_weight_cut * max(w.max(), 1e-300)
    return w, sel


PRIOR_GAP_REPORT = 1e-3            # the prior fit reports the cells whose final duality gap exceeds this


def _n_eff(w: np.ndarray) -> float:
    s2 = np.sum(w**2)
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def _cut(w: np.ndarray) -> np.ndarray:
    """Rows above the weight cut (fraction em_weight_cut of the largest weight), as in v2.1."""
    return w > CONSTANTS.em_weight_cut * max(w.max(initial=0.0), 1e-300)


def fit_prior(d: EBData, kernel: ErrorKernel, c_grid: np.ndarray, f_sys: tuple[float, float],
              mag_centers: np.ndarray, area_centers: np.ndarray, kernel_mag: float = 0.4, kernel_area: float = 0.15,
              n_iter: int = 250, em_init: str = "uniform", exclude_flat: bool = False, tol_gap: float = 0.0,
              weights: np.ndarray | None = None, start_floor: float = 1e-12) -> EBPrior:
    """NPMLE of g(c | m, lg A) by EM with Gaussian cell weights in magnitude and log area.

    With em_init = "uniform", exclude_flat = False and tol_gap = 0 this is the v2.1 fit (study code
    `eb.fit_prior`). v3 (REVIEW B7): exclude_flat = True fits on the Kron-used rows only (the
    Kron-dropped rows have a flat likelihood, so they do not move the fixed point; the weight cut is
    taken among the Kron-used rows, as in the review's `v3_method.fit_prior_v3`);
    em_init = "mag_marginal" starts every (m, A) cell from the 1-D NPMLE g(c | m) of its magnitude
    row, so a cell without informative rows ends at g(c | m) instead of the uniform start. The start
    is floored at `start_floor` and renormalized: an EM start with exact zeros cannot move mass there
    and gives NaN cells when a row's likelihood lies only where the start is zero (the review
    implementation, which used no floor, has 37 such cells on MINERVA). tol_gap > 0 stops a cell once
    the duality gap is below it.

    Args:
        d: EB inputs of the real catalog.
        kernel, c_grid, f_sys: likelihood definition.
        mag_centers, area_centers: cell centers; a single area center disables the area axis.
        kernel_mag, kernel_area: Gaussian cell-kernel widths (mag, dex).
        n_iter: maximum EM iterations per cell.
        em_init: "uniform" or "mag_marginal".
        exclude_flat: fit on the Kron-used rows only.
        tol_gap: duality-gap stop (0: always n_iter iterations).
        weights: optional per-row weights.
        start_floor: floor of the magnitude-marginal start (0: no floor and no renormalization).

    Raises:
        ValueError: a fitted cell is not finite.
    """
    lik = row_likelihood(d, kernel, c_grid, f_sys)
    return fit_prior_lik(lik, d.mag, d.lg_area, d.kron_used, c_grid, mag_centers, area_centers, kernel_mag, kernel_area,
                         n_iter, em_init, exclude_flat, tol_gap, weights, start_floor)


def row_likelihood(d: EBData, kernel: ErrorKernel, c_grid: np.ndarray, f_sys: tuple[float, float]) -> np.ndarray:
    """Per-row likelihood on the c grid (N, K), each row scaled by its own maximum (the EM is invariant to that)."""
    logl3, _, _ = log_likelihood(d, kernel, c_grid, f_sys)
    mx = logl3.max(axis=(1, 2), keepdims=True)
    return np.exp(logl3 - mx).sum(axis=2)


def fit_prior_lik(lik: np.ndarray, mag: np.ndarray, lg_area: np.ndarray, kron_used: np.ndarray, c_grid: np.ndarray,
                  mag_centers: np.ndarray, area_centers: np.ndarray, kernel_mag: float = 0.4,
                  kernel_area: float = 0.15, n_iter: int = 250, em_init: str = "uniform", exclude_flat: bool = False,
                  tol_gap: float = 0.0, weights: np.ndarray | None = None, start_floor: float = 1e-12) -> EBPrior:
    """The cell EM of `fit_prior` on precomputed row likelihoods `lik` (N, K) and the rows' m, lg A, Kron use."""
    if em_init not in ("uniform", "mag_marginal"):
        raise ValueError(f"unknown em_init {em_init!r}")
    t0 = time.time()
    mag_centers, area_centers = np.asarray(mag_centers, float), np.asarray(area_centers, float)
    use_area = area_centers.size > 1
    n = lik.shape[0]
    base = np.ones(n) if weights is None else np.asarray(weights, float)
    lga = np.asarray(lg_area, float) if use_area else np.zeros(n)
    ku = np.asarray(kron_used, bool)
    em_rows = ku if exclude_flat else np.ones(n, bool)
    lik_e = lik[em_rows]
    k = c_grid.size
    uniform = np.full(k, 1.0 / k)
    g_all = np.zeros((mag_centers.size, area_centers.size, k))
    neff = np.zeros((mag_centers.size, area_centers.size))
    neff_ku = np.zeros_like(neff)
    support = np.zeros_like(neff)
    gaps, n_start_only = [], 0
    for i, m0 in enumerate(mag_centers):
        start = uniform
        if em_init == "mag_marginal":
            wm, _ = _cell_weights(mag, lga, base, m0, 0.0, kernel_mag, kernel_area, False)
            wm = wm[em_rows]
            selm = _cut(wm)
            if wm[selm].sum() > 0:
                gm, _, _ = _em(lik_e[selm], wm[selm] / wm[selm].sum(), uniform, n_iter, tol_gap)
                start = gm
                if start_floor > 0:
                    start = np.maximum(gm, start_floor)
                    start = start / start.sum()
        for j, a0 in enumerate(area_centers):
            w, sel = _cell_weights(mag, lga, base, m0, a0, kernel_mag, kernel_area, use_area)
            if w[sel].sum() > 0:
                neff[i, j] = 1.0 / np.sum((w[sel] / w[sel].sum()) ** 2)
                # B8: Kron-used rows above the weight cut of all rows. Deliberately not the cut among the Kron-used
                # rows that the v3 EM uses: n_eff is scale-free, so with that cut Kron-used rows many kernel widths
                # away would count fully in a cell dominated by Kron-dropped rows (docs/method.md Section 6).
                neff_ku[i, j] = _n_eff(w[sel & ku])
            support[i, j] = float(np.sum(w[ku]))
            we = w[em_rows]
            sele = _cut(we) if exclude_flat else sel
            if we[sele].sum() <= 0:
                g_all[i, j] = start
                n_start_only += int(w[sel].sum() > 0)
                continue
            g, _, gap = _em(lik_e[sele], we[sele] / we[sele].sum(), start, n_iter, tol_gap)
            g_all[i, j] = g
            gaps.append(gap)
    bad = ~np.isfinite(g_all).all(axis=2)
    if bad.any():
        raise ValueError(f"prior fit: {int(bad.sum())} cells are not finite, e.g. (m, lg A) = "
                         f"{[(mag_centers[a], area_centers[b]) for a, b in np.argwhere(bad)[:5]]}")
    log.info("prior fit: %d x %d cells, %d rows (%d Kron used), em_init %s, exclude_flat %s, %.1f s; "
             "cells without informative rows: %d", mag_centers.size, area_centers.size, n, int(ku.sum()),
             em_init, exclude_flat, time.time() - t0, n_start_only)
    gaps = np.array(gaps)
    info: dict[str, Any] = {"n_iter": n_iter, "tol_gap": tol_gap, "start_floor": start_floor,
                            "cells_fitted": int(gaps.size), "cells_start_only": n_start_only}
    if gaps.size:
        info |= {"gap_median": float(np.median(gaps)), "gap_max": float(np.max(gaps)),
                 "cells_gap_above_1e-3": int(np.sum(gaps > PRIOR_GAP_REPORT))}
        log.info("prior fit: final duality gap median %.2e, max %.2e; %d of %d cells above %.0e (tol_gap %g)",
                 info["gap_median"], info["gap_max"], info["cells_gap_above_1e-3"], gaps.size, PRIOR_GAP_REPORT,
                 tol_gap)
    return EBPrior(c_grid.copy(), mag_centers, area_centers, g_all, float(kernel_mag), float(kernel_area), neff,
                   neff_ku, support, info)


def kron_used_support(d: EBData, prior: EBPrior, weights: np.ndarray | None = None) -> np.ndarray:
    """Absolute Kron-used support per prior cell: the sum of the Gaussian cell weights (1 at the center) of the
    Kron-used rows of `d`, the number of rows effectively at the cell center (v08; see EBPrior.support_kron_used)."""
    ku = np.asarray(d.kron_used, bool)
    base = (np.ones(d.u.size) if weights is None else np.asarray(weights, float))[ku]
    wm = np.exp(-0.5 * ((d.mag[ku][None, :] - prior.mag_centers[:, None]) / prior.kernel_mag) ** 2) * base[None, :]
    if prior.area_centers.size > 1:
        wa = np.exp(-0.5 * ((d.lg_area[ku][None, :] - prior.area_centers[:, None]) / prior.kernel_area) ** 2)
        return wm @ wa.T
    return wm.sum(1, keepdims=True)


def kron_used_n_eff(d: EBData, prior: EBPrior, weights: np.ndarray | None = None) -> np.ndarray:
    """Kron-used n_eff per prior cell for catalog inputs `d`, with the cell weights of `fit_prior` (B8)."""
    use_area = prior.area_centers.size > 1
    base = np.ones(d.u.size) if weights is None else np.asarray(weights, float)
    lga = d.lg_area if use_area else np.zeros(d.u.size)
    ku = np.asarray(d.kron_used, bool)
    out = np.zeros(prior.g.shape[:2])
    for i, m0 in enumerate(prior.mag_centers):
        for j, a0 in enumerate(prior.area_centers):
            w, sel = _cell_weights(d.mag, lga, base, m0, a0, prior.kernel_mag, prior.kernel_area, use_area)
            out[i, j] = _n_eff(w[sel & ku])
    return out


# ------------------------------------------------------------------------------------------------
# posterior
# ------------------------------------------------------------------------------------------------
def error_class(d: EBData) -> np.ndarray:
    """Class of the error inflation f_err: env (0, 1, 2) if the Kron measurement is used, else 3."""
    return np.where(np.asarray(d.kron_used, bool), d.env, 3)


def posterior(d: EBData, prior: EBPrior, kernel: ErrorKernel, f_sys: tuple[float, float],
              f_err: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Posterior mean and standard deviation of T = c s, and posterior mean and quantiles of c.

    total_err is the posterior standard deviation times f_err of the row's error class
    (`error_class`); f_err = None means no inflation.
    """
    c_grid = prior.c_grid
    logl, s_mean, s_var = log_likelihood(d, kernel, c_grid, f_sys)
    lp = logl + np.log(np.clip(prior.at(d.mag, d.lg_area), CONSTANTS.prior_floor, None))[:, :, None]
    p = np.exp(lp - lp.max(axis=(1, 2), keepdims=True))
    p /= p.sum(axis=(1, 2), keepdims=True)
    cg = c_grid[None, :, None]
    t_k = cg * s_mean
    mean = np.sum(p * t_k, axis=(1, 2))
    var = np.sum(p * (cg**2 * s_var + t_k**2), axis=(1, 2)) - mean**2
    pc = p.sum(axis=2)
    cdf = np.cumsum(pc, 1)
    err = np.sqrt(np.maximum(var, 0))
    if f_err is not None:
        err = np.asarray(f_err, float)[error_class(d)] * err
    ok = np.isfinite(pc).all(axis=1)          # rows with non-finite inputs: NaN quantiles, not the lowest grid value

    def quantile(q: float) -> np.ndarray:
        return np.where(ok, c_grid[np.argmax(cdf >= q, axis=1)], np.nan)

    return {"total": mean, "total_err": err, "c_mean": pc @ c_grid, "c_16": quantile(0.16), "c_50": quantile(0.5),
            "c_84": quantile(0.84)}


# ------------------------------------------------------------------------------------------------
# model file
# ------------------------------------------------------------------------------------------------
def provenance_base() -> dict[str, Any]:
    """Code versions and date for a product's provenance record (git state as in the MANIFEST files)."""
    import astropy
    import scipy
    import sep

    from abckron import __version__
    from abckron.rundir import git_commit
    return {"abckron": __version__, "abckron_git": git_commit(), "numpy": np.__version__, "scipy": scipy.__version__,
            "astropy": astropy.__version__, "sep": sep.__version__,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}


@dataclass
class EBModel:
    """Everything `apply` needs, in one JSON file (format ebkron.EBModel/2, a file-format name kept from the package's first name).

    Attributes:
        config: the configuration the model was built with (may contain "calibrate" placeholders).
        growth, noise, kernel, prior: calibration products; `kernel` is the kernel actually used
            (K5m cells already converted), and the prior was fitted with it.
        zeta_k_crit, beta: numeric values of the environment cut and the depth exponent.
        f_err: error inflation per class (env 0, env 1, env 2 with Kron used, Kron dropped).
        provenance: source files, checksums, code versions, notes.
        lookup: v4 injection lookup (`abckron.lookup.LookupTable`), used when `[method] estimator = "lookup"`.
    """

    config: Config
    growth: GrowthCurve
    noise: NoiseModel
    kernel: ErrorKernel
    prior: EBPrior
    zeta_k_crit: float
    beta: float
    f_err: np.ndarray
    provenance: dict[str, Any] = field(default_factory=dict)
    lookup: Any = None

    @property
    def f_sys(self) -> tuple[float, float]:
        return self.config.method.f_sys

    @classmethod
    def build(cls, cfg: Config, growth: GrowthCurve, noise: NoiseModel, kernel: ErrorKernel, prior: EBPrior,
              zeta_k_crit: float | None = None, beta: float | None = None, f_err: np.ndarray | None = None,
              provenance: dict[str, Any] | None = None) -> EBModel:
        """Assemble a model and check it against the configuration.

        Numeric config values win; a value passed here must then agree with them. A "calibrate"
        placeholder needs the value passed here. The kernel cells marked "gaussian_moments" are
        converted (K5m); the prior must already be fitted with that kernel.

        Raises:
            ValueError: inconsistent grid, kernel edges, constants or missing values.
        """
        zeta, b = resolve_calibrated(cfg, zeta_k_crit, beta)
        inf = cfg.errors.inflation
        if inf == "none":
            fe = np.ones(N_ERR_CLASSES) if f_err is None else np.asarray(f_err, float)
            if not np.array_equal(fe, np.ones(N_ERR_CLASSES)):
                raise ValueError("errors.inflation = 'none' but f_err given")
        elif inf == "calibrate":
            if f_err is None:
                raise ValueError("errors.inflation = 'calibrate' needs f_err")
            fe = np.asarray(f_err, float)
        else:
            fe = np.asarray(inf, float)
            if f_err is not None and not np.array_equal(fe, np.asarray(f_err, float)):
                raise ValueError("f_err differs from errors.inflation")
        if fe.shape != (N_ERR_CLASSES,):
            raise ValueError(f"f_err needs {N_ERR_CLASSES} values")
        if not np.array_equal(kernel.size_edges_pix, np.asarray(cfg.kernel.size_edges_pix, float)):
            raise ValueError(f"kernel size edges {kernel.size_edges_pix} differ from the config "
                             f"{cfg.kernel.size_edges_pix}")
        _check_prior_grid(prior, cfg)
        if prior.n_eff_kron_used is None:
            raise ValueError("the prior needs n_eff_kron_used (compute it with kron_used_n_eff)")
        used = kernel.with_gaussian_moments(cfg.kernel.cells.moment_envs())
        prov = provenance_base() | (provenance or {})
        return cls(cfg, growth, noise, used, prior, float(zeta), float(b), fe, prov)

    # --- apply -----------------------------------------------------------------------------------
    def inputs(self, table: Any) -> tuple[EBData, InputFlags]:
        """EB inputs and flags of a measured table under this model."""
        return build_inputs(table, self.config, self.growth, self.noise, self.zeta_k_crit, self.beta)

    def apply(self, table: Any, chunk_rows: int = 4096) -> Table:
        """Totals, errors, c posterior and flags for every row of a measured table (row-independent).

        Raises:
            ValueError: the table carries metadata of another noise model (`noise.check_table_noise`).
        """
        check_table_noise(table, self.noise, "the measured table")
        check_measurement_meta(getattr(table, "meta", None), self.config, "the measured table")
        d, fl = self.inputs(table)
        if self.config.method.estimator == "lookup":
            return self._apply_lookup(table, d, fl)
        n = len(d)
        keys = ("total", "total_err", "c_mean", "c_16", "c_50", "c_84")
        res = {k: np.empty(n) for k in keys}
        for a in range(0, n, chunk_rows):
            sl = slice(a, min(a + chunk_rows, n))
            post = posterior(d.take(sl), self.prior, self.kernel, self.f_sys, self.f_err)
            for k in keys:
                res[k][sl] = post[k]
        cov = self.prior.coverage(d.mag, d.lg_area)
        out = Table()
        for k in keys:
            out[k] = res[k]
        out["u"], out["su"], out["m_u"], out["lg_area"] = d.u, d.su, d.mag, d.lg_area
        out["aper_idx"], out["env"] = d.aper_idx, d.env
        out["flag_kron_dropped"] = ~np.asarray(d.kron_used, bool)
        out["flag_crowded"], out["flag_halo"], out["zown_u"] = fl.flag_crowded, fl.flag_halo, fl.zown_u
        out["flag_kron_masked"], out["flag_depth"] = fl.flag_kron_masked, fl.flag_depth
        out["prior_n_eff"] = cov
        out["flag_prior_sparse"] = ~(cov >= self.config.flags.prior_sparse_n_eff)
        for k in ("total", "total_err", "u", "su"):
            out[k].unit = kron_unit(self.config)
        out["m_u"].unit = "mag"
        out.meta.update({"ABCKRON": _version(), "MODELSHA": self.sha256()[:16], "CFGSHA": self.config.sha256()[:16],
                         "METHOD": self.config.field.method_version, "FIELD": self.config.field.name})
        nbad = int(np.sum(~np.isfinite(res["total"])))
        if nbad:
            log.warning("%d of %d rows have a non-finite total (non-finite u, su or depth)", nbad, n)
        return out

    def _apply_lookup(self, table: Any, d: EBData, fl: InputFlags) -> Table:
        """v4 output: total, total_err, c_16 / c_50 / c_84, u, su and the two flags that matter (sparse
        training neighborhood, depth below the input check)."""
        if self.lookup is None:
            raise ValueError('[method] estimator = "lookup" but the model has no lookup table (recalibrate)')
        from abckron.lookup import features
        f = features(table, d, fl, self.config, self.growth, self.noise, self.zeta_k_crit)
        q = 10 ** self.lookup.predict(f)
        out = Table()
        with np.errstate(invalid="ignore"):
            out["total"] = d.u * q[:, 1]
            out["total_err"] = np.abs(d.u) * np.hypot((q[:, 2] - q[:, 0]) / 2, self.f_sys[0] * q[:, 1])
        out["c_16"], out["c_50"], out["c_84"] = q[:, 0], q[:, 1], q[:, 2]
        out["u"], out["su"] = d.u, d.su
        out["flag_lookup_sparse"] = self.lookup.last_reach / self.lookup.reach_p99 > self.config.lookup.sparse_reach
        out["flag_depth"] = fl.flag_depth
        for k in ("total", "total_err", "u", "su"):
            out[k].unit = kron_unit(self.config)
        out.meta.update({"ABCKRON": _version(), "MODELSHA": self.sha256()[:16], "CFGSHA": self.config.sha256()[:16],
                         "METHOD": self.config.field.method_version, "FIELD": self.config.field.name})
        nbad = int(np.sum(~np.isfinite(out["total"])))
        if nbad:
            log.warning("%d of %d rows have a non-finite total (non-finite u, su or depth)", nbad, len(out))
        return out

    # --- file ------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = {"format": MODEL_FORMAT if self.lookup is None else MODEL_FORMAT_LOOKUP, "constants": CONSTANTS.to_dict(),
             "config": self.config.to_dict(), "config_sha256": self.config.sha256(), "zeta_k_crit": self.zeta_k_crit,
             "beta": self.beta, "f_err": self.f_err.tolist(), "growth": self.growth.to_dict(),
             "noise": self.noise.to_dict(), "kernel": self.kernel.to_dict(), "prior": self.prior.to_dict(),
             "provenance": self.provenance}
        if self.lookup is not None:
            d["lookup"] = self.lookup.to_dict()
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def sha256(self) -> str:
        """SHA-256 of the model file content (`to_json`)."""
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def save(self, path: str | Path, overwrite: bool = False) -> Path:
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; refusing to overwrite")
        path.write_text(self.to_json())
        log.info("wrote %s (sha256 %s)", path, self.sha256()[:16])
        return path

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EBModel:
        if d.get("format") not in (MODEL_FORMAT, MODEL_FORMAT_LOOKUP):
            raise ValueError(f"not an {MODEL_FORMAT} or {MODEL_FORMAT_LOOKUP} file (format {d.get('format')!r})")
        if (d["format"] == MODEL_FORMAT_LOOKUP) != ("lookup" in d):
            raise ValueError(f"{MODEL_FORMAT_LOOKUP} files and only they carry a lookup table")
        if d["constants"] != CONSTANTS.to_dict():
            here = CONSTANTS.to_dict()
            diff = {k: (v, here.get(k)) for k, v in d["constants"].items() if here.get(k) != v}
            raise ValueError(f"model constants differ from this code: {diff}")
        prior = EBPrior.from_dict(d["prior"])
        if not np.allclose(prior.c_grid, default_c_grid(), rtol=1e-12, atol=0):
            raise ValueError("model c grid differs from the method's c grid")
        cfg = config_from_dict(d["config"])
        if d["config_sha256"] not in (cfg.sha256(), cfg.sha256(include_paths=True)):   # full hash: older files
            raise ValueError("stored config does not match its sha256")
        lookup = None
        if "lookup" in d:
            from abckron.lookup import LookupTable
            lookup = LookupTable.from_dict(d["lookup"])
        return cls(cfg, GrowthCurve.from_dict(d["growth"]), NoiseModel.from_dict(d["noise"]),
                   ErrorKernel.from_dict(d["kernel"]), prior, float(d["zeta_k_crit"]), float(d["beta"]),
                   np.array(d["f_err"], float), d.get("provenance", {}), lookup)

    @classmethod
    def load(cls, path: str | Path) -> EBModel:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> str:
        """Human-readable description for `abckron info`."""
        c, p, kern = self.config, self.prior, self.kernel
        m = c.method
        lines = [f"format {MODEL_FORMAT}; model sha256 {self.sha256()}",
                 f"field {c.field.name}; method {c.field.method_version}; config sha256 {c.sha256()}",
                 f"pixel scale {c.field.pixel_scale_arcsec} arcsec; zero point {c.field.zeropoint_ab}; apertures "
                 f"{list(c.photometry.aperture_diameters_arcsec)} arcsec; EE norm {self.growth.norm:.5f}",
                 f"method: nofill {m.nofill}; Kron floor {m.kron_floor_pix} px; reference aperture cap index "
                 f"{m.max_aper_idx}; switch below u/su {m.switch_max_snr} on {list(m.crowd_rules)}; zeta_k_crit "
                 f"{self.zeta_k_crit:.4f}; halo crit {m.halo_crit} (u from {m.halo_u}, cap index {m.halo_cap_idx}); "
                 f"F_SYS {list(m.f_sys)}; depth floor {m.depth_floor}",
                 f"prior: {p.mag_centers.size} x {p.area_centers.size} cells, m {p.mag_centers[0]}-"
                 f"{p.mag_centers[-1]}, "
                 f"lg A {p.area_centers[0]}-{p.area_centers[-1]}; area {c.prior.area} (beta {self.beta}); "
                 f"em_init {c.prior.em_init}; cells with Kron-used n_eff < {c.flags.prior_sparse_n_eff}: "
                 f"{int(np.sum(p.n_eff_kron_used < c.flags.prior_sparse_n_eff))}",
                 f"kernel: {kern.pi.shape[2]} components x {kern.pi.shape[1]} size classes (edges "
                 f"{kern.size_edges_pix.tolist()} px); cells {c.kernel.cells}",
                 f"f_err {self._f_err_text()}",
                 f"estimator {m.estimator}" + ("" if self.lookup is None else
                                               f"; lookup: {self.lookup.y.size} R injections, k {self.lookup.k}, "
                                               f"features {list(self.lookup.names)}, local-linear "
                                               f"{self.lookup.local_linear}"),
                 "provenance:"]
        lines += [f"  {k}: {v}" for k, v in self.provenance.items()]
        return "\n".join(lines)

    def _f_err_text(self) -> str:
        """f_err per class, the classes that kept 1 for lack of R injections marked."""
        fallback = set(self.provenance.get("calibration", {}).get("f_err_fallback", []))
        names = ("env0", "env1", "env2", "dropped")
        return ", ".join(f"{n} {v:.3f}" + (" (fallback: too few R injections)" if n in fallback else "")
                         for n, v in zip(names, self.f_err, strict=True))


def _version() -> str:
    from abckron import __version__
    return __version__


def resolve_calibrated(cfg: Config, zeta_k_crit: float | None = None, beta: float | None = None
                       ) -> tuple[float, float]:
    """Numeric zeta_k_crit and beta: the configured number, or the given value for "calibrate"."""
    zeta = _resolve("method.zeta_k_crit", cfg.method.zeta_k_crit, zeta_k_crit)
    if cfg.prior.area == "iso":
        if beta not in (None, 0.0):
            raise ValueError("beta must be 0 for area = 'iso'")
        return zeta, 0.0
    return zeta, _resolve("prior.beta", cfg.prior.beta, beta)


def _resolve(name: str, cfg_value: float | str, given: float | None) -> float:
    if isinstance(cfg_value, str):
        if given is None:
            raise ValueError(f"{name} = 'calibrate' needs a calibrated value")
        return float(given)
    if given is not None and float(given) != cfg_value:
        raise ValueError(f"{name}: given {given} differs from the configured {cfg_value}")
    return float(cfg_value)


def _check_prior_grid(prior: EBPrior, cfg: Config) -> None:
    """The prior's centers and widths equal the config (a center grid set to "auto" is not compared)."""
    pc = cfg.prior
    checks = {"kernel_mag": (prior.kernel_mag, pc.kernel_mag), "kernel_area": (prior.kernel_area, pc.kernel_area_dex)}
    if not isinstance(pc.mag_centers, str):
        checks["mag_centers"] = (prior.mag_centers, pc.mag_centers.values())
    if not isinstance(pc.area_centers_log10pix, str):
        checks["area_centers"] = (prior.area_centers, pc.area_centers_log10pix.values())
    for k, (a, b) in checks.items():
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-9):
            raise ValueError(f"prior {k} {a.tolist()} differs from the config {b.tolist()}")
    if not np.allclose(prior.c_grid, default_c_grid(), rtol=1e-12, atol=0):
        raise ValueError("prior c grid differs from the method's c grid")


def apply(table: Any, model: EBModel, chunk_rows: int = 4096) -> Table:
    """EB-Kron totals for a measured table: `model.apply(table)`."""
    return model.apply(table, chunk_rows=chunk_rows)


def load_model(path: str | Path) -> EBModel:
    """Load a calibrated model file (ABC-Kron, or EB-Kron with `[method] estimator = "eb"`)."""
    return EBModel.load(path)
