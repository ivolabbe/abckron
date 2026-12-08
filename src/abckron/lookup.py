"""Injection lookup: ABC-Kron v4 totals (estimator "lookup").

total = u * c, with log10 c the weighted median of log10(true total / u) over the k R injections nearest to the source
in standardized measured features (magnitude, S/N, Kron-to-aperture ratio and continuous crowding measures). The R
injections carry closure weights that make them a sample of the field's real population, so the neighbors' weighted
distribution of true / u estimates the posterior of c given the features: an empirical-Bayes estimate whose prior is
the closure-weighted injection population. Eddington boosting, missing light and neighbor light are learned against
the truth; no crowding classes, Kron-free switch or halo rule enter. Errors: the 16th and 84th weighted percentiles
of the neighbors' c, with the systematic floor f_sys[0] in quadrature.

Optional local-linear correction: within each neighborhood, a weighted least-squares slope of log10 c on the
features removes the first-order offset between the neighbors and the source before the median is taken.
"""
from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from abckron.config import LOOKUP_FEATURES as FEATURES  # noqa: F401  (the names `features` returns)
from abckron.config import Config
from abckron.inputs import EBData, InputFlags, build_inputs

log = logging.getLogger(__name__)
RIDGE = 1e-3            # local-linear fit: ridge on each slope, relative to its weighted spread in the neighborhood
CHUNK = 5000


def features(table: Any, d: EBData, fl: InputFlags, cfg: Config, growth: Any, noise: Any, zeta_k_crit: float
             ) -> dict[str, np.ndarray]:
    """Measured features of every row (finite: missing values take a neutral fill).

    m_u: magnitude of u; lsn: log10 S/N of u; lc: log10 of the Kron total (Kron kept on every row) over u;
    zeta: arcsinh zeta_K; mfrac: Kron masked fraction; ldseg: log10 distance to the nearest other segment (px);
    zown: arcsinh of the own-segment dipole over u; conc: log10 f(D) / f(conc_factor x D), `cfg.conc_columns`
    ([photometry] conc_diameter_arcsec, conc_factor; methods before v4.1: the first and third apertures).
    """
    from abckron.calibrate import kernel_config
    raw = build_inputs(table, kernel_config(cfg), growth, noise, zeta_k_crit, 0.0)[0]
    from abckron.measure import conc_columns
    c_in, c_out = conc_columns(cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log10(np.where((raw.v > 0) & (d.u > 0), raw.v / d.u, 0.1))
        lsn = np.log10(np.clip(d.u / d.su, 0.1, None))
        conc = np.log10(np.asarray(table[c_in], float) / np.asarray(table[c_out], float))
    out = {"m_u": np.nan_to_num(d.mag, nan=35.0), "lsn": np.nan_to_num(lsn, nan=-1.0),
            "lc": np.clip(np.nan_to_num(lc, nan=-1.0), -1, 1.5),
            "zeta": np.arcsinh(np.nan_to_num(d.zeta, nan=0.0)),
            "mfrac": np.clip(np.nan_to_num(np.asarray(table["kron_area_masked_frac"], float)), 0, 0.8),
            "ldseg": np.log10(np.clip(np.nan_to_num(np.asarray(table["d_seg"], float), nan=40.0), 0.5, 60)),
            "zown": np.arcsinh(np.nan_to_num(fl.zown_u, nan=0.0)),
            "conc": np.clip(np.nan_to_num(conc, nan=-0.5), -1.5, 0.3)}
    return out


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()


def _unb64(s: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), np.float32).reshape(shape).astype(np.float64)


@dataclass
class LookupTable:
    """Training injections of the lookup estimator.

    Attributes:
        names: feature names (columns of x).
        x: (n, d) features; y: log10(true total / u); w: closure weights.
        scale: per-feature scale (robust sigma of the training features); distances use x / scale.
        k: neighbors; local_linear: local-linear correction on.
    """

    names: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    scale: np.ndarray
    k: int
    local_linear: bool

    def __post_init__(self) -> None:
        self._tree = cKDTree(self.x / self.scale)

    @classmethod
    def fit(cls, f: dict[str, np.ndarray], y: np.ndarray, w: np.ndarray, names: tuple[str, ...], k: int,
            local_linear: bool) -> LookupTable:
        missing = [n for n in names if n not in f]
        if missing:
            raise KeyError(f"lookup features {missing} not available")
        x = np.stack([f[n] for n in names], 1)
        ok = np.isfinite(y) & (w > 0) & np.all(np.isfinite(x), 1)
        if ok.sum() < k:
            raise ValueError(f"lookup: {int(ok.sum())} usable training injections, fewer than k = {k}")
        q75, q25 = np.percentile(x[ok], [75, 25], axis=0)
        scale = np.where(q75 > q25, (q75 - q25) / 1.349, 1.0)
        return cls(tuple(names), x[ok], y[ok], w[ok], scale, int(k), bool(local_linear))

    def predict(self, f: dict[str, np.ndarray], quantiles: tuple[float, ...] = (0.16, 0.5, 0.84)) -> np.ndarray:
        """Weighted quantiles of the neighbors' log10 c, shape (n, len(quantiles)); the distance of the k-th
        neighbor in scaled feature units is kept in `self.last_reach`."""
        missing = [n for n in self.names if n not in f]
        if missing:
            raise KeyError(f"lookup features {missing} not available")
        x = np.stack([f[n] for n in self.names], 1)
        out = np.full((len(x), len(quantiles)), np.nan)
        reach = np.full(len(x), np.nan)
        for a in range(0, len(x), CHUNK):
            xs = x[a:a + CHUNK] / self.scale
            dist, idx = self._tree.query(xs, k=self.k)
            yy, ww = self.y[idx], self.w[idx]
            if self.local_linear:
                dx = self.x[idx] / self.scale - xs[:, None, :]
                am = np.concatenate([np.ones(dx.shape[:2] + (1,)), dx], 2)
                aw = am * ww[..., None]
                gram = np.einsum("nki,nkj->nij", aw, am)
                diag = np.diagonal(gram, axis1=1, axis2=2).copy()
                diag[:, 0] = 0.0                       # no penalty on the intercept; slopes: relative to their spread
                lhs = gram + RIDGE * diag[:, :, None] * np.eye(am.shape[2])[None] + 1e-12 * np.eye(am.shape[2])[None]
                b = np.linalg.solve(lhs, np.einsum("nki,nk->ni", aw, yy)[..., None])[..., 0]
                yy = yy - np.einsum("nkj,nj->nk", dx, b[:, 1:])
            o = np.argsort(yy, axis=1)
            ys, ws = np.take_along_axis(yy, o, 1), np.take_along_axis(ww, o, 1)
            cw = np.cumsum(ws, axis=1) / ws.sum(1, keepdims=True)
            for j, q in enumerate(quantiles):
                out[a:a + CHUNK, j] = ys[np.arange(len(ys)), np.argmax(cw >= q, axis=1)]
            reach[a:a + CHUNK] = dist[:, -1]
        self.last_reach = reach
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"names": list(self.names), "n": int(self.y.size), "k": self.k, "local_linear": self.local_linear,
                "scale": self.scale.tolist(), "x": _b64(self.x), "y": _b64(self.y), "w": _b64(self.w),
                "reach_p99": float(self.reach_p99)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LookupTable:
        n, m = int(d["n"]), len(d["names"])
        t = cls(tuple(d["names"]), _unb64(d["x"], (n, m)), _unb64(d["y"], (n,)), _unb64(d["w"], (n,)),
                np.array(d["scale"], float), int(d["k"]), bool(d["local_linear"]))
        t.reach_p99 = float(d["reach_p99"])
        return t

    def set_reach_reference(self) -> None:
        """99th percentile of the k-th-neighbor distance of the training rows themselves (coverage reference)."""
        dist, _ = self._tree.query(self.x / self.scale, k=min(self.k + 1, self.y.size))
        self.reach_p99 = float(np.percentile(dist[:, -1], 99))
