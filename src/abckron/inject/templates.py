"""Real-galaxy template injections: design T, an option next to the Sersic designs G and R.

A template library holds real galaxies of one or more fields, cut from the detection and Kron images with every other
segment zeroed (`abckron templates`). A T trial takes a parent, dims it by a factor f, shrinks it by
s = f**(-size_slope) at fixed flux (cloning as Bouwens, Broadhurst & Silk 1998, so the dimmed galaxies follow a
size-luminosity relation r ~ L**size_slope), convolves it with the kernel that takes the equally shrunk parent PSF to
this field's PSF, turns it to one of 8 orientations (90-degree rotations and a flip, exact) and injects it like an R
trial. Truth: the parent's flux F(r) / EE(r) in a circle of r = max(truth_rk R_K, truth_min_pix), divided by f.

Design columns of a T trial: set "T", kind "template", n_sersic = template index, q = shrink factor s, pa =
orientation (0-7), re_arcsec = 0.4 R_K s (a size label for the classes only), mag_total = the truth.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sep
from astropy.io import fits
from astropy.table import Table
from onecat.inject.clone import matching_kernel, orient, orient_offset, shrink, shrunk_psf
from scipy.ndimage import binary_dilation
from scipy.signal import fftconvolve

from abckron.config import Config, TDesignConfig
from abckron.detect import detect, native

log = logging.getLogger(__name__)

ARRAYS = ("nat", "kron", "offset", "half", "total", "dx", "dy", "r_kron", "snr", "field_id", "cat_index")
FWHM_TOL = 1.02           # a parent is usable when its shrunk PSF is at most this much broader than the target's


# ------------------------------------------------------------------------------------------------
# pixel operations (orient, shrink and the PSF matching are onecat.inject.clone's)
# ------------------------------------------------------------------------------------------------
def fwhm_pix(psf: np.ndarray) -> float:
    """FWHM (pixels) from the area above half the peak."""
    p = np.asarray(psf, float)
    return float(2 * np.sqrt(np.sum(p > 0.5 * p.max()) / np.pi))


# ------------------------------------------------------------------------------------------------
# library
# ------------------------------------------------------------------------------------------------
@dataclass
class TemplateLibrary:
    """Cutouts (flattened, `offset` and `half` locate each) and per-template truth and geometry.

    Attributes:
        nat, kron: detection-image and Kron-image cutouts, float32, concatenated.
        offset, half: start of each cutout in nat/kron and its half size (cutout side 2 half + 1).
        total: parent truth F(r) / EE(r) (image units, nJy).
        dx, dy: centroid offset from the cutout center (pixels).
        r_kron, snr: parent R_K (pixels) and S/N of u.
        field_id, cat_index: parent field (index into `fields`) and row in that field's measured catalog.
        fields: field names; psf_native, psf_matched: their PSFs (n_fields, ny, nx).
        meta: selection settings and counts.
    """

    nat: np.ndarray
    kron: np.ndarray
    offset: np.ndarray
    half: np.ndarray
    total: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    r_kron: np.ndarray
    snr: np.ndarray
    field_id: np.ndarray
    cat_index: np.ndarray
    fields: list[str]
    psf_native: np.ndarray
    psf_matched: np.ndarray
    meta: dict[str, Any]

    def __len__(self) -> int:
        return self.total.size

    def cutout(self, i: int, key: str) -> np.ndarray:
        n = 2 * int(self.half[i]) + 1
        a = getattr(self, key)
        return np.asarray(a[self.offset[i]:self.offset[i] + n * n], np.float64).reshape(n, n)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=False)
        for k in ARRAYS + ("psf_native", "psf_matched"):
            np.save(out / f"{k}.npy", getattr(self, k))
        (out / "meta.json").write_text(json.dumps({"fields": self.fields} | self.meta, indent=1, default=float))
        return out

    @classmethod
    def load(cls, path: str | Path, mmap: bool = True) -> TemplateLibrary:
        p = Path(path)
        meta = json.loads((p / "meta.json").read_text())
        arrs = {k: np.load(p / f"{k}.npy", mmap_mode="r" if mmap and k in ("nat", "kron") else None)
                for k in ARRAYS + ("psf_native", "psf_matched")}
        return cls(**arrs, fields=list(meta.pop("fields")), meta=meta)

    def sha256(self) -> str:
        h = hashlib.sha256()
        for k in ("total", "dx", "dy", "half", "field_id", "cat_index"):
            h.update(np.ascontiguousarray(getattr(self, k)).tobytes())
        return h.hexdigest()


def select_parents(d: Any, fl: Any, r_kron: np.ndarray, t: TDesignConfig) -> np.ndarray:
    """Library parents: environment class <= env_max, Kron used, no halo flag, S/N of u >= snr_min, finite R_K
    <= r_kron_max_pix."""
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = d.u / d.su
    return ((d.env <= t.env_max) & d.kron_used & ~fl.flag_halo & (np.nan_to_num(snr) >= t.snr_min)
            & np.isfinite(r_kron) & (r_kron <= t.r_kron_max_pix))


def cutout_half(r_kron: np.ndarray, t: TDesignConfig) -> np.ndarray:
    """Cutout half size: 3 R_K (or the truth radius if larger) plus 8 pixels, at least 16."""
    r_t = np.maximum(t.truth_rk * r_kron, t.truth_min_pix)
    return np.maximum(np.ceil(np.maximum(3 * r_kron, r_t)).astype(int) + 8, 16)


def build_field(name: str, cfg: Config, model: Any, measured: Table, t: TDesignConfig, seed: int = 11
                ) -> dict[str, Any]:
    """Cutouts and truths of one field's parents (dict of per-template lists and the field's PSFs)."""
    from abckron.inject.run import stamp_detection_image
    from abckron.inputs import build_inputs
    d, fl = build_inputs(measured, cfg, model.growth, model.noise, model.zeta_k_crit, 0.0)
    rk = np.asarray(measured["r_kron_circ"], float)
    xs, ys = np.asarray(measured["x"], float), np.asarray(measured["y"], float)
    imgs = {k: fits.getdata(cfg.image_path(k), memmap=True)[cfg.images.slices]
            for k in ("detect_sci", "detect_err", "kron", "kron_err")}
    ny, nx = imgs["kron"].shape
    half = cutout_half(np.nan_to_num(rk, nan=0.0), t)
    sel = select_parents(d, fl, rk, t) & (xs >= half + 1) & (xs < nx - half - 2) & (ys >= half + 1) & (ys < ny - half - 2)
    cand = np.flatnonzero(sel)
    if cand.size > t.n_max_per_field:
        cand = np.sort(np.random.default_rng(seed).choice(cand, t.n_max_per_field, replace=False))
    out: dict[str, Any] = {k: [] for k in ("nat", "kron", "half", "total", "dx", "dy", "r_kron", "snr", "cat_index")}
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = d.u / d.su
    for i in cand:
        h = int(half[i])
        xi, yi = int(round(xs[i])), int(round(ys[i]))
        sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
        s_sci, s_err = native(imgs["detect_sci"][sl], np.float64), native(imgs["detect_err"][sl], np.float64)
        k_img, k_err = native(imgs["kron"][sl], np.float64), native(imgs["kron_err"][sl], np.float64)
        _, seg = detect(stamp_detection_image(s_sci, s_err), cfg.detection)
        cx, cy = h + xs[i] - xi, h + ys[i] - yi
        own = int(seg[int(round(cy)), int(round(cx))])
        if own == 0:
            continue
        other = binary_dilation((seg > 0) & (seg != own), iterations=2) & (seg != own)
        bad = other | ~np.isfinite(k_img) | ~(k_err > 0) | ~np.isfinite(s_sci) | ~(s_err > 0)
        s_sci[bad], k_img[bad] = 0.0, 0.0
        r_t = float(np.clip(max(t.truth_rk * rk[i], t.truth_min_pix), 1.0, h - 2))
        f, _, _ = sep.sum_circle(np.ascontiguousarray(k_img), np.array([cx]), np.array([cy]), np.array([r_t]), subpix=0)
        tot = float(f[0] / model.growth(np.array([r_t]))[0])
        if not tot > 0:
            continue
        for k, v in (("nat", s_sci.astype(np.float32).ravel()), ("kron", k_img.astype(np.float32).ravel()), ("half", h),
                     ("total", tot), ("dx", xs[i] - xi), ("dy", ys[i] - yi), ("r_kron", rk[i]), ("snr", snr[i]),
                     ("cat_index", int(i))):
            out[k].append(v)
    out["psf_native"] = native(fits.getdata(cfg.image_path("psf_native")), np.float64)
    out["psf_matched"] = native(fits.getdata(cfg.image_path("psf_matched")), np.float64)
    out["counts"] = {"rows": len(measured), "selected": int(sel.sum()), "kept": len(out["total"])}
    log.info("templates %s: %d parents (of %d selected: env <= %d, Kron used, no halo, S/N >= %g, R_K <= %g px)",
             name, len(out["total"]), int(sel.sum()), t.env_max, t.snr_min, t.r_kron_max_pix)
    return out


def build_library(fields: list[tuple[str, Config, Any, Table]], t: TDesignConfig) -> TemplateLibrary:
    """Pool the parents of one or more fields (name, config, model, measured catalog) into one library.

    All fields need the same pixel scale and PSF shape; their PSFs are kept so a trial can match each parent's
    shrunk PSF to the target field's.
    """
    parts = [build_field(name, cfg, model, measured, t) for name, cfg, model, measured in fields]
    scales = {cfg.field.pixel_scale_arcsec for _, cfg, _, _ in fields}
    if len(scales) != 1 or len({p["psf_matched"].shape for p in parts} | {p["psf_native"].shape for p in parts}) != 1:
        raise ValueError("template fields must share the pixel scale and the PSF array shape")
    cat = {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in ("half", "total", "dx", "dy", "r_kron", "snr",
                                                                         "cat_index")}
    sizes = (2 * cat["half"] + 1) ** 2
    lib = TemplateLibrary(
        nat=np.concatenate([np.concatenate(p["nat"]) for p in parts if p["nat"]]).astype(np.float32),
        kron=np.concatenate([np.concatenate(p["kron"]) for p in parts if p["kron"]]).astype(np.float32),
        offset=np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64), half=cat["half"].astype(np.int32),
        total=cat["total"], dx=cat["dx"], dy=cat["dy"], r_kron=cat["r_kron"], snr=cat["snr"],
        field_id=np.concatenate([np.full(len(p["total"]), j, np.int16) for j, p in enumerate(parts)]),
        cat_index=cat["cat_index"].astype(np.int64), fields=[f[0] for f in fields],
        psf_native=np.stack([p["psf_native"] for p in parts]), psf_matched=np.stack([p["psf_matched"] for p in parts]),
        meta={"selection": {k: getattr(t, k) for k in ("snr_min", "env_max", "r_kron_max_pix", "truth_rk",
                                                       "truth_min_pix", "n_max_per_field")},
              "counts": {f[0]: p["counts"] for f, p in zip(fields, parts)},
              "pixel_scale_arcsec": scales.pop()})
    if not len(lib):
        raise ValueError("template library: no parent passed the selection")
    return lib


# ------------------------------------------------------------------------------------------------
# design and rendering
# ------------------------------------------------------------------------------------------------
def make_template_design(n: int, seed: int, valid: np.ndarray, cfg: Config, lib: TemplateLibrary,
                         psf_native: np.ndarray, psf_matched: np.ndarray) -> Table:
    """Design T: R positions (blocks, split) with template, dimming, shrink and orientation per trial.

    A parent is drawn only for dimming factors whose shrunk PSFs (detection and Kron image) are at most FWHM_TOL
    times as broad as this field's, so the matching kernel only broadens.
    """
    from abckron.inject.design import make_design
    t = cfg.inject.T
    design = make_design("R", n, seed, valid, cfg.inject)
    rng = np.random.default_rng(seed + 1)
    fac = rng.choice(np.asarray(t.factors, float), n)
    s = fac ** (-t.size_slope)
    k = rng.integers(0, t.orientations, n)
    fw = np.array([[fwhm_pix(lib.psf_native[j]), fwhm_pix(lib.psf_matched[j])] for j in range(len(lib.fields))])
    fw_t = (fwhm_pix(psf_native), fwhm_pix(psf_matched))
    idx = np.empty(n, int)
    for f in np.unique(fac):
        ok_field = (fw[:, 0] * f ** (-t.size_slope) <= FWHM_TOL * fw_t[0]) & \
                   (fw[:, 1] * f ** (-t.size_slope) <= FWHM_TOL * fw_t[1])
        pool = np.flatnonzero(ok_field[lib.field_id])
        if not pool.size:
            raise ValueError(f"T design: no template field has a PSF narrow enough for dimming factor {f:g}")
        m = fac == f
        idx[m] = rng.choice(pool, int(m.sum()))
    dxo, dyo = orient_offset(lib.dx[idx], lib.dy[idx], k)
    x, y = np.asarray(design["x"], float), np.asarray(design["y"], float)
    design["x"] = np.round(x - dxo) + dxo
    design["y"] = np.round(y - dyo) + dyo
    design["set"] = np.full(n, "T")
    design["kind"] = np.full(n, "template")
    design["re_arcsec"] = 0.4 * lib.r_kron[idx] * s * cfg.field.pixel_scale_arcsec
    design["n_sersic"] = idx.astype(float)
    design["q"] = s
    design["pa"] = k.astype(float)
    design["mag_total"] = cfg.field.zeropoint_ab - 2.5 * np.log10(lib.total[idx] / fac)
    design["target_snr"] = np.full(n, np.nan)
    design.meta.update({"DESIGN": "T", "TEMPLIB": lib.sha256()[:16], "TFACTORS": json.dumps(list(t.factors)),
                        "TSLOPE": t.size_slope, "TORIENT": t.orientations})
    return design


class TemplateRenderer:
    """Unit-total template images on the detection and Kron image of a stamp (one per process; kernels cached)."""

    def __init__(self, lib: TemplateLibrary, psf_native: np.ndarray, psf_matched: np.ndarray) -> None:
        self.lib, self.targets = lib, {"nat": psf_native, "kron": psf_matched}
        self._kernels: dict[tuple[int, float, str], np.ndarray] = {}

    def kernel(self, field_id: int, s: float, key: str) -> np.ndarray:
        ck = (field_id, round(s, 6), key)
        if ck not in self._kernels:
            psf = (self.lib.psf_native if key == "nat" else self.lib.psf_matched)[field_id]
            self._kernels[ck] = matching_kernel(shrunk_psf(np.asarray(psf, float), s), self.targets[key])
        return self._kernels[ck]

    def render(self, i: int, s: float, k: int, x: float, y: float, shape: tuple[int, int]
               ) -> tuple[np.ndarray, np.ndarray]:
        """Template i, shrink s, orientation k, centroid at (x, y) of the stamp: (detection, Kron) per unit truth."""
        lib = self.lib
        h = int(lib.half[i])
        dxo, dyo = orient_offset(lib.dx[i], lib.dy[i], k)
        out = []
        for key in ("nat", "kron"):
            img = orient(lib.cutout(i, key), k)
            if s >= 1:                                  # exact integer placement (the design sets the subpixel offset)
                full = np.zeros(shape)
                x0, y0 = int(round(x - float(dxo))) - h, int(round(y - float(dyo))) - h
                oy = slice(max(y0, 0), min(y0 + 2 * h + 1, shape[0]))
                ox = slice(max(x0, 0), min(x0 + 2 * h + 1, shape[1]))
                full[oy, ox] = img[oy.start - y0:oy.stop - y0, ox.start - x0:ox.stop - x0]
            else:
                full = shrink(img, s, h + float(dxo), h + float(dyo), shape, x, y)
                full = fftconvolve(full, self.kernel(int(lib.field_id[i]), s, key), mode="same")
            out.append(full / lib.total[i])
        return out[0], out[1]


def library_path(cfg: Config) -> Path | None:
    """The configured library directory (relative paths from the config's directory), or None."""
    p = cfg.inject.T.library
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else Path(cfg.base_dir) / q


# ------------------------------------------------------------------------------------------------
# command
# ------------------------------------------------------------------------------------------------
def add_templates_parser(sub: Any) -> None:
    """Register `abckron templates` on the CLI's subparsers."""
    p = sub.add_parser("templates", help="real-galaxy template library from one or more fields (design T option)")
    p.add_argument("-c", "--config", required=True, type=Path, help="config whose [inject.T] sets the selection")
    p.add_argument("--field", nargs=3, action="append", required=True, metavar=("CONFIG", "MODEL", "MEASURED"),
                   help="a field's config, EB-Kron model and abckron measure table (repeat to pool fields)")
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths) of every config")
    p.add_argument("--out", required=True, type=Path, help="new library directory (must not exist)")
    p.set_defaults(func=_cmd_templates)


def _cmd_templates(args: Any) -> int:
    import time

    from abckron.cli import command_line
    from abckron.config import load_config
    from abckron.io import read_table
    from abckron.model import EBModel
    t0 = time.time()
    t = load_config(args.config, args.local).inject.T
    fields = []
    for cpath, mpath, tpath in args.field:
        cfg = load_config(Path(cpath), args.local)
        measured = read_table(Path(tpath))
        measured.convert_bytestring_to_unicode()
        fields.append((Path(cpath).stem, cfg, EBModel.load(Path(mpath)), measured))
    lib = build_library(fields, t)
    lib.meta.update({"command": command_line(args), "inputs": [list(map(str, f)) for f in args.field],
                     "sha256": lib.sha256()})
    out = lib.save(args.out)
    counts = ", ".join(f"{k}: {v['kept']}" for k, v in lib.meta["counts"].items())
    (out / "README.md").write_text(
        f"# Template library ({time.strftime('%Y-%m-%d')})\n\n`{command_line(args)}`\n\n"
        f"{len(lib)} real-galaxy parents ({counts}): kernel environment class <= {t.env_max}, Kron used, no halo flag, "
        f"S/N of u >= {t.snr_min:g}, R_K <= {t.r_kron_max_pix:g} px; other segments zeroed (2 px dilation). Truth "
        f"F(r) / EE(r), r = max({t.truth_rk:g} R_K, {t.truth_min_pix:g} px). Arrays: see "
        f"`abckron.inject.templates.TemplateLibrary`. Use: `[inject.T] library = \"{out}\"`, then "
        f"`abckron inject --design T`.\n")
    log.info("template library %s: %d parents (%s) in %.0f s", out, len(lib), counts, time.time() - t0)
    return 0
