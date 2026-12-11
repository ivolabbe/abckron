"""Totals of the mock's own sources against their true fluxes (not injections): ABC-Kron and the Kron flux.

    python check_truth.py MOCK_DIR [--runs MOCK_DIR/runs] [--plot check_truth.png]

Reads MOCK_DIR/truth.fits and the newest runs/measure/vNN/measured.fits and runs/apply/vNN/totals.fits. A detection
is matched to the brightest true source within MATCH_PIX of its position; sources on invalid pixels are left out.
Per bin of measured S/N (u / su of the totals): the number of sources, the median of estimate / true flux, and the
percentages of sources more than 4 times and 2 times too bright and 2 times too faint.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

log = logging.getLogger("check_truth")

MATCH_PIX = 3.0
SNR_BINS = (5.0, 7.0, 10.0, 20.0, 50.0, 1e9)


def newest(runs: Path, stage: str, name: str) -> Path:
    files = sorted((runs / stage).glob(f"v*/{name}"))
    if not files:
        raise FileNotFoundError(f"no {stage}/v*/{name} in {runs}")
    return files[-1]


def rates(ratio: np.ndarray) -> dict[str, float]:
    """Median of estimate / truth and the percentages of sources beyond factors of 4 and 2."""
    return {"n": int(ratio.size), "median": round(float(np.median(ratio)), 3),
            "bright_4x_pct": round(100 * float(np.mean(ratio > 4)), 2), "bright_2x_pct": round(100 * float(np.mean(ratio > 2)), 2),
            "faint_2x_pct": round(100 * float(np.mean(ratio < 0.5)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mock", type=Path)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--plot", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = args.runs or args.mock / "runs"
    truth = Table.read(args.mock / "truth.fits")
    meas = Table.read(newest(runs, "measure", "measured.fits"))
    tot = Table.read(newest(runs, "apply", "totals.fits"))
    if not np.array_equal(meas["det_id"], tot["det_id"]):
        raise ValueError("measured.fits and totals.fits list different detections")
    tree = cKDTree(np.column_stack([truth["x"], truth["y"]]))
    near = tree.query_ball_point(np.column_stack([meas["x"], meas["y"]]), MATCH_PIX)
    flux = np.asarray(truth["flux_njy"], float)
    idx = np.array([max(n, key=lambda j: flux[j]) if n else -1 for n in near])
    snr = np.asarray(tot["u"], float) / np.asarray(tot["su"], float)
    ok = (idx >= 0) & np.asarray(tot["selected"], bool) & np.isfinite(snr) & np.isfinite(np.asarray(tot["total"], float))
    true = flux[idx[ok]]
    est = {"Kron flux (f_auto)": np.asarray(meas["f_auto"], float)[ok] / true,
           "ABC-Kron (total)": np.asarray(tot["total"], float)[ok] / true}
    log.info("%d detections, %d matched to a true source within %.0f px on valid pixels", len(meas), int(ok.sum()), MATCH_PIX)
    out = {}
    head = "S/N bin      estimator             N   median  4x bright %  2x bright %  2x faint %"
    log.info(head)
    for lo, hi in itertools.pairwise(SNR_BINS):
        sel = (snr[ok] >= lo) & (snr[ok] < hi)
        label = f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}"
        for name, ratio in est.items():
            r = rates(ratio[sel & np.isfinite(ratio)])
            out[f"{label} | {name}"] = r
            log.info("%-12s %-20s %4d  %6.3f  %10.2f  %11.2f  %10.2f", label, name, r["n"], r["median"],
                     r["bright_4x_pct"], r["bright_2x_pct"], r["faint_2x_pct"])
    (runs / "check_truth.json").write_text(json.dumps(out, indent=1))
    if args.plot:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullFormatter

        mag = 31.4 - 2.5 * np.log10(true)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, (name, ratio), color in zip(axes, est.items(), ("#d1495b", "#1d2bd8"), strict=True):
            good = np.isfinite(ratio) & (ratio > 0)
            ax.plot(mag[good], ratio[good], ".", ms=2.5, alpha=0.4, color=color, label=f"{name}, one source")
            edges = np.arange(22.0, 30.01, 0.5)
            mid = 0.5 * (edges[:-1] + edges[1:])
            med = [np.median(ratio[good & (mag >= a) & (mag < b)]) if np.sum(good & (mag >= a) & (mag < b)) > 10 else np.nan
                   for a, b in itertools.pairwise(edges)]
            ax.plot(mid, med, "-", color="k", lw=1.5, label="median per 0.5 mag")
            ax.axhline(1.0, color="0.5", lw=0.8)
            ax.set(yscale="log", ylim=(0.2, 5), xlim=(22, 30), xlabel="true magnitude in the Kron image (AB)")
            ax.set_yticks([0.25, 0.5, 1, 2, 4], labels=["0.25", "0.5", "1", "2", "4"])
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.legend(loc="upper left", fontsize=8)
        axes[0].set_ylabel("estimate / true total flux")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        log.info("wrote %s", args.plot)


if __name__ == "__main__":
    main()
