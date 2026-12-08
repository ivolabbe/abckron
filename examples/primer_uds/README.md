# Worked example: PRIMER-UDS from the DAWN JWST Archive

This example calibrates ABC-Kron on a 6144 x 6144 pixel (246" x 246") section of the PRIMER-UDS NIRCam mosaics
of the DAWN JWST Archive (DJA, grizli v7.0, 0.04" pixels) and computes total fluxes of every detection in the
long-wavelength (LW) stack: sources are detected on the inverse-variance mean of F277W, F356W and F444W, and the
totals are measured on the same mean after matching the three bands to the F444W PSF.
It needs no release catalog: the detections, the PSFs and the calibration come from the images.

Install abckron with the `prepare` extra (photutils):

```bash
pip install "abckron[prepare] @ git+https://github.com/ivolabbe/abckron"
```

## 1. Download the section

```bash
python get_dja_cutout.py --root primer-uds-grizli-v7.0 --bands f277w f356w f444w \
    --ra 34.38770 --dec -5.25977 --size 6144 --out data/cutouts
```

The script reads each mosaic from its start and stops after the section's last row: 4.9 GB downloaded, six 151 MB
sections written to `data/cutouts/`.

## 2. Totals in one command

```bash
abckron run data/cutouts --out primer-uds
```

This finds the three bands in `data/cutouts`, prepares the images into `primer-uds/prepared`, writes the
configuration `primer-uds/cutouts.toml`, and calibrates, validates and applies the model into `primer-uds/runs`.
The totals are in `primer-uds/totals.fits` (columns: README, "Output").

## Step by step

With the configuration in this directory:

```bash
abckron run -c primer_uds_lw.toml --runs runs
```

Products: `runs/calibrate/vNN/model.json`, `runs/apply/vNN/totals.fits`, `runs/report/vNN/index.html`.

## Expected results

On an Apple M-series laptop with eight workers, `abckron run data/cutouts --out primer-uds` takes about 14
minutes (preparation 110 s, each set of 96,000 injections 4.7 minutes). The run of 2026-12-09 (abckron 0.5.2, method v4.1) gave:

- `prepare`: 16 PSF stars (S/N >= 50, F444W 20.1-24.8 mag); 77% of the section valid (12.9 arcmin^2).
- noise model: 5-sigma point-source depth 28.88 AB in the 0.20" aperture of the LW stack.

All statistics below are for the LW stack (detection on the mean of F277W, F356W and F444W, totals on the same mean
matched to the F444W PSF) and for sources with S/N >= 7 in the color aperture:

- `measure`: 7,467 of the 10,692 detections; 279 (3.7%) flagged `flag_lookup_sparse`.
- validation on an independent set of 96,000 injections (19,141 scored, weighted to the detections), in percent
  of the scored injections with S/N >= 7:

| estimator | 4x too bright | 2x too bright | 2x too faint |
|---|---|---|---|
| SExtractor Kron | 2.07 | 6.75 | 0.66 |
| ABC-Kron | 0.22 | 1.65 | 2.15 |

- real detections with tot_cor > 5 (> 10): 12.2% (2.1%) for SExtractor Kron, 3.5% (0.1%) for ABC-Kron.

The injections are random, so a new run gives slightly different numbers.
