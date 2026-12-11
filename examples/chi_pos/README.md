# Worked example: ABC-Kron on a positive chi-mean detection image (mock field)

Sources are detected on the positive chi-mean of eight PSF-matched bands (F814W to F444W; every band's S/N image
smoothed first), and total fluxes are measured on the Kron image, the inverse-variance flux stack of the six bands
redward of 1 micron. The positive chi-mean is not linear in the data, so every injection adds its source to each
band, with an SED class drawn from onecat's population mix, and both images are rebuilt in the injection's stamp
(`docs/inputs.md`, "A multi-band detection image"). The field is a mock with known true fluxes.

Needs abckron with onecat (branch `onecat-injection`).

## Run

```bash
python make_mock.py MOCK [--psf PSF.fits]        # bands/, truth.fits; prints the threshold scan
printf '[images]\ndir = "MOCK/prepared"\n\n[multiband]\ndir = "MOCK/bands"\n' > MOCK/local.toml
abckron prepare -c chi_pos_mock.toml --local MOCK/local.toml
abckron run -c chi_pos_mock.toml --local MOCK/local.toml --runs MOCK/runs
python check_truth.py MOCK --plot MOCK/check_truth.png
```

## What it writes

| Step | Writes |
|---|---|
| `make_mock.py` | `MOCK/bands/<band>_sci.fits`, `<band>_wht.fits` (2048 x 2048 px of 0.04", unit 10 nJy, white noise, sky level zero), `bands/psf.fits`, `truth.fits` (8000 sources, 21 to 31 AB in the Kron image: position, profile, SED class, flux per band) |
| `abckron prepare` | `MOCK/prepared/`: `chi_pos.fits` and `chi_pos_meta.json` (detection image and its noise scales), `kron.fits`, `kron_err.fits`, `valid_pixels.fits`, `segmap.fits`, `matched_psf.fits`, `prepare.json` |
| `abckron run` | `MOCK/runs/`: noise model, measured detections, injection sets G and R for calibration and for validation, model, validation, totals (`apply/vNN/totals.fits`), report |
| `check_truth.py` | `MOCK/runs/check_truth.json` and the figure: totals of the mock's own sources against their true fluxes |

`[detection] thresh = 4.0` in `chi_pos_mock.toml` comes from the scan that `make_mock.py` prints: detections in the
negated data are 3.3% of those in the data at 4.0 (9.4% at 3.5, 0.7% at 4.5).

## Results (2026-12-12)

`abckron prepare` takes 15 s and `abckron run` 30 min on a laptop with eight workers (3000 G and 16,000 R injections
per set, two sets each; that run smoothed in two dimensions, 0.42 s per injection; with the separable smoothing
now used an injection takes 0.06 s, and 300 of its trials rerun agree within a relative 7e-5 in every column).

- Detection image: 4200 detections at threshold 4.0; noise scale of the smoothed S/N per band 0.90 to 0.96 of the
  white-noise value.
- Calibration R set: 6171 of 16,000 injections scored; detected 97% at 23-24 AB, 78% at 28-29 AB, 42% at 29-30 AB
  (Kron-image magnitudes).
- Validation on the independent sets, ABC-Kron, pooled G and R, S/N >= 5 (>= 20), in percent of the scored
  injections: 4 times too bright 0.19 (0.07), 2 times too bright 1.45 (0.93), 2 times too faint 2.83.

Totals of the mock's own sources against their true fluxes (`check_truth.py`; 2870 of the 4200 detections have a
true source within 3 px; the brightest one is taken). Percentages are of the sources in the S/N bin:

| S/N (u / su) | sources | estimator | median estimate / true | 4 times too bright (%) | 2 times too bright (%) | 2 times too faint (%) |
|---|---|---|---|---|---|---|
| 5-7 | 451 | Kron flux (f_auto) | 1.106 | 5.76 | 16.41 | 0.89 |
| | | ABC-Kron | 0.955 | 0.89 | 5.10 | 2.88 |
| 7-10 | 365 | Kron flux (f_auto) | 1.158 | 3.01 | 14.25 | 1.37 |
| | | ABC-Kron | 0.975 | 0.27 | 2.74 | 1.64 |
| 10-20 | 494 | Kron flux (f_auto) | 1.119 | 2.43 | 10.73 | 0.81 |
| | | ABC-Kron | 0.982 | 0.20 | 1.01 | 0.40 |
| 20-50 | 341 | Kron flux (f_auto) | 1.040 | 0.29 | 3.52 | 0.00 |
| | | ABC-Kron | 0.989 | 0.00 | 0.88 | 0.00 |
| > 50 | 203 | Kron flux (f_auto) | 0.964 | 0.00 | 2.46 | 0.00 |
| | | ABC-Kron | 0.990 | 0.00 | 0.00 | 0.00 |

The mock is idealized: white noise, one PSF, a sky level of exactly zero, and a population of the same family as
the injected one. It shows that the chain runs and closes on a non-linear detection image, not the performance on
real data.

