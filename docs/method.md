# ABC-Kron: method

ABC-Kron estimates the total flux of each source in a JWST imaging catalog by approximate Bayesian computation
(ABC) on source injections into the same images.

## Measurements

The total flux is written as T = c u, where u is the point-source total and c = T / u.

- u = F_A / EE(r_A): the flux in a circular reference aperture divided by the encircled energy of the PSF at its
  radius. The reference aperture is the largest catalog aperture inside the source's isophote; for sources with
  S/N < 20 in that aperture it is limited to 0.48" diameter, to reduce light from neighbors.
- v = F_K / EE(R_K): the flux in the Kron ellipse divided by the encircled energy at the circularized Kron radius.

Each source is described by eight measured quantities (the summary statistics of the ABC):

| name | definition |
|---|---|
| `m_u` | magnitude of u |
| `lsn` | log10 S/N of u |
| `lc` | log10 v / u |
| `conc` | log10 f(D) / f(2D), D = 0.20": fluxes in two circular apertures measured by abckron on the Kron image (`[photometry] conc_diameter_arcsec` and `conc_factor`), independent of the catalog's aperture set. Method v4.0 used the first and third apertures of the set (0.20" and 0.48"); models of v4.0 keep that definition |
| `zeta` | asinh of the dipole amplitude of the light in the annulus R_K-2 R_K outside all segments, times the area of the Kron circle, over the noise in a circle of radius R_K |
| `mfrac` | fraction of the Kron aperture covered by other segments |
| `ldseg` | log10 distance (pixels) to the nearest pixel of another segment |
| `zown` | asinh of the dipole amplitude of the light in the source's own segment beyond the reference aperture, over u |

## Estimate

1. Sersic sources are injected into the images, one per trial, and detected and measured in the same way as the
   real sources (`abckron inject --design R`). Each injection carries a weight that makes the weighted population
   match the real catalog in magnitude, size and point-source fraction (the closure weights). The weighted
   injections are the prior; injecting into the real images and measuring them is the forward model.
2. For a source, the 100 injections nearest in the eight quantities (each scaled by its robust standard
   deviation over the injections) are selected.
3. Within these 100, a weighted least-squares fit of log10 c on the eight quantities gives the local slopes; each
   injection's log10 c is shifted by the slopes times its offset from the source (local-linear regression
   adjustment; Beaumont, Zhang & Balding 2002, Genetics 162, 2025).
4. The adjusted values sample the posterior of c. The total is u times their weighted median, and the error is u
   times half their 16th-84th percentile range, combined in quadrature with a 1% systematic error on u.

Sources whose 100th neighbor lies farther than the 99th percentile of the same distance among the injections are
flagged (`flag_lookup_sparse`, about 1% of sources).

## Calibration

A field needs about 96,000 injection trials for the lookup (12 minutes on eight cores for a 7500 x 7500 pixel
field). A second, independent injection set is used to validate the model. `abckron run` runs both
(`docs/recalibration.md`).

## Performance

Injection sets not used for calibration, MINERVA UDS LW, UNCOVER LW and GLIMPSE LW pooled; percentage of sources
at S/N >= 7 (S/N >= 20 where marked) whose total differs from the true total by the factor given:

| test set | method | > 4x too bright | > 2x too bright | > 4x too bright, S/N >= 20 | > 2x too faint |
|---|---|---|---|---|---|
| Sersic sources (24,000 trials per field) | SExtractor Kron | 5.12 | 14.01 | 3.61 | 0.33 |
| | ABC-Kron | 0.19 | 1.59 | 0.18 | 1.95 |
| real galaxies re-injected (48,000 trials per field) | SExtractor Kron | 4.28 | 12.78 | 4.21 | 0.12 |
| | ABC-Kron | 0.15 | 1.50 | 0.22 | 0.22 |

SExtractor Kron is the Kron flux divided by the EE at the Kron radius, floored at the aperture total. The real galaxies are
isolated galaxies of S/N >= 20 cut from the images, dimmed by factors of 2-8, reduced in size accordingly and
injected at random positions.

Median total / true flux of extended Sersic sources at true S/N 6-24, by true half-light radius:

| r_e | 0.14" | 0.25" | 0.39" | 0.71" | 1.41" |
|---|---|---|---|---|---|
| SExtractor Kron | 1.06 | 1.01 | 0.93 | 0.84 | 0.74 |
| ABC-Kron | 0.89 | 0.81 | 0.73 | 0.62 | 0.40 |

## Limitations

- The training sources are Sersic profiles. Re-injected real galaxies give similar failure rates, but other
  morphologies are not tested.
- Large galaxies of low surface brightness are underestimated at low S/N (table above). Such galaxies are rare
  among injections with the same measured quantities, and most of their neighbors in the lookup are smaller
  galaxies or sources with neighbor light in the Kron aperture.
- Below S/N 5 the median total is unbiased, but 9-17% of the sources are more than 2 times too faint.
- Where the image's background subtraction removed part of a galaxy's own outer light, the injections do not
  reproduce this, and the totals inherit it (`docs/inputs.md`).

## Alternative estimator

`[method] estimator = "eb"` selects EB-Kron, an empirical-Bayes model with an explicit likelihood for u and v
and a prior on c fitted to the real catalog (`docs/eb_kron.md`).
