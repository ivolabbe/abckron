# ABC-Kron

*Total magnitudes we trust.*

Total fluxes of sources in JWST NIRCam catalogs, estimated by approximate Bayesian computation (ABC) with
local-linear regression adjustment ([Beaumont, Zhang & Balding 2002, Genetics 162,
2025](https://doi.org/10.1093/genetics/162.4.2025)) on artificial sources injected into the same image. The
injections are simulations from the source population of the field; eight measurements of each source serve as
summary statistics; the 100 injections nearest to a source in these measurements form the accepted sample, which a
local-linear regression adjusts to the measurements of the source.

Flux boosting by noise, light from neighbors and light missed in the outskirts of extended galaxies are thereby
calibrated on sources of known flux. The same injections give completeness and magnitude-transfer functions that
include blending and neighbor light, for luminosity functions (`examples/completeness/`). abckron needs only the
images; a release catalog from aperpy, SExtractor or DJA/grizli is optional, recognized from its columns, and matched
to the detections by position (Usage). In injection tests on three fields (method v4.0), the fraction of sources at S/N >= 7 whose
total flux is more than 4 times too high drops from 5.12% for the SExtractor Kron total to 0.19%, and the fraction
more than 2 times too high from 14.01% to 1.59%.

## Method

Two flux measurements of each source are used:

- u, the aperture flux: the flux in a small circular aperture divided by the encircled energy (EE) of the PSF in
  that aperture, i.e. the total flux of a point source. Its noise is small and nearly Gaussian, but it
  underestimates the total flux of extended sources.
- v, the Kron flux: the flux in the Kron ellipse divided by the EE at the Kron radius. It includes most of the flux
  of extended sources, but it is noisier, and its errors have a long tail toward overestimates, caused by flux from
  neighbors and by noise that enlarges the Kron aperture.

<p align="center"><img src="docs/images/ex_A_plain.png" width="300" alt="isolated galaxy with the reference aperture, the Kron ellipse and 2 R_K"></p>

*Figure 1. u is measured in the orange circle, v in the dashed Kron ellipse (R_K). Dotted: 2 R_K. Blue outline: the
source's segment; red: other segments.*

The total flux is T = u c, where c = T / u is the aperture correction: c = 1 for a point source and c > 1 for an
extended source. c is estimated by ABC:

| ABC step | In ABC-Kron |
|---|---|
| draw from the prior and simulate data | 96,000 injections per field (Sersic galaxies and point sources at random positions in the image), weighted so that the distributions of their measured properties match those of the real catalog |
| summary statistics | the eight measurements below, made in the same way for injections and real sources, each scaled by its robust standard deviation |
| accept simulations close to the observed summaries | the 100 injections nearest to the source in the scaled measurements (Euclidean distance, not position on the sky) |
| regression adjustment | a weighted linear regression of log c on the measurements within the 100 shifts each injection's log c to the measurements of the source |
| posterior | T = u times the weighted median of the adjusted c; error = half their 16-84% range, with a 1% systematic error of u added in quadrature |

### Eight example sources

Injected sources in the MINERVA UDS LW image. A-D are isolated sources, for which the estimates agree. In E-H the
Kron total is too high, because of light from neighbors or noise. Orange circle: reference aperture of u; dashed
ellipse: Kron aperture (R_K); dotted ellipse: 2 R_K, the outer edge of the annulus in which zeta_K is measured; blue
outline: the source's segment; red: other segments. All stamps have the same stretch in units of the pixel noise.
Under each stamp: the source's measurements (red: outside the range of 90% of the injections at S/N >= 5) and
c = T / u, true, from the Kron flux and from ABC-Kron. Below: S/N, true total and estimated / true total.

<table>
<tr>
<td align="center"><img src="docs/images/ex_A.png" width="200"><br><b>A. Isolated galaxy</b></td>
<td align="center"><img src="docs/images/ex_B.png" width="200"><br><b>B. Point source</b></td>
<td align="center"><img src="docs/images/ex_C.png" width="200"><br><b>C. Bright extended galaxy</b></td>
<td align="center"><img src="docs/images/ex_D.png" width="200"><br><b>D. Faint extended galaxy</b></td>
</tr>
<tr>
<td>S/N 35, 91.9 nJy. SExtractor Kron 0.93, ABC-Kron 0.94.</td>
<td>S/N 29, 23.7 nJy. SExtractor Kron 1.08, ABC-Kron 1.09. f(0.20")/f(0.48") = 0.59, the value of a point source.</td>
<td>S/N 205, 2060 nJy. SExtractor Kron 0.98, ABC-Kron 1.00.</td>
<td>S/N 6.5, 28.1 nJy. SExtractor Kron 0.88, ABC-Kron 0.87 (see Limitations).</td>
</tr>
<tr>
<td align="center"><img src="docs/images/ex_E.png" width="200"><br><b>E. Neighbor light in the Kron ellipse</b></td>
<td align="center"><img src="docs/images/ex_F.png" width="200"><br><b>F. Crowded compact source</b></td>
<td align="center"><img src="docs/images/ex_G.png" width="200"><br><b>G. Noise-enlarged Kron radius</b></td>
<td align="center"><img src="docs/images/ex_H.png" width="200"><br><b>H. Neighbor light in the source's segment</b></td>
</tr>
<tr>
<td>S/N 21, 37.2 nJy. SExtractor Kron 2.82, ABC-Kron 0.88. The Kron ellipse includes the halo of the bright neighbor at upper left (zeta_K = 12.7, 22% of the Kron aperture covered by other segments).</td>
<td>S/N 11, 9.6 nJy. SExtractor Kron 2.85, ABC-Kron 1.15. The outskirts of a neighbor 0.33" away fall inside the Kron ellipse.</td>
<td>S/N 9.8, 9.6 nJy. SExtractor Kron 2.01, ABC-Kron 1.20. Isolated, but noise enlarges the Kron radius of a compact source (Kron / u = 3.0).</td>
<td>S/N 64, 205 nJy. SExtractor Kron 3.49, ABC-Kron 1.04. The deblending assigned part of the bright neighbor below to the source's segment (dipole / u = 1.6).</td>
</tr>
</table>

### Measurements

| measurement | definition | sensitive to |
|---|---|---|
| m_u, log S/N | magnitude and S/N of u | brightness; flux boosting by noise |
| log(Kron / u) | ratio of the Kron total to u | source extent; neighbor flux inside the Kron aperture |
| log(f_D / f_2D) | ratio of the fluxes in circular apertures of diameter D = 0.20" and 2D, measured by abckron (`[photometry] conc_diameter_arcsec`, `conc_factor`; D of about 1.3 FWHM) | central concentration; separates point sources from compact galaxies |
| asinh zeta_K | amplitude of the dipole (m = 1) component of the flux in the annulus R_K to 2 R_K, excluding all segmented pixels, in units of the noise | flux from neighbors below the detection threshold, such as the wings of bright galaxies |
| Kron masked fraction | fraction of the Kron aperture covered by segments of other sources | detected neighbors overlapping the Kron aperture |
| log d_seg | distance to the nearest pixel of another segment | crowding |
| asinh(dipole / u) | dipole moment of the flux in the source's own segment outside the reference aperture, divided by u | neighbor or halo flux assigned to the source's segment by the deblending |

u is measured in the catalog's color aperture (`use_aper`, selected from the isophotal area); below S/N 20 its
diameter is limited to 0.48". Where the local noise from the error map is below 0.3 times the field value, it is set to 0.3
times the field value and the source is flagged.

![Accepted injections of the eight example sources](docs/images/neighbors.png)

*Figure 2. The 100 accepted injections of the eight example sources: weighted histogram of their c after the
regression adjustment. Blue: ABC-Kron estimate and 16-84% range; red dotted: c from the Kron flux (v / u); black:
true c. A-D: the accepted injections agree with the Kron flux. E-H: injections with similar crowding measurements
or, for G, compact injections with a similar Kron / u at the same S/N, have c well below the Kron value. Each source
is excluded from its own accepted injections.*

## Results

![Fraction of sources with totals 4x and 2x too high at S/N >= 7, per field](docs/images/rates.png)

*Figure 3. Fraction of sources whose total flux is more than 4 or 2 times the true value, at S/N >= 7, for the
SExtractor Kron total (Kron flux divided by the EE at the Kron radius, floored at the aperture total) and for
ABC-Kron. Sersic and point-source injections into the MINERVA UDS, UNCOVER and GLIMPSE
NIRCam LW images that were not used to build ABC-Kron. Pooled over the three fields: 5.12% and 14.01% (SExtractor
Kron), 0.19% and 1.59% (ABC-Kron).*

ABC-Kron underestimates more often: 1.95% of its totals at S/N >= 7 are more than 2 times too low, against 0.33% for
the SExtractor Kron total.

![tot_cor of the UNCOVER catalog against S/N, aperpy v1.2, aperpy v1.4 and ABC-Kron](docs/images/totcor_uncover.png)

*Figure 4. The correction on a real catalog: tot_cor (total / color-aperture flux) against the S/N in the color
aperture for the sources of the UNCOVER LW cutout matched to the release catalog, from aperpy v1.2, aperpy v1.4 and
ABC-Kron (tot_cor_abc). Gray: sources; lines: running median, 84th and 97.5th percentile; dotted: tot_cor = 5 and 10.
At S/N >= 5, tot_cor > 5 for 15.2% (aperpy v1.2), 11.1% (aperpy v1.4) and 0.4% (ABC-Kron) of the sources.*

## Limitations

**Large, faint galaxies.** Extended Sersic galaxies at true S/N 6-24 are recovered at 0.89, 0.81, 0.73, 0.62 and 0.40
of their true flux for true r_e = 0.14, 0.24, 0.39, 0.71 and 1.4" (SExtractor Kron: 1.06, 1.01, 0.93, 0.84, 0.74).

<p align="center"><img src="docs/images/size_curve.png" width="480" alt="median estimated over true total against true half-light radius"></p>

*Figure 5. Extended Sersic galaxies at true S/N 6-24, three fields: median ratio of estimated to true flux against
true half-light radius.*

![A large faint galaxy](docs/images/ex_large_1.png)

*Figure 6. A galaxy with true r_e = 0.62" at true S/N 23 (MINERVA LW). Left: the Kron image with the injected galaxy,
the reference aperture of u, the Kron radius and 2 r_e. Middle: the true curve of growth, with u, the Kron total,
the SExtractor Kron total and ABC-Kron as fractions of the true total. Right: c of the 100
accepted injections (16th, 50th and 84th percentiles 0.8, 1.3 and 2.1), against the true c = 3.4.*

**Below S/N 5.** The median total is unbiased, but 9.1% of the sources at S/N 3-5 (17.4% at S/N 0-3) are
underestimated by more than a factor of 2.

**Input images.** Image defects that the injections do not reproduce are not corrected. In the UNCOVER and GLIMPSE
mosaics the background around each galaxy is over-subtracted, by about 10% of the flux between 2 and 4 R_K.

**Coverage.** Sources outside the range of the injections (1-2% of rows) are flagged with `flag_lookup_sparse`.

## Installation

```bash
pip install "abckron @ git+https://github.com/ivolabbe/abckron@v0.6.1"
```

For development:

```bash
git clone https://github.com/ivolabbe/abckron && cd abckron
pip install -e '.[test]'
```

Dependencies: numpy, scipy, astropy, sep 1.4.1 (pinned: detections depend on the SEP version) and matplotlib.

## Usage

One command gives the totals of a field from its images and, if there is one, its catalog:

```bash
abckron run IMAGES_DIR --catalog CATALOG --out my-field     # --catalog is optional
```

`IMAGES_DIR` holds either one science and one weight image per band (file names that differ only in the band and in
sci / wht, as DJA mosaics) or the prepared images of an aperpy run (`docs/inputs.md`). The run takes about 14 minutes
on eight cores for a 6144 x 6144 pixel image, most of it for the injections. It writes `my-field/totals.fits`,
the configuration `my-field/<name>.toml`, and the model, validation and report under `my-field/runs/`.

With `--catalog`, the detections are matched by position to the release catalog, whose selection defines the
real sources of the calibration. Three formats are detected from the column names:

| format | file | columns read | sources used |
|---|---|---|---|
| aperpy SUPER catalog | FITS | `id`, `ra`, `dec`, `use_phot`; point-source corrections from `use_aper`, `use_circle`, `tot_cor` | `use_phot == 1` |
| SExtractor | FITS_1.0, FITS_LDAC or ASCII_HEAD | `NUMBER`, `ALPHA_J2000`, `DELTA_J2000` (or `X_WORLD`, `Y_WORLD`), `FLAGS` | `FLAGS < 4` |
| DJA / grizli | `*_phot_apcorr.fits` | `id`, `ra`, `dec` | all |

SExtractor and DJA catalogs are converted to `my-field/catalog_abckron.fits`; `--catalog-format` overrides the
detection. For a configuration, convert a catalog once and copy the printed `[catalog]` lines:

```bash
abckron catalog my_sextractor.cat --out configs/my-field_catalog.fits
```

### Step by step

The prepared images (detection and Kron images with their error maps, a valid-pixel mask and the PSFs;
`docs/inputs.md`) come from one of two sources:

- one science and one weight image per band, for example DJA mosaics: `abckron prepare` builds them, with PSFs
  from stars in the field (`[prepare]` in the configuration);
- an existing aperpy run: `[images]` points at its products, and its catalog (`[catalog] path`) is optional.

A SExtractor or DJA/grizli catalog enters a configuration through `abckron catalog` (Usage).

```bash
abckron init my-field --out configs        # my-field.toml (settings) and my-field.local.toml (machine paths)
abckron run -c configs/my-field.toml --local configs/my-field.local.toml --runs runs
```

Each step writes into a new versioned directory `runs/<step>/vNN/`; `runs/run-all/vNN/README.md` lists
the products:

| product | file |
|---|---|
| calibrated model | `runs/calibrate/vNN/model.json` |
| totals of the field's detections | `runs/apply/vNN/totals.fits` |
| diagnostic report | `runs/report/vNN/index.html` |

From Python:

```python
import abckron

model = "runs/calibrate/v01/model.json"    # the model of the run above
totals = abckron.catalog_totals("configs/my-field.toml", model, local="configs/my-field.local.toml")
```

`catalog_totals` measures the prepared images and applies the model; `abckron.load_model(model).apply(measured)`
applies it to a table measured with `abckron measure`.

`examples/primer_uds/` is a complete example on public data: it downloads a section of the DJA PRIMER-UDS
mosaics and runs `abckron run` on it (or the steps above). `examples/completeness/` derives completeness and
magnitude transfer from the injections, for example for a z > 8 UV luminosity function.

## Output

`totals.fits` (`runs/apply/vNN/`), one row per detection:

| column | unit | meaning |
|---|---|---|
| `det_id` | | detection number in the measured table |
| `cat_id` | | id of the release catalog row matched to the detection (aperpy and DJA `id`, SExtractor `NUMBER`; -1: no match or no catalog) |
| `x`, `y` | pixel | position in the prepared images (zero-based) |
| `selected` | | in the release selection (`[catalog] select`); without a catalog, a finite local depth |
| `total`, `total_err` | nJy | total flux u c_50, and its 1-sigma error: u times half the 16-84% range of c, with a 1% systematic error of u added in quadrature |
| `c_16`, `c_50`, `c_84` | | weighted 16th, 50th and 84th percentiles of c = total / u over the 100 accepted injections, after the regression adjustment |
| `u`, `su` | nJy | point-source total in the reference aperture and its 1-sigma error |
| `flag_lookup_sparse` | | the source lies outside the range well covered by the injections (1-3% of the detections in the test fields) |
| `flag_depth` | | local noise below 0.3 times the field value (a defective error map) or not finite |

For an aperpy catalog, the total correction is tot_cor = `total` / color-aperture flux. For any catalog, `cat_id`
joins the totals to its rows.

## Documentation

- `docs/method.md`: method, performance and limitations
- `docs/inputs.md`: prepared images and catalog
- `docs/config.md`: configuration keys
- `docs/recalibration.md`: calibration of a new field
- `docs/products.md`: run directories and output files
- `docs/eb_kron.md`: the empirical-Bayes estimator EB-Kron (`[method] estimator = "eb"`)

## Tests

```bash
pytest
```

Tests that compare with the MINERVA study code need its data in `tests/data`, which is not distributed; without
it they are skipped.
