# Changelog

## Unreleased (branch onecat-injection)

- Design T (branch shared-clone): `orient`, `orient_offset`, `shrink`, `matching_kernel` and `shrunk_psf` come from
  `onecat.inject.clone`, the one copy that the ABC deblender (abc-deblend) also uses. Output unchanged (identical on
  test arrays). Needs onecat with that module (branch inject-clone until it is merged).
- Units (branch units-2026-12-26): `[multiband] unit_njy` is the bands' unit in nJy, as documented, and the Kron
  image is in the unit of `[field] zeropoint_ab` in every mode (`abckron.images.kron_unit_njy`,
  `abckron.multiband.band_to_kron`). Before, `image = "onecat"` read unit_njy as the band unit in the Kron image's
  unit: with aperpy's Kron image in 10 nJy (zero point 28.9) and unit_njy = 10, every injection entered the bands 10
  times too faint (G peak 320 instead of 3205 at magnitude 24 on the mock). The bands' and the Kron image's BUNIT
  are checked against the configuration (a mismatch stops the run; a missing BUNIT is logged), also by
  `abckron prepare`. `check-catalog` converts the catalog's fluxes to the Kron image unit, and the unit of
  `total`, `total_err`, `u` and `su` is the Kron image unit (it was always labeled nJy). With zero point 31.4
  (prepared images in nJy) nothing changes.
- Detection on a multi-band, non-linear image: `[detection] image = "chi_pos"` with the bands in `[multiband]`
  (`abckron.multiband`; docs/inputs.md, "A multi-band detection image"). The positive chi-mean of the bands
  (onecat `ChiMeanImage`) gives the detections, segments and shapes; fluxes and features are measured on the Kron
  image, the flux stack of the same bands. `abckron prepare` builds both from the bands; an injection adds its
  source to every band with an SED (onecat `PopulationMix`, or flat f_nu) and rebuilds both images in its stamp.
  New columns with this option: `sed_u` (design), `sed_class`, `det_peak` (injections), `det_peak` (measured).
  With `image = "linear"` (the default) nothing changes: the configuration hashes and the outputs are those of
  0.6.1. Worked example on a mock field: `examples/chi_pos`.
- Injection rendering and placement come from onecat (`onecat.inject`): `abckron.inject.render` re-exports
  `onecat.inject.render`, and `design.py` takes uniform positions, sky blocks and the train/test split from
  `onecat.inject.design`. Same draws as 0.6.1 (`tests/test_onecat_link.py`); new dependency `onecat`.

## 0.6.1 (2026-12-09)

- `abckron inject --resume` of an interrupted R run: the saved design is compared with NaN equal to NaN (R designs
  carry target_snr = NaN), so resuming no longer stops with "differs from the design" (J. Weaver, #2).
- Test of a stamp above the detection threshold almost everywhere (J. Weaver, #1): the capped buffer overflows and
  the overflow guard of 0.6.0 detects it with the full `[detection] pixstack`.

## 0.6.0 (2026-12-09)

Minor release: it marks the method change of 0.5.2 (concentration f(D) / f(2D), method v4.1), which should have
been a minor rather than a patch release. Versions change the minor number when the totals of a method change.

- Detection guards against SEP buffer overflows: on "internal pixel buffer full" or "object deblending
  overflow" the exhausted limit is raised (the pixel buffer first to `[detection] pixstack`, then doubled) and the
  image detected again, at most six times, with a warning; then a RuntimeError names the settings to raise.
  Without an overflow the detections are unchanged (full UNCOVER LW mosaic: 74,085 objects either way).
- SEP pinned to 1.4.1 (was >= 1.4, < 1.5), the version aperpy pins: detections depend on the SEP version.

## 0.5.2 (2026-12-09)

- Method v4.1: the concentration feature `conc` is log10 f(D) / f(conc_factor x D), with D =
  `[photometry] conc_diameter_arcsec` (0.20") and `conc_factor` (2), both fluxes measured by abckron, independent of
  the aperture set; v4.0 took the first and third apertures of the set (0.20" and 0.48"). Models and configs of
  earlier methods keep the old definition. The template and the shipped configs use v4.1. The measurement settings
  change, so injection sets of earlier versions are not reused.
- Release catalogs of SExtractor (FITS_1.0, FITS_LDAC, ASCII_HEAD) and DJA/grizli besides aperpy SUPER catalogs:
  `abckron run --catalog` detects the format from the column names and converts the first two to `id`, `ra`, `dec`,
  `use_phot` (SExtractor: `FLAGS < 4`); `abckron catalog CAT --out FILE` does the same for a configuration and
  prints the `[catalog]` lines (`abckron.catalogs`).

## 0.5.1 (2026-12-08)

- The PRIMER-UDS worked example uses a 6144 x 6144 pixel section (origin (10880, 3712) of primer-uds-grizli-v7.0,
  same center as before; 12.9 arcmin^2 valid, 16 PSF stars); `get_dja_cutout.py` defaults to it. The DJA section
  catalog is rebuilt by `examples/completeness/catalog/make_section_catalog.py`, and the completeness figures, the
  z ~ 10 completeness and the z ~ 6, 7, 8 UV LFs (short cut and full photo-z selection) are rerun on it.
- UV LF examples: Schechter fits only down to the 50% detection completeness; summed-P(z) short cut without
  galaxies whose p(z) peak lies below z_lo - 1; full photo-z selection with P(z in bin) >= 0.5.
- README: example of the tot_cor correction on the UNCOVER catalog. ABC-Kron totals are unchanged from 0.5.0.

## 0.5.0 (2026-12-08)

- `abckron completeness`: completeness per true magnitude and local depth, and the magnitude transfer of SExtractor Kron
  and ABC-Kron, from the injections weighted to a size prior (median r_e at 27 mag, r_e ~ L^beta, width, point
  fraction) and optionally a Schechter or double power-law magnitude distribution; `InjectionSample` for
  forward-modeled luminosity functions. The diagnostic report has a completeness section (field sizes and a high-z
  size prior). Example: `examples/completeness/`.
- `[images] section = [x0, y0, nx, ny]`: use only a part of the images (as a cutout; positions relative to it).
- `[method] crowd_zeta_iso_crit` 2.0 (was 1.91; used by EB-Kron only, ABC-Kron totals unchanged).
- `configs/local.example.toml` (minimal) and `configs/local.full.example.toml` (every machine-dependent key).
- `InjectionSample.transfer_matrix` (T[i, j] = completeness x P(m_obs | m_true) on a fine true grid, for LF fits) and
  `completeness_grid` (completeness per true magnitude and size).
- `examples/completeness/`: figures of completeness against magnitude and size, the transfer matrix and the forward
  model; a closure test of LF fits in observed magnitude; UV LFs of the PRIMER-UDS section at z ~ 6, 7 and 8
  (`uv_lf_photoz.py`: detection completeness and ABC-Kron's transfer, DJA's P(z) weights and catalog fraction, the
  bright end anchored by Bouwens+21, literature comparison). `configs/dja_primer_uds_lw.toml`: the configuration of
  the DJA example.
- `abckron.selection`: photometric-redshift selection function of the injections (SEDs of real galaxies from the
  survey's eazy-py fit, per-band fluxes with the local catalog errors, one eazy-py run; S(M_UV, z), V_eff and the
  contamination by lower redshifts). Needs eazy-py (imported only there). Example:
  `examples/completeness/uv_lf_selection.py`. The summed-P(z) example drops galaxies whose p(z) peak lies below
  z_lo - 1 (`--low-z-cut`).

## 0.4.3 (2026-12-08)

- Injections about 2x faster (R trials 17 instead of 37 ms in one process): the central pixels of a Sersic source
  are integrated with a vectorized adaptive Gauss-Kronrod rule, the oversampled grid is evaluated only where a
  pixel's midpoint error could exceed 1e-10 of the total, and the two PSF convolutions share one transform. On 2,500
  trials of the PRIMER-UDS example the detections are identical and every output column agrees to 2e-4.
- `abckron run -c CONFIG` replaces `abckron run-all` (same options; prepares the images first if `[prepare] bands`
  is set).
- `abckron run IMAGES` reads the image unit from BUNIT and refuses pixel scales other than 0.04".
- `[prepare] valid_weight_fraction` defaults to 0.2 (was 0.5, which dropped the shallower parts of mosaics whose depth
  varies by visit overlap); `prepare.json` records the `[prepare]` settings, and `abckron run` refuses to reuse
  prepared images made with other settings.
- The PRIMER-UDS example with `abckron run data/cutouts`: 11.6 minutes on eight cores (21.4 before).

## 0.4.2 (2026-12-08)

- The calibrated model is written as `model.json` (previously `ebmodel.json`; older files still load).
- `configs/` holds the MINERVA UDS LW configuration (`minerva_uds_lw.toml`) and the local-paths example; the
  configurations used by the tests are in `tests/configs/`.
- Documentation rewritten.
- `[inject.R] large_frac`, `large_re_arcsec`: draw a fraction of the R injections with log-uniform r_e (default 0, off). The
  closure weights use the mixture density, so the weighted population is unchanged; this adds look-alikes for large
  galaxies in the lookup.
- `abckron prepare` (`[prepare]`, extra `abckron[prepare]` with photutils >= 3.0): the prepared images from one
  science and one weight image per band, with PSFs stacked from unsaturated isolated stars in the field (no PSF
  files or release catalog needed). PSF stars need S/N >= `star_min_snr` (50) within 10 pixels, and other
  sources' segments are masked in the star stamps; the PRIMER-UDS F444W-matched PSF then agrees with the MINERVA one
  to 1-3% in EE(r) / EE(1.4") at every radius.
- `examples/primer_uds/`: a worked example on public data. `get_dja_cutout.py` streams a 4096 x 4096 pixel section
  of the DJA PRIMER-UDS mosaics (about 4.3 GB read, 0.4 GB written), then `abckron prepare` and `abckron run-all`.
- README: the eight example sources, the measurement definitions and the limitations of the method report.
- `abckron run IMAGES [--catalog CAT] [--out DIR]`: totals for a field in one command (per-band or prepared
  images; configuration written from the template, the image size, the depth and the catalog).
- Progress: injections log percent done, rate and time left; the steps are numbered; prepare logs its stages.
## 0.4.1 (2026-12-08)

- A diagnostic report (HTML and PNG figures) is written by default: `abckron apply` writes `OUT_report/` (skip
  with `--no-report`), `abckron run-all` ends with a report step, `catalog_totals(report_dir=...)` writes one, and
  `abckron report` makes one on its own. matplotlib is now a required dependency.

## 0.4.0 (2026-12-08)

First public release.

- ABC-Kron estimator (`[method] estimator = "lookup"`, `[lookup]`): the total is u times the posterior median of
  c = T / u, estimated by approximate Bayesian computation with local-linear regression adjustment on R
  injections into the same images (eight summary statistics, 100 nearest injections). The reference aperture is
  limited to 0.48" diameter only below S/N 20. Calibration uses R injection sets of 96,000 trials.
- EB-Kron, the empirical-Bayes estimator, remains available (`[method] estimator = "eb"`).
- `abckron.catalog_totals(config, model)` measures a field and applies a model in one call.
- Injections of real galaxies (`[inject.T]`, `abckron templates`, `abckron inject --design T`): isolated galaxies
  cut from the images, dimmed, reduced in size with the PSF matched again, and injected in eight orientations.
- Output columns: total, total_err, c_16, c_50, c_84, u, su, flag_lookup_sparse, flag_depth.
