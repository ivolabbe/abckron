# Configuration reference

One TOML file per field configures every command. This page lists every key with its default and meaning. The
defaults are those of `src/abckron/config.py` and correspond to EB-Kron v2.1 for MINERVA UDS LW; the template
written by `abckron init NAME` sets ABC-Kron. `abckron config F.toml` checks a file and prints it with all
defaults filled in.

## Rules

- Every key in the file is read. An unknown key, also inside an inline table, or a value of the wrong type is an
  error (`ConfigError`).
- Units are part of the key names: `_pix` (pixels of the prepared images), `_arcsec`, `_njy`, `_dex`. Pixel-based
  values (feature radii, Kron-size classes, `crowd_d_seg_pix`) assume 0.04" pixels and a matched PSF similar to
  F444W ("Other pixel scales" below).
- Relative paths are relative to the configuration file. Machine paths (images, catalog, kernel) can go into a
  separate local TOML merged with `--local` (`configs/local.example.toml`).
- `"calibrate"` values (`[method] zeta_k_crit`, `[prior] beta`, `[errors] inflation`) and `"auto"` prior grids are
  set by `abckron calibrate`; the model file stores the numbers.
- The SHA-256 of the resolved configuration (`Config.sha256`) identifies the method settings in every product and is
  checked when a model is loaded. It leaves out the machine paths (`[images] dir`, `[catalog] path`,
  `[kernel] path`), so a configuration has the same hash on every machine; every `MANIFEST.json` records the paths
  under `config_paths`. The sections `[inject]`, `[validate]`, `[pipeline]` and `[lookup]` and several optional
  keys enter the hash only when they differ from their defaults, so that model files written before these keys
  existed keep their hash. Older model files that stored the hash with the paths are accepted. The removed `[prior]`
  keys `err_ref_common_njy`, `gamma`, `q_floor` and `min_snr` are dropped on load when they have their default
  values and refused otherwise.
- Measured and injection tables carry `MEASSHA`, the hash of the keys that define the measured columns
  (`[field] pixel_scale_arcsec`, `[catalog] select`, `xy_offset`, `match_radius_pix`, the `[photometry]` aperture
  and Kron keys, `[detection]`, `[noise] depth_radius_pix`, `[features]`, `[inject] stamp_half_pix`). `calibrate`,
  `validate` and `apply` warn when it differs from their configuration.
- Method constants that are not configurable (c grid, numerical guards, environment thresholds) are in
  `src/abckron/constants.py`; every model file stores them and they are compared on load.

## Configurations

| file | content |
|---|---|
| `configs/minerva_uds_lw.toml` | ABC-Kron for MINERVA UDS NIRCam LW: `[method] estimator = "lookup"`, `max_aper_snr = 20`, the `[lookup]` defaults, `[pipeline] n_inject_R = 96000` |
| template of `abckron init` | the same settings for a new field, with every key and a comment |
| `configs/local.example.toml` | minimal machine-local file (image directory and catalog) |
| `configs/local.full.example.toml` | every machine-dependent key of a local file, documented |
| `tests/configs/` | the configurations used by the tests: EB-Kron v2.1, v2.1.1, v2.1.2 and v3 for MINERVA UDS LW |

## Keys

### [field]

Field identity, pixel scale and flux zero point. Read by every command.

| key | default | meaning |
|---|---|---|
| `name` | `"field"` | field name, stored in every product |
| `method_version` | `"v2.1"` | label of the method version, stored in every product |
| `pixel_scale_arcsec` | `0.04` | pixel scale (arcsec); checked against the WCS of the prepared images (rtol 1e-3) |
| `zeropoint_ab` | `31.4` | AB zero point of the Kron image unit (31.4 for nJy, 28.9 for 10 nJy), the unit of every flux that abckron measures and writes (`total`, `total_err`, `u`, `su`); checked against the Kron image's BUNIT (rtol 1e-3); m_u = zeropoint_ab - 2.5 lg max(u, 0.5 su) |

### [images]

Prepared images on one pixel grid. File names are relative to `dir`, `dir` to the config file. Read by noise, measure, inject, calibrate (PSF) and validate (closure fit).

| key | default | meaning |
|---|---|---|
| `dir` | `"."` | directory of the prepared images |
| `kron` | `"matched_optavg.fits"` | Kron image: PSF-matched inverse-variance average (nJy) |
| `kron_err` | `"matched_opterr.fits"` | 1-sigma error of the Kron image |
| `detect_sci` | `"optavg.fits"` | detection image (the S/N image is detect_sci / detect_err) |
| `detect_err` | `"opterr.fits"` | error of the detection image |
| `valid` | `"valid_pixels.fits"` | valid-pixel mask (nonzero = usable) |
| `psf_matched` | `"matched_psf.fits"` | PSF of the Kron image: growth curve EE(r) and its normalization |
| `psf_native` | `"native_effective_psf.fits"` | PSF of the detection image: rendering of injected sources |
| `segmap_noise` | `"segmap.fits"` | release segmentation; masks sources in the empty-aperture noise model |
| `section` | `[]` | `[x0, y0, nx, ny]`: use only this part of the images (zero-based pixels; positions in the output are relative to it). The measurements are those of a cutout: SEP's segmentation differs slightly from the whole image's, which changes the totals of individual sources within their errors (2000 x 2000 px of PRIMER-UDS: 6% of the sources by more than 10%). `[]`: the whole images |

### [catalog]

Release catalog: matching of the detections (`cat_id`), selection of the real sources used for the prior and the closure weights (`selected`), and the comparison with the release. Read by measure and check-catalog.

| key | default | meaning |
|---|---|---|
| `path` | `""` | catalog file with the columns `id`, `ra`, `dec` and those of `select` (an aperpy SUPER catalog, or the output of `abckron catalog` for SExtractor and DJA/grizli catalogs); empty: no match, `selected` = finite depth |
| `select` | `"use_phot == 1"` | selection, comparisons `column op number` joined by `and` (e.g. `use_phot == 1 and flag_star != 1`; `or` is not supported); checked when the config is loaded |
| `xy_offset` | `"wcs"` | `"wcs"` (catalog RA, Dec to pixels) or `[x0, y0]`, the zero-based origin of the prepared cutout in the catalog's pixel frame |
| `match_radius_pix` | `2.0` | nearest catalog position within this radius (pixels) |
| `flux_unit_njy` | `10.0` | catalog flux unit in nJy (aperpy: 10); `abckron check-catalog` compares the measured fluxes with the catalog's, converted to the Kron image unit |

### [photometry]

Aperture set and Kron parameters (as in the release's aperpy run) and the encircled-energy normalization. Read by measure, inject, calibrate and apply.

| key | default | meaning |
|---|---|---|
| `aperture_diameters_arcsec` | `[0.2, 0.32, 0.48, 0.7, 1.0, 1.4]` | circular aperture diameters; define `use_aper` and the measured columns `f_dXXX` |
| `ee_norm` | `"floors"` | `"floors"`: fit the normalization of the encircled-energy curve to `ee_floors` (MINERVA UDS LW: 0.95942); or a number |
| `ee_floors` | `[]` | release point-source floors 1/EE, one per aperture (from the catalog's `use_circle` rows: `abckron floors --catalog CAT` prints the line) |
| `kron_param` | `6.0` | Kron radius parameter |
| `kron_fact` | `2.5` | Kron factor |
| `kron_min` | `1.0` | minimum Kron radius |
| `conc_diameter_arcsec` | `0.20` | D of the concentration feature `conc` = log10 f(D) / f(conc_factor x D), both measured by abckron whatever the aperture set; about 1.3 FWHM of the PSF is a good choice (method v4.1; before it, `conc` was the first over the third aperture of the set) |
| `conc_factor` | `2.0` | ratio of the outer to the inner concentration aperture |

### [detection]

SEP detection with the release's aperpy settings. Read by measure and inject.

| key | default | meaning |
|---|---|---|
| `image` | `"linear"` | `"linear"`: the S/N image detect_sci / detect_err, filtered by SEP. `"chi_pos"`: detect_sci is the positive chi-mean of the `[multiband]` bands, each smoothed with the Gaussian of `filter_fwhm_pix` before they are combined; SEP runs without a filter, `thresh` is the threshold on that image, and there is no detect_err |
| `thresh` | `1.2` | absolute threshold on the S/N image |
| `minarea` | `3` | minimum isophotal area (pixels) |
| `filter_fwhm_pix` | `3.5` | FWHM of the Gaussian filter kernel (pixels) |
| `deblend_nthresh` | `32` | SEP deblending levels |
| `deblend_cont` | `0.0001` | SEP deblending contrast |
| `clean` | `false` | SEP cleaning |
| `pixstack` | `5000000` | SEP pixel stack |
| `sub_object_limit` | `4096` | SEP sub-object limit |
| `tile_pix` | `0` | reserved for tiled detection, which is not implemented: must be 0 (the config is rejected otherwise) |
| `tile_margin_pix` | `400` | reserved for tiled detection: must be 400 |

### [noise]

Empty-aperture noise model of the Kron image. Read by noise; `depth_radius_pix` also by measure and inject.

| key | default | meaning |
|---|---|---|
| `radii_pix` | `[1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.75, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 35.0, 40.0]` | aperture radii of the model (pixels) |
| `n_apertures` | `30000` | number of empty-aperture positions |
| `seed` | `20261205` | random seed of the positions |
| `edge_pix` | `60` | minimum distance of an aperture center from the image border (pixels; invalid pixels are excluded by the mask) |
| `mask_dilate_iter` | `3` | dilation iterations of the source mask from `segmap_noise` |
| `powerlaw_from_pix` | `10.0` | sigma(r) from a power law beyond this radius (pixels) |
| `depth_radius_pix` | `10.0` | local depth factor: median Kron-image error within this radius over err_ref |
| `err_ref_stride` | `97` | err_ref is the median error of every n-th valid pixel |
| `clip_nmad` | `5.0` | clip of the empty-aperture fluxes (NMAD units) |

### [features]

Geometry of the contamination features (pixels). Read by measure and inject.

| key | default | meaning |
|---|---|---|
| `annulus_width_pix` | `10.0` | width of the `zamp_iso` annulus r_iso .. r_iso + width |
| `min_radius_pix` | `2.5` | lower radius of the annuli and of the own-segment dipole |
| `window_pix` | `40.0` | half size of the segment cutout; `d_seg` is capped here (whole pixels) |

### [method]

Definitions of u and v, the environment classes, the Kron-free rule, the halo guard and the estimator. Read by calibrate and apply (stored in the model).

| key | default | meaning |
|---|---|---|
| `nofill` | `true` | Kron flux without masked-area fill (`f_auto_nofill`) |
| `kron_floor_pix` | `2.5` | Kron radius floor: below this radius (one of the aperture radii; 2.5 = the 0.20" aperture) the circular flux at that radius replaces the Kron flux; 0: none |
| `max_aper_idx` | `2` | cap of the reference aperture index (2 = the 0.48" aperture) |
| `switch_max_snr` | `20.0` | EB-Kron: the crowding rule drops the Kron measurement only for sources with u/su below this (`inf`: at every S/N) |
| `crowd_rules` | `["d_seg", "zeta_iso", "mfrac_iso2"]` | EB-Kron: crowding rules, any of `d_seg`, `zeta_iso`, `mfrac_iso2` (a source is crowded if any rule fires) |
| `crowd_d_seg_pix` | `8.0` | `d_seg` rule: another segment within this distance (pixels) |
| `crowd_zeta_iso_crit` | `2.0` | `zeta_iso` rule: `zamp_iso` in noise units of the 0.70" circle above this |
| `crowd_mfrac_iso2_min` | `0.05` | `mfrac_iso2` rule: masked fraction of the 2 r_iso circle at least this |
| `crowd_norm_radius_pix` | `8.75` | radius of the circle whose noise is the unit of the `zeta_iso` rule (0.70" diameter) |
| `zeta_k_crit` | `1.8938012839175369` | environment cut on zeta_K (number, or `"calibrate"`: percentile of isolated G injections) |
| `zeta_k_percentile` | `99.0` | percentile of the zeta_k_crit rule |
| `halo_crit` | `0.53` | EB-Kron halo guard: zown / u above this drops the Kron measurement at any S/N |
| `halo_cap_idx` | `3` | sources flagged by the halo guard: reference aperture and prior area capped at this aperture (3 = 0.70") |
| `halo_u` | `"use_aper"` | denominator of zown / u: u in the uncapped aperture (`"use_aper"`) or in the capped reference aperture (`"reference"`) |
| `f_sys` | `[0.01, 0.02]` | fractional systematic errors of u and v, added in quadrature (ABC-Kron uses the first) |
| `depth_floor` | `0.0` | depth_eff = max(depth, depth_floor) for su, sv, zeta, S/N and area; a non-finite depth also takes the floor (finite total, `flag_depth`); 0: none (a non-finite depth then gives a NaN total) |
| `env_isolated_nn_rk` | `3.0` | environment 0 (isolated) needs the nearest detection beyond this many Kron radii (and a Kron masked fraction < 1e-3); at least 1.5 |
| `max_aper_snr` | `inf` | the reference aperture is capped at `max_aper_idx` only for sources whose S/N in the uncapped aperture is below this (inf: every source) |
| `estimator` | `"eb"` | `"lookup"`: ABC-Kron (`[lookup]`; needs R injections for the calibration); `"eb"`: EB-Kron (`docs/eb_kron.md`). The default `"eb"` keeps the meaning of configurations without the key; the `abckron init` template sets `"lookup"` |
| `ref_aper_iso_div` | `0.0` | > 0: the reference aperture radius is r_iso / this value (Labbe et al. 2003; r_iso = sqrt(A_iso / pi)), with the flux interpolated linearly in log r between the catalog apertures and no `max_aper_idx` cap; sources flagged by the halo guard stay capped at `halo_cap_idx`. 0: the catalog aperture with the caps |
| `ref_aper_iso_scope` | `"all"` | sources that use the isophotal reference aperture when `ref_aper_iso_div` > 0: `"all"`, or `"crowded"` (sources for which a crowding rule fires) |

### [prior]

EB-Kron prior g(c | m_u, log10 A), a nonparametric maximum-likelihood estimate. Read by calibrate (fit) and apply (area definition).

| key | default | meaning |
|---|---|---|
| `mag_centers` | `{ start = 19.0, stop = 31.5, step = 0.5 }` | magnitude centers `{ start, stop, step }` or `"auto"` (0.1 to 99.9 percentiles of m_u, step 0.5, rounded outward) |
| `area_centers_log10pix` | `{ start = 0.5, stop = 3.75, step = 0.25 }` | log10 area centers (pixels) `{ start, stop, step }` or `"auto"` (step 0.25) |
| `kernel_mag` | `0.4` | Gaussian cell kernel in magnitude |
| `kernel_area_dex` | `0.15` | Gaussian cell kernel in log10 area (dex) |
| `n_iter` | `250` | maximum EM iterations per cell |
| `tol_gap` | `0.0` | stop a cell when the NPMLE duality gap is below this; 0: always `n_iter` (the final gap of every cell is logged and stored in `calibration.json` either way) |
| `area` | `"iso"` | `"iso"`: A_iso; `"isodep"`: A' = A_iso depth_eff^beta |
| `beta` | `0.0` | depth exponent of A' (number or `"calibrate"`; must be 0 with `iso`) |
| `halo_area_cap` | `"before_rescale"` | sources flagged by the halo guard have A_iso capped at the `halo_cap_idx` circle (240 pixels) before the depth rescaling; `"after_rescale"` caps A' at the same circle again after it |
| `em_init` | `"uniform"` | start of the EM in each cell: `"uniform"`, or `"mag_marginal"` (the prior g(c | m) of the cell's magnitude) |
| `em_exclude_flat` | `false` | fit on the sources with a Kron measurement only |
| `start_floor` | `1e-12` | floor of the `mag_marginal` EM start, renormalized; without a floor, cells can become undefined; recorded in `calibration.json` |
| `beta_fit` | `{ rule = "binned_slope", mag_range = [22.75, 26.75], snr_min = 5.0, depth_split = 0.8, n_depth_bins = 10 }` | rule of `beta = "calibrate"` (inline table, keys below) |

Inline table `beta_fit`:

| key | default | meaning |
|---|---|---|
| `rule` | `"binned_slope"` | `"binned_slope"` (slope of the area residual against depth) or `"region_ratio"` (deep and shallow regions; MINERVA UDS LW: 0.528) |
| `mag_range` | `[22.75, 26.75]` | m_u range of the beta rules |
| `snr_min` | `5.0` | minimum catalog S/N of the beta rules |
| `depth_split` | `0.8` | deep/shallow split of `region_ratio` |
| `n_depth_bins` | `10` | quantile bins in lg depth_eff of `binned_slope` |

### [kernel]

EB-Kron error kernel of the Kron residual. Read by calibrate.

| key | default | meaning |
|---|---|---|
| `mode` | `"frozen"` | `"frozen"` (read `path`, run the tail test), `"fit"` (fit on G injections) or `"gaussian"`; `abckron calibrate --kernel` overrides it |
| `path` | `""` | frozen kernel file (JSON written by `abckron calibrate`, or the older kernel format) |
| `size_edges_pix` | `[0.0, 8.0, 16.0]` | lower edges of the Kron-radius classes (pixels; the last class is open) |
| `n_comp` | `3` | mixture components of a fit (1 to 3) |
| `n_iter` | `500` | EM iterations of a fit |
| `min_n` | `100` | residuals per cell: cells with fewer are widened to adjacent sizes (fit) or not tested (tail test) |
| `max_sys_ratio` | `0.5` | kernel rows need 0.02 |v| / k0 below this |
| `cells` | `{ env0 = "mixture", env1 = "mixture", env2 = "mixture" }` | form per environment class (inline table): `"mixture"`, or `"gaussian_moments"` (one Gaussian with the mixture's mean and variance) |

Inline table `cells`:

| key | default | meaning |
|---|---|---|
| `env0` | `"mixture"` | isolated class |
| `env1` | `"mixture"` | mild class |
| `env2` | `"mixture"` | crowded class |

### [errors]

EB-Kron error inflation. Read by calibrate and apply.

| key | default | meaning |
|---|---|---|
| `inflation` | `"none"` | `"none"`, `"calibrate"` (f_err per class from R injections) or four numbers (env 0, env 1, env 2 with Kron used, Kron dropped) |

### [flags]

Thresholds of the output flags; no total depends on them. Read by apply.

| key | default | meaning |
|---|---|---|
| `kron_masked_d_seg_pix` | `2.5` | `flag_kron_masked`: d_seg below this ... |
| `kron_masked_frac` | `0.5` | ... or Kron masked fraction at least this |
| `depth_below` | `0.3` | `flag_depth`: depth below this (or not finite) |
| `prior_sparse_n_eff` | `5.0` | EB-Kron `flag_prior_sparse`: fewer than this many real sources with a Kron measurement effectively at the prior cell of the source |

### [prepare]

Settings of `abckron prepare`, which writes the images of `[images]` from one science and one weight image per band
on a common pixel grid (`src/abckron/prepare.py`; docs/inputs.md). Needs photutils (`pip install abckron[prepare]`).

| key | default | meaning |
|---|---|---|
| `input_dir` | `""` | directory of the band images, relative to the config file |
| `input_pattern` | `"{band}_{kind}.fits"` | file names; `kind` is `sci` or `wht` |
| `bands` | `[]` | bands to stack; the last one is the PSF-matching target and the band in which PSF stars are selected |
| `unit_njy` | `10.0` | unit of the science images in nJy, checked against each one's BUNIT; weights are divided by its square |
| `background_mesh_pix` | `256` | SEP background mesh (3 x 3 filter) on pixels outside dilated sources; 0 disables the subtraction |
| `valid_weight_fraction` | `0.2` | valid pixels: all bands have data and the binned median weight of the reference band is at least this fraction of its 99th percentile |
| `valid_bin_pix` | `16` | bin size of that median |
| `erode_pix` | `101` | erosion of the valid mask (pixels) |
| `psf_half_pix` | `50` | PSF image side 2 psf_half_pix + 1 |
| `star_mag` | `[20.0, 26.0]` | PSF stars: AB magnitude within 12 pixels |
| `star_concentration` | `[0.47, 0.53]` | PSF stars: f(2 px) / f(5 px) in the reference band (NIRCam LW at 0.04" per pixel) |
| `star_min_snr` | `50.0` | PSF stars: S/N of the flux within 10 pixels in the reference band; fainter stars add noise and background errors to the PSF wings |
| `star_isolation_pix` | `40.0` | PSF stars: no detection brighter than 5% of the star within this distance |
| `min_stars` | `5` | fewer PSF stars is an error |
| `match_regularization` | `1e-4` | regularization of the Wiener matching kernel (photutils `make_wiener_kernel`, Laplacian penalty) |

### [multiband]

The bands behind a multi-band detection image (`[detection] image = "chi_pos"`; `src/abckron/multiband.py`; needs
onecat). The positive chi-mean is not linear in the data, so fluxes are measured on the Kron image, the flux stack of
the same bands, and every injection adds its source to each band and rebuilds both images in its stamp. The bands
are background-subtracted, PSF-matched to one PSF and on the pixel grid of the prepared images. `abckron prepare`
writes the prepared images from them (valid pixels from `[prepare] valid_weight_fraction`, `valid_bin_pix` and
`erode_pix`, applied to the Kron image's inverse variance). Read by prepare and inject; unused with
`image = "linear"`.

| key | default | meaning |
|---|---|---|
| `dir` | `""` | directory of the band images, relative to the config file |
| `bands` | `[]` | band names (ACS and NIRCam names for the population mix, e.g. `f444w`) |
| `sci` | `"{band}_sci.fits"` | science image of a band |
| `wht` | `"{band}_wht.fits"` | inverse-variance weight of a band |
| `psf` | `""` | the one PSF of the bands (file in `dir`, odd square); copied to psf_matched and psf_native |
| `unit_njy` | `1.0` | unit of the band science images (onecat: and of the Kron bands) in nJy, checked against each one's BUNIT; an injection converts it to the Kron image unit of `[field] zeropoint_ab` |
| `kron_weights` | `[]` | weight t_b of each band in the Kron image, sum t_b sci_b / rms_b^2 / sum t_b^2 / rms_b^2; `[]`: 1 for every band redward of 1 micron, else 0 |
| `sed` | `"population"` | SED of an injected source: `"population"` (a class of onecat's population mix, drawn at the source's magnitude; design column `sed_u`, output column `sed_class`) or `"flat"` (flat f_nu) |

### [lookup]

ABC-Kron (estimator `"lookup"`): total = u x c, with log10 c the weighted median of the regression-adjusted
log10(true total / u) of the k closure-weighted R injections nearest in the standardized features; the error
follows from their 16th-84th percentiles, with `f_sys[0]` in quadrature (`docs/method.md`).

| key | default | meaning |
|---|---|---|
| `features` | `["m_u", "lsn", "lc", "zeta", "mfrac", "ldseg", "zown", "conc"]` | m_u: magnitude of u; lsn: log10 S/N of u; lc: log10 Kron total / u; zeta: arcsinh zeta_K; mfrac: Kron masked fraction; ldseg: log10 distance to the nearest other segment; zown: arcsinh own-segment dipole / u; conc: log10 f_D020 / f_D048 |
| `k` | `100` | neighbors |
| `local_linear` | `true` | local-linear regression adjustment: within each neighborhood, a weighted least-squares fit of log10 c on the features shifts each neighbor's value to the source's features before the median |
| `sparse_reach` | `1.0` | `flag_lookup_sparse` where the k-th neighbor is farther than this times the 99th percentile of the training rows' own k-th-neighbor distance |

### [inject]

Source injection. Read by inject; `stamp_half_pix` also by measure (stamp of the zown feature of real sources).

| key | default | meaning |
|---|---|---|
| `stamp_half_pix` | `160` | stamp half size: one source per (2 half + 1)^2 stamp; also the zown stamp of real sources |
| `edge_margin_pix` | `170` | positions at least this far from the image edge |
| `block_pix` | `1500` | side of the sky blocks, the resampling unit of the bootstrap in validate; the image should hold at least 4 x 4 blocks (with fewer than 8, `inject` warns and `validate` gives no bootstrap intervals) |
| `match_radius_pix` | `3.0` | detection within this distance of the true position |
| `absorbed_flux_share` | `0.5` | the matched detection counts as an existing object when a detection in the image without the injection, within the match radius, carries more than this share of its flux |
| `G` | `(table)` | design G (profile grid), keys below |
| `R` | `(table)` | design R (realistic proposal), keys below |
| `T` | `(table)` | design T (real galaxies as templates, optional), keys below |

### [inject.G]

Design G: points and single Sersic profiles sampled in true S/N.

| key | default | meaning |
|---|---|---|
| `point_frac` | `0.2` | fraction of point sources |
| `re_arcsec` | `[0.02, 1.0]` | log-uniform r_e range |
| `n_sersic` | `[1.0, 4.0]` | uniform Sersic index range |
| `q` | `[0.3, 1.0]` | uniform axis-ratio range |
| `snr` | `[1.5, 20.0, 500.0]` | log-uniform S/N: low, faint-branch high, high |
| `faint_frac` | `0.6` | fraction drawn on the faint branch |
| `snr_aperture_idx` | `0` | aperture of the target S/N (0 = D020) |

### [inject.R]

Design R: steep counts and a broad size-magnitude relation; set `mag` to the field's depth.

| key | default | meaning |
|---|---|---|
| `mag` | `[21.0, 31.5]` | total AB magnitude range; upper limit: the field's 5-sigma point-source depth in the smallest aperture + 2.2 mag (MINERVA 29.3 + 2.2) |
| `count_slope` | `0.25` | p(m) ~ 10^(count_slope m) |
| `point_frac` | `0.07` | fraction of point sources |
| `re_pivot_mag` | `27.0` | pivot magnitude of the size relation |
| `re_at_pivot_arcsec` | `0.15` | median r_e at the pivot |
| `re_mag_slope` | `-0.1` | dex per magnitude |
| `re_scatter_dex` | `0.35` | log-normal size scatter |
| `re_clip_arcsec` | `[0.01, 2.0]` | r_e clip |
| `n_sersic_weights` | `[0.55, 0.3, 0.15]` | weights of the Sersic-index ranges |
| `n_sersic_ranges` | `[[0.8, 1.5], [1.5, 2.5], [2.5, 4.0]]` | uniform ranges of the Sersic index |
| `q` | `[0.25, 1.0]` | uniform axis-ratio range |
| `large_frac` | `0.0` | fraction of the galaxies drawn instead with r_e log-uniform in `large_re_arcsec` (oversamples large galaxies so the lookup has look-alikes for them; the closure weights use the mixture density, so the weighted population is unchanged). Leave at 0 unless the R sample lacks large galaxies: `flag_lookup_sparse` set for many real sources with a large Kron / u at low S/N, or a size curve in the report that falls with r_e. |
| `large_re_arcsec` | `[0.3, 1.5]` | r_e range of the large-galaxy component |

### [inject.T]

Design T (optional, not used by the default calibration): real galaxies as templates. `abckron templates` builds a
library from one or more fields; `abckron inject --design T` injects them (`abckron.inject.templates`).

| key | default | meaning |
|---|---|---|
| `library` | `""` | library directory written by `abckron templates` (relative paths from the config's directory) |
| `factors` | `[2.0, 4.0, 8.0]` | dimming factors f, drawn uniformly |
| `size_slope` | `0.25` | the parent is shrunk by f^(-size_slope) at fixed flux (r ~ L^0.25; Bouwens et al. 1998 cloning), then convolved with the kernel that takes the shrunk parent PSF to this field's PSF; 0: no resizing |
| `orientations` | `8` | 1, 4 (90-degree rotations) or 8 (rotations and a flip); exact pixel operations |
| `snr_min` | `20.0` | library parents: S/N of u at least this |
| `env_max` | `1` | library parents: kernel environment class at most this (0 isolated, 1 mild) |
| `r_kron_max_pix` | `25.0` | library parents: R_K at most this (sets the cutout size) |
| `truth_rk` | `2.0` | truth F(r) / EE(r) in a circle of r = max(truth_rk R_K, truth_min_pix), divided by f |
| `truth_min_pix` | `6.0` | smallest truth radius |
| `n_max_per_field` | `3000` | at most this many parents per field (random subset) |

### [validate]

Scoring of injection sets. Read by validate and calibrate (closure weights of the f_err sets).

| key | default | meaning |
|---|---|---|
| `snr_bins` | `[5.0, 7.0, 10.0, 20.0, 50.0, 100.0, 1000000000.0]` | S/N bin edges of the per-bin rates, medians and MAD0 |
| `snr_thresholds` | `[5.0, 20.0]` | headline rates at S/N >= each threshold |
| `size_classes_arcsec` | `[0.1, 0.3]` | compact (r_e <= first) and intermediate (<= second) classes; larger is large |
| `closure` | `"frozen"` | R weights: `"frozen"` (`closure_params`), `"fit"` (grid search against the real catalog) or `"none"` |
| `closure_params` | `{ alpha = 0.25, r27_arcsec = 0.13, sigma_dex = 0.25, f_point = 0.03 }` | frozen target population (inline table: `alpha`, `r27_arcsec`, `sigma_dex`, `f_point`) |
| `closure_grid` | `{ alpha = [0.15, 0.2, 0.25, 0.3, 0.35], r27_arcsec = [0.05, 0.07, 0.1, 0.13, 0.16, 0.2], sigma_dex = [0.15, 0.2, 0.25, 0.3], f_point = [0.03, 0.07, 0.15] }` | grid of the fit (same keys, lists) |
| `n_boot` | `2000` | paired block-bootstrap draws |
| `boot_seed` | `7` | bootstrap seed |

Inline table `closure_params`:

| key | default | meaning |
|---|---|---|
| `alpha` | `0.25` | counts slope of the target |
| `r27_arcsec` | `0.13` | median r_e at m = 27 |
| `sigma_dex` | `0.25` | size scatter |
| `f_point` | `0.03` | point-source fraction |

Inline table `closure_grid`:

| key | default | meaning |
|---|---|---|
| `alpha` | `[0.15, 0.2, 0.25, 0.3, 0.35]` | counts slope of the target |
| `r27_arcsec` | `[0.05, 0.07, 0.1, 0.13, 0.16, 0.2]` | median r_e at m = 27 |
| `sigma_dex` | `[0.15, 0.2, 0.25, 0.3]` | size scatter |
| `f_point` | `[0.03, 0.07, 0.15]` | point-source fraction |

### [pipeline]

`abckron run` injection sets; no total depends on them.

| key | default | meaning |
|---|---|---|
| `n_inject_G` | `12000` | trials per G set |
| `n_inject_R` | `12000` | trials per R set (the `abckron init` template sets 96,000, which the ABC-Kron lookup needs) |
| `seeds_calibrate` | `[101, 102]` | seeds of the G and R calibration sets |
| `seeds_validate` | `[201, 202]` | seeds of the fresh G and R validation sets |
| `workers` | `1` | injection processes (one numerical thread each); the template sets 8, the budget of an 8-core machine |

## Other pixel scales

The defaults assume 0.04" pixels and a PSF matched to F444W, as in MINERVA. Keys in arcsec (`aperture_diameters_arcsec`,
the injection sizes `re_arcsec`, `re_at_pivot_arcsec`, `re_clip_arcsec`, `size_classes_arcsec`, `r27_arcsec`)
convert with `pixel_scale_arcsec`. Keys in pixels do not, and have to be multiplied by 0.04 / scale (and
checked against the PSF) for another scale:

| key | MINERVA value | scales with |
|---|---|---|
| `[method] kron_floor_pix` | 2.5 (the D020 radius) | must equal one of the aperture radii in pixels (0.1 arcsec / scale), or 0 |
| `[method] crowd_d_seg_pix`, `crowd_norm_radius_pix` | 8.0, 8.75 (the D070 radius) | pixel scale |
| `[features] annulus_width_pix`, `min_radius_pix`, `window_pix` | 10, 2.5, 40 | pixel scale |
| `[kernel] size_edges_pix` | 0, 8, 16 | pixel scale (Kron-radius classes) |
| `[noise] radii_pix`, `powerlaw_from_pix`, `depth_radius_pix`, `edge_pix`, `mask_dilate_iter` | | pixel scale |
| `[detection] filter_fwhm_pix`, `minarea` | 3.5, 3 | copied from the release's aperpy settings |
| `[inject] stamp_half_pix`, `edge_margin_pix`, `block_pix`, `match_radius_pix` | 160, 170, 1500, 3.0 | pixel scale; the stamp must hold the largest injected profile |
| `[catalog] match_radius_pix`, `[flags] kron_masked_d_seg_pix` | 2.0, 2.5 | pixel scale |

Constants in the code that are also in pixels: `constants.d_seg_nan` (40, equal to `window_pix`), `r_kron_nan_pix`
(2.5) and `r_kron_min_pix` (1), stored in every model file; `features.MIN_ANNULUS_PIX` (12); the growth-curve grid
`psf.R_GRID_PIX` (to 50 px); and the closure-fit histogram of `validate.CLOSURE_LOG_A_EDGES` (lg of the SEP
semi-major axis in pixels). They are correct at 0.04 arcsec; a field at another scale needs them checked
(the method constants change the model format). `[inject] stamp_half_pix` is also the stamp of the `zown`
feature of real sources (`abckron measure`), so it changes real totals too; this is why the injection stamp and
the real stamp are one key.

