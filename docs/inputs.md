# Input images

abckron works on prepared images that share one pixel grid and WCS. The file names are given by the `[images]`
keys of the configuration (`docs/config.md`). `abckron config F.toml --local L.toml --check` checks that the files
exist, have the same shape, carry the configured pixel scale in their WCS, and that the PSFs are odd squares.

## Files

| key | example file | content | used for |
|---|---|---|---|
| `kron` | `matched_optavg.fits` | Kron image: inverse-variance mean of the bands after matching each band's PSF to the reddest band (F444W for the LW stack), in the flux unit of `[field] zeropoint_ab` (nJy for 31.4) | photometry, local depth, features |
| `kron_err` | `matched_opterr.fits` | 1-sigma error of the Kron image per pixel; 0 or non-finite where there are no data | as `kron`; the local depth is its median within 10 pixels |
| `detect_sci` | `optavg.fits` | detection image: inverse-variance mean of the native (unmatched) bands, as used for the release catalog | detection |
| `detect_err` | `opterr.fits` | 1-sigma error of the detection image | detection |
| `valid` | `valid_pixels.fits` | 1 where all bands have data, eroded inward (for example by a 101 x 101 pixel minimum filter), 0 elsewhere | positions of empty apertures and injections |
| `psf_matched` | `matched_psf.fits` | PSF of the Kron image: unit sum, odd square, peak in the central pixel | encircled-energy curve EE(r) |
| `psf_native` | `native_effective_psf.fits` | PSF of the detection image (weighted mean of the native band PSFs), same format | rendering of injected sources |
| `segmap_noise` | `segmap.fits` | segmentation map of the release on the same grid (> 0 inside sources) | masking of sources when the empty-aperture noise is measured |

The release catalog (`[catalog] path`) is optional: an aperpy SUPER catalog, or a SExtractor or DJA/grizli catalog
converted by `abckron catalog` (`abckron run --catalog` converts it automatically; `abckron.catalogs`). With it, `measure` matches each
detection to a catalog row (`cat_id`) and selects the rows used for the closure weights (`[catalog] select`,
default `use_phot == 1`), and `check-catalog` compares the measurements with the release (aperpy catalogs only). Catalog positions are
converted from RA and Dec with the WCS of the Kron image (`xy_offset = "wcs"`) or shifted from mosaic pixels by the
cutout origin (`xy_offset = [x0, y0]`).

## Preparation of the MINERVA images

The MINERVA UDS LW files were made from the v1.2 mosaics (F277W, F356W, F444W; science images in units of 10 nJy
and inverse-variance weights) and the empirical PSFs of the release, for a 7500 x 7500 pixel cutout at 0.04"
per pixel:

1. Each band's science and weight images are cut to the cutout (memory-mapped) and converted to nJy (science
   times 10, weight divided by 100). Pixels without finite science or a positive weight get science 0 and
   weight 0.
2. Detection image: `optavg` = sum_b (sci_b w_b) / sum_b w_b and `opterr` = 1 / sqrt(sum_b w_b), the aperpy
   inverse-variance mean of the native bands. `native_effective_psf` is the mean of the band PSFs weighted by
   each band's median weight.
3. Kron image: F277W and F356W are matched to F444W with Wiener kernels (photutils `make_wiener_kernel`,
   regularization 1e-4, Laplacian penalty; the matched PSFs agree with F444W within 2% in encircled energy). The
   science image and the error amplitude 1 / sqrt(w_b) are convolved with the kernel (weights 1 / (kernel
   convolved with the error)^2, as in aperpy's `convolve_images`) and averaged as in step 2: `matched_optavg`,
   `matched_opterr`. `matched_psf` is the weighted mean of the matched band PSFs, normalized to unit sum.
4. `valid_pixels`: pixels with data in all three bands, eroded by a 101 x 101 pixel square so that apertures,
   injection stamps and the local depth do not reach the coverage edge.
5. `segmap`: the release segmentation map cut to the same pixels.

The pixel-based configuration keys (feature radii, kernel size classes, crowding distances) assume 0.04" pixels
and a matched PSF similar to F444W; see "Other pixel scales" in `docs/config.md` before using another scale.

## A multi-band detection image

With `[detection] image = "chi_pos"` the detection image is the positive chi-mean C of the bands of `[multiband]`
(onecat `ChiMeanImage`: the S/N image of every band smoothed with the Gaussian of `filter_fwhm_pix`, scaled to
unit noise, negatives set to zero, squared, summed over the bands and standardized for the number of bands with
data). C is not linear in the data, so the two roles of the images are split:

| image | role |
|---|---|
| C (`detect_sci`, with `<name>_meta.json`) | detection: SEP without a filter at `[detection] thresh`; segments, centroids and shapes |
| Kron image (`kron`, `kron_err`) | Kron radius, fluxes, depth and every feature, as with a linear detection image |

The Kron image is the flux stack of the same bands with the weights t_b of `[multiband] kron_weights`:

    F = sum_b t_b sci_b / rms_b^2 / sum_b t_b^2 / rms_b^2

Totals and magnitudes refer to F. `abckron prepare` writes C, the Kron image and its error, the valid-pixel mask,
the segmentation map for the noise model and the PSF from the bands; there is no `detect_err`. The bands must be
background-subtracted, on one pixel grid and PSF-matched to the one PSF of `[multiband] psf`.

An injection adds its source to every band and rebuilds C and its model in F inside the stamp, with the noise
scales that `prepare` stored with C. A source of total flux F in the Kron image has the band fluxes

    f_b = F sed_b / F(sed)

where F(sed) is the stack formula above applied to the SED with the rms of the stamp center. The SED is flat in
f_nu (`sed = "flat"`) or one of the classes of onecat's population mix, drawn at the source's magnitude
(`sed = "population"`; the class is recorded in `sed_class`).

Limits: one PSF for all bands; the template design T is not implemented for this option; the detection image must
be built as the catalog's own detection image was (bands, kernel, noise scales, threshold), which is checked by
comparing the detections of `abckron measure` with the catalog. One injection smooths every band's stamp twice:
about 8 ms per band on a laptop core (0.06 s per injection with eight bands).

## Over-subtracted backgrounds

The background subtraction of the mosaics should leave the outer parts of galaxies intact. For isolated bright
galaxies, the PSF-corrected aperture flux F(r) / EE(r) relative to its value at 3 R_K is:

| field | 2 R_K | 4 R_K | 30 px |
|---|---|---|---|
| MINERVA UDS LW | 1.010 | 1.010 | 1.000 |
| MINERVA UDS F444W | 1.007 | 1.005 | 1.000 |
| UNCOVER A2744 LW (v6.0 bCG-subtracted mosaics) | 1.081 | 0.960 | 0.987 |
| GLIMPSE AS1063 LW (DJA grizli v7.5 mosaics) | 1.115 | 0.878 | 0.894 |

In MINERVA the curve is flat within 1% beyond 2 R_K. In the UNCOVER and GLIMPSE cutouts, which lie at least 1.5'
from the cluster centers, F(r) / EE(r) decreases by about 10% between 2 and 4 R_K: the background around galaxies
is over-subtracted. A SEP background with meshes of 64-256 pixels removes at most 1.4% of the flux of a Sersic
galaxy with r_e = 0.8" within 4 R_K, so the effect comes from the background procedures of these reductions.

abckron uses the images as delivered. Regional negative backgrounds are present in the injections as well, so
their average effect is part of the calibration. The over-subtraction of a galaxy's own outer light is not
reproduced by the injections, and totals of extended galaxies in such images are low by the amount removed.
Possible remedies lie with the image reduction: a background estimate with generous source masks and a large mesh,
or an empirical correction derived from the mean profiles of isolated galaxies.

## Memory

`noise` and `measure` read the images into memory: about 25 and 30 bytes per pixel, i.e. 1.7 GB for a 7500 x 7500
pixel image and about 12 GB for 20,000 x 20,000 pixels. Larger mosaics have to be measured in cutouts. `inject`
memory-maps the images and reads one 321 x 321 pixel stamp per trial.
