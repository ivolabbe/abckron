"""SEP source detection emulating the release's aperpy run.

Ported from the v03b study `common.detect` and `measure_real.main` (MINERVA UDS study code). aperpy detects on the noise-equalized detection image sci / err with an absolute
threshold after matched filtering with a Gaussian kernel; MINERVA v1.2: threshold 1.2, minarea 3,
FWHM 3.5 px, 32 deblending levels, contrast 1e-4, no cleaning.

SEP deblending is deterministic for a given image but not local: a source near the edge of a tile
can deblend differently from the same source in the full image (package plan R6). Measurement and
its golden tests therefore always use a fixed image extent.
"""
from __future__ import annotations

import functools
import logging

import numpy as np
import sep

from abckron.config import DetectionConfig

log = logging.getLogger(__name__)

# aperpy and the study convert the filter FWHM to a Gaussian sigma with 2.35 (not 2 sqrt(2 ln 2) =
# 2.3548); kept so that the filter kernel, and with it every detection, matches the release.
FWHM_PER_SIGMA = 2.35
FILTER_TYPE = "matched"          # aperpy's SEP filter type
OVERFLOW_RETRIES = 6             # SEP buffer overflows: double the exhausted limit at most this often (64x)


def native(a: np.ndarray, dtype: type = np.float32) -> np.ndarray:
    """C-contiguous copy in native byte order (FITS data are big-endian; SEP needs native order)."""
    return np.ascontiguousarray(np.asarray(a, dtype=dtype))


@functools.lru_cache(maxsize=None)
def detection_kernel(fwhm_pix: float) -> np.ndarray:
    """Gaussian filter kernel of the given FWHM (pixels), astropy's default size (8 sigma, odd).

    Built once per FWHM and cached (building it took 3.7 ms, a tenth of a stamp detection); read-only.
    """
    from astropy.convolution import Gaussian2DKernel  # imported here: abckron.apply does not need it

    kernel = np.array(Gaussian2DKernel(fwhm_pix / FWHM_PER_SIGMA, factor=1))
    kernel.setflags(write=False)
    return kernel


def detection_image(sci: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Noise-equalized detection image sci / err in float32; pixels without a finite ratio are 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        det = native(sci) / native(err)
    det[~np.isfinite(det)] = 0.0
    return det


def detect(det: np.ndarray, cfg: DetectionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Detect sources on a noise-equalized image.

    Args:
        det: detection image sci / err (any float dtype; passed to SEP as native float32).
        cfg: detection settings of the release.

    Returns:
        SEP object array (x, y, a, b, theta, tnpix, flux, flag, ...; zero-based pixels) and the
        segmentation map (int32), in which object i has the value i + 1.

    The whole image is detected at once (tiled detection is not implemented; `DetectionConfig` rejects
    `tile_pix` > 0). SEP allocates its pixel buffer on every call, so the buffer starts at `cfg.pixstack` capped
    at the image size (on a 321 x 321 px injection stamp the call takes 8 instead of 34 ms). SEP can need more
    buffer pixels than the image has, when nearly every pixel is above the threshold (stamps in the UNCOVER cluster
    core; ivolabbe/abckron#1). If SEP reports a
    full pixel buffer or a deblending overflow, the exhausted limit is raised (first to `cfg.pixstack`, then
    doubled) and the image detected again, at most OVERFLOW_RETRIES times, with a warning; without an overflow the
    detections are those of a single call.

    Raises:
        RuntimeError: the buffers are still too small after OVERFLOW_RETRIES increases.
    """
    stack, sub = int(min(cfg.pixstack, det.size)), int(cfg.sub_object_limit)
    image = native(det)
    kernel = detection_kernel(cfg.filter_fwhm_pix) if cfg.image == "linear" else None     # chi_pos: smoothed already
    for attempt in range(OVERFLOW_RETRIES + 1):
        sep.set_extract_pixstack(stack)
        sep.set_sub_object_limit(sub)
        try:
            objs, seg = sep.extract(image, cfg.thresh, err=None, minarea=cfg.minarea,
                                    filter_kernel=kernel, filter_type=FILTER_TYPE,
                                    deblend_nthresh=cfg.deblend_nthresh, deblend_cont=cfg.deblend_cont,
                                    clean=cfg.clean, segmentation_map=True)
            return objs, np.ascontiguousarray(seg, dtype=np.int32)
        except Exception as e:
            overflow = "pixel buffer full" in str(e) or "deblending overflow" in str(e)
            if overflow and attempt == OVERFLOW_RETRIES:
                raise RuntimeError(f"SEP buffers still too small after {OVERFLOW_RETRIES} increases (pixel buffer "
                                   f"{stack:,}, sub-objects {sub:,}): raise [detection] pixstack and "
                                   "sub_object_limit") from e
            if "pixel buffer full" in str(e):
                new = int(cfg.pixstack) if stack < cfg.pixstack else 2 * stack
                log.warning("SEP pixel buffer full at %d pixels (image %d x %d): detecting again with %d",
                            stack, *det.shape, new)
                stack = new
            elif "deblending overflow" in str(e):
                log.warning("SEP deblending overflow at %d sub-objects: detecting again with %d", sub, 2 * sub)
                sub *= 2
            else:
                raise
    raise AssertionError("unreachable")
