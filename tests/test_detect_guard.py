"""SEP buffer overflows in detection are retried with larger buffers; results equal a single large-buffer call."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from abckron.config import DetectionConfig
from abckron.detect import OVERFLOW_RETRIES, detect


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    """A bright extended object with 60 compact neighbors in noise (S/N units)."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:300, :300]
    img = 30 * np.exp(-((xx - 150) ** 2 + (yy - 150) ** 2) / (2 * 50.0 ** 2))
    for x, y in rng.uniform(100, 200, (60, 2)):
        img += 20 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8)
    return (img + rng.normal(0, 1, img.shape)).astype(np.float32)


def test_overflows_are_retried_and_give_the_same_detections(image, caplog):
    ref, ref_seg = detect(image, DetectionConfig())
    for small in (dataclasses.replace(DetectionConfig(), pixstack=2000),
                  dataclasses.replace(DetectionConfig(), sub_object_limit=8)):
        objs, seg = detect(image, small)
        assert len(objs) == len(ref) and np.array_equal(seg, ref_seg)
        assert np.allclose(objs["x"], ref["x"]) and np.allclose(objs["flux"], ref["flux"])
    assert "pixel buffer full" in caplog.text and "deblending overflow" in caplog.text


def test_overflow_beyond_the_retries_raises(image):
    tiny = dataclasses.replace(DetectionConfig(), pixstack=10)
    with pytest.raises(RuntimeError, match=f"after {OVERFLOW_RETRIES} increases"):
        detect(image, tiny)


def test_detect_stamp_above_threshold_everywhere() -> None:
    """A stamp that is above the threshold almost everywhere (a cluster core or a bright halo) overflows a buffer of
    the image size (astroweaver, ivolabbe/abckron#1); detect() retries with cfg.pixstack and detects it."""
    det = (3.0 + np.random.default_rng(1).normal(0, 1, (321, 321))).astype(np.float32)
    objs, seg = detect(det, DetectionConfig())
    assert len(objs) > 0 and (seg > 0).mean() > 0.9
