"""ABC-Kron takes its injection rendering and placement from onecat (onecat.inject, moved there 2026-12-11).

Smoke test of the link: the names ABC-Kron imports are onecat's objects, and positions, sky blocks and the train/test
split reproduce the numbers of the pre-move code (abckron 6e4572b, v0.6.1) draw for draw.
"""
import numpy as np
import pytest

onecat = pytest.importorskip("onecat")

from abckron.inject import design, render  # noqa: E402


def test_render_is_onecat():
    import onecat.inject.render as oc_render
    for name in ("render_source", "render_angular_source", "render_unit_pair", "_pixel_fraction"):
        assert getattr(render, name) is getattr(oc_render, name)


def test_positions_reproduce_v061():
    valid = np.ones((300, 400), bool)
    valid[:50, :120] = False
    x, y = design._positions(np.random.default_rng(2026), 8, valid, 20)
    np.testing.assert_allclose(x, [84.416533, 250.36874, 188.216624, 153.38019, 147.77024, 304.586569, 345.851781,
                                   83.847149], atol=1e-6)
    np.testing.assert_allclose(y, [227.340202, 177.744516, 109.72615, 266.173146, 166.478117, 132.518312, 254.116896,
                                   103.028869], atol=1e-6)


def test_blocks_and_split_reproduce_v061():
    x, y = np.array([10.0, 150.0, 390.0]), np.array([5.0, 150.0, 290.0])
    assert design.block_ids(x, y, 400, 100).tolist() == [0, 5, 11]
    assert design.train_test_split(x, y, 100).tolist() == ["train", "train", "test"]
