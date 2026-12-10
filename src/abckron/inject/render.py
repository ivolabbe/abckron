"""Pixel-integrated unit-total Sersic injections convolved with a finite PSF.

Moved to onecat (onecat.inject.render; user decision 2026-12-11: onecat is the home for injection). This module
re-exports it, so `abckron.inject.render` keeps working.
"""
from onecat.inject.render import (  # noqa: F401
    CENTRAL_HALF_PIX,
    EDGE_EXACT_PIX,
    MIDPOINT_TOL,
    _check_source,
    _convolve_same,
    _intrinsic,
    _pixel_fraction,
    _point_stamp,
    render_angular_source,
    render_source,
    render_unit_pair,
)
