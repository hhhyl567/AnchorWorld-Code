"""width_from_ink: ink width directly drives the 3D band width (core/topo_field.py)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.topo_field import skeleton_distance_weights


def _make_map(tmp_path, widths):
    """Three horizontal bands, centered in y in three segments, with pixel widths given by widths."""
    S = 256
    img = np.full((S, S, 3), 255, dtype=np.uint8)
    xs = np.array_split(np.arange(S), len(widths))
    for wdt, xseg in zip(widths, xs):
        y0, y1 = S // 2 - wdt // 2, S // 2 + wdt // 2
        img[y0:y1, xseg[0]: xseg[-1] + 1] = 0
    p = tmp_path / "m.png"
    Image.fromarray(img).save(p)
    return str(p)


def _w_at(path, y_frac, x_frac, **kw):
    planar = np.array([[x_frac * 3.0, y_frac * 3.0]])  # extent=3
    return float(skeleton_distance_weights(path, "black", planar, extent=3.0, **kw)[0])


def test_ink_width_controls_band(tmp_path):
    """Thin-segment bandwidth < thick-segment bandwidth; global half_width mode is unaffected."""
    path = _make_map(tmp_path, [6, 48])
    # extent=3, 256px → px_per_wvox = 256/3/64 ≈ 1.333; a 6px half-width ≈ 2.25 voxels
    # At 4 voxels off the line (≈5.3px): the thin segment should have w=0, the thick segment w=1
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    off = 5.3 / 256  # 5.3px converted to image fraction (planar y direction)
    w_thin = _w_at(path, 0.5 + off, 0.15, width_from_ink=True, width_scale=1.0, **kw)
    w_thick = _w_at(path, 0.5 + off, 0.85, width_from_ink=True, width_scale=1.0, **kw)
    assert w_thin == 0.0
    assert w_thick == 1.0
    # width_from_ink off: both segments behave the same (both decided by half_width)
    w1 = _w_at(path, 0.5 + off, 0.15, **kw)
    w2 = _w_at(path, 0.5 + off, 0.85, **kw)
    assert abs(w1 - w2) < 1e-6


def test_width_scale_shrinks(tmp_path):
    """width_scale=0.5 halves the effective half-width of the thick segment."""
    path = _make_map(tmp_path, [48])
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    # 48px band → half-width 24px ≈ 18 voxels; scale 0.5 → 9 voxels.
    # 12 voxels off the skeleton (≈16px): w=1 at scale=1, w=0 at scale=0.5
    off = 16.0 / 256
    w_full = _w_at(path, 0.5 + off, 0.5, width_from_ink=True, width_scale=1.0, **kw)
    w_half = _w_at(path, 0.5 + off, 0.5, width_from_ink=True, width_scale=0.5, **kw)
    assert w_full == 1.0
    assert w_half == 0.0


def test_min_half_width_floor(tmp_path):
    """A sub-voxel thin line is lifted to the min_half_width floor; the thick segment is unaffected."""
    path = _make_map(tmp_path, [4, 48])   # 4px → half-width 2px ≈ 1.5 voxels (sub-resolution)
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    # Thin segment: without a floor, w=0 outside 4px (band core is sub-voxel); floor=2.5 lifts it
    offs = [2.0, 3.0, 4.0]
    for offpx in offs:
        off = offpx / 256
        a = _w_at(path, 0.5 + off, 0.15, width_from_ink=True, **kw)
        b = _w_at(path, 0.5 + off, 0.15, width_from_ink=True,
                  min_half_width=2.5, **kw)
        assert b > a
    assert _w_at(path, 0.5 + 2.0/256, 0.15, width_from_ink=True,
                 min_half_width=2.5, **kw) == 1.0
    # Far away (5px, beyond floor+shoulder) both stay 0: the floor does not create an infinite band
    assert _w_at(path, 0.5 + 5.0/256, 0.15, width_from_ink=True,
                 min_half_width=2.5, **kw) == 0.0
    # Thick segment: the floor does not change it (48px half-width 24px ≈ 18 voxels > 2.5)
    off_far = 16.0 / 256
    w_a = _w_at(path, 0.5 + off_far, 0.85, width_from_ink=True, **kw)
    w_b = _w_at(path, 0.5 + off_far, 0.85, width_from_ink=True,
                min_half_width=2.5, **kw)
    assert abs(w_a - w_b) < 1e-6
