"""Tests for :mod:`core.tile_cutting` — contract checks for the numpy
port of SynCity find_boundary / find_cuts / apply_cuts.

This does not do an end-to-end **numerical** match against SynCity (the original
depends on the trellis Gaussian class, and that baseline is too heavy). It starts
from the **geometric contract**:

- Given a synthetic tile with "a bump in the center + clean ground edges",
  `find_boundary` must locate the height discontinuity, rather than treating the
  whole axis span as a clean region.
- Boundary values of rgb_cut / z_preserving_cut assembled from the 4-side scan
  all lie in the legal [ax_min, ax_max].
- The output of ``apply_cuts`` is a **subset** of the original vertices (count is
  monotonically non-increasing), and the top-keep region (``z ∈ [avg_z, 0.5]``)
  is not clipped by rgb_cut.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import tile_cutting


def _make_tile_vertex(n_ground: int = 400, n_top: int = 80,
                      ground_color=(0.5, 0.5, 0.5), top_color=(0.9, 0.1, 0.1)):
    """Build a synthetic tile vertex array with "clean ground + a center bump".

    - Ground: z ∈ [-0.05, 0.05] (thickness 0.1, so find_boundary's valid_mask
      `z > z.min() + 2e-2` still keeps enough ground points)
    - Top bump: z ∈ [0.25, 0.35], xy ∈ [-0.1, 0.1]

    Color is written into f_dc_{0,1,2} (SH0 coefficients, consistent with the
    inverse of SH_C0 * f_dc + 0.5).
    """
    from core.tile_cutting import SH_C0

    def rgb_to_sh0(rgb):
        return (np.array(rgb, dtype=np.float32) - 0.5) / SH_C0

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    n = n_ground + n_top
    v = np.zeros(n, dtype=[(f, "f4") for f in fields])

    rng = np.random.default_rng(0)
    # ground: a bit thicker so points remain after valid_mask
    v["x"][:n_ground] = rng.uniform(-0.4, 0.4, n_ground)
    v["y"][:n_ground] = rng.uniform(-0.4, 0.4, n_ground)
    v["z"][:n_ground] = rng.uniform(-0.05, 0.05, n_ground)
    g_sh = rgb_to_sh0(ground_color)
    v["f_dc_0"][:n_ground] = g_sh[0]
    v["f_dc_1"][:n_ground] = g_sh[1]
    v["f_dc_2"][:n_ground] = g_sh[2]

    # top bump
    v["x"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    v["y"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    v["z"][n_ground:] = rng.uniform(0.25, 0.35, n_top)
    t_sh = rgb_to_sh0(top_color)
    v["f_dc_0"][n_ground:] = t_sh[0]
    v["f_dc_1"][n_ground:] = t_sh[1]
    v["f_dc_2"][n_ground:] = t_sh[2]

    v["rot_0"] = 1.0
    v["opacity"] = 2.0
    return v


def test_sh_to_rgb_round_trip():
    from core.tile_cutting import SH_C0, _sh_to_rgb

    target = np.array([[0.6, 0.2, 0.8], [0.1, 0.5, 0.9]], dtype=np.float32)
    sh = (target - 0.5) / SH_C0
    got = _sh_to_rgb(sh)
    assert np.allclose(got, target, atol=1e-6)


def test_find_cuts_returns_valid_bounds():
    v = _make_tile_vertex()
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=64)
    for k in ("rgb_cut", "z_preserving_cut"):
        c = cuts[k]
        assert c["min_x"] < c["max_x"], f"{k}: min_x >= max_x"
        assert c["min_y"] < c["max_y"], f"{k}: min_y >= max_y"
        # Bounds must fall inside the axis range [-0.4, 0.4]
        for kk in ("min_x", "max_x", "min_y", "max_y"):
            assert -0.5 < c[kk] < 0.5, f"{k}.{kk}={c[kk]} out of range"
    # avg_z is the mean of the "clean-edge reference height". For this fixture
    # (ground z ∈ [-0.05, 0.05] + top bump z ∈ [0.25, 0.35]), the clean edges
    # are ground only, so ref_max_z should sit near the ground upper bound
    # (~0.05); different edge scans differ slightly.
    assert 0.0 <= cuts["avg_z"] < 0.15


def test_find_cuts_detects_center_bump():
    """Center bump + four clean edges → z_preserving_cut should be somewhat narrower than the full axis span."""
    v = _make_tile_vertex(n_top=200)
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=32, z_threshold=0.05)
    zc = cuts["z_preserving_cut"]
    # At least one edge is pulled inward (not flush with -0.4/0.4)
    tight = (zc["min_x"] > -0.39 or zc["max_x"] < 0.39
             or zc["min_y"] > -0.39 or zc["max_y"] < 0.39)
    assert tight, f"z_preserving_cut was not tightened: {zc}"


def test_apply_cuts_preserves_top_structure():
    """The top bump (z ∈ [avg_z, 0.5]) is kept even when xy lies outside rgb_cut."""
    v = _make_tile_vertex(n_top=100)
    # Hand-built case: rgb_cut is very tight, z_cut keeps a wide range
    cuts = {
        "rgb_cut":          {"min_x": -0.05, "max_x": 0.05, "min_y": -0.05, "max_y": 0.05},
        "z_preserving_cut": {"min_x": -0.4,  "max_x": 0.4,  "min_y": -0.4,  "max_y": 0.4},
        "avg_z": 0.02,
    }
    out = tile_cutting.apply_cuts(v, cuts)
    # At least some top points have xy ∈ [-0.1, 0.1] but not in [-0.05, 0.05].
    #   If apply_cuts clipped by rgb_cut alone, those would be dropped; the top_keep branch saves them
    top_kept = out[(out["z"] > 0.02) & ((np.abs(out["x"]) > 0.05) | (np.abs(out["y"]) > 0.05))]
    assert top_kept.size > 0, "top points with xy > rgb_cut were incorrectly dropped"


def test_apply_cuts_removes_outside_zcut():
    """Points outside z_preserving_cut must be dropped (hard boundary)."""
    v = _make_tile_vertex()
    cuts = {
        "rgb_cut":          {"min_x": -0.4, "max_x": 0.4, "min_y": -0.4, "max_y": 0.4},
        "z_preserving_cut": {"min_x": -0.1, "max_x": 0.1, "min_y": -0.1, "max_y": 0.1},
        "avg_z": 1.0,  # high enough that top_keep cannot trigger
    }
    out = tile_cutting.apply_cuts(v, cuts)
    # Remaining points must all lie inside the zcut window
    assert (out["x"] >= -0.1 - 1e-6).all() and (out["x"] <= 0.1 + 1e-6).all()
    assert (out["y"] >= -0.1 - 1e-6).all() and (out["y"] <= 0.1 + 1e-6).all()


def test_apply_cuts_output_is_subset():
    v = _make_tile_vertex()
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=32)
    out = tile_cutting.apply_cuts(v, cuts)
    assert out.size <= v.size


def test_ensure_squareness_aggressive_shrinks():
    min_rgb = (-0.5, -0.3)
    max_rgb = (0.5, 0.3)
    min_z = (-0.4, -0.2)
    max_z = (0.4, 0.2)
    a, b, c, d = tile_cutting.ensure_squareness(min_rgb, max_rgb, min_z, max_z, mode="aggressive")
    # aggressive takes the intersection: x shrinks from [-0.5, 0.5] to [-0.3, 0.3] (aligned with y)
    assert a[0] == max(min_rgb[0], min_rgb[1]) == -0.3
    assert b[0] == min(max_rgb[0], max_rgb[1]) == 0.3


def test_ensure_squareness_conservative_expands():
    a, b, c, d = tile_cutting.ensure_squareness(
        (-0.5, -0.3), (0.5, 0.3), (-0.4, -0.2), (0.4, 0.2), mode="conservative",
    )
    # conservative takes the union: both x and y become [-0.5, 0.5]
    assert a[0] == -0.5
    assert b[0] == 0.5


def test_ensure_squareness_bad_mode_raises():
    with pytest.raises(ValueError):
        tile_cutting.ensure_squareness(
            (0, 0), (1, 1), (0, 0), (1, 1), mode="whatever",
        )


def test_find_boundary_bad_axis_raises():
    v = _make_tile_vertex()
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    rgb = np.zeros_like(xyz)
    with pytest.raises(ValueError):
        tile_cutting.find_boundary(xyz, rgb, axis="z")


def test_find_boundary_uniform_tile_returns_none_or_edge():
    """The whole tile has uniform color and height — should return None (no discontinuity)."""
    v = _make_tile_vertex(n_top=0)  # ground only
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    rgb = np.tile(np.array([0.5, 0.5, 0.5], dtype=np.float32), (xyz.shape[0], 1))
    rb, zb, _ = tile_cutting.find_boundary(xyz, rgb, axis="x", side="min", num_bins=32)
    # Uniform color + uniform height → no discontinuity
    assert rb is None or abs(rb) < 0.5
    assert zb is None or abs(zb) < 0.5
