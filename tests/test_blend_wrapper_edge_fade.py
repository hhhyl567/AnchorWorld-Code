"""Tests for the ``edge_fade`` opacity-feather path in blend_wrapper.

The whole point of edge_fade: tile-boundary gaussians get their opacity logit
knocked down so adjacent tiles blend visually. These tests use small synthetic
tiles (~200 pts each) so a full 3×3 grid concat runs in <1s CPU.
"""

from __future__ import annotations

import numpy as np
from plyfile import PlyData, PlyElement

from pipeline import blend_wrapper


TILE_FIELDS = ["x", "y", "z",
               "f_dc_0", "f_dc_1", "f_dc_2",
               "opacity",
               "scale_0", "scale_1", "scale_2",
               "rot_0", "rot_1", "rot_2", "rot_3"]


def _write_tile_ply(path, n: int, tile_span: float = 1.0, opacity: float = 2.0, seed: int = 0):
    """Fill a tile with uniformly distributed points in [-span/2, span/2]^3."""
    data = np.zeros(n, dtype=[(f, "f4") for f in TILE_FIELDS])
    rng = np.random.default_rng(seed)
    half = tile_span / 2.0
    data["x"] = rng.uniform(-half, half, n).astype(np.float32)
    data["y"] = rng.uniform(-half, half, n).astype(np.float32)
    data["z"] = rng.uniform(-half, half, n).astype(np.float32)
    data["opacity"] = opacity
    data["scale_0"] = -3.5
    data["scale_1"] = -3.5
    data["scale_2"] = -3.5
    data["rot_0"] = 1.0
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))


def _make_3x3(tmp_path, n_per: int, tile_span: float = 1.0):
    for y in range(3):
        for x in range(3):
            tile = tmp_path / f"{x},{y}"
            tile.mkdir()
            _write_tile_ply(tile / "mesh.ply", n_per, tile_span=tile_span, seed=x * 10 + y)


def test_edge_fade_reduces_boundary_opacity(tmp_path):
    """Edge fade reduces boundary opacity."""
    n_per = 400
    tile_span = 1.0
    _make_3x3(tmp_path, n_per=n_per, tile_span=tile_span)

    out_ply = blend_wrapper.run(str(tmp_path), (3, 3), edge_fade=True, tile_span=tile_span)
    v = PlyData.read(out_ply)["vertex"]

    # Point count is unchanged — edge_fade does not delete points, it only lowers opacity
    assert len(v) == 9 * n_per

    # Map each point to local x/z coordinates inside its own tile
    xs = np.asarray(v["x"])
    zs = np.asarray(v["z"])
    ops = np.asarray(v["opacity"])

    # Global coordinates → tile-local: the center of tile (x,y) = (x-1)*span, (y-1)*span (cx=cy=1)
    tile_x = np.round(xs / tile_span).astype(int)  # -1, 0, 1
    tile_z = np.round(zs / tile_span).astype(int)
    local_x = xs - tile_x * tile_span
    local_z = zs - tile_z * tile_span

    # Look only at points of the center tile (1,1); it has neighbors on all 4 sides → all 4 sides are feathered
    center_mask = (tile_x == 0) & (tile_z == 0)
    lx = local_x[center_mask]
    lz = local_z[center_mask]
    ops_c = ops[center_mask]
    fade_frac = 0.08
    half = tile_span / 2.0
    boundary_c = (np.abs(lx) > (half - fade_frac * tile_span)) | (
        np.abs(lz) > (half - fade_frac * tile_span)
    )
    interior_c = ~boundary_c
    assert boundary_c.sum() > 10 and interior_c.sum() > 10, "not enough samples for stat"

    # Interior opacity of the center tile ≈ 2.0 (untouched); the boundary mean is clearly lower
    assert ops_c[interior_c].mean() > 1.9
    assert ops_c[boundary_c].mean() < ops_c[interior_c].mean() - 0.5


def test_edge_fade_leaves_outer_boundary_intact(tmp_path):
    """Edge fade leaves outer boundary intact."""
    n_per = 800
    tile_span = 1.0
    _make_3x3(tmp_path, n_per=n_per, tile_span=tile_span)

    out_ply = blend_wrapper.run(str(tmp_path), (3, 3), edge_fade=True, tile_span=tile_span)
    v = PlyData.read(out_ply)["vertex"]
    xs = np.asarray(v["x"])
    zs = np.asarray(v["z"])
    ops = np.asarray(v["opacity"])

    tile_x = np.round(xs / tile_span).astype(int)
    tile_z = np.round(zs / tile_span).astype(int)
    local_x = xs - tile_x * tile_span
    local_z = zs - tile_z * tile_span

    fade_frac = 0.08
    half = tile_span / 2.0
    band = fade_frac * tile_span

    # Top-left tile (0,0) → global tile_x=-1, tile_z=-1
    tl_mask = (tile_x == -1) & (tile_z == -1)
    lx = local_x[tl_mask]
    lz = local_z[tl_mask]
    ops_tl = ops[tl_mask]

    # Outer side: local_x < -half+band (facing -x, no neighbor) or local_z < -half+band (facing -z, no neighbor)
    # Look only at points that touch **only** an outer edge and not a neighbor edge
    strict_outer = (
        ((lx < -half + band) | (lz < -half + band))
        & (lx <= half - band) & (lz <= half - band)
    )
    # Neighbor-facing edge: the +x or +z side
    strict_neighbor = (
        ((lx > half - band) | (lz > half - band))
        & (lx >= -half + band) & (lz >= -half + band)
    )
    assert strict_outer.sum() > 10, "not enough strictly-outer samples"
    assert strict_neighbor.sum() > 10, "not enough strictly-neighbor samples"

    # The outer side should not be feathered -> near 2.0; the neighbor-facing side should be clearly lower
    assert ops_tl[strict_outer].mean() > 1.9, (
        f"outer boundary of corner tile should stay opaque, got mean={ops_tl[strict_outer].mean():.3f}"
    )
    assert ops_tl[strict_neighbor].mean() < 1.5, (
        f"neighbor-facing boundary should be faded, got mean={ops_tl[strict_neighbor].mean():.3f}"
    )


def test_edge_fade_default_off_is_identity(tmp_path):
    """The default edge_fade=False should match the original hard concat (opacity is entirely == the input value)."""
    _make_3x3(tmp_path, n_per=50, tile_span=1.0)
    out_ply = blend_wrapper.run(str(tmp_path), (3, 3), tile_span=1.0)
    v = PlyData.read(out_ply)["vertex"]
    ops = np.asarray(v["opacity"])
    assert np.allclose(ops, 2.0), f"expected untouched opacity=2.0, got range=({ops.min()}, {ops.max()})"


def test_edge_fade_frac_widens_boundary_band(tmp_path):
    """Edge fade frac widens boundary band."""
    n_per = 800
    tile_span = 1.0
    _make_3x3(tmp_path, n_per=n_per, tile_span=tile_span)

    def _center_mean_op(fade_frac):
        out = blend_wrapper.run(str(tmp_path), (3, 3), edge_fade=True,
                                 tile_span=tile_span, fade_frac=fade_frac)
        v = PlyData.read(out)["vertex"]
        xs, zs, ops = np.asarray(v["x"]), np.asarray(v["z"]), np.asarray(v["opacity"])
        tile_x = np.round(xs / tile_span).astype(int)
        tile_z = np.round(zs / tile_span).astype(int)
        lx = xs - tile_x * tile_span
        lz = zs - tile_z * tile_span
        # Center tile, points within 0.15 (0.5-0.35) of any edge
        center = (tile_x == 0) & (tile_z == 0)
        near_edge = center & (np.maximum(np.abs(lx), np.abs(lz)) > 0.35)
        return float(ops[near_edge].mean())

    narrow_mean = _center_mean_op(0.05)
    wide_mean = _center_mean_op(0.20)
    # The wide band pushes more points down toward (opacity - fade_logit) → the mean should be clearly lower
    assert wide_mean < narrow_mean - 0.3, (
        f"wide fade_frac should lower boundary mean opacity more, "
        f"narrow={narrow_mean:.3f} wide={wide_mean:.3f}"
    )


def test_edge_fade_logit_zero_is_identity(tmp_path):
    """fade_logit=0 is equivalent to turning feathering off (opacity does not move), even if edge_fade=True.
    Gives config an escape hatch that can both flip the switch and tune the strength."""
    _make_3x3(tmp_path, n_per=200, tile_span=1.0)
    out = blend_wrapper.run(str(tmp_path), (3, 3), edge_fade=True,
                             tile_span=1.0, fade_logit=0.0)
    ops = np.asarray(PlyData.read(out)["vertex"]["opacity"])
    assert np.allclose(ops, 2.0), (
        f"fade_logit=0 should leave opacity untouched, got range=({ops.min()}, {ops.max()})"
    )
