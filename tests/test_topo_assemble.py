"""Unit tests for topo_assemble: segment harvest, centerline, resampling, rigid alignment, assembly, and gap fill."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_assemble import (
    Segment,
    _polyline_len,
    _tangents,
    assemble_band,
    close_planar_gaps,
    harvest_segments,
    resample_polyline,
)

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _wall_world(cols, z0=4, z1=9, pillar_top=18):
    """Flat slab plus tall columns on the given columns (grown segments)."""
    parts = [_col(x, y, range(z0, z1 + 1)) for x in range(GRID[0]) for y in range(GRID[1])]
    for x, y in cols:
        parts.append(_col(x, y, range(z1 + 1, pillar_top + 1)))
    return np.concatenate(parts, axis=0)


def test_polyline_len_and_tangents():
    p = np.array([[0, 0], [3, 0], [3, 4]], dtype=np.float64)
    assert _polyline_len(p) == pytest.approx(7.0)
    t = _tangents(np.array([[0, 0], [5, 0], [10, 0]], dtype=np.float64))
    assert np.allclose(t, 0.0)  # straight-line tangent = 0
    t2 = _tangents(np.array([[0, 0], [0, 5], [0, 10]], dtype=np.float64))
    assert np.allclose(t2, np.pi / 2)


def test_resample_polyline_uniform():
    p = np.array([[0, 0], [10, 0]], dtype=np.float64)
    pts, s = resample_polyline(p, step=2.0)
    assert np.allclose(np.diff(s), 2.0)
    assert pts[0].tolist() == [0, 0] and pts[-1].tolist() == [10, 0]
    # Rotation invariance: the resampled point count depends on length, not direction
    p2 = np.array([[0, 0], [0, 10]], dtype=np.float64)
    pts2, s2 = resample_polyline(p2, step=2.0)
    assert len(pts2) == len(pts)


def test_harvest_segments_basic():
    # One L-shaped grown segment plus one distant isolated grown column
    l_cols = [(10, y) for y in range(5, 15)] + [(x, 14) for x in range(10, 16)]
    world = _wall_world(l_cols + [(25, 25)])
    segs = harvest_segments(
        world, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8, min_cols=8
    )
    assert len(segs) == 1  # isolated column < min_cols is filtered out
    seg = segs[0]
    assert seg.n_cols == 15  # L shape: 10+6−1 at the corner
    assert seg.length > 10  # L-shape centerline length
    # Profile height is conserved: the max voxel height relative to ground = 18 − g
    sample = next(iter(seg.cols.values()))
    assert int(sample[2].max()) >= 8


def test_harvest_ground_reference():
    """Profiles are relative to each column's p15 ground: a column raised as a whole keeps the same relative profile (translation invariance)."""
    world = np.concatenate([
        _col(10, 5, range(4, 20)),   # column: bottom 4, top 19
        _col(10, 6, range(6, 22)),   # neighbor column raised by 2 overall
    ], axis=0)
    segs = harvest_segments(
        world, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=2, min_cols=2
    )
    assert len(segs) == 1
    profs = sorted(tuple(c[2].tolist()) for c in segs[0].cols.values())
    assert profs[0] == profs[1]  # relative-to-ground profiles match value for value (each uses its own ground)


def test_assemble_band_rigid_alignment_preserves_geometry():
    """Assembling a straight segment onto a straight edge: after a 90° rotation, pointwise distances and heights are preserved."""
    # Segment: an 8-column wall along x (centerline y=5), column-height profile varying over 10..17
    cols = {}
    for i, x in enumerate(range(2, 10)):
        cols[(x, 5)] = (float(x - 2), np.array([0.0, 0.0]), np.array([0, 1, 2, i + 2]))
    seg = Segment(
        np.array([[x, 5] for x in range(2, 10)], dtype=np.float64), cols, 7.0
    )
    # Edge: a straight line along y (rotated 90°)
    edge = [(20, y) for y in range(5, 13)]
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    assert out.shape[0] > 0
    # All voxels have x≈20 (stacked along y)
    assert np.abs(out[:, 1] - 20).max() <= 1
    ys = sorted(set(out[:, 2].tolist()))
    assert max(ys) - min(ys) >= 6  # covers the edge length
    # Height conservation: max z_rel = 2+7=9 → z = 26+9 = 35
    assert out[:, 3].max() == 35


def test_assemble_band_splices_short_segments():
    """An edge longer than any library segment → multiple segments splice to cover the whole edge."""
    cols = {(x, 5): (float(x - 2), np.array([0.0, 0.0]), np.array([0, 1, 2])) for x in range(2, 7)}
    seg = Segment(np.array([[x, 5] for x in range(2, 7)], dtype=np.float64), cols, 4.0)
    edge = [(3, y) for y in range(2, 22)]  # length 19 ≫ segment length 4
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    ys = sorted(set(out[:, 2].tolist()))
    assert len(ys) >= 18  # the splice covers essentially the whole edge


def test_assemble_rejects_empty_library():
    with pytest.raises(ValueError):
        assemble_band([[(0, 0), (5, 0)]], [], z_ref=26)


def test_close_planar_gaps_seals_seam():
    # A 1-column seam between two wall segments
    parts = [_col(x, 10, range(26, 34)) for x in range(4, 10)]
    parts += [_col(x, 10, range(26, 34)) for x in range(11, 17)]
    coords = np.concatenate(parts, axis=0)
    band = np.zeros(GRID, dtype=bool)
    band[2:20, 10] = True
    out = close_planar_gaps(coords, band, iterations=1, z_ref=26)
    occ = np.zeros(GRID, dtype=bool)
    occ[out[:, 1], out[:, 2]] = True
    assert occ[10, 10]  # the seam is filled
    assert not occ[10, 12]  # outside the band is not filled


def test_close_planar_gaps_band_confinement():
    coords = _col(5, 5, range(26, 30))
    band = np.zeros(GRID, dtype=bool)  # all False: no band → no fill
    out = close_planar_gaps(coords, band, iterations=1, z_ref=26)
    assert len(out) == len(coords)


def test_assembly_polarity_agnostic():
    """Assembly only moves profiles relative to ground: the same library segment works for raised or recessed (the sign is owned by compose polarity)."""
    cols = {(x, 5): (float(x - 2), np.array([0.0, 0.0]), np.array([-2, -1, 0, 1])) for x in range(2, 8)}
    seg = Segment(np.array([[x, 5] for x in range(2, 8)], dtype=np.float64), cols, 5.0)
    edge = [(20, y) for y in range(5, 11)]
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    assert out[:, 3].min() == 24  # z_ref + (-2): the dug profile is kept as-is
    assert out[:, 3].max() == 27  # z_ref + 1


def test_close_planar_gaps_fill_within_band():
    # Only one column inside the band → fill_within_band fills every unoccupied column in the band
    coords = _col(5, 5, range(26, 32))
    band = np.zeros(GRID, dtype=bool)
    band[4:8, 3:8] = True
    out = close_planar_gaps(
        coords, band, iterations=0, z_ref=26, fill_within_band=True
    )
    occ = np.zeros(GRID, dtype=bool)
    occ[out[:, 1], out[:, 2]] = True
    assert occ[6, 6]  # an unoccupied column inside the band is filled
    assert not occ[10, 10]  # outside the band is not filled
    # Newly filled columns have height (z ≥ z_ref)
    assert out[(out[:, 1] == 6) & (out[:, 2] == 6)][:, 3].min() == 26
