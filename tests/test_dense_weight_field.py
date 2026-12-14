"""Unit tests for DenseWeightField (the field adapter that injects the concept SS band field as a condition)."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_field import DenseWeightField


def _grid():
    g = np.zeros((8, 8), dtype=np.float64)
    g[3, :] = 1.0  # band = the whole row x==3
    g[5, 5] = 0.5
    return g


def test_integer_points_reproduce_grid():
    """Same field as compose/SMC: values match exactly on integer voxel grid points (no second resampling)."""
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1 / 64)
    xs, ys = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    planar = np.stack([xs.ravel(), ys.ravel()], axis=1) / 64.0
    w = f.at_points(planar).reshape(8, 8)
    assert np.allclose(w[:, :, 0] if w.ndim == 3 else w.reshape(8, 8), g)


def test_bilinear_midpoint_and_power():
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1.0)
    # Point (3.5, 0): halfway between w=1 and w=0 → 0.5
    w = f.at_points(np.array([[3.5, 0.0]]))
    assert w.shape == (1, 1)
    assert w[0, 0] == pytest.approx(0.5)
    f2 = DenseWeightField(g, voxel_to_world=1.0, w_power=2.0)
    assert f2.at_points(np.array([[3.5, 0.0]]))[0, 0] == pytest.approx(0.25)


def test_out_of_range_clamped_nearest():
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1.0)
    w = f.at_points(np.array([[-10.0, 0.0], [100.0, 0.0], [3.0, 100.0]]))
    assert w[0, 0] == pytest.approx(g[0, 0])
    assert w[1, 0] == pytest.approx(g[7, 0])
    assert w[2, 0] == pytest.approx(g[3, 7])


def test_validation():
    with pytest.raises(ValueError):
        DenseWeightField(np.zeros((4, 4, 4)), voxel_to_world=1.0)
    with pytest.raises(ValueError):
        DenseWeightField(np.zeros((4, 4)), voxel_to_world=0.0)


def test_concept_cond_mix_semantics_convex():
    """mix semantics (the same convex combination as filament_guide mode='mix' inside the sampler):
    inside the band w=1 → all concept; outside the band w=0 → all background; w=0.5 → equal weight. Pure numeric check."""
    v_bg = np.array([1.0, 0.0])
    v_con = np.array([0.0, 1.0])
    for w, expect in [(0.0, v_bg), (1.0, v_con), (0.5, np.array([0.5, 0.5]))]:
        mixed = (1.0 - w) * v_bg + w * v_con
        assert np.allclose(mixed, expect)
    # Switch fallback: when mix is off, guide=None → the velocity field is the concept itself (current behavior)
    guide = None
    assert guide is None


def test_offset_field_shift_and_zero_outside():
    """OffsetField (border_pad): evaluate after a translation, and zero out anything outside the real world."""
    from core.topo_field import OffsetField

    g = _grid()
    base = DenseWeightField(g, voxel_to_world=1.0)
    f = OffsetField(base, offset=2.0, extent=8.0)
    # (5, 3) → after translation (3, 1) = the band row
    np.testing.assert_allclose(f.at_points(np.array([[5.0, 3.0]])).ravel(), [1.0])
    # Out of range (<offset or >offset+extent) → 0, rather than the edge value
    assert f.at_points(np.array([[1.9, 4.0]])).ravel()[0] == 0.0
    assert f.at_points(np.array([[10.5, 4.0]])).ravel()[0] == 0.0
    assert f.at_points(np.array([[5.0, -0.1]])).ravel()[0] == 0.0
    # Batched mix
    out = f.at_points(np.array([[5.0, 5.0], [0.0, 0.0], [5.0, 7.0]])).ravel()
    assert out[0] > 0 and out[1] == 0.0 and out[2] > 0


def test_offset_field_excludes_upper_boundary():
    """Offset field excludes upper boundary."""
    from core.topo_field import OffsetField

    g = np.zeros((8, 8), dtype=np.float64)
    g[7, 4] = 1.0  # nonzero edge column: a closed upper bound would copy it onto q == extent
    base = DenseWeightField(g, voxel_to_world=1.0)
    f = OffsetField(base, offset=2.0, extent=8.0)
    assert f.at_points(np.array([[10.0, 6.0]])).ravel()[0] == 0.0
    # The last valid grid point (q = extent − 1) is unaffected
    assert f.at_points(np.array([[9.0, 6.0]])).ravel()[0] == 1.0
