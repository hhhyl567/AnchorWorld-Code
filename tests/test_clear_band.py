"""Unit tests for in-band clearing (clear_band_columns) — the geometry semantics of the ground-hugging concept appearance channel."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import clear_band_columns

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _world():
    """Flat slab z=4..9 plus in-band (x=10) trees z=10..20."""
    parts = [_col(x, y, range(4, 10)) for x in range(32) for y in range(32)]
    parts += [_col(10, y, range(10, 21)) for y in range(32)]
    return np.concatenate(parts, axis=0)


def test_clear_band_core_keeps_plate_removes_trees():
    w = np.zeros(GRID); w[10, :] = 1.0
    cd = _world()
    wv = w[cd[:, 1], cd[:, 2]]
    out = clear_band_columns(
        cd, wv, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        ground_keep=2, clear_thresh=0.5,
    )
    band = out[out[:, 1] == 10]
    assert band.shape[0] > 0
    assert band[:, 3].max() < 10  # trees fully cleared
    assert band[:, 3].min() == 4  # crust remains
    # Ground estimate on tree columns is g=6 (p15 falls on the canopy underside): crust z≤6 + thin plate e<2 → {4,5,6,7}
    assert set(np.unique(band[:, 3]).tolist()) == {4, 5, 6, 7}
    # Outside the band is untouched
    off = out[out[:, 1] == 11]
    assert off[:, 3].max() == 9 and off[:, 3].min() == 4


def test_clear_band_shoulder_taper():
    """Shoulder w=0.5: taper by (1−w)·e_max (partially kept)."""
    w = np.zeros(GRID); w[10, :] = 0.5
    cd = _world()
    wv = w[cd[:, 1], cd[:, 2]]
    out = clear_band_columns(
        cd, wv, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        ground_keep=2, clear_thresh=0.6,  # 0.5 < 0.6: the thin-plate rule does not fire, pure taper
    )
    band = out[out[:, 1] == 10]
    # g=6 (p15), e_max=14 (tree top 20 − 6), keep e ≤ 0.5·14=7 → z ≤ 13
    assert band[:, 3].max() == 13
    assert band[:, 3].max() > 9  # more is kept than a full clear


def test_clear_band_off_band_untouched_and_validation():
    cd = _world()
    out = clear_band_columns(
        cd, np.zeros(cd.shape[0]), grid_shape=GRID, ground_pct=15.0, smooth_k=1
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out) == key(cd)  # w=0 keeps everything
    with pytest.raises(ValueError):
        clear_band_columns(cd, np.zeros(3), grid_shape=GRID)
    with pytest.raises(ValueError):
        clear_band_columns(cd, np.zeros(cd.shape[0]), grid_shape=GRID, ground_keep=0)


def test_clear_band_empty():
    out = clear_band_columns(
        np.zeros((0, 4), dtype=np.int64), np.zeros(0), grid_shape=GRID
    )
    assert out.shape == (0, 4)


# ── RePaint hard-constraint base ─────────────────────────────────────────────


def test_repaint_known_math():
    import torch

    from core.topo_compose import repaint_known

    z = torch.full((1, 2, 4), 99.0)
    z_init = torch.full((1, 2, 4), 2.0)
    eps = torch.full((1, 2, 4), -3.0)
    mask = torch.zeros((1, 2, 4), dtype=torch.bool)
    mask[0, 0, :2] = True
    # t=1: inside the band = ε_known
    out = repaint_known(z, z_init, eps, mask, 1.0)
    assert torch.allclose(out[0, 0, :2], eps[0, 0, :2])
    assert torch.allclose(out[0, 0, 2:], z[0, 0, 2:])  # outside the mask is unchanged
    # t=0: inside the band = z_slab
    out0 = repaint_known(z, z_init, eps, mask, 0.0)
    assert torch.allclose(out0[0, 0, :2], z_init[0, 0, :2])
    # Middle: linear interpolation
    outm = repaint_known(z, z_init, eps, mask, 0.25)
    assert torch.allclose(outm[0, 0, :2], 0.75 * z_init[0, 0, :2] + 0.25 * eps[0, 0, :2])
    with pytest.raises(ValueError):
        repaint_known(z, z_init, eps, mask, 1.5)


# ── Closing leftover skeleton segments (close_skeleton_gaps) ─────────────────


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def test_close_skeleton_gaps_top_interp():
    """Raised type: a low run on the band is filled by interpolating the measured column tops on both sides."""
    from core.topo_compose import close_skeleton_gaps

    # Band = the whole column x==10; column tops y=5..8 are a depression (z up to 10), both sides are tall (z up to 18)
    parts = [_col(10, y, range(4, 10)) for y in range(32)]
    for y in list(range(0, 5)) + list(range(9, 32)):
        parts.append(_col(10, y, range(10, 19)))  # columns that meet the threshold (growth 15)
    for y in range(5, 9):
        parts.append(_col(10, y, range(10, 11)))  # depressed run (growth 1 < 4)
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    # served = tall columns (anchors that meet the threshold); the depressed run (y=5..8) does not
    served = np.zeros(GRID, dtype=bool)
    for y in list(range(0, 5)) + list(range(9, 32)):
        served[10, y] = True
    out, prov, stats = close_skeleton_gaps(
        cd, w, served,
        band_thresh=0.5, ground_pct=15.0, smooth_k=1, fill_mode="top",
        max_span=8, z_lo=0, z_hi=31,
    )
    assert stats["n_filled_cols"] > 0
    # Filled columns run from the ground up to the interpolated height
    z5 = set(out[(out[:, 1] == 10) & (out[:, 2] == 5)][:, 3].tolist())
    assert max(z5) >= 14  # both sides top out at 18 → interpolation ≈18
    assert z5 == set(range(min(z5), max(z5) + 1))  # solid
    assert prov[10, 5].sum() > 0  # filled voxels are marked concept


def test_close_skeleton_gaps_served_untouched():
    """Everything meets the threshold → nothing changes."""
    from core.topo_compose import close_skeleton_gaps

    cd = np.concatenate([_col(10, y, range(4, 19)) for y in range(32)], axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    out, prov, stats = close_skeleton_gaps(
        cd, w, np.ones(GRID, dtype=bool), band_thresh=0.5,
        ground_pct=15.0, smooth_k=1, max_span=8,
    )
    assert stats["n_filled_cols"] == 0
    assert prov.sum() == 0
    assert out.shape == cd.shape


def test_close_skeleton_gaps_plate_mode_and_cap():
    """Ground-hugging type: fill only a thin plate; a run longer than hard_cap is left empty."""
    from core.topo_compose import close_skeleton_gaps

    parts = [_col(10, y, range(4, 10)) for y in range(32)]  # the whole band is flat
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    served = np.zeros(GRID, dtype=bool)
    served[10, 0] = True
    served[10, 31] = True
    out, prov, stats = close_skeleton_gaps(
        cd, w, served, band_thresh=0.5, ground_pct=15.0, smooth_k=1,
        fill_mode="plate", plate_h=2, max_span=4, hard_cap=64,
    )
    # The run between the two end anchors (29 columns) is closed after the span is relaxed round by round; filled voxels are only a 2-layer thin plate
    # (z=4..9 inside the column is the original environment slab; plate mode only fills [g, g+plate_h)=[4,5])
    pv = prov[10, 15]
    assert pv.sum() == 2  # exactly 2 layers
    assert prov[10, 15, 4] == 1 and prov[10, 15, 5] == 1
    assert prov[10, 15, 6:].sum() == 0
    assert stats["n_filled_cols"] > 0


def test_close_skeleton_gaps_validation():
    from core.topo_compose import close_skeleton_gaps

    cd = _col(0, 0, [4, 5])
    w = np.zeros(GRID)
    with pytest.raises(ValueError):
        close_skeleton_gaps(cd, w, np.zeros(GRID, dtype=bool), fill_mode="bogus")
    with pytest.raises(ValueError):
        close_skeleton_gaps(cd, w, np.zeros((8, 8), dtype=bool))
