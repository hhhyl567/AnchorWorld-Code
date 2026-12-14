"""Unit tests for SLAT provenance conditioning: a per-voxel source grid plus point_weights construction."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import (
    compose_geometry_union,
    grown_column_grid,
    provenance_point_weights,
)


def _column(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


# ── Per-voxel provenance of compose_geometry_union ───────────────────────────


def test_union_prov_per_voxel_not_per_column():
    """Per voxel (not per column): environment base the donor cannot reach = environment (0); the donor placement span = concept (1)."""
    env = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if (x, y) != (5, 5)]
        + [_column(5, 5, range(0, 10))],  # (5,5) environment column deepened to z=0 (no duplicated slab)
        axis=0,
    )
    da = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if (x, y) != (5, 5)]
        + [_column(5, 5, range(12, 18))],  # (5,5) donor tower (no dig: 6 voxels, p15 = bottom)
        axis=0,
    )
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 5) & (env[:, 2] == 5)] = 1.0
    wa = ((da[:, 1] == 5) & (da[:, 2] == 5)).astype(np.float64)
    out, dm, prov = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=(16, 16), ground_pct=15.0, smooth_k=1, fill=True,
        z_lo=0, z_hi=31, select="polarity", return_prov=True,
    )
    assert prov.shape == (16, 16, 32)
    # Env column (5,5): g_env=1 (p15), crust {0,1}; the donor tower is placed at z'=1..6.
    assert prov[5, 5, 0] == 0   # environment base the donor cannot reach
    assert prov[5, 5, 4] == 1   # donor placement span
    assert prov[5, 5, 6] == 1   # donor tower top
    assert prov[5, 5, 7] == 0   # no voxel above the tower top
    assert prov[7, 7].sum() == 0  # a pure environment column is all 0
    # Every prov=1 voxel is present in the output
    sel = out[(out[:, 1] == 5) & (out[:, 2] == 5)]
    assert (prov[5, 5, sel[:, 3]] == 1).sum() > 0


def test_union_prov_marks_bridged_as_concept():
    env = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)],
        axis=0,
    )
    da = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if not (x == 5 and y == 5)]
        + [_column(5, y, range(10, 16)) for y in range(16) if y != 5],
        axis=0,
    )
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 5] = 1.0
    wa = (da[:, 1] == 5).astype(np.float64)
    out, dm, prov = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=(16, 16), ground_pct=15.0, smooth_k=1, fill=True,
        z_lo=0, z_hi=31, select="polarity", bridge_max_span=4, return_prov=True,
    )
    assert dm[5, 5] == -2            # bridged column
    assert prov[5, 5].sum() > 0      # bridged voxels = concept
    assert prov[5, 5, 4] == 1        # the bridge fills up from the ground; the whole column is concept


# ── provenance_point_weights ─────────────────────────────────────────────────


def test_point_weights_basic():
    prov = np.full((4, 4, 4), -1, dtype=np.int8)
    prov[1, 1, 2] = 0   # class-0 concept voxel
    prov[2, 2, 2] = 1   # class 1
    coords = np.array(
        [[0, 1, 1, 2], [0, 2, 2, 2], [0, 0, 0, 0]], dtype=np.int64
    )
    pw = provenance_point_weights(prov, coords, 2)
    assert pw.shape == (3, 2)
    assert pw[0].tolist() == [1.0, 0.0]
    assert pw[1].tolist() == [0.0, 1.0]
    assert pw[2].tolist() == [0.0, 0.0]  # environment voxel


def test_point_weights_dilate_shell():
    prov = np.full((9, 9, 9), -1, dtype=np.int8)
    prov[4, 4, 4] = 0
    coords = np.array([[0, 4, 4, 4], [0, 5, 4, 4], [0, 6, 4, 4]], dtype=np.int64)
    pw = provenance_point_weights(prov, coords, 1, dilate=1, dilate_weight=0.5)
    assert pw[0, 0] == 1.0       # core
    assert pw[1, 0] == 0.5       # shell (within 1 voxel)
    assert pw[2, 0] == 0.0       # outside the shell
    # The shell expands only into environment voxels: two adjacent concept cores do not dilute each other
    prov2 = np.full((9, 9, 9), -1, dtype=np.int8)
    prov2[4, 4, 4] = 0
    prov2[5, 4, 4] = 0
    pw2 = provenance_point_weights(prov2, coords, 1, dilate=1, dilate_weight=0.5)
    assert pw2[1, 0] == 1.0  # still a core, not overwritten by the neighboring core's shell


def test_point_weights_validation():
    prov = np.full((4, 4, 4), -1, dtype=np.int8)
    coords = np.zeros((2, 4), dtype=np.int64)
    with pytest.raises(ValueError):
        provenance_point_weights(prov, coords, 0)
    with pytest.raises(ValueError):
        provenance_point_weights(prov, coords, 1, dilate_weight=1.5)
    with pytest.raises(ValueError):
        provenance_point_weights(prov[0], coords, 1)


def test_shell_volume_ring_and_env_only():
    """provenance_shell_volume: the shell = the dilate ring of the chosen class core ∩ environment voxels."""
    from core.topo_compose import provenance_shell_volume

    prov = np.full((9, 9, 9), -1, dtype=np.int8)
    prov[4, 4, 4] = 0   # class-0 core
    prov[4, 4, 6] = 1   # class-1 core (two voxels away)
    sv = provenance_shell_volume(prov, [0], 1)
    assert not sv[4, 4, 4]          # the core itself is not shell
    assert sv[5, 4, 4]              # the 1-ring neighborhood = shell
    assert sv[4, 4, 5]              # the neighbor of class 0 toward class 1
    assert not sv[4, 4, 6]          # the class-1 core is not in the shell (expansion enters environment voxels only)
    assert not sv[7, 7, 7]          # far away is unaffected
    sv2 = provenance_shell_volume(prov, [0], 2)
    assert sv2[4, 4, 5] and not sv2[4, 4, 6]
    # An unselected class produces no shell
    sv3 = provenance_shell_volume(prov, [1], 1)
    assert sv3[4, 4, 5] and not sv3[4, 4, 4] and not sv3[5, 4, 4]


def test_shell_env_zero_wg():
    """Concept weights on the shell are zeroed; the core is unchanged; with no shell (None / all False) the result is identical voxel-for-voxel."""
    import torch

    from core.anchorworld.world_multidiffusion import _shell_env_zero_wg

    wg = torch.tensor([1.0, 0.5, 0.0, 1.0])
    shell = torch.tensor([False, True, False, False])
    out = _shell_env_zero_wg(wg, shell)
    assert out.tolist() == [1.0, 0.0, 0.0, 1.0]
    # No shell → identity (assemble / the old appearance channel has no such key, so behavior is unchanged)
    assert _shell_env_zero_wg(wg, None) is wg
    assert torch.equal(_shell_env_zero_wg(wg, torch.zeros(4, dtype=torch.bool)), wg)
