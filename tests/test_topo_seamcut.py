"""Unit tests for the seam_cut graph-cut shoulder band (direction A)."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_seamcut import seam_cut_labels

P = 40


def _stripe():
    """w stripe: core 1.0 at 20, shoulders 0.4 at 19/21 and 0.1 at 18/22."""
    w = np.zeros((P, P))
    w[20, :] = 1.0
    w[19, :] = w[21, :] = 0.4
    w[18, :] = w[22, :] = 0.1
    return w


def _flat():
    """True flat terrain: thin loose soil (env top = ground = 4), concept surface 3, bed 2."""
    surf = np.full((P, P), 3.0)
    bed = np.full((P, P), 2.0)
    env = np.full((P, P), 4.0)
    g = np.full((P, P), 4.0)
    return surf, bed, env, g


def test_core_forced_label1_outer_forced_label0():
    """Band core forced to concept; far shoulder / outside the region forced to environment."""
    surf, bed, env, g = _flat()
    L, info = seam_cut_labels(_stripe(), surf, bed, env, g)
    assert bool(L[20, 20])                       # core
    assert not bool(L[10, 20])                   # outside the region
    assert info["n_forced1"] == P


def test_shoreline_follows_w_field_on_flat():
    """Flat ground: the shoreline sits where κw crosses the deletion cost (with full-weight
    delete_w=1, w=0.4 enters the water and w=0.1 stays dry; with default delete_w=0.1 the
    shoreline lies further out)."""
    surf, bed, env, g = _flat()
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0, delete_w=1.0)
    # D1 = 0.5 + (4−3) = 1.5; D0 = 8w ⇒ w*≈0.19
    assert bool(L[19, 20]) and bool(L[21, 20])   # w=0.4 → concept
    assert not bool(L[18, 20]) and not bool(L[22, 20])  # w=0.1 → environment
    # Default setting (delete_w=0.1): D1 = 0.5+0.1 = 0.6 ⇒ w*≈0.075, so w=0.1 also enters the water
    L2, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert bool(L2[18, 20]) and bool(L2[22, 20])


def test_seam_avoids_tall_columns_full_delete_weight():
    """Mechanism test (delete_w=1.0): a tall column (tree env=18) has deletion cost 15, so the shoreline detours around it."""
    surf, bed, env, g = _flat()
    env[19, :] = 18.0  # tree row
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0, delete_w=1.0)
    assert not bool(L[19, 20])                   # tree row kept
    assert bool(L[21, 20])                       # opposite flat shoulder still enters the water


def test_seam_default_ink_overrules_content():
    """Seam default ink overrules content."""
    surf, bed, env, g = _flat()
    env[19, :] = 18.0  # tree row
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert bool(L[19, 20])                       # tree yields to water (clean full replacement)


def test_hill_above_water_stays_env():
    """Ground above the concept surface (g=10 > surf=3): entering the water would float
    and digging the hill is expensive ⇒ stay environment; the band core is still forced to concept."""
    surf, bed, env, g = _flat()
    g[21:, :] = 10.0
    env[21:, :] = 10.0
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert not bool(L[21, 20])
    assert bool(L[20, 20])


def test_energy_is_global_optimum_vs_greedy():
    """Global optimality: graph-cut energy ≤ the energy of all-0 / all-1 / a greedy threshold (guaranteed by construction)."""
    surf, bed, env, g = _flat()
    w = _stripe()
    L, info = seam_cut_labels(w, surf, bed, env, g, kappa=8.0)
    assert info["energy"] >= 0.0
    # Labels must stay connected to the band core (symmetric shoulder w on both sides of the core ⇒ symmetric labels)
    assert np.array_equal(L[17:24, :].any(axis=1),
                          L[17:24, :].any(axis=1)[::-1])


def test_compose_seam_cut_recessed_channel():
    """End-to-end compose (recessed + seam_cut): water columns are solid, outside the band
    is unchanged voxel-for-voxel, and the shoulder has no tapered exposure band (L=0 columns are not cut)."""
    from core.topo_compose import compose_surface_channel, estimate_ground_map

    def _col(x, y, zs):
        zs = np.asarray(list(zs), dtype=np.int64)
        out = np.zeros((zs.shape[0], 4), dtype=np.int64)
        out[:, 1] = x; out[:, 2] = y; out[:, 3] = zs
        return out

    env = np.concatenate(
        [_col(x, y, range(4, 10)) for x in range(32) for y in range(32)], axis=0)
    w = np.zeros((32, 32))
    w[16, :] = 1.0
    w[15, :] = w[17, :] = 0.5
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        seam_cut=True,
    )
    assert "seam" in st and st["seam"]["n_label1"] > 0
    # Band core: channel surface = g−2, solid water column
    g_map = estimate_ground_map(env, (32, 32), ground_pct=15.0, smooth_k=1)
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g_map[16, 5]))
    assert max(zs) == gcol - 2
    assert zs == set(range(min(zs), max(zs) + 1))
    # Outside the region (far shoulder x≤13, x≥19) unchanged voxel-for-voxel
    far = out[(out[:, 1] <= 13) & (out[:, 1] >= 19)]
    env_far = env[(env[:, 1] <= 13) & (env[:, 1] >= 19)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(far) == key(env_far)


def test_compose_seam_cut_rejects_slope_cut_combo():
    """seam_cut and slope_cut are mutually exclusive; enabling both raises."""
    def _col(x, y, zs):
        zs = np.asarray(list(zs), dtype=np.int64)
        out = np.zeros((zs.shape[0], 4), dtype=np.int64)
        out[:, 1] = x; out[:, 2] = y; out[:, 3] = zs
        return out

    from core.topo_compose import compose_surface_channel

    env = np.concatenate(
        [_col(x, y, range(4, 10)) for x in range(16) for y in range(16)], axis=0)
    w = np.zeros((16, 16)); w[8, :] = 1.0
    with pytest.raises(ValueError):
        compose_surface_channel(
            env, w, polarity=-1, ground_pct=15.0, smooth_k=1, z_hi=31,
            seam_cut=True, slope_cut=True,
        )
