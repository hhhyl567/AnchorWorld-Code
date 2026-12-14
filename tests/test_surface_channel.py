"""Unit tests for constructing a continuous surface channel (compose_surface_channel)."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import compose_surface_channel, estimate_ground_map

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _setup(band_x=16, env_lo=4, env_hi=9, bump_y=None):
    """Environment: a flat slab; optionally one terrain jump inside the band."""
    parts = [_col(x, y, range(env_lo, env_hi + 1)) for x in range(32) for y in range(32)]
    if bump_y is not None:
        for y in bump_y:
            parts.append(_col(band_x, y, range(10, 18)))  # tall terrain inside the band
    env = np.concatenate(parts, axis=0)
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    w[band_x - 1, :] = 0.5
    w[band_x + 1, :] = 0.5
    return env, w


def test_surface_flat_full_coverage_and_offband_intact():
    """Ground-hugging: every in-band column has a concept plate (coverage=1 by construction), and outside the band is unchanged voxel-for-voxel."""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, depth_stats=None,
        ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    band_cols = [(16, y) for y in range(32)]
    for x, y in band_cols:
        assert prov[x, y].sum() >= 2  # thin plate plate_h=2
    # Outside the band (w=0) is unchanged voxel-for-voxel
    off = out[(out[:, 1] != 16) & (out[:, 1] != 15) & (out[:, 1] != 17)]
    env_off = env[(env[:, 1] != 16) & (env[:, 1] != 15) & (env[:, 1] != 17)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(off) == key(env_off)


def test_surface_recess_below_base():
    """Recessed: channel surface < base surface, solid fill columns, prov=concept."""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
    )
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # Band-core column: channel surface = g − δ(=2), fill column [g−4, g−2] is solid
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2  # channel surface is δ=2 below the ground
    assert min(zs) == gcol - 4  # channel bed
    assert zs == set(range(min(zs), max(zs) + 1))  # solid
    assert prov[16, 5].sum() == 3  # the 3-layer fill column is marked concept


def test_surface_base_smooths_terrain_jump():
    """An in-band terrain jump (slab→plateau) is smoothed along the skeleton: adjacent columns have a bound on |ΔS|."""
    env, w = _setup(bump_y=range(14, 19))
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # In-band g jumps: y<14 has g=4, y∈[14,19) is a plateau at g=8 (p15 of a tall column → g moves up)
    from core.topo_compose import band_paths

    band = w > 0.5
    paths = band_paths(band)
    from core.topo_compose import _smooth_base_surface

    B = _smooth_base_surface(g, paths, band, smooth_win=9)
    d = np.abs(np.diff(B[16, :]))
    assert d.max() < 3.0  # after smoothing, adjacent-column jumps are bounded (the raw jump was ~4)


def test_surface_shoulder_feather_monotone():
    """w gradient inside the band core: plate thickness is constant = plate_h; place where w ≥ clear_thresh and not below it."""
    env, w = _setup()
    w[16, :] = 1.0
    w[15, :] = 0.75
    w[17, :] = 0.25
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    # Band core (w ≥ 0.5): plate thickness = plate_h; shoulder (w < 0.5): no plate
    assert prov[16, 5].sum() == 2
    assert prov[15, 5].sum() == 2
    assert prov[17, 5].sum() == 0


def test_surface_flat_shoulder_below_clear_thresh_intact():
    """Ground-hugging: the environment on a shoulder with w < clear_thresh is unchanged voxel-for-voxel (cut and placement share the threshold)."""
    env, w = _setup()  # shoulders x=15/17 sit exactly at w=0.5 (inclusive); push x=17 down to 0.4
    w[17, :] = 0.4
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    # Shoulder x=17: no concept voxels, environment matches voxel-for-voxel
    assert prov[17].sum() == 0
    assert key(out[out[:, 1] == 17]) == key(env[env[:, 1] == 17])
    # Band core x=16 still has a plate
    assert prov[16].sum() >= 2 * 32
    # Cut-grid convention: shoulder cut = column top (not cut)
    assert np.all(st["cut_grid"][17, :] >= 9.0 - 1e-9)


def test_surface_empty_env_still_places():
    env, w = _setup()
    with np.errstate(invalid="raise"):
        out, prov, st = compose_surface_channel(
            np.zeros((0, 4), dtype=np.int64), w, polarity=+1, ground_pct=15.0,
            smooth_k=1, z_hi=31,
        )
    assert prov.sum() > 0  # an empty environment can still receive a concept plate


# ── Bank flush (bank_trim/bank_h, polarity<0 only) ─────────────────────────


def _setup_bank_tree():
    """Flat env + band core x=16 (w=1) + shoulders x=15/17 (w=0.5); a tall tree column on the **shoulder** at x=17, y=5.

    The exposed face face=(1−w)(top−g) appears only on shoulder columns with w<1 (the w=1 band core has face=0),
    so the tree must be planted on a shoulder column to exercise bank_trim.
    """
    env, w = _setup()
    env = np.concatenate([env, _col(17, 5, range(10, 30))], axis=0)  # tall column top 29
    return env, w


def test_bank_trim_caps_face_and_wedge_filled():
    """bank_h: the cut of a tall column is pressed down to surf+bank_h, and the water column fills solid up to that line (wedge voxels = concept)."""
    env, w = _setup_bank_tree()
    kw = dict(polarity=-1, depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
              ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31)
    out1, prov1, st1 = compose_surface_channel(env, w, **kw)
    out2, prov2, st2 = compose_surface_channel(env, w, bank_h=3.0, **kw)
    # Shoulder tree column (17,5) w=0.5: without bank_h the env is kept up to cut=0.5(B−2)+0.5·29 (≈16),
    # water-column top = surf≈3.5 → exposed face ~12; with bank_h=3 the env is clipped at surf+3 and water fills to surf+3.
    zs1 = set(out1[(out1[:, 1] == 17) & (out1[:, 2] == 5)][:, 3].tolist())
    zs2 = set(out2[(out2[:, 1] == 17) & (out2[:, 2] == 5)][:, 3].tolist())
    assert max(zs1) >= 12           # the original tree truncation is high (a large exposed face)
    assert max(zs2) <= 9            # after bank_trim the column top ≈ surf+3 (rounding slack ≤1)
    assert max(zs2) > max(zs1) - 12 + 3  # the water surface really rises to meet it
    # Wedge voxels (above the old waterline, below the new one) are marked concept
    assert prov2[17, 5, max(zs2) - 1] == 1
    assert prov2[17, 5, max(zs2)] == 1
    # Flat columns (face=0) match voxel-for-voxel
    flat1 = out1[(out1[:, 1] == 16) & (out1[:, 2] == 20)][:, 3]
    flat2 = out2[(out2[:, 1] == 16) & (out2[:, 2] == 20)][:, 3]
    assert set(flat1.tolist()) == set(flat2.tolist())


def test_bank_trim_offband_intact():
    """bank_h does not touch outside the band (w=0 columns match voxel-for-voxel), and bank_h=0 leaves the default behavior unchanged."""
    env, w = _setup_bank_tree()
    kw = dict(polarity=-1, depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
              ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31)
    out0, prov0, _ = compose_surface_channel(env, w, **kw)
    out2, prov2, _ = compose_surface_channel(env, w, bank_h=3.0, **kw)
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    # Outside the band (x∉{15,16,17}) matches voxel-for-voxel
    off0 = key(out0[(out0[:, 1] != 16) & (out0[:, 1] != 15) & (out0[:, 1] != 17)])
    off2 = key(out2[(out2[:, 1] != 16) & (out2[:, 1] != 15) & (out2[:, 1] != 17)])
    assert off0 == off2
    # bank_h=0 matches the default (argument omitted) voxel-for-voxel
    outD, provD, _ = compose_surface_channel(env, w, bank_h=0.0, **kw)
    assert np.array_equal(out0, outD) and np.array_equal(prov0, provD)


# ── Lipschitz slope-limited cut (slope_cut, polarity<0 only) ───────────────


def _setup_slope():
    """Flat env (z 4..9, g≈4.x, top=9), band core x=16 (w=1) + shoulders x=15/17 (w=0.5)."""
    return _setup()


def test_slope_cut_slope_bound():
    """cut ≤ envelope always holds; in the active envelope region (cut==envelope<top) the 4-neighborhood has |Δcut| ≤ λ."""
    from core.topo_compose import cone_envelope

    env, w = _setup_slope()
    lam = 1.0
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=lam,
    )
    cut = st["cut_grid"]
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    band = w > 0.5
    seed = np.full(GRID, np.inf)
    seed[band] = (g - 2.0)[band]
    envl = cone_envelope(seed, lam)
    assert np.all(cut <= envl + 1e-9)          # min(top) can only be lower
    active = cut < 9.0 - 1e-9                   # active envelope region (not capped)
    assert np.allclose(cut[active], np.minimum(envl, np.where(band, g - w * 2.0, np.inf))[active])
    for ax in (0, 1):
        d = np.abs(np.diff(cut, axis=ax))
        both = np.take(active, range(active.shape[ax] - 1), axis=ax) & np.take(
            active, range(1, active.shape[ax]), axis=ax)
        assert float(d[both].max(initial=0.0)) <= lam + 1e-9


def test_slope_cut_offband_intact():
    """Strictly unchanged outside the band: w=0 columns with cut ≥ the column top match the input voxel-for-voxel."""
    env, w = _setup_slope()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=1.0,
    )
    cut = st["cut_grid"]
    yy, xx = np.mgrid[0:32, 0:32]
    intact = (w[xx, yy] == 0) & (cut >= 9.0 - 1e-9)  # not cut where the column top is 9
    assert intact.any()
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    sel_out = intact[out[:, 1], out[:, 2]]
    sel_env = intact[env[:, 1], env[:, 2]]
    assert key(out[sel_out]) == key(env[sel_env])


def test_slope_cut_core_exact_and_slope_shape():
    """The band core is still cut exactly to the concept surface; the cut rises by λ per column away from the core (a slope, not a cliff)."""
    env, w = _setup_slope()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=1.0,
    )
    cut = st["cut_grid"]
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    assert np.allclose(cut[16, :], g[16, :] - 2.0)   # band core = concept surface S−δ
    assert np.allclose(cut[15, :], g[15, :] - 1.0)   # shoulder w=0.5 = S−w·δ
    assert np.allclose(cut[17, :], g[17, :] - 1.0)
    assert np.allclose(cut[14, :], g[14, :])         # first column outside the region = shoulder+λ = g
    assert np.allclose(cut[13, :], g[13, :] + 1.0)   # one column further out = g+λ
    # Band-core env voxels with z ≤ the concept surface are kept, and the water column is placed (same convention as the old path)
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2 and min(zs) == gcol - 4
    assert prov[16, 5].sum() == 3


def test_slope_cut_positive_polarity_untouched():
    """Ground-hugging (+1) is unaffected by slope_cut (matches the default path voxel-for-voxel)."""
    env, w = _setup()
    kw = dict(polarity=+1, depth_stats=None, ground_pct=15.0, smooth_k=1,
              plate_h=2, z_hi=31)
    out0, prov0, _ = compose_surface_channel(env, w, **kw)
    out1, prov1, _ = compose_surface_channel(env, w, slope_cut=True, **kw)
    assert np.array_equal(out0, out1) and np.array_equal(prov0, prov1)


def test_cone_envelope_exact_and_lipschitz():
    """cone_envelope: a single-point seed = seed+λ·d4; any 4-neighborhood has |Δ| ≤ λ."""
    from core.topo_compose import cone_envelope

    seed = np.full((9, 9), np.inf)
    seed[4, 4] = 10.0
    S = cone_envelope(seed, 1.0)
    yy, xx = np.mgrid[0:9, 0:9]
    d4 = np.abs(xx - 4) + np.abs(yy - 4)
    assert np.allclose(S, 10.0 + d4)
    assert float(np.diff(S, axis=0).max()) <= 1.0 + 1e-9
    assert float(np.diff(S, axis=1).max()) <= 1.0 + 1e-9


# ── Harmonic base surface (direction B: Dirichlet-energy-minimizing base) ──


def _dirichlet_energy(B, band):
    """Discrete Dirichlet energy on the band domain, Σ_{c~c'} (B_c − B_c')² (each edge counted once)."""
    e = 0.0
    e += float(((B[1:, :] - B[:-1, :]) ** 2)[band[1:, :] | band[:-1, :]].sum())
    e += float(((B[:, 1:] - B[:, :-1]) ** 2)[band[:, 1:] | band[:, :-1]].sum())
    return e


def test_harmonic_constant_ground_identity():
    """Constant ground ⇒ the harmonic solution inside the band equals that constant (a constant function is harmonic)."""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((24, 24), 7.0)
    band = np.zeros((24, 24), dtype=bool)
    band[10:14, 4:20] = True
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], 7.0)
    assert np.allclose(B[~band], 7.0)


def test_harmonic_linear_ground_exact():
    """Linear ground (discretely harmonic) ⇒ the in-band solution equals the linear extension exactly, with no smoothing loss."""
    from core.topo_compose import _harmonic_base_surface

    yy, xx = np.mgrid[0:24, 0:24]
    g = 3.0 + 0.5 * xx + 0.25 * yy
    band = np.zeros((24, 24), dtype=bool)
    band[8:16, 8:16] = True
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], g[band], atol=1e-8)


def test_harmonic_maximum_principle():
    """Maximum principle: the in-band solution is clamped between the min/max of the boundary (g of adjacent non-band columns) — no overshoot."""
    from core.topo_compose import _harmonic_base_surface

    rng = np.random.default_rng(0)
    g = 5.0 + rng.normal(0, 2.0, size=(32, 32))
    band = np.zeros((32, 32), dtype=bool)
    band[12:20, 6:26] = True
    B = _harmonic_base_surface(g, band)
    from scipy.ndimage import binary_dilation

    boundary = binary_dilation(band) & ~band
    lo, hi = g[boundary].min(), g[boundary].max()
    assert B[band].min() >= lo - 1e-8
    assert B[band].max() <= hi + 1e-8


def test_harmonic_energy_leq_smooth():
    """The Dirichlet energy of the harmonic solution ≤ the smooth setting (the defining property of an energy minimizer)."""
    from core.topo_compose import (
        _harmonic_base_surface,
        _smooth_base_surface,
        band_paths,
    )

    env, w = _setup(bump_y=range(14, 19))
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    band = w > 0.5
    B_h = _harmonic_base_surface(g, band)
    B_s = _smooth_base_surface(g, band_paths(band), band, smooth_win=9)
    # Outside the band both equal g (the smooth setting falls back to g outside the band); the energy difference comes only from inside the band / the boundary
    assert _dirichlet_energy(B_h, band) <= _dirichlet_energy(B_s, band) + 1e-8


def test_harmonic_nan_ground_filled():
    """g contains NaN (empty columns) ⇒ solve after nearest-neighbor fill; the whole output field is finite."""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((20, 20), 6.0)
    g[3:6, 3:6] = np.nan
    band = np.zeros((20, 20), dtype=bool)
    band[4, 0:20] = True  # crosses the NaN region
    B = _harmonic_base_surface(g, band)
    assert np.isfinite(B).all()
    assert np.allclose(B[band], 6.0)  # surroundings are all 6 ⇒ the band interior is 6 too


def test_harmonic_anchor_pulls_to_ground():
    """anchor>0 (screened Poisson): inside the band the solution is pulled back toward g, between the pure harmonic solution and g."""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((30, 30), 4.0)
    band = np.zeros((30, 30), dtype=bool)
    band[13:17, 2:28] = True
    g[band] = 10.0  # in-band ground bulge: the pure harmonic solution ignores it (boundary only); anchor pulls toward 10
    B0 = _harmonic_base_surface(g, band, anchor=0.0)
    Ba = _harmonic_base_surface(g, band, anchor=1.0)
    assert np.allclose(B0[band], 4.0, atol=1e-6)   # boundary is all 4 ⇒ the pure harmonic solution is all 4
    assert Ba[band].mean() > 4.5                    # anchor pulls toward in-band g=10
    assert Ba[band].mean() < 10.0


def test_compose_base_surface_harmonic_runs():
    """compose_surface_channel with base_surface='harmonic': the recessed path runs end to end,
    the channel surface stays below the base, and outside the band is unchanged."""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        base_surface="harmonic",
    )
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2
    assert zs == set(range(min(zs), max(zs) + 1))  # solid water column
    # Outside the band is unchanged voxel-for-voxel
    off = out[(out[:, 1] != 16) & (out[:, 1] != 15) & (out[:, 1] != 17)]
    env_off = env[(env[:, 1] != 16) & (env[:, 1] != 15) & (env[:, 1] != 17)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(off) == key(env_off)


def test_compose_base_surface_invalid_rejected():
    env, w = _setup()
    with pytest.raises(ValueError):
        compose_surface_channel(
            env, w, polarity=+1, ground_pct=15.0, smooth_k=1, z_hi=31,
            base_surface="bogus",
        )


def test_harmonic_map_edge_neumann_no_droop():
    """The band touches the map edge: zero-flux Neumann, and constant ground does not droop toward 0 (regression test)."""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((20, 20), 6.0)
    band = np.zeros((20, 20), dtype=bool)
    band[4, :] = True  # spans the whole row; both ends touch the map boundary
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], 6.0)


def test_harmonic_full_map_band_pinned():
    """The band covers the whole map (no Dirichlet boundary): the singularity guard pins the first column; the solution is finite and equals the pin value."""
    from core.topo_compose import _harmonic_base_surface

    g = np.arange(16, dtype=np.float64).reshape(4, 4)
    band = np.ones((4, 4), dtype=bool)
    B = _harmonic_base_surface(g, band)
    assert np.isfinite(B).all()
    assert np.allclose(B, g[0, 0])  # one pin + full Neumann ⇒ constant solution = the pin value


def test_fill_down_bridges_gap_to_environment_top():
    """Support is filled only down to the environment top below and is 6-adjacent to it; the support span belongs to the environment."""
    from core.topo_compose import compose_surface_channel

    parts = [_col(x, y, range(0, 41)) for x in range(24) for y in range(24)
             if not (x == 12 and y == 12)]
    parts.append(_col(12, 12, range(0, 21)))
    env = np.concatenate(parts, axis=0)
    w = np.zeros((24, 24))
    w[12, :] = 1.0
    kw = dict(polarity=-1,
              depth_stats={"bot_dev_p10": -1.0, "fill_thick_median": 1.0},
              ground_pct=100.0, smooth_k=1, max_dig=4.0, z_hi=63)
    out, prov, _ = compose_surface_channel(env, w, **kw)
    zs = sorted(out[(out[:, 1] == 12) & (out[:, 2] == 12)][:, 3].tolist())
    assert zs[0] == 0
    assert zs == list(range(zs[-1] + 1))
    con_z = np.where(prov[12, 12, :] > 0)[0]
    assert len(con_z) > 0 and con_z.min() > 21
    assert not bool((prov[12, 12, :21] > 0).any())

    out3, prov3, _ = compose_surface_channel(env, w, fill_down=False, **kw)
    zs3 = sorted(out3[(out3[:, 1] == 12) & (out3[:, 2] == 12)][:, 3].tolist())
    concept_bottom = int(np.where(prov3[12, 12] > 0)[0].min())
    assert concept_bottom > 21
    assert concept_bottom - 1 not in zs3


def test_fill_down_never_uses_world_base_as_support():
    """When the channel bed is already below the original shell-column bottom, do not dig further, and do not fill down to z_lo."""
    from core.topo_compose import compose_surface_channel

    parts = [_col(x, y, range(0, 31)) for x in range(24) for y in range(24)
             if not (x == 12 and y == 12)]
    parts.append(_col(12, 12, range(20, 23)))
    env = np.concatenate(parts, axis=0)
    w = np.zeros((24, 24))
    w[12, :] = 1.0
    out, _, _ = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -1.0, "fill_thick_median": 1.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
    )
    zs = out[(out[:, 1] == 12) & (out[:, 2] == 12)][:, 3]
    assert zs.min() > 0
    assert zs.max() <= 31
