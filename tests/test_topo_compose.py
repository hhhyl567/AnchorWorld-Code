"""Synthetic-data unit tests for topo_compose (v9 geometric two-world composition).

Coverage:
- Flat environment + raised concept: the band rises, outside the band is strictly unchanged, the w gradient transitions monotonically, and columns have no gaps;
- Recessed concept: voxels below the environment ground appear inside the band, and a column whose top is below ground is not filled;
- Sequential composition of multiple concepts, and robustness to one or many empty columns.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import W_EPS, compose_geometry, estimate_ground_map

GRID = (32, 32)
Z_HI = 31


def _column(x, y, zs):
    """Build [n,4] coords for one planar column."""
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab_grid(cols, z0=4, z1=9):
    """Full rectangular slab [z0..z1] at every column in ``cols`` ((x,y) list)."""
    return np.concatenate([_column(x, y, range(z0, z1 + 1)) for x, y in cols], axis=0)


def _col_set(coords, x, y):
    sel = (coords[:, 1] == x) & (coords[:, 2] == y)
    return set(coords[sel, 3].tolist())


def _all_cols(grid=GRID):
    return [(x, y) for x in range(grid[0]) for y in range(grid[1])]


def _w_zero(coords):
    return np.zeros(coords.shape[0], dtype=np.float64)


# ── estimate_ground_map ──────────────────────────────────────────────────────


def test_ground_map_flat_slab():
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # 6 occupied z per column
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # "lower" rank: floor(0.15 * 5) = 0 → z = 4 everywhere
    assert g.shape == GRID
    assert np.allclose(g, 4.0)


def test_ground_map_empty_columns_filled_and_smoothed():
    cols = [(x, y) for x in range(8) for y in range(8) if (x, y) != (3, 3)]
    env = _slab_grid(cols, z0=10, z1=13)
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # Empty columns take the global default (median of valid = 10).
    assert np.isfinite(g).all()
    assert g[3, 3] == pytest.approx(10.0)
    # Smoothing keeps a fully-covered region at its level.
    g_s = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=5)
    assert g_s[0, 0] == pytest.approx(10.0, abs=0.5)


def test_ground_map_rejects_bad_args():
    with pytest.raises(ValueError):
        estimate_ground_map(np.zeros((0, 4), dtype=np.int64), GRID, ground_pct=0.0)
    with pytest.raises(ValueError):
        estimate_ground_map(np.zeros((3, 3), dtype=np.int64), GRID)


# ── estimate_ground_map_pmf ──────────────────────────────────────────────────

from core.topo_compose import estimate_ground_map_pmf  # noqa: E402


def test_pmf_matches_pct_on_clean_flat_world():
    """A flat, solid world: PMF matches the percentile method (nothing to shave)."""
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    g_pct = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    g_pmf = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    np.testing.assert_allclose(g_pmf, g_pct, atol=1e-9)


def test_pmf_pulls_down_floating_island():
    """A floating column (its base far above the neighborhood ground) is pulled back to the ground by PMF; the percentile method cannot."""
    cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1]) if (x, y) != (16, 16)]
    env = _slab_grid(cols, z0=4, z1=9)
    floater = _column(16, 16, range(20, 25))  # this column has only z=20..24 (truly floating)
    env = np.concatenate([env, floater], axis=0)
    g_pct = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    assert g_pct[16, 16] == pytest.approx(20.0)  # the percentile method treats the island base as ground
    g_pmf = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    assert g_pmf[16, 16] == pytest.approx(4.0, abs=1e-9)
    assert g_pmf[0, 0] == pytest.approx(4.0, abs=1e-9)  # a normal column is unaffected


def test_pmf_preserves_smooth_slope():
    """A real gentle slope (a stair of 1 voxel per 4 columns) should be kept as a whole inside the slope threshold."""
    cols = []
    for x in range(GRID[0]):
        for y in range(GRID[1]):
            z0 = 4 + x // 4
            cols.append(_column(x, y, range(z0, z0 + 4)))
    env = np.concatenate(cols, axis=0)
    g = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    for x in (0, 8, 16, 24, 31):
        assert g[x, 0] == pytest.approx(4 + x // 4, abs=1.0)


def test_pmf_wide_island_needs_wide_window():
    """An "island" wider than the largest window is not shaved (the semantic upper bound of the window) — a narrower decision matches the PMF definition."""
    island = [(x, y) for x in range(10, 26) for y in range(10, 26)]
    ground_cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1])
                   if (x, y) not in set(island)]
    env = _slab_grid(ground_cols, z0=4, z1=9)
    env = np.concatenate(
        [env] + [_column(x, y, range(20, 24)) for x, y in island], axis=0)
    g_small = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1,
                                      windows=(3, 7), dh0=1.0, dh_slope=0.0)
    assert g_small[18, 18] > 10.0  # the window is too small to eat a 16×16 plateau
    g_big = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1,
                                    windows=(3, 7, 31), dh0=1.0, dh_slope=0.0)
    assert g_big[18, 18] == pytest.approx(4.0, abs=1.5)  # a large window shaves it back to the ground


def test_pmf_empty_input_and_empty_columns():
    g = estimate_ground_map_pmf(np.zeros((0, 4), dtype=np.int64), GRID)
    assert np.allclose(g, 0.0)
    cols = [(x, y) for x in range(8) for y in range(8) if (x, y) != (3, 3)]
    env = _slab_grid(cols, z0=10, z1=13)
    g = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    assert np.isfinite(g).all()
    assert g[3, 3] == pytest.approx(10.0, abs=1.0)  # an empty column is filled from the nearest neighbor


def test_ground_method_dispatch():
    """set_ground_method global switch: pmf/pct dispatch correctly, an illegal value raises, and the default is unchanged."""
    from core.topo_compose import set_ground_method

    cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1]) if (x, y) != (16, 16)]
    env = _slab_grid(cols, z0=4, z1=9)
    env = np.concatenate([env, _column(16, 16, range(20, 25))], axis=0)
    try:
        set_ground_method("pmf")
        assert estimate_ground_map(env, GRID, ground_pct=15.0,
                                   smooth_k=1)[16, 16] == pytest.approx(4.0)
        set_ground_method("pct")
        assert estimate_ground_map(env, GRID, ground_pct=15.0,
                                   smooth_k=1)[16, 16] == pytest.approx(20.0)
    finally:
        set_ground_method("pct")
    with pytest.raises(ValueError):
        set_ground_method("xxx")
    with pytest.raises(ValueError):
        estimate_ground_map(env, GRID, method="xxx")


# ── Raised concept (wall type) ───────────────────────────────────────────────


def _wall_setup(band_cols):
    """Flat env slab + concept world whose band columns carry a tall pillar."""
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # g_env = 4
    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_cols:
        parts.append(_column(x, y, range(10, 20)))  # pillar z=10..19
    con = np.concatenate(parts, axis=0)
    # concept band column: 16 occupied z=4..19 → p15 rank floor(.15*15)=2 → g_con=6,
    # h_max = 19-6 = 13
    return env, con


def test_raised_concept_grows_inside_band_and_leaves_outside_untouched():
    band = [(10, y) for y in range(32)]
    env, con = _wall_setup(band)
    w_env = np.zeros(env.shape[0])
    w_env[(env[:, 1] == 10)] = 1.0
    w_con = np.zeros(con.shape[0])
    w_con[(con[:, 1] == 10)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    # Strictly unchanged outside the band
    outside = out[out[:, 1] != 10]
    env_out = env[env[:, 1] != 10]
    key_of = lambda a: a[:, 1] * (GRID[1] * (Z_HI + 1)) + a[:, 2] * (Z_HI + 1) + a[:, 3]
    assert np.array_equal(np.unique(key_of(outside)), np.unique(key_of(env_out)))
    # Inside the band it rises: well above the environment slab top
    band_z = _col_set(out, 10, 5)
    assert max(band_z) > 9
    # No gap inside the column: continuous from column bottom to column top
    assert band_z == set(range(min(band_z), max(band_z) + 1))


def test_weight_gradient_grows_monotonically():
    # One w level per column: 0, 0.25, 0.5, 0.75, 1.0 → column tops are monotonically non-decreasing.
    # The environment uses a single-layer ground (e_max=0), decoupling "the environment yields from the top"
    # from "the concept grows up from the ground", so concept-growth monotonicity is checked alone
    # (when the two are combined the surface = max of the two; see the docs).
    band = [(10 + i, 5) for i in range(5)]
    env = _slab_grid(_all_cols(), z0=4, z1=4)  # single-layer ground, g_env=4, e_max=0
    parts = [_slab_grid(_all_cols(), z0=4, z1=4)]
    for x, y in band:
        parts.append(_column(x, y, range(5, 18)))  # column z=4..17, g_con=5, h_max=12
    con = np.concatenate(parts, axis=0)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    w_env = np.zeros(env.shape[0])
    w_con = np.zeros(con.shape[0])
    for (x, _y), lv in zip(band, levels):
        w_env[(env[:, 1] == x) & (env[:, 2] == 5)] = lv
        w_con[(con[:, 1] == x) & (con[:, 2] == 5)] = lv
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    tops = [max(_col_set(out, x, 5)) for x, _ in band]
    assert all(a < b for a, b in zip(tops, tops[1:])), tops
    assert tops[0] == 4  # w=0: keep the environment ground
    # Every column with w>0 is solid (fill)
    for (x, _), lv in zip(band, levels):
        if lv > 0:
            zs = _col_set(out, x, 5)
            assert zs == set(range(min(zs), max(zs) + 1))


def test_env_recession_monotonic_in_w():
    # Environment yielding is monotone: a larger w keeps a lower top on the environment column.
    # The concept uses a single-layer ground (h_max=0: only activate the column, do not grow it) to isolate pure yielding.
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        env_parts.append(_column(10, y, range(10, 20)))  # tall structure inside the environment band
    env = np.concatenate(env_parts, axis=0)
    con = _slab_grid(_all_cols(), z0=4, z1=4)  # single-layer concept ground
    tops = []
    for lv in (0.0, 0.25, 0.5, 0.75, 1.0):
        w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = lv
        w_con = np.zeros(con.shape[0]); w_con[con[:, 1] == 10] = lv
        out = compose_geometry(
            env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
            fill=False, z_lo=0, z_hi=Z_HI,
        )
        tops.append(max(_col_set(out, 10, 5)))
    assert all(a >= b for a, b in zip(tops, tops[1:])), tops
    assert tops[0] == 19  # w=0 leaves it alone
    assert tops[-1] < tops[0]


def test_environment_yields_to_concept_inside_band():
    # The environment has a tall structure (a tree) inside the band: at w=1 everything above the surface is removed, leaving only crust e<=0
    band = [(10, 5)]
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    env = np.concatenate(env_parts, axis=0)
    con = _slab_grid(_all_cols(), z0=4, z1=9)
    w_env = np.zeros(env.shape[0])
    w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0])
    w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=5,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert max(zs) <= 9  # environment z=10..17 has yielded; the concept column top is back at the slab top
    assert 17 not in zs
    assert min(zs) == 4  # crust is kept


# ── Recessed concept (river / ditch type) ────────────────────────────────────


def test_recessed_concept_digs_below_env_ground():
    # Concept world: in-band columns have a deep bed (z=2..3, below the usual slab bottom of 4).
    # An in-band column of 12 voxels z=2..13 → g_con is a low percentile → h<0 voxels are kept by w and placed below g_env.
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    parts = [_slab_grid(_all_cols(), z0=4, z1=13)]
    band = [(10, 5)]
    for x, y in band:
        parts.append(_column(x, y, [2, 3]))  # deep bed
    con = np.concatenate(parts, axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    band_z = _col_set(out, 10, 5)
    out_z = _col_set(out, 11, 5)
    assert min(band_z) < min(out_z)  # recessed inside the band
    assert min(band_z) < 4           # below the environment slab bottom


def test_channel_column_below_ground_is_not_filled():
    # The concept column inside the band sits entirely below its (smoothed-up) ground → dig only, do not trigger a solid fill.
    env = _slab_grid(_all_cols(), z0=8, z1=13)  # g_env = 8
    # Concept: ordinary columns are a slab z=8..13 (g=8); the single in-band column has only z=2,3,4.
    # At smooth_k=3 the in-band g_con ≈ (2 + 8*8)/9 ≈ 7.3 → every h<0.
    parts = [_slab_grid(_all_cols(), z0=8, z1=13)]
    band = [(10, 5)]
    for x, y in band:
        # Remove that column's slab and replace it with a low column
        pass
    base = parts[0]
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    con = np.concatenate([base[keep], _column(10, 5, [2, 3, 4])], axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    # Environment crust e<=0 is kept (z=8); concept voxels are placed below g_env; nothing fills solid above 8
    assert max(zs) <= 8
    assert min(zs) < 8
    assert not any(z > 8 for z in zs)


# ── Robustness ───────────────────────────────────────────────────────────────


def test_empty_concept_columns_contribute_nothing():
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    con = _column(5, 5, range(4, 10))  # a concept world with only one column
    w_env = np.ones(env.shape[0])
    w_con = np.ones(con.shape[0])
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    assert out.shape[0] > 0
    # Concept column w=1: after environment column (5,5) yields, the concept slab is placed back aligned to the default ground
    assert len(_col_set(out, 5, 5)) > 0
    # Where the concept column is empty the environment does not yield (no hole): other columns stay as the environment
    assert _col_set(out, 7, 7) == set(range(4, 10))


def test_empty_env_columns_filled_by_default_ground():
    # The environment has no voxels inside the band (an empty column) → g_env uses the global default, and the concept can still grow.
    cols = [(x, y) for x in range(32) for y in range(32) if not (x == 10 and y == 5)]
    env = _slab_grid(cols, z0=4, z1=9)
    con = _slab_grid(_all_cols(), z0=4, z1=15)
    w_env = np.zeros(env.shape[0])
    w_con = np.ones(con.shape[0])
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert len(zs) > 0  # the empty column is occupied by the concept
    assert zs == set(range(min(zs), max(zs) + 1))  # solid


def test_both_empty_returns_empty():
    out = compose_geometry(
        np.zeros((0, 4), dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.zeros(0),
        np.zeros(0),
        grid_shape=GRID,
    )
    assert out.shape == (0, 4)


def test_sequential_compose_two_concepts():
    # Sequential composition of two classes: the second class composes again using the first result as the environment, and both bands take effect.
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    band_a = [(10, y) for y in range(32)]
    band_b = [(20, y) for y in range(32)]
    con_a_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_a:
        con_a_parts.append(_column(x, y, range(10, 16)))
    con_a = np.concatenate(con_a_parts, axis=0)
    con_b_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_b:
        con_b_parts.append(_column(x, y, range(10, 18)))
    con_b = np.concatenate(con_b_parts, axis=0)

    cur = env
    for con, bx in ((con_a, 10), (con_b, 20)):
        w_cur = np.zeros(cur.shape[0])
        w_con = np.zeros(con.shape[0])
        w_cur[cur[:, 1] == bx] = 1.0
        w_con[con[:, 1] == bx] = 1.0
        cur = compose_geometry(
            cur, con, w_cur, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
            fill=True, z_lo=0, z_hi=Z_HI,
        )
    assert max(_col_set(cur, 10, 5)) > 9
    assert max(_col_set(cur, 20, 5)) > 9
    assert max(_col_set(cur, 15, 5)) == 9  # unchanged between the two bands


def test_z_clamped_to_world():
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        parts.append(_column(10, y, range(10, 31)))
    con = np.concatenate(parts, axis=0)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[con[:, 1] == 10] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    assert out[:, 3].max() <= Z_HI
    assert out[:, 3].min() >= 0


def test_weight_length_mismatch_raises():
    env = _slab_grid([(0, 0)], z0=4, z1=9)
    con = _slab_grid([(0, 0)], z0=4, z1=9)
    with pytest.raises(ValueError):
        compose_geometry(
            env, con, np.zeros(3), np.zeros(con.shape[0]), grid_shape=GRID
        )


# ── band_growth_coverage (general quality metric for concept SS) ─────────────


def test_band_growth_coverage_basic():
    from core.topo_compose import band_growth_coverage

    env_like = _slab_grid(_all_cols(), z0=4, z1=9)  # no growth (h_max=5)
    w = np.zeros(env_like.shape[0])
    w[env_like[:, 1] == 10] = 1.0  # band = x==10
    m = band_growth_coverage(
        env_like, w, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m["n_band_cols"] == 32
    assert m["coverage"] == 0.0  # flat ground has no growth

    # Add a pillar to half of the in-band columns → coverage 0.5
    parts = [env_like]
    grown_cols = [(10, y) for y in range(0, 32, 2)]
    for x, y in grown_cols:
        parts.append(_column(x, y, range(10, 16)))  # h_max = 10 ≥ 8
    cd = np.concatenate(parts, axis=0)
    w2 = np.zeros(cd.shape[0])
    w2[cd[:, 1] == 10] = 1.0
    m2 = band_growth_coverage(
        cd, w2, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m2["n_grown"] == 16
    assert m2["coverage"] == pytest.approx(0.5)
    # Raising the threshold → coverage is monotonically non-increasing
    m3 = band_growth_coverage(
        cd, w2, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=20
    )
    assert m3["coverage"] == 0.0


def test_band_growth_coverage_ignores_offband_growth():
    from core.topo_compose import band_growth_coverage

    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        parts.append(_column(20, y, range(10, 25)))  # tall column outside the band (w=0)
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(cd.shape[0])
    w[cd[:, 1] == 10] = 1.0  # band is at x==10, tall columns are at x==20
    m = band_growth_coverage(
        cd, w, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m["coverage"] == 0.0  # growth outside the band is not counted


def test_band_growth_coverage_empty():
    from core.topo_compose import band_growth_coverage

    m = band_growth_coverage(
        np.zeros((0, 4), dtype=np.int64), np.zeros(0), grid_shape=GRID
    )
    assert m["coverage"] == 0.0 and m["n_band_cols"] == 0


def test_max_dig_caps_concept_roots():
    # The concept column has roots deep below ground (h<0 is very deep): max_dig caps the placement depth at g_env−max_dig.
    env = _slab_grid(_all_cols(), z0=10, z1=15)  # g_env = 10
    base = _slab_grid(_all_cols(), z0=10, z1=15)
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    # In-band column: slab + deep roots z=2..9 (g_con is smoothed upward → every root has h<0)
    con = np.concatenate([base[keep], _column(10, 5, range(2, 16))], axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out_none = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, max_dig=None, z_lo=0, z_hi=Z_HI,
    )
    out_cap = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, max_dig=2.0, z_lo=0, z_hi=Z_HI,
    )
    zs_none = _col_set(out_none, 10, 5)
    zs_cap = _col_set(out_cap, 10, 5)
    assert min(zs_none) < min(zs_cap)          # without a cap the roots go deeper
    assert min(zs_cap) >= 10 - 2               # capped at g_env−max_dig (after smoothing g_env≥10)
    assert max(zs_cap) == max(zs_none)         # the cap does not affect upward growth


# ── compose_geometry_union (multi-donor union composition) ──────────────────


def test_union_complementary_donors_cover_band():
    """Each of two donors grows half of the in-band columns → the union covers everything, with no holes."""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # Donor A: flat ground + pillars on even y; donor B: flat ground + pillars on odd y
    da = [_slab_grid(_all_cols(), z0=4, z1=9)] + [
        _column(10, y, range(10, 16)) for y in range(0, 32, 2)
    ]
    db = [_slab_grid(_all_cols(), z0=4, z1=9)] + [
        _column(10, y, range(10, 16)) for y in range(1, 32, 2)
    ]
    da, db = np.concatenate(da), np.concatenate(db)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = np.zeros(da.shape[0]); wa[da[:, 1] == 10] = 1.0
    wb = np.zeros(db.shape[0]); wb[db[:, 1] == 10] = 1.0
    out, donor = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    for y in range(32):
        zs = _col_set(out, 10, y)
        assert max(zs) > 9  # every in-band column has a wall
    # Donors alternate: even columns = A(0), odd columns = B(1)
    assert donor[10, 0] == 0 and donor[10, 1] == 1
    assert (donor[10, :] >= 0).all()


def test_union_selects_tallest_donor():
    """Several donors on the same column: take the one with the greatest growth height."""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    da = np.concatenate([_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 13))])
    db = np.concatenate([_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))])
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    wa = np.zeros(da.shape[0]); wa[(da[:, 1] == 10) & (da[:, 2] == 5)] = 1.0
    wb = np.zeros(db.shape[0]); wb[(db[:, 1] == 10) & (db[:, 2] == 5)] = 1.0
    out, donor = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    assert donor[10, 5] == 1  # the taller B was selected
    zs = _col_set(out, 10, 5)
    # Column B: g_con (14 values over 4..17, p15→5), h_max=12 → z' top = 4+12=16
    assert max(zs) == 16
    assert zs == set(range(min(zs), max(zs) + 1))  # fill is solid


def test_union_empty_donor_column_keeps_env():
    """An in-band column with no donor: the environment does not yield (no hole)."""
    from core.topo_compose import compose_geometry_union

    env = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    )
    da = _slab_grid(_all_cols(), z0=4, z1=9)  # the donor is entirely flat ground (no growth)
    w_env = np.ones(env.shape[0])
    wa = np.ones(da.shape[0])
    out, donor = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="max_height",
    )
    # At (10,5) the donor has only a flat slab (h_max=5, no growth above the slab, but kept voxels remain)
    # — semantics: if a donor is present it yields and replaces; identical to single-donor compose_geometry
    out_single = compose_geometry(
        env, da, w_env, wa,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out) == key(out_single)  # K=1 matches the single donor voxel-for-voxel


def test_union_truly_empty_donor_column_preserves_env():
    """A donor with no voxels at all on a column → the environment is kept as-is (the hole is honest, the environment is not damaged)."""
    from core.topo_compose import compose_geometry_union

    env = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    )
    # The donor has no voxels at (10,5)
    da = _slab_grid([(x, y) for x, y in _all_cols() if (x, y) != (10, 5)], z0=4, z1=9)
    w_env = np.ones(env.shape[0])
    wa = np.ones(da.shape[0])
    out, donor = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    assert donor[10, 5] == -1
    assert _col_set(out, 10, 5) == set(range(4, 18))  # the environment column is kept intact (including the tall structure)


def test_union_respects_max_dig_and_clamp():
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=10, z1=15)
    base = _slab_grid(_all_cols(), z0=10, z1=15)
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    da = np.concatenate([base[keep], _column(10, 5, range(2, 16))], axis=0)  # deep-root column
    db = _slab_grid(_all_cols(), z0=10, z1=15)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    wa = np.zeros(da.shape[0]); wa[(da[:, 1] == 10) & (da[:, 2] == 5)] = 1.0
    wb = np.zeros(db.shape[0]); wb[(db[:, 1] == 10) & (db[:, 2] == 5)] = 1.0
    out, _ = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=3, fill=True, max_dig=2.0,
        z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert min(zs) >= 10 - 2  # max_dig cap
    assert out[:, 3].max() <= Z_HI


def test_union_requires_donors():
    from core.topo_compose import compose_geometry_union

    env = _slab_grid([(0, 0)], z0=4, z1=9)
    with pytest.raises(ValueError):
        compose_geometry_union(env, [], np.zeros(6), [], grid_shape=GRID)


# ── Union donor selection: polarity (environment reference tail q90) vs max_height ──


def _raised_setup():
    """Raised type: the environment is a flat slab, and donor in-band columns carry pillars."""
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # e_max = 5
    da = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9)]
        + [_column(10, y, range(10, 16)) for y in range(32)]
    )
    db = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9)]
        + [_column(10, y, range(10, 19)) for y in range(32)]
    )
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = np.ones(da.shape[0]) * (da[:, 1] == 10)
    wb = np.ones(db.shape[0]) * (db[:, 1] == 10)
    return env, [da, db], w_env, [wa, wb]


def _recess_setup(with_spike=False):
    """Recessed type: the environment inside the band is a tall structure; donor in-band columns are water columns (a low column face).

    donor A: water column z=[3..7] (top_dev=4, a higher column face);
    donor B: water column z=[1,2,3] (top_dev=2, a lower column face → should be selected);
    (with_spike) donor C: same as B, but (10,7) has a spiked stray column z=[1,2,3,20,21,22];
    also at (10,20) all three donors only grow a tall column (top_dev=12 > q95 → all disqualified → left empty).
    """
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        if y != 20:
            env_parts.append(_column(10, y, range(10, 23)))  # tall environment structure inside the band
    env = np.concatenate(env_parts, axis=0)

    def _donor(chan, spike_col=None):
        parts = [_slab_grid(_all_cols(), z0=8, z1=13)]
        for y in range(32):
            if y == 20:
                parts.append(_column(10, 20, range(8, 23)))  # a column that only grows tall
            elif spike_col is not None and y == spike_col:
                parts.append(_column(10, y, [1, 2, 3, 20, 21, 22]))  # stray column
            else:
                parts.append(_column(10, y, chan))
        return np.concatenate(parts, axis=0)

    da = _donor([3, 4, 5, 6, 7])
    db = _donor([1, 2, 3])
    donors = [da, db]
    if with_spike:
        donors.append(_donor([1, 2, 3], spike_col=7))
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    w_ds = [(d[:, 1] == 10).astype(np.float64) for d in donors]
    return env, donors, w_env, w_ds


def test_polarity_raised_class_equals_max_height():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    out_p, dm_p = compose_geometry_union(env, donors, w_env, w_ds, select="polarity", **kw)
    out_m, dm_m = compose_geometry_union(env, donors, w_env, w_ds, select="max_height", **kw)
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out_p) == key(out_m)      # raised type: polarity matches max_height voxel-for-voxel
    assert np.array_equal(dm_p, dm_m)
    assert (dm_p[10, :] == 1).all()      # the taller donor B is selected everywhere


def test_polarity_recess_class_picks_lowest_surface():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup()
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity",
    )
    # A ditch column selects the lower column face: A's in-column p15 ground sits above the ditch bed (top_dev=9,
    # placed column face g_env+9); B's lower bed pulls p15 even lower (top_dev=11, column face
    # g_env+11 is higher) → A wins (the recessed class takes the lowest placed column face).
    assert dm[10, 5] == 0
    zs = _col_set(out, 10, 5)
    # The selected donor's column face (g_env+top_dev=15) is far below the tall environment structure it replaces (22)
    assert 9 < max(zs) <= 15 and max(zs) < 22
    # At (10,20) all three donors only grow tall (top_dev=12 > q95≈4) → all disqualified → left empty, environment kept
    assert dm[10, 20] == -1
    assert _col_set(out, 10, 20) == set(range(4, 10))


def test_polarity_spike_does_not_flip_recess():
    """A single tall stray column must not flip recessed-class polarity, and the column that holds the stray column must not select the stray-column donor."""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup(with_spike=True)
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity",
    )
    assert dm[10, 7] == 0              # stray-column donor C loses; the low-water A is still selected
    assert max(_col_set(out, 10, 7)) <= 16   # the spike does not enter the composite (column face ≈15)


def test_polarity_recess_via_max_height_shows_ridge():
    """Control: the same recess scene under max_height → the stray column is selected (reproduces the v8b white ridge)."""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup(with_spike=True)
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="max_height",
    )
    assert dm[10, 7] == 2  # max_height selects donor C, which carries the stray column
    assert max(_col_set(out, 10, 7)) >= 20  # the spike enters the composite (white ridge)


def test_union_select_rejects_unknown():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    with pytest.raises(ValueError):
        compose_geometry_union(
            env, donors, w_env, w_ds, grid_shape=GRID, select="bogus"
        )


# ── DP donor assignment along the skeleton, and bridging small holes ────────


def test_band_paths_line_and_junction():
    from core.topo_compose import band_paths

    band = np.zeros((16, 16), dtype=bool)
    band[5, 2:12] = True  # one horizontal band
    paths = band_paths(band)
    cols = set()
    for p in paths:
        cols.update(p)
    # The skeleton should cover the centerline of the horizontal band
    assert (5, 5) in cols
    assert sum(len(p) for p in paths) >= 8

    band2 = np.zeros((16, 16), dtype=bool)
    band2[5, 2:12] = True
    band2[2:12, 5] = True  # a cross
    paths2 = band_paths(band2)
    assert len(paths2) >= 4  # the cross junction splits into 4 arms
    assert any((5, 5) in p for p in paths2)


def test_dp_assign_minimizes_switches():
    from core.topo_compose import dp_donor_assign_path

    path = [(i, 0) for i in range(4)]
    # donor 0: usable everywhere, top=10; donor 1: columns 0,1,3 usable at top=11, column 2 unusable
    top = np.full((2, 8, 8), -np.inf)
    valid = np.zeros((2, 8, 8), dtype=bool)
    for i in range(4):
        top[0, i, 0] = 10.0
        valid[0, i, 0] = True
        if i != 2:
            top[1, i, 0] = 11.0
            valid[1, i, 0] = True
    # Default penalty: donor 0 the whole way (two switches plus a jump lose to a stable 10)
    a = dp_donor_assign_path(path, top, valid)
    assert a.tolist() == [0, 0, 0, 0]
    # No switch/jump penalty: take the tallest per column (B,B,A,B)
    b = dp_donor_assign_path(path, top, valid, jump_weight=0.0, switch_penalty=0.0)
    assert b.tolist() == [1, 1, 0, 1]


def test_dp_assign_hole_column_stays_empty():
    from core.topo_compose import dp_donor_assign_path

    path = [(i, 0) for i in range(3)]
    top = np.full((1, 8, 8), -np.inf)
    valid = np.zeros((1, 8, 8), dtype=bool)
    valid[0, 0, 0] = True
    valid[0, 2, 0] = True  # column 1 has no donor
    top[0, 0, 0] = 10.0
    top[0, 2, 0] = 12.0
    a = dp_donor_assign_path(path, top, valid)
    assert a.tolist() == [0, -1, 0]  # the hole is kept as-is


def test_bridge_path_gaps_interp_and_span_limit():
    from core.topo_compose import bridge_path_gaps

    path = [(i, 0) for i in range(10)]
    served = np.array([True, False, False, True, True, False, False, False, False, True])
    tops = np.array([10.0, np.nan, np.nan, 14.0, 14.0, np.nan, np.nan, np.nan, np.nan, 20.0])
    b = bridge_path_gaps(path, served, tops, max_span=8)
    # Short span [1,2]: linear interpolation 10→14: 11.33, 12.67
    assert b[(1, 0)] == pytest.approx(11.333, abs=0.01)
    assert b[(2, 0)] == pytest.approx(12.667, abs=0.01)
    # The long span [5..8] (4 ≤ 8) is also bridged: 14→20
    assert (5, 0) in b and (8, 0) in b
    b2 = bridge_path_gaps(path, served, tops, max_span=2)
    assert (1, 0) in b2 and (2, 0) in b2      # the short span is still bridged
    assert (5, 0) not in b2                    # the long span is left empty as-is


def test_bridge_path_gaps_endpoint_onesided():
    from core.topo_compose import bridge_path_gaps

    path = [(i, 0) for i in range(5)]
    served = np.array([False, False, True, True, True])
    tops = np.array([np.nan, np.nan, 9.0, 9.0, 9.0])
    b = bridge_path_gaps(path, served, tops, max_span=4)
    assert b[(0, 0)] == 9.0 and b[(1, 0)] == 9.0  # flat extension on the endpoint side


def test_union_dp_matches_percolumn_when_no_penalty():
    """When γ=jump=0, DP reduces to the per-column polarity optimum (consistency)."""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    out_p, dm_p = compose_geometry_union(env, donors, w_env, w_ds, select="polarity", **kw)
    out_d, dm_d = compose_geometry_union(
        env, donors, w_env, w_ds, select="dp",
        switch_penalty=0.0, jump_weight=0.0, **kw,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out_d) == key(out_p)
    # Assignments agree on the band columns the skeleton covers
    xs = [p for path in [np.argwhere(np.zeros((1,1)))] for p in path]  # placeholder
    assert (dm_d[10, :] == dm_p[10, :]).all()


def test_union_dp_reduces_switches():
    """When the two donors are alternately optimal column by column, DP (default penalty) should reduce donor switches."""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # donor A: even-y pillars are height 16, odd-y pillars are height 12; donor B is the reverse
    da = [_slab_grid(_all_cols(), z0=4, z1=9)]
    db = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        da.append(_column(10, y, range(10, 17 if y % 2 == 0 else 13)))
        db.append(_column(10, y, range(10, 13 if y % 2 == 0 else 17)))
    da, db = np.concatenate(da), np.concatenate(db)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    wb = (db[:, 1] == 10).astype(np.float64)
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    _, dm_pc = compose_geometry_union(env, [da, db], w_env, [wa, wb], select="polarity", **kw)
    _, dm_dp = compose_geometry_union(env, [da, db], w_env, [wa, wb], select="dp", **kw)
    sw = lambda m: int((np.diff(m[10, :]) != 0).sum())
    assert sw(dm_dp) < sw(dm_pc)  # DP switches less


def test_union_bridge_fills_pinhole():
    """An in-band column with no donor is bridged (marked −2); an oversized hole is left empty as-is."""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # Donor: (10,15) has no voxels at all (the slab is dug out too); the other band columns have pillars
    da = [_slab_grid([c for c in _all_cols() if c != (10, 15)], z0=4, z1=9)]
    for y in range(32):
        if y != 15:
            da.append(_column(10, y, range(10, 16)))
    da = np.concatenate(da)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    out, dm = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity", bridge_max_span=4,
    )
    assert dm[10, 15] == -2  # bridge marker
    zs = _col_set(out, 10, 15)
    assert max(zs) > 9       # the pinhole is filled (column top interpolated from neighbors)
    assert zs == set(range(min(zs), max(zs) + 1))


def test_union_bridge_respects_max_span():
    """Columns in a hole span longer than max_span are not bridged."""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    da = [_slab_grid([c for c in _all_cols() if not (c[0] == 10 and 10 <= c[1] <= 25)], z0=4, z1=9)]
    for y in range(32):
        if not (10 <= y <= 25):  # a 16-column-long hole
            da.append(_column(10, y, range(10, 16)))
    da = np.concatenate(da)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    out, dm = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity", bridge_max_span=4,
    )
    # The long hole on the skeleton path is left empty (donor_map = -1, the environment keeps the flat ground)
    assert (dm[10, 12:23] == -1).all()


# ── SDEdit base (band-shaped thin plate + a half-noise initial point) ───────


def test_band_slab_occupancy():
    from core.topo_compose import band_slab_occupancy

    w = np.zeros((8, 8))
    w[3, :] = 1.0
    w[5, :] = 0.4
    occ = band_slab_occupancy(w, z_lo=10, z_hi=14, band_thresh=0.5, z_size=32)
    assert occ.shape == (8, 8, 32)
    assert occ[3, 0, 10:14].all() and not occ[3, 0, 9] and not occ[3, 0, 14]
    assert not occ[5, 0].any()   # w<0.5 does not occupy
    assert not occ[0, 0].any()   # w=0 does not occupy
    occ2 = band_slab_occupancy(w, z_lo=30, z_hi=40, z_size=32)
    assert occ2[3, 0, 30:].all()  # when z_hi>z_size, numpy truncation semantics: occupied through the top


def test_sdedit_blend_boundaries():
    from core.topo_compose import sdedit_blend

    z_init = np.full((2, 3), 2.0)
    noise = np.full((2, 3), -1.0)
    assert np.allclose(sdedit_blend(z_init, noise, 0.0), z_init)   # t=0 is pure base
    assert np.allclose(sdedit_blend(z_init, noise, 1.0), noise)    # t=1 is pure noise
    assert np.allclose(sdedit_blend(z_init, noise, 0.5), 0.5 * z_init + 0.5 * noise)
    with pytest.raises(ValueError):
        sdedit_blend(z_init, noise, 1.5)
