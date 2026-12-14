"""Unit tests for twisted SMC (core/smc_twist.py): scoring, weights, resampling, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from core.smc_twist import (
    dense_band_scores,
    effective_sample_size,
    smc_weights,
    systematic_resample,
)
from core.topo_compose import band_growth_coverage

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab(z0=4, z1=9, cols=None):
    if cols is None:
        cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1])]
    return np.concatenate([_col(x, y, range(z0, z1 + 1)) for x, y in cols], axis=0)


def _occ_from_coords(coords, z_hi=31):
    occ = np.zeros((GRID[0], GRID[1], z_hi + 1), dtype=bool)
    occ[coords[:, 1], coords[:, 2], coords[:, 3]] = True
    return occ


def _wmap(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    return w


# ── smc_weights ─────────────────────────────────────────────────────────────


def test_smc_weights_normalized_and_monotone():
    w = smc_weights([0.1, 0.5, 0.3], beta=10.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[1] > w[2] > w[0]  # a higher score gets a larger weight
    # A larger beta is sharper
    w_soft = smc_weights([0.1, 0.5, 0.3], beta=1.0)
    assert w_soft[1] < w[1]


def test_smc_weights_beta_zero_is_uniform():
    w = smc_weights([0.1, 0.9, 0.4], beta=0.0)
    assert np.allclose(w, 1.0 / 3.0)


def test_smc_weights_edge_cases():
    with pytest.raises(ValueError):
        smc_weights([], beta=1.0)
    with pytest.raises(ValueError):
        smc_weights([0.1], beta=-1.0)
    # All NaN/−inf → uniform (do not bias when there is no information)
    w = smc_weights([float("nan"), float("nan")], beta=10.0)
    assert np.allclose(w, 0.5)


# ── effective_sample_size ───────────────────────────────────────────────────


def test_ess_bounds():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4.0)
    assert effective_sample_size([1.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert 1.0 < effective_sample_size([0.5, 0.3, 0.15, 0.05]) < 4.0
    with pytest.raises(ValueError):
        effective_sample_size([0.0, 0.0])


# ── systematic_resample ─────────────────────────────────────────────────────


def test_systematic_resample_properties():
    rng = np.random.default_rng(0)
    w = np.array([0.5, 0.25, 0.25, 0.0])
    idx = systematic_resample(w, rng=rng)
    assert idx.shape == (4,)
    assert idx.min() >= 0 and idx.max() <= 3
    assert 3 not in idx  # zero weight is always eliminated
    assert 0 in idx      # w≥1/N is copied at least once


def test_systematic_resample_deterministic_and_counts():
    w = np.array([0.7, 0.1, 0.1, 0.1])
    a = systematic_resample(w, rng=np.random.default_rng(42))
    b = systematic_resample(w, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)  # the same seed is reproducible
    # A large-weight particle is copied more times
    assert (a == 0).sum() >= 2
    # n is configurable
    idx = systematic_resample(w, rng=np.random.default_rng(1), n=10)
    assert idx.shape == (10,)


def test_systematic_resample_uniform():
    idx = systematic_resample(np.full(5, 0.2), rng=np.random.default_rng(7))
    # Under uniform weights each particle appears exactly once (guaranteed by the systematic construction)
    assert sorted(idx.tolist()) == [0, 1, 2, 3, 4]


# ── dense_band_scores ───────────────────────────────────────────────────────


def test_dense_band_scores_matches_band_growth_coverage():
    """Under the same occupancy, the SMC score must match band_growth_coverage exactly (monotonic consistency)."""
    parts = [_slab()]
    for y in range(0, 32, 2):
        parts.append(_col(10, y, range(10, 18)))  # half of the in-band columns grow
    cd = np.concatenate(parts, axis=0)
    occ = _occ_from_coords(cd)[None]  # [1,X,Y,Z]
    w = _wmap()
    s = dense_band_scores(
        occ, w, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    m = band_growth_coverage(
        cd,
        w[cd[:, 1], cd[:, 2]],
        grid_shape=GRID,
        ground_pct=15.0,
        smooth_k=1,
        min_growth=8,
    )
    assert s.shape == (1,)
    assert s[0] == pytest.approx(m["coverage"])
    assert 0.0 < s[0] < 1.0


def test_dense_band_scores_orders_particles():
    """A particle with more in-band growth scores higher; an empty particle scores 0."""
    flat = _slab()
    grown = np.concatenate(
        [flat] + [_col(10, y, range(10, 20)) for y in range(32)], axis=0
    )
    occ = np.stack([_occ_from_coords(flat), _occ_from_coords(grown), np.zeros((32, 32, 32), bool)])
    s = dense_band_scores(occ, _wmap(), ground_pct=15.0, smooth_k=1, min_growth=8)
    assert s[1] > s[0]
    assert s[2] == 0.0


def test_dense_band_scores_shape_validation():
    with pytest.raises(ValueError):
        dense_band_scores(np.zeros((32, 32, 32), bool), _wmap())
    with pytest.raises(ValueError):
        dense_band_scores(np.zeros((2, 16, 16, 32), bool), _wmap())


# ── End-to-end twist logic (no model, pure numerics) ─────────────────────────


def test_twist_then_resample_keeps_high_score_lineage():
    """Simulate one SMC step: when ESS collapses, low-score particles are replaced by high-score particles."""
    scores = np.array([0.05, 0.5, 0.1, 0.45, 0.02, 0.4])
    w = smc_weights(scores, beta=10.0)
    ess = effective_sample_size(w)
    assert ess < 0.5 * len(scores)  # the resampling condition fires
    idx = systematic_resample(w, rng=np.random.default_rng(3))
    survivors = scores[idx]
    # After resampling the mean score rises clearly
    assert survivors.mean() > scores.mean()
    # The lowest-score particle (idx 4) is removed
    assert 4 not in idx


# ── Lookahead twist (value-function rollout estimate) ────────────────────────


def test_coarse_schedule_merges_pairs():
    from core.smc_twist import coarse_schedule

    pairs = [(1.0, 0.8), (0.8, 0.6), (0.6, 0.4), (0.4, 0.2), (0.2, 0.0)]
    assert coarse_schedule(pairs, 0, 1) == pairs  # divisor=1 is the identity
    c2 = coarse_schedule(pairs, 0, 2)
    assert c2 == [(1.0, 0.6), (0.6, 0.2), (0.2, 0.0)]  # a short final segment is still closed out
    assert coarse_schedule(pairs, 2, 2) == [(0.6, 0.2), (0.2, 0.0)]
    assert coarse_schedule(pairs, 5, 2) == []  # nothing left
    c_big = coarse_schedule(pairs, 1, 99)
    assert c_big == [(0.8, 0.0)]  # finished in one step
    # The endpoint is always 0
    assert c2[-1][1] == 0.0 and c_big[-1][1] == 0.0


def test_lookahead_scores_rollout_step_count():
    """Mock: check that the rollout follows the coarsened schedule for the right step count and (t, t_prev) sequence."""
    import torch
    from core.smc_twist import coarse_schedule, lookahead_scores

    pairs = [(0.9, 0.7), (0.7, 0.5), (0.5, 0.3), (0.3, 0.1), (0.1, 0.0)]
    coarse = coarse_schedule(pairs, 1, 2)  # [(0.7,0.3),(0.3,0.0)]
    calls = []

    def roll_step(zr, t, t_prev):
        calls.append((t, t_prev))
        return zr - (t - t_prev)

    z = torch.zeros(4, 3)
    s = lookahead_scores(
        z, coarse, roll_step=roll_step, score_fn=lambda zr: np.ones(4) * 0.5,
        samples=1,
    )
    assert calls == [(0.7, 0.3), (0.3, 0.0)]
    assert np.allclose(s, 0.5)


def test_lookahead_scores_averages_samples():
    """Mock: the score of M rollouts is their mean; score_fn returns a different value on each call."""
    import torch
    from core.smc_twist import lookahead_scores

    returns = [np.array([0.2, 0.8]), np.array([0.4, 0.6])]
    seen = {"i": 0}

    def score_fn(zr):
        v = returns[seen["i"] % len(returns)]
        seen["i"] += 1
        return v

    z = torch.zeros(2, 3)
    s = lookahead_scores(
        z, [(0.5, 0.0)], roll_step=lambda zr, t, tp: zr,
        score_fn=score_fn, samples=2, jitter=0.1, seed=7,
    )
    assert seen["i"] == 2  # M=2 rollouts are each scored once
    assert np.allclose(s, [0.3, 0.7])  # mean


def test_lookahead_scores_jitter_only_when_samples_gt1():
    """samples=1 is a pure trajectory continuation (no perturbation); samples=2 starts from two different points (independent noise)."""
    import torch
    from core.smc_twist import lookahead_scores

    starts = []

    def roll_step(zr, t, t_prev):
        starts.append(zr.detach().cpu().clone())
        return zr

    z = torch.ones(3, 4)
    lookahead_scores(
        z, [(0.5, 0.0)], roll_step=roll_step,
        score_fn=lambda zr: np.zeros(3), samples=1, jitter=0.5, seed=3,
    )
    assert torch.allclose(starts[0], z)  # M=1 has no perturbation
    starts.clear()
    lookahead_scores(
        z, [(0.5, 0.0)], roll_step=roll_step,
        score_fn=lambda zr: np.zeros(3), samples=2, jitter=0.5, seed=3,
    )
    assert not torch.allclose(starts[0], starts[1])  # M=2 is an independent perturbation


def test_lookahead_scores_empty_coarse_scores_current_state():
    import torch
    from core.smc_twist import lookahead_scores

    z = torch.zeros(3, 2)
    s = lookahead_scores(
        z, [], roll_step=lambda zr, t, tp: zr,
        score_fn=lambda zr: np.array([0.1, 0.2, 0.3]), samples=1,
    )
    assert np.allclose(s, [0.1, 0.2, 0.3])


def test_lookahead_values_drive_weights():
    """End-to-end numeric simulation: a particle with a low immediate score but a high lookahead value should receive a higher weight
    (the core property that a late-maturing lineage is not killed by a myopic twist)."""
    import torch
    from core.smc_twist import lookahead_scores, smc_weights

    # Particle 0: myopic score is low (0.17) but the rollout finishes high (0.41)
    # Particle 1: myopic score is high (0.36) but the rollout finishes flat (0.36)
    imm = np.array([0.17, 0.36])
    finals = np.array([0.41, 0.36])
    z = torch.zeros(2, 2)
    look = lookahead_scores(
        z, [(0.6, 0.0)], roll_step=lambda zr, t, tp: zr,
        score_fn=lambda zr: finals, samples=1,
    )
    w_myopic = smc_weights(imm, beta=30.0)
    w_look = smc_weights(look, beta=30.0)
    assert w_myopic[1] > w_myopic[0]   # myopic prefers particle 1
    assert w_look[0] > w_look[1]       # lookahead corrects the preference to particle 0


# ── band_continuity_ratio (continuity metric) and the composite score ───────


def _pw(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0  # band = the whole column x==10 (32 columns)
    return w


def test_band_continuity_distinguishes_scattered_from_contiguous():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    # Isolated columns (even y) vs one contiguous run (y=0..19): continuity must separate them strictly
    scattered = np.concatenate([_col(10, y, [4]) for y in range(0, 32, 2)], axis=0)
    contiguous = np.concatenate([_col(10, y, [4]) for y in range(20)], axis=0)
    ms = band_continuity_ratio(scattered, pw)
    mc = band_continuity_ratio(contiguous, pw)
    assert ms["n_band_cols"] == 32 and mc["n_band_cols"] == 32
    assert ms["n_occ_band_cols"] == 16 and mc["n_occ_band_cols"] == 20
    assert ms["cont_ratio"] < mc["cont_ratio"]
    assert mc["largest_comp"] == 20
    assert mc["cont_ratio"] == pytest.approx(20 / 32)


def test_band_continuity_full_and_empty_band():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    full = np.concatenate([_col(10, y, [4]) for y in range(32)], axis=0)
    m_full = band_continuity_ratio(full, pw)
    assert m_full["cont_ratio"] == pytest.approx(1.0)
    assert m_full["largest_hole"] == 0
    m_empty = band_continuity_ratio(np.zeros((0, 4), dtype=np.int64), pw)
    assert m_empty["cont_ratio"] == 0.0
    assert m_empty["largest_hole"] == 32  # the whole band is one hole
    # Empty band (no band columns)
    m_noband = band_continuity_ratio(full, np.zeros(GRID))
    assert m_noband["cont_ratio"] == 0.0 and m_noband["n_band_cols"] == 0


def test_band_continuity_hole_metric():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    # A contiguous 6-column hole inside the band at y=10..15
    cols = [y for y in range(32) if not (10 <= y <= 15)]
    cd = np.concatenate([_col(10, y, [4]) for y in cols], axis=0)
    m = band_continuity_ratio(cd, pw)
    assert m["largest_hole"] == 6
    assert m["occ_frac"] == pytest.approx(26 / 32)


def test_band_continuity_accepts_occ_grid():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    occ = np.zeros(GRID, dtype=bool)
    occ[10, :20] = True
    m = band_continuity_ratio(occ, pw)
    assert m["largest_comp"] == 20 and m["cont_ratio"] == pytest.approx(20 / 32)


def test_dense_band_scores_composite_single_source():
    """When λ>0 a contiguous particle scores above a speckled one (same growth coverage); λ=0 reduces to pure growth."""
    pw = _pw()
    flat = _slab()
    # Two particles: both have 16 grown columns inside the band (h≥8) — one contiguous over y0..15, one scattered on even y
    def grown(ys):
        parts = [flat]
        for y in ys:
            parts.append(_col(10, y, range(10, 18)))
        return np.concatenate(parts, axis=0)

    cont = _occ_from_coords(grown(range(16)))[None]
    scat = _occ_from_coords(grown(range(0, 32, 2)))[None]
    occ = np.concatenate([cont, scat], axis=0)
    s0 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.0)
    assert s0[0] == pytest.approx(s0[1])  # growth coverage is the same
    s5 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.5)
    assert s5[0] > s5[1]  # the composite score distinguishes continuity
    # λ is monotone: a larger λ makes the gap larger
    s3 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.3)
    assert (s5[0] - s5[1]) > (s3[0] - s3[1]) > 0
    with pytest.raises(ValueError):
        dense_band_scores(occ, pw, cont_weight=1.5)
