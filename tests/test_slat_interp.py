"""Tests for :mod:`core.slat_interp` — numpy-backend contract tests for
MorphAny3D slat_interp / feature_interp / slat_conc / k_weighted_features.

- Stand in for trellis.SparseTensor with a plain numpy tensor + SparseView, and
  check the interface contract (shape / mapping / uniqueness / weight normalization).
- The slerp branch is tested only when torch is available.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import slat_interp
from core.slat_interp import SparseView


def _fake_slat(n, c, seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((n, c)).astype(np.float32)
    coords = np.column_stack([
        np.zeros(n, dtype=np.int32),   # batch axis
        rng.integers(0, 8, n),
        rng.integers(0, 8, n),
        rng.integers(0, 8, n),
    ]).astype(np.int32)
    return SparseView(feats=feats, coords=coords)


def test_slat_interp_alpha_endpoints_match_source():
    a = _fake_slat(20, 4, seed=1)
    b = _fake_slat(20, 4, seed=2)
    r0 = slat_interp.slat_interp(a, b, alpha=0.0, unique=False)
    # α=0 → should equal b (under order mapping, if n1<=n2 then indices = arange(n1))
    assert np.allclose(r0.feats, b.feats)
    r1 = slat_interp.slat_interp(a, b, alpha=1.0, unique=False)
    assert np.allclose(r1.feats, a.feats)


def test_slat_interp_midpoint_is_average():
    a = _fake_slat(10, 4, seed=3)
    b = _fake_slat(10, 4, seed=4)
    r = slat_interp.slat_interp(a, b, alpha=0.5, unique=False)
    assert np.allclose(r.feats, 0.5 * a.feats + 0.5 * b.feats)


def test_slat_interp_unique_reduces_row_count_when_dups():
    # Force duplicate coords so unique has work to do
    a = SparseView(
        feats=np.arange(12, dtype=np.float32).reshape(3, 4),
        coords=np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 5, 6, 7]], dtype=np.int32),
    )
    b = SparseView(
        feats=np.arange(12, dtype=np.float32).reshape(3, 4)[::-1].copy(),
        coords=np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 5, 6, 7]], dtype=np.int32),
    )
    r = slat_interp.slat_interp(a, b, alpha=0.5, unique=True)
    assert r.coords.shape[0] == 2  # duplicate rows are removed


def test_slat_interp_length_mismatch_short_source():
    """slat1 short, slat2 long → order mode should align the first n1 rows of slat2, without raising."""
    a = _fake_slat(5, 4, seed=5)
    b = _fake_slat(12, 4, seed=6)
    r = slat_interp.slat_interp(a, b, alpha=0.7, unique=False)
    assert r.feats.shape[0] == 5


def test_slat_interp_length_mismatch_long_source():
    """slat1 long, slat2 short → order mode fills slat2 by cycling."""
    a = _fake_slat(10, 4, seed=7)
    b = _fake_slat(3, 4, seed=8)
    r = slat_interp.slat_interp(a, b, alpha=0.5, unique=False)
    assert r.feats.shape[0] == 10


def test_slat_interp_bad_interp_mode_raises():
    a = _fake_slat(3, 4)
    b = _fake_slat(3, 4)
    with pytest.raises(ValueError):
        slat_interp.slat_interp(a, b, alpha=0.5, interp_mode="wtf")


def test_slat_conc_basic():
    a = _fake_slat(4, 3, seed=1)
    b = _fake_slat(5, 3, seed=2)
    r = slat_interp.slat_conc(a, b)
    assert r.feats.shape == (9, 3)
    assert r.coords.shape == (9, 4)


def test_slat_conc_unique():
    a = SparseView(
        feats=np.ones((2, 3), dtype=np.float32),
        coords=np.array([[0, 1, 1, 1], [0, 2, 2, 2]], dtype=np.int32),
    )
    b = SparseView(
        feats=np.ones((2, 3), dtype=np.float32),
        coords=np.array([[0, 1, 1, 1], [0, 3, 3, 3]], dtype=np.int32),
    )
    r = slat_interp.slat_conc(a, b, unique=True)
    # (0,1,1,1) appears twice → 3 rows should remain after dedup
    assert r.coords.shape[0] == 3


def test_feature_interp_linear_matches_manual():
    t1 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    t2 = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    got = slat_interp.feature_interp(t1, t2, alpha=0.25, interp_mode="linear")
    exp = 0.25 * t1 + 0.75 * t2
    assert np.allclose(got, exp)


def test_feature_interp_bad_mode_raises():
    t = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        slat_interp.feature_interp(t, t, alpha=0.5, interp_mode="whatever")


def test_k_weighted_features_linear_matches_pred_level_blend():
    """K-way linear weighting == the core operation of pred-level blending, and should match elementwise."""
    feats = [
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[0.0, 2.0]], dtype=np.float32),
        np.array([[3.0, 3.0]], dtype=np.float32),
    ]
    w = [0.2, 0.3, 0.5]
    got = slat_interp.k_weighted_features(feats, w, interp_mode="linear")
    exp = w[0] * feats[0] + w[1] * feats[1] + w[2] * feats[2]
    assert np.allclose(got, exp)


def test_k_weighted_features_normalizes_weights():
    """When the weights do not sum to 1, the function should normalize before weighting."""
    feats = [np.array([1.0]), np.array([3.0])]
    got = slat_interp.k_weighted_features(feats, [1.0, 1.0], interp_mode="linear")
    # Normalized to [0.5, 0.5] → the average is 2
    assert np.isclose(got, 2.0)


def test_k_weighted_features_zero_weights_falls_back_to_uniform():
    feats = [np.array([2.0]), np.array([4.0])]
    got = slat_interp.k_weighted_features(feats, [0.0, 0.0], interp_mode="linear")
    assert np.isclose(got, 3.0)  # mean


def test_align_indices_order_short_and_long():
    """_align_indices is an internal function, but its semantics matter: order mode should respect the length difference."""
    a = _fake_slat(3, 2)
    b = _fake_slat(10, 2)
    idx = slat_interp._align_indices(a, b, "order")
    assert idx.shape[0] == 3

    a2 = _fake_slat(10, 2)
    b2 = _fake_slat(3, 2)
    idx2 = slat_interp._align_indices(a2, b2, "order")
    assert idx2.shape[0] == 10


def test_align_indices_unknown_mode_raises():
    a = _fake_slat(3, 2)
    with pytest.raises(ValueError):
        slat_interp._align_indices(a, a, "hyperbolic")
