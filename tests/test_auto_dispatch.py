"""Unit tests for auto channel dispatch (measure_donor_deviation + dispatch_concept_channel)."""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import (
    CHANNEL_FLAT_DEV_P90,
    dispatch_concept_channel,
    measure_donor_deviation,
)

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab(z0=8, z1=13, skip=None):
    return np.concatenate(
        [_col(x, y, range(z0, z1 + 1)) for x in range(GRID[0]) for y in range(GRID[1])
         if (x, y) != skip],
        axis=0,
    )


def _wmap(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    return w


def test_dispatch_rules():
    # Ground-hugging → appearance
    assert dispatch_concept_channel({"top_dev_p90": CHANNEL_FLAT_DEV_P90 - 0.5, "polarity": 1}) == "appearance"
    # Raised → assemble
    assert dispatch_concept_channel({"top_dev_p90": 8.0, "polarity": 1}) == "assemble"
    # Recessed → union
    assert dispatch_concept_channel({"top_dev_p90": 3.0, "polarity": -1}) == "union"
    # Threshold boundary: exactly the threshold is not ground-hugging (>= threshold enters the geometry-channel decision)
    assert dispatch_concept_channel({"top_dev_p90": CHANNEL_FLAT_DEV_P90, "polarity": 1}) == "assemble"


def test_measure_raised_polarity():
    """Raised donor (tall columns inside the band) → the top_dev tail exceeds the environment → polarity +1."""
    env = _slab(z0=4, z1=9)
    donor = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(10, 20)) for y in range(32)],
        axis=0,
    )
    stats = measure_donor_deviation(
        [donor], _wmap(), env, ground_pct=15.0, smooth_k=1
    )
    assert stats["polarity"] == 1
    assert stats["top_dev_p90"] > CHANNEL_FLAT_DEV_P90
    assert dispatch_concept_channel(stats) == "assemble"


def test_measure_flat_goes_appearance():
    """Ground-hugging donor (thin plate, deviation < threshold) → appearance."""
    env = _slab(z0=4, z1=9)
    donor = _slab(z0=8, z1=9)  # 2-voxel thin plate: top_dev=1 < threshold
    stats = measure_donor_deviation([donor], _wmap(), env, ground_pct=15.0, smooth_k=1)
    assert stats["top_dev_p90"] < CHANNEL_FLAT_DEV_P90
    assert dispatch_concept_channel(stats) == "appearance"


def test_measure_recess_polarity():
    """Recessed donor (low water columns inside the band, no tall structure) + tall structure inside the environment band → polarity −1 → union."""
    env = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(10, 23)) for y in range(32)],
        axis=0,
    )
    donor = np.concatenate(
        [_slab(z0=8, z1=13)] + [_col(10, y, [1, 2, 3]) for y in range(32)],
        axis=0,
    )
    stats = measure_donor_deviation([donor], _wmap(), env, ground_pct=15.0, smooth_k=1)
    # Concept top_dev q90 (low water columns ≈2-4) is far below in-band environment e_max (≈16) → −1
    assert stats["polarity"] == -1
    assert dispatch_concept_channel(stats) == "union"


def test_measure_empty_donor_robust():
    env = _slab()
    stats = measure_donor_deviation(
        [np.zeros((0, 4), dtype=np.int64)], _wmap(), env, ground_pct=15.0, smooth_k=1
    )
    assert stats["n_donor_cols"] >= 1  # placeholder row
    assert dispatch_concept_channel(stats) in ("appearance", "assemble", "union")


def test_measure_exclude_z_strips_injected_prior():
    """exclude_z: voxels in the z range of an injected prior (for example a RePaint occupancy plate) are excluded from the statistics."""
    env = _slab(z0=4, z1=9)
    # Donor = flat ground + occupancy plate z∈[26,30) (injected prior, many voxels inside the band)
    donor = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(26, 30)) for y in range(32)],
        axis=0,
    )
    w = _wmap()
    with_prior = measure_donor_deviation([donor], w, env, ground_pct=15.0, smooth_k=1)
    # The occupancy plate pulls those columns' top_dev to ~21 (26−ground 5) and overturns the statistics
    assert with_prior["top_dev_p90"] > 10
    # After dropping the occupancy-plate range, the measurement returns to the flat-ground scale
    cleaned = measure_donor_deviation(
        [donor], w, env, ground_pct=15.0, smooth_k=1, exclude_z=(26, 30)
    )
    assert cleaned["top_dev_p90"] <= 5.0  # only the slab's own thickness remains
