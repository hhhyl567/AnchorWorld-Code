"""Unit tests for topo_persistence (direction C: persistent-homology continuity metric)."""

from __future__ import annotations

import numpy as np

from core.topo_persistence import (
    component_gap_distances,
    occupancy_components,
    surface_h0_barcode,
)


def test_barcode_flat_band_single_component_zero_merges():
    """Flat surface: every merge height = 0, and the final state has 1 component."""
    S = np.full((10, 10), 5.0)
    band = np.zeros((10, 10), dtype=bool)
    band[4, 2:8] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 1
    assert bc["summary"]["max"] == 0.0
    assert len(bc["merges"]) == 5  # 6 columns → 5 merges


def test_barcode_step_height_is_gap_scale():
    """One step of Δ=3 mid-band: max merge height = 3, and the break sits on the two sides of the step."""
    S = np.full((10, 10), 5.0)
    S[:, 5:] = 8.0  # step between y=4 and y=5
    band = np.zeros((10, 10), dtype=bool)
    band[4, 2:8] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 1
    assert abs(bc["summary"]["max"] - 3.0) < 1e-9
    top = bc["merges"][0]
    assert {top[1], top[2]} == {(4, 4), (4, 5)}


def test_barcode_disconnected_band_components():
    """The band itself is two segments (no adjacency): final state has 2 components, merge count = total columns − 2."""
    S = np.full((10, 10), 5.0)
    band = np.zeros((10, 10), dtype=bool)
    band[4, 1:3] = True
    band[4, 6:9] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 2
    assert len(bc["merges"]) == 5 - 2


def test_barcode_junction_topology():
    """Y-junction: three arms meet, final state has 1 component, merge count = column count − 1 (no loops)."""
    S = np.full((15, 15), 4.0)
    band = np.zeros((15, 15), dtype=bool)
    band[7, 2:13] = True       # cross arm
    band[2:7, 7] = True        # upper arm
    band[8:13, 7] = True       # lower arm
    bc = surface_h0_barcode(S, band)
    n_cols = int(band.sum())
    assert bc["n_components"] == 1
    assert len(bc["merges"]) == n_cols - 1


def _vox(cols):
    """[(x, y, z), ...] → [N, 4] integer voxels."""
    a = np.asarray(cols, dtype=np.int64)
    out = np.zeros((a.shape[0], 4), dtype=np.int64)
    out[:, 1:] = a
    return out


def test_occupancy_components_counts_and_sizes():
    """Two separated solid columns: 2 components, correct sizes; 6-connectivity (face-adjacent only)."""
    seg_a = [(5, 5, z) for z in range(0, 4)]
    seg_b = [(5, 8, z) for z in range(0, 2)]   # separated along y
    oc = occupancy_components(_vox(seg_a + seg_b))
    assert oc["n_components"] == 2
    assert oc["sizes_desc"].tolist() == [4, 2]


def test_occupancy_components_diagonal_not_connected():
    """Corner-to-corner (not 6-connected) is not the same component."""
    oc = occupancy_components(_vox([(0, 0, 0), (1, 1, 0), (1, 0, 1)]))
    assert oc["n_components"] == 3
    # Face-adjacent connectivity
    oc2 = occupancy_components(_vox([(0, 0, 0), (1, 0, 0)]))
    assert oc2["n_components"] == 1


def test_occupancy_components_empty():
    oc = occupancy_components(np.zeros((0, 4), dtype=np.int64))
    assert oc["n_components"] == 0


def test_gap_distances_measures_break_scale():
    """Two segments 3 voxels apart: minimum component gap = 3 (Euclidean)."""
    seg_a = [(5, 5, z) for z in range(4)]
    seg_b = [(5, 8, z) for z in range(4)]
    coords = _vox(seg_a + seg_b)
    oc = occupancy_components(coords)
    gaps = component_gap_distances(coords, oc["comp_id"], oc["sizes"], min_size=2)
    assert len(gaps) == 1
    assert abs(gaps[0][0] - 3.0) < 1e-9


def test_gap_distances_min_size_filter():
    """Small fragments (< min_size) do not participate in break pairing."""
    seg_a = [(5, 5, z) for z in range(4)]
    dust = [(0, 0, 0)]
    coords = _vox(seg_a + dust)
    oc = occupancy_components(coords)
    gaps = component_gap_distances(coords, oc["comp_id"], oc["sizes"], min_size=4)
    assert gaps == []  # only 1 large component left, so no pairing
