"""Tests for the syncity_cuts path of :mod:`pipeline.blend_wrapper`.

- ``use_syncity_cuts=True`` writes ``cuts.json`` and applies the crop at the concat stage
- cuts + edge_fade can be combined (crop first, then feather)
- scene .ply point count ≤ the count with cuts off (cropping is monotonically non-increasing)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from pipeline import blend_wrapper


def _make_tile(path: Path, n: int = 400, span: float = 0.4, seed: int = 0):
    """Write a synthetic tile with "redundant outer-ring points + a normal center", so cuts have a chance to drop the outer ring."""
    from core.tile_cutting import SH_C0

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(seed)
    # Inner ring (0.7*n)
    n_inner = int(0.7 * n)
    data["x"][:n_inner] = rng.uniform(-0.2, 0.2, n_inner)
    data["y"][:n_inner] = rng.uniform(-0.2, 0.2, n_inner)
    data["z"][:n_inner] = rng.uniform(0.0, 0.2, n_inner)
    sh_inner = (np.array([0.4, 0.4, 0.4]) - 0.5) / SH_C0
    data["f_dc_0"][:n_inner] = sh_inner[0]
    data["f_dc_1"][:n_inner] = sh_inner[1]
    data["f_dc_2"][:n_inner] = sh_inner[2]
    # Outer ring: high z variation, should trigger z_boundary
    data["x"][n_inner:] = rng.uniform(-span, span, n - n_inner)
    data["y"][n_inner:] = rng.uniform(-span, span, n - n_inner)
    data["z"][n_inner:] = rng.uniform(0.4, 0.6, n - n_inner)
    sh_outer = (np.array([0.9, 0.1, 0.1]) - 0.5) / SH_C0
    data["f_dc_0"][n_inner:] = sh_outer[0]
    data["f_dc_1"][n_inner:] = sh_outer[1]
    data["f_dc_2"][n_inner:] = sh_outer[2]
    data["rot_0"] = 1.0
    data["opacity"] = 2.0
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def _grid(tmp_path: Path, W: int, H: int):
    for y in range(H):
        for x in range(W):
            d = tmp_path / f"{x},{y}"
            d.mkdir()
            _make_tile(d / "mesh.ply", seed=x * 100 + y)


def test_use_syncity_cuts_writes_cuts_json(tmp_path):
    _grid(tmp_path, 2, 2)
    out = blend_wrapper.run(str(tmp_path), (2, 2), use_syncity_cuts=True,
                             cuts_num_bins=48, tile_span=1.0)
    for y in range(2):
        for x in range(2):
            assert (tmp_path / f"{x},{y}" / "cuts.json").exists()
    idx = json.loads((tmp_path / "cuts_index.json").read_text())
    assert len(idx["tiles"]) == 4


def test_syncity_cuts_reduces_scene_point_count(tmp_path):
    """With cuts on, the scene point count should be ≤ the count with cuts off."""
    _grid(tmp_path, 2, 2)
    out_naive = tmp_path / "gaussians_scene.ply"
    blend_wrapper.run(str(tmp_path), (2, 2), tile_span=1.0)
    n_naive = PlyData.read(str(out_naive))["vertex"].data.shape[0]

    # Run the cuts version once more
    (tmp_path / "gaussians_scene.ply").unlink()
    blend_wrapper.run(str(tmp_path), (2, 2), use_syncity_cuts=True,
                     cuts_num_bins=48, tile_span=1.0)
    n_cut = PlyData.read(str(out_naive))["vertex"].data.shape[0]
    assert n_cut <= n_naive, f"syncity_cuts increased the point count: {n_naive} -> {n_cut}"


def test_syncity_cuts_combines_with_edge_fade(tmp_path):
    """cuts + edge_fade combined: some scene opacity should be faded to a lower value."""
    _grid(tmp_path, 2, 2)
    blend_wrapper.run(str(tmp_path), (2, 2),
                       use_syncity_cuts=True, edge_fade=True,
                       fade_frac=0.15, fade_logit=3.0,
                       cuts_num_bins=32, tile_span=1.0)
    scene = PlyData.read(str(tmp_path / "gaussians_scene.ply"))["vertex"].data
    # At least some opacity is below the original 2.0 - 1.0 (evidence that edge_fade took effect)
    assert (scene["opacity"] < 1.0).any(), "edge_fade did not affect the scene after cuts"


def test_stub_syncity_stitch_still_applies_cuts(tmp_path, monkeypatch):
    """When SMW_SYNCITY_STUB=1 takes the degraded path, use_syncity_cuts must still take effect."""
    _grid(tmp_path, 2, 2)
    monkeypatch.setenv("SMW_SYNCITY_STUB", "1")
    blend_wrapper.run(str(tmp_path), (2, 2), stitch_images=True,
                       use_syncity_cuts=True, cuts_num_bins=48, tile_span=1.0)
    assert (tmp_path / "cuts_index.json").exists()


def test_default_path_no_cuts_written(tmp_path):
    """When use_syncity_cuts is off, cuts.json must not be produced, so old workflows stay compatible."""
    _grid(tmp_path, 2, 1)
    blend_wrapper.run(str(tmp_path), (2, 1), tile_span=1.0)
    assert not (tmp_path / "cuts_index.json").exists()
    assert not (tmp_path / "0,0" / "cuts.json").exists()
