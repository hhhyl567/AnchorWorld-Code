"""Tests for automatic orientation decisions in render_tile_previews.resolve_world_y_up."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import render_tile_previews as rtp  # noqa: E402


def test_explicit_arg_wins(tmp_path):
    ply = tmp_path / "gaussians_scene.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply), False) is False
    assert rtp.resolve_world_y_up(str(ply), True) is True


def test_auto_from_meta_flip_y(tmp_path):
    ply = tmp_path / "gaussians_scene.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply)) is True


def test_auto_ringfix_falls_back_to_scene_meta(tmp_path):
    # A ringfix-derived PLY has no meta of its own; it should read gaussians_scene_meta.json in the same directory
    ply = tmp_path / "gaussians_scene_ringfix.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply)) is True


def test_auto_no_meta_defaults_false(tmp_path):
    ply = tmp_path / "solo_output.ply"
    ply.write_bytes(b"ply")
    assert rtp.resolve_world_y_up(str(ply)) is False
