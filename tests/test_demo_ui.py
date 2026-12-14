"""Integration checks for edits, saved runs, and the browser point stream."""

import copy
import json
import struct
import time

import pytest

from demo_ui import __main__ as ui


@pytest.fixture
def preset():
    return next(row["config"] for row in ui.list_configs()
                if row["file"] == "site59_3x3_city_lavender_fields_village.json")


def test_bad_edits_leave_no_output(monkeypatch, tmp_path, preset):
    monkeypatch.setattr(ui, "OUTPUTS", tmp_path)
    for patch in ({"position": [0, 0]}, {"position": [1.5, 0]}, {"id": "../escape"}, {"prompt": "  "}):
        cfg = copy.deepcopy(preset)
        cfg["anchors"][1].update(patch)
        code, _ = ui.start_job({"config": cfg, "seed": 5, "dry_run": True})
        assert code == 400
    assert not list(tmp_path.iterdir())


def test_dry_run_preserves_previous_scene(monkeypatch, tmp_path, preset):
    monkeypatch.setattr(ui, "OUTPUTS", tmp_path)
    monkeypatch.setattr(ui, "JOB", None)
    monkeypatch.setattr(ui, "_POINTS_CACHE", {})
    previous = tmp_path / "valley"
    previous.mkdir()
    original = previous / "gaussians_scene.ply"
    original.write_bytes(b"existing result")
    code, started = ui.start_job({"name": "valley", "config": preset, "seed": 37, "dry_run": True})
    assert code == 200 and started["run"] != previous.name
    deadline = time.monotonic() + 90
    while ui.JOB.ended is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if ui.JOB.ended is None:
        ui.JOB.stop()
        pytest.fail("Dry run timed out")
    snapshot = ui.JOB.snapshot(0)
    assert snapshot["status"] == "done", snapshot["lines"][-10:]
    assert original.read_bytes() == b"existing result"
    scene = next(r for r in ui.list_results() if r["run"] == snapshot["result"])
    assert scene["dry_run"]
    assert set(scene["files"]) == {"gaussians_scene.ply", "ui_config.json"}
    directory = ui.run_dir(scene["run"])
    saved = json.loads((directory / "ui_config.json").read_text())
    assert saved["morphing"]["seed"] == 37
    assert saved["anchors"] == preset["anchors"]
    points = ui.scene_points(directory / "gaussians_scene.ply")
    count, = struct.unpack_from("<I", points)
    assert 0 < count <= ui.MAX_POINTS
    assert len(points) == 4 + 20 * count


@pytest.mark.parametrize("case", ["site53_fork_river", "site_loop_wall", "color52_provence"])
def test_cross_tile_guide_reaches_pipeline(case, monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "OUTPUTS", tmp_path)
    monkeypatch.setattr(ui, "JOB", None)
    monkeypatch.setattr(ui, "Job", lambda cmd, out_dir: cmd)
    cfg = json.loads((ui.CONFIGS / f"{case}.json").read_text())
    code, started = ui.start_job({"name": case, "config": cfg, "seed": 1})
    assert code == 200
    path = ui.run_dir(started["run"]) / "ui_config.json"
    assert ui.JOB[ui.JOB.index("--config") + 1] == str(path)
    saved = json.loads(path.read_text())["filaments"]
    image = ui.ROOT / cfg["filaments"]["image"]
    assert image.is_file()
    assert saved == {**cfg["filaments"], "image": str(image.resolve())}
