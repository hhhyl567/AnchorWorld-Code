"""Checks for a standalone checkout, without running GPU inference."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from core import trellis_text
from demo_ui import __main__ as studio
from pipeline import build_anchorworld
from scripts import run_seed_tournament


ROOT = Path(__file__).resolve().parents[1]


def test_text_loader_does_not_rewrite_source_weights(tmp_path, monkeypatch):
    image, text, clip = (tmp_path / name for name in ("image", "text", "clip"))
    for directory, stems in ((image, trellis_text._IMAGE_DECODER_STEMS),
                             (text, trellis_text._TEXT_FLOW_STEMS)):
        (directory / "ckpts").mkdir(parents=True)
        for stem in stems:
            for ext in (".safetensors", ".json"):
                (directory / "ckpts" / (stem + ext)).touch()
    clip.mkdir()
    (clip / "model.safetensors").touch()
    original = '{"args":{}}'
    (text / "pipeline.json").write_text(original)
    monkeypatch.setattr(trellis_text, "TRELLIS_TEXT_LOCAL_DIR", str(text))
    monkeypatch.setattr(trellis_text, "TRELLIS_IMAGE_LOCAL_DIR", str(image))
    monkeypatch.setattr(trellis_text, "CLIP_LOCAL_DIR", str(clip))

    def load(folder):
        args = json.loads((Path(folder) / "pipeline.json").read_text())["args"]
        assert args["text_cond_model"] == str(clip)
        assert len(args["models"]) == 6
        for path in args["models"].values():
            assert (Path(folder) / (path + ".safetensors")).is_file()
        return SimpleNamespace(cuda=lambda: None)

    monkeypatch.setattr(trellis_text, "_import_text_pipeline_class",
                        lambda: SimpleNamespace(from_pretrained=load))
    trellis_text.load_trellis_text_pipeline()
    assert (text / "pipeline.json").read_text() == original
    assert sorted(p.name for p in text.iterdir()) == ["ckpts", "pipeline.json"]


def test_all_studio_presets_are_portable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    presets = studio.list_configs()
    assert len(presets) == 53
    guides = 0
    for preset in presets:
        config = studio.CONFIGS / preset["file"]
        cfg = build_anchorworld._load_config(str(config))
        assert cfg == preset["config"]
        assert isinstance(cfg["morphing"]["seed"], int)
        guide = cfg.get("filaments") or cfg.get("anchorworld", {}).get("filaments")
        if guide:
            guides += 1
            assert "env_coords_cache" not in guide.get("geo", {})
            image = build_anchorworld._resolve_rel(guide["image"], str(config.parent), str(tmp_path))
            assert Path(image).is_file(), config
    assert guides == 19


def test_cli_dry_run_is_identified_and_restores_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "OUTPUTS", tmp_path)
    config = ROOT / "configs/site53_fork_river.json"
    out = tmp_path / "river"
    build_anchorworld.main(config=str(config), out=str(out), seed=17, dry_run=True)
    row, = studio.list_results()
    assert row["dry_run"] and row["run"] == "river"
    assert row["files"] == ["gaussians_scene.ply", "config.json"]
    assert json.loads((out / "config.json").read_text())["morphing"]["seed"] == 17


def test_screen_reruns_best_seed_at_full_steps(tmp_path, monkeypatch):
    config = tmp_path / "input.json"
    config.write_text(json.dumps({"morphing": {"slat_steps": 25}}))
    calls = []

    def build(py, cfg, seed, out, log):
        calls.append((seed, json.loads(cfg.read_text())["morphing"]["slat_steps"]))
        out.mkdir()
        (out / "gaussians_scene.ply").touch()

    def evaluate(out):
        return {"holes": {"white_interior": 0 if out.name.endswith("seed2") else 3}}

    monkeypatch.setattr(run_seed_tournament, "_run_build", build)
    monkeypatch.setitem(sys.modules, "scripts.eval_world", SimpleNamespace(eval_run=evaluate))
    opts = dict(config=str(config), seeds=[1, 2], out_prefix=str(tmp_path / "world"),
                screen_slat_steps=8, screen_top_k=1, keep_name=str(tmp_path / "best"))
    assert Path(run_seed_tournament.run_tournament(**opts)).is_file()
    assert calls == [(1, 8), (2, 8), (2, 25)]
    with pytest.raises(FileExistsError):
        run_seed_tournament.run_tournament(**opts)


def test_leveling_trims_only_guided_peaks():
    import numpy as np
    from scripts.flatten_band_height import surface_mask

    h = np.array([1, 1, 1, 1, 2, 8], dtype=float)
    xy = np.zeros(6, dtype=int)
    weights = np.array([1, 1, 1, 1, 1, 0], dtype=float)
    keep = surface_mask(h, h > 0, weights, xy, xy, (2, 2))
    assert keep.tolist() == [True, True, True, True, False, True]
    assert surface_mask(h, h < 0, weights, xy, xy, (2, 2)).all()


def test_guided_setup_checks_encoder_and_clip(tmp_path, monkeypatch):
    from scripts.check_setup import check_models

    clip = tmp_path / "clip"
    clip.mkdir()
    monkeypatch.setattr(trellis_text, "CLIP_LOCAL_DIR", str(clip))
    monkeypatch.setattr(trellis_text, "TRELLIS_IMAGE_LOCAL_DIR", str(tmp_path))
    monkeypatch.setattr(trellis_text, "_local_text_pipeline_config", lambda: {"args": {"models": {}}})
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        check_models()
    for name in ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json"):
        (clip / name).touch()
    with pytest.raises(FileNotFoundError, match="ss_enc_conv3d"):
        check_models()
    (tmp_path / "ckpts").mkdir()
    for ext in ("json", "safetensors"):
        (tmp_path / "ckpts" / f"ss_enc_conv3d_16l8_fp16.{ext}").touch()
    assert all(p.is_file() for p in check_models())


def test_recorded_worlds_have_portable_inputs():
    import csv

    folder = ROOT / "experiments"
    with (folder / "results/worlds.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    inputs = set()
    for row in rows:
        path = folder / row["config"]
        cfg = build_anchorworld._load_config(str(path))
        assert path.is_relative_to(folder / "cases")
        assert cfg["name"] == path.stem
        assert all(anchor.get("prompt") for anchor in cfg["anchors"])
        inputs.add((path, int(row["seed"])))
    assert len(inputs) == len(rows) == 36
    assert {path for path, _ in inputs} == set((folder / "cases").glob("*.json"))
