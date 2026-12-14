"""Shared output layout for CLI and Studio runs."""

import json
from pathlib import Path


def prepare_output(out: str, cfg: dict, seed: int | None, dry_run: bool) -> str:
    """Save the effective seed and distinguish synthetic scenes in Studio."""
    directory = Path(out).absolute()
    (directory / "debug").mkdir(parents=True, exist_ok=True)
    (directory / "cache").mkdir(exist_ok=True)
    marker = directory / "debug" / "dry_run"
    if dry_run:
        marker.touch()
    else:
        marker.unlink(missing_ok=True)
    if seed is not None:
        cfg.setdefault("morphing", {})["seed"] = int(seed)
    (directory / "config.json").write_text(json.dumps(cfg, indent=2))
    return str(directory)
