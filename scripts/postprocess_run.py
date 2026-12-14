"""postprocess_run: run the standard postprocess chain in one command (no class specialization).

Processing steps:
    repair_band_ring        geometry repair (white-ring / hole inpainting)
    -> solidify_band_surface surface solidify (per-column gain balance for weak emission)
    -> harmonize_band_env    appearance localization (env sample reference + buffer-band blend)
    Each step renders its previews_* directory.

Idempotent: if the product exists and --force is not set, skip that step (a PNG in the render dir counts as done).
Usage: python scripts/postprocess_run.py outputs/<run> [--force] [--no-render]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _run(cmd: list[str], tag: str) -> None:
    print(f"[postprocess] {tag}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"[postprocess] {tag} failed exit={proc.returncode}")


def _render(ply: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _run([PY, "scripts/render_tile_previews.py", "-p", str(ply), "-o", str(out_dir)],
         f"render {out_dir.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--force", action="store_true", help="rerun even if products exist")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--harmonize", action="store_true", default=True)
    args = ap.parse_args()

    run = Path(args.run)
    if not (run / "gaussians_scene.ply").is_file():
        raise SystemExit(f"{run} missing gaussians_scene.ply")

    ringfix = run / "gaussians_scene_ringfix.ply"
    solid = run / "gaussians_scene_solid.ply"
    harm = run / "gaussians_scene_harm.ply"

    if args.force or not ringfix.is_file():
        _run([PY, "scripts/repair_band_ring.py", str(run)], "ringfix")
    if not args.no_render:
        d = run / "previews_ringfix"
        if args.force or not d.is_dir() or not any(d.glob("*.png")):
            _render(ringfix, d)

    if args.force or not solid.is_file():
        _run([PY, "scripts/solidify_band_surface.py", str(run)], "solidify")
    if not args.no_render:
        d = run / "previews_solid"
        if args.force or not d.is_dir() or not any(d.glob("*.png")):
            _render(solid, d)

    if args.harmonize:
        if args.force or not harm.is_file():
            _run([PY, "scripts/harmonize_band_env.py", str(run),
                  "--ply", solid.name, "--out", harm.name,
                  "--dump-ref", str(run / "env_ref_palette.png")], "harmonize")
        if not args.no_render:
            d = run / "previews_harm"
            if args.force or not d.is_dir() or not any(d.glob("*.png")):
                _render(harm, d)

    print("[postprocess] done", flush=True)


if __name__ == "__main__":
    main()
