"""Local AnchorWorld demo: edit a case, run generation, and view the result.

    python -m demo_ui
    python -m demo_ui --port 7860 --python /path/to/env/bin/python
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
OUTPUTS = ROOT / "outputs"
EXTRA_RESULT: Path | None = None
PAGE = Path(__file__).with_name("index.html")
STATIC = {
    "/studio.css": "text/css",
    "/studio.js": "text/javascript",
    "/guides.js": "text/javascript",
    "/viewport.js": "text/javascript",
    "/viewer.js": "text/javascript",
    "/icons.svg": "image/svg+xml",
}

CURATED = (
    "site59_3x3_",
    "site59_5x5_",
    "site55_",
    "site58_",
    "site57_",
    "site56_",
    "site54_",
    "site53_",
    "site_loop_",
    "color52_",
    "demo50_",
)
PATH_KEYS = ("image", "control_reference")
DOWNLOADS = ("gaussians_scene.ply", "gaussians_scene.splat", "ui_config.json", "config.json")
MAX_POINTS = 600_000
MAX_LOG_LINES = 5000
SH_C0 = 0.28209479177387814

PYTHON = sys.executable
LOCK = threading.Lock()
JOB: "Job | None" = None
_POINTS_CACHE: dict = {}


@lru_cache(maxsize=1)
def runtime_setup() -> dict:
    """Probe the interpreter used by jobs, which may differ from the UI's."""
    models = Path(os.environ.get("ANCHORWORLD_MODEL_DIR", ROOT / "models"))
    names = ("TRELLIS-image-large", "TRELLIS-text-large", "clip-vit-large-patch14")
    missing = [name for name in names if not (models / name).is_dir()]
    cuda = None
    if not missing:
        try:
            probe = subprocess.run(
                [PYTHON, "-c", "import torch; print(int(torch.cuda.is_available()))"],
                cwd=ROOT, capture_output=True, text=True, timeout=15,
            )
            if probe.returncode == 0:
                cuda = probe.stdout.strip().endswith("1")
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"missing": missing, "cuda": cuda}


def list_configs() -> list[dict]:
    found = []
    for path in sorted(CONFIGS.glob("*.json")):
        if not path.name.startswith(CURATED):
            continue
        try:
            cfg = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(cfg, dict) and cfg.get("anchors"):
            found.append({"file": path.name, "config": cfg})
    return found


def list_results() -> list[dict]:
    rows = []
    runs = {p.parent.relative_to(OUTPUTS).as_posix(): p.parent
            for p in OUTPUTS.glob("**/gaussians_scene.ply")}
    if EXTRA_RESULT:
        runs["@" + EXTRA_RESULT.name] = EXTRA_RESULT
    for run, directory in runs.items():
        ply = directory / "gaussians_scene.ply"
        if not ply.is_file():
            continue
        files = [name for name in DOWNLOADS if (directory / name).is_file()]
        if "ui_config.json" in files and "config.json" in files:
            files.remove("config.json")
        rows.append({
            "run": run,
            "mtime": ply.stat().st_mtime,
            "files": files,
            "dry_run": (directory / "debug" / "dry_run").exists(),
        })
    rows.sort(key=lambda r: -r["mtime"])
    return rows


def run_dir(rel: str) -> Path | None:
    if EXTRA_RESULT and rel == "@" + EXTRA_RESULT.name:
        return EXTRA_RESULT
    path = (OUTPUTS / rel).resolve()
    try:
        path.relative_to(OUTPUTS.resolve())
    except ValueError:
        return None
    return path


def absolutize_paths(node, config_dir: Path) -> None:
    """Edited configs are saved under outputs/, so relative asset paths must be made absolute."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in PATH_KEYS and isinstance(value, str) and value and not os.path.isabs(value):
                for base in (config_dir, ROOT):
                    if (base / value).exists():
                        node[key] = str((base / value).resolve())
                        break
            else:
                absolutize_paths(value, config_dir)
    elif isinstance(node, list):
        for item in node:
            absolutize_paths(item, config_dir)


def validate(cfg: dict) -> str | None:
    grid = cfg.get("grid") or {}
    try:
        w, h = grid["w"], grid["h"]
    except (KeyError, TypeError, ValueError):
        return "grid.w and grid.h must be integers"
    if type(w) is not int or type(h) is not int or not (1 <= w <= 16 and 1 <= h <= 16):
        return "grid size must be between 1 and 16"
    anchors = cfg.get("anchors") or []
    if not isinstance(anchors, list) or not anchors:
        return "add at least one anchor"
    seen = set()
    cells = set()
    for a in anchors:
        aid = a.get("id") if isinstance(a, dict) else None
        if not isinstance(aid, str) or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,79}", aid):
            return "Use letters, numbers, underscores or hyphens for the anchor ID."
        if aid in seen:
            return f"duplicate anchor id: {aid}"
        seen.add(aid)
        pos = a.get("position") or []
        if (not isinstance(pos, list) or len(pos) != 2 or any(type(n) is not int for n in pos)
                or not (0 <= pos[0] < w and 0 <= pos[1] < h)):
            return f"anchor {aid} is outside the grid"
        if tuple(pos) in cells:
            return f"two anchors occupy {pos}"
        cells.add(tuple(pos))
        if not str(a.get("prompt") or "").strip() and not a.get("image"):
            return f"anchor {aid} needs a prompt"
    return None


class Job:
    STAGES = (
        ("loading TRELLIS", "loading models"),
        ("[anchorworld] encoding", "encoding anchors"),
        ("windows=", "generating windows"),
        ("[strict] SS Multidiffusion", "sampling structure"),
        ("[strict] SLAT Multidiffusion", "sampling latents"),
        ("[strict] scene:", "writing scene"),
        ("fused scene", "fusing scene"),
        ("scene splat", "writing splat"),
        ("total elapsed", "finished"),
        ("[anchorworld:dry] scene", "finished"),
    )

    def __init__(self, cmd: list[str], out_dir: Path):
        self.cmd = cmd
        self.out_dir = out_dir
        self.lines: list[str] = []
        self.base = 0
        self.status = "running"
        self.stage = "starting"
        self.windows_total = None
        self.windows_done = 0
        self.step = None
        self.returncode = None
        self.started = time.time()
        self.ended = None
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=(os.name == "posix"),
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.rstrip("\n")
            with LOCK:
                self.lines.append(line)
                if len(self.lines) > MAX_LOG_LINES:
                    drop = len(self.lines) - MAX_LOG_LINES
                    del self.lines[:drop]
                    self.base += drop
                self._parse(line)
        rc = self.proc.wait()
        with LOCK:
            self.returncode = rc
            self.ended = time.time()
            if self.status == "running":
                self.status = "done" if rc == 0 else "failed"

    def _parse(self, line: str) -> None:
        m = re.search(r"windows=(\d+)", line)
        if m:
            self.windows_total = int(m.group(1))
        if re.search(r"\] window \S+ done", line):
            self.windows_done += 1
        for key, stage in self.STAGES:
            if key in line:
                self.stage = stage
                self.step = None
        progress = re.search(r"(SS|SLAT)-(?:OT|MD).*?\|\s*(\d+)/(\d+)", line)
        if progress:
            self.stage = "sampling structure" if progress[1] == "SS" else "sampling latents"
            self.step = [int(progress[2]), int(progress[3])]

    def stop(self) -> None:
        if self.proc.poll() is not None:
            return
        self.status = "stopped"
        if os.name == "posix":
            os.killpg(self.proc.pid, signal.SIGTERM)
        else:
            self.proc.terminate()

    def snapshot(self, since: int) -> dict:
        start = max(since - self.base, 0)
        end = (self.ended or time.time())
        result = None
        if (self.out_dir / "gaussians_scene.ply").is_file() and self.status == "done":
            result = self.out_dir.relative_to(OUTPUTS).as_posix()
        return {
            "status": self.status,
            "stage": self.stage,
            "windows_total": self.windows_total,
            "windows_done": self.windows_done,
            "step": self.step,
            "dry_run": "--dry_run" in self.cmd,
            "elapsed": round(end - self.started, 1),
            "returncode": self.returncode,
            "cmd": shlex.join(self.cmd),
            "run": self.out_dir.relative_to(OUTPUTS).as_posix(),
            "result": result,
            "lines": self.lines[start:],
            "next": self.base + len(self.lines),
        }


def start_job(body: dict) -> tuple[int, dict]:
    with LOCK:
        if JOB is not None and JOB.ended is None:
            return 409, {"error": "A run is already in progress."}
        return _launch(body)


def _launch(body: dict) -> tuple[int, dict]:
    global JOB
    cfg = body.get("config")
    if not isinstance(cfg, dict):
        return 400, {"error": "missing config"}
    err = validate(cfg)
    if err:
        return 400, {"error": err}
    try:
        seed = int(body.get("seed"))
    except (TypeError, ValueError):
        return 400, {"error": "seed must be an integer"}
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(body.get("name") or "")).strip("._")[:120] or "run"

    # Never overwrite a previous world, even when repeating a dry run.
    out_dir = OUTPUTS / name
    index = 1
    while out_dir.exists():
        index += 1
        out_dir = OUTPUTS / f"{name}-{index}"
    name = out_dir.name
    out_dir.mkdir(parents=True)
    cfg = copy.deepcopy(cfg)
    cfg["name"] = name
    cfg.setdefault("morphing", {})["seed"] = seed
    absolutize_paths(cfg, CONFIGS)
    cfg_path = out_dir / "ui_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    cmd = [
        PYTHON, "-m", "pipeline.build_anchorworld",
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--seed", str(seed),
    ]
    if body.get("dry_run"):
        cmd.append("--dry_run")
    try:
        JOB = Job(cmd, out_dir)
    except OSError as exc:
        return 500, {"error": str(exc)}
    return 200, {"ok": True, "run": name}


def scene_points(ply: Path) -> bytes:
    """Pack a Gaussian scene as count(u32) + xyz(f32×3) + size(f32) + rgba(u8×4) for the page viewer."""
    key = (str(ply), ply.stat().st_mtime)
    if _POINTS_CACHE.get("key") == key:
        return _POINTS_CACHE["data"]
    import numpy as np
    from plyfile import PlyData

    v = PlyData.read(str(ply))["vertex"]
    names = v.data.dtype.names
    n = v.count
    if "opacity" in names:
        idx = np.flatnonzero(v["opacity"] > np.log(0.12 / 0.88))
    else:
        idx = np.arange(n)
    if len(idx) > MAX_POINTS:
        idx = np.sort(np.random.default_rng(0).choice(idx, MAX_POINTS, replace=False))
    # Sample before materializing float arrays: large scenes contain millions of rows.
    v = v.data[idx]
    n = len(v)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    alpha = 1.0 / (1.0 + np.exp(-v["opacity"])) if "opacity" in names else np.ones(n)
    if "f_dc_0" in names:
        rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32) * SH_C0 + 0.5
    else:
        rgb = np.full((n, 3), 0.7, dtype=np.float32)
    if "scale_0" in names:
        size = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)).max(axis=1)
    else:
        size = np.full(n, 0.002, dtype=np.float32)

    rgba = np.concatenate([np.clip(rgb, 0, 1), alpha[:, None]], axis=1)
    data = (
        np.array([n], dtype=np.uint32).tobytes()
        + xyz.tobytes()
        + size.astype(np.float32).tobytes()
        + (rgba * 255).astype(np.uint8).tobytes()
    )
    _POINTS_CACHE.update(key=key, data=data)
    return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        if "/api/job" not in (args[0] if args else ""):
            print("[demo_ui]", fmt % args)

    def _send(self, code: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if not extra or "Cache-Control" not in extra:
            self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = url.path
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path in STATIC:
            cache = {"Cache-Control": "private, max-age=3600"} if path == "/icons.svg" else None
            self._send(200, (PAGE.parent / path[1:]).read_bytes(), STATIC[path], cache)
        elif re.fullmatch(r"/previews/[a-z0-9-]+\.jpg|/guides/[a-z0-9_-]+\.png", path):
            guide = path.startswith("/guides/")
            preview = ROOT / "assets" / "topology_maps" / Path(path).name if guide else PAGE.parent / path[1:]
            if preview.is_file():
                self._send(200, preview.read_bytes(), "image/png" if guide else "image/jpeg",
                           {"Cache-Control": "private, max-age=3600"})
            else:
                self.send_error(404)
        elif path == "/logo.jpg":
            logo = ROOT / "assets" / "readme" / "anchorworld.jpg"
            if logo.is_file():
                self._send(200, logo.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")
        elif path == "/api/configs":
            self._json(200, list_configs())
        elif path == "/api/setup":
            self._json(200, runtime_setup())
        elif path == "/api/results":
            self._json(200, list_results())
        elif path == "/api/job":
            with LOCK:
                snap = JOB.snapshot(int(q.get("since", 0))) if JOB else {"status": "idle"}
            self._json(200, snap)
        elif path == "/api/points":
            d = run_dir(q.get("run", ""))
            ply = d / "gaussians_scene.ply" if d else None
            if ply is None or not ply.is_file():
                self._json(404, {"error": "no scene in this run"})
                return
            try:
                self._send(200, scene_points(ply), "application/octet-stream")
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": f"cannot read scene: {e}"})
        elif path == "/api/file":
            d = run_dir(q.get("run", ""))
            name = q.get("name", "")
            f = d / name if d and name in DOWNLOADS else None
            if f is None or not f.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(f.stat().st_size))
            self.send_header("Content-Disposition", f'attachment; filename="{d.name}_{name}"')
            self.end_headers()
            with f.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile)
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON"})
            return
        if not isinstance(body, dict):
            self._json(400, {"error": "expected a JSON object"})
            return
        if path == "/api/run":
            code, obj = start_job(body)
            self._json(code, obj)
        elif path == "/api/stop":
            with LOCK:
                if JOB is not None:
                    JOB.stop()
            self._json(200, {"ok": True})
        else:
            self._send(404, b"not found", "text/plain")


def main() -> None:
    global PYTHON, EXTRA_RESULT
    parser = argparse.ArgumentParser(description="AnchorWorld local demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--result", type=Path, help="open a directory containing gaussians_scene.ply")
    parser.add_argument("--open", action="store_true", help="open the Studio URL in a browser")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter used for generation runs (defaults to this one)")
    args = parser.parse_args()
    PYTHON = args.python
    suffix = ""
    if args.result:
        folder = args.result.resolve()
        if not (folder / "gaussians_scene.ply").is_file():
            parser.error("--result must point to a directory containing gaussians_scene.ply")
        if folder.is_relative_to(OUTPUTS.resolve()):
            run = folder.relative_to(OUTPUTS.resolve()).as_posix()
        else:
            # Expose only this run, never scan its parent or sibling runs.
            EXTRA_RESULT = folder
            run = "@" + folder.name
        suffix = "/?" + urlencode({"run": run})
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{server.server_port}{suffix}"
    print(f"AnchorWorld Studio  {url}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        with LOCK:
            if JOB is not None:
                JOB.stop()
        print("\nstopped")


if __name__ == "__main__":
    main()
