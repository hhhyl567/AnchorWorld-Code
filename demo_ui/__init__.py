"""AnchorWorld Studio and the shared CLI viewer launcher."""

import subprocess
import sys
from pathlib import Path


def launch_viewer(asset_path: str, port: int = 8000, auto_open: bool = False) -> None:
    """Run Studio in its own process so the generator can release GPU memory."""
    folder = Path(asset_path).resolve().parent
    cmd = [sys.executable, "-m", "demo_ui", "--result", str(folder), "--port", str(port)]
    if auto_open:
        cmd.append("--open")
    subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1])
