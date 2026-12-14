"""Generate the worlds listed in results/worlds.csv using their recorded seeds."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    with (HERE / "results/worlds.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--row", type=int, default=1, help="Data row, starting at 1")
    select.add_argument("--all", action="store_true", help="Run all rows sequentially")
    parser.add_argument("--dry-run", action="store_true", help="Validate layouts with synthetic points")
    parser.add_argument("--out", type=Path, help="Parent directory for generated scenes")
    args = parser.parse_args()
    if not 1 <= args.row <= len(rows):
        parser.error(f"--row must be between 1 and {len(rows)}")
    base = args.out or ROOT / "outputs" / ("checks" if args.dry_run else "worlds")
    for row in rows if args.all else [rows[args.row - 1]]:
        config = HERE / row["config"]
        seed = row["seed"]
        target = base.resolve() / f"{config.stem}_seed{seed}"
        if target.exists():
            parser.error(f"{target} already exists. Choose a fresh directory with --out.")
        cmd = [sys.executable, "-m", "pipeline.build_anchorworld", "--config", str(config),
               "--out", str(target), "--seed", seed]
        if args.dry_run:
            cmd.append("--dry_run")
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
