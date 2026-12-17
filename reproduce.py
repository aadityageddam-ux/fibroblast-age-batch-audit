"""Reproduce the submitted analysis, numerical tables, and data-derived plots."""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures" / "reproduced")
    args = parser.parse_args()

    subprocess.run(
        [sys.executable, str(ROOT / "analysis.py"), "--data-dir", str(args.data_dir),
         "--output-dir", str(args.output_dir)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "make_figures_and_tables.py"), "--data-dir", str(args.data_dir),
         "--output-dir", str(args.output_dir), "--figures-dir", str(args.figures_dir)],
        check=True,
    )


if __name__ == "__main__":
    main()
