"""Reproduce the final locked analysis in a fresh copy with an authorized input CSV."""
from pathlib import Path
import subprocess
import sys


def main():
    directory = Path(__file__).resolve().parent
    for filename in (
        "train.py", "extend.py", "freeze.py", "confirm.py",
        "historical.py", "verify.py", "design04.py", "figures.py",
    ):
        print(f"Running {filename}", flush=True)
        subprocess.run([sys.executable, str(directory / filename)], check=True)


if __name__ == "__main__":
    main()
