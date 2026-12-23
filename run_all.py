"""Runs the full analysis in order. Finished Prophet fits are kept in cache/ and reused."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
STEPS = [("fits", False), ("run_eval", False), ("composition", True), ("metrics", True),
         ("prospective", True), ("sensitivity", True), ("figs", False)]
for name, save in STEPS:
    print(f"== {name}", flush=True)
    out = open(ROOT / "results" / f"{name}.txt", "w") if save else None
    subprocess.run([sys.executable, f"{name}.py"], cwd=ROOT / "code", stdout=out, check=True)
