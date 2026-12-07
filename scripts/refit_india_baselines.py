"""Refit a single India VaR baseline panel from the retained historical runner."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "run_experiments.py", "M1_VTAG_calibration.py", "causal_forecasts.py",
    "baseline_adapters.py", "experiment_metrics.py", "requirements.txt",
)
WORKER = """
from pathlib import Path
import sys
import run_experiments as experiment

experiment.ALPHAS = (float(sys.argv[1]),)
experiment.OUT = Path.cwd() / 'results'
experiment.run_market('India')
"""


def refit(historical, work, alpha):
    worker = work / str(alpha)
    path = worker / "results"
    path.mkdir(parents=True, exist_ok=False)
    for name in CODE:
        shutil.copy2(historical / name, worker)
    (worker / "data").mkdir()
    (worker / "data/processed").symlink_to(ROOT / "data/expanded/processed", target_is_directory=True)
    (worker / "external").symlink_to(ROOT / "external", target_is_directory=True)
    for file in (ROOT / "results/viqblend/inputs").glob("India_base*"):
        shutil.copy2(file, path)
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "LOKY_MAX_CPU_COUNT": "2"}
    subprocess.run([sys.executable, "-c", WORKER, str(alpha)], cwd=worker, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Working directory holding one subdirectory per alpha")
    parser.add_argument("alpha", type=float, choices=(.05, .01))
    parser.add_argument("--historical", type=Path, default=ROOT.parent / "iitb_workshop_history_20261202")
    args = parser.parse_args()
    refit(args.historical, args.output, args.alpha)
