"""Run the full published simulation and build the research note from scratch."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = (
    "experiment.py", "summarize.py", "discrete_checks.py", "verify.py",
    "wing_widths.py", "figures.py", "paper_figures.py", "report.py",
)

if __name__ == "__main__":
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    for stage in STAGES:
        print(f"Running {stage}", flush=True)
        subprocess.run([sys.executable, str(ROOT / stage)], cwd=ROOT, env=env, check=True)
