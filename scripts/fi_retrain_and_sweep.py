"""Continuity fix, second pass (first_innings_continuity_fix_plan.md): after the physical cap on the
predicted final score, rebuild the frames and retrain on the settings already chosen (no new
hyperparameter sweep), then re-run the ramp sweep on the new out-of-fold models.
    py scripts/cloud_refit.py job "scripts/fi_retrain_and_sweep.py"
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = [
    ("retrain (rebuild frames, chosen settings)", [PY, "-u", "scripts/train_first_innings_win.py", "--rebuild", "--no-sweep"]),
    ("ramp sweep", [PY, "-u", "scripts/fi_ramp_sweep.py"]),
]

if __name__ == "__main__":
    for name, cmd in STEPS:
        t0 = time.time()
        print(f"===== {name}", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"===== {name}: exit {rc} ({time.time() - t0:.0f}s)", flush=True)
