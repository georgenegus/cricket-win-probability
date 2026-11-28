"""
Runs the rest of first_innings_win_predictor_plan.md Phases 3-4 in one go (on the refit VM via
`py scripts/cloud_refit.py job "scripts/fi_phase4_pipeline.py"`):

  1. Phase 3, 2nd pass: t20 + od sweeps on the "simple" grid (frames cached), other formats
     retrained on inherited settings;
  2. Phase 4 evaluation report;
  3. lock ONLY the first_innings_win gate blocks (existing blocks untouched);
  4. the full regression gate and the Monte Carlo gate.

Every step runs and its exit code is logged even if an earlier one fails, so one run gives the
complete picture. Summary in logs/fi_phase4_pipeline.log.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = [
    ("phase 3 second pass (simple grid)", [PY, "-u", "scripts/train_first_innings_win.py", "--grid", "simple"]),
    ("phase 4 evaluation", [PY, "-u", "scripts/first_innings_win_eval.py"]),
    ("lock first_innings_win blocks", [PY, "-u", "tests/regression_test.py", "--lock-first-innings-win", "all"]),
    ("regression gate", [PY, "-u", "tests/regression_test.py"]),
    ("Monte Carlo gate", [PY, "-u", "tests/sim_baseline_metrics.py"]),
]


def main():
    args = sys.argv[1:]
    if "--rebuild" in args:                  # continuity fix: frames gain p_prematch / chase_view
        STEPS[0][1].append("--rebuild")
    steps = STEPS
    if "--skip-training" in args:            # re-run only evaluation, lock and gates (e.g. a boundary-rule change)
        steps = STEPS[1:]
    if "--no-mc-gate" in args:               # the Monte Carlo gate does not depend on the first-innings model
        steps = [st for st in steps if st[0] != "Monte Carlo gate"]
    summary = ROOT / "logs/fi_phase4_pipeline.log"
    summary.parent.mkdir(parents=True, exist_ok=True)
    with open(summary, "w", encoding="utf-8") as log:
        for name, cmd in steps:
            t0 = time.time()
            print(f"===== {name}: {' '.join(cmd[2:])}", flush=True)
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            line = f"{time.strftime('%H:%M:%S')} {name}: exit {rc} ({time.time() - t0:.0f}s)"
            print(f"===== {line}", flush=True)
            log.write(line + "\n")
            log.flush()


if __name__ == "__main__":
    main()
