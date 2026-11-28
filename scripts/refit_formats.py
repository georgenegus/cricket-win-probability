"""
Refit chosen formats, in a chosen order, with the importer's own bookkeeping.

    py scripts/refit_formats.py t20w odw od                 # refit + gate + promote, in this order
    py scripts/refit_formats.py t20w odw od --wait          # wait for memory headroom first

Each format runs exactly like the importer's full refit (scripts/import_and_retrain.py):
invalidate its caches, run scripts/refit_and_gate.py in its own process (promotes only if the
locked-baseline gates pass), then record the completion in import_state.json (last_full_retrain,
last_refit_outcome, removed from pending_retrain) and run validate_import(). So a format done
here is NOT redone by the next scheduled importer run.

Memory: the importer's REFIT_MIN_COMMIT_GB gate (default 4 GB commit headroom) still applies.
With --wait each format waits (checking every minute, logging every 10) until headroom is
there -- e.g. until Chrome / OneNote / the Flask app are closed -- instead of being skipped.
The live odds recorder + match-time bettor (~1.1 GB) keep running; the gate is what stops a
refit from starving them.

The CricsheetGameImporter scheduled task is disabled for the duration (if it was enabled) so a
scheduled import can't start a second multi-GB refit alongside this one, and re-enabled after.
"""
import argparse
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import import_and_retrain as iar  # noqa: E402  (reuses its refit + state helpers)
from src.data_processing.cricsheet_importer import (  # noqa: E402
    invalidate_caches, load_import_state, save_import_state, validate_import,
)

IMPORTER_TASK = "CricsheetGameImporter"


def _log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _task_enabled(name):
    if os.name != "nt":  # no Windows Task Scheduler (e.g. the cloud refit VM, scripts/cloud_refit.py)
        return False
    r = subprocess.run(["schtasks", "/Query", "/TN", name, "/FO", "CSV", "/NH"], capture_output=True, text=True)
    return r.returncode == 0 and "Disabled" not in r.stdout


def _set_task(name, enable):
    if os.name != "nt":
        return
    subprocess.run(["schtasks", "/Change", "/TN", name, "/ENABLE" if enable else "/DISABLE"],
                   capture_output=True, text=True)


def _wait_for_headroom(fmt, need_gb):
    last_note = 0.0
    while True:
        h = iar._available_commit_gb()
        if h is None or h >= need_gb:
            return h
        if time.time() - last_note > 600:
            _log(f"[{fmt}] waiting for {need_gb:.1f} GB commit headroom (now {h:.1f} GB) -- close "
                 f"Chrome / OneNote / the Flask app etc. to let it start")
            last_note = time.time()
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("formats", nargs="+", choices=list(iar.RETRAIN_FORMATS) + ["hnd"])
    ap.add_argument("--wait", action="store_true", help="Wait for memory headroom instead of skipping a format")
    args = ap.parse_args()

    importer_was_enabled = _task_enabled(IMPORTER_TASK)
    if importer_was_enabled:
        _set_task(IMPORTER_TASK, enable=False)
        _log(f"Paused scheduled task {IMPORTER_TASK} for the duration.")
    results = {}
    try:
        for fmt in args.formats:
            if args.wait:
                h = _wait_for_headroom(fmt, iar.REFIT_MIN_COMMIT_GB)
                _log(f"[{fmt}] starting refit ({'unknown' if h is None else f'{h:.1f} GB'} commit headroom)")
            started = time.time()
            try:
                invalidate_caches(formats=[fmt])
                outcome = iar._refit_and_gate(fmt)
                if outcome in ("deferred", "error"):
                    # invalidate_caches has already run, so restore what it removed.
                    iar._lightweight_retrain(fmt)
                if outcome in ("promoted", "gate_failed"):
                    state = load_import_state()
                    state.setdefault("last_full_retrain", {})[fmt] = datetime.now().isoformat(timespec="seconds")
                    state.setdefault("last_refit_outcome", {})[fmt] = outcome
                    state["pending_retrain"] = sorted(set(state.get("pending_retrain", [])) - {fmt})
                    save_import_state(state)
                    validate_import(fmt)
                results[fmt] = outcome
            except Exception:
                traceback.print_exc()
                results[fmt] = "error"
            _log(f"[{fmt}] {results[fmt].upper()} after {(time.time() - started) / 3600:.1f}h")
    finally:
        if importer_was_enabled:
            _set_task(IMPORTER_TASK, enable=True)
            _log(f"Re-enabled scheduled task {IMPORTER_TASK}.")
    _log(f"Done: {results}")
    return 0 if all(v == "promoted" for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
