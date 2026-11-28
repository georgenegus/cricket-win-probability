"""
Retrain the Test model on the current corpus, gate it, and promote only on a pass
(test_match_win_predictor_plan.md, Phase 12). The Test counterpart of scripts/refit_and_gate.py.

    py scripts/refit_tst.py                 # retrain, gate, promote on a pass
    py scripts/refit_tst.py --no-promote    # retrain and gate only; production untouched
    py scripts/refit_tst.py --gate-only     # re-judge the candidate already in data/processed/candidates/tst
    py scripts/refit_tst.py --status        # how many new Tests are waiting and whether a retrain is due

On the refit VM:  py scripts/cloud_refit.py job "scripts/refit_tst.py"

Exit codes: 0 promoted (or passed with --no-promote), 3 gate failed (production kept), anything else
an error. scripts/import_and_retrain.py runs this in its own process. Attempts are appended to
data/betting/refit_log.jsonl. The locked baseline is never modified here.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

EXIT_GATE_FAILED = 3
REFIT_LOG = Path("data/betting/refit_log.jsonl")


def peak_commit_gb():
    """This process's peak committed memory (Windows), in GB; None elsewhere."""
    if os.name != "nt":
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
        except Exception:
            return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return c.PeakPagefileUsage / 1024 ** 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-promote", action="store_true", help="never replace production")
    ap.add_argument("--gate-only", action="store_true", help="gate the existing candidate without retraining")
    ap.add_argument("--status", action="store_true", help="report the retrain clock and exit (writes nothing)")
    args = ap.parse_args()

    from src.data_processing.cricsheet_importer import load_import_state
    from src.models import tst_retrain as R

    pending = R.pending_tests()
    if args.status:
        due, reason = R.retrain_due(load_import_state(), len(pending))
        print(f"Test model: {len(pending)} imported Tests not yet learned; retrain due: {'yes' if due else 'no'} ({reason})")
        return 0

    started = datetime.now()
    candidate = R.CANDIDATES if args.gate_only else R.retrain_tst()
    report = R.gate(candidate)
    entry = {"format": "tst", "started": started.isoformat(timespec="seconds"), "pending_tests": len(pending),
             "passed": report["passed"], "promoted": False, "report": report}
    if report["passed"] and not args.no_promote:
        entry["backup"] = str(R.promote(candidate))
        entry["promoted"] = True
    entry["finished"] = datetime.now().isoformat(timespec="seconds")
    entry["peak_commit_gb"] = peak_commit_gb()
    REFIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(REFIT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")

    if entry["peak_commit_gb"]:
        print(f"Peak memory of this process: {entry['peak_commit_gb']:.2f} GB")
    if not report["passed"]:
        print(f"\n[TST] [!] GATE FAILED -- production kept. Candidate left in {candidate}.")
        return EXIT_GATE_FAILED
    if entry["promoted"]:
        print(f"\n[TST] Gate PASSED -- candidate promoted. Previous files backed up to {entry['backup']}. Restart the Flask app to load it.")
    else:
        print(f"\n[TST] Gate PASSED (--no-promote: production untouched, candidate in {candidate}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
