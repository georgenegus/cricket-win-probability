"""
Regression gate for the Test model (test_match_win_predictor_plan.md, Phase 7).

Separate from tests/regression_test.py so the six live formats' gate stays byte-identical.

    py tests/tst_regression_test.py --generate   # lock data/processed/tst_baseline_metrics.json
    py tests/tst_regression_test.py              # compare the saved model with the locked baseline

Each tolerance is TOLERANCE_MULTIPLIER times the SD of that metric across the five held-out folds.
Exit code 0 means pass, 1 means fail.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.tst_evaluation import METRICS, ids_hash, score_saved_model, summarise  # noqa: E402
from src.models.tst_win_model import MODEL_PATH  # noqa: E402

BASELINE = ROOT / "data/processed/tst_baseline_metrics.json"
# The Tests the baseline was locked on. A retrained model also learns newer Tests; the gate keeps
# judging it on exactly these, so the baseline stays comparable and can't ratchet with each retrain.
LOCKED_IDS = ROOT / "data/processed/tst_baseline_ids.json"
TOLERANCE_MULTIPLIER = 0.1
MAX_FIRST_BALL_GAP = 0.005  # the opening ramp should start the model at the pre-match probability


def model_hash() -> str:
    return hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest()[:16]


def locked_ids():
    """The locked Test ids, checked against the baseline's hash. None before they have been saved
    (the gate then scores whatever Tests the saved model holds, as it originally did)."""
    if not (LOCKED_IDS.exists() and BASELINE.exists()):
        return None
    ids = json.loads(LOCKED_IDS.read_text(encoding="utf-8"))
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))["match_ids_hash"]
    if ids_hash(ids) != expected:
        raise SystemExit(f"{LOCKED_IDS.name} does not match the baseline's match_ids_hash; restore it or re-lock with --generate")
    return ids


def tolerances(fold_sd: dict) -> dict:
    return {scope: {m: round(TOLERANCE_MULTIPLIER * v, 6) for m, v in values.items()} for scope, values in fold_sd.items()}


def generate(r: dict):
    locked = {
        "format": "tst", "locked_on": time.strftime("%Y-%m-%d"), "model_sha256_16": model_hash(),
        "tests": r["tests"], "states": r["states"], "match_ids_hash": r["match_ids_hash"],
        "overall": r["overall"], "by_innings": {k: {m: v[m] for m in METRICS} for k, v in r["by_innings"].items()},
        "first_ball_gap_from_prior": r["continuity"]["first_ball_gap_from_prior"], "fold_sd": r["fold_sd"],
        "tolerance_formula": f"max allowed increase = {TOLERANCE_MULTIPLIER} * sample SD of the metric across the {5} held-out folds",
        "tolerance": tolerances(r["fold_sd"]),
    }
    BASELINE.write_text(json.dumps(locked, indent=1), encoding="utf-8")
    print(f"Locked {BASELINE.relative_to(ROOT)}: {r['tests']} Tests, {r['states']:,} states, log-loss {r['overall']['log_loss']:.6f}")
    return 0


def compare(r: dict) -> int:
    if not BASELINE.exists():
        print("No baseline. Run: py tests/tst_regression_test.py --generate")
        return 1
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    failures = []

    def require(label, ok, detail):
        print(f"  {'PASS' if ok else 'FAIL'}  {label}: {detail}")
        if not ok:
            failures.append(label)

    require("same Tests", r["match_ids_hash"] == base["match_ids_hash"] and r["tests"] == base["tests"], f"{r['tests']} vs {base['tests']}")
    require("same states", r["states"] == base["states"], f"{r['states']:,} vs {base['states']:,}")
    require("no Test missing", r["missing_tests"] == 0, r["missing_tests"])
    require("valid probabilities", r["invalid_probabilities"] == 0, r["invalid_probabilities"])
    require("boundary rules agree with results", r["boundary_contradictions"] == 0, r["boundary_contradictions"])
    gap = r["continuity"]["first_ball_gap_from_prior"]
    require("first ball starts at the pre-match probability", gap <= MAX_FIRST_BALL_GAP, f"{gap:.4f} (limit {MAX_FIRST_BALL_GAP})")

    scopes = [("overall", r["overall"], base["overall"], base["tolerance"]["overall"])]
    scopes += [(f"innings {k}", r["by_innings"][k], base["by_innings"][k], base["tolerance"][f"innings_{k}"]) for k in ("1", "2", "3", "4")]
    for name, now, then, tol in scopes:
        for m in METRICS:
            rise = now[m] - then[m]
            require(f"{name} {m}", rise <= tol[m], f"{now[m]:.6f} vs {then[m]:.6f} ({rise:+.6f}, allowed +{tol[m]:.6f})")
    if r["later_tests_not_scored"]:
        print(f"  INFO  {r['later_tests_not_scored']} Tests were added after the model was frozen and are not scored here")
    if model_hash() != base["model_sha256_16"]:
        print("  INFO  the model file differs from the one locked")
    print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'tst gate passed'}")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate", action="store_true", help="lock the current model's metrics as the baseline")
    args = ap.parse_args()
    t0 = time.time()
    scored = score_saved_model(only_ids=None if args.generate else locked_ids())
    result = summarise(scored)
    if args.generate:
        code = generate(result)
        LOCKED_IDS.write_text(json.dumps(scored["ids"]), encoding="utf-8")
    else:
        code = compare(result)
    print(f"({time.time() - t0:.0f}s)")
    return code


if __name__ == "__main__":
    sys.exit(main())
