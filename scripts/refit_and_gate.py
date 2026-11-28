"""
Refit one format's models on the current corpus, gate them, and promote only on a pass.

    py scripts/refit_and_gate.py <fmt>            # t20 | od | hnd | t20w | odw | hndw
    py scripts/refit_and_gate.py <fmt> --no-promote   # refit + gate only, never touch production

Steps:
  1. retrain_full(fmt, model_dir=data/processed/candidates/<fmt>/) -- rebuilds features and
     genuinely refits all three models into the candidate dir (production pickles untouched).
  2. Gate the candidates with the project's own gates against the LOCKED baselines:
       - tests/regression_test.py rule  (win-prob Brier + first-innings MAE, overall & per phase)
       - tests/sim_baseline_metrics.py rule (delivery-outcome extras & legal OOF log-loss)
  3. All pass -> promote: the current production pickles move to data/processed/model_backups/<fmt>/
     (only the latest backup per format is kept) and the candidates move into place.
     Any fail -> production is left as-is; candidates stay in the candidate dir for inspection.

Every attempt is appended to data/betting/refit_log.jsonl. The locked baselines are never
modified here -- re-locking stays a deliberate, manual step.

Exit codes: 0 = promoted (or passed with --no-promote), 3 = gate failed (production kept),
anything else = error (e.g. out of memory). Run as a subprocess per format by
scripts/import_and_retrain.py so each format gets a fresh process (memory fully released).
"""
import os

# Single-threaded BLAS, as in tests/regression_test.py -- set before numpy loads. The importer's
# full retrains have previously died with "OpenBLAS error: Memory allocation still failed".
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import gc
import json
import shutil
import argparse
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)  # retrain_full / loaders use paths relative to the project root

from src.data_processing.format_spec import ACTIVE_FORMATS
from src.data_processing.cricsheet_importer import (
    retrain_full, MODEL_ARTIFACT_STEMS, T20_LEGACY_ARTIFACTS,
)

EXIT_GATE_FAILED = 3

PROCESSED = Path("data/processed")
CANDIDATE_ROOT = PROCESSED / "candidates"
BACKUP_ROOT = PROCESSED / "model_backups"
REFIT_LOG = Path("data/betting/refit_log.jsonl")


def run_gates(fmt: str, cand_dir: Path) -> dict:
    """Scores the candidate pickles with both project gates against the locked baselines."""
    from tests.regression_test import evaluate_format_models, load_baseline_metrics, baseline_failures, DEFAULT_TOLERANCE
    from tests.sim_baseline_metrics import evaluate_sim_model, sim_baseline_failures, BASELINE_PATH as SIM_BASELINE_PATH

    wp_baseline = load_baseline_metrics()
    if fmt not in wp_baseline:
        raise KeyError(f"No locked baseline for '{fmt}' in baseline_metrics.json -- lock one before auto-refitting.")
    with open(SIM_BASELINE_PATH) as f:
        sim_baseline = json.load(f)
    if fmt not in sim_baseline:
        raise KeyError(f"No locked baseline for '{fmt}' in sim_baseline_metrics.json -- lock one before auto-refitting.")

    print(f"\n[{fmt.upper()}] GATE 1/2: win-probability + first-innings vs locked baseline...")
    wp_actual = evaluate_format_models(fmt, evaluate_full=True, model_dir=cand_dir)
    wp_fail = baseline_failures(wp_actual, wp_baseline[fmt], wp_baseline.get("tolerance", DEFAULT_TOLERANCE))
    gc.collect()

    print(f"\n[{fmt.upper()}] GATE 2/2: delivery-outcome (Monte Carlo) vs locked baseline...")
    sim_actual = evaluate_sim_model(fmt, model_dir=cand_dir)
    sim_fail = sim_baseline_failures(sim_actual, sim_baseline[fmt], sim_baseline["tolerance"])
    gc.collect()

    return {
        "win_probability": {"actual": wp_actual, "baseline": wp_baseline[fmt], "failures": wp_fail},
        "delivery_outcome": {"actual": sim_actual, "baseline": sim_baseline[fmt], "failures": sim_fail},
        "passed": not wp_fail and not sim_fail,
    }


def promote(fmt: str, cand_dir: Path) -> Path:
    """Moves current production pickles to the backup dir, then the candidates into place.
    Renames within one volume -- no extra disk space beyond the candidate files themselves."""
    backup = BACKUP_ROOT / fmt
    if backup.exists():
        shutil.rmtree(backup)  # keep only the most recent backup per format (disk is tight)
    backup.mkdir(parents=True)

    for stem in MODEL_ARTIFACT_STEMS:
        prod = PROCESSED / f"{fmt}_{stem}.pkl"
        if prod.exists():
            os.replace(prod, backup / prod.name)
        os.replace(cand_dir / prod.name, prod)

    if fmt == "t20":
        for stem, legacy_name in T20_LEGACY_ARTIFACTS.items():
            legacy = PROCESSED / legacy_name
            if legacy.exists():
                os.replace(legacy, backup / legacy_name)
            shutil.copyfile(PROCESSED / f"t20_{stem}.pkl", legacy)
    return backup


def _log(entry: dict):
    REFIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(REFIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("format_type", choices=list(ACTIVE_FORMATS))
    parser.add_argument("--no-promote", action="store_true", help="Refit and gate, but never replace production models")
    args = parser.parse_args()
    fmt = args.format_type
    cand_dir = CANDIDATE_ROOT / fmt
    started = datetime.now()

    print(f"\n{'='*70}\n  REFIT + GATE: {fmt.upper()}  ({started:%Y-%m-%d %H:%M:%S})\n{'='*70}")

    retrain_full(fmt, model_dir=cand_dir)
    gc.collect()

    report = run_gates(fmt, cand_dir)
    entry = {
        "format": fmt, "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "passed": report["passed"], "promoted": False,
        "failures": report["win_probability"]["failures"] + report["delivery_outcome"]["failures"],
        "win_prob_brier": report["win_probability"]["actual"]["win_probability"]["overall_brier"],
        "first_innings_mae": report["win_probability"]["actual"]["first_innings"]["overall_mae"],
        "sim_extras_log_loss": report["delivery_outcome"]["actual"]["extras_log_loss"],
        "sim_legal_log_loss": report["delivery_outcome"]["actual"]["legal_log_loss"],
        "report": report,
    }

    wp, sim = report["win_probability"], report["delivery_outcome"]
    print(f"\n[{fmt.upper()}] Gate results (candidate vs locked baseline):")
    print(f"  Win-prob Brier     : {wp['actual']['win_probability']['overall_brier']:.6f} (baseline {wp['baseline']['win_probability']['overall_brier']:.6f})")
    print(f"  First-innings MAE  : {wp['actual']['first_innings']['overall_mae']:.2f} (baseline {wp['baseline']['first_innings']['overall_mae']:.2f})")
    print(f"  Sim extras logloss : {sim['actual']['extras_log_loss']:.6f} (baseline {sim['baseline']['extras_log_loss']:.6f})")
    print(f"  Sim legal logloss  : {sim['actual']['legal_log_loss']:.6f} (baseline {sim['baseline']['legal_log_loss']:.6f})")

    if not report["passed"]:
        print(f"\n[{fmt.upper()}] [!] GATE FAILED -- production models kept. Candidates left in {cand_dir}:")
        for msg in entry["failures"]:
            print(f"    - {msg}")
        _log(entry)
        return EXIT_GATE_FAILED

    if args.no_promote:
        print(f"\n[{fmt.upper()}] Gate PASSED (--no-promote: production untouched, candidates in {cand_dir}).")
        _log(entry)
        return 0

    backup = promote(fmt, cand_dir)
    entry["promoted"] = True
    entry["backup"] = str(backup)
    _log(entry)
    print(f"\n[{fmt.upper()}] Gate PASSED -- candidates promoted to production. Previous models backed up to {backup}.")
    print("  Restart the Flask app to load the new models (it reads them once at startup).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
