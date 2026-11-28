"""
Retraining the Test model on new Tests (test_match_win_predictor_plan.md, Phase 12).

retrain_tst() rebuilds every Test table and both models in a candidate directory, so nothing the app
or the gate reads changes until promotion. The configuration is frozen: it takes the features,
hyperparameters, model class and ramp of the production model, and the pre-match model's features and
regularisation. Choosing those again is scripts/train_tst.py's job, done by hand.

A candidate is promoted only if BOTH pass:
  1. the locked gate (tests/tst_regression_test.py), scored on exactly the Tests the baseline was locked
     on, so repeated retrains can't drift away from it a tolerance at a time;
  2. a paired comparison with the production model on those Tests: rejected if the candidate's per-Test
     log-loss is worse with a match-paired t of 2 or more. The locked gate only catches a broken model
     (its tolerance is wider than refit noise); this catches a slightly worse one.

The locked baseline is never rewritten here.
"""
import gc
import os
import pickle
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.tst_loader import TstLoader
from src.data_processing.tst_states import FEATURE_COLUMNS, LABEL_COLUMNS, TstStateBuilder, build_states
from src.features.tst_elo_engine import TstEloEngine
from src.features.tst_player_ratings import TstPlayerRatingEngine
from src.features.tst_venue_engine import TstVenueEngine
from src.models.tst_prematch_model import TstPrematchModel, build_prematch_frame, out_of_fold
from src.models.tst_win_model import TstWinModel
from src.utils.cache_manager import CacheManager

PROCESSED = Path("data/processed")
RAW = Path("data/raw/tst")
CANDIDATES = PROCESSED / "candidates" / "tst"
BACKUP = PROCESSED / "model_backups" / "tst"
MODEL_FILES = ("tst_win_model.pkl", "tst_prematch_model.pkl")
TABLE_FILES = ("tst_cricket_data.parquet", "tst_innings.parquet", "tst_match_metadata.parquet", "tst_elo_ratings.parquet",
               "tst_venue_features.parquet", "tst_player_ratings.parquet", "tst_squad_ratings.parquet", "tst_prematch_oof.parquet",
               "tst_folds.parquet")
ARTIFACTS = MODEL_FILES + TABLE_FILES

RETRAIN_AFTER_NEW_TESTS = 5
RETRAIN_MAX_AGE_DAYS = 30
MAX_PAIRED_T_WORSE = 2.0


def say(msg):
    print(f"[TST {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- the retrain clock

def pending_tests(processed: Path = PROCESSED, raw: Path = RAW) -> list:
    """Ids of imported Tests the production model hasn't learned. Read-only: it loads the model and the
    match table and compares them with the raw file names, so it can't get out of step with a counter."""
    raw_ids = {p.stem for p in Path(raw).glob("**/*.yaml")}
    model_file = Path(processed) / "tst_win_model.pkl"
    if not model_file.exists():
        return sorted(raw_ids)
    known = {str(m) for m in TstWinModel.load(model_file).match_to_fold}
    table = Path(processed) / "tst_match_metadata.parquet"
    if table.exists():  # Tests the model never learns from (awarded results and the like)
        meta = pd.read_parquet(table, columns=["match_id", "exclude_reason"])
        known |= set(meta.loc[meta["exclude_reason"] != "", "match_id"].astype(str))
    return sorted(raw_ids - known)


def retrain_due(state: dict, pending: int, now: datetime = None, processed: Path = PROCESSED) -> tuple:
    """(due, reason). Due after RETRAIN_AFTER_NEW_TESTS new Tests, or RETRAIN_MAX_AGE_DAYS after the last
    attempt if at least one is waiting. After a failed attempt the count starts again from what was
    waiting then, so a rejected candidate isn't rebuilt on every run."""
    now = now or datetime.now()
    if pending <= 0:
        return False, "no new Tests since the model was trained"
    record = state.get("tst_retrain", {})
    try:
        last = datetime.fromisoformat(record["last_attempt"])
    except (KeyError, TypeError, ValueError):
        model_file = Path(processed) / "tst_win_model.pkl"
        last = datetime.fromtimestamp(model_file.stat().st_mtime) if model_file.exists() else None
    carried = int(record.get("pending_after_failure", 0))
    fresh = pending - carried
    if fresh >= RETRAIN_AFTER_NEW_TESTS:
        return True, f"{fresh} new Tests (threshold {RETRAIN_AFTER_NEW_TESTS})"
    if last is None or now - last >= timedelta(days=RETRAIN_MAX_AGE_DAYS):
        age = "never trained" if last is None else f"{(now - last).days} days since the last attempt"
        return True, f"{pending} Tests waiting and {age} (limit {RETRAIN_MAX_AGE_DAYS} days)"
    return False, (f"{pending} Tests waiting; due at {RETRAIN_AFTER_NEW_TESTS} new ones or in "
                   f"{RETRAIN_MAX_AGE_DAYS - (now - last).days} days")


def record_attempt(state: dict, outcome: str, pending_before: int, now: datetime = None):
    """Stores an attempt that reached a verdict ('promoted' or 'gate_failed'). A crashed or deferred run
    is not recorded, so it stays due."""
    state["tst_retrain"] = {"last_attempt": (now or datetime.now()).isoformat(timespec="seconds"), "last_outcome": outcome,
                            "pending_after_failure": 0 if outcome == "promoted" else int(pending_before)}


# --------------------------------------------------------------------------- build a candidate

def end_of_over(states: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """The last delivery of each over: the rows scripts/train_tst.py fits the production model on."""
    last = states.groupby(["match_id", "innings", "over"], sort=False, observed=True)["delivery_seq"].transform("max")
    f = states.loc[last == states["delivery_seq"], ["match_id", "over", "batting_team"] + FEATURE_COLUMNS + LABEL_COLUMNS + ["fold"]].reset_index(drop=True)
    f["batting_team"] = f["batting_team"].astype(str)
    f["date"] = f["match_id"].map(matches.set_index("match_id")["date"])
    return f


@contextmanager
def candidate_manifest(directory: Path):
    """Gives a candidate directory its own cache manifest. CacheManager keys entries by file NAME, so
    sharing production's manifest would let building or reading a candidate re-mark (or, if it looked
    stale, drop) the production tables' entries."""
    original = CacheManager.MANIFEST_FILE
    CacheManager.MANIFEST_FILE = Path(directory) / ".cache_manifest.json"
    try:
        yield
    finally:
        CacheManager.MANIFEST_FILE = original


def retrain_tst(model_dir=None, production: Path = PROCESSED) -> Path:
    """Rebuilds the Test tables and refits both models into model_dir. Returns that directory."""
    out = Path(model_dir) if model_dir else CANDIDATES
    with candidate_manifest(out):
        return _build_candidate(out, Path(production))


def _build_candidate(out: Path, production: Path) -> Path:
    if production.resolve().is_relative_to(out.resolve()):  # the candidate directory is wiped first
        raise ValueError("The candidate directory must not be the production directory or contain it")
    current = TstWinModel.load(production / "tst_win_model.pkl")
    with open(production / "tst_prematch_model.pkl", "rb") as fh:
        frozen = pickle.load(fh)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # The loader reads bowling styles from its processed directory.
    meta_csv = production / "player_meta.csv"
    if meta_csv.exists():
        shutil.copyfile(meta_csv, out / meta_csv.name)

    say("parsing the Test corpus")
    deliveries, innings, matches = TstLoader(processed_path=str(out)).load_all(force=True)
    del deliveries
    gc.collect()
    say("ratings and venue features")
    elo = TstEloEngine(processed_path=str(out)).run(matches, force=True)
    venue = TstVenueEngine(processed_path=str(out)).run(matches, innings, force=True)
    _, squads = TstPlayerRatingEngine(processed_path=str(out)).run(force=True)
    gc.collect()

    say("pre-match model (frozen features and regularisation)")
    saved = {}
    for variant in ("post_toss", "pre_toss"):
        frame = build_prematch_frame(matches, elo, venue, squads, variant)
        spec_ = frozen[variant]
        saved[variant] = {"model": TstPrematchModel(spec_["features"], spec_["C"]).fit(frame), "features": spec_["features"],
                          "C": spec_["C"], "groups": spec_["groups"]}
        if variant == "post_toss":
            oof = out_of_fold(frame, spec_["features"], spec_["C"])
            pd.DataFrame({"match_id": frame["match_id"], "fold": frame["fold"], "p_team_1_win": oof[:, 0], "p_draw": oof[:, 1],
                          "p_team_2_win": oof[:, 2]}).to_parquet(out / "tst_prematch_oof.parquet", index=False)
            frame[["match_id", "fold"]].to_parquet(out / "tst_folds.parquet", index=False)
    saved["venue_shrinkage"] = frozen["venue_shrinkage"]
    with open(out / "tst_prematch_model.pkl", "wb") as fh:
        pickle.dump(saved, fh)
    del elo, venue, squads, innings
    gc.collect()

    say("ball-by-ball states")
    inputs = TstStateBuilder(processed_path=str(out)).load_inputs()
    matches = inputs["matches"]
    states = build_states(**inputs)
    del inputs
    gc.collect()
    rows = end_of_over(states, matches)
    del states
    gc.collect()

    say(f"fitting {type(current).__name__} on {len(rows):,} end-of-over rows from {rows['match_id'].nunique()} Tests")
    model = type(current)(current.cfg).fit(rows, train_final=True)
    model.save(out / "tst_win_model.pkl")
    # player_meta.csv stays: the candidate tables' cache check includes it until they are promoted.
    missing = [n for n in ARTIFACTS if not (out / n).exists()]
    if missing:
        raise RuntimeError(f"Candidate is incomplete: {missing}")
    say(f"candidate written to {out}")
    return out


# --------------------------------------------------------------------------- gate and promote

def _per_test_log_loss(scored: dict) -> np.ndarray:
    from src.models.tst_metrics import log_loss_rows
    losses = log_loss_rows(scored["p"].astype(float), scored["y"].astype(int))
    count = np.bincount(scored["code"], minlength=len(scored["ids"]))
    return np.bincount(scored["code"], weights=losses, minlength=len(scored["ids"])) / np.maximum(count, 1)


def gate(candidate: Path, production: Path = PROCESSED) -> dict:
    """Both checks described at the top of this module. Returns a report with "passed"."""
    from src.models.tst_evaluation import score_saved_model, summarise
    from src.models.tst_metrics import paired_t
    from tests.tst_regression_test import compare, locked_ids

    candidate, production = Path(candidate), Path(production)
    ids = locked_ids()
    if ids is None:
        raise RuntimeError("No locked Test ids (data/processed/tst_baseline_ids.json); run tests/tst_regression_test.py --generate")

    say("gate 1/2: candidate against the locked baseline, on the locked Tests")
    with candidate_manifest(candidate):
        scored = score_saved_model(TstWinModel.load(candidate / "tst_win_model.pkl"), processed_path=str(candidate), only_ids=ids)
    summary = summarise(scored)
    locked_pass = compare(summary) == 0
    new = {"ids": scored["ids"], "per_test": _per_test_log_loss(scored), "log_loss": summary["overall"]["log_loss"]}
    del scored
    gc.collect()

    say("gate 2/2: candidate against the production model, same Tests")
    old_scored = score_saved_model(TstWinModel.load(production / "tst_win_model.pkl"), processed_path=str(production), only_ids=ids)
    old = {"ids": old_scored["ids"], "per_test": _per_test_log_loss(old_scored)}
    del old_scored
    gc.collect()
    if old["ids"] != new["ids"]:
        raise RuntimeError("The two models were not scored on the same Tests")
    t_worse = paired_t(new["per_test"], old["per_test"])  # positive: production has the lower loss
    paired_pass = t_worse < MAX_PAIRED_T_WORSE
    report = {"tests": len(new["ids"]), "locked_gate_passed": locked_pass, "paired_passed": paired_pass,
              "per_test_log_loss_candidate": float(new["per_test"].mean()), "per_test_log_loss_production": float(old["per_test"].mean()),
              "paired_t_candidate_worse": float(t_worse), "candidate_overall_log_loss": new["log_loss"],
              "passed": locked_pass and paired_pass}
    say(f"paired: candidate {report['per_test_log_loss_candidate']:.5f} vs production {report['per_test_log_loss_production']:.5f} "
        f"per Test, t(candidate worse) {t_worse:+.2f} (reject at {MAX_PAIRED_T_WORSE:+.1f}) -> {'pass' if paired_pass else 'FAIL'}")
    return report


def _register_caches(processed: Path):
    """The tables were built under the candidate's paths; record them for their new location so the
    engines don't treat them as stale and rebuild them."""
    here = Path(processed)
    loader = TstLoader(processed_path=str(here))
    for target in loader._cache_files:
        CacheManager.register_cache(target, loader._sources)
    CacheManager.register_cache(TstEloEngine(processed_path=str(here)).cache_file, TstEloEngine(processed_path=str(here))._sources())
    venue = TstVenueEngine(processed_path=str(here))
    CacheManager.register_cache(venue.cache_file, venue._sources())
    ratings = TstPlayerRatingEngine(processed_path=str(here))
    for target in (ratings.player_file, ratings.squad_file):
        CacheManager.register_cache(target, ratings._sources())


def promote(candidate: Path, production: Path = PROCESSED, backup: Path = BACKUP) -> Path:
    """Backs up the production set, then moves the candidate set into place. If a move fails, the
    backup is copied back so production is never a mix of two trainings."""
    candidate, production, backup = Path(candidate), Path(production), Path(backup)
    missing = [n for n in ARTIFACTS if not (candidate / n).exists()]
    if missing:
        raise RuntimeError(f"Refusing to promote an incomplete candidate: {missing}")
    if backup.exists():
        shutil.rmtree(backup)  # only the latest backup is kept (disk is tight)
    backup.mkdir(parents=True)
    existing = [n for n in ARTIFACTS if (production / n).exists()]
    for name in existing:
        shutil.copy2(production / name, backup / name)
    try:
        for name in ARTIFACTS:
            os.replace(candidate / name, production / name)
    except Exception:
        for name in existing:
            shutil.copy2(backup / name, production / name)
        raise
    _register_caches(production)
    return backup
