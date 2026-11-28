"""
Tests for the Test model's retrain clock, pending count and promotion
(test_match_win_predictor_plan.md, Phase 12). Everything runs in a temporary directory with
placeholder files: no real data is read or written and nothing is trained.

    py tests/tst_retrain_test.py
"""
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd  # noqa: E402

from src.models import tst_retrain as R  # noqa: E402
from src.models.tst_win_model import TstSoftprobModel, TstWinConfig  # noqa: E402
from src.utils.cache_manager import CacheManager  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def clock():
    print("Retrain clock")
    now = datetime(2027, 3, 1, 12, 0)
    ago = lambda days: {"tst_retrain": {"last_attempt": (now - timedelta(days=days)).isoformat(), "pending_after_failure": 0}}
    due = lambda state, n: R.retrain_due(state, n, now=now)[0]
    check("nothing waiting is never due", not due(ago(400), 0))
    check("five new Tests are due at once", due(ago(1), R.RETRAIN_AFTER_NEW_TESTS))
    check("four new Tests, recently trained, wait", not due(ago(3), R.RETRAIN_AFTER_NEW_TESTS - 1))
    check("one waiting Test is due after a month", due(ago(R.RETRAIN_MAX_AGE_DAYS), 1))
    check("one waiting Test is not due a day early", not due(ago(R.RETRAIN_MAX_AGE_DAYS - 1), 1))
    state = ago(1)
    R.record_attempt(state, "gate_failed", 6, now=now - timedelta(days=1))
    check("a rejected candidate isn't rebuilt on the next run", not due(state, 6))
    check("it is rebuilt after five more Tests", due(state, 11))
    check("or a month later", R.retrain_due(state, 6, now=now + timedelta(days=R.RETRAIN_MAX_AGE_DAYS))[0])
    R.record_attempt(state, "promoted", 11, now=now)
    check("promotion resets the count", state["tst_retrain"]["pending_after_failure"] == 0 and not due(state, 4))
    check("state is JSON-serialisable", json.loads(json.dumps(state)) == state)


def pending(tmp: Path):
    print("Pending Tests")
    processed, raw = tmp / "processed", tmp / "raw"
    (raw / "tests").mkdir(parents=True)
    processed.mkdir()
    for mid in ("1", "2", "3", "4", "5"):
        (raw / "tests" / f"{mid}.yaml").write_text("x")
    check("with no model every Test is waiting", R.pending_tests(processed, raw) == ["1", "2", "3", "4", "5"])
    model = TstSoftprobModel(TstWinConfig(features=("innings",)))
    model.match_to_fold = {"1": 0, "2": 1}
    model.save(processed / "tst_win_model.pkl")
    pd.DataFrame({"match_id": ["1", "2", "3"], "exclude_reason": ["", "", "awarded"]}).to_parquet(processed / "tst_match_metadata.parquet")
    got = R.pending_tests(processed, raw)
    check("learned and excluded Tests aren't waiting", got == ["4", "5"], got)


def promotion(tmp: Path):
    print("Promotion")
    recorded = []
    original_register, R._register_caches = R._register_caches, lambda p: recorded.append(p)

    def fill(directory: Path, tag: str, skip=()):
        directory.mkdir(parents=True, exist_ok=True)
        for name in R.ARTIFACTS:
            if name not in skip:
                (directory / name).write_text(f"{tag}:{name}")

    read = lambda d: {n: (d / n).read_text() for n in R.ARTIFACTS if (d / n).exists()}
    try:
        prod, cand, backup = tmp / "prod", tmp / "cand", tmp / "backup"
        fill(prod, "old")
        fill(cand, "new", skip=("tst_folds.parquet",))
        try:
            R.promote(cand, prod, backup)
            check("an incomplete candidate is refused", False)
        except RuntimeError:
            check("an incomplete candidate is refused", all(v.startswith("old:") for v in read(prod).values()) and not backup.exists())

        fill(cand, "new")
        real_replace, calls = os.replace, []

        def failing(src, dst):
            calls.append(dst)
            if len(calls) == 4:
                raise OSError("disk full")
            return real_replace(src, dst)

        R.os.replace = failing
        try:
            R.promote(cand, prod, backup)
            check("a failed move raises", False)
        except OSError:
            check("a failed move raises", True)
        finally:
            R.os.replace = real_replace
        check("and production is restored whole", all(v.startswith("old:") for v in read(prod).values()) and len(read(prod)) == len(R.ARTIFACTS), read(prod))
        check("nothing is re-registered after a failure", recorded == [])

        fill(cand, "new")
        R.promote(cand, prod, backup)
        check("promotion moves the whole candidate set", all(v.startswith("new:") for v in read(prod).values()) and len(read(prod)) == len(R.ARTIFACTS))
        check("the previous set is backed up", all(v.startswith("old:") for v in read(backup).values()) and len(read(backup)) == len(R.ARTIFACTS))
        check("production caches are re-registered", recorded == [prod], recorded)
    finally:
        R._register_caches = original_register


def gate_rule(tmp: Path):
    """The promotion decision, with the scoring replaced by made-up per-ball predictions."""
    print("Gate decision")
    import numpy as np

    from src.models import tst_evaluation
    from src.models.tst_win_model import TstWinModel
    from tests import tst_regression_test

    rng = np.random.default_rng(0)
    code = np.repeat(np.arange(200), 20)
    y = np.repeat(rng.integers(0, 3, 200), 20)

    def predictions(truth_weight):
        p = rng.uniform(0.9, 1.1, (len(y), 3))
        p[np.arange(len(y)), y] += truth_weight
        return p / p.sum(1, keepdims=True)

    base = predictions(1.0)
    sets = {"production": base, "same": base.copy(), "worse": predictions(0.9), "better": predictions(1.1)}
    originals = (tst_evaluation.score_saved_model, tst_evaluation.summarise, tst_regression_test.compare, tst_regression_test.locked_ids, TstWinModel.load)
    which = {"candidate": "same", "locked": 0}
    tst_evaluation.score_saved_model = lambda model, processed_path, only_ids: {
        "ids": [str(i) for i in range(200)], "code": code, "y": y,
        "p": sets["production" if Path(processed_path).name == "prod" else which["candidate"]]}
    tst_evaluation.summarise = lambda s: {"overall": {"log_loss": 0.0}}
    tst_regression_test.compare = lambda r: which["locked"]
    tst_regression_test.locked_ids = lambda: [str(i) for i in range(200)]
    TstWinModel.load = staticmethod(lambda path=None: None)
    try:
        for name, locked, expect in (("same", 0, True), ("better", 0, True), ("worse", 0, False), ("better", 1, False)):
            which.update(candidate=name, locked=locked)
            report = R.gate(tmp / "cand", production=tmp / "prod")
            label = f"{name} candidate, locked gate {'passes' if locked == 0 else 'fails'} -> {'promote' if expect else 'reject'}"
            check(label, report["passed"] is expect, report)
    finally:
        (tst_evaluation.score_saved_model, tst_evaluation.summarise, tst_regression_test.compare, tst_regression_test.locked_ids) = originals[:4]
        TstWinModel.load = originals[4]


def importer_step():
    """scripts/import_and_retrain.py's Test step: what runs, what is recorded, and that it never raises."""
    print("Importer step")
    from argparse import Namespace

    sys.path.insert(0, str(ROOT / "scripts"))
    import import_and_retrain as I

    saved, calls = [], []
    original = (I.save_import_state, I.subprocess.run, I._available_commit_gb, R.pending_tests)
    I.save_import_state = lambda state: saved.append(json.loads(json.dumps(state)))
    env = {"pending": 6, "rc": 0, "gb": 20.0}
    R.pending_tests = lambda *a, **k: ["x"] * env["pending"]
    I._available_commit_gb = lambda: env["gb"]

    def run(cmd):
        calls.append(cmd)
        return Namespace(returncode=env["rc"])

    I.subprocess.run = run
    args = lambda **kw: Namespace(**{"dry_run": False, "skip_retrain": False, "retrain_full": False, **kw})
    try:
        for label, change, a, expect, ran, recorded in (
                ("dry run reports and runs nothing", {}, args(dry_run=True), "dry_run", 0, False),
                ("--skip-retrain queues it", {}, args(skip_retrain=True), "queued", 0, False),
                ("low memory defers it", {"gb": 1.0}, args(), "deferred", 0, False),
                ("nothing waiting", {"pending": 0}, args(), "not_due", 0, False),
                ("--retrain-full forces it", {"pending": 0}, args(retrain_full=True), "promoted", 1, True),
                ("a pass is recorded", {}, args(), "promoted", 1, True),
                ("a gate failure is recorded", {"rc": 3}, args(), "gate_failed", 1, True),
                ("a crash is not recorded, so it stays due", {"rc": 1}, args(), "error", 1, False)):
            env.update(pending=6, rc=0, gb=20.0)
            env.update(change)
            saved.clear()
            calls.clear()
            state = {}
            got = I._tst_step(state, a, 0)
            check(label, got == expect and len(calls) == ran and bool(saved) == recorded and ("tst_retrain" in state) == recorded, (got, len(calls), saved, state))
        R.pending_tests = lambda *a, **k: (_ for _ in ()).throw(OSError("corrupt model"))
        check("an unexpected error is contained", I._tst_step({}, args(), 0) == "error")
    finally:
        I.save_import_state, I.subprocess.run, I._available_commit_gb, R.pending_tests = original


def manifest(tmp: Path):
    print("Cache manifest isolation")
    before = CacheManager.MANIFEST_FILE
    try:
        with R.candidate_manifest(tmp / "c"):
            inside = CacheManager.MANIFEST_FILE
            raise KeyError("boom")
    except KeyError:
        pass
    check("a candidate uses its own manifest", inside == tmp / "c" / ".cache_manifest.json", inside)
    check("production's is restored, even after an error", CacheManager.MANIFEST_FILE == before)
    prod = tmp / "x" / "prod"
    prod.mkdir(parents=True)
    (prod / "keep.txt").write_text("keep")
    for label, bad in (("the production directory", prod), ("a directory containing production", tmp / "x")):
        try:
            R.retrain_tst(bad, production=prod)
            check(f"{label} is refused as a candidate", False)
        except ValueError:
            check(f"{label} is refused as a candidate", (prod / "keep.txt").exists())


if __name__ == "__main__":
    clock()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a").mkdir()
        pending(Path(d) / "a")
        promotion(Path(d) / "b")
        gate_rule(Path(d))
        importer_step()
        manifest(Path(d))
    print(f"\n{'tst retrain tests passed' if not failures else f'{len(failures)} FAILED: {failures}'}")
    sys.exit(1 if failures else 0)
