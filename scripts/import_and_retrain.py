"""
Automated Cricsheet import + feature & model retrain.
Run every 2 days via Windows Task Scheduler (scripts/run_cricsheet_importer.bat) or CLI.

Cadence:
  - Every run: import everything Cricsheet has added since the LAST SUCCESSFUL import, then
    lightweight-retrain (Elo ratings & venue averages) every format with new matches.
  - Every 2 weeks (14 days) per format: genuine model refit via scripts/refit_and_gate.py (one
    subprocess per format). Candidates are gated against the locked regression + Monte Carlo
    baselines and promoted only if every check passes; otherwise production is kept.
  - Tests (men's, "tst") on their own clock: after 5 new Tests, or 30 days with any waiting,
    scripts/refit_tst.py rebuilds, refits, gates and promotes only on a pass. A failure here never
    stops the limited-overs formats.

Catch-up guarantees (state in data/betting/import_state.json):
  - Import window: by default (--days auto) the download window is chosen from the last
    successful import per gender -- 2/7/30 days, or the full all_<gender>.zip archive beyond
    30 days. A run that is skipped, fails to download, or is killed doesn't advance the marker,
    so the next run automatically widens its window to cover the gap.
  - Retrains: a format with new matches is recorded as pending BEFORE its retrain starts and
    cleared only when the retrain completes, so a killed/crashed retrain is redone next run
    even if that run imports nothing new. The 14-day full-retrain clock is likewise recorded
    only on completion.
"""
import sys
import os
import gc
import argparse
import subprocess
import traceback
from datetime import datetime, timedelta
from pathlib import Path

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processing.cricsheet_importer import (
    choose_import_window,
    window_covers,
    import_window,
    load_import_state,
    save_import_state,
    last_logged_import,
    invalidate_caches,
    retrain_lightweight,
    log_import,
    validate_import,
    _empty_import_stats,
)

GENDERS = ("male", "female")

# Formats this runner retrains, in dependency order (hndw pools t20w at fit time). hnd is
# imported but deliberately not auto-retrained -- unchanged from before this runner tracked state.
RETRAIN_FORMATS = ("t20", "od", "t20w", "odw", "hndw")

FULL_RETRAIN_MAX_AGE_DAYS = 14
EXIT_GATE_FAILED = 3  # scripts/refit_and_gate.py's "gate failed, production kept" exit code

# Minimum Windows commit headroom before starting a full refit. Its job is to detect "the Flask
# app is up" -- measured 2026-11-15: ~0.9 GB headroom with app.py running (it holds ~9 GB) vs
# ~6 GB with it stopped -- so a refit never starves the live app. 4 GB separates the two cleanly
# (6 GB deferred a run with the app stopped at 5.99). If a refit genuinely needs more than is
# free it fails in its own subprocess and is retried next run. Overridable via env.
REFIT_MIN_COMMIT_GB = float(os.environ.get("REFIT_MIN_COMMIT_GB", "4"))

# Commit headroom needed to rebuild a format's player and phase Elo in a lightweight retrain.
# Below this the existing files are kept and the format stays pending. Measured 2026-11-22: the
# rebuild drew 1.3 GB (t20), 1.1 (od, t20w), 0.3 (odw), 0.2 (hnd, hndw); each threshold leaves
# about 1 GB spare for the rest of the machine.
RATINGS_MIN_COMMIT_GB = {"t20": 2.5, "od": 2.5, "t20w": 2.5, "odw": 1.5, "hnd": 1.5, "hndw": 1.5}

# Commit headroom needed before a Test retrain (scripts/refit_tst.py: rebuild, refit and gate).
# Measured 2026-11-28 on a full run: peak 3.7 GB in the main process, 11 minutes. 5 GB leaves about
# 1 GB spare, as for the ratings thresholds above.
TST_MIN_COMMIT_GB = float(os.environ.get("TST_MIN_COMMIT_GB", "5"))


def _parse_iso(value):
    try:
        return datetime.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def is_full_retrain_due(format_type: str, state: dict, max_age_days: int = FULL_RETRAIN_MAX_AGE_DAYS) -> bool:
    """
    True if this format's last COMPLETED full retrain is older than max_age_days. Judged per
    format (t20w etc. have their own training dates, so must not piggyback on t20's clock).

    Uses the completion time recorded in import_state.json. Falls back to the XGBoost pickle's
    mtime only when nothing is recorded yet -- the pickle alone can't be the clock, because
    retrain_full's model fits reuse an existing pickle, so its mtime never advances and the
    retrain would be "due" on every single run.
    """
    last = _parse_iso(state.get("last_full_retrain", {}).get(format_type))
    if last is None:
        model_path = Path(f"data/processed/{format_type}_xgb_models.pkl")
        if not model_path.exists():
            return True
        last = datetime.fromtimestamp(model_path.stat().st_mtime)
    return datetime.now() - last > timedelta(days=max_age_days)


def _available_commit_gb():
    """Windows commit headroom (RAM + page file still allocatable), in GB; None if unknown.
    This is what actually runs out on this machine -- not physical RAM -- and when it does,
    EVERY process's allocations fail, including the live Flask app and odds recorder."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPageFile / 1024 ** 3


def _keep_system_awake():
    """
    Ask Windows not to idle-sleep while this run is alive (released automatically on exit).
    This laptop uses Modern Standby, which FREEZES desktop processes when it sleeps: on
    2026-11-15 a t20 refit sat suspended from 21:04 to 09:05 and never resumed. A system-required
    request stops idle sleep; closing the lid / pressing power still forces standby.
    """
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if not ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        print("[!] Could not register keep-awake request -- the run may be frozen if the PC sleeps.")


def _refit_and_gate(fmt: str) -> str:
    """
    Runs scripts/refit_and_gate.py for one format in its OWN process, so the multi-GB frames of
    a full refit are fully returned to the OS before the next format starts (this 7.7GB machine
    has OOM'd running several in one process). Output streams straight into this run's log.
    Returns "promoted" | "gate_failed" | "deferred" | "error".
    """
    headroom = _available_commit_gb()
    if headroom is not None and headroom < REFIT_MIN_COMMIT_GB:
        print(f"[{fmt.upper()}] [!] Only {headroom:.1f} GB commit headroom (< {REFIT_MIN_COMMIT_GB} GB) -- "
              f"deferring the refit so it can't starve the live app. Retried next run; close the Flask "
              f"app / other memory hogs to let it go ahead.")
        return "deferred"

    script = Path(__file__).resolve().parent / "refit_and_gate.py"
    sys.stdout.flush()
    rc = subprocess.run([sys.executable, "-u", str(script), fmt]).returncode
    sys.stdout.flush()
    if rc == 0:
        return "promoted"
    if rc == EXIT_GATE_FAILED:
        return "gate_failed"
    return "error"


def _lightweight_retrain(fmt: str) -> bool:
    """Lightweight retrain, rebuilding player and phase Elo only if there is memory for it.
    Returns False if they were left as they are, so the caller keeps the format pending."""
    need = RATINGS_MIN_COMMIT_GB[fmt]
    headroom = _available_commit_gb()
    enough = headroom is None or headroom >= need
    if not enough:
        print(f"[{fmt.upper()}] [!] Only {headroom:.1f} GB commit headroom (< {need} GB) -- keeping the "
              f"existing player and phase Elo; rebuilt next run.")
    retrain_lightweight(fmt, rebuild_ratings=enough)
    return enough


def _tst_step(state: dict, args, new_tst: int) -> str:
    """
    The Test model's own retrain clock and refit (test_match_win_predictor_plan.md, Phase 12). Tests
    are sparse and the model is not limited-overs-shaped, so it isn't part of RETRAIN_FORMATS: it
    retrains after tst_retrain.RETRAIN_AFTER_NEW_TESTS new Tests, or monthly if any are waiting, and
    scripts/refit_tst.py promotes the result only if it passes its gates.

    Returns "not_due" | "queued" | "dry_run" | "promoted" | "gate_failed" | "deferred" | "error".
    Never raises: nothing here may stop the limited-overs formats.
    """
    try:
        from src.models import tst_retrain

        pending = len(tst_retrain.pending_tests())
        if args.dry_run:
            # Nothing was written, so the new downloads aren't on disk yet: count them too.
            due, reason = tst_retrain.retrain_due(state, pending + new_tst)
            print(f"\n[DRY RUN] Test: {new_tst} new Test matches would be imported; {pending} already imported are not in the "
                  f"model. Retrain due after this import: {'yes' if due else 'no'} ({reason}).")
            return "dry_run"

        due, reason = tst_retrain.retrain_due(state, pending)
        if args.retrain_full:
            due, reason = True, "requested with --retrain-full"
        if not due:
            print(f"\n[TST] No retrain: {reason}.")
            return "not_due"
        if args.skip_retrain:
            print(f"\n[TST] Retrain due ({reason}); --skip-retrain leaves it for the next run.")
            return "queued"
        headroom = _available_commit_gb()
        if headroom is not None and headroom < TST_MIN_COMMIT_GB:
            print(f"\n[TST] [!] Retrain due ({reason}) but only {headroom:.1f} GB commit headroom (< {TST_MIN_COMMIT_GB} GB) -- "
                  f"deferred to the next run.")
            return "deferred"

        print(f"\n[TST] Retrain due ({reason})...")
        script = Path(__file__).resolve().parent / "refit_tst.py"
        sys.stdout.flush()
        rc = subprocess.run([sys.executable, "-u", str(script)]).returncode
        sys.stdout.flush()
        if rc not in (0, EXIT_GATE_FAILED):
            print(f"[TST] [!] Retrain did not complete (exit {rc}); production kept, still due next run.")
            return "error"
        outcome = "promoted" if rc == 0 else "gate_failed"
        tst_retrain.record_attempt(state, outcome, pending)
        save_import_state(state)
        return outcome
    except Exception:
        print("\n[TST] [!] Test retrain step failed; the other formats are unaffected:")
        traceback.print_exc()
        return "error"


def _requested_window(args) -> str:
    if args.full or args.days in ("60", "all"):
        return "all"
    if args.catchup:
        return "30"
    return args.days


def main():
    parser = argparse.ArgumentParser(description="TheInsideEdge -- Cricsheet Game Import & Model Retrain")
    parser.add_argument("--days", choices=["auto", "2", "7", "30", "60", "all"], default="auto",
                        help="Download window in days. 'auto' (default) covers everything since the last successful import.")
    parser.add_argument("--catchup", action="store_true", help="Force the 30-day window")
    parser.add_argument("--full", action="store_true", help="Force the full archive import (all_<gender>.zip)")
    parser.add_argument("--retrain-full", action="store_true", help="Force a full retrain of every format regardless of schedule")
    parser.add_argument("--dry-run", action="store_true", help="Report matches that would be imported without writing files or state")
    parser.add_argument("--skip-retrain", action="store_true",
                        help="Import and record it, but leave every retrain queued (pending/due) for the next run")

    args = parser.parse_args()
    requested = _requested_window(args)
    run_started = datetime.now()
    _keep_system_awake()  # held by this (main) thread for the whole run, incl. refit subprocesses

    print(f"\n{'='*70}")
    print(f"  TheInsideEdge -- Cricsheet Game Importer & Retrainer")
    print(f"  Time: {run_started:%Y-%m-%d %H:%M:%S} | Requested window: {requested}")
    print(f"{'='*70}\n")

    state = load_import_state()
    last_import = state.setdefault("last_import", {})

    # Bootstrap: runs before import_state.json existed only left import_log.csv behind.
    if any(g not in last_import for g in GENDERS):
        bootstrap = last_logged_import()
        for g in GENDERS:
            if g not in last_import and bootstrap is not None:
                last_import[g] = bootstrap.isoformat(timespec="seconds")
        print(f"Bootstrapped last successful import from import_log.csv: {bootstrap or 'none found'}")

    # 1. Import -- per gender, each from its own last-success marker (separate Cricsheet zips
    # that never share a match_id, so their stats can be summed key-by-key).
    stats = _empty_import_stats()
    for gender in GENDERS:
        last = _parse_iso(last_import.get(gender))
        needed = choose_import_window(last, now=run_started)
        window = needed if requested == "auto" else requested
        covers = window_covers(window, needed)

        print(f"\n[{gender}] last successful import: {last or 'never'} -> needs window '{needed}', using '{window}'")
        if not covers:
            print(f"[{gender}] [!] '{window}' is narrower than the gap -- this run will NOT be recorded as a "
                  f"successful catch-up, so the next auto run still covers the gap.")

        g_stats = import_window(window, dry_run=args.dry_run, gender=gender)
        for key, value in g_stats.items():
            stats[key] = stats.get(key, 0) + value

        succeeded = covers and not g_stats["download_failed"] and not g_stats["errors"]
        if args.dry_run:
            continue
        if succeeded:
            # Run START time: anything Cricsheet adds while we're processing is caught next run.
            last_import[gender] = run_started.isoformat(timespec="seconds")
        else:
            print(f"[{gender}] [!] Import not marked successful -- next run will re-cover from {last or 'the full archive'}.")

    print(f"\nImport Summary:")
    print(f"  New T20 matches:   {stats['new_t20']}")
    print(f"  New OD matches:    {stats['new_od']}")
    print(f"  New Hundred matches: {stats['new_hnd']}")
    print(f"  New T20W matches:  {stats['new_t20w']}")
    print(f"  New ODW matches:   {stats['new_odw']}")
    print(f"  New HNDW matches:  {stats['new_hndw']}")
    print(f"  New Test matches:  {stats['new_tst']}")
    print(f"  Already existed:   {stats['skipped_exists']}")
    print(f"  Skipped:           {stats['skipped']}")
    print(f"  Errors:            {stats['errors']}")
    print(f"  Failed downloads:  {stats['download_failed']}")

    # 2. Work out retrains: anything left pending by an earlier skipped/killed run, plus every
    # format that just gained matches, plus any format whose 14-day full retrain is due.
    pending = set(state.get("pending_retrain", [])) & set(RETRAIN_FORMATS)
    carried_over = sorted(pending)
    pending |= {fmt for fmt in RETRAIN_FORMATS if stats.get(f"new_{fmt}", 0) > 0}
    full_due = {fmt: args.retrain_full or is_full_retrain_due(fmt, state) for fmt in RETRAIN_FORMATS}
    stats["full_retrain"] = any(full_due.values())

    if args.dry_run:
        print(f"\n[DRY RUN] Would retrain: {sorted(pending | {f for f, d in full_due.items() if d}) or 'nothing'}"
              f" (full: {[f for f, d in full_due.items() if d] or 'none'}).")
        _tst_step(state, args, stats["new_tst"])
        print("[DRY RUN] No files modified, caches invalidated, models retrained, or state written.")
        print(f"\nFinished at {datetime.now():%Y-%m-%d %H:%M:%S}.\n")
        return 0

    # Persist the import marker + pending list BEFORE the long retrain, so a kill mid-retrain
    # keeps the import and leaves the retrain queued for next time.
    state["pending_retrain"] = sorted(pending)
    save_import_state(state)
    log_import(stats)

    if carried_over:
        print(f"\nRetrains carried over from a previous incomplete run: {carried_over}")

    # 3. Retrain each format independently; one format failing (e.g. out of memory) leaves it
    # pending and moves on, rather than taking every later format down with it.
    failed, gate_failed, deferred, ratings_deferred = [], [], [], []
    if args.skip_retrain:
        queued = sorted(pending | {f for f, d in full_due.items() if d})
        print(f"\n--skip-retrain: import recorded; retrains left queued for the next run: {queued or 'none'}")
    for fmt in (() if args.skip_retrain else RETRAIN_FORMATS):
        if not (fmt in pending or full_due[fmt]):
            print(f"\n[{fmt.upper()}] No new matches, nothing pending, full retrain not due -- skipping.")
            continue

        ratings_done = True
        try:
            invalidate_caches(formats=[fmt])
            if full_due[fmt]:
                print(f"\n[!] {fmt.upper()} FULL RETRAIN DUE (>= {FULL_RETRAIN_MAX_AGE_DAYS} days since last completed, or requested)...")
                outcome = _refit_and_gate(fmt)
                if outcome == "deferred":
                    # Refit stays due (clock not recorded) and is retried next run; meanwhile the
                    # usual lightweight rebuild still gets the new matches into Elo/venue features.
                    deferred.append(fmt)
                    print(f"[{fmt.upper()}] Running the lightweight retrain instead...")
                    ratings_done = _lightweight_retrain(fmt)
                elif outcome == "error":
                    # invalidate_caches has already run, so restore what it removed before
                    # recording the failure. The refit stays due and is retried next run.
                    print(f"[{fmt.upper()}] Refit did not complete; restoring caches with a lightweight retrain...")
                    _lightweight_retrain(fmt)
                    raise RuntimeError(f"refit_and_gate.py {fmt} did not complete (see output above)")
                else:
                    # A gate failure still counts as a completed attempt (features rebuilt, refit
                    # judged) -- retrying every run would repeat hours of work for the same verdict.
                    # It's surfaced via the exit code and refit_log.jsonl instead.
                    state.setdefault("last_full_retrain", {})[fmt] = datetime.now().isoformat(timespec="seconds")
                    state.setdefault("last_refit_outcome", {})[fmt] = outcome
                    if outcome == "gate_failed":
                        gate_failed.append(fmt)
            else:
                reason = "new matches imported" if stats.get(f"new_{fmt}", 0) else "pending from an earlier run"
                print(f"\n[{fmt.upper()}] Lightweight retrain ({reason})...")
                ratings_done = _lightweight_retrain(fmt)
            validate_import(fmt)
            if not ratings_done:
                ratings_deferred.append(fmt)
                continue  # stays pending, so the next run rebuilds its ratings
        except Exception:
            print(f"\n[{fmt.upper()}] [!] RETRAIN FAILED -- left pending for the next run:")
            traceback.print_exc()
            failed.append(fmt)
            continue
        finally:
            gc.collect()

        pending.discard(fmt)
        state["pending_retrain"] = sorted(pending)
        save_import_state(state)

    # 4. The Test model, on its own clock, after the other formats have released their memory.
    gc.collect()
    tst_outcome = _tst_step(state, args, stats["new_tst"])
    if tst_outcome == "error":
        failed.append("tst")
    elif tst_outcome == "gate_failed":
        gate_failed.append("tst")
    elif tst_outcome == "deferred":
        deferred.append("tst")

    if failed:
        print(f"\n[!] Retrain failed for {failed}; they stay pending in import_state.json.")
    if deferred:
        print(f"\n[!] Refit deferred (low memory) for {deferred}; still due, retried next run.")
    if ratings_deferred:
        print(f"\n[!] Player/phase Elo not rebuilt (low memory) for {ratings_deferred}; existing files kept, "
              f"still pending for the next run.")
    if gate_failed:
        print(f"\n[!] Refit gate FAILED for {gate_failed}: production models kept, candidates in "
              f"data/processed/candidates/<fmt>/, details in data/betting/refit_log.jsonl.")
    print(f"\nFinished at {datetime.now():%Y-%m-%d %H:%M:%S}.\n")

    # Non-zero exit so Task Scheduler's "Last Run Result" shows a problem instead of 0.
    incomplete = (bool(failed) or bool(gate_failed) or bool(deferred) or bool(ratings_deferred)
                  or stats["download_failed"] or stats["errors"])
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
