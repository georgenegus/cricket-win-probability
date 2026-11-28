"""
Long-running pre-game odds recorder (markdowns/betting/pre_game_odds_tracking_plan.md) AND
team-news paper bettor (markdowns/betting/match_time_betting_plan.md).

Snapshots every Betfair cricket MATCH_ODDS market starting in the next 48h once a minute into
data/betting/odds_history.db (Betfair prices + this project's pre-match model probability).
After each snapshot it runs MatchTimeScanner.scan_once(): every ELIGIBLE fixture in the next
24h is watched for its announced XIs and gets one decision the moment both appear, priced
with those XIs, and is paper-bet if the edge is 3-10% (src/betting/match_time_scanner.py).
Inside a fixture's toss window (last 45 min) the XIs are re-checked every 15 seconds between
snapshots, so the bet lands within seconds of the team news. Betting lives in this process because
it needs the same ~1GB PreMatchPredictor the recorder already holds -- a separate process
would load a second copy on a 7.7GB machine. --record-only turns betting off. Pending bets
are settled every 30 minutes (the 4-hourly settlement task also covers them).

Runs as ONE persistent process rather than a fresh process per minute: loading the
PreMatchPredictor costs ~15s and ~260MB, and a per-minute cold start would spend a quarter of
every minute loading models (and re-login to Betfair each time). The Windows Task Scheduler
entry "TheInsideEdge_Odds_Recorder" launches this every 5 minutes with "do not start a new
instance" -- so it is effectively a watchdog: a crashed recorder is back within 5 minutes,
and the single-instance lock below makes a second copy exit straight away.

    py scripts/run_odds_recorder.py              # run forever (Ctrl+C to stop)
    py scripts/run_odds_recorder.py --once       # one snapshot + one team-news scan, exit
    py scripts/run_odds_recorder.py --record-only   # record odds, never bet
"""
import argparse
import os
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = PROJECT_ROOT / "logs" / "odds_recorder.log"
LOG_ROTATE_BYTES = 10 * 2**20
# Loopback port held for the life of the process as a single-instance lock: the OS releases it
# the instant the process dies, so a crash can never leave a stale lock behind (unlike a file).
LOCK_PORT = 47631
SETTLE_EVERY_S = 30 * 60
FAST_POLL_S = 15            # = match_time_scanner.FAST_POLL_S (kept import-free here)
FAST_POLL_WINDOW_MIN = 45.0  # = match_time_scanner.FAST_POLL_WINDOW_MIN


def _log(msg: str):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _redirect_output_to_log():
    """pythonw.exe (used by the scheduled task, so no console window sits open forever) has
    sys.stdout = None. Route stdout/stderr -- including library prints and tracebacks -- to a
    log file, rotating once at startup if it has grown large."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > LOG_ROTATE_BYTES:
        LOG_PATH.replace(LOG_PATH.with_suffix(".log.1"))
    f = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = f


def main():
    parser = argparse.ArgumentParser(description="Record Betfair pre-game cricket odds every minute.")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between snapshots (default 60)")
    parser.add_argument("--once", action="store_true", help="Take one snapshot (+ one team-news scan) and exit")
    parser.add_argument("--record-only", action="store_true", help="Record odds only; never place paper bets")
    parser.add_argument("--log-to-file", action="store_true",
                        help="Write output to logs/odds_recorder.log (implied under pythonw)")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)  # credentials.env and data/ paths are project-relative
    sys.path.insert(0, str(PROJECT_ROOT))
    if args.log_to_file or sys.stdout is None:
        _redirect_output_to_log()

    lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        _log("Another odds recorder is already running -- exiting.")
        return

    from src.betting.betfair_client import BetfairClient
    from src.betting.odds_recorder import OddsRecorder, OddsStore

    store = OddsStore()
    recorder = OddsRecorder(BetfairClient(), store, log=_log)

    bettor = tracker = None
    if not args.record_only:
        from src.betting.bet_tracker import BetTracker
        from src.betting.match_time_scanner import MatchTimeScanner

        tracker = BetTracker()

        def _models():
            recorder.ensure_predictor()
            return recorder.predictor, recorder._venue_resolver

        bettor = MatchTimeScanner(recorder.betfair, tracker, _models, store=store, log=_log)

    def _bet_pass(within_min=None):
        b = bettor.scan_once(within_min=within_min)
        if b["decided"] or (within_min is None and (b["checked"] or args.once)):
            books = tracker.books or [None]
            bank = ", ".join(f"{bk or 'all'} £{tracker.get_current_bankroll(bk):,.2f}" for bk in books)
            _log(f"team-news: {b['watching']} eligible watched, {b['checked']} checked, "
                 f"{b['decided']} decided, {b['bets']} bet, {b['waiting']} waiting for XIs | {bank}")
    _log(f"Odds recorder started (interval {args.interval}s, db {store.db_path}, "
         f"team-news betting {'OFF' if bettor is None else 'ON'}).")

    failures = 0
    last_settle = 0.0
    while True:
        started = time.time()
        try:
            s = recorder.snapshot_once()
            failures = 0
            _log(f"snapshot: {s['tracked']} markets tracked, {s['markets']} priced by Betfair, "
                 f"{s['priced']} priced by model, {s['rows_written']} rows written "
                 f"({time.time() - started:.1f}s)")
        except Exception:
            failures += 1
            _log(f"snapshot failed ({failures} in a row):\n{traceback.format_exc()}")
            # An expired/invalid session shows up as an API error; force a fresh login next
            # time rather than relying on keep_alive.
            recorder.betfair.is_logged_in = False

        # Team-news betting runs after (and independently of) the snapshot, so a betting error
        # can never stop odds being recorded.
        if bettor is not None and not failures:
            try:
                if time.time() - last_settle >= SETTLE_EVERY_S:
                    tracker.settle_pending_bets(recorder.betfair)
                    last_settle = time.time()
                _bet_pass()
            except Exception:
                _log(f"team-news scan failed:\n{traceback.format_exc()}")
        if args.once:
            break
        # Back off on repeated failures (Betfair outage, network down) up to 10 minutes;
        # otherwise align to the next interval boundary so snapshots land on the minute.
        if failures:
            time.sleep(min(600, args.interval * 2 ** min(failures - 1, 4)))
            continue
        next_snapshot = time.time() + max(1.0, args.interval - (time.time() % args.interval))
        # Toss window: while an eligible fixture within FAST_POLL_WINDOW_MIN of its start still
        # awaits its XIs, re-check every FAST_POLL_S seconds between snapshots, so a bet lands
        # within seconds of the team news rather than up to a minute after it.
        while bettor is not None and time.time() + FAST_POLL_S < next_snapshot:
            try:
                if not bettor.watching(within_min=FAST_POLL_WINDOW_MIN):
                    break
                time.sleep(FAST_POLL_S)
                _bet_pass(within_min=FAST_POLL_WINDOW_MIN)
            except Exception:
                _log(f"team-news fast poll failed:\n{traceback.format_exc()}")
                break
        time.sleep(max(0.0, next_snapshot - time.time()))


if __name__ == "__main__":
    main()
