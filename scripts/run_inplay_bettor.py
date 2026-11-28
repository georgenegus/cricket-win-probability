"""
Long-running in-play blend paper bettor (markdowns/betting/inplay_blend_book_plan.md).

Polls every in-play men's T20 Betfair market every 5 seconds alongside ESPN's ball-by-ball
feed, records prices / balls / every evaluation to data/betting/inplay_history.db and paper
bets into its own ledger, data/betting/inplay_bet_log.csv (separate £1,000 book). Pending
in-play bets are settled every 15 minutes.

Runs as its own process (systemd service "cricket-inplay" on the cloud VM, see
scripts/cloud_deploy.py) rather than inside the odds recorder: it needs a 5-second loop, not
the recorder's minute, and none of the recorder's ~1GB pre-match predictor.

    py scripts/run_inplay_bettor.py            # run forever
    py scripts/run_inplay_bettor.py --once     # one discovery + one poll, exit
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
LOG_PATH = PROJECT_ROOT / "logs" / "inplay_bettor.log"
LOG_ROTATE_BYTES = 10 * 2**20
LOCK_PORT = 47632          # single-instance lock (the odds recorder holds 47631)
SETTLE_EVERY_S = 15 * 60
IDLE_SLEEP_S = 30.0        # nothing in play: only rediscover every 30s


def _log(msg: str):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _redirect_output_to_log():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > LOG_ROTATE_BYTES:
        LOG_PATH.replace(LOG_PATH.with_suffix(".log.1"))
    f = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = f


def main():
    ap = argparse.ArgumentParser(description="In-play blend paper bettor (men's T20).")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--log-to-file", action="store_true")
    args = ap.parse_args()

    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    if args.log_to_file or sys.stdout is None:
        _redirect_output_to_log()

    lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        _log("Another in-play bettor is already running -- exiting.")
        return

    from src.betting.bet_tracker import BetTracker
    from src.betting.betfair_client import BetfairClient
    from src.betting.inplay_bettor import (FORMAT, LEDGER, POLL_S, STARTING_BANKROLL, InPlayBettor,
                                           InPlayHistory, load_coefs)
    from src.betting.inplay_model import LiveChaseModel

    tracker = BetTracker(log_path=LEDGER, starting_bankroll=STARTING_BANKROLL, books=None)
    coefs = load_coefs()
    bettor = InPlayBettor(BetfairClient(), tracker, lambda: LiveChaseModel(FORMAT), coefs, InPlayHistory(), log=_log)
    _log(f"In-play bettor started (poll {POLL_S:.0f}s, blend a={coefs['a']:+.3f} b_market={coefs['b_market']:.3f} "
         f"b_model={coefs['b_model']:.3f}, bankroll £{tracker.get_current_bankroll():,.2f}).")

    failures = 0
    last_settle = 0.0
    last_status = 0.0
    while True:
        started = time.time()
        tracked = 0
        try:
            s = bettor.poll_once()
            tracked = s["tracked"]
            failures = 0
            if s["bets"] or time.time() - last_status >= 600:
                _log(f"in-play: {s['tracked']} markets tracked, {s['evals']} evaluations, {s['bets']} bets "
                     f"| bankroll £{tracker.get_current_bankroll():,.2f}")
                last_status = time.time()
        except Exception:
            failures += 1
            _log(f"in-play poll failed ({failures} in a row):\n{traceback.format_exc()}")
            bettor.betfair.is_logged_in = False
        try:
            if time.time() - last_settle >= SETTLE_EVERY_S:
                tracker.settle_pending_bets(bettor.betfair)
                last_settle = time.time()
        except Exception:
            _log(f"in-play settlement failed:\n{traceback.format_exc()}")
        if args.once:
            break
        if failures:
            time.sleep(min(300, 5 * 2 ** min(failures - 1, 6)))
            continue
        period = POLL_S if tracked else IDLE_SLEEP_S
        time.sleep(max(0.0, period - (time.time() - started)))


if __name__ == "__main__":
    main()
