"""
Polls ESPN for live men's Tests and appends new states to data/live/tst_time_log.db
(test_match_win_predictor_plan.md, Phase 11). Read-only: it prices nothing for betting.

    py scripts/log_live_tst.py              # one pass
    py scripts/log_live_tst.py --loop 120   # every 120 seconds until stopped

The log pairs ESPN's day and session with the overs-bowled time proxy the model uses, which is the data
a later retrain needs to replace that proxy. Loading the model takes about a gigabyte the first time a
live Test is priced; with no live Test, nothing is loaded.

No scheduled task is installed by this script.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.betting.live_scorecard import ESPNCricInfoScraper  # noqa: E402
from src.betting.tst_live import TstTimeLog, parse_test_summary  # noqa: E402
from src.data_processing.format_spec import is_espn_men_test  # noqa: E402
from src.web.tst_routes import TST_MODELS, Unpriceable, price_live  # noqa: E402


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def one_pass(log: TstTimeLog) -> int:
    games = [g for g in ESPNCricInfoScraper.list_live_games(include_upcoming=False)
             if is_espn_men_test(g.get("event_type"), g.get("class_card"), f"{g.get('name')} {g.get('league_name')} {g.get('team_a')} {g.get('team_b')}")]
    if not games:
        say("no live men's Test")
        return 0
    added = 0
    for g in games:
        try:
            scraper = ESPNCricInfoScraper()
            scraper.connect(g["event_id"], g["league_id"])
            parsed = parse_test_summary(scraper.fetch_summary())
            try:
                priced = price_live(TST_MODELS["tst"], parsed)
            except Unpriceable as e:
                priced = None
                say(f"{g['name']}: not priced ({e})")
            new = log.record(parsed, priced["proxy"] if priced else None, priced)
            added += new
            say(f"{g['name']}: {parsed['status']} | day {parsed['day']} {parsed['session']} | {'logged' if new else 'unchanged'}")
        except Exception:
            say(f"{g.get('name')}: failed")
            traceback.print_exc()
    return added


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop", type=int, default=0, metavar="SECONDS")
    args = ap.parse_args()
    log = TstTimeLog()
    while True:
        try:
            one_pass(log)
        except Exception:
            traceback.print_exc()
        if args.loop <= 0:
            return
        time.sleep(max(args.loop, 30))


if __name__ == "__main__":
    main()
