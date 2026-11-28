"""
Close the active betting test period and start a new one.

Run this whenever the model or the staking rules change significantly, so every paper-trading
P&L record is measured against one fixed configuration. The current ledger(s) are archived to
data/betting/periods/period_NN/ with a frozen summary, and an empty bet_log.csv is started.
(The Betting tab's "Start new period" button does the same thing.)

Usage (from the project root):
    py scripts/start_betting_period.py --list
    py scripts/start_betting_period.py --name "Period 3 -- retrained t20 model" \
        --notes "Retrained t20 on 2026-12 data; Brier 0.1275 -> 0.1268" --bankroll 1000

Refuses while bets are still pending (they would be frozen unsettled); --allow-pending overrides.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.betting import betting_periods  # noqa: E402


def _print_periods(ledger_dir):
    for p in betting_periods.list_periods(ledger_dir):
        tag = "ACTIVE  " if p["active"] else "archived"
        s = p.get("summary") or {}
        extra = (f"  {s.get('wins', 0)}W-{s.get('losses', 0)}L  P&L £{s.get('total_pnl', 0):+,.2f}  "
                 f"ROI {s.get('roi_pct', 0):+.1f}%  final £{s.get('current_bankroll', 0):,.2f}") if s else ""
        print(f"[{tag}] #{p['id']} {p['name']}  (start £{p['starting_bankroll']:,.0f}, "
              f"from {str(p.get('started_at') or p.get('first_bet_at') or '?')[:10]}"
              f"{' to ' + str(p['ended_at'])[:10] if p.get('ended_at') else ''}){extra}")
        if p.get("notes"):
            print(f"           {p['notes']}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="List periods and exit")
    ap.add_argument("--name", help="Name for the NEW period")
    ap.add_argument("--notes", default="", help="What changed / what the new period tests")
    ap.add_argument("--bankroll", type=float, default=betting_periods.DEFAULT_STARTING_BANKROLL,
                    help="Starting bankroll for the new period (default 1000)")
    ap.add_argument("--previous-name", help="Optionally rename the period being closed")
    ap.add_argument("--previous-notes", help="Optionally set notes on the period being closed")
    ap.add_argument("--allow-pending", action="store_true", help="Archive even if bets are still pending")
    ap.add_argument("--ledger-dir", default=str(PROJECT_ROOT / "data" / "betting"))
    args = ap.parse_args()

    if args.list:
        _print_periods(args.ledger_dir)
        return
    if not args.name:
        ap.error("--name is required to start a new period (or use --list)")

    archived, active = betting_periods.start_new_period(
        name=args.name,
        notes=args.notes,
        starting_bankroll=args.bankroll,
        ledger_dir=args.ledger_dir,
        allow_pending=args.allow_pending,
        previous_name=args.previous_name,
        previous_notes=args.previous_notes,
    )
    s = archived["summary"]
    print(f"Archived #{archived['id']} '{archived['name']}' -> data/betting/periods/{archived['files']['bet_log.csv']}")
    print(f"  {s['total_bets']} bets, {s['wins']}W-{s['losses']}L, P&L £{s['total_pnl']:+,.2f}, "
          f"ROI {s['roi_pct']:+.1f}%, final bankroll £{s['current_bankroll']:,.2f}")
    git = active.get("git") or {}
    print(f"Started #{active['id']} '{active['name']}' with £{active['starting_bankroll']:,.2f} "
          f"(commit {git.get('commit', '?')}{', dirty tree' if git.get('dirty') else ''})")


if __name__ == "__main__":
    main()
