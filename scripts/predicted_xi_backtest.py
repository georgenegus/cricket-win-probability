"""
How well predict_xi() would have called real XIs (src/features/predicted_xi.py).

For every ELIGIBLE match (src/betting/eligibility.py) in the last --days days it predicts each
side's XI using only matches played BEFORE that date, then counts how many of the 11 actually
played. Two settings:

  history  no announced squad -- the team's recent regulars (what we have >24h out, before
           a fixture appears on ESPN)
  squad    a simulated announced squad: the actual XI plus the 5 most-selected recent players
           who did NOT play (real squads always contain the eventual XI plus 2-7 others)

    py scripts/predicted_xi_backtest.py              # all six formats, last 365 days
    py scripts/predicted_xi_backtest.py --formats t20 t20w --days 180
"""
import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.betting.eligibility import classify_eligibility  # noqa: E402
from src.features.predicted_xi import predict_xi, selection_shares  # noqa: E402

FORMATS = ("t20", "od", "hnd", "t20w", "odw", "hndw")


def backtest(fmt, days):
    path = PROJECT_ROOT / f"data/processed/{fmt}_match_metadata.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["date", "competition", "team_1", "team_2", "team_1_players", "team_2_players"])
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    df = df[df["date"].astype(str) >= cutoff]
    rows = []
    for r in df.itertuples(index=False):
        # Cricsheet stores the Hundred's competition as the bare code "hnd"
        comp = "The Hundred" if fmt in ("hnd", "hndw") else str(r.competition)
        if not classify_eligibility(fmt, comp, [str(r.team_1), str(r.team_2)]):
            continue
        date = str(r.date)[:10]
        for team, players in ((r.team_1, r.team_1_players), (r.team_2, r.team_2_players)):
            actual = [p.strip() for p in str(players or "").split(",") if p.strip()]
            if len(actual) < 11:
                continue
            actual_set = set(actual)
            hist = predict_xi(team, fmt, before=date)
            shares, n = selection_shares(team, fmt, before=date)
            extras = [p for p, _ in sorted(shares.items(), key=lambda kv: -kv[1]) if p not in actual_set][:5]
            squad = [{"id": None, "name": p, "position": None, "keeper": False} for p in actual + extras]
            sq = predict_xi(team, fmt, squad=squad, before=date, id_map={})
            rows.append({
                "team": team,
                "n_history": n,
                "history": len(actual_set & {p["key"] for p in hist["players"]}) if hist else None,
                "squad": len(actual_set & {p["key"] for p in sq["players"]}) if sq else None,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--days", type=int, default=365)
    args = ap.parse_args()
    print(f"Eligible matches in the last {args.days} days; sides with >=3 prior matches in the format.")
    print(f"{'fmt':<6}{'sides':>7}{'history /11':>13}{'>=10 right':>12}{'squad /11':>11}{'>=10 right':>12}")
    for fmt in args.formats:
        res = backtest(fmt, args.days)
        if res is None or res.empty:
            print(f"{fmt:<6}{'no data':>7}")
            continue
        res = res[res["n_history"] >= 3]
        h, s = res["history"].dropna(), res["squad"].dropna()
        print(f"{fmt:<6}{len(res):>7}{h.mean():>13.2f}{(h >= 10).mean():>12.0%}{s.mean():>11.2f}{(s >= 10).mean():>12.0%}")


if __name__ == "__main__":
    main()
