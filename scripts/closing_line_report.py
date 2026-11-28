"""
Model vs Betfair closing-line comparison (pre_game_odds_tracking_plan.md Phase 6).

Reads data/betting/odds_history.db (written by scripts/run_odds_recorder.py) and compares, for
every settled market, this project's closing pre-match probability against Betfair's closing
fair probability (back/lay midpoint, margin removed).

    py scripts/closing_line_report.py                    # all settled markets
    py scripts/closing_line_report.py --min-matched 5000 # ignore thin markets
    py scripts/closing_line_report.py --csv out.csv      # also dump the per-match rows

Sections
  1. Scoring       Brier + log-loss, model vs market, overall / per format / per month, and
                   the cumulative log-loss gap (model - market). The market close is the
                   benchmark: a gap trending DOWN over time is the model gaining ground.
  2. Disagreement  Bucketed by (model - market) at the close: does the outcome land where the
                   market said (market right) or where the model said (model right)?
  3. Line movement Open (first price within 48h) -> close: does Betfair move toward where the
                   model already was? Needs no results, so it's the fastest-accumulating signal.
  4. Paper-bet CLV Odds taken (bet_log.csv) vs Betfair fair closing odds for the same
                   selection. Persistent positive CLV is the most reliable early sign of real
                   edge -- far less noisy than P&L over a few hundred bets.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.betting.odds_recorder import DEFAULT_DB_PATH, OddsStore, log_loss  # noqa: E402

BET_LOG = PROJECT_ROOT / "data" / "betting" / "bet_log.csv"


def load_closing(min_matched: float, db_path: Path, max_close_lead: float) -> pd.DataFrame:
    store = OddsStore(db_path, read_only=True)
    try:
        df = pd.DataFrame(store.closing_lines())
    finally:
        store.close()
    if df.empty:
        return df
    df["market_start"] = pd.to_datetime(df["market_start"], utc=True)
    df = df[df["close_total_matched"].fillna(0) >= min_matched]
    stale = df["close_lead_min"] > max_close_lead
    if stale.any():
        print(f"Excluding {int(stale.sum())} market(s) whose last pre-off price was more than "
              f"{max_close_lead:.0f} min before the start (recorder wasn't running at the close).")
    return df[~stale]


def score_table(df: pd.DataFrame, by=None) -> pd.DataFrame:
    def agg(g):
        y = g["a_won"].astype(float)
        pm, pk = g["close_model_prob_a"], g["close_market_prob_a"]
        return pd.Series({
            "n": len(g),
            "brier_model": float(((pm - y) ** 2).mean()),
            "brier_market": float(((pk - y) ** 2).mean()),
            "logloss_model": float(np.mean([log_loss(p, int(t)) for p, t in zip(pm, y)])),
            "logloss_market": float(np.mean([log_loss(p, int(t)) for p, t in zip(pk, y)])),
            "mean_abs_gap": float((pm - pk).abs().mean()),
        })
    out = agg(df).to_frame("all").T if by is None else df.groupby(by).apply(agg, include_groups=False)
    return out.astype({"n": int})


def disagreement_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(gap=df["close_model_prob_a"] - df["close_market_prob_a"])
    # Orient every row so the gap is the model's view on the side it rates HIGHER than the
    # market -- otherwise +gap on A and -gap on B (the same disagreement) cancel out.
    flip = d["gap"] < 0
    d.loc[flip, "gap"] = -d.loc[flip, "gap"]
    d["market_p"] = np.where(flip, 1 - d["close_market_prob_a"], d["close_market_prob_a"])
    d["won"] = np.where(flip, 1 - d["a_won"], d["a_won"])
    d["bucket"] = pd.cut(d["gap"], [0, 0.02, 0.05, 0.10, 1.0], include_lowest=True)
    return d.groupby("bucket", observed=True).agg(
        n=("gap", "size"),
        model_says=("gap", "mean"),                      # model minus market, on the model's side
        outcome_says=("won", lambda s: float((s - d.loc[s.index, "market_p"]).mean())),
    )


def line_movement(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["open_market_prob_a", "close_market_prob_a", "close_model_prob_a"])
    d = d[d["open_ts"] < d["close_ts"]]
    if d.empty:
        return {}
    gap_open = d["close_model_prob_a"] - d["open_market_prob_a"]   # model view vs opening market
    move = d["close_market_prob_a"] - d["open_market_prob_a"]
    meaningful = (gap_open.abs() >= 0.02) & (move.abs() >= 0.005)
    toward = np.sign(move[meaningful]) == np.sign(gap_open[meaningful])
    # Share of the open-time disagreement the market closed by the off (1.0 = moved all the
    # way to the model, 0 = didn't move, negative = moved away).
    closed_frac = (move[meaningful] / gap_open[meaningful]).clip(-2, 2)
    return {
        "markets_with_open_and_close": int(len(d)),
        "with_meaningful_gap_and_move": int(meaningful.sum()),
        "moved_toward_model_pct": float(toward.mean() * 100) if meaningful.any() else math.nan,
        "median_share_of_gap_closed": float(closed_frac.median()) if meaningful.any() else math.nan,
    }


def bet_clv(closing: pd.DataFrame) -> pd.DataFrame:
    if not BET_LOG.exists() or closing.empty:
        return pd.DataFrame()
    bets = pd.read_csv(BET_LOG, dtype={"market_id": str})
    bets = bets.dropna(subset=["market_id", "selection_id"])
    if bets.empty:
        return pd.DataFrame()
    c = closing.set_index("market_id")
    rows = []
    for _, b in bets.iterrows():
        if b["market_id"] not in c.index:
            continue
        m = c.loc[b["market_id"]]
        p_a = m["close_market_prob_a"]
        if p_a is None or (isinstance(p_a, float) and math.isnan(p_a)):
            continue
        p_sel = p_a if int(b["selection_id"]) == int(m["runner_a_id"]) else 1 - p_a
        rows.append({
            "timestamp": b["timestamp"], "match": b["match_description"], "bet_on": b["bet_on"],
            "odds_taken": b["decimal_odds"], "close_fair_odds": 1 / p_sel,
            # CLV as expected return at closing fair prices: >0 means the bet beat the close.
            "clv": b["decimal_odds"] * p_sel - 1,
            "result": b["result"],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Model vs Betfair closing-line comparison.")
    parser.add_argument("--min-matched", type=float, default=0.0,
                        help="Skip markets with less than this matched (GBP) at the close")
    parser.add_argument("--csv", help="Write per-match closing rows to this CSV")
    parser.add_argument("--max-close-lead", type=float, default=30.0,
                        help="Drop markets whose closing snapshot was taken more than this many minutes before the start")
    parser.add_argument("--db", default=str(PROJECT_ROOT / DEFAULT_DB_PATH), help="Odds history DB path")
    args = parser.parse_args()

    df = load_closing(args.min_matched, Path(args.db), args.max_close_lead)
    if df.empty:
        print("No closing lines recorded yet -- run scripts/run_odds_recorder.py and wait for games to start.")
        return
    print(f"Closing lines recorded: {len(df)} markets "
          f"({(df['result_status'] == 'settled').sum()} settled, {df['result_status'].isna().sum()} awaiting result)")

    scored = df[(df["result_status"] == "settled")].dropna(subset=["close_model_prob_a", "close_market_prob_a", "a_won"])
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)

    print("\n== 1. Scoring (lower is better; market close is the benchmark) ==")
    if scored.empty:
        print("No settled, model-priced markets yet.")
    else:
        print(score_table(scored))
        print(score_table(scored, by="format"))
        scored = scored.sort_values("market_start")
        scored["month"] = scored["market_start"].dt.strftime("%Y-%m")
        print(score_table(scored, by="month"))
        gap = [log_loss(pm, int(y)) - log_loss(pk, int(y)) for pm, pk, y in
               zip(scored["close_model_prob_a"], scored["close_market_prob_a"], scored["a_won"])]
        cum = np.cumsum(gap)
        print(f"Cumulative log-loss gap (model - market) after {len(gap)} matches: {cum[-1]:+.3f} "
              f"(per match {cum[-1] / len(gap):+.4f}; negative = model better)")

        print("\n== 2. Disagreement at the close (model side) ==")
        print("model_says = how much higher the model rated the side; outcome_says = how much more")
        print("often that side actually won than the market implied. Market right -> ~0; model right -> ~model_says.")
        print(disagreement_table(scored))

    print("\n== 3. Line movement, open -> close (no results needed) ==")
    for k, v in line_movement(df).items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n== 4. Paper-bet closing line value ==")
    clv = bet_clv(df)
    if clv.empty:
        print("No logged bets matched to a recorded closing line yet.")
    else:
        print(f"  bets: {len(clv)}, mean CLV {clv['clv'].mean():+.2%}, beat the close {(clv['clv'] > 0).mean():.0%}")
        print(clv.tail(15).to_string(index=False))

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nPer-match rows written to {args.csv}")


if __name__ == "__main__":
    main()
