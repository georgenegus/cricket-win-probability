"""
Phase 3 of markdowns/betting/betfair_historical_research_plan.md: backtest the live team-news
strategy on every ELIGIBLE fixture since July 2021.

Replays exactly what the live bettor does (src/betting/match_time_scanner.py + ValueDetector):
  * decision at team news -- assumed DECISION_MIN minutes before the scheduled start (the toss
    time isn't in the data; --moments runs the sensitivity at other offsets);
  * prices: each runner's last traded price at that moment (both runners must have traded within
    FRESH_MIN minutes), overround removed for the "fair" probability;
  * model: Phase 1's point-in-time pre-match probability with both actual XIs, from the fold model
    that held the match out. Default `p_xi_live` = the live predictor's construction (competition
    code "t20s" etc.); `p_xi` = real competition code; `p_team` = team Elo only;
  * rule: back the side with edge = model - fair inside [min_edge, max_edge], quarter-Kelly of the
    bet's own book (men's / women's, £1,000 each), Kelly commission-adjusted, 5% commission off
    winnings; Betfair's settled winner; void / unsettled markets excluded.
Also records closing-line value (price taken / closing price of the same runner - 1) and a
one-tick-worse slippage variant.

Grid: min edge x max edge x Kelly fraction, chosen on matches before --split, reported on matches
from --split on, so the settings aren't fitted to the period they're judged on.

    py scripts/backtest_team_news.py
    py scripts/backtest_team_news.py --model p_team --split 2025-01-01

Writes data/processed/research/team_news_backtest.parquet (bets, live settings) and
outputs/research/team_news_backtest.md.
"""
import argparse
import itertools
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.betting.bet_tracker import BetTracker  # noqa: E402
from src.betting.value_detector import ValueDetector  # noqa: E402

DB = ROOT / "data/processed/betfair_odds.db"
MATCHES = ROOT / "data/processed/research/model_vs_market.parquet"
OUT_BETS = ROOT / "data/processed/research/team_news_backtest.parquet"
OUT_REPORT = ROOT / "outputs/research/team_news_backtest.md"
FRESH_MIN = 30
COMMISSION = 0.05
START_BANK = 1000.0
LIVE = {"min_edge": 0.03, "max_edge": 0.10, "kelly": 0.25}
RNG = np.random.default_rng(20261119)


# ------------------------------------------------------------------ prices
def runner_prices(market_ids, moments):
    """Per market: each runner's last traded price at each moment (minutes before the start),
    its age, and the closing price (last pre-off trade)."""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in market_ids])
    mk = pd.read_sql("SELECT m.market_id, m.inplay_ts, m.market_time FROM markets m JOIN wanted USING (market_id)", con)
    ticks = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                        "WHERE t.inplay = 0 AND t.ltp > 1.0", con)
    con.close()
    sched = pd.to_datetime(mk["market_time"], utc=True, errors="coerce").astype("int64") // 10**6
    mk["start_ts"] = mk["inplay_ts"].astype("Float64").fillna(sched).astype("int64")
    starts = mk.set_index("market_id")["start_ts"]
    ticks = ticks.sort_values("ts")
    ticks["start_ts"] = ticks["market_id"].map(starts)
    out = pd.DataFrame(index=starts.index)
    for minutes in list(moments) + [0]:
        cut = ticks["start_ts"] - minutes * 60000
        last = ticks[ticks["ts"] <= cut].groupby(["market_id", "runner"]).last()[["ts", "ltp"]].unstack("runner")
        tag = "close" if minutes == 0 else f"t{minutes}"
        for r in (0, 1):
            out[f"{tag}_odds_{r}"] = last.get(("ltp", r))
        newest = pd.concat([last.get(("ts", 0)), last.get(("ts", 1))], axis=1).max(axis=1)
        out[f"{tag}_age_min"] = (starts.reindex(newest.index) - minutes * 60000 - newest) / 60000.0
    return out.reset_index().rename(columns={"index": "market_id"})


def one_tick_worse(odds):
    """The next lower price on Betfair's ladder (worse for a backer)."""
    ladder = [(2, 0.01), (3, 0.02), (4, 0.05), (6, 0.1), (10, 0.2), (20, 0.5), (30, 1), (50, 2), (100, 5), (1000, 10)]
    for upper, step in ladder:
        if odds <= upper:
            return max(1.01, round(odds - step, 2))
    return odds


# ------------------------------------------------------------------ simulation
def decisions(df, moment, model_col, min_edge, max_edge, kelly, slippage=False):
    """One row per eligible match with a fresh price: the decision the live rule would make."""
    tag = f"t{moment}"
    d = df[df[f"{tag}_age_min"].le(FRESH_MIN) & df[f"{tag}_odds_0"].notna() & df[f"{tag}_odds_1"].notna()
           & df[model_col].notna() & df["y"].notna()].copy()
    vd = ValueDetector(min_edge=min_edge, kelly_fraction=kelly, commission=COMMISSION, max_edge=max_edge)
    rows = []
    for r in d.itertuples(index=False):
        # Runner order -> Cricsheet team_1 / team_2 (team_1_runner says which runner is team_1).
        o1 = getattr(r, f"{tag}_odds_{r.team_1_runner}")
        o2 = getattr(r, f"{tag}_odds_{1 - r.team_1_runner}")
        p1 = float(getattr(r, model_col))
        a = vd.analyze_match("t1", "t2", p1, 1.0 - p1, o1, o2)
        side = None
        if a["is_value_a"] or a["is_value_b"]:
            side = 1 if (a["is_value_a"] and (not a["is_value_b"] or a["edge_a"] >= a["edge_b"])) else 2
        if side is None:
            continue
        odds = o1 if side == 1 else o2
        close_runner = r.team_1_runner if side == 1 else 1 - r.team_1_runner
        close = getattr(r, f"close_odds_{close_runner}")
        fill = one_tick_worse(odds) if slippage else odds
        rows.append({
            "format": r.format, "match_id": r.match_id, "date": r.date, "start_ts": r.start_ts,
            "book": BetTracker.book_of(r.format), "competition": r.competition,
            "side": side, "team": r.team_1 if side == 1 else r.team_2, "odds": fill,
            "model_p": p1 if side == 1 else 1 - p1, "fair_p": a["fair_prob_a"] if side == 1 else a["fair_prob_b"],
            "edge": a["edge_a"] if side == 1 else a["edge_b"],
            "stake_pct": vd.kelly_stake(p1 if side == 1 else 1 - p1, fill),
            "won": float(r.y == 1.0) if side == 1 else float(r.y == 0.0),
            "close_odds": close, "clv": (fill / close - 1.0) if close and close > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def settle(bets):
    """Chronological Kelly staking per book (bankroll updated as each bet settles)."""
    if bets.empty:
        return bets
    bets = bets.sort_values("start_ts").copy()
    bank = {"men": START_BANK, "women": START_BANK}
    stakes, pnls, banks = [], [], []
    for r in bets.itertuples(index=False):
        stake = round(max(bank[r.book], 0.0) * r.stake_pct, 2)
        pnl = stake * (r.odds - 1) * (1 - COMMISSION) if r.won else -stake
        bank[r.book] += pnl
        stakes.append(stake)
        pnls.append(pnl)
        banks.append(bank[r.book])
    bets["stake"], bets["pnl"], bets["bankroll_after"] = stakes, pnls, banks
    bets["flat_pnl"] = np.where(bets["won"] == 1, 10 * (bets["odds"] - 1) * (1 - COMMISSION), -10.0)
    return bets


def summary(bets):
    if bets.empty:
        return {"bets": 0}
    n = len(bets)
    flat = bets["flat_pnl"].values / 10.0                # flat ROI per unit stake
    clv = bets["clv"].dropna().values
    boot = lambda x: (np.percentile([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(1000)], [2.5, 97.5])
                      if len(x) > 5 else (np.nan, np.nan))
    curve = bets.groupby("book")["bankroll_after"]
    max_dd = max(float((g.cummax() - g).max() / g.cummax().max()) for _, g in curve) if n else 0.0
    return {
        "bets": n, "win_rate": float(bets["won"].mean()), "avg_odds": float(bets["odds"].mean()),
        "avg_edge": float(bets["edge"].mean()), "staked": float(bets["stake"].sum()), "pnl": float(bets["pnl"].sum()),
        "kelly_roi": float(bets["pnl"].sum() / bets["stake"].sum()) if bets["stake"].sum() else np.nan,
        "flat_roi": float(flat.mean()), "flat_roi_ci": tuple(boot(flat)),
        "clv": float(clv.mean()) if len(clv) else np.nan, "clv_ci": tuple(boot(clv)) if len(clv) else (np.nan, np.nan),
        "beat_close": float((clv > 0).mean()) if len(clv) else np.nan, "max_drawdown": max_dd,
        "end_bank": {b: float(g.iloc[-1]) for b, g in curve},
    }


def row(label, s):
    if not s.get("bets"):
        return f"| {label} | 0 | – | – | – | – | – | – | – |"
    return (f"| {label} | {s['bets']} | {s['win_rate']:.1%} | {s['avg_edge']:+.1%} | {s['flat_roi']:+.1%} "
            f"[{s['flat_roi_ci'][0]:+.1%}, {s['flat_roi_ci'][1]:+.1%}] | {s['kelly_roi']:+.1%} | "
            f"{s['clv']:+.2%} [{s['clv_ci'][0]:+.2%}, {s['clv_ci'][1]:+.2%}] | {s['beat_close']:.0%} | "
            + ", ".join(f"{b} £{v:,.0f}" for b, v in s["end_bank"].items()) + " |")


HEADER = ["| Run | Bets | Won | Avg edge | Flat ROI [95% CI] | Kelly ROI | CLV [95% CI] | Beat close | End bankroll |",
          "|---|---:|---:|---:|---|---:|---|---:|---|"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="p_xi_live", choices=["p_xi_live", "p_xi", "p_team", "p_team_live"])
    ap.add_argument("--split", default="2025-01-01")
    ap.add_argument("--moments", nargs="+", type=int, default=[30, 15, 45])
    args = ap.parse_args()

    m = pd.read_parquet(MATCHES)
    m = m[m["eligible"]].copy()
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql("SELECT format, match_id, market_id, team_1_runner FROM links", con)
    con.close()
    m = m.drop(columns=[c for c in ("market_id",) if c in m]).merge(links, on=["format", "match_id"], how="inner")
    prices = runner_prices(m["market_id"].unique().tolist(), args.moments)
    m = m.merge(prices, on="market_id", how="left")
    starts = pd.to_datetime(m["date"]).astype("int64") // 10**6
    m["start_ts"] = starts
    train, test = m[m["date"] < args.split], m[m["date"] >= args.split]

    lines = ["# Team-News Strategy Backtest (Phase 3)", "",
             f"> Generated by `scripts/backtest_team_news.py`. Eligible fixtures since 2021-07 linked to Betfair; model `{args.model}` "
             f"(Phase 1, held-out fold models); decision {args.moments[0]} min before the start; prices = last traded (fresh within {FRESH_MIN} min); "
             f"5% commission; separate men's / women's £{START_BANK:,.0f} books. Train < {args.split} <= test.", "",
             "Flat ROI = return per £1 at a flat stake (selection quality, with a bootstrap 95% interval). Kelly ROI = return on the live staking. "
             "CLV = price taken / closing price - 1 (positive = beat the close).", ""]

    # 1. Live settings
    lines += ["## Live settings (3–10% edge, quarter-Kelly)", ""] + HEADER
    live_all = settle(decisions(m, args.moments[0], args.model, **LIVE))
    for label, part in (("all 2021-07 →", m), (f"train (< {args.split})", train), (f"test (≥ {args.split})", test)):
        lines.append(row(label, summary(settle(decisions(part, args.moments[0], args.model, **LIVE)))))
    lines.append(row("all, one tick worse", summary(settle(decisions(m, args.moments[0], args.model, slippage=True, **LIVE)))))
    for mo in args.moments[1:]:
        lines.append(row(f"all, decision {mo} min out", summary(settle(decisions(m, mo, args.model, **LIVE)))))
    for alt in ("p_xi", "p_team"):
        if alt != args.model:
            lines.append(row(f"all, model {alt}", summary(settle(decisions(m, args.moments[0], alt, **LIVE)))))
    OUT_BETS.parent.mkdir(parents=True, exist_ok=True)
    live_all.to_parquet(OUT_BETS, index=False)

    # 2. Breakdown of the live-settings bets
    lines += ["", "## Live settings by format, book and season", "", "| Group | Bets | Won | Flat ROI | CLV | Kelly P&L |", "|---|---:|---:|---:|---:|---:|"]
    if not live_all.empty:
        live_all["season"] = live_all["date"].str[:4]
        for col in ("format", "book", "season"):
            for key, g in live_all.groupby(col):
                lines.append(f"| {col} = {key} | {len(g)} | {g['won'].mean():.0%} | {(g['flat_pnl'] / 10).mean():+.1%} | "
                             f"{g['clv'].mean():+.2%} | £{g['pnl'].sum():+,.0f} |")

    # 3. Grid: choose on train, judge on test
    grid = []
    for mn, mx, k in itertools.product([0.01, 0.02, 0.03, 0.04, 0.05], [0.06, 0.08, 0.10, 0.15, None], [0.1, 0.25, 0.5]):
        if mx is not None and mx <= mn:
            continue
        s_tr = summary(settle(decisions(train, args.moments[0], args.model, mn, mx, k)))
        if s_tr.get("bets", 0) < 50:
            continue
        grid.append((mn, mx, k, s_tr))
    grid.sort(key=lambda g: g[3]["flat_roi"], reverse=True)
    lines += ["", "## Grid: best settings on train, judged on test", "",
              "| Min edge | Max edge | Kelly | Train bets | Train flat ROI | Train CLV | Test bets | Test flat ROI [95% CI] | Test CLV | Test Kelly ROI |",
              "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for mn, mx, k, s_tr in grid[:8]:
        s_te = summary(settle(decisions(test, args.moments[0], args.model, mn, mx, k)))
        te = (f"{s_te['bets']} | {s_te['flat_roi']:+.1%} [{s_te['flat_roi_ci'][0]:+.1%}, {s_te['flat_roi_ci'][1]:+.1%}] | "
              f"{s_te['clv']:+.2%} | {s_te['kelly_roi']:+.1%}") if s_te.get("bets") else "0 | – | – | –"
        lines.append(f"| {mn:.0%} | {'none' if mx is None else f'{mx:.0%}'} | {k} | {s_tr['bets']} | {s_tr['flat_roi']:+.1%} | "
                     f"{s_tr['clv']:+.2%} | {te} |")
    lines += ["", f"Grid: {len(grid)} settings with at least 50 training bets, ranked by training flat ROI.", ""]

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the report uses → / ≥, which cp1252 can't print
    print("\n".join(lines))


if __name__ == "__main__":
    main()
