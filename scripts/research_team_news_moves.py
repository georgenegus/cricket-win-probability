"""
Phase 4 of markdowns/betting/betfair_historical_research_plan.md: how the market moves at team
news, and whether the model's reaction to the XIs anticipates it.

For every match linked to Betfair and scored in Phase 1 (via Phase 2's per-match file), build
the implied probability of Cricsheet's team_1 minute by minute from 90 minutes before the start
(each runner's last traded price, carried forward; BASIC data updates about once a minute, so
nothing finer than a minute is measurable), then measure:

  * the move from T-60 to T-5 (and to the close), and the share of matches moving >= 3 points;
  * the largest one-minute jump in T-90..T-0 and the minute it happens (team news ~ the toss);
  * how many minutes 80% of the T-60 -> T-5 move takes (moves >= 3 points);
  * direction tests:
      A. does the model's own XI adjustment (p_xi - p_team) predict the move?
      B. does the market move TOWARD the model (move vs p_model - market at T-60)? A positive
         slope means part of the model's disagreement is information the market prices in late,
         which would make speed (betting before the move completes) an edge.

    py scripts/research_team_news_moves.py

Writes data/processed/research/team_news_moves.parquet and outputs/research/team_news_moves.md.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/processed/betfair_odds.db"
MATCHES = ROOT / "data/processed/research/model_vs_market.parquet"
OUT_PARQUET = ROOT / "data/processed/research/team_news_moves.parquet"
OUT_REPORT = ROOT / "outputs/research/team_news_moves.md"
MINUTES = np.arange(-90, 1)       # minute grid relative to the start
BIG_MOVE = 0.03
RNG = np.random.default_rng(20261119)


def minute_paths(market_ids):
    """market_id x minute -> P(runner 0 wins), from last traded prices carried forward."""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in market_ids])
    mk = pd.read_sql("SELECT market_id, inplay_ts FROM markets JOIN wanted USING (market_id) WHERE inplay_ts IS NOT NULL", con)
    ticks = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                        "WHERE t.inplay = 0 AND t.ltp > 1.0", con)
    con.close()
    start = mk.set_index("market_id")["inplay_ts"].astype("int64")
    ticks = ticks[ticks["market_id"].isin(start.index)]
    grid = pd.DataFrame([(m, int(mn)) for m in start.index for mn in MINUTES], columns=["market_id", "minute"])
    grid["ts"] = grid["market_id"].map(start) + grid["minute"] * 60000
    grid = grid.sort_values("ts")
    for r in (0, 1):
        tr = ticks[ticks["runner"] == r][["market_id", "ts", "ltp"]].sort_values("ts")
        grid = pd.merge_asof(grid, tr.rename(columns={"ltp": f"ltp_{r}"}), on="ts", by="market_id", direction="backward")
    grid["p0"] = (1 / grid["ltp_0"]) / (1 / grid["ltp_0"] + 1 / grid["ltp_1"])
    return grid.pivot(index="market_id", columns="minute", values="p0")


def boot_slope(x, y, reps=1000):
    n = len(x)
    slopes = []
    for _ in range(reps):
        i = RNG.integers(0, n, n)
        if np.var(x[i]) > 0:
            slopes.append(np.polyfit(x[i], y[i], 1)[0])
    return float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    m = pd.read_parquet(MATCHES)
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql("SELECT format, match_id, team_1_runner FROM links", con)
    con.close()
    m = m.merge(links, on=["format", "match_id"], how="inner")
    paths0 = minute_paths(m["market_id"].unique().tolist())

    rows = []
    for r in m.itertuples(index=False):
        if r.market_id not in paths0.index:
            continue
        p = paths0.loc[r.market_id]
        p = p if r.team_1_runner == 0 else 1 - p          # P(team_1 wins) by minute
        if p[[-60, -5, 0]].isna().any():
            continue
        jumps = p.diff().abs()
        big_min = int(jumps.idxmax()) if jumps.notna().any() else None
        move = float(p[-5] - p[-60])
        t80 = None
        if abs(move) >= BIG_MOVE:
            reached = (p.loc[-60:-5] - p[-60]) * np.sign(move) >= 0.8 * abs(move)
            t80 = int(reached.idxmax()) + 60 if reached.any() else None   # minutes after T-60
        rows.append({
            "format": r.format, "match_id": r.match_id, "date": r.date, "eligible": r.eligible,
            "p_t60": float(p[-60]), "p_t30": float(p[-30]), "p_t5": float(p[-5]), "p_close": float(p[0]),
            "move_60_5": move, "move_60_close": float(p[0] - p[-60]),
            "big_jump": float(jumps.max()), "big_jump_minute": big_min, "t80_minutes": t80,
            "p_team": r.p_team, "p_xi": r.p_xi, "y": r.y,
        })
    d = pd.DataFrame(rows)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT_PARQUET, index=False)

    lines = ["# Market Moves at Team News (Phase 4)", "",
             "> Generated by `scripts/research_team_news_moves.py`. Linked matches since 2021-07 with prices at T-60, T-5 and the close; "
             "implied P(team_1) minute by minute (BASIC data updates about once a minute, so moves inside a minute aren't measurable).", "",
             "## Size and timing of the pre-start move", "",
             "| Subset | Matches | Median abs move T-60 to T-5 | Moves >= 3 pts | Median biggest 1-min jump | Biggest jump in T-40..T-20 | Median minutes to 80% of a >= 3-pt move |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, g in (("all linked", d), ("eligible", d[d["eligible"]])):
        win = g["big_jump_minute"].between(-40, -20).mean()
        lines.append(f"| {label} | {len(g)} | {g['move_60_5'].abs().median():.3f} | {(g['move_60_5'].abs() >= BIG_MOVE).mean():.0%} | "
                     f"{g['big_jump'].median():.3f} | {win:.0%} | {g['t80_minutes'].median():.0f} |")
    hist = d[d["eligible"]]["big_jump_minute"].dropna().astype(int)
    buckets = pd.cut(hist, [-91, -60, -45, -35, -25, -15, -5, 0]).value_counts().sort_index()
    lines += ["", "Minute of the biggest one-minute jump (eligible): " +
              ", ".join(f"{iv.left + 1}..{iv.right}: {n}" for iv, n in buckets.items()), "",
              "## Does the market move the model's way?", "",
              "Slope = change in market probability per unit of the signal (bootstrap 95% CI). Sign agreement = share of matches with |signal| >= 3 pts where the market moved the same way.", "",
              "| Subset | Test | n | Slope [95% CI] | Correlation | Sign agreement |", "|---|---|---:|---|---:|---:|"]
    for label, g in (("all linked", d), ("eligible", d[d["eligible"]])):
        for test, sig, target in (("A: XI adjustment (p_xi - p_team) vs move T-60->close", g["p_xi"] - g["p_team"], g["move_60_close"]),
                                  ("B: model p_xi - market T-60 vs move T-60->close", g["p_xi"] - g["p_t60"], g["move_60_close"]),
                                  ("B: model p_team - market T-60 vs move T-60->close", g["p_team"] - g["p_t60"], g["move_60_close"])):
            ok = sig.notna() & target.notna()
            x, y = sig[ok].values, target[ok].values
            if len(x) < 30:
                continue
            slope = float(np.polyfit(x, y, 1)[0])
            ci = boot_slope(x, y)
            strong = np.abs(x) >= BIG_MOVE
            agree = float((np.sign(x[strong]) == np.sign(y[strong])).mean()) if strong.sum() else np.nan
            lines.append(f"| {label} | {test} | {len(x)} | {slope:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                         f"{np.corrcoef(x, y)[0, 1]:+.3f} | {agree:.0%} (n={int(strong.sum())}) |")
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
