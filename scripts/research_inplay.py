"""
Phase 5 of markdowns/betting/betfair_historical_research_plan.md: the ball-by-ball model vs the
Betfair in-play market, during the chase.

Per linked match (since 2021-07, Betfair winner known):
  1. model: out-of-fold P(chasing side wins) after every chase delivery
     (build_replay_states -> XGBWinProbabilityModel.predict_batch, held-out fold per match);
  2. market: P(chasing side wins) from last traded prices, ~1 update a minute in-play;
  3. alignment: each delivery placed on the clock by src/analysis/inplay_alignment.py
     (wicket anchoring);
  4. at every market minute in the chase (price between 2% and 98%), compare with the model's
     latest delivery at that minute (lag 0), and one / two minutes earlier (lag 1, 2: the model
     then only knows balls the market has already seen, so timing error can't fake a lead).

Tests (bootstrap intervals resample whole matches):
  * accuracy: Brier of model vs market by phase of the chase; blend weight on the model;
  * lead-lag: does the market's NEXT one-minute move go toward the model
    (next move vs model - market)? A positive slope at lag >= 1 is what an in-play edge needs.

    py scripts/research_inplay.py --formats t20 t20w

Writes data/processed/research/inplay_aligned.parquet and outputs/research/inplay.md.
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.inplay_alignment import align_chase, decided_ts  # noqa: E402
from src.betting.eligibility import classify_cricsheet_eligibility  # noqa: E402
from src.data_processing.format_spec import spec  # noqa: E402

DB = ROOT / "data/processed/betfair_odds.db"
OUT_PARQUET = ROOT / "data/processed/research/inplay_aligned.parquet"
OUT_REPORT = ROOT / "outputs/research/inplay.md"
BREAK_MIN = {"t20": 20, "t20w": 20, "hnd": 15, "hndw": 15, "od": 45, "odw": 40}
LAGS = (0, 1, 2)
EPS = 1e-4
RNG = np.random.default_rng(20261119)


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic(X, y, iters=40):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(len(beta)), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def process_format(fmt, since):
    from src.analysis.batter_wpa import build_replay_states
    from src.data_processing.load_data import CricketDataLoader
    from src.models.xgb_win_probability import XGBWinProbabilityModel

    t0 = time.time()
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql(
        "SELECT l.match_id, l.market_id, l.team_1_runner, m.inplay_ts, m.last_ts, m.winner FROM links l "
        "JOIN markets m USING (market_id) WHERE l.format = ? AND l.match_date >= ? "
        "AND m.inplay_ts IS NOT NULL AND m.winner IS NOT NULL", con, params=[fmt, since])
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in links["market_id"].unique()])
    ticks = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                        "WHERE t.inplay = 1 AND t.ltp > 1.0 ORDER BY t.market_id, t.ts", con)
    con.close()
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "competition", "team_1", "team_2"])
    meta["match_id"] = meta["match_id"].astype(str)
    links = links.merge(meta, on="match_id", how="inner")
    links["eligible"] = [classify_cricsheet_eligibility(fmt, c, [a, b]) is not None
                         for c, a, b in zip(links["competition"], links["team_1"], links["team_2"])]

    deliveries = CricketDataLoader(str(ROOT / "data/raw"), format_type=fmt).load_all()
    deliveries = deliveries[deliveries["match_id"].astype(str).isin(set(links["match_id"]))]
    counts = deliveries.groupby([deliveries["match_id"].astype(str), "innings"]).size().unstack(fill_value=0)
    states = build_replay_states(deliveries, fmt)
    del deliveries
    chase = states[states["innings"] == 2].copy()
    del states
    chase["match_id"] = chase["match_id"].astype(str)
    model = XGBWinProbabilityModel(format_type=fmt)
    model.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_xgb_models.pkl"))
    chase["p_model"] = model.predict_batch(chase)
    del model
    total_balls = float(spec(fmt)["total_balls"])
    print(f"[{fmt}] {chase['match_id'].nunique():,} chases scored ({time.time() - t0:.0f}s)", flush=True)

    ticks_by_market = {m: g for m, g in ticks.groupby("market_id", sort=False)}
    chase_by_match = {m: g for m, g in chase.groupby("match_id", sort=False)}
    obs, align_stats = [], []
    for r in links.itertuples(index=False):
        c = chase_by_match.get(r.match_id)
        t = ticks_by_market.get(r.market_id)
        if c is None or t is None or len(c) < 12 or len(t) < 10 or r.match_id not in counts.index:
            continue
        chaser = str(c["batting_team"].iloc[0])
        if chaser not in (r.team_1, r.team_2):
            continue
        chase_runner = r.team_1_runner if chaser == r.team_1 else 1 - r.team_1_runner
        y = float(r.winner == chase_runner)
        # Market P(chasing side) per update, carrying each runner's last price forward.
        wide = t.pivot_table(index="ts", columns="runner", values="ltp", aggfunc="last").sort_index().ffill().dropna()
        if wide.shape[1] < 2 or len(wide) < 10:
            continue
        ts = wide.index.values.astype(float)
        p0 = (1 / wide[0]) / (1 / wide[0] + 1 / wide[1])
        p_ch = (p0 if chase_runner == 0 else 1 - p0).values
        end = decided_ts(ts, p_ch, float(r.last_ts))
        n1, n2 = int(counts.loc[r.match_id].get(1, 0)), int(counts.loc[r.match_id].get(2, 0))
        if not n1 or not n2:
            continue
        brk = BREAK_MIN.get(fmt, 20)
        playing = max((end - r.inplay_ts) / 60000.0 - brk, 1.0)
        start = r.inplay_ts + (playing * n1 / (n1 + n2) + brk) * 60000
        pm = c["p_model"].values
        times, anchors, n_w = align_chase(pm, c["wicket"].fillna(0).astype(int).values, start, end, ts, p_ch)
        align_stats.append((r.match_id, n_w, len(anchors)))
        frac = (c["balls_faced"].values / total_balls)
        win = (ts >= start + 60000) & (ts < end) & (p_ch > 0.02) & (p_ch < 0.98)
        for j in np.flatnonzero(win):
            nxt = p_ch[j + 1] - p_ch[j] if j + 1 < len(ts) and ts[j + 1] - ts[j] <= 150000 else np.nan
            for lag in LAGS:
                k = np.searchsorted(times, ts[j] - lag * 60000, side="right") - 1
                if k < 0:
                    continue
                obs.append((fmt, r.match_id, bool(r.eligible), lag, float(p_ch[j]), float(pm[k]),
                            float(nxt), y, float(frac[k]), int(k)))
    # ball_idx = k: position of the model state used (the lagged delivery) within the match's chase frame
    # (build_replay_states, innings 2, in order), so ball-level features can be joined on (match_id, ball_idx).
    o = pd.DataFrame(obs, columns=["format", "match_id", "eligible", "lag", "p_mkt", "p_model", "next_move", "y", "frac",
                                   "ball_idx"])
    a = pd.DataFrame(align_stats, columns=["match_id", "wickets", "anchored"])
    print(f"[{fmt}] {o['match_id'].nunique():,} matches aligned, {len(o):,} observations ({time.time() - t0:.0f}s)", flush=True)
    return o, a


def phase_of(frac):
    return np.where(frac <= 0.3, "powerplay", np.where(frac > 0.75, "death", "middle"))


def match_boot(df, stat, reps=300):
    groups = [g for _, g in df.groupby("match_id", sort=False)]
    vals = []
    for _ in range(reps):
        pick = RNG.integers(0, len(groups), len(groups))
        vals.append(stat(pd.concat([groups[i] for i in pick], ignore_index=True)))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def accuracy_rows(o, label, lag=0, phases=("powerplay", "middle", "death")):
    rows = []
    d0 = o[o["lag"] == lag].copy()
    d0["phase"] = phase_of(d0["frac"].values)
    for phase, g in [("all", d0)] + [(p, d0[d0["phase"] == p]) for p in phases]:
        if g["match_id"].nunique() < 30:
            continue
        diff = lambda x: float(((x["p_model"] - x["y"]) ** 2 - (x["p_mkt"] - x["y"]) ** 2).mean())

        def bx(x):
            X = np.column_stack([np.ones(len(x)), logit(x["p_mkt"]), logit(x["p_model"])])
            return fit_logistic(X, x["y"].values)[2]
        ci_d, ci_b = match_boot(g, diff), match_boot(g, bx, reps=150)
        rows.append(f"| {label} | {phase} | {g['match_id'].nunique()} | {len(g):,} | "
                    f"{((g['p_model'] - g['y']) ** 2).mean():.4f} | {((g['p_mkt'] - g['y']) ** 2).mean():.4f} | "
                    f"{diff(g):+.4f} [{ci_d[0]:+.4f}, {ci_d[1]:+.4f}] | {bx(g):+.2f} [{ci_b[0]:+.2f}, {ci_b[1]:+.2f}] |")
    return rows


def leadlag_rows(o, label):
    rows = []
    for lag in LAGS:
        g = o[(o["lag"] == lag) & o["next_move"].notna()]
        if g["match_id"].nunique() < 30:
            continue
        slope = lambda x: float(np.polyfit(x["p_model"] - x["p_mkt"], x["next_move"], 1)[0])
        ci = match_boot(g, slope)
        gap = g["p_model"] - g["p_mkt"]
        strong = gap.abs() >= 0.05
        agree = float((np.sign(gap[strong]) == np.sign(g.loc[strong, "next_move"])).mean())
        moving = strong & (g["next_move"].abs() >= 0.005)
        agree_moving = float((np.sign(gap[moving]) == np.sign(g.loc[moving, "next_move"])).mean())
        rows.append(f"| {label} | {lag} min | {g['match_id'].nunique()} | {len(g):,} | {slope(g):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                    f"{agree:.0%} (n={int(strong.sum()):,}) | {agree_moving:.0%} (n={int(moving.sum()):,}) |")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="+", default=["t20", "t20w"])
    ap.add_argument("--since", default="2021-07-01")
    ap.add_argument("--out", default=str(OUT_PARQUET), help="aligned-data parquet to write")
    ap.add_argument("--no-report", action="store_true", help="write the parquet only; skip outputs/research/inplay.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    all_obs, all_align = [], []
    for fmt in args.formats:
        o, a = process_format(fmt, args.since)
        all_obs.append(o)
        a["format"] = fmt
        all_align.append(a)
    o = pd.concat(all_obs, ignore_index=True)
    a = pd.concat(all_align, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    o.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(o):,} rows)", flush=True)
    if args.no_report:
        return

    lines = ["# In-Play: Model vs Market (Phase 5)", "",
             "> Generated by `scripts/research_inplay.py`. Chases of matches since 2021-07 linked to Betfair; model = out-of-fold "
             "ball-by-ball P(chasing side wins); market = last traded prices, ~1 update a minute; deliveries placed on the clock by "
             "wicket anchoring (`src/analysis/inplay_alignment.py`). Observations = market minutes with a price between 2% and 98%. "
             "Bootstrap intervals resample whole matches.", "",
             "## Alignment", "",
             "| Format | Matches | Wickets in chase (before the decision) | Anchored to a market drop |", "|---|---:|---:|---:|"]
    for fmt, g in a.groupby("format"):
        lines.append(f"| {fmt} | {len(g):,} | {int(g['wickets'].sum()):,} | {g['anchored'].sum() / max(g['wickets'].sum(), 1):.0%} |")
    lines += ["", "## Accuracy against the result (lag 0)", "",
              "Diff = model Brier minus market Brier (negative = model better). b_model = weight on the model in "
              "logit P = a + b_m logit(market) + b_x logit(model).", "",
              "| Subset | Phase | Matches | Minutes | Brier model | Brier market | Diff [95% CI] | b_model [95% CI] |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for fmt in args.formats:
        for subset, mask in (("all", o["format"] == fmt), ("eligible", (o["format"] == fmt) & o["eligible"])):
            lines += accuracy_rows(o[mask], f"{fmt} {subset}")
    lines += ["", "## Accuracy with the model one minute behind (lag 1: no timing look-ahead)", "",
              "| Subset | Phase | Matches | Minutes | Brier model | Brier market | Diff [95% CI] | b_model [95% CI] |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for fmt in args.formats:
        for subset, mask in (("all", o["format"] == fmt), ("eligible", (o["format"] == fmt) & o["eligible"])):
            lines += accuracy_rows(o[mask], f"{fmt} {subset}", lag=1, phases=())
    lines += ["", "## Lead-lag: does the market's next move go toward the model?", "",
              "Slope = next one-minute market move per unit of (model - market). Lag = how many minutes older the model's "
              "information is than the market price it is compared with (lag >= 1 rules out timing artefacts). "
              "Same direction = share of minutes with |model - market| >= 5 pts where the next move went the model's way "
              "(all minutes / minutes where the market moved >= 0.5 pts).", "",
              "| Subset | Lag | Matches | Minutes | Slope [95% CI] | Same direction | Same direction, market moved |",
              "|---|---|---:|---:|---|---:|---:|"]
    for fmt in args.formats:
        for subset, mask in (("all", o["format"] == fmt), ("eligible", (o["format"] == fmt) & o["eligible"])):
            lines += leadlag_rows(o[mask], f"{fmt} {subset}")
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
