"""
Phase 5 of markdowns/win_predictor/first_innings_win_predictor_plan.md: does the first-innings
win predictor add information to Betfair's in-play price -- the first-innings repeat of the
chase research (scripts/research_inplay.py, betfair_historical_research_plan.md Phases 5/5b).

Per linked match since 2021-07:
  * model: Phase 3's OUT-OF-FOLD P(side batting first wins) at every first-innings state
    (data/processed/research/fi_frame_{fmt}.parquet + {fmt}_first_innings_win.pkl);
  * market: P(side batting first wins) from last traded prices (~1 update a minute);
  * clock: the first innings runs from the off to the estimated break; deliveries are placed by
    wicket anchoring (align_innings = align_chase on the batting side's probabilities);
  * every market minute in the innings (price 2-98%) is compared with the model's latest ball
    at that minute, and one / two minutes earlier (lag 1, 2: no timing look-ahead).

Tests (bootstrap intervals resample whole matches):
  1. accuracy: Brier model vs market by phase; blend weight on the model (lag 0 and 1);
  2. OUT OF SAMPLE: blend fitted before 2025, judged on 2025+ (lag 1 and 2), by phase;
  3. lead-lag: does the market's next move go toward the model?
  4. trading with costs (only meaningful if 2 holds): EV >= 5% at a price 2 ticks worse,
     5% commission, 1 bet a match, out of sample, lag 1 and 2.

Decision rule (plan): go to Phase 8 only if the out-of-sample blend gain's 95% CI excludes zero
for men's T20 AND the trading simulation at 2 ticks and a 2-minute lag stays positive.

    py scripts/research_inplay_first_innings.py --formats t20 t20w

Writes data/processed/research/inplay_first_innings_aligned.parquet and
outputs/research/inplay_first_innings.md.
"""
import argparse
import contextlib
import io
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import (BREAK_MIN, LAGS, accuracy_rows, fit_logistic, leadlag_rows, logit,  # noqa: E402
                             match_boot, phase_of)
from simulate_inplay_trading import roi_ci, simulate  # noqa: E402
from src.analysis.inplay_alignment import align_innings, decided_ts  # noqa: E402
from src.betting.eligibility import classify_cricsheet_eligibility  # noqa: E402
from src.data_processing.format_spec import spec  # noqa: E402

DB = ROOT / "data/processed/betfair_odds.db"
RESEARCH = ROOT / "data/processed/research"
OUT_PARQUET = RESEARCH / "inplay_first_innings_aligned.parquet"
OUT_REPORT = ROOT / "outputs/research/inplay_first_innings.md"
SPLIT = "2025-01-01"


def process_format(fmt, since):
    from src.models.first_innings_win_model import FirstInningsWinModel

    frame = pd.read_parquet(RESEARCH / f"fi_frame_{fmt}.parquet")
    model = FirstInningsWinModel(format_type=fmt)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_first_innings_win.pkl"))
    frame["p"] = model.predict_batch(frame)                                   # out of fold
    total = float(spec(fmt)["total_balls"])
    frame["frac"] = 1 - frame["balls_remaining"].astype(float) / total
    frame["wicket"] = frame.groupby("match_id")["wickets_lost"].diff().fillna(0).clip(lower=0).gt(0).astype(int)
    frame.loc[frame["is_start_state"], "wicket"] = 0
    by_match = {m: g for m, g in frame.groupby("match_id", sort=False)}

    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql("SELECT l.match_id, l.market_id, l.team_1_runner, m.inplay_ts, m.last_ts FROM links l "
                        "JOIN markets m USING (market_id) WHERE l.format = ? AND l.match_date >= ? "
                        "AND m.inplay_ts IS NOT NULL AND m.winner IS NOT NULL", con, params=[fmt, since])
    links = links[links["match_id"].isin(by_match)].drop_duplicates("match_id")
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in links["market_id"].unique()])
    ticks = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                        "WHERE t.inplay = 1 AND t.ltp > 1.0 ORDER BY t.market_id, t.ts", con)
    con.close()
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "competition", "team_1", "team_2", "date"])
    meta["match_id"] = meta["match_id"].astype(str)
    links = links.merge(meta, on="match_id")
    d = pd.read_parquet(ROOT / f"data/processed/{fmt}_cricket_data.parquet", columns=["match_id", "innings"])
    d["match_id"] = d["match_id"].astype(str)
    counts = d[d["match_id"].isin(set(links["match_id"]))].groupby(["match_id", "innings"]).size().unstack(fill_value=0)
    tbm = {m: g for m, g in ticks.groupby("market_id", sort=False)}

    obs, align = [], []
    brk = BREAK_MIN.get(fmt, 20)
    for r in links.itertuples(index=False):
        t, g = tbm.get(r.market_id), by_match.get(r.match_id)
        if t is None or g is None or len(t) < 10 or r.match_id not in counts.index:
            continue
        wide = t.pivot_table(index="ts", columns="runner", values="ltp", aggfunc="last").sort_index().ffill().dropna()
        if wide.shape[1] < 2 or len(wide) < 10:
            continue
        ts = wide.index.values.astype(float)
        p0 = ((1 / wide[0]) / (1 / wide[0] + 1 / wide[1])).values
        p_bat = p0 if r.team_1_runner == 0 else 1 - p0           # metadata team_1 = side batting first
        end = decided_ts(ts, p_bat, float(r.last_ts))
        n1, n2 = int(counts.loc[r.match_id].get(1, 0)), int(counts.loc[r.match_id].get(2, 0))
        if not n1 or not n2 or end <= r.inplay_ts:
            continue
        playing = max((end - r.inplay_ts) / 60000.0 - brk, 1.0)
        inn1_end = r.inplay_ts + playing * n1 / (n1 + n2) * 60000
        pm, wk, frac = g["p"].values, g["wicket"].values, g["frac"].values
        times, anchors, n_w = align_innings(pm, wk, float(r.inplay_ts), inn1_end, ts, p_bat)
        align.append((r.match_id, n_w, len(anchors)))
        y = float(g["y"].iloc[0])
        elig = classify_cricsheet_eligibility(fmt, r.competition, [r.team_1, r.team_2]) is not None
        win = (ts >= r.inplay_ts + 60000) & (ts <= inn1_end) & (p_bat > 0.02) & (p_bat < 0.98)
        for j in np.flatnonzero(win):
            nxt = p_bat[j + 1] - p_bat[j] if j + 1 < len(ts) and ts[j + 1] - ts[j] <= 150000 else np.nan
            for lag in LAGS:
                k = np.searchsorted(times, ts[j] - lag * 60000, side="right") - 1
                if k < 0:
                    continue
                obs.append((fmt, r.match_id, bool(elig), lag, float(p_bat[j]), float(pm[k]), float(nxt), y,
                            float(frac[k]), str(r.date), r.competition))
    o = pd.DataFrame(obs, columns=["format", "match_id", "eligible", "lag", "p_mkt", "p_model", "next_move", "y",
                                   "frac", "date", "competition"])
    a = pd.DataFrame(align, columns=["match_id", "wickets", "anchored"]).assign(format=fmt)
    print(f"[{fmt}] {o['match_id'].nunique():,} matches aligned, {len(o):,} observations", flush=True)
    return o, a


def oos_rows(o, label, lag):
    """Blend fitted before SPLIT, applied unchanged after it: gain = market Brier - blend Brier."""
    d = o[o["lag"] == lag].copy()
    d["phase"] = phase_of(d["frac"].values)
    tr, te = d[d["date"] < SPLIT], d[d["date"] >= SPLIT]
    if tr["match_id"].nunique() < 50 or te["match_id"].nunique() < 30:
        return []
    X = lambda x: np.column_stack([np.ones(len(x)), logit(x["p_mkt"]), logit(x["p_model"])])
    b = fit_logistic(X(tr), tr["y"].values)
    te = te.assign(pb=1 / (1 + np.exp(-X(te) @ b)))
    rows = []
    for phase, g in [("all", te)] + [(p, te[te["phase"] == p]) for p in ("powerplay", "middle", "death")]:
        if g["match_id"].nunique() < 30:
            continue
        gain = lambda x: float(((x["p_mkt"] - x["y"]) ** 2 - (x["pb"] - x["y"]) ** 2).mean())
        lo, hi = match_boot(g, gain)
        rows.append(f"| {label} | {lag} min | {phase} | {g['match_id'].nunique()} | {((g['p_mkt'] - g['y']) ** 2).mean():.4f} | "
                    f"{((g['pb'] - g['y']) ** 2).mean():.4f} | {gain(g):+.4f} [{lo:+.4f}, {hi:+.4f}] | {b[2]:+.2f} |")
    return rows


def trading_rows(o, label, lag):
    d = o[o["lag"] == lag].sort_values(["match_id", "frac"])
    tr, te = d[d["date"] < SPLIT], d[d["date"] >= SPLIT]
    if tr["match_id"].nunique() < 50 or te["match_id"].nunique() < 30:
        return []
    X = lambda x: np.column_stack([np.ones(len(x)), logit(x["p_mkt"]), logit(x["p_model"])])
    b = fit_logistic(X(tr), tr["y"].values)
    pb = 1 / (1 + np.exp(-X(te) @ b))
    rows = []
    for spread in (0, 2):
        bets = simulate(te, pb, spread, 0.05)
        if len(bets) < 5:
            rows.append(f"| {label} | {lag} min | {spread} | {len(bets)} | – | – |")
            continue
        lo, hi = roi_ci(bets)
        rows.append(f"| {label} | {lag} min | {spread} | {len(bets)} | {bets['won'].mean():.0%} | "
                    f"{bets['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="+", default=["t20", "t20w"])
    ap.add_argument("--since", default="2021-07-01")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parts = [process_format(f, args.since) for f in args.formats]
    o = pd.concat([p[0] for p in parts], ignore_index=True)
    a = pd.concat([p[1] for p in parts], ignore_index=True)
    o.to_parquet(OUT_PARQUET, index=False)

    subsets = [(f"{f} {s}", (o["format"] == f) & (o["eligible"] if s == "eligible" else True))
               for f in args.formats for s in ("all", "eligible")]
    lines = ["# In-Play, First Innings: Model vs Market (Phase 5)", "",
             "> Generated by `scripts/research_inplay_first_innings.py`. First innings of matches since 2021-07 linked to Betfair; "
             "model = out-of-fold P(side batting first wins) from the first-innings win predictor; market = last traded prices; "
             "deliveries placed on the clock by wicket anchoring between the off and the estimated break. Observations = market "
             "minutes with a price between 2% and 98%. Bootstrap intervals resample whole matches.", "",
             "## Alignment", "", "| Format | Matches | Wickets | Anchored to a market drop |", "|---|---:|---:|---:|"]
    for fmt, g in a.groupby("format"):
        lines.append(f"| {fmt} | {len(g):,} | {int(g['wickets'].sum()):,} | {g['anchored'].sum() / max(g['wickets'].sum(), 1):.0%} |")
    for lag, title in ((0, "lag 0"), (1, "model one minute behind (lag 1)")):
        lines += ["", f"## Accuracy against the result ({title})", "",
                  "Diff = model Brier minus market Brier (negative = model better); b_model = blend weight on the model.", "",
                  "| Subset | Phase | Matches | Minutes | Brier model | Brier market | Diff [95% CI] | b_model [95% CI] |",
                  "|---|---|---:|---:|---:|---:|---|---|"]
        for label, mask in subsets:
            lines += accuracy_rows(o[mask], label, lag=lag, phases=("powerplay", "middle", "death") if lag == 0 else ())
    lines += ["", f"## Out of sample: blend fitted before {SPLIT}, judged from {SPLIT}", "",
              "Gain = market Brier minus blend Brier (positive = the blend beats the market).", "",
              "| Subset | Lag | Phase | Test matches | Market Brier | Blend Brier | Gain [95% CI] | b_model (fit) |",
              "|---|---|---|---:|---:|---:|---|---:|"]
    for label, mask in subsets:
        for lag in (1, 2):
            lines += oos_rows(o[mask], label, lag)
    lines += ["", "## Lead-lag", "", "| Subset | Lag | Matches | Minutes | Slope [95% CI] | Same direction | Same direction, market moved |",
              "|---|---|---:|---:|---|---:|---:|"]
    for label, mask in subsets:
        lines += leadlag_rows(o[mask], label)
    lines += ["", f"## Trading with costs (out of sample, {SPLIT}+): EV >= 5%, 5% commission, 1 bet a match", "",
              "| Subset | Lag | Ticks worse | Bets | Won | ROI [95% CI] |", "|---|---|---:|---:|---:|---|"]
    for label, mask in subsets:
        for lag in (1, 2):
            lines += trading_rows(o[mask], label, lag)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
