"""
Phase 0 of markdowns/win_predictor/first_innings_win_predictor_plan.md: the baselines a
first-innings win predictor has to beat.

For every match since 2021-07 with a point-in-time pre-match prediction (research Phase 1,
held-out fold models: data/processed/research/prematch_predictions.parquet), the probability
that the side BATTING FIRST wins is scored at checkpoints through the first innings (0%, 25%,
50%, 75% of its scheduled balls, and the innings' end), by:

  1. pre-match:   the pre-match model (p_xi), held constant -- the floor;
  2. market:      Betfair's in-play price (last traded, both runners normalised) at the
                  checkpoint's time on the in-play clock -- an ESTIMATE: the first innings is
                  placed linearly between the off and the innings break (Cricsheet has no ball
                  timestamps), so 25-75% checkpoints can be a few minutes out; "end" is taken
                  mid-break, where the price is stable;
  3. Monte Carlo: simulate_match() resumed from the checkpoint's score (match squads as they
                  stood before the match), on a sample of matches (it costs ~6 s per 1,000
                  runs) at 0%, 50% and the end. Its delivery model was trained on all
                  matches, so this baseline is mildly in-sample (flattering).

Labels come from the match metadata's winner (never from scores -- see
dls_won_match_label_bug). Excluded: no results, ties without a super-over winner, and
reduced-overs matches (chase target overs below the format's length).

    py scripts/first_innings_win_baselines.py --formats t20 t20w od odw hnd hndw
    py scripts/first_innings_win_baselines.py --formats t20 --mc 50     # + Monte Carlo on 50 matches

Monte Carlo results are cached per format in data/processed/research/fi_baseline_mc_{fmt}.parquet
(resumable). Writes outputs/research/first_innings_win_baselines.md (all cached formats).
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
RESEARCH = ROOT / "data/processed/research"
PRED = RESEARCH / "prematch_predictions.parquet"
DB = ROOT / "data/processed/betfair_odds.db"
OUT = ROOT / "outputs/research/first_innings_win_baselines.md"
CHECKPOINTS = [0.0, 0.25, 0.5, 0.75, 1.0]
MC_CHECKPOINTS = [0.0, 0.5, 1.0]
MC_SIMS = 1000
DECIDED = 0.985
INNINGS_BREAK_MIN = {"t20": 20, "t20w": 20, "hnd": 15, "hndw": 15, "od": 45, "odw": 40}   # = app.py
FMT_NAMES = {"t20": "Men's T20", "t20w": "Women's T20", "od": "Men's ODI", "odw": "Women's ODI",
             "hnd": "Men's Hundred", "hndw": "Women's Hundred"}
RNG = np.random.default_rng(20261120)


def frame(fmt):
    """One row per (match, checkpoint): batting-first side, state, label, pre-match p."""
    from src.data_processing.format_spec import spec

    sp = spec(fmt)
    total = int(sp["total_balls"])
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "date", "competition", "team_1", "team_2", "winner", "gender"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta = meta[meta["gender"] == sp["gender"]]
    pre = pd.read_parquet(PRED)
    pre = pre[pre["format"] == fmt][["match_id", "team_1", "team_2", "p_xi"]].rename(
        columns={"team_1": "pre_t1", "team_2": "pre_t2"})
    d = pd.read_parquet(ROOT / f"data/processed/{fmt}_cricket_data.parquet",
                        columns=["match_id", "innings", "batting_team", "over", "ball", "total_runs", "wicket",
                                 "is_wide", "is_noball", "target_overs"])
    d["match_id"] = d["match_id"].astype(str)
    d = d[d["match_id"].isin(set(pre["match_id"]))]
    i2 = d[d["innings"] == 2].groupby("match_id")["target_overs"].first()
    reduced = set(i2[i2.notna() & (i2 < sp["total_overs"])].index)
    i1 = d[d["innings"] == 1].sort_values(["match_id", "over", "ball"])
    rows = []
    for mid, g in i1.groupby("match_id", sort=False):
        if mid in reduced:
            continue
        legal = ((g["is_wide"] == 0) & (g["is_noball"] == 0)).values
        runs = np.cumsum(g["total_runs"].values)
        wk = np.cumsum(g["wicket"].values)
        nlegal = np.cumsum(legal)
        bat1 = str(g["batting_team"].iloc[0])
        for cp in CHECKPOINTS:
            if cp == 1.0:
                r, w, b = int(runs[-1]), int(wk[-1]), int(nlegal[-1])
            else:
                k = int(round(cp * total))
                if k == 0:
                    r = w = b = 0
                else:
                    idx = np.flatnonzero(nlegal >= k)
                    j = idx[0] if len(idx) else len(g) - 1        # innings over before k: final state
                    r, w, b = int(runs[j]), int(wk[j]), int(nlegal[j])
            rows.append((mid, cp, bat1, r, w, b))
    f = pd.DataFrame(rows, columns=["match_id", "cp", "bat1", "runs", "wkts", "balls"])
    f = f.merge(meta, on="match_id").merge(pre, on="match_id")
    f = f[f["winner"].notna()]
    f = f[(f["winner"] == f["team_1"]) | (f["winner"] == f["team_2"])]
    f["y"] = (f["winner"] == f["bat1"]).astype(float)
    # Phase 1's p_xi is P(its team_1 wins); orient it to the side batting first by name
    f["p_pre"] = np.where(f["pre_t1"] == f["bat1"], f["p_xi"], 1 - f["p_xi"])
    f = f[(f["pre_t1"] == f["bat1"]) | (f["pre_t2"] == f["bat1"])]
    return f.drop(columns=["p_xi", "gender"])


def market(fmt, f):
    """P(batting first wins) from Betfair at each checkpoint's estimated time."""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql("SELECT match_id, market_id, team_1_runner FROM links WHERE format = ?", con, params=[fmt])
    mids = set(f["match_id"])
    links = links[links["match_id"].isin(mids)]
    if links.empty:
        con.close()
        return pd.DataFrame(columns=["match_id", "cp", "p_mkt", "age_min"])
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in links["market_id"].unique()])
    mk = pd.read_sql("SELECT market_id, inplay_ts, last_ts FROM markets JOIN wanted USING (market_id)", con)
    ticks = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                        "WHERE t.inplay = 1 AND t.ltp > 1.0 ORDER BY t.market_id, t.ts", con)
    con.close()
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet", columns=["match_id", "team_1"])
    meta["match_id"] = meta["match_id"].astype(str)
    d = pd.read_parquet(ROOT / f"data/processed/{fmt}_cricket_data.parquet", columns=["match_id", "innings"])
    d["match_id"] = d["match_id"].astype(str)
    counts = d[d["match_id"].isin(mids)].groupby(["match_id", "innings"]).size().unstack(fill_value=0)
    links = links.merge(mk, on="market_id").merge(meta, on="match_id")
    bat1 = f.groupby("match_id")["bat1"].first()
    tbm = {m: g for m, g in ticks.groupby("market_id", sort=False)}
    out = []
    for r in links.itertuples(index=False):
        t = tbm.get(r.market_id)
        if t is None or r.inplay_ts is None or r.match_id not in counts.index:
            continue
        wide = t.pivot_table(index="ts", columns="runner", values="ltp", aggfunc="last").sort_index().ffill().dropna()
        if wide.shape[1] < 2 or len(wide) < 5:
            continue
        ts = wide.index.values.astype(float)
        p0 = ((1 / wide[0]) / (1 / wide[0] + 1 / wide[1])).values
        runner_bat1 = r.team_1_runner if bat1[r.match_id] == r.team_1 else 1 - r.team_1_runner
        p = p0 if runner_bat1 == 0 else 1 - p0
        end = _decided_ts(ts, p, float(r.last_ts))
        n1, n2 = int(counts.loc[r.match_id].get(1, 0)), int(counts.loc[r.match_id].get(2, 0))
        if not n1 or not n2 or end <= r.inplay_ts:
            continue
        brk = INNINGS_BREAK_MIN.get(fmt, 20)
        playing = max((end - r.inplay_ts) / 60000.0 - brk, 1.0)
        inn1_end = r.inplay_ts + playing * n1 / (n1 + n2) * 60000
        for cp in CHECKPOINTS:
            when = inn1_end + brk * 30000 if cp == 1.0 else r.inplay_ts + cp * (inn1_end - r.inplay_ts) + (60000 if cp == 0 else 0)
            j = np.searchsorted(ts, when, side="right") - 1
            if j < 0:
                continue
            out.append((r.match_id, cp, float(p[j]), (when - ts[j]) / 60000.0))
    return pd.DataFrame(out, columns=["match_id", "cp", "p_mkt", "age_min"])


def _decided_ts(ts, p, fallback):
    out, side = None, None
    for t, q in zip(ts[::-1], p[::-1]):
        if q >= DECIDED or q <= 1 - DECIDED:
            s = q >= 0.5
            if side is not None and s != side:
                break
            side, out = s, t
        else:
            break
    return out if out is not None else fallback


def monte_carlo(fmt, f, n_matches):
    """Resumed simulations at MC_CHECKPOINTS on a random sample of matches (cached, resumable)."""
    import contextlib
    import io

    from src.data_processing.format_spec import spec
    from src.models.delivery_outcome_model import DeliveryOutcomeModel
    from src.simulation.match_simulator import extract_match_squads, simulate_match

    cache = RESEARCH / f"fi_baseline_mc_{fmt}.parquet"
    done = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["match_id", "cp", "p_mc"])
    ids = sorted(f["match_id"].unique())
    sample = list(pd.Series(ids).sample(min(n_matches, len(ids)), random_state=7))
    todo = [m for m in sample if m not in set(done["match_id"])]
    if not todo:
        return done
    sp = spec(fmt)
    model = DeliveryOutcomeModel(format_type=fmt)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_delivery_outcome_model.pkl"))
    rows = list(done.itertuples(index=False, name=None))
    t0 = time.time()
    for n, mid in enumerate(todo, 1):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                a, b, venue = extract_match_squads(mid, fmt)
        except Exception as e:
            print(f"  [{fmt}] {mid}: no squads ({e})")
            continue
        g = f[f["match_id"] == mid].set_index("cp")
        if str(a.get("name")) != str(g["bat1"].iloc[0]):
            a, b = b, a                                    # team_a must be the side batting first
        for cp in MC_CHECKPOINTS:
            s = g.loc[cp]
            live = {"innings": 1, "runs": int(s["runs"]), "wickets": int(s["wkts"]), "legal_balls": int(s["balls"])}
            if cp == 1.0:
                live["legal_balls"] = int(sp["total_balls"]) if s["wkts"] < 10 else int(s["balls"])
            sim = simulate_match(model, a, b, venue, n_sims=MC_SIMS, total_overs=sp["total_overs"],
                                 balls_per_over=sp["balls_per_over"], format_type=fmt, bat_first="a",
                                 seed=(int(mid) * 10 + int(cp * 4)) % 2**31 if str(mid).isdigit() else 7, live_state=live)
            rows.append((mid, cp, float(sim["first_batting_won"].mean() + 0.5 * sim["is_tie"].mean())))
        if n % 5 == 0 or n == len(todo):
            pd.DataFrame(rows, columns=["match_id", "cp", "p_mc"]).to_parquet(cache, index=False)
            print(f"  [{fmt}] Monte Carlo {n}/{len(todo)} matches ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows, columns=["match_id", "cp", "p_mc"])


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def boot_diff(a, b, y, ids, reps=500):
    """Match-clustered CI of Brier(a) - Brier(b)."""
    d = (np.asarray(a) - y) ** 2 - (np.asarray(b) - y) ** 2
    uniq = np.unique(ids)
    pos = {u: np.flatnonzero(ids == u) for u in uniq}
    vals = [d[np.concatenate([pos[u] for u in RNG.choice(uniq, len(uniq))])].mean() for _ in range(reps)]
    return np.percentile(vals, [2.5, 97.5])


def cp_label(cp):
    return "end of innings" if cp == 1.0 else ("start" if cp == 0 else f"{cp:.0%} of balls")


def section(fmt, f, mkt, mc):
    lines = [f"## {FMT_NAMES[fmt]} ({fmt})", "",
             f"{f['match_id'].nunique():,} matches since 2021-07 (batting first won {f.groupby('match_id')['y'].first().mean():.1%}); "
             f"market prices for {mkt['match_id'].nunique():,}; Monte Carlo on {mc['match_id'].nunique():,}.", ""]
    m = f.merge(mkt, on=["match_id", "cp"], how="left").merge(mc, on=["match_id", "cp"], how="left")
    lines += ["| Checkpoint | Pre-match (all) | Market subset: pre-match | Market | Market - pre-match [95% CI] | "
              "MC subset: pre-match | Monte Carlo | MC - pre-match [95% CI] |", "|---|---:|---:|---:|---|---:|---:|---|"]
    for cp in CHECKPOINTS:
        g = m[m["cp"] == cp]
        cells = [cp_label(cp), f"{brier(g['p_pre'], g['y']):.4f}"]
        gm = g[g["p_mkt"].notna()]
        if len(gm) >= 30:
            lo, hi = boot_diff(gm["p_mkt"], gm["p_pre"], gm["y"].values, gm["match_id"].values)
            cells += [f"{brier(gm['p_pre'], gm['y']):.4f}", f"{brier(gm['p_mkt'], gm['y']):.4f}",
                      f"{brier(gm['p_mkt'], gm['y']) - brier(gm['p_pre'], gm['y']):+.4f} [{lo:+.4f}, {hi:+.4f}]"]
        else:
            cells += ["–", "–", "–"]
        gc = g[g["p_mc"].notna()]
        if len(gc) >= 15:
            lo, hi = boot_diff(gc["p_mc"], gc["p_pre"], gc["y"].values, gc["match_id"].values)
            cells += [f"{brier(gc['p_pre'], gc['y']):.4f}", f"{brier(gc['p_mc'], gc['y']):.4f}",
                      f"{brier(gc['p_mc'], gc['y']) - brier(gc['p_pre'], gc['y']):+.4f} [{lo:+.4f}, {hi:+.4f}]"]
        else:
            cells += ["–", "–", "–"]
        lines.append("| " + " | ".join(cells) + " |")
    ages = mkt["age_min"]
    if len(ages):
        lines += ["", f"Market price age at the checkpoint: median {ages.median():.1f} min, 90th percentile {ages.quantile(0.9):.1f} min."]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=["t20", "t20w", "od", "odw", "hnd", "hndw"])
    ap.add_argument("--mc", type=int, default=0, help="Monte Carlo on this many matches per format (0 = cached only)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    RESEARCH.mkdir(parents=True, exist_ok=True)
    for fmt in args.formats:
        t0 = time.time()
        f = frame(fmt)
        mkt = market(fmt, f)
        f.to_parquet(RESEARCH / f"fi_baseline_frame_{fmt}.parquet", index=False)
        mkt.to_parquet(RESEARCH / f"fi_baseline_market_{fmt}.parquet", index=False)
        if args.mc:
            monte_carlo(fmt, f, args.mc)
        print(f"[{fmt}] {f['match_id'].nunique():,} matches, market {mkt['match_id'].nunique():,} ({time.time() - t0:.0f}s)", flush=True)

    lines = ["# First-Innings Win Probability: Baselines (Phase 0)", "",
             "> Generated by `scripts/first_innings_win_baselines.py` for markdowns/win_predictor/first_innings_win_predictor_plan.md. "
             "Brier score of P(side batting first wins) at checkpoints through the first innings (lower is better). "
             "Pre-match = research Phase 1's held-out pre-match model, held constant. Market = Betfair last-traded price at the "
             "checkpoint's ESTIMATED time (innings placed linearly on the in-play clock; 'end' = mid-break). Monte Carlo = "
             f"simulate_match resumed from the checkpoint score, {MC_SIMS:,} runs, on a sample of matches (delivery model "
             "trained on all matches, so mildly in-sample). Each comparison is on the matches both sides cover, with a "
             "match-clustered 95% CI; negative = better than pre-match.", ""]
    for fmt in ["t20", "t20w", "od", "odw", "hnd", "hndw"]:
        fp = RESEARCH / f"fi_baseline_frame_{fmt}.parquet"
        if not fp.exists():
            continue
        f = pd.read_parquet(fp)
        mkt = pd.read_parquet(RESEARCH / f"fi_baseline_market_{fmt}.parquet")
        mcp = RESEARCH / f"fi_baseline_mc_{fmt}.parquet"
        mc = pd.read_parquet(mcp) if mcp.exists() else pd.DataFrame(columns=["match_id", "cp", "p_mc"])
        lines += section(fmt, f, mkt, mc) + [""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
