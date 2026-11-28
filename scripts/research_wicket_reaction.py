"""
Phase 3 (second half) of markdowns/betting/inplay_blend_features_plan.md: how does the in-play market react
at a chase wicket, and is the reaction right given WHO was dismissed?

Event = a chase wicket the alignment (src/analysis/inplay_alignment.py) matched to a market drop. For each:

  * the market's chase-win price one tick before the drop (p_prev), at the drop tick (p_drop) and one tick
    later (p_next, a minute on: the first price that cannot have been chosen by the drop-hunting alignment);
  * what the wicket was: the dismissed batter's rating and how many balls he had faced (set-ness), and the
    rating of the batter due in next (expected order), all known when the wicket falls
    (src/analysis/chase_context_features.py);
  * the result.

Two questions:
  1. Mispricing (the test that matters): does the outcome depend on the wicket's quality beyond the price?
        logit P(chase wins) = a + b logit(p_ref) + c1 frac + c2 wickets_lost + beta . [dismissed rating,
        dismissed balls faced, incoming rating]        (X z-scored; beta = 0 if the market has priced them)
     p_ref = p_next (primary) or p_drop. Match-bootstrap CIs.
  2. Reaction size (descriptive): is the market's drop bigger for a better / more set batter, controlling for the
     model's own drop at that ball?

Caveat: only wickets with a visible drop are anchored (~76%). A wicket the market failed to react to is exactly
the kind of mispricing this could miss.

    py scripts/research_wicket_reaction.py

Writes data/processed/research/wicket_events_t20.parquet and outputs/research/wicket_reaction.md.
"""
import argparse
import sqlite3
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import BREAK_MIN, DB, logit  # noqa: E402
from src.analysis import chase_context_features as ccf  # noqa: E402
from src.analysis.inplay_alignment import align_chase, decided_ts  # noqa: E402
from src.betting.eligibility import classify_cricsheet_eligibility  # noqa: E402
from src.data_processing.format_spec import spec  # noqa: E402

OUT_EVENTS = ROOT / "data/processed/research/wicket_events_{fmt}.parquet"
OUT_REPORT = ROOT / "outputs/research/wicket_reaction.md"
REPS = 400
X_COLS = ["dismissed_elo_dev", "dismissed_balls", "incoming_elo_dev"]
X_LABEL = {"dismissed_elo_dev": "dismissed batter's rating (- 1500)", "dismissed_balls": "dismissed batter's balls faced",
           "incoming_elo_dev": "incoming batter's rating (- 1500)"}
CONTROLS = ["frac", "wickets_lost"]


def build_events(fmt, since):
    """Replicates the front end of research_inplay.process_format (same links, ticks, states, model, alignment)
    and keeps the anchored wickets. Returns (events, alignment_stats)."""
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
    events, align_stats = [], []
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
        frac = c["balls_faced"].values / total_balls
        wl = c["wickets_lost"].values
        for k, ms in anchors:
            j = int(np.searchsorted(ts, ms + 30000.0))
            if j < 1 or j >= len(ts) or abs(ts[j] - (ms + 30000.0)) > 1.0:
                continue
            ok_prev = ts[j] - ts[j - 1] <= 150000
            ok_next = j + 1 < len(ts) and ts[j + 1] - ts[j] <= 150000
            events.append((r.match_id, int(k), bool(r.eligible), y, ts[j],
                           float(p_ch[j - 1]) if ok_prev else np.nan, float(p_ch[j]),
                           float(p_ch[j + 1]) if ok_next else np.nan,
                           float(pm[k - 1]), float(pm[k]), float(frac[k]), float(wl[k])))
    ev = pd.DataFrame(events, columns=["match_id", "ball_idx", "eligible", "y", "tick_ts", "p_prev", "p_drop", "p_next",
                                       "pm_before", "pm_after", "frac", "wickets_lost"])
    a = pd.DataFrame(align_stats, columns=["match_id", "wickets", "anchored"])
    print(f"[{fmt}] {len(a):,} matches aligned, {int(a['wickets'].sum()):,} wickets, {int(a['anchored'].sum()):,} anchored, "
          f"{len(ev):,} events kept ({time.time() - t0:.0f}s)", flush=True)
    return ev, a


def attach_wicket_context(ev, fmt):
    ctx = ccf.load(fmt)[ccf.KEY + ["last_out_elo_dev", "last_out_balls", "last_out_runs", "next_batter_elo"]]
    ev = ev.merge(ctx, on=ccf.KEY, how="inner", validate="one_to_one")
    ev["dismissed_elo_dev"] = ev["last_out_elo_dev"]            # fade is 1 on the wicket ball itself
    ev["dismissed_balls"] = ev["last_out_balls"]
    ev["incoming_elo_dev"] = ev["next_batter_elo"] - 1500.0
    ev["model_drop"] = ev["pm_before"] - ev["pm_after"]
    ev["market_drop"] = ev["p_prev"] - ev["p_drop"]
    return ev


# ---- weighted fits, bootstrapped by match (Bayesian-bootstrap-free: multinomial match counts as weights) ----
def wlogit(X, y, w, iters=40):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        W = w * p * (1 - p)
        step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(len(beta)), X.T @ (w * (y - p)))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def wols(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def zscore(d, cols):
    return {c: ((d[c] - d[c].mean()) / (d[c].std() or 1.0)).values for c in cols}


def boot_fit(d, build_X, ycol, fitter, reps=REPS, seed=20261122):
    """Point estimate and match-bootstrap 2.5/97.5 percentiles of every coefficient."""
    X = build_X(d)
    y = d[ycol].values.astype(float)
    codes, uniq = pd.factorize(d["match_id"])
    k = len(uniq)
    point = fitter(X, y, np.ones(len(y)))
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, X.shape[1]))
    for i in range(reps):
        w = rng.multinomial(k, np.full(k, 1.0 / k))[codes].astype(float)
        draws[i] = fitter(X, y, w)
    return point, np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def mispricing(d, ref):
    d = d[d[ref].between(0.02, 0.98)].copy()
    if d["match_id"].nunique() < 150:
        return None
    z = zscore(d, X_COLS + CONTROLS)

    def build(df):
        return np.column_stack([np.ones(len(df)), logit(df[ref]), *[z[c] for c in CONTROLS], *[z[c] for c in X_COLS]])
    p, lo, hi = boot_fit(d, build, "y", wlogit)
    off = 2 + len(CONTROLS)
    return {"n": len(d), "matches": d["match_id"].nunique(), "b_price": (p[1], lo[1], hi[1]),
            "beta": {c: (p[off + i], lo[off + i], hi[off + i]) for i, c in enumerate(X_COLS)}}


def reaction(d):
    d = d[d["market_drop"].notna()].copy()
    if d["match_id"].nunique() < 150:
        return None
    cols = ["model_drop"] + X_COLS + CONTROLS
    z = zscore(d, cols)

    def build(df):
        return np.column_stack([np.ones(len(df)), *[z[c] for c in cols]])
    p, lo, hi = boot_fit(d, build, "market_drop", wols)
    sd = {c: float(d[c].std()) for c in cols}
    return {"n": len(d), "mean_drop": float(d["market_drop"].mean()), "mean_model_drop": float(d["model_drop"].mean()),
            "coef": {c: (p[1 + i], lo[1 + i], hi[1 + i]) for i, c in enumerate(cols)}, "sd": sd}


def star(t):
    return " *" if (t[1] > 0 or t[2] < 0) else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmt", default="t20")
    ap.add_argument("--since", default="2021-07-01")
    ap.add_argument("--reuse-events", action="store_true", help="skip the alignment pass and reuse the saved events")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    path = Path(str(OUT_EVENTS).format(fmt=args.fmt))
    if args.reuse_events and path.exists():
        ev = pd.read_parquet(path)
        stats = None
    else:
        ev, stats = build_events(args.fmt, args.since)
        ev = attach_wicket_context(ev, args.fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        ev.to_parquet(path, index=False)
    print(f"{len(ev):,} events with wicket context, {ev['match_id'].nunique():,} matches", flush=True)

    lines = [f"# Wicket reaction ({args.fmt}): is the in-play market's price right given who was dismissed?", "",
             f"> Generated by `scripts/research_wicket_reaction.py` on {date.today()}. Events = chase wickets the alignment matched to a "
             "market drop (Phase 5 method), since 2021-07. Market = last traded prices, about one update a minute. "
             "Coefficients are per 1 standard deviation of the (z-scored) variable; `*` = 95% match-bootstrap CI excludes 0.", ""]
    if stats is not None:
        lines += [f"Alignment: {len(stats):,} matches, {int(stats['wickets'].sum()):,} chase wickets, "
                  f"{int(stats['anchored'].sum()):,} anchored ({stats['anchored'].sum() / max(stats['wickets'].sum(), 1):.0%}); "
                  f"{len(ev):,} events usable. Caveat: a wicket the market did not react to is not anchored, so it is not here.", ""]
    ev["death"] = ev["frac"] > 0.75
    pop = {"all fixtures": ev, "eligible fixtures": ev[ev["eligible"]]}
    win = {"all wickets": lambda d: d, "death-over wickets (balls 91+)": lambda d: d[d["death"]],
           "powerplay and middle-over wickets": lambda d: d[~d["death"]]}

    lines += ["## 1. Mispricing: does the outcome depend on the wicket beyond the price?", "",
              "logit P(chase wins) = a + b logit(price) + controls (balls faced, wickets lost) + beta . X. "
              "beta = 0 means the price already reflects who was dismissed. b near 1 = price calibrated.", ""]
    for ref, label in (("p_next", "price one tick (~1 min) after the drop (primary)"), ("p_drop", "price at the drop tick")):
        lines += [f"### Reference: {label}", "",
                  "| Events | Wickets | n | b (price) | " + " | ".join(f"beta: {X_LABEL[c]}" for c in X_COLS) + " |",
                  "|---|---|---:|---|" + "---|" * len(X_COLS)]
        for pname, pdf in pop.items():
            for wname, f in win.items():
                r = mispricing(f(pdf), ref)
                if r is None:
                    lines.append(f"| {pname} | {wname} | thin | | " + " | " * (len(X_COLS) - 1) + " |")
                    continue
                cells = [f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]{star(v)}" for v in (r["beta"][c] for c in X_COLS)]
                b = r["b_price"]
                lines.append(f"| {pname} | {wname} | {r['n']:,} ({r['matches']:,} matches) | {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}] | "
                             + " | ".join(cells) + " |")
                print(lines[-1], flush=True)
        lines.append("")

    lines += ["## 2. Reaction size: does the market move more for a better or more set batter?", "",
              "Market drop = price before minus price at the drop tick (positive = chase probability fell). Regressed on the "
              "model's own drop at that ball plus X and controls, so an X coefficient means the market moves more (or less) "
              "than the model does for that kind of wicket.", "",
              "| Events | Wickets | n | mean market drop | mean model drop | per sd of model drop | " +
              " | ".join(f"per sd: {X_LABEL[c]}" for c in X_COLS) + " |", "|---|---|---:|---:|---:|---|" + "---|" * len(X_COLS)]
    for pname, pdf in pop.items():
        for wname, f in win.items():
            r = reaction(f(pdf))
            if r is None:
                continue
            c = r["coef"]
            cells = [f"{c[x][0]:+.4f} [{c[x][1]:+.4f}, {c[x][2]:+.4f}]{star(c[x])}" for x in ["model_drop"] + X_COLS]
            lines.append(f"| {pname} | {wname} | {r['n']:,} | {r['mean_drop']:.4f} | {r['mean_model_drop']:.4f} | " + " | ".join(cells) + " |")
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
