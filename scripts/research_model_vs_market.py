"""
Phase 2 of markdowns/betting/betfair_historical_research_plan.md: does the model add
information beyond the Betfair market?

For every Cricsheet match linked to a Betfair match-odds market (scripts/build_betfair_odds.py)
and scored in Phase 1 (src/analysis/historical_prematch.py), compare the model's point-in-time
pre-match probability with the market's implied probability on the SAME matches -- all of them,
never a selected subset (period 1's adverse-selection trap):

  pairing      model                         market price
  early        p_team (team Elo only)        24 h before the start
  team news    p_xi   (with the actual XIs)  30 min before the start (~ the toss)
  close        p_xi                          last trade before the off

Market probability = latest last-traded price of each runner before the moment, normalised over
the two runners; a price is only used if the market traded within FRESH_WINDOW of that moment.
Outcome = Betfair's settled winner (voids / no-result excluded).

Tests per format (all linked matches, and the eligible subset):
  1. Brier and log loss, model vs market, with a paired bootstrap 95% interval on the
     difference (model minus market; negative = model better).
  2. Blend: logit P(win) = a + b_m * logit(market) + b_x * logit(model), fitted by maximum
     likelihood. b_x > 0 with a likelihood-ratio test p < 0.05 means the model carries
     information the market price doesn't.
  3. Out of sample: fit the blend on matches before --split, score on matches from --split on;
     Brier of market alone vs blend, with a bootstrap interval on the improvement.

    py scripts/research_model_vs_market.py
    py scripts/research_model_vs_market.py --formats t20 t20w --split 2025-01-01

Writes data/processed/research/model_vs_market.parquet (per match) and
outputs/research/model_vs_market.md (report).
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.betting.eligibility import classify_cricsheet_eligibility  # noqa: E402

DB = ROOT / "data/processed/betfair_odds.db"
PRED = ROOT / "data/processed/research/prematch_predictions.parquet"
OUT_PARQUET = ROOT / "data/processed/research/model_vs_market.parquet"
OUT_REPORT = ROOT / "outputs/research/model_vs_market.md"
FORMATS = ("t20", "od", "hnd", "t20w", "odw", "hndw")
MOMENTS = {"t24h": 24 * 60, "t60m": 60, "t30m": 30, "close": 0}       # minutes before the start
FRESH_WINDOW = {"t24h": 6 * 60, "t60m": 30, "t30m": 30, "close": 30}  # max price age, minutes
PAIRINGS = [("early", "p_team", "t24h"), ("team news", "p_xi", "t30m"), ("close", "p_xi", "close")]
EPS = 1e-4
RNG = np.random.default_rng(20261119)


# ---------------------------------------------------------------- market prices
def market_table(formats):
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    q = ",".join("?" * len(formats))
    links = pd.read_sql(
        f"SELECT l.format, l.match_id, l.market_id, l.team_1_runner, m.winner, m.inplay_ts, m.market_time "
        f"FROM links l JOIN markets m USING (market_id) WHERE l.format IN ({q})", con, params=list(formats))
    ticks = pd.read_sql(
        f"SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN links l ON l.market_id = t.market_id "
        f"WHERE t.inplay = 0 AND l.format IN ({q})", con, params=list(formats))
    con.close()
    start = links["inplay_ts"].astype("Float64")
    sched = pd.to_datetime(links["market_time"], utc=True, errors="coerce").astype("int64") // 10**6
    links["start_ts"] = start.fillna(sched).astype("int64")
    starts = links.drop_duplicates("market_id").set_index("market_id")["start_ts"]
    ticks = ticks[ticks["ltp"] > 1.0].sort_values("ts")
    ticks["start_ts"] = ticks["market_id"].map(starts)

    for name, minutes in MOMENTS.items():
        cut = ticks["start_ts"] - minutes * 60000
        last = ticks[ticks["ts"] <= cut].groupby(["market_id", "runner"]).last()[["ts", "ltp"]].unstack("runner")
        if last.empty:
            continue
        last.columns = [f"{a}_{b}" for a, b in last.columns]
        last = last.dropna(subset=["ltp_0", "ltp_1"])
        p0 = (1 / last["ltp_0"]) / (1 / last["ltp_0"] + 1 / last["ltp_1"])
        newest = last[["ts_0", "ts_1"]].max(axis=1)
        age_min = (last.index.map(starts) - minutes * 60000 - newest) / 60000.0
        links = links.merge(pd.DataFrame({"market_id": last.index, f"mkt0_{name}": p0.values,
                                          f"age_{name}": np.asarray(age_min)}), on="market_id", how="left")
    for name in MOMENTS:
        if f"mkt0_{name}" not in links:
            links[f"mkt0_{name}"] = np.nan
            links[f"age_{name}"] = np.nan
        p0 = links[f"mkt0_{name}"]
        # Probability for Cricsheet's team_1; stale prices -> NaN.
        links[f"mkt_{name}"] = np.where(links["team_1_runner"] == 0, p0, 1 - p0)
        links.loc[links[f"age_{name}"] > FRESH_WINDOW[name], f"mkt_{name}"] = np.nan
    links["y"] = np.where(links["winner"].isna(), np.nan, (links["winner"] == links["team_1_runner"]).astype(float))
    keep = ["format", "match_id", "market_id", "y"] + [f"mkt_{n}" for n in MOMENTS] + [f"age_{n}" for n in MOMENTS]
    return links[keep]


# ---------------------------------------------------------------- statistics
def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic(X, y, iters=50):
    """Newton-Raphson maximum likelihood. Returns (beta, standard errors, log-likelihood)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(len(beta)), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))))
    return beta, se, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p, y):
    return float(np.mean((np.asarray(p) - y) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def boot_ci(stat, n, reps=1000):
    vals = [stat(RNG.integers(0, n, n)) for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyse(df, model_col, mkt_col, split):
    d = df[df[model_col].notna() & df[mkt_col].notna() & df["y"].notna()]
    n = len(d)
    if n < 30:
        return None
    y, pm, px = d["y"].values, d[mkt_col].values, d[model_col].values
    diff = (px - y) ** 2 - (pm - y) ** 2
    res = {"n": n, "brier_model": brier(px, y), "brier_market": brier(pm, y),
           "ll_model": logloss(px, y), "ll_market": logloss(pm, y),
           "brier_diff": float(diff.mean()), "brier_diff_ci": boot_ci(lambda i: diff[i].mean(), n)}
    X_m = np.column_stack([np.ones(n), logit(pm)])
    X_b = np.column_stack([np.ones(n), logit(pm), logit(px)])
    _, _, ll_m = fit_logistic(X_m, y)
    beta, se, ll_b = fit_logistic(X_b, y)
    lr = 2 * (ll_b - ll_m)
    res.update(b_market=float(beta[1]), b_model=float(beta[2]), b_model_se=float(se[2]),
               lr_stat=float(lr), lr_p=float(chi2.sf(max(lr, 0.0), 1)))
    # Out of sample: fit on earlier matches, score later ones.
    train, test = d["date"].values < split, d["date"].values >= split
    if train.sum() >= 50 and test.sum() >= 30:
        bt, _, _ = fit_logistic(X_b[train], y[train])
        p_blend = 1 / (1 + np.exp(-X_b[test] @ bt))
        yt, pmt = y[test], pm[test]
        gain = (pmt - yt) ** 2 - (p_blend - yt) ** 2   # positive = blend better than market
        res.update(oos_n=int(test.sum()), oos_brier_market=brier(pmt, yt), oos_brier_blend=brier(p_blend, yt),
                   oos_gain=float(gain.mean()), oos_gain_ci=boot_ci(lambda i: gain[i].mean(), len(gain)))
    return res


# ---------------------------------------------------------------- report
def fmt_ci(ci):
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--split", default="2025-01-01", help="Out-of-sample: train before, test from this date")
    args = ap.parse_args()

    preds = pd.read_parquet(PRED)
    preds = preds[preds["format"].isin(args.formats)]
    mkt = market_table(args.formats)
    df = preds.merge(mkt, on=["format", "match_id"], how="inner")
    df["eligible"] = [classify_cricsheet_eligibility(f, c, [a, b]) is not None
                      for f, c, a, b in zip(df["format"], df["competition"], df["team_1"], df["team_2"])]
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    lines = [
        "# Model vs Market (Phase 2)", "",
        f"> Generated by `scripts/research_model_vs_market.py`. Matches since 2021-07 linked to Betfair and scored in Phase 1; "
        f"outcome = Betfair's settled winner. Out-of-sample split: train before {args.split}, test from it.", "",
        "Brier difference = model minus market (negative = model better). Blend: logit P = a + b_m logit(market) + b_x logit(model); "
        "b_x > 0 with LR p < 0.05 = the model adds information the market price lacks. OOS gain = market Brier minus blend Brier on held-out matches (positive = blend better).", "",
        "| Format | Subset | Pairing | n | Brier model | Brier market | Diff [95% CI] | b_market | b_model ± SE | LR p | OOS n | OOS gain [95% CI] |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    summary = []
    groups = [(f, df[df["format"] == f]) for f in args.formats] + [("all", df)]
    for name, g in groups:
        for subset, gs in (("all linked", g), ("eligible", g[g["eligible"]])):
            for pairing, model_col, moment in PAIRINGS:
                r = analyse(gs, model_col, f"mkt_{moment}", args.split)
                if not r:
                    continue
                summary.append({"format": name, "subset": subset, "pairing": pairing, **{k: v for k, v in r.items() if not k.endswith("_ci")}})
                oos = (f"{r['oos_n']} | {r['oos_gain']:+.4f} {fmt_ci(r['oos_gain_ci'])}" if "oos_n" in r else "– | –")
                lines.append(f"| {name} | {subset} | {pairing} | {r['n']} | {r['brier_model']:.4f} | {r['brier_market']:.4f} | "
                             f"{r['brier_diff']:+.4f} {fmt_ci(r['brier_diff_ci'])} | {r['b_market']:.2f} | "
                             f"{r['b_model']:+.2f} ± {r['b_model_se']:.2f} | {r['lr_p']:.3g} | {oos} |")
    coverage = {m: float(df[f"mkt_{m}"].notna().mean()) for m in MOMENTS}
    lines += ["", "Share of linked matches with a fresh market price: " +
              ", ".join(f"{m} {v:.0%}" for m, v in coverage.items()), ""]
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    pd.DataFrame(summary).to_csv(OUT_REPORT.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
