"""
Phase 9 of markdowns/win_predictor/test_match_win_predictor_plan.md: the Test model against the
Betfair three-way market. Read-only research; nothing here prices or places a bet.

    py scripts/research_tst_vs_market.py closing     # closing line vs the pre-match model (this fills Phase 4's baseline row d)
    py scripts/research_tst_vs_market.py inplay      # innings breaks and ball level, after aligning the two clocks

Closing line = the last traded price of each of the three runners before the market first goes
in-play (the start of day-1 play, so AFTER the toss), de-margined by normalising the implied
probabilities. It is compared with the post-toss pre-match model, which in Phase 4 turned out to be
the same model as the pre-toss one (neither the toss nor batting first earned a place), so the
information sets match: team Elo, home advantage and the trailing draw rate, with no team news.

The pre-match probabilities for these Tests are out of fold (random five folds, so a few come from
a model that saw LATER Tests): that flatters the model slightly, never the market.
"""
import argparse
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.tst_metrics import bootstrap_ci, brier_rows, log_loss_rows, paired_t, rps_rows  # noqa: E402

DB = ROOT / "data/processed/betfair_odds_tst.db"
RESULT = ROOT / "data/processed/research/tst_vs_market_closing.json"
CLASS = {"team_1": 0, "draw": 1, "team_2": 2}


def closing_frame() -> pd.DataFrame:
    """One row per linked, finished Test: market and model probabilities as (batted first, draw, batted second)."""
    con = sqlite3.connect(DB)
    links = pd.read_sql("SELECT l.*, m.first_inplay_ts, m.first_ts, m.status AS mstatus FROM links l JOIN markets m USING (market_id)", con)
    ticks = pd.read_sql("SELECT market_id, ts, runner, ltp FROM ticks ORDER BY market_id, ts", con)
    con.close()
    meta = pd.read_parquet(ROOT / "data/processed/tst_match_metadata.parquet", columns=["match_id", "date", "result_class", "exclude_reason", "team_1", "team_2"])
    meta["match_id"] = meta["match_id"].astype(str)
    prior = pd.read_parquet(ROOT / "data/processed/tst_prematch_oof.parquet")
    prior["match_id"] = prior["match_id"].astype(str)
    links["match_id"] = links["match_id"].astype(str)
    f = links.merge(meta, on="match_id").merge(prior, on="match_id")
    f = f[f["exclude_reason"] == ""]

    by_market = {m: g for m, g in ticks.groupby("market_id", sort=False)}
    rows = []
    for r in f.itertuples(index=False):
        g = by_market.get(r.market_id)
        if g is None or pd.isna(r.first_inplay_ts):
            continue
        pre = g[g["ts"] < r.first_inplay_ts]
        last = pre.groupby("runner")["ltp"].last()
        if len(last) < 3:
            continue
        implied = 1.0 / last.reindex(range(3)).to_numpy(float)
        p = implied / implied.sum()
        rows.append({"match_id": r.match_id, "date": r.date, "market_id": r.market_id, "overround": float(implied.sum()),
                     "n_pre_ticks": len(pre), "mk1": p[r.team_1_runner], "mkd": p[r.draw_runner], "mk2": p[r.team_2_runner],
                     "draw_ltp": float(last[r.draw_runner]),
                     "md1": r.p_team_1_win, "mdd": r.p_draw, "md2": r.p_team_2_win, "y": CLASS[r.result_class]})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def scores(p, y):
    return {"log_loss": float(log_loss_rows(p, y).mean()), "brier": float(brier_rows(p, y).mean()), "rps": float(rps_rows(p, y).mean())}


def logit_pool(a, b, w):
    """Weighted geometric pool of two three-way forecasts (w on `b`)."""
    z = (1 - w) * np.log(np.clip(a, 1e-9, 1)) + w * np.log(np.clip(b, 1e-9, 1))
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def closing():
    f = closing_frame()
    y = f["y"].to_numpy()
    mk = f[["mk1", "mkd", "mk2"]].to_numpy(float)
    md = f[["md1", "mdd", "md2"]].to_numpy(float)
    # Climatology and Elo-free reference: the share of each outcome in the Tests before this one.
    out = {"tests": len(f), "dates": [str(f["date"].min()), str(f["date"].max())],
           "draw_rate_actual": float((y == 1).mean()), "draw_rate_market": float(mk[:, 1].mean()), "draw_rate_model": float(md[:, 1].mean()),
           "mean_overround": float(f["overround"].mean()), "median_pre_ticks": float(f["n_pre_ticks"].median()),
           "market": scores(mk, y), "model": scores(md, y)}
    l_mk, l_md = log_loss_rows(mk, y), log_loss_rows(md, y)
    out["t_market_better_log_loss"] = round(paired_t(l_md, l_mk), 2)
    out["t_market_better_brier"] = round(paired_t(brier_rows(md, y), brier_rows(mk, y)), 2)
    out["t_market_better_rps"] = round(paired_t(rps_rows(md, y), rps_rows(mk, y)), 2)
    out["mean_log_loss_gap_model_minus_market"] = float((l_md - l_mk).mean())
    out["gap_95ci"] = [round(v, 4) for v in bootstrap_ci(l_md - l_mk)]

    # Does the model add anything to the market? Leave-one-out choice of the pool weight.
    grid = np.linspace(0, 1, 21)
    pooled_loo = np.empty(len(f))
    chosen = []
    for i in range(len(f)):
        keep = np.arange(len(f)) != i
        best = min(grid, key=lambda w: log_loss_rows(logit_pool(mk[keep], md[keep], w), y[keep]).mean())
        chosen.append(float(best))
        pooled_loo[i] = log_loss_rows(logit_pool(mk[i:i + 1], md[i:i + 1], best), y[i:i + 1])[0]
    out["pool_leave_one_out"] = {"log_loss": float(pooled_loo.mean()), "t_pool_better_than_market": round(paired_t(l_mk, pooled_loo), 2),
                                  "mean_weight_on_model": float(np.mean(chosen))}
    whole = min(grid, key=lambda w: log_loss_rows(logit_pool(mk, md, w), y).mean())
    out["best_weight_on_model_in_sample"] = float(whole)

    # By era and by size of disagreement.
    by_year = {}
    for yr, g in f.groupby(f["date"].astype(str).str[:4]):
        yy = g["y"].to_numpy()
        by_year[yr] = {"tests": len(g), "market": round(float(log_loss_rows(g[["mk1", "mkd", "mk2"]].to_numpy(float), yy).mean()), 4),
                       "model": round(float(log_loss_rows(g[["md1", "mdd", "md2"]].to_numpy(float), yy).mean()), 4)}
    out["by_year"] = by_year
    gap = np.abs(mk[:, 0] - md[:, 0] + (mk[:, 2] - md[:, 2])) / 2
    big = gap >= np.median(gap)
    out["larger_half_of_disagreements"] = {"tests": int(big.sum()), "market": float(l_mk[big].mean()), "model": float(l_md[big].mean()),
                                           "t_market_better": round(paired_t(l_md[big], l_mk[big]), 2)}
    out["draw_probability_by_decile_of_market"] = None
    d = pd.DataFrame({"mk": mk[:, 1], "md": md[:, 1], "act": (y == 1).astype(float)})
    d["bin"] = pd.qcut(d["mk"], 4, duplicates="drop")
    out["draw_probability_by_quartile_of_market"] = {str(k): {"n": int(len(g)), "market": round(g["mk"].mean(), 3), "model": round(g["md"].mean(), 3), "actual": round(g["act"].mean(), 3)}
                                                     for k, g in d.groupby("bin", observed=True)}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    f.to_parquet(ROOT / "data/processed/research/tst_vs_market_closing.parquet", index=False)
    print(json.dumps(out, indent=1))


MODEL_CACHE = ROOT / "data/processed/research/tst_vs_market_model_arrays.npz"
INPLAY_RESULT = ROOT / "data/processed/research/tst_vs_market_inplay.json"
POOL_GRID = np.linspace(0, 1, 11)


def model_arrays() -> dict:
    """Held-out per-ball predictions of the saved model for every Test, cached."""
    if MODEL_CACHE.exists():
        z = np.load(MODEL_CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    from src.models.tst_evaluation import score_saved_model
    s = score_saved_model()
    keep = {k: s[k] for k in ("code", "innings", "seq", "y", "bat_is_t1", "decided", "left", "p")}
    keep["ids"] = np.array(s["ids"])
    np.savez(MODEL_CACHE, **keep)
    return keep


def market_series(con, market_id, clock, runner_order):
    """Market probabilities on the play clock: (times, (ticks, 3) ordered team_1, draw, team_2)."""
    t = pd.read_sql("SELECT ts, runner, ltp FROM ticks WHERE market_id = ? ORDER BY ts", con, params=(market_id,))
    wide = t.pivot_table(index="ts", columns="runner", values="ltp", aggfunc="last").reindex(columns=[0, 1, 2]).ffill().dropna()
    ts = wide.index.to_numpy(float)
    keep = clock.inside(ts)
    imp = 1.0 / wide.to_numpy(float)[:, list(runner_order)]
    p = imp / imp.sum(axis=1, keepdims=True)
    return clock.compress(ts[keep]), p[keep]


def inplay():
    from src.analysis.tst_inplay_alignment import PlayClock, align_match

    arr = model_arrays()
    ids = [str(i) for i in arr["ids"]]
    code_of = {m: i for i, m in enumerate(ids)}
    d = pd.read_parquet(ROOT / "data/processed/tst_cricket_data.parquet", columns=["match_id", "innings", "delivery_seq", "dismissals"])
    d["match_id"] = d["match_id"].astype(str)
    key = pd.DataFrame({"match_id": [ids[c] for c in arr["code"]], "innings": arr["innings"].astype(int), "delivery_seq": arr["seq"]})
    wick = key.merge(d, on=["match_id", "innings", "delivery_seq"], how="left")["dismissals"].fillna(0).to_numpy() > 0
    del d, key

    con = sqlite3.connect(DB)
    links = pd.read_sql("SELECT l.*, m.last_ts, m.n_ticks FROM links l JOIN markets m USING (market_id)", con)
    status = pd.read_sql("SELECT * FROM status ORDER BY market_id, ts", con)
    st_by = {m: g for m, g in status.groupby("market_id")}
    meta = pd.read_parquet(ROOT / "data/processed/tst_match_metadata.parquet", columns=["match_id", "date"])
    meta["match_id"] = meta["match_id"].astype(str)
    date_of = dict(zip(meta["match_id"], meta["date"].astype(str)))

    # arrays are sorted by (code, innings, seq): slice by match
    code = arr["code"].astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    bounds = {int(code[s]): (int(s), int(e)) for s, e in zip(starts, np.r_[starts[1:], len(code)])}

    variants = {"clock": dict(use_shift=False, use_anchors=False), "shift": dict(use_shift=True, use_anchors=False),
                "full": dict(use_shift=True, use_anchors=True)}
    per_ball, per_match = [], []
    for r in links.itertuples(index=False):
        mid = str(r.match_id)
        if r.n_ticks == 0 or mid not in code_of:
            continue
        a, b = bounds[code_of[mid]]
        inn, p, bat_t1 = arr["innings"][a:b].astype(int), arr["p"][a:b].astype(float), arr["bat_is_t1"][a:b]
        g = st_by[r.market_id]
        clock = PlayClock(g["ts"].to_numpy(float), g["inplay"].to_numpy(int), float(r.last_ts))
        ts_c, mk = market_series(con, r.market_id, clock, (r.team_1_runner, r.draw_runner, r.team_2_runner))
        if len(ts_c) < 50:
            continue
        sections = []
        for k in np.unique(inn):
            m = inn == k
            sections.append({"k": int(k), "m": m, "p_bat": p[m, 0], "wickets": wick[a:b][m].astype(int), "bat_is_t1": bool(bat_t1[m][0])})
        row = {"match_id": mid, "date": date_of.get(mid, ""), "balls": int(b - a), "innings": len(sections), "play_hours": clock.total / 3.6e6}
        for name, kw in variants.items():
            times, diag = align_match(clock, ts_c, mk, sections, **kw)
            pm = np.empty((b - a, 3))
            for sec, t in zip(sections, times):
                j = np.clip(np.searchsorted(ts_c, t, side="right") - 1, 0, len(ts_c) - 1)
                q = mk[j]
                pm[sec["m"]] = q if sec["bat_is_t1"] else q[:, ::-1]
            per_ball.append((name, mid, pm))
            if name == "full":
                tfull = np.empty(b - a)
                for sec, t in zip(sections, times):
                    tfull[sec["m"]] = t
                row["_times"], row["_ts"], row["_mk"], row["_bat_t1"] = tfull, ts_c, mk, bat_t1
            row[f"{name}_anchored"] = int(sum(dg[0] for dg in diag))
            row[f"{name}_wickets"] = int(sum(dg[1] for dg in diag))
            row[f"{name}_shifts"] = [round(dg[2], 1) for dg in diag]
            row[f"{name}_clarity"] = [round(dg[3], 2) for dg in diag]
        row["_slice"] = (a, b)
        per_match.append(row)
    con.close()
    summarise_inplay(arr, per_ball, per_match)


def summarise_inplay(arr, per_ball, per_match):
    from collections import defaultdict
    pm_by = {r["match_id"]: r for r in per_match}
    by_var = defaultdict(dict)
    for name, mid, pm in per_ball:
        by_var[name][mid] = pm
    res = {"tests_with_market_data": len(per_match)}
    cov = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in per_match])
    cov["share"] = cov["full_anchored"] / cov["full_wickets"].clip(lower=1)
    res["coverage"] = {"wickets": int(cov["full_wickets"].sum()), "anchored": int(cov["full_anchored"].sum()),
                       "share_of_wickets": round(float(cov["full_anchored"].sum() / cov["full_wickets"].sum()), 3),
                       "tests_with_at_least_half_anchored": int((cov["share"] >= 0.5).sum()),
                       "tests_with_at_least_three_quarters": int((cov["share"] >= 0.75).sum()),
                       "median_abs_shift_minutes": float(np.median(np.abs(np.concatenate([np.array(x, float) for x in cov["full_shifts"]]))))}
    aligned = set(cov.loc[cov["share"] >= 0.5, "match_id"])

    def score(mids, variant, where):
        """Per-Test mean loss for model and market over the chosen deliveries."""
        lm, lk, bm, bk, rm, rk, used = [], [], [], [], [], [], []
        for mid in mids:
            a, b = pm_by[mid]["_slice"]
            sel = where(a, b)
            if sel is None or not sel.any():
                continue
            p, q = arr["p"][a:b][sel].astype(float), np.clip(by_var[variant][mid][sel], 1e-6, 1)
            q = q / q.sum(axis=1, keepdims=True)
            y = arr["y"][a:b][sel].astype(int)
            lm.append(log_loss_rows(p, y).mean())
            lk.append(log_loss_rows(q, y).mean())
            bm.append(brier_rows(p, y).mean())
            bk.append(brier_rows(q, y).mean())
            rm.append(rps_rows(p, y).mean())
            rk.append(rps_rows(q, y).mean())
            used.append(mid)
        lm, lk, bm, bk, rm, rk = map(np.array, (lm, lk, bm, bk, rm, rk))
        return {"tests": len(used), "model_log_loss": round(float(lm.mean()), 4), "market_log_loss": round(float(lk.mean()), 4),
                "model_brier": round(float(bm.mean()), 4), "market_brier": round(float(bk.mean()), 4),
                "model_rps": round(float(rm.mean()), 4), "market_rps": round(float(rk.mean()), 4),
                "t_market_better_log_loss": round(paired_t(lm, lk), 2), "t_market_better_brier": round(paired_t(bm, bk), 2),
                "t_market_better_rps": round(paired_t(rm, rk), 2), "gap_log_loss_model_minus_market": round(float((lm - lk).mean()), 4)}

    live = lambda a, b: ~arr["decided"][a:b]
    res["ball_level_aligned_not_decided"] = {v: score(sorted(aligned), v, live) for v in ("clock", "shift", "full")}
    res["ball_level_all_linked_not_decided_full"] = score(sorted(pm_by), "full", live)
    for k in (1, 2, 3, 4):
        res[f"ball_level_innings_{k}_aligned_full"] = score(sorted(aligned), "full", lambda a, b, k=k: (arr["innings"][a:b] == k) & ~arr["decided"][a:b])

    def break_mask(k):
        def f(a, b):
            inn = arr["innings"][a:b]
            if not (inn == k + 1).any():
                return None
            m = np.zeros(b - a, bool)
            m[np.flatnonzero(inn == k)[-1]] = True
            return m
        return f

    for k in (1, 2, 3):
        res[f"innings_break_{k}_aligned"] = {v: score(sorted(aligned), v, break_mask(k)) for v in ("clock", "shift", "full")}
        res[f"innings_break_{k}_all_linked_full"] = score(sorted(pm_by), "full", break_mask(k))

    # How closely the two forecasts of P(batting side wins) agree once aligned (not an accuracy measure).
    res["mean_abs_difference_in_p_bat_win"] = {
        v: round(float(np.mean([np.abs(arr["p"][pm_by[m]["_slice"][0]:pm_by[m]["_slice"][1]][:, 0] - by_var[v][m][:, 0]).mean() for m in sorted(aligned)])), 4)
        for v in ("clock", "shift", "full")}

    # Does a pool of model and market beat the market alone? The weight is chosen on other Tests (5 folds).
    mids = sorted(aligned)
    table = np.zeros((len(mids), len(POOL_GRID)))
    for i, m in enumerate(mids):
        a, b = pm_by[m]["_slice"]
        sel = ~arr["decided"][a:b]
        p, q, y = arr["p"][a:b][sel].astype(float), np.clip(by_var["full"][m][sel], 1e-6, 1), arr["y"][a:b][sel].astype(int)
        q = q / q.sum(axis=1, keepdims=True)
        for j, w in enumerate(POOL_GRID):
            table[i, j] = log_loss_rows(logit_pool(q, p, w), y).mean()
    folds = np.arange(len(mids)) % 5
    cv = np.empty(len(mids))
    chosen = []
    for f in range(5):
        best = int(np.argmin(table[folds != f].mean(axis=0)))
        chosen.append(float(POOL_GRID[best]))
        cv[folds == f] = table[folds == f, best]
    res["pool_ball_level"] = {"tests": len(mids), "market_only": round(float(table[:, 0].mean()), 4), "pool_cross_validated": round(float(cv.mean()), 4),
                              "t_pool_better_than_market": round(paired_t(table[:, 0], cv), 2), "weights_on_model_by_fold": chosen,
                              "in_sample_log_loss_by_weight": {f"{w:.1f}": round(float(table[:, j].mean()), 4) for j, w in enumerate(POOL_GRID)}}
    # Look-ahead check. If the alignment places a ball LATER than it really was, the market sees some of what
    # came after it and looks better than it should. Moving the market reading earlier or later by `lag`
    # minutes shows where the market scores best; a minimum at a negative lag would mean look-ahead.
    lag = {}
    for L in (-60, -30, -15, 0, 15, 30, 60):
        row_l = {}
        for label, where in (("ball_level", live), ("break_1", break_mask(1)), ("break_2", break_mask(2)), ("break_3", break_mask(3)), ("innings_4", lambda a, b: (arr["innings"][a:b] == 4) & ~arr["decided"][a:b])):
            lk, used = [], 0
            for m in sorted(aligned):
                a, b = pm_by[m]["_slice"]
                sel = where(a, b)
                if sel is None or not sel.any():
                    continue
                r = pm_by[m]
                j = np.clip(np.searchsorted(r["_ts"], r["_times"][sel] + L * 60000.0, side="right") - 1, 0, len(r["_ts"]) - 1)
                q = r["_mk"][j]
                q = q if False else np.where(r["_bat_t1"][sel][:, None], q, q[:, ::-1])
                q = np.clip(q, 1e-6, 1)
                q = q / q.sum(axis=1, keepdims=True)
                lk.append(log_loss_rows(q, arr["y"][a:b][sel].astype(int)).mean())
            row_l[label] = round(float(np.mean(lk)), 4)
        lag[str(L)] = row_l
    res["market_log_loss_by_lag_minutes"] = lag
    res["per_test_coverage"] = cov[["match_id", "date", "balls", "innings", "play_hours", "full_wickets", "full_anchored", "share", "full_shifts"]].to_dict("records")
    INPLAY_RESULT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_test_coverage"}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["closing", "inplay"])
    {"closing": closing, "inplay": inplay}[ap.parse_args().stage]()
