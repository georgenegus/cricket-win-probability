"""
Point-in-time pre-match predictions for historical matches
(markdowns/betting/betfair_historical_research_plan.md, Phase 1).

For every match since --since, the pre-match win probability the model WOULD HAVE GIVEN before
the match, built exactly like PreMatchPredictor.predict (two toss scenarios, target = venue
first-innings average, averaged 50/50) but with nothing the model couldn't have known then:

  * team Elo: the pre-match ratings recorded per match in <fmt>_elo_ratings.parquet;
  * venue: the point-in-time venue average / chase rate per match in <fmt>_venue_features.parquet
    (built from earlier matches only), not today's venue_lookup;
  * XI: the actual XIs' squad Elo the model trained on (<fmt>_player_elo_ratings.parquet);
  * model: the fold model that HELD THIS MATCH OUT (XGBWinProbabilityModel.match_to_fold, as
    predict_batch does) plus its calibrator -- never the 5-fold ensemble PreMatchPredictor uses
    live (4 of whose 5 folds trained on any given historical match). Matches newer than the
    model's training go to its final model, which never saw them either.

Four probabilities per match, each P(team_1 wins):
  p_team       team Elo only, the match's real competition code     (a day out, before team news)
  p_xi         + both actual XIs' squad Elo, real competition code  (at team news)
  p_team_live  as p_team but with the competition code PreMatchPredictor sends live
  p_xi_live    as p_xi   but with the live competition code
The *_live pair measures the live predictor's competition-code shortcut: it sends "t20s" for
every T20-family match (IPL, BBL, WBBL, ...) although `competition` is a trained feature.

Caveat: fold models are trained on matches from every season, so a fold model scoring a 2022
match has learned from later seasons (never from the match itself). A strict time-split variant
is a separate check, listed in the research plan.

    py -m src.analysis.historical_prematch                       # all formats since 2021-07-01
    py -m src.analysis.historical_prematch --formats t20 --check # + accuracy and consistency checks

Output: data/processed/research/prematch_predictions.parquet (one row per format + match).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.format_spec import spec

FORMATS = ("t20", "od", "hnd", "t20w", "odw", "hndw")
OUT_PATH = Path("data/processed/research/prematch_predictions.parquet")
SQUAD_COLS = ["team_1_batting_squad_elo", "team_1_bowling_squad_elo",
              "team_2_batting_squad_elo", "team_2_bowling_squad_elo"]


def live_competition_code(fmt):
    """What PreMatchPredictor.predict puts in the `competition` field today."""
    return "hnd" if fmt == "hnd" else ("odis" if fmt == "od" else "t20s")


def _load_inputs(fmt, since):
    proc = Path("data/processed")
    meta = pd.read_parquet(proc / f"{fmt}_match_metadata.parquet",
                           columns=["match_id", "date", "competition", "team_1", "team_2", "winner"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta = meta[meta["date"].astype(str) >= since].copy()

    elo = pd.read_parquet(proc / f"{fmt}_elo_ratings.parquet",
                          columns=["match_id", "team_1", "team_2", "team_1_elo", "team_2_elo"])
    elo["match_id"] = elo["match_id"].astype(str)
    elo = elo.drop_duplicates("match_id").rename(columns={"team_1": "elo_team_1", "team_2": "elo_team_2"})

    venue = pd.read_parquet(proc / f"{fmt}_venue_features.parquet",
                            columns=["match_id", "venue_avg_first_innings_score", "venue_chase_success_rate"])
    venue["match_id"] = venue["match_id"].astype(str)

    squads = pd.read_parquet(proc / f"{fmt}_player_elo_ratings.parquet", columns=["match_id"] + SQUAD_COLS)
    squads["match_id"] = squads["match_id"].astype(str)
    squads = squads.drop_duplicates("match_id")

    df = (meta.merge(elo, on="match_id", how="inner")
              .merge(venue.drop_duplicates("match_id"), on="match_id", how="left")
              .merge(squads, on="match_id", how="left"))
    # Orientation: the Elo file's team_1 should be metadata's team_1; swap where it isn't.
    swapped = (df["elo_team_1"] == df["team_2"]) & (df["elo_team_2"] == df["team_1"])
    df.loc[swapped, ["team_1_elo", "team_2_elo"]] = df.loc[swapped, ["team_2_elo", "team_1_elo"]].values
    a, b = SQUAD_COLS[:2], SQUAD_COLS[2:]
    df.loc[swapped, a + b] = df.loc[swapped, b + a].values
    mismatched = ~(((df["elo_team_1"] == df["team_1"]) & (df["elo_team_2"] == df["team_2"])) | swapped)
    return df[~mismatched].reset_index(drop=True), int(mismatched.sum())


def _states(df, fmt, with_xi, live_comp):
    """Two chase states per match (team_1 chasing, team_2 chasing), as PreMatchPredictor."""
    s = spec(fmt)
    total_balls, bpo, overs = float(s["total_balls"]), float(s["balls_per_over"]), float(s["total_overs"])
    target = df["venue_avg_first_innings_score"].fillna(float(s["default_venue_score"])).astype(float)
    comp = live_competition_code(fmt) if live_comp else df["competition"].astype(str)
    rows = []
    for chaser, setter in ((1, 2), (2, 1)):
        st = pd.DataFrame({
            "match_id": df["match_id"].values,
            "runs_remaining": target.values, "balls_remaining": total_balls, "wickets_lost": 0.0,
            "required_run_rate": (target / (total_balls / bpo)).values, "run_rate": 0.0,
            "target": target.values, "phase": "powerplay",
            "batting_team_elo": df[f"team_{chaser}_elo"].values, "bowling_team_elo": df[f"team_{setter}_elo"].values,
            "elo_diff": (df[f"team_{chaser}_elo"] - df[f"team_{setter}_elo"]).values,
            "batter_elo": 1500.0, "bowler_elo": 1500.0, "player_elo_diff": 0.0,
            "venue_avg_first_innings_score": target.values,
            "competition": comp if isinstance(comp, str) else comp.values,
            "total_overs": overs, "target_overs": overs, "innings": 2,
            "won_match": 0,  # unused label column some feature paths expect
        })
        if not live_comp:  # live doesn't pass it (model default 0.45); point-in-time value otherwise
            st["venue_chase_success_rate"] = df["venue_chase_success_rate"].fillna(0.45).values
        if with_xi:
            bat = df[f"team_{chaser}_batting_squad_elo"]
            bowl = df[f"team_{setter}_bowling_squad_elo"]
            st["batting_squad_elo"] = bat.values
            st["bowling_squad_elo"] = bowl.values
            st["squad_elo_diff"] = (bat - bowl).values
        st["_chaser"] = chaser
        rows.append(st)
    return pd.concat(rows, ignore_index=True)


def _score(model, df, fmt, with_xi, live_comp):
    """P(team_1 wins) per match = 0.5 * P(team_1 chases successfully) + 0.5 * (1 - P(team_2 does))."""
    sub = df[df[SQUAD_COLS].notna().all(axis=1)] if with_xi else df
    if sub.empty:
        return pd.Series(np.nan, index=df.index)
    st = _states(sub, fmt, with_xi, live_comp)
    p = model.predict_batch(st.drop(columns=["_chaser"]))
    n = len(sub)
    p1_chases, p2_chases = p[:n], p[n:]
    out = pd.Series(np.nan, index=df.index)
    out.loc[sub.index] = 0.5 * p1_chases + 0.5 * (1.0 - p2_chases)
    return out


def build(fmt, since="2021-07-01"):
    from src.models.xgb_win_probability import XGBWinProbabilityModel

    df, mismatched = _load_inputs(fmt, since)
    model = XGBWinProbabilityModel(format_type=fmt)
    model.fit(None, cache_path=f"data/processed/{fmt}_xgb_models.pkl")
    out = df[["match_id", "date", "competition", "team_1", "team_2", "winner",
              "team_1_elo", "team_2_elo", "venue_avg_first_innings_score"]].copy()
    out.insert(0, "format", fmt)
    out["date"] = out["date"].astype(str).str[:10]
    out["fold"] = [model.match_to_fold.get(m, -1) for m in df["match_id"]]
    out["has_xi"] = df[SQUAD_COLS].notna().all(axis=1)
    out["p_team"] = _score(model, df, fmt, with_xi=False, live_comp=False)
    out["p_xi"] = _score(model, df, fmt, with_xi=True, live_comp=False)
    out["p_team_live"] = _score(model, df, fmt, with_xi=False, live_comp=True)
    out["p_xi_live"] = _score(model, df, fmt, with_xi=True, live_comp=True)
    w = out["winner"].astype(str)
    out["team_1_won"] = np.where(w == out["team_1"], 1.0, np.where(w == out["team_2"], 0.0, np.nan))
    return out.round({c: 4 for c in ("p_team", "p_xi", "p_team_live", "p_xi_live")}), model, df, mismatched


def _check(fmt, out, model, df, mismatched):
    """Accuracy per variant + batch-vs-single consistency on a sample (fold choice included)."""
    print(f"\n== {fmt}: {len(out):,} matches since {out['date'].min()} "
          f"(held-out fold {int((out['fold'] >= 0).sum()):,}, unseen -> final model {int((out['fold'] < 0).sum()):,}, "
          f"dropped for team mismatch {mismatched}) | with XIs {int(out['has_xi'].sum()):,}")
    y = out["team_1_won"]
    for col in ("p_team", "p_xi", "p_team_live", "p_xi_live"):
        ok = y.notna() & out[col].notna()
        p, t = out.loc[ok, col].clip(1e-6, 1 - 1e-6), y[ok]
        brier = float(((p - t) ** 2).mean())
        ll = float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())
        print(f"   {col:<12} n={int(ok.sum()):>5}  Brier {brier:.4f}  log loss {ll:.4f}")
    # The batch path must match the single-state path PreMatchPredictor's logic uses.
    sample = df.sample(min(15, len(df)), random_state=0)
    worst = 0.0
    for idx, r in sample.iterrows():
        st = _states(df.loc[[idx]], fmt, with_xi=False, live_comp=False)
        singles = [model.predict(st.iloc[i].drop("_chaser"))["win_probability"] for i in range(2)]
        p_single = 0.5 * singles[0] + 0.5 * (1 - singles[1])
        worst = max(worst, abs(p_single - out.loc[idx, "p_team"]))
    print(f"   batch vs single-state max difference on {len(sample)} matches: {worst:.4f}")
    assert worst < 2e-3, "batch predictions disagree with single-state predictions"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--since", default="2021-07-01")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    frames = []
    for fmt in args.formats:
        out, model, df, mismatched = build(fmt, args.since)
        if args.check:
            _check(fmt, out, model, df, mismatched)
        frames.append(out)
        del model
    result = pd.concat(frames, ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and set(args.formats) != set(FORMATS):  # partial run: replace those formats only
        old = pd.read_parquet(OUT_PATH)
        result = pd.concat([old[~old["format"].isin(args.formats)], result], ignore_index=True)
    result.to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {len(result):,} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
