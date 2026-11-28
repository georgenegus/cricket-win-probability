"""
Training frame for the first-innings win predictor (Phase 1 of
markdowns/win_predictor/first_innings_win_predictor_plan.md).

StateBuilder labels only the chase (`won_match`, innings 2), and derives it from a score
comparison -- the source of the DLS mislabelling (dls_won_match_label_bug). First-innings rows
need their own label, taken from the match RESULT instead:

  y = 1 if the side batting first won, 0 if the chasing side won,

with the winner from Cricsheet's outcome (match metadata `winner`), which is right for DLS
and run-rate results too, and -- for tied matches, where `winner` is empty -- the super-over /
bowl-out winner (Cricsheet `outcome.eliminator`, read from the raw file only for ties, so the
cached metadata extractor is untouched).

Excluded (counted in `frame.attrs["excluded"]`):
  * no result / abandoned, and ties with no eliminator (no winner to learn from);
  * reduced-overs matches: the chase's target overs below the format's length. StateBuilder
    computes phase and balls_remaining against the full length, so these rows would be
    mis-stated; revisit once Phase 4 shows how many there are;
  * rows whose batting side is not the metadata's team_1 (sanity; expected 0).

Format / gender isolation: the frame is built per format from that format's own states and
metadata, filtered by spec(format)["gender"] -- never a hardcoded gender, never pooled across
genders (user decision 2026-11-20: men's and women's data are never shared).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Columns that are the answer in disguise (or only exist because innings 2 happened) and must
# never become first-innings features. assert_no_leakage() enforces this on any feature list.
DENY_LIST = frozenset({
    "final_first_innings_score",                    # the first-innings score regressor's target
    "won_match", "y",                               # outcomes
    "target", "target_runs", "runs_remaining", "required_run_rate",   # innings-2 quantities
    "winner", "win_margin", "win_type", "method",   # result metadata
})


def assert_no_leakage(feature_names: Iterable[str]) -> None:
    bad = sorted(set(feature_names) & DENY_LIST)
    if bad:
        raise ValueError(f"First-innings features include leaked columns: {bad}")


def load_tie_eliminators(format_type: str, match_ids: Iterable[str],
                         raw_dir: Path = PROJECT_ROOT / "data/raw") -> Dict[str, str]:
    """Super-over / bowl-out winners for the given (tied) matches, from the raw Cricsheet YAML."""
    import yaml
    try:
        from yaml import CSafeLoader as Loader
    except ImportError:
        from yaml import SafeLoader as Loader
    wanted = {str(m) for m in match_ids}
    out = {}
    if not wanted:
        return out
    for path in (Path(raw_dir) / format_type).rglob("*.yaml"):
        if path.stem not in wanted:
            continue
        with open(path, encoding="utf-8") as f:
            info = (yaml.load(f, Loader=Loader) or {}).get("info", {})
        elim = (info.get("outcome") or {}).get("eliminator") or (info.get("outcome") or {}).get("bowl_out")
        if elim:
            out[path.stem] = str(elim)
    return out


def match_labels(meta_df: pd.DataFrame, format_type: str, chase_target_overs: Optional[pd.Series] = None,
                 eliminators: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """One row per match: match_id, batting_first, y, toss_won_by_batting_first, excluded reason.

    chase_target_overs: match_id -> the chase's target overs (Cricsheet target.overs), used to
        drop reduced-overs matches. eliminators: match_id -> super-over winner for ties (looked up
        from the raw files when None)."""
    from src.data_processing.format_spec import spec

    sp = spec(format_type)
    m = meta_df.copy()
    m["match_id"] = m["match_id"].astype(str)
    if "gender" in m.columns:
        m = m[m["gender"] == sp["gender"]]
    tie_ids = m.loc[m["winner"].isna() & (m["win_type"] == "tie"), "match_id"].tolist()
    if eliminators is None:
        eliminators = load_tie_eliminators(format_type, tie_ids)
    winner = m["winner"].where(m["winner"].notna(), m["match_id"].map(eliminators))
    reason = pd.Series("", index=m.index)
    reason[m["win_type"].eq("no_result") | (winner.isna() & ~m["win_type"].eq("tie"))] = "no result"
    reason[winner.isna() & m["win_type"].eq("tie")] = "tie without a super-over winner"
    if chase_target_overs is not None:
        tov = m["match_id"].map(chase_target_overs.rename(lambda x: str(x)))
        reason[(reason == "") & tov.notna() & (tov < float(sp["total_overs"]))] = "reduced overs"
    out = pd.DataFrame({
        "match_id": m["match_id"].values,
        "batting_first": m["team_1"].astype(str).values,
        "chasing": m["team_2"].astype(str).values,
        "winner": winner.values,
        "y": np.where(winner.values == m["team_1"].values, 1.0, 0.0),
        "toss_won_by_batting_first": (m["toss_winner"].astype(str).values == m["team_1"].astype(str).values).astype(float),
        "excluded": reason.values,
    })
    winner_ok = (out["winner"].values == out["batting_first"].values) | (out["winner"].values == out["chasing"].values)
    out.loc[(out["excluded"] == "") & ~winner_ok & out["winner"].notna(), "excluded"] = "winner is neither team"
    return out


def first_innings_win_frame(states: pd.DataFrame, meta_df: pd.DataFrame, format_type: str,
                            eliminators: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Innings-1 rows of a StateBuilder output (one format), labelled with y. The returned
    frame carries attrs["excluded"] = {reason: matches}."""
    chase = states[states["innings"] == 2]
    tov = chase.groupby("match_id")["target_overs"].first() if "target_overs" in chase else None
    labels = match_labels(meta_df, format_type, tov, eliminators)
    s = states[states["innings"] == 1].copy()
    s["match_id"] = s["match_id"].astype(str)
    s = s.merge(labels, on="match_id", how="inner")
    wrong_side = s["batting_team"].astype(str) != s["batting_first"]
    counts = labels.loc[labels["excluded"] != "", "excluded"].value_counts().to_dict()
    if wrong_side.any():
        counts["batting side is not metadata team_1"] = int(s.loc[wrong_side, "match_id"].nunique())
    s = s[(s["excluded"] == "") & ~wrong_side].drop(columns=["excluded", "winner"])
    s.attrs["excluded"] = counts
    return s


MAX_RUNS_PER_BALL = 6.0   # legal-ball maximum; extras (no-ball sixes) on the final balls are rare and the final state is exact anyway
SQUAD_COLS = ["team_1_batting_squad_elo", "team_1_bowling_squad_elo",
              "team_2_batting_squad_elo", "team_2_bowling_squad_elo"]


def add_second_innings_matchup(frame: pd.DataFrame, player_elo_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """StateBuilder gives innings-1 rows only the innings-1 matchup (batting_squad_elo = side
    batting first's batting, bowling_squad_elo = chasing side's bowling) and drops the per-match
    squad columns. The chase is still to come, so add its matchup back:
      chase_batting_squad_elo     = team_2 (chasing side) batting squad rating
      defending_bowling_squad_elo = team_1 (side batting first) bowling squad rating
    team_1 bats first in every rating file (verified 2026-11-19), so no re-orientation is
    needed. Matches without squad ratings fall back to the team ratings (as StateBuilder does)."""
    out = frame.copy()
    if player_elo_df is not None and all(c in player_elo_df.columns for c in SQUAD_COLS):
        sq = player_elo_df[["match_id"] + SQUAD_COLS].drop_duplicates("match_id").copy()
        sq["match_id"] = sq["match_id"].astype(str)
        out = out.drop(columns=[c for c in ("chase_batting_squad_elo", "defending_bowling_squad_elo") if c in out])
        out = out.merge(sq.rename(columns={"team_2_batting_squad_elo": "chase_batting_squad_elo",
                                           "team_1_bowling_squad_elo": "defending_bowling_squad_elo"})
                        [["match_id", "chase_batting_squad_elo", "defending_bowling_squad_elo"]],
                        on="match_id", how="left")
    else:
        out["chase_batting_squad_elo"] = np.nan
        out["defending_bowling_squad_elo"] = np.nan
    out["chase_batting_squad_elo"] = out["chase_batting_squad_elo"].fillna(out["bowling_team_elo"]).astype(float)
    out["defending_bowling_squad_elo"] = out["defending_bowling_squad_elo"].fillna(out["batting_team_elo"]).astype(float)
    out.attrs = dict(frame.attrs)
    return out


def with_start_states(frame: pd.DataFrame, format_type: str) -> pd.DataFrame:
    """Adds one synthetic state per match BEFORE the first ball (StateBuilder rows are all
    post-delivery), so the model learns the pre-innings prior and the app's line can start at
    ball 0 -- the first-innings counterpart of batter_wpa._start_of_chase_states. Ratings,
    openers and the opening bowler are carried from the match's first row."""
    from src.data_processing.format_spec import spec

    total = float(spec(format_type)["total_balls"])
    first = frame.sort_values(["match_id", "over", "ball"], kind="stable").groupby("match_id", sort=False).head(1).copy()
    reset = {"runs_scored": 0, "wickets_lost": 0, "balls_faced": 0, "balls_remaining": total, "run_rate": 0.0,
             "recent_runs": 0.0, "recent_wickets": 0.0, "current_partnership_runs": 0.0, "over": 0, "ball": 0,
             "over_float": 0.0, "bowler_overs_bowled": 0.0, "bowler_balls_bowled": 0.0, "phase": "powerplay"}
    for col, val in reset.items():
        if col in first.columns:
            first[col] = val
    first["is_start_state"] = True
    out = pd.concat([first, frame.assign(is_start_state=False)], ignore_index=True)
    out = out.sort_values(["match_id", "is_start_state", "over", "ball"], ascending=[True, False, True, True],
                          kind="stable").reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    return out


def add_stacked_score(frame: pd.DataFrame, score_model) -> pd.DataFrame:
    """predicted_final_score from the first-innings score regressor (FirstInningsPredictor),
    OUT OF FOLD: each match is scored by the regressor fold model that never trained on it
    (score_model.match_to_fold); matches it never saw (live) use its final model. Terminal
    states (all out / last ball) are the score itself, and a prediction never falls below
    the runs already scored -- the same rules as FirstInningsPredictor.predict()."""
    out = frame.copy()
    df = out.copy()
    if "final_first_innings_score" not in df:
        df["final_first_innings_score"] = 0.0                 # the regressor's extractor reads its target column
    X, _ = score_model._extract_features_and_target(df)
    folds = df["match_id"].map(lambda m: score_model.match_to_fold.get(m, -1)).values
    pred = np.full(len(df), np.nan)
    for k, model in list(score_model.fold_models.items()) + [(-1, score_model.final_model)]:
        mask = folds == k
        if mask.any() and model is not None:
            pred[mask] = model.predict(X[mask])
    runs = df["runs_scored"].astype(float).values
    terminal = (df["wickets_lost"].astype(float).values >= 10) | (df["balls_remaining"].astype(float).values <= 0)
    # Physical cap (continuity fix, 2026-11-20): the regressor was off by 21-30 runs (90th percentile)
    # ONE BALL before the end in the Hundreds and women's ODI, when at most 6 can be scored off a ball.
    # Predicted remaining runs can never exceed MAX_RUNS_PER_BALL x balls left, so the late-innings
    # prediction (and the chase view built on it) cannot lurch on the final ball.
    cap = runs + MAX_RUNS_PER_BALL * df["balls_remaining"].astype(float).values
    pred = np.where(terminal, runs, np.minimum(np.maximum(pred, runs), cap))
    out["predicted_final_score"] = pred
    out.attrs = dict(frame.attrs)
    return out


def add_prematch_prob(frame: pd.DataFrame, format_type: str, prematch: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """p_prematch: the held-out pre-match prediction for each match, oriented to the side batting
    first (first_innings_continuity_fix_plan.md Phase 1). Built with research Phase 1's builder
    (historical_prematch.build: point-in-time ratings, venue and XIs; the chase model's fold that
    held the match out) over every match. `prematch` may be passed in (columns match_id, team_1,
    p_xi, p_team) to avoid rebuilding. p_xi where both XIs are rated, else p_team, else NaN."""
    import contextlib
    import io

    if prematch is None:
        from src.analysis.historical_prematch import build
        with contextlib.redirect_stdout(io.StringIO()):
            prematch = build(format_type, since="1900-01-01")[0]
    pm = prematch[["match_id", "team_1", "p_xi", "p_team"]].copy()
    pm["match_id"] = pm["match_id"].astype(str)
    pm["p1"] = pm["p_xi"].fillna(pm["p_team"])
    out = frame.drop(columns=[c for c in ("p_prematch",) if c in frame]).merge(
        pm[["match_id", "team_1", "p1"]].rename(columns={"team_1": "_pm_team_1"}), on="match_id", how="left")
    out["p_prematch"] = np.where(out["_pm_team_1"] == out["batting_team"].astype(str), out["p1"], 1 - out["p1"])
    out = out.drop(columns=["_pm_team_1", "p1"])
    out.attrs = dict(frame.attrs)
    return out


def chase_start_templates(states: pd.DataFrame, format_type: str) -> pd.DataFrame:
    """One start-of-chase state per match (scoreboard reset, the chasing side's real context),
    indexed by match_id -- batter_wpa._start_of_chase_states over the innings-2 rows."""
    from src.analysis.batter_wpa import _start_of_chase_states
    from src.data_processing.format_spec import spec

    chase = states[states["innings"] == 2].sort_values(["match_id", "over", "ball"], kind="stable")
    t = _start_of_chase_states(chase, spec(format_type)["balls_per_over"]).copy()
    t["match_id"] = t["match_id"].astype(str)
    return t.drop_duplicates("match_id").set_index("match_id", drop=False)


def add_chase_view(frame: pd.DataFrame, templates: pd.DataFrame, chase_model, format_type: str) -> pd.DataFrame:
    """chase_view (first_innings_continuity_fix_plan.md Phase 2): at every first-innings state,
    1 - what the CHASE model says at the start of the chase if the target were
    round(predicted_final_score) + 1. At a completed innings the predicted score is the actual
    score, so this is the chase model's real opening value (with the side batting first's sign).
    The chase model routes each match to the fold that held it out (predict_batch).
    Each distinct (match, target) is scored once."""
    from src.data_processing.format_spec import spec

    bpo = float(spec(format_type)["balls_per_over"])
    out = frame.copy()
    tgt = (np.round(out["predicted_final_score"].astype(float)) + 1).astype(int)
    out["_target"] = tgt.values
    pairs = out[["match_id", "_target"]].drop_duplicates()
    pairs = pairs[pairs["match_id"].isin(templates.index)]
    view = pd.Series(np.nan, index=pd.MultiIndex.from_frame(pairs), dtype=float)
    if len(pairs):
        st = templates.loc[pairs["match_id"].values].reset_index(drop=True)
        t = pairs["_target"].values.astype(float)
        balls = st["balls_remaining"].astype(float).values
        st["target"] = t
        st["runs_remaining"] = t
        st["required_run_rate"] = t / np.maximum(balls / bpo, 1e-9)
        if "target_runs" in st:
            st["target_runs"] = t
        view = pd.Series(1.0 - chase_model.predict_batch(st), index=pd.MultiIndex.from_frame(pairs))
    key = pd.MultiIndex.from_frame(out[["match_id", "_target"]])
    out["chase_view"] = view.reindex(key).values
    out = out.drop(columns=["_target"])
    out.attrs = dict(frame.attrs)
    return out


def mark_final_states(frame: pd.DataFrame) -> pd.DataFrame:
    """is_final_state: the last first-innings state of each match -- the innings is known to be
    over (the chase has begun), even when it ended with fewer than 10 wickets and balls left
    (~2.3% of men's T20 first innings: absent batters, curtailed innings). The model's boundary
    rule treats such a state as a completed innings, so the hand-over to the chase model holds
    for those matches too. Live, the feed sets the flag when the second innings starts."""
    out = frame.copy()
    play = ~out["is_start_state"].astype(bool) if "is_start_state" in out else pd.Series(True, index=out.index)
    last = play & (out.groupby("match_id").cumcount(ascending=False) == 0)
    # cumcount runs over every row of the match; the last row overall is the last played state
    out["is_final_state"] = last.values
    out.attrs = dict(frame.attrs)
    return out


def prepare_first_innings_frame(states: pd.DataFrame, meta_df: pd.DataFrame, player_elo_df: Optional[pd.DataFrame],
                                reg_model, chase_model, format_type: str,
                                prematch: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """The ONE frame builder (first_innings_continuity_fix_plan.md Phase 3) -- training, the
    regression gate and the app all call this, so they can never score different inputs:
    labels -> second-innings matchup -> start states -> stacked score -> p_prematch -> chase_view."""
    templates = chase_start_templates(states, format_type)
    f = first_innings_win_frame(states, meta_df, format_type)
    f = add_second_innings_matchup(f, player_elo_df)
    f = with_start_states(f, format_type)
    f = add_stacked_score(f, reg_model)
    f = add_prematch_prob(f, format_type, prematch)
    f = add_chase_view(f, templates, chase_model, format_type)
    f = mark_final_states(f)
    return f


def leakage_scan(frame: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    """Single-feature AUC of every numeric column at each match's FIRST first-innings ball.
    Before a ball is bowled nothing but pre-match information exists (a strong pre-match model
    reaches ~0.65 AUC), so any column far above that is suspected leakage. Returns the scan,
    sorted, with a `suspect` flag."""
    from sklearn.metrics import roc_auc_score

    first = frame.sort_values(["match_id", "over", "ball"]).groupby("match_id", sort=False).head(1)
    rows = []
    for col in first.select_dtypes(include=[np.number]).columns:
        if col in ("y", "innings") or first[col].nunique() < 2:
            continue
        x = first[col].astype(float)
        ok = x.notna()
        if ok.sum() < 50 or first.loc[ok, "y"].nunique() < 2:
            continue
        auc = roc_auc_score(first.loc[ok, "y"], x[ok])
        rows.append((col, max(auc, 1 - auc), col in DENY_LIST))
    out = pd.DataFrame(rows, columns=["column", "auc", "deny_listed"]).sort_values("auc", ascending=False)
    out["suspect"] = (out["auc"] > threshold) & ~out["deny_listed"]
    return out


def report(format_type: str, sample_matches: int = 600) -> dict:
    """Phase 1 verification for one format: label agreement with Cricsheet's outcome,
    exclusion counts, batting-first win rate, and a leakage scan on real states built the
    backtest way (build_replay_states) for the most recent `sample_matches` matches."""
    import contextlib
    import io

    from src.analysis.batter_wpa import build_replay_states
    from src.data_processing.format_spec import spec

    sp = spec(format_type)
    meta = pd.read_parquet(PROJECT_ROOT / f"data/processed/{format_type}_match_metadata.parquet")
    meta["match_id"] = meta["match_id"].astype(str)
    meta = meta[meta["gender"] == sp["gender"]]
    deliv = pd.read_parquet(PROJECT_ROOT / f"data/processed/{format_type}_cricket_data.parquet")
    deliv["match_id"] = deliv["match_id"].astype(str)
    deliv = deliv[deliv["match_id"].isin(set(meta["match_id"]))]
    tov = deliv[deliv["innings"] == 2].groupby("match_id")["target_overs"].first()
    labels = match_labels(meta, format_type, tov)
    kept = labels[labels["excluded"] == ""]
    agree = (kept["winner"] == np.where(kept["y"] == 1, kept["batting_first"], kept["chasing"])).mean()
    out = {"format": format_type, "matches": len(labels), "kept": len(kept),
           "excluded": labels.loc[labels["excluded"] != "", "excluded"].value_counts().to_dict(),
           "batting_first_win_rate": float(kept["y"].mean()), "label_agrees_with_winner": float(agree),
           "ties_resolved_by_super_over": int(((labels["excluded"] == "") & meta.set_index("match_id")
                                               .loc[labels["match_id"], "winner"].isna().values).sum())}
    recent = meta.sort_values("date")["match_id"].tail(sample_matches)
    sub = deliv[deliv["match_id"].isin(set(recent))]
    with contextlib.redirect_stdout(io.StringIO()):
        states = build_replay_states(sub, format_type)
    frame = first_innings_win_frame(states, meta[meta["match_id"].isin(set(recent))], format_type)
    scan = leakage_scan(frame)
    out["frame_rows"], out["frame_matches"] = len(frame), int(frame["match_id"].nunique())
    out["frame_excluded"] = frame.attrs.get("excluded", {})
    out["leakage_top"] = scan.head(8).round(3).to_dict("records")
    out["suspects"] = scan.loc[scan["suspect"], "column"].tolist()
    return out
