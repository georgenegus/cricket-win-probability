"""
First-innings win predictor (Phase 2 of markdowns/win_predictor/first_innings_win_predictor_plan.md):
P(the side batting first wins) at any point of the first innings.

A subclass of XGBWinProbabilityModel so it reuses fit() unchanged -- GroupKFold by match,
out-of-fold isotonic calibrators, final model, pooling (hnd <- t20, hndw <- t20w, same gender
only), the pickle schema -- and overrides only what is chase-specific:

  * features: the chase model's are built around a target ("need X off Y"). In the first
    innings half the match is still to come, so the score only means something against par
    and against what the chasing side is likely to do with it:
      - scoreboard and momentum;
      - resources and projections: expected runs still to come (empirical DLS table where one
        exists), projected total, the score regressor's OUT-OF-FOLD predicted final score
        (add_stacked_score), each relative to the venue's par;
      - both matchups at full weight -- innings 1 (side batting first's batting vs chasing
        bowling) AND innings 2 still to come (chasing batting vs side batting first's bowling)
        -- unlike the chase model, team strength does not decay away, because the second
        innings has not started;
      - the batters at the crease and the bowler, fading as the innings runs out of balls;
      - competition, toss.
  * target: `y` (side batting first won, from the match result -- first_innings_win_states).
  * monotone constraints for every format, kept when pooling (KEEP_MONOTONE_WHEN_POOLED).
  * predict / predict_batch: no chase boundary short-circuits (an innings-1 state is never
    decided -- the chase is still to come); single-state prediction goes through the batch path.

Inputs: a first_innings_win_frame() output passed through add_second_innings_matchup(),
with_start_states() and (optionally) add_stacked_score().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_processing.first_innings_win_states import DENY_LIST, assert_no_leakage
from src.data_processing.format_spec import POOL_SOURCE
from src.models.xgb_win_probability import XGBWinProbabilityModel

T20_COMPETITIONS = {  # = XGBWinProbabilityModel's map (kept identical)
    "bbl": 0, "bpl": 1, "cpl": 2, "ctc": 3, "ilt": 4, "ipl": 5, "ipt": 6, "lpl": 7, "mct": 8, "mlc": 9,
    "msl": 10, "npl": 11, "ntb": 12, "psl": 13, "sat": 14, "ssm": 15, "t20s": 16,
    "wbb": 17, "wpl": 18, "cec": 19, "wsl": 20, "wtb": 21, "blz": 22, "wtc": 23,
}
OD_COMPETITIONS = {"odc": 0, "odis": 1, "odms": 2, "rlc": 3, "sft": 4, "rhf": 5, "wod": 6}


# first_innings_continuity_fix_plan.md Phase 6: share of the innings over which the model is blended
# towards its neighbour at each join (the pre-match model at the start, the chase model at the end).
# 0.0 = exact anchors at the boundary states only. Chosen per format by scripts/fi_ramp_sweep.py.
# Selected 2026-11-20 by scripts/fi_ramp_sweep.py (outputs/research/first_innings_ramp_sweep.md), after the
# physical cap on the predicted final score: the shortest ramp whose median first- and last-ball jumps are
# within 2x the mean middle-overs ball-to-ball move, at overall Brier within +0.002 of no ramp.
RAMP_FRACTION = {"t20": 0.05, "t20w": 0.05, "od": 0.10, "odw": 0.10, "hnd": 0.25, "hndw": 0.10}


def blend_neighbours(raw, balls_remaining, total_balls, p_prematch, chase_view, final, ramp_balls):
    """Blend the model's raw probabilities towards the neighbouring models at the two joins.

    Over the first `ramp_balls` balls the weight on the pre-match probability falls linearly from
    1 (before ball 1) to 0; over the last `ramp_balls` balls the weight on the chase view rises
    linearly from 0 to 1 (1 at the final ball, and for any state flagged `final`: the innings is
    over). With ramp_balls == 0 only the boundary states themselves are replaced. Where a
    neighbour value is missing the raw probability stands. All arguments are numpy arrays except
    the scalars total_balls and ramp_balls."""
    raw = np.asarray(raw, float)
    rem = np.asarray(balls_remaining, float)
    faced = total_balls - rem
    final = np.asarray(final, bool)
    k = float(ramp_balls)
    if k > 0:
        w_start = np.clip(1.0 - faced / k, 0.0, 1.0)
        w_end = np.clip(1.0 - rem / k, 0.0, 1.0)
    else:
        w_start = (faced <= 0).astype(float)
        w_end = (rem <= 0).astype(float)
    w_end = np.where(final, 1.0, w_end)
    w_start = np.where(final, 0.0, w_start)
    pre = np.asarray(p_prematch, float)
    chase = np.asarray(chase_view, float)
    has_pre, has_chase = ~np.isnan(pre), ~np.isnan(chase)
    w_start = np.where(has_pre, w_start, 0.0)
    w_end = np.where(has_chase, w_end, 0.0)
    total_w = w_start + w_end
    scale = np.where(total_w > 1.0, 1.0 / np.maximum(total_w, 1e-12), 1.0)      # ramps never overlap in a real innings
    w_start, w_end = w_start * scale, w_end * scale
    return (1.0 - w_start - w_end) * raw + w_start * np.nan_to_num(pre) + w_end * np.nan_to_num(chase)


class FirstInningsWinModel(XGBWinProbabilityModel):
    KEEP_MONOTONE_WHEN_POOLED = True
    # first_innings_continuity_fix_plan.md Phase 4: before the first ball return the pre-match
    # model's probability exactly; once the innings is complete return the chase model's view
    # exactly -- the joins with the neighbouring models are continuous by construction.
    ANCHOR_BOUNDARIES = True

    MONOTONE_POSITIVE_FEATURES = frozenset({
        "runs_scored", "resources_remaining", "projected_total", "projected_minus_par",
        "predicted_final_score", "predicted_minus_par", "wickets_in_hand",
        "batting_team_elo", "elo_diff", "phase_elo_diff",
        "batting_squad_elo", "defending_bowling_squad_elo", "inn1_squad_diff",
        "p_prematch", "p_prematch_logit", "chase_view", "chase_view_logit",
    })
    MONOTONE_NEGATIVE_FEATURES = frozenset({
        "wickets_lost", "bowling_team_elo", "bowling_squad_elo", "chase_batting_squad_elo", "inn2_squad_diff",
    })

    def _pool_hyperparams(self):
        """A pooled fit (hnd, hndw) uses THIS model's settings (swept / inherited in Phase 3),
        not the chase model's defaults the parent would substitute."""
        return self

    def _build_monotone_constraints(self, columns):
        return tuple(1 if c in self.MONOTONE_POSITIVE_FEATURES else -1 if c in self.MONOTONE_NEGATIVE_FEATURES else 0
                     for c in columns)

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        sp = self._spec
        total = float(sp["total_balls"])
        f = pd.DataFrame(index=df.index)
        num = lambda col, default=0.0: (df[col] if col in df else pd.Series(default, index=df.index)).astype(float).fillna(default)

        # scoreboard + momentum
        f["runs_scored"] = num("runs_scored")
        f["wickets_lost"] = num("wickets_lost")
        f["wickets_in_hand"] = 10.0 - f["wickets_lost"]
        f["balls_remaining"] = num("balls_remaining", total)
        f["balls_faced"] = total - f["balls_remaining"]
        f["run_rate"] = num("run_rate")
        f["phase_encoded"] = df["phase"].map({"powerplay": 0, "middle": 1, "death": 2}).fillna(0).astype(int) \
            if "phase" in df else 0
        f["recent_runs"] = num("recent_runs")
        f["recent_wickets"] = num("recent_wickets")
        f["current_partnership_runs"] = num("current_partnership_runs")

        # resources, projections, par
        f["resources_remaining"] = self._lookup_empirical_runs_remaining_batch(f["balls_remaining"], f["wickets_lost"]).values
        f["projected_total"] = f["runs_scored"] + f["resources_remaining"]
        par = num("venue_avg_first_innings_score", float(sp["default_venue_score"]))
        f["venue_avg_first_innings_score"] = par
        f["venue_chase_success_rate"] = num("venue_chase_success_rate", 0.45)
        f["projected_minus_par"] = f["projected_total"] - par
        if "predicted_final_score" in df:
            f["predicted_final_score"] = num("predicted_final_score")
            f["predicted_minus_par"] = f["predicted_final_score"] - par

        # both matchups, full weight (the chase is still to come)
        bat, bowl = num("batting_team_elo", 1500.0), num("bowling_team_elo", 1500.0)
        f["batting_team_elo"], f["bowling_team_elo"] = bat, bowl
        f["elo_diff"] = bat - bowl
        f["phase_elo_diff"] = num("phase_elo_diff") if "phase_elo_diff" in df else f["elo_diff"]
        f["batting_squad_elo"] = num("batting_squad_elo", np.nan).fillna(bat) if "batting_squad_elo" in df else bat
        f["bowling_squad_elo"] = num("bowling_squad_elo", np.nan).fillna(bowl) if "bowling_squad_elo" in df else bowl
        f["chase_batting_squad_elo"] = df["chase_batting_squad_elo"].astype(float).fillna(bowl) \
            if "chase_batting_squad_elo" in df else bowl
        f["defending_bowling_squad_elo"] = df["defending_bowling_squad_elo"].astype(float).fillna(bat) \
            if "defending_bowling_squad_elo" in df else bat
        f["inn1_squad_diff"] = f["batting_squad_elo"] - f["bowling_squad_elo"]
        f["inn2_squad_diff"] = f["chase_batting_squad_elo"] - f["defending_bowling_squad_elo"]

        # players at the crease, fading with the balls left in this innings
        fade = (f["balls_remaining"] / total).clip(0, 1)
        for col in ("batter_elo", "non_striker_elo", "bowler_elo"):
            f[col] = 1500.0 + (num(col, 1500.0) - 1500.0) * fade
        f["player_elo_diff"] = num("player_elo_diff") * fade
        f["player_recent_form_diff"] = num("player_recent_form_diff") * fade

        # context
        comp_map, default = (OD_COMPETITIONS, 1.0) if self.format_type in ("od", "odw") else (T20_COMPETITIONS, 16.0)
        f["competition_encoded"] = df["competition"].astype(str).map(comp_map).fillna(default).astype(float) \
            if "competition" in df else default
        f["toss_won_by_batting_first"] = num("toss_won_by_batting_first", 0.5)

        # the neighbouring models' views (continuity fix): NaN when unavailable (XGBoost handles it)
        for col in ("p_prematch", "chase_view"):
            if col in df:
                v = df[col].astype(float)
                f[col] = v
                c = v.clip(1e-4, 1 - 1e-4)
                f[f"{col}_logit"] = np.log(c / (1 - c))
        if self.format_type in POOL_SOURCE:
            f["is_hundred"] = 1.0       # same convention as the chase model: pooled rows are tagged 0.0 by the caller
        assert_no_leakage(f.columns)
        return f

    def _extract_features_and_target(self, df: pd.DataFrame):
        return self._features(df), df["y"].astype(int)

    def predict_batch(self, states_df: pd.DataFrame) -> np.ndarray:
        """Out-of-fold for matches the model trained on (fold model + its calibrator), final
        model + final calibrator otherwise. No terminal-state short-circuits: the chase is
        still to come after any first-innings state."""
        X = self._features(states_df)
        folds = states_df["match_id"].map(lambda m: self.match_to_fold.get(m, -1)).values \
            if "match_id" in states_df else np.full(len(states_df), -1)
        probs = np.full(len(states_df), np.nan)
        for k in range(5):
            mask = folds == k
            if mask.any() and k in self.fold_models:
                p = self.fold_models[k].predict_proba(X[mask])[:, 1]
                if k in self.fold_calibrators:
                    p = self.fold_calibrators[k].predict(p)
                probs[mask] = p
        rest = np.isnan(probs)
        if rest.any() and self.final_model is not None:
            p = self.final_model.predict_proba(X[rest])[:, 1]
            if self.final_calibrator is not None:
                p = self.final_calibrator.predict(p)
            probs[rest] = p
        if self.ANCHOR_BOUNDARIES:
            probs = self._anchor(states_df, X, probs)
        return np.round(probs, 4)

    def _anchor(self, df, X, probs):
        """Boundary rules (and, when RAMP_FRACTION > 0 for this format, the ramps): see
        blend_neighbours. A completed innings is one with 10 wickets, no balls left, or a state
        flagged is_final_state (the chase has begun)."""
        total = float(self._spec["total_balls"])
        n = len(X)
        pre = X["p_prematch"].values if "p_prematch" in X else np.full(n, np.nan)
        chase = X["chase_view"].values if "chase_view" in X else np.full(n, np.nan)
        final = ((X["wickets_lost"] >= 10) | (X["balls_remaining"] <= 0)).values
        if "is_final_state" in df:
            final = final | df["is_final_state"].fillna(False).astype(bool).values
        ramp = round(RAMP_FRACTION.get(self.format_type, 0.0) * total)
        return blend_neighbours(probs, X["balls_remaining"].values, total, pre, chase, final, ramp)

    def predict(self, state: pd.Series, historical_states: pd.DataFrame = None):
        p = float(self.predict_batch(pd.DataFrame([state]))[0])
        return {"win_probability": None if np.isnan(p) else p,
                "sample_size": len(self.match_to_fold), "status": "success" if not np.isnan(p) else "model_not_fitted"}

    def feature_names(self, df: pd.DataFrame) -> list:
        return list(self._features(df.head(1)).columns)


__all__ = ["FirstInningsWinModel", "DENY_LIST"]
