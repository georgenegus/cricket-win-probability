"""
Pre-match three-way Test model (test_match_win_predictor_plan.md, Phase 4).

A multinomial logistic regression on one row per Test: with about 900 matches, a tree ensemble
would overfit. Two variants:
  post_toss  side A batted first. This is the in-play model's prior and its ball-0 value.
  pre_toss   side A is the home side (else Pakistan at its UAE home, else alphabetical). This is
             what can be compared with the market's price before the toss.

Classes: 0 = side A wins, 1 = draw, 2 = side B wins.

The model is symmetric: every Test is fitted from both sides' points of view, so which side is
called "A" carries no information. Without this, the intercept quietly learns "the side batting
first wins more", a 2004-18 effect that failed badly on Tests from 2019. An edge for batting first,
the toss or playing at home now exists only as an explicit feature that has to earn its place.
"""
import hashlib
import heapq
from collections import deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5
CLIMATE_WINDOW = 100
CLIMATE_PRIOR_WEIGHT = 10.0

# Always in the model. The draw rate has fallen from 26% to 8%, so the era term is not optional.
CORE_FEATURES = ["elo_logit", "elo_abs", "trailing_draw_rate"]

# Each group has to earn its place.
FEATURE_GROUPS = {
    "home": ["home_sign", "adopted_sign"],
    "venue_scoring": ["venue_avg_first_innings_score", "venue_runs_per_wicket", "venue_4th_innings_runs_per_wicket"],
    "venue_draw": ["venue_draw_rate"],
    "venue_bat_first": ["venue_bat_first_edge"],
    "over_rate": ["host_overs_per_day"],
    "squad": ["squad_edge"],
    "bat_first": ["bat_first_sign"],
    "toss": ["toss_sign"],
    "four_day": ["is_four_day"],
}
POST_TOSS_ONLY = {"venue_bat_first", "bat_first", "toss"}  # known only after the toss

# These change sign when the two sides are swapped.
SIGNED_FEATURES = frozenset({"elo_logit", "home_sign", "adopted_sign", "squad_edge", "bat_first_sign", "toss_sign",
                             "venue_bat_first_edge"})


def fold_of(match_id: str) -> int:
    """A stable fold from the match ID, so importing a new Test never reshuffles existing ones."""
    return int(hashlib.sha256(str(match_id).encode("utf-8")).hexdigest(), 16) % N_FOLDS


def build_prematch_frame(matches: pd.DataFrame, elo: pd.DataFrame, venue: pd.DataFrame, squads: pd.DataFrame,
                         variant: str = "post_toss") -> pd.DataFrame:
    """One row per usable Test, from side A's point of view, in date order."""
    if variant not in ("post_toss", "pre_toss"):
        raise ValueError(f"Unknown variant '{variant}'")
    base = matches.loc[matches["exclude_reason"] == "", ["match_id", "date", "last_date", "team_1", "team_2", "result_class",
                                                         "toss_winner", "toss_decision", "scheduled_days"]]
    e = elo[["match_id", "team_1_expected", "home_team", "adopted_home_team"]]
    v = venue.drop(columns=[c for c in ("ground", "host_country") if c in venue.columns])
    f = base.merge(e, on="match_id").merge(v, on="match_id").merge(squads, on="match_id")
    f = f.sort_values(["date", "match_id"]).reset_index(drop=True)

    if variant == "post_toss":
        side_a = f["team_1"].to_numpy(object)
    else:
        side_a = [h if isinstance(h, str) else a if isinstance(a, str) else min(t1, t2)
                  for h, a, t1, t2 in zip(f["home_team"], f["adopted_home_team"], f["team_1"], f["team_2"])]
    f["side_a"] = side_a
    flip = (f["side_a"] != f["team_1"]).to_numpy()
    f["side_b"] = np.where(flip, f["team_1"], f["team_2"])
    sign = np.where(flip, -1.0, 1.0)

    p = f["team_1_expected"].clip(1e-6, 1 - 1e-6).to_numpy()
    f["elo_logit"] = np.log(p / (1 - p)) * sign
    f["elo_abs"] = np.abs(f["elo_logit"])
    f["home_sign"] = (f["home_team"] == f["side_a"]).astype(float) - (f["home_team"] == f["side_b"]).astype(float)
    f["adopted_sign"] = (f["adopted_home_team"] == f["side_a"]).astype(float) - (f["adopted_home_team"] == f["side_b"]).astype(float)
    edge = (f["team_1_bat_strength"] - f["team_1_bowl_strength"]) - (f["team_2_bat_strength"] - f["team_2_bowl_strength"])
    f["squad_edge"] = edge.to_numpy() * sign / 30.0
    f["bat_first_sign"] = sign
    f["toss_sign"] = np.where(f["toss_winner"] == f["side_a"], 1.0, -1.0)
    # How far the ground favours batting first, relative to an even split of its decisive Tests.
    f["venue_bat_first_edge"] = (f["venue_bat_first_win_rate"] - (1.0 - f["venue_draw_rate"]) / 2.0) * sign
    f["is_four_day"] = (f["scheduled_days"] == 4).astype(float)

    y_t1 = f["result_class"].map({"team_1": 0, "draw": 1, "team_2": 2}).astype(int).to_numpy()
    f["y"] = np.where(flip, 2 - y_t1, y_t1)
    f["flip"] = flip
    f["fold"] = f["match_id"].map(fold_of).astype(int)
    return f


def features_for(groups, variant: str) -> list:
    out = list(CORE_FEATURES)
    for g in groups:
        if variant == "post_toss" or g not in POST_TOSS_ONLY:
            out += FEATURE_GROUPS[g]
    return out


def trailing_climatology(frame: pd.DataFrame) -> np.ndarray:
    """Each Test's prior: the share of side A wins, draws and side B wins in the last 100 Tests
    that had FINISHED before it began."""
    out = np.empty((len(frame), 3))
    recent, pending = deque(maxlen=CLIMATE_WINDOW), []
    prior = np.array([0.4, 0.25, 0.35])
    for i, (date, last, y) in enumerate(zip(frame["date"], frame["last_date"], frame["y"])):
        while pending and pending[0][0] < date:
            recent.append(heapq.heappop(pending)[2])
        counts = np.bincount(np.fromiter(recent, dtype=int), minlength=3).astype(float) if recent else np.zeros(3)
        out[i] = (counts + CLIMATE_PRIOR_WEIGHT * prior) / (len(recent) + CLIMATE_PRIOR_WEIGHT)
        heapq.heappush(pending, (last, i, int(y)))
    return out


def elo_only_probs(frame: pd.DataFrame) -> np.ndarray:
    """Elo's expected score, with the draw share taken from the trailing draw rate."""
    e = 1.0 / (1.0 + np.exp(-frame["elo_logit"].to_numpy()))
    d = frame["trailing_draw_rate"].to_numpy()
    win, loss = np.clip(e - d / 2.0, 0.005, None), np.clip(1.0 - e - d / 2.0, 0.005, None)
    p = np.column_stack([win, d, loss])
    return p / p.sum(axis=1, keepdims=True)


class TstPrematchModel:
    """Scaled multinomial logistic regression over a named feature list."""

    def __init__(self, features: list, C: float = 1.0):
        self.features = list(features)
        self.C = float(C)
        self.pipe = None

    def fit(self, frame: pd.DataFrame):
        X = frame[self.features].to_numpy(float)
        y = frame["y"].to_numpy(int)
        swap = np.array([-1.0 if c in SIGNED_FEATURES else 1.0 for c in self.features])
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000))
        self.pipe.fit(np.vstack([X, X * swap]), np.r_[y, 2 - y])
        if list(self.pipe.classes_) != [0, 1, 2]:
            raise ValueError("Training data must contain all three results")
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(frame[self.features].to_numpy(float))


def out_of_fold(frame: pd.DataFrame, features: list, C: float) -> np.ndarray:
    """Each Test is predicted by a model that never saw it."""
    out = np.empty((len(frame), 3))
    for k in sorted(frame["fold"].unique()):
        test = (frame["fold"] == k).to_numpy()
        out[test] = TstPrematchModel(features, C).fit(frame.loc[~test]).predict_proba(frame.loc[test])
    return out
