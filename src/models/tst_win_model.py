"""
In-play three-way Test model (test_match_win_predictor_plan.md, Phase 6).

Production is TstSoftprobModel, one three-class XGBoost model (batting side win / draw / bowling
side win). It replaced the two-head TstWinModel in Phase 7, once both used nested calibration:

    decisive   P(the Test produces a result), trained on every Test
    winner     P(batting side wins | a result), trained on decisive Tests only

    p_bat = p_decisive * p_winner    p_bowl = p_decisive * (1 - p_winner)    p_draw = 1 - p_decisive

Load a saved model with TstWinModel.load(), which returns whichever class was saved.

It follows the recipe of XGBWinProbabilityModel (held-out folds by match, out-of-fold isotonic
calibration, fold routing, boundary rules) but is a separate class on purpose. That class needs a
new argument to take a shared fold map, and editing a file on the path of all six live models isn't
justified when their full gates can't currently be run on this machine.

Each head uses the stable folds from tst_prematch_model, so a match's prediction from either head
comes from models that never saw it.

Continuity at the start of a match comes from a ramp: the prediction begins exactly at the
pre-match probability and hands over to the model across the first `ramp_overs` overs.

prior_offset (boosting from the pre-match log-odds) was tried for the same purpose and rejected: it
barely narrowed the early gap and cost accuracy (Phase 6 results in the build plan).

Calibration is nested. The usual recipe fits fold k's calibrator on out-of-fold predictions from
the other folds, but those came from models that trained on fold k, so a Test's own result can
reach its own "held-out" prediction (measured: up to 5.3 points). Here fold k's calibrator only
ever sees models that excluded fold k. The search skips this for speed (nested_calibration=False);
anything reported or saved as out-of-fold uses it.
"""
import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from src.models.tst_prematch_model import N_FOLDS

MODEL_PATH = Path("data/processed/tst_win_model.pkl")
PROB_FLOOR = 1e-4
OFFSET_CLIP = 0.005
N_JOBS = 6  # leaves the laptop responsive

BASE_FEATURES = ["innings", "inn_runs", "inn_balls", "inn_run_rate", "bat_match_runs", "bowl_match_runs", "lead",
                 "bat_innings_left", "bowl_innings_left", "is_follow_on", "first_innings_lead", "prev_innings_declared",
                 "target", "runs_remaining", "overs_elapsed", "wickets_in_hand", "ball_age_overs", "bat_team_elo",
                 "bowl_team_elo", "elo_logit", "trailing_draw_rate", "p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]

CLOCKS = {
    "fixed": ["overs_remaining_match", "time_fraction_remaining", "required_rate_time", "resources"],
    "local": ["overs_remaining_local", "host_overs_per_day", "required_rate_local", "resources_local"],
    "local_spin": ["overs_remaining_local", "host_overs_per_day", "required_rate_local", "resources_local", "spin_share_so_far"],
}

FEATURE_GROUPS = {
    "form": ["recent_runs_36", "recent_wickets_36", "partnership_runs", "partnership_balls"],
    "venue": ["venue_avg_first_innings_score", "venue_draw_rate", "venue_bat_first_win_rate", "venue_runs_per_wicket",
              "venue_4th_innings_runs_per_wicket", "venue_match_count"],
    "players": ["batter_rating", "non_striker_rating", "bowler_rating"],
    "remaining_batting": ["bat_remaining_rating"],
    "squad": ["bat_squad_strength", "opp_bowl_strength", "opp_bat_strength", "own_bowl_strength"],
    "home": ["home_sign", "adopted_sign"],
}

MONOTONE = {
    "decisive": {"overs_remaining_match": 1, "overs_remaining_local": 1},
    "winner": {"lead": 1, "wickets_in_hand": 1, "runs_remaining": -1},
}


@dataclass(frozen=True)
class TstWinConfig:
    features: tuple
    max_depth: int = 4
    learning_rate: float = 0.05
    n_estimators: int = 300
    min_child_weight: float = 200.0
    subsample: float = 0.7
    colsample_bytree: float = 0.7
    reg_lambda: float = 5.0
    monotone: bool = True
    prior_offset: bool = False
    ramp_overs: float = 0.0


def feature_list(clock: str, groups) -> tuple:
    out = list(BASE_FEATURES) + list(CLOCKS[clock])
    for g in groups:
        out += FEATURE_GROUPS[g]
    return tuple(out)


def boundary_masks(frame: pd.DataFrame) -> tuple:
    """(batting side has won, bowling side has won), from the scoreboard alone.

    There is deliberately no rule from the time estimate: weather makes "time's up" unreliable.
    A side level on runs when its last wicket falls has tied, so that state is left to the model.
    """
    inn = frame["innings"].to_numpy()
    wk = frame["wickets_in_hand"].to_numpy(float)
    rem = frame["runs_remaining"].to_numpy(float)
    lead = frame["lead"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        bat_won = (inn == 4) & (rem <= 0)
        bowl_won = ((inn == 4) & (wk <= 0) & (rem > 1)) | ((inn == 3) & (wk <= 0) & (lead < 0))
    return bat_won, bowl_won


def apply_boundaries(frame: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    out = np.array(p, dtype=float)
    bat_won, bowl_won = boundary_masks(frame)
    out[bat_won] = (1.0, 0.0, 0.0)
    out[bowl_won] = (0.0, 0.0, 1.0)
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, OFFSET_CLIP, 1.0 - OFFSET_CLIP)
    return np.log(p / (1.0 - p))


def prior_margins(frame: pd.DataFrame) -> tuple:
    """The pre-match probability as a starting log-odds for the decisive and winner heads."""
    bat, draw, bowl = (frame[c].to_numpy(float) for c in ("p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"))
    return _logit(1.0 - draw), _logit(bat / (bat + bowl))


def apply_ramp(frame: pd.DataFrame, p: np.ndarray, ramp_overs: float) -> np.ndarray:
    """Blends from the pre-match probability (0 overs) to the model (`ramp_overs` overs)."""
    if ramp_overs <= 0:
        return p
    weight = np.clip(1.0 - frame["overs_elapsed"].to_numpy(float) / ramp_overs, 0.0, 1.0)[:, None]
    prior = frame[["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float)
    return weight * prior + (1.0 - weight) * p


def _xgb(cfg: TstWinConfig, signs, **kw) -> XGBClassifier:
    return XGBClassifier(n_estimators=cfg.n_estimators, max_depth=cfg.max_depth, learning_rate=cfg.learning_rate,
                         min_child_weight=cfg.min_child_weight, subsample=cfg.subsample, colsample_bytree=cfg.colsample_bytree,
                         reg_lambda=cfg.reg_lambda, tree_method="hist", random_state=42, n_jobs=N_JOBS,
                         monotone_constraints=signs, **kw)


class _Head:
    """One calibrated binary model with held-out fold models and a final model."""

    def __init__(self, name: str, cfg: TstWinConfig):
        self.name, self.cfg = name, cfg
        self.signs = tuple(MONOTONE[name].get(c, 0) for c in cfg.features) if cfg.monotone else None
        self.fold_models, self.fold_calibrators, self.final_model, self.final_calibrator = {}, {}, None, None

    def _inner_predictions(self, X, y, fold, usable, k, at) -> np.ndarray:
        """Predictions for every fold except k, from models that never saw fold k."""
        inner = np.empty(len(y))
        for j in range(N_FOLDS):
            if j == k:
                continue
            test = fold == j
            train = (fold != k) & ~test & usable
            model = _xgb(self.cfg, self.signs, objective="binary:logistic", eval_metric="logloss")
            model.fit(X[train], y[train].astype(int), base_margin=at(train))
            inner[test] = model.predict_proba(X[test], base_margin=at(test))[:, 1]
        return inner

    def fit(self, X: np.ndarray, y: np.ndarray, fold: np.ndarray, usable: np.ndarray, train_final: bool,
            margin: np.ndarray = None, nested: bool = True) -> np.ndarray:
        """`usable` marks rows this head may learn from. Returns calibrated out-of-fold predictions for every row."""
        raw = np.empty(len(y))
        at = (lambda m: None) if margin is None else (lambda m: margin[m])
        for k in range(N_FOLDS):
            test = fold == k
            train = ~test & usable
            model = _xgb(self.cfg, self.signs, objective="binary:logistic", eval_metric="logloss")
            model.fit(X[train], y[train].astype(int), base_margin=at(train))
            self.fold_models[k] = model
            raw[test] = model.predict_proba(X[test], base_margin=at(test))[:, 1]
        out = np.empty(len(y))
        for k in range(N_FOLDS):
            other = (fold != k) & usable
            source = self._inner_predictions(X, y, fold, usable, k, at) if nested else raw
            cal = IsotonicRegression(out_of_bounds="clip").fit(source[other], y[other])
            self.fold_calibrators[k] = cal
            out[fold == k] = cal.predict(raw[fold == k])
        self.final_calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw[usable], y[usable])
        if train_final:
            self.final_model = _xgb(self.cfg, self.signs, objective="binary:logistic", eval_metric="logloss")
            self.final_model.fit(X[usable], y[usable].astype(int), base_margin=at(usable))
        return out

    def predict(self, X: np.ndarray, fold: np.ndarray, margin: np.ndarray = None) -> np.ndarray:
        """fold = -1 means a match no fold model held out, so the final model is used."""
        out = np.empty(len(X))
        at = (lambda m: None) if margin is None else (lambda m: margin[m])
        for k in range(N_FOLDS):
            m = fold == k
            if m.any():
                out[m] = self.fold_calibrators[k].predict(self.fold_models[k].predict_proba(X[m], base_margin=at(m))[:, 1])
        unseen = fold == -1
        if unseen.any():
            out[unseen] = self.final_calibrator.predict(self.final_model.predict_proba(X[unseen], base_margin=at(unseen))[:, 1])
        return out


def _combine(p_decisive: np.ndarray, p_winner: np.ndarray) -> np.ndarray:
    d = np.clip(p_decisive, PROB_FLOOR, 1 - PROB_FLOOR)
    w = np.clip(p_winner, PROB_FLOOR, 1 - PROB_FLOOR)
    return np.column_stack([d * w, 1.0 - d, d * (1.0 - w)])


class TstWinModel:
    """The two-head three-way model. Probabilities are ordered bat win, draw, bowl win."""

    def __init__(self, cfg: TstWinConfig):
        self.cfg = cfg
        self.decisive = _Head("decisive", cfg)
        self.winner = _Head("winner", cfg)
        self.match_to_fold = {}

    def _X(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[list(self.cfg.features)].to_numpy(np.float32)

    def fit(self, frame: pd.DataFrame, train_final: bool = True, nested_calibration: bool = True):
        """Returns self; `self.oof` holds out-of-fold probabilities for `frame`, boundaries applied."""
        X = self._X(frame)
        fold = frame["fold"].to_numpy(int)
        bat_won, bowl_won = boundary_masks(frame)
        live = ~(bat_won | bowl_won)  # decided states teach the model nothing
        y = frame["y_class"].to_numpy(int)
        m_d, m_w = prior_margins(frame) if self.cfg.prior_offset else (None, None)
        p_d = self.decisive.fit(X, (y != 1).astype(float), fold, live, train_final, m_d, nested_calibration)
        p_w = self.winner.fit(X, (y == 0).astype(float), fold, live & (y != 1), train_final, m_w, nested_calibration)
        self.match_to_fold = dict(zip(frame["match_id"], fold))
        self.oof = apply_boundaries(frame, apply_ramp(frame, _combine(p_d, p_w), self.cfg.ramp_overs))
        return self

    def predict_batch(self, frame: pd.DataFrame, use_final: bool = False) -> np.ndarray:
        """Routes each row to the fold model that never saw its match; unseen matches use the final model."""
        X = self._X(frame)
        fold = (np.full(len(frame), -1) if use_final
                else frame["match_id"].map(self.match_to_fold).fillna(-1).to_numpy(int))
        m_d, m_w = prior_margins(frame) if self.cfg.prior_offset else (None, None)
        p = _combine(self.decisive.predict(X, fold, m_d), self.winner.predict(X, fold, m_w))
        return apply_boundaries(frame, apply_ramp(frame, p, self.cfg.ramp_overs))

    def save(self, path=MODEL_PATH):
        self.__dict__.pop("oof", None)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path=MODEL_PATH) -> "TstWinModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class TstSoftprobModel(TstWinModel):
    """The production model: one three-class XGBoost model with per-class isotonic calibration.

    Same routing, ramp, boundaries and nested calibration as the two-head model, which it replaced in
    Phase 7. Monotone constraints don't apply to a multi-class objective, so cfg.monotone is ignored.
    """

    def __init__(self, cfg: TstWinConfig):
        self.cfg = cfg
        self.fold_models, self.fold_calibrators, self.final_model, self.final_calibrators = {}, {}, None, None
        self.match_to_fold = {}

    def _margin(self, frame: pd.DataFrame):
        if not self.cfg.prior_offset:
            return None
        return np.log(np.clip(frame[["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float), OFFSET_CLIP, 1.0))

    def _new_model(self) -> XGBClassifier:
        return _xgb(self.cfg, None, objective="multi:softprob", num_class=3, eval_metric="mlogloss")

    @staticmethod
    def _calibrators(source: np.ndarray, y: np.ndarray, usable: np.ndarray) -> list:
        return [IsotonicRegression(out_of_bounds="clip").fit(source[usable, c], (y[usable] == c).astype(float)) for c in range(3)]

    @staticmethod
    def _calibrated(calibrators: list, raw: np.ndarray) -> np.ndarray:
        out = np.clip(np.column_stack([cal.predict(raw[:, c]) for c, cal in enumerate(calibrators)]), PROB_FLOOR, 1.0)
        return out / out.sum(axis=1, keepdims=True)

    def fit(self, frame: pd.DataFrame, train_final: bool = True, nested_calibration: bool = True):
        """Returns self; `self.oof` holds out-of-fold probabilities for `frame`, boundaries applied."""
        X = self._X(frame)
        fold = frame["fold"].to_numpy(int)
        bat_won, bowl_won = boundary_masks(frame)
        live = ~(bat_won | bowl_won)
        y = frame["y_class"].to_numpy(int)
        margin = self._margin(frame)
        at = (lambda r: None) if margin is None else (lambda r: margin[r])

        raw = np.empty((len(frame), 3))
        for k in range(N_FOLDS):
            test = fold == k
            train = ~test & live
            model = self._new_model().fit(X[train], y[train], base_margin=at(train))
            self.fold_models[k] = model
            raw[test] = model.predict_proba(X[test], base_margin=at(test))

        out = np.empty_like(raw)
        for k in range(N_FOLDS):
            other, here = (fold != k) & live, fold == k
            source = raw
            if nested_calibration:  # fold k's calibrators only see models that excluded fold k
                source = np.empty_like(raw)
                for j in range(N_FOLDS):
                    if j == k:
                        continue
                    test = fold == j
                    train = (fold != k) & ~test & live
                    source[test] = self._new_model().fit(X[train], y[train], base_margin=at(train)).predict_proba(X[test], base_margin=at(test))
            self.fold_calibrators[k] = self._calibrators(source, y, other)
            out[here] = self._calibrated(self.fold_calibrators[k], raw[here])
        self.final_calibrators = self._calibrators(raw, y, live)
        if train_final:
            self.final_model = self._new_model().fit(X[live], y[live], base_margin=at(live))
        self.match_to_fold = dict(zip(frame["match_id"], fold))
        self.oof = apply_boundaries(frame, apply_ramp(frame, out, self.cfg.ramp_overs))
        return self

    def predict_batch(self, frame: pd.DataFrame, use_final: bool = False) -> np.ndarray:
        """Routes each row to the fold model that never saw its match; unseen matches use the final model."""
        X = self._X(frame)
        fold = (np.full(len(frame), -1) if use_final
                else frame["match_id"].map(self.match_to_fold).fillna(-1).to_numpy(int))
        margin = self._margin(frame)
        at = (lambda r: None) if margin is None else (lambda r: margin[r])
        out = np.empty((len(frame), 3))
        for k in range(N_FOLDS):
            m = fold == k
            if m.any():
                out[m] = self._calibrated(self.fold_calibrators[k], self.fold_models[k].predict_proba(X[m], base_margin=at(m)))
        unseen = fold == -1
        if unseen.any():
            out[unseen] = self._calibrated(self.final_calibrators, self.final_model.predict_proba(X[unseen], base_margin=at(unseen)))
        return apply_boundaries(frame, apply_ramp(frame, out, self.cfg.ramp_overs))
