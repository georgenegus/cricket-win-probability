"""
Scores the saved Test model on every ball (test_match_win_predictor_plan.md, Phase 7).

scripts/tst_eval.py and tests/tst_regression_test.py both use this module, so the report and the
gate cannot disagree about a metric. States are built in batches of Tests to fit the laptop's memory.

The scored set is the Tests the saved model holds a fold for. Tests imported later are counted but
not scored here, so a data import can't silently move the locked numbers.
"""
import gc
import hashlib

import numpy as np

from src.data_processing.tst_states import TstStateBuilder, build_states
from src.models.tst_metrics import brier_rows, log_loss_rows, paired_t, rps_rows
from src.models.tst_prematch_model import N_FOLDS
from src.models.tst_win_model import TstWinModel, apply_boundaries, boundary_masks

BATCH = 120
METRICS = {"brier": brier_rows, "log_loss": log_loss_rows, "rps": rps_rows}
PRIOR = ["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]
# Overs left in the match at a 90-over day: more than a day, up to a day but over a session, under that.
TIME_BUCKETS = {"lots (over 90)": (90.0, np.inf), "some (30 to 90)": (30.0, 90.0), "little (30 or fewer)": (-np.inf, 30.0)}
CLASSES = ("bat_win", "draw", "bowl_win")


def ids_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def score_saved_model(model: TstWinModel = None, processed_path: str = "data/processed", only_ids=None) -> dict:
    """Held-out predictions for every ball of every Test in the saved model, as compact arrays.

    processed_path selects the data tables (a retrain's candidate directory). only_ids restricts
    scoring to those Tests (the gate's locked set), so a retrained model that has learned newer
    Tests is still judged on exactly the Tests the baseline was locked on.
    """
    model = model or TstWinModel.load()
    inputs = TstStateBuilder(processed_path=processed_path).load_inputs()
    matches = inputs.pop("matches")
    key = matches["match_id"].astype(str)
    team_1 = dict(zip(key, matches["team_1"].astype(str)))
    usable = set(key[matches["exclude_reason"] == ""]) & set(inputs["prior"]["match_id"].astype(str))
    held = {str(k) for k in model.match_to_fold}
    wanted = held if only_ids is None else {str(i) for i in only_ids}
    ids = sorted(wanted & held & usable)
    code_of = {m: i for i, m in enumerate(ids)}
    fold_of_id = {str(k): int(v) for k, v in model.match_to_fold.items()}

    parts = {n: [] for n in ("code", "innings", "seq", "y", "bat_is_t1", "left", "fold", "decided", "p", "q")}
    invalid = contradictions = 0
    for i in range(0, len(ids), BATCH):
        batch = ids[i:i + BATCH]
        st = build_states(matches=matches[key.isin(batch)], **inputs)
        p = model.predict_batch(st)
        q = apply_boundaries(st, st[PRIOR].to_numpy(float))
        y = st["y_class"].to_numpy()
        bat_won, bowl_won = boundary_masks(st)
        invalid += int((~np.isclose(p.sum(1), 1.0)).sum() + (p < 0).any(axis=1).sum() + (p > 1).any(axis=1).sum())
        contradictions += int((bat_won & (y != 0)).sum() + (bowl_won & (y != 2)).sum())
        mid = st["match_id"].astype(str)
        parts["code"].append(mid.map(code_of).to_numpy(np.int16))
        parts["innings"].append(st["innings"].to_numpy(np.int8))
        parts["seq"].append(st["delivery_seq"].to_numpy(np.int32))
        parts["y"].append(y.astype(np.int8))
        parts["bat_is_t1"].append(st["batting_team"].astype(str).to_numpy() == mid.map(team_1).to_numpy())
        parts["left"].append(st["overs_remaining_match"].to_numpy(np.float32))
        parts["fold"].append(mid.map(fold_of_id).to_numpy(np.int8))
        parts["decided"].append(bat_won | bowl_won)
        parts["p"].append(p.astype(np.float32))
        parts["q"].append(q.astype(np.float32))
        del st, p, q, y, mid
        gc.collect()

    s = {n: np.concatenate(v) for n, v in parts.items()}
    del parts
    order = np.lexsort((s["seq"], s["innings"], s["code"]))
    s = {n: v[order] for n, v in s.items()}
    s.update(ids=ids, invalid=invalid, contradictions=contradictions, missing=sorted(wanted - (held & usable)),
             later_tests=len(usable - wanted))
    return s


def _per_test(values, code, n) -> np.ndarray:
    count = np.bincount(code, minlength=n)
    return np.bincount(code, weights=values, minlength=n)[count > 0] / count[count > 0]


def _team_one_terms(p, bat_is_t1) -> np.ndarray:
    out = p.copy()
    out[~bat_is_t1, 0], out[~bat_is_t1, 2] = p[~bat_is_t1, 2], p[~bat_is_t1, 0]
    return out


def _reliability(p, y, decided) -> dict:
    keep = ~decided
    out = {}
    for c, name in enumerate(CLASSES):
        x, hit = p[keep, c].astype(float), (y[keep] == c).astype(float)
        b = np.minimum((x * 10).astype(int), 9)
        n = np.bincount(b, minlength=10)
        mean_p = np.bincount(b, weights=x, minlength=10) / np.maximum(n, 1)
        actual = np.bincount(b, weights=hit, minlength=10) / np.maximum(n, 1)
        out[name] = {"predicted": [round(float(v), 4) for v in mean_p], "actual": [round(float(v), 4) for v in actual],
                     "states": [int(v) for v in n], "calibration_error": round(float((n / n.sum() * np.abs(mean_p - actual)).sum()), 4)}
    return out


def _continuity(s) -> dict:
    t1 = _team_one_terms(s["p"].astype(float), s["bat_is_t1"])
    jump = np.abs(t1[1:] - t1[:-1]).sum(axis=1) / 2.0
    same_test = s["code"][1:] == s["code"][:-1]
    same_inn = s["innings"][1:] == s["innings"][:-1]
    first = (s["seq"] == 0) & (s["innings"] == 1)
    prior = _team_one_terms(s["q"].astype(float), s["bat_is_t1"])
    out = {"first_ball_gap_from_prior": round(float((np.abs(t1[first] - prior[first]).sum(1) / 2).mean()), 4),
           "ball_to_ball_within_innings": round(float(jump[same_test & same_inn].mean()), 4)}
    for k in (1, 2, 3):
        m = same_test & (s["innings"][:-1] == k) & (s["innings"][1:] == k + 1)
        out[f"innings_{k}_to_{k + 1}"] = {"breaks": int(m.sum()), "mean_jump": round(float(jump[m].mean()), 4),
                                          "p95_jump": round(float(np.percentile(jump[m], 95)), 4)}
    return out


def summarise(s: dict) -> dict:
    p, q, y = s["p"].astype(float), s["q"].astype(float), s["y"].astype(int)
    code, inn, fold = s["code"], s["innings"], s["fold"]
    n = len(s["ids"])
    losses = {name: fn(p, y) for name, fn in METRICS.items()}
    prior_ll = log_loss_rows(q, y)

    def block(m):
        return {name: round(float(v[m].mean()), 6) for name, v in losses.items()}

    def fold_sd(m):
        return {name: round(float(np.std([v[m & (fold == k)].mean() for k in range(N_FOLDS)], ddof=1)), 6)
                for name, v in losses.items()}

    everything = np.ones(len(y), bool)
    out = {"tests": n, "states": int(len(y)), "match_ids_hash": ids_hash(s["ids"]), "later_tests_not_scored": s["later_tests"],
           "missing_tests": len(s["missing"]), "invalid_probabilities": s["invalid"], "boundary_contradictions": s["contradictions"],
           "overall": block(everything), "fold_sd": {"overall": fold_sd(everything)}, "by_innings": {}, "versus_prior": {}}
    for k in (1, 2, 3, 4):
        m = inn == k
        out["by_innings"][str(k)] = {"states": int(m.sum()), "tests": int(np.unique(code[m]).size), **block(m)}
        out["fold_sd"][f"innings_{k}"] = fold_sd(m)
        a, b = _per_test(prior_ll[m], code[m], n), _per_test(losses["log_loss"][m], code[m], n)
        out["versus_prior"][str(k)] = {"prior_log_loss": round(float(a.mean()), 4), "model_log_loss": round(float(b.mean()), 4),
                                       "improvement_pct": round(100 * float(a.mean() - b.mean()) / float(a.mean()), 1),
                                       "paired_t": round(paired_t(a, b), 2)}
    left = s["left"].astype(float)
    out["innings_4_by_time_left"] = {}
    for name, (lo, hi) in TIME_BUCKETS.items():
        m = (inn == 4) & (left > lo) & (left <= hi)
        out["innings_4_by_time_left"][name] = {"states": int(m.sum()), "tests": int(np.unique(code[m]).size), **block(m)}
    out["reliability"] = _reliability(p, y, s["decided"])
    out["continuity"] = _continuity(s)
    return out
