"""Win Probability Added (WPA) per batter, for the chase innings.

The win-prob classifier only models the chase (innings 2), so WPA is only defined for the
chasing side's batters -- first-innings batters have no win probability to move.

Attribution: every chase delivery's change in chasing-team win probability (this ball's
post-delivery probability minus the previous one) is credited to the striker on that ball.
Wides go to a separate EXTRAS bucket -- the striker never faced a legal ball. A synthetic
"before ball 1" state is the baseline for the first delivery, so for each match:

    sum(batter WPA) + extras WPA == final win prob - start-of-chase win prob

and since a completed chase ends on a terminal 0/1 state, that's (result - start prob).

Known limitation (shared with the timeline's event labels): the source data has no
`player_dismissed`, so a non-striker run-out is debited to the striker.

Leverage-adjusted WPA (wpa_li). Raw WPA says who won the game; it rewards being at the crease
when the game swings, so a finisher at 12-off-6 out-earns an opener who built the platform.
The leverage-adjusted version divides each ball's swing by how much that ball *could* have
swung the game:

    raw leverage(ball i) = sum over outcomes o of  w[phase, o] * |P(o) - P(before ball i)|
    leverage(ball i)     = raw leverage / mean raw leverage over every chase ball in the format
    wpa_li               = sum over the batter's balls of
                           (P(after ball i) - P(before ball i)) / max(leverage(i), LEVERAGE_FLOOR)

"Before ball i" is the same rewound state the leverage is measured from, so the numerator is the
swing the delivery's outcome caused. It is NOT the raw wpa(i) delta, which also carries the jump
from the striker/bowler change between consecutive rows (the model reads both players' Elo):
in t20 a dot ball can be worth +4 pts raw because a stronger batter just took strike.

Outcomes are OUTCOMES below; w are the format's empirical outcome frequencies per phase. Each
hypothetical state is ball i's own row (same batter, bowler, phase, ratings) with the scoreboard
rewound to before the delivery and re-advanced by outcome o, scored with the same out-of-fold
predict_batch. The weights and the corpus mean are fitted once by scripts/build_batter_wpa.py and
saved to leverage_norm_path(), so /api/match divides by exactly the same numbers. wpa_li no
longer sums to (result - start prob); that's the point.

Both the Match Explorer's per-match table (/api/match) and the all-time leaderboard
precompute (scripts/build_batter_wpa.py) go through build_replay_states() + compute_batter_wpa()
so the two can never disagree on the same innings.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.build_states import StateBuilder
from src.data_processing.format_spec import spec
from src.features import rating_source

EXTRAS = "Extras"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# What can happen on one delivery: (label, runs added, counts as a legal ball, wicket).
# Wides and no-balls are one class, since they move the scoreboard identically (+1, no ball used).
OUTCOMES = (
    ("dot", 0, 1, 0), ("1", 1, 1, 0), ("2", 2, 1, 0), ("3", 3, 1, 0),
    ("4", 4, 1, 0), ("6", 6, 1, 0), ("wicket", 0, 1, 1), ("extra", 1, 0, 0),
)
PHASES = ("powerplay", "middle", "death")

# Lowest leverage a ball is divided by. Without it, a delivery in a dead chase (leverage ~0)
# divides a rounding-level swing into a large number.
LEVERAGE_FLOOR = 0.25

# Rows per hypothetical-state batch: the full t20 chase corpus (~1.2M balls) x 9 states doesn't
# fit in this box's RAM at once.
_LEVERAGE_CHUNK = 100_000

# Formats whose timeline replay loads per-player Elo. Mirrors the Match Explorer timeline's
# long-standing list exactly (od is absent there, so its player-Elo features fall back to the
# model's 1500 defaults) -- kept identical so moving the state build here changes no output.
PLAYER_ELO_FORMATS = ("t20", "hnd", "t20w", "odw", "hndw")


def build_replay_states(deliveries: pd.DataFrame, format_type: str,
                        source: str = rating_source.DEFAULT_RATING_SOURCE) -> pd.DataFrame:
    """Ball-by-ball states for one or many matches of a single format, built exactly the way
    the Match Explorer timeline replays a match: the match's own recorded team (and, where
    applicable, player) ratings on `source`."""
    fmt_spec = spec(format_type)
    elo_file = rating_source.resolve_path(format_type, "team", source)
    elo_df = pd.read_parquet(elo_file) if elo_file.exists() else None

    player_elo_df = None
    if format_type in PLAYER_ELO_FORMATS:
        player_elo_file = rating_source.resolve_path(format_type, "player", source)
        if player_elo_file.exists():
            player_elo_df = pd.read_parquet(player_elo_file)

    return StateBuilder(
        deliveries, elo_df, player_elo_df=player_elo_df,
        total_overs=fmt_spec["total_overs"], format_type=format_type,
        balls_per_over=fmt_spec["balls_per_over"],
    ).build()


def _start_of_chase_states(chase: pd.DataFrame, balls_per_over: int) -> pd.DataFrame:
    """One synthetic pre-delivery state per match: each match's first chase row with the
    scoreboard reset to 0/0 off 0 balls. Team/player Elo, venue and competition context are
    carried over from that first ball (same openers, same bowler)."""
    first = chase.groupby("match_id", sort=False).head(1).copy()
    total_balls = first["balls_remaining"] + first["balls_faced"]
    first["balls_faced"] = 0
    first["balls_remaining"] = total_balls
    first["runs_scored"] = 0
    first["runs_remaining"] = first["target"]
    first["wickets_lost"] = 0
    first["run_rate"] = 0.0
    first["required_run_rate"] = first["target"] / (np.maximum(total_balls, 1) / float(balls_per_over))
    first["phase"] = "powerplay"
    for col in ("current_partnership_runs", "recent_runs", "recent_wickets"):
        if col in first.columns:
            first[col] = 0.0
    return first


def leverage_norm_path(format_type: str, source: str = rating_source.DEFAULT_RATING_SOURCE) -> Path:
    suffix = "" if source == rating_source.DEFAULT_RATING_SOURCE else f"_{source}"
    return PROJECT_ROOT / "data" / "processed" / f"{format_type}{suffix}_wpa_leverage.json"


def load_leverage_norm(format_type: str, source: str = rating_source.DEFAULT_RATING_SOURCE) -> dict | None:
    """The precompute's fitted outcome weights + corpus mean leverage, or None if not built yet."""
    path = leverage_norm_path(format_type, source)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _outcome_class(chase: pd.DataFrame) -> np.ndarray:
    """Index into OUTCOMES for each actual delivery (5s -> 4, 7+ -> 6, any wicket -> wicket)."""
    runs = chase["total_runs"].fillna(0).astype(int).values
    run_cls = np.select([runs <= 0, runs == 1, runs == 2, runs == 3, runs <= 5], [0, 1, 2, 3, 4], 5)
    is_extra = (chase["is_wide"].fillna(0).astype(int).values == 1) | (chase["is_noball"].fillna(0).astype(int).values == 1)
    is_wicket = chase["wicket"].fillna(0).astype(int).values == 1
    return np.where(is_wicket, 6, np.where(is_extra, 7, run_cls))


def fit_outcome_weights(chase: pd.DataFrame) -> dict:
    """Empirical frequency of each OUTCOMES class per phase, over these chase deliveries."""
    cls = _outcome_class(chase)
    phase = chase["phase"].astype(str).values
    weights = {}
    for p in PHASES:
        counts = np.bincount(cls[phase == p], minlength=len(OUTCOMES)).astype(float)
        if counts.sum() == 0:  # phase never reached in this corpus: fall back to all phases
            counts = np.bincount(cls, minlength=len(OUTCOMES)).astype(float)
        weights[p] = (counts / counts.sum()).tolist()
    return weights


def _with_scoreboard(rows: pd.DataFrame, runs_scored, wickets_lost, balls_faced, balls_remaining,
                     partnership, recent_runs, recent_wickets, balls_per_over: int) -> pd.DataFrame:
    """`rows` with the scoreboard columns replaced and the derived ones recomputed the way
    StateBuilder does. Context columns (players, ratings, phase, venue) are left alone."""
    out = rows.copy()
    out["runs_scored"] = runs_scored
    out["wickets_lost"] = wickets_lost
    out["balls_faced"] = balls_faced
    out["balls_remaining"] = balls_remaining
    out["runs_remaining"] = out["target"].values - runs_scored
    out["run_rate"] = np.where(balls_faced > 0, runs_scored / (np.maximum(balls_faced, 1) / balls_per_over), 0.0)
    out["required_run_rate"] = np.where(
        balls_remaining > 0, out["runs_remaining"].values / (np.maximum(balls_remaining, 1) / balls_per_over), 0.0)
    for col, val in (("current_partnership_runs", partnership), ("recent_runs", recent_runs),
                     ("recent_wickets", recent_wickets)):
        if col in out.columns:
            out[col] = val
    return out


def ball_leverage(chase: pd.DataFrame, model, format_type: str, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    """For every row of `chase` (same order): (raw leverage, pre-ball win probability).

    raw leverage = outcome-weighted mean absolute win-probability swing from the state just
    before that delivery; pre-ball probability = that state's own prediction (this delivery's
    striker, bowler and phase, scoreboard rewound)."""
    bpo = spec(format_type)["balls_per_over"]
    out = np.empty(len(chase))
    p_pre_all = np.empty(len(chase))
    w_by_phase = {p: np.asarray(weights[p]) for p in PHASES}
    for lo in range(0, len(chase), _LEVERAGE_CHUNK):
        rows = chase.iloc[lo:lo + _LEVERAGE_CHUNK]
        runs = rows["total_runs"].fillna(0).values.astype(float)
        wkt = rows["wicket"].fillna(0).values.astype(float)
        legal = rows["legal_delivery"].values.astype(float)
        # Rewind this delivery: the scoreboard as it stood when the bowler ran in.
        pre = dict(
            runs_scored=rows["runs_scored"].values - runs,
            wickets_lost=rows["wickets_lost"].values - wkt,
            balls_faced=rows["balls_faced"].values - legal,
            balls_remaining=rows["balls_remaining"].values + legal,
            partnership=rows["current_partnership_runs"].values - runs if "current_partnership_runs" in rows else None,
            recent_runs=rows["recent_runs"].values - runs if "recent_runs" in rows else None,
            recent_wickets=rows["recent_wickets"].values - wkt if "recent_wickets" in rows else None,
        )
        p_pre = model.predict_batch(_with_scoreboard(rows, **pre, balls_per_over=bpo))

        w = np.vstack([w_by_phase.get(p, w_by_phase["middle"]) for p in rows["phase"].astype(str).values])
        lev = np.zeros(len(rows))
        for k, (_, o_runs, o_legal, o_wkt) in enumerate(OUTCOMES):
            post = dict(
                runs_scored=pre["runs_scored"] + o_runs,
                wickets_lost=pre["wickets_lost"] + o_wkt,
                balls_faced=pre["balls_faced"] + o_legal,
                balls_remaining=np.maximum(pre["balls_remaining"] - o_legal, 0),
                partnership=None if pre["partnership"] is None else pre["partnership"] + o_runs,
                recent_runs=None if pre["recent_runs"] is None else pre["recent_runs"] + o_runs,
                recent_wickets=None if pre["recent_wickets"] is None else pre["recent_wickets"] + o_wkt,
            )
            p_o = model.predict_batch(_with_scoreboard(rows, **post, balls_per_over=bpo))
            lev += w[:, k] * np.abs(p_o - p_pre)
        out[lo:lo + len(rows)] = lev
        p_pre_all[lo:lo + len(rows)] = p_pre
    return out, p_pre_all


def compute_batter_wpa(states: pd.DataFrame, model, format_type: str,
                       leverage_norm: dict | None = None,
                       fit_leverage: bool = False) -> tuple[pd.DataFrame, pd.Series, dict | None]:
    """WPA for every chasing batter in `states` (one or many matches of one format).

    leverage_norm -- {"weights", "mean_raw_leverage", "floor"} from load_leverage_norm(); adds
                     the leverage-adjusted columns using those fitted numbers.
    fit_leverage  -- fit weights + mean on `states` instead (the all-time precompute, whose
                     states ARE the format's corpus) and return them for saving.

    Returns (per_batter, start_prob, leverage_norm_used):
      per_batter -- one row per (match_id, batter) incl. an EXTRAS row where wides moved the
                    needle: wpa, runs, balls, dismissed, batting_order (first appearance), and
                    with leverage: wpa_li (leverage-adjusted WPA) + avg_leverage (mean
                    normalised leverage of the balls credited to this row; 1.0 = average ball)
      start_prob -- start-of-chase win probability, indexed by match_id
    """
    chase = states[states["innings"] == 2].sort_values(["match_id", "over", "ball"], kind="stable")
    if chase.empty:
        empty = pd.DataFrame(columns=["match_id", "batter", "wpa", "runs", "balls", "dismissed", "batting_order"])
        return empty, pd.Series(dtype=float), leverage_norm

    start = _start_of_chase_states(chase, spec(format_type)["balls_per_over"])
    start_prob = pd.Series(model.predict_batch(start), index=start["match_id"].values)

    probs = model.predict_batch(chase)
    match_ids = chase["match_id"].values
    prev = np.empty_like(probs)
    prev[1:] = probs[:-1]
    first_ball = np.r_[True, match_ids[1:] != match_ids[:-1]]
    prev[first_ball] = start_prob.loc[match_ids[first_ball]].values

    is_wide = chase["is_wide"].fillna(0).astype(int).values == 1
    is_wicket = chase["wicket"].fillna(0).astype(int).values == 1
    batter = chase["batter"].astype(str).values
    credited = np.where(is_wide & ~is_wicket, EXTRAS, batter)

    per_ball = pd.DataFrame({
        "match_id": match_ids,
        "batter": credited,
        "wpa": probs - prev,
        "runs": np.where(credited == EXTRAS, 0, chase["runs_off_bat"].fillna(0).astype(int).values),
        # Balls faced as a scorecard counts them: no-balls count, wides don't.
        "balls": (~is_wide & (credited != EXTRAS)).astype(int),
        "dismissed": (is_wicket & (credited != EXTRAS)).astype(int),
        "seq": np.arange(len(chase)),
    })
    aggs = dict(wpa=("wpa", "sum"), runs=("runs", "sum"), balls=("balls", "sum"),
                dismissed=("dismissed", "max"), batting_order=("seq", "min"))

    if fit_leverage:
        weights = fit_outcome_weights(chase)
        raw, p_pre = ball_leverage(chase, model, format_type, weights)
        leverage_norm = {
            "weights": weights, "outcomes": [o[0] for o in OUTCOMES],
            "mean_raw_leverage": float(raw.mean()), "floor": LEVERAGE_FLOOR, "n_balls": int(len(raw)),
        }
    elif leverage_norm is not None:
        raw, p_pre = ball_leverage(chase, model, format_type, leverage_norm["weights"])
    if leverage_norm is not None:
        lev = raw / leverage_norm["mean_raw_leverage"]
        per_ball["leverage"] = lev
        # Numerator is the outcome swing from the same pre-ball state the leverage was measured
        # from -- not the raw delta, which also carries the jump from the striker/bowler change
        # between consecutive rows (the model reads both players' Elo), credited to whoever
        # faces next. Dividing that context noise by a small leverage would amplify it.
        per_ball["wpa_li"] = (probs - p_pre) / np.maximum(lev, leverage_norm["floor"])
        aggs.update(wpa_li=("wpa_li", "sum"), avg_leverage=("leverage", "mean"))

    per_batter = per_ball.groupby(["match_id", "batter"], sort=False).agg(**aggs).reset_index()
    # Batting order = rank of first appearance within the match (EXTRAS ordered last).
    per_batter.loc[per_batter["batter"] == EXTRAS, "batting_order"] = np.iinfo(np.int64).max
    per_batter["batting_order"] = (
        per_batter.groupby("match_id")["batting_order"].rank(method="first").astype(int)
    )
    return per_batter, start_prob, leverage_norm
