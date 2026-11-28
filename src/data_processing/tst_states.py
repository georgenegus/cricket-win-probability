"""
Ball-by-ball Test states (test_match_win_predictor_plan.md, Phase 5).

One row per delivery across all four innings, describing the match immediately AFTER that ball,
from the batting side's point of view. Classes: 0 = batting side wins, 1 = draw, 2 = bowling side
wins. The label comes from Cricsheet's recorded result, never from the scores.

Leakage rules this file is built around:
  - an innings' totals, declaration and end are read only for LATER innings;
  - of the current innings, only its pre-innings penalty runs come from the innings table;
  - nothing from the match table but identities, the schedule and (for labels only) the result.
tests/one-time/tst_frame_checks.py --stage states proves this by truncating matches at random balls
and corrupting everything after the cut.

Time: Cricsheet has no day or session markers, so time left is estimated from overs bowled. Two
clocks are built, the flat 90 overs a day and the host country's recent over rate; Phase 6 decides
between them. The same formula must be used at serve time.

States are rebuilt on demand rather than cached: they depend on six other tables, and a stale
cache here would be hard to notice.
"""
import numpy as np
import pandas as pd

from src.data_processing.format_spec import spec
from src.data_processing.tst_loader import TstLoader

BAT_INNINGS_LEFT = {1: 1, 2: 1, 3: 0, 4: 0}
BOWL_INNINGS_LEFT = {1: 2, 2: 1, 3: 1, 4: 0}
RECENT_DELIVERIES = 36
FOUR_DAY_OVERS_PER_DAY = 98.0  # a 4-day Test has a longer day; confirmed for 2017 and 2025
XI_SIZE = 11

IDENTITY_COLUMNS = ["match_id", "over", "ball", "delivery_seq", "batting_team", "bowling_team", "batter", "bowler"]
LABEL_COLUMNS = ["y_class", "decisive", "bat_side_won"]
SCOREBOARD = ["innings", "inn_runs", "inn_wickets", "inn_balls", "inn_run_rate", "recent_runs_36", "recent_wickets_36",
              "partnership_runs", "partnership_balls"]
POSITION = ["bat_match_runs", "bowl_match_runs", "lead", "bat_innings_left", "bowl_innings_left", "is_follow_on",
            "first_innings_lead", "prev_innings_declared"]
CHASE = ["target", "runs_remaining", "required_rate_time", "required_rate_local"]
TIME = ["overs_elapsed", "overs_remaining_match", "host_overs_per_day", "overs_remaining_local", "spin_share_so_far",
        "time_fraction_remaining", "wickets_in_hand", "resources", "resources_local", "ball_age_overs"]
STRENGTH = ["bat_team_elo", "bowl_team_elo", "elo_logit", "home_sign", "adopted_sign", "trailing_draw_rate",
            "venue_avg_first_innings_score", "venue_draw_rate", "venue_bat_first_win_rate", "venue_runs_per_wicket",
            "venue_4th_innings_runs_per_wicket", "venue_match_count", "batter_rating", "non_striker_rating", "bowler_rating",
            "bat_remaining_rating", "bat_squad_strength", "opp_bowl_strength", "opp_bat_strength", "own_bowl_strength"]
PRIOR = ["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]
FEATURE_COLUMNS = SCOREBOARD + POSITION + CHASE + TIME + STRENGTH + PRIOR


def _cum_by_group(x: np.ndarray, first: np.ndarray) -> np.ndarray:
    c = np.cumsum(x, dtype=np.float64)
    return c - np.where(first > 0, c[first - 1], 0.0)


def _rolling(cum: np.ndarray, first: np.ndarray, window: int) -> np.ndarray:
    """Sum over the last `window` rows of a group, from that group's running total."""
    back = np.arange(len(cum)) - window
    return cum - np.where(back >= first, cum[np.clip(back, 0, None)], 0.0)


def _first_of_group(new_group: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(new_group)
    return starts[np.cumsum(new_group) - 1]


def _lookup(keys: np.ndarray, sorted_keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    pos = np.clip(np.searchsorted(sorted_keys, keys), 0, len(sorted_keys) - 1)
    return np.where(sorted_keys[pos] == keys, values[pos], np.nan)


def _player_keys(column: pd.Series, names: pd.Index, match_code: np.ndarray) -> np.ndarray:
    """(match, player) as one integer. -1 where there is no player on that row."""
    col = column.astype("category").cat
    lut = names.get_indexer(col.categories)
    codes = col.codes.to_numpy()
    player = np.where(codes >= 0, lut[np.clip(codes, 0, None)] if len(lut) else -1, -1)
    return np.where(player >= 0, match_code.astype(np.int64) * len(names) + player, -1)


def _innings_context(innings: pd.DataFrame, match_ids: pd.Index) -> pd.DataFrame:
    """What is known when each innings starts. Reads an innings' own runs and end only after
    that innings has been passed."""
    rows = []
    for mid, g in innings[innings["match_id"].isin(match_ids)].groupby("match_id", sort=False):
        totals, first, order, prev_declared = {}, {}, [], 0.0
        for r in g.sort_values("innings").itertuples(index=False):
            bat, bowl = r.batting_team, r.bowling_team
            order.append(bat)
            bat_prior, bowl_prior = totals.get(bat, 0.0), totals.get(bowl, 0.0)
            rows.append((mid, r.innings, bat_prior, bowl_prior, float(r.penalty_pre), prev_declared,
                         first[bat] - first[bowl] if r.innings >= 3 and bat in first and bowl in first else np.nan,
                         float(r.innings >= 3 and order[2] == order[1]),
                         bowl_prior - bat_prior + 1.0 if r.innings == 4 else np.nan))
            totals[bat] = bat_prior + float(r.runs)
            first.setdefault(bat, float(r.runs))
            prev_declared = float(r.ended_by == "declared")
    return pd.DataFrame(rows, columns=["match_id", "innings", "bat_prior", "bowl_prior", "penalty_pre", "prev_declared",
                                       "first_lead", "follow_on", "target"])


def build_states(deliveries: pd.DataFrame, innings: pd.DataFrame, matches: pd.DataFrame, elo: pd.DataFrame,
                 venue: pd.DataFrame, players: pd.DataFrame, squads: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """One row per delivery of every usable Test. See the module docstring."""
    usable = matches.loc[matches["exclude_reason"] == "",
                         ["match_id", "team_1", "team_2", "result_class", "scheduled_days"]]
    ids = set(usable["match_id"]) & set(prior["match_id"])
    d = deliveries[deliveries["match_id"].isin(ids)].sort_values(["match_id", "innings", "delivery_seq"],
                                                                 kind="stable").reset_index(drop=True)
    match_code, uniques = pd.factorize(d["match_id"], sort=False)
    match_ids = pd.Index(uniques)
    v = venue[["match_id", "host_overs_per_day", "trailing_draw_rate", "venue_avg_first_innings_score", "venue_draw_rate",
               "venue_bat_first_win_rate", "venue_runs_per_wicket", "venue_4th_innings_runs_per_wicket", "venue_match_count"]]
    t = (usable.merge(elo[["match_id", "team_1_elo", "team_2_elo", "team_1_expected", "home_team", "adopted_home_team"]], on="match_id")
         .merge(v, on="match_id").merge(squads, on="match_id").merge(prior, on="match_id").set_index("match_id").reindex(match_ids))

    n = len(d)
    idx = np.arange(n)
    inn = d["innings"].to_numpy(np.int64)
    new_match = np.r_[True, match_code[1:] != match_code[:-1]] if n else np.array([], bool)
    new_inn = np.r_[True, (match_code[1:] != match_code[:-1]) | (inn[1:] != inn[:-1])] if n else np.array([], bool)
    first_inn, first_match = _first_of_group(new_inn), _first_of_group(new_match)

    # Scoreboard. Every value includes this delivery.
    total = d["total_runs"].to_numpy(np.float64)
    out = d["dismissals"].to_numpy(np.float64)
    legal = d["is_legal"].to_numpy(np.float64)
    cum_runs, cum_out, cum_legal = _cum_by_group(total, first_inn), _cum_by_group(out, first_inn), _cum_by_group(legal, first_inn)

    ctx = _innings_context(innings, match_ids)
    ctx_key = match_ids.get_indexer(ctx["match_id"]).astype(np.int64) * 10 + ctx["innings"].to_numpy(np.int64)
    order = np.argsort(ctx_key)
    ctx_key, ctx = ctx_key[order], ctx.iloc[order]
    row_key = match_code.astype(np.int64) * 10 + inn
    from_ctx = lambda c: _lookup(row_key, ctx_key, ctx[c].to_numpy(float))

    inn_runs = from_ctx("penalty_pre") + cum_runs
    wicket_at = np.maximum.accumulate(np.where(out > 0, idx, -1)) if n else idx
    since = wicket_at >= first_inn
    at = np.clip(wicket_at, 0, None)

    # Sides.
    cats = d["batting_team"].cat.categories
    bats_t1 = d["batting_team"].cat.codes.to_numpy() == cats.get_indexer(t["team_1"])[match_code]
    pick = lambda a, b: np.where(bats_t1, np.asarray(a)[match_code], np.asarray(b)[match_code])
    side_sign = np.where(bats_t1, 1.0, -1.0)
    bowling_team = pick(t["team_2"].to_numpy(object), t["team_1"].to_numpy(object))

    # Match position.
    bat_match = from_ctx("bat_prior") + inn_runs
    bowl_match = from_ctx("bowl_prior")
    target = from_ctx("target")
    runs_remaining = target - inn_runs

    # Time left, on both clocks.
    days = t["scheduled_days"].to_numpy(float)
    per_day = np.where(days == 4, FOUR_DAY_OVERS_PER_DAY, float(spec("tst")["overs_per_day"]))
    balls_per_over = float(spec("tst")["balls_per_over"])
    match_legal = _cum_by_group(legal, first_match)
    overs_elapsed = match_legal / balls_per_over + float(spec("tst")["innings_change_overs"]) * (inn - 1)
    scheduled = (days * per_day)[match_code]
    local_rate = t["host_overs_per_day"].to_numpy(float) * (per_day / float(spec("tst")["overs_per_day"]))
    local_scheduled = (days * local_rate)[match_code]
    left = np.maximum(scheduled - overs_elapsed, 0.0)
    left_local = np.maximum(local_scheduled - overs_elapsed, 0.0)
    wickets_in_hand = 10.0 - cum_out
    bowler_type = d["bowler_type"].astype(object).to_numpy()
    spin = _cum_by_group(legal * (bowler_type == "spin"), first_match)
    known = _cum_by_group(legal * (bowler_type != "unknown"), first_match)
    with np.errstate(divide="ignore", invalid="ignore"):
        spin_share = np.where(known > 0, spin / known, np.nan)
        run_rate = np.where(cum_legal > 0, inn_runs / (cum_legal / balls_per_over), 0.0)

    # Player strength: pre-match ratings of whoever is on this ball.
    names = pd.Index(players["player"].unique())
    pm = match_ids.get_indexer(players["match_id"])
    keep = pm >= 0
    p_key = pm[keep].astype(np.int64) * len(names) + names.get_indexer(players.loc[keep, "player"])
    p_order = np.argsort(p_key)
    p_key = p_key[p_order]
    bat_vals, bowl_vals = players.loc[keep, "bat_rating"].to_numpy(float)[p_order], players.loc[keep, "bowl_rating"].to_numpy(float)[p_order]
    out_rating = np.nan_to_num(_lookup(_player_keys(d["player_out"], names, match_code), p_key, bat_vals), nan=0.0)
    starters = players[~players["is_substitute"]].groupby(["match_id", "team"])["bat_rating"].sum()
    t1_total = starters.reindex(pd.MultiIndex.from_arrays([match_ids, t["team_1"]])).to_numpy(float)
    t2_total = starters.reindex(pd.MultiIndex.from_arrays([match_ids, t["team_2"]])).to_numpy(float)
    remaining = (pick(t1_total, t2_total) - _cum_by_group(out_rating, first_inn)) / np.maximum(XI_SIZE - cum_out, 1.0)

    p1 = t["team_1_expected"].clip(1e-6, 1 - 1e-6).to_numpy(float)
    home_t1 = (t["home_team"] == t["team_1"]).to_numpy(float) - (t["home_team"] == t["team_2"]).to_numpy(float)
    adopted_t1 = (t["adopted_home_team"] == t["team_1"]).to_numpy(float) - (t["adopted_home_team"] == t["team_2"]).to_numpy(float)

    out_df = {
        "match_id": d["match_id"].to_numpy(object), "over": d["over"].to_numpy(), "ball": d["ball"].to_numpy(),
        "delivery_seq": d["delivery_seq"].to_numpy(), "batting_team": d["batting_team"],
        "bowling_team": pd.Categorical(bowling_team), "batter": d["batter"], "bowler": d["bowler"],
        "innings": inn, "inn_runs": inn_runs, "inn_wickets": cum_out, "inn_balls": cum_legal, "inn_run_rate": run_rate,
        "recent_runs_36": _rolling(cum_runs, first_inn, RECENT_DELIVERIES),
        "recent_wickets_36": _rolling(cum_out, first_inn, RECENT_DELIVERIES),
        "partnership_runs": cum_runs - np.where(since, cum_runs[at], 0.0),
        "partnership_balls": cum_legal - np.where(since, cum_legal[at], 0.0),
        "bat_match_runs": bat_match, "bowl_match_runs": bowl_match, "lead": bat_match - bowl_match,
        "bat_innings_left": pd.Series(inn).map(BAT_INNINGS_LEFT).to_numpy(float),
        "bowl_innings_left": pd.Series(inn).map(BOWL_INNINGS_LEFT).to_numpy(float),
        "is_follow_on": from_ctx("follow_on"), "first_innings_lead": from_ctx("first_lead"),
        "prev_innings_declared": from_ctx("prev_declared"),
        "target": target, "runs_remaining": runs_remaining,
        "required_rate_time": runs_remaining / np.maximum(left, 1.0),
        "required_rate_local": runs_remaining / np.maximum(left_local, 1.0),
        "overs_elapsed": overs_elapsed, "overs_remaining_match": left,
        "host_overs_per_day": t["host_overs_per_day"].to_numpy(float)[match_code], "overs_remaining_local": left_local,
        "spin_share_so_far": spin_share, "time_fraction_remaining": left / scheduled, "wickets_in_hand": wickets_in_hand,
        "resources": wickets_in_hand * left, "resources_local": wickets_in_hand * left_local,
        "ball_age_overs": np.mod(cum_legal / balls_per_over, float(spec("tst")["new_ball_overs"])),
        "bat_team_elo": pick(t["team_1_elo"], t["team_2_elo"]), "bowl_team_elo": pick(t["team_2_elo"], t["team_1_elo"]),
        "elo_logit": np.log(p1 / (1 - p1))[match_code] * side_sign, "home_sign": home_t1[match_code] * side_sign,
        "adopted_sign": adopted_t1[match_code] * side_sign,
        "batter_rating": _lookup(_player_keys(d["batter"], names, match_code), p_key, bat_vals),
        "non_striker_rating": _lookup(_player_keys(d["non_striker"], names, match_code), p_key, bat_vals),
        "bowler_rating": _lookup(_player_keys(d["bowler"], names, match_code), p_key, bowl_vals),
        "bat_remaining_rating": remaining,
        "bat_squad_strength": pick(t["team_1_bat_strength"], t["team_2_bat_strength"]),
        "opp_bowl_strength": pick(t["team_2_bowl_strength"], t["team_1_bowl_strength"]),
        "opp_bat_strength": pick(t["team_2_bat_strength"], t["team_1_bat_strength"]),
        "own_bowl_strength": pick(t["team_1_bowl_strength"], t["team_2_bowl_strength"]),
        "p_pre_bat_win": pick(t["p_team_1_win"], t["p_team_2_win"]), "p_pre_draw": t["p_draw"].to_numpy(float)[match_code],
        "p_pre_bowl_win": pick(t["p_team_2_win"], t["p_team_1_win"]),
    }
    for c in ("trailing_draw_rate", "venue_avg_first_innings_score", "venue_draw_rate", "venue_bat_first_win_rate",
              "venue_runs_per_wicket", "venue_4th_innings_runs_per_wicket", "venue_match_count"):
        out_df[c] = t[c].to_numpy(float)[match_code]

    # Labels: the recorded result, from this row's batting side.
    y_t1 = t["result_class"].map({"team_1": 0, "draw": 1, "team_2": 2}).astype(int).to_numpy()[match_code]
    y = np.where(bats_t1, y_t1, 2 - y_t1).astype(np.int8)
    out_df["y_class"] = y
    out_df["decisive"] = (y != 1).astype(np.int8)
    out_df["bat_side_won"] = np.where(y == 1, np.nan, (y == 0).astype(float)).astype(np.float32)
    out_df["fold"] = t["fold"].to_numpy(np.int8)[match_code]

    s = pd.DataFrame(out_df)
    float_cols = [c for c in FEATURE_COLUMNS if c != "innings"]
    s[float_cols] = s[float_cols].astype(np.float32)
    s["innings"] = s["innings"].astype(np.int8)
    return s[IDENTITY_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS + ["fold"]]


class TstStateBuilder:
    """Loads the Phase 2-4 tables and builds the state frame."""

    def __init__(self, processed_path: str = "data/processed"):
        self.processed = processed_path

    def load_inputs(self) -> dict:
        from src.features.tst_elo_engine import TstEloEngine
        from src.features.tst_player_ratings import TstPlayerRatingEngine
        from src.features.tst_venue_engine import TstVenueEngine

        deliveries, innings, matches = TstLoader(processed_path=self.processed).load_all()
        elo = TstEloEngine(processed_path=self.processed).run(matches)
        venue = TstVenueEngine(processed_path=self.processed).run(matches, innings)
        players, squads = TstPlayerRatingEngine(processed_path=self.processed).run()
        prior = pd.read_parquet(f"{self.processed}/tst_prematch_oof.parquet")
        return {"deliveries": deliveries, "innings": innings, "matches": matches, "elo": elo, "venue": venue,
                "players": players, "squads": squads, "prior": prior}

    def build(self) -> pd.DataFrame:
        return build_states(**self.load_inputs())
