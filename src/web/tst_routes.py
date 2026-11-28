"""
Test match endpoints for the Flask app (test_match_win_predictor_plan.md, Phase 10).

    GET  /api/tst/meta           teams with current Elo, defaults for the manual predictor
    GET  /api/tst/matches        catalogue of Tests the model can replay
    GET  /api/tst/match/<id>     per-ball three-way probabilities, innings markers, scorecard summary
    POST /api/tst/predict        three-way probabilities for a hand-entered state

A blueprint in its own module so app.py needs two lines. The model, deliveries and rating tables load
the first time a /api/tst route is used (src/utils/lazy_format.py), keyed by MULTI_DAY_FORMATS and never
by ACTIVE_FORMATS, so no limited-overs registry gains or loses anything.

Probabilities are always from the point of view of the two named sides, with team_1 the side that batted
first. Classes inside the model run: 0 = batting side wins, 1 = draw, 2 = bowling side wins.
"""
import math
import re
import traceback

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request

from src.betting.live_scorecard import ESPNCricInfoScraper
from src.betting.tst_live import TstTimeLog, overs_bowled_today, parse_test_summary
from src.data_processing.format_spec import MULTI_DAY_FORMATS, is_espn_men_test, spec
from src.data_processing.tst_states import BAT_INNINGS_LEFT, BOWL_INNINGS_LEFT, FEATURE_COLUMNS, FOUR_DAY_OVERS_PER_DAY, TstStateBuilder, build_states
from src.features.live_squads import _load_cricinfo_id_map
from src.features.tst_elo_engine import TstEloParams, prepare_matches, rate_matches
from src.features.tst_venues import home_sides
from src.models.tst_prematch_model import TstPrematchModel  # noqa: F401  (unpickling needs the class importable)
from src.models.tst_win_model import TstWinModel, apply_boundaries, boundary_masks
from src.utils.lazy_format import LazyByFormat

tst_bp = Blueprint("tst", __name__)

PREMATCH_PATH = "data/processed/tst_prematch_model.pkl"
BALLS_PER_OVER = 6
FAR_FUTURE = "2100-01-01"


class TstBundle:
    """Everything the routes need, built once."""

    def __init__(self):
        import pickle

        self.model = TstWinModel.load()
        inputs = TstStateBuilder().load_inputs()
        self.matches = inputs.pop("matches")
        self.matches["match_id"] = self.matches["match_id"].astype(str)
        self.inputs = inputs
        with open(PREMATCH_PATH, "rb") as fh:
            self.prematch = pickle.load(fh)["post_toss"]["model"]
        self.scored_ids = {str(m) for m in self.inputs["prior"]["match_id"]} & set(self.matches.loc[self.matches["exclude_reason"] == "", "match_id"])
        venue = self.inputs["venue"]
        dates = self.matches.set_index("match_id")["date"]
        v = venue.assign(match_id=venue["match_id"].astype(str)).assign(date=lambda f: f["match_id"].map(dates)).sort_values("date")
        self.trailing_draw_rate = float(v["trailing_draw_rate"].iloc[-1])
        starters = self.inputs["players"]
        starters = starters[(~starters["is_substitute"]) & (starters["prior_tests"] >= 10)]
        self.default_bat = round(float(starters["bat_rating"].median()), 1)
        self.default_bowl = round(float(starters["bowl_rating"].median()), 1)
        self._elo = None
        self._ratings = None

    def latest_ratings(self) -> dict:
        """{Cricsheet name: (batting average, bowling average)} as each player stood going into their latest
        Test in the corpus, so that Test's own runs and wickets aren't in it yet."""
        if self._ratings is None:
            p = self.inputs["players"]
            order = p.assign(date=p["match_id"].astype(str).map(self.matches.set_index("match_id")["date"])).sort_values(["date", "match_id"])
            last = order.drop_duplicates("player", keep="last")
            self._ratings = {n: (float(a), float(w)) for n, a, w in zip(last["player"], last["bat_rating"], last["bowl_rating"])}
        return self._ratings

    def current_elo(self) -> dict:
        """Each team's rating as of now: a far-future placeholder Test per team, which updates nothing."""
        if self._elo is None:
            m = self.matches
            teams = sorted(set(m["team_1"]) | set(m["team_2"]))
            extra = pd.DataFrame([{
                "match_id": f"_now_{i}", "date": FAR_FUTURE, "last_date": FAR_FUTURE, "team_1": t, "team_2": teams[(i + 1) % len(teams)],
                "venue": "", "result_class": "draw", "win_type": "draw", "win_margin": 0, "exclude_reason": "placeholder"}
                for i, t in enumerate(teams)])
            frame = pd.concat([m[extra.columns.intersection(m.columns)], extra], ignore_index=True)
            prep = prepare_matches(frame)
            e1, e2, _ = rate_matches(prep, TstEloParams())
            names = prep["frame"]["team_1"].to_numpy(), prep["frame"]["team_2"].to_numpy()
            ids = prep["frame"]["match_id"].astype(str).to_numpy()
            out = {}
            for i, mid in enumerate(ids):
                if mid.startswith("_now_"):
                    out[names[0][i]] = float(e1[i])
                    out[names[1][i]] = float(e2[i])
            self._elo = out
        return self._elo


def _load_bundle(_fmt):
    return TstBundle()


TST_MODELS = LazyByFormat(_load_bundle, MULTI_DAY_FORMATS, "Test win model")


def _bundle() -> TstBundle:
    return TST_MODELS["tst"]


def _clean(obj):
    """NaN and infinity are not JSON; send null."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _result_text(r) -> str:
    kind, margin, winner = str(r["win_type"]), r["win_margin"], r["winner"]
    if r["result_class"] == "draw":
        return "Match drawn"
    if kind == "innings":
        return f"{winner} won by an innings and {int(margin)} runs"
    if kind == "runs":
        return f"{winner} won by {int(margin)} runs"
    if kind == "wickets":
        return f"{winner} won by {int(margin)} wickets"
    return f"{winner} won"


@tst_bp.route("/api/tst/matches")
def tst_matches():
    try:
        b = _bundle()
        m = b.matches.sort_values(["date", "match_id"], ascending=[False, False])
        out = [{"match_id": r["match_id"], "team_1": r["team_1"], "team_2": r["team_2"], "venue": str(r["venue"]), "city": str(r.get("city") or ""),
                "date": str(r["date"])[:10], "last_date": str(r["last_date"])[:10], "result": _result_text(r),
                "result_class": r["result_class"], "scored": r["match_id"] in b.scored_ids} for _, r in m.iterrows()]
        return jsonify(_clean(out))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def _innings_label(balls: float) -> str:
    return f"{int(balls // BALLS_PER_OVER)}.{int(balls % BALLS_PER_OVER)}"


@tst_bp.route("/api/tst/match/<match_id>")
def tst_match(match_id):
    try:
        b = _bundle()
        match_id = str(match_id)
        row = b.matches[b.matches["match_id"] == match_id]
        if row.empty:
            return jsonify({"error": f"No Test with id {match_id}"}), 404
        if match_id not in b.scored_ids:
            return jsonify({"error": "This Test is excluded from the model (awarded or non-standard result)."}), 404
        r = row.iloc[0]
        st = build_states(matches=row, **b.inputs)
        if st.empty:
            return jsonify({"error": "No ball-by-ball data for this Test."}), 404
        p = b.model.predict_batch(st)
        bat_is_t1 = (st["batting_team"].astype(str).to_numpy() == r["team_1"])
        p1 = np.where(bat_is_t1, p[:, 0], p[:, 2])
        p2 = np.where(bat_is_t1, p[:, 2], p[:, 0])
        pd_ = p[:, 1]
        q = apply_boundaries(st, st[["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float))
        first = st.iloc[0]
        t1_first = bool(str(first["batting_team"]) == r["team_1"])
        pre = [float(first["p_pre_bat_win"] if t1_first else first["p_pre_bowl_win"]), float(first["p_pre_draw"]),
               float(first["p_pre_bowl_win"] if t1_first else first["p_pre_bat_win"])]
        wk = st["inn_wickets"].to_numpy(float)
        inn = st["innings"].to_numpy(int)
        fell = np.r_[False, (wk[1:] > wk[:-1]) & (inn[1:] == inn[:-1])] | ((wk > 0) & np.r_[True, inn[1:] != inn[:-1]])
        overs = st["overs_elapsed"].to_numpy(float)
        decided = np.zeros(len(st), bool)
        bw, bl = boundary_masks(st)
        decided = bw | bl

        innings_df = b.inputs["innings"]
        innings_df = innings_df[innings_df["match_id"].astype(str) == match_id].sort_values("innings")
        summary = []
        for x in innings_df.itertuples(index=False):
            m = inn == x.innings
            summary.append({"innings": int(x.innings), "team": str(x.batting_team), "runs": int(x.runs), "wickets": int(x.wickets),
                            "overs": _innings_label(float(x.legal_balls)), "declared": bool(x.declared), "ended_by": str(x.ended_by),
                            "follow_on": bool(x.is_follow_on), "start_overs": float(overs[m][0]) if m.any() else None,
                            "p_team_1_at_end": float(p1[m][-1]) if m.any() else None, "p_draw_at_end": float(pd_[m][-1]) if m.any() else None,
                            "p_team_2_at_end": float(p2[m][-1]) if m.any() else None})
        out = {
            "match_id": match_id, "team_1": r["team_1"], "team_2": r["team_2"], "venue": str(r["venue"]), "city": str(r.get("city") or ""),
            "date": str(r["date"])[:10], "last_date": str(r["last_date"])[:10], "result": _result_text(r), "result_class": r["result_class"],
            "toss": f"{r['toss_winner']} chose to {r['toss_decision']}", "scheduled_days": int(r["scheduled_days"]),
            "held_out": match_id in {str(k) for k in b.model.match_to_fold},
            "p_pre": {"team_1": pre[0], "draw": pre[1], "team_2": pre[2]},
            "innings": summary,
            "points": {
                "overs": np.round(overs, 3).tolist(), "innings": inn.tolist(), "runs": st["inn_runs"].to_numpy(float).tolist(),
                "wickets": wk.astype(int).tolist(), "legal_balls": st["inn_balls"].to_numpy(float).astype(int).tolist(),
                "p_team_1": np.round(p1, 8).tolist(), "p_draw": np.round(pd_, 8).tolist(), "p_team_2": np.round(p2, 8).tolist(),
                "wicket": fell.tolist(), "decided": decided.tolist(),
            },
        }
        return jsonify(_clean(out))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@tst_bp.route("/api/tst/meta")
def tst_meta():
    try:
        b = _bundle()
        elo = b.current_elo()
        sp = spec("tst")
        return jsonify(_clean({
            "teams": [{"name": t, "elo": round(e, 1)} for t, e in sorted(elo.items(), key=lambda kv: -kv[1]) if t != "ICC World XI"],
            "defaults": {"batter_avg": b.default_bat, "non_striker_avg": b.default_bat, "bowler_avg": b.default_bowl},
            "overs_per_day": sp["overs_per_day"], "four_day_overs_per_day": FOUR_DAY_OVERS_PER_DAY, "innings_change_overs": sp["innings_change_overs"],
            "trailing_draw_rate": b.trailing_draw_rate, "home_bonus": TstEloParams().home_bonus,
        }))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


_OVERS = re.compile(r"^\s*(\d{1,3})(?:\.([0-5]))?\s*$")


def _legal_balls(value, label) -> int:
    """'45.3' -> 273 balls. Overs are written overs.balls, so '45.6' is not a valid entry."""
    m = _OVERS.match(str(value))
    if not m:
        raise ValueError(f"{label}: enter overs as 45 or 45.3 (balls 0 to 5 after the point)")
    return int(m.group(1)) * BALLS_PER_OVER + int(m.group(2) or 0)


def _number(value, label, lo, hi, integer=False):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: a number is required")
    if not math.isfinite(x) or x < lo or x > hi:
        raise ValueError(f"{label}: must be between {lo:g} and {hi:g}")
    return int(x) if integer else x


def manual_frame(b: TstBundle, body: dict) -> tuple:
    """Validates a hand-entered state and builds its row (see state_frame)."""
    elo = b.current_elo()
    t1, t2 = str(body.get("team_1", "")), str(body.get("team_2", ""))
    if t1 not in elo or t2 not in elo or t1 == t2:
        raise ValueError("Choose two different teams from the list.")
    host = body.get("host", "neutral")
    if host not in ("team_1", "team_2", "neutral"):
        raise ValueError("host: team_1, team_2 or neutral")
    days = _number(body.get("scheduled_days", 5), "scheduled days", 4, 5, integer=True)
    innings = _number(body.get("innings"), "innings", 1, 4, integer=True)
    follow_on = bool(body.get("follow_on", False)) and innings >= 3
    prev = body.get("previous") or []
    if len(prev) != innings - 1:
        raise ValueError(f"Enter the {innings - 1} earlier innings (runs and overs).")
    cur_runs = _number(body.get("runs"), "runs", 0, 1500, integer=True)
    cur_wk = _number(body.get("wickets"), "wickets", 0, 9, integer=True)
    cur_balls = _legal_balls(body.get("overs"), "overs this innings")
    if cur_balls > 400 * BALLS_PER_OVER:
        raise ValueError("overs this innings: too many")

    previous = [{"runs": _number(x.get("runs"), f"innings {k + 1} runs", 0, 1500, integer=True),
                 "balls": _legal_balls(x.get("overs"), f"innings {k + 1} overs"), "declared": bool(x.get("declared", False))}
                for k, x in enumerate(prev)]
    return state_frame(
        b, team_1=t1, team_2=t2, host=host, days=days, innings=innings, follow_on=follow_on, previous=previous,
        runs=cur_runs, wickets=cur_wk, balls=cur_balls,
        batter_avg=_number(body.get("batter_avg", b.default_bat), "batter average", 1, 200),
        non_striker_avg=_number(body.get("non_striker_avg", b.default_bat), "non-striker average", 1, 200),
        bowler_avg=_number(body.get("bowler_avg", b.default_bowl), "bowler average", 5, 200))


def batting_order(t1: str, t2: str, follow_on: bool) -> list:
    """Who bats in innings 1 to 4: innings 3 is the side that batted first again unless the follow-on was enforced."""
    return [t1, t2, t2 if follow_on else t1, t1 if follow_on else t2]


def state_frame(b: TstBundle, *, team_1: str, team_2: str, host: str, days: int, innings: int, follow_on: bool, previous: list,
                runs: int, wickets: int, balls: int, batter_avg: float, non_striker_avg: float, bowler_avg: float) -> tuple:
    """One state row exactly as tst_states.build_states would build it for that point in a Test.

    previous: [{"runs", "balls" (legal), "declared"}] for the innings before this one. Used by the manual
    predictor and the live tracker, so the two cannot drift apart.
    """
    sp = spec("tst")
    elo = b.current_elo()
    t1, t2, cur_runs, cur_wk, cur_balls = team_1, team_2, runs, wickets, balls
    order = batting_order(t1, t2, follow_on)
    bat, bowl = order[innings - 1], (t2 if order[innings - 1] == t1 else t1)
    totals, first, prev_balls = {t1: 0.0, t2: 0.0}, {}, 0
    for k, x in enumerate(previous):
        totals[order[k]] += x["runs"]
        first.setdefault(order[k], x["runs"])
        prev_balls += x["balls"]
    prev_declared = bool(previous[-1].get("declared", False)) if previous else False
    bat_prior, bowl_prior = totals[bat], totals[bowl]
    inn_runs = float(cur_runs)
    target = bowl_prior - bat_prior + 1.0 if innings == 4 else np.nan
    left_scheduled = days * (FOUR_DAY_OVERS_PER_DAY if days == 4 else float(sp["overs_per_day"]))
    overs_elapsed = (prev_balls + cur_balls) / BALLS_PER_OVER + float(sp["innings_change_overs"]) * (innings - 1)
    left = max(left_scheduled - overs_elapsed, 0.0)
    wickets_in_hand = 10.0 - cur_wk
    runs_remaining = target - inn_runs

    # Pre-match probabilities, from the same model and Elo the stored states use.
    e1, e2 = elo[t1], elo[t2]
    adv = TstEloParams().home_bonus * ((host == "team_1") - (host == "team_2"))
    p_exp = 1.0 / (1.0 + 10.0 ** ((e2 - e1 - adv) / 400.0))
    elo_logit = math.log(p_exp / (1 - p_exp))
    pre = pd.DataFrame({"elo_logit": [elo_logit], "elo_abs": [abs(elo_logit)], "trailing_draw_rate": [b.trailing_draw_rate]})
    p1, pdraw, p2 = b.prematch.predict_proba(pre)[0]
    t1_bats = bat == t1
    sign = 1.0 if t1_bats else -1.0

    row = {
        "innings": innings, "inn_runs": inn_runs, "inn_balls": float(cur_balls),
        "inn_run_rate": inn_runs / (cur_balls / BALLS_PER_OVER) if cur_balls else 0.0,
        "bat_match_runs": bat_prior + inn_runs, "bowl_match_runs": bowl_prior, "lead": bat_prior + inn_runs - bowl_prior,
        "bat_innings_left": float(BAT_INNINGS_LEFT[innings]), "bowl_innings_left": float(BOWL_INNINGS_LEFT[innings]),
        "is_follow_on": 1.0 if follow_on else 0.0,
        "first_innings_lead": (first[bat] - first[bowl]) if innings >= 3 and bat in first and bowl in first else np.nan,
        "prev_innings_declared": 1.0 if prev_declared else 0.0,
        "target": target, "runs_remaining": runs_remaining,
        "required_rate_time": runs_remaining / max(left, 1.0) if innings == 4 else np.nan,
        "overs_elapsed": overs_elapsed, "overs_remaining_match": left, "time_fraction_remaining": left / left_scheduled,
        "wickets_in_hand": wickets_in_hand, "resources": wickets_in_hand * left,
        "ball_age_overs": (cur_balls / BALLS_PER_OVER) % float(sp["new_ball_overs"]),
        "bat_team_elo": elo[bat], "bowl_team_elo": elo[bowl], "elo_logit": elo_logit * sign,
        "trailing_draw_rate": b.trailing_draw_rate,
        "p_pre_bat_win": float(p1 if t1_bats else p2), "p_pre_draw": float(pdraw), "p_pre_bowl_win": float(p2 if t1_bats else p1),
        "batter_rating": float(batter_avg), "non_striker_rating": float(non_striker_avg), "bowler_rating": float(bowler_avg),
    }
    frame = pd.DataFrame([{c: row.get(c, np.nan) for c in FEATURE_COLUMNS}])
    frame["match_id"] = "_manual_"
    return frame, {"bat": bat, "bowl": bowl, "t1_bats": t1_bats, "pre": [float(p1), float(pdraw), float(p2)], "elo": {t1: e1, t2: e2},
                   "target": None if innings != 4 else float(target), "overs_left": left}


class Unpriceable(Exception):
    """A live Test the model must not price, with the reason to show."""


def price_live(b: TstBundle, parsed: dict, id_map: dict = None) -> dict:
    """Three-way probabilities for a parsed ESPN Test state (tst_live.parse_test_summary).

    The time input is the same overs-bowled proxy used in training. ESPN's day and session are returned
    for display and never reach the model.
    """
    elo = b.current_elo()
    unknown = [n for n in parsed["team_names"] if n not in elo]
    if unknown:
        raise Unpriceable(f"No Test rating for {', '.join(unknown)} (Cricsheet withholds Afghanistan; other sides have no Tests in the data), so this Test isn't priced.")
    if parsed["state"] == "post":
        raise Unpriceable("The match is over.")

    innings = parsed["innings"]
    if innings:
        t1 = innings[0]["team"]
        t2 = next(n for n in parsed["team_names"] if n != t1)
        follow_on = len(innings) >= 3 and innings[1]["team"] == t2 and innings[2]["team"] == t2
        if [x["team"] for x in innings] != batting_order(t1, t2, follow_on)[:len(innings)]:
            raise Unpriceable("The batting order doesn't fit a normal Test (a forfeit?), so it isn't priced.")
        current, previous = innings[-1], innings[:-1]
    else:  # nothing bowled yet: the model returns the pre-match probability at the first ball
        t1, t2 = parsed["team_names"]
        follow_on, current, previous = False, {"innings": 1, "runs": 0, "wickets": 0, "balls": 0, "all_out": False, "declared": False}, []

    home, _ = home_sides(parsed["venue"], t1, t2)
    if home is None and parsed.get("venue_country") in (t1, t2):
        home = parsed["venue_country"]
    host = "team_1" if home == t1 else "team_2" if home == t2 else "neutral"

    if id_map is None:
        id_map = _load_cricinfo_id_map()
    ratings = b.latest_ratings()

    def rating_of(person, column, default):
        if person:
            name = id_map.get(str(person.get("id")), person.get("name"))
            if name in ratings:
                return ratings[name][column], True
        return default, False

    batters = parsed.get("batters") or []
    on_strike, s_known = rating_of(batters[0] if batters else None, 0, b.default_bat)
    other, o_known = rating_of(batters[1] if len(batters) > 1 else None, 0, b.default_bat)
    bowler, w_known = rating_of(parsed.get("bowler"), 1, b.default_bowl)

    frame, info = state_frame(
        b, team_1=t1, team_2=t2, host=host, days=4 if parsed["scheduled_days"] == 4 else 5, innings=current.get("innings", 1),
        follow_on=follow_on, previous=previous, runs=current["runs"], wickets=min(current["wickets"], 10), balls=current["balls"],
        batter_avg=on_strike, non_striker_avg=other, bowler_avg=bowler)
    p = b.model.predict_batch(frame, use_final=True)[0]
    bat_won, bowl_won = boundary_masks(frame)
    p1, p2 = (p[0], p[2]) if info["t1_bats"] else (p[2], p[0])
    between = bool(innings) and (current["all_out"] or current["declared"])
    return {
        "team_1": t1, "team_2": t2, "batting": info["bat"], "bowling": info["bowl"], "host": home,
        "p_team_1": float(p1), "p_draw": float(p[1]), "p_team_2": float(p2),
        "p_pre": {"team_1": info["pre"][0], "draw": info["pre"][1], "team_2": info["pre"][2]},
        "decided": bool(bat_won[0] or bowl_won[0]), "between_innings": between, "target": info["target"],
        "proxy": {"overs_elapsed": float(frame["overs_elapsed"].iloc[0]), "overs_left": info["overs_left"]},
        "players": {"batter_rating_known": s_known, "non_striker_rating_known": o_known, "bowler_rating_known": w_known},
    }


@tst_bp.route("/api/tst/live/games")
def tst_live_games():
    """Men's Tests on ESPN's scoreboard. Cheap: loads no model."""
    try:
        games = ESPNCricInfoScraper.list_live_games(include_upcoming=True)
        out = [g for g in games if is_espn_men_test(g.get("event_type"), g.get("class_card"),
                                                    f"{g.get('name')} {g.get('league_name')} {g.get('team_a')} {g.get('team_b')}")]
        return jsonify(out)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Couldn't read ESPN's scoreboard: {e}"}), 502


@tst_bp.route("/api/tst/live/<event_id>")
def tst_live(event_id):
    league_id = request.args.get("league_id", "")
    if not event_id.isdigit() or not league_id.isdigit():
        return jsonify({"error": "event_id and league_id must be numbers"}), 400
    try:
        scraper = ESPNCricInfoScraper()
        scraper.connect(event_id, league_id)
        data = scraper.fetch_summary()
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Couldn't read the match from ESPN: {e}"}), 502
    try:
        header = data.get("header") or {}
        comp = (header.get("competitions") or [{}])[0]
        cls = comp.get("class") or {}
        text = " ".join([str(header.get("name", "")), str((header.get("league") or {}).get("name", ""))])
        if not is_espn_men_test(cls.get("eventType"), cls.get("generalClassCard"), text):
            return jsonify({"error": "Not a men's international Test."}), 400
        parsed = parse_test_summary(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    out = {k: parsed[k] for k in ("event_id", "state", "status", "session", "day", "local_time", "scheduled_days", "toss", "venue",
                                  "innings", "batters", "bowler", "team_names")}
    out["overs_bowled_today"] = overs_bowled_today(parsed)
    try:
        b = _bundle()
        priced = price_live(b, parsed)
        out["prediction"] = priced
    except Unpriceable as e:
        priced = None
        out["unpriced_reason"] = str(e)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    try:  # the true-time log must never break the page
        TstTimeLog().record(parsed, priced["proxy"] if priced else None, priced)
    except Exception:
        traceback.print_exc()
    return jsonify(_clean(out))


@tst_bp.route("/api/tst/predict", methods=["POST"])
def tst_predict():
    try:
        b = _bundle()
        frame, info = manual_frame(b, request.get_json(force=True, silent=True) or {})
        p = b.model.predict_batch(frame, use_final=True)[0]
        bat_won, bowl_won = boundary_masks(frame)
        t1_bats = info["t1_bats"]
        p1, p2 = (p[0], p[2]) if t1_bats else (p[2], p[0])
        body = request.get_json(force=True, silent=True)
        return jsonify(_clean({
            "team_1": body["team_1"], "team_2": body["team_2"], "batting": info["bat"], "bowling": info["bowl"],
            "p_team_1": float(p1), "p_draw": float(p[1]), "p_team_2": float(p2),
            "p_pre": {"team_1": info["pre"][0], "draw": info["pre"][1], "team_2": info["pre"][2]},
            "decided": bool(bat_won[0] or bowl_won[0]), "target": info["target"], "overs_left": info["overs_left"],
            "note": "Estimated from the final model. Time left assumes a flat day length; rain lost so far is not known.",
        }))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
