"""
Replay past matches pre-match, building each side's squad ratings several ways, and score each
price against the result. Read-only on the project. argv: project root, out dir, fmt=datadir ...

Variants (batting + bowling squad rating):
  train    the values the pipeline stored for the match (what the model was trained on)
  live     live_squads as it was before 2026-11-29: 7-name attack, 1500 for no rating, each
           player's stored effective_elo, "latest" picked by match_id as text
  rebuilt  training formula from only what live can know: whole XI, last stored raw rating and
           count, shrunk toward TODAY's team Elo, with decay
  bowlfix  live batting + rebuilt bowling
  liveBat  live batting + train bowling        liveBowl  train batting + live bowling
  team     no squad ratings (team Elo only)
Prices use predict()'s own un-tossed construction; matches in the model's fold map are scored
by the fold model that never saw them, later matches by the final model.
"""
import contextlib
import io
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

root, outdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
jobs = [a.split("=", 1) for a in sys.argv[3:]]
sys.path.insert(0, str(root))
os.chdir(root)
from src.betting.eligibility import classify_cricsheet_eligibility
from src.data_processing.format_spec import spec
from src.features.venue_aliases import resolve_venue_alias
from src.features.live_squads import xi_squad_elo
from src.features.player_elo_engine import (FRONTLINE_BOWL_MIN_RATE, FRONTLINE_BOWL_WINDOW, PlayerEloEngine,
                                            frontline_bowl_sort_key)
from src.models.xgb_win_probability import XGBWinProbabilityModel
from src.simulation.match_simulator import ATTACK_SIZE

VARIANTS = ("train", "live", "live_bowlfix", "live_date", "date_bowlfix", "rebuilt", "liveBat", "liveBowl", "team")


def new_player():
    return {"batter": None, "bowler": None, "batter_d": None, "bowler_d": None, "n_batter": 0, "n_bowler": 0,
            "rows": deque(maxlen=FRONTLINE_BOWL_WINDOW), "named": deque(maxlen=FRONTLINE_BOWL_WINDOW)}


def live_values(fmt, xi, state, order=""):
    rates, vols, bat, bowl = {}, {}, {}, {}
    for p in xi:
        s = state.get(p)
        if s and s["rows"]:
            rates[p] = float(np.mean([b for b, _ in s["rows"]]))
            vols[p] = float(np.mean([n for _, n in s["rows"]]))
        if s and s["batter" + order]:
            bat[p] = s["batter" + order][1]
        if s and s["bowler" + order]:
            bowl[p] = s["bowler" + order][1]
    ranked = sorted(xi, key=lambda p: frontline_bowl_sort_key(p, bowl.get(p, 0.0), rates, volumes=vols), reverse=True)
    team = {"lineup": [{"name": p, "effective_elo": bat.get(p, 1500.0)} for p in xi],
            "attack": [{"name": p, "effective_elo": bowl.get(p, 1500.0)} for p in ranked[:ATTACK_SIZE]]}
    return xi_squad_elo(team, fmt)


def rebuilt_values(engine, xi, state, team_elo, date, order="_d"):
    scaled = engine._team_to_player_scale(team_elo)
    eff = {"batter": {}, "bowler": {}}
    for p in xi:
        s = state.get(p)
        for role in ("batter", "bowler"):
            raw, n = 1500.0, 0
            if s and s[role + order]:
                raw = engine.calculate_decayed_elo(s[role + order][0], s[role + order][2], date)
                n = s[f"n_{role}"]
            r = n / (n + engine.min_matches_reliable)
            eff[role][p] = r * raw + (1.0 - r) * scaled
    key = {}
    for p in xi:
        named = state[p]["named"] if p in state else ()
        rate = sum(named) / len(named) if named else 0.0
        key[p] = eff["bowler"][p] if rate >= FRONTLINE_BOWL_MIN_RATE else 0.0
    return (engine._weighted_mean_by_position(xi, eff["batter"], scaled, engine.w_bat),
            engine._weighted_mean_by_bowling_rank(xi, eff["bowler"], scaled, engine.w_bowl, rank_key_map=key))


def replay(fmt, data):
    elo = pd.read_parquet(data / f"{fmt}_elo_ratings.parquet")
    pr = pd.read_parquet(data / f"{fmt}_player_elo_ratings.parquet")
    meta = pd.read_parquet(data / f"{fmt}_match_metadata.parquet",
                           columns=["match_id", "winner", "venue", "competition"])
    balls = pd.read_parquet(data / f"{fmt}_cricket_data.parquet", columns=["match_id", "bowler"])
    balls = {(str(mid), str(p)): n for (mid, p), n in
             balls.groupby(["match_id", "bowler"], observed=True).size().items()}
    for df in (elo, pr, meta):
        df["mid"] = df["match_id"].astype(str)
    meta = meta.drop_duplicates("mid").set_index("mid")
    squad_cols = ["team_1_batting_squad_elo", "team_1_bowling_squad_elo",
                  "team_2_batting_squad_elo", "team_2_bowling_squad_elo"]
    stored = pr.drop_duplicates("mid").set_index("mid")[squad_cols]
    rows_by_match = {}
    for r in pr[["mid", "player", "role", "raw_elo", "effective_elo"]].itertuples(index=False):
        rows_by_match.setdefault(r.mid, []).append(r)
    engine = PlayerEloEngine(format_type=fmt, processed_path=str(outdir / "unused"))
    state, records = {}, []
    elo["match_date"] = elo["match_date"].astype(str)
    for date, day in elo.sort_values(["match_date", "mid"]).groupby("match_date", sort=True):
        day_ts = pd.to_datetime(date)
        for m in day.itertuples(index=False):
            xis = [[p.strip() for p in str(s).split(",") if p.strip()][:11]
                   for s in (m.team_1_players, m.team_2_players)]
            if m.mid not in stored.index or m.mid not in meta.index or any(len(x) < 11 for x in xis):
                continue
            info = meta.loc[m.mid]
            if info["winner"] not in (m.team_1, m.team_2):
                continue
            live = [live_values(fmt, x, state) for x in xis]
            elos = (m.team_1_elo, m.team_2_elo)
            rebuilt = [rebuilt_values(engine, x, state, e, day_ts) for x, e in zip(xis, elos)]
            by_id = [rebuilt_values(engine, x, state, e, day_ts, order="") for x, e in zip(xis, elos)]
            dated = [live_values(fmt, x, state, order="_d") for x in xis]
            s = stored.loc[m.mid]
            train = [(s.iloc[0], s.iloc[1]), (s.iloc[2], s.iloc[3])]
            rec = {"mid": m.mid, "match_id": m.match_id, "date": date, "team_1": m.team_1, "team_2": m.team_2,
                   "elo_1": m.team_1_elo, "elo_2": m.team_2_elo, "venue": info["venue"],
                   "y": float(info["winner"] == m.team_1),
                   "eligible": classify_cricsheet_eligibility(fmt, info["competition"], [m.team_1, m.team_2]) is not None}
            for k in (0, 1):
                t = k + 1
                for name, (bat, bowl) in (("train", train[k]), ("live", live[k]), ("rebuilt", rebuilt[k]),
                                          ("live_bowlfix", (live[k][0], by_id[k][1])),
                                          ("live_date", dated[k]), ("date_bowlfix", (dated[k][0], rebuilt[k][1])),
                                          ("liveBat", (live[k][0], train[k][1])),
                                          ("liveBowl", (train[k][0], live[k][1]))):
                    rec[f"{name}_bat{t}"], rec[f"{name}_bowl{t}"] = float(bat), float(bowl)
            records.append(rec)
        for m in day.itertuples(index=False):          # results of the day become known afterwards
            played = {}
            for r in rows_by_match.get(m.mid, []):
                s = state.setdefault(r.player, new_player())
                row = (r.raw_elo, r.effective_elo, day_ts, str(m.match_id))
                s[r.role + "_d"] = row                                   # latest by date
                if s[r.role] is None or row[3] >= s[r.role][3]:          # latest by match_id text: live today
                    s[r.role] = row
                s[f"n_{r.role}"] += 1
                played[r.player] = played.get(r.player, False) or r.role == "bowler"
            for p, bowled in played.items():
                state[p]["rows"].append((float(bowled), float(balls.get((m.mid, p), 0))))
            for text in (m.team_1_players, m.team_2_players):
                for p in [x.strip() for x in str(text).split(",") if x.strip()]:
                    state.setdefault(p, new_player())["named"].append(int(played.get(p, False)))
    return pd.DataFrame(records), state


def states_frame(fmt, d, model, venues, variant, final_only=False):
    sp = spec(fmt)
    overs, bpo, total = float(sp["total_overs"]), float(sp["balls_per_over"]), float(sp["total_balls"])
    default = float(sp["default_venue_score"])
    cache = {}

    def venue_avg(v):
        if v not in cache:
            key = resolve_venue_alias(v, venues) if isinstance(v, str) and v else None
            cache[v] = float(venues[key]) if key and key in venues else default
        return cache[v]
    target = d["venue"].map(venue_avg).to_numpy(dtype=float)
    frames = []
    for bat_side, bowl_side in ((1, 2), (2, 1)):        # bat_side chases
        f = pd.DataFrame({"runs_remaining": target, "balls_remaining": total, "wickets_lost": 0.0,
                          "required_run_rate": target / (total / bpo), "run_rate": 0.0, "target": target,
                          "phase": "powerplay", "match_id": 999999 if final_only else d["match_id"].to_numpy(),
                          "batting_team_elo": d[f"elo_{bat_side}"].to_numpy(),
                          "bowling_team_elo": d[f"elo_{bowl_side}"].to_numpy(),
                          "batter_elo": 1500.0, "bowler_elo": 1500.0, "player_elo_diff": 0.0,
                          "venue_avg_first_innings_score": target,
                          "competition": "hnd" if fmt == "hnd" else ("odis" if fmt == "od" else "t20s"),
                          "total_overs": overs, "target_overs": overs, "innings": 2, "won_match": 0})  # unused label
        f["elo_diff"] = f["batting_team_elo"] - f["bowling_team_elo"]
        if variant != "team":
            f["batting_squad_elo"] = d[f"{variant}_bat{bat_side}"].to_numpy()
            f["bowling_squad_elo"] = d[f"{variant}_bowl{bowl_side}"].to_numpy()
            f["squad_elo_diff"] = f["batting_squad_elo"] - f["bowling_squad_elo"]
        frames.append(f)
    return frames


def price(fmt, d, model, venues, variant, final_only=False):
    a, b = states_frame(fmt, d, model, venues, variant, final_only)
    with contextlib.redirect_stdout(io.StringIO()):
        pa, pb = model.predict_batch(a), model.predict_batch(b)
    return 0.5 * pa + 0.5 * (1.0 - pb)


for fmt, datadir in jobs:
    data = Path(datadir)
    d, _ = replay(fmt, data)
    model = XGBWinProbabilityModel(format_type=fmt)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(None, cache_path=str(data / f"{fmt}_xgb_models.pkl"))
    lookup = data / f"{fmt}_venue_lookup.parquet"
    if not lookup.exists():
        lookup = data / f"{fmt}_venue_features.parquet"
    v = pd.read_parquet(lookup)
    venues = v.set_index("venue")["venue_avg_first_innings_score"].to_dict()
    keys = list(model.match_to_fold)
    if keys:                                           # same id type as the model's fold map
        d["match_id"] = d["mid"].map(type(keys[0]))
    d["out_of_fold"] = d["match_id"].map(lambda x: x in model.match_to_fold)
    for variant in VARIANTS:
        d[f"p_{variant}"] = price(fmt, d, model, venues, variant)
    d.to_parquet(outdir / f"replay_{fmt}.parquet", index=False)
    print(f"{fmt}: {len(d)} matches replayed ({int(d.out_of_fold.sum())} in the fold map), "
          f"{d.date.min()} to {d.date.max()}", flush=True)
