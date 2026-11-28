"""
Recency-weighted career ratings for Test players (test_match_win_predictor_plan.md, Phase 3c).

A batter's rating is a batting average and a bowler's a bowling average, both in runs per wicket,
each computed only from Tests before this one:

    rating = (recent-weighted runs + k x prior) / (recent-weighted wickets + k)

The prior is what a player in that batting slot, or a new bowler, typically averages, so a debutant
number 10 doesn't start out rated like an opener.

Cricsheet's info.players is NOT a pre-match team sheet. It follows the order players actually
batted and includes in-match replacements, slotted in wherever they batted. So nothing here reads
a Test's own listed order:
  - a player's slot is their typical position in earlier Tests (their role, for a debutant);
  - replacements come from Cricsheet's replacement records, and get a rating but no say in squad
    strength, because nobody knows before the match that they will play.

Bowling strength weights each player by their share of their team's overs in recent Tests, and any
share left unclaimed (debutants) is filled at the new-bowler prior.
"""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.tst_loader import TstLoader
from src.features.tst_elo_engine import TstEloEngine
from src.features.tst_player_elo_engine import TstPlayerEloEngine, W_BAT_TST
from src.utils.cache_manager import CacheManager

RECENT_APPEARANCES = 10
SLOT_HISTORY = 10

# Mean batting position by Cricinfo playing role, Tests from 2004 to 2018. Used only for a debutant.
ROLE_SLOT = {"Opening Batter": 1.76, "Top order Batter": 3.58, "Batter": 3.71, "Middle order Batter": 4.83,
             "Batting Allrounder": 5.77, "Wicketkeeper Batter": 5.78, "Allrounder": 5.88, "Wicketkeeper": 7.00,
             "Bowling Allrounder": 7.70, "Bowler": 9.56}
DEFAULT_SLOT = 5.86


@dataclass(frozen=True)
class TstRatingParams:
    """Defaults are the scripts/tst_player_rating_sweep.py selection (2026-11-22), chosen on Tests
    from 2004 to 2018. bowl_prior_weight=20 is a deliberate cap: see the sweep's WEIGHTS note."""
    bat_half_life: float = 15.0     # in the player's own Tests; inf = plain career average
    bat_prior_weight: float = 12.0  # in dismissals
    bowl_half_life: float = 10.0
    bowl_prior_weight: float = 20.0  # in wickets
    bowl_prior: float = 40.0
    # Batting average by position in the XI, 2004-18.
    bat_prior_by_position: tuple = (36.8, 35.3, 41.0, 42.7, 42.5, 35.2, 31.5, 23.0, 16.3, 11.9, 9.2)


@lru_cache(maxsize=1)
def load_player_roles(path: str = "data/processed/player_meta.csv") -> dict:
    """{Cricsheet name: Cricinfo playing role}. Empty if the registry isn't available."""
    if not Path(path).exists():
        return {}
    meta = pd.read_csv(path, dtype=str, usecols=["unique_name", "playing_role"]).dropna()
    return dict(zip(meta["unique_name"], meta["playing_role"]))


def _decay(half_life: float) -> float:
    return 1.0 if not np.isfinite(half_life) else 0.5 ** (1.0 / half_life)


def _names(raw) -> list:
    return [x.strip() for x in str(raw or "").split(",") if x.strip()]


def _match_lines(stats: tuple) -> tuple:
    """{match: {player: (runs, dismissals)}} and {match: {player: (runs, wickets, balls)}}."""
    bat, bowl, _ = stats
    b = bat.groupby(["match_id", "batter"], sort=False)[["runs", "dismissals"]].sum()
    w = bowl.groupby(["match_id", "bowler"], sort=False)[["runs_conceded", "wickets", "balls_bowled"]].sum()
    bat_lines, bowl_lines = {}, {}
    for (mid, p), r, d in zip(b.index, b["runs"].to_numpy(float), b["dismissals"].to_numpy(float)):
        bat_lines.setdefault(mid, {})[p] = (r, d)
    for (mid, p), r, wk, balls in zip(w.index, w["runs_conceded"].to_numpy(float), w["wickets"].to_numpy(float),
                                      w["balls_bowled"].to_numpy(float)):
        bowl_lines.setdefault(mid, {})[p] = (r, wk, balls)
    return bat_lines, bowl_lines


def _new_state() -> dict:
    return {"r": 0.0, "d": 0.0, "br": 0.0, "bw": 0.0, "tests": 0,
            "share": deque(maxlen=RECENT_APPEARANCES), "slots": deque(maxlen=SLOT_HISTORY)}


def compute_player_ratings(stats: tuple, elo_df: pd.DataFrame, p: TstRatingParams = None, roles: dict = None, seed=None) -> tuple:
    """Returns (player_df, squad_df): pre-match ratings per player per Test, and per Test.

    `stats` is TstPlayerEloEngine.aggregate()'s output; `elo_df` supplies dates, the named players
    and their replacements. Players are recorded BEFORE that Test's performance is added.

    `seed` (tst_player_seed.DebutSeed, Phase 8a) is optional. When given, a player seen for the first
    time starts from a prior shifted by their ODI rating as of that Test's date. Without it nothing
    changes.
    """
    p = p or TstRatingParams()
    roles = load_player_roles() if roles is None else roles
    bat_lines, bowl_lines = _match_lines(stats)
    lam_bat, lam_bowl = _decay(p.bat_half_life), _decay(p.bowl_half_life)
    last_prior = len(p.bat_prior_by_position) - 1
    state, players, squads = {}, [], []
    order = elo_df.sort_values(["match_date", "match_id"])
    for mid, date, t1, t2, xi1, xi2, sub1, sub2 in zip(order["match_id"], order["match_date"], order["team_1"], order["team_2"],
                                                       order["team_1_players"], order["team_2_players"],
                                                       order["team_1_subs"], order["team_2_subs"]):
        sides = []
        for team, raw, raw_subs in ((t1, xi1, sub1), (t2, xi2, sub2)):
            named, subs = _names(raw), set(_names(raw_subs))
            expected = {}
            for name in named:
                if name not in state:
                    state[name] = _new_state()
                    if seed is not None:
                        state[name]["bat_off"], state[name]["bowl_off"] = seed.offsets(name, date)
                s = state[name]
                expected[name] = float(np.median(s["slots"])) if s["slots"] else ROLE_SLOT.get(roles.get(name), DEFAULT_SLOT)
            # Ties break on the name: the Test's own listed order must have no influence.
            starters = sorted((n for n in named if n not in subs), key=lambda n: (expected[n], n))
            slot = {n: i for i, n in enumerate(starters)}
            bat_sum = weight = bowl_sum = claimed = 0.0
            for name in sorted(named):
                s = state[name]
                is_substitute = name in subs
                idx = min(int(round(expected[name])) - 1, last_prior) if is_substitute else min(slot[name], last_prior)
                prior = p.bat_prior_by_position[max(idx, 0)]
                bat = (s["r"] + p.bat_prior_weight * (prior + s.get("bat_off", 0.0))) / (s["d"] + p.bat_prior_weight)
                bowl = (s["br"] + p.bowl_prior_weight * (p.bowl_prior + s.get("bowl_off", 0.0))) / (s["bw"] + p.bowl_prior_weight)
                share = float(np.mean(s["share"])) if s["share"] else 0.0
                if not is_substitute:
                    w = W_BAT_TST[idx]
                    bat_sum += w * bat
                    weight += w
                    bowl_sum += share * bowl
                    claimed += share
                players.append({"match_id": mid, "player": name, "team": team, "expected_slot": max(idx, 0) + 1,
                                "prior_tests": s["tests"], "bat_rating": bat, "bowl_rating": bowl,
                                "recent_bowl_share": share, "is_substitute": is_substitute,
                                "bat_seed": s.get("bat_off", 0.0), "bowl_seed": s.get("bowl_off", 0.0)})
            bat_strength = bat_sum / weight if weight else p.bat_prior_by_position[4]
            # Unclaimed overs are bowled at the new-bowler prior; shares above 1 are normalised.
            bowl_strength = (bowl_sum + max(0.0, 1.0 - claimed) * p.bowl_prior) / max(1.0, claimed)
            sides.append((bat_strength, bowl_strength, named))
        squads.append({"match_id": mid, "team_1_bat_strength": sides[0][0], "team_1_bowl_strength": sides[0][1],
                       "team_2_bat_strength": sides[1][0], "team_2_bowl_strength": sides[1][1]})

        # Only now does this Test's performance, and its batting order, enter the history.
        b_line, w_line = bat_lines.get(mid, {}), bowl_lines.get(mid, {})
        for _, _, named in sides:
            team_balls = sum(w_line.get(x, (0, 0, 0))[2] for x in named)
            for pos, name in enumerate(named, 1):
                s = state[name]
                r, d = b_line.get(name, (0.0, 0.0))
                br, bw, balls = w_line.get(name, (0.0, 0.0, 0.0))
                s["r"], s["d"] = lam_bat * s["r"] + r, lam_bat * s["d"] + d
                s["br"], s["bw"] = lam_bowl * s["br"] + br, lam_bowl * s["bw"] + bw
                s["share"].append(balls / team_balls if team_balls else 0.0)
                s["slots"].append(pos)
                s["tests"] += 1
    return pd.DataFrame(players), pd.DataFrame(squads)


class TstPlayerRatingEngine:
    """Writes tst_player_ratings.parquet and tst_squad_ratings.parquet."""

    def __init__(self, params: TstRatingParams = None, processed_path: str = "data/processed"):
        self.params = params or TstRatingParams()
        self.processed = processed_path
        self.player_file = Path(processed_path) / "tst_player_ratings.parquet"
        self.squad_file = Path(processed_path) / "tst_squad_ratings.parquet"

    @staticmethod
    def _sources():
        here = Path(__file__)
        return [here, here.with_name("tst_player_elo_engine.py"), here.with_name("tst_elo_engine.py"),
                here.parents[1] / "data_processing" / "tst_loader.py"]

    def run(self, force: bool = False) -> tuple:
        """Returns (player_df, squad_df)."""
        loader = TstLoader(processed_path=self.processed)
        _, matches = loader.load_summary()
        if not force and all([CacheManager.is_cache_valid(f, self._sources()) for f in (self.player_file, self.squad_file)]):
            squads = pd.read_parquet(self.squad_file)
            if set(squads["match_id"]) == set(matches["match_id"]):
                print(f"Loading Test player ratings from cache: {self.player_file}")
                return pd.read_parquet(self.player_file), squads
        deliveries, _, matches = loader.load_all()
        elo = TstEloEngine(processed_path=self.processed).run(matches)
        stats = TstPlayerEloEngine(processed_path=self.processed).aggregate(deliveries, elo)
        del deliveries
        players, squads = compute_player_ratings(stats, elo, self.params)
        for frame, target in ((players, self.player_file), (squads, self.squad_file)):
            print(f"Saving {target.name}")
            frame.to_parquet(target, index=False, compression="snappy")
            CacheManager.register_cache(target, self._sources())
        return players, squads
