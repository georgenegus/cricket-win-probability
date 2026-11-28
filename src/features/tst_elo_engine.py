"""
Team Elo for Test cricket (test_match_win_predictor_plan.md, Phase 3a).

A subclass that replaces run() rather than hooks added to EloEngine: editing elo_engine.py changes
its source hash, which deletes and rebuilds all six limited-overs Elo caches and restarts the VM.

Differences from limited-overs Elo:
  - a draw is half a win for each side (EloEngine skips any match without a winner);
  - an innings win has its own margin scaling (EloEngine sees it as a plain runs win);
  - home advantage uses the Test ground table, with Pakistan's UAE "adopted home" separate;
  - every constant comes from scripts/tst_elo_sweep.py, none from the T20 `else` branch.

The rating loop is the plain function rate_matches() so the sweep and production share one
implementation.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.tst_loader import TstLoader
from src.features.elo_engine import EloEngine
from src.features.tst_venues import country_of, home_sides
from src.utils.cache_manager import CacheManager

START_ELO = 1500.0
_VENUES_FILE = Path(__file__).with_name("tst_venues.py")


@dataclass(frozen=True)
class TstEloParams:
    """Defaults are the scripts/tst_elo_sweep.py selection (2026-11-22; chosen on 585 Tests from
    2004-18, holdout Brier 0.17489 on 289 Tests from 2019 vs 0.19421 for inherited T20 constants).

    decay_days=inf switches decay off; k_max == k_min is a fixed K. Decay, margin of victory and
    the UAE adopted-home bonus are off because each failed to improve the development Brier with
    a match-paired t of at least 2. k_min=10 is a deliberate floor so veteran sides can still move.
    """
    k_max: float = 160.0
    k_min: float = 10.0
    k_scale: float = 5.0
    decay_days: float = math.inf
    decay_rate: float = 0.9
    home_bonus: float = 100.0
    adopted_home_bonus: float = 0.0
    margin_runs_coef: float = 0.0
    margin_runs_div: float = 100.0
    margin_wickets_coef: float = 0.0
    innings_bonus: float = 0.0


def prepare_matches(matches: pd.DataFrame) -> dict:
    """Plain arrays for the rating loop, in chronological order."""
    m = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    names = sorted(set(m["team_1"]) | set(m["team_2"]))
    index = {t: i for i, t in enumerate(names)}
    sides = [home_sides(v, a, b) for v, a, b in zip(m["venue"], m["team_1"], m["team_2"])]
    home = [x[0] for x in sides]
    adopted = [x[1] for x in sides]
    score = m["result_class"].map({"team_1": 1.0, "team_2": 0.0, "draw": 0.5}).astype(float).to_numpy().copy()
    score[(m["exclude_reason"] != "").to_numpy()] = np.nan  # no rating update
    return {
        "frame": m, "n_teams": len(names),
        "t1": [index[t] for t in m["team_1"]], "t2": [index[t] for t in m["team_2"]],
        "day": pd.to_datetime(m["date"]).map(pd.Timestamp.toordinal).tolist(),
        "home": [1 if h == a else 2 if h == b else 0 for h, a, b in zip(home, m["team_1"], m["team_2"])],
        "adopted": [1 if h == a else 2 if h == b else 0 for h, a, b in zip(adopted, m["team_1"], m["team_2"])],
        "home_team": home, "adopted_team": adopted, "score": score.tolist(),
        "win_type": m["win_type"].tolist(), "margin": m["win_margin"].astype(float).tolist(),
    }


def rate_matches(prep: dict, p: TstEloParams) -> tuple:
    """Returns (team_1_elo, team_2_elo, team_1_expected), each recorded BEFORE that match."""
    n = len(prep["t1"])
    elo = [START_ELO] * prep["n_teams"]
    played = [0] * prep["n_teams"]
    last = [None] * prep["n_teams"]
    out1, out2, out_exp = np.empty(n), np.empty(n), np.empty(n)
    decays = math.isfinite(p.decay_days)
    log_rate = math.log(p.decay_rate) if decays else 0.0

    def decayed(team, day):
        if decays and last[team] is not None:
            gap = day - last[team]
            if gap > p.decay_days:
                return START_ELO + (elo[team] - START_ELO) * math.exp(log_rate * (gap - p.decay_days) / p.decay_days)
        return elo[team]

    for i in range(n):
        a, b, day = prep["t1"][i], prep["t2"][i], prep["day"][i]
        e1, e2 = decayed(a, day), decayed(b, day)
        elo[a], elo[b] = e1, e2
        adv = p.home_bonus * ((prep["home"][i] == 1) - (prep["home"][i] == 2)) + \
            p.adopted_home_bonus * ((prep["adopted"][i] == 1) - (prep["adopted"][i] == 2))
        exp1 = 1.0 / (1.0 + 10.0 ** ((e2 - e1 - adv) / 400.0))
        out1[i], out2[i], out_exp[i] = e1, e2, exp1

        last[a], last[b] = day, day
        s1 = prep["score"][i]
        k1 = p.k_min + (p.k_max - p.k_min) / (1.0 + played[a] / p.k_scale)
        k2 = p.k_min + (p.k_max - p.k_min) / (1.0 + played[b] / p.k_scale)
        played[a] += 1
        played[b] += 1
        if s1 != s1:  # NaN: excluded result
            continue
        kind, margin = prep["win_type"][i], prep["margin"][i]
        if kind == "runs":
            mult = 1.0 + p.margin_runs_coef * math.log1p(margin / p.margin_runs_div)
        elif kind == "innings":
            mult = 1.0 + p.innings_bonus + p.margin_runs_coef * math.log1p(margin / p.margin_runs_div)
        elif kind == "wickets":
            mult = 1.0 + p.margin_wickets_coef * (margin - 1.0)
        else:
            mult = 1.0
        elo[a] = e1 + k1 * (s1 - exp1) * mult
        elo[b] = e2 + k2 * ((1.0 - s1) - (1.0 - exp1)) * mult
    return out1, out2, out_exp


class TstEloEngine(EloEngine):
    """Pre-match team Elo for every Test; writes tst_elo_ratings.parquet."""

    def __init__(self, params: TstEloParams = None, processed_path: str = "data/processed"):
        super().__init__(use_dynamic_k=True, use_margin=True, use_decay=True, use_home_away=True,
                         processed_path=processed_path, format_type="tst")
        self.params = params or TstEloParams()
        self.processed = processed_path

    def _sources(self):
        return [Path(__file__), _VENUES_FILE]

    def run(self, metadata_df: pd.DataFrame = None, force: bool = False) -> pd.DataFrame:
        if metadata_df is None:
            _, metadata_df = TstLoader(processed_path=self.processed).load_summary()
        if not force and CacheManager.is_cache_valid(self.cache_file, self._sources()):
            cached = pd.read_parquet(self.cache_file)
            if set(cached["match_id"]) == set(metadata_df["match_id"]):
                print(f"Loading Test Elo ratings from cache: {self.cache_file}")
                return cached

        prep = prepare_matches(metadata_df)
        e1, e2, exp = rate_matches(prep, self.params)
        m = prep["frame"]
        df = pd.DataFrame({
            "match_id": m["match_id"], "team_1": m["team_1"], "team_2": m["team_2"],
            "team_1_elo": e1, "team_2_elo": e2, "team_1_expected": exp,
            "home_team": prep["home_team"], "adopted_home_team": prep["adopted_team"],
            "host_country": m["venue"].map(country_of),
            "toss_winner": m["toss_winner"], "toss_decision": m["toss_decision"],
            "match_date": m["date"], "team_1_players": m["team_1_players"], "team_2_players": m["team_2_players"],
            "team_1_subs": m["team_1_subs"], "team_2_subs": m["team_2_subs"],
        })
        print(f"Saving Test Elo ratings to cache: {self.cache_file}")
        df.to_parquet(self.cache_file, index=False, compression="snappy")
        CacheManager.register_cache(self.cache_file, self._sources())
        return df
