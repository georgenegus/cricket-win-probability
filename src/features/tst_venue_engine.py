"""
Pre-match venue and host features for Tests (test_match_win_predictor_plan.md, Phase 3b).

Estimates shrink in two levels, ground -> host country -> all Tests, because most grounds have
hosted fewer than 20 Tests and conditions are largely national.

Leakage: Tests overlap. One ending on 5 January must not inform another that started on 3
January, so a Test enters these statistics only once its LAST day is before the current Test's
first day, rather than simply being earlier in date order.
"""
import heapq
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.format_spec import spec
from src.data_processing.tst_loader import TstLoader
from src.features.tst_venues import country_of, ground_of
from src.utils.cache_manager import CacheManager

# Shrinkage strength, in Tests, chosen on 2004-18 by scripts/tst_baselines.py (Phase 4).
K_GROUND = 10.0
K_COUNTRY = 1.0

HOST_RATE_WINDOW = 30      # the host country's last N Tests that reached day 5
GLOBAL_RATE_WINDOW = 100
RATE_QUANTILE = 0.75       # an upper quantile limits the pull of rain-shortened days
K_RATE = 10.0
DRAW_WINDOW = 100
K_DRAW = 10.0

# Weak starting values, used only until the first Tests have finished.
START = {"first": spec("tst")["default_venue_score"], "draw": 0.25, "bat_first": 0.40, "rpw": 33.0,
         "rpw4": 28.0, "wickets_per_test": 32.0, "wickets_inn4": 6.0}

_STATS = (  # output column, numerator, denominator, starting value
    ("venue_avg_first_innings_score", "first_runs", "first_n", "first"),
    ("venue_draw_rate", "draws", "n", "draw"),
    ("venue_bat_first_win_rate", "bat_first_wins", "n", "bat_first"),
    ("venue_runs_per_wicket", "runs", "wickets", "rpw"),
    ("venue_4th_innings_runs_per_wicket", "runs4", "wickets4", "rpw4"),
)


def _new_scope() -> dict:
    return defaultdict(float)


def _shrunk(glob, country, ground, num, den, start, unit, k_ground, k_country):
    g = glob[num] / glob[den] if glob[den] > 0 else start
    c = (country[num] + k_country * unit * g) / (country[den] + k_country * unit)
    return (ground[num] + k_ground * unit * c) / (ground[den] + k_ground * unit)


def compute_venue_features(matches: pd.DataFrame, innings: pd.DataFrame,
                           k_ground: float = K_GROUND, k_country: float = K_COUNTRY) -> pd.DataFrame:
    """One row per Test, using only Tests that finished before it began."""
    m = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    by_match = {k: g for k, g in innings.groupby("match_id", sort=False)}

    glob, countries, grounds = _new_scope(), defaultdict(_new_scope), defaultdict(_new_scope)
    host_rates, global_rates = defaultdict(lambda: deque(maxlen=HOST_RATE_WINDOW)), deque(maxlen=GLOBAL_RATE_WINDOW)
    recent_draws = deque(maxlen=DRAW_WINDOW)
    pending, records = [], []

    def absorb(row):
        inn = by_match.get(row.match_id)
        if inn is None:
            return
        scopes = (glob, countries[country_of(row.venue)], grounds[ground_of(row.venue)])
        is_draw = float(row.result_class == "draw")
        first = inn[inn["innings"] == 1]
        fourth = inn[inn["innings"] == 4]
        for s in scopes:
            s["n"] += 1
            s["draws"] += is_draw
            s["bat_first_wins"] += float(row.result_class == "team_1")
            s["runs"] += float(inn["runs"].sum())
            s["wickets"] += float(inn["wickets"].sum())
            # A first innings cut short by the end of the match says little about par.
            if len(first) and first["ended_by"].iloc[0] in ("all_out", "declared"):
                s["first_runs"] += float(first["runs"].iloc[0])
                s["first_n"] += 1
            if len(fourth):
                s["runs4"] += float(fourth["runs"].iloc[0])
                s["wickets4"] += float(fourth["wickets"].iloc[0])
                s["n4"] += 1
        recent_draws.append(is_draw)
        if row.n_dates >= 5:
            rate = float(inn["legal_balls"].sum()) / 6.0 / row.n_dates
            host_rates[country_of(row.venue)].append(rate)
            global_rates.append(rate)

    for order, row in enumerate(m.itertuples(index=False)):
        while pending and pending[0][0] < row.date:
            absorb(heapq.heappop(pending)[2])

        country, ground = country_of(row.venue), ground_of(row.venue)
        c_scope = countries[country] if country else _new_scope()
        g_scope = grounds[ground] if ground else _new_scope()
        units = {"n": 1.0, "first_n": 1.0,
                 "wickets": glob["wickets"] / glob["n"] if glob["n"] else START["wickets_per_test"],
                 "wickets4": glob["wickets4"] / glob["n4"] if glob["n4"] else START["wickets_inn4"]}
        rec = {"match_id": row.match_id, "ground": ground, "host_country": country, "venue_match_count": int(g_scope["n"])}
        for col, num, den, start in _STATS:
            rec[col] = _shrunk(glob, c_scope, g_scope, num, den, START[start], units[den], k_ground, k_country)

        g_rate = float(np.quantile(global_rates, RATE_QUANTILE)) if global_rates else float(spec("tst")["overs_per_day"])
        h = host_rates[country] if country in host_rates else ()
        if len(h):
            rec["host_overs_per_day"] = (len(h) * float(np.quantile(h, RATE_QUANTILE)) + K_RATE * g_rate) / (len(h) + K_RATE)
        else:
            rec["host_overs_per_day"] = g_rate
        rec["trailing_draw_rate"] = (sum(recent_draws) + K_DRAW * START["draw"]) / (len(recent_draws) + K_DRAW)
        records.append(rec)

        if row.exclude_reason == "":
            heapq.heappush(pending, (row.last_date, order, row))
    return pd.DataFrame(records)


class TstVenueEngine:
    """Writes tst_venue_features.parquet."""

    def __init__(self, processed_path: str = "data/processed"):
        self.processed = processed_path
        self.cache_file = Path(processed_path) / "tst_venue_features.parquet"

    @staticmethod
    def _sources():
        return [Path(__file__), Path(__file__).with_name("tst_venues.py")]

    def run(self, matches: pd.DataFrame = None, innings: pd.DataFrame = None, force: bool = False) -> pd.DataFrame:
        if matches is None or innings is None:
            innings, matches = TstLoader(processed_path=self.processed).load_summary()
        if not force and CacheManager.is_cache_valid(self.cache_file, self._sources()):
            cached = pd.read_parquet(self.cache_file)
            if set(cached["match_id"]) == set(matches["match_id"]):
                print(f"Loading Test venue features from cache: {self.cache_file}")
                return cached
        df = compute_venue_features(matches, innings)
        print(f"Saving Test venue features to cache: {self.cache_file}")
        df.to_parquet(self.cache_file, index=False, compression="snappy")
        CacheManager.register_cache(self.cache_file, self._sources())
        return df
