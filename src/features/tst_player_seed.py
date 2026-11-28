"""
Point-in-time ODI seeding for Test debutants (test_match_win_predictor_plan.md, Phase 8a).

A Test player with no Test history starts from the typical average for their batting slot, or the
new-bowler prior. This module offers a better start: the player's ODI rating as of the last ODI
STRICTLY BEFORE the Test, translated to runs per wicket by a coefficient learned only from debutants
whose first ten Tests had already finished by then.

    seeded prior (batter) = position prior + beta  x (ODI batting Elo  - 1500)
    seeded prior (bowler) = bowler prior   + gamma x (ODI bowling Elo  - 1500)

Why not the hnd approach (a latest-rating snapshot): a snapshot taken today contains the player's
whole later career, so it would leak across 20 years of Tests. Here the ODI rating comes from the
od player-Elo ledger (each row is the rating BEFORE that match), and nothing after the Test date is
read.

Players are matched on Cricsheet's person id, falling back to the exact name. The od corpus is
male-only, so women's formats can't reach this module.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

WINDOW_TESTS = 10     # a debutant's "first career" used to learn the coefficients
MIN_DEBUTANTS = 40    # no seed until this many debutants have a finished window
RIDGE = 50.0          # shrinks the coefficient toward zero (in units of dismissals x Elo^2 / 1000)


def _mode_map(frame: pd.DataFrame, key: str, value: str) -> dict:
    f = frame[[key, value]].dropna().astype(str)
    return f.groupby(key)[value].agg(lambda s: s.value_counts().index[0]).to_dict()


class OdRatingIndex:
    """Each player's od rating, looked up as of a date."""

    def __init__(self, od_ratings: pd.DataFrame, od_dates: pd.Series, od_names: dict, tst_ids: dict, rating_col: str = "effective_elo"):
        self.names, self.tst_ids = od_names, tst_ids          # od id -> od name, tst name -> person id
        self.series = {}
        r = od_ratings[["match_id", "player", "role", rating_col]].copy()
        r["match_id"] = r["match_id"].astype(str)
        r["date"] = r["match_id"].map(od_dates)
        r = r.dropna(subset=["date"]).sort_values("date")
        for (player, role), g in r.groupby(["player", "role"], sort=False):
            self.series[(player, role)] = (g["date"].to_numpy("datetime64[ns]"), g[rating_col].to_numpy(float))

    def od_name(self, tst_name: str) -> str:
        pid = self.tst_ids.get(tst_name)
        return self.names.get(pid, tst_name) if pid is not None else tst_name

    def as_of(self, tst_name: str, role: str, date) -> tuple:
        """(rating deviation from 1500, ODIs played before `date`), the latest rating strictly before
        `date`. (0.0, 0) for a player without ODI history."""
        s = self.series.get((self.od_name(tst_name), role))
        if s is None:
            return 0.0, 0
        n = int(np.searchsorted(s[0], np.datetime64(pd.Timestamp(date)), side="left"))
        return (float(s[1][n - 1] - 1500.0), n) if n else (0.0, 0)


def build_index(od_ratings: pd.DataFrame, od_matches: pd.DataFrame, od_deliveries: pd.DataFrame, tst_deliveries: pd.DataFrame,
                rating_col: str = "effective_elo") -> OdRatingIndex:
    names = {**_mode_map(od_deliveries, "batter_id", "batter"), **_mode_map(od_deliveries, "bowler_id", "bowler")}
    tst_ids = {**_mode_map(tst_deliveries, "batter", "batter_id"), **_mode_map(tst_deliveries, "bowler", "bowler_id")}
    dates = pd.Series(pd.to_datetime(od_matches["date"]).to_numpy(), index=od_matches["match_id"].astype(str))
    return OdRatingIndex(od_ratings, dates, names, tst_ids, rating_col)


class DebutSeed:
    """Seed offsets for first-time Test players, with coefficients that only use finished history."""

    def __init__(self, index: OdRatingIndex, bat_lines: dict, bowl_lines: dict, order: pd.DataFrame, bat_prior_by_position: tuple,
                 bowl_prior: float, min_odis: int = 1):
        self.index, self.min_odis = index, min_odis
        self.first_seen = {}
        rows = defaultdict(list)    # player -> [(date, match_id, mean position)] for each Test they were named in
        for mid, date, t1, t2, xi1, xi2 in zip(order["match_id"], order["match_date"], order["team_1"], order["team_2"],
                                               order["team_1_players"], order["team_2_players"]):
            for raw in (xi1, xi2):
                for pos, name in enumerate([x.strip() for x in str(raw or "").split(",") if x.strip()]):
                    rows[name].append((pd.Timestamp(date), mid, pos))
        self._windows = []   # (window end date, bat x, bat d, bat target, bowl x, bowl w, bowl target)
        last = len(bat_prior_by_position) - 1
        for name, apps in rows.items():
            first_date = apps[0][0]
            xb, nb = index.as_of(name, "batter", first_date)
            xw, nw = index.as_of(name, "bowler", first_date)
            self.first_seen[name] = first_date
            win = apps[:WINDOW_TESTS]
            if len(win) < WINDOW_TESTS or (nb < min_odis and nw < min_odis):
                continue
            r = d = 0.0
            expected = 0.0
            rc = w = 0.0
            for _, mid, pos in win:
                a, b = bat_lines.get(mid, {}).get(name, (0.0, 0.0)), bowl_lines.get(mid, {}).get(name, (0.0, 0.0, 0.0))
                r, d, rc, w = r + a[0], d + a[1], rc + b[0], w + b[1]
                expected += bat_prior_by_position[min(pos, last)] * a[1]
            self._windows.append((win[-1][0], xb if nb >= min_odis else 0.0, d, r - expected, xw if nw >= min_odis else 0.0, w, rc - bowl_prior * w))
        self._windows.sort(key=lambda t: t[0])
        w = self._windows
        self._ends = np.array([x[0].to_datetime64() for x in w], dtype="datetime64[ns]") if w else np.array([], dtype="datetime64[ns]")
        cum = lambda f: np.cumsum([f(x) for x in w]) if w else np.array([])
        self._bat_num, self._bat_den = cum(lambda x: x[1] * x[3]), cum(lambda x: x[2] * x[1] ** 2)
        self._bowl_num, self._bowl_den = cum(lambda x: x[4] * x[6]), cum(lambda x: x[5] * x[4] ** 2)

    def coefficients(self, date) -> tuple:
        """(beta, gamma) from debutants whose ten-Test window finished strictly before `date`."""
        n = int(np.searchsorted(self._ends, np.datetime64(pd.Timestamp(date)), side="left"))
        if n < MIN_DEBUTANTS:
            return 0.0, 0.0
        return (float(self._bat_num[n - 1] / (self._bat_den[n - 1] + RIDGE * 1000.0)),
                float(self._bowl_num[n - 1] / (self._bowl_den[n - 1] + RIDGE * 1000.0)))

    def offsets(self, name: str, date) -> tuple:
        """(batting prior offset, bowling prior offset), in runs per wicket, for a player seen for the first time."""
        beta, gamma = self.coefficients(date)
        xb, nb = self.index.as_of(name, "batter", date)
        xw, nw = self.index.as_of(name, "bowler", date)
        return (beta * xb if nb >= self.min_odis else 0.0), (gamma * xw if nw >= self.min_odis else 0.0)
