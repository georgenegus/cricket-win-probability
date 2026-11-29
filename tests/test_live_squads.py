"""
Tests for resolving live ESPN players to their ratings (src/features/live_squads.py). No
network, no model: the loaders read small files written to a temporary project directory.

    py tests/test_live_squads.py
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import live_squads as ls
from src.features.player_elo_engine import PlayerEloEngine

FMT = "t20w"


def clear_caches():
    ls._CRICINFO_ID_MAP_CACHE = None
    ls._CRICSHEET_ID_CACHE = None
    for cache in (ls._RATING_NAME_CACHE, ls._LATEST_PLAYER_ELO_CACHE, ls._ELO_PLAYER_DF_CACHE,
                  ls._ELO_TEAM_DF_CACHE, ls._NAMED_BOWLED_CACHE):
        cache.clear()


class InTempProject(unittest.TestCase):
    """Runs each test from an empty directory laid out like the project's data folder."""

    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        os.makedirs("data/processed")
        os.makedirs("data/raw/cricsheet_register")
        clear_caches()

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()
        clear_caches()

    def write_register(self, rows):
        pd.DataFrame(rows, columns=["identifier", "name", "unique_name", "key_cricinfo", "key_cricinfo_2"]).to_csv(
            "data/raw/cricsheet_register/people.csv", index=False)

    def write_meta(self, rows):
        pd.DataFrame(rows, columns=["cricinfo_id", "cricsheet_id", "unique_name"]).to_csv(
            "data/processed/player_meta.csv", index=False)

    def write_deliveries(self, rows):
        """rows: (match_date, identifier, name) of a batter."""
        df = pd.DataFrame({"match_date": [r[0] for r in rows]})
        for role in ("batter", "bowler", "non_striker"):
            df[role] = [r[2] for r in rows]
            df[f"{role}_id"] = [r[1] for r in rows]
        df.astype("category").to_parquet(f"data/processed/{FMT}_cricket_data.parquet", index=False)


class TestRatingNames(InTempProject):
    def test_player_missing_from_player_meta_is_found_through_the_register(self):
        self.write_meta([])
        self.write_register([("id1", "E Larosa", "E Larosa", "1351912", None)])
        self.write_deliveries([("2026-10-31", "id1", "E Larosa")])
        self.assertEqual(ls._load_rating_names(FMT), {"1351912": "E Larosa"})

    def test_match_data_name_wins_over_the_register_name(self):
        self.write_meta([("1343643", "id2", "Lucy Hamilton")])
        self.write_register([("id2", "LK Hamilton", "Lucy Hamilton", "1343643", None)])
        self.write_deliveries([("2026-11-01", "id2", "LK Hamilton")])
        self.assertEqual(ls._load_rating_names(FMT)["1343643"], "LK Hamilton")

    def test_latest_match_decides_a_changed_name(self):
        self.write_register([("id3", "x", "x", "5", "6")])
        self.write_deliveries([("2026-01-01", "id3", "Old Name"), ("2026-11-01", "id3", "New Name")])
        self.assertEqual(ls._load_rating_names(FMT), {"5": "New Name", "6": "New Name"})

    def test_player_meta_fills_register_gaps(self):
        self.write_meta([("77", "id4", "A Player")])
        self.write_deliveries([("2026-11-01", "id4", "A Player")])
        self.assertEqual(ls._load_rating_names(FMT), {"77": "A Player"})

    def test_name_last_used_by_someone_else_is_not_returned(self):
        self.write_register([("old", "x", "x", "1", None), ("new", "x", "x", "2", None)])
        self.write_deliveries([("2022-01-01", "old", "Imran Khan"), ("2026-01-01", "new", "Imran Khan")])
        self.assertEqual(ls._load_rating_names(FMT), {"2": "Imran Khan"})

    def test_name_used_by_two_players_on_its_latest_date_is_not_returned(self):
        self.write_register([("a", "x", "x", "1", None), ("b", "x", "x", "2", None)])
        self.write_deliveries([("2026-01-01", "a", "S Khan"), ("2026-01-01", "b", "S Khan")])
        self.assertEqual(ls._load_rating_names(FMT), {})

    def test_missing_files_give_an_empty_map(self):
        self.assertEqual(ls._load_rating_names(FMT), {})


class TestBuildLiveTeam(unittest.TestCase):
    """A side of 5 bowlers and 6 batters who have never bowled, plus the lookups under test."""

    def build(self, players, ratings, rating_names=None, meta=None, elos=None):
        """elos: {(name, role): Elo} for any rating that should differ from 1600."""
        latest = {}
        for key in ratings:
            value = (elos or {}).get(key, 1600.0)
            latest[key] = {"effective_elo": value, "raw_elo": value, "recent_form": 0.0,
                           "matches": 10, "last_date": "2026-11-01"}
        with mock.patch.multiple(
                ls, find_recent_squad=lambda *a, **k: None,
                _load_latest_player_elo=lambda *a, **k: latest,
                _load_named_bowled=lambda *a, **k: {},
                _load_rating_names=lambda fmt: rating_names or {},
                _load_cricinfo_id_map=lambda: meta or {},
                _load_bowling_rates=lambda fmt: {n: 1.0 for n, role in ratings if role == "bowler"},
                _load_bowling_volumes=lambda fmt: {}):
            return ls.build_live_team("Team", players, FMT)[0]

    def side(self):
        players = [{"id": str(i), "name": f"Player {i}"} for i in range(11)]
        ratings = [(f"Player {i}", "batter") for i in range(11)] + [(f"Player {i}", "bowler") for i in range(6, 11)]
        return players, ratings

    def test_batters_padding_the_attack_are_not_unrated(self):
        players, ratings = self.side()
        team = self.build(players, ratings)
        self.assertTrue(any(not p["rated"] for p in team["attack"]))     # the per-role flag is unchanged
        self.assertEqual(team["quality"]["unrated_count"], 0)

    def test_bowler_who_has_never_batted_is_not_unrated(self):
        players, ratings = self.side()
        ratings.remove(("Player 10", "batter"))
        self.assertEqual(self.build(players, ratings)["quality"]["unrated_count"], 0)

    def test_player_with_no_rating_at_all_is_unrated(self):
        players, ratings = self.side()
        ratings.remove(("Player 0", "batter"))
        self.assertEqual(self.build(players, ratings)["quality"]["unrated_names"], ["Player 0"])

    def test_identifier_name_is_used_when_player_meta_name_has_no_rating(self):
        players, ratings = self.side()
        players[0] = {"id": "1343643", "name": "Lucy Hamilton"}
        ratings[0] = ("LK Hamilton", "batter")
        team = self.build(players, ratings, rating_names={"1343643": "LK Hamilton"},
                          meta={"1343643": "Lucy Hamilton"})
        self.assertEqual(team["quality"]["unrated_count"], 0)
        self.assertEqual(team["lineup"][0]["effective_elo"], 1600.0)

    def test_rated_player_meta_name_is_kept(self):
        """A lookup that already reached a rating must not move to another name."""
        players, ratings = self.side()
        players[0] = {"id": "9", "name": "Imran Khan"}
        ratings[0] = ("Imran Khan (2)", "batter")
        ratings.append(("Imran Khan", "batter"))
        team = self.build(players, ratings, rating_names={"9": "Imran Khan"}, meta={"9": "Imran Khan (2)"},
                          elos={("Imran Khan (2)", "batter"): 1700.0, ("Imran Khan", "batter"): 1300.0})
        self.assertEqual(team["lineup"][0]["effective_elo"], 1700.0)

    def test_player_meta_still_used_when_the_identifier_has_no_match_data(self):
        players, ratings = self.side()
        players[0] = {"id": "9", "name": "Brandon King"}
        ratings[0] = ("BA King", "batter")
        self.assertEqual(self.build(players, ratings, meta={"9": "BA King"})["quality"]["unrated_count"], 0)


class TestLatestRating(InTempProject):
    """Ratings files laid out as the pipeline writes them."""

    def write_ratings(self, matches, players):
        """matches: (match_id, date, team_1_players, team_2_players); players: (match_id, name, role, raw)."""
        pd.DataFrame(matches, columns=["match_id", "match_date", "team_1_players", "team_2_players"]).to_parquet(
            f"data/processed/{FMT}_elo_ratings.parquet", index=False)
        pd.DataFrame([{"match_id": m, "player": n, "role": r, "raw_elo": e, "effective_elo": e, "recent_form": 0.0}
                      for m, n, r, e in players]).to_parquet(
            f"data/processed/{FMT}_player_elo_ratings.parquet", index=False)

    def test_latest_is_by_date_not_by_match_id_text(self):
        """"951391" sorts after "1548903" as text; it was played ten years earlier."""
        self.write_ratings([("951391", "2016-09-05", "", ""), ("1548903", "2026-09-10", "", "")],
                           [("951391", "Nigar Sultana", "batter", 1368.0),
                            ("1548903", "Nigar Sultana", "batter", 1653.0)])
        r = ls._load_latest_player_elo(FMT)[("Nigar Sultana", "batter")]
        self.assertEqual((r["raw_elo"], r["effective_elo"], r["matches"], r["last_date"]),
                         (1653.0, 1653.0, 2, "2026-09-10"))

    def test_named_but_idle_match_counts_as_not_bowling(self):
        self.write_ratings([("2", "2026-01-02", "A, B", "C"), ("1", "2026-01-01", "A", "C")],
                           [("1", "A", "bowler", 1500.0), ("2", "B", "batter", 1500.0)])
        named = ls._load_named_bowled(FMT)
        self.assertEqual(named["A"], [1, 0])
        self.assertEqual(named["B"], [0])


def history(raw, matches, last_date="2026-11-01"):
    return {"raw_elo": raw, "matches": matches, "last_date": last_date}


def player(batter=None, bowler=None, recent_bowled=()):
    return {"batter": batter, "bowler": bowler, "recent_bowled": list(recent_bowled)}


class TestSquadElo(unittest.TestCase):
    def rate(self, inputs, fmt=FMT, team_elo=1600.0, as_of="2026-11-02"):
        return ls.xi_squad_elo({"squad_inputs": inputs}, fmt, team_elo=team_elo, as_of=as_of)

    def test_unrated_players_count_as_an_ordinary_member_of_the_side(self):
        for value in self.rate([player()] * 11):
            self.assertAlmostEqual(value, 1600.0)

    def test_rating_is_shrunk_toward_the_team_by_experience(self):
        """10 matches is half reliable: halfway between the raw 1800 and the team's 1600."""
        bat, bowl = self.rate([player(batter=history(1800.0, 10))] * 11)
        self.assertAlmostEqual(bat, 1700.0)
        self.assertAlmostEqual(bowl, 1600.0)

    def test_womens_bowling_averages_the_whole_xi(self):
        inputs = [player(bowler=history(1800.0, 10), recent_bowled=[1])] + [player()] * 10
        self.assertAlmostEqual(self.rate(inputs)[1], (1700.0 + 10 * 1600.0) / 11)

    def test_long_absence_decays_the_raw_rating(self):
        fresh = self.rate([player(batter=history(1800.0, 10))] * 11)[0]
        stale = self.rate([player(batter=history(1800.0, 10, "2024-01-01"))] * 11)[0]
        self.assertLess(stale, fresh)
        self.assertGreater(stale, 1600.0)

    def test_a_live_xi_needs_the_team_elo(self):
        with self.assertRaises(ValueError):
            ls.xi_squad_elo({"squad_inputs": [player()] * 11}, FMT)

    def test_other_squads_keep_the_mean_of_their_effective_ratings(self):
        side = [{"name": str(i), "effective_elo": 1550.0} for i in range(11)]
        for value in ls.xi_squad_elo({"lineup": side, "attack": side[:7]}, FMT):
            self.assertAlmostEqual(value, 1550.0)


class TestMatchesTraining(InTempProject):
    """Runs the real training engine, then hands xi_squad_elo() the state that stood before the
    third match: it must return exactly the squad ratings training stored for that match."""

    TEAMS = {"Alpha": [f"A{i}" for i in range(11)], "Beta": [f"B{i}" for i in range(11)]}

    def corpus(self):
        balls, matches = [], []
        for n, (mid, date) in enumerate((("900", "2026-01-01"), ("1500000", "2026-01-05"), ("1000", "2026-01-09"))):
            matches.append({"match_id": mid, "match_date": date, "team_1": "Alpha", "team_2": "Beta",
                            "team_1_elo": 1560.0 + 5 * n, "team_2_elo": 1470.0 - 5 * n,
                            "team_1_players": ",".join(self.TEAMS["Alpha"]),
                            "team_2_players": ",".join(self.TEAMS["Beta"])})
            for batting, bowling in (("Alpha", "Beta"), ("Beta", "Alpha")):
                for over in range(8):                   # four batters and six bowlers take part
                    for ball in range(6):
                        runs = (over * 3 + ball + n + (batting == "Beta")) % 5
                        balls.append({"match_id": mid, "batting_team": batting,
                                      "batter": self.TEAMS[batting][over % 4],
                                      "bowler": self.TEAMS[bowling][5 + over % 6], "runs_off_bat": runs,
                                      "total_runs": runs, "wicket": int(ball == 5 and over % 3 == 0),
                                      "is_wide": 0, "is_noball": 0})
        return pd.DataFrame(balls), pd.DataFrame(matches)

    def check(self, fmt):
        balls, matches = self.corpus()
        with contextlib.redirect_stdout(io.StringIO()):
            stored = PlayerEloEngine(format_type=fmt, form_window=15).run(balls, matches, force=True)
        third = matches.iloc[2]
        before, third_rows = stored[stored.match_id != "1000"], stored[stored.match_id == "1000"]
        for side, team in ((1, "Alpha"), (2, "Beta")):
            inputs = []
            for name in self.TEAMS[team]:
                entry = player(recent_bowled=[int(((before.match_id == m) & (before.player == name)
                                                    & (before.role == "bowler")).any()) for m in ("900", "1500000")])
                for role in ("batter", "bowler"):
                    played = before[(before.player == name) & (before.role == role)]
                    if len(played):
                        now = third_rows[(third_rows.player == name) & (third_rows.role == role)].iloc[0]
                        entry[role] = history(float(now.raw_elo), len(played), third.match_date)
                inputs.append(entry)
            bat, bowl = ls.xi_squad_elo({"squad_inputs": inputs}, fmt, team_elo=third[f"team_{side}_elo"],
                                         as_of=third.match_date)
            self.assertAlmostEqual(bat, third_rows[f"team_{side}_batting_squad_elo"].iloc[0], places=6)
            self.assertAlmostEqual(bowl, third_rows[f"team_{side}_bowling_squad_elo"].iloc[0], places=6)

    def test_position_and_rank_weighted_format(self):
        self.check("t20")

    def test_uniform_weight_format(self):
        self.check("t20w")


if __name__ == "__main__":
    unittest.main()
