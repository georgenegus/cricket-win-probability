"""
Player Elo for Test cricket (test_match_win_predictor_plan.md, Phase 3c).

A subclass, so player_elo_engine.py (whose hash keys all six limited-overs caches) is untouched.
It replaces the shared per-match aggregation, which assumes one innings per side:
  - dismissals are capped at 1 per MATCH there, so a batter out in both innings counted once;
  - the striker is credited with every wicket, even when the non-striker is run out;
  - bowlers are credited with run outs and retirements, and charged for byes and leg byes.

Pricing a wicket at about one batting average (wicket_value, in runs) makes the batter update
close to runs - wicket_value x dismissals: balls faced cancels out, so a patient batter isn't
penalised for scoring slowly.

Always run with force=True (the default here): the inherited cache check hashes only the base
engine file, so it would not notice a change to this one.

Status: lost the Phase 3c comparison. Even at its best settings (the defaults below) it predicts a
player's next Test less well than a plain career average, so the pipeline uses the ratings in
tst_player_ratings.py. This class still supplies their per-match aggregation.
"""
import pandas as pd

from src.features.player_elo_engine import PlayerEloEngine

# Measured on the Test corpus (Phase 0 / Phase 2).
AVG_RUNS_PER_BALL = 0.5203       # batter runs per legal ball
AVG_WICKETS_PER_BALL = 0.0168    # dismissals per legal ball
# The engine uses one baseline for both roles. Bowlers are charged extras (0.5302 runs per legal
# ball) and don't get run outs (28,137 of 28,903 dismissals), so their totals are rescaled to the
# same baseline. Otherwise every bowler would drift down by a constant each match.
BOWLER_RUNS_SCALE = 0.5203 / 0.5302
BOWLER_WICKET_SCALE = 28903 / 28137

# Squad-strength weights: each batting position's share of balls faced, and each bowling rank's
# share of balls bowled, measured on the 585 Tests from 2004 to 2018 (the sweep's development set).
# A flat mean counts a number 11's batting and a part-timer's bowling as much as an opener's or
# the strike bowler's. Five bowlers send down 97% of a team's overs.
W_BAT_TST = [0.1312, 0.1218, 0.1424, 0.1365, 0.1317, 0.1056, 0.0858, 0.0603, 0.0418, 0.0276, 0.0154]
W_BOWL_TST = [0.2903, 0.2339, 0.1974, 0.1629, 0.0864, 0.0240]


class TstPlayerEloEngine(PlayerEloEngine):
    """Writes tst_player_elo_ratings.parquet."""

    def __init__(self, k_runs: float = 0.03, wicket_value: float = 130.0, decay_days: float = 730.0,
                 min_matches_reliable: float = 2, processed_path: str = "data/processed"):
        super().__init__(k_runs=k_runs, k_wickets=k_runs * wicket_value, decay_days=decay_days,
                         min_matches_reliable=min_matches_reliable, processed_path=processed_path,
                         format_type="tst", form_window=15)
        self.avg_runs_per_ball = AVG_RUNS_PER_BALL
        self.avg_wickets_per_ball = AVG_WICKETS_PER_BALL
        self.w_bat = W_BAT_TST
        self.w_bowl = W_BOWL_TST

    def aggregate(self, deliveries: pd.DataFrame, elo_df: pd.DataFrame) -> tuple:
        """Per-match batting and bowling lines, in the shape the inherited run() expects."""
        cols = ["match_id", "batting_team", "batter", "bowler", "player_out", "runs_off_bat",
                "bowler_runs", "bowler_wicket", "is_legal"]
        d = deliveries[cols].copy()
        for c in ("batting_team", "batter", "bowler"):
            d[c] = d[c].astype(str)

        bat = d.groupby(["match_id", "batting_team", "batter"], sort=True).agg(
            runs=("runs_off_bat", "sum"), balls_faced=("is_legal", "sum")).reset_index()
        outs = d.loc[d["player_out"].notna(), ["match_id", "batting_team", "player_out"]].copy()
        outs["batter"] = outs["player_out"].astype(str)
        outs = outs.groupby(["match_id", "batting_team", "batter"]).size().rename("dismissals").reset_index()
        bat = bat.merge(outs, on=["match_id", "batting_team", "batter"], how="left")
        bat["dismissals"] = bat["dismissals"].fillna(0).astype(int)

        bowl = d.groupby(["match_id", "batting_team", "bowler"], sort=True).agg(
            runs_conceded=("bowler_runs", "sum"), balls_bowled=("is_legal", "sum"),
            wickets=("bowler_wicket", "sum")).reset_index()
        bowl["runs_conceded"] = bowl["runs_conceded"] * BOWLER_RUNS_SCALE
        bowl["wickets"] = bowl["wickets"] * BOWLER_WICKET_SCALE

        # From the match table rather than the deliveries: a Test washed out after one innings
        # has only one batting team in its deliveries, but its bowlers still have an opponent.
        teams = elo_df[["match_id", "team_1", "team_2"]].copy()
        teams["teams"] = [[a, b] for a, b in zip(teams["team_1"], teams["team_2"])]
        return bat, bowl, teams[["match_id", "teams"]]

    def run(self, deliveries_df: pd.DataFrame, elo_df: pd.DataFrame, force: bool = True,
            precomputed_stats=None, seed_ratings=None) -> pd.DataFrame:
        if precomputed_stats is None:
            precomputed_stats = self.aggregate(deliveries_df, elo_df)
        return super().run(deliveries_df, elo_df, force=True, precomputed_stats=precomputed_stats,
                           seed_ratings=seed_ratings)
