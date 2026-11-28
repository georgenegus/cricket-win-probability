"""
Live in-play chase model for the blend book (markdowns/betting/inplay_blend_book_plan.md).

The Phase 5 backtest priced every chase ball with build_replay_states() -> StateBuilder ->
XGBWinProbabilityModel.predict_batch(), i.e. 46 features including striker / non-striker /
bowler ratings, squad ratings, recent form, scoring momentum and spin match-ups. The older
live path (LiveStateBuilder, app.py /api/live/state) fills most of those with placeholders
(every player 1500, fixed venue rate), so a blend fitted on the backtest would be applied to a
different model. This module instead rebuilds the live match as Cricsheet-shaped delivery rows
(src/betting/espn_ball_feed.py) and runs it through the SAME StateBuilder, with:

  * team ratings: each team's latest rating (the convention PreMatchPredictor uses live);
  * player ratings: each player's latest rating (live_squads._load_latest_player_elo, the
    convention the live Monte Carlo and team-news bettor use);
  * squad ratings: the announced XIs weighted exactly as live_squads.xi_squad_elo;
  * venue features: left to the model's defaults -- build_replay_states() never merges them,
    so neither did the backtest the blend was fitted on;
  * team_1 = the side batting first (true for every row of the historical rating files).

The match id is not in the model's fold map, so the final model + calibrator are used -- the
live counterpart of the backtest's out-of-fold predictions.
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ESPN league name -> Cricsheet competition code (the folder names under data/raw/t20). Only
# codes the model encodes matter; anything else falls to the model's default (t20s).
_ESPN_LEAGUE_CODES = [
    (r"indian premier league|\bipl\b", "ipl"),
    (r"big bash", "bbl"),
    (r"pakistan super league|\bpsl\b", "psl"),
    (r"caribbean premier league|\bcpl\b", "cpl"),
    (r"\bsa20\b", "sat"),
    (r"major league cricket|\bmlc\b", "mlc"),
    (r"bangladesh premier league|\bbpl\b", "bpl"),
    (r"lanka premier league|\blpl\b", "lpl"),
    (r"international league t20|\bilt20\b", "ilt"),
    (r"t20 blast|vitality blast", "ntb"),
    (r"super smash", "ssm"),
    (r"mzansi super league", "msl"),
    (r"nepal premier league", "npl"),
    (r"csa t20 challenge", "ctc"),
]


def cricsheet_competition(league_name: str) -> str:
    text = (league_name or "").lower()
    for pattern, code in _ESPN_LEAGUE_CODES:
        if re.search(pattern, text):
            return code
    return "t20s"


REGISTER = PROJECT_ROOT / "data/raw/cricsheet_register/people.csv"


def load_cricinfo_id_map(processed: Path, register: Path = REGISTER) -> Dict[str, Tuple[str, str]]:
    """Cricinfo athlete id (= ESPN's) -> (Cricsheet unique_name, Cricsheet identifier).

    Cricsheet's people register (https://cricsheet.org/register/people.csv) comes first: its
    unique_name is what the player ratings are keyed by (8,586 of 8,605 rated T20 players, vs
    7,516 via player_meta.csv) and it carries ~2,600 more Cricinfo ids, mostly newer and
    Associate players who would otherwise be rated a neutral 1500 live. player_meta.csv fills
    any gaps."""
    out: Dict[str, Tuple[str, str]] = {}
    meta_path = Path(processed) / "player_meta.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path, usecols=["cricinfo_id", "cricsheet_id", "unique_name"], dtype=str)
        for c, s, u in zip(meta["cricinfo_id"], meta["cricsheet_id"], meta["unique_name"]):
            if isinstance(c, str) and isinstance(u, str):
                out[c.split(".")[0]] = (u, s if isinstance(s, str) else "")
    if Path(register).exists():
        reg = pd.read_csv(register, dtype=str)
        for col in [c for c in reg.columns if c.startswith("key_cricinfo")]:
            for c, ident, u in zip(reg[col], reg["identifier"], reg["unique_name"]):
                if isinstance(c, str) and isinstance(u, str):
                    out[c.split(".")[0]] = (u, ident)
    return out


def _patch_style_cache():
    """StateBuilder calls load_player_styles() on every build, which re-parses the 16k-row
    player registry (~0.5 s). Cache it once for this process."""
    import src.features.build_player_registry as bpr
    if getattr(bpr.load_player_styles, "_cached", False):
        return
    with contextlib.redirect_stdout(io.StringIO()):
        styles = bpr.load_player_styles()

    def cached():
        return styles
    cached._cached = True
    bpr.load_player_styles = cached


class LiveChaseModel:
    def __init__(self, format_type: str = "t20", processed_dir: Path | str = PROJECT_ROOT / "data/processed"):
        from src.features import rating_source
        from src.features.live_squads import _load_latest_player_elo
        from src.models.xgb_win_probability import XGBWinProbabilityModel

        self.fmt = format_type
        self.processed = Path(processed_dir)
        self.model = XGBWinProbabilityModel(format_type=format_type)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model.fit(None, cache_path=str(self.processed / f"{format_type}_xgb_models.pkl"))
        team_file = rating_source.resolve_path(format_type, "team", rating_source.DEFAULT_RATING_SOURCE)
        t = pd.read_parquet(team_file).sort_values("match_date", kind="stable")
        self.team_elo: Dict[str, float] = {}
        self.team_last_match: Dict[str, pd.Timestamp] = {}   # date of each team's latest rated match
        for r in t.itertuples(index=False):
            self.team_elo[str(r.team_1)] = float(r.team_1_elo)
            self.team_elo[str(r.team_2)] = float(r.team_2_elo)
            d = pd.to_datetime(r.match_date, errors="coerce")
            self.team_last_match[str(r.team_1)] = d
            self.team_last_match[str(r.team_2)] = d
        self.player_elo = _load_latest_player_elo(format_type)
        self.id_map = load_cricinfo_id_map(self.processed)
        _patch_style_cache()

    @property
    def elo_pool(self) -> set:
        return set(self.team_elo)

    def rating_age_days(self, team: str, now=None) -> Optional[float]:
        """Days since the team's latest rated match (None if never rated)."""
        d = self.team_last_match.get(team)
        if d is None or pd.isna(d):
            return None
        now = pd.Timestamp.now(tz=None) if now is None else pd.Timestamp(now).tz_localize(None)
        return float((now - d).days)

    def player_rows(self, match_id: str, names, squads: Dict[str, Tuple[float, float]], team_1: str, team_2: str):
        sq1 = squads.get(team_1, (self.team_elo.get(team_1, 1500.0),) * 2)
        sq2 = squads.get(team_2, (self.team_elo.get(team_2, 1500.0),) * 2)
        rows = []
        for name in sorted({n for n in names if n}):
            for role in ("batter", "bowler"):
                r = self.player_elo.get((name, role))
                if r is None:
                    continue
                rows.append({"match_id": match_id, "player": name, "role": role,
                             "raw_elo": r["raw_elo"], "effective_elo": r["effective_elo"], "recent_form": r["recent_form"],
                             "team_1_batting_squad_elo": sq1[0], "team_1_bowling_squad_elo": sq1[1],
                             "team_2_batting_squad_elo": sq2[0], "team_2_bowling_squad_elo": sq2[1]})
        if not rows:   # keep the squad columns so StateBuilder still merges the squad ratings
            rows.append({"match_id": match_id, "player": "__none__", "role": "none", "raw_elo": 1500.0,
                         "effective_elo": 1500.0, "recent_form": 0.0,
                         "team_1_batting_squad_elo": sq1[0], "team_1_bowling_squad_elo": sq1[1],
                         "team_2_batting_squad_elo": sq2[0], "team_2_bowling_squad_elo": sq2[1]})
        return pd.DataFrame(rows)

    def chase_states(self, deliv: pd.DataFrame, team_1: str, team_2: str,
                     squads: Optional[Dict[str, Tuple[float, float]]] = None,
                     team_elos: Optional[Tuple[float, float]] = None,
                     player_elo_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Chase rows (innings 2) with p_model, from both innings' delivery rows.

        team_elos / player_elo_df override the live (latest) ratings -- used by the parity
        check to feed a historical match its own recorded ratings."""
        from src.data_processing.build_states import StateBuilder
        from src.data_processing.format_spec import spec

        if deliv.empty or (deliv["innings"] == 2).sum() == 0 or (deliv["innings"] == 1).sum() == 0:
            return pd.DataFrame()
        mid = str(deliv["match_id"].iloc[0])
        e1, e2 = team_elos or (self.team_elo.get(team_1, 1500.0), self.team_elo.get(team_2, 1500.0))
        elo_df = pd.DataFrame([{"match_id": mid, "team_1": team_1, "team_2": team_2,
                                "team_1_elo": float(e1), "team_2_elo": float(e2)}])
        if player_elo_df is None:
            names = pd.concat([deliv["batter"], deliv["non_striker"], deliv["bowler"]]).astype(str)
            player_elo_df = self.player_rows(mid, names, squads or {}, team_1, team_2)
        d = deliv.copy()
        for c in ("batting_team", "batter", "bowler", "non_striker", "batter_id", "bowler_id", "non_striker_id",
                  "venue", "competition", "match_date"):
            d[c] = d[c].astype(str).astype("category")
        sp = spec(self.fmt)
        with contextlib.redirect_stdout(io.StringIO()):
            states = StateBuilder(d, elo_df, player_elo_df=player_elo_df, total_overs=sp["total_overs"],
                                  format_type=self.fmt, balls_per_over=sp["balls_per_over"]).build()
            chase = states[states["innings"] == 2].copy()
            if chase.empty:
                return chase
            chase["p_model"] = self.model.predict_batch(chase)
        return chase

    def latest(self, deliv, team_1, team_2, squads=None) -> Optional[dict]:
        """The model's view after the last delivery seen: P(chasing side wins) + scoreboard."""
        chase = self.chase_states(deliv, team_1, team_2, squads)
        if chase.empty:
            return None
        r = chase.iloc[-1]
        total_balls = float(r["balls_faced"] + r["balls_remaining"])
        return {"p_model": float(r["p_model"]), "runs": int(r["runs_scored"]), "wickets": int(r["wickets_lost"]),
                "balls_faced": int(r["balls_faced"]), "balls_remaining": int(r["balls_remaining"]),
                "target": int(r["target"]), "phase": str(r["phase"]),
                "frac": float(r["balls_faced"] / total_balls) if total_balls else np.nan}
