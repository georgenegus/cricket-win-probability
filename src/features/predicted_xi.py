"""
Predicted XIs before team news (markdowns/betting/match_time_betting_plan.md, Stage A).

Before the toss only the announced SQUADS are known (ESPN publishes 13-18 names per side with
roles). predict_xi() picks the likeliest 11:

  1. each squad member is resolved to the Cricsheet-style name the ratings are keyed by
     (ESPN athlete id == Cricinfo id -> player_meta.csv unique_name, as live_squads does);
  2. ranked by recency-weighted SELECTION SHARE over the team's last SELECTION_LOOKBACK
     matches in this format (decay RECENCY_DECAY per match back), from the per-match player
     lists in <fmt>_match_metadata.parquet;
  3. with ESPN's announced positions: at least one wicketkeeper and MIN_BOWLING_OPTIONS
     bowling options, enforced by swapping the least-selected pick for the most-selected bench
     player of the missing type (so a squad whose regular keeper is injured still fields one).

Backtest (scripts/predicted_xi_backtest.py, eligible matches, last 365 days, 2026-11-17):
correct of 11 with a squad -- t20 9.28, od 8.81, t20w 9.03, odw 8.88, hnd 7.0, hndw 7.6
(history only: 9.14 / 8.66 / 8.97 / 8.76 / 3.6 / 5.1; the Hundred redrafts each season).

With no announced squad (fixture not on ESPN yet) it ranks everyone the team has used in
the lookback window instead: a "history" prediction, essentially the recent regular XI.

The result feeds the same squad-Elo path as a confirmed XI (live_squads.build_live_team ->
xi_squad_elo -> PreMatchPredictor.predict), giving a predicted-XI model price before team
news. Bets still wait for the confirmed XIs; this prices the hours before them.
"""
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd

from src.data_processing.format_spec import spec

SELECTION_LOOKBACK = 10
# Backtest 2026-11-17 (scripts/predicted_xi_backtest.py, eligible matches, last 365 days): history-only
# accuracy rises from 8.15 -> 9.14 of 11 (t20), 7.29 -> 8.66 (od), 8.27 -> 8.97 (t20w), 7.79 -> 8.76 (odw)
# going from 0.85 to 0.5 and is flat below 0.5: the latest XI dominates, older ones break ties.
RECENCY_DECAY = 0.5
MIN_BOWLING_OPTIONS = 5

# ESPN squad "position" abbreviations, and player_meta.csv playing_role values.
_ESPN_BOWLING = {"BL", "BLA", "AR", "BTA"}
_ESPN_KEEPER = {"WBT", "WK"}
_META_BOWLING = {"Bowler", "Bowling Allrounder", "Allrounder", "Batting Allrounder"}
_META_KEEPER = {"Wicketkeeper Batter", "Wicketkeeper"}

_HISTORY_CACHE = {}  # fmt -> (mtime, {team: [(date, [players])] newest first})
_ROLE_CACHE = None   # unique_name -> playing_role


def _team_history(fmt):
    path = Path(f"data/processed/{fmt}_match_metadata.parquet")
    if not path.exists():
        return {}
    mtime = path.stat().st_mtime
    cached = _HISTORY_CACHE.get(fmt)
    if cached and cached[0] == mtime:
        return cached[1]
    cols = ["date", "team_1", "team_2", "team_1_players", "team_2_players", "gender"]
    df = pd.read_parquet(path)
    df = df[[c for c in cols if c in df.columns]]
    if "gender" in df.columns:  # same-name men's and women's sides must never mix
        df = df[df["gender"] == spec(fmt)["gender"]]
    hist = defaultdict(list)
    for row in df.itertuples(index=False):
        for team, players in ((row.team_1, row.team_1_players), (row.team_2, row.team_2_players)):
            names = [p.strip() for p in str(players or "").split(",") if p.strip()]
            if len(names) >= 11:
                hist[str(team)].append((str(row.date)[:10], names))
    for team in hist:
        hist[team].sort(key=lambda t: t[0], reverse=True)
    _HISTORY_CACHE[fmt] = (mtime, dict(hist))
    return _HISTORY_CACHE[fmt][1]


def _roles():
    global _ROLE_CACHE
    if _ROLE_CACHE is None:
        path = Path("data/processed/player_meta.csv")
        _ROLE_CACHE = {}
        if path.exists():
            meta = pd.read_csv(path, usecols=["unique_name", "playing_role"]).dropna()
            _ROLE_CACHE = dict(zip(meta["unique_name"], meta["playing_role"]))
    return _ROLE_CACHE


def selection_shares(team, fmt, before: Optional[str] = None, lookback=SELECTION_LOOKBACK,
                     decay=RECENCY_DECAY):
    """({player: recency-weighted share of the team's last `lookback` XIs}, n_matches).
    `before` (YYYY-MM-DD) restricts to matches strictly earlier -- for backtests."""
    matches = [m for m in _team_history(fmt).get(team, []) if before is None or m[0] < before][:lookback]
    if not matches:
        return {}, 0
    weights = [decay ** k for k in range(len(matches))]
    total = sum(weights)
    shares = defaultdict(float)
    for w, (_, players) in zip(weights, matches):
        for p in set(players):
            shares[p] += w / total
    return dict(shares), len(matches)


def _is_keeper(c):
    return bool(c.get("keeper")) or c.get("position") in _ESPN_KEEPER or c.get("role") in _META_KEEPER


def _bowls(c):
    return c.get("position") in _ESPN_BOWLING or c.get("role") in _META_BOWLING


def predict_xi(team, fmt, squad=None, before: Optional[str] = None, id_map=None):
    """Predicted XI for `team` (Elo / Cricsheet team name) in `fmt`.

    squad: ESPN announced squad, [{"id", "name", "position", "keeper"}, ...]; None -> rank
        the team's recent players instead.
    id_map: {cricinfo_id: unique_name} (default: live_squads' player_meta map).

    Returns None when there is nothing to predict from, else {"players": [11 x {"id", "name",
    "key", "share", "position", "keeper"}], "bench": [...], "source": "squad" | "history",
    "confidence": mean selection share of the 11, "n_history": matches used}.
    """
    shares, n_hist = selection_shares(team, fmt, before=before)
    roles = _roles()
    if squad:
        if id_map is None:
            from src.features.live_squads import _load_cricinfo_id_map
            id_map = _load_cricinfo_id_map()
        cands = []
        for p in squad:
            key = id_map.get(str(p.get("id"))) if p.get("id") is not None else None
            key = key or p.get("name")
            cands.append({"id": p.get("id"), "name": p.get("name") or key, "key": key,
                          "share": shares.get(key, 0.0), "position": p.get("position"),
                          "keeper": bool(p.get("keeper")), "role": roles.get(key)})
        source = "squad"
    else:
        cands = [{"id": None, "name": k, "key": k, "share": s, "position": None,
                  "keeper": False, "role": roles.get(k)} for k, s in shares.items()]
        source = "history"
    if len(cands) < 11:
        return None

    # Stable sort: squad order breaks ties (e.g. debutants with no history).
    ranked = sorted(cands, key=lambda c: c["share"], reverse=True)
    xi, bench = ranked[:11], ranked[11:]

    def swap_in(predicate, protect):
        """Bring in the most-selected bench player matching `predicate` for the least-selected
        XI player not matching it (and not protected). Returns False when impossible."""
        incoming = next((c for c in bench if predicate(c)), None)
        outgoing = next((c for c in reversed(xi) if not predicate(c) and not protect(c)), None)
        if incoming is None or outgoing is None:
            return False
        xi[xi.index(outgoing)] = incoming
        bench[bench.index(incoming)] = outgoing
        bench.sort(key=lambda c: c["share"], reverse=True)
        xi.sort(key=lambda c: c["share"], reverse=True)
        return True

    # Balance checks only with ESPN's announced positions. Without them (history mode) the
    # roles would come from player_meta.csv alone, which is often stale or wrong, and a team's
    # latest real XI is already balanced: the backtest lost ~0.2 of 11 applying them there.
    if any(c.get("position") for c in cands):
        if any(_is_keeper(c) for c in cands) and not any(_is_keeper(c) for c in xi):
            swap_in(_is_keeper, protect=lambda c: False)
        if any(_bowls(c) for c in cands):
            while sum(_bowls(c) for c in xi) < MIN_BOWLING_OPTIONS:
                if not swap_in(_bowls, protect=_is_keeper):
                    break

    # Shares stay unrounded for ranking (rounding made near-equal picks tie); round on output.
    strip = lambda c: {**{k: c[k] for k in ("id", "name", "key", "position", "keeper")},
                       "share": round(c["share"], 3)}
    return {
        "players": [strip(c) for c in xi],
        "bench": [strip(c) for c in bench],
        "source": source,
        "confidence": round(sum(c["share"] for c in xi) / 11.0, 3),
        "n_history": n_hist,
    }
