"""
Per-ball chase-context features for the in-play blend (markdowns/betting/inplay_blend_features_plan.md).

One row per chase delivery, keyed on (match_id, ball_idx), where ball_idx is the delivery's
position within the match's chase frame -- build_replay_states() innings 2, in order -- the same
index scripts/research_inplay.py stores in inplay_aligned.parquet. Every feature on row k may
use only what was known after delivery k and pre-match facts (see "Point-in-Time Rules" in the
plan): never this match's later deliveries, and never this match's rows of the player-rating
files (they exist only for players who batted or bowled, so their presence leaks the future).

Phase 0 supplies the base columns and the join key; the Phase 1-3 feature groups are added to
GROUPS as they are built. Writes nothing unless asked: build() returns a frame, save() caches it.

    py -m src.analysis.chase_context_features --fmt t20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ALIGNED = ROOT / "data/processed/research/inplay_aligned.parquet"

KEY = ["match_id", "ball_idx"]
# Columns of the chase state frame carried through as-is (state after the delivery's own context:
# these are the same values the model scored). Player names are kept for the Phase 1-3 features.
BASE_COLUMNS = ["balls_faced", "balls_remaining", "runs_remaining", "wickets_lost", "target_overs",
                "batter", "non_striker", "bowler", "batting_team"]

# Phase 1: bowling resources. A "known" bowler has bowled in at least KNOWN_MIN earlier matches
# (fixed a priori, not tuned on outcomes). Everyone else is a part-timer rated PART_TIMER_ELO: the
# data shows no discount for rarely-used bowlers (raw bowling Elo averages 1500 at 0 prior matches
# and 1511 at 1-2), so delta = 0.
KNOWN_MIN = 3
PART_TIMER_ELO = 1500.0
BOWLING_FEATURES = ["bowl_quality_remaining", "best_bowler_balls_left", "quota_shortfall", "bowl_quality_vs_spent"]

# Phase 2: batting depth. Expected batting order = each player's median batting position over their last
# LAST_N_POS earlier matches (fixed a priori); a player with no history is expected last (DEFAULT_POS) and
# rated DEFAULT_BAT_ELO (neutral).
LAST_N_POS = 20
DEFAULT_POS = 12.0
DEFAULT_BAT_ELO = 1500.0
BATTING_FEATURES = ["next_batter_elo", "depth_elo_next3", "depth_quality_in_hand", "crease_vs_depth"]
BATTING_DIAGNOSTICS = ["n_yet_to_bat"]          # written to the context file, not screened

# Phase 3: wicket context. The dismissed batter comes from the wicket delivery's own `player_out` in the raw
# record -- known on that delivery, unlike inferring it from who is missing on the NEXT ball, which would make
# row k depend on row k+1. Everything about the last wicket fades with a half-life of WICKET_HALF_LIFE legal
# balls (two overs; fixed a priori). A batter who has faced fewer than NEW_BATTER_BALLS legal balls is "new".
WICKET_HALF_LIFE = 12.0
NEW_BATTER_BALLS = 6
WICKET_FEATURES = ["striker_balls_faced", "non_striker_balls_faced", "new_batter_flag",
                   "last_out_elo_dev", "last_out_balls", "last_out_runs"]

# Feature groups: group name -> feature column names.
GROUPS: dict[str, list[str]] = {"bowling": list(BOWLING_FEATURES), "batting": list(BATTING_FEATURES),
                                "wicket": list(WICKET_FEATURES)}


def context_path(fmt: str) -> Path:
    return ROOT / f"data/processed/research/chase_context_{fmt}.parquet"


def chase_frame(fmt: str, match_ids: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """The chase (innings 2) state frame exactly as research_inplay.process_format builds it,
    with ball_idx added. Restricted to `match_ids` when given."""
    from src.analysis.batter_wpa import build_replay_states
    from src.data_processing.load_data import CricketDataLoader

    deliveries = CricketDataLoader(str(ROOT / "data/raw"), format_type=fmt).load_all()
    if match_ids is not None:
        deliveries = deliveries[deliveries["match_id"].astype(str).isin({str(m) for m in match_ids})]
    states = build_replay_states(deliveries, fmt)
    del deliveries
    chase = states[states["innings"] == 2].copy()
    del states
    chase["match_id"] = chase["match_id"].astype(str)
    # position within the match's chase frame, in row order (== groupby(sort=False) group order)
    chase["ball_idx"] = chase.groupby("match_id", sort=False).cumcount().astype(int)
    return chase


# ---------------------------------------------------------------------------------------------
# Phase 1: bowling resources remaining
# ---------------------------------------------------------------------------------------------
def bowling_features(bowler_idx, legal, balls_remaining, rating, known, quota_balls,
                     part_timer_elo: float = PART_TIMER_ELO) -> dict:
    """The four Phase 1 features for every delivery of ONE chase, from the fielding side's view.
    Pure numpy (no I/O) so the live book can reuse it on ESPN rows.

    bowler_idx[k]   index (0..J-1) into `rating`/`known` of the bowler of delivery k, or -1;
    legal[k]        1 if delivery k counts toward the bowler's quota (not a wide / no-ball), else 0;
    balls_remaining[k]  legal balls left AFTER delivery k (the state the model scored);
    rating[j]       the player's bowling Elo as known before the match (default for players with none);
    known[j]        True for a "regular" bowler: eligible for the future-overs pool;
    quota_balls     balls one bowler may bowl (T20: 24).

    Row k uses deliveries 0..k only (cumulative counts), so it is unchanged if later balls are removed.

      bowl_quality_remaining  mean rating of the balls still to be bowled, assuming the best known bowlers
                              with quota left bowl first; balls beyond the known pool's quota are bowled
                              by part-timers at `part_timer_elo`;
      best_bowler_balls_left  quota left of the highest-rated known bowler (0 if none known);
      quota_shortfall         balls still to be bowled that the known pool cannot cover (part-timer balls);
      bowl_quality_vs_spent   bowl_quality_remaining minus the mean rating of the balls already bowled
                              (0 until a legal ball has been bowled).
    """
    bowler_idx = np.asarray(bowler_idx, int)
    legal = np.asarray(legal, float)
    R = np.asarray(balls_remaining, float)
    rating = np.asarray(rating, float)
    known = np.asarray(known, bool)
    n, J = len(bowler_idx), len(rating)

    L = np.zeros((n, J))
    ok = np.flatnonzero(bowler_idx >= 0)
    L[ok, bowler_idx[ok]] = legal[ok]
    B = np.cumsum(L, axis=0)                                   # legal balls bowled so far, per player

    pool = np.flatnonzero(known)
    pool = pool[np.argsort(-rating[pool], kind="stable")]      # best first
    if len(pool):
        Q = np.maximum(quota_balls - B[:, pool], 0.0)          # quota left
        prev = np.cumsum(Q, axis=1) - Q
        alloc = np.clip(np.minimum(Q, R[:, None] - prev), 0.0, None)
        best_left = Q[:, 0]
        alloc_value = alloc @ rating[pool]
        alloc_balls = alloc.sum(1)
    else:
        best_left = np.zeros(n)
        alloc_value = np.zeros(n)
        alloc_balls = np.zeros(n)
    short = np.maximum(R - alloc_balls, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        quality = (alloc_value + short * part_timer_elo) / np.where(R > 0, R, np.nan)
    # nothing left to bowl (final ball): carry the last defined value forward
    quality = pd.Series(quality).ffill().fillna(part_timer_elo).values
    bowled = B.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        spent = np.where(bowled > 0, (B @ rating) / np.where(bowled > 0, bowled, np.nan), np.nan)
    vs_spent = np.where(np.isnan(spent), 0.0, quality - spent)
    return {"bowl_quality_remaining": quality, "best_bowler_balls_left": best_left,
            "quota_shortfall": short, "bowl_quality_vs_spent": vs_spent}


def rain_quota(target_overs, balls_per_over: int) -> int:
    """Balls one bowler may bowl in a chase cut to `target_overs`: one fifth of the overs, ROUNDED UP
    (checked on Cricsheet: bowlers bowl 24 balls in 16-18 over chases and 12 in 8-over ones; flooring would
    understate the quota). Five-over games allow two overs a bowler (all 15 such bowlers in the data bowled
    12 balls). Chases cut after they began keep the final length on every ball, so their quotas can look
    too small; the live book skips revised chases, and bowling_features() clamps quota-left at 0."""
    t = float(target_overs)
    if t <= 5.0:
        return 2 * int(balls_per_over)
    return int(np.ceil(t / 5.0)) * int(balls_per_over)


def load_player_ratings(fmt: str, role: str) -> pd.DataFrame:
    """Every (player, match date) rating row for `role` ("bowler" / "batter"): the player's own raw Elo
    BEFORE that match and how many matches they had in that role by then (including it). raw_elo, not
    effective_elo: the latter blends in the team's rating for players with little history, which would
    smuggle team strength into a per-player feature."""
    from src.features import rating_source
    r = pd.read_parquet(rating_source.resolve_path(fmt, "player"), columns=["match_id", "player", "role", "raw_elo"])
    r = r[r["role"] == role].copy()
    r["match_id"] = r["match_id"].astype(str)
    m = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet", columns=["match_id", "date"])
    m["match_id"] = m["match_id"].astype(str)
    r = r.merge(m, on="match_id", how="inner")
    r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]")
    r = r.sort_values(["player", "date", "match_id"])
    r["n_matches"] = r.groupby("player").cumcount() + 1
    return r[["player", "date", "raw_elo", "n_matches", "match_id"]].reset_index(drop=True)


def load_bowler_ratings(fmt: str) -> pd.DataFrame:
    return load_player_ratings(fmt, "bowler")


def load_batter_ratings(fmt: str) -> pd.DataFrame:
    return load_player_ratings(fmt, "batter")


def _asof(pairs: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """For each (match_id, date, player): the player's latest rating row from a STRICTLY EARLIER date.
    That is the live convention (live_squads._load_latest_player_elo: the rating from their last match)
    and it excludes this match's own rows and anything later."""
    left = pairs.dropna(subset=["date"]).sort_values("date")
    # A player can have two rows on the same date (two matches in a day). merge_asof takes the last row of a tie,
    # so the tie must be ordered deterministically -- by match_id, the live "latest by match_id" convention --
    # with a STABLE sort. (An unstable sort on date alone made the pick depend on the table's row order.)
    right = ratings.sort_values(["date", "match_id"], kind="stable")[["player", "date", "raw_elo", "n_matches"]]
    got = pd.merge_asof(left, right, on="date", by="player", direction="backward", allow_exact_matches=False)
    return pairs.merge(got[["match_id", "player", "raw_elo", "n_matches"]], on=["match_id", "player"], how="left")


def add_bowling(frame: pd.DataFrame, fmt: str, ratings: Optional[pd.DataFrame] = None) -> tuple[pd.DataFrame, dict]:
    """Add the four bowling features to a base frame (KEY + BASE_COLUMNS). `ratings` defaults to
    load_bowler_ratings(fmt); tests pass a filtered table to prove the features don't read this match's
    own rows or later ones. Returns (frame, stats)."""
    from src.data_processing.format_spec import spec
    sp = spec(fmt)
    bpo = int(sp["balls_per_over"])
    default_quota = (int(sp["total_overs"]) // 5) * bpo

    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "date", "team_1_players"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta["date"] = pd.to_datetime(meta["date"]).astype("datetime64[ns]")
    meta = meta[meta["match_id"].isin(frame["match_id"].unique())].set_index("match_id")

    out = frame.reset_index(drop=True).copy()
    groups = out.groupby("match_id", sort=False).indices
    # per match: fielding XI (team_1 batted first, so it fields in the chase) plus anyone who bowled
    players_of, rows = {}, []
    for mid, ix in groups.items():
        in_meta = mid in meta.index
        xi = [x.strip() for x in str(meta.at[mid, "team_1_players"] or "").split(",") if x.strip()] if in_meta else []
        extra = [b for b in out["bowler"].values[ix] if b not in xi]
        pl = list(dict.fromkeys(xi + extra))
        players_of[mid] = pl
        d = meta.at[mid, "date"] if in_meta else pd.NaT
        rows += [(mid, d, p) for p in pl]
    pairs = pd.DataFrame(rows, columns=["match_id", "date", "player"])
    pairs["date"] = pairs["date"].astype("datetime64[ns]")
    got = _asof(pairs, load_bowler_ratings(fmt) if ratings is None else ratings)
    lookup = {(m, p): (r, n) for m, p, r, n in zip(got["match_id"], got["player"], got["raw_elo"], got["n_matches"])}

    cols = {name: np.zeros(len(out)) for name in BOWLING_FEATURES}
    stats = {"matches": len(groups), "no_xi": 0, "no_date": 0, "known_bowlers": []}
    legal_all = out.groupby("match_id", sort=False)["balls_faced"].diff().fillna(out["balls_faced"]).clip(0, 1).values
    has_to = "target_overs" in out.columns
    for mid, ix in groups.items():
        pl = players_of[mid]
        if not pl:
            stats["no_xi"] += 1
        if mid not in meta.index or pd.isna(meta.at[mid, "date"]):
            stats["no_date"] += 1
        pos = {p: i for i, p in enumerate(pl)}
        rating = np.array([lookup.get((mid, p), (np.nan, np.nan))[0] for p in pl], float)
        nb = np.array([lookup.get((mid, p), (np.nan, np.nan))[1] for p in pl], float)
        rating = np.where(np.isnan(rating), PART_TIMER_ELO, rating)
        known = np.nan_to_num(nb, nan=0.0) >= KNOWN_MIN
        stats["known_bowlers"].append(int(known.sum()))
        quota = default_quota
        if has_to:
            t = out["target_overs"].values[ix][0]
            if pd.notna(t):
                quota = rain_quota(t, bpo)
        res = bowling_features([pos.get(b, -1) for b in out["bowler"].values[ix]], legal_all[ix],
                               out["balls_remaining"].values[ix], rating, known, quota)
        for name in BOWLING_FEATURES:
            cols[name][ix] = res[name]
    for name in BOWLING_FEATURES:
        out[name] = cols[name]
    kb = np.array(stats.pop("known_bowlers"))
    stats["known_bowlers_mean"] = float(kb.mean()) if len(kb) else 0.0
    stats["matches_lt4_known"] = int((kb < 4).sum())
    return out, stats


# ---------------------------------------------------------------------------------------------
# Phase 2: batting depth remaining
# ---------------------------------------------------------------------------------------------
def positions_path(fmt: str) -> Path:
    return ROOT / f"data/processed/research/batting_positions_{fmt}.parquet"


def build_batting_positions(fmt: str) -> pd.DataFrame:
    """Batting position of every player in every innings of every match: the order in which players first
    appear at the crease (as striker or non-striker) in the ball-by-ball record. The two openers take 1 and 2
    (striker of the first ball first). Dated from the match metadata, like the ratings."""
    from src.data_processing.load_data import CricketDataLoader
    d = CricketDataLoader(str(ROOT / "data/raw"), format_type=fmt).load_all()
    d = d[d["innings"].isin([1, 2])][["match_id", "innings", "batter", "non_striker"]].reset_index(drop=True)   # no super overs
    d["match_id"] = d["match_id"].astype(str)
    d["row"] = np.arange(len(d))
    parts = []
    for side, col in ((0, "batter"), (1, "non_striker")):
        x = d[["match_id", "innings", "row", col]].rename(columns={col: "player"})
        x["player"] = x["player"].astype(str)
        x = x.drop_duplicates(["match_id", "innings", "player"])          # first row each player appears on
        x["key"] = x["row"] * 2 + side
        parts.append(x[["match_id", "innings", "player", "key"]])
    del d
    a = pd.concat(parts).sort_values("key").drop_duplicates(["match_id", "innings", "player"])
    a["position"] = a.groupby(["match_id", "innings"]).cumcount() + 1
    m = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet", columns=["match_id", "date"])
    m["match_id"] = m["match_id"].astype(str)
    a = a.merge(m, on="match_id", how="inner")
    a["date"] = pd.to_datetime(a["date"]).astype("datetime64[ns]")
    return a[["match_id", "innings", "player", "position", "date"]].reset_index(drop=True)


def load_batting_positions(fmt: str, rebuild: bool = False) -> pd.DataFrame:
    p = positions_path(fmt)
    if rebuild or not p.exists():
        a = build_batting_positions(fmt)
        p.parent.mkdir(parents=True, exist_ok=True)
        a.to_parquet(p, index=False)
        return a
    return pd.read_parquet(p)


def expected_positions(pairs: pd.DataFrame, positions: pd.DataFrame, last_n: int = LAST_N_POS) -> pd.Series:
    """Per (match_id, date, player) row of `pairs`: the median of the player's batting positions in their last
    `last_n` matches dated STRICTLY BEFORE this match (NaN if none). Returns a Series aligned to `pairs`."""
    pos = positions.sort_values(["player", "date", "match_id"])
    by = {p: (g["date"].values, g["position"].values.astype(float)) for p, g in pos.groupby("player")}
    out = np.full(len(pairs), np.nan)
    for i, (d, p) in enumerate(zip(pairs["date"].values, pairs["player"].values)):
        v = by.get(p)
        if v is None or pd.isna(d):
            continue
        j = int(np.searchsorted(v[0], d, side="left"))                    # strictly earlier dates only
        if j > 0:
            out[i] = np.median(v[1][max(0, j - last_n):j])
    return pd.Series(out, index=pairs.index)


def batting_features(batter_idx, non_striker_idx, rating, exp_pos, in_xi,
                     default_elo: float = DEFAULT_BAT_ELO) -> dict:
    """Phase 2 features for every delivery of ONE chase, from the batting side's view. Pure numpy.

    batter_idx[k], non_striker_idx[k]  index (0..J-1) of the striker / non-striker of delivery k, or -1;
    rating[j]    the player's batting Elo as known before the match (default for players with none);
    exp_pos[j]   the player's expected batting position (median of earlier matches; DEFAULT_POS if none);
    in_xi[j]     True for the chasing XI (only they can still come in).

    "Yet to bat" at row k = XI members who have not appeared at the crease on deliveries 0..k. Ordered by expected
    position (ties: higher rating, then listing order). Row k uses deliveries 0..k only.

      next_batter_elo        rating of the first yet-to-bat player (default if none left);
      depth_elo_next3        mean rating of the first three (fewer if fewer remain; default if none);
      depth_quality_in_hand  sum of max(0, rating - 1500) over everyone still to bat: useful wickets in hand;
      crease_vs_depth        mean rating of the pair at the crease minus depth_elo_next3;
      n_yet_to_bat           (diagnostic) how many are still to bat.
    """
    b = np.asarray(batter_idx, int)
    s = np.asarray(non_striker_idx, int)
    rating = np.asarray(rating, float)
    exp_pos = np.asarray(exp_pos, float)
    in_xi = np.asarray(in_xi, bool)
    n, J = len(b), len(rating)
    ar = np.arange(n)

    seen = np.zeros((n, J), bool)
    ok = b >= 0
    seen[ar[ok], b[ok]] = True
    ok = s >= 0
    seen[ar[ok], s[ok]] = True
    seen = np.maximum.accumulate(seen, axis=0)
    yet = in_xi[None, :] & ~seen

    order = np.lexsort((np.arange(J), -rating, exp_pos))                   # primary: expected position
    ys, rs = yet[:, order], rating[order]
    cs = np.cumsum(ys, axis=1)
    first, next3 = ys & (cs == 1), ys & (cs <= 3)
    n_yet = ys.sum(1)
    next_elo = np.where(n_yet > 0, (first * rs).sum(1), default_elo)
    n3 = next3.sum(1)
    depth3 = np.where(n3 > 0, (next3 * rs).sum(1) / np.maximum(n3, 1), default_elo)
    quality = (ys * np.maximum(rs - 1500.0, 0.0)).sum(1)
    rb = np.where(b >= 0, rating[np.maximum(b, 0)], default_elo)
    rn = np.where(s >= 0, rating[np.maximum(s, 0)], rb)
    crease = (rb + rn) / 2.0
    return {"next_batter_elo": next_elo, "depth_elo_next3": depth3, "depth_quality_in_hand": quality,
            "crease_vs_depth": crease - depth3, "n_yet_to_bat": n_yet.astype(float)}


def add_batting(frame: pd.DataFrame, fmt: str, ratings: Optional[pd.DataFrame] = None,
                positions: Optional[pd.DataFrame] = None) -> tuple[pd.DataFrame, dict]:
    """Add the Phase 2 features (+ the n_yet_to_bat diagnostic) to a base frame. `ratings` / `positions` default
    to the full tables; tests pass tables trimmed to dates before the match to prove nothing later is read."""
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "date", "team_2_players"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta["date"] = pd.to_datetime(meta["date"]).astype("datetime64[ns]")
    meta = meta[meta["match_id"].isin(frame["match_id"].unique())].set_index("match_id")

    out = frame.reset_index(drop=True).copy()
    groups = out.groupby("match_id", sort=False).indices
    players_of, xi_of, rows = {}, {}, []
    for mid, ix in groups.items():
        in_meta = mid in meta.index
        xi = [x.strip() for x in str(meta.at[mid, "team_2_players"] or "").split(",") if x.strip()] if in_meta else []
        seen_names = list(out["batter"].values[ix]) + list(out["non_striker"].values[ix])
        extra = [x for x in seen_names if x not in xi]
        pl = list(dict.fromkeys(xi + extra))
        players_of[mid], xi_of[mid] = pl, set(xi)
        d = meta.at[mid, "date"] if in_meta else pd.NaT
        rows += [(mid, d, p) for p in pl]
    pairs = pd.DataFrame(rows, columns=["match_id", "date", "player"])
    pairs["date"] = pairs["date"].astype("datetime64[ns]")
    got = _asof(pairs, load_batter_ratings(fmt) if ratings is None else ratings)
    got["exp_pos"] = expected_positions(got, load_batting_positions(fmt) if positions is None else positions).values
    lookup = {(m, p): (r, e) for m, p, r, e in zip(got["match_id"], got["player"], got["raw_elo"], got["exp_pos"])}

    names = BATTING_FEATURES + BATTING_DIAGNOSTICS
    cols = {name: np.zeros(len(out)) for name in names}
    stats = {"matches": len(groups), "no_xi": 0, "batters_outside_xi": 0, "batters_seen": 0, "no_history_xi": 0, "xi_seen": 0}
    for mid, ix in groups.items():
        pl = players_of[mid]
        if not xi_of[mid]:
            stats["no_xi"] += 1
        pos = {p: i for i, p in enumerate(pl)}
        rating = np.array([lookup.get((mid, p), (np.nan, np.nan))[0] for p in pl], float)
        exp_pos = np.array([lookup.get((mid, p), (np.nan, np.nan))[1] for p in pl], float)
        stats["xi_seen"] += int(sum(p in xi_of[mid] for p in pl))
        stats["no_history_xi"] += int(sum(p in xi_of[mid] and np.isnan(e) for p, e in zip(pl, exp_pos)))
        rating = np.where(np.isnan(rating), DEFAULT_BAT_ELO, rating)
        exp_pos = np.where(np.isnan(exp_pos), DEFAULT_POS, exp_pos)
        in_xi = np.array([p in xi_of[mid] for p in pl], bool)
        appeared = set(out["batter"].values[ix]) | set(out["non_striker"].values[ix])
        stats["batters_seen"] += len(appeared)
        stats["batters_outside_xi"] += int(sum(p not in xi_of[mid] for p in appeared))
        res = batting_features([pos.get(x, -1) for x in out["batter"].values[ix]],
                               [pos.get(x, -1) for x in out["non_striker"].values[ix]], rating, exp_pos, in_xi)
        for name in names:
            cols[name][ix] = res[name]
    for name in names:
        out[name] = cols[name]
    return out, stats


# ---------------------------------------------------------------------------------------------
# Phase 3: wicket context
# ---------------------------------------------------------------------------------------------
def deliveries_path(fmt: str) -> Path:
    return ROOT / f"data/processed/research/chase_deliveries_{fmt}.parquet"


def _parse_chase_file(path: str):
    """Second innings of one raw Cricsheet YAML: per delivery, in file order, the striker, runs off the bat and
    the wicket (who was out and how). Top-level so a process pool can run it."""
    import yaml
    try:
        from yaml import CSafeLoader as Loader
    except ImportError:
        from yaml import SafeLoader as Loader
    with open(path, "r", encoding="utf-8") as f:
        match = yaml.load(f, Loader=Loader)
    innings = (match or {}).get("innings", [])
    if len(innings) < 2:
        return []
    info = next(iter(innings[1].values()))
    mid = Path(path).stem
    rows = []
    for k, delivery in enumerate(info.get("deliveries", [])):
        for _, d in delivery.items():
            w = d.get("wicket")
            if isinstance(w, list):                      # old files: several dismissals on one ball -> first one
                w = w[0] if w else None
            rows.append((mid, k, str(d.get("batsman")), float(d.get("runs", {}).get("batsman", 0)),
                         int(w is not None), (w or {}).get("player_out"), (w or {}).get("kind")))
    return rows


def build_chase_deliveries(fmt: str, match_ids: Iterable[str], workers: int = 4) -> pd.DataFrame:
    """Parse the chase innings of every match in `match_ids` from the raw YAML (cached by the caller)."""
    from concurrent.futures import ProcessPoolExecutor
    want = {str(m) for m in match_ids}
    paths = [str(p) for p in (ROOT / "data/raw" / fmt).glob("**/*.yaml") if p.stem in want]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_parse_chase_file, paths, chunksize=64):
            rows += r
    d = pd.DataFrame(rows, columns=["match_id", "ball_idx", "raw_batter", "runs_bat", "wicket_raw", "player_out", "kind"])
    d["player_out"] = d["player_out"].astype("object")
    return d


def load_chase_deliveries(fmt: str, match_ids: Optional[Iterable[str]] = None, rebuild: bool = False) -> pd.DataFrame:
    p = deliveries_path(fmt)
    if rebuild or not p.exists():
        if match_ids is None:
            match_ids = pd.read_parquet(context_path(fmt), columns=["match_id"])["match_id"].unique()
        d = build_chase_deliveries(fmt, match_ids)
        p.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(p, index=False)
        return d
    return pd.read_parquet(p)


def wicket_features(batter_idx, non_striker_idx, legal, runs_bat, out_idx, rating,
                    half_life: float = WICKET_HALF_LIFE, new_balls: int = NEW_BATTER_BALLS) -> dict:
    """Phase 3 features for every delivery of ONE chase. Pure numpy; row k uses deliveries 0..k only.

    batter_idx[k], non_striker_idx[k]  striker / non-striker of delivery k (index into `rating`), or -1;
    legal[k]       1 if delivery k is a legal ball (counts as a ball faced), else 0;
    runs_bat[k]    runs off the bat on delivery k;
    out_idx[k]     index of the player dismissed ON delivery k (from the delivery's own record), or -1;
    rating[j]      the player's batting Elo before the match.

      striker_balls_faced / non_striker_balls_faced  legal balls each batter at the crease has faced this innings;
      new_batter_flag     1 if either has faced fewer than `new_balls` (just arrived);
      last_out_elo_dev    (rating of the most recently dismissed batter - 1500), faded;
      last_out_balls      balls that batter faced this innings (how set he was), faded;
      last_out_runs       runs he had made, faded.   Fade = 0.5 ** (legal balls since the wicket / half_life);
                          all three are 0 before the first wicket.
    """
    b = np.asarray(batter_idx, int)
    s = np.asarray(non_striker_idx, int)
    legal = np.asarray(legal, float)
    runs = np.asarray(runs_bat, float)
    out = np.asarray(out_idx, int)
    rating = np.asarray(rating, float)
    n, J = len(b), len(rating)
    ar = np.arange(n)

    F = np.zeros((n, J))
    Rn = np.zeros((n, J))
    ok = np.flatnonzero(b >= 0)
    F[ok, b[ok]] = legal[ok]
    Rn[ok, b[ok]] = runs[ok]
    F, Rn = np.cumsum(F, axis=0), np.cumsum(Rn, axis=0)
    balls_bowled = np.cumsum(legal)

    sb = np.where(b >= 0, F[ar, np.maximum(b, 0)], 0.0)
    nb = np.where(s >= 0, F[ar, np.maximum(s, 0)], 0.0)
    new_flag = (np.minimum(sb, nb) < new_balls).astype(float)

    event = np.where(out >= 0, ar, -1)
    last = np.maximum.accumulate(event)                                    # index of the latest wicket delivery <= k
    has = last >= 0
    lw = np.maximum(last, 0)
    p = np.where(has, out[lw], 0)
    decay = np.where(has, 0.5 ** ((balls_bowled - balls_bowled[lw]) / half_life), 0.0)
    return {"striker_balls_faced": sb, "non_striker_balls_faced": nb, "new_batter_flag": new_flag,
            "last_out_elo_dev": np.where(has, rating[p] - 1500.0, 0.0) * decay,
            "last_out_balls": np.where(has, F[lw, p], 0.0) * decay,
            "last_out_runs": np.where(has, Rn[lw, p], 0.0) * decay}


def add_wicket(frame: pd.DataFrame, fmt: str, ratings: Optional[pd.DataFrame] = None,
               deliveries: Optional[pd.DataFrame] = None) -> tuple[pd.DataFrame, dict]:
    """Add the Phase 3 features to a base frame. The raw per-delivery table (runs off the bat, who was out) is
    joined on (match_id, ball_idx) and cross-checked against the frame: the raw striker must equal the frame's
    batter on every row and a raw wicket must coincide with the frame's wickets_lost stepping up."""
    meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                           columns=["match_id", "date", "team_2_players"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta["date"] = pd.to_datetime(meta["date"]).astype("datetime64[ns]")
    meta = meta[meta["match_id"].isin(frame["match_id"].unique())].set_index("match_id")

    raw = load_chase_deliveries(fmt) if deliveries is None else deliveries
    out = frame.reset_index(drop=True).merge(raw[["match_id", "ball_idx", "raw_batter", "runs_bat", "wicket_raw", "player_out"]],
                                             on=KEY, how="left", validate="one_to_one")
    stats = {"rows": len(out), "no_raw": int(out["raw_batter"].isna().sum())}
    have = out["raw_batter"].notna()
    stats["striker_mismatch"] = int((out.loc[have, "raw_batter"] != out.loc[have, "batter"]).sum())
    step = out.groupby("match_id", sort=False)["wickets_lost"].diff().fillna(out["wickets_lost"]).clip(lower=0) > 0
    stats["wicket_mismatch"] = int(((out.loc[have, "wicket_raw"] > 0) != step[have]).sum())
    out["runs_bat"] = out["runs_bat"].fillna(0.0)
    out["player_out"] = out["player_out"].where(out["player_out"].notna(), None)

    groups = out.groupby("match_id", sort=False).indices
    players_of, rows = {}, []
    for mid, ix in groups.items():
        in_meta = mid in meta.index
        xi = [x.strip() for x in str(meta.at[mid, "team_2_players"] or "").split(",") if x.strip()] if in_meta else []
        names = list(out["batter"].values[ix]) + list(out["non_striker"].values[ix]) + \
                [x for x in out["player_out"].values[ix] if x is not None]
        pl = list(dict.fromkeys(xi + [x for x in names if x not in xi]))
        players_of[mid] = pl
        d = meta.at[mid, "date"] if in_meta else pd.NaT
        rows += [(mid, d, p) for p in pl]
    pairs = pd.DataFrame(rows, columns=["match_id", "date", "player"])
    pairs["date"] = pairs["date"].astype("datetime64[ns]")
    got = _asof(pairs, load_batter_ratings(fmt) if ratings is None else ratings)
    lookup = {(m, p): r for m, p, r in zip(got["match_id"], got["player"], got["raw_elo"])}

    cols = {name: np.zeros(len(out)) for name in WICKET_FEATURES}
    legal_all = out.groupby("match_id", sort=False)["balls_faced"].diff().fillna(out["balls_faced"]).clip(0, 1).values
    stats["dismissed_unmatched"] = 0
    for mid, ix in groups.items():
        pl = players_of[mid]
        pos = {p: i for i, p in enumerate(pl)}
        rating = np.array([lookup.get((mid, p), np.nan) for p in pl], float)
        rating = np.where(np.isnan(rating), DEFAULT_BAT_ELO, rating)
        po = out["player_out"].values[ix]
        stats["dismissed_unmatched"] += int(sum(x is not None and x not in pos for x in po))
        res = wicket_features([pos.get(x, -1) for x in out["batter"].values[ix]],
                              [pos.get(x, -1) for x in out["non_striker"].values[ix]], legal_all[ix],
                              out["runs_bat"].values[ix], [pos.get(x, -1) if x is not None else -1 for x in po], rating)
        for name in WICKET_FEATURES:
            cols[name][ix] = res[name]
    for name in WICKET_FEATURES:
        out[name] = cols[name]
    return out.drop(columns=["raw_batter", "runs_bat", "wicket_raw", "player_out"]), stats


def build(fmt: str, match_ids: Optional[Iterable[str]] = None, reuse_base: bool = False) -> pd.DataFrame:
    """One row per chase delivery: KEY + BASE_COLUMNS + the feature groups built so far (bowling, batting).
    Defaults to the matches present in inplay_aligned.parquet for `fmt`. `reuse_base` skips the (slow) state
    rebuild and recomputes the feature groups on the base columns of the existing context file."""
    if reuse_base:
        old = load(fmt)
        drop = BOWLING_FEATURES + BATTING_FEATURES + BATTING_DIAGNOSTICS + WICKET_FEATURES
        out = old[[c for c in old.columns if c not in drop]].copy()
    else:
        if match_ids is None:
            a = pd.read_parquet(ALIGNED, columns=["format", "match_id"])
            match_ids = a.loc[a["format"] == fmt, "match_id"].astype(str).unique()
        chase = chase_frame(fmt, match_ids)
        cols = KEY + [c for c in BASE_COLUMNS if c in chase.columns]
        out = chase[cols].reset_index(drop=True)
        for c in ("batter", "non_striker", "bowler", "batting_team"):
            if c in out.columns:
                out[c] = out[c].astype(str)
    out, stats = add_bowling(out, fmt)
    print(f"bowling features: {stats}", flush=True)
    out, stats = add_batting(out, fmt)
    print(f"batting features: {stats}", flush=True)
    out, stats = add_wicket(out, fmt)
    print(f"wicket features: {stats}", flush=True)
    return out


def save(fmt: str, frame: pd.DataFrame) -> Path:
    p = context_path(fmt)
    p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(p, index=False)
    return p


def load(fmt: str) -> pd.DataFrame:
    return pd.read_parquet(context_path(fmt))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmt", default="t20")
    ap.add_argument("--reuse-base", action="store_true",
                    help="recompute the feature groups on the existing file's base columns (skips the state rebuild)")
    ap.add_argument("--rebuild-positions", action="store_true", help="rebuild the batting-position table")
    ap.add_argument("--rebuild-deliveries", action="store_true", help="re-parse the raw chase innings (runs, wickets)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.rebuild_positions:
        load_batting_positions(args.fmt, rebuild=True)
    if args.rebuild_deliveries:
        load_chase_deliveries(args.fmt, rebuild=True)
    f = build(args.fmt, reuse_base=args.reuse_base)
    p = save(args.fmt, f)
    print(f"{args.fmt}: {len(f):,} chase deliveries, {f['match_id'].nunique():,} matches -> {p}")


if __name__ == "__main__":
    main()
