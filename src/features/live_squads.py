"""
Live-XI squad resolution and squad Elo, shared by the Flask app (app.py) and the match-time
pre-match scanner (src/betting/match_time_scanner.py, run inside scripts/run_odds_recorder.py).

Moved verbatim out of app.py so the scanner can price a fixture with the announced XIs
without importing app.py (which loads ~9GB of deliveries at import). app.py imports every
name below, so its behaviour is unchanged.

  build_live_team()  ESPN roster -> lineup + 5-man attack with each player's latest Elo
  find_recent_squad() fallback squad from the team's most recent historical match
  xi_squad_elo()     weighted batting / bowling squad Elo of a resolved team -- the inputs
                     PreMatchPredictor.predict() accepts as team_*_squad_elo
"""
import os

import pandas as pd

from src.data_processing.format_spec import spec
from src.features import rating_source
from src.features.player_elo_engine import PlayerEloEngine
from src.simulation.match_simulator import (
    ATTACK_SIZE,
    bowler_volume_table,
    bowling_appearance_rates,
    bowling_volume_rates,
    extract_match_squads,
    frontline_bowl_sort_key,
)

# Parquets are read lazily on first request and cached in-process. Team Elo files are small,
# but player Elo files are large (100k+ rows), so we avoid loading them at startup.
# Cache keys carry `source` (rating_source.DEFAULT_RATING_SOURCE = "elo" by default) so the
# rating-source toggle (markdowns/win_predictor/rating_source_toggle_plan.md) can hold both an
# Elo and an ICC-style snapshot in memory at once without either evicting the other.
_ELO_TEAM_DF_CACHE = {}     # (format, source) -> team ratings DataFrame
_ELO_PLAYER_DF_CACHE = {}   # (format, source) -> player ratings DataFrame (with match_date joined in)

def _load_team_elo_df(fmt, source=rating_source.DEFAULT_RATING_SOURCE):
    key = (fmt, source)
    if key not in _ELO_TEAM_DF_CACHE:
        path = rating_source.resolve_path(fmt, "team", source)
        _ELO_TEAM_DF_CACHE[key] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _ELO_TEAM_DF_CACHE[key]

def _load_player_elo_df(fmt, source=rating_source.DEFAULT_RATING_SOURCE):
    """Player ratings joined with each match's date (the player parquet has no date column)."""
    key = (fmt, source)
    if key not in _ELO_PLAYER_DF_CACHE:
        path = rating_source.resolve_path(fmt, "player", source)
        if path.exists():
            pdf = pd.read_parquet(path).copy()
            tdf = _load_team_elo_df(fmt, source)
            date_map = dict(zip(tdf["match_id"], tdf["match_date"])) if not tdf.empty else {}
            pdf["match_date"] = pdf["match_id"].map(date_map)
            _ELO_PLAYER_DF_CACHE[key] = pdf
        else:
            _ELO_PLAYER_DF_CACHE[key] = pd.DataFrame()
    return _ELO_PLAYER_DF_CACHE[key]

_LATEST_PLAYER_ELO_CACHE = {}  # (format, source) -> {(player, role): {"effective_elo", "recent_form"}}

def _load_latest_player_elo(fmt, source=rating_source.DEFAULT_RATING_SOURCE):
    """Each player's own most recent (effective_elo, recent_form), regardless of which
    specific historical match produced it -- unlike find_recent_squad()'s snapshot (limited to
    the ~11-16 names that happened to play in ONE past match), this covers every player who
    has ever been rated. Needed because squad rotation means today's live XI is frequently
    almost entirely different personnel from a team's last tracked fixture; players missing
    from that one snapshot but very much present in the wider ratings (e.g. a recently-rested
    regular) would otherwise be wrongly defaulted to a neutral 1500. Same "latest by match_id"
    convention as build_hnd_seed_ratings()."""
    key = (fmt, source)
    if key not in _LATEST_PLAYER_ELO_CACHE:
        pdf = _load_player_elo_df(fmt, source)
        if pdf.empty:
            _LATEST_PLAYER_ELO_CACHE[key] = {}
        else:
            latest = pdf.sort_values("match_id").groupby(["player", "role"]).last().reset_index()
            _LATEST_PLAYER_ELO_CACHE[key] = {
                (row["player"], row["role"]): {
                    "effective_elo": float(row["effective_elo"]),
                    "raw_elo": float(row["raw_elo"]),
                    "recent_form": float(row["recent_form"]),
                }
                for _, row in latest.iterrows()
            }
    return _LATEST_PLAYER_ELO_CACHE[key]

_BOWLING_RATE_CACHE = {}  # format -> {player: share of recent appearances they bowled in}

def _load_bowling_rates(fmt):
    """Each player's recent bowling rate, for gating who counts as a frontline bowling option
    (see frontline_bowl_sort_key / FRONTLINE_BOWL_MIN_RATE in match_simulator.py).

    Unlike the historical path there's no in-match ground truth to lean on here -- a live XI is
    resolved before anyone has bowled -- so this recency signal is the ONLY thing standing
    between a batter's stale bowling Elo and a place in the simulated attack."""
    if fmt not in _BOWLING_RATE_CACHE:
        _BOWLING_RATE_CACHE[fmt] = bowling_appearance_rates(_load_player_elo_df(fmt))
    return _BOWLING_RATE_CACHE[fmt]

_BOWLING_VOLUME_CACHE = {}  # format -> {player: mean balls bowled per recent appearance}

def _load_bowling_volumes(fmt):
    """Each player's recent bowling workload, used to order the eligible tier by who actually
    bowls the most overs rather than who is rated highest (see frontline_bowl_sort_key).

    Passing the rate gate only means "bowls at all" -- a genuine 4-over part-timer clears it
    just as cleanly as a 10-over specialist, and without this would then be ranked ahead of that
    specialist purely on Elo."""
    if fmt not in _BOWLING_VOLUME_CACHE:
        try:
            _BOWLING_VOLUME_CACHE[fmt] = bowling_volume_rates(
                _load_player_elo_df(fmt), bowler_volume_table(fmt)
            )
        except FileNotFoundError:
            _BOWLING_VOLUME_CACHE[fmt] = {}
    return _BOWLING_VOLUME_CACHE[fmt]

_CRICINFO_ID_MAP_CACHE = None  # cricinfo_id (str) -> unique_name (Cricsheet-style, e.g. "BA King")

def _load_cricinfo_id_map():
    """Maps ESPN/Cricinfo's numeric athlete id -> the Cricsheet "Initials Surname" player name
    (player_meta.csv's unique_name) the historical Elo ratings are keyed by. ESPN's live
    roster feed spells out full first names ("Brandon King") that frequently don't match
    Cricsheet's convention ("BA King") -- a raw name-string match silently drops well-rated
    players to the neutral-1500 fallback, so build_live_team() resolves by id instead."""
    global _CRICINFO_ID_MAP_CACHE
    if _CRICINFO_ID_MAP_CACHE is None:
        path = "data/processed/player_meta.csv"
        if os.path.exists(path):
            df = pd.read_csv(path, usecols=["cricinfo_id", "unique_name"]).dropna(subset=["cricinfo_id", "unique_name"])
            _CRICINFO_ID_MAP_CACHE = dict(zip(df["cricinfo_id"].astype(str), df["unique_name"]))
        else:
            _CRICINFO_ID_MAP_CACHE = {}
    return _CRICINFO_ID_MAP_CACHE


def find_recent_squad(team_name, format_type, source=rating_source.DEFAULT_RATING_SOURCE):
    """Returns the squad dict (name/lineup/attack) for a team's most recent historical match.

    Fallback squad source when live lineups aren't published. Shared by the pre-match
    Monte Carlo endpoint and the live Monte Carlo endpoint.
    """
    meta_path = f"data/processed/{format_type}_match_metadata.parquet"
    if not os.path.exists(meta_path):
        return None
    meta_df = pd.read_parquet(meta_path)
    # Men's and women's sides share the same team-name string (e.g. "Pakistan"), and this
    # cache is NOT pre-filtered by gender (unlike the elo/training pipelines, which all apply
    # a gender filter before use) -- sorting by date alone can silently return a women's squad
    # for a men's fixture whenever the women's team happened to play more recently. Filter to
    # THIS format's own gender (was hardcoded to "male", which returned zero rows for an
    # all-female corpus like t20w, silently breaking every squad lookup for that format).
    if "gender" in meta_df.columns:
        meta_df = meta_df[meta_df["gender"] == spec(format_type)["gender"]]
    team_matches = meta_df[
        (meta_df["team_1"] == team_name) | (meta_df["team_2"] == team_name)
    ].sort_values("date", ascending=False)
    if team_matches.empty:
        return None
    m_id = team_matches.iloc[0]["match_id"]
    t1, t2, _ = extract_match_squads(m_id, format_type, source=source)
    return t1 if t1["name"] == team_name else t2


def build_live_team(team_name, live_players, format_type, source=rating_source.DEFAULT_RATING_SOURCE):
    """Builds a team squad dict for the live Monte Carlo.

    Rates each live player from their OWN most recent rating anywhere in history (via
    _load_latest_player_elo), not just whichever single past match find_recent_squad()
    happens to snapshot -- squad rotation means today's actual XI is frequently almost
    entirely different personnel from a team's last tracked fixture, so a player missing from
    that one snapshot but well-rated overall would otherwise be wrongly defaulted to neutral
    1500. find_recent_squad()'s snapshot is kept only as a secondary fallback (covers players
    with no role-specific history who nonetheless appeared in that one match), and only when
    neither source has a rating does a player get neutral 1500. Returns None only when we have
    neither a historical squad nor a live XI to work from.

    live_players: list of {"id": espn_athlete_id_or_None, "name": espn_display_name} from
    ESPNCricInfoScraper.get_lineups(). Each is resolved to the Elo ratings' Cricsheet-style
    name via player_meta.csv's cricinfo_id -> unique_name map when possible — ESPN spells out
    full first names ("Brandon King") that frequently don't match Cricsheet's "Initials
    Surname" convention ("BA King") the historical ratings are keyed by, so a raw name-string
    match alone silently drops well-rated players to the neutral 1500 default. Falls back to
    the raw ESPN name (prior behaviour) whenever no id or no mapping is available.

    Returns (team_dict, squad_source) where squad_source is 'live_xi' | 'historical'.
    """
    recent = find_recent_squad(team_name, format_type, source=source)
    if not live_players:
        return (recent, "historical") if recent else (None, None)

    id_map = _load_cricinfo_id_map()
    latest_elo = _load_latest_player_elo(format_type, source)

    # Secondary fallback maps from one specific recent match's snapshot (kept apart by role
    # because a player's batting and bowling ratings differ — see extract_match_squads).
    bat_map, bowl_map = {}, {}
    if recent:
        for p in recent.get("lineup", []):
            bat_map[p["name"]] = p
        for p in recent.get("attack", []):
            bowl_map[p["name"]] = p

    default = {"effective_elo": 1500.0, "raw_elo": 1500.0, "recent_form": 0.0}

    def _rating(key, role, snapshot_map):
        """Returns (rating_dict, rated: bool). rated=False means this player has no record
        anywhere (full history or the one-match snapshot) for this role and is sitting on the
        neutral-1500 default -- surfaced per-player so the UI can flag low-confidence squads
        instead of silently mispricing them."""
        r = latest_elo.get((key, role))
        if r is not None:
            return r, True
        if key in snapshot_map:
            return snapshot_map[key], True
        return default, False

    # (espn_display_name, lookup_key) pairs -- lookup_key is the resolved Cricsheet-style
    # name when the id maps to one, else the raw ESPN name.
    resolved = []
    for entry in live_players[:11]:
        espn_name = entry["name"]
        aid = entry.get("id")
        key = id_map.get(str(aid)) if aid is not None else None
        if key is None:
            key = espn_name
        resolved.append((espn_name, key))
    while len(resolved) < 11:
        dummy = f"Dummy_{len(resolved)+1}"
        resolved.append((dummy, dummy))

    lineup = []
    for espn_name, key in resolved:
        src, rated = _rating(key, "batter", bat_map)
        lineup.append({"name": espn_name, "effective_elo": src["effective_elo"], "raw_elo": src["raw_elo"], "recent_form": src["recent_form"], "rated": rated})

    # Attack = 5 best bowling options from the XI: frontline-eligible players first, and only
    # then by bowling Elo (matching extract_match_squads' selection). Ranking value is 0.0 for
    # anyone with NO bowler-role record anywhere (full history or snapshot) -- never rank on the
    # neutral-1500 default, which would wrongly promote unrated players above genuine part-time
    # bowlers rated below 1500 (the same shrinkage-ranking trap effective_game_elo_plan.md's
    # Phase 2 hit and fixed on the training side).
    #
    # Having *a* bowling record is necessary but NOT sufficient: it never expires, so a batter
    # who bowled a few overs years ago keeps a bowling Elo that shrinkage anchors near team
    # strength and which then outranks the real attack (DP Sibley topping Surrey's bowling on
    # 2026-08-05 with nothing bowled since 2018). The recent-appearance rate is what makes it
    # sufficient -- see FRONTLINE_BOWL_MIN_RATE. Ordering WITHIN the eligible tier then goes by
    # expected workload (bowl_volumes), with Elo only breaking ties: clearing the rate gate says
    # a player bowls, not how much, so a 4-over part-timer would otherwise be ranked above a
    # 10-over specialist on rating alone.
    bowl_rates = _load_bowling_rates(format_type)
    bowl_volumes = _load_bowling_volumes(format_type)

    def _bowl_rank_value(key):
        r = latest_elo.get((key, "bowler"))
        if r is not None:
            return r["effective_elo"]
        if key in bowl_map:
            return bowl_map[key]["effective_elo"]
        return 0.0

    ranked = sorted(
        resolved,
        key=lambda t: frontline_bowl_sort_key(
            t[1], _bowl_rank_value(t[1]), bowl_rates, volumes=bowl_volumes
        ),
        reverse=True,
    )
    # overs_per_inns surfaces the value the ordering is based on -- keyed on the resolved
    # Cricsheet name (not the ESPN display name) since that's what the volume table is keyed by.
    bpo = float(spec(format_type)["balls_per_over"])
    attack = []
    for espn_name, key in ranked[:ATTACK_SIZE]:
        src, rated = _rating(key, "bowler", bowl_map)
        attack.append({
            "name": espn_name, "effective_elo": src["effective_elo"], "raw_elo": src["raw_elo"],
            "recent_form": src["recent_form"], "rated": rated,
            "overs_per_inns": round(bowl_volumes[key] / bpo, 1) if key in bowl_volumes else None,
        })

    # Squad-quality summary (live XI only -- a "historical" squad_source fallback is, by
    # definition, a real past match's roster, so every player there already has a genuine
    # rating). Surfaced so the UI can warn when a live match's Elo-based pricing rests on
    # mostly-unrated players rather than failing silently.
    unrated_names = sorted({p["name"] for p in lineup if not p["rated"]} | {p["name"] for p in attack if not p["rated"]})
    quality = {"unrated_count": len(unrated_names), "total": len(lineup), "unrated_names": unrated_names}

    return {"name": team_name, "lineup": lineup, "attack": attack, "quality": quality}, "live_xi"


def xi_squad_elo(team_dict, format_type):
    """(batting_squad_elo, bowling_squad_elo) of a build_live_team() team: the position-weighted
    lineup Elo and rank-weighted attack Elo -- the same weighting the live Lineups & Elo view
    uses (app.py _live_squad_elo), and the inputs PreMatchPredictor.predict() takes as
    team_*_batting_squad_elo / team_*_bowling_squad_elo."""
    w_bat = PlayerEloEngine.W_BAT.get(format_type, PlayerEloEngine.W_BAT["t20"])
    w_bowl = PlayerEloEngine.W_BOWL.get(format_type, PlayerEloEngine.W_BOWL["t20"])
    lineup, attack = team_dict.get("lineup", []), team_dict.get("attack", [])
    bat_map = {p["name"]: p["effective_elo"] for p in lineup}
    bowl_map = {p["name"]: p["effective_elo"] for p in attack}
    bat_sq = PlayerEloEngine._weighted_mean_by_position([p["name"] for p in lineup], bat_map, 1500.0, w_bat)
    bowl_sq = PlayerEloEngine._weighted_mean_by_bowling_rank([p["name"] for p in attack], bowl_map, 1500.0, w_bowl)
    return float(bat_sq), float(bowl_sq)
