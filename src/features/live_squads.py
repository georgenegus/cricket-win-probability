"""
Live-XI squad resolution and squad Elo, shared by the Flask app (app.py) and the match-time
pre-match scanner (src/betting/match_time_scanner.py, run inside scripts/run_odds_recorder.py).

Moved verbatim out of app.py so the scanner can price a fixture with the announced XIs
without importing app.py (which loads ~9GB of deliveries at import). app.py imports every
name below, so its behaviour is unchanged.

  build_live_team()  ESPN roster -> lineup + 5-man attack with each player's latest Elo
  find_recent_squad() fallback squad from the team's most recent historical match
  xi_squad_elo()     batting / bowling squad Elo of a resolved team -- the inputs
                     PreMatchPredictor.predict() accepts as team_*_squad_elo
"""
import os
from collections import deque

import pandas as pd

from src.data_processing.format_spec import spec
from src.features import rating_source
from src.features.player_elo_engine import FRONTLINE_BOWL_WINDOW, PlayerEloEngine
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

_LATEST_PLAYER_ELO_CACHE = {}  # (format, source) -> {(player, role): that player's latest rating}

def _load_latest_player_elo(fmt, source=rating_source.DEFAULT_RATING_SOURCE):
    """Each player's own most recent (effective_elo, recent_form), regardless of which
    specific historical match produced it -- unlike find_recent_squad()'s snapshot (limited to
    the ~11-16 names that happened to play in ONE past match), this covers every player who
    has ever been rated. Needed because squad rotation means today's live XI is frequently
    almost entirely different personnel from a team's last tracked fixture; players missing
    from that one snapshot but very much present in the wider ratings (e.g. a recently-rested
    regular) would otherwise be wrongly defaulted to a neutral 1500.

    "Latest" is by MATCH DATE. match_id is text of differing lengths ("951391" sorts after
    "1548903"), so ordering by it handed many players a rating from years earlier; it only
    breaks ties between matches on one day. Each entry also carries what xi_squad_elo() needs
    to rate a squad as training does: the number of matches rated in that role, and the date
    of the latest."""
    key = (fmt, source)
    if key not in _LATEST_PLAYER_ELO_CACHE:
        pdf = _load_player_elo_df(fmt, source)
        if pdf.empty:
            _LATEST_PLAYER_ELO_CACHE[key] = {}
        else:
            ordered = pdf.sort_values(["match_date", "match_id"], kind="stable", na_position="first")
            groups = ordered.groupby(["player", "role"])
            latest = groups.last()
            latest["matches"] = groups.size()
            _LATEST_PLAYER_ELO_CACHE[key] = {
                (row.player, row.role): {
                    "effective_elo": float(row.effective_elo),
                    "raw_elo": float(row.raw_elo),
                    "recent_form": float(row.recent_form),
                    "matches": int(row.matches),
                    "last_date": None if pd.isna(row.match_date) else str(row.match_date),
                }
                for row in latest.reset_index().itertuples(index=False)
            }
    return _LATEST_PLAYER_ELO_CACHE[key]

_NAMED_BOWLED_CACHE = {}  # (format, source) -> {player: [bowled? for each of their last named matches]}

def _load_named_bowled(fmt, source=rating_source.DEFAULT_RATING_SOURCE):
    """Whether each player bowled in each of the last FRONTLINE_BOWL_WINDOW matches they were
    NAMED in, oldest first -- the record training ranks a squad's frontline bowlers by
    (PlayerEloEngine.get_recent_bowl_rate). A player who was named but neither batted nor
    bowled has no rating row for that match, so this has to start from the team lists."""
    key = (fmt, source)
    if key not in _NAMED_BOWLED_CACHE:
        tdf, pdf = _load_team_elo_df(fmt, source), _load_player_elo_df(fmt, source)
        flags = {}
        if not pdf.empty and "team_1_players" in tdf.columns:
            bowlers = pdf[pdf["role"] == "bowler"]
            bowled = set(zip(bowlers["match_id"], bowlers["player"]))
            ordered = tdf.sort_values(["match_date", "match_id"], kind="stable")
            for match_id, first, second in ordered[["match_id", "team_1_players", "team_2_players"]].itertuples(index=False):
                for names in (first, second):
                    for player in (n.strip() for n in names.split(",")) if isinstance(names, str) else ():
                        if player:
                            flags.setdefault(player, deque(maxlen=FRONTLINE_BOWL_WINDOW)).append(
                                int((match_id, player) in bowled))
        _NAMED_BOWLED_CACHE[key] = {p: list(d) for p, d in flags.items()}
    return _NAMED_BOWLED_CACHE[key]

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
    players to the neutral-1500 fallback, so players are resolved by id instead.
    player_meta.csv is rebuilt rarely, so build_live_team() falls back to
    _load_rating_names() for a player this map doesn't lead to a rating."""
    global _CRICINFO_ID_MAP_CACHE
    if _CRICINFO_ID_MAP_CACHE is None:
        path = "data/processed/player_meta.csv"
        if os.path.exists(path):
            df = pd.read_csv(path, usecols=["cricinfo_id", "unique_name"]).dropna(subset=["cricinfo_id", "unique_name"])
            _CRICINFO_ID_MAP_CACHE = dict(zip(df["cricinfo_id"].astype(str), df["unique_name"]))
        else:
            _CRICINFO_ID_MAP_CACHE = {}
    return _CRICINFO_ID_MAP_CACHE


_CRICSHEET_ID_CACHE = None  # cricinfo_id (str) -> Cricsheet player identifier

def _load_cricsheet_ids():
    """ESPN/Cricinfo athlete id -> Cricsheet player identifier: Cricsheet's people register
    (data/raw/cricsheet_register/people.csv), with player_meta.csv filling any gaps."""
    global _CRICSHEET_ID_CACHE
    if _CRICSHEET_ID_CACHE is None:
        out = {}
        meta = "data/processed/player_meta.csv"
        if os.path.exists(meta):
            df = pd.read_csv(meta, usecols=["cricinfo_id", "cricsheet_id"], dtype=str).dropna()
            out.update((c.split(".")[0], i) for c, i in zip(df["cricinfo_id"], df["cricsheet_id"]))
        register = "data/raw/cricsheet_register/people.csv"
        if os.path.exists(register):
            df = pd.read_csv(register, dtype=str)
            for col in [c for c in df.columns if c.startswith("key_cricinfo")]:
                known = df[["identifier", col]].dropna()
                out.update((c.split(".")[0], i) for i, c in zip(known["identifier"], known[col]))
        _CRICSHEET_ID_CACHE = out
    return _CRICSHEET_ID_CACHE


_RATING_NAME_CACHE = {}  # format -> {cricinfo_id: the name the format's ratings know that player by}

def _load_rating_names(fmt):
    """ESPN/Cricinfo athlete id -> the name this format's match data (and so its ratings) uses
    for that player, joined on the Cricsheet identifier. A name list can't do this reliably:
    new players are missing from player_meta.csv, and Cricsheet's register sometimes lists a
    different name from the one in the match files ("Lucy Hamilton" is rated as "LK
    Hamilton"). A player whose name changed gets the one in their latest match.

    Ratings are keyed by name, and a few names are shared by several players. A name is only
    returned for the player who alone used it on the latest date it appears, so nobody is
    handed a rating that was last updated by somebody else."""
    if fmt not in _RATING_NAME_CACHE:
        path = f"data/processed/{fmt}_cricket_data.parquet"
        names = {}
        if os.path.exists(path):
            roles = ("batter", "bowler", "non_striker")
            df = pd.read_parquet(path, columns=["match_date"] + [c for r in roles for c in (r, f"{r}_id")])
            # Reduce each role to its distinct rows BEFORE leaving the categorical columns:
            # the men's files run to millions of deliveries.
            seen = pd.concat([
                df[[f"{r}_id", r, "match_date"]].drop_duplicates().astype(str)
                  .set_axis(["ident", "name", "date"], axis=1)
                for r in roles], ignore_index=True)
            seen = seen[~seen["ident"].isin(["", "nan", "None"])]
            by_ident = seen.sort_values(["date", "name"], kind="stable").groupby("ident")["name"].last().to_dict()
            newest = seen[seen["date"] == seen.groupby("name")["date"].transform("max")]
            users = newest.groupby("name")["ident"].agg(["first", "nunique"])
            sole = users.loc[users["nunique"] == 1, "first"].to_dict()   # name -> its current user
            names = {cid: by_ident[i] for cid, i in _load_cricsheet_ids().items()
                     if i in by_ident and sole.get(by_ident[i]) == i}
        _RATING_NAME_CACHE[fmt] = names
    return _RATING_NAME_CACHE[fmt]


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
    name by id — ESPN spells out full first names ("Brandon King") that frequently don't match
    Cricsheet's "Initials Surname" convention ("BA King") the historical ratings are keyed by,
    so a raw name-string match alone silently drops well-rated players to the neutral 1500
    default. Takes player_meta.csv's cricinfo_id -> unique_name when that name has a rating;
    otherwise the name found through the Cricsheet identifier (_load_rating_names); otherwise
    player_meta's name or the raw ESPN name.

    Returns (team_dict, squad_source) where squad_source is 'live_xi' | 'historical'.
    """
    recent = find_recent_squad(team_name, format_type, source=source)
    if not live_players:
        return (recent, "historical") if recent else (None, None)

    id_map = _load_cricinfo_id_map()
    rating_names = _load_rating_names(format_type)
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

    def _has_rating(key):
        """A rating in EITHER role, from the full history or the one-match snapshot."""
        return any((key, role) in latest_elo for role in ("batter", "bowler")) or key in bat_map or key in bowl_map

    def _lookup_key(aid, espn_name):
        listed = id_map.get(aid)
        if listed is not None and _has_rating(listed):
            return listed
        matched = rating_names.get(aid)
        if matched is not None and _has_rating(matched):
            return matched
        return listed if listed is not None else espn_name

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
        key = _lookup_key(str(aid), espn_name) if aid is not None else espn_name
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
    # mostly-unrated players rather than failing silently, and used by the match-time bettor
    # to skip such matches.
    #
    # "Unrated" means no rating in EITHER role. A row's own "rated" flag is per role, and the
    # attack always takes ATTACK_SIZE names, so a side with fewer bowlers than that fills it
    # with batters and keepers who have never bowled -- rated players, not unknown ones.
    unrated_names = sorted({espn_name for espn_name, key in resolved if not _has_rating(key)})
    quality = {"unrated_count": len(unrated_names), "total": len(lineup), "unrated_names": unrated_names}

    team = {"name": team_name, "lineup": lineup, "attack": attack, "quality": quality}
    # What xi_squad_elo() needs to rate this XI as training does. Elo source only: another
    # source's ratings are on its own scale and are not shrunk toward team Elo this way.
    if source == rating_source.DEFAULT_RATING_SOURCE:
        named = _load_named_bowled(format_type, source)

        def _history(key, role):
            r = latest_elo.get((key, role))
            return None if r is None else {k: r[k] for k in ("raw_elo", "matches", "last_date")}

        team["squad_inputs"] = [
            {"batter": _history(key, "batter"), "bowler": _history(key, "bowler"),
             "recent_bowled": named.get(key, [])}
            for _, key in resolved[:len(live_players[:11])]
        ]
    return team, "live_xi"


def xi_squad_elo(team_dict, format_type, team_elo=None, as_of=None):
    """(batting_squad_elo, bowling_squad_elo) of a build_live_team() team: the figures the
    live Lineups & Elo view shows (app.py _live_squad_elo), and the inputs
    PreMatchPredictor.predict() takes as team_*_batting_squad_elo / team_*_bowling_squad_elo.

    A live XI on the Elo source is rated the way the win-probability model's training data was
    (PlayerEloEngine.run): every named player, their latest raw rating decayed to `as_of`
    (default today) and shrunk toward the team's CURRENT Elo according to how many matches
    they have, so a player with no rating counts as an ordinary member of that side. team_elo
    (team scale, as PreMatchPredictor.get_team_elo returns it) is then required. One
    difference remains: the stored raw rating is the one from BEFORE the player's latest
    match, so that match's result is not yet in it.

    Any other team dict (a historical squad, another rating source) carries no such inputs and
    gets the weighted mean of its own effective_elo values."""
    inputs = team_dict.get("squad_inputs")
    if inputs is not None:
        if team_elo is None:
            raise ValueError("team_elo is required to rate a live XI")
        return _trained_squad_elo(inputs, format_type, float(team_elo),
                                  pd.Timestamp.now().normalize() if as_of is None else pd.Timestamp(as_of))
    w_bat = PlayerEloEngine.W_BAT.get(format_type, PlayerEloEngine.W_BAT["t20"])
    w_bowl = PlayerEloEngine.W_BOWL.get(format_type, PlayerEloEngine.W_BOWL["t20"])
    lineup, attack = team_dict.get("lineup", []), team_dict.get("attack", [])
    bat_map = {p["name"]: p["effective_elo"] for p in lineup}
    bowl_map = {p["name"]: p["effective_elo"] for p in attack}
    bat_sq = PlayerEloEngine._weighted_mean_by_position([p["name"] for p in lineup], bat_map, 1500.0, w_bat)
    bowl_sq = PlayerEloEngine._weighted_mean_by_bowling_rank([p["name"] for p in attack], bowl_map, 1500.0, w_bowl)
    return float(bat_sq), float(bowl_sq)


def _trained_squad_elo(inputs, format_type, team_elo, as_of):
    """Training's squad formula, run through PlayerEloEngine's own methods so the two cannot
    drift apart. `inputs` is build_live_team()'s "squad_inputs", in batting order."""
    engine = PlayerEloEngine(format_type=format_type)
    ids = [str(i) for i in range(len(inputs))]          # unique even if two players share a name
    eff = {"batter": {}, "bowler": {}}
    state = {"batter": (engine.batter_ratings, engine.batter_match_counts),
             "bowler": (engine.bowler_ratings, engine.bowler_match_counts)}
    for uid, player in zip(ids, inputs):
        for role, (ratings, counts) in state.items():
            history = player[role]
            if history is not None:
                ratings[uid] = engine.calculate_decayed_elo(history["raw_elo"], history["last_date"], as_of)
                counts[uid] = history["matches"]
            eff[role][uid] = engine.get_effective_elo(uid, role, team_elo)
        engine.player_recent_bowled[uid] = player["recent_bowled"]
    fallback = engine._team_to_player_scale(team_elo)
    bat = engine._weighted_mean_by_position(ids, eff["batter"], fallback, engine.w_bat)
    bowl = engine._weighted_mean_by_bowling_rank(
        ids, eff["bowler"], fallback, engine.w_bowl,
        rank_key_map=engine._bowler_rank_key(ids, eff["bowler"]))
    return float(bat), float(bowl)
