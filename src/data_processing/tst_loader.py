"""
Test-match parser (markdowns/win_predictor/test_match_win_predictor_plan.md, Phase 2).

Turns data/raw/tst/**.yaml into three tables:
    tst_cricket_data.parquet    one row per delivery
    tst_innings.parquet         one row per innings
    tst_match_metadata.parquet  one row per match, with a three-way result

A separate loader rather than an edit to load_data.py / match_metadata.py because those files'
hashes key the delivery and metadata caches of all six limited-overs formats, and because they
assume limited-overs cricket: `over` is int8 (533 Test innings pass over 127), draws have no
result class, "won by an innings" is recorded as a runs win, and declarations are ignored.

Leakage: everything in the innings table and the result columns of the match table is known
only AFTER that innings or match ends. Phase 5 may use an innings' end facts only on rows of
LATER innings, and match-level facts only as labels.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

from src.data_processing.format_spec import spec
from src.utils.cache_manager import CacheManager

FORMAT_TYPE = "tst"

# Scheduled for four days (Phase 0). Cricsheet does not record the schedule: info.dates lists
# only the days up to the finish, and all four of these finished inside three days.
FOUR_DAY_TEST_IDS = frozenset({"1122310", "1152839", "1336127", "1392691"})

# A retirement ends a batter's stay but is not a wicket the bowling side earned.
NOT_A_DISMISSAL = frozenset({"retired hurt", "retired not out"})

# Dismissals credited to the bowler. Run outs and the rarer modes are wickets for the team only.
BOWLER_CREDITED = frozenset({"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"})

# A one-off composite side has no rating history and no home ground.
COMPOSITE_TEAMS = frozenset({"ICC World XI"})

_CHUNK_SIZE = 25
_MAX_WORKERS = 4

_DELIVERY_SCHEMA = pa.schema([
    ("match_id", pa.string()), ("innings", pa.int8()), ("batting_team", pa.string()),
    ("over", pa.int16()), ("ball", pa.int8()), ("delivery_seq", pa.int32()),
    ("runs_off_bat", pa.int8()), ("extras", pa.int8()), ("total_runs", pa.int8()),
    ("wicket", pa.int8()), ("dismissals", pa.int8()), ("bowler_wicket", pa.int8()),
    ("bowler_runs", pa.int8()), ("player_out", pa.string()),
    ("batter", pa.string()), ("bowler", pa.string()), ("non_striker", pa.string()),
    ("batter_id", pa.string()), ("bowler_id", pa.string()), ("non_striker_id", pa.string()),
    ("is_wide", pa.int8()), ("is_noball", pa.int8()), ("is_legal", pa.int8()),
    ("match_date", pa.string()), ("venue", pa.string()), ("competition", pa.string()),
    ("target_runs", pa.float32()), ("target_overs", pa.float32()), ("balls_per_over", pa.int8()),
])
_CATEGORY_COLUMNS = ["batting_team", "batter", "bowler", "non_striker", "batter_id", "bowler_id",
                     "non_striker_id", "player_out", "match_date", "venue", "competition"]


def classify_bowling_style(style) -> str:
    """'pace' | 'spin' | 'unknown' from a Cricinfo bowling-style string. For a dual style
    ("Right arm Medium, Right arm Offbreak") the first-listed, primary style decides."""
    if not isinstance(style, str) or not style.strip():
        return "unknown"
    primary = style.split(",")[0].lower()
    # Checked first so "slow medium" counts as pace.
    if "fast" in primary or "medium" in primary:
        return "pace"
    if any(k in primary for k in ("off", "leg", "orthodox", "wrist", "googly", "slow")):
        return "spin"
    return "unknown"


def _wicket_records(ball: dict) -> list:
    w = ball.get("wicket", ball.get("wickets"))
    if not w:
        return []
    return [x for x in (w if isinstance(w, list) else [w]) if isinstance(x, dict)]


def _parse_innings(body: dict, match_id: str, innings_no: int, shared: dict, people: dict, substitutes: dict):
    """One innings -> (delivery rows, totals). Adds any in-match replacements to `substitutes`."""
    target = body.get("target") or {}
    team = body.get("team")
    rows = []
    prev_over, prev_ball = None, 0
    runs = wickets = legal = 0
    max_over = -1
    retired = set()

    for delivery in body.get("deliveries") or []:
        for key, b in delivery.items():
            try:
                over, ball = map(int, str(key).split("."))
            except ValueError:
                continue
            # YAML reads the key 125.10 as the float 125.1, so a 10th delivery looks like the
            # 1st. File order is the truth: a ball number that fails to rise within an over is
            # the previous one plus one.
            if over == prev_over and ball <= prev_ball:
                ball = prev_ball + 1
            prev_over, prev_ball = over, ball

            for rep in (b.get("replacements") or {}).get("match") or []:
                substitutes.setdefault(rep.get("team"), set()).add(rep.get("in"))

            batter, non_striker = b.get("batsman", b.get("batter")), b.get("non_striker")
            retired.discard(batter)  # back at the crease after retiring
            retired.discard(non_striker)

            r = b.get("runs") or {}
            extras = b.get("extras") or {}
            is_wide, is_noball = int("wides" in extras), int("noballs" in extras)
            is_legal = int(not is_wide and not is_noball)

            dismissals = bowler_wicket = 0
            player_out = None
            for w in _wicket_records(b):
                kind = str(w.get("kind", ""))
                if kind in NOT_A_DISMISSAL:
                    retired.add(w.get("player_out"))
                else:
                    dismissals += 1
                    player_out = w.get("player_out")
                    bowler_wicket += int(kind in BOWLER_CREDITED)

            total = int(r.get("total", 0))
            # Byes, leg byes and penalties are not charged to the bowler.
            bowler_runs = total - sum(int(extras.get(k, 0)) for k in ("byes", "legbyes", "penalty"))
            runs += total
            wickets += dismissals
            legal += is_legal
            max_over = max(max_over, over)
            rows.append({
                "match_id": match_id, "innings": innings_no, "batting_team": team,
                "over": over, "ball": ball, "delivery_seq": len(rows),
                "runs_off_bat": int(r.get("batsman", r.get("batter", 0))),
                "extras": int(r.get("extras", 0)), "total_runs": total,
                # Same meaning as load_data.py (any wicket record, retirements included).
                # Scoreboards and the Test engines should use `dismissals`.
                "wicket": int(b.get("wicket") is not None), "dismissals": dismissals,
                "bowler_wicket": bowler_wicket, "bowler_runs": bowler_runs, "player_out": player_out,
                "batter": batter, "bowler": b.get("bowler"), "non_striker": non_striker,
                "batter_id": people.get(batter, ""), "bowler_id": people.get(b.get("bowler"), ""),
                "non_striker_id": people.get(non_striker, ""),
                "is_wide": is_wide, "is_noball": is_noball, "is_legal": is_legal,
                "target_runs": target.get("runs"), "target_overs": target.get("overs"),
                **shared,
            })

    penalty = body.get("penalty_runs") or {}
    totals = {
        "delivery_runs": runs, "wickets": wickets, "legal_balls": legal, "deliveries": len(rows),
        "max_over": max_over, "penalty_pre": int(penalty.get("pre", 0) or 0),
        "penalty_post": int(penalty.get("post", 0) or 0),
        "absent_hurt": len(body.get("absent_hurt") or []),
        "retired_not_back": len(retired),
        "declared": body.get("declared") in ("yes", True),
        "forfeited": body.get("forfeited") in ("yes", True),
    }
    return rows, totals


def _ended_by(t: dict, is_last: bool) -> str:
    if t["forfeited"]:
        return "forfeited"
    if t["declared"]:
        return "declared"
    if t["wickets"] + t["absent_hurt"] + t["retired_not_back"] >= 10:
        return "all_out"
    return "match_end" if is_last else "unknown"


def _result(outcome: dict, team_1, team_2):
    """(result_class, win_type, win_margin) from Cricsheet's outcome, never from the scores."""
    winner, by, result = outcome.get("winner"), outcome.get("by") or {}, outcome.get("result")
    if winner:
        cls = "team_1" if winner == team_1 else "team_2" if winner == team_2 else "unknown"
        if "innings" in by:
            return cls, "innings", int(by.get("runs", 0))
        if "runs" in by:
            return cls, "runs", int(by["runs"])
        if "wickets" in by:
            return cls, "wickets", int(by["wickets"])
        return cls, "awarded" if outcome.get("method") == "Awarded" else "unknown", 0
    if result == "draw":
        return "draw", "draw", 0
    if result == "tie":
        return "tie", "tie", 0
    return "no_result", "no_result", 0


def _parse_test(file_path: Path):
    """One YAML -> (delivery rows, innings rows, match row), or None if unusable."""
    with open(file_path, "r", encoding="utf-8") as f:
        match = yaml.load(f, Loader=SafeLoader)
    if not match:
        return None
    info = match.get("info") or {}
    teams = info.get("teams") or []
    if len(teams) != 2:
        return None

    match_id = file_path.stem
    dates = [str(d) for d in info.get("dates") or []]
    innings_data = match.get("innings") or []
    first_team = next(iter(innings_data[0].values())).get("team") if innings_data else teams[0]
    if first_team not in teams:
        return None
    team_1, team_2 = first_team, teams[1] if teams[0] == first_team else teams[0]

    shared = {
        "match_date": dates[0] if dates else "", "venue": info.get("venue", ""),
        "competition": file_path.parent.name, "balls_per_over": int(info.get("balls_per_over", 6)),
    }
    people = (info.get("registry") or {}).get("people", {})

    deliveries, innings_rows, batting_order = [], [], []
    substitutes = {}
    for idx, inn in enumerate(innings_data, 1):
        body = next(iter(inn.values()))
        rows, totals = _parse_innings(body, match_id, idx, shared, people, substitutes)
        deliveries.extend(rows)
        batting_team = body.get("team")
        batting_order.append(batting_team)
        innings_rows.append({
            "match_id": match_id, "innings": idx, "batting_team": batting_team,
            "bowling_team": team_2 if batting_team == team_1 else team_1,
            "runs": totals["delivery_runs"] + totals["penalty_pre"] + totals["penalty_post"],
            **totals,
            "ended_by": _ended_by(totals, idx == len(innings_data)),
            # Known only from innings 3, so it is never True on an innings 1 or 2 row.
            "is_follow_on": idx >= 3 and len(batting_order) >= 3 and batting_order[2] == batting_order[1],
        })

    outcome = info.get("outcome") or {}
    result_class, win_type, win_margin = _result(outcome, team_1, team_2)
    if win_type == "awarded":
        exclude = "awarded"
    elif team_1 in COMPOSITE_TEAMS or team_2 in COMPOSITE_TEAMS:
        exclude = "composite_team"
    elif not deliveries:
        exclude = "no_deliveries"
    elif result_class in ("tie", "no_result", "unknown"):
        exclude = result_class
    else:
        exclude = ""

    players = info.get("players") or {}
    toss = info.get("toss") or {}
    match_row = {
        "match_id": match_id, "date": dates[0] if dates else "", "last_date": dates[-1] if dates else "",
        "n_dates": len(dates), "competition": file_path.parent.name,
        "team_1": team_1, "team_2": team_2,  # team_1 batted first
        "team_1_players": ",".join(players.get(team_1, [])), "team_2_players": ",".join(players.get(team_2, [])),
        # info.players is NOT a pre-match team sheet: it follows the actual batting order and
        # includes in-match replacements, slotted in wherever they batted.
        "team_1_subs": ",".join(sorted(substitutes.get(team_1, ()))), "team_2_subs": ",".join(sorted(substitutes.get(team_2, ()))),
        "winner": outcome.get("winner"), "result_class": result_class, "win_type": win_type,
        "win_margin": win_margin, "method": outcome.get("method", ""), "team_type": info.get("team_type", ""),
        "gender": info.get("gender", ""), "venue": info.get("venue", ""), "city": info.get("city", ""),
        "neutral_venue": bool(info.get("neutral_venue")),
        "toss_winner": toss.get("winner", ""), "toss_decision": toss.get("decision", ""),
        "n_innings": len(innings_data),
        "scheduled_days": 4 if match_id in FOUR_DAY_TEST_IDS else spec(FORMAT_TYPE)["scheduled_days"],
        "exclude_reason": exclude,
    }
    return deliveries, innings_rows, match_row


def _parse_chunk(paths: list):
    """Top-level for Windows spawn. Returns compact Arrow rows rather than millions of dicts."""
    deliveries, innings, matches = [], [], []
    for p in paths:
        parsed = _parse_test(Path(p))
        if parsed is None:
            continue
        deliveries.extend(parsed[0])
        innings.extend(parsed[1])
        matches.append(parsed[2])
    return pa.Table.from_pylist(deliveries, schema=_DELIVERY_SCHEMA), innings, matches


class TstLoader:
    """Loads the Test corpus. Caches are rebuilt if this file, the bowling-style table or the
    set of raw matches changes, so a newly imported Test can't be silently missed."""

    def __init__(self, raw_path: str = "data/raw", processed_path: str = "data/processed"):
        self.raw_dir = Path(raw_path) / FORMAT_TYPE
        self.processed = Path(processed_path)
        self.delivery_file = self.processed / f"{FORMAT_TYPE}_cricket_data.parquet"
        self.innings_file = self.processed / f"{FORMAT_TYPE}_innings.parquet"
        self.match_file = self.processed / f"{FORMAT_TYPE}_match_metadata.parquet"
        self.player_meta = self.processed / "player_meta.csv"

    @property
    def _cache_files(self):
        return (self.delivery_file, self.innings_file, self.match_file)

    @property
    def _sources(self):
        return [Path(__file__), self.player_meta]

    def _raw_paths(self) -> list:
        return sorted({p.stem: p for p in self.raw_dir.glob("**/*.yaml")}.values(), key=lambda p: p.stem)

    def _cache_is_current(self, paths: list) -> bool:
        if not all([CacheManager.is_cache_valid(f, self._sources) for f in self._cache_files]):
            return False
        cached = set(pd.read_parquet(self.match_file, columns=["match_id"])["match_id"].astype(str))
        return cached == {p.stem for p in paths}

    def _bowler_types(self) -> dict:
        if not self.player_meta.exists():
            return {}
        meta = pd.read_csv(self.player_meta, dtype=str, usecols=["cricsheet_id", "bowling_style"])
        meta = meta.dropna(subset=["cricsheet_id"]).drop_duplicates("cricsheet_id")
        return dict(zip(meta["cricsheet_id"], meta["bowling_style"].map(classify_bowling_style)))

    def load_summary(self):
        """Returns (innings, matches) without holding 1.7M deliveries in memory."""
        if self._cache_is_current(self._raw_paths()):
            return pd.read_parquet(self.innings_file), pd.read_parquet(self.match_file)
        _, innings, matches = self.load_all(force=True)
        return innings, matches

    def load_all(self, force: bool = False):
        """Returns (deliveries, innings, matches)."""
        paths = self._raw_paths()
        if not paths:
            raise FileNotFoundError(f"No Test YAMLs under {self.raw_dir}")
        if not force and self._cache_is_current(paths):
            print(f"Loading Test corpus from cache: {self.delivery_file}")
            return (pd.read_parquet(self.delivery_file), pd.read_parquet(self.innings_file),
                    pd.read_parquet(self.match_file))

        print(f"Parsing {len(paths)} Test YAMLs...")
        chunks = [[str(p) for p in paths[i:i + _CHUNK_SIZE]] for i in range(0, len(paths), _CHUNK_SIZE)]
        tables, innings, matches = [], [], []
        with ProcessPoolExecutor(max_workers=min(_MAX_WORKERS, os.cpu_count() or 2)) as pool:
            for table, inn, mat in pool.map(_parse_chunk, chunks):
                tables.append(table)
                innings.extend(inn)
                matches.extend(mat)

        deliveries = pa.concat_tables(tables).to_pandas(categories=_CATEGORY_COLUMNS)
        del tables
        types = self._bowler_types()
        ids = deliveries["bowler_id"].cat
        lookup = np.array([types.get(c, "unknown") for c in ids.categories] + ["unknown"])  # -1 = missing
        deliveries["bowler_type"] = pd.Categorical(lookup[ids.codes.to_numpy()])

        innings_df = pd.DataFrame(innings)
        matches_df = pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True)

        self.processed.mkdir(parents=True, exist_ok=True)
        for frame, target in zip((deliveries, innings_df, matches_df), self._cache_files):
            tmp = target.with_name(f"_rebuilding_{target.name}")
            frame.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, target)
            CacheManager.register_cache(target, self._sources)
        print(f"Saved {len(matches_df)} Tests, {len(innings_df)} innings, {len(deliveries):,} deliveries.")
        return deliveries, innings_df, matches_df
