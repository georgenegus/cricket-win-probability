"""
Read-only live Test tracking from ESPN's summary feed (test_match_win_predictor_plan.md, Phase 11).

Nothing here prices a market, places a bet or touches data/betting. Two parts:

  parse_test_summary(data)  pure: ESPN's summary JSON -> innings totals, the current state, day and
                            session, and who is at the crease. Checked against real payloads
                            (tests/fixtures/tst_live_*.json).
  TstTimeLog                appends each new live state to data/live/tst_time_log.db with ESPN's day and
                            session next to the overs-based time proxy the model uses. The model never
                            sees ESPN's day: this builds the data a later retrain would need to replace
                            the proxy.

ESPN's Test layout (verified 2026-11-25): every competitor has one linescore per MATCH innings
(`period` 1 to 4). The side batting in a period has isBatting true; the other side's entry for that
period carries zero runs. Close-of-play notes give the innings score and overs at the end of each day.
"""
import html
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.data_processing.format_spec import spec

LOG_PATH = Path("data/live/tst_time_log.db")
BALLS_PER_OVER = 6
_DAY = re.compile(r"day\s+(\d+)", re.IGNORECASE)
_ORDINAL = re.compile(r"(\d)(?:st|nd|rd|th)\s+innings", re.IGNORECASE)
_CLOSE_OVERS = re.compile(r"([\d]+(?:\.[0-5])?)\s*ov\b")


def overs_to_balls(overs) -> int:
    """ESPN writes overs as overs.balls (33.3 = 33 overs and 3 balls)."""
    whole, _, part = f"{float(overs or 0):.1f}".partition(".")
    return int(whole) * BALLS_PER_OVER + min(int(part or 0), BALLS_PER_OVER - 1)


def _person(block) -> dict:
    a = (block or {}).get("athlete") or {}
    return {"id": str(a.get("id") or ""), "name": a.get("displayName") or a.get("name") or ""}


def parse_test_summary(data: dict) -> dict:
    """Parses one ESPN summary payload for a Test. Raises ValueError when it can't be read safely."""
    header = data.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    status = comp.get("status") or {}
    status_type = status.get("type") or {}
    competitors = comp.get("competitors") or []
    if len(competitors) != 2:
        raise ValueError("Expected two competitors")

    teams, by_period = [], {}
    for c in competitors:
        team = c.get("team") or {}
        name = team.get("displayName", "")
        teams.append({"id": str(team.get("id", "")), "name": name, "winner": str(c.get("winner")).lower() == "true"})
        for ls in c.get("linescores") or []:
            if ls.get("isBatting"):
                by_period[int(ls["period"])] = (name, ls)
    names = [t["name"] for t in teams]

    innings = []
    for period in sorted(by_period):
        team, ls = by_period[period]
        wickets = int(ls.get("wickets") or 0)
        ended = str(ls.get("description") or "").lower()
        innings.append({"innings": period, "team": team, "runs": int(ls.get("runs") or 0), "wickets": wickets,
                        "balls": overs_to_balls(ls.get("overs")), "declared": "declared" in ended,
                        "all_out": wickets >= 10 or "all out" in ended, "follow_on": bool(int(ls.get("followOn") or 0))})
    if innings and [x["innings"] for x in innings] != list(range(1, len(innings) + 1)):
        raise ValueError("Innings numbers are not consecutive (a forfeit, or a payload we don't understand)")

    notes = data.get("notes") or []
    note_text = {n.get("type"): n.get("text", "") for n in notes if n.get("type") in ("matchdays", "toss", "hoursofplay")}
    m = re.search(r"\((\d)-day", note_text.get("matchdays", ""))
    scheduled_days = int(m.group(1)) if m else 5

    commentaries = list((comp.get("commentaries") or {}).values())
    latest = max(commentaries, key=lambda x: x.get("sequence", 0), default={})
    latest_innings = latest.get("innings") or {}
    day_match = _DAY.search(str(status.get("session") or ""))
    day = int(day_match.group(1)) if day_match else (int(latest_innings.get("day") or 0) or None)

    current = innings[-1] if innings else None
    batters, bowler = [], None
    # Only trust the latest ball's names while it belongs to the innings in progress.
    if current and latest_innings.get("number") == current["innings"] and not (current["all_out"] or current["declared"]):
        dismissed = bool((latest.get("dismissal") or {}).get("dismissal"))
        out_id = str(((latest.get("dismissal") or {}).get("batsman") or {}).get("athlete", {}).get("id") or "")
        for key in ("batsman", "otherBatsman"):
            p = _person(latest.get(key))
            if p["id"] and not (dismissed and p["id"] == out_id):
                batters.append(p)
        bowler = _person(latest.get("bowler")) if latest.get("bowler") else None

    close = []
    for n in notes:
        if n.get("type") == "closeofplay":
            close.append({"day": int(n.get("dayNumber") or 0), "text": n.get("text", "")})

    venue = (data.get("gameInfo") or {}).get("venue") or {}
    toss = note_text.get("toss", "")
    return {
        "event_id": str(header.get("id", "")), "state": status_type.get("state", ""), "status": html.unescape(status.get("summary", "") or ""),
        "session": status_type.get("description", ""), "day": day, "local_time": status.get("presentLocalTime", ""),
        "scheduled_days": scheduled_days, "toss": toss.replace(" ,", ","), "hours_of_play": note_text.get("hoursofplay", ""),
        "venue": venue.get("fullName", ""), "venue_country": (venue.get("address") or {}).get("country", ""),
        "teams": teams, "team_names": names, "innings": innings, "current": current,
        "batters": batters, "bowler": bowler, "ball_timestamp_ms": int(latest.get("bbbTimestamp") or 0) or None,
        "close_of_play": close,
    }


def overs_bowled_today(parsed: dict):
    """Overs bowled so far on ESPN's current day, from the previous day's close-of-play note.
    None when the day or the note isn't available; never fed to the model."""
    day, innings = parsed.get("day"), parsed.get("innings") or []
    if not day or not innings:
        return None
    total = sum(x["balls"] for x in innings)
    if day == 1:
        return total / BALLS_PER_OVER
    for note in parsed.get("close_of_play", []):
        if note["day"] != day - 1:
            continue
        nth, overs = _ORDINAL.search(note["text"]), _CLOSE_OVERS.findall(note["text"])
        team = next((t for t in parsed["team_names"] if t and t in note["text"]), None)
        if not (nth and overs and team):
            return None
        own = [x for x in innings if x["team"] == team]
        if len(own) < int(nth.group(1)):
            return None
        at_close = own[int(nth.group(1)) - 1]["innings"]
        before = sum(x["balls"] for x in innings if x["innings"] < at_close)
        return max(total - before - overs_to_balls(overs[-1]), 0) / BALLS_PER_OVER
    return None


class TstTimeLog:
    """One row per distinct live state: ESPN's true time beside the model's proxy."""

    COLUMNS = ("logged_utc", "event_id", "team_1", "team_2", "innings", "balls", "runs", "wickets", "day", "session", "local_time",
               "status", "ball_timestamp_ms", "overs_bowled_today", "overs_left_today", "scheduled_days", "proxy_overs_elapsed",
               "proxy_overs_left", "p_team_1", "p_draw", "p_team_2", "innings_json", "close_of_play_json")

    def __init__(self, path: Path = LOG_PATH):
        self.path = Path(path)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=10)
        con.execute(f"CREATE TABLE IF NOT EXISTS states ({', '.join(self.COLUMNS)}, "
                    "UNIQUE (event_id, innings, balls, runs, wickets, day, session))")
        return con

    def record(self, parsed: dict, proxy: dict = None, probs: dict = None) -> bool:
        """Stores the state if it is live and new. Returns True when a row was added."""
        current = parsed.get("current")
        if parsed.get("state") != "in" or not current:
            return False
        per_day = 98.0 if parsed["scheduled_days"] == 4 else float(spec("tst")["overs_per_day"])
        today = overs_bowled_today(parsed)
        proxy, probs = proxy or {}, probs or {}
        row = (datetime.now(timezone.utc).isoformat(timespec="seconds"), parsed["event_id"], parsed["team_names"][0], parsed["team_names"][1],
               current["innings"], current["balls"], current["runs"], current["wickets"], parsed.get("day") or 0, parsed.get("session") or "",
               parsed.get("local_time"), parsed.get("status"), parsed.get("ball_timestamp_ms"), today,
               None if today is None else max(per_day - today, 0.0), parsed["scheduled_days"], proxy.get("overs_elapsed"), proxy.get("overs_left"),
               probs.get("p_team_1"), probs.get("p_draw"), probs.get("p_team_2"), json.dumps(parsed["innings"]), json.dumps(parsed["close_of_play"]))
        with closing(self._connect()) as con, con:
            cur = con.execute(f"INSERT OR IGNORE INTO states ({', '.join(self.COLUMNS)}) VALUES ({', '.join('?' * len(self.COLUMNS))})", row)
            return cur.rowcount == 1
