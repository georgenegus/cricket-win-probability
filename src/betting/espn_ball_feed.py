"""
Ball-by-ball ESPN feed for the in-play blend book (markdowns/betting/inplay_blend_book_plan.md).

ESPN's play-by-play endpoint lists every delivery of a match (both innings) with the striker,
non-striker, bowler, runs, extras and dismissal, 25 deliveries a page in ball order. Unlike
ESPNCricInfoScraper.poll() (which only sees the running total), this lets a live chase be
rebuilt as Cricsheet-shaped delivery rows and replayed through the SAME StateBuilder the
Phase 5 backtest used (src/betting/inplay_model.py), so the live model sees the same 46
features the blend was fitted on.

The league id in the URL is not checked by ESPN (any value works, verified 2026-11-19), which
also lets the parity check (scripts/inplay_parity_check.py) fetch historical Cricsheet matches
by their Cricinfo id alone.

Every delivery's FIRST-SEEN wall-clock time is kept: that is when the model could have known
about the ball, and comparing it with when Betfair's price moved measures how far behind the
market the ESPN feed runs.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests

PBP_API = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/{league_id}/playbyplay?event={event_id}&page={page}"
PAGE_SIZE = 25
FULL_REFRESH_S = 120.0      # re-read every page this often (catches ESPN's corrections to past balls)
RETRIES = 3                 # ESPN intermittently answers {"code": 2503} instead of a page


def _key(item) -> Tuple[int, int]:
    return int(item.get("period") or 0), int(item.get("sequence") or 0)


def is_placeholder(item) -> bool:
    """A row ESPN has published but not filled in yet: no over position and no text. Seen in
    live chases (2026-11-21..28), where it reads as zero runs, balls and target; no finished
    feed had one. The same sequence number is filled in later."""
    return not float((item.get("over") or {}).get("actual") or 0) and not item.get("shortText")


class EspnBallFeed:
    """Incremental poller for one match's ESPN play-by-play.

    poll() re-reads only the last incomplete page and anything after it (a T20 is ~10
    pages), plus a full re-read every FULL_REFRESH_S. Returns the deliveries seen for the
    first time on this poll.
    """

    def __init__(self, event_id: str, league_id: str = "0", session: Optional[requests.Session] = None,
                 timeout: float = 10.0, clock: Callable[[], float] = time.time, sleep=time.sleep):
        self.event_id = str(event_id)
        self.league_id = str(league_id or "0")
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "Mozilla/5.0")
        self.timeout = timeout
        self.clock = clock
        self.sleep = sleep
        self.pages: Dict[int, list] = {}
        self.complete: set = set()
        self.first_seen: Dict[Tuple[int, int], float] = {}
        self._last_full = 0.0
        self.last_complete = False   # did the last poll read every page it needed?

    def _get(self, page: int) -> Optional[dict]:
        url = PBP_API.format(league_id=self.league_id, event_id=self.event_id, page=page)
        for attempt in range(RETRIES):
            try:
                r = self.session.get(url, timeout=self.timeout)
                if r.ok:
                    j = r.json()
                    if isinstance(j, dict) and "commentary" in j:
                        return j["commentary"]
            except (requests.RequestException, ValueError):
                pass
            self.sleep(0.5 * (attempt + 1))
        return None

    def poll(self) -> List[dict]:
        now = self.clock()
        if now - self._last_full >= FULL_REFRESH_S:
            self.complete.clear()
            self._last_full = now
        page = 1
        while page in self.complete:
            page += 1
        page_count = None
        self.last_complete = False
        while page_count is None or page <= page_count:
            c = self._get(page)
            if c is None:
                break                                   # keep what we have; next poll retries
            page_count = int(c.get("pageCount") or 0)
            items = c.get("items") or []
            self.pages[page] = items
            if len(items) >= int(c.get("pageSize") or PAGE_SIZE) and page < page_count \
                    and not any(map(is_placeholder, items)):
                self.complete.add(page)                 # a page with a placeholder is re-read
            if page_count == 0:
                break
            page += 1
        else:
            self.last_complete = True
        if page_count == 0:
            self.last_complete = True
        new = []
        for item in self.items():
            k = _key(item)
            if k not in self.first_seen:
                self.first_seen[k] = now
                new.append(item)
        return new

    def items(self) -> List[dict]:
        """Every filled-in delivery read so far, in ball order (placeholders are held back, so
        a ball counts as first seen when its data arrives)."""
        seen, out = set(), []
        for p in sorted(self.pages):
            for it in self.pages[p]:
                k = _key(it)
                if k not in seen and not is_placeholder(it):
                    seen.add(k)
                    out.append(it)
        return sorted(out, key=_key)


def fetch_all(event_id: str, league_id: str = "0", session=None, attempts: int = 8) -> List[dict]:
    """Every delivery of a (finished) match -- for the parity check. Re-polls until every
    page has been read (ESPN drops individual page requests now and then)."""
    feed = EspnBallFeed(event_id, league_id, session=session)
    for _ in range(attempts):
        feed.poll()
        if feed.last_complete:
            break
        time.sleep(1.0)
    return feed.items()


def _athlete(block) -> dict:
    return ((block or {}).get("athlete") or {})


def items_to_deliveries(items: List[dict], match_id: str, team_names: Dict[str, str],
                        id_map: Dict[str, Tuple[str, str]], competition: str, venue: str = "",
                        match_date: str = "", balls_per_over: int = 6) -> pd.DataFrame:
    """ESPN play-by-play items -> delivery rows in CricketDataLoader's schema.

    team_names: ESPN team display name -> the Cricsheet/Elo team name.
    id_map: Cricinfo athlete id -> (Cricsheet unique_name, Cricsheet registry id). Players
        without a mapping keep their ESPN name and an empty id (rated a neutral 1500 by
        StateBuilder, exactly as an unknown player is in the historical data).
    Only innings 1 and 2 are kept (super overs are not modelled).
    """
    items = sorted([i for i in items if int(i.get("period") or 0) in (1, 2)], key=_key)
    rows = []
    ball_in_over: Dict[Tuple[int, int], int] = {}
    for n, it in enumerate(items):
        inn = int(it["period"])
        over = int((it.get("over") or {}).get("number") or 1) - 1
        bk = (inn, over)
        ball_in_over[bk] = ball_in_over.get(bk, 0) + 1
        ib = it.get("innings") or {}
        wides, noballs = int(ib.get("wides") or 0), int(ib.get("noBalls") or 0)
        byes, legbyes = int(ib.get("byes") or 0), int(ib.get("legByes") or 0)
        total = int(it.get("scoreValue") or 0)
        off_bat = 0 if wides else max(total - noballs - byes - legbyes, 0)

        bat, bowl = _athlete(it.get("batsman")), _athlete(it.get("bowler"))
        other = _athlete(it.get("otherBatsman"))
        if not other.get("id"):
            other = _partner_from_later(items, n, inn, str(bat.get("id") or ""))

        def resolve(a):
            aid = str(a.get("id") or "")
            if aid and aid in id_map:
                return id_map[aid]
            return a.get("name") or a.get("displayName") or "", ""

        b_name, b_id = resolve(bat)
        ns_name, ns_id = resolve(other)
        bw_name, bw_id = resolve(bowl)
        espn_team = ((it.get("batsman") or {}).get("team") or {}).get("displayName") or \
            (it.get("team") or {}).get("displayName") or ""
        target = int(ib.get("target") or 0)
        limit = float((it.get("over") or {}).get("limit") or 0) or (int(ib.get("ballLimit") or 0) / balls_per_over)
        rows.append({
            "match_id": str(match_id), "innings": inn,
            "batting_team": team_names.get(espn_team, espn_team),
            "over": over, "ball": ball_in_over[bk],
            "runs_off_bat": off_bat, "extras": total - off_bat, "total_runs": total,
            "wicket": int(bool((it.get("dismissal") or {}).get("dismissal"))),
            "batter": b_name, "bowler": bw_name, "non_striker": ns_name,
            "batter_id": b_id, "bowler_id": bw_id, "non_striker_id": ns_id,
            "is_wide": int(wides > 0), "is_noball": int(noballs > 0),
            "match_date": match_date, "venue": venue, "competition": competition,
            "target_runs": float(target) if inn == 2 and target else float("nan"),
            "target_overs": float(limit) if inn == 2 and limit else float("nan"), "balls_per_over": balls_per_over,
            "espn_sequence": int(it.get("sequence") or 0),
            "espn_cum_runs": int(ib.get("runs") or 0), "espn_cum_wickets": int(ib.get("wickets") or 0),
            "espn_cum_balls": int(ib.get("balls") or 0),
        })
    return pd.DataFrame(rows)


def _partner_from_later(items, n, inn, striker_id) -> dict:
    """ESPN leaves otherBatsman empty on an innings' first ball(s): the non-striker is
    whoever partners the striker on the next ball that names both."""
    for it in items[n + 1:n + 13]:
        if int(it.get("period") or 0) != inn:
            break
        a, b = _athlete(it.get("batsman")), _athlete(it.get("otherBatsman"))
        ids = {str(a.get("id") or ""), str(b.get("id") or "")}
        if striker_id in ids and b.get("id"):
            return b if str(a.get("id")) == striker_id else a
    return {}


RUN_TOLERANCE = 2      # ESPN's running total sometimes differs from its own balls by a run
WICKET_TOLERANCE = 1   # ...and its running wicket count by one (rows matched Cricsheet in those cases)


def check_scoreboard(deliv: pd.DataFrame) -> Optional[str]:
    """Missing-data check: the rows' legal-ball count must equal ESPN's own running ball
    count exactly (a missed page drops ~25 balls), and runs / wickets must agree within a
    small tolerance. The parity check (scripts/inplay_parity_check.py) found ESPN's running
    wicket total off by one in ~25% of matches whose balls matched Cricsheet exactly, so it
    can't be held to equality. Returns a reason string on failure, else None."""
    if deliv.empty:
        return None
    for inn, g in deliv.groupby("innings"):
        legal = int(((g["is_wide"] == 0) & (g["is_noball"] == 0)).sum())
        if "espn_cum_balls" in g and int(g["espn_cum_balls"].iloc[-1]) and legal != int(g["espn_cum_balls"].iloc[-1]):
            return f"innings {inn}: {legal} legal balls in the rows, ESPN says {int(g['espn_cum_balls'].iloc[-1])}"
        if abs(int(g["total_runs"].sum()) - int(g["espn_cum_runs"].iloc[-1])) > RUN_TOLERANCE:
            return f"innings {inn}: rows sum to {int(g['total_runs'].sum())} runs, ESPN says {int(g['espn_cum_runs'].iloc[-1])}"
        if abs(int(g["wicket"].sum()) - int(g["espn_cum_wickets"].iloc[-1])) > WICKET_TOLERANCE:
            return f"innings {inn}: rows have {int(g['wicket'].sum())} wickets, ESPN says {int(g['espn_cum_wickets'].iloc[-1])}"
    return None
