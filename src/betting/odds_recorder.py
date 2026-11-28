"""
Pre-game odds recorder (markdowns/betting/pre_game_odds_tracking_plan.md).

Polls every cricket MATCH_ODDS market on Betfair starting in the next 48h once a minute and
stores, per market, the Betfair best back/lay/last-traded prices alongside this project's own
pre-match model probability. Two uses:

  1. The Live Games tab plots both sides' odds (Betfair vs model) over the 48h before a game.
  2. The final pre-off snapshot of each market is its CLOSING line; together with the result
     (captured here once Betfair settles the market) that is the data for comparing the
     model's closing odds against Betfair's over time (scripts/closing_line_report.py).

Recording only -- this never logs or places a bet. Paper bets still come from
src/betting/scanner.py on its own schedule.

Storage is SQLite (data/betting/odds_history.db, WAL mode so the Flask app can read while the
recorder writes). A snapshot row is written only when a market's prices/status change, plus a
heartbeat every HEARTBEAT_MINUTES, so a quiet market costs a few rows an hour rather than
1,440 a day. Prices in a row hold until the next row (a step series); markets.last_open_ts is
the last minute the market was seen open and pre-off, i.e. when its closing line was taken.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

from src.data_processing.format_spec import (
    ACTIVE_FORMATS,
    classify_betfair_market,
    strip_betfair_gender_suffix,
)

DEFAULT_DB_PATH = Path("data/betting/odds_history.db")

HOURS_AHEAD = 48
# Markets are kept in the catalogue query for this long after their scheduled start, because
# cricket markets often turn in-play late (rain, delayed toss). in_play_only=False already
# drops them the moment they do go in-play, so this only widens the window for delays.
HOURS_BEHIND = 12
HEARTBEAT_MINUTES = 15
# Betfair caps a listMarketBook request at 200 "weight points"; EX_BEST_OFFERS costs 5 per
# market, so 40 markets is the most one priced call can carry.
BOOK_CHUNK = 40
RESULT_CHECK_MINUTES = 15
RESULT_CHECK_AFTER_HOURS = 3   # don't ask for a result until the game has plausibly finished
RESULT_GIVE_UP_DAYS = 7        # Betfair purges closed books eventually; stop asking after this
NAME_MATCH_THRESHOLD = 0.6
# A market not seen open & pre-off for this long has gone in-play / closed, so its last
# pre-off snapshot is final. (Polling is 1/min; 10 min tolerates a brief recorder hiccup.)
CLOSED_AFTER_MINUTES = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    market_id           TEXT PRIMARY KEY,
    event_id            TEXT,
    event_name          TEXT,
    competition         TEXT,
    format              TEXT,
    market_start        TEXT,      -- ISO-8601 UTC, Betfair's scheduled start
    runner_a_id         INTEGER,
    runner_a_name       TEXT,
    runner_b_id         INTEGER,
    runner_b_name       TEXT,
    team_a              TEXT,      -- matched Elo name, NULL if unmatched (model not priced)
    team_b              TEXT,
    venue               TEXT,
    first_seen_ts       TEXT,
    last_open_ts        TEXT,      -- last minute seen OPEN and pre-off -> closing-line time
    result_status       TEXT,      -- NULL (pending) | 'settled' | 'void' | 'unknown'
    winner_selection_id INTEGER,
    result_checked_ts   TEXT
);
CREATE TABLE IF NOT EXISTS snapshots (
    market_id     TEXT NOT NULL,
    ts            TEXT NOT NULL,
    status        TEXT,
    total_matched REAL,
    a_back REAL, a_lay REAL, a_ltp REAL,
    b_back REAL, b_lay REAL, b_ltp REAL,
    model_prob_a  REAL
);
CREATE INDEX IF NOT EXISTS ix_snapshots_market_ts ON snapshots (market_id, ts);
-- Predicted XIs before team news (src/features/predicted_xi.py, written by the team-news
-- scanner every ~10 min per eligible fixture). xi_a / xi_b are JSON lists of
-- {"name", "key", "share"}; model_prob_a is the model priced with those XIs.
CREATE TABLE IF NOT EXISTS predicted_xi (
    market_id     TEXT NOT NULL,
    ts            TEXT NOT NULL,
    source_a      TEXT,
    source_b      TEXT,
    xi_a          TEXT,
    xi_b          TEXT,
    confidence_a  REAL,
    confidence_b  REAL,
    model_prob_a  REAL
);
CREATE INDEX IF NOT EXISTS ix_predicted_xi_market_ts ON predicted_xi (market_id, ts);
CREATE INDEX IF NOT EXISTS ix_markets_start ON markets (market_start);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


# --------------------------------------------------
# Prices -> probabilities
# --------------------------------------------------
def runner_implied_prob(back: Optional[float], lay: Optional[float], ltp: Optional[float]) -> Optional[float]:
    """One runner's market-implied probability: the midpoint of the best back and lay
    (in probability space, not odds space -- the odds-space midpoint is biased toward the
    longer price). Falls back to whichever side exists, then the last traded price."""
    ps = [1.0 / p for p in (back, lay) if p and p > 1.0]
    if ps:
        return sum(ps) / len(ps)
    if ltp and ltp > 1.0:
        return 1.0 / ltp
    return None


def fair_prob_a(row) -> Optional[float]:
    """Market probability for runner A with the two runners normalised to sum to 1."""
    pa = runner_implied_prob(row["a_back"], row["a_lay"], row["a_ltp"])
    pb = runner_implied_prob(row["b_back"], row["b_lay"], row["b_ltp"])
    if pa is None or pb is None or pa + pb <= 0:
        return None
    return pa / (pa + pb)


# --------------------------------------------------
# Team-name matching (shared by the recorder and the ESPN -> Betfair fixture lookup)
# --------------------------------------------------
def _norm_name(name: str) -> str:
    n = strip_betfair_gender_suffix(str(name or "")).lower()
    n = n.replace("(women)", "").replace("(men)", "").replace("&", "and")
    return " ".join(n.split())


def name_similarity(a: str, b: str) -> float:
    """Same scoring as app.match_team_name: exact 1.0, substring >=0.85, else difflib ratio."""
    a, b = _norm_name(a), _norm_name(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return max(0.85, len(min(a, b, key=len)) / len(max(a, b, key=len)))
    return SequenceMatcher(None, a, b).ratio()


# Second-string sides Betfair lists under the senior name plus a qualifier ("West Indies A",
# "England Lions"). The substring rule would otherwise match them to the senior team's Elo and
# price an A-team game as a full international, so a qualifier must appear in the Elo name too.
_SQUAD_QUALIFIER_RE = re.compile(
    r"\b(a|lions|wolves|emerging|xi|u-?19s?|under[- ]?19s?|u-?23|academy|development|select|invitation(al)? xi)\b"
)


def _qualifiers(name: str) -> set:
    return {m.group(0) for m in _SQUAD_QUALIFIER_RE.finditer(_norm_name(name))}


def best_team_match(name: str, candidates: Iterable[str]) -> Optional[str]:
    best, best_score = None, 0.0
    wanted = _qualifiers(name)
    for team in candidates:
        if _qualifiers(team) != wanted:
            continue
        s = name_similarity(name, team)
        if s > best_score:
            best, best_score = team, s
            if s == 1.0:
                break
    return best if best_score >= NAME_MATCH_THRESHOLD else None


# --------------------------------------------------
# Storage
# --------------------------------------------------
class OddsStore:
    """SQLite-backed odds history. The recorder opens it read-write; the Flask app opens a
    fresh read-only connection per request (read_only=True)."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, read_only: bool = False):
        self.db_path = Path(db_path)
        if read_only:
            if not self.db_path.exists():
                raise FileNotFoundError(self.db_path)
            self.conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True, timeout=10)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path, timeout=30)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
        self.conn.row_factory = sqlite3.Row

    def close(self):
        self.conn.close()

    # ---- writer side ----
    def last_snapshot(self, market_id: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM snapshots WHERE market_id=? ORDER BY ts DESC LIMIT 1", (market_id,)
        ).fetchone()

    def known_market_ids(self) -> set:
        return {r[0] for r in self.conn.execute("SELECT market_id FROM markets")}

    # ---- reader side ----
    def find_market(self, team_a: str, team_b: str, format_type: str,
                    start_time: Optional[str] = None) -> Optional[dict]:
        """Finds the recorded Betfair market for an ESPN fixture.

        Candidates must share the fixture's gender (women's fixtures never resolve to a men's
        market, or vice versa) and start within 12h of the ESPN start time (or, with no start
        time, within the next/last day or so). Both team names must clear the fuzzy-match
        threshold in one orientation; the best-scoring candidate wins, with an exact format
        match as tie-break. Returns the market row plus `swapped` -- True when ESPN's team_a
        is Betfair's runner B.
        """
        is_women = str(format_type or "").endswith("w")
        if start_time:
            centre = _parse_iso(start_time)
            lo, hi = centre - timedelta(hours=12), centre + timedelta(hours=12)
        else:
            now = _utc_now()
            lo, hi = now - timedelta(hours=24), now + timedelta(hours=72)
        rows = self.conn.execute(
            "SELECT * FROM markets WHERE market_start BETWEEN ? AND ?", (_iso(lo), _iso(hi))
        ).fetchall()

        best, best_key = None, None
        for r in rows:
            if str(r["format"]).endswith("w") != is_women:
                continue
            straight = min(name_similarity(team_a, r["runner_a_name"]), name_similarity(team_b, r["runner_b_name"]))
            crossed = min(name_similarity(team_a, r["runner_b_name"]), name_similarity(team_b, r["runner_a_name"]))
            score, swapped = (straight, False) if straight >= crossed else (crossed, True)
            if score < NAME_MATCH_THRESHOLD:
                continue
            key = (score, r["format"] == format_type)
            if best_key is None or key > best_key:
                best, best_key = (dict(r), swapped), key
        if best is None:
            return None
        market, swapped = best
        market["swapped"] = swapped
        return market

    def history(self, market_id: str, hours: float = HOURS_AHEAD) -> list[dict]:
        """Snapshot rows for the `hours` before the market's scheduled start (or up to the
        close, if it went off late), oldest first."""
        m = self.conn.execute("SELECT * FROM markets WHERE market_id=?", (market_id,)).fetchone()
        if m is None:
            return []
        start = _parse_iso(m["market_start"])
        rows = self.conn.execute(
            "SELECT * FROM snapshots WHERE market_id=? AND ts >= ? ORDER BY ts",
            (market_id, _iso(start - timedelta(hours=hours))),
        ).fetchall()
        return [dict(r) for r in rows]

    def closing_lines(self) -> list[dict]:
        """One row per market that has CLOSED (not seen open pre-off for CLOSED_AFTER_MINUTES):
        the last snapshot at/before last_open_ts. Includes the result where known. Opening
        line = first snapshot within 48h of the start, for line-movement analysis.

        close_lead_min = minutes between the closing snapshot and the scheduled start
        (negative = the game went off late). A large value means the recorder was not running
        in the run-up to the start, so the "close" is stale -- callers should filter on it."""
        out = []
        cutoff = _iso(_utc_now() - timedelta(minutes=CLOSED_AFTER_MINUTES))
        markets = self.conn.execute(
            "SELECT * FROM markets WHERE last_open_ts IS NOT NULL AND last_open_ts < ? ORDER BY market_start",
            (cutoff,),
        ).fetchall()
        for m in markets:
            close = self.conn.execute(
                "SELECT * FROM snapshots WHERE market_id=? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                (m["market_id"], m["last_open_ts"]),
            ).fetchone()
            if close is None:
                continue
            start = _parse_iso(m["market_start"])
            opening = self.conn.execute(
                "SELECT * FROM snapshots WHERE market_id=? AND ts >= ? ORDER BY ts LIMIT 1",
                (m["market_id"], _iso(start - timedelta(hours=HOURS_AHEAD))),
            ).fetchone()
            winner_a = None
            if m["result_status"] == "settled" and m["winner_selection_id"] is not None:
                winner_a = 1 if int(m["winner_selection_id"]) == int(m["runner_a_id"]) else 0
            out.append({
                **dict(m),
                "close_ts": m["last_open_ts"],
                "close_lead_min": round((start - _parse_iso(m["last_open_ts"])).total_seconds() / 60, 1),
                "close_market_prob_a": fair_prob_a(close),
                "close_model_prob_a": close["model_prob_a"],
                "close_total_matched": close["total_matched"],
                "close_a_back": close["a_back"], "close_a_lay": close["a_lay"],
                "close_b_back": close["b_back"], "close_b_lay": close["b_lay"],
                "open_ts": opening["ts"] if opening is not None else None,
                "open_market_prob_a": fair_prob_a(opening) if opening is not None else None,
                "a_won": winner_a,
            })
        return out


# --------------------------------------------------
# Recorder
# --------------------------------------------------
class OddsRecorder:
    """Takes one batched snapshot of every in-window cricket MATCH_ODDS market per call to
    snapshot_once(): 1 listMarketCatalogue + ceil(N/40) listMarketBook requests, regardless of
    how many fixtures are listed (the value scanner's per-event loop costs ~3N)."""

    def __init__(self, betfair, store: OddsStore, processed_dir: str = "data/processed", log=print):
        self.betfair = betfair
        self.store = store
        self.processed_dir = Path(processed_dir)
        self.log = log
        self.predictor = None
        self._model_mtimes = None
        self._pending_reload_since = None
        self._venue_resolver = None
        # market_id -> (team_a, team_b, venue, model_prob_a). Pre-match model probability
        # depends only on team Elo + venue, which only change when the model files do, so it
        # is computed once per market per loaded predictor rather than every minute.
        self._model_cache: dict = {}
        self._last_result_check = 0.0

    # ---- model lifecycle ----
    def _watched_files(self) -> list[Path]:
        files = []
        for fmt in ACTIVE_FORMATS:
            files.append(self.processed_dir / f"{fmt}_xgb_models.pkl")
            files.append(self.processed_dir / f"{fmt}_elo_ratings.parquet")
        return files

    def _current_mtimes(self) -> tuple:
        return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in self._watched_files())

    def ensure_predictor(self):
        """Loads the predictor on first use; reloads it after a retrain/import rewrites any
        watched model or Elo file -- but only once those files have been quiet for 10 minutes,
        so a reload never lands mid-retrain with a new Elo file and an old model."""
        mtimes = self._current_mtimes()
        if self.predictor is None:
            self._load_predictor(mtimes)
            return
        if mtimes == self._model_mtimes:
            self._pending_reload_since = None
            return
        if time.time() - max(mtimes) < 600:
            if self._pending_reload_since is None:
                self.log("Model/Elo files changed -- waiting for them to settle before reloading.")
                self._pending_reload_since = time.time()
            return
        self.log("Model/Elo files changed -- reloading predictor.")
        self.predictor = None  # free the old one first (7.7GB machine)
        self._load_predictor(mtimes)

    def _load_predictor(self, mtimes):
        from src.betting.pre_match_predictor import PreMatchPredictor
        from src.features.venue_history_resolver import VenueHistoryResolver
        self.predictor = PreMatchPredictor(processed_dir=str(self.processed_dir))
        self._venue_resolver = VenueHistoryResolver(processed_dir=str(self.processed_dir))
        self._model_mtimes = mtimes
        self._pending_reload_since = None
        self._model_cache = {}

    def _elo_pool(self, fmt: str) -> set:
        p = self.predictor
        return set({
            "t20": p.t20_elos, "od": p.od_elos, "hnd": p.hnd_elos,
            "t20w": p.t20w_elos, "odw": p.odw_elos, "hndw": p.hndw_elos,
        }[fmt].keys())

    def _model_for(self, market_id, fmt, runner_a, runner_b, betfair_venue):
        if market_id in self._model_cache:
            return self._model_cache[market_id]
        # Match against THIS format's own Elo pool only -- never a men's+women's union.
        pool = self._elo_pool(fmt)
        team_a, team_b = best_team_match(runner_a, pool), best_team_match(runner_b, pool)
        venue, prob = None, None
        if team_a and team_b and team_a != team_b:
            if betfair_venue and str(betfair_venue).strip().upper() not in ("N/A", "NONE", "UNKNOWN", ""):
                venue = betfair_venue
            else:
                try:
                    venue, _, _ = self._venue_resolver.resolve_from_history(team_a=team_a, team_b=team_b, format_type=fmt)
                except Exception as e:  # venue is a refinement; the baseline still prices
                    self.log(f"  venue resolution failed for {team_a} v {team_b}: {e}")
            prob = float(self.predictor.predict(team_a, team_b, venue=venue, format_type=fmt)["prob_a"])
        self._model_cache[market_id] = (team_a, team_b, venue, prob)
        return self._model_cache[market_id]

    # ---- one poll ----
    def snapshot_once(self) -> dict:
        from betfairlightweight.filters import market_filter

        self.ensure_predictor()
        self.betfair._ensure_login()
        now = _utc_now()
        ts = _iso(now)
        catalogues = self.betfair.trading.betting.list_market_catalogue(
            filter=market_filter(
                event_type_ids=["4"],
                market_type_codes=["MATCH_ODDS"],
                in_play_only=False,  # i.e. NOT currently in play
                market_start_time={
                    "from": _iso(now - timedelta(hours=HOURS_BEHIND)),
                    "to": _iso(now + timedelta(hours=HOURS_AHEAD)),
                },
            ),
            max_results=500,
            market_projection=["RUNNER_METADATA", "EVENT", "COMPETITION", "MARKET_START_TIME"],
        )

        tracked = {}
        for cat in catalogues:
            runners = sorted(cat.runners, key=lambda r: getattr(r, "sort_priority", 0) or 0)
            names = [r.runner_name for r in runners]
            comp = cat.competition.name if getattr(cat, "competition", None) else ""
            event_name = cat.event.name if getattr(cat, "event", None) else ""
            fmt = classify_betfair_market(event_name, comp, names)
            if fmt is None or fmt not in ACTIVE_FORMATS:
                continue
            tracked[cat.market_id] = (cat, runners, comp, event_name, fmt)

        books = []
        ids = list(tracked)
        for i in range(0, len(ids), BOOK_CHUNK):
            books.extend(self.betfair.trading.betting.list_market_book(
                market_ids=ids[i:i + BOOK_CHUNK],
                price_projection={"priceData": ["EX_BEST_OFFERS"]},
            ))

        known = self.store.known_market_ids()
        written = 0
        priced = 0
        cur = self.store.conn.cursor()
        for book in books:
            if book.market_id not in tracked or getattr(book, "inplay", False):
                continue
            status = str(getattr(book, "status", ""))
            if status not in ("OPEN", "SUSPENDED"):
                continue
            cat, runners, comp, event_name, fmt = tracked[book.market_id]
            ra, rb = runners[0], runners[1]
            by_sel = {r.selection_id: r for r in book.runners}
            pa, pb = by_sel.get(ra.selection_id), by_sel.get(rb.selection_id)
            if pa is None or pb is None:
                continue
            venue_bf = getattr(cat.event, "venue", None) if getattr(cat, "event", None) else None
            team_a, team_b, venue, model_prob = self._model_for(
                book.market_id, fmt, ra.runner_name, rb.runner_name, venue_bf)
            priced += model_prob is not None

            if book.market_id not in known:
                cur.execute(
                    "INSERT INTO markets (market_id, event_id, event_name, competition, format, market_start,"
                    " runner_a_id, runner_a_name, runner_b_id, runner_b_name, team_a, team_b, venue, first_seen_ts)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (book.market_id, str(cat.event.id), event_name, comp, fmt, _iso(cat.market_start_time),
                     ra.selection_id, ra.runner_name, rb.selection_id, rb.runner_name,
                     team_a, team_b, venue, ts),
                )
            else:
                # Start time can be moved (rain, rescheduling); keep the latest, and refresh
                # the matched names in case a reload changed them.
                cur.execute(
                    "UPDATE markets SET market_start=?, team_a=?, team_b=?, venue=? WHERE market_id=?",
                    (_iso(cat.market_start_time), team_a, team_b, venue, book.market_id),
                )
            if status == "OPEN":
                cur.execute("UPDATE markets SET last_open_ts=? WHERE market_id=?", (ts, book.market_id))

            row = {
                "status": status,
                "total_matched": float(getattr(book, "total_matched", 0.0) or 0.0),
                "a_back": _best(pa, "available_to_back"), "a_lay": _best(pa, "available_to_lay"),
                "a_ltp": getattr(pa, "last_price_traded", None),
                "b_back": _best(pb, "available_to_back"), "b_lay": _best(pb, "available_to_lay"),
                "b_ltp": getattr(pb, "last_price_traded", None),
                "model_prob_a": model_prob,
            }
            if self._should_write(book.market_id, row, now):
                cur.execute(
                    "INSERT INTO snapshots (market_id, ts, status, total_matched, a_back, a_lay, a_ltp,"
                    " b_back, b_lay, b_ltp, model_prob_a) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (book.market_id, ts, row["status"], row["total_matched"], row["a_back"], row["a_lay"],
                     row["a_ltp"], row["b_back"], row["b_lay"], row["b_ltp"], row["model_prob_a"]),
                )
                written += 1
        self.store.conn.commit()

        if time.time() - self._last_result_check > RESULT_CHECK_MINUTES * 60:
            self.update_results()
            self._last_result_check = time.time()

        return {"markets": len(books), "tracked": len(tracked), "priced": priced, "rows_written": written}

    def _should_write(self, market_id, row, now) -> bool:
        last = self.store.last_snapshot(market_id)
        if last is None:
            return True
        if now - _parse_iso(last["ts"]) >= timedelta(minutes=HEARTBEAT_MINUTES):
            return True
        keys = ("status", "a_back", "a_lay", "b_back", "b_lay", "model_prob_a")
        return any(last[k] != row[k] for k in keys)

    # ---- results ----
    def update_results(self):
        """Records the winner of each recorded market once Betfair settles it, for scoring
        closing lines. Reads the market BOOK, which outlives the catalogue entry."""
        now = _utc_now()
        rows = self.store.conn.execute(
            "SELECT market_id, market_start, runner_a_id, runner_b_id FROM markets"
            " WHERE result_status IS NULL AND market_start < ?",
            (_iso(now - timedelta(hours=RESULT_CHECK_AFTER_HOURS)),),
        ).fetchall()
        if not rows:
            return
        by_id = {r["market_id"]: r for r in rows}
        seen = set()
        ids = list(by_id)
        for i in range(0, len(ids), BOOK_CHUNK):
            for book in self.betfair.trading.betting.list_market_book(market_ids=ids[i:i + BOOK_CHUNK]):
                seen.add(book.market_id)
                if getattr(book, "status", None) != "CLOSED":
                    continue
                winner = next((r.selection_id for r in book.runners if getattr(r, "status", None) == "WINNER"), None)
                self.store.conn.execute(
                    "UPDATE markets SET result_status=?, winner_selection_id=?, result_checked_ts=? WHERE market_id=?",
                    ("settled" if winner is not None else "void", winner, _iso(now), book.market_id),
                )
        cutoff = now - timedelta(days=RESULT_GIVE_UP_DAYS)
        for mid, r in by_id.items():
            if mid not in seen and _parse_iso(r["market_start"]) < cutoff:
                self.store.conn.execute(
                    "UPDATE markets SET result_status='unknown', result_checked_ts=? WHERE market_id=?",
                    (_iso(now), mid),
                )
        self.store.conn.commit()


# --------------------------------------------------
# API payload (GET /api/odds/history in app.py)
# --------------------------------------------------
def _odds_point(row, swapped: bool) -> dict:
    """One snapshot -> chart point, oriented so `a` is the ESPN fixture's team_a."""
    fair_a = fair_prob_a(row)
    model_a = row["model_prob_a"]
    if swapped:
        fair_a = None if fair_a is None else 1.0 - fair_a
        model_a = None if model_a is None else 1.0 - model_a
    a, b = ("b", "a") if swapped else ("a", "b")
    return {
        "ts": row["ts"],
        "status": row["status"],
        "total_matched": row["total_matched"],
        "market_prob_a": None if fair_a is None else round(fair_a, 4),
        "model_prob_a": None if model_a is None else round(float(model_a), 4),
        "a_back": row[f"{a}_back"], "a_lay": row[f"{a}_lay"],
        "b_back": row[f"{b}_back"], "b_lay": row[f"{b}_lay"],
    }


def fixture_odds_payload(store: OddsStore, team_a: str, team_b: str, format_type: str,
                         start_time: Optional[str] = None) -> dict:
    """Response body for /api/odds/history: the fixture's matched market + its step series,
    oriented to the caller's team order, with a terminal point repeating the last prices at
    the market's last pre-off sighting so the line runs up to the present / the off."""
    market = store.find_market(team_a, team_b, format_type, start_time)
    if market is None:
        return {"available": True, "market": None, "points": []}
    swapped = market["swapped"]
    points = [_odds_point(r, swapped) for r in store.history(market["market_id"])]
    if points and market.get("last_open_ts") and market["last_open_ts"] > points[-1]["ts"]:
        points.append({**points[-1], "ts": market["last_open_ts"]})
    ra, rb = ("runner_b_name", "runner_a_name") if swapped else ("runner_a_name", "runner_b_name")
    ta, tb = ("team_b", "team_a") if swapped else ("team_a", "team_b")
    return {
        "available": True,
        "market": {
            "market_id": market["market_id"],
            "event_name": market["event_name"],
            "competition": market["competition"],
            "format": market["format"],
            "market_start": market["market_start"],
            "last_open_ts": market["last_open_ts"],
            "betfair_name_a": market[ra], "betfair_name_b": market[rb],
            "model_team_a": market[ta], "model_team_b": market[tb],
            "venue": market["venue"],
        },
        "points": points,
    }


def _best(runner_book, side: str) -> Optional[float]:
    ex = getattr(runner_book, "ex", None)
    ladder = getattr(ex, side, None) if ex else None
    return float(ladder[0].price) if ladder else None


def log_loss(p: float, y: int, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))
