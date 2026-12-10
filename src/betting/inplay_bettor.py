"""
In-play blend paper bettor (markdowns/betting/inplay_blend_book_plan.md).

Every POLL_S seconds, for every in-play men's T20 Betfair MATCH_ODDS market whose two teams
are both rated and that ESPN is covering:
  1. reads the Betfair book (best back/lay, sizes, LTP, status) and records it;
  2. polls ESPN's ball-by-ball feed and records each delivery with the moment it first
     appeared (so the feed's delay behind the market can be measured);
  3. during the chase, prices the latest ball with the live chase model (the backtest's own
     StateBuilder path, src/betting/inplay_model.py), applies the blend rule and its guards
     (src/betting/inplay_blend.py), records the evaluation, and paper-bets when it fires.

Everything goes to data/betting/inplay_history.db (matches, balls, prices, evals); bets go
to their own ledger, data/betting/inplay_bet_log.csv (a separate book with its own £1,000),
so the in-play strategy's record never mixes with the pre-match books.
"""
from __future__ import annotations

import sqlite3
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional

from src.betting.espn_ball_feed import EspnBallFeed, check_scoreboard, items_to_deliveries
from src.betting.inplay_blend import BLEND_KEY, Book, MatchState, decide

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data/betting/inplay_history.db"
LEDGER = PROJECT_ROOT / "data/betting/inplay_bet_log.csv"
BLEND_PATH = PROJECT_ROOT / "data/processed/inplay_blend_t20.json"
STARTING_BANKROLL = 1000.0
POLL_S = 5.0
DISCOVER_S = 60.0
MAX_RATING_AGE_DAYS = 365  # skip a match if either team has no rated match in the last 12 months
#                           (user decision 2026-11-20: Syed Mushtaq Ali sides were being priced on
#                           ratings last updated in 2021-2023)
SUMMARY_CHECK_S = 60.0     # ESPN scoreboard summary vs the play-by-play's chase target (DLS)
FORMAT = "t20"
# Betfair competitions the book still records but does not bet (user decision 2026-12-10). In the
# Syed Mushtaq Ali Trophy the model was far less accurate than the market (Brier 0.223 v 0.149
# over 18 matches).
NO_BET_COMPETITIONS = ("mushtaq ali",)

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    market_id TEXT PRIMARY KEY, event_id TEXT, event_name TEXT, competition TEXT, market_start TEXT,
    runner_a_id INTEGER, runner_a_name TEXT, team_a TEXT, runner_b_id INTEGER, runner_b_name TEXT, team_b TEXT,
    espn_event_id TEXT, espn_league_id TEXT, espn_league TEXT, cricsheet_competition TEXT, eligible TEXT,
    squads TEXT, first_seen_ts REAL, closed_ts REAL, winner TEXT, chaser TEXT);
CREATE TABLE IF NOT EXISTS balls (
    market_id TEXT, innings INTEGER, sequence INTEGER, over_ball REAL, runs INTEGER, wicket INTEGER,
    is_wide INTEGER, is_noball INTEGER, cum_runs INTEGER, cum_wickets INTEGER, short_text TEXT,
    first_seen_ts REAL, PRIMARY KEY (market_id, innings, sequence));
CREATE TABLE IF NOT EXISTS prices (
    market_id TEXT, ts REAL, status TEXT, inplay INTEGER, total_matched REAL,
    a_back REAL, a_back_size REAL, a_lay REAL, a_lay_size REAL, a_ltp REAL,
    b_back REAL, b_back_size REAL, b_lay REAL, b_lay_size REAL, b_ltp REAL);
CREATE INDEX IF NOT EXISTS prices_market_ts ON prices (market_id, ts);
CREATE TABLE IF NOT EXISTS evals (
    market_id TEXT, ts REAL, last_ball_seq INTEGER, last_ball_seen_ts REAL, runs INTEGER, wickets INTEGER,
    balls_faced INTEGER, target INTEGER, phase TEXT, frac REAL, p_model REAL, p_mkt REAL, p_mkt_ltp REAL,
    p_blend REAL, side TEXT, odds REAL, ev REAL, kelly_stake REAL, stake REAL, action TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS evals_market_ts ON evals (market_id, ts);
"""


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class InPlayHistory:
    def __init__(self, path: Path | str = DB_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(matches)")}
        for col in ("winner", "chaser"):                # DBs created before the column existed
            if col not in cols:
                self.conn.execute(f"ALTER TABLE matches ADD COLUMN {col} TEXT")
        self.conn.commit()

    def execute(self, sql, params=()):
        self.conn.execute(sql, params)

    def commit(self):
        self.conn.commit()


class LiveMatch:
    def __init__(self, market_id, cat_info, team_a, team_b, game, feed, competition, eligible):
        self.market_id = market_id
        self.info = cat_info           # event_id, event_name, competition, market_start, runners [(sel, name)]
        self.team_a, self.team_b = team_a, team_b
        self.sel = {team_a: cat_info["runners"][0][0], team_b: cat_info["runners"][1][0]}
        self.game = game
        self.feed = feed
        self.competition = competition
        self.eligible = eligible
        self.squads: Dict[str, tuple] = {}
        self.team_names: Dict[str, str] = {}   # ESPN team name -> Elo team name
        self.ms = MatchState()
        self.last_book: Optional[dict] = None
        self.last_eval_key = None
        self.model_view: Optional[dict] = None
        self.deliv = None
        self.skip_reason: Optional[str] = None
        self.last_summary_check = 0.0
        self.chaser: Optional[str] = None


class InPlayBettor:
    def __init__(self, betfair, tracker, model_factory: Callable, coefs: dict, history: InPlayHistory,
                 espn_cls=None, log=print, clock=time.time):
        from src.betting.live_scorecard import ESPNCricInfoScraper

        self.betfair = betfair
        self.tracker = tracker
        self._model_factory = model_factory
        self._model = None
        self.coefs = coefs
        self.history = history
        self.espn = espn_cls or ESPNCricInfoScraper
        self.log = log
        self.clock = clock
        self.matches: Dict[str, LiveMatch] = {}
        self.ignored: Dict[str, str] = {}      # market_id -> why it is not tracked (logged once)
        self._last_discover = 0.0

    @property
    def model(self):
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    # ------------------------------------------------------------------ discovery
    def discover(self):
        from betfairlightweight.filters import market_filter

        from src.betting.eligibility import classify_eligibility
        from src.betting.inplay_model import cricsheet_competition
        from src.betting.odds_recorder import best_team_match
        from src.data_processing.format_spec import classify_betfair_market, classify_espn_event

        self.betfair._ensure_login()
        cats = self.betfair.trading.betting.list_market_catalogue(
            filter=market_filter(event_type_ids=["4"], market_type_codes=["MATCH_ODDS"], in_play_only=True),
            max_results=200, market_projection=["RUNNER_METADATA", "EVENT", "COMPETITION", "MARKET_START_TIME"])
        live_games = None
        for cat in cats:
            mid = cat.market_id
            if mid in self.matches or mid in self.ignored:
                continue
            runners = sorted(cat.runners, key=lambda r: getattr(r, "sort_priority", 0) or 0)
            names = [r.runner_name for r in runners]
            comp = cat.competition.name if getattr(cat, "competition", None) else ""
            ev_name = cat.event.name if getattr(cat, "event", None) else ""
            fmt = classify_betfair_market(ev_name, comp, names)
            if fmt != FORMAT:
                self._ignore(mid, f"{ev_name}: format {fmt} (only men's T20 is traded)")
                continue
            pool = self.model.elo_pool
            ta, tb = best_team_match(names[0], pool), best_team_match(names[1], pool)
            if not ta or not tb or ta == tb:
                self._ignore(mid, f"{ev_name}: team(s) not rated ({names[0]} -> {ta}, {names[1]} -> {tb})")
                continue
            stale = [f"{t} (last rated {('never' if a is None else f'{a:.0f} days ago')})"
                     for t, a in ((ta, self.model.rating_age_days(ta)), (tb, self.model.rating_age_days(tb)))
                     if a is None or a > MAX_RATING_AGE_DAYS]
            if stale:
                self._ignore(mid, f"{ev_name}: rating older than {MAX_RATING_AGE_DAYS} days: {', '.join(stale)}")
                continue
            if live_games is None:
                try:
                    live_games = self.espn.list_live_games(include_upcoming=False)
                except Exception:
                    live_games = []
            game = None
            for g in live_games:
                if g.get("state") != "in":
                    continue
                g_fmt = classify_espn_event(g.get("event_type", ""), g.get("class_card", ""),
                                            f"{g.get('league_name', '')} {g.get('name', '')}")
                if g_fmt != FORMAT:
                    continue
                if {best_team_match(g.get("team_a", ""), {ta, tb}), best_team_match(g.get("team_b", ""), {ta, tb})} == {ta, tb}:
                    game = g
                    break
            if game is None:
                self.log(f"in-play: {ev_name} -- no live ESPN match found yet, retrying next discovery")
                continue
            elig = classify_eligibility(fmt, comp, names)
            info = {"event_id": str(cat.event.id), "event_name": ev_name, "competition": comp,
                    "market_start": str(cat.market_start_time),
                    "runners": [(r.selection_id, r.runner_name) for r in runners]}
            feed = EspnBallFeed(game["event_id"], game.get("league_id") or "0")
            m = LiveMatch(mid, info, ta, tb, game, feed, cricsheet_competition(game.get("league_name", "")),
                          elig)
            m.team_names = {game.get("team_a", ""): best_team_match(game.get("team_a", ""), {ta, tb}),
                            game.get("team_b", ""): best_team_match(game.get("team_b", ""), {ta, tb})}
            self._load_squads(m)
            self._restore_limits(m)
            self.matches[mid] = m
            self.history.execute(
                "INSERT OR REPLACE INTO matches (market_id, event_id, event_name, competition, market_start, runner_a_id,"
                " runner_a_name, team_a, runner_b_id, runner_b_name, team_b, espn_event_id, espn_league_id, espn_league,"
                " cricsheet_competition, eligible, squads, first_seen_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (mid, info["event_id"], ev_name, comp, info["market_start"], runners[0].selection_id, names[0], ta,
                 runners[1].selection_id, names[1], tb, str(game["event_id"]), str(game.get("league_id") or ""),
                 game.get("league_name", ""), m.competition, elig["key"] if elig else "", repr(m.squads), self.clock()))
            self.history.commit()
            self.log(f"in-play: tracking {ev_name} ({ta} v {tb}, ESPN {game['event_id']}, {game.get('league_name', '')}, "
                     f"eligible={elig['key'] if elig else 'no'}, squads {'from XIs' if m.squads else 'team ratings'})")

    def _ignore(self, mid, why):
        self.ignored[mid] = why
        self.log(f"in-play: ignoring {why}")

    def _restore_limits(self, m: LiveMatch):
        """A restart mid-match (deploy, crash) must not reset the per-match limits: rebuild
        bets / exposure / cooldown from this market's rows already in the ledger."""
        import pandas as pd
        df = self.tracker._load_df()
        if df.empty:
            return
        mine = df[df["market_id"].astype(str) == str(m.market_id)]
        if mine.empty:
            return
        m.ms.bets = len(mine)
        m.ms.exposure = float(pd.to_numeric(mine["stake"], errors="coerce").fillna(0).sum())
        ts = pd.to_datetime(mine["timestamp"], utc=True, errors="coerce").dropna()
        if len(ts):
            m.ms.last_bet_ts = ts.max().timestamp()

    def _load_squads(self, m: LiveMatch):
        from src.features.live_squads import build_live_team, xi_squad_elo
        from src.betting.odds_recorder import best_team_match
        try:
            sc = self.espn()
            sc.connect(m.game["event_id"], league_id=m.game.get("league_id"))
            lineups = sc.get_lineups()
        except Exception:
            return
        for espn_name, players in (lineups or {}).items():
            team = best_team_match(espn_name, {m.team_a, m.team_b})
            if not team or len(players) < 11:
                continue
            td, src = build_live_team(team, players, FORMAT)
            if td and src == "live_xi":
                m.squads[team] = xi_squad_elo(td, FORMAT, team_elo=self.model.team_elo.get(team, 1500.0))

    # ------------------------------------------------------------------ polling
    def poll_once(self) -> dict:
        now = self.clock()
        if now - self._last_discover >= DISCOVER_S:
            self._last_discover = now
            try:
                self.discover()
            except Exception:
                self.log(f"in-play discovery failed:\n{traceback.format_exc()}")
        if not self.matches:
            return {"tracked": 0, "evals": 0, "bets": 0}
        books = self.betfair.trading.betting.list_market_book(
            market_ids=list(self.matches), price_projection={"priceData": ["EX_BEST_OFFERS"]})
        by_id = {b.market_id: b for b in books}
        n_eval = n_bet = 0
        for mid, m in list(self.matches.items()):
            try:
                e, b = self._step(m, by_id.get(mid), now)
                n_eval += e
                n_bet += b
            except Exception:
                self.log(f"in-play {m.info['event_name']} step failed:\n{traceback.format_exc()}")
        self.history.commit()
        return {"tracked": len(self.matches), "evals": n_eval, "bets": n_bet}

    def _runner(self, book, sel):
        from src.betting.odds_recorder import _best
        r = next((x for x in book.runners if x.selection_id == sel), None)
        if r is None:
            return None
        ex = getattr(r, "ex", None)

        def size(side):
            ladder = getattr(ex, side, None) if ex else None
            return float(ladder[0].size) if ladder else 0.0
        return {"back": _best(r, "available_to_back"), "back_size": size("available_to_back"),
                "lay": _best(r, "available_to_lay"), "lay_size": size("available_to_lay"),
                "ltp": getattr(r, "last_price_traded", None)}

    def _step(self, m: LiveMatch, book, now):
        if book is None:
            return 0, 0
        status = str(getattr(book, "status", "") or "")
        ra, rb = self._runner(book, m.sel[m.team_a]), self._runner(book, m.sel[m.team_b])
        if status == "CLOSED" or ra is None or rb is None:
            self._close(m, now, f"market {status or 'gone'}", book)
            return 0, 0
        raw = {"status": status, "a": ra, "b": rb}
        if raw != m.last_book:
            self.history.execute(
                "INSERT INTO prices VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (m.market_id, now, status, int(bool(getattr(book, "inplay", False))),
                 float(getattr(book, "total_matched", 0.0) or 0.0),
                 ra["back"], ra["back_size"], ra["lay"], ra["lay_size"], ra["ltp"],
                 rb["back"], rb["back_size"], rb["lay"], rb["lay_size"], rb["ltp"]))
        price_changed = raw != m.last_book
        m.last_book = raw
        if status != "OPEN":
            m.ms.last_suspended_ts = now

        new = m.feed.poll()
        if m.feed.last_complete:
            m.ms.last_feed_ok_ts = now
        items = m.feed.items()
        if new:
            for it in new:
                ib, ov = it.get("innings") or {}, it.get("over") or {}
                self.history.execute(
                    "INSERT OR IGNORE INTO balls VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (m.market_id, int(it.get("period") or 0), int(it.get("sequence") or 0), float(ov.get("actual") or 0),
                     int(it.get("scoreValue") or 0), int(bool((it.get("dismissal") or {}).get("dismissal"))),
                     int((ib.get("wides") or 0) > 0), int((ib.get("noBalls") or 0) > 0), int(ib.get("runs") or 0),
                     int(ib.get("wickets") or 0), str(it.get("shortText") or "")[:120], m.feed.first_seen.get(
                         (int(it.get("period") or 0), int(it.get("sequence") or 0)), now)))
        chase_items = [i for i in items if int(i.get("period") or 0) == 2]
        if not chase_items:
            return 0, 0                                     # first innings: record only
        orient = self._orient(m, chase_items, items)
        if orient is None:
            return 0, 0
        chaser, opp, team_1 = orient
        if m.chaser != chaser:
            m.chaser = chaser
            self.history.execute("UPDATE matches SET chaser=? WHERE market_id=?", (chaser, m.market_id))
        bk = Book(ts=now, status=status,
                  chase_back=raw["a" if chaser == m.team_a else "b"]["back"],
                  chase_back_size=raw["a" if chaser == m.team_a else "b"]["back_size"],
                  chase_lay=raw["a" if chaser == m.team_a else "b"]["lay"],
                  opp_back=raw["b" if chaser == m.team_a else "a"]["back"],
                  opp_back_size=raw["b" if chaser == m.team_a else "a"]["back_size"],
                  opp_lay=raw["b" if chaser == m.team_a else "a"]["lay"],
                  chase_ltp=raw["a" if chaser == m.team_a else "b"]["ltp"],
                  opp_ltp=raw["b" if chaser == m.team_a else "a"]["ltp"])
        p_mkt = bk.p_chase
        self._check_revision(m, now)
        new_chase_ball = any(int(i.get("period") or 0) == 2 for i in new)
        if new_chase_ball or m.model_view is None:
            self._check_feed_terms(m, chase_items)
            m.ms.p_mkt_at_last_ball = p_mkt
            m.ms.last_ball_seen_ts = max(m.feed.first_seen.values()) if m.feed.first_seen else now
            deliv = items_to_deliveries(items, f"live_{m.game['event_id']}", m.team_names, self.model.id_map,
                                        m.competition)
            bad_rows = check_scoreboard(deliv)
            if m.ms.chase_target is None:       # without it a revised chase could not be noticed
                m.skip_reason = "chase target not published yet"
            else:
                m.skip_reason = f"ESPN rows inconsistent: {bad_rows}" if bad_rows else None
            m.model_view = None if m.skip_reason else self.model.latest(deliv, team_1, chaser, m.squads)
        if not (new_chase_ball or price_changed):
            return 0, 0
        last = chase_items[-1]
        if m.skip_reason or m.model_view is None:
            self._record_eval(m, now, last, None, p_mkt, bk, None, "skip", m.skip_reason or "model unavailable")
            return 1, 0
        bankroll = self.tracker.get_current_bankroll()
        mv = m.model_view
        over = mv["runs"] >= mv["target"] or mv["wickets"] >= 10 or mv["balls_remaining"] <= 0
        d = decide(self.coefs, mv["p_model"], bk, m.ms, bankroll, now, mv["balls_faced"], chase_over=over)
        if d.action == "bet" and any(n in str(m.info.get("competition", "")).lower() for n in NO_BET_COMPETITIONS):
            d.action, d.reason, d.stake = "skip", "competition not bet (recorded only)", 0.0
        placed = 0
        if d.action == "bet":
            team = chaser if d.side == "chase" else opp
            row = self.tracker.log_bet(
                event_id=m.info["event_id"], match_description=f"{m.team_a} v {m.team_b}", venue="",
                format_type=FORMAT, bet_on=team, model_prob=d.p_side,
                fair_market_prob=(p_mkt if d.side == "chase" else 1 - p_mkt), edge=d.ev, decimal_odds=d.odds,
                stake=d.stake, stake_pct=d.stake / bankroll if bankroll else 0.0,
                staking_method="inplay_blend_kelly_0.25", mode="paper", market_id=m.market_id,
                selection_id=m.sel[team], open_date=m.info["market_start"], allow_repeat=True)
            if row is not None:
                placed = 1
                m.ms.bets += 1
                m.ms.last_bet_ts = now
                m.ms.exposure += d.stake
                self.log(f"in-play BET {m.team_a} v {m.team_b}: back {team} @ {d.odds} £{d.stake:.2f} "
                         f"(blend {d.p_side:.3f}, EV {d.ev:+.1%}, {mv['runs']}/{mv['wickets']} off {mv['balls_faced']}, "
                         f"target {mv['target']})")
            else:
                d.action, d.reason = "skip", "ledger refused the bet"
        self._record_eval(m, now, last, mv, p_mkt, bk, d, d.action, d.reason)
        return 1, placed

    def _check_feed_terms(self, m: LiveMatch, chase_items):
        """Takes the chase's target and over limit from the first play-by-play rows that carry
        them and stops betting if a later row carries a different value (a rain revision). Not
        every row has them (some competitions omit the limit on many rows, and the newest row
        can arrive without either), so a missing value is not a change."""
        for attr, label, block, key, cast in (("chase_target", "target", "innings", "target", int),
                                              ("chase_limit", "over limit", "over", "limit", float)):
            values = [v for v in (cast((i.get(block) or {}).get(key) or 0) for i in chase_items) if v]
            if not values:
                continue
            if getattr(m.ms, attr) is None:
                setattr(m.ms, attr, values[0])
            if values[-1] != getattr(m.ms, attr) and not m.ms.revised:
                m.ms.revised = True
                self.log(f"in-play: {m.info['event_name']} {label} revised in the play-by-play "
                         f"({getattr(m.ms, attr)} -> {values[-1]}) -- no more bets")

    def _check_revision(self, m: LiveMatch, now):
        """ESPN's play-by-play can keep the ORIGINAL target and over limit on every ball after
        a rain revision (seen in the parity check: Hong Kong v Malaysia showed 141 off 20 while
        the real chase was 80 off 10). The scoreboard summary carries the revised target, so
        compare the two every SUMMARY_CHECK_S and stop betting the match on any mismatch."""
        if m.ms.revised or m.ms.chase_target is None or now - m.last_summary_check < SUMMARY_CHECK_S:
            return
        m.last_summary_check = now
        try:
            sc = self.espn()
            sc.connect(m.game["event_id"], league_id=m.game.get("league_id"))
            st = sc.get_current_state()
        except Exception:
            return
        tgt = st.get("target")
        if int(st.get("innings") or 0) == 2 and tgt and int(tgt) != int(m.ms.chase_target):
            m.ms.revised = True
            self.log(f"in-play: {m.info['event_name']} target revised ({m.ms.chase_target} -> {tgt}) -- no more bets")

    def _orient(self, m: LiveMatch, chase_items, items):
        """(chasing team, other team, team batting first) in Elo names. ESPN's play-by-play
        names teams its own way ("Biratnagar Kings (NPL)"), so each name is resolved once and
        cached in m.team_names, which items_to_deliveries() also uses."""
        def resolve(item):
            espn = ((item.get("batsman") or {}).get("team") or {}).get("displayName", "")
            if espn not in m.team_names or m.team_names[espn] is None:
                from src.betting.odds_recorder import best_team_match
                m.team_names[espn] = best_team_match(espn, {m.team_a, m.team_b})
            return m.team_names[espn]

        chaser = resolve(chase_items[0])
        first = [i for i in items if int(i.get("period") or 0) == 1]
        batting_first = resolve(first[0]) if first else None
        if chaser is None:
            return None
        opp = m.team_b if chaser == m.team_a else m.team_a
        if batting_first not in (None, opp):
            return None                       # ESPN names both innings' batting sides the same team
        return chaser, opp, opp

    def _record_eval(self, m, now, last_item, mv, p_mkt, bk, d, action, reason):
        pltp = None
        if bk.chase_ltp and bk.opp_ltp:
            pltp = (1 / bk.chase_ltp) / (1 / bk.chase_ltp + 1 / bk.opp_ltp)
        self.history.execute(
            "INSERT INTO evals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (m.market_id, now, int(last_item.get("sequence") or 0), m.ms.last_ball_seen_ts,
             mv and mv["runs"], mv and mv["wickets"], mv and mv["balls_faced"], mv and mv["target"],
             mv and mv["phase"], mv and mv["frac"], mv and mv["p_model"], p_mkt, pltp,
             d and d.p_blend, d and d.side, d and d.odds, d and d.ev, d and d.kelly_stake, d and d.stake,
             action, reason))

    def _close(self, m: LiveMatch, now, why, book=None):
        winner = None
        for r in (getattr(book, "runners", None) or []):
            if getattr(r, "status", None) == "WINNER":
                winner = next((t for t, sel in m.sel.items() if sel == r.selection_id), None)
        self.history.execute("UPDATE matches SET closed_ts=?, winner=? WHERE market_id=?", (now, winner, m.market_id))
        self.history.commit()
        self.matches.pop(m.market_id, None)
        self.ignored[m.market_id] = f"closed ({why})"
        self.log(f"in-play: stopped tracking {m.info['event_name']} ({why}; {m.ms.bets} bets)")


def load_coefs(path: Path | str = BLEND_PATH, key: str = BLEND_KEY) -> dict:
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))["blends"][key]
