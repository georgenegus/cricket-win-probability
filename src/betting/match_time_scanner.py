"""
Team-news paper betting (markdowns/betting/match_time_betting_plan.md).

Called by scripts/run_odds_recorder.py after each minute's odds snapshot (and every
FAST_POLL_S seconds in between while a fixture is in its toss window), reusing the recorder's
loaded predictor and its odds database. For every ELIGIBLE fixture (src/betting/eligibility.py)
starting within XI_LOOKAHEAD_H hours it watches ESPN for the announced XIs and makes exactly
ONE decision, the moment both XIs are published -- usually at the toss, ~30 minutes before
the start, which is also when informed money hits the market:

  1. resolve both announced XIs to player Elo (live_squads)
  2. fetch fresh Betfair prices for that market (the only Betfair call this module makes)
  3. price the match with the XIs' squad Elo (and, for comparison, without them)
  4. bet if the edge is inside the ValueDetector window (3%..10%), staking quarter-Kelly of
     the bet's own book's (men's / women's) current bankroll

XIs are checked every 10 minutes while a fixture is more than 90 minutes away (some teams
name their XI the day before), every minute from T-90, and every FAST_POLL_S seconds inside
the toss window (T-45 onwards). Fixtures to watch come from the recorder's odds database, so
watching costs no Betfair calls. If no XI has appeared by XI_DEADLINE_MIN before the start
the fixture is recorded as "no_xi" and not bet: betting blind is what this mode avoids.

Before the XIs are out, each check also predicts both XIs (src/features/predicted_xi.py:
the announced squad ranked by recent selection, or recent selection alone before ESPN lists
the fixture), prices the match with them, and stores both in the odds DB's predicted_xi
table (at most every PRED_XI_EVERY_S per fixture). Bets still wait for the real XIs; the
decision log then records how many of each predicted XI were right and the last predicted-XI
price, so predicted-lineup pricing can be judged against the market before team news.

Every decision -- bet or not, with the reason -- goes to data/betting/match_time_decisions.csv,
so the model can be judged against the market on ALL eligible fixtures, not only those it bet.
"""
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from src.betting.eligibility import classify_eligibility
from src.betting.odds_recorder import best_team_match
from src.betting.value_detector import ValueDetector
from src.data_processing.format_spec import classify_espn_event

MIN_EDGE = 0.03
KELLY_FRACTION = 0.25
XI_LOOKAHEAD_H = 24.0          # eligible fixtures are watched for team news from this far out
XI_DEADLINE_MIN = 1.0          # no XI by this close to the start -> "no_xi", no bet
FAST_POLL_WINDOW_MIN = 45.0    # the toss window: XIs checked every FAST_POLL_S seconds
FAST_POLL_S = 15
ESPN_START_TOLERANCE_H = 3.0   # ESPN vs Betfair scheduled start must agree within this
# Same threshold as app.LOW_CONFIDENCE_UNRATED_THRESHOLD: with this many of a side's XI on the
# neutral-1500 default the squad Elo is guesswork, so the fixture is not bet.
MAX_UNRATED_PER_SIDE = 3
PRED_XI_EVERY_S = 600          # predicted-XI price refreshed at most this often per fixture


def xi_check_interval_s(minutes_to_start: float) -> float:
    """How often a fixture's XIs are checked, by time to its scheduled start."""
    if minutes_to_start > 90:
        return 600.0
    if minutes_to_start > FAST_POLL_WINDOW_MIN:
        return 60.0
    return float(FAST_POLL_S)


DECISIONS_PATH = Path("data/betting/match_time_decisions.csv")
DECISION_COLUMNS = [
    "decided_at", "market_id", "event_id", "espn_event_id", "match_description", "competition",
    "eligibility", "format", "book", "market_start", "minutes_to_start", "team_a", "team_b",
    "venue", "xi_used", "unrated_a", "unrated_b", "model_prob_a", "model_prob_a_team_only",
    "fair_prob_a", "back_odds_a", "back_odds_b", "edge_a", "edge_b", "decision", "bet_on",
    "stake", "trigger", "pred_xi_prob_a", "pred_xi_source", "pred_xi_correct_a", "pred_xi_correct_b",
    "detail",
]
# decision values: bet | no_value | edge_rejected | no_xi | xi_low_confidence |
#                  no_bankroll | no_prices | unmatched | duplicate
# trigger: xi_announced (both XIs seen) | deadline (start reached without them)


def _parse_ts(s) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_decisions(path=DECISIONS_PATH) -> list:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class MatchTimeScanner:
    def __init__(self, betfair, tracker, models: Callable, store=None, log=print,
                 decisions_path=DECISIONS_PATH, espn=None):
        """
        betfair: BetfairClient. tracker: BetTracker (active period).
        models: callable returning (PreMatchPredictor, VenueHistoryResolver) -- lets the
            recorder hand over its hot-reloaded instances.
        store: OddsStore the fixtures to watch are read from (the recorder's own; default:
            a read-only connection opened per scan).
        espn: ESPNCricInfoScraper class (injectable for tests).
        """
        if espn is None:
            from src.betting.live_scorecard import ESPNCricInfoScraper as espn
        self.betfair = betfair
        self.tracker = tracker
        self.models = models
        self.log = log
        self.espn = espn
        self.decisions_path = Path(decisions_path)
        self.store = store
        self.detector = ValueDetector(min_edge=MIN_EDGE, kelly_fraction=KELLY_FRACTION)
        self._last_xi_check = {}  # market_id -> datetime of the last ESPN XI check
        self._last_pred = {}      # market_id -> latest predicted-XI result (see _predict_and_price)

    # ---- decision log ----
    def _decided_markets(self) -> set:
        return {r["market_id"] for r in load_decisions(self.decisions_path)}

    def _record(self, row: dict):
        self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.decisions_path.exists()
        with open(self.decisions_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=DECISION_COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in DECISION_COLUMNS})
        self.log(f"  [{row['decision']}] {row['match_description']} ({row['format']}, "
                 f"{row['eligibility']}) {row.get('detail', '')}")

    # ---- ESPN team news ----
    def _find_espn_game(self, fmt, team_a, team_b, start: datetime, elo_pool):
        """The ESPN fixture for this Betfair market: same format (incl. gender), both teams
        resolving to the same Elo names, scheduled start within ESPN_START_TOLERANCE_H."""
        for g in self.espn.list_live_games(include_upcoming=True):
            if g.get("state") not in ("pre", "in"):
                continue
            g_fmt = classify_espn_event(g.get("event_type", ""), g.get("class_card", ""),
                                        f"{g.get('league_name', '')} {g.get('name', '')}")
            if g_fmt != fmt:
                continue
            ga, gb = best_team_match(g["team_a"], elo_pool), best_team_match(g["team_b"], elo_pool)
            if {ga, gb} != {team_a, team_b}:
                continue
            g_start = _parse_ts(g.get("start_time"))
            if g_start and abs((g_start - start).total_seconds()) > ESPN_START_TOLERANCE_H * 3600:
                continue
            return g
        return None

    def _team_news(self, fmt, team_a, team_b, game, predictor):
        """Returns (squads, venue, reason, announced, xis).
        squads: {team: (bat_sq, bowl_sq, unrated)} when both XIs are confirmed (11+ named
            players each in ESPN's rosters), else None.
        announced: {team: [pre-toss squad players]} ({} when not published).
        xis: {team: [{"id", "name"}, ...]} the confirmed XIs (None until both are out)."""
        from src.features.live_squads import build_live_team, xi_squad_elo

        scraper = self.espn()
        scraper.connect(game["event_id"], league_id=game.get("league_id"))
        venue = None
        try:
            venue = scraper.get_current_state().get("venue")
        except Exception:
            pass
        venue = venue if venue and venue != "Unknown" else None

        def by_team(mapping):
            out = {}
            for espn_name, players in (mapping or {}).items():
                matched = best_team_match(espn_name, {team_a, team_b})
                if matched:
                    out[matched] = players
            return out

        announced = {}
        try:
            announced = by_team(scraper.get_squads()) if hasattr(scraper, "get_squads") else {}
        except Exception:
            pass
        lineups = by_team(scraper.get_lineups())
        if any(len(lineups.get(t, [])) < 11 for t in (team_a, team_b)):
            return None, venue, "XIs not announced yet", announced, None
        squads = {}
        for t in (team_a, team_b):
            team_dict, src = build_live_team(t, lineups[t], fmt)
            if not team_dict or src != "live_xi":
                return None, venue, f"could not resolve {t}'s XI", announced, None
            bat, bowl = xi_squad_elo(team_dict, fmt, team_elo=predictor.get_team_elo(t, format_type=fmt))
            squads[t] = (bat, bowl, int(team_dict["quality"]["unrated_count"]))
        return squads, venue, None, announced, {t: lineups[t][:11] for t in (team_a, team_b)}

    def _venue_for(self, m, odds, espn_venue, team_a, team_b, fmt, venue_resolver):
        if espn_venue:
            return espn_venue
        raw = (odds or {}).get("venue") or m.get("venue")
        if raw and str(raw).strip().upper() not in ("N/A", "NONE", "UNKNOWN", ""):
            return raw
        if venue_resolver is not None:
            return venue_resolver.resolve_from_history(team_a=team_a, team_b=team_b, format_type=fmt)[0]
        return None

    def _predict_and_price(self, m, fmt, team_a, team_b, announced, venue, predictor, now, force=False):
        """Predicted XIs for both sides + the model priced with them; stored in the odds DB.
        Rate-limited to PRED_XI_EVERY_S per fixture unless force. Returns the latest result
        (or None when no prediction is possible)."""
        from src.features.live_squads import build_live_team, xi_squad_elo
        from src.features.predicted_xi import predict_xi

        mid = m["market_id"]
        last = self._last_pred.get(mid)
        if not force and last and (now - last["ts"]).total_seconds() < PRED_XI_EVERY_S:
            return last
        preds, elos = {}, {}
        for t in (team_a, team_b):
            pred = predict_xi(t, fmt, squad=(announced or {}).get(t))
            if pred is None:
                return last
            # Squad picks carry ESPN ids (resolved via player_meta); history picks are already
            # rating names, which build_live_team looks up directly.
            players = [{"id": p["id"], "name": p["name"] if p["id"] is not None else p["key"]}
                       for p in pred["players"]]
            team_dict, _ = build_live_team(t, players, fmt)
            if not team_dict:
                return last
            preds[t] = pred
            elos[t] = xi_squad_elo(team_dict, fmt, team_elo=predictor.get_team_elo(t, format_type=fmt))
        prob = float(predictor.predict(
            team_a, team_b, venue=venue, format_type=fmt,
            team_a_batting_squad_elo=elos[team_a][0], team_a_bowling_squad_elo=elos[team_a][1],
            team_b_batting_squad_elo=elos[team_b][0], team_b_bowling_squad_elo=elos[team_b][1],
        )["prob_a"])
        result = {"ts": now, "prob_a": round(prob, 4), "preds": preds}
        self._last_pred[mid] = result
        if self.store is not None:
            try:
                from src.betting.odds_recorder import _iso

                slim = lambda pr: json.dumps([{"name": p["name"], "key": p["key"], "share": p["share"]}
                                              for p in pr["players"]])
                self.store.conn.execute(
                    "INSERT INTO predicted_xi (market_id, ts, source_a, source_b, xi_a, xi_b, "
                    "confidence_a, confidence_b, model_prob_a) VALUES (?,?,?,?,?,?,?,?,?)",
                    (mid, _iso(now), preds[team_a]["source"], preds[team_b]["source"],
                     slim(preds[team_a]), slim(preds[team_b]), preds[team_a]["confidence"],
                     preds[team_b]["confidence"], result["prob_a"]))
                self.store.conn.commit()
            except Exception as e:  # read-only store or old schema: keep going without storing
                self.log(f"  [!] could not store predicted XI for {mid}: {e!r}")
        return result

    @staticmethod
    def _correct(pred, actual_xi):
        """How many of a predicted XI actually play: by ESPN id where both sides have one,
        otherwise by name."""
        ids = {str(p.get("id")) for p in actual_xi if p.get("id") is not None}
        names = {str(p.get("name", "")).lower() for p in actual_xi}
        return sum(1 for p in pred["players"]
                   if (p.get("id") is not None and str(p["id"]) in ids)
                   or str(p.get("name", "")).lower() in names or str(p.get("key", "")).lower() in names)

    # ---- main entry ----
    def _watch_list(self, now):
        """Markets starting within XI_LOOKAHEAD_H, from the recorder's odds database."""
        from src.betting.odds_recorder import OddsStore, _iso

        store, own = self.store, False
        if store is None:
            store, own = OddsStore(read_only=True), True
        try:
            rows = store.conn.execute(
                "SELECT * FROM markets WHERE market_start > ? AND market_start <= ? ORDER BY market_start",
                (_iso(now), _iso(now + timedelta(hours=XI_LOOKAHEAD_H))),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            if own:
                store.close()

    def _pending(self, now, within_min=None):
        """(market, eligibility, start, minutes) for eligible, undecided markets."""
        decided = self._decided_markets()
        out = []
        for m in self._watch_list(now):
            if m["market_id"] in decided:
                continue
            start = _parse_ts(m["market_start"])
            elig = classify_eligibility(m["format"], m["competition"], [m["runner_a_name"], m["runner_b_name"]])
            if start is None or elig is None:
                continue
            minutes = (start - now).total_seconds() / 60.0
            if within_min is not None and minutes > within_min:
                continue
            out.append((m, elig, start, minutes))
        return out, decided

    def watching(self, now: Optional[datetime] = None, within_min: Optional[float] = None) -> int:
        """How many eligible fixtures still await a decision (optionally only those starting
        within `within_min` minutes). The recorder fast-polls while any are in the toss window."""
        return len(self._pending(now or datetime.now(timezone.utc), within_min)[0])

    def scan_once(self, now: Optional[datetime] = None, within_min: Optional[float] = None) -> dict:
        """One pass over the watch list. within_min limits it to fixtures starting that soon
        (the recorder's between-snapshot fast polls)."""
        now = now or datetime.now(timezone.utc)
        stats = {"watching": 0, "checked": 0, "decided": 0, "bets": 0, "waiting": 0}
        pending, decided = self._pending(now, within_min)
        for m, elig, start, minutes in pending:
            stats["watching"] += 1
            try:
                self._consider(m, elig, start, minutes, now, decided, stats)
            except Exception as e:  # one bad fixture must not stop the others
                self.log(f"  error on {m.get('event_name')}: {e!r}")
        return stats

    def _consider(self, m, elig, start, minutes, now, decided, stats):
        final = minutes <= XI_DEADLINE_MIN  # last chance: record a decision whatever happens
        last = self._last_xi_check.get(m["market_id"])
        if not final and last is not None and (now - last).total_seconds() < xi_check_interval_s(minutes) - 1:
            return
        self._last_xi_check[m["market_id"]] = now
        stats["checked"] += 1

        fmt = m["format"]
        names = [m["runner_a_name"], m["runner_b_name"]]
        predictor, venue_resolver = self.models()
        elo_pool = set(getattr(predictor, f"{fmt}_elos"))
        team_a, team_b = best_team_match(names[0], elo_pool), best_team_match(names[1], elo_pool)
        book = self.tracker.book_of(fmt)
        row = {
            "decided_at": now.isoformat(timespec="seconds"), "market_id": m["market_id"],
            "event_id": m["event_id"], "match_description": f"{names[0]} v {names[1]}",
            "competition": m["competition"], "eligibility": elig["key"], "format": fmt, "book": book,
            "market_start": start.isoformat(), "minutes_to_start": round(minutes, 1),
            "team_a": team_a or "", "team_b": team_b or "",
            "trigger": "deadline" if final else "xi_announced",
        }

        def done(decision, detail=""):
            row.update(decision=decision, detail=detail)
            self._record(row)
            decided.add(m["market_id"])
            self._last_xi_check.pop(m["market_id"], None)
            self._last_pred.pop(m["market_id"], None)
            stats["decided"] += 1

        if not team_a or not team_b or team_a == team_b:
            return done("unmatched", "runner names not in this format's Elo pool")
        row["match_description"] = f"{team_a} v {team_b}"

        game = self._find_espn_game(fmt, team_a, team_b, start, elo_pool)
        squads, espn_venue, why, announced, xis = (None, None, "ESPN fixture not listed yet", {}, None)
        if game:
            row["espn_event_id"] = game["event_id"]
            squads, espn_venue, why, announced, xis = self._team_news(fmt, team_a, team_b, game, predictor)
        if squads is None:
            if final:
                return done("no_xi", why)
            stats["waiting"] += 1
            # No team news yet: keep a predicted-XI price for the pre-toss market comparison.
            try:
                pv = self._venue_for(m, None, espn_venue, team_a, team_b, fmt, venue_resolver)
                if self._predict_and_price(m, fmt, team_a, team_b, announced, pv, predictor, now):
                    stats["predicted"] = stats.get("predicted", 0) + 1
            except Exception as e:
                self.log(f"  [!] predicted XI failed for {team_a} v {team_b}: {e!r}")
            if minutes <= FAST_POLL_WINDOW_MIN and (last is None or (now - last).total_seconds() >= 59):
                self.log(f"  waiting for XIs: {team_a} v {team_b} T-{minutes:.0f}m ({why})")
            return

        # Both XIs are out: this is the decision. Fresh prices for THIS market, with runners
        # mapped by selection id so team_a / team_b keep the recorder's order.
        odds = self.betfair.get_match_odds(m["event_id"])
        by_sel = {str(r["selection_id"]): r for r in (odds or {}).get("runners", [])}
        ra, rb = by_sel.get(str(m["runner_a_id"])), by_sel.get(str(m["runner_b_id"]))
        if not odds or odds.get("inplay") or not ra or not rb or not ra["back_price"] or not rb["back_price"]:
            if final:
                return done("no_prices", "no pre-play back prices at decision time")
            stats["waiting"] += 1
            return
        runners = [ra, rb]
        back_a, back_b = ra["back_price"], rb["back_price"]

        venue = self._venue_for(m, odds, espn_venue, team_a, team_b, fmt, venue_resolver)
        row["venue"] = venue or ""

        # How good was the pre-toss prediction? Use the last one made before the XIs appeared;
        # if none was (e.g. XIs already out at the first check), predict from the squad now.
        try:
            pred = self._last_pred.get(m["market_id"]) or self._predict_and_price(
                m, fmt, team_a, team_b, announced, venue, predictor, now, force=True)
            if pred:
                row.update(
                    pred_xi_prob_a=pred["prob_a"],
                    pred_xi_source="/".join(pred["preds"][t]["source"] for t in (team_a, team_b)),
                    pred_xi_correct_a=self._correct(pred["preds"][team_a], xis[team_a]),
                    pred_xi_correct_b=self._correct(pred["preds"][team_b], xis[team_b]),
                )
        except Exception as e:
            self.log(f"  [!] predicted-XI comparison failed: {e!r}")

        (a_bat, a_bowl, un_a), (b_bat, b_bowl, un_b) = squads[team_a], squads[team_b]
        row.update(xi_used=True, unrated_a=un_a, unrated_b=un_b)
        team_only = predictor.predict(team_a, team_b, venue=venue, format_type=fmt)["prob_a"]
        with_xi = predictor.predict(
            team_a, team_b, venue=venue, format_type=fmt,
            team_a_batting_squad_elo=a_bat, team_a_bowling_squad_elo=a_bowl,
            team_b_batting_squad_elo=b_bat, team_b_bowling_squad_elo=b_bowl,
        )["prob_a"]
        val = self.detector.analyze_match(team_a, team_b, with_xi, 1.0 - with_xi, back_a, back_b)
        row.update(
            model_prob_a=round(float(with_xi), 4), model_prob_a_team_only=round(float(team_only), 4),
            fair_prob_a=val["fair_prob_a"], back_odds_a=back_a, back_odds_b=back_b,
            edge_a=val["edge_a"], edge_b=val["edge_b"],
        )

        if max(un_a, un_b) >= MAX_UNRATED_PER_SIDE:
            return done("xi_low_confidence", f"unrated players: {team_a} {un_a}, {team_b} {un_b}")

        side = None
        if val["is_value_a"] or val["is_value_b"]:
            side = "a" if (val["is_value_a"] and (not val["is_value_b"] or val["edge_a"] >= val["edge_b"])) else "b"
        if side is None:
            if val["edge_rejected_a"] or val["edge_rejected_b"]:
                return done("edge_rejected", val["recommended_action"])
            return done("no_value", f"edges {val['edge_a']:+.1%} / {val['edge_b']:+.1%}")

        bankroll = self.tracker.get_current_bankroll(book if self.tracker.books else None)
        if bankroll <= 0:
            return done("no_bankroll", f"{book} bankroll £{bankroll:,.2f}")
        team = team_a if side == "a" else team_b
        runner = runners[0] if side == "a" else runners[1]
        prob = with_xi if side == "a" else 1.0 - with_xi
        stake_pct = val[f"kelly_stake_{side}"]
        stake = round(bankroll * stake_pct, 2)
        logged = self.tracker.log_bet(
            event_id=m["event_id"], market_id=m["market_id"], selection_id=runner["selection_id"],
            match_description=f"{team_a} v {team_b}", venue=venue or "N/A", format_type=fmt,
            bet_on=team, model_prob=prob, fair_market_prob=val[f"fair_prob_{side}"],
            edge=val[f"edge_{side}"], decimal_odds=runner["back_price"], stake=stake,
            stake_pct=stake_pct, staking_method=f"kelly_{KELLY_FRACTION}_team_news_xi", mode="paper",
            open_date=start.isoformat(), dedupe_fixture=True,
        )
        row.update(bet_on=team, stake=stake)
        if logged is None:
            return done("duplicate", "fixture already in the ledger")
        stats["bets"] += 1
        return done("bet", f"BACK {team} @ {runner['back_price']} £{stake:.2f} ({book}, edge "
                           f"{val[f'edge_{side}']:+.1%}, XIs seen at T-{minutes:.0f}m)")


# ---- read side: the Betting tab's "upcoming eligible fixtures" panel ----
def upcoming_eligible(hours: float = 24.0, now: Optional[datetime] = None, store=None,
                      decisions_path=DECISIONS_PATH, bets: Optional[list] = None) -> list:
    """Every ELIGIBLE fixture starting within `hours` (and those started in the last 30 min,
    so a fresh decision stays visible), from the odds recorder's database -- which already
    snapshots every Betfair cricket market each minute -- joined with this period's
    match-time decision (if made) and bet (if placed).

    Each item: market_id, match, competition, eligibility, format, book, start,
    minutes_to_start, decision_at, back_a/back_b, fair_prob_a, model_prob_a (team Elo, from
    the recorder -- the XI-aware price only exists at decision time), status, decision row
    and bet row.
    """
    from src.betting.bet_tracker import BetTracker
    from src.betting.odds_recorder import OddsStore, _iso, fair_prob_a

    now = now or datetime.now(timezone.utc)
    own_store = store is None
    if own_store:
        try:
            store = OddsStore(read_only=True)
        except FileNotFoundError:
            return []
    decisions = {r["market_id"]: r for r in load_decisions(decisions_path)}
    bets_by_market = {str(b.get("market_id")): b for b in (bets or []) if b.get("market_id")}
    try:
        markets = store.conn.execute(
            "SELECT * FROM markets WHERE market_start > ? AND market_start <= ? ORDER BY market_start",
            (_iso(now - timedelta(minutes=30)), _iso(now + timedelta(hours=hours))),
        ).fetchall()
        out = []
        for m in markets:
            elig = classify_eligibility(m["format"], m["competition"], [m["runner_a_name"], m["runner_b_name"]])
            if elig is None:
                continue
            start = _parse_ts(m["market_start"])
            minutes = (start - now).total_seconds() / 60.0
            snap = store.last_snapshot(m["market_id"])
            pred = None
            try:
                pred = store.conn.execute(
                    "SELECT * FROM predicted_xi WHERE market_id=? ORDER BY ts DESC LIMIT 1", (m["market_id"],)
                ).fetchone()
            except Exception:  # table not created yet (recorder not restarted on new schema)
                pass
            decision = decisions.get(m["market_id"])
            bet = bets_by_market.get(str(m["market_id"]))
            if decision:
                status = decision["decision"]
            elif minutes <= 0:
                status = "started"
            elif minutes <= FAST_POLL_WINDOW_MIN:
                status = "toss_window"   # XIs checked every FAST_POLL_S seconds
            else:
                status = "watching"      # XIs checked every 1-10 minutes
            out.append({
                "market_id": m["market_id"],
                "match": f"{m['runner_a_name']} v {m['runner_b_name']}",
                "runner_a": m["runner_a_name"], "runner_b": m["runner_b_name"],
                "competition": m["competition"], "eligibility": elig["label"],
                "format": m["format"], "book": BetTracker.book_of(m["format"]),
                "start": start.isoformat(), "minutes_to_start": round(minutes, 1),
                "toss_window_from": (start - timedelta(minutes=FAST_POLL_WINDOW_MIN)).isoformat(),
                "back_a": snap["a_back"] if snap else None, "back_b": snap["b_back"] if snap else None,
                "fair_prob_a": round(fair_prob_a(snap), 4) if snap and fair_prob_a(snap) is not None else None,
                "model_prob_a": snap["model_prob_a"] if snap else None,
                "snapshot_ts": snap["ts"] if snap else None,
                "pred_xi": None if pred is None else {
                    "ts": pred["ts"], "model_prob_a": pred["model_prob_a"],
                    "source_a": pred["source_a"], "source_b": pred["source_b"],
                    "confidence_a": pred["confidence_a"], "confidence_b": pred["confidence_b"],
                    "xi_a": json.loads(pred["xi_a"] or "[]"), "xi_b": json.loads(pred["xi_b"] or "[]"),
                },
                "status": status, "decision": decision, "bet": bet,
            })
        return out
    finally:
        if own_store:
            store.close()
