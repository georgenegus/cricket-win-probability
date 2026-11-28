"""
Tests for the in-play bettor's handling of ESPN rows and match records. No network, no model.

    py tests/test_inplay_bettor.py
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.betting.espn_ball_feed import PAGE_SIZE, EspnBallFeed
from src.betting.inplay_bettor import InPlayBettor, InPlayHistory
from src.betting.inplay_blend import MatchState


def row(seq, over, target=175, limit=20.0, text="A to B, no run"):
    return {"period": 2, "sequence": seq, "shortText": text,
            "over": {"actual": over, "limit": limit}, "innings": {"target": target}}


def placeholder(seq):
    """A row ESPN has published but not filled in."""
    return row(seq, 0.0, target=0, limit=0, text="")


class FakeSession:
    """Serves EspnBallFeed whatever self.pages currently holds."""

    def __init__(self, pages):
        self.headers, self.pages = {}, pages

    def get(self, url, timeout=None):
        n = int(url.rsplit("page=", 1)[1])
        body = {"commentary": {"pageCount": len(self.pages), "pageSize": PAGE_SIZE, "items": self.pages[n - 1]}}
        return SimpleNamespace(ok=True, json=lambda: body)


def bettor(log=None):
    return InPlayBettor(betfair=None, tracker=None, model_factory=None, coefs={}, history=None,
                        log=(log.append if log is not None else lambda _: None))


def terms_after(chase_rows_over_time):
    """Replays growing chase feeds through the target / limit check."""
    logged = []
    b, m = bettor(logged), SimpleNamespace(ms=MatchState(), info={"event_name": "A v B"})
    for rows in chase_rows_over_time:
        b._check_feed_terms(m, rows)
    return m.ms, logged


class TestPlaceholderRows(unittest.TestCase):
    def test_placeholder_held_back_until_filled(self):
        pages = [[row(200001, 0.1), placeholder(200002)]]
        feed = EspnBallFeed("1", session=FakeSession(pages), clock=lambda: 1000.0)
        self.assertEqual([i["sequence"] for i in feed.poll()], [200001])
        pages[0][1] = row(200002, 0.2)
        feed.clock = lambda: 1005.0
        self.assertEqual([i["sequence"] for i in feed.poll()], [200002])
        self.assertEqual(feed.first_seen[(2, 200002)], 1005.0)

    def test_full_page_with_placeholder_is_reread(self):
        first = [row(200000 + i, 0.1) for i in range(1, PAGE_SIZE)] + [placeholder(200000 + PAGE_SIZE)]
        pages = [first, [row(200100, 4.2)]]
        feed = EspnBallFeed("1", session=FakeSession(pages), clock=lambda: 1000.0)
        feed.poll()
        self.assertNotIn(1, feed.complete)
        first[-1] = row(200000 + PAGE_SIZE, 4.1)
        feed.poll()                                       # well inside the periodic full refresh
        self.assertIn(1, feed.complete)
        self.assertEqual(len(feed.items()), PAGE_SIZE + 1)


class TestChaseTerms(unittest.TestCase):
    def test_missing_values_are_not_a_revision(self):
        a, b, c = row(1, 0.1), row(2, 0.2, target=0), row(3, 0.3, limit=0)
        ms, logged = terms_after([[a], [a, b], [a, b, c]])
        self.assertFalse(ms.revised)
        self.assertEqual((ms.chase_target, ms.chase_limit), (175, 20.0))
        self.assertEqual(logged, [])

    def test_target_arriving_late_is_not_a_revision(self):
        """The 2026-11-20 / 21 logs: "revised (0 -> 197)" and "(0 -> 156)"."""
        early = row(1, 0.1, target=0, limit=0)
        ms, _ = terms_after([[early]])
        self.assertIsNone(ms.chase_target)
        ms, _ = terms_after([[early], [early, row(2, 0.2, target=197)]])
        self.assertFalse(ms.revised)
        self.assertEqual(ms.chase_target, 197)

    def test_rain_revision_is_flagged(self):
        """Australia v England, 2026-11-27: 109 off 20, then 98 off 17."""
        a, b = row(1, 0.1, 109, 20.0), row(2, 5.1, 98, 17.0)
        ms, logged = terms_after([[a], [a, b]])
        self.assertTrue(ms.revised)
        self.assertEqual(len(logged), 1)

    def test_limit_change_alone_is_flagged(self):
        a, b = row(1, 0.1), row(2, 0.2, limit=17.0)
        self.assertTrue(terms_after([[a], [a, b]])[0].revised)

    def test_revision_visible_on_first_look_is_flagged(self):
        """A restart after the revision still sees both values."""
        self.assertTrue(terms_after([[row(1, 0.1, 109), row(2, 5.1, 98)]])[0].revised)


class TestMatchRecord(unittest.TestCase):
    def test_eligible_fixture_is_recorded(self):
        """classify_eligibility() returns a dict; the matches row stores its key."""
        runners = [SimpleNamespace(selection_id=i, runner_name=n, sort_priority=i)
                   for i, n in ((1, "Australia"), (2, "England"))]
        cat = SimpleNamespace(market_id="1.1", runners=runners, market_start_time="2026-11-27 08:15:00",
                              competition=SimpleNamespace(name="International Twenty20 Matches"),
                              event=SimpleNamespace(id="9", name="Australia v England"))
        betting = SimpleNamespace(list_market_catalogue=lambda **_: [cat])
        betfair = SimpleNamespace(_ensure_login=lambda: None, trading=SimpleNamespace(betting=betting))

        class FakeEspn:
            @staticmethod
            def list_live_games(include_upcoming=False):
                return [{"state": "in", "event_id": "1528708", "league_id": "1", "event_type": "T20I",
                         "class_card": "T20I", "league_name": "England tour of Australia",
                         "name": "Australia v England", "team_a": "Australia", "team_b": "England"}]

            def connect(self, *a, **k):
                raise RuntimeError("no network in tests")

        tracker = SimpleNamespace(_load_df=lambda: SimpleNamespace(empty=True))
        model = SimpleNamespace(elo_pool={"Australia", "England"}, rating_age_days=lambda t: 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            history = InPlayHistory(Path(tmp) / "h.db")
            b = InPlayBettor(betfair, tracker, lambda: model, {}, history, espn_cls=FakeEspn, log=lambda _: None)
            b.discover()
            saved = history.conn.execute("SELECT event_name, eligible FROM matches").fetchall()
            history.conn.close()
        self.assertEqual(saved, [("Australia v England", "international")])


if __name__ == "__main__":
    unittest.main()
