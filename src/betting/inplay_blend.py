"""
Decision rule of the in-play blend paper book (markdowns/betting/inplay_blend_book_plan.md).

Pure functions only (no I/O), so every guard is unit-testable:

  blend:   logit P = a + b_m logit(market) + b_x logit(model), coefficients from
           scripts/fit_inplay_blend.py (whole chase, all rated men's T20 fixtures -- the
           configuration with the most backtest evidence);
  price:   back the chasing side or its opponent at the BEST AVAILABLE BACK PRICE when the
           blend's expected value there, after 5% commission, is >= EV_MIN;
  stake:   quarter Kelly on the in-play book's current bankroll, capped at MAX_STAKE, at the
           size available at that price, and at MATCH_EXPOSURE of the bankroll per match;
  limits:  at most MAX_BETS_PER_MATCH bets a match, COOLDOWN_S apart (the 10-minute / max-3
           rule of the Phase 5b simulation);
  guards (live risks the backtest could not see):
    * market not OPEN (Betfair suspends at wickets, reviews, boundaries) or reopened less than
      SUSPEND_GRACE_S ago;
    * stale model: the market has moved >= STALE_MOVE since the last ball ESPN showed -- the
      market is reacting to something the model hasn't seen yet;
    * ESPN feed not read successfully in the last FEED_STALE_S;
    * the chase's target or over limit changed after it began (rain / DLS revision);
    * outside the backtest window: market P(chase) outside [MIN_P, MAX_P], before the chase's
      first ball, or once the chase is decided on ESPN's scoreboard (target reached, all out,
      balls used up) while the market is still open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

COMMISSION = 0.05
EV_MIN = 0.05
KELLY_FRACTION = 0.25
MAX_STAKE = 100.0
MIN_STAKE = 1.0                 # Betfair's minimum back stake
MAX_BETS_PER_MATCH = 3
COOLDOWN_S = 600.0
MATCH_EXPOSURE = 0.10
SUSPEND_GRACE_S = 60.0
STALE_MOVE = 0.04
FEED_STALE_S = 30.0
MIN_P, MAX_P = 0.02, 0.98       # the Phase 5 window excluded near-decided prices
BLEND_KEY = "all_whole"
EPS = 1e-4                      # = research_inplay.EPS (logit clipping of the fitted blend)


def logit(p: float) -> float:
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log(p / (1 - p))


def blend_prob(coefs: dict, p_mkt: float, p_model: float) -> float:
    z = coefs["a"] + coefs["b_market"] * logit(p_mkt) + coefs["b_model"] * logit(p_model)
    return 1.0 / (1.0 + math.exp(-z))


def ev(p: float, odds: float, commission: float = COMMISSION) -> float:
    """Expected profit per £1 backed at `odds` with win probability p, after commission."""
    return p * (odds - 1.0) * (1.0 - commission) - (1.0 - p)


def kelly_fraction_of_bank(p: float, odds: float, commission: float = COMMISSION) -> float:
    b = (odds - 1.0) * (1.0 - commission)
    return max((p * b - (1.0 - p)) / b, 0.0) if b > 0 else 0.0


def implied(back: Optional[float], lay: Optional[float], ltp: Optional[float]) -> Optional[float]:
    """= odds_recorder.runner_implied_prob: probability-space midpoint of best back/lay."""
    ps = [1.0 / p for p in (back, lay) if p and p > 1.0]
    if ps:
        return sum(ps) / len(ps)
    if ltp and ltp > 1.0:
        return 1.0 / ltp
    return None


@dataclass
class Book:
    """One Betfair price snapshot of the two runners, oriented chase / opponent."""
    ts: float
    status: str
    chase_back: Optional[float]
    chase_back_size: float
    chase_lay: Optional[float]
    opp_back: Optional[float]
    opp_back_size: float
    opp_lay: Optional[float]
    chase_ltp: Optional[float] = None
    opp_ltp: Optional[float] = None

    @property
    def p_chase(self) -> Optional[float]:
        pc = implied(self.chase_back, self.chase_lay, self.chase_ltp)
        po = implied(self.opp_back, self.opp_lay, self.opp_ltp)
        if pc is None or po is None or pc + po <= 0:
            return None
        return pc / (pc + po)


@dataclass
class MatchState:
    """What the bettor tracks per live market between decisions."""
    bets: int = 0
    last_bet_ts: float = -1e18
    exposure: float = 0.0
    last_suspended_ts: float = -1e18
    chase_target: Optional[int] = None
    chase_limit: Optional[float] = None
    revised: bool = False
    p_mkt_at_last_ball: Optional[float] = None
    last_ball_seen_ts: float = -1e18
    last_feed_ok_ts: float = -1e18
    notes: dict = field(default_factory=dict)


@dataclass
class Decision:
    action: str                    # "bet" | "skip"
    reason: str = ""
    side: Optional[str] = None     # "chase" | "opp"
    odds: Optional[float] = None
    p_blend: Optional[float] = None
    p_side: Optional[float] = None
    ev: Optional[float] = None
    stake: float = 0.0
    kelly_stake: float = 0.0


def decide(coefs: dict, p_model: float, book: Book, ms: MatchState, bankroll: float, now: float,
           balls_faced: int, chase_over: bool = False) -> Decision:
    """The full rule for one evaluation. Never raises on missing prices -- returns a skip."""
    p_mkt = book.p_chase
    if book.status != "OPEN":
        return Decision("skip", f"market {book.status.lower() or 'not open'}")
    if now - ms.last_suspended_ts < SUSPEND_GRACE_S:
        return Decision("skip", f"reopened {now - ms.last_suspended_ts:.0f}s ago (< {SUSPEND_GRACE_S:.0f}s)")
    if ms.revised:
        return Decision("skip", "target/overs revised during the chase (rain/DLS)")
    if now - ms.last_feed_ok_ts > FEED_STALE_S:
        return Decision("skip", f"ESPN feed not read for {now - ms.last_feed_ok_ts:.0f}s")
    if balls_faced < 1:
        return Decision("skip", "chase not started")
    if chase_over:
        return Decision("skip", "chase decided on the scoreboard")
    if p_mkt is None:
        return Decision("skip", "no two-sided price")
    if not MIN_P <= p_mkt <= MAX_P:
        return Decision("skip", f"market P(chase) {p_mkt:.3f} outside [{MIN_P}, {MAX_P}]")
    if ms.p_mkt_at_last_ball is not None and abs(p_mkt - ms.p_mkt_at_last_ball) >= STALE_MOVE:
        return Decision("skip", f"market moved {p_mkt - ms.p_mkt_at_last_ball:+.3f} since ESPN's last ball (model stale)")

    pb = blend_prob(coefs, p_mkt, p_model)
    cand = []
    if book.chase_back and book.chase_back > 1.0:
        cand.append(("chase", book.chase_back, pb, book.chase_back_size))
    if book.opp_back and book.opp_back > 1.0:
        cand.append(("opp", book.opp_back, 1.0 - pb, book.opp_back_size))
    if not cand:
        return Decision("skip", "no back price", p_blend=pb)
    side, odds, p_side, size = max(cand, key=lambda c: ev(c[2], c[1]))
    e = ev(p_side, odds)
    base = dict(side=side, odds=odds, p_blend=pb, p_side=p_side, ev=e)
    if e < EV_MIN:
        return Decision("skip", f"EV {e:+.1%} < {EV_MIN:.0%}", **base)
    if ms.bets >= MAX_BETS_PER_MATCH:
        return Decision("skip", f"max {MAX_BETS_PER_MATCH} bets reached", **base)
    if now - ms.last_bet_ts < COOLDOWN_S:
        return Decision("skip", f"cooldown ({now - ms.last_bet_ts:.0f}s of {COOLDOWN_S:.0f}s)", **base)
    k = kelly_fraction_of_bank(p_side, odds) * KELLY_FRACTION * bankroll
    stake = min(k, MAX_STAKE, float(size or 0.0), max(MATCH_EXPOSURE * bankroll - ms.exposure, 0.0))
    stake = math.floor(stake * 100) / 100
    if stake < MIN_STAKE:
        why = ("not enough matched at the price" if (size or 0) < MIN_STAKE else
               "match exposure cap" if MATCH_EXPOSURE * bankroll - ms.exposure < MIN_STAKE else "stake below £1")
        return Decision("skip", why, kelly_stake=k, **base)
    return Decision("bet", "", stake=stake, kelly_stake=k, **base)
