"""
Map Cricsheet Test deliveries (no timestamps) onto the Betfair in-play clock
(test_match_win_predictor_plan.md, Phase 9). Research use only.

What the market gives: BASIC prices arrive on a one-minute grid, and a Test market flips in-play at the
start of each day's play and back at stumps, so the in-play flag marks the days. Everything is done on a
"play clock" with the overnight gaps removed.

What is unknown: which ball each minute belongs to. Three steps, none of which uses a probability LEVEL
to choose a position (that would bias the alignment toward agreement between model and market):

 1. Coarse map: deliveries are spread evenly over the match's total in-play time.
 2. Per-innings shift: the offset (up to +-90 minutes) at which the market's sharpest falls in the batting
    side's price line up best with the innings' wickets. Lunch, tea and rain make the even spread wrong by
    tens of minutes, so this comes first.
 3. Wicket anchors, as in src/analysis/inplay_alignment.py: each wicket, in order, is matched to the
    sharpest fall in the batting side's price near where the map expects it, and the ball -> time map is
    piecewise linear through the anchors. The model's own drop only sizes how big a fall must be to count
    (so a quiet minute can't be mistaken for a wicket).

align_match() returns a time for every delivery and how many wickets found an anchor.
"""
import numpy as np

SEARCH_MIN = 12.0          # +- minutes around the expected time to look for a wicket's fall
SHIFT_MAX_MIN = 90.0
SHIFT_STEP_MIN = 2.0
SHIFT_WINDOW_MIN = 2.5     # a wicket "matches" a fall within this many minutes at a trial shift
MIN_DROP = 0.012
REL_DROP = 0.4
DROP_CAP = 0.15            # one huge fall shouldn't decide a shift on its own
MS = 60000.0


class PlayClock:
    """Real market time (ms) <-> play time with the out-of-play gaps removed."""

    def __init__(self, status_ts, status_inplay, last_ts):
        starts, ends, open_at = [], [], None
        for t, ip in zip(status_ts, status_inplay):
            if ip and open_at is None:
                open_at = t
            elif not ip and open_at is not None:
                starts.append(open_at)
                ends.append(t)
                open_at = None
        if open_at is not None:
            starts.append(open_at)
            ends.append(max(last_ts, open_at))
        self.starts, self.ends = np.array(starts, float), np.array(ends, float)
        length = self.ends - self.starts
        self.before = np.r_[0.0, np.cumsum(length)][:-1]
        self.total = float(length.sum())

    def compress(self, t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(self.starts, t, side="right") - 1, 0, len(self.starts) - 1)
        return self.before[i] + np.clip(t - self.starts[i], 0.0, self.ends[i] - self.starts[i])

    def inside(self, t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(self.starts, t, side="right") - 1, 0, len(self.starts) - 1)
        return (t >= self.starts[i]) & (t <= self.ends[i])

    def expand(self, c):
        c = np.asarray(c, float)
        i = np.clip(np.searchsorted(self.before, c, side="right") - 1, 0, len(self.starts) - 1)
        return self.starts[i] + np.clip(c - self.before[i], 0.0, self.ends[i] - self.starts[i])


def _shift_for(wicket_idx, n, start, end, ts, drops, max_wickets=12):
    """Offset (ms) that best lines wickets up with the market's falls, and how clear that was (0..1)."""
    if len(wicket_idx) < 2 or len(ts) == 0:
        return 0.0, 0.0
    expected = start + (np.asarray(wicket_idx, float) / max(n - 1, 1)) * (end - start)
    shifts = np.arange(-SHIFT_MAX_MIN, SHIFT_MAX_MIN + 1e-9, SHIFT_STEP_MIN) * MS
    half = SHIFT_WINDOW_MIN * MS
    falls = np.clip(-drops, 0.0, DROP_CAP)
    scores = np.zeros(len(shifts))
    for j, s in enumerate(shifts):
        lo = np.searchsorted(ts, expected + s - half, side="left")
        hi = np.searchsorted(ts, expected + s + half, side="right")
        scores[j] = sum(falls[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi))
    best = int(np.argmax(scores))
    clarity = float((scores[best] - np.median(scores)) / (scores[best] + 1e-9))
    return float(shifts[best]), clarity


def align_innings(p_bat, wickets, start, end, ts, mk_bat, use_shift=True, use_anchors=True):
    """Times (ms, play clock) for one innings' deliveries, plus (anchored wickets, wickets, shift minutes, clarity)."""
    n = len(p_bat)
    drops = np.diff(mk_bat, prepend=mk_bat[0]) if len(mk_bat) else np.array([])
    wicket_idx = [int(i) for i in np.flatnonzero(wickets) if 0 < i < n - 1]
    shift, clarity = _shift_for(wicket_idx, n, start, end, ts, drops) if use_shift else (0.0, 0.0)
    anchors = [(0, start + shift), (n - 1, end + shift)]
    used, found = set(), 0

    def interp(k):
        a = sorted(anchors)
        return float(np.interp(k, [x for x, _ in a], [y for _, y in a]))

    if use_anchors:
        for k in wicket_idx:
            expected = interp(k)
            prev = max(t for i, t in anchors if i < k)
            nxt = min(t for i, t in anchors if i > k)
            need = max(MIN_DROP, REL_DROP * max(float(p_bat[k - 1] - p_bat[k]), 0.0))
            window = (ts >= max(prev, expected - SEARCH_MIN * MS)) & (ts <= min(nxt, expected + SEARCH_MIN * MS))
            cand = [j for j in np.flatnonzero(window) if j not in used and -drops[j] >= need]
            if not cand:
                continue
            j = min(cand, key=lambda j: drops[j])
            used.add(j)
            anchors.append((k, float(ts[j]) - 0.5 * MS))   # the wicket fell during that minute
            found += 1
    a = sorted(anchors)
    xs, ys = np.array([x for x, _ in a], float), np.array([y for _, y in a], float)
    times = np.maximum.accumulate(np.interp(np.arange(n), xs, ys))
    return times, (found, len(wicket_idx), shift / MS, clarity)


def align_match(clock, ts_c, mk, innings, use_shift=True, use_anchors=True):
    """
    clock: PlayClock. ts_c: market tick times on the play clock (ascending). mk: (ticks, 3) market
    probabilities ordered (batted first, draw, batted second).
    innings: list of dicts with p_bat (model P(batting side wins) per delivery), wickets, bat_is_t1.
    Returns (times per innings on the play clock, per-innings diagnostics).
    """
    total = sum(len(x["p_bat"]) for x in innings)
    done, out, diag = 0, [], []
    for inn in innings:
        n = len(inn["p_bat"])
        start, end = clock.total * done / total, clock.total * (done + n) / total
        mk_bat = mk[:, 0] if inn["bat_is_t1"] else mk[:, 2]
        t, d = align_innings(inn["p_bat"], inn["wickets"], start, end, ts_c, mk_bat, use_shift, use_anchors)
        out.append(t)
        diag.append(d)
        done += n
    return out, diag
