"""
Map Cricsheet chase deliveries (no timestamps) onto the Betfair in-play clock
(markdowns/betting/betfair_historical_research_plan.md, Phase 5).

BASIC in-play prices arrive about once a minute. Wickets move the price sharply, so each
wicket in the chase is matched to the market's sharpest drop for the chasing side near where
the coarse timing expects it; the ball -> time map is then piecewise linear through those
anchors. The model's win probability is used only to size the EXPECTED drop at each wicket
(so a quiet minute can't be mistaken for a wicket) -- never to choose between candidate
minutes by level, which would bias the alignment toward agreement between model and market.

align_chase() returns a time (ms) for every chase delivery plus the anchors it found.
"""
import numpy as np

DECIDED = 0.985
SEARCH_MIN = 8.0          # +- minutes around the expected time to look for a wicket's drop
MIN_DROP = 0.015          # a candidate drop must be at least this ...
REL_DROP = 0.4            # ... and at least this share of the model's own drop at that wicket


def decided_ts(ts, p_chase, fallback):
    """First market time after which the price stays decided (>= DECIDED for one side)."""
    out = None
    last_side = None
    for t, p in zip(ts[::-1], p_chase[::-1]):
        if p >= DECIDED or p <= 1 - DECIDED:
            side = p >= 0.5
            if last_side is not None and side != last_side:
                break
            last_side, out = side, t
        else:
            break
    return out if out is not None else fallback


def model_decided_index(p_model):
    """First delivery after which the model stays decided on its final side."""
    n = len(p_model)
    k = n - 1
    final_side = p_model[-1] >= 0.5
    for i in range(n - 1, -1, -1):
        p = p_model[i]
        if (p >= DECIDED or p <= 1 - DECIDED) and (p >= 0.5) == final_side:
            k = i
        else:
            break
    return k


def align_innings(p_model, wickets, innings_start, innings_end, mk_ts, mk_p):
    """Any innings (first_innings_win_predictor_plan.md Phase 5): align_chase's method needs only
    P(BATTING side wins) for both model and market -- wickets push both down -- so it applies to
    the first innings unchanged. There the model is never "decided", so the last ball is pinned
    to innings_end (the estimated start of the break)."""
    return align_chase(p_model, wickets, innings_start, innings_end, mk_ts, mk_p)


def align_chase(p_model, wickets, chase_start, chase_end, mk_ts, mk_p):
    """
    p_model: model P(chasing side wins) after each chase delivery (len n).
    wickets: 1 where the delivery took a wicket.
    chase_start / chase_end: coarse estimates (ms) of the first delivery and of the moment the
        match was decided (the model's decided delivery is pinned to chase_end).
    mk_ts, mk_p: in-play market times (ms) and P(chasing side wins), ascending.
    Returns (times[n], anchors [(delivery index, ms)], n_wickets).
    """
    n = len(p_model)
    k_end = max(model_decided_index(p_model), 1)
    anchors = [(0, float(chase_start)), (k_end, float(chase_end))]
    mk_ts = np.asarray(mk_ts, float)
    mk_p = np.asarray(mk_p, float)
    drops = np.diff(mk_p, prepend=mk_p[0]) if len(mk_p) else np.array([])
    wicket_idx = [i for i in np.flatnonzero(wickets) if 0 < i < k_end]
    used = set()

    def interp(k):
        a = sorted(anchors)
        xs, ys = [x for x, _ in a], [y for _, y in a]
        return float(np.interp(k, xs, ys))

    for k in wicket_idx:
        expected = interp(k)
        prev = max((t for i, t in anchors if i < k), default=chase_start)
        nxt = min((t for i, t in anchors if i > k), default=chase_end)
        model_drop = max(float(p_model[k - 1] - p_model[k]), 0.0)
        need = max(MIN_DROP, REL_DROP * model_drop)
        window = (mk_ts >= max(prev, expected - SEARCH_MIN * 60000)) & \
                 (mk_ts <= min(nxt, expected + SEARCH_MIN * 60000))
        cand = [j for j in np.flatnonzero(window) if j not in used and -drops[j] >= need]
        if not cand:
            continue
        j = min(cand, key=lambda j: drops[j])               # sharpest drop for the chasing side
        used.add(j)
        anchors.append((k, float(mk_ts[j]) - 30000.0))      # the wicket fell during that minute
    a = sorted(anchors)
    xs, ys = np.array([x for x, _ in a], float), np.array([y for _, y in a], float)
    times = np.interp(np.arange(n), xs, ys)
    if n - 1 > k_end and len(a) >= 2:                       # after the decision: same pace
        pace = (ys[-1] - ys[0]) / max(xs[-1] - xs[0], 1)
        times[k_end + 1:] = ys[-1] + pace * (np.arange(k_end + 1, n) - k_end)
    return times, [x for x in a if x[0] not in (0, k_end)], len(wicket_idx)
