"""
Tests for src/analysis/chase_context_features.py (markdowns/betting/inplay_blend_features_plan.md).

The features are only worth screening if they are point-in-time: the value on delivery k may use
deliveries 0..k and pre-match facts, nothing else. This file checks that directly.

  1. hand-computed bowling features on a synthetic chase (quota, shortfall, best-first allocation);
  2. truncation invariance: deleting every delivery after k leaves row k unchanged
     (pure function, and end to end through add_bowling on real matches);
  3. rating leakage: removing this match's own rating rows and every later one changes nothing,
     because ratings come from strictly earlier dates;
  4. no bowler is ever credited more than his quota of legal balls.

    py tests/test_chase_context_features.py
    py tests/test_chase_context_features.py --skip-data     # synthetic tests only (no parquet needed)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import chase_context_features as ccf  # noqa: E402

NAMES = list(ccf.BOWLING_FEATURES)
BAT = list(ccf.BATTING_FEATURES) + list(ccf.BATTING_DIAGNOSTICS)
WK = list(ccf.WICKET_FEATURES)
ALL_FEATURES = NAMES + BAT + WK


def _synthetic():
    """Over 1 by A, over 2 by B, over 3 by A; quota 12 balls (2 overs) so A is bowled out after over 3.
    A=1600 (known), B=1550 (known), C=1500 (known), D unknown part-timer. 30-ball chase."""
    bowler = [0] * 6 + [1] * 6 + [0] * 6
    legal = [1] * 18
    R = [30 - (k + 1) for k in range(18)]
    return dict(bowler_idx=bowler, legal=legal, balls_remaining=R,
                rating=[1600.0, 1550.0, 1500.0, 1500.0], known=[True, True, True, False], quota_balls=12)


def test_synthetic_hand_computed():
    f = ccf.bowling_features(**_synthetic())
    # after ball 0 (k=0): R=29. quota left A 11, B 12, C 12 -> best-first: A 11, B 12, C 6 -> value
    k = 0
    exp_q = (11 * 1600 + 12 * 1550 + 6 * 1500) / 29
    assert abs(f["bowl_quality_remaining"][k] - exp_q) < 1e-9, f["bowl_quality_remaining"][k]
    assert f["best_bowler_balls_left"][k] == 11
    assert f["quota_shortfall"][k] == 0
    assert f["bowl_quality_vs_spent"][k] == exp_q - 1600          # only A has bowled
    # after ball 17 (A has bowled 12 legal balls = bowled out): R=12, pool left B 6, C 12, A 0
    k = 17
    assert f["best_bowler_balls_left"][k] == 0                     # the best known bowler (A) is done
    exp_q = (6 * 1550 + 6 * 1500) / 12
    assert abs(f["bowl_quality_remaining"][k] - exp_q) < 1e-9
    assert f["quota_shortfall"][k] == 0
    spent = (12 * 1600 + 6 * 1550) / 18
    assert abs(f["bowl_quality_vs_spent"][k] - (exp_q - spent)) < 1e-9


def test_shortfall_and_part_timers():
    kw = _synthetic()
    kw["known"] = [True, False, False, False]                     # only A is a regular bowler
    f = ccf.bowling_features(**kw)
    # k=0: R=29, A has 11 left -> 18 balls must come from part-timers at 1500
    assert f["quota_shortfall"][0] == 18
    assert abs(f["bowl_quality_remaining"][0] - (11 * 1600 + 18 * 1500) / 29) < 1e-9
    nobody = ccf.bowling_features(**{**_synthetic(), "known": [False] * 4})
    assert (nobody["quota_shortfall"] == np.array([29 - k for k in range(18)])).all()
    assert (nobody["best_bowler_balls_left"] == 0).all()
    assert np.allclose(nobody["bowl_quality_remaining"], 1500.0)


def test_wides_do_not_use_quota():
    kw = _synthetic()
    kw["legal"] = [0] + [1] * 17                                   # first delivery is a wide
    f = ccf.bowling_features(**kw)
    assert f["bowl_quality_vs_spent"][0] == 0.0                    # no legal ball bowled yet
    assert f["best_bowler_balls_left"][0] == 12                    # quota untouched by the wide


def test_truncation_invariance_pure():
    rng = np.random.default_rng(1)
    n, J = 120, 9
    bowler = np.repeat(rng.permutation(J)[:5], 24)[:n]
    legal = (rng.random(n) > 0.06).astype(int)
    R = np.maximum(120 - np.cumsum(legal), 0)
    rating = rng.normal(1550, 80, J)
    known = rng.random(J) > 0.3
    full = ccf.bowling_features(bowler, legal, R, rating, known, 24)
    for k in (0, 5, 17, 60, 99, n - 1):
        part = ccf.bowling_features(bowler[:k + 1], legal[:k + 1], R[:k + 1], rating, known, 24)
        for name in NAMES:
            assert abs(part[name][k] - full[name][k]) < 1e-9, (name, k, part[name][k], full[name][k])


def _context():
    p = ccf.context_path("t20")
    if not p.exists():
        raise SystemExit(f"{p} missing: run `py -m src.analysis.chase_context_features --fmt t20` first")
    c = pd.read_parquet(p)
    if not set(ALL_FEATURES) <= set(c.columns):
        raise SystemExit("context file is missing feature columns: rebuild it (--reuse-base is enough)")
    return c


def test_end_to_end_truncation(n_matches=60, seed=7):
    """Cut each sampled chase after a random ball, recompute through add_bowling, compare to the full run."""
    c = _context()
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    worst = 0.0
    parts = []
    for m in ids:
        g = c[c["match_id"] == m]
        k = int(rng.integers(0, len(g)))
        parts.append(g.iloc[:k + 1])
    cut = pd.concat(parts, ignore_index=True)
    redone, _ = ccf.add_bowling(cut[base_cols], "t20")
    merged = redone.merge(c[ccf.KEY + NAMES], on=ccf.KEY, suffixes=("", "_full"))
    assert len(merged) == len(cut)
    for name in NAMES:
        worst = max(worst, float((merged[name] - merged[name + "_full"]).abs().max()))
    assert worst < 1e-9, f"features changed when later deliveries were removed (max diff {worst:.3g})"
    print(f"  end-to-end truncation: {len(cut):,} rows over {n_matches} matches, max diff {worst:.2g}")


def test_ratings_ignore_this_match_and_later(n_matches=40, seed=11):
    """Drop every rating row dated on/after the match (this match's own rows and all later ones): the
    features must not move, because the lookup only reads strictly earlier dates."""
    c = _context()
    ratings = ccf.load_bowler_ratings("t20")
    meta = pd.read_parquet(ROOT / "data/processed/t20_match_metadata.parquet", columns=["match_id", "date"])
    meta["match_id"] = meta["match_id"].astype(str)
    meta["date"] = pd.to_datetime(meta["date"])
    dates = meta.set_index("match_id")["date"]
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    worst = 0.0
    for m in ids:
        g = c[c["match_id"] == m]
        trimmed = ratings[ratings["date"] < dates[m]]
        redone, _ = ccf.add_bowling(g[base_cols], "t20", ratings=trimmed)
        for name in NAMES:
            worst = max(worst, float(np.abs(redone[name].values - g[name].values).max()))
    assert worst < 1e-9, f"features read ratings dated on/after the match (max diff {worst:.3g})"
    print(f"  rating leakage: {n_matches} matches, max diff {worst:.2g}")


def test_quota_respected():
    """No bowler is credited more than a quota of LEGAL balls in the chase frame; the features stay in range."""
    c = _context()
    legal = c.groupby("match_id")["balls_faced"].diff().fillna(c["balls_faced"]).clip(0, 1)
    per = legal.groupby([c["match_id"], c["bowler"]]).sum().rename("b").reset_index()
    to = c.drop_duplicates("match_id").set_index("match_id")["target_overs"]
    quota = per["match_id"].map(to).map(lambda t: 24 if pd.isna(t) else ccf.rain_quota(t, 6))
    over = per[per["b"] > quota]
    # Full-length chases: a handful of Cricsheet scoring quirks (a 7th legal ball in an over) put a bowler one
    # ball over; anything beyond that is a real problem. Rain-reduced chases are only reported: overs cut
    # AFTER the chase began are labelled with the final length from ball 1, so quotas there can look too small.
    full = per["match_id"].map(to).isna() | (per["match_id"].map(to) >= 20)
    gross_full = over[full[over.index] & (per.loc[over.index, "b"] > quota[over.index] + 1)]
    gross_red = over[~full[over.index] & (per.loc[over.index, "b"] > quota[over.index] + 1)]
    print(f"  match-bowlers over quota: {len(over)} of {len(per):,}; more than a ball over: "
          f"{len(gross_full)} in full-length chases, {len(gross_red)} in rain-reduced chases (reported only)")
    assert len(gross_full) == 0, f"{len(gross_full)} bowlers more than a ball over quota, e.g. {gross_full.head(3).to_dict('records')}"
    assert c["best_bowler_balls_left"].between(0, 24).all()
    assert (c["quota_shortfall"] >= 0).all() and (c["quota_shortfall"] <= c["balls_remaining"] + 1e-9).all()
    assert c[NAMES].notna().all().all()


# ----------------------------------------------------------------------------------------------
# Phase 2: batting depth
# ----------------------------------------------------------------------------------------------
def _bat_synthetic(exp_pos=(1, 2, 3, 4, 5)):
    """XI of 5 (+1 outsider who bats but is not in the XI). Striker / non-striker per delivery:
    k0,k1: 0 & 1 | k2: 2 & 1 (player 2 comes in) | k3: 2 & 3 (player 3 comes in)."""
    return dict(batter_idx=[0, 0, 2, 2], non_striker_idx=[1, 1, 1, 3],
                rating=[1600.0, 1550.0, 1500.0, 1450.0, 1650.0, 1700.0], exp_pos=list(exp_pos) + [6],
                in_xi=[True] * 5 + [False])


def test_bat_synthetic_hand_computed():
    f = ccf.batting_features(**_bat_synthetic())
    # k0: seen {0,1}; yet 2,3,4 in expected order -> next 1500, next3 mean (1500+1450+1650)/3
    d3 = (1500 + 1450 + 1650) / 3
    assert f["n_yet_to_bat"][0] == 3 and f["next_batter_elo"][0] == 1500
    assert abs(f["depth_elo_next3"][0] - d3) < 1e-9
    assert abs(f["depth_quality_in_hand"][0] - 150) < 1e-9                   # only player 4 is above 1500
    assert abs(f["crease_vs_depth"][0] - ((1600 + 1550) / 2 - d3)) < 1e-9
    # k2: player 2 has come in -> yet {3, 4}
    assert f["n_yet_to_bat"][2] == 2 and f["next_batter_elo"][2] == 1450
    assert abs(f["depth_elo_next3"][2] - 1550) < 1e-9
    assert abs(f["crease_vs_depth"][2] - ((1500 + 1550) / 2 - 1550)) < 1e-9
    # k3: yet {4}; the outsider (not in the XI) never counts as yet to bat
    assert f["n_yet_to_bat"][3] == 1 and f["next_batter_elo"][3] == 1650 and f["depth_elo_next3"][3] == 1650


def test_bat_ties_and_empty():
    kw = _bat_synthetic(exp_pos=(1, 2, 3, 4, 4))                              # 3 and 4 tie on expected position
    f = ccf.batting_features(**kw)
    assert f["next_batter_elo"][2] == 1650                                    # higher rating of the tie goes first
    allseen = ccf.batting_features(batter_idx=[0, 1, 2, 3, 4], non_striker_idx=[1, 2, 3, 4, 0],
                                   rating=[1600.0] * 5, exp_pos=[1, 2, 3, 4, 5], in_xi=[True] * 5)
    assert allseen["n_yet_to_bat"][-1] == 0 and allseen["next_batter_elo"][-1] == 1500.0
    assert allseen["depth_elo_next3"][-1] == 1500.0 and allseen["depth_quality_in_hand"][-1] == 0.0


def test_bat_truncation_invariance_pure():
    rng = np.random.default_rng(3)
    n, J = 110, 12
    order = rng.permutation(J)
    batter = np.array([order[min(i // 12, J - 1)] for i in range(n)])
    non_striker = np.array([order[min(i // 12 + 1, J - 1)] for i in range(n)])
    rating, exp_pos = rng.normal(1550, 90, J), rng.integers(1, 12, J).astype(float)
    in_xi = np.arange(J) < 11
    full = ccf.batting_features(batter, non_striker, rating, exp_pos, in_xi)
    for k in (0, 7, 40, 80, n - 1):
        part = ccf.batting_features(batter[:k + 1], non_striker[:k + 1], rating, exp_pos, in_xi)
        for name in BAT:
            assert abs(part[name][k] - full[name][k]) < 1e-9, (name, k)


def test_bat_end_to_end_truncation(n_matches=60, seed=21):
    c = _context()
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    cut = pd.concat([c[c["match_id"] == m].iloc[:int(rng.integers(0, (c["match_id"] == m).sum())) + 1] for m in ids],
                    ignore_index=True)
    redone, _ = ccf.add_batting(cut[base_cols], "t20")
    merged = redone.merge(c[ccf.KEY + BAT], on=ccf.KEY, suffixes=("", "_full"))
    assert len(merged) == len(cut)
    worst = max(float((merged[n] - merged[n + "_full"]).abs().max()) for n in BAT)
    assert worst < 1e-9, f"batting features changed when later deliveries were removed (max diff {worst:.3g})"
    print(f"  batting end-to-end truncation: {len(cut):,} rows over {n_matches} matches, max diff {worst:.2g}")


def test_bat_ratings_and_positions_ignore_this_match_and_later(n_matches=40, seed=23):
    """Trim BOTH the batter-rating table and the batting-position table to dates strictly before the match
    (this match's own rows and everything later removed): the features must not move."""
    c = _context()
    ratings, positions = ccf.load_batter_ratings("t20"), ccf.load_batting_positions("t20")
    meta = pd.read_parquet(ROOT / "data/processed/t20_match_metadata.parquet", columns=["match_id", "date"])
    meta["match_id"] = meta["match_id"].astype(str)
    dates = pd.to_datetime(meta.set_index("match_id")["date"])
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    worst = 0.0
    for m in ids:
        g = c[c["match_id"] == m]
        redone, _ = ccf.add_batting(g[base_cols], "t20", ratings=ratings[ratings["date"] < dates[m]],
                                    positions=positions[positions["date"] < dates[m]])
        for name in BAT:
            worst = max(worst, float(np.abs(redone[name].values - g[name].values).max()))
    assert worst < 1e-9, f"batting features read data dated on/after the match (max diff {worst:.3g})"
    print(f"  batting leakage: {n_matches} matches, max diff {worst:.2g}")


def test_bat_identities():
    """Every batter who appears is in the chasing XI, and the yet-to-bat count follows the wickets: on a ball with
    no wicket, in a match with an 11-man XI, n_yet_to_bat = 9 - wickets_lost (the two at the crease + those out)."""
    c = _context()
    meta = pd.read_parquet(ROOT / "data/processed/t20_match_metadata.parquet", columns=["match_id", "team_2_players"])
    meta["match_id"] = meta["match_id"].astype(str)
    size = meta.set_index("match_id")["team_2_players"].fillna("").map(lambda s: len([x for x in s.split(",") if x.strip()]))
    outside = 0
    xi_map = meta.set_index("match_id")["team_2_players"]
    for m, g in c.groupby("match_id", sort=False):
        xi = set(x.strip() for x in str(xi_map.at[m]).split(","))
        outside += len((set(g["batter"]) | set(g["non_striker"])) - xi)
    assert outside == 0, f"{outside} batters outside the chasing XI"
    wnow = c.groupby("match_id")["wickets_lost"].diff().fillna(c["wickets_lost"])
    sel = (wnow == 0) & (c["match_id"].map(size) == 11)
    ok = (c.loc[sel, "n_yet_to_bat"] == 9 - c.loc[sel, "wickets_lost"]).mean()
    print(f"  n_yet_to_bat == 9 - wickets_lost on {sel.sum():,} no-wicket rows of 11-man XIs: {ok:.2%}")
    assert ok >= 0.98, f"only {ok:.2%} agree"
    assert (c["n_yet_to_bat"] >= 0).all() and c[BAT].notna().all().all()


# ----------------------------------------------------------------------------------------------
# Phase 3: wicket context
# ----------------------------------------------------------------------------------------------
def _wk_synthetic():
    """k0: 0 & 1, 1 run | k1: 1 & 0, dot | k2: 0 & 1, 4 runs and player 0 is OUT | k3: 2 & 1 (2 is new), dot
    | k4: a wide by 2 (not a legal ball). Ratings: 0 = 1600, 1 = 1550, 2 = 1480."""
    return dict(batter_idx=[0, 1, 0, 2, 2], non_striker_idx=[1, 0, 1, 1, 1], legal=[1, 1, 1, 1, 0],
                runs_bat=[1, 0, 4, 0, 0], out_idx=[-1, -1, 0, -1, -1], rating=[1600.0, 1550.0, 1480.0])


def test_wk_synthetic_hand_computed():
    f = ccf.wicket_features(**_wk_synthetic())
    # before the first wicket everything about "the last wicket" is 0
    assert f["last_out_elo_dev"][0] == 0 and f["last_out_balls"][1] == 0 and f["last_out_runs"][1] == 0
    assert f["striker_balls_faced"][0] == 1 and f["non_striker_balls_faced"][0] == 0
    assert f["striker_balls_faced"][1] == 1 and f["non_striker_balls_faced"][1] == 1      # 1 has faced k1, 0 faced k0
    # k2: player 0 out having faced k0 and k2 (2 balls) for 1 + 4 runs; no fade yet
    assert f["striker_balls_faced"][2] == 2 and f["non_striker_balls_faced"][2] == 1
    assert f["last_out_elo_dev"][2] == 100 and f["last_out_balls"][2] == 2 and f["last_out_runs"][2] == 5
    # k3: one legal ball later -> faded by 0.5 ** (1 / 12); the new batter (2) has faced 1 ball
    d = 0.5 ** (1 / ccf.WICKET_HALF_LIFE)
    assert abs(f["last_out_elo_dev"][3] - 100 * d) < 1e-9 and abs(f["last_out_balls"][3] - 2 * d) < 1e-9
    assert f["striker_balls_faced"][3] == 1 and f["new_batter_flag"][3] == 1
    # k4: a wide is not a legal ball: no extra fade, and the batter (2) faces no ball
    assert abs(f["last_out_runs"][4] - 5 * d) < 1e-9 and f["striker_balls_faced"][4] == 1


def test_wk_new_batter_flag_clears():
    n = 8
    kw = dict(batter_idx=[0] * n, non_striker_idx=[1] * n, legal=[1] * n, runs_bat=[0] * n, out_idx=[-1] * n,
              rating=[1500.0, 1500.0])
    f = ccf.wicket_features(**kw)
    assert f["new_batter_flag"][0] == 1
    assert f["non_striker_balls_faced"][-1] == 0 and f["new_batter_flag"][-1] == 1      # the non-striker never faced a ball
    kw["batter_idx"] = [0, 1] * (n // 2)
    f = ccf.wicket_features(**kw)
    assert f["striker_balls_faced"][-1] == 4 and f["new_batter_flag"][-1] == 1
    n2 = 14
    f = ccf.wicket_features(batter_idx=[0, 1] * (n2 // 2), non_striker_idx=[1, 0] * (n2 // 2), legal=[1] * n2,
                            runs_bat=[0] * n2, out_idx=[-1] * n2, rating=[1500.0, 1500.0])
    assert f["new_batter_flag"][-1] == 0                                                 # both have faced 7


def test_wk_truncation_invariance_pure():
    rng = np.random.default_rng(9)
    n, J = 100, 7
    batter = rng.integers(0, J, n)
    non_striker = (batter + 1) % J
    legal = (rng.random(n) > 0.05).astype(int)
    runs = rng.integers(0, 7, n)
    out = np.where(rng.random(n) < 0.08, batter, -1)
    rating = rng.normal(1550, 80, J)
    full = ccf.wicket_features(batter, non_striker, legal, runs, out, rating)
    for k in (0, 6, 33, 70, n - 1):
        part = ccf.wicket_features(batter[:k + 1], non_striker[:k + 1], legal[:k + 1], runs[:k + 1], out[:k + 1], rating)
        for name in WK:
            assert abs(part[name][k] - full[name][k]) < 1e-9, (name, k)


def test_wk_end_to_end_truncation(n_matches=60, seed=31):
    c = _context()
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    cut = pd.concat([c[c["match_id"] == m].iloc[:int(rng.integers(0, (c["match_id"] == m).sum())) + 1] for m in ids],
                    ignore_index=True)
    redone, _ = ccf.add_wicket(cut[base_cols], "t20")
    merged = redone.merge(c[ccf.KEY + WK], on=ccf.KEY, suffixes=("", "_full"))
    assert len(merged) == len(cut)
    worst = max(float((merged[n] - merged[n + "_full"]).abs().max()) for n in WK)
    assert worst < 1e-9, f"wicket features changed when later deliveries were removed (max diff {worst:.3g})"
    print(f"  wicket end-to-end truncation: {len(cut):,} rows over {n_matches} matches, max diff {worst:.2g}")


def test_wk_ratings_ignore_this_match_and_later(n_matches=40, seed=33):
    c = _context()
    ratings = ccf.load_batter_ratings("t20")
    meta = pd.read_parquet(ROOT / "data/processed/t20_match_metadata.parquet", columns=["match_id", "date"])
    meta["match_id"] = meta["match_id"].astype(str)
    dates = pd.to_datetime(meta.set_index("match_id")["date"])
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base_cols = [x for x in c.columns if x not in ALL_FEATURES]
    worst = 0.0
    for m in ids:
        g = c[c["match_id"] == m]
        redone, _ = ccf.add_wicket(g[base_cols], "t20", ratings=ratings[ratings["date"] < dates[m]])
        worst = max(worst, max(float(np.abs(redone[n].values - g[n].values).max()) for n in WK))
    assert worst < 1e-9, f"wicket features read ratings dated on/after the match (max diff {worst:.3g})"
    print(f"  wicket rating leakage: {n_matches} matches, max diff {worst:.2g}")


def test_wk_alignment_with_raw_record():
    """The raw per-delivery table must line up with the state frame: every row has a raw delivery, the raw striker
    equals the frame's batter, a raw wicket coincides with wickets_lost stepping up, and every dismissed batter is
    a known player. Small residuals exist (~0.06% of rows, isolated matches where the frame has striker and
    non-striker swapped; measured 2026-11-20), so thresholds, not equality."""
    c = _context()
    base = c[[x for x in c.columns if x not in ALL_FEATURES]]
    _, st = ccf.add_wicket(base, "t20")
    print(f"  alignment: {st}")
    assert st["no_raw"] == 0 and st["dismissed_unmatched"] == 0
    assert st["striker_mismatch"] <= 0.001 * st["rows"], st
    assert st["wicket_mismatch"] <= 0.0005 * st["rows"], st
    # and the dismissed batter really is one of the pair at the crease on a wicket ball, for nearly every wicket
    raw = ccf.load_chase_deliveries("t20")
    w = raw[raw["wicket_raw"] > 0].merge(c[ccf.KEY + ["batter", "non_striker"]], on=ccf.KEY)
    inpair = ((w["player_out"] == w["batter"]) | (w["player_out"] == w["non_striker"])).mean()
    print(f"  dismissed batter is the striker or non-striker on {inpair:.2%} of {len(w):,} wickets")
    assert inpair >= 0.995


def test_lookups_independent_of_table_row_order(n_matches=400, seed=5):
    """The as-of lookups must not depend on how the rating / position tables happen to be ordered. A player can
    have two rows on one date (two matches in a day); an unstable sort once made the pick arbitrary, changing the
    features of ~2% of matches (found 2026-11-20). Shuffle every input table and require identical output."""
    c = _context()
    rng = np.random.default_rng(seed)
    ids = rng.choice(c["match_id"].unique(), n_matches, replace=False)
    base = c[c["match_id"].isin(ids)][[x for x in c.columns if x not in ALL_FEATURES]]
    shuf = lambda t: t.sample(frac=1.0, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    b1, _ = ccf.add_bowling(base, "t20")
    b2, _ = ccf.add_bowling(base, "t20", ratings=shuf(ccf.load_bowler_ratings("t20")))
    a1, _ = ccf.add_batting(base, "t20")
    a2, _ = ccf.add_batting(base, "t20", ratings=shuf(ccf.load_batter_ratings("t20")),
                            positions=shuf(ccf.load_batting_positions("t20")))
    w1, _ = ccf.add_wicket(base, "t20")
    w2, _ = ccf.add_wicket(base, "t20", ratings=shuf(ccf.load_batter_ratings("t20")),
                           deliveries=shuf(ccf.load_chase_deliveries("t20")))
    worst = max([float(np.abs(b1[n].values - b2[n].values).max()) for n in NAMES] +
                [float(np.abs(a1[n].values - a2[n].values).max()) for n in BAT] +
                [float(np.abs(w1[n].values - w2[n].values).max()) for n in WK])
    assert worst < 1e-9, f"features depend on the row order of the input tables (max diff {worst:.3g})"
    print(f"  row-order independence: {n_matches} matches, max diff {worst:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()
    tests = [test_synthetic_hand_computed, test_shortfall_and_part_timers, test_wides_do_not_use_quota,
             test_truncation_invariance_pure, test_bat_synthetic_hand_computed, test_bat_ties_and_empty,
             test_bat_truncation_invariance_pure, test_wk_synthetic_hand_computed, test_wk_new_batter_flag_clears,
             test_wk_truncation_invariance_pure]
    if not args.skip_data:
        tests += [test_end_to_end_truncation, test_ratings_ignore_this_match_and_later, test_quota_respected,
                  test_bat_end_to_end_truncation, test_bat_ratings_and_positions_ignore_this_match_and_later,
                  test_bat_identities, test_wk_end_to_end_truncation, test_wk_ratings_ignore_this_match_and_later,
                  test_wk_alignment_with_raw_record, test_lookups_independent_of_table_row_order]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
