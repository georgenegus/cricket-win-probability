"""
Q8 (interview prep): expected first-innings total after five different first-ball events in an
"average" men's T20, from this repo's own models and data. Read-only: loads the cached t20
delivery-outcome model and first-innings regressor, never trains or writes to data/processed/.

Steps (see the print-outs / outputs/q8_first_ball.md):
  1. Synthetic "average" sides: each batting slot / attack rank = mean rating of everyone in it, venue at t20 par.
  2. Monte Carlo (simulate_innings, 10k sims) from each post-first-ball state, same seed each run;
     extra seeds give an empirical SE for each difference.
  3. First-innings regressor at the same states, averaged over real match contexts (OOF folds).
  4. Real data: first innings of full 20-over men's t20 matches grouped by first-delivery event,
     residual = final total - regressor's ball-0 prediction for that match.
  5. Reviews: only if the raw Cricsheet files carry a review field (they're checked, not assumed).

Outputs: outputs/q8_first_ball.md, .json (results), .docx (Word report) and _chart.png.

Usage:
    py scripts/q8_first_ball.py                 # full run (~15 min)
    py scripts/q8_first_ball.py --reps 0        # skip the replicate-seed SE runs
    py scripts/q8_first_ball.py --docx-only     # rebuild the Word report from the saved JSON
                                                # (needs: pip install python-docx)
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd

from src.data_processing.format_spec import spec
from src.data_processing.load_data import CricketDataLoader
from src.models.delivery_outcome_model import DeliveryOutcomeModel
from src.models.first_innings_predictor import FirstInningsPredictor
from src.simulation.innings_simulator import simulate_innings, ATTACK_SIZE

FMT = "t20"
FMT_SPEC = spec(FMT)
BPO = FMT_SPEC["balls_per_over"]
TOTAL_BALLS = FMT_SPEC["total_balls"]
PAR = FMT_SPEC["default_venue_score"]
QUESTION_PAR = 170.0
SEED = 20261101
N_SIMS = 10_000
RECENT_FROM = "2023-01-01"  # rating window for the "average player" means
PROCESSED = PROJECT_ROOT / "data" / "processed"

# Batting slots -> role, and attack workload ranks -> role (this script's operationalisation).
LINEUP_ROLES = {**{s: "batter" for s in range(1, 7)}, 7: "all-rounder", 8: "all-rounder",
                **{s: "bowler" for s in range(9, 12)}}
ATTACK_ROLES = {**{r: "bowler" for r in range(1, 5)}, 5: "all-rounder", 6: "all-rounder", 7: "part-timer"}

# The five events + baseline, as simulator start states (legal balls only; a wide uses none).
STATES = {
    "baseline": {"runs": 0, "wickets": 0, "legal_balls": 0},
    "a_b_six": {"runs": 6, "wickets": 0, "legal_balls": 1},
    "c_wide": {"runs": 1, "wickets": 0, "legal_balls": 0},
    "d_wicket": {"runs": 0, "wickets": 1, "legal_balls": 1},
    "e_dot": {"runs": 0, "wickets": 0, "legal_balls": 1},
}
EVENT_ROWS = [  # (label, state key, real-data group)
    ("(a) six, clean lofted drive", "a_b_six", "six"),
    ("(b) six, top edge off short ball", "a_b_six", "six"),
    ("(c) wide", "c_wide", "wide"),
    ("(d) wicket", "d_wicket", "wicket"),
    ("(e) LBW not out, review lost (0 runs)", "e_dot", "dot"),
]


def hr(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def load_data():
    deliveries = CricketDataLoader(str(PROJECT_ROOT / "data" / "raw"), format_type=FMT).load_all()
    meta = pd.read_parquet(PROCESSED / f"{FMT}_match_metadata.parquet")
    meta = meta[meta["gender"] == FMT_SPEC["gender"]].copy()
    meta["match_id"] = meta["match_id"].astype(str)
    deliveries["match_id"] = deliveries["match_id"].astype(str)
    deliveries = deliveries[deliveries["match_id"].isin(meta["match_id"])].copy()
    for col in ("batter", "non_striker", "bowler", "batting_team", "competition"):
        deliveries[col] = deliveries[col].astype(str)  # categoricals break merges/groupbys below
    deliveries["_seq"] = np.arange(len(deliveries))  # file order within an innings
    deliveries = deliveries.sort_values(["match_id", "innings", "over", "ball", "_seq"], kind="stable")
    deliveries["legal"] = ((deliveries["is_wide"] == 0) & (deliveries["is_noball"] == 0)).astype(int)
    players = pd.read_parquet(PROCESSED / f"{FMT}_player_elo_ratings.parquet")
    players["match_id"] = players["match_id"].astype(str)
    return deliveries, meta, players


def _rating_lookup(players, meta, role):
    """(match_id, player) -> that player's `role` rating for the match, falling back to their
    latest PRIOR rating (as extract_match_squads does for named players who didn't bat)."""
    dates = meta.set_index("match_id")["date"].pipe(pd.to_datetime, errors="coerce")
    p = players[players["role"] == role][["match_id", "player", "effective_elo", "recent_form"]].copy()
    p["player"] = p["player"].astype(str)
    p["date"] = p["match_id"].map(dates)
    return p.dropna(subset=["date"]).sort_values("date"), dates


def _attach_ratings(frame, hist, dates):
    """frame: match_id, player (+ anything). Adds effective_elo/recent_form via backward as-of."""
    f = frame.copy()
    f["player"] = f["player"].astype(str)  # deliveries carry names as categoricals
    f["date"] = f["match_id"].map(dates)
    f = f.dropna(subset=["date"]).sort_values("date")
    out = pd.merge_asof(f, hist.drop(columns="match_id"), on="date", by="player",
                        direction="backward", allow_exact_matches=True)
    return out


# --------------------------------------------------------------------------------------------
# Step 1: average sides
# --------------------------------------------------------------------------------------------
def build_average_sides(deliveries, meta, players):
    recent_ids = set(meta.loc[pd.to_datetime(meta["date"], errors="coerce") >= RECENT_FROM, "match_id"])
    d = deliveries[deliveries["match_id"].isin(recent_ids) & deliveries["innings"].isin([1, 2])]

    # Batting order: order of first appearance as striker or non-striker (ball 1's striker = No.1),
    # then the rest of that side's named XI in listed order (players who never batted).
    long = pd.concat([
        d[["match_id", "innings", "batting_team", "_seq", "batter"]].rename(columns={"batter": "player"}).assign(k=0),
        d[["match_id", "innings", "batting_team", "_seq", "non_striker"]].rename(columns={"non_striker": "player"}).assign(k=1),
    ])
    long = long[~long["player"].isin(["nan", "None", ""])]
    long["order_key"] = long["_seq"] * 2 + long["k"]
    first = long.groupby(["match_id", "innings", "batting_team", "player"])["order_key"].min().reset_index()
    first = first.sort_values(["match_id", "innings", "order_key"])
    first["slot"] = first.groupby(["match_id", "innings"]).cumcount() + 1

    xi = {}
    for r in meta[meta["match_id"].isin(recent_ids)].itertuples():
        for team, plist in ((r.team_1, r.team_1_players), (r.team_2, r.team_2_players)):
            names = plist.split(",") if isinstance(plist, str) else list(plist)
            xi[(r.match_id, team)] = [n.strip() for n in names if str(n).strip()]
    extra_rows = []
    for (mid, inn, team), grp in first.groupby(["match_id", "innings", "batting_team"]):
        batted = set(grp["player"])
        nxt = len(grp) + 1
        for name in xi.get((mid, team), []):
            if name not in batted and nxt <= 11:
                extra_rows.append((mid, inn, team, name, nxt))
                nxt += 1
    order = pd.concat([first[["match_id", "innings", "batting_team", "player", "slot"]],
                       pd.DataFrame(extra_rows, columns=["match_id", "innings", "batting_team", "player", "slot"])])
    order = order[order["slot"] <= 11]

    bat_hist, dates = _rating_lookup(players, meta, "batter")
    bat = _attach_ratings(order, bat_hist, dates).dropna(subset=["effective_elo"])
    bat["role"] = bat["slot"].map(LINEUP_ROLES)

    # Attack: bowlers ranked by legal balls bowled in that innings (ties -> who bowled first).
    bw = (d.groupby(["match_id", "innings", "bowler"])
            .agg(balls=("legal", "sum"), first=("_seq", "min")).reset_index()
            .sort_values(["match_id", "innings", "balls", "first"], ascending=[True, True, False, True]))
    bw["rank"] = bw.groupby(["match_id", "innings"]).cumcount() + 1
    bw = bw[bw["rank"] <= ATTACK_SIZE].rename(columns={"bowler": "player"})
    bowl_hist, _ = _rating_lookup(players, meta, "bowler")
    bowl = _attach_ratings(bw, bowl_hist, dates).dropna(subset=["effective_elo"])
    bowl["role"] = bowl["rank"].map(ATTACK_ROLES)

    bat_role = bat.groupby("role")[["effective_elo", "recent_form"]].agg(["mean", "count"])
    bowl_role = bowl.groupby("role")[["effective_elo", "recent_form"]].agg(["mean", "count"])
    bat_slot = bat.groupby("slot")["effective_elo"].agg(["mean", "count"])
    bowl_rank = bowl.groupby("rank")["effective_elo"].agg(["mean", "count"])

    # Each batting slot = mean of everyone who batted in that position; each attack rank = mean
    # of everyone who was that side's r-th most-used bowler (so main bowlers rate above part-timers).
    slot_means = bat.groupby("slot")[["effective_elo", "recent_form"]].mean()
    rank_means = bowl.groupby("rank")[["effective_elo", "recent_form"]].mean()

    def mean_player(table, key, name):
        return {"name": name, "effective_elo": float(table.loc[key, "effective_elo"]),
                "recent_form": float(table.loc[key, "recent_form"])}

    lineup = [mean_player(slot_means, s, f"Bat{s}") for s in range(1, 12)]
    attack = [mean_player(rank_means, r, f"Bowl{r}") for r in range(1, ATTACK_SIZE + 1)]

    hr("STEP 1 — synthetic 'average' sides")
    print(f"Rating window: matches from {RECENT_FROM} ({len(recent_ids):,} men's t20 matches, both innings).")
    print("Batting order = first appearance at the crease; unbatted XI members appended in listed order;")
    print("ratings = that match's rating, else the player's latest prior one (as extract_match_squads does).")
    print("\nLineup used = per-slot batting means (everyone who batted in that position):")
    print(pd.concat([bat_slot, slot_means["recent_form"]], axis=1).round(2).T.to_string())
    print("\nAttack used = per-rank bowling means (rank = most legal balls bowled in the innings):")
    print(pd.concat([bowl_rank, rank_means["recent_form"]], axis=1).round(2).T.to_string())
    print("\nFor reference, role-group means (the previous run's operationalisation):")
    print(bat_role.round(2).to_string())
    print(bowl_role.round(2).to_string())
    print(f"\nVenue: venue_avg_first_innings_score = {PAR} (t20 default_venue_score).")
    return lineup, attack, len(recent_ids)


# --------------------------------------------------------------------------------------------
# Step 2: Monte Carlo
# --------------------------------------------------------------------------------------------
def run_mc(model, lineup, attack, reps):
    def one(state, seed):
        start = None if state == STATES["baseline"] else state
        out = simulate_innings(model, lineup, attack, venue_avg_score=PAR, n_sims=N_SIMS,
                               format_type=FMT, innings=1, rng=np.random.default_rng(seed),
                               start_state=start)
        return out["final_score"].astype(np.float64)

    hr(f"STEP 2 — Monte Carlo, {N_SIMS:,} sims per state, seed {SEED} for every run")
    res = {}
    for key, st in STATES.items():
        t0 = time.time()
        scores = one(st, SEED)
        res[key] = {"mean": scores.mean(), "se": scores.std(ddof=1) / np.sqrt(N_SIMS), "sd": scores.std(ddof=1)}
        print(f"  {key:9s} {st}  mean {scores.mean():7.2f}  sd {scores.std(ddof=1):5.1f}  ({time.time() - t0:.0f}s)")

    # Empirical SE of each difference: repeat the whole baseline/event pair under `reps` other
    # seeds (same seed within a pair, as in the main run) and take the spread of the differences.
    rep_diffs = {k: [] for k in STATES if k != "baseline"}
    for r in range(reps):
        seed = SEED + 1 + r
        base = one(STATES["baseline"], seed).mean()
        for key in rep_diffs:
            rep_diffs[key].append(one(STATES[key], seed).mean() - base)
        print(f"  replicate seed {seed} done")

    base = res["baseline"]
    for key in rep_diffs:
        res[key]["diff"] = res[key]["mean"] - base["mean"]
        res[key]["diff_se_indep"] = float(np.hypot(res[key]["se"], base["se"]))
        res[key]["diff_se_emp"] = float(np.std(rep_diffs[key], ddof=1)) if reps >= 2 else np.nan
        res[key]["rep_diffs"] = rep_diffs[key]
    return res


# --------------------------------------------------------------------------------------------
# Steps 3/4: regressor
# --------------------------------------------------------------------------------------------
def regressor_state_frame(ctx, runs, wickets, legal_balls):
    """Regressor feature inputs for a post-delivery state, one row per match context. Mirrors
    StateBuilder's conventions: over_float of the first delivery is 0.0, run_rate = 0 when no
    legal ball has been faced, bowler_overs_bowled = the current bowler's legal balls / 6."""
    n = len(ctx)
    f = pd.DataFrame({
        "match_id": ctx["match_id"].values,
        "over_float": 0.0,
        "runs_scored": float(runs),
        "wickets_lost": float(wickets),
        "balls_faced": float(legal_balls),
        "balls_remaining": float(TOTAL_BALLS - legal_balls),
        "run_rate": (runs / (legal_balls / BPO)) if legal_balls > 0 else 0.0,
        "bowler_overs_bowled": legal_balls / BPO,
        "phase": "powerplay",
        "batting_team_elo": ctx["batting_team_elo"].values,
        "bowling_team_elo": ctx["bowling_team_elo"].values,
        "elo_diff": ctx["batting_team_elo"].values - ctx["bowling_team_elo"].values,
        "venue_avg_first_innings_score": ctx["venue_avg_first_innings_score"].values,
        "competition": ctx["competition"].values,
    }, index=range(n))
    return f


def regressor_predict(model, frame):
    """Vectorised FirstInningsPredictor.predict(): same features, same fold routing (OOF fold
    for a match it held out, else final model), same floor at runs already scored. Unlike
    predict() it does NOT round to an integer, so averages aren't quantised."""
    df = frame.copy()
    df["final_first_innings_score"] = 0.0
    X, _ = model._extract_features_and_target(df)
    folds = df["match_id"].map(model.match_to_fold)
    pred = np.full(len(df), np.nan)
    for fold_idx, m in model.fold_models.items():
        mask = (folds == fold_idx).values
        if mask.any():
            pred[mask] = m.predict(X[mask])
    rest = np.isnan(pred)
    if rest.any():
        pred[rest] = model.final_model.predict(X[rest])
    pred = np.maximum(pred, df["runs_scored"].values)
    terminal = (df["wickets_lost"].values >= 10) | (df["balls_remaining"].values <= 0)
    pred[terminal] = df["runs_scored"].values[terminal]
    return pred


def full_innings_sample(deliveries, meta):
    """First innings of full 20-over matches: no D/L / reduced chase, first innings ran to 120
    legal balls or 10 wickets, 6-ball overs. Returns one row per match with context + event."""
    ok_meta = meta[meta["method"].fillna("").astype(str).str.strip() == ""]
    reduced = deliveries.loc[deliveries["target_overs"].notna() & (deliveries["target_overs"] < 20), "match_id"].unique()
    d = deliveries[deliveries["match_id"].isin(ok_meta["match_id"]) & ~deliveries["match_id"].isin(reduced)]
    if "balls_per_over" in d.columns:
        d = d[d["balls_per_over"].fillna(BPO) == BPO]
    inn1 = d[d["innings"] == 1]
    agg = inn1.groupby("match_id").agg(total=("total_runs", "sum"), wkts=("wicket", "sum"),
                                       legal=("legal", "sum"), batting_team=("batting_team", "first"),
                                       competition=("competition", "first"))
    agg = agg[(agg["legal"] >= TOTAL_BALLS) | (agg["wkts"] >= 10)]
    agg = agg[agg["legal"] <= TOTAL_BALLS]
    n_dropped = inn1["match_id"].nunique() - len(agg)

    first = inn1.groupby("match_id").head(1).set_index("match_id").loc[agg.index]
    wide = first["is_wide"] == 1
    legal = (first["is_wide"] == 0) & (first["is_noball"] == 0)
    no_extras = first["extras"].fillna(0) == 0
    event = np.select(
        [first["wicket"] == 1, wide, legal & (first["runs_off_bat"] == 6),
         legal & (first["runs_off_bat"] == 4), legal & (first["total_runs"] == 0),
         legal & no_extras & (first["runs_off_bat"] == 1)],
        ["wicket", "wide", "six", "four", "dot", "single"], default="other")
    agg["event"] = event
    agg["first_runs"] = first["total_runs"].values
    agg["first_legal"] = legal.astype(int).values
    agg["first_wicket"] = (first["wicket"] == 1).astype(int).values

    # Team Elo + venue, exactly as the regressor's training states got them.
    elo = pd.read_parquet(PROCESSED / f"{FMT}_elo_ratings.parquet")
    elo["match_id"] = elo["match_id"].astype(str)
    venue = pd.read_parquet(PROCESSED / f"{FMT}_venue_features.parquet")
    venue["match_id"] = venue["match_id"].astype(str)
    ctx = agg.reset_index().merge(elo[["match_id", "team_1", "team_1_elo", "team_2_elo"]], on="match_id", how="left")
    ctx = ctx.merge(venue[["match_id", "venue_avg_first_innings_score"]], on="match_id", how="left")
    bat_is_t1 = ctx["batting_team"] == ctx["team_1"]
    ctx["batting_team_elo"] = np.where(bat_is_t1, ctx["team_1_elo"], ctx["team_2_elo"]).astype(float)
    ctx["bowling_team_elo"] = np.where(bat_is_t1, ctx["team_2_elo"], ctx["team_1_elo"]).astype(float)
    ctx[["batting_team_elo", "bowling_team_elo"]] = ctx[["batting_team_elo", "bowling_team_elo"]].fillna(1500.0)
    ctx["venue_avg_first_innings_score"] = ctx["venue_avg_first_innings_score"].fillna(160.0)
    return ctx, n_dropped


def run_regressor(reg, ctx):
    hr("STEP 3 — first-innings regressor at the same states")
    print(f"Averaged over {len(ctx):,} real match contexts (team Elo, venue, competition), each scored by")
    print("the fold model that did NOT train on that match.")
    preds = {k: regressor_predict(reg, regressor_state_frame(ctx, **st)) for k, st in STATES.items()}
    out = {}
    for k, p in preds.items():
        d = p - preds["baseline"]
        out[k] = {"mean": p.mean(), "diff": d.mean(), "diff_se": d.std(ddof=1) / np.sqrt(len(d)),
                  "diff_sd": d.std(ddof=1)}
        print(f"  {k:9s} mean pred {p.mean():7.2f}   diff vs baseline {d.mean():+6.2f}  (sd across contexts {d.std(ddof=1):.2f})")

    neutral = pd.DataFrame({"match_id": ["__neutral__"], "batting_team_elo": [1500.0], "bowling_team_elo": [1500.0],
                            "venue_avg_first_innings_score": [PAR], "competition": ["t20s"]})
    print("\nNeutral single context (1500 v 1500 Elo, venue 160, competition t20s, final model):")
    nb = regressor_predict(reg, regressor_state_frame(neutral, **STATES["baseline"]))[0]
    for k, st in STATES.items():
        v = regressor_predict(reg, regressor_state_frame(neutral, **st))[0]
        out[k]["neutral"] = v
        print(f"  {k:9s} {v:7.2f}  ({v - nb:+.2f})")
    return out, preds["baseline"]


def run_real_data(reg, ctx, base_pred, n_dropped):
    hr("STEP 4 — real data: first innings of full 20-over men's t20 matches")
    ctx = ctx.copy()
    ctx["ball0_pred"] = base_pred
    ctx["resid"] = ctx["total"] - ctx["ball0_pred"]
    # Regressor's own view of each match's actual post-first-delivery state (for comparison).
    actual = pd.DataFrame({"match_id": ctx["match_id"]})
    after = regressor_state_frame(ctx, 0, 0, 0)
    after["runs_scored"] = ctx["first_runs"].astype(float).values
    after["wickets_lost"] = ctx["first_wicket"].astype(float).values
    after["balls_faced"] = ctx["first_legal"].astype(float).values
    after["balls_remaining"] = TOTAL_BALLS - after["balls_faced"]
    after["run_rate"] = np.where(after["balls_faced"] > 0, after["runs_scored"] / (after["balls_faced"] / BPO), 0.0)
    after["bowler_overs_bowled"] = after["balls_faced"] / BPO
    ctx["reg_ball1_delta"] = regressor_predict(reg, after) - ctx["ball0_pred"]
    del actual

    overall = ctx["resid"].mean()
    print(f"{len(ctx):,} innings kept ({n_dropped:,} first innings dropped as not full-length / reduced).")
    print(f"Mean final total {ctx['total'].mean():.2f}; mean ball-0 prediction {ctx['ball0_pred'].mean():.2f}; "
          f"overall mean residual {overall:+.2f} (sd {ctx['resid'].std():.1f}).")
    order = ["six", "four", "dot", "single", "wide", "wicket", "other"]
    g = ctx.groupby("event").agg(n=("total", "size"), mean_total=("total", "mean"), sd_total=("total", "std"),
                                 resid=("resid", "mean"), sd_resid=("resid", "std"),
                                 reg_ball1_delta=("reg_ball1_delta", "mean")).reindex(order)
    g["se_total"] = g["sd_total"] / np.sqrt(g["n"])
    g["se_resid"] = g["sd_resid"] / np.sqrt(g["n"])
    g["resid_vs_all"] = g["resid"] - overall
    print(g[["n", "mean_total", "se_total", "resid", "se_resid", "resid_vs_all", "reg_ball1_delta"]].round(2).to_string())
    print("resid_vs_all = group residual minus the all-innings residual (removes the ball-0 prediction's own bias);")
    print("reg_ball1_delta = regressor's prediction at the match's actual post-ball-1 state minus its ball-0 prediction.")
    return g, overall, ctx


# --------------------------------------------------------------------------------------------
# Step 5: reviews
# --------------------------------------------------------------------------------------------
def check_reviews():
    hr("STEP 5 — reviews")
    raw = PROJECT_ROOT / "data" / "raw" / FMT
    files = list(raw.rglob("*.yaml")) + list(raw.rglob("*.json"))
    hits = 0
    for f in files:
        try:
            if "review" in f.read_text(encoding="utf-8", errors="ignore"):
                hits += 1
        except OSError:
            pass
    print(f"Scanned {len(files):,} raw men's t20 Cricsheet files ({raw}); files containing 'review': {hits}.")
    if hits == 0:
        print("No review field in this corpus (the repo's copies are Cricsheet YAML, data_version 0.91-0.94).")
        print("Step 5 stopped as instructed — no review rate is estimated.")
    return len(files), hits


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------
def write_markdown(mc, reg, real, overall, n_ctx, n_files, review_hits, path):
    base = mc["baseline"]["mean"]
    lines = [
        "# Q8 — expected first-innings total after the first ball (men's t20)",
        "",
        f"Monte Carlo: {N_SIMS:,} sims per state, seed {SEED}, synthetic average sides, venue par {PAR:.0f}. "
        f"MC baseline mean = **{base:.2f}** (SE {mc['baseline']['se']:.2f}).",
        f"Regressor: averaged over {n_ctx:,} real full-length first-innings contexts, out-of-fold.",
        "Real data: mean of (final total − regressor ball-0 prediction) per first-ball group, minus the "
        f"all-innings mean residual ({overall:+.2f}); ± is 1 SE.",
        "",
        "| Event | MC Δ (± SE) | Regressor Δ | Real-data residual Δ (n) | 170 + MC Δ | 170 × MC/base |",
        "|---|---|---|---|---|---|",
    ]
    for label, key, grp in EVENT_ROWS:
        m = mc[key]
        se = m["diff_se_emp"] if not np.isnan(m["diff_se_emp"]) else m["diff_se_indep"]
        r = real.loc[grp]
        lines.append(
            f"| {label} | {m['diff']:+.2f} ± {se:.2f} | {reg[key]['diff']:+.2f} | "
            f"{r['resid_vs_all']:+.2f} ± {r['se_resid']:.2f} (n={int(r['n'])}) | "
            f"{QUESTION_PAR + m['diff']:.1f} | {QUESTION_PAR * m['mean'] / base:.1f} |")
    # Robustness view: everything relative to a first-ball DOT. All three states sit at 1 legal
    # ball, which the regressor saw in training -- its 0/0-off-0 baseline never occurs there
    # (a first-ball wide/no-ball always carries >= 1 run), so differences vs that baseline mix
    # the event's effect with the baseline's own out-of-distribution error.
    dot = real.loc["dot"]
    lines += [
        "",
        "Relative to a first-ball dot (same ball count; regressor stays in-distribution):",
        "",
        "| Event | MC Δ vs dot | Regressor Δ vs dot | Real-data Δ vs dot (± SE) |",
        "|---|---|---|---|",
    ]
    for label, key, grp in [("six", "a_b_six", "six"), ("wicket", "d_wicket", "wicket")]:
        r = real.loc[grp]
        lines.append(
            f"| {label} | {mc[key]['mean'] - mc['e_dot']['mean']:+.2f} | "
            f"{reg[key]['diff'] - reg['e_dot']['diff']:+.2f} | "
            f"{r['resid'] - dot['resid']:+.2f} ± {np.hypot(r['se_resid'], dot['se_resid']):.2f} |")
    lines += [
        "",
        "Notes:",
        "- (a) and (b) are the same model state (6/0 off 1 legal ball): neither model knows shot quality.",
        "- (e) is modelled as a dot ball only; the lost review has no state in either model "
        f"(Step 5: {review_hits} of {n_files:,} raw files carry a review field, so no review value is estimated).",
        "- Real-data (e) column is all first-ball dots, not specifically LBW-not-out-after-review.",
        "- MC SE is the empirical SD of the difference across replicate seeds where available, else "
        "the independent-runs SE.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved -> {path.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------------------------
# Word report (same content as the web page: scoreboard, chart, tables, method, caveats)
# --------------------------------------------------------------------------------------------
COL = {  # palette shared by the chart and the document
    "ink": "17231F", "muted": "5B6B65", "rule": "D5DDD8", "head": "EEF2EF",
    "mc": "0D6B57", "reg": "4E5D8C", "real": "B26A00", "pos": "137A4B", "neg": "B4322C",
    "board": "10201B", "board_dim": "9FB3AB", "board_up": "6FE0A8", "board_down": "FF9A90",
    "note": "FBF6EC",
}
DISPLAY_FONT, BODY_FONT = "Bahnschrift", "Calibri"


def _signed(v, nd=2):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{nd}f}"


def draw_chart(R, path):
    """Dot plot of the three methods' run changes, ±1 SE whiskers, on one scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mc, reg, real = R["mc"], R["reg"], R["real"]
    rows = [("Six", "(a) and (b)", "a_b_six", "six"), ("Wide", "(c)", "c_wide", "wide"),
            ("Dot", "(e) LBW not out", "e_dot", "dot"), ("Wicket", "(d)", "d_wicket", "wicket")]
    plt.rcParams.update({"font.family": [BODY_FONT, "DejaVu Sans"], "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.7, 3.3), dpi=300)
    c = {k: "#" + v for k, v in COL.items()}
    for i, (_, _, key, grp) in enumerate(rows):
        y = len(rows) - 1 - i
        m, s = mc[key]["diff"], mc[key]["diff_se"]
        g = reg[key]["diff"]
        r, rs = real[grp]["resid_vs_all"], real[grp]["se_resid"]
        ax.errorbar(m, y + 0.24, xerr=s, fmt="o", ms=6.5, color=c["mc"], elinewidth=1.6, capsize=0, zorder=3)
        ax.plot(g, y, "s", ms=6, color=c["reg"], zorder=3)
        ax.errorbar(r, y - 0.24, xerr=rs, fmt="D", ms=6, color=c["real"], elinewidth=1.6, capsize=3, zorder=3)
        for x, yy, v, col in ((m + s, y + 0.24, m, c["mc"]), (g, y, g, c["reg"]), (r + rs, y - 0.24, r, c["real"])):
            ax.text(x + 0.7, yy, _signed(v), va="center", fontsize=7.5, color=col)
        if i:
            ax.axhline(y + 0.5, color=c["rule"], lw=0.8, zorder=1)
    ax.axvline(0, color=c["muted"], lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(-24, 20)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ticks = list(range(-24, 21, 4))
    ax.set_xticks(ticks, [_signed(t, 0) for t in ticks])
    ax.set_yticks([len(rows) - 1 - i for i in range(len(rows))], [f"{a}\n{b}" for a, b, _, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=9, colors=c["ink"])
    ax.tick_params(axis="x", colors=c["muted"], labelsize=8)
    ax.grid(axis="x", color=c["rule"], lw=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["rule"])
    ax.set_xlabel("Change in expected first-innings total (runs)", color=c["muted"], fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c["mc"], ms=6, label="Monte Carlo simulator"),
               plt.Line2D([], [], marker="s", ls="", color=c["reg"], ms=6, label="First-innings regressor"),
               plt.Line2D([], [], marker="D", ls="", color=c["real"], ms=6, label="Real-data residual (±1 SE)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_docx(R, path, chart_path):
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    draw_chart(R, chart_path)
    mc, reg, real, ov = R["mc"], R["reg"], R["real"], R["real_overall"]
    qp, base = R["question_par"], mc["baseline"]["mean"]
    rgb = lambda h: RGBColor.from_string(h)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.0))
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    TEXT_W = 17.0  # cm between margins

    # Styles: body, headings, bullets.
    st = doc.styles
    st["Normal"].font.name, st["Normal"].font.size = BODY_FONT, Pt(10.5)
    st["Normal"].font.color.rgb = rgb(COL["ink"])
    st["Normal"].paragraph_format.space_after = Pt(4)
    st["Normal"].paragraph_format.line_spacing = 1.12
    for name, size, before in (("Title", 24, 0), ("Heading 1", 15, 16), ("Heading 2", 11.5, 10)):
        s = st[name]
        s.font.name, s.font.size, s.font.bold = DISPLAY_FONT, Pt(size), name != "Title"
        s.font.color.rgb = rgb(COL["ink"] if name != "Heading 1" else COL["mc"])
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(4)
        s.paragraph_format.keep_with_next = True
        rpr = s.element.get_or_add_rPr()  # east-Asian/theme font overrides would otherwise win
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for att in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(att), DISPLAY_FONT)
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            fonts.attrib.pop(qn(att), None)
    title_style = st["Title"].element.pPr
    if title_style is not None:  # drop the default Title underline border
        for b in title_style.findall(qn("w:pBdr")):
            title_style.remove(b)

    def shade(cell, hexcol):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"), shd.set(qn("w:color"), "auto"), shd.set(qn("w:fill"), hexcol)
        tcPr.append(shd)

    def borders(table, outer=None, inside_h=None, inside_v=None, left=None):
        tblPr = table._tbl.tblPr
        el = OxmlElement("w:tblBorders")
        for edge, spec in (("top", outer), ("left", left), ("bottom", outer), ("right", None),
                           ("insideH", inside_h), ("insideV", inside_v)):
            b = OxmlElement(f"w:{edge}")
            if spec:
                b.set(qn("w:val"), "single"), b.set(qn("w:sz"), str(spec[1])), b.set(qn("w:color"), spec[0])
            else:
                b.set(qn("w:val"), "nil")
            el.append(b)
        tblPr.append(el)

    def margins(table, top=60, bottom=60, lr=100):
        tblPr = table._tbl.tblPr
        mar = OxmlElement("w:tblCellMar")
        for edge, v in (("top", top), ("bottom", bottom), ("left", lr), ("right", lr)):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:w"), str(v)), e.set(qn("w:type"), "dxa")
            mar.append(e)
        tblPr.append(mar)

    def widths(table, cms):
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        grid = table._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), cms):
            gc.set(qn("w:w"), str(int(w * 567)))
        for row in table.rows:
            for cell, w in zip(row.cells, cms):
                cell.width = Cm(w)

    def write(cell_or_par, parts, align=None, size=None, space_after=0):
        """parts: list of (text, {bold, color, size, font, italic, caps})."""
        p = cell_or_par.paragraphs[0] if hasattr(cell_or_par, "paragraphs") else cell_or_par
        if align is not None:
            p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.space_before = Pt(0)
        for text, f in parts:
            r = p.add_run(text)
            r.bold = f.get("bold")
            r.italic = f.get("italic")
            r.font.all_caps = f.get("caps", False)
            if f.get("size", size):
                r.font.size = Pt(f.get("size", size))
            if f.get("color"):
                r.font.color.rgb = rgb(f["color"])
            if f.get("font"):
                r.font.name = f["font"]
        return p

    def sign_col(v):
        return COL["pos"] if v > 0.005 else COL["neg"] if v < -0.005 else COL["ink"]

    def data_table(header, rows, cms, first_left=True):
        """rows: list of lists of cells; a cell is str or list of (text, fmt) parts."""
        t = doc.add_table(rows=1 + len(rows), cols=len(header))
        borders(t, outer=(COL["rule"], 6), inside_h=(COL["rule"], 4))
        margins(t)
        widths(t, cms)
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]
            shade(c, COL["head"])
            write(c, [(h, {"bold": True, "color": COL["muted"], "size": 8})],
                  align=WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_left) else WD_ALIGN_PARAGRAPH.RIGHT)
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                c = t.rows[i].cells[j]
                c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                parts = val if isinstance(val, list) else [(val, {})]
                write(c, parts, size=9.5,
                      align=WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_left) else WD_ALIGN_PARAGRAPH.RIGHT)
        # header row repeats if the table breaks across pages
        trPr = t.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader")
        hdr.set(qn("w:val"), "true")
        trPr.append(hdr)
        keep_together(t)
        return t

    def keep_together(table):
        """No row splits across a page, and every row stays on the page with the next one."""
        for i, row in enumerate(table.rows):
            cs = OxmlElement("w:cantSplit")
            cs.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(cs)
            if i < len(table.rows) - 1:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.keep_with_next = True

    def signed_cell(v, nd=2, se=None, n=None, flag=False):
        txt = _signed(v, nd) + (f" ± {se:.2f}" if se is not None else "") + (f" ({int(n):,})" if n is not None else "")
        parts = [(txt, {"color": sign_col(v)})]
        if flag:
            parts.append((" SMALL N", {"bold": True, "color": COL["real"], "size": 7}))
        return parts

    def caption(text):
        p = doc.add_paragraph()
        write(p, [(text, {"color": COL["muted"], "size": 9, "italic": True})], space_after=4)

    def gap(pts=4):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(pts)

    # ---- Title block ----
    write(doc.add_paragraph(), [("Interview prep · Q8 · men's T20", {"bold": True, "caps": True, "color": COL["muted"], "size": 8.5})],
          space_after=2)
    doc.add_paragraph("What does the first ball do to a 170 projection?", style="Title")
    write(doc.add_paragraph(), [(
        "Expected first-innings total after five possible first deliveries, estimated three ways from this repo's "
        "own models and Cricsheet data. Numbers and caveats only.", {"color": COL["muted"], "size": 11})], space_after=10)

    # ---- Scoreboard ----
    write(doc.add_paragraph(), [(f"Suggested total on a {qp:.0f} par ({qp:.0f} + Monte Carlo Δ)",
                                 {"bold": True, "caps": True, "color": COL["muted"], "size": 8.5})], space_after=4)
    events = [("(a)", "Six, clean lofted drive", "a_b_six", f"Proportional {qp * mc['a_b_six']['mean'] / base:.1f}"),
              ("(b)", "Six, top edge off a short ball", "a_b_six", "Same model state as (a)"),
              ("(c)", "Wide", "c_wide", f"Proportional {qp * mc['c_wide']['mean'] / base:.1f}"),
              ("(d)", "Wicket", "d_wicket", f"Proportional {qp * mc['d_wicket']['mean'] / base:.1f}"),
              ("(e)", "LBW given not out, review lost", "e_dot", "Modelled as a dot ball")]
    board = doc.add_table(rows=2, cols=5)
    borders(board, inside_v=("2A3A34", 4))
    margins(board, top=140, bottom=140, lr=140)
    widths(board, [TEXT_W / 5] * 5)
    for j, (tag, ev, key, sub) in enumerate(events):
        c = board.rows[0].cells[j]
        shade(c, COL["board"])
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        d = mc[key]["diff"]
        write(c, [(tag, {"bold": True, "color": COL["board_dim"], "size": 8})], space_after=2)
        write(c.add_paragraph(), [(ev, {"color": "F2F6F3", "size": 9.5, "font": DISPLAY_FONT})], space_after=6)
        write(c.add_paragraph(), [(f"{qp + d:.1f}", {"bold": True, "color": "F2F6F3", "size": 25, "font": DISPLAY_FONT})],
              space_after=2)
        write(c.add_paragraph(), [(f"{_signed(d)} ± {mc[key]['diff_se']:.2f}",
                                   {"color": COL["board_up"] if d > 0 else COL["board_down"], "size": 9, "font": "Consolas"})],
              space_after=4)
        write(c.add_paragraph(), [(sub, {"color": COL["board_dim"], "size": 8})])
    keep_together(board)
    foot = board.rows[1].cells[0].merge(board.rows[1].cells[4])
    shade(foot, COL["board"])
    b0 = mc["baseline"]
    write(foot, [(f"Monte Carlo baseline from 0/0 off 0 balls: {base:.2f} (SE {b0['se']:.2f}, SD {b0['sd']:.1f}). "
                  f"{R['n_sims']:,} simulations per state, seed {R['seed']}; ± is the spread across 4 extra seeds.",
                  {"color": COL["board_dim"], "size": 8.5})])

    # ---- Chart ----
    doc.add_heading("Three methods, one scale", level=1)
    caption("Change in expected first-innings total (runs) against the start-of-innings baseline. Whiskers are ±1 SE.")
    pic = doc.add_paragraph()
    pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic.add_run().add_picture(str(chart_path), width=Cm(TEXT_W))

    # ---- Main table ----
    doc.add_heading("The full table", level=1)
    rows = []
    for label, key, grp in [("(a) Six, lofted drive", "a_b_six", "six"), ("(b) Six, top edge", "a_b_six", "six"),
                            ("(c) Wide", "c_wide", "wide"), ("(d) Wicket", "d_wicket", "wicket"),
                            ("(e) LBW not out, review lost", "e_dot", "dot")]:
        m, r = mc[key], real[grp]
        rows.append([label, signed_cell(m["diff"], se=m["diff_se"]), signed_cell(reg[key]["diff"]),
                     signed_cell(r["resid_vs_all"], se=r["se_resid"], n=r["n"], flag=r["n"] < 100),
                     f"{qp + m['diff']:.1f}", f"{qp * m['mean'] / base:.1f}"])
    data_table(["Event", "Monte Carlo Δ", "Regressor Δ", "Real-data Δ (n)", f"{qp:.0f} + MC Δ", f"{qp:.0f} × MC / base"],
               rows, [3.8, 2.5, 2.0, 4.6, 1.9, 2.2])
    gap()
    doc.add_heading("Measured from a first-ball dot instead", level=2)
    caption("Same ball count on both sides, so the regressor stays inside the states it was trained on.")
    dot = real["dot"]
    rows = []
    for label, key, grp in [("Six vs dot", "a_b_six", "six"), ("Wicket vs dot", "d_wicket", "wicket")]:
        r = real[grp]
        rv = r["resid"] - dot["resid"]
        rows.append([label, signed_cell(mc[key]["mean"] - mc["e_dot"]["mean"]),
                     signed_cell(reg[key]["diff"] - reg["e_dot"]["diff"]),
                     signed_cell(rv, se=float(np.hypot(r["se_resid"], dot["se_resid"])))])
    data_table(["Event", "Monte Carlo", "Regressor", "Real data"], rows, [5.0, 3.6, 3.6, 4.8])

    # ---- Method ----
    doc.add_heading("How the numbers were made", level=1)
    steps = [
        ("Step 0 · the simulator. ",
         "simulate_innings resumes from {runs, wickets, legal_balls} only; with w wickets down, batters w and w+1 "
         "are at the crease. Ball counts are legal balls, so a wide adds runs but not a ball. Squads are lists of "
         f"effective_elo and recent_form. t20 par {R['par']:.1f}, innings SD {R['innings_total_sd']:.2f}."),
        ("Step 1 · average sides. ",
         "Each batting slot is the mean rating of everyone who batted there, and each attack rank the mean of every "
         f"side's nth most-used bowler, across {R['n_recent']:,} men's T20s since {R['recent_from'][:4]}. "
         f"Venue set to {R['par']:.0f}."),
        ("Step 3 · regressor. ",
         f"The first-innings XGBoost model at the same states, averaged over {ov['n_innings']:,} real match contexts, "
         f"each scored by a fold that never saw that match. Baseline {reg['baseline']['mean']:.2f}."),
        ("Step 4 · real data. ",
         f"{ov['n_innings']:,} full 20-over first innings grouped by first delivery. Residual = final total minus the "
         f"regressor's ball-0 prediction, re-centred by the all-innings mean ({_signed(ov['resid'])})."),
    ]
    for lead, body in steps:
        write(doc.add_paragraph(), [(lead, {"bold": True}), (body, {})], space_after=5)

    doc.add_heading("Batting order used (rating by slot)", level=2)
    data_table([str(i) for i in range(1, 12)], [[f"{v:.0f}" for v in R["lineup"]]], [TEXT_W / 11] * 11, first_left=False)
    doc.add_heading("Attack used (rating by workload rank)", level=2)
    data_table([str(i) for i in range(1, 8)], [[f"{v:.0f}" for v in R["attack"]]], [TEXT_W / 11] * 7, first_left=False)

    # ---- Real data ----
    doc.add_heading("Real data by first delivery", level=1)
    labels = {"six": "Six", "four": "Four", "single": "Single", "other": "Other", "wide": "Wide", "dot": "Dot", "wicket": "Wicket"}
    rows = []
    for grp in ("six", "four", "single", "other", "wide", "dot", "wicket"):
        r = real[grp]
        name = [(labels[grp], {})] + ([("  SMALL N", {"bold": True, "color": COL["real"], "size": 7})] if r["n"] < 100 else [])
        rows.append([name, f"{int(r['n']):,}", f"{r['mean_total']:.2f} ± {r['se_total']:.2f}",
                     signed_cell(r["resid_vs_all"], se=r["se_resid"]), signed_cell(r["reg_ball1_delta"])])
    data_table(["First ball", "Innings", "Mean total", "Residual vs all", "Regressor ball-1 shift"], rows,
               [3.6, 2.2, 3.6, 3.8, 3.8])
    caption(f"All innings: mean {ov['mean_total']:.2f}, mean ball-0 prediction {ov['mean_pred']:.2f}, residual SD "
            f"{ov['resid_sd']:.1f}. {ov['n_dropped']:,} rain-reduced or incomplete first innings dropped.")

    note = doc.add_table(rows=1, cols=1)
    borders(note, left=(COL["real"], 24))
    margins(note, top=120, bottom=120, lr=200)
    widths(note, [TEXT_W])
    shade(note.rows[0].cells[0], COL["note"])
    keep_together(note)
    rv = R["reviews"]
    write(note.rows[0].cells[0], [("Step 5, reviews: stopped. ", {"bold": True}), (
        f"None of the {rv['n_files']:,} raw men's T20 files (Cricsheet YAML, data version 0.91–0.94) has a review "
        "field, so no review rate was estimated. Event (e) is a dot ball in every column." if rv["hits"] == 0 else
        f"{rv['hits']} of {rv['n_files']:,} files mention a review; not modelled here.", {})], size=10)

    # ---- Caveats ----
    doc.add_heading("Caveats", level=1)
    lu = R["lineup"]
    six_n, wk_n, wd_n = int(real["six"]["n"]), int(real["wicket"]["n"]), int(real["wide"]["n"])
    groups = [
        ("Assumptions to defend", [
            ("“Average” is synthetic. ", f"Per-slot and per-rank mean ratings, identical for both sides, at a {R['par']:.0f} venue."),
            ("(a) and (b) are one state. ", "6 for 0 off one legal ball. Neither model sees shot quality, so any gap "
                                            "between them is your own reasoning."),
            ("The lost review isn't modelled. ", "No state for it in the models, and no review field in the data."),
            ("Additive vs proportional rescaling. ",
             f"They differ by at most {max(abs(qp * mc[k]['mean'] / base - (qp + mc[k]['diff'])) for k in STATES if k != 'baseline'):.1f} "
             f"runs here because {qp:.0f} is close to the simulator's {base:.0f} baseline. Additive leaves banked runs unscaled."),
            ("Real-data groups carry information. ", "The residual removes team strength, venue and competition, not "
                                                     "conditions on the day. A first-ball six or wicket partly tells you about the pitch."),
        ]),
        ("What looked off", [
            ("The simulator runs hot and narrow. ",
             f"Baseline {base:.1f} against par {R['par']:.0f} and a real mean of {ov['mean_total']:.1f}; SD "
             f"{mc['baseline']['sd']:.0f} against a real {ov['resid_sd']:.1f}."),
            ("Its wicket cost looks small. ",
             f"{_signed(mc['d_wicket']['diff'], 1)} against {_signed(real['wicket']['resid_vs_all'], 1)} (real) and "
             f"{_signed(reg['d_wicket']['diff'], 1)} (regressor). No. 3 rates only "
             f"{lu[1] - lu[2]:.0f}–{lu[0] - lu[2]:.0f} points below the openers."),
            ("The regressor breaks at ball 0. ",
             f"0/0 off 0 balls never appears in its training states, and it reads about "
             f"{_signed(ov['mean_pred'] - ov['mean_total'], 0)} high there. That inflates its dot cost to "
             f"{_signed(reg['e_dot']['diff'], 1)} against {_signed(real['dot']['resid_vs_all'], 1)} in real data."),
            ("The regressor can't see a wide. ",
             f"1 run off 0 balls gives exactly {reg['c_wide']['diff']:.2f} in every context. It also credits a six with "
             f"only {_signed(reg['a_b_six']['diff'], 1)}, less than the 6 runs banked."),
            ("Small samples. ", f"{six_n} first-ball sixes (±{real['six']['se_resid']:.1f} runs). Wickets ({wk_n}) and "
                                f"wides ({wd_n}) are usable but noisy."),
        ]),
    ]
    for head, items in groups:
        doc.add_heading(head, level=2)
        for lead, body in items:
            p = doc.add_paragraph(style="List Bullet")
            write(p, [(lead, {"bold": True}), (body, {})], space_after=3)

    # ---- Footer with page number ----
    fp = sec.footer.paragraphs[0]
    write(fp, [(f"Source: scripts/q8_first_ball.py · run {R['generated']} · no model changed or retrained    Page ",
                {"color": COL["muted"], "size": 8})])
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = fp.add_run()
        r.font.size, r.font.color.rgb = Pt(8), rgb(COL["muted"])
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)

    doc.core_properties.title = "Q8 First-Ball Swings"
    doc.core_properties.subject = "Expected T20 first-innings total after five first-ball events"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    print(f"Saved -> {path} (+ {chart_path.name})")


def collect_results(n_recent, lineup, attack, mc, reg, real, overall, ctx, n_dropped, n_files, hits):
    """Everything the Word report needs, as plain JSON-safe numbers."""
    def mc_entry(v):
        e = {"mean": float(v["mean"]), "se": float(v["se"]), "sd": float(v["sd"])}
        if "diff" in v:
            emp = v["diff_se_emp"]
            e["diff"] = float(v["diff"])
            e["diff_se"] = float(emp if not np.isnan(emp) else v["diff_se_indep"])
        return e
    return {
        "generated": time.strftime("%Y-%m-%d"),
        "n_sims": N_SIMS, "seed": SEED, "par": PAR, "question_par": QUESTION_PAR,
        "innings_total_sd": FMT_SPEC["innings_total_sd"], "recent_from": RECENT_FROM, "n_recent": int(n_recent),
        "lineup": [float(p["effective_elo"]) for p in lineup],
        "attack": [float(p["effective_elo"]) for p in attack],
        "mc": {k: mc_entry(v) for k, v in mc.items()},
        "reg": {k: {"mean": float(v["mean"]), "diff": float(v["diff"]), "neutral": float(v["neutral"])} for k, v in reg.items()},
        "real": {grp: {c: float(real.loc[grp, c]) for c in
                       ("n", "mean_total", "se_total", "resid", "se_resid", "resid_vs_all", "reg_ball1_delta")}
                 for grp in real.index},
        "real_overall": {"n_innings": int(len(ctx)), "n_dropped": int(n_dropped),
                         "mean_total": float(ctx["total"].mean()), "mean_pred": float(ctx["ball0_pred"].mean()),
                         "resid": float(overall), "resid_sd": float(ctx["resid"].std())},
        "reviews": {"n_files": int(n_files), "hits": int(hits)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=4, help="extra seeds for the empirical SE of each MC difference")
    ap.add_argument("--docx-only", action="store_true",
                    help="rebuild outputs/q8_first_ball.docx from the last run's saved JSON (no models run)")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / "outputs"
    if args.docx_only:
        results = json.loads((out_dir / "q8_first_ball.json").read_text(encoding="utf-8"))
        write_docx(results, out_dir / "q8_first_ball.docx", out_dir / "q8_first_ball_chart.png")
        return

    deliveries, meta, players = load_data()
    lineup, attack, n_recent = build_average_sides(deliveries, meta, players)

    dmodel = DeliveryOutcomeModel(format_type=FMT)
    dmodel.fit(None, cache_path=str(PROCESSED / f"{FMT}_delivery_outcome_model.pkl"))
    mc = run_mc(dmodel, lineup, attack, args.reps)

    reg = FirstInningsPredictor(format_type=FMT)
    reg.fit(None, cache_path=str(PROCESSED / f"{FMT}_first_innings_regressor.pkl"))
    ctx, n_dropped = full_innings_sample(deliveries, meta)
    reg_res, base_pred = run_regressor(reg, ctx)
    real, overall, real_ctx = run_real_data(reg, ctx, base_pred, n_dropped)

    n_files, hits = check_reviews()

    hr("SUMMARY")
    print("MC diffs with SEs:")
    for k, v in mc.items():
        if k == "baseline":
            continue
        print(f"  {k:9s} {v['diff']:+6.2f}  SE indep {v['diff_se_indep']:.2f}  SE empirical {v['diff_se_emp']:.2f}  "
              f"replicates {np.round(v['rep_diffs'], 2).tolist()}")
    write_markdown(mc, reg_res, real, overall, len(ctx), n_files, hits, out_dir / "q8_first_ball.md")

    results = collect_results(n_recent, lineup, attack, mc, reg_res, real, overall, real_ctx, n_dropped, n_files, hits)
    (out_dir / "q8_first_ball.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_docx(results, out_dir / "q8_first_ball.docx", out_dir / "q8_first_ball_chart.png")


if __name__ == "__main__":
    main()
