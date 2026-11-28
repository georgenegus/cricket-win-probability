"""
Phase 8a of markdowns/win_predictor/test_match_win_predictor_plan.md: does seeding Test debutants
from their ODI rating (as of the last ODI before the Test) improve the in-play model?

    py scripts/tst_seed_experiment.py build            # seeded ratings -> seeded end-of-over rows, plus diagnostics
    py scripts/tst_seed_experiment.py fit none 42      # production configuration, out of fold, one arm and seed
    py scripts/tst_seed_experiment.py fit od 42
    py scripts/tst_seed_experiment.py report           # paired comparison, written to data/processed/research/tst_seed_result.json

Read-only on every live file: the seeded ratings are held in memory and the end-of-over rows go to
data/processed/research/. The arm "none" is the saved end-of-over frame (the production ratings).

Comparison: the frozen production configuration (softprob, nested calibration, 30-over ramp) refit on
all Tests out of fold with each arm, three seeds each, predictions averaged over seeds so that refit
noise doesn't masquerade as an effect. Scored per Test, paired, overall and for Tests with a seeded
player, plus 2004-18 / 2019+ / 2025+ splits. Keep rule (set before the run): match-paired t >= 2 overall
with no loss in any split worse than t = -2.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src.models.tst_win_model as W  # noqa: E402
from src.data_processing.tst_states import FEATURE_COLUMNS, LABEL_COLUMNS, TstStateBuilder, build_states  # noqa: E402
from src.features.tst_player_elo_engine import TstPlayerEloEngine  # noqa: E402
from src.features.tst_player_ratings import TstRatingParams, _match_lines, compute_player_ratings  # noqa: E402
from src.features.tst_player_seed import DebutSeed, build_index  # noqa: E402
from src.models.tst_metrics import log_loss_rows, paired_t  # noqa: E402

RESEARCH = ROOT / "data/processed/research"
BASE_FRAME = RESEARCH / "tst_states_end_of_over.parquet"
SEED_FRAME = RESEARCH / "tst_states_end_of_over_odseed.parquet"
SEED_PLAYERS = RESEARCH / "tst_odseed_players.parquet"
SEEDS = (42, 1, 2)
DEV_START, HOLDOUT_START, FORWARD_START = "2004-01-01", "2019-01-01", "2025-01-01"


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build():
    inputs = TstStateBuilder().load_inputs()
    elo, deliveries = inputs["elo"], inputs["deliveries"]
    params = TstRatingParams()
    stats = TstPlayerEloEngine().aggregate(deliveries, elo)

    # Parity: with no seed, the function reproduces the cached production ratings.
    plain_players, plain_squads = compute_player_ratings(stats, elo, params)
    cached = inputs["players"].reset_index(drop=True)
    cols = ["match_id", "player", "bat_rating", "bowl_rating"]
    same = np.allclose(plain_players[["bat_rating", "bowl_rating"]].to_numpy(), cached[["bat_rating", "bowl_rating"]].to_numpy()) \
        and (plain_players[["match_id", "player"]].to_numpy() == cached[["match_id", "player"]].to_numpy()).all()
    say(f"unseeded recompute equals the cached ratings: {same}")
    if not same:
        raise SystemExit("parity failed")

    od_ratings = pd.read_parquet(ROOT / "data/processed/od_player_elo_ratings.parquet", columns=["match_id", "player", "role", "effective_elo"])
    od_matches = pd.read_parquet(ROOT / "data/processed/od_match_metadata.parquet", columns=["match_id", "date"])
    od_d = pd.read_parquet(ROOT / "data/processed/od_cricket_data.parquet", columns=["batter", "batter_id", "bowler", "bowler_id"])
    tst_d = deliveries[["batter", "batter_id", "bowler", "bowler_id"]]
    index = build_index(od_ratings, od_matches, od_d, tst_d)
    del od_ratings, od_d
    bat_lines, bowl_lines = _match_lines(stats)
    order = elo.sort_values(["match_date", "match_id"])
    seed = DebutSeed(index, bat_lines, bowl_lines, order, params.bat_prior_by_position, params.bowl_prior)
    say(f"debutant windows used to fit the coefficients: {len(seed._windows)}")
    for y in (2008, 2012, 2016, 2020, 2024, 2026):
        b, g = seed.coefficients(f"{y}-06-01")
        say(f"  coefficients as of {y}-06-01: beta {b:+.5f} runs/wicket per Elo point, gamma {g:+.5f}")

    players, squads = compute_player_ratings(stats, elo, params, seed=seed)
    first = players.groupby("player")["match_id"].transform("first") == players["match_id"]
    seeded = players[first & ((players["bat_seed"] != 0) | (players["bowl_seed"] != 0))]
    say(f"first-sight players {int(first.sum())}, with a nonzero seed {len(seeded)}; "
        f"batting offset SD {players.loc[first, 'bat_seed'].std():.2f}, bowling offset SD {players.loc[first, 'bowl_seed'].std():.2f}")
    SEED_PLAYERS.parent.mkdir(parents=True, exist_ok=True)
    players.to_parquet(SEED_PLAYERS, index=False)

    inputs = {**inputs, "players": players, "squads": squads}
    del deliveries, stats
    gc.collect()
    dates = inputs["matches"].set_index("match_id")["date"]
    s = build_states(**inputs)
    del inputs
    gc.collect()
    keep = s.groupby(["match_id", "innings", "over"], sort=False, observed=True)["delivery_seq"].transform("max") == s["delivery_seq"]
    f = s.loc[keep, ["match_id", "over", "batting_team"] + FEATURE_COLUMNS + LABEL_COLUMNS + ["fold"]].reset_index(drop=True)
    f["batting_team"] = f["batting_team"].astype(str)
    f["date"] = f["match_id"].map(dates)
    f.to_parquet(SEED_FRAME, index=False)
    base = pd.read_parquet(BASE_FRAME)
    aligned = len(base) == len(f) and (base["match_id"].to_numpy() == f["match_id"].to_numpy()).all() and (base["over"].to_numpy() == f["over"].to_numpy()).all()
    changed = {c: float((base[c].to_numpy(float) != f[c].to_numpy(float)).mean()) for c in FEATURE_COLUMNS
               if not np.array_equal(base[c].to_numpy(float), f[c].to_numpy(float), equal_nan=True)}
    say(f"rows aligned with the production frame: {aligned}; columns that differ (share of rows): {changed}")
    say("done")


def run(arm, seed):
    out = RESEARCH / f"tst_seed_{arm}_{seed}.npz"
    if out.exists():
        say(f"{out.name} already done")
        return
    frame = pd.read_parquet(SEED_FRAME if arm == "od" else BASE_FRAME)
    cfg = W.TstSoftprobModel.load().cfg
    original = W._xgb
    W._xgb = lambda c, s, **kw: original(c, s, **kw).set_params(random_state=seed)
    t0 = time.time()
    model = W.TstSoftprobModel(cfg).fit(frame, train_final=False, nested_calibration=True)
    p = model.oof
    y = frame["y_class"].to_numpy()
    say(f"{arm} seed {seed}: log-loss {log_loss_rows(p, y).mean():.5f} ({time.time() - t0:.0f}s)")
    np.savez(out, p=p.astype(np.float32), match_id=frame["match_id"].to_numpy(str), y=y)


def report():
    base = pd.read_parquet(BASE_FRAME, columns=["match_id", "over", "date", "innings"])
    runs = {arm: [np.load(RESEARCH / f"tst_seed_{arm}_{s}.npz") for s in SEEDS] for arm in ("none", "od")}
    y = runs["none"][0]["y"]
    mid = base["match_id"].to_numpy(str)
    p = {arm: np.mean([r["p"] for r in rs], axis=0) for arm, rs in runs.items()}
    ll = {arm: log_loss_rows(p[arm], y) for arm in p}
    games = pd.Series(mid).drop_duplicates().to_numpy()
    per = {arm: pd.Series(v).groupby(mid, sort=False).mean().reindex(games).to_numpy() for arm, v in ll.items()}
    date = base.groupby("match_id", sort=False)["date"].first().reindex(games)

    players = pd.read_parquet(SEED_PLAYERS)
    in_xi = players[~players["is_substitute"]]
    seeded_tests = set(in_xi.loc[(in_xi["bat_seed"] != 0) | (in_xi["bowl_seed"] != 0), "match_id"])
    young = in_xi[(in_xi["prior_tests"] <= 10) & ((in_xi["bat_seed"] != 0) | (in_xi["bowl_seed"] != 0))]["match_id"]
    has_seeded = np.array([m in seeded_tests for m in games])
    has_young = np.array([m in set(young) for m in games])

    scopes = {"all Tests": np.ones(len(games), bool), "2004-18": (date >= DEV_START).to_numpy() & (date < HOLDOUT_START).to_numpy(),
              "2019+": (date >= HOLDOUT_START).to_numpy(), "2025+": (date >= FORWARD_START).to_numpy(),
              "Tests with a seeded player": has_seeded, "Tests with a seeded player of 10 or fewer prior Tests": has_young}
    rows = {}
    for name, m in scopes.items():
        rows[name] = {"tests": int(m.sum()), "log_loss_none": round(float(per["none"][m].mean()), 5), "log_loss_od": round(float(per["od"][m].mean()), 5),
                      "t_seed_better": round(paired_t(per["none"][m], per["od"][m]), 2)}
    def per_test(v):
        return pd.Series(v).groupby(mid, sort=False).mean().reindex(games).to_numpy()
    by_seed = {str(s): round(paired_t(per_test(log_loss_rows(a["p"], y)), per_test(log_loss_rows(b["p"], y))), 2)
               for s, a, b in zip(SEEDS, runs["none"], runs["od"])}
    inn = base["innings"].to_numpy()
    by_innings = {int(k): round(float(ll["none"][inn == k].mean() - ll["od"][inn == k].mean()), 5) for k in (1, 2, 3, 4)}
    res = {"scopes": rows, "per_test_t_by_seed": by_seed, "log_loss_gain_by_innings (positive = seeded better)": by_innings,
           "keep": bool(rows["all Tests"]["t_seed_better"] >= 2 and all(rows[k]["t_seed_better"] > -2 for k in rows))}
    (RESEARCH / "tst_seed_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "fit", "report"])
    ap.add_argument("arm", nargs="?", choices=["none", "od"])
    ap.add_argument("seed", nargs="?", type=int)
    a = ap.parse_args()
    {"build": build, "report": report}.get(a.stage, lambda: run(a.arm, a.seed))()
