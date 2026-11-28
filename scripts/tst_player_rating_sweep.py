"""
Phase 3c of markdowns/win_predictor/test_match_win_predictor_plan.md: tunes the recency-weighted
career rating and compares it with the Test player Elo on the same yardstick
(see scripts/tst_player_elo_sweep.py). Everything is chosen on Tests from 2004 to 2018; 2019
onwards is an untouched holdout.

    py scripts/tst_player_rating_sweep.py --elo K_RUNS WICKET_VALUE DECAY_DAYS MIN_MATCHES

Output: outputs/research/tst_player_rating_sweep.md
"""
import argparse
import math
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tst_player_elo_sweep import (DEV_START, HOLDOUT_START, boot_diff, holdout_losses, oof_losses,  # noqa: E402
                                  paired_t, performance_table, skill, squad_edge)
from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.tst_elo_engine import TstEloEngine  # noqa: E402
from src.features.tst_player_elo_engine import TstPlayerEloEngine  # noqa: E402
from src.features.tst_player_ratings import TstRatingParams, compute_player_ratings  # noqa: E402
from src.utils.cache_manager import CacheManager  # noqa: E402

REPORT = ROOT / "outputs/research/tst_player_rating_sweep.md"
HALF_LIVES = [5, 10, 15, 25, 40, 60, 100, math.inf]
# Capped at 20 on purpose. A larger prior turns the bowling rating into a running total of recent
# wickets, which rewards workload rather than quality; the search will take it to 70 if allowed.
WEIGHTS = [0.5, 1, 2, 3, 5, 8, 12, 20]
BOWL_PRIORS = [30, 35, 40, 45, 50, 60, 75]
ROUNDS = 3
KEY = ["match_id", "player", "role"]


def position_priors(stats, elo, dev_ids) -> tuple:
    """Batting average by listed position, from development Tests only. These are finished
    matches, so using the order they actually batted in is fine for a population constant."""
    bat = stats[0][stats[0]["match_id"].isin(dev_ids)].groupby(["match_id", "batter"], as_index=False)[["runs", "dismissals"]].sum()
    pos = {}
    for r in elo[elo["match_id"].isin(dev_ids)].itertuples():
        for raw in (r.team_1_players, r.team_2_players):
            for i, name in enumerate(str(raw).split(",")):
                pos[(r.match_id, name.strip())] = i
    bat["pos"] = [pos.get(k) for k in zip(bat["match_id"], bat["batter"])]
    g = bat.dropna(subset=["pos"]).groupby("pos")[["runs", "dismissals"]].sum()
    return tuple(round(float(v), 1) for v in (g["runs"] / g["dismissals"]).to_numpy())


def attach(perf: pd.DataFrame, rated: pd.DataFrame) -> pd.DataFrame:
    long = pd.concat([rated[["match_id", "player"]].assign(role="batter", rating=rated["bat_rating"]),
                      rated[["match_id", "player"]].assign(role="bowler", rating=-rated["bowl_rating"])], ignore_index=True)
    return perf.merge(long, on=KEY, how="left").assign(rating=lambda f: f["rating"].fillna(f["career"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elo", nargs=4, type=float, required=True, metavar=("K_RUNS", "WICKET_VALUE", "DECAY_DAYS", "MIN_MATCHES"))
    args = ap.parse_args()
    CacheManager.register_cache = classmethod(lambda cls, *a, **k: None)

    d, _, matches = TstLoader().load_all()
    elo = TstEloEngine().run(matches)
    tmp = tempfile.mkdtemp(prefix="tst_rating_sweep_")
    try:
        stats = TstPlayerEloEngine(processed_path=tmp).aggregate(d, elo)
        del d
        dates = matches.set_index("match_id")["date"]
        valid = matches[matches["exclude_reason"] == ""]
        dev_ids = set(valid.loc[(valid["date"] >= DEV_START) & (valid["date"] < HOLDOUT_START), "match_id"])
        perf = performance_table(stats, dates)
        perf = perf[perf["match_id"].isin(valid["match_id"])].reset_index(drop=True)
        is_dev = perf["match_id"].isin(dev_ids).to_numpy()
        is_hold = (perf["date"] >= HOLDOUT_START).to_numpy()
        bat_mask, bowl_mask = (perf["role"] == "batter").to_numpy(), (perf["role"] == "bowler").to_numpy()
        priors = position_priors(stats, elo, dev_ids)
        print("Batting average by position (development):", priors, flush=True)

        def dev_score(p, role):
            frame = attach(perf, compute_player_ratings(stats, elo, p)[0])
            mask = is_dev & (bat_mask if role == "batter" else bowl_mask)
            return float(np.corrcoef(frame["rating"].to_numpy()[mask], frame["value"].to_numpy()[mask])[0, 1])

        best = TstRatingParams(bat_prior_by_position=priors)
        grids = {"batter": {"bat_half_life": HALF_LIVES, "bat_prior_weight": WEIGHTS},
                 "bowler": {"bowl_half_life": HALF_LIVES, "bowl_prior_weight": WEIGHTS, "bowl_prior": BOWL_PRIORS}}
        for role, grid in grids.items():
            top = dev_score(best, role)
            for _ in range(ROUNDS):
                moved = False
                for name, values in grid.items():
                    for v in values:
                        c = replace(best, **{name: float(v)})
                        sc = dev_score(c, role)
                        if sc > top + 1e-5:
                            best, top, moved = c, sc, True
                if not moved:
                    break
            print(f"  {role}: dev correlation {top:.4f} | {best}", flush=True)

        players, squads = compute_player_ratings(stats, elo, best)
        final = attach(perf, players)
        cfg = dict(zip(("k_runs", "wicket_value", "decay_days", "min_matches_reliable"), args.elo))
        elo_rated = TstPlayerEloEngine(processed_path=tmp, **cfg).run(None, elo, precomputed_stats=stats)
        final = final.merge(elo_rated[KEY + ["effective_elo"]], on=KEY, how="left").assign(
            effective_elo=lambda f: f["effective_elo"].fillna(1500.0))

        def line(label, col):
            dv, hv = skill(final.loc[is_dev], col), skill(final.loc[is_hold], col)
            return f"| {label} | {dv[0]:.4f} | {hv[0]:.4f} | {hv[1]:.4f} | {hv[2]:.4f} |"

        rows = [line("Test player Elo (best of its sweep)", "effective_elo"),
                line("Plain career average", "career"), line("**Recency-weighted career rating (selected)**", "rating")]
        h = final.loc[is_hold]
        ci_career, ci_elo = boot_diff(h, "rating", "career"), boot_diff(h, "rating", "effective_elo")

        m = elo.merge(matches[["match_id", "date", "result_class", "exclude_reason"]], on="match_id")
        m = m[m["exclude_reason"] == ""].sort_values(["date", "match_id"]).reset_index(drop=True)
        s = m["result_class"].map({"team_1": 1.0, "team_2": 0.0, "draw": 0.5}).to_numpy()
        dev = m["match_id"].isin(dev_ids).to_numpy()
        hold = (m["date"] >= HOLDOUT_START).to_numpy()
        q = m["team_1_expected"].clip(1e-6, 1 - 1e-6).to_numpy()
        base = np.log(q / (1 - q)).reshape(-1, 1)
        g = squads.set_index("match_id").reindex(m["match_id"])
        edge = ((g["team_1_bat_strength"] - g["team_1_bowl_strength"]) - (g["team_2_bat_strength"] - g["team_2_bowl_strength"])).to_numpy() / 30.0
        x_new, x_elo = np.column_stack([base, edge]), np.column_stack([base, squad_edge(elo_rated, m["match_id"])])

        def brier(X):
            return oof_losses(X[dev], s[dev]), holdout_losses(X, s, dev, hold)

        (bd, bh), (nd, nh), (ed, eh) = brier(base), brier(x_new), brier(x_elo)
        outcome = [f"| Team Elo only | {bd.mean():.5f} | {bh.mean():.5f} | |",
                   f"| Team Elo + squad player Elo | {ed.mean():.5f} | {eh.mean():.5f} | dev {paired_t(bd, ed):+.2f}, holdout {paired_t(bh, eh):+.2f} |",
                   f"| **Team Elo + squad career ratings** | {nd.mean():.5f} | {nh.mean():.5f} | dev {paired_t(bd, nd):+.2f}, holdout {paired_t(bh, nh):+.2f} |"]
        settings = "\n".join(f"| `{k}` | {v} |" for k, v in asdict(best).items())
        text = f"""# Test Player Ratings: Career Rating vs Elo

Generated by `scripts/tst_player_rating_sweep.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 3c).

## Does a pre-match rating predict the player's performance?

Correlation with that Test's runs minus 31 per dismissal (batters) or 31 per wicket minus runs conceded (bowlers). Higher is better. Everything was chosen on Tests from 2004 to 2018; the holdout is 2019 onwards.

| Rating | Development | Holdout | Holdout batters | Holdout bowlers |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Holdout difference, resampling whole Tests (95% CI): selected minus plain career average {ci_career[0]:+.4f} to {ci_career[1]:+.4f}; selected minus player Elo {ci_elo[0]:+.4f} to {ci_elo[1]:+.4f}.

## Do squad ratings improve the match-result prediction on top of team Elo?

| Model | Development Brier | Holdout Brier | Match-paired t vs team Elo (positive = helps) |
|---|---:|---:|---|
{chr(10).join(outcome)}

## Selected constants

| Constant | Value |
|---|---|
{settings}
"""
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text, encoding="utf-8")
        print("\n" + "\n".join(rows))
        print(f"holdout CI: rating-career {ci_career[0]:+.4f} to {ci_career[1]:+.4f} | rating-Elo {ci_elo[0]:+.4f} to {ci_elo[1]:+.4f}")
        print("\n".join(outcome))
        print("SELECTED", asdict(best))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
