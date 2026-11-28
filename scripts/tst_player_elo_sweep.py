"""
Phase 3c of markdowns/win_predictor/test_match_win_predictor_plan.md: tunes the Test player-Elo
constants.

Objective: how well a player's PRE-match rating predicts what they then do in that Test, as the
correlation with runs minus 31 per dismissal (batters) and 31 per wicket minus runs conceded
(bowlers). Tens of thousands of individual performances can separate settings that 585 match
results cannot. Constants are chosen ONLY on Tests from 2004 to 2018; 2019 onwards is an untouched
holdout. The holdout also reports whether squad ratings improve the prediction of match results
on top of team Elo, which is the question that matters for Phases 4-6.

    py scripts/tst_player_elo_sweep.py

Output: outputs/research/tst_player_elo_sweep.md
"""
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.player_elo_engine import PlayerEloEngine  # noqa: E402
from src.features.tst_elo_engine import TstEloEngine  # noqa: E402
from src.features.tst_player_elo_engine import TstPlayerEloEngine  # noqa: E402
from src.utils.cache_manager import CacheManager  # noqa: E402

REPORT = ROOT / "outputs/research/tst_player_elo_sweep.md"
DEV_START, HOLDOUT_START = "2004-01-01", "2019-01-01"
RUNS_PER_WICKET = 31.0   # fixed yardstick, deliberately not one of the swept values
PRIOR_DISMISSALS = 3.0   # shrinkage for the plain career-average benchmark
N_BOOT = 400
GRID = {
    "k_runs": [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3],
    "wicket_value": [25, 31, 40, 50, 65, 80, 100, 130],
    "decay_days": [365, 730, 1460, math.inf],
    "min_matches_reliable": [1, 2, 3, 5, 10],
}
START = {"k_runs": 0.1, "wicket_value": 50.0, "decay_days": 730.0, "min_matches_reliable": 3.0}
MAX_ROUNDS = 2


def performance_table(stats, dates) -> pd.DataFrame:
    """One row per player, role and match, with the outcome and a career-average benchmark."""
    bat, bowl, _ = stats
    b = bat.groupby(["match_id", "batter"], as_index=False)[["runs", "dismissals"]].sum().rename(columns={"batter": "player"})
    b["role"], b["value"], b["num"], b["den"] = "batter", b["runs"] - RUNS_PER_WICKET * b["dismissals"], b["runs"], b["dismissals"]
    w = bowl.groupby(["match_id", "bowler"], as_index=False)[["runs_conceded", "wickets"]].sum().rename(columns={"bowler": "player"})
    w["role"], w["value"], w["num"], w["den"] = "bowler", RUNS_PER_WICKET * w["wickets"] - w["runs_conceded"], w["runs_conceded"], w["wickets"]
    t = pd.concat([b[["match_id", "player", "role", "value", "num", "den"]], w[["match_id", "player", "role", "value", "num", "den"]]], ignore_index=True)
    t["date"] = t["match_id"].map(dates)
    t = t.sort_values(["role", "player", "date", "match_id"]).reset_index(drop=True)
    g = t.groupby(["role", "player"])
    prior_num, prior_den = g["num"].cumsum() - t["num"], g["den"].cumsum() - t["den"]
    avg = (prior_num + RUNS_PER_WICKET * PRIOR_DISMISSALS) / (prior_den + PRIOR_DISMISSALS)
    t["career"] = np.where(t["role"] == "batter", avg, -avg)  # higher is better for both roles
    return t


def corr(x, y, w=None):
    return float(np.corrcoef(x, y)[0, 1]) if w is None else float(np.cov(x, y, aweights=w)[0, 1] / math.sqrt(np.cov(x, aweights=w) * np.cov(y, aweights=w)))


def skill(frame: pd.DataFrame, col: str, w=None) -> tuple:
    """(mean of the batter and bowler correlations, batter, bowler)."""
    out = []
    for role in ("batter", "bowler"):
        mask = (frame["role"] == role).to_numpy()
        out.append(corr(frame[col].to_numpy()[mask], frame["value"].to_numpy()[mask], None if w is None else w[mask]))
    return (out[0] + out[1]) / 2.0, out[0], out[1]


def squad_edge(df: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """(team 1 batting + bowling - team 2 batting - bowling) / 2, in log-odds units."""
    g = df.groupby("match_id", sort=False)[["team_1_batting_squad_elo", "team_1_bowling_squad_elo",
                                            "team_2_batting_squad_elo", "team_2_bowling_squad_elo"]].first().reindex(ids)
    edge = (g["team_1_batting_squad_elo"] + g["team_1_bowling_squad_elo"]
            - g["team_2_batting_squad_elo"] - g["team_2_bowling_squad_elo"]) / 2.0
    return edge.fillna(0.0).to_numpy() * math.log(10) / 400.0


def _fit(X, s):
    """Logistic fit to a fractional target: each Test appears as a win and a loss, weighted."""
    XX, yy, w = np.vstack([X, X]), np.r_[np.ones(len(s)), np.zeros(len(s))], np.r_[s, 1.0 - s]
    keep = w > 0
    return LogisticRegression(C=1e6, max_iter=500).fit(XX[keep], yy[keep], sample_weight=w[keep])


def oof_losses(X, s):
    out = np.empty(len(s))
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
        out[te] = _fit(X[tr], s[tr]).predict_proba(X[te])[:, 1]
    return (out - s) ** 2


def holdout_losses(X, s, dev, hold):
    return (_fit(X[dev], s[dev]).predict_proba(X[hold])[:, 1] - s[hold]) ** 2


def paired_t(worse, better):
    d = worse - better
    return float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))


def boot_diff(frame, a, b):
    """95% interval for skill(a) - skill(b), resampling whole Tests."""
    ids, codes = np.unique(frame["match_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(42)
    out = []
    for _ in range(N_BOOT):
        counts = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)))
        w = counts[codes].astype(float)
        keep = w > 0
        sub = frame.loc[keep]
        out.append(skill(sub, a, w[keep])[0] - skill(sub, b, w[keep])[0])
    return np.percentile(out, [2.5, 97.5])


def main():
    # The sweep must not leave entries for its throwaway runs in the shared cache manifest.
    CacheManager.register_cache = classmethod(lambda cls, *a, **k: None)
    tmp = tempfile.mkdtemp(prefix="tst_player_sweep_")
    try:
        d, _, matches = TstLoader().load_all()
        elo = TstEloEngine().run(matches)
        dates = matches.set_index("match_id")["date"]
        probe = TstPlayerEloEngine(processed_path=tmp)
        stats = probe.aggregate(d, elo)
        perf = performance_table(stats, dates)
        perf = perf[perf["match_id"].isin(matches.loc[matches["exclude_reason"] == "", "match_id"])].copy()
        is_dev = ((perf["date"] >= DEV_START) & (perf["date"] < HOLDOUT_START)).to_numpy()
        is_hold = (perf["date"] >= HOLDOUT_START).to_numpy()
        key = ["match_id", "player", "role"]

        def attach(rated):
            return perf.merge(rated[key + ["effective_elo"]], on=key, how="left").assign(
                effective_elo=lambda f: f["effective_elo"].fillna(1500.0))

        shared = d[["match_id", "batting_team", "batter", "bowler", "runs_off_bat", "total_runs", "wicket",
                    "is_wide", "is_noball"]].copy()
        inherited_df = PlayerEloEngine(format_type="tst", form_window=15, processed_path=tmp).run(shared, elo, force=True)
        inherited = attach(inherited_df)
        del shared, d

        cache = {}

        def score(cfg):
            k = tuple(cfg[n] for n in GRID)
            if k not in cache:
                rated = TstPlayerEloEngine(processed_path=tmp, **cfg).run(None, elo, precomputed_stats=stats)
                cache[k] = skill(attach(rated).loc[is_dev], "effective_elo")[0]
            return cache[k]

        best, best_score = dict(START), score(START)
        for rnd in range(MAX_ROUNDS):
            moved = False
            for name, values in GRID.items():
                for v in values:
                    c = {**best, name: float(v)}
                    sc = score(c)
                    if sc > best_score + 1e-5:
                        best, best_score, moved = c, sc, True
                print(f"  round {rnd + 1}, {name}: {best} dev skill {best_score:.4f} ({len(cache)} runs)", flush=True)
            if not moved:
                break

        final_rated = TstPlayerEloEngine(processed_path=tmp, **best).run(None, elo, precomputed_stats=stats)
        final = attach(final_rated)
        final["inherited"] = inherited["effective_elo"].to_numpy()

        def line(label, col, frame):
            dv, hv = skill(frame.loc[is_dev], col), skill(frame.loc[is_hold], col)
            return f"| {label} | {dv[0]:.4f} | {hv[0]:.4f} | {hv[1]:.4f} | {hv[2]:.4f} |"

        perf_rows = [line("Plain career average (benchmark)", "career", final),
                     line("Shared engine, as a new format would inherit it", "inherited", final),
                     line("**Test engine (selected)**", "effective_elo", final)]
        lo1, hi1 = boot_diff(final.loc[is_hold], "effective_elo", "career")
        lo2, hi2 = boot_diff(final.loc[is_hold], "effective_elo", "inherited")

        m = elo.merge(matches[["match_id", "date", "result_class", "exclude_reason"]], on="match_id")
        m = m[m["exclude_reason"] == ""].sort_values(["date", "match_id"]).reset_index(drop=True)
        s = m["result_class"].map({"team_1": 1.0, "team_2": 0.0, "draw": 0.5}).to_numpy()
        dev = ((m["date"] >= DEV_START) & (m["date"] < HOLDOUT_START)).to_numpy()
        hold = (m["date"] >= HOLDOUT_START).to_numpy()
        p = m["team_1_expected"].clip(1e-6, 1 - 1e-6).to_numpy()
        base = np.log(p / (1 - p)).reshape(-1, 1)
        x = np.column_stack([base, squad_edge(final_rated, m["match_id"])])
        bd, bh = oof_losses(base[dev], s[dev]), holdout_losses(base, s, dev, hold)
        fd, fh = oof_losses(x[dev], s[dev]), holdout_losses(x, s, dev, hold)
        t_dev, t_hold = paired_t(bd, fd), paired_t(bh, fh)
        edges = [f"{k}={best[k]}" for k, vals in GRID.items() if best[k] in (float(min(vals)), float(max(vals)))]
        settings = "\n".join(f"| `{k}` | {v} |" for k, v in best.items())
        text = f"""# Test Player Elo Sweep

Generated by `scripts/tst_player_elo_sweep.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 3c).

## Does a pre-match rating predict the player's performance?

Correlation with runs minus {RUNS_PER_WICKET:.0f} per dismissal (batters) or {RUNS_PER_WICKET:.0f} per wicket minus runs conceded (bowlers), in that Test. Higher is better. Constants were chosen on Tests from 2004 to 2018; the holdout is 2019 onwards.

| Rating | Development | Holdout | Holdout batters | Holdout bowlers |
|---|---:|---:|---:|---:|
{chr(10).join(perf_rows)}

Holdout difference, resampling whole Tests (95% CI): selected minus career average {lo1:+.4f} to {hi1:+.4f}; selected minus inherited engine {lo2:+.4f} to {hi2:+.4f}.

## Do squad ratings improve the match-result prediction on top of team Elo?

| Model | Development Brier | Holdout Brier |
|---|---:|---:|
| Team Elo only | {bd.mean():.5f} | {bh.mean():.5f} |
| Team Elo + squad ratings | {fd.mean():.5f} | {fh.mean():.5f} |

Match-paired t (positive = squad ratings help): development {t_dev:+.2f}, holdout {t_hold:+.2f}.

## Selected constants

Values at the edge of the search grid: {', '.join(edges) or 'none'}.

| Constant | Value |
|---|---:|
{settings}
"""
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text, encoding="utf-8")
        print("\n" + "\n".join(perf_rows))
        print(f"holdout selected - career: {lo1:+.4f} to {hi1:+.4f} | selected - inherited: {lo2:+.4f} to {hi2:+.4f}")
        print(f"Result Brier, Elo only: dev {bd.mean():.5f} hold {bh.mean():.5f} | + squad: dev {fd.mean():.5f} hold {fh.mean():.5f} | t dev {t_dev:+.2f} hold {t_hold:+.2f}")
        print("At a grid edge:", edges or "none")
        print("SELECTED", best)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
