"""
Phase 3 of markdowns/win_predictor/first_innings_win_predictor_plan.md: train the first-innings
win predictor for each format.

Per format:
  1. states the PRODUCTION way (cricsheet_importer.retrain_full's engine sequence: Elo,
     player Elo with seeds, phase Elo, VenueEngine merged, StateBuilder) -- so venue features
     are real, unlike the backtest's replay path;
  2. the Phase 1/2 frame: labels from the result, second-innings matchup, a start state per
     match, the score regressor's out-of-fold predicted final score. Cached to
     data/processed/research/fi_frame_{fmt}.parquet (--rebuild to redo);
  3. hyperparameters: swept on t20 and od (out-of-fold Brier, fixed GroupKFold folds, no
     final model per the parameter-sweep skill); other formats INHERIT settings -- t20w, hnd
     and hndw from t20, odw from od. Inheriting settings is not sharing data;
  4. pooling: hnd <- t20 and hndw <- t20w first-innings rows (same gender only), never held
     out or scored, tagged is_hundred = 0. No other pooling (user decision 2026-11-20: men's
     and women's data are never shared);
  5. the final model -> data/processed/{fmt}_first_innings_win.pkl (+ out-of-fold report).

Run order matters for pooling (t20 before hnd, t20w before hndw); the default order handles it.

    py scripts/train_first_innings_win.py                          # all six, sweeping t20 + od
    py scripts/train_first_innings_win.py --formats odw --no-sweep  # quick check

Writes data/processed/first_innings_win_params.json, data/processed/fi_win_sweep_{fmt}.csv and
outputs/research/first_innings_win_train.md.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # BLAS only: XGBoost keeps all cores (OMP_NUM_THREADS left alone)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PROCESSED = ROOT / "data/processed"
RESEARCH = PROCESSED / "research"
PARAMS_PATH = PROCESSED / "first_innings_win_params.json"
REPORT = ROOT / "outputs/research/first_innings_win_train.md"
ORDER = ["t20", "t20w", "hnd", "hndw", "od", "odw"]
SWEEP_FORMATS = ("t20", "od")
INHERIT = {"t20w": "t20", "hnd": "t20", "hndw": "t20", "odw": "od"}       # hyperparameters only
GRIDS = {
    "default": {"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "n_estimators": [300, 600], "min_child_weight": [10, 50]},
    # 2nd pass (2026-11-20): the default grid's best t20 setting sat on its simplest corner (depth 3,
    # lr 0.05, 300 trees) and every step up in complexity was worse -- 1.24M rows but only ~10k
    # independent outcomes, so trees overfit match identity. Extend towards simpler models.
    "simple": {"max_depth": [2, 3], "learning_rate": [0.03, 0.05], "n_estimators": [150, 300], "min_child_weight": [50, 200]},
}
GRID = GRIDS["default"]
FRAME_COLS = [
    "match_id", "y", "over", "ball", "is_start_state", "batting_team", "match_date", "competition",
    "runs_scored", "wickets_lost", "balls_remaining", "run_rate", "phase", "recent_runs", "recent_wickets",
    "current_partnership_runs", "venue_avg_first_innings_score", "venue_chase_success_rate", "predicted_final_score",
    "batting_team_elo", "bowling_team_elo", "phase_elo_diff", "batting_squad_elo", "bowling_squad_elo",
    "chase_batting_squad_elo", "defending_bowling_squad_elo", "batter_elo", "non_striker_elo", "bowler_elo",
    "player_elo_diff", "player_recent_form_diff", "toss_won_by_batting_first",
    "p_prematch", "chase_view", "is_final_state",   # continuity fix (first_innings_continuity_fix_plan.md)
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_states(fmt):
    """= cricsheet_importer.retrain_full steps 1-3 (no model fitting, no file side effects
    beyond the engines' own caches)."""
    from src.data_processing.build_states import StateBuilder
    from src.data_processing.format_spec import SEED_SOURCE, spec
    from src.data_processing.load_data import CricketDataLoader
    from src.data_processing.match_metadata import MatchMetadataExtractor
    from src.features.elo_engine import EloEngine
    from src.features.phase_elo_engine import PhaseEloEngine
    from src.features.player_elo_engine import PlayerEloEngine, build_seed_ratings
    from src.features.venue_engine import VenueEngine

    sp = spec(fmt)
    deliveries = CricketDataLoader("data/raw", format_type=fmt).load_all()
    meta_df = MatchMetadataExtractor("data/raw", format_type=fmt).extract_all()
    meta_df = meta_df[meta_df["gender"] == sp["gender"]].copy()
    deliveries = deliveries[deliveries["match_id"].isin(meta_df["match_id"])].copy()
    elo_df = EloEngine(use_dynamic_k=True, use_margin=True, use_decay=True, use_home_away=False, format_type=fmt).run(meta_df)
    seed = build_seed_ratings(fmt) if fmt in SEED_SOURCE else None
    player_elo_df = PlayerEloEngine(format_type=fmt, form_window=15).run(deliveries, elo_df, seed_ratings=seed)
    phase_elo_df = PhaseEloEngine(format_type=fmt).run(deliveries, elo_df)
    venue_df = VenueEngine(format_type=fmt).run(meta_df, deliveries)
    elo_df = elo_df.merge(venue_df, on="match_id", how="left")
    states = StateBuilder(deliveries, elo_df, player_elo_df=player_elo_df, phase_elo_df=phase_elo_df,
                          total_overs=sp["total_overs"], format_type=fmt, balls_per_over=sp["balls_per_over"]).build()
    return states, meta_df, player_elo_df


def build_frame(fmt, rebuild=False):
    from src.data_processing.first_innings_win_states import prepare_first_innings_frame
    from src.models.first_innings_predictor import FirstInningsPredictor
    from src.models.xgb_win_probability import XGBWinProbabilityModel

    path = RESEARCH / f"fi_frame_{fmt}.parquet"
    if path.exists() and not rebuild:
        f = pd.read_parquet(path)
        if "is_final_state" not in f:           # frames cached before the flag existed (the order is already sorted)
            from src.data_processing.first_innings_win_states import mark_final_states
            f = mark_final_states(f)
        return f
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        states, meta_df, player_elo_df = build_states(fmt)
    log(f"[{fmt}] states built: {len(states):,} rows ({time.time() - t0:.0f}s)")
    sm = FirstInningsPredictor(format_type=fmt)
    chase = XGBWinProbabilityModel(format_type=fmt)
    with contextlib.redirect_stdout(io.StringIO()):
        sm.fit(None, cache_path=str(PROCESSED / f"{fmt}_first_innings_regressor.pkl"))
        chase.fit(None, cache_path=str(PROCESSED / f"{fmt}_xgb_models.pkl"))
        f = prepare_first_innings_frame(states, meta_df, player_elo_df, sm, chase, fmt)
    excluded = f.attrs.get("excluded", {})
    del states
    log(f"[{fmt}] neighbour views: p_prematch {f['p_prematch'].notna().mean():.1%}, "
        f"chase_view {f['chase_view'].notna().mean():.1%} of states")
    f = f[[c for c in FRAME_COLS if c in f.columns]].copy()
    for c in ("batting_team", "competition", "phase", "match_date"):
        if c in f:
            f[c] = f[c].astype(str)
    RESEARCH.mkdir(parents=True, exist_ok=True)
    f.to_parquet(path, index=False)
    log(f"[{fmt}] frame: {len(f):,} rows, {f['match_id'].nunique():,} matches, excluded {excluded} ({time.time() - t0:.0f}s)")
    return f


def make_model(fmt, params):
    from src.models.first_innings_win_model import FirstInningsWinModel
    return FirstInningsWinModel(format_type=fmt, **params)


def pool_for(fmt):
    from src.data_processing.format_spec import POOL_SOURCE, spec
    from src.models.first_innings_win_model import FirstInningsWinModel

    src = POOL_SOURCE.get(fmt)
    if not src:
        return None, None
    assert spec(src)["gender"] == spec(fmt)["gender"], "pooling across genders is not allowed"
    pf = build_frame(src)
    X = FirstInningsWinModel(format_type=src)._features(pf)
    X["is_hundred"] = 0.0
    return X, pf["y"].astype(int)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def buckets(frame):
    done = 1 - frame["balls_remaining"].astype(float) / frame["balls_remaining"].astype(float).max()
    b = pd.cut(done, [-0.001, 0.25, 0.5, 0.75, 1.0], labels=["0-25%", "25-50%", "50-75%", "75-100%"]).astype(str)
    b[frame["is_start_state"].values] = "start"
    last = frame.groupby("match_id").cumcount(ascending=False) == 0
    b[last.values] = "end"
    return b


def sweep(fmt, frame, pool):
    rows = []
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(keys, combo))
        t0 = time.time()
        m = make_model(fmt, params)
        with contextlib.redirect_stdout(io.StringIO()):
            m.fit(frame, train_final_model=False, pool_X=pool[0], pool_y=pool[1])
        p = m.predict_batch(frame)
        rows.append({**params, "oof_brier": brier(p, frame["y"]), "seconds": round(time.time() - t0)})
        log(f"[{fmt}] sweep {len(rows)}/{np.prod([len(v) for v in GRID.values()])} {params}: "
            f"OOF Brier {rows[-1]['oof_brier']:.5f} ({rows[-1]['seconds']}s)")
    res = pd.DataFrame(rows).sort_values("oof_brier")
    res.to_csv(PROCESSED / f"fi_win_sweep_{fmt}.csv", index=False)
    best = res.iloc[0]
    return {k: (int(best[k]) if k in ("max_depth", "n_estimators", "min_child_weight") else float(best[k])) for k in keys}


def report_section(fmt, frame, p, params, extra):
    pre = pd.read_parquet(RESEARCH / "prematch_predictions.parquet")
    pre = pre[pre["format"] == fmt][["match_id", "team_1", "p_xi"]]
    f = frame.assign(p=p, bucket=buckets(frame)).merge(pre, on="match_id", how="left")
    f["p_pre"] = np.where(f["team_1"] == f["batting_team"], f["p_xi"], 1 - f["p_xi"])
    lines = [f"## {fmt}", "", f"Settings: {params}. {extra}", "",
             f"{f['match_id'].nunique():,} matches, {len(f):,} states; out-of-fold Brier {brier(f['p'], f['y']):.4f}.", "",
             "| Point in the innings | States | Model (all matches) | Matches with a pre-match prediction | Model | Pre-match |",
             "|---|---:|---:|---:|---:|---:|"]
    for b in ["start", "0-25%", "25-50%", "50-75%", "75-100%", "end"]:
        g = f[f["bucket"] == b]
        gp = g[g["p_pre"].notna()]
        lines.append(f"| {b} | {len(g):,} | {brier(g['p'], g['y']):.4f} | {gp['match_id'].nunique():,} | "
                     f"{brier(gp['p'], gp['y']):.4f} | {brier(gp['p_pre'], gp['y']):.4f} |" if len(gp) else
                     f"| {b} | {len(g):,} | {brier(g['p'], g['y']):.4f} | 0 | – | – |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=ORDER)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild cached frames")
    ap.add_argument("--grid", choices=sorted(GRIDS), default="default", help="Hyperparameter grid for the sweep")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    global GRID
    GRID = GRIDS[args.grid]
    params_all = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    sections = {}
    for fmt in [f for f in ORDER if f in args.formats]:
        t0 = time.time()
        frame = build_frame(fmt, rebuild=args.rebuild)
        pool = pool_for(fmt)
        if pool[0] is not None:
            log(f"[{fmt}] pooling {len(pool[0]):,} rows from its same-gender pool source")
        if fmt in SWEEP_FORMATS and not args.no_sweep:
            params = sweep(fmt, frame, pool)
            note = f"swept ({np.prod([len(v) for v in GRID.values()])} settings, best by out-of-fold Brier)"
        else:
            # Non-swept formats try their sweep source's settings AND the model's own defaults,
            # keeping whichever has the lower out-of-fold Brier: inheriting blindly made odw worse
            # (0.1834 on od's settings vs 0.1791 on defaults, 2026-11-20). Seconds per format.
            inherited = params_all.get(INHERIT.get(fmt, fmt)) or {}
            scores = {}
            for name, cand in (("inherited", inherited), ("defaults", {})):
                if name == "inherited" and not inherited:
                    continue
                m = make_model(fmt, cand)
                with contextlib.redirect_stdout(io.StringIO()):
                    m.fit(frame, train_final_model=False, pool_X=pool[0], pool_y=pool[1])
                scores[name] = (brier(m.predict_batch(frame), frame["y"]), cand)
            choice = min(scores, key=lambda k: scores[k][0])
            params = scores[choice][1]
            note = (f"{'inherited from ' + INHERIT.get(fmt, fmt) if choice == 'inherited' else 'model defaults'} "
                    f"(OOF Brier: " + ", ".join(f"{k} {v[0]:.4f}" for k, v in scores.items()) + ")")
            log(f"[{fmt}] settings: {note}")
        if pool[0] is not None:
            note += f"; pooled {len(pool[0]):,} same-gender rows"
        params_all[fmt] = params
        PARAMS_PATH.write_text(json.dumps(params_all, indent=2))
        out = PROCESSED / f"{fmt}_first_innings_win.pkl"
        out.unlink(missing_ok=True)                     # fit() loads an existing cache instead of training
        m = make_model(fmt, params)
        with contextlib.redirect_stdout(io.StringIO()):
            m.fit(frame, cache_path=str(out), pool_X=pool[0], pool_y=pool[1])
        p = m.predict_batch(frame)                      # out of fold: every training match is in the fold map
        sections[fmt] = report_section(fmt, frame, p, params, note)
        log(f"[{fmt}] trained -> {out.name}: OOF Brier {brier(p, frame['y']):.4f} ({time.time() - t0:.0f}s)")
        prev = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
        keep = [s for s in prev.split("\n## ")[1:] if s.split("\n", 1)[0].strip() not in sections]
        body = ["# First-Innings Win Predictor: Training (Phase 3)", "",
                "> Generated by `scripts/train_first_innings_win.py`. Out-of-fold Brier of P(side batting first wins); "
                "pre-match = research Phase 1's held-out pre-match model (matches since 2021-07).", ""]
        for s in keep:
            body += ["## " + s.rstrip(), ""]
        for f_, lines in sections.items():
            body += lines + [""]
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    main()
