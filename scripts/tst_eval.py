"""
Phase 7 of markdowns/win_predictor/test_match_win_predictor_plan.md: evaluates the Test model.

    py scripts/tst_eval.py                    # every stage, then the report
    py scripts/tst_eval.py --stage oof        # held-out metrics, reliability, continuity (every ball)
    py scripts/tst_eval.py --stage softprob   # two heads vs softprob, nested calibration on both, 2004-18
    py scripts/tst_eval.py --stage seed       # how far a harmless refit moves the metrics
    py scripts/tst_eval.py --stage forward    # train on Tests finished before 2025, test on 2025-26
    py scripts/tst_eval.py --stage report     # rebuild the report from saved stage results

Stages run separately because of the laptop's memory. Results: data/processed/research/tst_eval_<stage>.json
Report: outputs/research/tst_eval.md
"""
import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src.models.tst_win_model as W  # noqa: E402
from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.tst_elo_engine import TstEloEngine  # noqa: E402
from src.features.tst_player_ratings import TstPlayerRatingEngine  # noqa: E402
from src.features.tst_venue_engine import TstVenueEngine  # noqa: E402
from src.models.tst_evaluation import METRICS, score_saved_model, summarise  # noqa: E402
from src.models.tst_metrics import log_loss_rows, paired_t  # noqa: E402
from src.models.tst_prematch_model import TstPrematchModel, build_prematch_frame, out_of_fold  # noqa: E402

FRAME = ROOT / "data/processed/research/tst_states_end_of_over.parquet"
RESULTS = ROOT / "data/processed/research"
REPORT = ROOT / "outputs/research/tst_eval.md"
DEV_START, HOLDOUT_START, FORWARD_START = "2004-01-01", "2019-01-01", "2025-01-01"
MIN_T = 2.0
PRIOR = ["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]
PRE_FEATURES = ["elo_logit", "elo_abs", "trailing_draw_rate"]


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(stage, data):
    (RESULTS / f"tst_eval_{stage}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def load(stage):
    path = RESULTS / f"tst_eval_{stage}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def per_match(values, frame) -> np.ndarray:
    return pd.Series(values).groupby(frame["match_id"].to_numpy(), sort=True).mean().to_numpy()


def scores(p, y) -> dict:
    return {name: round(float(fn(p, y).mean()), 6) for name, fn in METRICS.items()}


def stage_oof():
    r = summarise(score_saved_model())
    save("oof", r)
    say(f"oof: {r['tests']} Tests, {r['states']:,} states, {r['overall']}")


def stage_softprob():
    """Same comparison and bar as Phase 6, with nested calibration on both sides. Uses 2004-18 only."""
    from scripts.train_tst import protocol_prior
    raw = pd.read_parquet(FRAME)
    f = protocol_prior(raw)
    del raw
    dev = f.loc[(f["date"] >= DEV_START) & (f["date"] < HOLDOUT_START)].reset_index(drop=True)
    del f
    gc.collect()
    cfg = replace(W.TstWinModel.load().cfg, ramp_overs=0.0)
    y = dev["y_class"].to_numpy()
    t0 = time.time()
    heads = W.TstWinModel(cfg).fit(dev, train_final=False, nested_calibration=True).oof
    say(f"two heads done ({time.time() - t0:.0f}s): {log_loss_rows(heads, y).mean():.4f}")
    soft = W.TstSoftprobModel(cfg).fit(dev, train_final=False, nested_calibration=True).oof
    say(f"softprob done ({time.time() - t0:.0f}s): {log_loss_rows(soft, y).mean():.4f}")
    a, b = per_match(log_loss_rows(heads, y), dev), per_match(log_loss_rows(soft, y), dev)
    ramp = W.TstWinModel.load().cfg.ramp_overs
    ra = W.apply_boundaries(dev, W.apply_ramp(dev, heads, ramp))
    rb = W.apply_boundaries(dev, W.apply_ramp(dev, soft, ramp))
    a2, b2 = per_match(log_loss_rows(ra, y), dev), per_match(log_loss_rows(rb, y), dev)
    t = paired_t(a, b)
    out = {"tests": int(dev["match_id"].nunique()), "states": len(dev), "bar_t": MIN_T,
           "two_heads": scores(heads, y), "softprob": scores(soft, y), "t_softprob_better": round(t, 2),
           "with_opening_ramp": {"overs": ramp, "two_heads": scores(ra, y), "softprob": scores(rb, y),
                                 "t_softprob_better": round(paired_t(a2, b2), 2)},
           "selected": "softprob" if t >= MIN_T else "two heads"}
    save("softprob", out)
    say(f"softprob: {out}")


def stage_seed():
    """Refits the frozen configuration with other random seeds: what a meaningless change does."""
    f = pd.read_parquet(FRAME)
    saved = W.TstWinModel.load()
    cfg, model_class = saved.cfg, type(saved)
    del saved
    y, inn = f["y_class"].to_numpy(), f["innings"].to_numpy()
    original = W._xgb
    runs = {}
    try:
        for seed in (42, 1, 2):
            W._xgb = lambda c, s, **kw: original(c, s, **kw).set_params(random_state=seed)
            t0 = time.time()
            p = model_class(cfg).fit(f, train_final=False, nested_calibration=False).oof
            runs[seed] = {"overall": scores(p, y), **{f"innings_{k}": scores(p[inn == k], y[inn == k]) for k in (1, 2, 3, 4)}}
            say(f"seed {seed}: {runs[seed]['overall']} ({time.time() - t0:.0f}s)")
            del p
            gc.collect()
    finally:
        W._xgb = original
    largest = {scope: {m: round(max(abs(runs[s][scope][m] - runs[42][scope][m]) for s in (1, 2)), 6) for m in METRICS} for scope in runs[42]}
    save("seed", {"runs": {str(k): v for k, v in runs.items()}, "largest_move_from_seed_42": largest})
    say(f"largest move: {largest['overall']}")


def stage_forward():
    """Trains on Tests finished before 2025 and scores Tests starting from 2025, end-of-over states."""
    raw = pd.read_parquet(FRAME)
    innings, matches = TstLoader().load_summary()
    elo, venue = TstEloEngine().run(matches), TstVenueEngine().run(matches, innings)
    _, squads = TstPlayerRatingEngine().run()
    pre = build_prematch_frame(matches, elo, venue, squads, "post_toss").reset_index(drop=True)
    cut = pd.Timestamp(FORWARD_START)
    ends = pd.to_datetime(matches.set_index("match_id")["last_date"])
    train_pre = (pd.to_datetime(pre["match_id"].map(ends)) < cut).to_numpy()
    test_pre = (pd.to_datetime(pre["date"]) >= cut).to_numpy()
    p = np.full((len(pre), 3), np.nan)
    p[train_pre] = out_of_fold(pre.loc[train_pre], PRE_FEATURES, 0.1)
    p[test_pre] = TstPrematchModel(PRE_FEATURES, 0.1).fit(pre.loc[train_pre]).predict_proba(pre.loc[test_pre])
    t = pd.DataFrame(p, columns=["p1", "pd", "p2"]).assign(match_id=pre["match_id"].to_numpy(), team_1=pre["team_1"].to_numpy())
    train_ids, test_ids = set(pre.loc[train_pre, "match_id"]), set(pre.loc[test_pre, "match_id"])
    f = raw[raw["match_id"].isin(train_ids | test_ids)].merge(t, on="match_id", how="left")
    del raw
    is_t1 = (f["batting_team"] == f["team_1"]).to_numpy()
    f["p_pre_bat_win"] = np.where(is_t1, f["p1"], f["p2"]).astype(np.float32)
    f["p_pre_draw"] = f["pd"].astype(np.float32)
    f["p_pre_bowl_win"] = np.where(is_t1, f["p2"], f["p1"]).astype(np.float32)
    f = f.drop(columns=["p1", "pd", "p2", "team_1"])
    tr = f[f["match_id"].isin(train_ids)].reset_index(drop=True)
    te = f[f["match_id"].isin(test_ids)].reset_index(drop=True)
    del f
    gc.collect()

    saved = W.TstWinModel.load()
    model = type(saved)(saved.cfg).fit(tr, train_final=True, nested_calibration=False)
    del saved
    pm = model.predict_batch(te, use_final=True)
    q = W.apply_boundaries(te, te[PRIOR].to_numpy(float))
    y = te["y_class"].to_numpy()
    inn = te["innings"].to_numpy()
    out = {"train_tests": int(tr["match_id"].nunique()), "test_tests": int(te["match_id"].nunique()), "test_states": len(te),
           "straddling_tests_dropped": int(((pd.to_datetime(pre["match_id"].map(ends)) >= cut) & (pd.to_datetime(pre["date"]) < cut)).sum()),
           "first_test": str(pd.to_datetime(te["date"]).min().date()), "last_test": str(pd.to_datetime(te["date"]).max().date()),
           "model": scores(pm, y), "prior": scores(q, y),
           "t_model_better": round(paired_t(per_match(log_loss_rows(q, y), te), per_match(log_loss_rows(pm, y), te)), 2),
           "by_innings": {}}
    for k in (1, 2, 3, 4):
        m = inn == k
        sub = te.loc[m]
        out["by_innings"][str(k)] = {"states": int(m.sum()), "tests": int(sub["match_id"].nunique()),
                                     "prior_log_loss": round(float(log_loss_rows(q[m], y[m]).mean()), 4),
                                     "model_log_loss": round(float(log_loss_rows(pm[m], y[m]).mean()), 4),
                                     "paired_t": round(paired_t(per_match(log_loss_rows(q[m], y[m]), sub), per_match(log_loss_rows(pm[m], y[m]), sub)), 2)}
    save("forward", out)
    say(f"forward: {out}")


def _metric_table(rows) -> str:
    lines = ["| Scope | States | Log-loss | Brier (3-way) | RPS |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {n} | {v['states']:,} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['rps']:.4f} |" for n, v in rows]
    return "\n".join(lines)


def stage_report():
    o, sp, sd, fw = load("oof"), load("softprob"), load("seed"), load("forward")
    if not o:
        raise SystemExit("Run --stage oof first")
    saved = W.TstWinModel.load()
    production = f"Production model: {'one three-class softprob model' if isinstance(saved, W.TstSoftprobModel) else 'two binary heads'}, {saved.cfg.ramp_overs:.0f}-over opening ramp."
    del saved
    parts = ["# Test Model Evaluation", "", production, "", "Generated by `scripts/tst_eval.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 7). Lower is better. "
             "Every prediction comes from a model and calibrator that never saw that Test.", "",
             f"## Held-out metrics: {o['tests']} Tests, {o['states']:,} balls", "",
             _metric_table([("All balls", {"states": o["states"], **o["overall"]})] + [(f"Innings {k}", v) for k, v in o["by_innings"].items()]), "",
             "### Innings 4 by overs left in the match", "", _metric_table(list(o["innings_4_by_time_left"].items())), "",
             "### Against the pre-match probability held constant (log-loss, mean per Test)", "",
             "| Innings | Prior | Model | Improvement | Match-paired t |", "|---|---:|---:|---:|---:|"]
    parts += [f"| {k} | {v['prior_log_loss']:.4f} | {v['model_log_loss']:.4f} | {v['improvement_pct']:+.1f}% | {v['paired_t']:+.2f} |" for k, v in o["versus_prior"].items()]
    parts += ["", "### Reliability (undecided states)", "", "Calibration error is the state-weighted mean gap between predicted and actual frequency.", ""]
    for name, c in o["reliability"].items():
        parts += [f"**{name}** (calibration error {c['calibration_error']:.4f})", "", "| Bin | States | Predicted | Actual |", "|---|---:|---:|---:|"]
        parts += [f"| {i / 10:.1f}-{(i + 1) / 10:.1f} | {c['states'][i]:,} | {c['predicted'][i]:.3f} | {c['actual'][i]:.3f} |" for i in range(10) if c["states"][i]]
        parts.append("")
    c = o["continuity"]
    parts += ["### Continuity (total probability moved, team 1 / draw / team 2)", "",
              f"First ball against the pre-match probability: {c['first_ball_gap_from_prior']:.4f}. Typical ball to ball within an innings: {c['ball_to_ball_within_innings']:.4f}.", "",
              "| Innings break | Breaks | Mean jump | 95th percentile |", "|---|---:|---:|---:|"]
    parts += [f"| {k} to {k + 1} | {c[f'innings_{k}_to_{k + 1}']['breaks']} | {c[f'innings_{k}_to_{k + 1}']['mean_jump']:.4f} | {c[f'innings_{k}_to_{k + 1}']['p95_jump']:.4f} |" for k in (1, 2, 3)]
    if fw:
        parts += ["", f"## Forward check: trained on {fw['train_tests']} Tests finished before 2025, tested on {fw['test_tests']} from {fw['first_test']} to {fw['last_test']}", "",
                  "These Tests were part of the 2019+ holdout, so this is a time-ordered check rather than an untouched one.", "",
                  "| Model | Log-loss | Brier (3-way) | RPS |", "|---|---:|---:|---:|",
                  f"| Pre-match prior held constant | {fw['prior']['log_loss']:.4f} | {fw['prior']['brier']:.4f} | {fw['prior']['rps']:.4f} |",
                  f"| **In-play model** | {fw['model']['log_loss']:.4f} | {fw['model']['brier']:.4f} | {fw['model']['rps']:.4f} |", "",
                  f"Match-paired t: {fw['t_model_better']:+.2f}.", "", "| Innings | Tests | Prior | Model | Match-paired t |", "|---|---:|---:|---:|---:|"]
        parts += [f"| {k} | {v['tests']} | {v['prior_log_loss']:.4f} | {v['model_log_loss']:.4f} | {v['paired_t']:+.2f} |" for k, v in fw["by_innings"].items()]
    if sp:
        parts += ["", f"## Two heads against softprob, nested calibration on both ({sp['tests']} Tests, 2004-18)", "",
                  f"Two heads {sp['two_heads']['log_loss']:.4f}, softprob {sp['softprob']['log_loss']:.4f}, t = {sp['t_softprob_better']:+.2f} against a bar of {sp['bar_t']}. "
                  f"With the {sp['with_opening_ramp']['overs']:.0f}-over ramp: {sp['with_opening_ramp']['two_heads']['log_loss']:.4f} vs {sp['with_opening_ramp']['softprob']['log_loss']:.4f}, t = {sp['with_opening_ramp']['t_softprob_better']:+.2f}. "
                  f"**Selected: {sp['selected']}.**"]
    if sd:
        parts += ["", "## Refit noise", "", "Largest change in each overall metric from refitting with another random seed (two seeds, un-nested calibration): "
                  + ", ".join(f"{m} {v:.6f}" for m, v in sd["largest_move_from_seed_42"]["overall"].items()) + "."]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    say(f"wrote {REPORT.relative_to(ROOT)}")


STAGES = {"oof": stage_oof, "softprob": stage_softprob, "seed": stage_seed, "forward": stage_forward, "report": stage_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(STAGES))
    args = ap.parse_args()
    for name in ([args.stage] if args.stage else list(STAGES)):
        say(f"stage {name}")
        STAGES[name]()
        gc.collect()


if __name__ == "__main__":
    main()
