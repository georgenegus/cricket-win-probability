"""
Phase 6 of markdowns/win_predictor/test_match_win_predictor_plan.md: selects and trains the in-play
three-way Test model.

Every choice (clock, feature groups, hyperparameters, monotone constraints, architecture) is made on
Tests from 2004 to 2018, scored out of fold. A change is kept only with a match-paired t of at least
2. The pre-match input follows the same split: out of fold within 2004-18, and for 2019 onwards from
a model trained only on 2004-18. The final model is then scored once on 2019+.

    py scripts/train_tst.py                 # build the training rows, select, evaluate, save
    py scripts/train_tst.py --reuse-frame   # reuse the saved end-of-over rows
    py scripts/train_tst.py --timing        # time one configuration and stop
    py scripts/train_tst.py --reuse-frame --from-architecture
                                            # keep the recorded features and hyperparameters, redo the rest

Output: data/processed/tst_win_model.pkl, outputs/research/tst_train.md
"""
import argparse
import gc
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.data_processing.tst_states import FEATURE_COLUMNS, LABEL_COLUMNS, TstStateBuilder, build_states  # noqa: E402
from src.features.tst_elo_engine import TstEloEngine  # noqa: E402
from src.features.tst_player_ratings import TstPlayerRatingEngine  # noqa: E402
from src.features.tst_venue_engine import TstVenueEngine  # noqa: E402
from src.models.tst_metrics import brier_rows, log_loss_rows, paired_t, rps_rows  # noqa: E402
from src.models.tst_prematch_model import TstPrematchModel, build_prematch_frame, out_of_fold  # noqa: E402
from src.models.tst_win_model import (CLOCKS, FEATURE_GROUPS, TstSoftprobModel, TstWinConfig, TstWinModel,  # noqa: E402
                                      apply_boundaries, apply_ramp, boundary_masks, feature_list)

FRAME_PATH = ROOT / "data/processed/research/tst_states_end_of_over.parquet"
REPORT = ROOT / "outputs/research/tst_train.md"
PROGRESS = ROOT / "data/processed/research/tst_train_progress.json"
DEV_START, HOLDOUT_START = "2004-01-01", "2019-01-01"
MIN_T = 2.0
HYPER_GRID = {
    "max_depth": [3, 4, 5, 6],
    "min_child_weight": [50.0, 100.0, 200.0, 400.0, 800.0],
    "reg_lambda": [1.0, 5.0, 20.0],
}
RATE_GRID = [(0.03, 500), (0.05, 300), (0.08, 200)]
EARLY_OVER = 1  # the search rows hold every second over, so over 1 is the first one available
OFFSET_MIN_GAP_CUT = 0.25  # the prior offset must narrow the early gap by at least this share
RAMP_GRID = [5, 10, 20, 30, 45, 60, 90, 120, 180, 250]


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def end_of_over_rows() -> pd.DataFrame:
    """The last delivery of each over: about one state in six, each a full snapshot of the match."""
    inputs = TstStateBuilder().load_inputs()
    dates = inputs["matches"].set_index("match_id")["date"]
    s = build_states(**inputs)
    del inputs
    gc.collect()
    keep = s.groupby(["match_id", "innings", "over"], sort=False, observed=True)["delivery_seq"].transform("max") == s["delivery_seq"]
    f = s.loc[keep, ["match_id", "over", "batting_team"] + FEATURE_COLUMNS + LABEL_COLUMNS + ["fold"]].reset_index(drop=True)
    del s
    gc.collect()
    f["batting_team"] = f["batting_team"].astype(str)
    f["date"] = f["match_id"].map(dates)
    FRAME_PATH.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FRAME_PATH, index=False)
    return f


def protocol_prior(frame: pd.DataFrame) -> pd.DataFrame:
    """Replaces the pre-match input so nothing from 2019+ reaches a 2004-18 row, or the reverse."""
    innings, matches = TstLoader().load_summary()
    elo, venue = TstEloEngine().run(matches), TstVenueEngine().run(matches, innings)
    _, squads = TstPlayerRatingEngine().run()
    pre = build_prematch_frame(matches, elo, venue, squads, "post_toss")
    feats = ["elo_logit", "elo_abs", "trailing_draw_rate"]
    dev = ((pre["date"] >= DEV_START) & (pre["date"] < HOLDOUT_START)).to_numpy()
    hold = (pre["date"] >= HOLDOUT_START).to_numpy()
    p = np.full((len(pre), 3), np.nan)
    p[dev] = out_of_fold(pre.loc[dev], feats, 0.1)
    p[hold] = TstPrematchModel(feats, 0.1).fit(pre.loc[dev]).predict_proba(pre.loc[hold])
    t = pd.DataFrame(p, columns=["p1", "pd", "p2"]).assign(match_id=pre["match_id"].to_numpy(), team_1=pre["team_1"].to_numpy())
    out = frame.merge(t, on="match_id", how="left")
    is_t1 = (out["batting_team"] == out["team_1"]).to_numpy()
    out["p_pre_bat_win"] = np.where(is_t1, out["p1"], out["p2"]).astype(np.float32)
    out["p_pre_draw"] = out["pd"].astype(np.float32)
    out["p_pre_bowl_win"] = np.where(is_t1, out["p2"], out["p1"]).astype(np.float32)
    return out.drop(columns=["p1", "pd", "p2", "team_1"])


def per_match(values, frame) -> np.ndarray:
    return pd.Series(values).groupby(frame["match_id"].to_numpy(), sort=True).mean().to_numpy()


def first_over_gap(frame, p) -> float:
    """How far the model sits from the pre-match prior in the earliest overs of the match."""
    m = (frame["innings"].to_numpy() == 1) & (frame["over"].to_numpy() <= EARLY_OVER)
    prior = frame.loc[m, ["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float)
    return float(np.abs(p[m] - prior).sum(axis=1).mean() / 2.0)


class Search:
    def __init__(self, frame):
        self.f = frame
        self.y = frame["y_class"].to_numpy()
        self.late = frame["innings"].to_numpy() >= 3
        self.cache, self.runs = {}, 0

    def losses(self, cfg):
        if cfg not in self.cache:
            t0 = time.time()
            p = TstWinModel(cfg).fit(self.f, train_final=False, nested_calibration=False).oof
            l = log_loss_rows(p, self.y)
            self.cache[cfg] = (per_match(l, self.f), per_match(l[self.late], self.f.loc[self.late]), float(l.mean()), first_over_gap(self.f, p))
            self.runs += 1
            say(f"    run {self.runs}: log-loss {l.mean():.4f}, early gap from prior {self.cache[cfg][3]:.3f} ({time.time() - t0:.0f}s)")
            gc.collect()
        return self.cache[cfg]


def table(rows):
    head = "| Model | Log-loss | Brier (3-way) | RPS |\n|---|---:|---:|---:|"
    return head + "\n" + "\n".join(f"| {n} | {log_loss_rows(p, y).mean():.4f} | {brier_rows(p, y).mean():.4f} | {rps_rows(p, y).mean():.4f} |" for n, p, y in rows)


def by_innings(frame, p, prior):
    y = frame["y_class"].to_numpy()
    inn = frame["innings"].to_numpy()
    out = ["| Innings | States | Pre-match prior | In-play model | Improvement |", "|---|---:|---:|---:|---:|"]
    for k in (1, 2, 3, 4):
        m = inn == k
        a, b = log_loss_rows(prior[m], y[m]).mean(), log_loss_rows(p[m], y[m]).mean()
        out.append(f"| {k} | {int(m.sum()):,} | {a:.4f} | {b:.4f} | {100 * (a - b) / a:+.1f}% |")
    return "\n".join(out)


def select_config(search, base, all_groups, log):
    """Stages 0 to 4: prior offset, clock, feature groups, hyperparameters, monotone constraints."""
    # 0. Does boosting from the pre-match probability help? It must cut the early gap from the
    # prior substantially, without significantly hurting accuracy.
    say("stage 0: start from the pre-match prior")
    with_prior, without = search.losses(replace(base, prior_offset=True)), search.losses(base)
    t_offset = paired_t(without[0], with_prior[0])
    use_offset = t_offset > -MIN_T and with_prior[3] <= (1.0 - OFFSET_MIN_GAP_CUT) * without[3]
    base = replace(base, prior_offset=use_offset)
    log["prior_offset"] = {"selected": use_offset, "log_loss_with": round(with_prior[2], 4), "log_loss_without": round(without[2], 4),
                           "t_offset_better": round(t_offset, 2), "early_gap_with": round(with_prior[3], 4), "early_gap_without": round(without[3], 4)}
    say(f"prior offset: {log['prior_offset']}")

    # 1. Which time clock?
    say("stage 1: time clock")
    results = {c: search.losses(replace(base, features=feature_list(c, all_groups))) for c in CLOCKS}
    clock, clock_notes = "fixed", {}
    for c in ("local", "local_spin"):
        t_all, t_late = paired_t(results["fixed"][0], results[c][0]), paired_t(results["fixed"][1], results[c][1])
        clock_notes[c] = {"log_loss": round(results[c][2], 4), "t_all": round(t_all, 2), "t_innings_3_4": round(t_late, 2)}
        if max(t_all, t_late) >= MIN_T and t_all > -MIN_T and results[c][2] < results[clock][2]:
            clock = c
    log["clock"] = {"selected": clock, "fixed_log_loss": round(results["fixed"][2], 4), "alternatives": clock_notes}
    say(f"clock: {log['clock']}")

    # 2. Which feature groups earn their place?
    say("stage 2: feature groups")
    groups, dropped = list(all_groups), []
    while groups:
        full = search.losses(replace(base, features=feature_list(clock, groups)))
        ts = {g: paired_t(search.losses(replace(base, features=feature_list(clock, [x for x in groups if x != g])))[0], full[0]) for g in groups}
        weakest = min(ts, key=ts.get)
        say(f"  t when removed: { {k: round(v, 2) for k, v in ts.items()} }")
        if ts[weakest] >= MIN_T:
            break
        dropped.append((weakest, round(ts[weakest], 2)))
        groups.remove(weakest)
    log["groups"] = {"kept": groups, "dropped": dropped}
    cfg = replace(base, features=feature_list(clock, groups))
    PROGRESS.write_text(json.dumps(log, indent=1))

    # 3. Hyperparameters: a change must beat the current best with t of at least 2.
    say("stage 3: hyperparameters")
    for name, values in HYPER_GRID.items():
        for v in values:
            c = replace(cfg, **{name: v})
            if c != cfg and paired_t(search.losses(cfg)[0], search.losses(c)[0]) >= MIN_T:
                cfg = c
    for lr, n in RATE_GRID:
        c = replace(cfg, learning_rate=lr, n_estimators=n)
        if c != cfg and paired_t(search.losses(cfg)[0], search.losses(c)[0]) >= MIN_T:
            cfg = c
    log["hyperparameters"] = {k: v for k, v in asdict(cfg).items() if k != "features"}
    say(f"hyperparameters: {log['hyperparameters']}")

    # 4. Monotone constraints stay unless they cost log-loss.
    free = replace(cfg, monotone=False)
    t_mono = paired_t(search.losses(cfg)[0], search.losses(free)[0])
    if t_mono >= MIN_T:
        cfg = free
    log["monotone"] = {"kept": cfg.monotone, "t_of_removing": round(t_mono, 2)}
    PROGRESS.write_text(json.dumps(log, indent=1))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse-frame", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--from-architecture", action="store_true", help="reuse recorded stage 0-4 choices")
    args = ap.parse_args()

    raw = pd.read_parquet(FRAME_PATH) if args.reuse_frame and FRAME_PATH.exists() else end_of_over_rows()
    say(f"end-of-over rows: {len(raw):,} across {raw['match_id'].nunique()} Tests")
    bat_won, bowl_won = boundary_masks(raw)
    y = raw["y_class"].to_numpy()
    wrong = int((bat_won & (y != 0)).sum() + (bowl_won & (y != 2)).sum())
    say(f"boundary rules: {int(bat_won.sum() + bowl_won.sum()):,} decided states, {wrong} contradict the recorded result")
    if wrong:
        raise SystemExit("A boundary rule contradicts a recorded result")

    f = protocol_prior(raw)
    dev_mask = ((f["date"] >= DEV_START) & (f["date"] < HOLDOUT_START)).to_numpy()
    hold_mask = (f["date"] >= HOLDOUT_START).to_numpy()
    dev_all = f.loc[dev_mask].reset_index(drop=True)
    # The search uses every second over: neighbouring overs carry almost the same information.
    dev = dev_all.loc[dev_all["over"] % 2 == 1].reset_index(drop=True)
    say(f"search rows {len(dev):,} | full development rows {len(dev_all):,} | holdout rows {int(hold_mask.sum()):,}")
    search = Search(dev)

    all_groups = list(FEATURE_GROUPS)
    base = TstWinConfig(features=feature_list("fixed", all_groups))
    if args.timing:
        t0 = time.time()
        search.losses(base)
        say(f"one configuration: {time.time() - t0:.0f}s")
        return

    if args.from_architecture:
        log = json.loads(PROGRESS.read_text(encoding="utf-8"))
        cfg = replace(TstWinModel.load().cfg, ramp_overs=0.0)
    else:
        log = {}
        cfg = select_config(search, base, all_groups, log)

    # 5. Two heads against one three-way model, on the full development rows.
    say("stage 5: challenger")
    y_dev = dev_all["y_class"].to_numpy()
    # Nested on both sides: un-nested calibration understated softprob (Phase 7).
    heads = TstWinModel(cfg).fit(dev_all, train_final=False, nested_calibration=True).oof
    soft = TstSoftprobModel(cfg).fit(dev_all, train_final=False, nested_calibration=True).oof
    l_heads, l_soft = per_match(log_loss_rows(heads, y_dev), dev_all), per_match(log_loss_rows(soft, y_dev), dev_all)
    t_soft = paired_t(l_heads, l_soft)
    log["challenger"] = {"two_heads": round(float(log_loss_rows(heads, y_dev).mean()), 4), "softprob": round(float(log_loss_rows(soft, y_dev).mean()), 4), "t_softprob_better": round(t_soft, 2)}
    say(f"challenger: {log['challenger']}")
    use_soft = t_soft >= MIN_T
    log["challenger"]["selected"] = "softprob" if use_soft else "two heads"
    model_class, chosen = (TstSoftprobModel, soft) if use_soft else (TstWinModel, heads)
    gc.collect()

    # 5b. Hand over from the pre-match probability across the opening overs. Some ramp is required
    # for continuity at the first ball; its length is whichever scores best on 2004-18.
    say("stage 5b: opening ramp")
    ramp_scores = {R: float(log_loss_rows(apply_boundaries(dev_all, apply_ramp(dev_all, chosen, R)), y_dev).mean()) for R in RAMP_GRID}
    ramp = min(ramp_scores, key=ramp_scores.get)
    ramped = apply_boundaries(dev_all, apply_ramp(dev_all, chosen, ramp))
    log["ramp"] = {"selected_overs": ramp, "dev_log_loss_no_ramp": round(float(log_loss_rows(chosen, y_dev).mean()), 4),
                   "dev_log_loss": {str(k): round(v, 4) for k, v in ramp_scores.items()},
                   "t_ramp_better": round(paired_t(per_match(log_loss_rows(chosen, y_dev), dev_all), per_match(log_loss_rows(ramped, y_dev), dev_all)), 2)}
    cfg = replace(cfg, ramp_overs=float(ramp))
    say(f"ramp: {log['ramp']}")

    # 6. One look at 2019+, from a model trained only on 2004-18.
    say("stage 6: holdout")
    # The holdout uses the final model and calibrator, which never see 2019+, so nesting adds nothing.
    dev_model = model_class(cfg).fit(dev_all, train_final=True, nested_calibration=False)
    h = f.loc[hold_mask].reset_index(drop=True)
    p_h = dev_model.predict_batch(h, use_final=True)
    prior_h = apply_boundaries(h, h[["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float))
    y_h = h["y_class"].to_numpy()
    t_h = paired_t(per_match(log_loss_rows(prior_h, y_h), h), per_match(log_loss_rows(p_h, y_h), h))
    log["holdout"] = {"tests": int(h["match_id"].nunique()), "rows": len(h), "log_loss": round(float(log_loss_rows(p_h, y_h).mean()), 4), "prior_log_loss": round(float(log_loss_rows(prior_h, y_h).mean()), 4), "t_vs_prior": round(t_h, 2), "early_gap_from_prior": round(first_over_gap(h, p_h), 4)}
    say(f"holdout: {log['holdout']}")
    hold_table = table([("Pre-match prior held constant (with decided states)", prior_h, y_h), ("**In-play model**", p_h, y_h)])
    hold_innings = by_innings(h, p_h, prior_h)
    del dev_model
    gc.collect()

    # 7. Production: every usable Test, with the stored out-of-fold prior.
    say("stage 7: production fit")
    prod = model_class(cfg).fit(raw, train_final=True)
    oof, y_all = prod.oof, raw["y_class"].to_numpy()
    prior_all = apply_boundaries(raw, raw[["p_pre_bat_win", "p_pre_draw", "p_pre_bowl_win"]].to_numpy(float))
    folds = [float(log_loss_rows(oof[raw["fold"].to_numpy() == k], y_all[raw["fold"].to_numpy() == k]).mean()) for k in range(5)]
    log["production"] = {"tests": int(raw["match_id"].nunique()), "rows": len(raw), "oof_log_loss": round(float(log_loss_rows(oof, y_all).mean()), 4), "fold_log_loss": [round(x, 4) for x in folds], "fold_sd": round(float(np.std(folds, ddof=1)), 4)}
    all_table = table([("Pre-match prior held constant (with decided states)", prior_all, y_all), ("**In-play model**", oof, y_all)])
    all_innings = by_innings(raw, oof, prior_all)
    prod.save()
    say(f"saved model: {log['production']}")
    PROGRESS.write_text(json.dumps(log, indent=1))

    text = f"""# Test In-Play Model: Selection and Training

Generated by `scripts/train_tst.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 6). Lower is better. States are end-of-over snapshots.

## Holdout: {log['holdout']['tests']} Tests from 2019 on, model trained only on 2004-18

{hold_table}

Match-paired t against the prior: {log['holdout']['t_vs_prior']:+.2f}.

{hold_innings}

## All {log['production']['tests']} Tests, out of fold

{all_table}

{all_innings}

Fold log-loss: {log['production']['fold_log_loss']} (SD {log['production']['fold_sd']}).

## Decisions (made on 2004-18 only)

```json
{json.dumps(log, indent=1)}
```

Features: {', '.join(cfg.features)}
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    say("done")
    print(hold_table)
    print(hold_innings)
    print(all_table)


if __name__ == "__main__":
    main()
