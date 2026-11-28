"""
Phase 4 of markdowns/win_predictor/first_innings_win_predictor_plan.md: is the first-innings win
predictor good enough to ship?

Per format, on the trained model's OUT-OF-FOLD predictions (Phase 3's cached frames):
  1. accuracy at Phase 0's checkpoints (start, 25/50/75% of balls, end of innings) against the
     held-out pre-match model and Betfair's price, on the same matches, with match-clustered
     95% CIs -- the bar: beat pre-match increasingly, approach the market by the break;
  2. start continuity: model before the first ball vs the pre-match model for the same match
     (target: mean absolute gap < 0.03);
  3. break continuity: model after the innings vs 1 - the CHASE model at the start of the chase
     (same match, chase model out of fold) -- the line through the app must not jump
     (target: mean absolute gap < 0.03, no systematic sign);
  4. calibration by probability decile, and the top features by gain.

Needs: data/processed/research/fi_frame_{fmt}.parquet + {fmt}_first_innings_win.pkl (Phase 3),
Phase 0's fi_baseline_frame/market parquets, the chase model and states (rebuilt here).

    py scripts/first_innings_win_eval.py --formats t20 t20w od odw hnd hndw

Writes outputs/research/first_innings_win_eval.md.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
RESEARCH = ROOT / "data/processed/research"
OUT = ROOT / "outputs/research/first_innings_win_eval.md"
CHECKPOINTS = [0.0, 0.25, 0.5, 0.75, 1.0]
CONTINUITY_TARGET = 0.03
RNG = np.random.default_rng(20261120)
FMT_NAMES = {"t20": "Men's T20", "t20w": "Women's T20", "od": "Men's ODI", "odw": "Women's ODI",
             "hnd": "Men's Hundred", "hndw": "Women's Hundred"}


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def boot(a, b, y, ids, reps=500):
    d = (np.asarray(a, float) - y) ** 2 - (np.asarray(b, float) - y) ** 2
    uniq = np.unique(ids)
    pos = {u: np.flatnonzero(ids == u) for u in uniq}
    vals = [d[np.concatenate([pos[u] for u in RNG.choice(uniq, len(uniq))])].mean() for _ in range(reps)]
    return np.percentile(vals, [2.5, 97.5])


def checkpoint_predictions(frame, total):
    """Model P at each Phase 0 checkpoint: start state, first state at/after k legal balls, last state."""
    f = frame.assign(balls_faced=total - frame["balls_remaining"].astype(float))
    rows = []
    for mid, g in f.groupby("match_id", sort=False):
        start = g[g["is_start_state"]]
        play = g[~g["is_start_state"]]
        if start.empty or play.empty:
            continue
        for cp in CHECKPOINTS:
            if cp == 0.0:
                r = start.iloc[0]
            elif cp == 1.0:
                r = play.iloc[-1]
            else:
                k = round(cp * total)
                hit = play[play["balls_faced"] >= k]
                r = hit.iloc[0] if len(hit) else play.iloc[-1]
            rows.append((mid, cp, float(r["p"])))
    return pd.DataFrame(rows, columns=["match_id", "cp", "p_model"])


def chase_start_probs(fmt):
    """Chase model P(chasing side wins) at each match's start-of-chase state, out of fold."""
    from src.analysis.batter_wpa import _start_of_chase_states
    from src.data_processing.format_spec import spec
    from src.models.xgb_win_probability import XGBWinProbabilityModel
    from train_first_innings_win import build_states

    with contextlib.redirect_stdout(io.StringIO()):
        states, _, _ = build_states(fmt)
        chase = states[states["innings"] == 2].sort_values(["match_id", "over", "ball"], kind="stable")
        start = _start_of_chase_states(chase, spec(fmt)["balls_per_over"])
        model = XGBWinProbabilityModel(format_type=fmt)
        model.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_xgb_models.pkl"))
        p = model.predict_batch(start)
    return pd.Series(p, index=start["match_id"].astype(str).values)


def section(fmt):
    from src.data_processing.format_spec import spec
    from src.models.first_innings_win_model import FirstInningsWinModel

    total = float(spec(fmt)["total_balls"])
    frame = pd.read_parquet(RESEARCH / f"fi_frame_{fmt}.parquet")
    if "is_final_state" not in frame:
        from src.data_processing.first_innings_win_states import mark_final_states
        frame = mark_final_states(frame)
    model = FirstInningsWinModel(format_type=fmt)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_first_innings_win.pkl"))
    frame["p"] = model.predict_batch(frame)
    lines = [f"## {FMT_NAMES[fmt]} ({fmt})", "",
             f"{frame['match_id'].nunique():,} matches, {len(frame):,} states; out-of-fold Brier {brier(frame['p'], frame['y']):.4f}, "
             f"log loss {float(-np.mean(frame['y'] * np.log(np.clip(frame['p'], 1e-4, 1)) + (1 - frame['y']) * np.log(np.clip(1 - frame['p'], 1e-4, 1)))):.4f}.", ""]

    # 1. checkpoints vs pre-match and market
    cpp = checkpoint_predictions(frame, total)
    base = pd.read_parquet(RESEARCH / f"fi_baseline_frame_{fmt}.parquet")[["match_id", "cp", "y", "p_pre"]]
    mkt = pd.read_parquet(RESEARCH / f"fi_baseline_market_{fmt}.parquet")[["match_id", "cp", "p_mkt"]]
    m = base.merge(cpp, on=["match_id", "cp"]).merge(mkt, on=["match_id", "cp"], how="left")
    lines += ["### Accuracy at the checkpoints (matches since 2021-07)", "",
              "| Checkpoint | Matches | Model | Pre-match | Model - pre-match [95% CI] | With market | Model | Market | Model - market [95% CI] |",
              "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for cp in CHECKPOINTS:
        g = m[m["cp"] == cp]
        if len(g) < 20:
            continue
        lo, hi = boot(g["p_model"], g["p_pre"], g["y"].values, g["match_id"].values)
        gm = g[g["p_mkt"].notna()]
        name = {0.0: "start", 1.0: "end of innings"}.get(cp, f"{cp:.0%} of balls")
        mk = ("–", "–", "–", "–")
        if len(gm) >= 20:
            lo2, hi2 = boot(gm["p_model"], gm["p_mkt"], gm["y"].values, gm["match_id"].values)
            mk = (f"{len(gm)}", f"{brier(gm['p_model'], gm['y']):.4f}", f"{brier(gm['p_mkt'], gm['y']):.4f}",
                  f"{brier(gm['p_model'], gm['y']) - brier(gm['p_mkt'], gm['y']):+.4f} [{lo2:+.4f}, {hi2:+.4f}]")
        lines.append(f"| {name} | {len(g)} | {brier(g['p_model'], g['y']):.4f} | {brier(g['p_pre'], g['y']):.4f} | "
                     f"{brier(g['p_model'], g['y']) - brier(g['p_pre'], g['y']):+.4f} [{lo:+.4f}, {hi:+.4f}] | " + " | ".join(mk) + " |")

    # 2-3. continuity
    start = m[m["cp"] == 0.0]
    gap_s = start["p_model"] - start["p_pre"]
    end = cpp[cpp["cp"] == 1.0].set_index("match_id")["p_model"]
    chase = chase_start_probs(fmt)
    both = pd.DataFrame({"end": end}).join((1 - chase).rename("chase_view"), how="inner")
    gap_b = both["end"] - both["chase_view"]
    ok_s = gap_s.abs().mean() < CONTINUITY_TARGET
    ok_b = gap_b.abs().mean() < CONTINUITY_TARGET
    # join smoothness (first_innings_continuity_fix_plan.md Phase 5): the first-ball and last-ball
    # jumps vs the model's typical ball-to-ball move in the middle overs
    first_jump, last_jump, mid_moves = [], [], []
    for _, g in frame.groupby("match_id", sort=False):
        pv = g["p"].values
        if len(pv) < 3:
            continue
        first_jump.append(abs(pv[1] - pv[0]))
        last_jump.append(abs(pv[-1] - pv[-2]))
        mid = ((g["frac"] if "frac" in g else 1 - g["balls_remaining"] / total).values)
        d = np.abs(np.diff(pv))[(mid[1:] > 0.3) & (mid[1:] <= 0.75)]
        mid_moves.extend(d.tolist())
    # MEAN, not median: the calibrated model often does not move at all on a dot ball, so the median
    # ball-to-ball move is 0 and every jump would look infinite
    typical = float(np.mean(mid_moves)) if mid_moves else np.nan
    fj, lj = float(np.median(first_jump)), float(np.median(last_jump))
    lines += ["", "### Continuity", "",
              "| Join | Matches | Mean absolute gap | Mean signed gap | 90th pct absolute gap | Target < 0.03 |", "|---|---:|---:|---:|---:|---|",
              f"| Start: model before ball 1 vs pre-match model | {len(gap_s)} | {gap_s.abs().mean():.4f} | {gap_s.mean():+.4f} | "
              f"{gap_s.abs().quantile(0.9):.4f} | {'PASS' if ok_s else 'FAIL'} |",
              f"| Break: model after innings 1 vs 1 - chase model at chase start | {len(gap_b)} | {gap_b.abs().mean():.4f} | {gap_b.mean():+.4f} | "
              f"{gap_b.abs().quantile(0.9):.4f} | {'PASS' if ok_b else 'FAIL'} |",
              "", f"Join smoothness: median first-ball jump {fj:.4f}, median last-ball jump {lj:.4f}, typical middle-overs "
              f"ball-to-ball move {typical:.4f} (target: jumps within 2x typical -> "
              f"{'PASS' if fj <= 2 * typical and lj <= 2 * typical else 'FAIL'}); mean first-ball jump {np.mean(first_jump):.4f}, "
              f"mean last-ball jump {np.mean(last_jump):.4f}."]

    # 4. calibration + importance
    dec = pd.qcut(frame["p"], 10, duplicates="drop")
    cal = frame.groupby(dec, observed=True).agg(n=("y", "size"), p=("p", "mean"), won=("y", "mean"))
    lines += ["", "### Calibration (all states, out of fold)", "", "| Predicted | States | Mean predicted | Observed |", "|---|---:|---:|---:|"]
    lines += [f"| {iv.left:.2f}-{iv.right:.2f} | {int(r.n):,} | {r.p:.3f} | {r.won:.3f} |" for iv, r in cal.iterrows()]
    imp = pd.Series(model.final_model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    lines += ["", "Top features by gain: " + ", ".join(f"{k} ({v:.0f})" for k, v in imp.head(10).items()), ""]
    return lines, {"start_gap": float(gap_s.abs().mean()), "break_gap": float(gap_b.abs().mean()),
                   "brier": brier(frame["p"], frame["y"]), "first_jump": fj, "last_jump": lj, "typical": typical}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=["t20", "t20w", "od", "odw", "hnd", "hndw"])
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    lines = ["# First-Innings Win Predictor: Evaluation (Phase 4)", "",
             "> Generated by `scripts/first_innings_win_eval.py`. Out-of-fold predictions of P(side batting first wins). "
             "Pre-match = research Phase 1's held-out model; market = Betfair last-traded price at the checkpoint's estimated time "
             "(Phase 0). Negative differences = the model is better. Continuity targets: mean absolute gap < 0.03.", ""]
    summary = []
    for fmt in args.formats:
        if not (RESEARCH / f"fi_frame_{fmt}.parquet").exists():
            print(f"[{fmt}] no Phase 3 frame -- skipped", flush=True)
            continue
        sec, s = section(fmt)
        lines += sec
        summary.append((fmt, s))
        print(f"[{fmt}] Brier {s['brier']:.4f}, start gap {s['start_gap']:.4f}, break gap {s['break_gap']:.4f}", flush=True)
    lines[4:4] = ["| Format | Out-of-fold Brier | Start gap | Break gap | First-ball jump | Last-ball jump | Typical ball move |",
                  "|---|---:|---:|---:|---:|---:|---:|"] + \
        [f"| {FMT_NAMES[f]} | {s['brier']:.4f} | {s['start_gap']:.4f} | {s['break_gap']:.4f} | {s['first_jump']:.4f} | "
         f"{s['last_jump']:.4f} | {s['typical']:.4f} |" for f, s in summary] + [""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
