"""
Phase 3a of markdowns/win_predictor/test_match_win_predictor_plan.md: tunes the Test team-Elo
constants.

Objective: Brier score of Elo's expected score against the actual score (win 1, draw 0.5, loss 0).
Elo is online, so every pre-match rating is already out of sample. To stop the search flattering
itself, constants are chosen ONLY on Tests from 2004 to 2018; 2019 onwards is an untouched holdout.

A component (home bonus, margins, decay, dynamic K) is kept only if removing it makes the
development Brier worse with a match-paired t of at least 2.

    py scripts/tst_elo_sweep.py

Output: outputs/research/tst_elo_sweep.md
"""
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.tst_elo_engine import TstEloParams, prepare_matches, rate_matches  # noqa: E402

REPORT = ROOT / "outputs/research/tst_elo_sweep.md"
DEV_START, HOLDOUT_START = "2004-01-01", "2019-01-01"
MIN_T = 2.0
MAX_ROUNDS = 6

GRID = {
    "k_max": [20, 30, 40, 50, 60, 80, 100, 120, 160, 200],
    # Floor of 10 is a deliberate constraint, not a search result. K falls with lifetime Tests, and
    # below about 10 a side with 200+ Tests moves only a point or two on a surprise result, so its
    # rating can't follow a real rise or decline. An unconstrained search goes to 2.5.
    "k_min": [10, 12.5, 15, 20, 25, 30, 40],
    "k_scale": [2, 3, 5, 7.5, 10, 15, 20, 30, 50, 80],
    "decay_days": [90, 180, 365, 730, 1460, math.inf],
    "decay_rate": [0.8, 0.9, 0.95],
    "home_bonus": [0, 25, 50, 75, 100, 125, 150, 200],
    "adopted_home_bonus": [0, 25, 50, 75, 100],
    "margin_runs_coef": [0, 0.1, 0.2, 0.3, 0.5],
    "margin_runs_div": [25, 50, 100, 200],
    "margin_wickets_coef": [0, 0.02, 0.05, 0.1],
    "innings_bonus": [0, 0.1, 0.25, 0.5],
}

# Each component, with the parameter values that switch it off.
COMPONENTS = {
    "home advantage": {"home_bonus": 0.0},
    "UAE adopted home": {"adopted_home_bonus": 0.0},
    "margin of victory": {"margin_runs_coef": 0.0, "margin_wickets_coef": 0.0, "innings_bonus": 0.0},
    "inactivity decay": {"decay_days": math.inf},
    "dynamic K": {},  # handled in switch_off: k_max is set equal to k_min
}
FROZEN_BY = {
    "home advantage": ["home_bonus"],
    "UAE adopted home": ["adopted_home_bonus"],
    "margin of victory": ["margin_runs_coef", "margin_runs_div", "margin_wickets_coef", "innings_bonus"],
    "inactivity decay": ["decay_days", "decay_rate"],
    "dynamic K": ["k_max", "k_scale"],
}

# What a new format would silently inherit from EloEngine's `else` branch.
INHERITED_T20 = TstEloParams(k_max=50, k_min=20, k_scale=30, decay_days=90, decay_rate=0.95, home_bonus=0,
                             adopted_home_bonus=0, margin_runs_coef=0.5, margin_runs_div=10,
                             margin_wickets_coef=0.1, innings_bonus=0)


def losses(prep, p, y):
    return (rate_matches(prep, p)[2] - y) ** 2


def switch_off(p, name):
    if name == "dynamic K":
        return replace(p, k_max=p.k_min)
    return replace(p, **COMPONENTS[name])


def paired_t(worse, better):
    d = worse - better
    return float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))) if d.std(ddof=1) > 0 else 0.0


def descend(prep, y, dev, start, frozen):
    """Coordinate descent on the development Brier over every non-frozen parameter."""
    best = start
    best_loss = losses(prep, best, y)[dev].mean()
    for _ in range(MAX_ROUNDS):
        moved = False
        for name, values in GRID.items():
            if name in frozen:
                continue
            for v in values:
                c = replace(best, **{name: float(v)})
                if "k_min_tied" in frozen:  # dynamic K was dropped: one fixed K
                    c = replace(c, k_max=c.k_min)
                if c.k_min > c.k_max:
                    continue
                loss = losses(prep, c, y)[dev].mean()
                if loss < best_loss - 1e-9:
                    best, best_loss, moved = c, loss, True
        if not moved:
            break
    return best


def main():
    _, matches = TstLoader().load_summary()
    prep = prepare_matches(matches)
    m = prep["frame"]
    y = np.array(prep["score"], dtype=float)
    valid = ~np.isnan(y)
    dev = valid & (m["date"] >= DEV_START).to_numpy() & (m["date"] < HOLDOUT_START).to_numpy()
    hold = valid & (m["date"] >= HOLDOUT_START).to_numpy()
    y = np.nan_to_num(y, nan=0.5)
    print(f"Development Tests: {int(dev.sum())} | holdout Tests: {int(hold.sum())}", flush=True)

    current, frozen, dropped = TstEloParams(), set(), []
    while True:
        current = descend(prep, y, dev, current, frozen)
        base = losses(prep, current, y)
        ts = {}
        for name in COMPONENTS:
            if name in dropped:
                continue
            ts[name] = paired_t(losses(prep, switch_off(current, name), y)[dev], base[dev])
        print("  t when removed:", {k: round(v, 2) for k, v in ts.items()}, flush=True)
        weak = [k for k, v in ts.items() if v < MIN_T]
        if not weak:
            break
        drop = min(weak, key=ts.get)
        print(f"  dropping: {drop} (t={ts[drop]:.2f})", flush=True)
        current = switch_off(current, drop)
        dropped.append(drop)
        frozen |= set(FROZEN_BY[drop])
        if drop == "dynamic K":
            frozen.add("k_min_tied")

    final = losses(prep, current, y)
    naive = (0.5 - y) ** 2
    t20 = losses(prep, INHERITED_T20, y)

    def row(label, l):
        return (f"| {label} | {l[dev].mean():.5f} | {l[hold].mean():.5f} | "
                f"{paired_t(l[hold], final[hold]):+.2f} |")

    rows = [row("Coin flip (50/50)", naive), row("T20 constants a new format would inherit", t20),
            row("**Selected**", final)]
    for name in COMPONENTS:
        if name not in dropped:
            rows.append(row(f"Selected, without {name}", losses(prep, switch_off(current, name), y)))
    settings = "\n".join(f"| `{k}` | {v} |" for k, v in asdict(current).items())

    a, b = rate_matches(prep, current)[:2]
    latest = {}
    for t1, t2, e1, e2 in zip(m["team_1"], m["team_2"], a, b):
        latest[t1], latest[t2] = e1, e2
    latest.pop("ICC World XI", None)  # a one-off composite side, never rated
    edges = [f"{k}={getattr(current, k)}" for k, vals in GRID.items() if k not in frozen
             and getattr(current, k) in (float(min(vals)), float(max(vals)))]
    print("At a grid edge:", edges or "none", flush=True)
    table ="\n".join(f"| {t} | {v:.0f} |" for t, v in sorted(latest.items(), key=lambda kv: -kv[1]))

    text = f"""# Test Team Elo Sweep

Generated by `scripts/tst_elo_sweep.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 3a).

Lower is better. Constants were chosen on {int(dev.sum())} Tests from 2004 to 2018 only. The {int(hold.sum())} Tests from 2019 onwards were never used to choose them. The last column is the match-paired t of that row against the selected model on the holdout; positive means the row is worse.

| Model | Development Brier | Holdout Brier | Holdout t vs selected |
|---|---:|---:|---:|
{chr(10).join(rows)}

Components dropped (removing them did not worsen the development Brier with t of at least {MIN_T}): {', '.join(dropped) or 'none'}. Selected values at the edge of the search grid: {', '.join(edges) or 'none'}.

## Selected constants

| Constant | Value |
|---|---:|
{settings}

## Latest ratings (before each side's most recent Test)

| Team | Elo |
|---|---:|
{table}
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print("\n" + "\n".join(rows))
    print("\nDropped:", dropped)
    print("SELECTED", asdict(current))
    print(table)


if __name__ == "__main__":
    main()
