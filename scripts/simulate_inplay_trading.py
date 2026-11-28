"""
Phase 5b of markdowns/betting/betfair_historical_research_plan.md: does the in-play edge found
in Phase 5 (blend of market + ball-by-ball model beats the market, men's T20 death overs)
survive realistic trading costs?

Uses Phase 5's per-minute aligned data (data/processed/research/inplay_aligned.parquet) with the
model ONE MINUTE behind the market (lag 1: it only knows balls the market has already seen).

Strategy (decided on 2021-2024, judged on 2025-2026 only):
  * blend: logit P = a + b_m logit(market) + b_x logit(model), fitted on the training matches of
    the same format / subset / phase window;
  * each in-play minute in the window: back the chasing side, or its opponent, if the blend's
    expected value at the executable price is >= the EV threshold, after 5% commission on
    winnings; at most ONE bet per match (the first trigger), flat £1 stake;
  * executable price: BASIC data has only last traded prices, so the fair price (from the
    normalised market probability) is moved 0-3 ticks worse on Betfair's ladder to stand in for
    the back/lay spread and slippage (0 ticks is an unrealistic upper bound);
  * settlement on Betfair's winner.
Comparison: the current in-play scanner's rule (model alone, edge >= 5% vs market, no blend).

    py scripts/simulate_inplay_trading.py

Writes outputs/research/inplay_trading.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import fit_logistic, logit, phase_of  # noqa: E402

DATA = ROOT / "data/processed/research/inplay_aligned.parquet"
PRED = ROOT / "data/processed/research/prematch_predictions.parquet"
OUT = ROOT / "outputs/research/inplay_trading.md"
SPLIT = "2025-01-01"
COMMISSION = 0.05
LADDER = [(2, 0.01), (3, 0.02), (4, 0.05), (6, 0.1), (10, 0.2), (20, 0.5), (30, 1), (50, 2), (100, 5), (1000, 10)]
RNG = np.random.default_rng(20261120)


def ticks_worse(odds, n):
    """Move a back price n ticks worse (lower) on Betfair's ladder."""
    odds = np.asarray(odds, float).copy()
    for _ in range(n):
        step = np.select([odds <= u for u, _ in LADDER], [s for _, s in LADDER], 10.0)
        odds = np.maximum(1.01, np.round(odds - step, 2))
    return odds


def ev(p, odds):
    """Expected profit per £1 backed at `odds` with win probability p, after commission."""
    return p * (odds - 1) * (1 - COMMISSION) - (1 - p)


def simulate(test, p_blend, spread, ev_min, rule="blend", model_edge=0.05):
    """First qualifying bet per match. Returns per-bet frame."""
    t = test.assign(pb=p_blend)
    odds_chase = ticks_worse(1.0 / np.clip(t["p_mkt"].values, 1e-6, 1), spread)
    odds_opp = ticks_worse(1.0 / np.clip(1 - t["p_mkt"].values, 1e-6, 1), spread)
    if rule == "blend":
        ev_c, ev_o = ev(t["pb"].values, odds_chase), ev(1 - t["pb"].values, odds_opp)
        back_c, back_o = ev_c >= ev_min, ev_o >= ev_min
        claimed = np.where(back_c, ev_c, ev_o)
    else:  # current scanner: model alone, edge vs the market's probability
        edge = t["p_model"].values - t["p_mkt"].values
        back_c, back_o = edge >= model_edge, -edge >= model_edge
        claimed = np.where(back_c, ev(t["p_model"].values, odds_chase), ev(1 - t["p_model"].values, odds_opp))
    trig = back_c | back_o
    t = t.assign(trig=trig, side_chase=back_c, odds=np.where(back_c, odds_chase, odds_opp), claimed_ev=claimed)
    first = t[t["trig"]].groupby("match_id", sort=False).head(1)
    won = np.where(first["side_chase"], first["y"] == 1, first["y"] == 0)
    pnl = np.where(won, (first["odds"] - 1) * (1 - COMMISSION), -1.0)
    return first.assign(won=won, pnl=pnl)


def roi_ci(bets, reps=1000):
    if len(bets) < 5:
        return np.nan, np.nan
    pnl = bets["pnl"].values
    vals = [pnl[RNG.integers(0, len(pnl), len(pnl))].mean() for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _window(o, fmt, subset, window):
    g = o[o["format"] == fmt]
    if subset == "eligible":
        g = g[g["eligible"]]
    return g[g["phase"] == "death"] if window == "death" else g


def _blend_bets(g, spread=2, ev_min=0.05):
    tr, te = g[g["date"] < SPLIT], g[g["date"] >= SPLIT]
    X = lambda d: np.column_stack([np.ones(len(d)), logit(d["p_mkt"]), logit(d["p_model"])])
    b = fit_logistic(X(tr), tr["y"].values)
    pb = 1 / (1 + np.exp(-X(te) @ b))
    return simulate(te, pb, spread, ev_min).assign(p_side=lambda d: np.where(d["side_chase"], d["pb"], 1 - d["pb"]))


def robustness(o_all):
    """Checks on the headline blend result (EV >= 5%, spread 2 ticks, 2025+)."""
    lines = ["", "## Robustness checks (blend, EV >= 5%, spread 2, 2025+)", "",
             "Lag = minutes the model runs behind the market. 'Next-minute move toward bet' > 0 would mean the model "
             "knows something the market prices a minute later (look-ahead from the ball-to-clock alignment).", "",
             "| Window | Subset | Lag | Bets | Win rate | Mean blend P | ROI [95% CI] | Next-minute move toward bet |",
             "|---|---|---:|---:|---:|---:|---|---:|"]
    heads = [("t20", "eligible", "death"), ("t20", "all", "death"), ("t20", "all", "whole chase")]
    for fmt, subset, window in heads:
        for lag in sorted(o_all["lag"].unique()):
            bets = _blend_bets(_window(o_all[o_all["lag"] == lag], fmt, subset, window))
            lo, hi = roi_ci(bets)
            toward = (bets["next_move"] * np.where(bets["side_chase"], 1, -1)).mean()
            lines.append(f"| {window} | {fmt} {subset} | {lag} | {len(bets)} | {bets['won'].mean():.0%} | {bets['p_side'].mean():.0%} | "
                         f"{bets['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}] | {toward:+.4f} |")
    lines += ["", "Naive controls, first in-play minute of the window, spread 2 (does a simple bias explain the profit?):", "",
              "| Window | Subset | Period | Matches | Market bias (outcome - market P) | Back chaser | Back favourite | Back underdog |",
              "|---|---|---|---:|---:|---|---|---|"]
    o1 = o_all[o_all["lag"] == 1]
    for fmt, subset, window in heads + [("t20w", "eligible", "death")]:
        g = _window(o1, fmt, subset, window)
        for period, d in (("2021-24", g[g["date"] < SPLIT]), ("2025+", g[g["date"] >= SPLIT])):
            first = d.groupby("match_id", sort=False).head(1)
            pc = first["p_mkt"].values
            cells = []
            for back_c in (np.ones(len(first), bool), pc >= 0.5, pc < 0.5):
                odds = ticks_worse(np.where(back_c, 1 / pc, 1 / (1 - pc)), 2)
                won = np.where(back_c, first["y"] == 1, first["y"] == 0)
                pnl = pd.DataFrame({"pnl": np.where(won, (odds - 1) * (1 - COMMISSION), -1.0)})
                lo, hi = roi_ci(pnl)
                cells.append(f"{pnl['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}]")
            lines.append(f"| {window} | {fmt} {subset} | {period} | {len(first)} | {(d['y'] - d['p_mkt']).mean():+.3f} | " + " | ".join(cells) + " |")
    return lines


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    o_all = pd.read_parquet(DATA)
    dates = pd.read_parquet(PRED, columns=["format", "match_id", "date"])
    o_all = o_all.merge(dates, on=["format", "match_id"], how="left")
    o_all["phase"] = phase_of(o_all["frac"].values)
    o_all = o_all.sort_values(["match_id", "frac"])
    o = o_all[o_all["lag"] == 1]

    lines = ["# In-Play Trading Simulation with Costs (Phase 5b)", "",
             "> Generated by `scripts/simulate_inplay_trading.py` from Phase 5's aligned per-minute data, model lagged 1 minute. "
             f"Blend fitted on matches before {SPLIT}; all results below are on matches from {SPLIT} (out of sample). "
             "One flat £1 bet per match at the first trigger; 5% commission on winnings; executable price = fair price moved "
             "N ticks worse on Betfair's ladder (BASIC data has no back/lay spread; 0 ticks is an upper bound).", "",
             "| Strategy | Window | Subset | EV threshold | Spread | Bets | Win rate | Avg odds | Claimed EV | ROI [95% CI] |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    configs = [("t20", "eligible"), ("t20", "all"), ("t20w", "eligible")]
    for fmt, subset in configs:
        base = o[o["format"] == fmt]
        if subset == "eligible":
            base = base[base["eligible"]]
        for window in ("death", "whole chase"):
            g = base[base["phase"] == "death"] if window == "death" else base
            tr, te = g[g["date"] < SPLIT], g[g["date"] >= SPLIT]
            if tr["match_id"].nunique() < 50 or te["match_id"].nunique() < 30:
                continue
            X = lambda d: np.column_stack([np.ones(len(d)), logit(d["p_mkt"]), logit(d["p_model"])])
            b = fit_logistic(X(tr), tr["y"].values)
            pb = 1 / (1 + np.exp(-X(te) @ b))
            for ev_min in (0.02, 0.05, 0.10):
                for spread in (0, 1, 2, 3):
                    bets = simulate(te, pb, spread, ev_min)
                    if bets.empty:
                        continue
                    lo, hi = roi_ci(bets)
                    lines.append(f"| blend (weights {b[1]:.2f} / {b[2]:.2f}) | {window} | {fmt} {subset} | {ev_min:.0%} | {spread} | "
                                 f"{len(bets)} | {bets['won'].mean():.0%} | {bets['odds'].mean():.2f} | {bets['claimed_ev'].mean():+.1%} | "
                                 f"{bets['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")
            for spread in (0, 1, 2):
                bets = simulate(te, pb, spread, 0.0, rule="model")
                if bets.empty:
                    continue
                lo, hi = roi_ci(bets)
                lines.append(f"| current scanner rule (model edge >= 5%) | {window} | {fmt} {subset} | – | {spread} | {len(bets)} | "
                             f"{bets['won'].mean():.0%} | {bets['odds'].mean():.2f} | {bets['claimed_ev'].mean():+.1%} | "
                             f"{bets['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")
    lines += robustness(o_all)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
