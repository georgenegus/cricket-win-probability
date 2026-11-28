"""
Fit the in-play blend used by the live paper book (markdowns/betting/inplay_blend_book_plan.md):

    logit P(chase wins) = a + b_m * logit(market) + b_x * logit(model)

on EVERY men's T20 chase minute in Phase 5's aligned data (model lagged 1 minute), for the
whole chase and for the death overs, on all linked fixtures and on eligible ones only. The
2025+ out-of-sample test (scripts/simulate_inplay_trading.py) fitted on <2025; the live book
uses all the data, since none of it is "the future" any more.

    py scripts/fit_inplay_blend.py

Writes data/processed/inplay_blend_t20.json.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import fit_logistic, logit, phase_of  # noqa: E402

DATA = ROOT / "data/processed/research/inplay_aligned.parquet"
PRED = ROOT / "data/processed/research/prematch_predictions.parquet"
OUT = ROOT / "data/processed/inplay_blend_t20.json"


def main():
    o = pd.read_parquet(DATA)
    o = o[(o["format"] == "t20") & (o["lag"] == 1)].copy()
    dates = pd.read_parquet(PRED, columns=["format", "match_id", "date"])
    o = o.merge(dates, on=["format", "match_id"], how="left")
    o["phase"] = phase_of(o["frac"].values)
    out = {"fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": "data/processed/research/inplay_aligned.parquet (lag 1)",
           "date_range": [str(o["date"].min()), str(o["date"].max())], "blends": {}}
    for subset in ("all", "eligible"):
        g0 = o if subset == "all" else o[o["eligible"]]
        for window in ("whole", "death"):
            g = g0 if window == "whole" else g0[g0["phase"] == "death"]
            X = np.column_stack([np.ones(len(g)), logit(g["p_mkt"]), logit(g["p_model"])])
            b = fit_logistic(X, g["y"].values)
            out["blends"][f"{subset}_{window}"] = {"a": float(b[0]), "b_market": float(b[1]), "b_model": float(b[2]),
                                                    "matches": int(g["match_id"].nunique()), "minutes": int(len(g))}
            print(f"{subset:8s} {window:5s}: a {b[0]:+.3f}  b_market {b[1]:.3f}  b_model {b[2]:.3f}  "
                  f"({g['match_id'].nunique()} matches, {len(g):,} minutes)")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
