"""
Precomputes the all-time batter Win Probability Added table the Match Explorer's "Batter
Impact" leaderboard reads (`data/processed/{fmt}_batter_wpa.parquet`, served by
/api/wpa/leaderboard).

Replays every chase in the format through src/analysis/batter_wpa.py -- the exact path the
per-match /api/match endpoint uses -- so a leaderboard entry always matches what the Explorer
shows for that same match. Predictions are out-of-fold (predict_batch picks each match's
held-out fold model), so no innings is scored by a model that trained on it.

Also fits the leverage normalisation (outcome weights per phase + mean leverage over every chase
ball) and writes it to `data/processed/{fmt}_wpa_leverage.json`. /api/match reads it to put the
same leverage-adjusted WPA on a single match, so the JSON and the parquet must come from the
same run -- this script always writes both.

Not run automatically -- re-run after a retrain or data import, same convention as this repo's
other data/processed/ caches. Formats run one at a time and are freed in between, since a
full-corpus state build is the memory-heavy step on this box.

Usage:
    py scripts/build_batter_wpa.py                      # every ACTIVE_FORMATS entry
    py scripts/build_batter_wpa.py --formats t20 hnd
    py scripts/build_batter_wpa.py --formats t20 --source icc
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd

from src.analysis.batter_wpa import build_replay_states, compute_batter_wpa, leverage_norm_path, EXTRAS
from src.data_processing.format_spec import ACTIVE_FORMATS
from src.data_processing.load_data import CricketDataLoader
from src.features import rating_source
from src.models.xgb_win_probability import XGBWinProbabilityModel


def output_path(format_type: str, source: str = rating_source.DEFAULT_RATING_SOURCE) -> Path:
    suffix = "" if source == rating_source.DEFAULT_RATING_SOURCE else f"_{source}"
    return PROJECT_ROOT / "data" / "processed" / f"{format_type}{suffix}_batter_wpa.parquet"


def build(format_type: str, source: str) -> None:
    t0 = time.time()
    suffix = "" if source == rating_source.DEFAULT_RATING_SOURCE else f"_{source}"
    model_path = PROJECT_ROOT / "data" / "processed" / f"{format_type}{suffix}_xgb_models.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No trained win-prob model at {model_path}")
    model = XGBWinProbabilityModel(format_type=format_type)
    model.fit(None, cache_path=str(model_path))  # cache exists -> loads, never trains

    deliveries = CricketDataLoader(str(PROJECT_ROOT / "data" / "raw"), format_type=format_type).load_all()
    states = build_replay_states(deliveries, format_type, source)
    del deliveries
    gc.collect()

    per_batter, start_prob, leverage_norm = compute_batter_wpa(states, model, format_type, fit_leverage=True)

    # Per-match context: chasing team, opponent (innings-1 batting side), result.
    chase_ctx = (
        states[states["innings"] == 2].groupby("match_id")
        .agg(batting_team=("batting_team", "first"), won=("won_match", "first"), target=("target", "first"))
    )
    opp = states[states["innings"] == 1].groupby("match_id")["batting_team"].first().rename("opponent")
    del states
    gc.collect()

    out = per_batter.merge(chase_ctx, left_on="match_id", right_index=True, how="left")
    out = out.merge(opp, left_on="match_id", right_index=True, how="left")
    out["start_prob"] = out["match_id"].map(start_prob)

    meta_path = PROJECT_ROOT / "data" / "processed" / f"{format_type}_match_metadata.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        cols = [c for c in ["match_id", "date", "competition"] if c in meta.columns]
        meta = meta[cols].drop_duplicates("match_id")
        meta["match_id"] = meta["match_id"].astype(str)
        out["match_id"] = out["match_id"].astype(str)
        out = out.merge(meta, on="match_id", how="left")
    out["match_id"] = out["match_id"].astype(str)
    if "date" in out.columns:
        out["date"] = out["date"].astype(str).str[:10]

    dest = output_path(format_type, source)
    out.to_parquet(dest, index=False)
    norm_dest = leverage_norm_path(format_type, source)
    with open(norm_dest, "w", encoding="utf-8") as f:
        json.dump(leverage_norm, f, indent=2)

    batters = out[out["batter"] != EXTRAS]
    print(f"[{format_type}/{source}] {out['match_id'].nunique()} chases, {len(batters)} batter innings "
          f"-> {dest.name} + {norm_dest.name} ({time.time() - t0:.0f}s); "
          f"mean raw leverage {leverage_norm['mean_raw_leverage']:.5f}")
    cols = ["batter", "batting_team", "opponent", "date", "runs", "balls", "wpa", "wpa_li", "avg_leverage"]
    print("Top raw WPA:")
    print(batters.nlargest(5, "wpa")[cols].to_string(index=False))
    print("Top leverage-adjusted WPA:")
    print(batters.nlargest(5, "wpa_li")[cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formats", nargs="+", default=list(ACTIVE_FORMATS))
    parser.add_argument("--source", default=rating_source.DEFAULT_RATING_SOURCE)
    args = parser.parse_args()

    for fmt in args.formats:
        if not rating_source.is_supported(fmt, args.source):
            print(f"[{fmt}] skipped -- rating source '{args.source}' has no coverage")
            continue
        build(fmt, args.source)
        gc.collect()


if __name__ == "__main__":
    main()
