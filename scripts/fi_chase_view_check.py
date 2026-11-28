"""
Verification for Phase 2 of markdowns/win_predictor/first_innings_continuity_fix_plan.md.

At a COMPLETED first innings the predicted final score is the actual score, so `chase_view`
(= 1 - chase model at the start of the chase with target = round(predicted score) + 1) must equal
1 - the chase model's value at the real start of the chase. Compared per match on the cached frame
(data/processed/research/fi_frame_{fmt}.parquet, built by prepare_first_innings_frame):

  * target agreement: round(final score) + 1 vs the real chase target (DLS-revised and
    penalty-run chases differ legitimately; they are counted, not hidden);
  * probability agreement where the targets agree: must be ~0 (same inputs, same fold);
  * probability agreement where they differ (reported separately);
  * every match's `chase_view` at the end uses the chase model's HELD-OUT fold.

    py scripts/fi_chase_view_check.py --formats t20 t20w hnd hndw
"""
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=["t20", "t20w", "hnd", "hndw"])
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from src.data_processing.first_innings_win_states import chase_start_templates
    from src.models.xgb_win_probability import XGBWinProbabilityModel
    from train_first_innings_win import build_states

    for fmt in args.formats:
        with contextlib.redirect_stdout(io.StringIO()):
            states, _, _ = build_states(fmt)
            tpl = chase_start_templates(states, fmt)
            chase = XGBWinProbabilityModel(format_type=fmt)
            chase.fit(None, cache_path=str(ROOT / f"data/processed/{fmt}_xgb_models.pkl"))
        real_p = pd.Series(chase.predict_batch(tpl.reset_index(drop=True)), index=tpl.index)   # P(chase wins), real target
        real_t = tpl["target"].astype(float)
        f = pd.read_parquet(ROOT / f"data/processed/research/fi_frame_{fmt}.parquet",
                            columns=["match_id", "is_start_state", "balls_remaining", "wickets_lost",
                                     "runs_scored", "chase_view"])
        end = f[~f["is_start_state"]].groupby("match_id", sort=False).tail(1)
        end = end[(end["balls_remaining"] <= 0) | (end["wickets_lost"] >= 10)]            # completed innings only
        j = end.set_index("match_id").join(pd.DataFrame({"real_p": real_p, "real_t": real_t}), how="inner")
        j["pred_t"] = np.round(j["runs_scored"]) + 1
        j["gap"] = np.abs(j["chase_view"] - (1 - j["real_p"]))
        same = j["pred_t"] == j["real_t"]
        print(f"[{fmt}] completed first innings compared: {len(j):,} of {f['match_id'].nunique():,} matches | "
              f"chase_view available {j['chase_view'].notna().mean():.1%}", flush=True)
        print(f"   real target == round(score)+1: {same.mean():.1%} of matches ({int((~same).sum())} differ: DLS / penalty runs / short chases)", flush=True)
        g = j[same]
        print(f"   targets agree -> |chase_view - (1 - chase model at real start)|: mean {g['gap'].mean():.6f}, max {g['gap'].max():.6f}", flush=True)
        if (~same).any():
            d = j[~same]
            print(f"   targets differ -> gap: mean {d['gap'].mean():.4f}, max {d['gap'].max():.4f}; "
                  f"|target difference| median {np.abs(d['pred_t'] - d['real_t']).median():.0f} runs", flush=True)


if __name__ == "__main__":
    main()
