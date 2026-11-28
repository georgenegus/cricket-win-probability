"""
Phase 4 of markdowns/win_predictor/test_match_win_predictor_plan.md: tunes the pre-match three-way
model, measures it against simple baselines, and writes the out-of-fold prior for the in-play model.

Everything is chosen on Tests from 2004 to 2018, scored out of fold. Tests from 2019 onwards are
scored by a model trained only on those earlier Tests. A feature group is kept only if removing it
worsens the development log-loss with a match-paired t of at least 2.

    py scripts/tst_baselines.py

Output: outputs/research/tst_baselines.md, data/processed/tst_prematch_model.pkl,
        data/processed/tst_prematch_oof.parquet, data/processed/tst_folds.parquet
"""
import os
import pickle
import sys
import warnings
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.tst_elo_engine import TstEloEngine  # noqa: E402
from src.features.tst_player_ratings import TstPlayerRatingEngine  # noqa: E402
from src.features.tst_venue_engine import K_COUNTRY, K_GROUND, compute_venue_features  # noqa: E402
from src.models.tst_metrics import bootstrap_ci, brier_rows, log_loss_rows, paired_t, rps_rows  # noqa: E402
from src.models.tst_prematch_model import (FEATURE_GROUPS, POST_TOSS_ONLY, TstPrematchModel, build_prematch_frame,  # noqa: E402
                                           elo_only_probs, features_for, out_of_fold, trailing_climatology)

REPORT = ROOT / "outputs/research/tst_baselines.md"
PROCESSED = ROOT / "data/processed"
DEV_START, HOLDOUT_START = "2004-01-01", "2019-01-01"
MIN_T = 2.0
GROUND_GRID = [3, 5, 10, 20, 40, 80]
COUNTRY_GRID = [1, 2, 3, 5, 10, 20, 40]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
BASE_C = 1.0


def masks(f):
    d = f["date"]
    return ((d >= DEV_START) & (d < HOLDOUT_START)).to_numpy(), (d >= HOLDOUT_START).to_numpy()


def dev_losses(f, dev, feats, C):
    sub = f.loc[dev]
    return log_loss_rows(out_of_fold(sub, feats, C), sub["y"].to_numpy())


def select_groups(f, dev, variant):
    """Backward elimination: drop the weakest group until every remaining one earns its place."""
    groups = [g for g in FEATURE_GROUPS if variant == "post_toss" or g not in POST_TOSS_ONLY]
    log = []
    while groups:
        full = dev_losses(f, dev, features_for(groups, variant), BASE_C)
        ts = {g: paired_t(dev_losses(f, dev, features_for([x for x in groups if x != g], variant), BASE_C), full) for g in groups}
        weakest = min(ts, key=ts.get)
        if ts[weakest] >= MIN_T:
            log.append(f"kept {', '.join(f'{k} (t={v:.2f})' for k, v in ts.items())}")
            break
        log.append(f"dropped {weakest} (t={ts[weakest]:.2f})")
        groups.remove(weakest)
    return groups, log


def score_row(label, p, y, ref=None):
    b, l, r = brier_rows(p, y), log_loss_rows(p, y), rps_rows(p, y)
    lo, hi = bootstrap_ci(l)
    t = "" if ref is None else f"{paired_t(l, ref):+.2f}"
    return f"| {label} | {b.mean():.4f} | {l.mean():.4f} ({lo:.4f} to {hi:.4f}) | {r.mean():.4f} | {t} |", l


def evaluate(f, feats, C, title):
    dev, hold = masks(f)
    y_hold, y_all = f.loc[hold, "y"].to_numpy(), f["y"].to_numpy()
    clim, elo = trailing_climatology(f), elo_only_probs(f)
    fitted = TstPrematchModel(feats, C).fit(f.loc[dev]).predict_proba(f.loc[hold])
    oof = out_of_fold(f, feats, C)
    dev_oof = out_of_fold(f.loc[dev], feats, C)
    y_dev = f.loc[dev, "y"].to_numpy()
    head = "| Model | Brier (3-way) | Log-loss (95% CI) | RPS | t vs this model |\n|---|---:|---:|---:|---:|"
    _, ref_h = score_row("", fitted, y_hold)
    r1, l1 = score_row("Climatology (trailing outcome shares)", clim[hold], y_hold, ref_h)
    r2, l2 = score_row("Team Elo + trailing draw rate", elo[hold], y_hold, ref_h)
    r3, _ = score_row("**Pre-match model**", fitted, y_hold)
    _, ref_a = score_row("", oof, y_all)
    r4, _ = score_row("Climatology (trailing outcome shares)", clim, y_all, ref_a)
    r5, _ = score_row("Team Elo + trailing draw rate", elo, y_all, ref_a)
    r6, _ = score_row("**Pre-match model**", oof, y_all)
    _, ref_d = score_row("", dev_oof, y_dev)
    r7, _ = score_row("Climatology (trailing outcome shares)", clim[dev], y_dev, ref_d)
    r8, _ = score_row("Team Elo + trailing draw rate", elo[dev], y_dev, ref_d)
    r9, _ = score_row("**Pre-match model**", dev_oof, y_dev)
    actual = np.bincount(y_hold, minlength=3) / len(y_hold)
    calib = (f"| Side A win | {fitted[:, 0].mean():.3f} | {actual[0]:.3f} |\n| Draw | {fitted[:, 1].mean():.3f} | {actual[1]:.3f} |\n"
             f"| Side B win | {fitted[:, 2].mean():.3f} | {actual[2]:.3f} |")
    return (f"### {title}\n\n**Development: {int(dev.sum())} Tests from 2004 to 2018, out of fold.** Positive t means the row is worse than the pre-match model.\n\n"
            f"{head}\n{r7}\n{r8}\n{r9}\n\n**Holdout: {int(hold.sum())} Tests from 2019 on, model trained only on 2004-18.**\n\n"
            f"{head}\n{r1}\n{r2}\n{r3}\n\n| Holdout outcome | Mean predicted | Actual |\n|---|---:|---:|\n{calib}\n\n"
            f"**All {len(f)} Tests, out of fold.**\n\n{head}\n{r4}\n{r5}\n{r6}\n",
            paired_t(l1, ref_h), paired_t(l2, ref_h), oof)


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    innings, matches = TstLoader().load_summary()
    elo = TstEloEngine().run(matches)
    _, squads = TstPlayerRatingEngine().run()

    # 1. Venue shrinkage, on the post-toss model with every group in.
    best = (K_GROUND, K_COUNTRY, np.inf)
    all_groups = list(FEATURE_GROUPS)
    for kg in GROUND_GRID:
        for kc in COUNTRY_GRID:
            f = build_prematch_frame(matches, elo, compute_venue_features(matches, innings, k_ground=kg, k_country=kc), squads)
            dev, _ = masks(f)
            loss = dev_losses(f, dev, features_for(all_groups, "post_toss"), BASE_C).mean()
            if loss < best[2] - 1e-6:
                best = (kg, kc, loss)
    k_ground, k_country = best[0], best[1]
    print(f"venue shrinkage: ground {k_ground}, country {k_country} (dev log-loss {best[2]:.4f})", flush=True)
    venue = compute_venue_features(matches, innings, k_ground=k_ground, k_country=k_country)

    sections, saved = [], {}
    for variant in ("post_toss", "pre_toss"):
        f = build_prematch_frame(matches, elo, venue, squads, variant)
        dev, _ = masks(f)
        groups, log = select_groups(f, dev, variant)
        feats = features_for(groups, variant)
        C = min(C_GRID, key=lambda c: dev_losses(f, dev, feats, c).mean())
        print(f"{variant}: groups {groups}, C={C}", flush=True)
        for line in log:
            print("   ", line, flush=True)
        title = "Post-toss model (side A batted first)" if variant == "post_toss" else "Pre-toss model (side A is the home side)"
        text, t_clim, t_elo, oof = evaluate(f, feats, C, title)
        print(f"    holdout log-loss t: vs climatology {t_clim:+.2f}, vs Elo {t_elo:+.2f}", flush=True)
        coef = TstPrematchModel(feats, C).fit(f)
        lr = coef.pipe[-1]
        coefs = "\n".join(f"| `{n}` | {a:+.3f} | {b:+.3f} | {c_:+.3f} |" for n, a, b, c_ in zip(feats, lr.coef_[0], lr.coef_[1], lr.coef_[2]))
        sections.append(text + f"\nFeature selection: {'; '.join(log)}. Regularisation C = {C}.\n\n"
                        f"| Feature (standardised) | Side A win | Draw | Side B win |\n|---|---:|---:|---:|\n{coefs}\n")
        saved[variant] = {"model": coef, "features": feats, "C": C, "groups": groups}
        if variant == "post_toss":
            oof_df = pd.DataFrame({"match_id": f["match_id"], "fold": f["fold"], "p_team_1_win": oof[:, 0], "p_draw": oof[:, 1], "p_team_2_win": oof[:, 2]})
            folds = f[["match_id", "fold"]]
            fold_table = pd.crosstab(f["fold"], f["y"]).rename(columns={0: "bat-first win", 1: "draw", 2: "bat-first loss"})

    saved["venue_shrinkage"] = {"k_ground": k_ground, "k_country": k_country}
    with open(PROCESSED / "tst_prematch_model.pkl", "wb") as fh:
        pickle.dump(saved, fh)
    oof_df.to_parquet(PROCESSED / "tst_prematch_oof.parquet", index=False)
    folds.to_parquet(PROCESSED / "tst_folds.parquet", index=False)

    text = ("# Test Pre-Match Model and Baselines\n\nGenerated by `scripts/tst_baselines.py` for "
            "`markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 4). Lower is better on every metric. "
            "The Betfair closing-price baseline is added in Phase 9.\n\n"
            f"Venue shrinkage chosen on 2004-18: ground {k_ground}, country {k_country}.\n\n" + "\n".join(sections) +
            "\n### Folds\n\n" + fold_table.to_markdown() + "\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(text[text.index("### Post-toss"):])


if __name__ == "__main__":
    main()
