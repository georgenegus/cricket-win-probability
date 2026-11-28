"""
Phase 0 of markdowns/betting/inplay_blend_features_plan.md: does a candidate chase-context feature
carry information the CURRENT in-play blend does not already use?

For each feature f (a column of data/processed/research/chase_context_<fmt>.parquet):

  * residual screen (in sample, all rows): fit the current blend  logit P = a + b_m logit(mkt) +
    b_x logit(model)  per window, then regress  y - P_blend  on the z-scored feature. A feature the
    market (and the model) already price has no slope. Match-bootstrap CI.
  * out-of-sample test: fit  market + model + f  on matches before 2025, score 2025+. Reported as
    the Brier gain OVER THE CURRENT BLEND (positive = better), match-bootstrap CI, for
    whole chase / death overs on all / eligible fixtures.

The pass test is the gain over the current blend -- not over the market, and not the feature's
effect on the model's own Brier (markdowns/betting/inplay_blend_features_plan.md, Phase 0).

    py scripts/screen_blend_features.py --feature balls_faced
    py scripts/screen_blend_features.py --group bowling
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import fit_logistic, logit, phase_of  # noqa: E402
from src.analysis import chase_context_features as ccf  # noqa: E402
from src.data_processing.format_spec import spec  # noqa: E402

PRED = ROOT / "data/processed/research/prematch_predictions.parquet"
OUT_REPORT = ROOT / "outputs/research/blend_feature_screen.md"
SPLIT = pd.Timestamp("2025-01-01")
REPS = 1000
MIN_ACTIVE = 200          # training rows that must differ from the feature's median for it to be assessed in a cell
WINDOWS = ("whole", "death")
SUBSETS = ("all", "eligible")


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def load_data(fmt, lag, aligned_path=None, context_path=None):
    """Aligned in-play rows (lag `lag`) joined to dates and the per-ball context features, with an
    integrity check that every row joined to the right delivery (frac == balls_faced / total_balls)."""
    o = pd.read_parquet(aligned_path or ccf.ALIGNED)
    if "ball_idx" not in o.columns:
        raise SystemExit("aligned data has no ball_idx: regenerate it with scripts/research_inplay.py (Phase 0)")
    o = o[(o["format"] == fmt) & (o["lag"] == lag)].copy()
    o["match_id"] = o["match_id"].astype(str)
    d = pd.read_parquet(PRED, columns=["format", "match_id", "date"])
    d["match_id"] = d["match_id"].astype(str)
    o = o.merge(d, on=["format", "match_id"], how="left")
    o["date"] = pd.to_datetime(o["date"])
    ctx = pd.read_parquet(context_path) if context_path else ccf.load(fmt)
    n0 = len(o)
    o = o.merge(ctx, on=ccf.KEY, how="inner", validate="many_to_one")
    if len(o) != n0:
        raise SystemExit(f"context join dropped {n0 - len(o):,} of {n0:,} rows: context file does not cover the aligned data")
    total = float(spec(fmt)["total_balls"])
    err = (o["frac"] - o["balls_faced"] / total).abs()
    if err.max() > 1e-9:
        raise SystemExit(f"ball_idx join is misaligned: max |frac - balls_faced/total| = {err.max():.3g} "
                         f"({(err > 1e-9).sum():,} rows)")
    o["phase"] = phase_of(o["frac"].values)
    return o


def windowed(o, subset, window):
    g = o if subset == "all" else o[o["eligible"]]
    return g if window == "whole" else g[g["phase"] == "death"]


def design(g, feats, mu=None, sd=None):
    cols = [np.ones(len(g)), logit(g["p_mkt"]), logit(g["p_model"])]
    for f in feats:
        cols.append(((g[f].values.astype(float) - mu[f]) / sd[f]))
    return np.column_stack(cols)


def match_ratio_ci(match_ids, num, den, reps=REPS, seed=20261120):
    """Bootstrap CI of sum(num)/sum(den) resampling whole matches."""
    codes, uniq = pd.factorize(match_ids)
    n = np.bincount(codes, weights=num, minlength=len(uniq))
    m = np.bincount(codes, weights=den, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (reps, len(uniq)))
    vals = n[idx].sum(1) / m[idx].sum(1)
    return n.sum() / m.sum(), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def slope_ci(match_ids, z, r, reps=REPS, seed=20261121):
    """OLS slope of r on z (both centred by the bootstrap sample's own means), match bootstrap."""
    codes, uniq = pd.factorize(match_ids)
    k = len(uniq)
    S = {name: np.bincount(codes, weights=w, minlength=k)
         for name, w in (("n", np.ones(len(z))), ("z", z), ("r", r), ("zz", z * z), ("zr", z * r))}

    def slope(sel):
        n, sz, sr, szz, szr = (S[a][sel].sum(-1) for a in ("n", "z", "r", "zz", "zr"))
        return (szr - sz * sr / n) / (szz - sz * sz / n)

    point = slope(np.arange(k))
    rng = np.random.default_rng(seed)
    vals = slope(rng.integers(0, k, (reps, k)))
    return point, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def screen_one(o, feats, subset, window):
    """Residual screen + out-of-sample test for one (subset, window). Returns a dict, or None if too thin."""
    g = windowed(o, subset, window)
    g = g[g["date"].notna()]
    tr, te = g[g["date"] < SPLIT], g[g["date"] >= SPLIT]
    if tr["match_id"].nunique() < 100 or te["match_id"].nunique() < 30:
        return None
    # a feature that is (almost) constant in this cell can't be assessed: its z-scored coefficient is fitted on
    # a handful of rows (measured 2026-11-20: quota_shortfall is non-zero in ~7 eligible death training rows)
    skipped = [f for f in feats if int((tr[f] != tr[f].median()).sum()) < MIN_ACTIVE]
    feats = [f for f in feats if f not in skipped]
    if not feats:
        return {"matches_train": tr["match_id"].nunique(), "matches_test": te["match_id"].nunique(),
                "minutes_test": len(te), "b_model": float("nan"), "rows": [], "skipped": skipped}
    mu = {f: float(tr[f].mean()) for f in feats}
    sd = {f: float(tr[f].std()) or 1.0 for f in feats}
    X0tr, X0te = design(tr, [], mu, sd), design(te, [], mu, sd)
    b0 = fit_logistic(X0tr, tr["y"].values)
    p0te = sig(X0te @ b0)
    out = {"matches_train": tr["match_id"].nunique(), "matches_test": te["match_id"].nunique(),
           "minutes_test": len(te), "b_model": float(b0[2]), "rows": [], "skipped": skipped}
    # in-sample blend on all rows of the window, for the residual screen
    Xall0 = design(g, [], mu, sd)
    ball = fit_logistic(Xall0, g["y"].values)
    resid = g["y"].values - sig(Xall0 @ ball)
    Xtr1, Xte1 = design(tr, feats, mu, sd), design(te, feats, mu, sd)
    b1 = fit_logistic(Xtr1, tr["y"].values)
    p1te = sig(Xte1 @ b1)
    dse = (p0te - te["y"].values) ** 2 - (p1te - te["y"].values) ** 2          # >0 = feature helps
    gain, glo, ghi = match_ratio_ci(te["match_id"].values, dse, np.ones(len(te)))
    out["joint"] = {"gain": gain, "lo": glo, "hi": ghi, "coefs": {f: float(b1[3 + i]) for i, f in enumerate(feats)}}
    for i, f in enumerate(feats):
        z = (g[f].values.astype(float) - mu[f]) / sd[f]
        s, slo, shi = slope_ci(g["match_id"].values, z, resid)
        Xf_tr, Xf_te = design(tr, [f], mu, sd), design(te, [f], mu, sd)
        bf = fit_logistic(Xf_tr, tr["y"].values)
        pf = sig(Xf_te @ bf)
        d1 = (p0te - te["y"].values) ** 2 - (pf - te["y"].values) ** 2
        gn, lo, hi = match_ratio_ci(te["match_id"].values, d1, np.ones(len(te)))
        out["rows"].append({"feature": f, "slope": s, "slope_lo": slo, "slope_hi": shi,
                            "coef": float(bf[3]), "gain": gn, "lo": lo, "hi": hi})
    return out


def fmt_row(r):
    star = " *" if (r["lo"] > 0 or r["hi"] < 0) else ""
    return (f"| {r['feature']} | {r['slope']:+.4f} [{r['slope_lo']:+.4f}, {r['slope_hi']:+.4f}] | {r['coef']:+.3f} | "
            f"{r['gain']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]{star} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmt", default="t20")
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--feature", action="append", default=[], help="context column (repeatable, or comma-separated)")
    ap.add_argument("--group", action="append", default=[], help=f"one of {sorted(ccf.GROUPS)} (repeatable)")
    ap.add_argument("--aligned", default=None, help="aligned-data parquet (default: the research file)")
    ap.add_argument("--context", default=None, help="context parquet (default: data/processed/research/chase_context_<fmt>.parquet)")
    ap.add_argument("--out", default=str(OUT_REPORT))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    feats = [f for item in args.feature for f in item.split(",") if f]
    for gname in args.group:
        if gname not in ccf.GROUPS:
            raise SystemExit(f"unknown group {gname!r}; choose from {sorted(ccf.GROUPS)}")
        if not ccf.GROUPS[gname]:
            raise SystemExit(f"group {gname!r} has no features yet (built in a later phase)")
        feats += ccf.GROUPS[gname]
    feats = list(dict.fromkeys(feats))
    if not feats:
        raise SystemExit("give --feature and/or --group")

    o = load_data(args.fmt, args.lag, args.aligned, args.context)
    missing = [f for f in feats if f not in o.columns]
    if missing:
        raise SystemExit(f"not in the context file: {missing}")
    bad = {f: int(o[f].isna().sum()) for f in feats if o[f].isna().any()}
    if bad:
        raise SystemExit(f"NaNs in features (fix or fill explicitly, never silently): {bad}")
    print(f"{args.fmt} lag {args.lag}: {len(o):,} minutes, {o['match_id'].nunique():,} matches, "
          f"{int(o['date'].isna().sum()):,} minutes without a date (excluded from the split)", flush=True)

    lines = [f"# Blend feature screen: {', '.join(feats)}", "",
             f"> Generated by `scripts/screen_blend_features.py` on {date.today()}. {args.fmt}, model lagged {args.lag} min. "
             f"Blend fitted on matches before {SPLIT.date()}, scored on {SPLIT.date()} onwards. "
             "Gain = Brier of the current blend (market + model) minus Brier with the feature added "
             "(positive = the feature helps); `*` = 95% match-bootstrap CI excludes 0. Slope = regression of "
             "(y - P_blend) on the z-scored feature over all rows (in sample). Coef = the feature's z-scored "
             "coefficient in the fitted blend.", ""]
    for window in WINDOWS:
        for subset in SUBSETS:
            r = screen_one(o, feats, subset, window)
            title = f"{subset} fixtures, {'whole chase' if window == 'whole' else 'death overs'}"
            if r is None:
                lines += [f"## {title}", "", "Too few matches for a train/test split.", ""]
                continue
            lines += [f"## {title}", "",
                      f"Train {r['matches_train']:,} matches, test {r['matches_test']:,} matches ({r['minutes_test']:,} minutes). "
                      f"Current blend b_model on train: {r['b_model']:.3f}.", "",
                      "| Feature | Residual slope [95% CI] | Coef | OOS Brier gain over the current blend [95% CI] |",
                      "|---|---|---:|---|"]
            lines += [fmt_row(x) for x in r["rows"]]
            if r["skipped"]:
                lines += ["", f"Not assessed (fewer than {MIN_ACTIVE} training rows differ from the median): "
                              + ", ".join(r["skipped"])]
            if len(r["rows"]) > 1:
                j = r["joint"]
                star = " *" if (j["lo"] > 0 or j["hi"] < 0) else ""
                lines += ["", f"All features together: gain {j['gain']:+.5f} [{j['lo']:+.5f}, {j['hi']:+.5f}]{star}"]
            lines.append("")
    text = "\n".join(lines)
    print(text)
    if not args.no_write:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
