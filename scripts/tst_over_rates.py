"""
Phase 2, step 5 of markdowns/win_predictor/test_match_win_predictor_plan.md: do spin-heavy Tests
get through more overs per day, and does that explain why subcontinent Tests bowl more overs a
day than SENA Tests?

Cricsheet has no day markers, so the outcome is overs bowled / listed days, on Tests that reached
day 5. Rain pulls that down, so the main estimate is a 75th-percentile (quantile) regression,
which tracks the fuller days. OLS is reported alongside it. Whole-match spin share is fine here
because this is research; it must never be a model feature (Phase 5 uses spin share SO FAR).

    py scripts/tst_over_rates.py

Output: outputs/research/tst_over_rates.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.tst_loader import TstLoader  # noqa: E402
from src.features.elo_engine import EloEngine  # noqa: E402

REPORT = ROOT / "outputs/research/tst_over_rates.md"
REGION = {"England": "SENA", "Australia": "SENA", "South Africa": "SENA", "New Zealand": "SENA",
          "India": "Subcontinent", "Pakistan": "Subcontinent", "Sri Lanka": "Subcontinent",
          "Bangladesh": "Subcontinent", "West Indies": "West Indies", "Zimbabwe": "Zimbabwe", "Ireland": "Ireland"}
QUANTILE = 0.75
N_BOOT = 400
SPIN_STEP = 0.10  # effects are reported per 10 percentage points of spin share
EARLY_OVERS = 80  # the new ball is due after 80 overs
SEED = 42


def add_host(m: pd.DataFrame) -> pd.DataFrame:
    """Host = the side strictly most frequent at the venue, else the T20 venue map's answer."""
    engine = EloEngine(format_type="t20")
    m = m.copy()
    m["country"] = [engine.get_country_from_location(v, c) for v, c in zip(m["venue"], m["city"])]
    fallback = [engine.detect_home_team(v, c, a, b, "t20s") for v, c, a, b in
                zip(m["venue"], m["city"], m["team_1"], m["team_2"])]
    long = pd.concat([m[["venue", "team_1"]].set_axis(["venue", "t"], axis=1),
                      m[["venue", "team_2"]].set_axis(["venue", "t"], axis=1)])
    counts = long.groupby(["venue", "t"]).size().sort_values(ascending=False)
    strict = {}
    for venue, g in counts.groupby(level="venue", sort=False):
        v = g.to_numpy()
        if len(v) == 1 or v[0] > v[1]:
            strict[venue] = g.index[0][1]
    host = m["venue"].map(strict)
    m["host"] = host.where(host.notna(), pd.Series(fallback, index=m.index))
    plays = (m["host"] == m["team_1"]) | (m["host"] == m["team_2"])
    neutral = m["neutral_venue"] | (m["country"] == "United Arab Emirates")
    m["host"] = m["host"].where(plays & ~neutral)
    m["region"] = m["host"].map(REGION)
    return m


def build_frame() -> pd.DataFrame:
    loader = TstLoader()
    d, _, m = loader.load_all()
    d = d.loc[d["is_legal"] == 1, ["match_id", "bowler_type", "innings", "over"]]
    balls = d.groupby(["match_id", "bowler_type"], observed=True).size().unstack(fill_value=0)
    # Reverse-causality guard: a Test that gets through more overs has more old-ball overs, which
    # spinners bowl, so whole-match spin share partly RESULTS from a high over rate. The mix in
    # the first 80 overs of the first two innings can't be driven by how long the match ran.
    early = d[(d["innings"] <= 2) & (d["over"] < EARLY_OVERS)]
    early = early.groupby(["match_id", "bowler_type"], observed=True).size().unstack(fill_value=0)
    del d
    balls["legal"] = balls.sum(axis=1)
    balls["known"] = balls["pace"] + balls["spin"]
    balls["early_spin_share"] = early["spin"] / (early["pace"] + early["spin"])
    m = add_host(m[m["exclude_reason"] == ""]).merge(balls[["spin", "known", "legal", "early_spin_share"]],
                                                     left_on="match_id", right_index=True)
    m["spin_share"] = m["spin"] / m["known"]
    m["overs"] = m["legal"] / 6.0
    m["overs_per_day"] = m["overs"] / m["n_dates"]
    m["decisive"] = (m["result_class"] != "draw").astype(float)
    year = m["date"].str[:4].astype(int)
    m["era"] = (year // 5 * 5).astype(str)
    return m[(m["n_dates"] == 5) & m["host"].notna()].reset_index(drop=True)


def design(f: pd.DataFrame, numeric: list, categorical: list) -> tuple:
    parts = [f[numeric].astype(float)] + [pd.get_dummies(f[c], prefix=c, drop_first=True, dtype=float) for c in categorical]
    X = pd.concat(parts, axis=1)
    return X.to_numpy(), list(X.columns)


def ols(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    inv = np.linalg.pinv(A.T @ A)
    b = inv @ A.T @ y
    e = y - A @ b
    meat = (A * (e ** 2)[:, None]).T @ A
    v = inv @ meat @ inv * len(y) / (len(y) - A.shape[1])  # HC1
    return b[1:], np.sqrt(np.diag(v))[1:]


def qreg(X, y):
    m = QuantileRegressor(quantile=QUANTILE, alpha=0.0, solver="highs").fit(X, y)
    return m.coef_


def estimate(f: pd.DataFrame, target: str, numeric: list, categorical: list, scale: float = 1.0) -> dict:
    X, cols = design(f, numeric, categorical)
    y = f["overs_per_day"].to_numpy()
    i = cols.index(target)
    b, se = ols(X, y)
    q = qreg(X, y)[i]
    rng = np.random.default_rng(SEED)
    boots = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(N_BOOT):
            s = rng.integers(0, len(y), len(y))
            try:
                boots.append(qreg(X[s], y[s])[i])
            except ValueError:
                continue
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": len(y), "q75": q * scale, "q75_lo": lo * scale, "q75_hi": hi * scale,
            "ols": b[i] * scale, "ols_lo": (b[i] - 1.96 * se[i]) * scale, "ols_hi": (b[i] + 1.96 * se[i]) * scale}


def row(label, r):
    return (f"| {label} | {r['n']} | **{r['q75']:+.2f}** ({r['q75_lo']:+.2f} to {r['q75_hi']:+.2f}) | "
            f"{r['ols']:+.2f} ({r['ols_lo']:+.2f} to {r['ols_hi']:+.2f}) |")


def main():
    f = build_frame()
    by_host = f.groupby("host").agg(tests=("match_id", "size"), spin_share=("spin_share", "mean"),
                                    p75_overs_per_day=("overs_per_day", lambda s: s.quantile(QUANTILE))).sort_values("spin_share")
    print(by_host.round(3).to_string())

    spin_within = estimate(f, "spin_share", ["spin_share", "decisive"], ["host", "era"], SPIN_STEP)
    two = f[f["region"].isin(["SENA", "Subcontinent"])].copy()
    two["subcontinent"] = (two["region"] == "Subcontinent").astype(float)
    gap_raw = estimate(two, "subcontinent", ["subcontinent", "decisive"], ["era"])
    gap_spin = estimate(two, "subcontinent", ["subcontinent", "spin_share", "decisive"], ["era"])
    spin_two = estimate(two, "spin_share", ["subcontinent", "spin_share", "decisive"], ["era"], SPIN_STEP)
    early_within = estimate(f, "early_spin_share", ["early_spin_share", "decisive"], ["host", "era"], SPIN_STEP)
    gap_early = estimate(two, "subcontinent", ["subcontinent", "early_spin_share", "decisive"], ["era"])

    head = "| Effect | Tests | 75th-percentile regression (95% CI) | OLS (95% CI) |\n|---|---:|---|---|"
    table = "\n".join([head, row("+10 points of spin share, same host country and era", spin_within),
                       row(f"+10 points of **early** spin share (first {EARLY_OVERS} overs, innings 1-2), same host and era", early_within),
                       row("Subcontinent minus SENA, era only", gap_raw),
                       row("Subcontinent minus SENA, holding whole-match spin share fixed", gap_spin),
                       row("Subcontinent minus SENA, holding early spin share fixed", gap_early),
                       row("+10 points of spin share, SENA + subcontinent, region and era held", spin_two)])
    h = by_host.reset_index()
    host_rows = "\n".join(f"| {r.host} | {r.tests} | {100 * r.spin_share:.1f}% | {r.p75_overs_per_day:.1f} |" for r in h.itertuples())
    text = f"""# Test Over Rates: Seam vs Spin

Generated by `scripts/tst_over_rates.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md` (Phase 2, step 5).

Outcome: overs bowled per listed day, in the {len(f)} hosted Tests that reached day 5. Every model also controls for whether the Test finished with a result, because a result ends day 5 early. Units are overs per day.

{table}

At the 75th percentile the subcontinent gap is {gap_raw['q75']:+.2f} overs a day with era controls only, {gap_early['q75']:+.2f} holding early spin share fixed, and {gap_spin['q75']:+.2f} holding whole-match spin share fixed. Whole-match spin share can partly result from a high over rate (more old-ball overs), so the early-share rows are the cleaner test.

| Host | Tests | Mean spin share | 75th-percentile overs/day |
|---|---:|---:|---:|
{host_rows}

Caveats: there are no day markers, so rain and early finishes remain in the outcome. Spin share is not randomly assigned: dry pitches both suit spin and tend to come with less lost time.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print("\n" + table)
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
