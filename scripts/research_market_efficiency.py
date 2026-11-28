"""
Phase 6 of markdowns/betting/betfair_historical_research_plan.md: where is the Betfair market
weakest?

Pre-match, every linked match since 2021-07 (Phase 2's per-match file, one row per match,
prices = each runner's last traded price, normalised):
  1. calibration of the closing price by competition, format and season: Brier, log loss,
     calibration slope / intercept (logistic fit of the outcome on logit(price); slope < 1 =
     prices too extreme, > 1 = not extreme enough);
  2. favourite-longshot bias: realised win rate vs implied probability by price band, and the
     ROI of backing every runner in the band at the closing price (before / after commission);
  3. information arrival: Brier at the first trade, 24 h, 60 min, 30 min and the close, by
     competition -- big late improvements mean late information (team news) moves prices;
  4. liquidity: pre-match trade count (BASIC price updates) vs closing-price accuracy.
In-play (added for the in-play blend book, markdowns/betting/inplay_blend_book_plan.md), from
Phase 5's aligned chase minutes (model 1 minute behind):
  5. by competition, out of sample (blend fitted on matches before 2025, judged on 2025+):
     market vs blend Brier -- where the model adds most;
  6. calibration of the in-play price by price band (favourite-longshot in-play), and whether
     recalibrating the market ALONE (no model) captures the blend's edge;
  7. the one pre-match bias that survives commission: heavy favourites in thinly traded
     markets, by price freshness, competition and season.

    py scripts/research_market_efficiency.py

Writes outputs/research/market_efficiency.md and market_efficiency_reliability.png.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from research_inplay import fit_logistic, logit, phase_of  # noqa: E402

DB = ROOT / "data/processed/betfair_odds.db"
MATCHES = ROOT / "data/processed/research/model_vs_market.parquet"
INPLAY = ROOT / "data/processed/research/inplay_aligned.parquet"
OUT = ROOT / "outputs/research/market_efficiency.md"
PLOT = ROOT / "outputs/research/market_efficiency_reliability.png"
SPLIT = "2025-01-01"
COMMISSION = 0.05
MIN_N = 60
RNG = np.random.default_rng(20261120)
COMP_NAMES = {
    "t20s": "T20 internationals", "odis": "ODIs", "odms": "other one-day (odms)", "wod": "women's ODIs",
    "ipl": "IPL", "bbl": "BBL", "wbb": "WBBL", "psl": "PSL", "sat": "SA20", "cpl": "CPL", "mlc": "MLC",
    "ntb": "T20 Blast", "hnd": "The Hundred", "wpl": "WPL", "bpl": "BPL", "lpl": "LPL", "ilt": "ILT20",
    "ssm": "Super Smash", "ctc": "CSA T20 Challenge", "npl": "Nepal Premier League",
}
FMT_NAMES = {"t20": "men's T20", "t20w": "women's T20", "od": "men's ODI", "odw": "women's ODI",
             "hnd": "men's Hundred", "hndw": "women's Hundred"}


def fit_logit_se(x, y, iters=50):
    """Logistic regression y ~ [1, x] by Newton-Raphson; returns (beta, standard errors)."""
    X = np.column_stack([np.ones(len(x)), x])
    b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    H = X.T @ (X * (p * (1 - p))[:, None])
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def label(fmt, comp):
    return f"{COMP_NAMES.get(comp, comp)} ({FMT_NAMES.get(fmt, fmt)})"


def opening_and_liquidity(market_ids):
    """First two-sided pre-match price (P runner 0) and the pre-match update count per market."""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    con.execute("CREATE TEMP TABLE wanted (market_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(m,) for m in market_ids])
    t = pd.read_sql("SELECT t.market_id, t.ts, t.runner, t.ltp FROM ticks t JOIN wanted USING (market_id) "
                    "WHERE t.inplay = 0 AND t.ltp > 1.0 ORDER BY t.market_id, t.ts", con)
    con.close()
    out = []
    for mid, g in t.groupby("market_id", sort=False):
        last = [None, None]
        p0 = None
        for r, ltp in zip(g["runner"].values, g["ltp"].values):
            last[int(r)] = ltp
            if last[0] and last[1]:
                a, b = 1 / last[0], 1 / last[1]
                p0 = a / (a + b)
                break
        out.append((mid, p0, len(g)))
    return pd.DataFrame(out, columns=["market_id", "p0_open", "pre_ticks"])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    m = pd.read_parquet(MATCHES)
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    links = pd.read_sql("SELECT format, match_id, team_1_runner FROM links", con)
    con.close()
    m = m.merge(links, on=["format", "match_id"], how="left")
    ol = opening_and_liquidity(m["market_id"].dropna().unique().tolist())
    m = m.merge(ol, on="market_id", how="left")
    m["mkt_open"] = np.where(m["team_1_runner"] == 0, m["p0_open"], 1 - m["p0_open"])
    m["season"] = pd.to_datetime(m["date"]).dt.year
    c = m[m["mkt_close"].notna() & m["y"].notna()].copy()   # no-result / abandoned matches have no outcome
    lines = ["# Where the Market Is Weakest (Phase 6)", "",
             f"> Generated by `scripts/research_market_efficiency.py`. Pre-match: {len(c):,} linked matches since 2021-07 with a "
             "closing price (each runner's last traded price, normalised; no back/lay spread in BASIC data). "
             "In-play: Phase 5's aligned chase minutes.", ""]

    # 1. calibration by competition
    lines += ["## 1. Closing-price calibration by competition", "",
              f"Competitions with at least {MIN_N} matches. Calibration slope: logistic fit of the result on logit(closing price); "
              "1 = perfectly calibrated, < 1 = prices too extreme (favourites over-backed), > 1 = not extreme enough. "
              "Brier skill = 1 - Brier / Brier of a coin flip (0.25).", "",
              "| Competition | Matches | Closing Brier | Brier skill | Log loss | Calibration slope [95% CI] | Intercept | Median pre-match updates |",
              "|---|---:|---:|---:|---:|---|---:|---:|"]
    rows = []
    for (fmt, comp), g in c.groupby(["format", "competition"]):
        if len(g) < MIN_N:
            continue
        b, se = fit_logit_se(logit(g["mkt_close"].values), g["y"].values.astype(float))
        rows.append((label(fmt, comp), len(g), brier(g["mkt_close"], g["y"]), logloss(g["mkt_close"], g["y"]),
                     b[1], se[1], b[0], g["pre_ticks"].median()))
    for r in sorted(rows, key=lambda r: -r[2]):
        lines.append(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {1 - r[2] / 0.25:+.1%} | {r[3]:.4f} | "
                     f"{r[4]:.2f} [{r[4] - 1.96 * r[5]:.2f}, {r[4] + 1.96 * r[5]:.2f}] | {r[6]:+.3f} | {r[7]:.0f} |")
    lines += ["", "By format and season (closing Brier, matches):", "",
              "| Format | " + " | ".join(str(s) for s in sorted(c["season"].unique())) + " |",
              "|---|" + "---:|" * c["season"].nunique()]
    for fmt, g in c.groupby("format"):
        cells = []
        for s in sorted(c["season"].unique()):
            gs = g[g["season"] == s]
            cells.append(f"{brier(gs['mkt_close'], gs['y']):.3f} ({len(gs)})" if len(gs) >= 20 else "–")
        lines.append(f"| {FMT_NAMES.get(fmt, fmt)} | " + " | ".join(cells) + " |")

    # 2. favourite-longshot bias (both runners of every match)
    both = pd.concat([pd.DataFrame({"match_id": c["match_id"].values, "fmt": c["format"].values,
                                    "p": c["mkt_close"].values, "won": c["y"].values}),
                      pd.DataFrame({"match_id": c["match_id"].values, "fmt": c["format"].values,
                                    "p": 1 - c["mkt_close"].values, "won": 1 - c["y"].values})], ignore_index=True)
    bands = [0, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 1.0]
    both["band"] = pd.cut(both["p"], bands, include_lowest=True)
    lines += ["", "## 2. Favourite-longshot bias at the close", "",
              "Every runner of every match, by closing implied probability. ROI = backing each at the closing price "
              "(1 / implied probability), flat stakes; the match-clustered 95% CI is for the after-commission ROI.", "",
              "| Implied probability | Runners | Mean implied | Won | ROI before commission | ROI after 5% commission [95% CI] |",
              "|---|---:|---:|---:|---:|---|"]
    for band, g in both.groupby("band", observed=True):
        odds = 1 / g["p"].values
        pnl0 = np.where(g["won"] == 1, odds - 1, -1.0)
        pnl = np.where(g["won"] == 1, (odds - 1) * (1 - COMMISSION), -1.0)
        ids = g["match_id"].values
        uniq = np.unique(ids)
        idx = {u: np.flatnonzero(ids == u) for u in uniq}
        boots = []
        for _ in range(500):
            pick = np.concatenate([idx[u] for u in RNG.choice(uniq, len(uniq))])
            boots.append(pnl[pick].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"| {band.left:.2f}–{band.right:.2f} | {len(g):,} | {g['p'].mean():.3f} | {g['won'].mean():.3f} | "
                     f"{pnl0.mean():+.1%} | {pnl.mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")

    # 3. information arrival
    lines += ["", "## 3. When information arrives (Brier by time before the start)", "",
              "Matches with a fresh price at every point shown (first trade, 60 min, 30 min, close). "
              "Late gain = Brier at 60 min minus at the close: how much the price improves in the last hour (team news, toss).", "",
              "| Competition | Matches | First trade | 60 min | 30 min | Close | Late gain (60 min to close) | Moves of 10+ pts after 60 min |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    full = c.dropna(subset=["mkt_open", "mkt_t60m", "mkt_t30m", "mkt_close"])
    arr = []
    for key, g in [(("all", "all"), full)] + list(full.groupby(["format", "competition"])):
        if len(g) < MIN_N:
            continue
        b = [brier(g[col], g["y"]) for col in ("mkt_open", "mkt_t60m", "mkt_t30m", "mkt_close")]
        big = float(((g["mkt_close"] - g["mkt_t60m"]).abs() >= 0.10).mean())
        name = "All linked matches" if key == ("all", "all") else label(*key)
        arr.append((name, len(g), *b, b[1] - b[3], big))
    for r in [arr[0]] + sorted(arr[1:], key=lambda r: -r[6]):
        lines.append(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.4f} | {r[5]:.4f} | {r[6]:+.4f} | {r[7]:.0%} |")

    # 4. liquidity
    q = c.dropna(subset=["pre_ticks"]).copy()
    q["liq"] = pd.qcut(q["pre_ticks"], 4, labels=["lowest quarter", "second", "third", "highest quarter"])
    lines += ["", "## 4. Liquidity vs accuracy", "",
              "Pre-match price updates in the BASIC archive (a trading-activity proxy; BASIC has no volume), split into quarters. "
              "Brier also depends on how predictable the matches are, so compare calibration slopes as well.", "",
              "| Pre-match updates | Matches | Update range | Closing Brier | Calibration slope [95% CI] |", "|---|---:|---|---:|---|"]
    for band, g in q.groupby("liq", observed=True):
        b, se = fit_logit_se(logit(g["mkt_close"].values), g["y"].values.astype(float))
        lines.append(f"| {band} | {len(g)} | {int(g['pre_ticks'].min())}–{int(g['pre_ticks'].max())} | "
                     f"{brier(g['mkt_close'], g['y']):.4f} | {b[1]:.2f} [{b[1] - 1.96 * se[1]:.2f}, {b[1] + 1.96 * se[1]:.2f}] |")

    # 5-6. in-play
    ip = pd.read_parquet(INPLAY)
    ip = ip[ip["lag"] == 1].copy()
    meta = []
    for fmt in ip["format"].unique():
        md = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet", columns=["match_id", "date", "competition"])
        md["match_id"] = md["match_id"].astype(str)
        md["format"] = fmt
        meta.append(md)
    ip = ip.merge(pd.concat(meta), on=["format", "match_id"], how="left")
    ip["phase"] = phase_of(ip["frac"].values)
    ip["date"] = ip["date"].astype(str)
    lines += ["", "## 5. In-play: where the model adds most (out of sample)", "",
              f"Blend fitted per format on chases before {SPLIT}, applied unchanged to {SPLIT} onward (model 1 minute behind). "
              "Gain = market Brier minus blend Brier on every in-play chase minute (positive = the blend beats the market), "
              "match-clustered 95% CI. In-sample model weight = the blend's model coefficient fitted on that competition's "
              "own chases, all years (how much the model is worth there).", "",
              "| Competition | Test matches | Market Brier | Blend Brier | Gain [95% CI] | Death-overs gain | Model weight (own fit) |",
              "|---|---:|---:|---:|---|---:|---:|"]
    ip_rows = []
    for fmt, gf in ip.groupby("format"):
        tr = gf[gf["date"] < SPLIT]
        X = lambda d: np.column_stack([np.ones(len(d)), logit(d["p_mkt"]), logit(d["p_model"])])
        coef = fit_logistic(X(tr), tr["y"].values)
        te = gf[gf["date"] >= SPLIT].copy()
        te["pb"] = 1 / (1 + np.exp(-X(te) @ coef))
        for key, g in [("all", te)] + list(te.groupby("competition")):
            n = g["match_id"].nunique()
            if n < 25:
                continue
            groups = {k: v.index.values for k, v in g.groupby("match_id")}
            keys = list(groups)
            gain = ((g["p_mkt"] - g["y"]) ** 2 - (g["pb"] - g["y"]) ** 2)
            boots = []
            for _ in range(300):
                pick = np.concatenate([groups[k] for k in RNG.choice(keys, len(keys))])
                boots.append(gain.loc[pick].mean())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            dg = g[g["phase"] == "death"]
            dgain = float(((dg["p_mkt"] - dg["y"]) ** 2 - (dg["pb"] - dg["y"]) ** 2).mean()) if len(dg) else np.nan
            own = gf if key == "all" else gf[gf["competition"] == key]
            w = fit_logistic(X(own), own["y"].values)[2] if own["match_id"].nunique() >= 40 else np.nan
            name = f"All ({FMT_NAMES.get(fmt, fmt)})" if key == "all" else label(fmt, key)
            ip_rows.append((key == "all", name, n, brier(g["p_mkt"], g["y"]), brier(g["pb"], g["y"]),
                            float(gain.mean()), lo, hi, dgain, w))
    for r in sorted(ip_rows, key=lambda r: (not r[0], -r[5])):
        lines.append(f"| {r[1]} | {r[2]} | {r[3]:.4f} | {r[4]:.4f} | {r[5]:+.4f} [{r[6]:+.4f}, {r[7]:+.4f}] | "
                     f"{r[8]:+.4f} | {r[9]:+.2f} |")

    lines += ["", "## 6. In-play calibration of the market price (all chase minutes, all years)", "",
              "| Format | Market P(chase wins) | Minutes | Mean price | Chasing side won | Gap (won - price) |", "|---|---|---:|---:|---:|---:|"]
    ib = [0, 0.05, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 0.95, 1.0]
    for fmt, g in ip.groupby("format"):
        g = g.assign(band=pd.cut(g["p_mkt"], ib, include_lowest=True))
        for band, gb in g.groupby("band", observed=True):
            lines.append(f"| {FMT_NAMES.get(fmt, fmt)} | {band.left:.2f}–{band.right:.2f} | {len(gb):,} | {gb['p_mkt'].mean():.3f} | "
                         f"{gb['y'].mean():.3f} | {gb['y'].mean() - gb['p_mkt'].mean():+.3f} |")

    # 6b. does recalibrating the market alone capture the blend's edge?
    from simulate_inplay_trading import roi_ci, simulate
    lines += ["", "Recalibrated market (logit P = a + b logit(market), no model) vs the blend, both fitted before "
              f"{SPLIT} and judged on {SPLIT} onward; trading = EV >= 5%, 2 ticks worse, 1 bet a match:", "",
              "| Window | Subset | Market Brier | Recalibrated market | Blend | Recalibrated: bets, ROI [95% CI] | Blend: bets, ROI [95% CI] |",
              "|---|---|---:|---:|---:|---|---|"]
    ip1 = ip.sort_values(["match_id", "frac"])
    for fmt, subset, window in (("t20", "eligible", "death"), ("t20", "all", "death"), ("t20", "all", "whole chase")):
        g = ip1[ip1["format"] == fmt]
        if subset == "eligible":
            g = g[g["eligible"]]
        if window == "death":
            g = g[g["phase"] == "death"]
        tr, te = g[g["date"] < SPLIT], g[g["date"] >= SPLIT]
        Xm = lambda d: np.column_stack([np.ones(len(d)), logit(d["p_mkt"])])
        Xb = lambda d: np.column_stack([np.ones(len(d)), logit(d["p_mkt"]), logit(d["p_model"])])
        pm = 1 / (1 + np.exp(-Xm(te) @ fit_logistic(Xm(tr), tr["y"].values)))
        pb = 1 / (1 + np.exp(-Xb(te) @ fit_logistic(Xb(tr), tr["y"].values)))
        cells = []
        for pp in (pm, pb):
            bets = simulate(te, pp, 2, 0.05)
            if len(bets) >= 5:
                lo, hi = roi_ci(bets)
                cells.append(f"{len(bets)}, {bets['pnl'].mean():+.1%} [{lo:+.1%}, {hi:+.1%}]")
            else:
                cells.append(f"{len(bets)} bets")
        lines.append(f"| {window} | {fmt} {subset} | {brier(te['p_mkt'], te['y']):.4f} | {brier(pm, te['y']):.4f} | "
                     f"{brier(pb, te['y']):.4f} | {cells[0]} | {cells[1]} |")

    # 7. heavy favourites in thin markets
    f = c.dropna(subset=["pre_ticks"]).copy()
    f["fav_p"] = np.maximum(f["mkt_close"], 1 - f["mkt_close"])
    f["fav_won"] = np.where(f["mkt_close"] >= 0.5, f["y"], 1 - f["y"])
    f["liq"] = pd.qcut(f["pre_ticks"], 4, labels=["lowest quarter", "second", "third", "highest quarter"])

    def fav_roi(g):
        pnl = np.where(g["fav_won"] == 1, (1 / g["fav_p"] - 1) * (1 - COMMISSION), -1.0)
        boots = [pnl[RNG.integers(0, len(pnl), len(pnl))].mean() for _ in range(1000)]
        return (f"{len(g)} | {g['fav_p'].mean():.3f} | {g['fav_won'].mean():.3f} | {pnl.mean():+.1%} "
                f"[{np.percentile(boots, 2.5):+.1%}, {np.percentile(boots, 97.5):+.1%}]")

    lines += ["", "## 7. Heavy favourites in thinly traded markets", "",
              "Backing the closing favourite when its implied chance is >= 70%, flat stakes, after 5% commission. "
              "Prices are last-traded (not executable back prices), so this is a lead to check against the pre-match "
              "odds recorder's real back/lay prices, not a strategy.", "",
              "| Group | Bets | Mean implied | Won | ROI [95% CI] |", "|---|---:|---:|---:|---|"]
    heavy = f[f["fav_p"] >= 0.7]
    for liq, g in heavy.groupby("liq", observed=True):
        lines.append(f"| {liq} of pre-match updates | {fav_roi(g)} |")
    thin = heavy[heavy["liq"] == "lowest quarter"]
    for lo_, hi_, name in ((0, 10, "closing price under 10 min old"), (10, 1e9, "closing price 10+ min old")):
        g = thin[(thin["age_close"] >= lo_) & (thin["age_close"] < hi_)]
        if len(g) >= 20:
            lines.append(f"| thinnest quarter, {name} | {fav_roi(g)} |")
    for (fmt, comp), g in thin.groupby(["format", "competition"]):
        if len(g) >= 40:
            lines.append(f"| thinnest quarter, {label(fmt, comp)} | {fav_roi(g)} |")
    for season, g in thin.groupby("season"):
        if len(g) >= 40:
            lines.append(f"| thinnest quarter, {season} | {fav_roi(g)} |")

    _plot(c, ip)
    lines += ["", f"![Reliability curves]({PLOT.name})"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def _plot(c, ip):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    edges = np.linspace(0, 1, 11)
    for ax, title, series in (
        (axes[0], "Pre-match closing price", [(FMT_NAMES[f], g["mkt_close"], g["y"]) for f, g in c.groupby("format")]),
        (axes[1], "In-play price (chase minutes)", [(FMT_NAMES[f], g["p_mkt"], g["y"]) for f, g in ip.groupby("format")]),
    ):
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
        for name, p, y in series:
            b = pd.cut(p, edges, include_lowest=True)
            agg = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            agg = agg[agg["n"] >= 30]
            ax.plot(agg["p"], agg["y"], marker="o", ms=3, lw=1.5, label=name)
        ax.set_title(title)
        ax.set_xlabel("Implied probability")
        ax.set_ylabel("Observed win rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
