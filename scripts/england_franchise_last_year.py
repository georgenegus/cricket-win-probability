"""
English T20 players in each franchise league over the last 12 months:
  Part 1. per league, the top 5 English batters (by runs) and bowlers (by wickets) in that league;
  Part 2. how the top 5 English batters / bowlers by rating did across every league.
Read-only: reads the processed player-Elo / metadata parquets and parses raw Cricsheet YAML; writes
only outputs/england_franchise_last_year.md (+ prints). No model is loaded, trained or changed.

Definitions
  English   = player_meta.csv country == "England" (Cricinfo nationality, so uncapped county
              players count too), matched to Cricsheet registry IDs.
  Per league = batters ranked by runs (ties: strike rate), bowlers by wickets (ties: economy).
  Top 5     = (Part 2) highest current t20 effective_elo in that role (batter / bowler), among English
              players rated in >= MIN_MATCHES men's T20s in the window. The floor keeps out
              low-sample ratings (e.g. 2 games, raw 1526 -> effective 2007).
  Franchise = IPL, BBL, PSL, CPL, SA20, ILT20, MLC, BPL, LPL, NPL and The Hundred.
              T20Is, the Blast and other domestic/club competitions are counted separately.
  Economy   = runs per 6 balls; The Hundred rows use runs per 5 balls (one set).
  Window    = matches starting WINDOW_FROM .. WINDOW_TO (inclusive).

Usage:
    py scripts/england_franchise_last_year.py
"""

import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import yaml

Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "outputs" / "england_franchise_last_year.md"
WINDOW_FROM, WINDOW_TO = "2025-11-10", "2026-11-10"
MIN_MATCHES = 10
TOP_N = 5

FRANCHISE_FOLDERS = {
    "ipl": "IPL", "bbl": "Big Bash League", "psl": "Pakistan Super League", "cpl": "Caribbean Premier League",
    "sat": "SA20", "ilt": "ILT20", "mlc": "Major League Cricket", "bpl": "Bangladesh Premier League",
    "lpl": "Lanka Premier League", "npl": "Nepal Premier League", "hnd": "The Hundred",
}
BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
NOT_OUT_KINDS = {"retired hurt", "retired not out"}  # not a dismissal for the batting average


def hr(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def header_date(path):
    with open(path, encoding="utf-8") as fh:
        grab = False
        for i, line in enumerate(fh):
            if grab:
                return line.strip().lstrip("-").strip().strip("'\"")
            if line.strip() == "dates:":
                grab = True
            if i > 200:
                return None
    return None


# --------------------------------------------------------------------------------------------
# Who: top 5 English batters / bowlers by current rating
# --------------------------------------------------------------------------------------------
def pick_players():
    meta = pd.read_csv(PROCESSED / "player_meta.csv", dtype=str)
    eng = meta[meta["country"] == "England"].drop_duplicates("unique_name", keep=False)
    p = pd.read_parquet(PROCESSED / "t20_player_elo_ratings.parquet",
                        columns=["match_id", "player", "role", "raw_elo", "effective_elo"])
    m = pd.read_parquet(PROCESSED / "t20_match_metadata.parquet", columns=["match_id", "date"])
    m["match_id"] = m["match_id"].astype(str)
    p["match_id"] = p["match_id"].astype(str)
    p = p.merge(m, on="match_id", how="left")
    p["date"] = pd.to_datetime(p["date"], errors="coerce")
    latest = p.sort_values("date").groupby(["player", "role"]).tail(1)
    in_window = p[(p["date"] >= WINDOW_FROM) & (p["date"] <= WINDOW_TO)]
    n = in_window.groupby(["player", "role"])["match_id"].nunique().rename("rated_matches").reset_index()
    latest = latest.merge(n, on=["player", "role"], how="inner")
    latest = latest[latest["player"].isin(eng["unique_name"]) & (latest["rated_matches"] >= MIN_MATCHES)]
    latest = latest.merge(eng[["unique_name", "cricsheet_id", "name", "full_name"]],
                          left_on="player", right_on="unique_name", how="left")
    picks = {}
    for role in ("batter", "bowler"):
        t = latest[latest["role"] == role].sort_values("effective_elo", ascending=False).head(TOP_N).copy()
        t["rank"] = np.arange(1, len(t) + 1)
        t["display"] = [(nm if isinstance(nm, str) and nm.strip() else fn.strip()) for nm, fn in zip(t["name"], t["full_name"])]
        picks[role] = t
    rating_date = p["date"].max().date()
    return picks, rating_date


# --------------------------------------------------------------------------------------------
# Parse every men's T20 / Hundred match in the window
# --------------------------------------------------------------------------------------------
def classify(folder, info):
    comp_name = str(info.get("competition", "") or "")
    if folder == "hnd" or "hundred" in comp_name.lower():
        return "hnd"
    if folder in FRANCHISE_FOLDERS:
        return folder
    if folder == "t20s":
        return "T20I" if info.get("team_type") == "international" else f"other: {comp_name or 'unknown'}"
    return f"other: {folder}"


def parse(ids):
    """Per-match batting/bowling lines for the chosen player IDs."""
    files = sorted((RAW / "t20").glob("*/*.yaml")) + sorted((RAW / "hnd").rglob("*.yaml"))
    bat, bowl, seen, comps_seen = [], [], set(), defaultdict(int)
    n_window = 0
    for path in files:
        d = header_date(path)
        if not d or not (WINDOW_FROM <= d <= WINDOW_TO):
            continue
        mid = path.stem
        if mid in seen:
            continue
        seen.add(mid)
        doc = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
        info = doc.get("info", {}) or {}
        if str(info.get("gender", "male")) != "male":
            continue
        n_window += 1
        comp = classify(path.parent.name, info)
        comps_seen[comp] += 1
        reg = ((info.get("registry", {}) or {}).get("people", {}) or {})
        name_of = {pid: nm for nm, pid in reg.items()}
        xi = {}
        for team, names in (info.get("players", {}) or {}).items():
            for nm in names or []:
                if reg.get(nm) in ids:
                    xi[reg[nm]] = team
        if not xi:
            continue
        b = {pid: dict(runs=0, balls=0, fours=0, sixes=0, batted=False, out=False) for pid in xi}
        w = {pid: dict(balls=0, runs=0, wkts=0, dots=0, bowled=False) for pid in xi}
        for inn in doc.get("innings", []) or []:
            (inn_name, body), = inn.items()
            if "super" in str(inn_name).lower() or body.get("super_over"):
                continue
            for ball in body.get("deliveries", []) or []:
                (_, dl), = ball.items()
                runs = dl.get("runs", {}) or {}
                ex = dl.get("extras", {}) or {}
                wides, nbs = int(ex.get("wides", 0) or 0), int(ex.get("noballs", 0) or 0)
                bat_runs = int(runs.get("batsman", runs.get("batter", 0)) or 0)
                boundary = bat_runs in (4, 6) and not runs.get("non_boundary")
                striker = reg.get(dl.get("batsman", dl.get("batter")))
                non_striker = reg.get(dl.get("non_striker"))
                bowler = reg.get(dl.get("bowler"))
                for pid in (striker, non_striker):
                    if pid in b:
                        b[pid]["batted"] = True
                if striker in b:
                    b[striker]["runs"] += bat_runs
                    b[striker]["balls"] += int(wides == 0)  # no-balls count as balls faced
                    b[striker]["fours"] += int(boundary and bat_runs == 4)
                    b[striker]["sixes"] += int(boundary and bat_runs == 6)
                wk = dl.get("wicket") or dl.get("wickets") or []
                wk = [wk] if isinstance(wk, dict) else wk
                for x in wk:
                    out_id = reg.get(x.get("player_out"))
                    if out_id in b and str(x.get("kind", "")).lower() not in NOT_OUT_KINDS:
                        b[out_id]["out"] = True
                if bowler in w:
                    legal = wides == 0 and nbs == 0
                    conceded = bat_runs + wides + nbs
                    w[bowler]["bowled"] = True
                    w[bowler]["balls"] += int(legal)
                    w[bowler]["runs"] += conceded
                    w[bowler]["dots"] += int(legal and conceded == 0)
                    w[bowler]["wkts"] += sum(1 for x in wk if str(x.get("kind", "")).lower() in BOWLER_WICKETS)
        for pid, team in xi.items():
            base = dict(match_id=mid, date=d, comp=comp, player_id=pid, team=team, name_in_file=name_of.get(pid))
            bat.append({**base, **b[pid]})
            bowl.append({**base, **w[pid]})
    print(f"{n_window:,} men's matches in the window; by competition: "
          + ", ".join(f"{k} {v}" for k, v in sorted(comps_seen.items(), key=lambda kv: -kv[1])))
    return pd.DataFrame(bat), pd.DataFrame(bowl), dict(comps_seen)


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------
def bat_summary(g):
    inns = int(g["batted"].sum())
    outs = int(g["out"].sum())
    runs, balls = int(g["runs"].sum()), int(g["balls"].sum())
    batted = g[g["batted"]]
    hs_row = batted.loc[batted["runs"].idxmax()] if inns else None
    return pd.Series({
        "M": len(g), "Inns": inns, "NO": inns - outs, "Runs": runs, "Balls": balls,
        "HS": (f"{int(hs_row['runs'])}{'' if hs_row['out'] else '*'}" if inns else "–"),
        "Avg": runs / outs if outs else np.nan, "SR": runs / balls * 100 if balls else np.nan,
        "50s": int(((batted["runs"] >= 50) & (batted["runs"] < 100)).sum()), "100s": int((batted["runs"] >= 100).sum()),
        "4s": int(g["fours"].sum()), "6s": int(g["sixes"].sum()),
    })


def bowl_summary(g):
    balls, runs, wkts = int(g["balls"].sum()), int(g["runs"].sum()), int(g["wkts"].sum())
    # The Hundred is bowled in sets of 5, so its rows use runs per 5 balls; any row that mixes
    # competitions (the totals) stays per 6 balls.
    per = 5 if (g["comp"] == "hnd").all() else 6
    bowled = g[g["bowled"]]
    best = bowled.sort_values(["wkts", "runs"], ascending=[False, True]).head(1)
    return pd.Series({
        "M": len(g), "Inns": int(g["bowled"].sum()), "Balls": balls, "Runs": runs, "Wkts": wkts,
        "BBI": (f"{int(best['wkts'].iloc[0])}/{int(best['runs'].iloc[0])}" if len(best) else "–"),
        "Avg": runs / wkts if wkts else np.nan, "Econ": runs / balls * per if balls else np.nan,
        "SR": balls / wkts if wkts else np.nan, "Dot %": int(g["dots"].sum()) / balls * 100 if balls else np.nan,
    })


def comp_label(c):
    return FRANCHISE_FOLDERS.get(c, c)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "–" if np.isnan(v) else f"{v:.2f}"
    return str(v)


def md_table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def section(df, picks, summarise, cols, kind):
    out, rows_all = [], []
    for r in picks.itertuples():
        g = df[df["player_id"] == r.cricsheet_id]
        fr = g[g["comp"].isin(FRANCHISE_FOLDERS)]
        rows = []
        for comp, cg in fr.groupby("comp"):
            s = summarise(cg)
            s["League"] = comp_label(comp)
            s["Team"] = ", ".join(sorted(cg["team"].unique()))
            rows.append(s)
        if len(fr):
            s = summarise(fr)
            s["League"], s["Team"] = "All franchise", ""
            rows.append(s)
        non = g[~g["comp"].isin(FRANCHISE_FOLDERS)]
        if len(non):
            s = summarise(non)
            s["League"] = "Not franchise (T20I, Blast, other)"
            s["Team"] = ", ".join(sorted({comp_label(c) for c in non["comp"].unique()}))
            rows.append(s)
        t = pd.DataFrame(rows)
        head = f"#### {r.rank}. {r.display} ({r.player}) — {kind} Elo {r.effective_elo:.0f}"
        print(f"\n{head}")
        if t.empty:
            print("  no matches in the window")
            out += [head, "", "No matches in the window.", ""]
            continue
        print(t[["League", "Team"] + cols].to_string(index=False))
        out += [head, "", md_table(t, ["League", "Team"] + cols), ""]
        if not len(fr):
            out += ["No franchise matches in the window.", ""]
        rows_all.append(t.assign(player=r.display))
    return out, rows_all


def per_league(bat, bowl, comps_seen, names):
    """Part 1: for each franchise league, the top English batters by runs and bowlers by wickets."""
    out = []
    order = sorted(FRANCHISE_FOLDERS, key=lambda c: -comps_seen.get(c, 0))
    for comp in order:
        b, w = bat[bat["comp"] == comp], bowl[bowl["comp"] == comp]
        n_eng = b["player_id"].nunique()
        head = f"### {comp_label(comp)}"
        sub = f"{comps_seen.get(comp, 0)} matches in the data · {n_eng} English player{'s' if n_eng != 1 else ''} appeared"
        print(f"\n{head} — {sub}")
        out += [head, "", sub, ""]
        if not n_eng:
            out += ["No English players in this league in the window.", ""]
            continue
        rows = []
        for pid, g in b.groupby("player_id"):
            s = bat_summary(g)
            s["Player"], s["Team"] = names.get(pid, pid), ", ".join(sorted(g["team"].unique()))
            rows.append(s)
        bt = pd.DataFrame(rows)
        bt = bt[bt["Inns"] > 0].sort_values(["Runs", "SR"], ascending=[False, False]).head(TOP_N)
        rows = []
        for pid, g in w.groupby("player_id"):
            s = bowl_summary(g)
            s["Player"], s["Team"] = names.get(pid, pid), ", ".join(sorted(g["team"].unique()))
            rows.append(s)
        wt = pd.DataFrame(rows)
        wt = wt[wt["Balls"] > 0].sort_values(["Wkts", "Econ"], ascending=[False, True]).head(TOP_N)
        for label, t, cols in (("Batting (by runs)", bt, ["Player", "Team", "M", "Inns", "NO", "Runs", "Balls", "HS", "Avg", "SR", "50s", "100s", "4s", "6s"]),
                               ("Bowling (by wickets)", wt, ["Player", "Team", "M", "Balls", "Runs", "Wkts", "BBI", "Avg", "Econ", "SR", "Dot %"])):
            t = t.copy()
            t.insert(0, "#", range(1, len(t) + 1))
            print(f"  {label}:")
            print(t[["#"] + cols].to_string(index=False) if len(t) else "    none")
            out += [f"**{label}**", "", md_table(t, ["#"] + cols) if len(t) else "None.", ""]
    return out


def main():
    hr("WHO — top English T20 batters / bowlers by current effective Elo")
    picks, rating_date = pick_players()
    for role, t in picks.items():
        print(f"\n{role}s (rated in >= {MIN_MATCHES} men's T20s {WINDOW_FROM}..{WINDOW_TO}; ratings as of {rating_date}):")
        print(t[["rank", "display", "player", "cricsheet_id", "effective_elo", "raw_elo", "rated_matches"]].round(1).to_string(index=False))

    hr("PARSE — raw Cricsheet YAML in the window")
    meta = pd.read_csv(PROCESSED / "player_meta.csv", dtype=str)
    eng = meta[meta["country"] == "England"].dropna(subset=["cricsheet_id"])
    names = dict(zip(eng["cricsheet_id"], eng["unique_name"]))
    bat, bowl, comps_seen = parse(set(names))
    last_match = max(bat["date"].max(), bowl["date"].max())

    hr("PART 1 — top English players per franchise league")
    league_md = per_league(bat, bowl, comps_seen, names)

    hr("PART 2 — BATTING (top 5 by rating)")
    bat_cols = ["M", "Inns", "NO", "Runs", "Balls", "HS", "Avg", "SR", "50s", "100s", "4s", "6s"]
    bat_md, _ = section(bat, picks["batter"], bat_summary, bat_cols, "batting")
    hr("PART 2 — BOWLING (top 5 by rating)")
    bowl_cols = ["M", "Inns", "Balls", "Runs", "Wkts", "BBI", "Avg", "Econ", "SR", "Dot %"]
    bowl_md, _ = section(bowl, picks["bowler"], bowl_summary, bowl_cols, "bowling")

    def who(t, label):
        return md_table(t.rename(columns={"display": "Player", "player": "Cricsheet name", "effective_elo": f"{label} Elo",
                                          "rated_matches": "Rated T20s in window", "rank": "#"})
                        .assign(**{f"{label} Elo": lambda d: d[f"{label} Elo"].round(0).astype(int)}),
                        ["#", "Player", "Cricsheet name", f"{label} Elo", "Rated T20s in window"])

    lines = [
        "# Top English T20 players in franchise leagues, last 12 months",
        "",
        f"Window: matches starting {WINDOW_FROM} to {WINDOW_TO} (latest match in the data: {last_match}). "
        "Franchise leagues: " + ", ".join(FRANCHISE_FOLDERS.values()) + ".",
        "",
        "English = Cricinfo nationality England (`player_meta.csv`), so uncapped county players count too.",
        "",
        "## Coverage (men's matches in the window, from this repo's data)",
        "",
        md_table(pd.DataFrame([{"League": comp_label(c), "Matches": comps_seen.get(c, 0)} for c in FRANCHISE_FOLDERS])
                 .sort_values("Matches", ascending=False), ["League", "Matches"]),
        "",
        "Check these against full-season counts before reading a missing league as 'didn't play': "
        "the data ends mid-October 2026, so late-season leagues can be partial.",
        "",
        "## Part 1 — top 5 English players in each league",
        "",
        "Batters ranked by runs in that league (ties: strike rate); bowlers by wickets (ties: economy). "
        "Balls faced include no-balls; Avg = runs per dismissal (retired hurt is not out). Bowling runs = off the bat "
        "+ wides + no-balls; wickets exclude run-outs; Econ = runs per 6 balls (The Hundred: runs per 5 balls); "
        "byes and leg-byes count as dots.",
        "",
        *league_md,
        "## Part 2 — the top 5 English batters and bowlers by rating, across leagues",
        "",
        f"Top 5 = highest current t20 effective Elo (ratings as of {rating_date}) among English players rated in at "
        f"least {MIN_MATCHES} men's T20s in the window.",
        "",
        "**Batters**", "", who(picks["batter"], "Batting"), "",
        "**Bowlers**", "", who(picks["bowler"], "Bowling"), "",
        "### Batting", "",
        "Balls faced include no-balls. Avg = runs per dismissal (retired hurt is not out). "
        "The Hundred is 100 balls a side, so its totals aren't directly comparable with 20-over leagues.", "",
        *bat_md,
        "### Bowling", "",
        "Runs conceded = off the bat + wides + no-balls. Wickets exclude run-outs. Econ = runs per 6 legal balls, "
        "except The Hundred rows, which are runs per 5 balls (one set); the All franchise and Not franchise totals "
        "stay per 6 balls. Dot % = legal balls conceding nothing (byes and leg-byes count as dots).", "",
        *bowl_md,
    ]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
