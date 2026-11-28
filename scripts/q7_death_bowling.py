"""
Q7 (interview prep): death-overs (overs 16-20) bowling figures for six seamers, from this repo's
own men's T20 Cricsheet files. Read-only: parses data/raw/t20/**.yaml, writes only
outputs/q7_death_bowling.md (+ prints). No model is loaded, trained or changed.

Why raw YAML, not the processed parquet: the parquet has no dismissal kind (needed to drop
run-outs from bowler wickets) and lumps byes/leg-byes into one `extras` number.

Steps (see outputs/q7_death_bowling.md):
  0. Data checks: indexing, registry IDs, competitions per player, duplicate files, Hundred leak.
  1. Figures per player: T20Is / other T20s / combined.
  2. Benchmark: player death economy minus the death economy of ALL bowlers in the same
     competition-seasons, weighted by the player's death balls in each.
  3. Per-competition breakdown.
  4. Ngidi, IPL 2026: overs 16-20 and 17-20, ranked among IPL 2026 bowlers with >= 36 balls.

Usage:
    py scripts/q7_death_bowling.py                                   # 2 Nov 2024 - 2 Nov 2026 -> q7_death_bowling.md
    py scripts/q7_death_bowling.py --start 2023-11-02 --end 2026-11-02  # other span -> q7_death_bowling_<start>_to_<end>.md
"""

import argparse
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

RAW = PROJECT_ROOT / "data" / "raw" / "t20"
OUT = PROJECT_ROOT / "outputs" / "q7_death_bowling.md"
DEFAULT_FROM, DEFAULT_TO = "2024-11-02", "2026-11-02"
SPAN_FROM, SPAN_TO = DEFAULT_FROM, DEFAULT_TO  # inclusive, by match start date; set from --start/--end in main()
DEATH_IDX = range(15, 20)   # Cricsheet over index 15-19 = overs 16-20 (0-indexed, checked below)
LATE_IDX = range(16, 20)    # overs 17-20
SMALL_SAMPLE = 60
IPL_MIN_BALLS = 36

# Registry IDs (Cricsheet people register), confirmed against every file's info.registry below.
PLAYERS = {
    "Lungi Ngidi": "f834dcfc",
    "Will Sutherland": "bc2d4f2e",
    "Dan Worrall": "208f22ea",
    "Gerald Coetzee": "3204c99f",
    "Praful Hinge": "ece7b6b3",
    "Zaman Khan": "28392e11",
}
ID_TO_PLAYER = {v: k for k, v in PLAYERS.items()}

BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}

# Club competition label -> code. Folder names are used for files outside data/raw/t20/t20s;
# the t20s folder (Cricsheet's "T20" download) also holds club games, labelled here by name.
COMP_NAME_TO_CODE = {
    "Vitality Blast Men": "ntb", "Vitality Blast": "ntb", "T20 Blast": "ntb",
    "Major Clubs T20 Tournament": "mct", "European T20 Premier League": "etpl",
}
COMP_LABELS = {
    "t20i": "T20 Internationals", "ipl": "IPL", "bbl": "Big Bash League", "bpl": "Bangladesh PL",
    "cpl": "Caribbean PL", "ctc": "CSA T20 Challenge", "ilt": "ILT20", "ipt": "Inter-Provincial (Ire)",
    "lpl": "Lanka PL", "mct": "Major Clubs T20 (SL)", "mlc": "Major League Cricket", "msl": "Mzansi SL",
    "npl": "Nepal PL", "ntb": "T20 Blast", "psl": "Pakistan SL", "sat": "SA20", "ssm": "Super Smash",
    "etpl": "European T20 PL", "syed_mushtaq_ali_trophy": "Syed Mushtaq Ali Trophy",
}
# ICC full members: a T20I benchmark restricted to full-member v full-member games, since the
# all-T20I pool is mostly associate cricket (a sensitivity check, not the headline benchmark).
FULL_MEMBERS = {"India", "Australia", "England", "South Africa", "New Zealand", "Pakistan", "Sri Lanka",
                "West Indies", "Bangladesh", "Afghanistan", "Zimbabwe", "Ireland"}


def hr(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def header_date(path):
    """First date in info.dates without parsing the whole file (dates may be quoted)."""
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
# Parse
# --------------------------------------------------------------------------------------------
def parse_corpus():
    files = sorted(RAW.glob("*/*.yaml"))
    in_span = []
    for p in files:
        d = header_date(p)
        if d and SPAN_FROM <= d <= SPAN_TO:
            in_span.append((p, d))
    print(f"{len(files):,} raw men's t20 files; {len(in_span):,} start inside {SPAN_FROM}..{SPAN_TO}.")

    rows, matches, registry_names = [], [], defaultdict(set)
    seen, dupes, over_idx_seen = {}, [], set()
    for p, d in in_span:
        mid = p.stem
        if mid in seen:  # same Cricsheet match id in two folders (e.g. Blast in t20s + ntb)
            dupes.append((mid, seen[mid], p.parent.name))
            continue
        seen[mid] = p.parent.name
        doc = yaml.load(p.read_text(encoding="utf-8"), Loader=Loader)
        info = doc.get("info", {})
        comp_name = str(info.get("competition", "") or "")
        bpo = info.get("balls_per_over", 6)
        team_type = info.get("team_type")
        folder = p.parent.name
        if "hundred" in comp_name.lower() or bpo != 6:
            matches.append(dict(match_id=mid, folder=folder, comp="EXCLUDED_HUNDRED", comp_name=comp_name,
                                date=d, reduced=False, team_type=team_type))
            continue
        if folder == "t20s":
            if team_type == "international" or (team_type is None and not comp_name):
                comp = "t20i"
            else:
                comp = COMP_NAME_TO_CODE.get(comp_name, (comp_name or "unknown").lower().replace(" ", "_"))
        else:
            comp = folder
        outcome = info.get("outcome", {}) or {}
        reduced = bool(outcome.get("method")) or (info.get("overs", 20) not in (20, None))
        for name, pid in ((info.get("registry", {}) or {}).get("people", {}) or {}).items():
            registry_names[pid].add(name)
        reg = (info.get("registry", {}) or {}).get("people", {}) or {}
        teams = info.get("teams", [])
        matches.append(dict(match_id=mid, folder=folder, comp=comp, comp_name=comp_name, date=d,
                            reduced=reduced, team_type=team_type, teams=" v ".join(map(str, teams))))

        for inn_no, inn in enumerate(doc.get("innings", []) or [], start=1):
            (inn_name, body), = inn.items()
            if inn_no > 2 or "super" in str(inn_name).lower() or body.get("super_over"):
                continue
            bat_team = body.get("team")
            bowl_team = next((t for t in teams if t != bat_team), None)
            for ball in body.get("deliveries", []) or []:
                (key, dl), = ball.items()
                over_idx = int(float(str(dl.get("actual_delivery", key))))
                over_idx_seen.add(over_idx)
                runs = dl.get("runs", {}) or {}
                ex = dl.get("extras", {}) or {}
                wides, nbs = int(ex.get("wides", 0) or 0), int(ex.get("noballs", 0) or 0)
                bat_runs = int(runs.get("batsman", runs.get("batter", 0)) or 0)
                boundary = bat_runs in (4, 6) and not runs.get("non_boundary")
                wk = dl.get("wicket") or dl.get("wickets") or []
                wk = [wk] if isinstance(wk, dict) else wk
                bowler_wkts = sum(1 for w in wk if str(w.get("kind", "")).lower() in BOWLER_WICKETS)
                bowler = dl.get("bowler")
                rows.append((mid, comp, d, inn_no, over_idx, bowler, reg.get(bowler), bowl_team,
                             bat_runs + wides + nbs, int(wides == 0 and nbs == 0), bowler_wkts,
                             int(boundary and bat_runs == 4), int(boundary and bat_runs == 6)))

    df = pd.DataFrame(rows, columns=["match_id", "comp", "date", "innings", "over_idx", "bowler",
                                     "bowler_id", "bowling_team", "runs", "legal", "wkts", "fours", "sixes"])
    mdf = pd.DataFrame(matches)
    return df, mdf, registry_names, dupes, over_idx_seen


def add_seasons(mdf):
    """Season = calendar year for T20Is; for leagues, a new season starts after a 90-day gap
    (so BBL/BPL/SA20/ILT20 Dec-Feb editions stay one season)."""
    mdf = mdf.copy()
    mdf["dt"] = pd.to_datetime(mdf["date"])
    mdf["season"] = ""
    for comp, g in mdf.groupby("comp"):
        g = g.sort_values("dt")
        if comp == "t20i":
            lab = g["dt"].dt.year.astype(str)
        else:
            block = (g["dt"].diff().dt.days.fillna(0) > 90).cumsum()
            lab = block.map(g.groupby(block)["dt"].agg(
                lambda s: f"{s.min().year}" if s.min().year == s.max().year else f"{s.min().year}/{str(s.max().year)[2:]}"))
        mdf.loc[g.index, "season"] = lab.values
    return mdf


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def figures(d_all, d_death):
    """Aggregate figures for one player's deliveries (all-phase and death subsets)."""
    lb, runs, w = int(d_death.legal.sum()), int(d_death.runs.sum()), int(d_death.wkts.sum())
    dots = int(((d_death.legal == 1) & (d_death.runs == 0)).sum())
    bnd = int(d_death.fours.sum() + d_death.sixes.sum())
    all_lb = int(d_all.legal.sum())
    return {
        "death_matches": d_death.loc[d_death.legal == 1, "match_id"].nunique() if lb else 0,
        "death_balls": lb, "runs": runs, "wkts": w,
        "econ": runs / lb * 6 if lb else np.nan,
        "sr": lb / w if w else np.nan,
        "avg": runs / w if w else np.nan,
        "dot_pct": dots / lb * 100 if lb else np.nan,
        "bnd_pct": bnd / lb * 100 if lb else np.nan,
        "death_share": lb / all_lb * 100 if all_lb else np.nan,
        "all_balls": all_lb,
        "all_econ": d_all.runs.sum() / all_lb * 6 if all_lb else np.nan,
    }


def fmt(v, nd=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def md_table(df, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c]) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return "\n".join(out)


def main():
    global SPAN_FROM, SPAN_TO, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=DEFAULT_FROM, help="first match start date, YYYY-MM-DD (inclusive)")
    ap.add_argument("--end", default=DEFAULT_TO, help="last match start date, YYYY-MM-DD (inclusive)")
    args = ap.parse_args()
    SPAN_FROM, SPAN_TO = args.start, args.end
    if (SPAN_FROM, SPAN_TO) != (DEFAULT_FROM, DEFAULT_TO):
        OUT = OUT.with_name(f"q7_death_bowling_{SPAN_FROM}_to_{SPAN_TO}.md")
    a, b = pd.Timestamp(SPAN_FROM), pd.Timestamp(SPAN_TO)
    span_label = f"{a.day} {a:%b %Y} – {b.day} {b:%b %Y}"

    hr("STEP 0 — data checks")
    df, mdf, registry_names, dupes, over_idx_seen = parse_corpus()
    mdf = add_seasons(mdf)
    print(f"Over index values seen: {min(over_idx_seen)}..{max(over_idx_seen)} "
          f"(first ball of a match is key 0.1 -> 0-indexed; overs 16-20 = idx 15-19).")
    print(f"Duplicate match files across folders (counted once): {len(dupes)}"
          + (f", e.g. {dupes[:3]}" if dupes else ""))
    hundred = mdf[mdf.comp == "EXCLUDED_HUNDRED"]
    print(f"The Hundred matches found and excluded: {len(hundred)} "
          f"(folders: {hundred.folder.value_counts().to_dict()})")
    print("Matches in span by competition:", mdf[mdf.comp != "EXCLUDED_HUNDRED"].comp.value_counts().to_dict())

    df = df.merge(mdf[["match_id", "season", "reduced"]], on="match_id", how="left")
    df["death"] = df.over_idx.isin(DEATH_IDX)
    df["late"] = df.over_idx.isin(LATE_IDX)
    df["is_t20i"] = df.comp == "t20i"

    # Registry check: names attached to each ID, and other IDs sharing each name.
    name_to_ids = defaultdict(set)
    for pid, names in registry_names.items():
        for n in names:
            name_to_ids[n].add(pid)
    id_rows = []
    for player, pid in PLAYERS.items():
        names = sorted(registry_names.get(pid, set()))
        clash = sorted({o for n in names for o in name_to_ids[n] if o != pid})
        id_rows.append({"player": player, "cricsheet_id": pid, "names_in_files": ", ".join(names) or "NOT FOUND",
                        "other_ids_same_name": ", ".join(clash) or "none"})
    ids = pd.DataFrame(id_rows)
    print(ids.to_string(index=False))

    mine = df[df.bowler_id.isin(PLAYERS.values())].copy()
    mine["player"] = mine.bowler_id.map(ID_TO_PLAYER)
    comps = (mine.groupby(["player", "comp"]).agg(matches=("match_id", "nunique"),
                                                   teams=("bowling_team", lambda s: ", ".join(sorted(set(map(str, s))))))
             .reset_index())
    comps["season(s)"] = [", ".join(sorted(mine[(mine.player == r.player) & (mine.comp == r.comp)].season.unique()))
                          for r in comps.itertuples()]
    print(comps.to_string(index=False))

    # ---------------- Step 1 ----------------
    hr("STEP 1 — figures per player (T20Is / other T20s / combined)")
    split_rows = []
    for player in PLAYERS:
        p = mine[mine.player == player]
        for label, mask in (("T20Is", p.is_t20i), ("Other T20s", ~p.is_t20i), ("Combined", pd.Series(True, index=p.index))):
            sub = p[mask]
            f = figures(sub, sub[sub.death])
            split_rows.append({"player": player, "split": label, **f})
    s1 = pd.DataFrame(split_rows)
    print(s1.round(2).to_string(index=False))

    # ---------------- Step 2 ----------------
    hr("STEP 2 — benchmark: all bowlers' death economy in the same competition-seasons")
    death = df[df.death]
    cell = death.groupby(["comp", "season"]).agg(runs=("runs", "sum"), balls=("legal", "sum"))
    cell["econ"] = cell.runs / cell.balls * 6
    fm_ids = set(mdf.loc[(mdf.comp == "t20i") & mdf.teams.fillna("").apply(
        lambda t: set(t.split(" v ")) <= FULL_MEMBERS and len(t.split(" v ")) == 2), "match_id"])
    fm_cell = death[death.match_id.isin(fm_ids)].groupby(["comp", "season"]).agg(runs=("runs", "sum"), balls=("legal", "sum"))
    cell_fm = cell.copy()
    cell_fm.loc[fm_cell.index, "econ"] = fm_cell.runs / fm_cell.balls * 6  # only t20i cells change
    print("T20I death economy by year — all T20Is vs full-member v full-member only:")
    print(pd.concat([cell.loc["t20i"].econ.rename("all"), cell_fm.loc["t20i"].econ.rename("full_members")], axis=1).round(2).to_string())
    bench_rows = []
    for player in PLAYERS:
        pd_ = mine[(mine.player == player) & mine.death]
        for label, mask in (("T20Is", pd_.is_t20i), ("Other T20s", ~pd_.is_t20i), ("Combined", pd.Series(True, index=pd_.index))):
            sub = pd_[mask]
            w = sub.groupby(["comp", "season"]).legal.sum()
            w = w[w > 0]
            if w.empty:
                bench_rows.append({"player": player, "split": label, "benchmark": np.nan, "bench_ex_self": np.nan,
                                   "bench_fm": np.nan})
                continue
            c = cell.loc[w.index]
            bench = float((c.econ * w).sum() / w.sum())
            # Same thing with the player's own balls removed from each cell (leave-one-out check).
            own = sub.groupby(["comp", "season"]).agg(runs=("runs", "sum"), balls=("legal", "sum")).loc[w.index]
            ex = (c.runs - own.runs) / (c.balls - own.balls) * 6
            bench_rows.append({"player": player, "split": label, "benchmark": bench,
                               "bench_ex_self": float((ex * w).sum() / w.sum()),
                               "bench_fm": float((cell_fm.loc[w.index].econ * w).sum() / w.sum())})
    s2 = s1.merge(pd.DataFrame(bench_rows), on=["player", "split"])
    s2["vs_bench"] = s2.econ - s2.benchmark
    s2["vs_bench_ex_self"] = s2.econ - s2.bench_ex_self
    s2["vs_bench_fm"] = s2.econ - s2.bench_fm
    print(s2[["player", "split", "death_balls", "econ", "benchmark", "vs_bench", "bench_ex_self", "vs_bench_ex_self",
              "bench_fm", "vs_bench_fm"]]
          .round(2).to_string(index=False))

    # ---------------- Step 3 ----------------
    hr("STEP 3 — by competition")
    by_comp = []
    for (player, comp), g in mine.groupby(["player", "comp"]):
        dd = g[g.death]
        lb = int(dd.legal.sum())
        w = dd.groupby("season").legal.sum()
        w = w[w > 0]
        bench = float((cell.loc[[(comp, s) for s in w.index]].econ.values * w.values).sum() / w.sum()) if lb else np.nan
        by_comp.append({"player": player, "comp": COMP_LABELS.get(comp, comp), "seasons": ", ".join(sorted(g.season.unique())),
                        "death_balls": lb, "runs": int(dd.runs.sum()), "wkts": int(dd.wkts.sum()),
                        "econ": dd.runs.sum() / lb * 6 if lb else np.nan, "benchmark": bench,
                        "vs_bench": (dd.runs.sum() / lb * 6 - bench) if lb else np.nan,
                        "all_balls": int(g.legal.sum())})
    s3 = pd.DataFrame(by_comp).sort_values(["player", "death_balls"], ascending=[True, False])
    print(s3.round(2).to_string(index=False))

    # ---------------- Step 4 ----------------
    hr("STEP 4 — Ngidi, IPL 2026")
    ipl26 = df[(df.comp == "ipl") & (df.date.str[:4] == "2026")]
    print(f"IPL 2026 matches in data: {ipl26.match_id.nunique()} ({ipl26.date.min()}..{ipl26.date.max()})")
    s4 = []
    for label, col in (("Overs 16-20", "death"), ("Overs 17-20", "late")):
        ph = ipl26[ipl26[col]]
        g = ph.groupby("bowler_id").agg(bowler=("bowler", "first"), balls=("legal", "sum"), runs=("runs", "sum"),
                                        wkts=("wkts", "sum"),
                                        dots=("runs", lambda s: int(((ph.loc[s.index, "legal"] == 1) & (s == 0)).sum())))
        g["econ"] = g.runs / g.balls * 6
        g["dot_pct"] = g.dots / g.balls * 100
        q = g[g.balls >= IPL_MIN_BALLS].sort_values("econ")
        q["rank"] = np.arange(1, len(q) + 1)
        n = g.loc[PLAYERS["Lungi Ngidi"]] if PLAYERS["Lungi Ngidi"] in g.index else None
        rank = int(q.loc[PLAYERS["Lungi Ngidi"], "rank"]) if PLAYERS["Lungi Ngidi"] in q.index else None
        s4.append({"phase": label, "balls": int(n.balls) if n is not None else 0,
                   "runs": int(n.runs) if n is not None else 0, "wkts": int(n.wkts) if n is not None else 0,
                   "econ": float(n.econ) if n is not None else np.nan,
                   "dot_pct": float(n.dot_pct) if n is not None else np.nan,
                   "rank": f"{rank} of {len(q)}" if rank else f"unranked (<{IPL_MIN_BALLS} balls) — {len(q)} qualify",
                   "phase_avg_econ": float(ph.runs.sum() / ph.legal.sum() * 6),
                   "qual_median_econ": float(q.econ.median())})
        print(label, "— top 5 qualifiers:")
        print(q.head(5)[["bowler", "balls", "econ"]].round(2).to_string())
    s4 = pd.DataFrame(s4)
    print(s4.round(2).to_string(index=False))

    # Reduced-overs exposure (overs 16-20 of a shortened match aren't really "the death").
    red = mine[mine.death & mine.reduced].groupby("player").legal.sum()

    # ---------------- Markdown ----------------
    comb = s2[s2.split == "Combined"].copy()
    comb["flag"] = np.where(comb.death_balls < SMALL_SAMPLE, f"⚠ <{SMALL_SAMPLE} balls", "")
    lines = [
        f"# Q7 — death-overs (16-20) bowling, men's T20, {span_label}",
        "",
        "Source: this repo's raw Cricsheet YAML (`data/raw/t20/`), matched on registry ID. "
        "Runs conceded = off the bat + wides + no-ball extras (no byes/leg-byes). Wickets exclude run-outs "
        "and retirements. Dot = legal ball conceding 0 bowler runs (byes/leg-byes count as dots). "
        "Boundary % = 4s+6s off the bat (any delivery) per legal ball. The Hundred excluded.",
        "",
        "## Summary (all men's T20 combined)",
        "",
        "Benchmark = death economy of all bowlers in the same competition-seasons, weighted by the player's "
        "death balls in each; Δ = economy − benchmark (negative = better than par).",
        "",
        md_table(comb, ["player", "death_balls", "wkts", "econ", "benchmark", "vs_bench", "vs_bench_fm", "sr", "avg", "dot_pct", "bnd_pct", "death_share", "all_econ", "flag"],
                 ["Player", "Death balls", "Wkts", "Econ", "Benchmark", "Δ vs bench", "Δ (T20I bench full-members only)", "SR", "Avg", "Dot %", "Boundary %", "% of balls at death", "All-phase econ", "Sample"]),
        "",
        "## By split (T20Is / other T20s / combined)",
        "",
        md_table(s2, ["player", "split", "death_matches", "death_balls", "runs", "wkts", "econ", "sr", "avg", "dot_pct", "bnd_pct", "death_share", "all_econ", "benchmark", "vs_bench", "bench_fm", "vs_bench_fm"],
                 ["Player", "Split", "Matches (bowled at death)", "Death balls", "Runs", "Wkts", "Econ", "SR", "Avg", "Dot %", "Bnd %", "% at death", "All-phase econ", "Benchmark", "Δ", "Bench (T20I FM only)", "Δ (FM)"]),
        "",
        "## By competition",
        "",
        md_table(s3, ["player", "comp", "seasons", "death_balls", "runs", "wkts", "econ", "benchmark", "vs_bench", "all_balls"],
                 ["Player", "Competition", "Season(s)", "Death balls", "Runs", "Wkts", "Econ", "Benchmark", "Δ", "All balls"]),
        "",
        "## Ngidi — IPL 2026",
        "",
        md_table(s4, ["phase", "balls", "runs", "wkts", "econ", "dot_pct", "rank", "phase_avg_econ", "qual_median_econ"],
                 ["Phase", "Balls", "Runs", "Wkts", "Econ", "Dot %", f"Econ rank (≥{IPL_MIN_BALLS} balls)", "All-bowler econ", "Qualifier median"]),
        "",
        "## Registry IDs",
        "",
        md_table(ids, ["player", "cricsheet_id", "names_in_files", "other_ids_same_name"],
                 ["Player", "Cricsheet ID", "Name in files", "Other IDs with the same name"]),
        "",
        f"Death balls from rain-reduced matches (included above): {red.to_dict() if len(red) else 'none'}",
    ]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReduced-match death balls: {red.to_dict()}")
    print(f"Saved -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
