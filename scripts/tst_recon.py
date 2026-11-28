"""
Phase 0 of markdowns/win_predictor/test_match_win_predictor_plan.md: measures the men's Test
corpus before any code under src/ changes. Read-only apart from its own report and cache files.

Input:   data/raw/_staging/tests_male.zip, data/raw/_staging/mdms_male.zip (read in place, never
         extracted), data/processed/od_match_metadata.parquet, the Betfair BASIC archive.
Output:  outputs/research/tst_phase0_recon.md
Cache:   data/processed/research/tst_recon_*.parquet (--reuse skips the slow parsing and scan)

Usage:
    py scripts/tst_recon.py --zip data/raw/_staging/tests_male.zip
    py scripts/tst_recon.py --reuse
"""
import argparse
import bisect
import bz2
import json
import os
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGING = ROOT / "data/raw/_staging"
CACHE = ROOT / "data/processed/research"
REPORT = ROOT / "outputs/research/tst_phase0_recon.md"
BETFAIR_ARCHIVE = ROOT / "data/betting/betfair historical closing odds/BASIC"
BETFAIR_START = "2021-07-01"

# A retirement is not a dismissal the bowling side earned; everything else counts as a wicket.
NOT_A_WICKET = {"retired hurt", "retired not out"}
TEST_NATIONS = {"Afghanistan", "Australia", "Bangladesh", "England", "India", "Ireland",
                "New Zealand", "Pakistan", "South Africa", "Sri Lanka", "West Indies", "Zimbabwe"}
INT8_MAX = 127
SCHEDULED_OVERS_5_DAY = 450
CHANGEOVER_OVERS = 2
MIN_PRIOR_APPEARANCES = 5


# ------------------------------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------------------------------
_open_zip, _open_zip_path = None, None


def _zip(path):
    """One open ZipFile per worker process."""
    global _open_zip, _open_zip_path
    if _open_zip_path != path:
        _open_zip, _open_zip_path = zipfile.ZipFile(path), path
    return _open_zip


def _wicket_kinds(delivery):
    w = delivery.get("wicket") or delivery.get("wickets")
    if not w:
        return []
    w = w if isinstance(w, list) else [w]
    return [str(x.get("kind", "")) for x in w if isinstance(x, dict)]


def parse_match(task):
    """One YAML -> (match record, [innings records]). Top-level for Windows spawn."""
    zip_path, name = task
    try:
        match = yaml.load(_zip(zip_path).read(name), Loader=SafeLoader)
    except Exception as exc:
        return {"match_id": Path(name).stem, "parse_error": str(exc)[:200]}, []
    info = match.get("info") or {}
    outcome = info.get("outcome") or {}
    by = outcome.get("by") or {}
    toss = info.get("toss") or {}
    teams = info.get("teams") or [None, None]
    players = info.get("players") or {}
    event = info.get("event") or {}
    dates = [str(d) for d in info.get("dates") or []]
    rec = {
        "match_id": Path(name).stem, "parse_error": "",
        "match_type": str(info.get("match_type", "")), "gender": str(info.get("gender", "")),
        "date": dates[0] if dates else "", "last_date": dates[-1] if dates else "",
        "n_dates": len(dates), "balls_per_over": int(info.get("balls_per_over") or 0),
        "info_overs": str(info.get("overs", "")),
        "team_a": teams[0], "team_b": teams[1] if len(teams) > 1 else None,
        "players_a": "|".join(players.get(teams[0], [])) if teams[0] else "",
        "players_b": "|".join(players.get(teams[1], [])) if len(teams) > 1 and teams[1] else "",
        "venue": str(info.get("venue", "")), "city": str(info.get("city", "")),
        "event": str(event.get("name", "")) if isinstance(event, dict) else str(event),
        "competition": str(info.get("competition", "")),
        "neutral_venue": str(info.get("neutral_venue", "")),
        "winner": outcome.get("winner"), "result": str(outcome.get("result", "")),
        "method": str(outcome.get("method", "")),
        "by_innings": int(by.get("innings", 0) or 0), "by_runs": int(by.get("runs", 0) or 0),
        "by_wickets": int(by.get("wickets", 0) or 0),
        "toss_winner": toss.get("winner"), "toss_decision": str(toss.get("decision", "")),
        "info_keys": "|".join(sorted(info.keys())),
    }
    rows = []
    for idx, inn in enumerate(match.get("innings") or [], 1):
        label, body = next(iter(inn.items()))
        runs = bat_runs = legal = faced = wickets = retired = n = 0
        max_over, prev_key, key_out_of_order = -1, None, 0
        for d in body.get("deliveries") or []:
            for key, b in d.items():
                n += 1
                # YAML reads 12.10 as the float 12.1, so a 10th delivery in an over collides
                # with the 1st. Going backwards in file order is the visible symptom.
                k = float(key)
                if prev_key is not None and k <= prev_key:
                    key_out_of_order += 1
                prev_key = k
                max_over = max(max_over, int(str(key).split(".")[0]))
                r = b.get("runs") or {}
                runs += int(r.get("total", 0))
                bat_runs += int(r.get("batsman", r.get("batter", 0)))
                ex = b.get("extras") or {}
                wide, noball = "wides" in ex, "noballs" in ex
                legal += int(not wide and not noball)
                faced += int(not wide)
                kinds = _wicket_kinds(b)
                wickets += sum(k_ not in NOT_A_WICKET for k_ in kinds)
                retired += sum(k_ in NOT_A_WICKET for k_ in kinds)
        pen = body.get("penalty_runs") or {}
        target = body.get("target") or {}
        rows.append({
            "match_id": rec["match_id"], "innings": idx, "label": str(label),
            "team": body.get("team"), "deliveries": n, "legal_balls": legal, "balls_faced": faced,
            "runs": runs, "bat_runs": bat_runs, "wickets": wickets, "retired": retired,
            "max_over": max_over, "key_out_of_order": key_out_of_order,
            "penalty_pre": int(pen.get("pre", 0) or 0), "penalty_post": int(pen.get("post", 0) or 0),
            "declared": body.get("declared") in ("yes", True),
            "forfeited": body.get("forfeited") in ("yes", True),
            "absent_hurt": len(body.get("absent_hurt") or []),
            "target_runs": target.get("runs"), "has_target": bool(target),
        })
    return rec, rows


def load_archive(zip_path, tag, workers, reuse):
    m_path, i_path = CACHE / f"tst_recon_{tag}_matches.parquet", CACHE / f"tst_recon_{tag}_innings.parquet"
    if reuse and m_path.exists() and i_path.exists():
        return pd.read_parquet(m_path), pd.read_parquet(i_path)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".yaml")]
    print(f"Parsing {len(names)} {tag} YAMLs with {workers} workers...", flush=True)
    matches, innings = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (rec, rows) in enumerate(pool.map(parse_match, [(str(zip_path), n) for n in names], chunksize=8), 1):
            matches.append(rec)
            innings.extend(rows)
            if i % 250 == 0:
                print(f"  {i}/{len(names)}", flush=True)
    m, inn = pd.DataFrame(matches), pd.DataFrame(innings)
    m = m.sort_values(["date", "match_id"]).reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    m.to_parquet(m_path, index=False)
    inn.to_parquet(i_path, index=False)
    return m, inn


def scan_market(path):
    """First line of one Betfair market file -> 3-runner MATCH_ODDS record, else None."""
    try:
        with bz2.open(path, "rb") as f:
            line = f.readline()
        if b'"MATCH_ODDS"' not in line or b"The Draw" not in line:
            return None
        for mc in json.loads(line).get("mc", []):
            md = mc.get("marketDefinition")
            if md and md.get("marketType") == "MATCH_ODDS":
                names = [r.get("name", "") for r in md.get("runners", [])]
                if len(names) == 3 and "The Draw" in names:
                    sides = [n for n in names if n != "The Draw"]
                    return {"market_id": str(md.get("id") or Path(path).stem),
                            "event_id": str(md.get("eventId")), "event_name": md.get("eventName", ""),
                            "market_time": str(md.get("marketTime", ""))[:10],
                            "side_a": sides[0], "side_b": sides[1]}
    except Exception:
        return None
    return None


def load_markets(workers, reuse):
    path = CACHE / "tst_recon_markets.parquet"
    if reuse and path.exists():
        return pd.read_parquet(path)
    files = [str(p) for p in BETFAIR_ARCHIVE.rglob("*.bz2")]
    print(f"Scanning {len(files):,} Betfair market files...", flush=True)
    found = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(scan_market, files, chunksize=200), 1):
            if r:
                found.append(r)
            if i % 20000 == 0:
                print(f"  {i:,}/{len(files):,} ({len(found):,} three-runner)", flush=True)
    df = pd.DataFrame(found).drop_duplicates("market_id")
    df.to_parquet(path, index=False)
    return df


# ------------------------------------------------------------------------------------------
# Measurement helpers
# ------------------------------------------------------------------------------------------
def md_table(df, index=True):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    rule = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in d.itertuples(index=False, name=None)]
    return "\n".join([head, rule, *body])


def pct(n, d):
    return f"{100.0 * n / d:.1f}%" if d else "n/a"


def add_derived(m, inn):
    m = m.copy()
    m["year"] = m["date"].str[:4].astype(int)
    m["era"] = (m["year"] // 5 * 5).astype(str) + "-" + (m["year"] // 5 * 5 + 4).astype(str)
    m["result_class"] = np.select(
        [m["winner"].notna(), m["result"] == "draw", m["result"] == "tie", m["result"] == "no result"],
        ["win", "draw", "tie", "no_result"], "other")
    m["win_type"] = np.select(
        [m["by_innings"] > 0, m["by_runs"] > 0, m["by_wickets"] > 0], ["innings", "runs", "wickets"], "none")
    agg = inn.groupby("match_id").agg(n_innings=("innings", "max"), legal=("legal_balls", "sum"))
    m = m.merge(agg, left_on="match_id", right_index=True, how="left")
    m["overs_bowled"] = m["legal"] / 6.0
    m["proxy_elapsed"] = m["overs_bowled"] + CHANGEOVER_OVERS * (m["n_innings"] - 1).clip(lower=0)
    m["span_days"] = (pd.to_datetime(m["last_date"]) - pd.to_datetime(m["date"])).dt.days + 1
    teams = inn.pivot(index="match_id", columns="innings", values="team")
    for c in (1, 2, 3, 4):
        m[f"inn{c}_team"] = m["match_id"].map(teams[c]) if c in teams.columns else None
    m["is_follow_on"] = m["inn3_team"].notna() & (m["inn3_team"] == m["inn2_team"])
    return m


def section_corpus(m):
    per_year = m.groupby("year").size().rename("tests").to_frame().T
    teams = pd.concat([m["team_a"], m["team_b"]]).value_counts().rename("tests").to_frame()
    keys = Counter(k for s in m["info_keys"] for k in s.split("|"))
    out = [f"- Matches: **{len(m)}**; date range **{m['date'].min()} to {m['last_date'].max()}**",
           f"- `match_type`: {dict(m['match_type'].value_counts())}; gender: {dict(m['gender'].value_counts())}; "
           f"`balls_per_over`: {dict(m['balls_per_over'].value_counts())}",
           f"- Parse errors: {int((m['parse_error'] != '').sum())}",
           f"- `info` keys (matches carrying each): {dict(sorted(keys.items()))}", "",
           "**Tests per year**", "", md_table(per_year, index=False), "",
           "**Teams**", "", md_table(teams)]
    return "\n".join(out)


def section_outcomes(m):
    tab = pd.crosstab(m["era"], m["result_class"])
    tab["n"] = tab.sum(axis=1)
    tab["draw_rate"] = (100 * tab.get("draw", 0) / tab["n"]).round(1).astype(str) + "%"
    by_year = m.groupby("year")["result_class"].apply(lambda s: round(100 * (s == "draw").mean(), 1)).rename("draw %").to_frame().T
    wins = m[m["result_class"] == "win"]
    inn_margin = wins.loc[wins["win_type"] == "innings", "by_runs"]
    out = [f"- Results: {dict(m['result_class'].value_counts())}",
           f"- `method` values: {dict(m.loc[m['method'] != '', 'method'].value_counts())}",
           f"- Overall draw rate: **{pct((m['result_class'] == 'draw').sum(), len(m))}**", "",
           "**By era**", "", md_table(tab), "", "**Draw rate by year**", "", md_table(by_year, index=False), "",
           f"**Win types:** {dict(wins['win_type'].value_counts())} "
           f"(innings {pct((wins['win_type'] == 'innings').sum(), len(wins))}, "
           f"runs {pct((wins['win_type'] == 'runs').sum(), len(wins))}, "
           f"wickets {pct((wins['win_type'] == 'wickets').sum(), len(wins))})", "",
           f"**Innings-win margin (runs):** median {inn_margin.median():.0f}, "
           f"p90 {inn_margin.quantile(.9):.0f}, max {inn_margin.max():.0f}"]
    return "\n".join(out)


def section_encoding(m, inn):
    """The plan's stop conditions: does the data encode results the way Phase 2 assumes?"""
    decl = int(inn["declared"].sum())
    w = m[m["result_class"] == "win"].set_index("match_id")
    last = inn.sort_values("innings").groupby("match_id")["team"].last()
    bat_count = inn[~inn["forfeited"]].groupby(["match_id", "team"]).size()
    wk, rn, ix = w[w["win_type"] == "wickets"], w[w["win_type"] == "runs"], w[w["win_type"] == "innings"]
    bad_wk = int((last.reindex(wk.index) != wk["winner"]).sum())
    bad_rn = int((last.reindex(rn.index) == rn["winner"]).sum())
    bad_ix = sum(bat_count.get((mid, r["winner"]), 0) != 1 for mid, r in ix.iterrows())
    no_way = m[(m["result_class"] == "win") & (m["win_type"] == "none")]
    out = [f"- Draws encoded as `outcome.result: draw`: **{int((m['result'] == 'draw').sum())}** matches",
           f"- Innings wins encoded as `by: {{innings: 1, runs: N}}`: **{len(ix)}** matches",
           f"- Innings with the `declared` flag: **{decl}**",
           f"- Wins with no margin recorded: {len(no_way)} {no_way['method'].value_counts().to_dict() if len(no_way) else ''}",
           f"- Result consistency failures: wickets win but winner did not bat last **{bad_wk}**; "
           f"runs win but winner batted last **{bad_rn}**; innings win but winner batted other than once **{bad_ix}**"]
    return "\n".join(out)


def section_innings(m, inn):
    counts = m["n_innings"].value_counts().sort_index().rename("matches").to_frame()
    fo = m[m["is_follow_on"]]
    fo_win = int((fo["winner"] == fo["inn1_team"]).sum())
    fo_draw = int((fo["result_class"] == "draw").sum())
    fo_loss = int((fo["winner"] == fo["inn2_team"]).sum())
    tot = inn.assign(t=inn["runs"] + inn["penalty_pre"] + inn["penalty_post"]).pivot(index="match_id", columns="innings", values="t")
    first_lead = tot[1] - tot[2]
    fo_lead = first_lead.reindex(fo["match_id"])
    eligible = first_lead[first_lead >= 200]
    enforced = int(m.set_index("match_id")["is_follow_on"].reindex(eligible.index).sum())
    decl = inn.groupby("innings")["declared"].agg(["sum", "size"]).rename(columns={"sum": "declared", "size": "played"})
    decl["share"] = [pct(a, b) for a, b in zip(decl["declared"], decl["played"])]
    long = inn[inn["max_over"] > INT8_MAX]
    out = ["**Innings per match**", "", md_table(counts), "",
           f"- Follow-ons (innings 3 side = innings 2 side): **{len(fo)}** ({pct(len(fo), len(m))}). "
           f"Enforcing side won {fo_win}, drew {fo_draw}, lost {fo_loss}",
           f"- Smallest first-innings lead at a follow-on: **{fo_lead.min():.0f}**; follow-ons below 200: {int((fo_lead < 200).sum())}. "
           f"Leads of 200+ after two innings: {len(eligible)}, of which {enforced} enforced ({pct(enforced, len(eligible))})",
           f"- Forfeited innings: **{int(inn['forfeited'].sum())}**",
           f"- Innings with `absent_hurt`: {int((inn['absent_hurt'] > 0).sum())}",
           f"- Penalty runs: {int((inn['penalty_pre'] + inn['penalty_post'] > 0).sum())} innings, "
           f"{int((inn['penalty_pre'] + inn['penalty_post']).sum())} runs",
           f"- Retirements (hurt / not out): {int(inn['retired'].sum())} across {int((inn['retired'] > 0).sum())} innings", "",
           "**Declarations by innings number**", "", md_table(decl), "",
           "**Innings length**", "",
           f"- Longest innings: **{int(inn['max_over'].max()) + 1} overs**",
           f"- Innings reaching an over index above {INT8_MAX} (would overflow `int8` in load_data.py): "
           f"**{len(long)}** innings in **{long['match_id'].nunique()}** matches",
           f"- Innings with delivery keys out of file order (the YAML `12.10` -> `12.1` float collision): "
           f"**{int((inn['key_out_of_order'] > 0).sum())}** innings, {int(inn['key_out_of_order'].sum())} deliveries"]
    return "\n".join(out)


def section_time(m):
    played = m[m["n_innings"] > 0]
    draws, dec = played[played["result_class"] == "draw"], played[played["result_class"] == "win"]
    bins = [0, 200, 300, 350, 400, 430, 450, 470, 10000]
    labels = ["<200", "200-300", "300-350", "350-400", "400-430", "430-450", "450-470", "470+"]
    tab = pd.DataFrame({
        "drawn Tests": pd.cut(draws["overs_bowled"], bins, labels=labels, right=False).value_counts().sort_index(),
        "decisive Tests": pd.cut(dec["overs_bowled"], bins, labels=labels, right=False).value_counts().sort_index()})
    tab.index.name = "overs bowled"
    dates = pd.crosstab(played["n_dates"], played["result_class"])
    rest = played[played["span_days"] > played["n_dates"]]
    cand = draws[draws["n_dates"] < 5][["date", "team_a", "team_b", "venue", "n_dates", "overs_bowled"]].copy()
    cand["overs_bowled"] = cand["overs_bowled"].round(1)
    six = played[played["n_dates"] > 5][["date", "team_a", "team_b", "n_dates"]]
    over = played[played["proxy_elapsed"] > SCHEDULED_OVERS_5_DAY]
    ceiling = draws.groupby("n_innings")["overs_bowled"].agg(drawn="size", max_overs="max", p90=lambda v: v.quantile(.9)).round(1)
    out = [f"- Overs bowled, drawn Tests: median **{draws['overs_bowled'].median():.0f}**, mean {draws['overs_bowled'].mean():.0f}",
           f"- Overs bowled, decisive Tests: median **{dec['overs_bowled'].median():.0f}**, mean {dec['overs_bowled'].mean():.0f}",
           f"- Drawn Tests under 300 overs (heavy time loss): **{int((draws['overs_bowled'] < 300).sum())} of {len(draws)} "
           f"({pct((draws['overs_bowled'] < 300).sum(), len(draws))})**",
           f"- Drawn Tests under 400 overs (material time loss): **{int((draws['overs_bowled'] < 400).sum())} of {len(draws)} "
           f"({pct((draws['overs_bowled'] < 400).sum(), len(draws))})**",
           f"- Tests whose overs + changeovers pass the {SCHEDULED_OVERS_5_DAY}-over schedule (the proxy would clip at zero): "
           f"**{len(over)}** ({pct(len(over), len(played))})", "",
           f"- Most overs in any Test: **{played['overs_bowled'].max():.1f}**", "",
           md_table(tab), "", "**Drawn Tests: overs ceiling by innings played** (each change of innings should cost up to 2 overs)", "",
           md_table(ceiling), "", "**`len(info.dates)` by result**", "", md_table(dates), "",
           f"- Tests with a gap in `dates` (rest day): {len(rest)}",
           f"- Tests with more than 5 dates: {len(six)}", "", ]
    if len(six):
        out += [md_table(six, index=False), ""]
    out += [f"**Draws listed on fewer than 5 dates ({len(cand)}):** either a scheduled 4-day Test, or Cricsheet omits "
            "fully washed-out days.", "", md_table(cand, index=False)]
    return "\n".join(out)


def section_scoring(m, inn):
    x = inn[~inn["forfeited"]].merge(m[["match_id", "era"]], on="match_id")
    def rates(g):
        return pd.Series({"n": len(g), "runs/legal ball": round(g["runs"].sum() / g["legal_balls"].sum(), 4),
                          "bat runs/ball faced": round(g["bat_runs"].sum() / g["balls_faced"].sum(), 4),
                          "wickets/legal ball": round(g["wickets"].sum() / g["legal_balls"].sum(), 4),
                          "runs/wicket": round(g["runs"].sum() / max(g["wickets"].sum(), 1), 1),
                          "mean total": round((g["runs"] + g["penalty_pre"] + g["penalty_post"]).mean(), 1)})
    total = x.assign(t=x["runs"] + x["penalty_pre"] + x["penalty_post"])
    first = total[total["innings"] == 1]
    full = first[(first["wickets"] >= 9) | first["declared"]]
    by_inn = x.groupby("innings")[x.columns.tolist()].apply(rates)
    by_era = x.groupby("era")[x.columns.tolist()].apply(rates)
    fourth = inn[inn["innings"] == 4]
    target_check = ""
    if fourth["has_target"].any():
        target_check = f" ({int(fourth['has_target'].sum())} of {len(fourth)} fourth innings)"
    out = [f"- Corpus runs per legal ball: **{x['runs'].sum() / x['legal_balls'].sum():.4f}**; batter runs per ball faced: "
           f"**{x['bat_runs'].sum() / x['balls_faced'].sum():.4f}**",
           f"- **Batter runs per legal ball: {x['bat_runs'].sum() / x['legal_balls'].sum():.4f}** "
           "(PlayerEloEngine's definition: `runs_off_bat` over legal deliveries, so this is `avg_runs_per_ball`)",
           f"- Wickets per legal ball: **{x['wickets'].sum() / x['legal_balls'].sum():.4f}**",
           f"- First-innings total, all: mean **{first['t'].mean():.2f}**, SD **{first['t'].std():.2f}** (n={len(first)})",
           f"- First-innings total, completed (all out or declared): mean {full['t'].mean():.2f}, SD {full['t'].std():.2f} (n={len(full)})",
           f"- Fourth innings carrying a `target` field: {'yes' if target_check else 'none'}{target_check}", "",
           "**By innings number**", "", md_table(by_inn), "", "**By era**", "", md_table(by_era)]
    return "\n".join(out)


def section_home(m):
    from src.features.elo_engine import EloEngine
    engine = EloEngine(format_type="t20")
    x = m[m["result_class"].isin(["win", "draw"])].copy()
    x["country"] = [engine.get_country_from_location(v, c) for v, c in zip(x["venue"], x["city"])]
    x["home"] = [engine.detect_home_team(v, c, a, b, "t20s") for v, c, a, b in
                 zip(x["venue"], x["city"], x["team_a"], x["team_b"])]
    long = pd.concat([m[["venue", "team_a"]].set_axis(["venue", "t"], axis=1), m[["venue", "team_b"]].set_axis(["venue", "t"], axis=1)])
    # Host = the side strictly most frequent at the venue. A tie (typically a one-off Test) says
    # nothing, so it falls back to the engine's answer rather than breaking the tie by name.
    counts = long.groupby(["venue", "t"]).size().sort_values(ascending=False)
    strict = {}
    for venue, g in counts.groupby(level="venue", sort=False):
        v = g.to_numpy()
        if len(v) == 1 or v[0] > v[1]:
            strict[venue] = g.index[0][1]
    x["host"] = x["venue"].map(strict)
    x["host"] = x["host"].where(x["host"].notna(), x["home"])
    x["host_plays"] = (x["host"] == x["team_a"]) | (x["host"] == x["team_b"])
    # Pakistan's UAE Tests are only partly flagged neutral by Cricsheet (2017-18 are not).
    x["is_neutral"] = (x["neutral_venue"] != "") | (x["country"] == "United Arab Emirates")
    wrong = x[x["home"].notna() & x["host"].notna() & (x["home"] != x["host"]) & ~x["is_neutral"]]
    false_country = x[x["country"].notna() & x["home"].isna() & x["host_plays"] & ~x["is_neutral"]]
    no_host = x[~x["host_plays"] & ~x["is_neutral"]]
    host = x[x["host_plays"] & ~x["is_neutral"]].copy()
    hw, hd = int((host["winner"] == host["host"]).sum()), int((host["result_class"] == "draw").sum())
    ha = len(host) - hw - hd
    adopted = x[x["is_neutral"] & ((x["team_a"] == "Pakistan") | (x["team_b"] == "Pakistan"))]
    aw, ad = int((adopted["winner"] == "Pakistan").sum()), int((adopted["result_class"] == "draw").sum())
    has_home = x[x["home"].notna()]
    h, d = int((has_home["winner"] == has_home["home"]).sum()), int((has_home["result_class"] == "draw").sum())
    a = len(has_home) - h - d
    missing = x[x["country"].isna()].groupby("venue").size().sort_values(ascending=False)
    neither = x[x["country"].notna() & x["home"].isna()].groupby("country").size().sort_values(ascending=False)
    era = has_home.groupby("era").apply(lambda g: pd.Series({
        "n": len(g), "home win": pct((g["winner"] == g["home"]).sum(), len(g)),
        "draw": pct((g["result_class"] == "draw").sum(), len(g)),
        "away win": pct(((g["winner"] != g["home"]) & (g["result_class"] == "win")).sum(), len(g))}), include_groups=False)
    out = [f"- Venue mapped to a country by `EloEngine.get_country_from_location`: **{int(x['country'].notna().sum())} of {len(x)}** "
           f"({pct(x['country'].notna().sum(), len(x))})",
           f"- Home side identified: **{len(has_home)} of {len(x)}** ({pct(len(has_home), len(x))})",
           f"- With a home side: home win **{pct(h, len(has_home))}**, draw **{pct(d, len(has_home))}**, away win **{pct(a, len(has_home))}**", "",
           "**Corrected estimate** (host = the side strictly most frequent at the venue, else the engine's answer; neutral and UAE Tests removed):",
           f"- {len(host)} Tests: home win **{pct(hw, len(host))}**, draw **{pct(hd, len(host))}**, away win **{pct(ha, len(host))}**",
           f"- Pakistan at neutral / UAE venues ({len(adopted)} Tests): won {pct(aw, len(adopted))}, drew {pct(ad, len(adopted))}, lost {pct(len(adopted) - aw - ad, len(adopted))}",
           f"- Neutral or UAE Tests: {int(x['is_neutral'].sum())}; no host resolvable (WTC Finals and unmapped one-offs): {len(no_host)}",
           f"- Engine assigns the **wrong** home side: **{len(wrong)}** Tests"
           + (": " + "; ".join(f"{r.date} {r.team_a} v {r.team_b} at {r.venue} -> {r.home}" for r in wrong.head(10).itertuples()) if len(wrong) else ""),
           f"- Engine finds the **wrong country**, so a real host is missed: **{len(false_country)}** Tests"
           + (": " + "; ".join(f"{r.date} {r.team_a} v {r.team_b} at {r.venue} -> {r.country}" for r in false_country.head(12).itertuples()) if len(false_country) else ""),
           f"- Real hosts the engine misses because the venue is unmapped: **{int((x['country'].isna() & x['host_plays']).sum())}** Tests "
           f"(Sri Lanka: {int((x['country'].isna() & (x['host'] == 'Sri Lanka')).sum())})", "",
           "As mapped today:", "", md_table(era), "", f"**Unmapped venues ({len(missing)}):** " + ", ".join(f"{k} ({v})" for k, v in missing.head(25).items()), "",
           "**Country found but neither side matched it** (neutral, or a name mismatch such as Caribbean islands vs West Indies): "
           + ", ".join(f"{k} ({v})" for k, v in neither.items())]
    return "\n".join(out)


def _appearances(frame, cols, date_col="date"):
    seen = {}
    for date, *lists in frame[[date_col, *cols]].itertuples(index=False, name=None):
        for s in lists:
            for p in str(s or "").replace(",", "|").split("|"):
                if p:
                    seen.setdefault(p, []).append(str(date))
    return {p: sorted(d) for p, d in seen.items()}


def section_overlap(m, mdm):
    od = pd.read_parquet(ROOT / "data/processed/od_match_metadata.parquet")
    od = od[od["gender"] == "male"]
    odi = od[od["competition"] == "odis"]
    test_apps = _appearances(m, ["players_a", "players_b"])
    sources = {"ODI": _appearances(odi, ["team_1_players", "team_2_players"]),
               "any one-day (`od` corpus)": _appearances(od, ["team_1_players", "team_2_players"]),
               "multi-day (MDM)": _appearances(mdm, ["players_a", "players_b"])}
    # Anyone in the first two years of the corpus may have debuted before it began.
    burn_in = str(int(m["date"].min()[:4]) + 2) + m["date"].min()[4:]
    debuts = {p: d[0] for p, d in test_apps.items() if d[0] >= burn_in}
    rows = []
    for since in (burn_in, "2016-01-01", "2021-01-01"):
        sub = {p: d for p, d in debuts.items() if d >= since}
        row = {"debuts since": since, "debutants": len(sub)}
        for name, src in sources.items():
            n = sum(bisect.bisect_left(src.get(p, []), d) >= MIN_PRIOR_APPEARANCES for p, d in sub.items())
            row[f"{MIN_PRIOR_APPEARANCES}+ prior {name}"] = pct(n, len(sub))
        either = sum(any(bisect.bisect_left(s.get(p, []), d) >= MIN_PRIOR_APPEARANCES for s in sources.values()) for p, d in sub.items())
        row["any source"] = pct(either, len(sub))
        rows.append(row)
    return (f"- Players in the Test corpus: {len(test_apps)}; debuts after the two-year burn-in ({burn_in}): {len(debuts)}\n"
            "- Players are matched on Cricsheet's name string across archives.\n\n" + md_table(pd.DataFrame(rows), index=False))


def section_mdm(mdm, inn):
    x = add_derived(mdm, inn)
    comp = x["competition"].where(x["competition"] != "", "(no competition)").rename("competition")
    tab = x.groupby(comp).agg(matches=("match_id", "size"), first=("date", "min"), last=("date", "max"),
                              draw=("result_class", lambda s: pct((s == "draw").sum(), len(s))),
                              median_overs=("overs_bowled", lambda s: round(s.median())),
                              max_dates=("n_dates", "max")).sort_values("matches", ascending=False).head(15)
    tab.index.name = "competition"
    return "\n".join([f"- Matches: **{len(x)}**; date range {x['date'].min()} to {x['last_date'].max()}; gender {dict(x['gender'].value_counts())}",
                      f"- Results: {dict(x['result_class'].value_counts())}; draw rate **{pct((x['result_class'] == 'draw').sum(), len(x))}** "
                      f"(Tests: see section 2)",
                      f"- `len(dates)`: {dict(x['n_dates'].value_counts().sort_index())}", "", md_table(tab)])


def section_markets(markets, m):
    if markets.empty:
        return "No three-runner markets found."
    mk = markets.copy()
    mk["is_test_nations"] = mk["side_a"].isin(TEST_NATIONS) & mk["side_b"].isin(TEST_NATIONS)
    nat = mk[mk["is_test_nations"]].drop_duplicates(["event_id"]).copy()
    window = m[m["date"] >= BETFAIR_START].copy()
    by_pair = {}
    for row in window.itertuples():
        by_pair.setdefault(frozenset((row.team_a, row.team_b)), []).append(row)
    linked_ids, mk_linked = set(), []
    for row in nat.itertuples():
        hit = None
        for t in by_pair.get(frozenset((row.side_a, row.side_b)), []):
            if abs((pd.Timestamp(row.market_time) - pd.Timestamp(t.date)).days) <= 1:
                hit = t.match_id
                break
        mk_linked.append(hit)
        if hit:
            linked_ids.add(hit)
    nat["linked"] = mk_linked
    unlinked = nat[nat["linked"].isna()]
    years = pd.DataFrame({"Cricsheet Tests": window.groupby(window["date"].str[:4]).size(),
                          "linked to a market": window[window["match_id"].isin(linked_ids)].groupby(window["date"].str[:4]).size()}).fillna(0).astype(int)
    years.index.name = "year"
    out = [f"- Three-runner `MATCH_ODDS` markets in the archive: **{len(mk):,}** across {mk['event_id'].nunique():,} events",
           f"- Both sides a full-member nation: **{int(mk['is_test_nations'].sum()):,}** markets, **{len(nat)}** events "
           f"(the rest are domestic first-class, mostly county)",
           f"- Cricsheet Tests since {BETFAIR_START}: **{len(window)}**; linked to a market on teams + date within 1 day: "
           f"**{len(linked_ids)}** ({pct(len(linked_ids), len(window))})", "", md_table(years), "",
           f"**National-side events with no Cricsheet Test ({len(unlinked)}):** "
           + ", ".join(f"{r.event_name} {r.market_time}" for r in unlinked.head(15).itertuples())]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(STAGING / "tests_male.zip"))
    ap.add_argument("--mdm-zip", default=str(STAGING / "mdms_male.zip"))
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--reuse", action="store_true", help="use cached parses and market scan")
    ap.add_argument("--skip-markets", action="store_true")
    args = ap.parse_args()

    tests_m, tests_i = load_archive(args.zip, "tests", args.workers, args.reuse)
    mdm_m, mdm_i = load_archive(args.mdm_zip, "mdms", args.workers, args.reuse)
    markets = pd.DataFrame() if args.skip_markets else load_markets(args.workers, args.reuse)
    m = add_derived(tests_m, tests_i)

    sections = [("1. Corpus", section_corpus(m)), ("2. Outcomes", section_outcomes(m)),
                ("3. Encoding checks (plan stop conditions)", section_encoding(m, tests_i)),
                ("4. Innings structure", section_innings(m, tests_i)), ("5. Time used", section_time(m)),
                ("6. Scoring", section_scoring(m, tests_i)), ("7. Home advantage", section_home(m)),
                ("8. Multi-day (MDM) archive", section_mdm(mdm_m, mdm_i)),
                ("9. Player overlap for debutants", section_overlap(m, mdm_m))]
    if not args.skip_markets:
        sections.append(("10. Betfair Test markets", section_markets(markets, m)))
    text = "# Test Match Phase 0 — Corpus Reconnaissance\n\n" \
           "Generated by `scripts/tst_recon.py` for `markdowns/win_predictor/test_match_win_predictor_plan.md`.\n\n" \
           + "\n\n".join(f"## {t}\n\n{b}" for t, b in sections) + "\n"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
