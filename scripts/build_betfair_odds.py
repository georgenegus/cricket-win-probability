"""
Index the Betfair historical (BASIC) archive and link it to Cricsheet matches.

    py scripts/build_betfair_odds.py              # full rebuild (~232k files; parallel)
    py scripts/build_betfair_odds.py --link-only  # re-run only the Cricsheet linking

Input:  data/betting/betfair historical closing odds/BASIC/<yyyy>/<Mon>/<d>/<event>/<market>.bz2
        (one file per market; each line is a stream message with "pt" (ms) and last-traded
        prices "ltp" per runner, from market creation through in-play to settlement).
Output: data/processed/betfair_odds.db (SQLite)
    markets  one row per 2-runner MATCH_ODDS market: event, scheduled start, runners,
             in-play time, settlement time, winner, tick count
    ticks    every last-traded-price update: (market_id, ts ms, runner 0/1, ltp, inplay)
    links    Cricsheet match -> market: (format, match_id, market_id, team_1_runner) where
             team_1_runner is the runner index (0/1) that is Cricsheet's team_1

Linking: same scheduled date (+-1 day for time zones), both runner names resolving to the
match's two teams (odds_recorder.best_team_match, which also refuses A / Lions sides), and
matching gender (Betfair suffixes every women's runner " W").
"""
import argparse
import bz2
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "data/betting/betfair historical closing odds/BASIC"
DB_PATH = ROOT / "data/processed/betfair_odds.db"
FORMATS = ("t20", "od", "hnd", "t20w", "odw", "hndw")
# Each runner name must match its team at least this well (odds_recorder.name_similarity:
# 1.0 exact, >=0.85 substring e.g. "Sydney Thunder W" / "Sydney Thunder").
MIN_LINK_SIMILARITY = 0.85
ARCHIVE_START = "2021-07-01"  # first month of the BASIC archive; earlier matches can't link

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    market_id TEXT PRIMARY KEY, event_id TEXT, event_name TEXT, market_time TEXT, open_date TEXT,
    country TEXT, runner_a_id INTEGER, runner_a TEXT, runner_b_id INTEGER, runner_b TEXT,
    first_ts INTEGER, inplay_ts INTEGER, last_ts INTEGER, winner INTEGER, status TEXT,
    n_ticks INTEGER, path TEXT
);
CREATE TABLE IF NOT EXISTS ticks (market_id TEXT, ts INTEGER, runner INTEGER, ltp REAL, inplay INTEGER);
CREATE TABLE IF NOT EXISTS links (
    format TEXT, match_id TEXT, market_id TEXT, team_1_runner INTEGER, match_date TEXT,
    PRIMARY KEY (format, match_id)
);
"""


def parse_market(path):
    """One market file -> dict (2-runner MATCH_ODDS only) or None."""
    try:
        raw = bz2.decompress(Path(path).read_bytes())
    except Exception:
        return None
    first_line = raw.split(b"\n", 1)[0]
    if b'"marketType":"MATCH_ODDS"' not in first_line:
        return None
    md, inplay_ts, runner_idx, ticks = None, None, None, []
    first_ts = last_ts = None
    for line in raw.splitlines():
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        pt = msg.get("pt")
        first_ts = pt if first_ts is None else first_ts
        last_ts = pt
        for mc in msg.get("mc", []):
            d = mc.get("marketDefinition")
            if d:
                md = d
                if runner_idx is None:
                    rs = d.get("runners", [])
                    if len(rs) != 2:
                        return None
                    runner_idx = {rs[0]["id"]: 0, rs[1]["id"]: 1}
                if d.get("inPlay") and inplay_ts is None:
                    inplay_ts = pt
            for rc in mc.get("rc", []):
                if "ltp" in rc and rc.get("id") in (runner_idx or {}):
                    ticks.append((pt, runner_idx[rc["id"]], float(rc["ltp"]), 1 if inplay_ts else 0))
    if not md or runner_idx is None or md.get("marketType") != "MATCH_ODDS":
        return None
    rs = md.get("runners", [])
    winner = next((i for i, r in enumerate(rs) if r.get("status") == "WINNER"), None)
    return {
        "market_id": str(md.get("id") or Path(path).stem), "event_id": str(md.get("eventId")),
        "event_name": md.get("eventName", ""), "market_time": md.get("marketTime"),
        "open_date": md.get("openDate"), "country": md.get("countryCode"),
        "runner_a_id": rs[0]["id"], "runner_a": rs[0].get("name", ""),
        "runner_b_id": rs[1]["id"], "runner_b": rs[1].get("name", ""),
        "first_ts": first_ts, "inplay_ts": inplay_ts, "last_ts": last_ts, "winner": winner,
        "status": md.get("status"), "ticks": ticks, "path": str(path),
    }


def build(workers):
    files = [str(p) for p in ARCHIVE.rglob("*.bz2")]
    print(f"{len(files):,} market files; parsing with {workers} workers...", flush=True)
    tmp = DB_PATH.with_suffix(".building.db")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    n_markets = n_ticks = 0
    t0 = time.time()
    with Pool(workers) as pool:
        for i, m in enumerate(pool.imap_unordered(parse_market, files, chunksize=64), 1):
            if m:
                mid = m["market_id"]
                # Duplicate market ids (same market in two folders): keep the first seen.
                if con.execute("SELECT 1 FROM markets WHERE market_id=?", (mid,)).fetchone():
                    continue
                con.execute("INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    mid, m["event_id"], m["event_name"], m["market_time"], m["open_date"], m["country"],
                    m["runner_a_id"], m["runner_a"], m["runner_b_id"], m["runner_b"],
                    m["first_ts"], m["inplay_ts"], m["last_ts"], m["winner"], m["status"],
                    len(m["ticks"]), os.path.relpath(m["path"], ROOT)))
                con.executemany("INSERT INTO ticks VALUES (?,?,?,?,?)", [(mid, *t) for t in m["ticks"]])
                n_markets += 1
                n_ticks += len(m["ticks"])
            if i % 20000 == 0:
                con.commit()
                print(f"  {i:,}/{len(files):,} files, {n_markets:,} match-odds markets, {n_ticks:,} ticks "
                      f"({time.time() - t0:.0f}s)", flush=True)
    con.commit()
    print("Indexing ticks...", flush=True)
    con.execute("CREATE INDEX ix_ticks_market_ts ON ticks (market_id, ts)")
    con.execute("CREATE INDEX ix_markets_time ON markets (market_time)")
    con.commit()
    con.close()
    os.replace(tmp, DB_PATH)
    print(f"Built {DB_PATH}: {n_markets:,} markets, {n_ticks:,} ticks in {time.time() - t0:.0f}s", flush=True)


import re  # noqa: E402

# Betfair writes women's sides as "Sydney Thunder W", "Australia Women", "... (W)", and until
# 2024 WBBL sides as "Sydney Sixers WBBL" (WCPL included in case it did the same).
_WOMEN_SUFFIX = re.compile(r"\s+(w|women|\(w\)|wbbl|wcpl)$", re.IGNORECASE)
# Betfair short names that Cricsheet spells out in full (checked against unlinked fixtures).
_ALIASES = {"rc bangalore": "Royal Challengers Bangalore", "rc bengaluru": "Royal Challengers Bengaluru"}


def _women_runner(name):
    return bool(_WOMEN_SUFFIX.search(str(name or "").strip()))


def _canonical(name):
    """Runner name with the women's suffix removed and known short names expanded."""
    base = _WOMEN_SUFFIX.sub("", str(name or "").strip())
    return _ALIASES.get(base.lower(), base)


def link():
    import pandas as pd

    from src.betting.eligibility import classify_cricsheet_eligibility
    from src.betting.odds_recorder import best_team_match, name_similarity
    from src.data_processing.format_spec import spec

    con = sqlite3.connect(DB_PATH)
    markets = con.execute("SELECT market_id, event_name, market_time, runner_a, runner_b, n_ticks FROM markets").fetchall()
    by_date = defaultdict(list)
    for m in markets:
        if m[2]:
            by_date[m[2][:10]].append(m)
    winners = dict(con.execute("SELECT market_id, winner FROM markets").fetchall())
    con.execute("DELETE FROM links")
    report, dropped = [], {}
    for fmt in FORMATS:
        women = spec(fmt)["gender"] == "female"
        meta = pd.read_parquet(ROOT / f"data/processed/{fmt}_match_metadata.parquet",
                               columns=["match_id", "date", "competition", "team_1", "team_2", "winner"])
        meta = meta[meta["date"].astype(str) >= ARCHIVE_START]
        rows = []
        for r in meta.itertuples(index=False):
            d = date.fromisoformat(str(r.date)[:10])
            teams = {str(r.team_1), str(r.team_2)}
            best = None
            for delta in (0, -1, 1):
                for m in by_date.get((d + timedelta(days=delta)).isoformat(), []):
                    mid, ev, mt, ra, rb, n = m
                    if _women_runner(ra) != women or _women_runner(rb) != women:
                        continue
                    ra, rb = _canonical(ra), _canonical(rb)
                    ta, tb = best_team_match(ra, teams), best_team_match(rb, teams)
                    if not ta or not tb or ta == tb:
                        continue
                    # Fuzzy matching against just these two teams accepts near-miss names of
                    # OTHER sides playing that day ("Worcestershire" ~ "Gloucestershire",
                    # "Lancashire" ~ "Hampshire": 2022-07-01). So score how well BOTH names
                    # match, require each to be strong, and prefer the best-named market;
                    # trade count only breaks ties.
                    score = min(name_similarity(ra, ta), name_similarity(rb, tb))
                    if score < MIN_LINK_SIMILARITY:
                        continue
                    cand = (delta != 0, -round(score, 3), -n, mid, 0 if ta == str(r.team_1) else 1)
                    best = min(best, cand) if best else cand
                if best and not best[0]:
                    break
            eligible = classify_cricsheet_eligibility(fmt, str(r.competition), [str(r.team_1), str(r.team_2)]) is not None
            if best:
                # Safety net: a link whose settled Betfair winner contradicts Cricsheet's winner
                # is the wrong market (e.g. a women's side Betfair didn't suffix " W"). Drop it.
                bf_win = winners.get(best[3])
                cs_win = str(r.winner) if r.winner is not None and str(r.winner) not in ("None", "nan", "") else None
                if bf_win in (0, 1) and cs_win:
                    linked_winner = str(r.team_1) if bf_win == best[4] else str(r.team_2)
                    if linked_winner != cs_win:
                        dropped[fmt] = dropped.get(fmt, 0) + 1
                        best = None
            if best:
                rows.append((fmt, str(r.match_id), best[3], best[4], str(r.date)[:10]))
            report.append((fmt, str(r.date)[:4], eligible, best is not None))
        con.executemany("INSERT OR REPLACE INTO links VALUES (?,?,?,?,?)", rows)
    con.commit()
    con.close()
    rep = pd.DataFrame(report, columns=["fmt", "year", "eligible", "linked"])
    out = rep.groupby(["fmt", "eligible"]).agg(matches=("linked", "size"), linked=("linked", "sum"))
    out["rate"] = (out["linked"] / out["matches"]).round(3)
    print(f"Cricsheet matches since {ARCHIVE_START} linked to a Betfair match-odds market:")
    print(out.to_string())
    print(f"Links dropped because Betfair's winner contradicted Cricsheet's: {dropped or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link-only", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    args = ap.parse_args()
    if not args.link_only:
        build(args.workers)
    link()


if __name__ == "__main__":
    main()
