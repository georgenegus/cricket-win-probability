"""
Index the Betfair BASIC archive's THREE-runner Test markets (two sides + "The Draw") and link them
to Cricsheet Tests (test_match_win_predictor_plan.md, Phase 9).

    py scripts/build_betfair_odds_tst.py             # scan, link, parse linked markets (~232k files scanned)
    py scripts/build_betfair_odds_tst.py --link-only # re-run linking and parsing from the saved scan

Research only. betfair_odds.db (2-runner markets) and every consumer of it are untouched, and the
live scanner's Test and 3-runner exclusions (format_spec.classify_betfair_market) stay as they are.

Output: data/processed/betfair_odds_tst.db
    markets  one row per linked three-runner MATCH_ODDS market
    ticks    every last-traded-price update: (market_id, ts ms, runner 0/1/2, ltp, inplay)
    status   every market-status change: (market_id, ts ms, status, inplay). A Test market flips
             in-play at the start of each day's play and back at stumps, so these are the day boundaries.
    links    Cricsheet Test -> market: runner index of team_1, team_2 and the draw

Only markets whose `marketType` is MATCH_ODDS and that have a runner called "The Draw" are kept
(a TO_WIN_THE_TOSS market for the same event also has three runners and must not be mistaken for it).
Linking: market start date within one day of the Test's first date, both runner names resolving to
the Test's two teams (odds_recorder.best_team_match, which refuses A / Lions sides).
"""
import argparse
import bz2
import json
import os
import sqlite3
import sys
import time
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "data/betting/betfair historical closing odds/BASIC"
DB_PATH = ROOT / "data/processed/betfair_odds_tst.db"
SCAN_PATH = ROOT / "data/processed/research/tst_betfair_scan.parquet"
ARCHIVE_START = "2021-07-01"
MIN_LINK_SIMILARITY = 0.85
DRAW = "The Draw"

SCHEMA = """
CREATE TABLE markets (
    market_id TEXT PRIMARY KEY, event_id TEXT, event_name TEXT, market_time TEXT,
    runner_0 TEXT, runner_1 TEXT, runner_2 TEXT, draw_runner INTEGER,
    first_ts INTEGER, first_inplay_ts INTEGER, last_ts INTEGER, winner INTEGER, status TEXT, n_ticks INTEGER, path TEXT
);
CREATE TABLE ticks (market_id TEXT, ts INTEGER, runner INTEGER, ltp REAL, inplay INTEGER);
CREATE TABLE status (market_id TEXT, ts INTEGER, status TEXT, inplay INTEGER);
CREATE TABLE links (
    match_id TEXT PRIMARY KEY, market_id TEXT, team_1_runner INTEGER, team_2_runner INTEGER, draw_runner INTEGER, match_date TEXT
);
"""


def scan_market(path):
    """First line of one market file -> metadata when it is a three-runner Match Odds market with a draw."""
    try:
        with bz2.open(path, "rb") as f:
            line = f.readline()
        if b'"MATCH_ODDS"' not in line or DRAW.encode() not in line:
            return None
        for mc in json.loads(line).get("mc", []):
            md = mc.get("marketDefinition")
            if md and md.get("marketType") == "MATCH_ODDS":
                names = [r.get("name", "") for r in md.get("runners", [])]
                if len(names) == 3 and DRAW in names:
                    return {"market_id": str(md.get("id") or Path(path).stem), "event_id": str(md.get("eventId")),
                            "event_name": md.get("eventName", ""), "market_time": str(md.get("marketTime", "")),
                            "runner_0": names[0], "runner_1": names[1], "runner_2": names[2], "path": str(path)}
    except Exception:
        return None
    return None


def scan(workers):
    files = [str(p) for p in ARCHIVE.rglob("*.bz2")]
    print(f"{len(files):,} files; scanning first lines with {workers} workers...", flush=True)
    t0, rows = time.time(), []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(scan_market, files, chunksize=256), 1):
            if r:
                rows.append(r)
            if i % 50000 == 0:
                print(f"  {i:,}/{len(files):,} ({time.time() - t0:.0f}s), {len(rows):,} three-runner markets", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("market_id").reset_index(drop=True)
    SCAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SCAN_PATH, index=False)
    print(f"{len(df):,} three-runner Match Odds markets with a draw runner ({time.time() - t0:.0f}s)", flush=True)
    return df


def link_markets(scanned: pd.DataFrame) -> pd.DataFrame:
    from src.betting.odds_recorder import best_team_match, name_similarity

    tests = pd.read_parquet(ROOT / "data/processed/tst_match_metadata.parquet",
                            columns=["match_id", "date", "last_date", "team_1", "team_2", "gender", "exclude_reason"])
    tests = tests[(tests["date"].astype(str) >= ARCHIVE_START) & (tests["gender"] == "male")]
    by_date = {}
    for r in scanned.itertuples(index=False):
        by_date.setdefault(r.market_time[:10], []).append(r)
    out = []
    for t in tests.itertuples(index=False):
        d = date.fromisoformat(str(t.date)[:10])
        teams = {str(t.team_1), str(t.team_2)}
        best = None
        for delta in (0, -1, 1):
            for m in by_date.get((d + timedelta(days=delta)).isoformat(), []):
                sides = [(i, n) for i, n in enumerate((m.runner_0, m.runner_1, m.runner_2)) if n != DRAW]
                (ia, na), (ib, nb) = sides
                ta, tb = best_team_match(na, teams), best_team_match(nb, teams)
                if not ta or not tb or ta == tb:
                    continue
                score = min(name_similarity(na, ta), name_similarity(nb, tb))
                if score < MIN_LINK_SIMILARITY:
                    continue
                r1, r2 = (ia, ib) if ta == str(t.team_1) else (ib, ia)
                cand = (delta != 0, -round(score, 3), m.market_id, r1, r2)
                best = min(best, cand) if best else cand
            if best and not best[0]:
                break
        if best:
            draw = next(i for i, n in enumerate(scanned.loc[scanned["market_id"] == best[2], ["runner_0", "runner_1", "runner_2"]].iloc[0]) if n == DRAW)
            out.append({"match_id": str(t.match_id), "market_id": best[2], "team_1_runner": best[3], "team_2_runner": best[4],
                        "draw_runner": draw, "match_date": str(t.date)[:10], "excluded": bool(t.exclude_reason)})
    return pd.DataFrame(out), tests


def parse_full(path):
    """One market file -> dict with ticks and status changes (runner index = position in marketDefinition)."""
    raw = bz2.decompress(Path(path).read_bytes())
    ids, ticks, status, inplay, first_inplay = None, [], [], 0, None
    first_ts = last_ts = winner = None
    last_status = None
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
                if ids is None:
                    ids = {r["id"]: i for i, r in enumerate(d.get("runners", []))}
                inplay = 1 if d.get("inPlay") else 0
                if inplay and first_inplay is None:
                    first_inplay = pt
                key = (d.get("status"), inplay)
                if key != last_status:
                    status.append((pt, key[0], key[1]))
                    last_status = key
                for i, r in enumerate(d.get("runners", [])):
                    if r.get("status") == "WINNER":
                        winner = i
            for rc in mc.get("rc", []):
                if "ltp" in rc and ids and rc.get("id") in ids:
                    ticks.append((pt, ids[rc["id"]], float(rc["ltp"]), inplay))
    return {"ticks": ticks, "status": status, "first_ts": first_ts, "last_ts": last_ts, "first_inplay": first_inplay,
            "winner": winner, "final_status": last_status[0] if last_status else None}


def write_db(scanned: pd.DataFrame, links: pd.DataFrame):
    tmp = DB_PATH.with_suffix(".building.db")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    meta = scanned.set_index("market_id")
    n_ticks = 0
    for mid in links["market_id"].unique():
        m = meta.loc[mid]
        p = parse_full(m["path"])
        con.execute("INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            mid, m["event_id"], m["event_name"], m["market_time"], m["runner_0"], m["runner_1"], m["runner_2"],
            [m["runner_0"], m["runner_1"], m["runner_2"]].index(DRAW), p["first_ts"], p["first_inplay"], p["last_ts"], p["winner"],
            p["final_status"], len(p["ticks"]), os.path.relpath(m["path"], ROOT)))
        con.executemany("INSERT INTO ticks VALUES (?,?,?,?,?)", [(mid, *t) for t in p["ticks"]])
        con.executemany("INSERT INTO status VALUES (?,?,?,?)", [(mid, *s) for s in p["status"]])
        n_ticks += len(p["ticks"])
    con.executemany("INSERT INTO links VALUES (?,?,?,?,?,?)",
                    links[["match_id", "market_id", "team_1_runner", "team_2_runner", "draw_runner", "match_date"]].itertuples(index=False, name=None))
    con.execute("CREATE INDEX ix_ticks ON ticks (market_id, ts)")
    con.commit()
    con.close()
    os.replace(tmp, DB_PATH)
    return n_ticks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link-only", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    args = ap.parse_args()
    scanned = pd.read_parquet(SCAN_PATH) if args.link_only and SCAN_PATH.exists() else scan(args.workers)
    links, tests = link_markets(scanned)
    usable = tests[tests["exclude_reason"] == ""]
    print(f"Cricsheet men's Tests since {ARCHIVE_START}: {len(tests)} ({len(usable)} usable); linked to a market: {len(links)}")
    dup = links[links.duplicated("market_id", keep=False)]
    print(f"markets claimed by more than one Test: {dup['market_id'].nunique()}")
    unlinked = tests[~tests["match_id"].astype(str).isin(links["match_id"])]
    print("unlinked Tests:", [(str(r.date)[:10], r.team_1, r.team_2) for r in unlinked.itertuples()][:20])
    n = write_db(scanned, links)
    print(f"Wrote {DB_PATH}: {links['market_id'].nunique()} markets, {n:,} ticks")


if __name__ == "__main__":
    main()
