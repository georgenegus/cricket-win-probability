"""
Snapshot tests for live Test tracking (test_match_win_predictor_plan.md, Phase 11). No network.

    py tests/tst_live_test.py

Fixtures are real ESPN payloads captured 2026-11-25 and trimmed to what the parser reads:
  tst_live_summary_test.json        South Africa v Bangladesh, 2nd Test (finished that day)
  tst_live_summary_firstclass.json  a live Sheffield Shield match, ESPN eventType "Test"
  tst_live_header_events.json       that day's scoreboard events with their limited-overs classification
No international Test was in progress when they were captured, so the in-play cases below are the real
Test payload cut back to part of its third innings. The pricing cases load the Test model (about 1 GB).
"""
import copy
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.betting import tst_live  # noqa: E402
from src.betting.live_scorecard import ESPNCricInfoScraper  # noqa: E402
from src.betting.tst_live import TstTimeLog, overs_bowled_today, overs_to_balls, parse_test_summary  # noqa: E402
from src.data_processing.format_spec import classify_espn_event, is_espn_men_test  # noqa: E402

FIXTURES = ROOT / "tests/fixtures"
failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def innings_summary(parsed):
    return [(x["innings"], x["team"], x["runs"], x["wickets"], x["balls"]) for x in parsed["innings"]]


def in_play(payload):
    """The real Test payload as it would have looked part-way through the third innings."""
    d = copy.deepcopy(payload)
    comp = d["header"]["competitions"][0]
    comp["status"] = {"period": 3, "summary": "Bangladesh trail by 303 runs", "session": "Day 3",
                      "type": {"state": "in", "description": "Live"}}
    for c in comp["competitors"]:
        c["winner"] = "false"
        for ls in c["linescores"]:
            if ls["period"] == 3 and ls["isBatting"]:
                ls.update(runs=100, wickets=4, overs=25.0, description="")
            elif ls["period"] == 3:
                ls.update(overs=25.0)
    key = next(iter(comp["commentaries"]))
    item = comp["commentaries"][key]
    item["innings"].update(number=3, balls=150, wickets=4, runs=100)
    item["dismissal"] = {"dismissal": False, "batsman": {"athlete": {"id": None}}}
    d["notes"] = [n for n in d["notes"] if not (n["type"] == "closeofplay" and n["dayNumber"] == "3")]
    return d


def parsing():
    print("Parsing")
    check("overs.balls", [overs_to_balls(x) for x in (33.3, 115.0, 49.4, 0)] == [201, 690, 298, 0])
    t = parse_test_summary(load("tst_live_summary_test.json"))
    check("finished Test: innings", innings_summary(t) == [(1, "Bangladesh", 91, 10, 201), (2, "South Africa", 494, 7, 690), (3, "Bangladesh", 184, 10, 298)],
          innings_summary(t))
    check("finished Test: declaration and all out", [(x["declared"], x["all_out"]) for x in t["innings"]] == [(False, True), (True, False), (False, True)])
    check("finished Test: state, day, schedule", (t["state"], t["day"], t["scheduled_days"]) == ("post", 3, 5), (t["state"], t["day"], t["scheduled_days"]))
    check("ESPN HTML entities are decoded", "&amp;" not in t["status"] and "&" in t["status"], t["status"])
    check("finished Test: no batters offered once the innings is over", t["batters"] == [] and t["bowler"] is None)
    check("finished Test: overs bowled on day 3", abs(overs_bowled_today(t) - 298 / 6) < 1e-9, overs_bowled_today(t))

    f = parse_test_summary(load("tst_live_summary_firstclass.json"))
    check("live four-day match: innings", innings_summary(f) == [(1, "Tasmania", 342, 10, 680), (2, "Western Australia", 439, 10, 905), (3, "Tasmania", 42, 2, 102)],
          innings_summary(f))
    check("live four-day match: day, session, schedule", (f["state"], f["day"], f["session"], f["scheduled_days"]) == ("in", 3, "Stumps", 4))
    check("live four-day match: crease", [p["name"] for p in f["batters"]] == ["Caleb Jewell", "Jordan Silk"] and f["bowler"]["name"] == "Corey Rocchiccioli",
          (f["batters"], f["bowler"]))
    check("live four-day match: overs bowled today from the day-2 close", abs(overs_bowled_today(f) - 563 / 6) < 1e-9, overs_bowled_today(f))


def classification():
    print("Classification")
    events = load("tst_live_header_events.json")["events"]
    text = lambda e: f"{e['name']} {e['league_name']}"
    moved = [e["name"] for e in events if classify_espn_event(e["event_type"], e["class_card"], text(e)) != e["expected_format"]]
    check(f"limited-overs classification unchanged on {len(events)} real events", not moved, moved)
    men = [e for e in events if is_espn_men_test(e["event_type"], e["class_card"], text(e))]
    check("only the international Test is picked up", [e["class_card"] for e in men] == ["Test"], [e["name"] for e in men])
    check("first-class 'Test' events are refused", not is_espn_men_test("Test", "First-class", "Western Australia v Tasmania Sheffield Shield"))
    check("women's Tests are refused", not is_espn_men_test("Test", "Women's Test", "England Women v Australia Women")
          and not is_espn_men_test("Test", "Test", "England Women v Australia Women"))
    check("under-19 Tests are refused", not is_espn_men_test("Test", "Test", "India Under-19s v England Under-19s Youth Test"))
    check("classify_espn_event still returns None for a Test", classify_espn_event("Test", "Test", "South Africa v Bangladesh") is None)


def pricing_and_endpoints():
    print("Pricing and endpoints")
    from flask import Flask

    from src.web import tst_routes
    payload = load("tst_live_summary_test.json")
    live = in_play(payload)
    parsed = parse_test_summary(live)
    check("in-play parse: crease names the batters", len(parsed["batters"]) == 2 and parsed["bowler"] is not None, (parsed["batters"], parsed["bowler"]))
    b = tst_routes.TST_MODELS["tst"]
    p = tst_routes.price_live(b, parsed)
    total = p["p_team_1"] + p["p_draw"] + p["p_team_2"]
    check("three-way output sums to 1", abs(total - 1) < 1e-6 and min(p["p_team_1"], p["p_draw"], p["p_team_2"]) >= 0, p)
    check("sides and home", (p["team_1"], p["batting"], p["host"]) == ("Bangladesh", "Bangladesh", "South Africa"), (p["team_1"], p["batting"], p["host"]))
    check("time proxy matches the training formula", abs(p["proxy"]["overs_elapsed"] - ((201 + 690 + 150) / 6 + 4)) < 1e-9, p["proxy"])
    check("side well behind in innings 3 is unlikely to win", p["p_team_1"] < 0.05 < p["p_team_2"], p)
    manual = tst_routes.manual_frame(b, {"team_1": "Bangladesh", "team_2": "South Africa", "host": "team_2", "innings": 3, "runs": 100, "wickets": 4, "overs": "25",
                                         "previous": [{"runs": 91, "overs": "33.3"}, {"runs": 494, "overs": "115", "declared": True}]})[0]
    q = b.model.predict_batch(manual, use_final=True)[0]
    same_position = abs(float(manual["lead"].iloc[0]) - (91 + 100 - 494)) < 1e-9
    check("manual form and live tracker build the same position", same_position and abs(manual["overs_elapsed"].iloc[0] - p["proxy"]["overs_elapsed"]) < 1e-9, (q, p))

    for label, change, expect in (("a finished match is not priced", lambda x: x.update(state="post"), "over"),
                                  ("a side with no Test rating is not priced", lambda x: x.update(team_names=["Afghanistan", "South Africa"]), "Afghanistan")):
        other = copy.deepcopy(parsed)
        change(other)
        try:
            tst_routes.price_live(b, other)
            check(label, False, "priced")
        except tst_routes.Unpriceable as e:
            check(label, expect in str(e), str(e))

    app = Flask(__name__)
    app.register_blueprint(tst_routes.tst_bp)
    client = app.test_client()
    served = {"payload": payload}
    original_fetch, original_path = ESPNCricInfoScraper.fetch_summary, tst_live.LOG_PATH
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "log.db"
        ESPNCricInfoScraper.fetch_summary = lambda self: served["payload"]
        tst_routes.TstTimeLog = lambda: TstTimeLog(log_path)
        try:
            r = client.get("/api/tst/live/1525663?league_id=24484")
            check("endpoint, finished Test", r.status_code == 200 and "unpriced_reason" in r.json and len(r.json["innings"]) == 3 and not log_path.exists(), (r.status_code, r.json))
            served["payload"] = live
            r1, r2 = client.get("/api/tst/live/1525663?league_id=24484"), client.get("/api/tst/live/1525663?league_id=24484")
            body = r1.json
            check("endpoint, in play", r1.status_code == 200 and abs(sum(body["prediction"][k] for k in ("p_team_1", "p_draw", "p_team_2")) - 1) < 1e-6, body)
            with closing(sqlite3.connect(log_path)) as con:
                rows = con.execute("SELECT day, session, overs_bowled_today, overs_left_today, proxy_overs_elapsed, p_draw FROM states").fetchall()
            check("one log row per distinct state", r2.status_code == 200 and len(rows) == 1, rows)
            check("log holds ESPN's time beside the proxy", rows and rows[0][0] == 3 and abs(rows[0][2] - 25.0) < 1e-9 and abs(rows[0][3] - 65.0) < 1e-9
                  and rows[0][4] is not None and rows[0][5] is not None, rows)
            served["payload"] = load("tst_live_summary_firstclass.json")
            r = client.get("/api/tst/live/1544877?league_id=8043")
            check("endpoint refuses first-class", r.status_code == 400, (r.status_code, r.json))
            check("endpoint refuses bad ids", client.get("/api/tst/live/abc?league_id=1").status_code == 400)
        finally:
            ESPNCricInfoScraper.fetch_summary, tst_routes.TstTimeLog = original_fetch, TstTimeLog
            tst_live.LOG_PATH = original_path


if __name__ == "__main__":
    parsing()
    classification()
    pricing_and_endpoints()
    print(f"\n{'tst live tests passed' if not failures else f'{len(failures)} FAILED: {failures}'}")
    sys.exit(1 if failures else 0)
