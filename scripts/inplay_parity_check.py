"""
Parity check for the in-play blend book (markdowns/betting/inplay_blend_book_plan.md):
does the LIVE path (ESPN play-by-play -> espn_ball_feed -> LiveChaseModel) give the model the
same chase states, and the same win probabilities, as the Phase 5 backtest's replay path
(Cricsheet deliveries -> build_replay_states -> predict_batch)?

For recent men's T20 Cricsheet matches (Cricsheet ids are Cricinfo ids, so ESPN serves their
play-by-play by id):
  1. scoreboard: per-innings deliveries, runs, wickets and legal balls, ESPN rows vs Cricsheet;
  2. names: share of chase balls whose striker / non-striker / bowler resolve to the same
     Cricsheet name (unresolved players fall to a neutral 1500 rating);
  3. model: P(chase wins) ball by ball, live path fed the match's OWN recorded team and player
     ratings and its Cricsheet id (so the same out-of-fold model) vs the replay -- this
     isolates feed conversion from rating staleness;
  4. staleness: the same with today's latest ratings instead (what the live book really
     uses), to show how much that alone moves the price.

    py scripts/inplay_parity_check.py --matches 40

Writes outputs/research/inplay_parity.md.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/research/inplay_parity.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=40)
    ap.add_argument("--since", default="2025-06-01")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import contextlib
    import io

    from src.analysis.batter_wpa import build_replay_states
    from src.betting.espn_ball_feed import check_scoreboard, fetch_all, items_to_deliveries
    from src.betting.inplay_model import LiveChaseModel
    from src.features import rating_source

    lm = LiveChaseModel("t20")
    meta = pd.read_parquet(ROOT / "data/processed/t20_match_metadata.parquet")
    meta = meta[(meta["date"].astype(str) >= args.since) & (meta["gender"] == "male")]
    allde = pd.read_parquet(ROOT / "data/processed/t20_cricket_data.parquet")
    allde["match_id"] = allde["match_id"].astype(str)
    meta["match_id"] = meta["match_id"].astype(str)
    have = set(allde["match_id"].unique())
    meta = meta[meta["match_id"].isin(have)].sort_values("date").tail(args.matches * 2)
    team_elo = pd.read_parquet(rating_source.resolve_path("t20", "team", rating_source.DEFAULT_RATING_SOURCE))
    team_elo["match_id"] = team_elo["match_id"].astype(str)
    pelo = pd.read_parquet(rating_source.resolve_path("t20", "player", rating_source.DEFAULT_RATING_SOURCE))
    pelo["match_id"] = pelo["match_id"].astype(str)

    rows, fails = [], []
    for m in meta.itertuples(index=False):
        if len(rows) >= args.matches:
            break
        mid = m.match_id
        cs = allde[allde["match_id"] == mid].copy()
        try:
            items = fetch_all(mid)
        except Exception as e:
            fails.append((mid, f"fetch error {e}"))
            continue
        if not items:
            fails.append((mid, "no ESPN play-by-play"))
            continue
        er = team_elo[team_elo["match_id"] == mid]
        if er.empty:
            fails.append((mid, "no team rating row"))
            continue
        er = er.iloc[0]
        bat1 = str(cs[cs["innings"] == 1]["batting_team"].iloc[0])
        bat2 = str(cs[cs["innings"] == 2]["batting_team"].iloc[0]) if (cs["innings"] == 2).any() else None
        if bat2 is None:
            fails.append((mid, "no chase"))
            continue
        espn_teams = {}
        for it in items:
            t = ((it.get("batsman") or {}).get("team") or {}).get("displayName")
            if t and int(it.get("period") or 0) in (1, 2):
                espn_teams.setdefault(int(it["period"]), t)
        team_names = {espn_teams.get(1, ""): bat1, espn_teams.get(2, ""): bat2}
        dl = items_to_deliveries(items, mid, team_names, lm.id_map, str(cs["competition"].iloc[0]),
                                 str(cs["venue"].iloc[0]), str(cs["match_date"].iloc[0]))
        sb = check_scoreboard(dl)
        rec = {"match_id": mid, "date": str(m.date), "teams": f"{bat1} v {bat2}", "espn_selfcheck": sb or "ok"}
        cs_t = cs[cs["innings"] == 2]["target_runs"].iloc[0]
        dl_t = dl[dl["innings"] == 2]["target_runs"].iloc[0] if (dl["innings"] == 2).any() else None
        rec["revised"] = bool(pd.notna(cs_t) and dl_t is not None and pd.notna(dl_t) and int(cs_t) != int(dl_t))
        for inn in (1, 2):
            a, b = cs[cs["innings"] == inn], dl[dl["innings"] == inn]
            rec[f"i{inn}_rows"] = (len(b), len(a))
            rec[f"i{inn}_runs"] = (int(b["total_runs"].sum()), int(a["total_runs"].sum()))
            rec[f"i{inn}_wkts"] = (int(b["wicket"].sum()), int(a["wicket"].sum()))
            legal_b = int(((b["is_wide"] == 0) & (b["is_noball"] == 0)).sum())
            legal_a = int(((a["is_wide"] == 0) & (a["is_noball"] == 0)).sum())
            rec[f"i{inn}_legal"] = (legal_b, legal_a)
        rec["scoreboard_match"] = all(rec[f"i{i}_{k}"][0] == rec[f"i{i}_{k}"][1]
                                      for i in (1, 2) for k in ("rows", "runs", "wkts", "legal"))
        # names, ball-aligned on (innings, delivery order) when the row counts agree
        for inn in (2,):
            a = cs[cs["innings"] == inn].sort_values(["over", "ball"]).reset_index(drop=True)
            b = dl[dl["innings"] == inn].reset_index(drop=True)
            if len(a) == len(b):
                for col in ("batter", "non_striker", "bowler"):
                    rec[f"name_{col}"] = float((a[col].astype(str).values == b[col].astype(str).values).mean())
        # model: replay vs live path with the match's own ratings and id
        with contextlib.redirect_stdout(io.StringIO()):
            rep = build_replay_states(cs, "t20")
        rep = rep[rep["innings"] == 2].copy()
        rep["p"] = lm.model.predict_batch(rep)
        own_p = pelo[pelo["match_id"] == mid]
        live_own = lm.chase_states(dl, bat1, bat2, team_elos=(er["team_1_elo"], er["team_2_elo"]),
                                   player_elo_df=own_p)
        live_now = lm.chase_states(dl.assign(match_id="live_" + mid), bat1, bat2,
                                   squads=_squads_from(own_p, bat1, bat2))
        if len(rep) and len(live_own) == len(rep) and not rec["revised"]:
            d = np.abs(live_own["p_model"].values - rep["p"].values)
            rec["p_mae_own"], rec["p_max_own"] = float(d.mean()), float(d.max())
        if len(rep) and len(live_now) == len(rep) and not rec["revised"]:
            d = np.abs(live_now["p_model"].values - rep["p"].values)
            rec["p_mae_now"], rec["p_max_now"] = float(d.mean()), float(d.max())
        rows.append(rec)
        print(f"{mid} {bat1} v {bat2}: scoreboard {'OK' if rec['scoreboard_match'] else 'DIFF'}"
              f" | names bat {rec.get('name_batter', float('nan')):.2f} ns {rec.get('name_non_striker', float('nan')):.2f}"
              f" bowl {rec.get('name_bowler', float('nan')):.2f}"
              f" | p MAE own {rec.get('p_mae_own', float('nan')):.4f} (max {rec.get('p_max_own', float('nan')):.3f})"
              f" now {rec.get('p_mae_now', float('nan')):.4f}", flush=True)
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    lines = ["# In-Play Live Path Parity Check", "",
             f"> Generated by `scripts/inplay_parity_check.py` on {len(df)} men's T20 matches since {args.since} "
             "(ESPN play-by-play -> live path vs Cricsheet -> replay path).", "",
             f"- Scoreboard identical (deliveries, runs, wickets, legal balls, both innings): **{df['scoreboard_match'].mean():.0%}** of matches",
             f"- ESPN rows pass the missing-data check (legal balls exact, runs +-2, wickets +-1): {(df['espn_selfcheck'] == 'ok').mean():.0%}",
             f"- Rain-revised chases (ESPN play-by-play keeps the original target; the live book skips these via the "
             f"scoreboard summary): {int(df['revised'].sum())}, excluded from the probability comparison"]
    for col in ("batter", "non_striker", "bowler"):
        if f"name_{col}" in df:
            lines.append(f"- Chase {col.replace('_', '-')} resolved to the same Cricsheet name: {df[f'name_{col}'].mean():.1%} of balls")
    if "p_mae_own" in df:
        ok = df["p_mae_own"].notna()
        lines.append(f"- P(chase wins), live path with the match's own ratings vs replay: mean abs diff "
                     f"**{df.loc[ok, 'p_mae_own'].mean():.4f}**, median of per-match max {df.loc[ok, 'p_max_own'].median():.3f}, "
                     f"worst {df.loc[ok, 'p_max_own'].max():.3f} ({ok.sum()} matches)")
    if "p_mae_now" in df:
        ok = df["p_mae_now"].notna()
        lines.append(f"- Same with today's latest ratings (what the live book uses): mean abs diff {df.loc[ok, 'p_mae_now'].mean():.4f}, "
                     f"median per-match max {df.loc[ok, 'p_max_now'].median():.3f}")
    if fails:
        lines += ["", f"Skipped {len(fails)}: " + "; ".join(f"{a} ({b})" for a, b in fails[:15])]
    bad = df[~df["scoreboard_match"]]
    if len(bad):
        lines += ["", "Scoreboard differences (ESPN, Cricsheet):", ""]
        for r in bad.head(15).itertuples(index=False):
            lines.append(f"- {r.match_id} {r.teams}: " + ", ".join(
                f"i{i} {k} {getattr(r, f'i{i}_{k}')}" for i in (1, 2) for k in ("rows", "runs", "wkts", "legal")
                if getattr(r, f"i{i}_{k}")[0] != getattr(r, f"i{i}_{k}")[1]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def _squads_from(own_p, team_1, team_2):
    """Squad ratings recorded for the match, so the 'now' variant differs only in team/player
    rating freshness (the live book computes these from ESPN's announced XIs)."""
    if own_p.empty or pd.isna(own_p.iloc[0].get("team_1_batting_squad_elo")):
        return {}
    r = own_p.iloc[0]
    return {team_1: (r["team_1_batting_squad_elo"], r["team_1_bowling_squad_elo"]),
            team_2: (r["team_2_batting_squad_elo"], r["team_2_bowling_squad_elo"])}


if __name__ == "__main__":
    main()
