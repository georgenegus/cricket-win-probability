import argparse
import sys
from datetime import datetime, timezone
import pandas as pd

from src.betting.betfair_client import BetfairClient
from src.betting.pre_match_predictor import PreMatchPredictor
from src.betting.value_detector import ValueDetector
from src.betting.bet_tracker import BetTracker
from src.features.venue_history_resolver import VenueHistoryResolver
from src.features.venue_review_queue import queue_ambiguous_venue
from src.data_processing.format_spec import classify_betfair_market
from src.betting.odds_recorder import best_team_match
from src.betting.eligibility import classify_eligibility


def run_scanner(
    mode="paper",
    hours_ahead=48,
    threshold=0.03,
    kelly_fraction=0.25,
    format_filter="both",
    predictor=None,
    betfair=None,
    tracker=None,
    history_resolver=None,
    settle_pending=True,
    log_bets=False,
):
    """
    Pre-Match Value Scanner -- PREVIEW by default.

    Real paper bets are now placed only by the match-time engine
    (src/betting/match_time_scanner.py, run by scripts/run_odds_recorder.py): eligible fixtures,
    5 minutes before the start, priced with the announced XIs. This full-window scan prices
    every market from team Elo + venue for a look-ahead and logs nothing unless
    log_bets=True, so manual scans can't put off-rules bets into the active period's record.
    Each result carries "eligibility" (None = would never be bet) and "start".

    With log_bets=True, stakes are sized off the tracker's CURRENT settled bankroll (active betting period's
    starting bankroll + settled P&L), re-read before every bet. Previously a fixed £1,000
    notional was used, so stakes never shrank as the bankroll fell and it went negative.
    No new bets are logged once the bankroll is <= 0. Claimed edges above the
    ValueDetector's max_edge (10%) are rejected as model error.

    predictor / betfair / tracker / history_resolver may be injected (e.g. by the web app or
    the odds recorder, to reuse already-loaded instances). Left as None they are
    constructed here. settle_pending=False skips the settle-pending-bets pass (the per-minute
    loop settles on its own slower cadence; the 4-hourly settlement task also covers it).
    """
    # Ensure UTF-8 output encoding for Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    tracker = tracker or BetTracker()
    detector = ValueDetector(min_edge=threshold, kelly_fraction=kelly_fraction)

    print(f"\n{'='*75}")
    print(f"  TheInsideEdge -- Pre-Match Value Scanner")
    print(f"  Mode: {mode.upper() if log_bets else 'PREVIEW (no bets logged)'} | Bankroll: £{tracker.get_current_bankroll():,.2f} | "
          f"Edge window: {threshold:.1%}-{detector.max_edge:.0%}")
    print(f"{'='*75}\n")

    # 1. Initialise components (reuse injected instances where provided)
    print("Initialising betting pipeline components...")
    betfair = betfair or BetfairClient()
    predictor = predictor or PreMatchPredictor()
    history_resolver = history_resolver or VenueHistoryResolver()

    # 1b. Check and settle pending bets from past scans
    if settle_pending:
        print("Checking and settling pending bets from previous scans...")
        try:
            tracker.settle_pending_bets(betfair)
        except Exception as e:
            print(f"Error checking bet settlement: {e}")

    # 2. Fetch upcoming cricket events
    print(f"Fetching upcoming cricket events starting in the next {hours_ahead} hours...")
    try:
        events = betfair.get_upcoming_cricket_events(hours_ahead=hours_ahead)
    except Exception as e:
        print(f"Error connecting to Betfair API: {e}")
        return []

    if not events:
        print("No upcoming cricket events found on Betfair matching criteria.")
        return []

    # One Elo pool per format -- never a union across formats or genders.
    elo_pools = {
        "t20": set(predictor.t20_elos), "od": set(predictor.od_elos), "hnd": set(predictor.hnd_elos),
        "t20w": set(predictor.t20w_elos), "odw": set(predictor.odw_elos), "hndw": set(predictor.hndw_elos),
    }

    scanned_results = []
    value_bets_count = 0

    print(f"\nProcessing {len(events)} events...\n")

    for ev in events:
        event_id = ev["event_id"]
        event_name = ev["event_name"]

        print(f"Scanning Event: {event_name} (ID: {event_id})...")

        # Fetch Match Odds
        odds_data = betfair.get_match_odds(event_id)
        if not odds_data or not odds_data.get("runners") or len(odds_data["runners"]) < 2:
            print("  -> Skipping: No valid Match Winner market or insufficient runners.")
            continue

        runners = odds_data["runners"]
        runner_a = runners[0]
        runner_b = runners[1]

        # Classify the market BEFORE matching teams: women's markets ("Sydney Thunder W",
        # WBBL) must route to the women's model and Elo pool, and Test / T10 / 3-runner
        # markets must be skipped. Previously infer_format() (men's codes only, default t20)
        # plus a men's t20+od Elo union priced WBBL games with the men's T20 model.
        comp_name = odds_data.get("competition_name", "")
        fmt = classify_betfair_market(event_name, comp_name, [r["runner_name"] for r in runners])
        if fmt is None:
            print("  -> Skipping: match type not modelled (Test / T10 / first-class / not 2 runners).")
            continue

        if format_filter not in ["both", "all"] and format_filter.lower() != fmt:
            print(f"  -> Skipping format {fmt} (filtered for {format_filter}).")
            continue

        # Fuzzy match runner names against THIS format's own Elo pool only (gender-safe;
        # also refuses to match "West Indies A" to the senior side).
        elo_pool = elo_pools[fmt]
        team_a_matched = best_team_match(runner_a["runner_name"], elo_pool)
        team_b_matched = best_team_match(runner_b["runner_name"], elo_pool)

        if not team_a_matched or not team_b_matched or team_a_matched == team_b_matched:
            print(f"  -> Skipping: Could not match runner names ({runner_a['runner_name']} / {runner_b['runner_name']}) to the {fmt} Elo database.")
            continue

        back_odds_a = runner_a["back_price"]
        back_odds_b = runner_b["back_price"]

        if not back_odds_a or not back_odds_b:
            print("  -> Skipping: Missing back odds price ladder.")
            continue

        # Venue resolution cascade:
        # Tier 1: Betfair metadata
        # Tier 2: Seed Overrides (Phase 4)
        # Tier 3: History Engine (Phase 3)
        # Tier 4: Baseline fallback
        raw_venue = odds_data.get("venue") or ev.get("venue") or None
        match_venue = None
        resolution_tier = "Format Baseline"

        if raw_venue and str(raw_venue).strip().upper() not in ["N/A", "NONE", "UNKNOWN", ""]:
            match_venue = raw_venue
            resolution_tier = "Betfair Metadata"
        else:
            inferred_venue, confidence, resolution_info = history_resolver.resolve_from_history(
                team_a=team_a_matched,
                team_b=team_b_matched,
                format_type=fmt,
            )
            status = resolution_info.get("status")

            if status == "tiebreak":
                # Both teams have a real home ground and they conflict — the
                # title-order tiebreak is used so the match still gets a
                # venue (better than baseline), but this is a coin-flip
                # signal, so it's flagged for manual review/override rather
                # than trusted silently.
                queue_ambiguous_venue(
                    raw_identifier=f"{team_a_matched} v {team_b_matched}",
                    format_type=fmt,
                    reason="conflicting_home_venues",
                    candidates=[
                        {"team": resolution_info.get("team"), "venue": inferred_venue, "share": confidence},
                        resolution_info.get("rejected_candidate"),
                    ],
                    context={"event_name": event_name, "event_id": event_id},
                )

            if inferred_venue:
                match_venue = inferred_venue
                if status == "override":
                    resolution_tier = "Seed Override"
                elif status == "tiebreak":
                    resolution_tier = f"History Engine, tiebreak (conf: {confidence:.1%})"
                else:
                    resolution_tier = f"History Engine (conf: {confidence:.1%})"

        print(f"  -> Venue Resolution [{resolution_tier}]: {match_venue or 'Baseline Default'}")

        # Predict pre-match probability with resolved venue
        pred_res = predictor.predict(team_a_matched, team_b_matched, venue=match_venue, format_type=fmt)
        model_prob_a = pred_res["prob_a"]
        model_prob_b = pred_res["prob_b"]

        # Value detection
        val_analysis = detector.analyze_match(
            team_a=team_a_matched,
            team_b=team_b_matched,
            model_prob_a=model_prob_a,
            model_prob_b=model_prob_b,
            back_odds_a=back_odds_a,
            back_odds_b=back_odds_b,
        )

        val_analysis["event_id"] = event_id
        val_analysis["event_name"] = event_name
        val_analysis["format"] = fmt
        val_analysis["eligibility"] = (classify_eligibility(fmt, comp_name, [r["runner_name"] for r in runners]) or {}).get("label")
        val_analysis["start"] = odds_data.get("market_start_time") or ev.get("open_date")
        val_analysis["venue"] = match_venue or "N/A"

        scanned_results.append(val_analysis)

        for side in ("a", "b"):
            if val_analysis[f"edge_rejected_{side}"]:
                print(f"  -> Rejected: claimed edge {val_analysis[f'edge_{side}']:+.1%} on "
                      f"{val_analysis[f'team_{side}']} exceeds the {detector.max_edge:.0%} cap.")

        # Log value bets (only if Kelly stake is > 0), sized off the live settled bankroll.
        if log_bets and val_analysis["is_value_a"]:
            current_bankroll = tracker.get_current_bankroll(tracker.book_of(fmt) if tracker.books else None)
            stake_amount = round(current_bankroll * val_analysis["kelly_stake_a"], 2)
            if current_bankroll <= 0:
                print(f"  -> Not betting: bankroll is £{current_bankroll:,.2f}.")
            elif stake_amount > 0:
                value_bets_count += 1
                tracker.log_bet(
                    event_id=event_id,
                    market_id=odds_data["market_id"],
                    selection_id=runner_a["selection_id"],
                    match_description=f"{team_a_matched} v {team_b_matched}",
                    venue=match_venue or "N/A",
                    format_type=fmt,
                    bet_on=team_a_matched,
                    model_prob=model_prob_a,
                    fair_market_prob=val_analysis["fair_prob_a"],
                    edge=val_analysis["edge_a"],
                    decimal_odds=back_odds_a,
                    stake=stake_amount,
                    stake_pct=val_analysis["kelly_stake_a"],
                    staking_method=f"kelly_{kelly_fraction}",
                    mode=mode,
                    open_date=ev.get("open_date"),
                    dedupe_fixture=True,
                )

        if log_bets and val_analysis["is_value_b"]:
            current_bankroll = tracker.get_current_bankroll(tracker.book_of(fmt) if tracker.books else None)
            stake_amount = round(current_bankroll * val_analysis["kelly_stake_b"], 2)
            if current_bankroll <= 0:
                print(f"  -> Not betting: bankroll is £{current_bankroll:,.2f}.")
            elif stake_amount > 0:
                value_bets_count += 1
                tracker.log_bet(
                    event_id=event_id,
                    market_id=odds_data["market_id"],
                    selection_id=runner_b["selection_id"],
                    match_description=f"{team_a_matched} v {team_b_matched}",
                    venue=match_venue or "N/A",
                    format_type=fmt,
                    bet_on=team_b_matched,
                    model_prob=model_prob_b,
                    fair_market_prob=val_analysis["fair_prob_b"],
                    edge=val_analysis["edge_b"],
                    decimal_odds=back_odds_b,
                    stake=stake_amount,
                    stake_pct=val_analysis["kelly_stake_b"],
                    staking_method=f"kelly_{kelly_fraction}",
                    mode=mode,
                    open_date=ev.get("open_date"),
                    dedupe_fixture=True,
                )

    # 3. Print Summary Table
    print(f"\n{'='*85}")
    print(f"  SCAN SUMMARY RESULTS ({len(scanned_results)} Matches Processed)")
    print(f"{'='*85}")
    print(f"{'Match':<30} | {'Fmt':<4} | {'Model':<7} | {'Market':<7} | {'Edge':<7} | {'Odds':<6} | {'Action'}")
    print(f"{'-'*85}")

    for r in scanned_results:
        match_str = f"{r['team_a']} v {r['team_b']}"[:29]
        fmt_str = r['format'].upper()
        
        if r['edge_a'] >= r['edge_b']:
            m_prob = f"{r['model_prob_a']:.1%}"
            mk_prob = f"{r['fair_prob_a']:.1%}"
            edge_str = f"{r['edge_a']:+.1%}"
            odds_str = f"{r['back_odds_a']:.2f}"
        else:
            m_prob = f"{r['model_prob_b']:.1%}"
            mk_prob = f"{r['fair_prob_b']:.1%}"
            edge_str = f"{r['edge_b']:+.1%}"
            odds_str = f"{r['back_odds_b']:.2f}"

        action = r["recommended_action"]
        print(f"{match_str:<30} | {fmt_str:<4} | {m_prob:<7} | {mk_prob:<7} | {edge_str:<7} | {odds_str:<6} | {action}")

    print(f"{'='*85}\n")
    print(f"Value bets logged: {value_bets_count}" + ("" if log_bets else " (preview -- nothing logged)") + "\n")

    return scanned_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TheInsideEdge — Pre-Match Value Betting Scanner")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper", help="Trading mode")
    parser.add_argument("--hours-ahead", type=int, default=48, help="Scan window in hours")
    parser.add_argument("--threshold", type=float, default=0.03, help="Minimum edge threshold (default 0.03 = 3%%)")
    parser.add_argument("--kelly-fraction", type=float, default=0.25, help="Fractional Kelly multiplier (default 0.25)")
    # No --bankroll: stakes come from the ledger's current bankroll. A period's starting
    # bankroll is set when it is started (scripts/start_betting_period.py --bankroll).
    parser.add_argument("--format", choices=["both", "all", "t20", "od", "hnd", "t20w", "odw", "hndw"],
                        default="both", help="Format filter ('both'/'all' = every modelled format)")
    parser.add_argument("--log-bets", action="store_true",
                        help="Actually log paper bets (off by default: real bets come from the match-time loop)")

    args = parser.parse_args()

    run_scanner(
        mode=args.mode,
        hours_ahead=args.hours_ahead,
        threshold=args.threshold,
        kelly_fraction=args.kelly_fraction,
        format_filter=args.format,
        log_bets=args.log_bets,
    )
