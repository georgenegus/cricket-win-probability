import os
import re
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path


class BetTracker:
    """
    Persistent CSV-based bet ledger tracking bet placements, P&L,
    bankroll equity, and aggregate performance metrics.
    """

    COLUMNS = [
        "timestamp",
        "event_id",
        "market_id",
        "selection_id",
        "match_description",
        "venue",
        "format",
        "match_date",
        "bet_on",
        "model_prob",
        "fair_market_prob",
        "edge",
        "decimal_odds",
        "stake",
        "stake_pct",
        "staking_method",
        "result",
        "pnl",
        "bankroll_after",
        "mode",
    ]

    # Men's and women's bets are kept in separate books (each with its own starting bankroll,
    # stake sizing and P&L) so each gender's models get an independent record. A bet's book is
    # derived from its format code's gender (format_spec), never stored separately.
    BOOKS = ("men", "women")
    _FROM_PERIOD = object()

    def __init__(self, log_path="data/betting/bet_log.csv", starting_bankroll=None, commission=0.05,
                 books=_FROM_PERIOD):
        """
        Args:
            log_path: Ledger CSV.
            starting_bankroll: Explicit starting bankroll (per book when books are separate).
                Leave None to use the active betting period's (src/betting/betting_periods.py),
                re-read on every access so a period started elsewhere is picked up immediately.
            commission: Betfair commission deducted from winning bets' P&L at settlement.
            books: list of separate books (e.g. ["men", "women"]) or None for one combined book.
                Default: whatever the active betting period records.
        """
        self.primary_log_path = Path(log_path)
        self.primary_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._starting_bankroll = None if starting_bankroll is None else float(starting_bankroll)
        self._books = books
        self.commission = float(commission)
        self.active_log_path = self.primary_log_path

        if not self.primary_log_path.exists():
            df = pd.DataFrame(columns=self.COLUMNS)
            try:
                df.to_csv(self.primary_log_path, index=False)
            except PermissionError:
                self.active_log_path = self.primary_log_path.parent / "bet_log_latest.csv"
                df.to_csv(self.active_log_path, index=False)

    @property
    def starting_bankroll(self):
        """Starting bankroll of ONE book (or of the single combined book)."""
        if self._starting_bankroll is not None:
            return self._starting_bankroll
        from src.betting.betting_periods import active_period

        return float(active_period(self.primary_log_path.parent)["starting_bankroll"])

    @property
    def books(self):
        """Separate books in force (list), or None when the ledger is one combined book."""
        if self._books is not BetTracker._FROM_PERIOD:
            return list(self._books) if self._books else None
        from src.betting.betting_periods import active_period

        books = active_period(self.primary_log_path.parent).get("books")
        return list(books) if books else None

    @staticmethod
    def book_of(format_type):
        """'women' for a women's format code (t20w / odw / hndw), else 'men'."""
        from src.data_processing.format_spec import spec

        try:
            return "women" if spec(str(format_type))["gender"] == "female" else "men"
        except Exception:
            return "men"

    def starting_bankroll_for(self, book=None):
        """A book's starting bankroll; book=None -> combined (sum of every book's)."""
        books = self.books
        if book is None and books:
            return float(self.starting_bankroll) * len(books)
        return float(self.starting_bankroll)

    def _filter_book(self, df, book):
        if book is None or df.empty:
            return df
        return df[df["format"].map(self.book_of) == book]

    @property
    def log_path(self):
        return self.active_log_path

    def _load_df(self):
        target_path = self.active_log_path if self.active_log_path.exists() else self.primary_log_path
        if not target_path.exists():
            return pd.DataFrame(columns=self.COLUMNS)
        df = pd.read_csv(target_path, dtype={"event_id": str, "market_id": str, "selection_id": str})
        for col in self.COLUMNS:
            if col not in df.columns:
                df[col] = "" if col in ("market_id", "selection_id") else pd.NA
        return df[self.COLUMNS]

    def _save_df(self, df):
        try:
            df.to_csv(self.primary_log_path, index=False)
            self.active_log_path = self.primary_log_path
        except PermissionError:
            self.active_log_path = self.primary_log_path.parent / "bet_log_latest.csv"
            print(f"\n[WARNING] Could not write to {self.primary_log_path} (file is locked or open in Excel).")
            print(f"[WARNING] Saving bet log to active location: {self.active_log_path}")
            df.to_csv(self.active_log_path, index=False)

    def get_current_bankroll(self, book=None):
        """Current bankroll = starting balance + net settled P&L, for one book ("men" /
        "women") or, with book=None, all books combined. Stakes must be sized off the bet's
        OWN book (book_of(format)) so one gender's results never move the other's stakes."""
        start = self.starting_bankroll_for(book)
        df = self._filter_book(self._load_df(), book)
        if df.empty or "pnl" not in df.columns:
            return round(start, 2)

        settled_pnl = pd.to_numeric(df["pnl"], errors="coerce").dropna().sum()
        return round(float(start + settled_pnl), 2)

    def _running_bankroll(self, df):
        """bankroll_after for every row: the running balance of that row's own book (or of
        the combined ledger when books are not separate), in ledger order."""
        books = self.books
        start = float(self.starting_bankroll)
        running = {}
        out = []
        for i in range(len(df)):
            key = self.book_of(df.iloc[i]["format"]) if books else "_all"
            running.setdefault(key, start)
            pnl = df.iloc[i]["pnl"]
            if pd.notna(pnl):
                running[key] += float(pnl)
            out.append(round(running[key], 2))
        return out

    @staticmethod
    def _fixture_key(match_description, match_date):
        """Order-independent identity for a real-world fixture: the set of the two
        team names plus the calendar date (YYYY-MM-DD).

        Format is deliberately excluded: a given pair of teams playing on a given
        day is one match, so this collapses Betfair's duplicate event listings AND
        format-inference flips (e.g. the same Hundred fixture scanned once as 't20'
        and once as 'hnd') onto a single key. Different days (series games) stay
        distinct because the date differs.
        """
        desc = str(match_description or "").lower()
        parts = re.split(r"\s+vs?\s+", desc)
        teams = frozenset(p.strip() for p in parts if p.strip())
        date = str(match_date or "")[:10]
        return (teams, date)

    def log_bet(
        self,
        event_id,
        match_description,
        venue,
        format_type,
        bet_on,
        model_prob,
        fair_market_prob,
        edge,
        decimal_odds,
        stake,
        stake_pct,
        staking_method="kelly_0.25",
        mode="paper",
        market_id=None,
        selection_id=None,
        open_date=None,
        dedupe_fixture=False,
        allow_repeat=False,
    ):
        """Appends a new bet record with result='pending'.

        dedupe_fixture: enable fixture-level de-duplication (one bet per team-pair
        per day). Intended for the match-winner scanner, where Betfair's duplicate
        event listings and format-inference flips would otherwise produce parallel
        bets on the same match. Leave False for exotic markets (top batsman, total
        runs, ...), which legitimately place several distinct bets per fixture.
        """
        if float(stake or 0.0) <= 0.0:
            print(f"Skipping bet log for {match_description} ({bet_on}): Stake is £0.00.")
            return None

        df = self._load_df()

        match_date = str(open_date or "")[:10]

        # Fixture-level de-duplication. Betfair lists a single fixture under
        # several event IDs (each with its own MATCH_ODDS market and slightly
        # different prices), and format inference can flip the same match between
        # 't20' and 'hnd' across scans. Keying on the fixture (team-pair + date)
        # rather than the raw event_id collapses all of those onto one bet, so a
        # fixture is never backed twice. Checked against every prior row (not just
        # pending ones) so a settled/voided flip can't be re-bet the next day.
        if not df.empty and not allow_repeat:
            # Backstop for rows logged before match_date existed: an exact re-scan
            # of the same event+selection while it is still pending.
            same_event_pending = (
                (df["event_id"].astype(str) == str(event_id))
                & (df["bet_on"] == str(bet_on))
                & (df["result"] == "pending")
            )
            if same_event_pending.any():
                print(f"Bet already pending for event {event_id} ({bet_on}), skipping duplicate log.")
                return None

            if dedupe_fixture:
                fixture_key = self._fixture_key(match_description, match_date)
                already_bet = df.apply(
                    lambda r: self._fixture_key(r["match_description"], r.get("match_date")) == fixture_key,
                    axis=1,
                )
                if already_bet.any():
                    print(f"Fixture already in ledger: {match_description} ({match_date or 'no date'}), skipping duplicate log.")
                    return None

        timestamp = datetime.now(timezone.utc).isoformat()
        current_bankroll = self.get_current_bankroll(self.book_of(format_type) if self.books else None)

        new_row = {
            "timestamp": timestamp,
            "event_id": str(event_id),
            "market_id": str(market_id or ""),
            "selection_id": str(selection_id or ""),
            "match_description": str(match_description),
            "venue": str(venue or "N/A"),
            "format": str(format_type),
            "match_date": match_date,
            "bet_on": str(bet_on),
            "model_prob": round(float(model_prob), 4),
            "fair_market_prob": round(float(fair_market_prob), 4),
            "edge": round(float(edge), 4),
            "decimal_odds": round(float(decimal_odds), 2),
            "stake": round(float(stake), 2),
            "stake_pct": round(float(stake_pct), 4),
            "staking_method": str(staking_method),
            "result": "pending",
            "pnl": None,
            "bankroll_after": current_bankroll,
            "mode": str(mode),
        }

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        self._save_df(df)
        print(f"Logged {mode} bet: {match_description} -> {bet_on} @ {decimal_odds} (£{stake:.2f})")
        return new_row

    def settle_pending_bets(self, betfair_client):
        """
        Queries Betfair API for outcome of all pending bets and updates settled status.
        """
        open_bets = self.get_open_bets()
        if open_bets.empty:
            print("No pending bets to settle.")
            return 0

        print(f"Checking settlement status for {len(open_bets)} pending bets...")
        settled_count = 0

        for idx, row in open_bets.iterrows():
            event_id = str(row["event_id"])
            market_id = str(row.get("market_id") or "").strip()
            selection_id = str(row.get("selection_id") or "").strip()
            bet_on = str(row["bet_on"])
            match_desc = str(row["match_description"])

            try:
                if market_id and selection_id:
                    outcome = betfair_client.get_settled_runner_status(market_id, selection_id)
                else:
                    outcome = betfair_client.check_event_outcome(event_id, bet_on)

                if outcome in ["win", "loss", "void"]:
                    if self.update_result(event_id, outcome, bet_on=bet_on):
                        settled_count += 1
            except Exception as e:
                print(f"Error checking settlement for event {event_id} ({match_desc}): {e}")

        print(f"Settled {settled_count} of {len(open_bets)} pending bets.")
        return settled_count

    def update_result(self, event_id, result, bet_on=None):
        """
        Updates a pending bet with actual outcome: 'win', 'loss', or 'void'.

        Args:
            event_id (str): Event ID
            result (str): "win", "loss", or "void"
            bet_on (str, optional): Team backed (if multiple bets exist for event)
        """
        df = self._load_df()
        if df.empty:
            return False

        mask = (df["event_id"].astype(str) == str(event_id)) & (df["result"].isin(["pending", "unresolvable"]))
        if bet_on:
            mask = mask & (df["bet_on"] == bet_on)

        matching_indices = df[mask].index
        if len(matching_indices) == 0:
            print(f"No pending bet found for event {event_id}")
            return False

        idx = matching_indices[0]
        res = result.lower().strip()
        stake = float(df.loc[idx, "stake"])
        odds = float(df.loc[idx, "decimal_odds"])

        if res == "win":
            # Betfair charges commission on net winnings only (losses pay nothing).
            pnl = stake * (odds - 1.0) * (1.0 - self.commission)
        elif res == "loss":
            pnl = -stake
        elif res == "void":
            pnl = 0.0
        else:
            raise ValueError("Result must be 'win', 'loss', or 'void'")

        df.loc[idx, "result"] = res
        df.loc[idx, "pnl"] = round(pnl, 2)

        # Recalculate running bankroll after each settled bet (per book when books are separate)
        df["bankroll_after"] = self._running_bankroll(df)

        self._save_df(df)
        print(f"Updated event {event_id} ({df.loc[idx, 'match_description']}): {res.upper()} (P&L: £{pnl:+.2f})")
        return True

    def get_open_bets(self):
        """Returns DataFrame of all bets with result='pending'."""
        df = self._load_df()
        if df.empty:
            return pd.DataFrame(columns=self.COLUMNS)
        return df[df["result"] == "pending"]

    def get_all_bets(self, newest_first=True, book=None):
        """Returns the ledger (optionally one book's bets) as a list of plain dicts (NaN ->
        None), JSON-safe, each tagged with its "book".

        Ordered newest-first by default so the UI can render the most recent bets on top.
        """
        df = self._filter_book(self._load_df(), book)
        if df.empty:
            return []
        df = df.copy()
        df["book"] = df["format"].map(self.book_of)
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp", ascending=not newest_first, na_position="last")
        # object dtype so pd.notna works per-cell; then map NaN/NaT -> None for valid JSON
        records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
        return records

    def get_breakdown(self, book=None):
        """Per-format (i.e. per-model) record of SETTLED win/loss bets: count, record, stake,
        P&L, ROI, and the Brier score of the model's vs the market's probabilities on those
        same bets -- the direct read on whether each model is beating the market."""
        df = self._filter_book(self._load_df(), book)
        settled = df[df["result"].isin(["win", "loss"])].copy() if not df.empty else df
        rows = []
        if settled.empty:
            return rows
        settled["won"] = (settled["result"] == "win").astype(float)
        for col in ("model_prob", "fair_market_prob", "stake", "pnl"):
            settled[col] = pd.to_numeric(settled[col], errors="coerce")
        for fmt, g in settled.groupby("format"):
            staked = float(g["stake"].sum())
            pnl = float(g["pnl"].sum())
            rows.append({
                "format": str(fmt),
                "book": self.book_of(fmt),
                "settled": int(len(g)),
                "wins": int(g["won"].sum()),
                "losses": int(len(g) - g["won"].sum()),
                "staked": round(staked, 2),
                "pnl": round(pnl, 2),
                "roi_pct": round(pnl / staked * 100.0, 2) if staked > 0 else 0.0,
                "avg_model_prob": round(float(g["model_prob"].mean()), 4),
                "avg_market_prob": round(float(g["fair_market_prob"].mean()), 4),
                "win_rate": round(float(g["won"].mean()), 4),
                "brier_model": round(float(((g["model_prob"] - g["won"]) ** 2).mean()), 4),
                "brier_market": round(float(((g["fair_market_prob"] - g["won"]) ** 2).mean()), 4),
            })
        return sorted(rows, key=lambda r: (r["book"], r["format"]))

    def get_summary(self, book=None):
        """Returns aggregate performance stats dict (one book, or all books combined)."""
        df = self._filter_book(self._load_df(), book)
        if df.empty:
            return {
                "total_bets": 0,
                "wins": 0,
                "losses": 0,
                "pending": 0,
                "win_rate": 0.0,
                "total_staked": 0.0,
                "total_pnl": 0.0,
                "roi_pct": 0.0,
                "avg_edge": 0.0,
                "current_bankroll": self.get_current_bankroll(book),
                "starting_bankroll": self.starting_bankroll_for(book),
            }

        settled = df[df["result"].isin(["win", "loss"])]
        wins = len(df[df["result"] == "win"])
        losses = len(df[df["result"] == "loss"])
        pending = len(df[df["result"] == "pending"])

        total_settled = wins + losses
        win_rate = (wins / total_settled) if total_settled > 0 else 0.0

        total_staked = settled["stake"].sum() if not settled.empty else 0.0
        total_pnl = settled["pnl"].sum() if not settled.empty else 0.0
        roi_pct = (total_pnl / total_staked * 100.0) if total_staked > 0 else 0.0

        avg_edge = df["edge"].mean() if not df.empty else 0.0

        return {
            "total_bets": len(df),
            "wins": wins,
            "losses": losses,
            "pending": pending,
            "win_rate": round(float(win_rate), 4),
            "total_staked": round(float(total_staked), 2),
            "total_pnl": round(float(total_pnl), 2),
            "roi_pct": round(float(roi_pct), 2),
            "avg_edge": round(float(avg_edge), 4),
            "current_bankroll": self.get_current_bankroll(book),
            "starting_bankroll": self.starting_bankroll_for(book),
        }
