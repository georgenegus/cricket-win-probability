"""
Betting test periods.

A *period* is one continuous paper-trading test under one fixed set of model + staking rules.
Whenever the model or the betting rules change significantly, close the current period and
start a new one, so each P&L record is measured against a single, known configuration instead
of being blended across versions.

Layout (all under data/betting/, gitignored):

    bet_log.csv            the ACTIVE period's ledger -- unchanged location, so the scanner,
    exotic_bet_log.csv     settlement task, closing-line report etc. need no changes
    periods/
        periods.json       registry: {"active": {...}, "archived": [{...}, ...]}
        period_01/
            bet_log.csv    frozen copy of period 1's ledger(s) at the moment it was closed
            exotic_bet_log.csv

Each registry entry records: id, name, notes, started_at, starting_bankroll, the git commit
the period ran on, and the staking rules in force. Archived entries also carry ended_at,
first/last bet timestamps and a frozen summary (P&L, ROI, record).

If periods.json does not exist yet, the existing ledger is treated as period 1 (started at its
first bet, £1,000 starting bankroll) -- nothing is written until a new period is started.

Start a new period with scripts/start_betting_period.py or the Betting tab's
"Start new period" button (POST /api/betting/periods).
"""

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_LEDGER_DIR = Path("data/betting")
MAIN_LEDGER = "bet_log.csv"
DECISIONS_LOG = "match_time_decisions.csv"  # every T-5 decision, bet or not (match_time_scanner)
# The in-play blend paper book (src/betting/inplay_bettor.py, inplay_bet_log.csv) is deliberately
# NOT a period ledger: it tests a separate strategy on its own £1,000, so a new pre-match period
# must neither archive/reset it nor be blocked by its pending bets.
LEDGER_FILES = (MAIN_LEDGER, "exotic_bet_log.csv", DECISIONS_LOG)
DEFAULT_STARTING_BANKROLL = 1000.0
DEFAULT_BOOKS = ["men", "women"]  # separate books, each starting at starting_bankroll

# Rules for a period bootstrapped from a pre-periods ledger (i.e. period 1). Recorded so the
# archive says how those bets were made; the code that made them no longer exists.
LEGACY_RULES = {
    "max_edge": None,
    "kelly_fraction": 0.25,
    "sizing": "fixed GBP 1,000 notional (scanner CLI default / UI box), never the live bankroll",
    "pnl_basis": "gross -- 5% Betfair commission NOT deducted from winnings",
}


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _registry_path(ledger_dir):
    return Path(ledger_dir) / "periods" / "periods.json"


def _git_info():
    """Commit the period runs on (+ whether the tree had uncommitted changes). None if no git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return None


def _model_file_times(processed_dir=Path("data/processed")):
    """Last-modified time of each format's deployed win-prob model -- the models live in
    gitignored data/, so the git commit alone doesn't say which models a period ran on."""
    from src.data_processing.format_spec import ACTIVE_FORMATS

    out = {}
    for fmt in ACTIVE_FORMATS:
        p = Path(processed_dir) / f"{fmt}_xgb_models.pkl"
        if p.exists():
            out[fmt] = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    return out


def current_rules():
    """Snapshot of the betting rules the code is applying right now."""
    from src.betting import match_time_scanner as mts
    from src.betting.value_detector import ValueDetector

    vd = ValueDetector()
    return {
        "max_edge": vd.max_edge,
        "min_edge": mts.MIN_EDGE,
        "kelly_fraction": mts.KELLY_FRACTION,
        "sizing": "fraction of the bet's own book's current settled bankroll; no new bets once it is <= 0",
        "pnl_basis": f"net -- {vd.commission:.0%} Betfair commission deducted from winnings",
        "eligibility": "Test-nation T20I/ODI + IPL, WPL, BBL, WBBL, PSL, SA20, CPL, WCPL, MLC, The Hundred (men's + women's)",
        "timing": (f"one decision per fixture, the moment both XIs are announced (watched from "
                   f"{mts.XI_LOOKAHEAD_H:.0f}h out; every {mts.FAST_POLL_S}s in the last "
                   f"{mts.FAST_POLL_WINDOW_MIN:.0f} min); no XIs by the start -> no bet"),
        "team_news": "priced with both announced XIs (ESPN) as squad Elo; no confirmed XI -> no bet",
        "model_files": _model_file_times(),
    }


def _summaries(log_path, entry):
    """Frozen closing summary: combined, per book, and per format (model)."""
    from src.betting.bet_tracker import BetTracker

    books = entry.get("books")
    t = BetTracker(log_path=log_path, starting_bankroll=entry["starting_bankroll"], books=books)
    out = t.get_summary()
    if books:
        out["books"] = {b: t.get_summary(book=b) for b in books}
    out["by_format"] = t.get_breakdown()
    return out


def load_registry(ledger_dir=DEFAULT_LEDGER_DIR):
    """Returns the registry dict. Bootstraps (in memory only) period 1 if none exists."""
    path = _registry_path(ledger_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "active": {
            "id": 1,
            "name": "Period 1",
            "notes": "",
            "started_at": None,  # filled from the first bet when archived
            "starting_bankroll": DEFAULT_STARTING_BANKROLL,
            "git": None,
            "rules": LEGACY_RULES,
        },
        "archived": [],
    }


def _save_registry(registry, ledger_dir):
    path = _registry_path(ledger_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def active_period(ledger_dir=DEFAULT_LEDGER_DIR):
    return load_registry(ledger_dir)["active"]


def list_periods(ledger_dir=DEFAULT_LEDGER_DIR):
    """All periods, newest first, each tagged with "active": bool."""
    reg = load_registry(ledger_dir)
    out = [{**reg["active"], "active": True}]
    out += [{**p, "active": False} for p in sorted(reg["archived"], key=lambda p: p["id"], reverse=True)]
    return out


def get_period(period_id, ledger_dir=DEFAULT_LEDGER_DIR):
    """Returns (entry, ledger_path, is_active) for a period id. Raises KeyError if unknown."""
    reg = load_registry(ledger_dir)
    ledger_dir = Path(ledger_dir)
    if period_id is None or int(period_id) == int(reg["active"]["id"]):
        return reg["active"], ledger_dir / MAIN_LEDGER, True
    for p in reg["archived"]:
        if int(p["id"]) == int(period_id):
            return p, ledger_dir / "periods" / p["files"][MAIN_LEDGER], False
    raise KeyError(f"No betting period with id {period_id}")


def _read_ledger(path):
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"event_id": str, "market_id": str, "selection_id": str})


def start_new_period(
    name,
    notes="",
    starting_bankroll=DEFAULT_STARTING_BANKROLL,
    ledger_dir=DEFAULT_LEDGER_DIR,
    allow_pending=False,
    previous_name=None,
    previous_notes=None,
):
    """Archives the active period's ledger(s) and starts a fresh, empty ledger.

    Args:
        name: Name for the NEW period (e.g. "Period 2 -- 10% edge cap").
        notes: What changed / what this period is testing.
        starting_bankroll: Bankroll the new period starts from.
        allow_pending: By default refuse while bets are still pending, because pending bets
            would be frozen unsettled in the archive. Pass True to accept that.
        previous_name / previous_notes: Optionally (re)label the period being closed.

    Returns: (archived_entry, new_active_entry)
    """
    from src.betting.bet_tracker import BetTracker

    ledger_dir = Path(ledger_dir)
    reg = load_registry(ledger_dir)
    old = dict(reg["active"])

    if not str(name or "").strip():
        raise ValueError("A name for the new period is required.")
    if float(starting_bankroll) <= 0:
        raise ValueError("Starting bankroll must be positive.")

    # Refuse while bets are unsettled -- they would never be settled once archived.
    pending = 0
    for fname in LEDGER_FILES:
        df = _read_ledger(ledger_dir / fname)
        if not df.empty and "result" in df.columns:
            pending += int((df["result"] == "pending").sum())
    if pending and not allow_pending:
        raise RuntimeError(
            f"{pending} bet(s) in the current period are still pending. Wait for them to settle "
            f"(or run scripts/reconcile_legacy_bets.py), or pass allow_pending=True to archive "
            f"them unsettled."
        )

    archive_rel = f"period_{int(old['id']):02d}"
    archive_dir = ledger_dir / "periods" / archive_rel
    if archive_dir.exists():
        raise FileExistsError(f"Archive folder already exists: {archive_dir}")

    # 1. Copy ledgers into the archive.
    archive_dir.mkdir(parents=True)
    files = {}
    for fname in LEDGER_FILES:
        src = ledger_dir / fname
        if src.exists():
            shutil.copy2(src, archive_dir / fname)
            files[fname] = f"{archive_rel}/{fname}"
    if MAIN_LEDGER not in files:
        # Period with no main ledger at all -- archive an empty one so lookups still work.
        pd.DataFrame(columns=BetTracker.COLUMNS).to_csv(archive_dir / MAIN_LEDGER, index=False)
        files[MAIN_LEDGER] = f"{archive_rel}/{MAIN_LEDGER}"

    # 2. Freeze the closing summary.
    main_df = _read_ledger(archive_dir / MAIN_LEDGER)
    summary = _summaries(archive_dir / MAIN_LEDGER, old)
    first_bet = last_bet = None
    if not main_df.empty and "timestamp" in main_df.columns:
        ts = main_df["timestamp"].dropna().astype(str).sort_values()
        if len(ts):
            first_bet, last_bet = ts.iloc[0], ts.iloc[-1]

    archived = {
        **old,
        "name": previous_name or old.get("name"),
        "notes": previous_notes if previous_notes is not None else old.get("notes", ""),
        "started_at": old.get("started_at") or first_bet,
        "ended_at": _now_iso(),
        "first_bet_at": first_bet,
        "last_bet_at": last_bet,
        "files": files,
        "summary": summary,
    }

    # 3. Reset the live ledgers. If a file is locked (open in Excel) roll the archive back.
    try:
        pd.DataFrame(columns=BetTracker.COLUMNS).to_csv(ledger_dir / MAIN_LEDGER, index=False)
        for fname in LEDGER_FILES:
            if fname != MAIN_LEDGER and (ledger_dir / fname).exists():
                (ledger_dir / fname).unlink()
        stale = ledger_dir / "bet_log_latest.csv"  # BetTracker's locked-file fallback
        if stale.exists():
            shutil.move(str(stale), str(archive_dir / "bet_log_latest.csv"))
    except PermissionError as e:
        # Restore the main ledger from the archive copy before bailing out.
        shutil.copy2(archive_dir / MAIN_LEDGER, ledger_dir / MAIN_LEDGER)
        shutil.rmtree(archive_dir, ignore_errors=True)
        raise PermissionError(
            f"Could not reset the ledger ({e}). Close bet_log.csv if it is open in Excel and retry."
        ) from e

    # 4. Record the new active period.
    new_active = {
        "id": int(old["id"]) + 1,
        "name": str(name).strip(),
        "notes": str(notes or ""),
        "started_at": _now_iso(),
        "starting_bankroll": float(starting_bankroll),
        "books": list(DEFAULT_BOOKS),
        "git": _git_info(),
        "rules": current_rules(),
    }
    reg["archived"] = [p for p in reg.get("archived", []) if int(p["id"]) != int(old["id"])] + [archived]
    reg["active"] = new_active
    _save_registry(reg, ledger_dir)
    return archived, new_active


def amend_active_period(name=None, notes=None, starting_bankroll=None, books=DEFAULT_BOOKS,
                        ledger_dir=DEFAULT_LEDGER_DIR):
    """Re-labels the ACTIVE period and refreshes its rules / git / model snapshot -- only while
    it has no bets or decisions at all, so a period's record is never re-described after the
    fact. Use it when the rules change before a period has started recording anything;
    otherwise start a new period."""
    ledger_dir = Path(ledger_dir)
    for fname in (MAIN_LEDGER, DECISIONS_LOG):
        if not _read_ledger(ledger_dir / fname).empty:
            raise RuntimeError(
                f"The active period already has entries in {fname}; start a new period instead."
            )
    reg = load_registry(ledger_dir)
    active = dict(reg["active"])
    if name is not None:
        active["name"] = str(name).strip()
    if notes is not None:
        active["notes"] = str(notes)
    if starting_bankroll is not None:
        active["starting_bankroll"] = float(starting_bankroll)
    active["books"] = list(books) if books else None
    active["started_at"] = _now_iso()
    active["git"] = _git_info()
    active["rules"] = current_rules()
    reg["active"] = active
    _save_registry(reg, ledger_dir)
    return active
