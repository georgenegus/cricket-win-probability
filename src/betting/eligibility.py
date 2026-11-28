"""
Which fixtures the match-time scanner is allowed to bet on
(markdowns/betting/match_time_betting_plan.md).

Paper betting is a test of MODEL QUALITY, so it is restricted to high-information fixtures
where ratings rest on plenty of top-level cricket and the market is liquid:

  * Internationals (T20I / ODI, men's and women's) between two of the 12 Test nations --
    senior sides only, so "England Lions", "India A", "Pakistan Shaheens", "Sri Lanka U19"
    are excluded by requiring each runner name to BE a Test nation (optionally + " W"/"Women").
  * Franchise leagues: IPL, WPL, BBL, WBBL, PSL, SA20, CPL, WCPL, MLC and The Hundred
    (men's and women's), identified by Betfair's competition name.

Period-1 paper trading showed why: its largest "edges" were associate and domestic fixtures
(Hong Kong v Thailand, Nepal Premier League, Syed Mushtaq Ali) where ratings are thin.
"""
import re
from typing import Iterable, Optional

TEST_NATIONS = frozenset({
    "england", "australia", "india", "pakistan", "south africa", "new zealand",
    "west indies", "sri lanka", "bangladesh", "zimbabwe", "afghanistan", "ireland",
})

INTERNATIONAL_FORMATS = frozenset({"t20", "od", "t20w", "odw"})

# key -> (label, competition-name regex, formats it may classify as). Women's editions are
# eligible too (WBBL / WPL / WCPL / Women's Hundred); each regex matches both editions' names.
LEAGUES = {
    "ipl": ("Indian Premier League", r"\bindian premier league\b|\bipl\b", {"t20"}),
    "wpl": ("Women's Premier League", r"\bwom[ae]n'?s premier league\b|\bwpl\b", {"t20w"}),
    "bbl": ("Big Bash League", r"\bbig bash\b|\bw?bbl\b", {"t20", "t20w"}),
    "psl": ("Pakistan Super League", r"\bpakistan super league\b|\bpsl\b", {"t20", "t20w"}),
    "sa20": ("SA20", r"\bsa ?20\b", {"t20", "t20w"}),
    "cpl": ("Caribbean Premier League", r"\bcaribbean premier league\b|\bw?cpl\b", {"t20", "t20w"}),
    "mlc": ("Major League Cricket", r"\bmajor league cricket\b|\bmlc\b", {"t20", "t20w"}),
    "hundred": ("The Hundred", r"\bhundred\b", {"hnd", "hndw"}),
}
_LEAGUE_RES = {k: re.compile(rx, re.IGNORECASE) for k, (_, rx, _) in LEAGUES.items()}

_WOMEN_SUFFIX = re.compile(r"\s*(?:\(w\)|\bw\b|\bwomen\b|\bwomens\b|\bwomen's\b)\s*$", re.IGNORECASE)


def _nation(runner_name: str) -> Optional[str]:
    """The Test nation a runner name denotes, or None. Exact match after stripping a
    women's suffix -- so "England Lions" / "India A" / "Sri Lanka U19" never qualify."""
    name = _WOMEN_SUFFIX.sub("", str(runner_name or "")).strip().lower()
    name = re.sub(r"\s+", " ", name)
    return name if name in TEST_NATIONS else None


def classify_eligibility(fmt: Optional[str], competition: str, runner_names: Iterable[str]) -> Optional[dict]:
    """Returns {"key", "label"} when a fixture is eligible for match-time betting, else None.

    fmt: the project format code from format_spec.classify_betfair_market() (None = unmodelled).
    competition: Betfair's competition name. runner_names: the two Betfair runner names.
    """
    if fmt is None:
        return None
    names = list(runner_names)
    if len(names) != 2:
        return None

    comp = str(competition or "")
    for key, (label, _, formats) in LEAGUES.items():
        if fmt in formats and _LEAGUE_RES[key].search(comp):
            return {"key": key, "label": label}

    if fmt in INTERNATIONAL_FORMATS:
        a, b = _nation(names[0]), _nation(names[1])
        if a and b and a != b:
            return {"key": "international", "label": "Test-nation international"}
    return None


# Cricsheet stores competitions as short codes, not Betfair's full names, so research that
# applies these rules to historical Cricsheet matches (e.g. scripts/build_betfair_odds.py,
# markdowns/betting/betfair_historical_research_plan.md) maps the codes explicitly. Codes seen
# in <fmt>_match_metadata.parquet since 2021: "ipl", "wpl", "bbl", "wbb" (WBBL), "psl",
# "sat" (SA20), "cpl", "mlc"; the Hundred's files store the format code "hnd".
CRICSHEET_LEAGUE_CODES = {
    "ipl": "ipl", "wpl": "wpl", "bbl": "bbl", "wbb": "bbl", "psl": "psl",
    "sat": "sa20", "cpl": "cpl", "wcpl": "cpl", "mlc": "mlc", "hnd": "hundred", "hndw": "hundred",
}


def classify_cricsheet_eligibility(fmt: Optional[str], competition_code: str, teams: Iterable[str]) -> Optional[dict]:
    """classify_eligibility() for a historical Cricsheet match (competition stored as a code)."""
    key = CRICSHEET_LEAGUE_CODES.get(str(competition_code or "").strip().lower())
    if fmt in ("hnd", "hndw"):
        key = "hundred"
    if key and fmt in LEAGUES[key][2]:
        return {"key": key, "label": LEAGUES[key][0]}
    return classify_eligibility(fmt, "", teams)
