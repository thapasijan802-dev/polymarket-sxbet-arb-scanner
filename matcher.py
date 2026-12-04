"""Slow-loop hybrid matcher: deterministic pre-filter + Gemini 2.5 Flash verification + SQLite persistence."""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
import logging
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import aiosqlite
from google import genai
from google.genai import types
import orjson

from config import Settings, get_settings
from models import CanonicalMarket, GeminiMatchResponse, MatchedPair
from venues.polymarket import PolymarketClient, PolymarketMarket
from venues.sxbet import SXBetClient, SXBetMarket

logger = logging.getLogger(__name__)

# Common team prefixes/suffixes stripped during deterministic name normalization
_STRIP_TOKENS = frozenset({
    "fc", "cf", "sc", "ac", "afc", "fk", "sk", "bk", "if", "cd", "ud", "sd",
    "rc", "sv", "tsv", "vfb", "vfl", "as", "ss", "us", "ca", "club", "de",
    "la", "el", "the", "team", "esports", "gaming", "gg",
    "hc", "hk", "ehc", "ifk", "ik", "pfk", "kf", "nk", "gk",
})

# Canonical team/franchise alias map (keys and values must be lowercase normalized)
TEAM_ALIASES: dict[str, str] = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "man city": "manchester city",
    "tottenham": "tottenham hotspur",
    "san antonio spurs": "san antonio spurs",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "psg": "paris saint germain",
    "paris sg": "paris saint germain",
    "inter": "inter milan",
    "internazionale": "inter milan",
    "atletico": "atletico madrid",
    "atleti": "atletico madrid",
    "bayern": "bayern munich",
    "bayern munchen": "bayern munich",
    "dortmund": "borussia dortmund",
    "bvb": "borussia dortmund",
    "la lakers": "los angeles lakers",
    "lakers": "los angeles lakers",
    "la clippers": "los angeles clippers",
    "clippers": "los angeles clippers",
    "okc": "oklahoma city thunder",
    "okc thunder": "oklahoma city thunder",
    "gsw": "golden state warriors",
    "warriors": "golden state warriors",
    "ny knicks": "new york knicks",
    "knicks": "new york knicks",
    "sixers": "philadelphia 76ers",
    "76ers": "philadelphia 76ers",
    "nuggets": "denver nuggets",
    "celtics": "boston celtics",
    "mavs": "dallas mavericks",
    "mavericks": "dallas mavericks",
    "athletic club": "athletic bilbao",
    "athletic bilbao": "athletic bilbao",
    "suwon bluewings": "suwon samsung bluewings",
    "jeonbuk motors": "jeonbuk hyundai motors",
    "ulsan hd": "ulsan hyundai",
    "al fateh saudi club": "al fateh",
    "omonoia leukosias": "omonia nicosia",
    "omonia": "omonia nicosia",
}

_SPORT_CANONICAL: dict[str, str] = {
    "nfl": "american_football",
    "cfb": "american_football",
    "ncaaf": "american_football",
    "ncaa football": "american_football",
    "college football": "american_football",
    "american football": "american_football",
    "cfl": "american_football",
    "soccer": "soccer",
    "epl": "soccer",
    "premier league": "soccer",
    "champions league": "soccer",
    "ucl": "soccer",
    "la liga": "soccer",
    "europa league": "soccer",
    "conference league": "soccer",
    "j league": "soccer",
    "j-league": "soccer",
    "saudi": "soccer",
    "swiss super league": "soccer",
    "scottish premiership": "soccer",
    "allsvenskan": "soccer",
    "eliteserien": "soccer",
    "primeira liga": "soccer",
    "eredivisie": "soccer",
    "k2-league": "soccer",
    "k1-league": "soccer",
    "bundesliga": "soccer",
    "serie a": "soccer",
    "ligue 1": "soccer",
    "mls": "soccer",
    "nba": "basketball",
    "cbb": "basketball",
    "cwbb": "basketball",
    "ncaa basketball": "basketball",
    "ncaab": "basketball",
    "basketball": "basketball",
    "euroleague": "basketball",
    "atp": "tennis",
    "wta": "tennis",
    "tennis": "tennis",
    "ufc": "mma",
    "mma": "mma",
    "mixed martial arts": "mma",
    "esports": "esports",
    "e sports": "esports",
    "cs2": "esports",
    "csgo": "esports",
    "counter-strike": "esports",
    "lol": "esports",
    "league of legends": "esports",
    "dota": "esports",
    "dota 2": "esports",
    "valorant": "esports",
    "starcraft": "esports",
    "rainbow six": "esports",
    "honor of kings": "esports",
    "nhl": "hockey",
    "khl": "hockey",
    "shl": "hockey",
    "hockey": "hockey",
    "ice hockey": "hockey",
    "mlb": "baseball",
    "baseball": "baseball",
    "volleyball": "volleyball",
    "table tennis": "table_tennis",
    "badminton": "badminton",
    "cricket": "cricket",
    "ipl": "cricket",
    "t20": "cricket",
    "darts": "darts",
    "boxing": "boxing",
    "rugby": "rugby",
    "rugby union": "rugby",
    "rugby league": "rugby",
    "handball": "handball",
    "chess": "chess",
    "snooker": "snooker",
    "afl": "afl",
    "golf": "golf",
    "crypto": "crypto",
    "bitcoin": "crypto",
    "football": "soccer",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_WHOLE_LINE_EXCL_RE = re.compile(r"(?:^|\s)[+-]?\d+\.0(?:\s|$)")
_FUTURES_EXCL_KEYWORDS = (
    "champion", "championship", "mvp", "relegated", "top 4", "winner of",
    "finals winner", "make the playoffs", "season", "award",
    "exact score", "halftime result", "toss match", "most sixes", "top batter",
    "goalscorer", "anytime goal", "to score", "2+ goals", "3+ goals",
    "clean sheet", "shots on target",
    "red card", "yellow card", "corners", "bookings",
    "rebounds", "assists", "3-pointers", "passing yards", "rushing yards",
    "receiving yards", "touchdown", "strikeouts", "home run", "double-double", "triple-double",
    "exact margin", "winning margin", "margin:",
    "first td", "anytime td", "td scorer", "team first", "first touchdown", "last touchdown",
)
_LINE_NUM_RE = re.compile(r"(?:^|\s)([+-]?\d+(?:\.\d+)?)(?=\s|$|:)")


_CITY_TOKEN_MAP: dict[str, str] = {
    "moskva": "moscow",
    "munchen": "munich",
    "koln": "cologne",
    "praha": "prague",
    "wien": "vienna",
    "lisboa": "lisbon",
    "kobenhavn": "copenhagen",
    "leukosias": "nicosia",
}


def normalize_name(name: str) -> str:
    """Normalize team/player names: ASCII-fold, lowercase, strip club affixes, apply city/alias maps."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    # Collapse punctuated initialisms like "L.A." -> "LA" or "D.C." -> "DC" before splitting
    compact = re.sub(r"\b([a-zA-Z])\.([a-zA-Z])\.", r"\1\2", folded)
    cleaned = _NON_ALNUM_RE.sub(" ", compact.lower())
    cleaned = re.sub(r"\bxxx([a-z0-9]+)xxx\b", r"\1", cleaned)
    raw_joined = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if raw_joined in TEAM_ALIASES:
        return TEAM_ALIASES[raw_joined]
    tokens = [
        _CITY_TOKEN_MAP.get(tok, tok)
        for tok in raw_joined.split(" ")
        if tok and tok not in _STRIP_TOKENS
    ]
    joined = " ".join(tokens)
    return TEAM_ALIASES.get(joined, joined)


def canonicalize_sport(raw_labels: list[str]) -> str:
    """Map venue sport/league labels into a canonical sport key (preferring specific leagues over 'Football')."""
    cleaned = [lbl.strip().lower() for lbl in raw_labels if lbl and lbl.strip()]
    # Pass 1: exact matches excluding generic 'football' so ['Football', 'NFL'] -> 'american_football'
    for low in cleaned:
        if low != "football" and low in _SPORT_CANONICAL:
            return _SPORT_CANONICAL[low]
    # Pass 2: substring matches prioritizing specific sports/leagues before generic 'football'
    for low in cleaned:
        for key, canon in _SPORT_CANONICAL.items():
            if key != "football" and key in low:
                return canon
    # Pass 3: fallback for generic 'football'
    for low in cleaned:
        if low == "football" or "football" in low:
            return "soccer"
    return "other"


def is_strict_half_line(line: float | None) -> bool:
    """Return True strictly for non-integer half-point lines (X.5); reject .0 integers & .25/.75 quarters."""
    if line is None:
        return False
    scaled = line * 2.0
    rounded = round(scaled)
    return abs(scaled - rounded) <= 1e-6 and (abs(int(rounded)) % 2 == 1)


def _is_half_or_binary_line(line: float | None) -> bool:
    """Allow moneyline (None) or strictly half-point lines (.5); reject whole (.0) and quarter (.25/.75) lines."""
    if line is None:
        return True
    return is_strict_half_line(line)


_FIRST_HALF_RE = re.compile(r"\b(?:1st\s+half|first\s+half|1h|h1|half\s*time|halftime|ht\s+result)\b", re.IGNORECASE)
_SECOND_HALF_RE = re.compile(r"\b(?:2nd\s+half|second\s+half|2h)\b", re.IGNORECASE)
_Q_PERIOD_RE = re.compile(r"\b(?:([1-4])(?:st|nd|rd|th)?\s+quarter|([1-4])q|q([1-4]))\b", re.IGNORECASE)
_P_PERIOD_RE = re.compile(r"\b(?:([1-3])(?:st|nd|rd)?\s+period|([1-3])p|p([1-3]))\b", re.IGNORECASE)
_SET_PERIOD_RE = re.compile(r"\b(?:set\s*([1-5])|([1-5])(?:st|nd|rd|th)\s+set)\b", re.IGNORECASE)
_MAP_PERIOD_RE = re.compile(r"\b(?:(?:map|game)\s*([1-5])|([1-5])(?:st|nd|rd|th)\s+map)\b", re.IGNORECASE)
_INNING_1_RE = re.compile(r"\b(?:1st\s+inning|first\s+inning|inning\s*1)\b", re.IGNORECASE)
_F5_RE = re.compile(r"\b(?:f5|first\s+5\s+innings|first\s+five)\b", re.IGNORECASE)

_FULL_MATCH_SCOPES = frozenset({"FULL_MATCH", "FULL_INCL_OT", "REGULATION", "FULL_REGULATION"})

_SX_ESPORTS_FULL_TYPES = frozenset({52, 1536, 3})
_SX_ESPORTS_MAP_TYPES: dict[int, str] = {
    13371: "MAP_1", 13378: "MAP_1", 13385: "MAP_1",
    13372: "MAP_2", 13379: "MAP_2", 13386: "MAP_2",
    13373: "MAP_3", 13380: "MAP_3", 13387: "MAP_3",
    13374: "MAP_4", 13381: "MAP_4", 13388: "MAP_4",
    13375: "MAP_5", 13382: "MAP_5", 13389: "MAP_5",
}
_SX_TENNIS_SET_TYPES: dict[int, str] = {202: "SET_1", 203: "SET_2", 204: "SET_3"}


def classify_period_scope(
    text: str,
    *,
    sport: str = "",
    market_type: int = 0,
    group1: str = "",
    sports_market_type: str = "",
    is_1x2_binary: bool = False,
) -> str:
    """Classify settlement timeframe so ``FULL_REGULATION`` never crosses with ``FULL_INCL_OT`` or sub-periods."""
    # 1. Explicit SX Bet numeric market_type IDs take highest precedence
    if market_type > 0:
        if sport == "esports":
            if market_type in _SX_ESPORTS_MAP_TYPES:
                return _SX_ESPORTS_MAP_TYPES[market_type]
            if market_type in _SX_ESPORTS_FULL_TYPES:
                return "FULL_INCL_OT"
        elif sport == "tennis":
            if market_type in _SX_TENNIS_SET_TYPES:
                return _SX_TENNIS_SET_TYPES[market_type]
            if market_type in {52, 166, 201}:
                return "FULL_INCL_OT"
        elif sport in {"basketball", "american_football"}:
            if market_type in {63, 77, 53}:
                return "HALF_1"

    low = f"{text} {group1} {sports_market_type}".lower()
    if _FIRST_HALF_RE.search(low):
        return "HALF_1"
    if _SECOND_HALF_RE.search(low):
        return "HALF_2"
    qm = _Q_PERIOD_RE.search(low)
    if qm:
        idx = next(g for g in qm.groups() if g)
        return f"Q{idx}"
    pm = _P_PERIOD_RE.search(low)
    if pm:
        idx = next(g for g in pm.groups() if g)
        if sport in {"basketball", "american_football"}:
            return f"Q{idx}"
        return f"P{idx}"
    sm = _SET_PERIOD_RE.search(low)
    if sm:
        idx = next(g for g in sm.groups() if g)
        return f"SET_{idx}"
    mm = _MAP_PERIOD_RE.search(low)
    if mm:
        idx = next(g for g in mm.groups() if g)
        return f"MAP_{idx}"
    if _INNING_1_RE.search(low):
        return "INNING_1"
    if _F5_RE.search(low):
        return "F5"

    # No period words in text: venue-native SX type allowlist decides (covers Q1-Q3 / HALF_1 spreads &
    # totals whose outcome text has no period words, e.g. type 64 "Lakers -3.5" is Q1, not FULL_INCL_OT).
    if market_type > 0:
        row = SX_TYPE_ALLOWLIST.get(sport, {}).get(int(market_type))
        if row is not None:
            return row[1]

    # Never classify unverified SX Bet esports market types as FULL_MATCH/FULL_INCL_OT
    if sport == "esports" and market_type > 0 and market_type not in _SX_ESPORTS_FULL_TYPES:
        if any(k in low for k in ("series", "match winner", "bo1", "bo3", "bo5")):
            return "FULL_INCL_OT"
        return "UNKNOWN"

    if any(k in low for k in ("to advance", "qualify", "incl. ot", "including overtime", "incl ot")):
        return "FULL_INCL_OT"
    if (
        is_1x2_binary
        or (sport == "soccer" and market_type in {1, 2})
        or any(k in low for k in ("90 min", "regulation", "regular time", "60 min", "end in a draw", "3-way", "3 way", "btts", "both teams to score"))
    ):
        return "REGULATION"
    if sport in _NATURALLY_TWO_WAY_SPORTS:
        return "FULL_INCL_OT"
    if sport == "soccer":
        return "REGULATION"
    return "FULL_INCL_OT"


_SPREAD_TERM_RE = re.compile(r"([+-]\d+\.5)\b")


def _has_colon_subject_prop(question: str) -> bool:
    """Return True for Polymarket 'Player/Team Name: Stat O/U X.5' questions lacking 'vs' before ':'."""
    q_low = question.strip().lower()
    if any(kw in q_low for kw in _PLAYER_PROP_KEYWORDS):
        return True
    if ":" in q_low and ("o/u" in q_low or "over/under" in q_low):
        prefix = q_low.split(":", 1)[0].strip()
        if "vs" not in prefix and not prefix.startswith(
            ("games total", "match total", "total", "set ", "map ", "1st ", "2nd ", "3rd ", "4th ", "o/u")
        ):
            return True
    return False


def validate_spread_complement(poly_question: str, poly_outcome: str, sx_target_outcome: str) -> bool:
    """Ensure spread legs back opposite teams with opposite-sign equal-magnitude lines."""
    q_low = poly_question.lower()
    if "spread" not in q_low and "handicap" not in q_low and not _SPREAD_TERM_RE.search(poly_outcome):
        return True

    sx_sign_match = _SPREAD_TERM_RE.search(sx_target_outcome)
    if not sx_sign_match:
        return False
    sx_line = float(sx_sign_match.group(1))
    out_team = normalize_name(_SPREAD_TERM_RE.sub("", poly_outcome))
    sx_team = normalize_name(_SPREAD_TERM_RE.sub("", sx_target_outcome))

    if out_team and sx_team:
        if out_team == sx_team:
            return False
        out_toks = {t for t in out_team.split() if len(t) >= 3}
        sx_toks = {t for t in sx_team.split() if len(t) >= 3}
        if out_toks and sx_toks and (out_toks <= sx_toks or sx_toks <= out_toks):
            return False

    q_clean = re.sub(r"^(?:map\s+handicap|set\s+handicap|handicap|spread)\s*:\s*", "", poly_question.strip(), flags=re.IGNORECASE)
    q_all_signs = _SPREAD_TERM_RE.findall(q_clean)
    poly_out_sign = _SPREAD_TERM_RE.search(poly_outcome)

    # Multi-signed question (e.g. "Map Handicap: HT (-1.5) vs XMETA (+1.5)")
    if len(q_all_signs) >= 2 and "vs" in q_clean.lower():
        halves = re.split(r"\bvs\.?\b", q_clean, maxsplit=1, flags=re.IGNORECASE)
        parsed_halves: list[tuple[str, float]] = []
        for h in halves:
            hm = _SPREAD_TERM_RE.search(h)
            if hm:
                parsed_halves.append((_SPREAD_TERM_RE.sub("", h).strip(), float(hm.group(1))))
        if len(parsed_halves) == 2:
            # Verify sx_target agrees with the sign listed for SX's team on Polymarket
            # (Note: Poly leg + SX leg form a hedge iff SX's team sign matches SX's own target sign AND is opposite Poly's team sign)
            s_sx0 = _team_match_score(sx_target_outcome, parsed_halves[0][0]) if sx_team else 0.0
            s_sx1 = _team_match_score(sx_target_outcome, parsed_halves[1][0]) if sx_team else 0.0
            s_p0 = _team_match_score(poly_outcome, parsed_halves[0][0]) if out_team else 0.0
            s_p1 = _team_match_score(poly_outcome, parsed_halves[1][0]) if out_team else 0.0
            # Require unambiguous team-to-half alignment and exact sign agreement
            if s_sx0 >= 0.75 and s_sx1 < 0.3:
                if abs(sx_line - parsed_halves[0][1]) > 1e-6:
                    return False
                poly_line = float(poly_out_sign.group(1)) if poly_out_sign else parsed_halves[1][1]
                return abs(poly_line + sx_line) <= 1e-6 and s_p0 < 0.3
            if s_sx1 >= 0.75 and s_sx0 < 0.3:
                if abs(sx_line - parsed_halves[1][1]) > 1e-6:
                    return False
                poly_line = float(poly_out_sign.group(1)) if poly_out_sign else parsed_halves[0][1]
                return abs(poly_line + sx_line) <= 1e-6 and s_p1 < 0.3
            return False

    poly_sign_match = poly_out_sign or _SPREAD_TERM_RE.search(poly_question)
    if not poly_sign_match:
        return False

    poly_line = float(poly_sign_match.group(1))
    # If Polymarket question specifies single team A (-1.5) and poly_outcome is opponent team B,
    # flip poly_line sign to match poly_outcome's actual handicap.
    q_team_part = normalize_name(_SPREAD_TERM_RE.sub("", poly_question.replace("Spread:", "").replace("spread:", "")))
    if out_team and q_team_part and out_team not in q_team_part and out_team not in {"yes", "no"}:
        poly_line = -poly_line

    if abs(poly_line + sx_line) > 1e-6:
        return False
    return True


_NATURALLY_TWO_WAY_SPORTS = frozenset(
    {
        "basketball",
        "tennis",
        "mma",
        "esports",
        "american_football",
        "baseball",
        "volleyball",
        "table_tennis",
        "badminton",
        "cricket",
        "darts",
        "boxing",
        "chess",
        "snooker",
        "hockey",
    }
)
_SUBPERIOD_TERMS = (
    "1st half",
    "first half",
    "2nd half",
    "second half",
    "half time",
    "halftime",
    "1st quarter",
    "2nd quarter",
    "3rd quarter",
    "4th quarter",
    "1st period",
    "2nd period",
    "3rd period",
    "map 1",
    "map 2",
    "map 3",
    "set 1",
    "set 2",
    "1st set",
    "2nd set",
    "team total",
    "to advance",
    "qualify",
    "both teams to score",
    "btts",
    "clean sheet",
    "overtime only",
)
_SUBPERIOD_RE = re.compile(r"\b(1h|2h|1q|2q|3q|4q|q1|q2|q3|q4)\b", re.IGNORECASE)
# Period words are compared via normalized period_scope (so "1st Half" == "1H", "Q1" == "1st quarter").
# Only settlement-rule terms that are NOT a timeframe are still required to appear literally on both venues.
_SETTLEMENT_RULE_TERMS = tuple(
    t
    for t in _SUBPERIOD_TERMS
    if t in {"team total", "to advance", "qualify", "both teams to score", "btts", "clean sheet", "overtime only"}
)
_EURO_HANDICAP_RE = re.compile(
    r"\b(?:european\s+handicap|euro\s+handicap|3[\s-]?way\s+handicap|handicap\s*\(?3[\s-]?way\)?|eh)\b",
    re.IGNORECASE,
)


def is_european_3way_handicap(*texts: str) -> bool:
    """True for 3-way (European) handicaps, which carry a draw/tie-on-handicap leg and are never 2-way hedgeable."""
    joined = " ".join(t for t in texts if t)
    if _EURO_HANDICAP_RE.search(joined):
        return True
    low = joined.lower()
    return ("handicap" in low or "spread" in low) and bool(re.search(r"\b(?:draw|tie)\s*\(?[+-]?\d", low))


def subperiod_scope_mismatch(poly_text: str, sx_text: str, poly_scope: str, sx_scope: str) -> str:
    """Return a rejection reason when settlement-rule terms or normalized period scopes disagree, else ``""``."""
    for term in _SETTLEMENT_RULE_TERMS:
        if (term in poly_text) != (term in sx_text):
            return f"Settlement scope mismatch on {term!r}"
    if poly_scope == "UNKNOWN" or sx_scope == "UNKNOWN":
        return f"Unverified or UNKNOWN period_scope ({poly_scope} vs {sx_scope})"
    if (poly_scope in _FULL_MATCH_SCOPES) != (sx_scope in _FULL_MATCH_SCOPES):
        return f"Hard reject: full-match vs sub-period scope mismatch ({poly_scope} vs {sx_scope})"
    if poly_scope != sx_scope:
        return f"Period scope mismatch ({poly_scope} vs {sx_scope})"
    return ""
_SERIES_LEN_RE = re.compile(r"\b(bo1|bo3|bo5)\b", re.IGNORECASE)
_SUBGROUP_RE = re.compile(
    r"\b(women|women's|wnba|wncaa|u21|u20|u19|u18|u17|u23|ii|reserves?|b team|team b|esports)\b|\(\s*w\s*\)|(?<=[a-z0-9]{3})\s+(w)(?=\s|$)",
    re.IGNORECASE,
)


def _extract_subgroup_tags(text: str) -> set[str]:
    """Normalize gender/youth/reserve tags so SX '... W / U21 / Reserves' never cross senior teams."""
    tags: set[str] = set()
    low = text.lower().replace("serie b", " ").replace("ligue 2", " ")
    for m in _SUBGROUP_RE.finditer(low):
        raw = m.group(1) or m.group(2) or m.group(0)
        tok = raw.strip().strip("()").lower()
        if tok in {"w", "women", "women's", "wnba", "wncaa"}:
            tags.add("women")
        elif tok in {"reserve", "reserves"}:
            tags.add("reserves")
        elif tok in {"b team", "team b"}:
            tags.add("b_team")
        elif tok:
            tags.add(tok)
    return tags
_PLAYER_PROP_KEYWORDS = (
    "receptions o/u",
    "receiving yards",
    "rushing yards",
    "passing yards",
    "passing completions",
    "passing tds",
    "passing touchdowns",
    "rush attempts",
    "longest reception",
    "longest rush",
    "interceptions o/u",
    "kicking points",
    "anytime touchdown",
    "first touchdown",
    "assists o/u",
    "rebounds o/u",
    "points o/u",
    "three pointers",
    "blocks o/u",
    "steals o/u",
    "strikeouts o/u",
    "home runs",
    "fantasy points",
)
_GENERIC_TEAM_TOKENS = frozenset({
    "fc", "cf", "sc", "ac", "fk", "sk", "osc", "club", "team", "city", "united", "real",
    "del", "los", "las", "san", "van", "von", "csd", "cd", "ca", "atletico", "sporting",
})


def _distinctive_tokens(name: str) -> set[str]:
    return {t for t in normalize_name(name).split() if len(t) >= 3 and t not in _GENERIC_TEAM_TOKENS}


def _team_match_score(outcome_name: str, team_name: str) -> float:
    o_norm = normalize_name(_SPREAD_TERM_RE.sub("", outcome_name))
    t_norm = normalize_name(team_name)
    if not o_norm or not t_norm:
        return 0.0
    if o_norm == t_norm or o_norm in t_norm or t_norm in o_norm:
        return 1.0
    o_toks = _distinctive_tokens(o_norm)
    t_toks = _distinctive_tokens(t_norm)
    if not o_toks or not t_toks:
        return 0.0
    return len(o_toks & t_toks) / max(1, min(len(o_toks), len(t_toks)))


def _split_event_teams(event_title: str) -> tuple[str, str]:
    """Extract normalized (team_a, team_b) from an event title such as 'League: Team A vs. Team B'."""
    cleaned = event_title.strip()
    if ":" in cleaned and " vs" in cleaned.lower():
        before_vs, after_colon = cleaned.split(":", 1)
        if "vs" not in before_vs.lower():
            cleaned = after_colon.strip()
    parts = re.split(r"\s+(?:vs\.?|@|v\.?)\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        return normalize_name(parts[0]), normalize_name(parts[1])
    return normalize_name(cleaned), ""


def _extract_player_prop_details(text: str) -> tuple[str, str]:
    """Return ``(stat_type, player_name)`` when ``text`` describes a player prop, else ``('', '')``."""
    low = text.lower()
    stat_map = (
        ("receptions", "RECEPTIONS"),
        ("receiving yards", "RECEIVING_YARDS"),
        ("rushing yards", "RUSHING_YARDS"),
        ("passing yards", "PASSING_YARDS"),
        ("passing attempts", "PASSING_ATTEMPTS"),
        ("passing completions", "PASSING_COMPLETIONS"),
        ("passing tds", "PASSING_TOUCHDOWNS"),
        ("passing touchdowns", "PASSING_TOUCHDOWNS"),
        ("rush attempts", "RUSH_ATTEMPTS"),
        ("longest reception", "LONGEST_RECEPTION"),
        ("longest rush", "LONGEST_RUSH"),
        ("interceptions", "INTERCEPTIONS"),
        ("kicking points", "KICKING_POINTS"),
        ("anytime touchdown", "ANYTIME_TOUCHDOWN"),
        ("first touchdown", "FIRST_TOUCHDOWN"),
        ("touchdown", "TOUCHDOWNS"),
        ("assists", "ASSISTS"),
        ("rebounds", "REBOUNDS"),
        ("three pointers", "THREE_POINTERS"),
        ("blocks", "BLOCKS"),
        ("steals", "STEALS"),
        ("strikeouts", "STRIKEOUTS"),
        ("home runs", "HOME_RUNS"),
        ("fantasy points", "FANTASY_POINTS"),
        ("points + rebounds + assists", "PRA"),
        ("points o/u", "PLAYER_POINTS"),
        ("points", "PLAYER_POINTS"),
    )
    detected_stat = ""
    for kw, st in stat_map:
        if kw in low:
            detected_stat = st
            break
    player = ""
    if ":" in low:
        prefix, _, suffix = low.partition(":")
        pref_low = prefix.strip()
        if (
            not re.search(r"\b(?:vs\.?|v\.?)\b|@", pref_low)
            and not pref_low.startswith(
                ("games total", "match total", "total", "set ", "map ", "1st ", "2nd ", "3rd ", "4th ", "spread", "handicap", "o/u")
            )
        ):
            player = normalize_name(text.split(":", 1)[0].strip())
            if not detected_stat and re.search(r"\b(?:o/u|over/under|over|under)\b", suffix):
                detected_stat = "OTHER_PLAYER_PROP"
    if not detected_stat:
        return "", ""
    return detected_stat, player


def _canonical_total_stat_type(sport: str, raw_text: str, sx_market_type: int = 0) -> str:
    low = raw_text.lower()
    if sport == "tennis":
        if "total sets" in low or "sets o/u" in low or "(sets)" in low or sx_market_type == 165:
            return "TOTAL_SETS"
        return "TOTAL_GAMES"
    if sport == "esports":
        return "TOTAL_MAPS"
    if sport == "soccer":
        return "TOTAL_GOALS"
    return "TOTAL_POINTS"


def _extract_poly_team_total_target(poly: PolymarketMarket) -> str:
    """Return normalized team name if Polymarket question is a single-team O/U, else ``''``."""
    if not _is_polymarket_team_total(poly.question, poly.group_item_title):
        return ""
    q_sfx = poly.question.split(":", 1)[1].strip() if ":" in poly.question else poly.group_item_title.strip()
    team_part = re.split(r"\b(?:o/u|over/under|over|under|team total)\b", q_sfx, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return normalize_name(team_part)


def parse_poly_canonical(poly: PolymarketMarket, *, outcome_idx: int = 0) -> CanonicalMarket:
    """Parse a Polymarket binary market and selected leg into the strict canonical schema (all 8 families)."""
    sport = canonicalize_sport(poly.sport_tags + [poly.event_slug, poly.event_title])
    event_date_utc = datetime.fromtimestamp(poly.kickoff_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    team_a, team_b = _split_event_teams(poly.event_title)
    kind, line = _classify_poly_kind_and_line(poly)
    out_raw = poly.outcomes[outcome_idx] if 0 <= outcome_idx < len(poly.outcomes) else ""
    out_low = out_raw.strip().lower()
    poly_outs = [o.strip().lower() for o in poly.outcomes]
    q_low = poly.question.lower()

    poly_smt = str(getattr(poly, "sports_market_type", "") or "")

    # 1. Both Teams To Score (BTTS)
    if poly_outs == ["yes", "no"] and ("both teams to score" in q_low or re.search(r"\bbtts\b", q_low)):
        p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt, is_1x2_binary=True)
        return CanonicalMarket(
            sport=sport,
            league=" ".join(poly.sport_tags[:2]),
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="OTHER",
            stat_type="BTTS",
            line=None,
            outcome_side="YES" if out_low == "yes" else "NO",
            player_name="",
            market_family="BTTS",
            period_scope=p_scope,
            target_entity="BTTS",
        )

    # 2. Player Props (Over/Under .5)
    prop_stat, prop_player = _extract_player_prop_details(poly.question)
    if prop_stat or _has_colon_subject_prop(poly.question):
        p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt)
        m_type: Any = "PLAYER_PROP"
        s_type = prop_stat or "OTHER_PLAYER_PROP"
        if out_low == "over" or out_low.startswith("over "):
            o_side = "OVER"
        elif out_low == "under" or out_low.startswith("under "):
            o_side = "UNDER"
        else:
            o_side = f"RAW:{out_low}"
        return CanonicalMarket(
            sport=sport,
            league=" ".join(poly.sport_tags[:2]),
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type=m_type,
            stat_type=s_type,
            line=line,
            outcome_side=o_side,
            player_name=prop_player,
            market_family="PLAYER_PROP_HALF",
            period_scope=p_scope,
            target_entity=prop_player,
        )

    # 3. Single-Team Totals vs Full Game Totals
    if kind == "total":
        tt_target = _extract_poly_team_total_target(poly)
        p_scope = classify_period_scope(f"{poly.question} {poly.group_item_title}", sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt, market_type=2 if sport == "soccer" else 28)
        s_type = _canonical_total_stat_type(sport, f"{poly.question} {poly.group_item_title}")
        if out_low == "over" or out_low.startswith("over "):
            o_side = "OVER"
        elif out_low == "under" or out_low.startswith("under "):
            o_side = "UNDER"
        else:
            o_side = f"RAW:{out_low}"
        return CanonicalMarket(
            sport=sport,
            league=" ".join(poly.sport_tags[:2]),
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="GAME_TOTAL",
            stat_type="TEAM_TOTAL" if tt_target else s_type,
            line=line,
            outcome_side=o_side,
            player_name="",
            market_family="TEAM_TOTAL_HALF" if tt_target else "TOTAL_HALF",
            period_scope=p_scope,
            target_entity=tt_target,
        )

    # 4. Spread / Handicap (.5)
    if kind == "spread":
        m_type = "SPREAD"
        p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt)
        if sport == "tennis":
            s_type = "SET_HANDICAP" if ("set handicap" in q_low or "sets" in q_low) else "GAME_HANDICAP"
        elif sport == "esports":
            s_type = "MAP_HANDICAP"
        else:
            s_type = "SPREAD"
        t_clean = normalize_name(_SPREAD_TERM_RE.sub("", out_raw))
        o_side = f"TEAM:{t_clean}"
        return CanonicalMarket(
            sport=sport,
            league=" ".join(poly.sport_tags[:2]),
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type=m_type,
            stat_type=s_type,
            line=line,
            outcome_side=o_side,
            player_name="",
            market_family="SPREAD_HALF",
            period_scope=p_scope,
            target_entity=t_clean,
        )

    # 5. Moneyline / Binary 1X2 / Generic Binary Event Yes-No
    m_type = "MONEYLINE"
    if poly_outs == ["yes", "no"]:
        is_draw_q = ("draw" in q_low or "tie" in q_low) and ("end in a draw" in q_low or "end in a tie" in q_low or poly.group_item_title.strip().lower() == "draw")
        if is_draw_q:
            p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt, is_1x2_binary=True)
            return CanonicalMarket(
                sport=sport,
                league=" ".join(poly.sport_tags[:2]),
                event_date_utc=event_date_utc,
                team_a=team_a,
                team_b=team_b,
                market_type="MONEYLINE",
                stat_type="DOUBLE_CHANCE_NOT",
                line=None,
                outcome_side="YES:DRAW" if out_low == "yes" else "NO:DRAW",
                player_name="",
                market_family="BINARY_1X2_LEG",
                period_scope=p_scope,
                target_entity="DRAW",
            )
        is_win_q = "win" in q_low or "to beat" in q_low or sport == "soccer"
        if is_win_q:
            p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt, is_1x2_binary=True)
            ent = normalize_name(poly.group_item_title or poly.question)
            return CanonicalMarket(
                sport=sport,
                league=" ".join(poly.sport_tags[:2]),
                event_date_utc=event_date_utc,
                team_a=team_a,
                team_b=team_b,
                market_type="MONEYLINE",
                stat_type="DOUBLE_CHANCE_NOT",
                line=None,
                outcome_side=f"YES:{ent}" if out_low == "yes" else f"NO:{ent}",
                player_name="",
                market_family="BINARY_1X2_LEG",
                period_scope=p_scope,
                target_entity=ent,
            )
        p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt)
        ent = normalize_name(poly.question)
        return CanonicalMarket(
            sport=sport,
            league=" ".join(poly.sport_tags[:2]),
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="MONEYLINE",
            stat_type="BINARY_YES_NO_EVENT",
            line=None,
            outcome_side="YES" if out_low == "yes" else "NO",
            player_name="",
            market_family="BINARY_YES_NO_EVENT",
            period_scope=p_scope,
            target_entity=ent,
        )

    p_scope = classify_period_scope(poly.question, sport=sport, group1=poly.group_item_title, sports_market_type=poly_smt)
    t_norm = normalize_name(out_raw)
    return CanonicalMarket(
        sport=sport,
        league=" ".join(poly.sport_tags[:2]),
        event_date_utc=event_date_utc,
        team_a=team_a,
        team_b=team_b,
        market_type=m_type,
        stat_type="MATCH_WINNER",
        line=None,
        outcome_side=f"TEAM:{t_norm}",
        player_name="",
        market_family="MONEYLINE_2WAY",
        period_scope=p_scope,
        target_entity=t_norm,
    )


def parse_sx_canonical(sx: SXBetMarket, *, sx_side: int = 1) -> CanonicalMarket:
    """Parse an SX Bet market and selected taker leg into the strict canonical schema (all 8 families)."""
    sport = canonicalize_sport([sx.sport_label, sx.league_label])
    event_date_utc = datetime.fromtimestamp(sx.kickoff_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    team_a = normalize_name(sx.team_one_name)
    team_b = normalize_name(sx.team_two_name)
    kind, line = _classify_sx_kind_and_line(sx)
    o1_low = sx.outcome_one_name.strip().lower()
    o2_low = sx.outcome_two_name.strip().lower()
    target_raw = sx.outcome_one_name if sx_side == 1 else sx.outcome_two_name
    target_low = target_raw.strip().lower()
    both_out = f"{o1_low} {o2_low}"
    sx_group1 = str(getattr(sx, "group1", "") or "")

    # 1. BTTS
    if "both teams to score" in both_out or re.search(r"\bbtts\b", both_out):
        p_scope = classify_period_scope(both_out, sport=sport, market_type=sx.market_type, group1=sx_group1, is_1x2_binary=True)
        return CanonicalMarket(
            sport=sport,
            league=sx.league_label,
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="OTHER",
            stat_type="BTTS",
            line=None,
            outcome_side="NO" if target_low.endswith(" - no") or target_low == "no" else "YES",
            player_name="",
            market_family="BTTS",
            period_scope=p_scope,
            target_entity="BTTS",
        )

    # 2. Named Over/Under or Player Props (distinguish Team Total vs Player Prop cleanly)
    is_named_sx_ou = sx.line is not None and ("over" in o1_low or "under" in o1_low) and not o1_low.startswith(("over", "under"))
    prop_stat, _ = _extract_player_prop_details(both_out)
    p_scope = classify_period_scope(both_out, sport=sport, market_type=sx.market_type, group1=sx_group1, is_1x2_binary=(sx.market_type == 1))

    if is_named_sx_ou and not prop_stat and sx.market_type not in {995, 1196, 1200, 2400}:
        subj_raw = re.split(r"\s+(?:over|under)\b", sx.outcome_one_name, maxsplit=1, flags=re.IGNORECASE)[0]
        subj_norm = normalize_name(subj_raw)
        if subj_norm and (
            (team_a and _team_match_score(subj_norm, team_a) >= 0.85)
            or (team_b and _team_match_score(subj_norm, team_b) >= 0.85)
        ):
            o_side = "OVER" if "over" in target_low else ("UNDER" if "under" in target_low else f"RAW:{target_low}")
            return CanonicalMarket(
                sport=sport,
                league=sx.league_label,
                event_date_utc=event_date_utc,
                team_a=team_a,
                team_b=team_b,
                market_type="GAME_TOTAL",
                stat_type="TEAM_TOTAL",
                line=line,
                outcome_side=o_side,
                player_name="",
                market_family="TEAM_TOTAL_HALF",
                period_scope=p_scope,
                target_entity=subj_norm,
            )

    if sx.market_type in {995, 1196, 1200, 2400} or is_named_sx_ou or prop_stat:
        player_raw = re.split(r"\s+(?:over|under|- yes|- no)\b", sx.outcome_one_name, maxsplit=1, flags=re.IGNORECASE)[0]
        s_type = prop_stat or f"SX_PROP_{sx.market_type}"
        o_side = "OVER" if "over" in target_low else ("UNDER" if "under" in target_low else ("YES" if target_low.endswith(" - yes") else ("NO" if target_low.endswith(" - no") else f"RAW:{target_low}")))
        p_norm = normalize_name(player_raw)
        return CanonicalMarket(
            sport=sport,
            league=sx.league_label,
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="PLAYER_PROP",
            stat_type=s_type,
            line=line,
            outcome_side=o_side,
            player_name=p_norm,
            market_family="PLAYER_PROP_HALF",
            period_scope=p_scope,
            target_entity=p_norm,
        )

    # 3. Generic Yes / No binary event (e.g., Overtime - Yes / Overtime - No)
    if (o1_low.endswith(" - yes") and o2_low.endswith(" - no")) or (o1_low in {"yes", "no"} and o2_low in {"yes", "no"}):
        ent = normalize_name(re.sub(r"\s*-\s*(?:yes|no)$", "", sx.outcome_one_name, flags=re.IGNORECASE))
        return CanonicalMarket(
            sport=sport,
            league=sx.league_label,
            event_date_utc=event_date_utc,
            team_a=team_a,
            team_b=team_b,
            market_type="MONEYLINE",
            stat_type="BINARY_YES_NO_EVENT",
            line=None,
            outcome_side="YES" if ("yes" in target_low) else "NO",
            player_name="",
            market_family="BINARY_YES_NO_EVENT",
            period_scope=p_scope,
            target_entity=ent,
        )

    if kind == "total":
        m_type: Any = "GAME_TOTAL"
        s_type = _canonical_total_stat_type(sport, both_out, sx.market_type)
        o_side = "OVER" if "over" in target_low else ("UNDER" if "under" in target_low else f"RAW:{target_low}")
        fam = "TOTAL_HALF"
        t_ent = ""
    elif kind == "spread":
        m_type = "SPREAD"
        if sport == "tennis":
            s_type = "SET_HANDICAP" if ("(sets)" in o1_low or sx.market_type == 866) else "GAME_HANDICAP"
        elif sport == "esports":
            s_type = "MAP_HANDICAP"
        else:
            s_type = "SPREAD"
        t_ent = normalize_name(_SPREAD_TERM_RE.sub("", target_raw))
        o_side = f"TEAM:{t_ent}"
        fam = "SPREAD_HALF"
    else:
        m_type = "MONEYLINE"
        if o2_low.startswith("not ") or o1_low.startswith("not "):
            s_type = "DOUBLE_CHANCE_NOT"
            fam = "BINARY_1X2_LEG"
            if target_low.startswith("not "):
                base_clean = re.sub(r"\(.*?\)", "", target_low[4:]).strip()
                t_ent = "DRAW" if base_clean in {"tie", "draw"} else normalize_name(base_clean)
                o_side = f"NOT_TEAM:{t_ent}"
            else:
                base_clean = target_low.strip()
                t_ent = "DRAW" if base_clean in {"tie", "draw"} else normalize_name(target_raw)
                o_side = f"TEAM:{t_ent}"
        else:
            s_type = "MATCH_WINNER"
            fam = "MONEYLINE_2WAY"
            t_ent = normalize_name(target_raw)
            o_side = f"TEAM:{t_ent}"

    return CanonicalMarket(
        sport=sport,
        league=sx.league_label,
        event_date_utc=event_date_utc,
        team_a=team_a,
        team_b=team_b,
        market_type=m_type,
        stat_type=s_type,
        line=line,
        outcome_side=o_side,
        player_name="",
        market_family=fam,
        period_scope=p_scope,
        target_entity=t_ent,
    )


_OU_QUESTION_LINE_RE = re.compile(
    r"(?:o/u|over/under|total\s*(?:goals|points|games|sets|maps|kills)?)\s*[:=]?\s*(\d+\.\d+)",
    re.IGNORECASE,
)
_TOTAL_MARKER_RE = re.compile(r"\b(?:o/u|over/under|over|under|total|totals)\b", re.IGNORECASE)
_TOTAL_ALLOWED_WORDS = frozenset({
    "over", "under", "total", "totals", "goals", "goal", "points", "point",
    "games", "game", "sets", "set", "maps", "map", "kills", "kill", "rounds", "round",
    "corners", "corner", "cards", "card", "shots", "shot", "assists", "assist",
    "match", "full", "half", "quarter", "period", "innings", "inning",
    "1st", "2nd", "3rd", "4th", "5th", "incl", "inc", "ot", "overtime",
    "reg", "regular", "regulation", "time", "only", "both", "teams", "combined",
    "scored", "will", "there", "more", "than", "less", "o", "u",
    "fc", "fk", "cf", "sc", "ac", "afc", "sk", "bc", "hc", "ec",
})


def _is_polymarket_team_total(poly_question: str, group_item_title: str = "") -> bool:
    """Return True if a Polymarket O/U question targets a single team total rather than full-game total."""
    q_sfx = poly_question.split(":", 1)[1].strip() if ":" in poly_question else ""
    candidates = [c for c in (q_sfx, group_item_title.strip()) if c]
    if not candidates and "team total" in poly_question.lower():
        return True
    for cand in candidates:
        low = cand.lower()
        if "team total" in low:
            return True
        if "vs" not in low and _TOTAL_MARKER_RE.search(low):
            folded = unicodedata.normalize("NFKD", low).encode("ascii", "ignore").decode("ascii")
            words = re.findall(r"[a-z]{3,}", folded)
            leftover = [w for w in words if w not in _TOTAL_ALLOWED_WORDS]
            if leftover:
                return True
    return False


def infer_market_family(pair: MatchedPair) -> str:
    """Return canonical market_family string for a ``MatchedPair`` (compatible with legacy cached rows)."""
    if pair.market_family:
        return pair.market_family
    q_low = pair.poly_question.lower()
    o1_low = pair.sx_outcome_one.strip().lower()
    o2_low = pair.sx_outcome_two.strip().lower()
    p_out_low = pair.poly_outcome.strip().lower()
    both = f"{q_low} {o1_low} {o2_low}"
    if "both teams to score" in both or re.search(r"\bbtts\b", both):
        return "BTTS"
    prop_stat, _ = _extract_player_prop_details(f"{pair.poly_question} {pair.sx_outcome_one} {pair.sx_outcome_two}")
    if pair.sx_market_type in {995, 1196, 1200, 2400} or prop_stat or _has_colon_subject_prop(pair.poly_question):
        return "PLAYER_PROP_HALF"
    if _is_polymarket_team_total(pair.poly_question):
        return "TEAM_TOTAL_HALF"
    if pair.sx_line is not None:
        if o1_low.startswith(("over", "under")) or o2_low.startswith(("over", "under")) or p_out_low in {"over", "under"}:
            return "TOTAL_HALF"
        return "SPREAD_HALF"
    if o1_low.startswith("not ") or o2_low.startswith("not "):
        return "BINARY_1X2_LEG"
    if p_out_low in {"yes", "no"}:
        return "BINARY_YES_NO_EVENT"
    return "MONEYLINE_2WAY"


def infer_period_scope(pair: MatchedPair) -> str:
    """Return canonical period_scope for a ``MatchedPair``."""
    if pair.period_scope:
        return pair.period_scope
    is_1x2 = infer_market_family(pair) == "BINARY_1X2_LEG"
    return classify_period_scope(
        f"{pair.poly_question} {pair.sx_outcome_one} {pair.sx_outcome_two}",
        sport=pair.sport,
        market_type=pair.sx_market_type,
        is_1x2_binary=is_1x2,
    )


# ---------------------------------------------------------------------------
# Explicit settlement allowlists (zero fallback guessing)
# ---------------------------------------------------------------------------
# Every SX Bet ``type`` and Polymarket ``sportsMarketType`` must map to an exact canonical
# ``(market_family, period_scope, settlement_rule)``. Anything not listed is ``UNKNOWN`` and is
# hard-rejected by the matcher AND again by the executor right before Leg 1.
#
# SX Bet type IDs were audited against live ``GET /markets/active`` on 2026-12-01.
# ``live`` = observed live on that date; ``doc`` = SX's global type definition, applied to a sport
# that had no live markets that day (offseason/no fixtures). Report both separately.

UNKNOWN_SETTLEMENT: tuple[str, str, str] = ("UNKNOWN", "UNKNOWN", "UNKNOWN")
CANONICAL_MARKET_FAMILIES = frozenset(
    {"MONEYLINE_2WAY", "SPREAD_HALF", "TOTAL_HALF", "BTTS", "TO_ADVANCE", "BINARY_1X2_LEG"}
)
_LINE_FAMILIES = frozenset({"SPREAD_HALF", "TOTAL_HALF"})

_SCORE_UNIT: dict[str, str] = {
    "basketball": "POINTS",
    "american_football": "POINTS",
    "hockey": "GOALS",
    "baseball": "RUNS",
    "soccer": "GOALS",
}


def _sx_entries_us_team_sport(unit: str, *, with_subperiods: bool, provenance: str) -> dict[int, tuple[str, str, str, str]]:
    rows: dict[int, tuple[str, str, str, str]] = {
        226: ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER", provenance),
        28: ("TOTAL_HALF", "FULL_INCL_OT", f"TOTAL_{unit}", provenance),
        342: ("SPREAD_HALF", "FULL_INCL_OT", f"HANDICAP_{unit}", provenance),
    }
    if with_subperiods:
        # Sub-period moneylines (63 / 202-204) are deliberately EXCLUDED: a tied quarter/half voids on
        # SX (NO_CONTEST) but has no void path on Polymarket. Only .5 spreads/totals are safe.
        rows.update(
            {
                53: ("SPREAD_HALF", "HALF_1", f"HANDICAP_{unit}", provenance),
                77: ("TOTAL_HALF", "HALF_1", f"TOTAL_{unit}", provenance),
                64: ("SPREAD_HALF", "Q1", f"HANDICAP_{unit}", provenance),
                65: ("SPREAD_HALF", "Q2", f"HANDICAP_{unit}", provenance),
                66: ("SPREAD_HALF", "Q3", f"HANDICAP_{unit}", provenance),
                21: ("TOTAL_HALF", "Q1", f"TOTAL_{unit}", provenance),
                45: ("TOTAL_HALF", "Q2", f"TOTAL_{unit}", provenance),
                46: ("TOTAL_HALF", "Q3", f"TOTAL_{unit}", provenance),
            }
        )
    return rows


def _sx_winner_only(provenance: str) -> dict[int, tuple[str, str, str, str]]:
    return {52: ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER", provenance)}


# sport -> {sx_type: (market_family, period_scope, settlement_rule, provenance)}
SX_TYPE_ALLOWLIST: dict[str, dict[int, tuple[str, str, str, str]]] = {
    "basketball": _sx_entries_us_team_sport("POINTS", with_subperiods=True, provenance="live"),
    "american_football": _sx_entries_us_team_sport("POINTS", with_subperiods=True, provenance="live"),
    "hockey": _sx_entries_us_team_sport("GOALS", with_subperiods=False, provenance="live"),
    "baseball": _sx_entries_us_team_sport("RUNS", with_subperiods=False, provenance="doc"),
    "tennis": {
        52: ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER", "live"),
        165: ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_SETS", "live"),
        166: ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_GAMES", "live"),
        201: ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_GAMES", "live"),
        866: ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_SETS", "live"),
        202: ("MONEYLINE_2WAY", "SET_1", "WINNER", "live"),
        203: ("MONEYLINE_2WAY", "SET_2", "WINNER", "live"),
        204: ("MONEYLINE_2WAY", "SET_3", "WINNER", "live"),
    },
    "esports": {
        52: ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER", "live"),
        3: ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_MAPS", "live"),
        1536: ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_MAPS", "live"),
        13371: ("MONEYLINE_2WAY", "MAP_1", "WINNER", "live"),
        13372: ("MONEYLINE_2WAY", "MAP_2", "WINNER", "live"),
        13373: ("MONEYLINE_2WAY", "MAP_3", "WINNER", "live"),
        13374: ("MONEYLINE_2WAY", "MAP_4", "WINNER", "live"),
        13375: ("MONEYLINE_2WAY", "MAP_5", "WINNER", "live"),
        13378: ("SPREAD_HALF", "MAP_1", "HANDICAP_ROUNDS", "live"),
        13379: ("SPREAD_HALF", "MAP_2", "HANDICAP_ROUNDS", "live"),
        13380: ("SPREAD_HALF", "MAP_3", "HANDICAP_ROUNDS", "live"),
        13385: ("TOTAL_HALF", "MAP_1", "TOTAL_ROUNDS", "live"),
        13386: ("TOTAL_HALF", "MAP_2", "TOTAL_ROUNDS", "live"),
        13387: ("TOTAL_HALF", "MAP_3", "TOTAL_ROUNDS", "live"),
    },
    "soccer": {
        # type 52 on soccer is SX "12" = Draw No Bet (draw -> NO_CONTEST refund): NEVER allowlisted.
        1: ("BINARY_1X2_LEG", "REGULATION", "WIN_3WAY_LEG", "live"),
        2: ("TOTAL_HALF", "REGULATION", "TOTAL_GOALS", "live"),
        3: ("SPREAD_HALF", "REGULATION", "HANDICAP_GOALS", "live"),
        88: ("TO_ADVANCE", "FULL_INCL_OT", "ADVANCE", "doc"),
    },
    "mma": {
        52: ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER", "live"),
        29: ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_ROUNDS", "live"),
    },
    "boxing": _sx_winner_only("doc"),
    "volleyball": _sx_winner_only("doc"),
    "table_tennis": _sx_winner_only("doc"),
    "cricket": _sx_winner_only("doc"),
    "darts": _sx_winner_only("doc"),
    "snooker": _sx_winner_only("doc"),
}

_SMT_SUBPERIOD_RE = re.compile(r"^(q[1-4]|first_half|second_half)_(spreads|totals)$")
_SMT_ROUND_GAME_RE = re.compile(r"^round_(handicap|over_under)_game_([1-5])$")
_SMT_SCOPE_FROM_PREFIX = {"q1": "Q1", "q2": "Q2", "q3": "Q3", "q4": "Q4", "first_half": "HALF_1", "second_half": "HALF_2"}
_EXPLICIT_MAP_RE = re.compile(r"\b(?:map|game)\s*([1-5])\s*winner\b", re.IGNORECASE)
_EXPLICIT_SET_RE = re.compile(r"\bset\s*([1-5])\s*winner\b", re.IGNORECASE)
_REG_ONLY_TEXT_RE = re.compile(
    r"\b(?:regulation|regular\s+time|60\s*min(?:ute)?s?|48\s*min(?:ute)?s?|90\s*min(?:ute)?s?|3-way|three[-\s]way)\b",
    re.IGNORECASE,
)


def classify_sx_settlement(sport: str, sx_type: int, outcome_one: str = "", outcome_two: str = "") -> tuple[str, str, str]:
    """Return ``(market_family, period_scope, settlement_rule)`` for an allowlisted SX type, else UNKNOWN."""
    row = SX_TYPE_ALLOWLIST.get(sport, {}).get(int(sx_type or 0))
    if row is None:
        return UNKNOWN_SETTLEMENT
    fam, scope, rule = row[0], row[1], row[2]
    if fam == "BINARY_1X2_LEG" and (outcome_one or outcome_two):
        o1 = outcome_one.strip().lower()
        o2 = outcome_two.strip().lower()
        base = re.sub(r"\(.*?\)", "", o1).strip()
        if base in {"tie", "draw"} or o2.startswith(("not tie", "not draw")):
            rule = "DRAW_3WAY_LEG"
        elif not (o2.startswith("not ") or o1.startswith("not ")):
            return UNKNOWN_SETTLEMENT
    return fam, scope, rule


def _poly_unit_total(sport: str, text_low: str) -> str:
    if sport == "tennis":
        return "TOTAL_SETS" if "set" in text_low and "games" not in text_low else "TOTAL_GAMES"
    if sport == "volleyball":
        return "TOTAL_SETS" if "set" in text_low else "TOTAL_POINTS"
    if sport == "esports":
        return "TOTAL_ROUNDS" if "round" in text_low else ("UNKNOWN" if "kill" in text_low else "TOTAL_MAPS")
    if sport in _SCORE_UNIT:
        if any(k in text_low for k in ("corner", "card", "booking", "shots")):
            return "UNKNOWN"
        return f"TOTAL_{_SCORE_UNIT[sport]}"
    return "UNKNOWN"


def _poly_unit_handicap(sport: str, text_low: str) -> str:
    if sport in {"tennis", "volleyball"}:
        if "set" in text_low:
            return "HANDICAP_SETS"
        return "HANDICAP_GAMES" if sport == "tennis" else "UNKNOWN"
    if sport == "esports":
        return "HANDICAP_ROUNDS" if "round" in text_low else "HANDICAP_MAPS"
    if sport in _SCORE_UNIT:
        return f"HANDICAP_{_SCORE_UNIT[sport]}"
    return "UNKNOWN"


def classify_poly_settlement(
    sport: str,
    sports_market_type: str,
    question: str,
    group_item_title: str = "",
    outcomes: list[str] | None = None,
) -> tuple[str, str, str]:
    """Map a Polymarket ``sportsMarketType`` (+ question text) to canonical settlement, else UNKNOWN."""
    smt = (sports_market_type or "").strip().lower()
    if not smt:
        return UNKNOWN_SETTLEMENT
    text = f"{question} {group_item_title}"
    low = text.lower()
    outs = [o.strip().lower() for o in (outcomes or [])]
    is_yes_no = bool(outs) and set(outs) <= {"yes", "no"}
    full_scope = "REGULATION" if sport == "soccer" else "FULL_INCL_OT"

    if smt == "moneyline":
        if sport == "soccer":
            if not is_yes_no:
                return UNKNOWN_SETTLEMENT
            if "advance" in low or "qualify" in low:
                return ("TO_ADVANCE", "FULL_INCL_OT", "ADVANCE")
            if "draw" in low or "tie" in low:
                return ("BINARY_1X2_LEG", "REGULATION", "DRAW_3WAY_LEG")
            if re.search(r"\bwin\b", low):
                return ("BINARY_1X2_LEG", "REGULATION", "WIN_3WAY_LEG")
            return UNKNOWN_SETTLEMENT
        if is_yes_no:
            return UNKNOWN_SETTLEMENT
        if _REG_ONLY_TEXT_RE.search(low):
            return ("MONEYLINE_2WAY", "REGULATION", "WINNER")
        return ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER")

    if smt == "child_moneyline":
        if sport == "esports":
            m = _EXPLICIT_MAP_RE.search(text)
            return ("MONEYLINE_2WAY", f"MAP_{m.group(1)}", "WINNER") if m else UNKNOWN_SETTLEMENT
        return UNKNOWN_SETTLEMENT

    if smt in {"tennis_first_set_winner", "tennis_set_winner", "volleyball_set_winner"}:
        m = _EXPLICIT_SET_RE.search(text)
        if smt == "tennis_first_set_winner" and m is None:
            return ("MONEYLINE_2WAY", "SET_1", "WINNER")
        return ("MONEYLINE_2WAY", f"SET_{m.group(1)}", "WINNER") if m else UNKNOWN_SETTLEMENT

    if smt == "spreads":
        rule = _poly_unit_handicap(sport, low)
        return UNKNOWN_SETTLEMENT if rule == "UNKNOWN" else ("SPREAD_HALF", full_scope, rule)
    if smt == "totals":
        rule = _poly_unit_total(sport, low)
        return UNKNOWN_SETTLEMENT if rule == "UNKNOWN" else ("TOTAL_HALF", full_scope, rule)

    sub = _SMT_SUBPERIOD_RE.match(smt)
    if sub:
        scope = _SMT_SCOPE_FROM_PREFIX[sub.group(1)]
        if sport not in _SCORE_UNIT:
            return UNKNOWN_SETTLEMENT
        if sub.group(2) == "spreads":
            return ("SPREAD_HALF", scope, f"HANDICAP_{_SCORE_UNIT[sport]}")
        return ("TOTAL_HALF", scope, f"TOTAL_{_SCORE_UNIT[sport]}")

    if smt == "both_teams_to_score":
        return ("BTTS", "REGULATION", "BTTS") if sport == "soccer" else UNKNOWN_SETTLEMENT
    if smt == "both_teams_to_score_first_half":
        return ("BTTS", "HALF_1", "BTTS") if sport == "soccer" else UNKNOWN_SETTLEMENT
    if smt == "both_teams_to_score_second_half":
        return ("BTTS", "HALF_2", "BTTS") if sport == "soccer" else UNKNOWN_SETTLEMENT

    if smt == "map_handicap" and sport == "esports":
        return ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_MAPS")
    rg = _SMT_ROUND_GAME_RE.match(smt)
    if rg and sport == "esports":
        scope = f"MAP_{rg.group(2)}"
        return ("SPREAD_HALF", scope, "HANDICAP_ROUNDS") if rg.group(1) == "handicap" else ("TOTAL_HALF", scope, "TOTAL_ROUNDS")

    if sport == "tennis":
        if smt == "tennis_match_totals":
            return ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_GAMES")
        if smt == "tennis_set_totals":
            return ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_SETS")
        if smt == "tennis_set_handicap":
            return ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_SETS")
        if smt == "tennis_game_handicap":
            return ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_GAMES")
    if sport == "table_tennis":
        if smt == "table_tennis_match_totals":
            return ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_GAMES")
        if smt == "table_tennis_game_handicap":
            return ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_GAMES")
    if smt in {"to_advance", "soccer_to_advance", "to_qualify"}:
        return ("TO_ADVANCE", "FULL_INCL_OT", "ADVANCE")
    return UNKNOWN_SETTLEMENT


_POLY_QUESTION_LINE_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")
_DECIMAL_NUM_RE = re.compile(r"(?<![\d.])[+-]?\d+\.\d+(?![\d.])")


def _poly_question_lines(question: str) -> set[float]:
    return {abs(float(x)) for x in _POLY_QUESTION_LINE_RE.findall(question.replace(",", "")) if "." in x}


def extract_poly_line(question: str, group_item_title: str = "", gamma_line: float | None = None) -> float | None:
    """Exact absolute line for a Polymarket total/spread, or None (``UNKNOWN_LINE``) when ambiguous.

    Candidates come from Gamma's ``line`` field plus every decimal number in the question and
    ``groupItemTitle``; exactly ONE distinct absolute value must remain, else the line is unknown.
    """
    cands: set[float] = set()
    if gamma_line is not None:
        cands.add(round(abs(float(gamma_line)), 6))
    for txt in (question, group_item_title):
        for tok in _DECIMAL_NUM_RE.findall((txt or "").replace(",", "")):
            cands.add(round(abs(float(tok)), 6))
    if len(cands) != 1:
        return None
    return next(iter(cands))


def verify_line_parity(pair: MatchedPair) -> tuple[bool, str, str]:
    """For TOTAL_HALF / SPREAD_HALF: exact .5 line on BOTH venues with |poly| == |sx| (else reject).

    Returns ``(ok, reason, line_value_str)``.
    """
    if pair.sx_line is None or not math.isfinite(float(pair.sx_line)):
        return False, "UNKNOWN_LINE: SX Bet line missing", ""
    sx_abs = abs(float(pair.sx_line))
    if not is_strict_half_line(sx_abs):
        return False, f"Integer/quarter SX line rejected ({pair.sx_line})", ""
    for txt in (pair.sx_outcome_one, pair.sx_outcome_two, pair.sx_target_outcome_name):
        for tok in _DECIMAL_NUM_RE.findall(txt or ""):
            if abs(abs(float(tok)) - sx_abs) > 1e-6:
                return False, f"line_value mismatch inside SX outcomes ({txt!r} vs line {sx_abs})", ""
    poly_line = pair.poly_line
    if poly_line is None:
        poly_line = extract_poly_line(pair.poly_question, pair.poly_group_item_title, None)
    if poly_line is None:
        return False, f"UNKNOWN_LINE: no unambiguous Polymarket line in {pair.poly_question!r}", ""
    poly_abs = abs(float(poly_line))
    if not is_strict_half_line(poly_abs):
        return False, f"Integer/quarter Polymarket line rejected ({poly_line})", ""
    for txt in (pair.poly_question, pair.poly_group_item_title, pair.poly_outcome):
        for tok in _DECIMAL_NUM_RE.findall(txt or ""):
            if abs(abs(float(tok)) - poly_abs) > 1e-6:
                return False, f"line_value mismatch inside Polymarket text ({txt!r} vs line {poly_abs})", ""
    if abs(poly_abs - sx_abs) >= 1e-6:
        return False, f"line_value mismatch (Poly {poly_abs} vs SX {sx_abs})", ""
    return True, "OK", f"{sx_abs:.1f}"


SOCCER_3WAY_REJECT = "REJECT_SOCCER_3WAY_MISMATCH"
_PAREN_RE = re.compile(r"\(([^)]*)\)")
_POLY_WIN_Q_RE = re.compile(r"^\s*will\s+(.+?)\s+win\b", re.IGNORECASE)


def prove_soccer_1x2_mece(pair: MatchedPair) -> tuple[bool, str]:
    """Prove a soccer 3-way leg pair has mutually-exclusive, collectively-exhaustive payoff coverage.

    Accepted shapes (SX type=1 is always ``{P, Not P}`` where P is a team or Tie):
      * Poly YES on "Will A win?"        + SX taker "Not A"  -> A | (Draw or B)
      * Poly NO  on "Will A win?"        + SX taker "A"      -> (Draw or B) | A
      * Poly YES on "... end in a draw?" + SX taker "Not tie" -> Draw | (A or B)
      * Poly NO  on "... end in a draw?" + SX taker "Tie"     -> (A or B) | Draw
    Anything else (Poly team != SX base team, SX two-team outcomes, same-side legs,
    parenthetical naming the wrong opponent, advance/half/other props) is rejected.
    """
    o1 = pair.sx_outcome_one.strip()
    o2 = pair.sx_outcome_two.strip()
    if o2.lower().startswith("not ") and not o1.lower().startswith("not "):
        base, neg = o1, o2
    elif o1.lower().startswith("not ") and not o2.lower().startswith("not "):
        base, neg = o2, o1
    else:
        return False, f"{SOCCER_3WAY_REJECT}: SX outcomes are not a {{X, Not X}} complement ({o1!r}/{o2!r})"

    base_core = _PAREN_RE.sub("", base).strip()
    neg_core = _PAREN_RE.sub("", neg[4:]).strip()
    base_is_draw = base_core.lower() in {"tie", "draw"}
    if base_is_draw:
        if neg_core.lower() not in {"tie", "draw"}:
            return False, f"{SOCCER_3WAY_REJECT}: negation {neg!r} does not negate {base!r}"
    elif normalize_name(neg_core) != normalize_name(base_core):
        return False, f"{SOCCER_3WAY_REJECT}: negation {neg!r} does not negate {base!r}"

    ev_a, ev_b = _split_event_teams(pair.event_title)
    if not ev_a or not ev_b:
        return False, f"{SOCCER_3WAY_REJECT}: cannot resolve both teams from event {pair.event_title!r}"
    if not base_is_draw:
        s_a = _team_match_score(base_core, ev_a)
        s_b = _team_match_score(base_core, ev_b)
        if max(s_a, s_b) < 0.85 or min(s_a, s_b) >= 0.5:
            return False, f"{SOCCER_3WAY_REJECT}: SX base {base_core!r} is not uniquely one fixture team"
        other = ev_b if s_a >= s_b else ev_a
        paren = _PAREN_RE.search(neg)
        if paren:
            content = paren.group(1).lower()
            other_part = re.sub(r"\b(?:draw|tie|or|and)\b", " ", content).strip(" ,/")
            if not re.search(r"\b(?:draw|tie)\b", content) or (
                other_part and _team_match_score(other_part, other) < 0.7
            ):
                return False, f"{SOCCER_3WAY_REJECT}: negation note {paren.group(0)!r} must be Draw or {other!r}"

    q = pair.poly_question.strip()
    q_low = q.lower()
    if any(k in q_low for k in ("advance", "qualify", "half", "leading", "score first", "exact score", "margin")):
        return False, f"{SOCCER_3WAY_REJECT}: Polymarket proposition is not a full-time 3-way leg ({q!r})"
    p_out = pair.poly_outcome.strip().lower()
    if p_out not in {"yes", "no"}:
        return False, f"{SOCCER_3WAY_REJECT}: Polymarket outcome {pair.poly_outcome!r} is not Yes/No"

    if base_is_draw:
        if not ("end in a draw" in q_low or "end in a tie" in q_low):
            return False, f"{SOCCER_3WAY_REJECT}: SX Tie leg paired with non-draw question {q!r}"
        ta, tb = _team_match_score(q, ev_a), _team_match_score(q, ev_b)
        if max(ta, tb) < 0.85 or min(ta, tb) < 0.5:
            return False, f"{SOCCER_3WAY_REJECT}: draw question {q!r} does not name fixture {pair.event_title!r}"
    else:
        if "draw" in q_low or "tie" in q_low.split():
            return False, f"{SOCCER_3WAY_REJECT}: SX team leg paired with draw question {q!r}"
        m = _POLY_WIN_Q_RE.match(q)
        if not m:
            return False, f"{SOCCER_3WAY_REJECT}: Polymarket question is not 'Will <team> win' ({q!r})"
        poly_team = m.group(1)
        if _team_match_score(poly_team, base_core) < 0.85 or _team_match_score(poly_team, other) >= _team_match_score(poly_team, base_core):
            return False, (
                f"{SOCCER_3WAY_REJECT}: Polymarket team {poly_team!r} != SX base team {base_core!r} "
                "(Draw would lose both legs)"
            )

    taker = pair.sx_target_outcome_name.strip()
    sx_backs_neg = taker.lower().startswith("not ")
    sx_backs_base = (not sx_backs_neg) and normalize_name(_PAREN_RE.sub("", taker)) == normalize_name(base_core)
    if p_out == "yes" and sx_backs_neg:
        return True, "OK"
    if p_out == "no" and sx_backs_base:
        return True, "OK"
    return False, f"{SOCCER_3WAY_REJECT}: same-side or non-complementary legs (Poly {pair.poly_outcome!r} vs SX {taker!r})"


def verify_settlement_parity(pair: MatchedPair) -> tuple[bool, str, tuple[str, str, str, str]]:
    """Exact 4-field equality ``(market_family, period_scope, settlement_rule, line_value)`` across venues.

    Re-derived from venue-native identifiers (SX ``type`` + Polymarket ``sportsMarketType``) so a
    stored/cached ``MatchedPair`` can never smuggle a stale or guessed classification into execution.
    """
    empty = ("UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN")
    sx_key = classify_sx_settlement(pair.sport, pair.sx_market_type, pair.sx_outcome_one, pair.sx_outcome_two)
    if sx_key == UNKNOWN_SETTLEMENT:
        return False, f"UNKNOWN SX Bet type={pair.sx_market_type} for sport={pair.sport} (not allowlisted)", empty
    poly_key = classify_poly_settlement(
        pair.sport,
        pair.poly_sports_market_type,
        pair.poly_question,
        pair.poly_group_item_title,
        [pair.poly_outcome],
    )
    if poly_key == UNKNOWN_SETTLEMENT:
        return (
            False,
            f"UNKNOWN Polymarket sportsMarketType={pair.poly_sports_market_type or '<missing>'!r} for sport={pair.sport}",
            empty,
        )
    if "UNKNOWN" in sx_key or "UNKNOWN" in poly_key:
        return False, f"UNKNOWN canonical field (sx={sx_key}, poly={poly_key})", empty
    names = ("market_family", "period_scope", "settlement_rule")
    for idx, nm in enumerate(names):
        if sx_key[idx] != poly_key[idx]:
            return False, f"{nm} mismatch (Poly {poly_key[idx]} vs SX {sx_key[idx]})", empty
    fam, scope, rule = sx_key
    if fam not in CANONICAL_MARKET_FAMILIES:
        return False, f"Non-canonical market_family {fam}", empty
    if fam == "BINARY_1X2_LEG":
        mece_ok, mece_reason = prove_soccer_1x2_mece(pair)
        if not mece_ok:
            return False, mece_reason, empty

    if fam in _LINE_FAMILIES:
        line_ok, line_reason, line_val = verify_line_parity(pair)
        if not line_ok:
            return False, line_reason, empty
    else:
        if pair.sx_line is not None:
            return False, f"Unexpected numeric line {pair.sx_line} on {fam}", empty
        line_val = "NONE"

    if pair.market_family and pair.market_family not in {fam}:
        return False, f"pair.market_family ({pair.market_family}) != canonical {fam}", empty
    if pair.period_scope and pair.period_scope != scope:
        return False, f"pair.period_scope ({pair.period_scope}) != canonical {scope}", empty
    return True, "OK", (fam, scope, rule, line_val)


def stamp_settlement_fields(pair: MatchedPair, poly: PolymarketMarket) -> MatchedPair:
    """Attach Polymarket venue-native descriptors + canonical fields derived from the allowlists."""
    stamped = pair.model_copy(
        update={
            "poly_sports_market_type": str(getattr(poly, "sports_market_type", "") or ""),
            "poly_group_item_title": str(getattr(poly, "group_item_title", "") or ""),
            "poly_line": extract_poly_line(
                poly.question, str(getattr(poly, "group_item_title", "") or ""), getattr(poly, "line", None)
            ),
            "market_family": "",
            "period_scope": "",
        }
    )
    ok, _reason, key = verify_settlement_parity(stamped)
    if not ok:
        return stamped.model_copy(update={"market_family": "UNKNOWN", "period_scope": "UNKNOWN", "settlement_rule_code": "UNKNOWN"})
    return stamped.model_copy(update={"market_family": key[0], "period_scope": key[1], "settlement_rule_code": key[2]})


def is_sx_type_allowlisted(sport: str, sx_type: int, outcome_one: str = "", outcome_two: str = "") -> bool:
    return classify_sx_settlement(sport, sx_type, outcome_one, outcome_two) != UNKNOWN_SETTLEMENT


def is_poly_market_allowlisted(poly: PolymarketMarket, sport: str) -> bool:
    return (
        classify_poly_settlement(
            sport,
            str(getattr(poly, "sports_market_type", "") or ""),
            poly.question,
            poly.group_item_title,
            poly.outcomes,
        )
        != UNKNOWN_SETTLEMENT
    )


def verify_outcome_polarity(pair: MatchedPair, *, allow_spreads: bool = False) -> tuple[bool, str]:
    """Layer 3 mathematical proof that Polymarket and SX Bet taker outcomes are strict complements."""
    if pair.sx_side not in (1, 2):
        return False, f"Invalid sx_side={pair.sx_side!r}"
    if pair.sx_is_outcome_one_taker is not None and pair.sx_is_outcome_one_taker != (pair.sx_side == 1):
        return False, "SX taker outcome boolean diverges from sx_side"

    expected_sx_target = pair.sx_outcome_one if pair.sx_side == 1 else pair.sx_outcome_two
    if normalize_name(pair.sx_target_outcome_name) != normalize_name(expected_sx_target):
        return False, f"SX target mismatch ({pair.sx_target_outcome_name!r} != {expected_sx_target!r})"

    p_label = (pair.poly_outcome_label or pair.poly_outcome).strip()
    sx_label = (pair.sx_taker_outcome_label or pair.sx_target_outcome_name).strip()
    if pair.poly_outcome_label and pair.poly_outcome_label.strip() != pair.poly_outcome.strip():
        return False, f"Poly polarity label drift ({pair.poly_outcome_label!r} != {pair.poly_outcome!r})"
    if pair.sx_taker_outcome_label and pair.sx_taker_outcome_label.strip() != pair.sx_target_outcome_name.strip():
        return False, f"SX polarity label drift ({pair.sx_taker_outcome_label!r} != {pair.sx_target_outcome_name!r})"

    p_low = p_label.lower()
    s_low = sx_label.lower()
    fam = infer_market_family(pair)

    if fam in {"TOTAL_HALF", "TEAM_TOTAL_HALF", "PLAYER_PROP_HALF"}:
        if p_low.startswith("over") or p_low == "over":
            p_dir = "OVER"
        elif p_low.startswith("under") or p_low == "under":
            p_dir = "UNDER"
        elif p_low in {"yes", "no"} and fam == "PLAYER_PROP_HALF":
            p_dir = p_low.upper()
        else:
            p_dir = ""

        if "over" in s_low:
            s_dir = "OVER"
        elif "under" in s_low:
            s_dir = "UNDER"
        elif (s_low in {"yes", "no"} or s_low.endswith((" - yes", " - no"))) and fam == "PLAYER_PROP_HALF":
            s_dir = "NO" if (s_low == "no" or s_low.endswith(" - no")) else "YES"
        else:
            s_dir = ""

        if {p_dir, s_dir} not in ({"OVER", "UNDER"}, {"YES", "NO"}):
            return False, f"Non-opposing {fam} polarity ({p_label!r} vs {sx_label!r})"
        if {p_dir, s_dir} == {"OVER", "UNDER"} and not is_strict_half_line(pair.sx_line):
            return False, f"Non-half line {pair.sx_line!r} rejected in {fam}"
        return True, "OK"

    if fam == "SPREAD_HALF":
        if not allow_spreads:
            return False, "Spreads are disabled by runtime policy"
        if not is_strict_half_line(pair.sx_line):
            return False, f"Non-half spread line {pair.sx_line!r} rejected"
        if not validate_spread_complement(pair.poly_question, p_label, sx_label):
            return False, f"Spread complement failed ({p_label!r} vs {sx_label!r})"
        return True, "OK"

    if fam in {"BTTS", "BINARY_YES_NO_EVENT"}:
        p_yn = "YES" if p_low == "yes" else ("NO" if p_low == "no" else "")
        s_yn = "NO" if (s_low == "no" or s_low.endswith(" - no")) else ("YES" if (s_low == "yes" or s_low.endswith(" - yes")) else "")
        if {p_yn, s_yn} != {"YES", "NO"}:
            return False, f"Non-opposing {fam} polarity ({p_label!r} vs {sx_label!r})"
        return True, "OK"

    if fam == "BINARY_1X2_LEG":
        if p_low != "yes" or not s_low.startswith("not "):
            return False, f"Non-complementary 1X2 binary leg ({p_label!r} vs {sx_label!r})"
        return True, "OK"

    # MONEYLINE_2WAY
    other_sx = pair.sx_outcome_two if pair.sx_side == 1 else pair.sx_outcome_one
    score_same = _team_match_score(p_label, sx_label)
    score_opp = _team_match_score(p_label, other_sx)
    if score_opp < 0.75 or score_same >= score_opp:
        return False, f"Non-opposing moneyline polarity ({p_label!r} vs {sx_label!r})"
    return True, "OK"


def _attach_polarity_labels(pair: MatchedPair, *, fee_rate_bps: int = 0) -> MatchedPair:
    """Populate explicit Layer-3 polarity strings and fee metadata on ``pair``."""
    return pair.model_copy(
        update={
            "poly_outcome_label": pair.poly_outcome,
            "sx_taker_outcome_label": pair.sx_target_outcome_name,
            "sx_is_outcome_one_taker": (pair.sx_side == 1),
            "poly_fee_rate_bps": fee_rate_bps or pair.poly_fee_rate_bps,
        }
    )


def validate_matched_pair_fast(
    pair: MatchedPair,
    *,
    allow_player_props: bool = False,
    allow_spreads: bool = False,
) -> tuple[bool, str]:
    """Zero-I/O, microsecond-level runtime safety gate validating a ``MatchedPair`` before order submission."""
    if pair.sx_side not in (1, 2) or not pair.poly_token_id or not pair.sx_market_hash:
        return False, "Missing venue token/market identifier or invalid sx_side"
    if not pair.sport or pair.sport == "other":
        return False, f"Invalid canonical sport ({pair.sport!r})"
    ok_set, set_reason, _set_key = verify_settlement_parity(pair)
    if not ok_set:
        return False, f"Settlement parity reject: {set_reason}"

    expected_sx = pair.sx_outcome_one if pair.sx_side == 1 else pair.sx_outcome_two
    if normalize_name(pair.sx_target_outcome_name) != normalize_name(expected_sx):
        return False, f"SX side target mismatch ({pair.sx_target_outcome_name!r} != {expected_sx!r})"

    q_low = pair.poly_question.lower()
    o1_low = pair.sx_outcome_one.strip().lower()
    o2_low = pair.sx_outcome_two.strip().lower()
    p_out_low = pair.poly_outcome.strip().lower()
    sx_t_low = pair.sx_target_outcome_name.strip().lower()
    sx_text_raw = f"{o1_low} {o2_low}"
    is_btts = ("both teams to score" in q_low or re.search(r"\bbtts\b", q_low)) and (
        "both teams to score" in sx_text_raw or re.search(r"\bbtts\b", sx_text_raw)
    )
    is_poly_tt = _is_polymarket_team_total(pair.poly_question)
    is_sx_tt = (
        pair.sx_line is not None
        and ("over" in o1_low or "under" in o1_low)
        and not o1_low.startswith(("over", "under"))
        and pair.sx_market_type not in {995, 1196, 1200, 2400}
    )

    if not allow_player_props and not (is_poly_tt and is_sx_tt):
        prop_stat, _ = _extract_player_prop_details(f"{pair.poly_question} {pair.sx_outcome_one} {pair.sx_outcome_two}")
        if (
            pair.sx_market_type in {995, 1196, 1200, 2400}
            or prop_stat
            or _has_colon_subject_prop(pair.poly_question)
            or any(kw in q_low or kw in o1_low or kw in o2_low for kw in _PLAYER_PROP_KEYWORDS)
        ):
            return False, "Player props are disabled by strict matching policy"

    is_spread = (
        "spread" in q_low
        or "handicap" in q_low
        or bool(_SPREAD_TERM_RE.search(pair.poly_outcome))
        or (pair.sx_line is not None and not ("over" in o1_low or "under" in o1_low) and not ("over" in o2_low or "under" in o2_low))
    )
    if is_spread:
        if not allow_spreads:
            return False, "Spreads are disabled (restricted to 2-way Moneyline and Game Totals)"
        if is_european_3way_handicap(pair.poly_question, pair.poly_outcome, pair.sx_outcome_one, pair.sx_outcome_two):
            return False, "3-way European handicap rejected (not 2-way hedgeable)"
        if not is_strict_half_line(pair.sx_line):
            return False, f"Whole/quarter spread line rejected ({pair.sx_line})"
        if not validate_spread_complement(pair.poly_question, pair.poly_outcome, pair.sx_target_outcome_name):
            return False, "Spread sides do not form opposite-sign complement"

    poly_series = set(_SERIES_LEN_RE.findall(q_low))
    sx_series = set(_SERIES_LEN_RE.findall(sx_text_raw))
    if poly_series and sx_series and poly_series != sx_series:
        return False, "Esports series format mismatch"
    poly_sub = _extract_subgroup_tags(q_low)
    sx_sub = _extract_subgroup_tags(f"{pair.event_title} {pair.league}".lower())
    if poly_sub != sx_sub:
        return False, "Gender/youth/reserve subgroup mismatch"

    p_scope = classify_period_scope(pair.poly_question, sport=pair.sport, is_1x2_binary=(o1_low.startswith("not ") or o2_low.startswith("not ") or bool(is_btts)))
    s_scope = classify_period_scope(sx_text_raw, sport=pair.sport, market_type=pair.sx_market_type, is_1x2_binary=(o1_low.startswith("not ") or o2_low.startswith("not ") or bool(is_btts)))
    if pair.period_scope == "UNKNOWN":
        return False, f"Unverified or UNKNOWN period_scope ({p_scope} vs {s_scope})"
    scope_reason = subperiod_scope_mismatch(q_low, sx_text_raw, p_scope, s_scope)
    if scope_reason:
        return False, scope_reason

    if is_btts:
        p_yn = "YES" if p_out_low == "yes" else ("NO" if p_out_low == "no" else "")
        s_yn = "NO" if (sx_t_low == "no" or sx_t_low.endswith(" - no")) else ("YES" if (sx_t_low == "yes" or sx_t_low.endswith(" - yes")) else "")
        if {p_yn, s_yn} != {"YES", "NO"}:
            return False, f"Non-opposing BTTS sides ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"
        return True, "OK"

    if is_spread:
        return True, "OK"

    is_poly_ou = p_out_low == "over" or p_out_low == "under" or p_out_low.startswith(("over ", "under "))
    is_sx_ou = pair.sx_line is not None and ("over" in o1_low or "under" in o1_low or "over" in o2_low or "under" in o2_low)

    if is_poly_ou or is_sx_ou:
        if not (is_poly_ou and is_sx_ou) or pair.sx_line is None:
            return False, "market_type mismatch (Total vs non-Total)"
        p_side = "OVER" if "over" in p_out_low else "UNDER"
        s_side = "OVER" if "over" in sx_t_low else ("UNDER" if "under" in sx_t_low else "")
        if {p_side, s_side} != {"OVER", "UNDER"}:
            return False, f"Non-opposing Over/Under sides ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"
        if not is_strict_half_line(pair.sx_line):
            return False, f"Whole/quarter total line rejected ({pair.sx_line})"
        p_stat = _canonical_total_stat_type(pair.sport, pair.poly_question)
        s_stat = _canonical_total_stat_type(pair.sport, f"{pair.sx_outcome_one} {pair.sx_outcome_two}", pair.sx_market_type)
        if p_stat != s_stat and not (is_poly_tt and is_sx_tt) and not (allow_player_props and prop_stat):
            return False, f"stat_type mismatch ({p_stat} vs {s_stat})"
        q_line_m = _OU_QUESTION_LINE_RE.search(pair.poly_question)
        if q_line_m is not None and abs(float(q_line_m.group(1)) - abs(pair.sx_line)) > 1e-6:
            return False, f"Numeric line mismatch ({q_line_m.group(1)} vs {pair.sx_line})"
        if is_poly_tt and not is_sx_tt:
            return False, "Polymarket Team Total cannot pair with Game Total"
        if is_sx_tt and not is_poly_tt:
            return False, "SX Bet Team Total cannot pair with Game Total"
        return True, "OK"

    if pair.sx_line is not None and not allow_spreads:
        return False, f"Unexpected numeric line on moneyline ({pair.sx_line})"

    # Moneyline / Binary 1X2 / Binary Yes-No verification
    if o1_low.startswith("not ") or o2_low.startswith("not "):
        if p_out_low != "yes" or not sx_t_low.startswith("not "):
            return False, f"Invalid double-chance complement ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"
        target_t = re.sub(r"\(.*?\)", "", sx_t_low[4:]).strip()
        if target_t in {"tie", "draw"}:
            if "draw" not in q_low and "tie" not in q_low:
                return False, "Soccer Draw Yes/Not-Tie alignment mismatch"
            return True, "OK"
        if not target_t or _team_match_score(pair.poly_question, target_t) < 0.7:
            return False, "Soccer Yes/Not team alignment mismatch"
        return True, "OK"

    if pair.market_family == "BINARY_YES_NO_EVENT" or (p_out_low in {"yes", "no"} and (sx_t_low.endswith(" - yes") or sx_t_low.endswith(" - no") or sx_t_low in {"yes", "no"})):
        p_yn = "YES" if p_out_low == "yes" else "NO"
        s_yn = "NO" if (sx_t_low == "no" or sx_t_low.endswith(" - no")) else "YES"
        if {p_yn, s_yn} != {"YES", "NO"}:
            return False, f"Non-opposing binary Yes/No sides ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"
        return True, "OK"

    if p_out_low in {"yes", "no", "draw", "tie"} or sx_t_low in {"yes", "no", "draw", "tie"}:
        return False, f"Non-team binary/draw moneyline rejected ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"

    ev_a, ev_b = _split_event_teams(pair.event_title)
    if not ev_a or not ev_b:
        return False, f"Cannot verify both teams from event_title ({pair.event_title!r})"
    direct_ev = _team_match_score(pair.sx_outcome_one, ev_a) >= 0.75 and _team_match_score(pair.sx_outcome_two, ev_b) >= 0.75
    swapped_ev = _team_match_score(pair.sx_outcome_one, ev_b) >= 0.75 and _team_match_score(pair.sx_outcome_two, ev_a) >= 0.75
    if not (direct_ev or swapped_ev):
        return False, f"Event team mismatch ({pair.event_title!r} vs {pair.sx_outcome_one!r}/{pair.sx_outcome_two!r})"

    if not is_spread and not (is_btts or pair.market_family == "BINARY_YES_NO_EVENT" or is_poly_ou or is_sx_ou or o1_low.startswith("not ") or o2_low.startswith("not ")):
        other_sx = pair.sx_outcome_two if pair.sx_side == 1 else pair.sx_outcome_one
        score_same = _team_match_score(pair.poly_outcome, pair.sx_target_outcome_name)
        score_other = _team_match_score(pair.poly_outcome, other_sx)
        if score_other < 0.75 or score_same >= score_other:
            return False, f"Non-opposing moneyline outcomes ({pair.poly_outcome} vs {pair.sx_target_outcome_name})"
    return verify_outcome_polarity(pair, allow_spreads=allow_spreads)


def validate_canonical_pair(
    poly: PolymarketMarket,
    sx: SXBetMarket,
    *,
    poly_idx: int = 0,
    sx_side: int = 1,
    allow_player_props: bool = False,
    allow_spreads: bool = False,
) -> tuple[bool, str]:
    """Hard deterministic code-level gate rejecting ANY non-exact or non-opposing pair."""
    pc = parse_poly_canonical(poly, outcome_idx=poly_idx)
    sc = parse_sx_canonical(sx, sx_side=sx_side)

    if pc.market_type == "PLAYER_PROP" or sc.market_type == "PLAYER_PROP" or pc.player_name or sc.player_name:
        if not allow_player_props:
            return False, "Player props are disabled by strict matching policy"
        if not pc.player_name or not sc.player_name or _team_match_score(pc.player_name, sc.player_name) < 0.85:
            return False, f"Player mismatch ({pc.player_name} vs {sc.player_name})"

    if pc.market_type == "SPREAD" or sc.market_type == "SPREAD":
        if not allow_spreads:
            return False, "Spreads are disabled (restricted to 2-way Moneyline and Game Totals)"

    if (pc.market_type == "OTHER" or sc.market_type == "OTHER") and not (
        pc.market_family == "BTTS" and sc.market_family == "BTTS"
    ):
        return False, f"Unsupported canonical market_type ({pc.market_type} vs {sc.market_type})"

    # 1. Exact same sport and kickoff date within +-1h (3600s); reject missing timestamps
    if pc.sport == "other" or sc.sport == "other" or pc.sport != sc.sport:
        return False, f"Sport mismatch ({pc.sport} vs {sc.sport})"
    if poly.kickoff_ts <= 0 or sx.kickoff_ts <= 0:
        return False, "Missing/unverifiable kickoff timestamp"
    if abs(poly.kickoff_ts - sx.kickoff_ts) > 3600:
        return False, "Kickoff timestamp diverges > 1h (3600s)"

    # 2. Exact same normalized team_a and team_b
    if not (pc.team_a and pc.team_b and sc.team_a and sc.team_b):
        return False, "Missing canonical team_a/team_b"
    direct = _team_match_score(pc.team_a, sc.team_a) >= 0.8 and _team_match_score(pc.team_b, sc.team_b) >= 0.8
    swapped = _team_match_score(pc.team_a, sc.team_b) >= 0.8 and _team_match_score(pc.team_b, sc.team_a) >= 0.8
    if not (direct or swapped):
        return False, f"Teams mismatch ({pc.team_a} vs {pc.team_b} != {sc.team_a} vs {sc.team_b})"

    # 3. Exact same market_type and stat_type
    if pc.market_type != sc.market_type:
        return False, f"market_type mismatch ({pc.market_type} vs {sc.market_type})"
    if pc.stat_type != sc.stat_type:
        return False, f"stat_type mismatch ({pc.stat_type} vs {sc.stat_type})"

    if pc.market_type in {"GAME_TOTAL", "SPREAD"} or (pc.market_type == "PLAYER_PROP" and (pc.line is not None or sc.line is not None)):
        if pc.line is None or sc.line is None or abs(abs(pc.line) - abs(sc.line)) > 1e-6:
            return False, f"Numeric line mismatch ({pc.line} vs {sc.line})"
        if not is_strict_half_line(pc.line) or not is_strict_half_line(sc.line):
            return False, f"Non-half line rejected ({pc.line} / {sc.line})"
    if pc.period_scope and sc.period_scope and pc.period_scope != sc.period_scope:
        return False, f"period_scope mismatch ({pc.period_scope} vs {sc.period_scope})"
    if pc.market_family == "TEAM_TOTAL_HALF" and sc.market_family != "TEAM_TOTAL_HALF":
        return False, "Polymarket Team Total cannot pair with Game Total"
    if sc.market_family == "TEAM_TOTAL_HALF" and pc.market_family != "TEAM_TOTAL_HALF":
        return False, "SX Bet Team Total cannot pair with Polymarket Game Total"
    if pc.market_family and sc.market_family and pc.market_family != sc.market_family:
        return False, f"market_family mismatch ({pc.market_family} vs {sc.market_family})"
    if pc.market_family == "TEAM_TOTAL_HALF":
        if not pc.target_entity or not sc.target_entity or _team_match_score(pc.target_entity, sc.target_entity) < 0.85:
            return False, f"Team Total team mismatch ({pc.target_entity} vs {sc.target_entity})"

    # 5. Strictly opposing outcomes
    if pc.market_family == "BTTS":
        if {pc.outcome_side, sc.outcome_side} != {"YES", "NO"}:
            return False, f"Non-opposing BTTS sides ({pc.outcome_side} vs {sc.outcome_side})"
    elif pc.market_family == "BINARY_YES_NO_EVENT":
        if {pc.outcome_side, sc.outcome_side} != {"YES", "NO"}:
            return False, f"Non-opposing Binary Yes/No sides ({pc.outcome_side} vs {sc.outcome_side})"
        if not pc.target_entity or not sc.target_entity or not (
            sc.target_entity in pc.target_entity
            or pc.target_entity in sc.target_entity
            or _team_match_score(pc.target_entity, sc.target_entity) >= 0.7
        ):
            return False, f"Binary Yes/No proposition mismatch ({pc.target_entity} vs {sc.target_entity})"
    elif pc.market_type == "GAME_TOTAL" or (pc.market_type == "PLAYER_PROP" and pc.outcome_side in {"OVER", "UNDER"}):
        if {pc.outcome_side, sc.outcome_side} != {"OVER", "UNDER"}:
            return False, f"Non-opposing Over/Under sides ({pc.outcome_side} vs {sc.outcome_side})"
    elif pc.market_type == "SPREAD":
        if not validate_spread_complement(poly.question, poly.outcomes[poly_idx], sx.outcome_one_name if sx_side == 1 else sx.outcome_two_name):
            return False, "Spread sides do not form opposite-sign complement"
    elif pc.market_type == "MONEYLINE":
        if pc.stat_type == "DOUBLE_CHANCE_NOT":
            if pc.target_entity == "DRAW" or sc.target_entity == "DRAW":
                if not (pc.outcome_side == "YES:DRAW" and sc.outcome_side == "NOT_TEAM:DRAW"):
                    return False, f"Invalid draw complement ({pc.outcome_side} vs {sc.outcome_side})"
            else:
                if not (pc.outcome_side.startswith("YES:") and sc.outcome_side.startswith("NOT_TEAM:")):
                    return False, f"Invalid double-chance complement ({pc.outcome_side} vs {sc.outcome_side})"
                target_t = sc.outcome_side.split(":", 1)[1]
                if _team_match_score(poly.question, target_t) < 0.8:
                    return False, "Soccer Yes/Not team alignment mismatch"
        else:
            p_raw = poly.outcomes[poly_idx]
            sx_t_raw = sx.outcome_one_name if sx_side == 1 else sx.outcome_two_name
            other_sx_raw = sx.outcome_two_name if sx_side == 1 else sx.outcome_one_name
            score_same = _team_match_score(p_raw, sx_t_raw)
            score_other = _team_match_score(p_raw, other_sx_raw)
            if score_other < 0.8 or score_same >= score_other:
                return False, f"Non-opposing moneyline outcomes ({p_raw} vs {sx_t_raw})"

    return True, "OK"


def deterministic_verify_pair(
    poly: PolymarketMarket,
    sx: SXBetMarket,
    sport: str,
    *,
    allow_player_props: bool = False,
    allow_spreads: bool = True,
) -> tuple[str, MatchedPair | None, float, str]:
    """Deterministic verification + mandatory allowlist settlement-parity stamp on every MATCHED pair."""
    verdict, pair, conf, reason = _deterministic_verify_pair_core(
        poly, sx, sport, allow_player_props=allow_player_props, allow_spreads=allow_spreads
    )
    if verdict == "MATCHED" and pair is not None:
        pair = stamp_settlement_fields(pair, poly)
        ok, parity_reason, _key = verify_settlement_parity(pair)
        if not ok:
            return "REJECTED", None, 0.99, f"Settlement parity reject: {parity_reason}"
    elif verdict == "AMBIGUOUS":
        # Never spend a Gemini call on a candidate whose venue-native identifiers already disagree
        sx_key = classify_sx_settlement(sport, sx.market_type, sx.outcome_one_name, sx.outcome_two_name)
        poly_key = classify_poly_settlement(
            sport, str(getattr(poly, "sports_market_type", "") or ""), poly.question, poly.group_item_title, poly.outcomes
        )
        if sx_key == UNKNOWN_SETTLEMENT or poly_key == UNKNOWN_SETTLEMENT:
            return "REJECTED", None, 0.99, f"Settlement parity reject: UNKNOWN type (sx={sx_key}, poly={poly_key})"
        if sx_key != poly_key:
            return "REJECTED", None, 0.99, f"Settlement parity reject: canonical mismatch (poly={poly_key} vs sx={sx_key})"
        if sx_key[0] in _LINE_FAMILIES:
            p_line = extract_poly_line(poly.question, poly.group_item_title, getattr(poly, "line", None))
            if p_line is None or sx.line is None or abs(abs(p_line) - abs(float(sx.line))) >= 1e-6:
                return "REJECTED", None, 0.99, f"Settlement parity reject: line_value mismatch/UNKNOWN_LINE (poly={p_line}, sx={sx.line})"
    return verdict, pair, conf, reason


def _deterministic_verify_pair_core(
    poly: PolymarketMarket,
    sx: SXBetMarket,
    sport: str,
    *,
    allow_player_props: bool = False,
    allow_spreads: bool = True,
) -> tuple[str, MatchedPair | None, float, str]:
    """Deterministically verify unambiguous 2-way pairs or reject draw/period traps before Gemini."""
    if not sport or sport == "other":
        return "REJECTED", None, 0.99, "Missing or unknown canonical sport"
    if poly.kickoff_ts <= 0 or sx.kickoff_ts <= 0:
        return "REJECTED", None, 0.99, "Missing kickoff timestamp"
    if abs(poly.kickoff_ts - sx.kickoff_ts) > 3600:
        return "REJECTED", None, 0.99, "Kickoff timestamp diverges > 1h (3600s)"

    poly_text_raw = f"{poly.question} {poly.group_item_title} {poly.event_title}".lower()
    sx_group1 = str(getattr(sx, "group1", "") or "")
    sx_text_raw = f"{sx.outcome_one_name} {sx.outcome_two_name} {sx_group1}".lower()

    # Layer 2 reverse-search hardening: never auto-promote weak/fuzzy reverse-search hits
    if getattr(poly, "from_reverse_search", False):
        poly_ev_q = f"{poly.event_title} {poly.question}"
        if (
            _team_match_score(sx.team_one_name, poly_ev_q) < 0.85
            or _team_match_score(sx.team_two_name, poly_ev_q) < 0.85
        ):
            return "AMBIGUOUS", None, 0.0, "Reverse-search match requires strict Gemini alias verification"

    # 1. Subgroup / gender / youth mismatch guard
    poly_sub = _extract_subgroup_tags(poly_text_raw)
    sx_sub = _extract_subgroup_tags(f"{sx.team_one_name} {sx.team_two_name} {sx.league_label}".lower())
    if poly_sub != sx_sub:
        return "REJECTED", None, 0.99, "Gender/youth/reserve subgroup mismatch"

    # 2. Sub-period / map / quarter / props mismatch guard (period words compared via normalized scope below)
    if is_european_3way_handicap(poly_text_raw, sx_text_raw):
        return "REJECTED", None, 0.99, "3-way European handicap rejected (not 2-way hedgeable)"
    poly_series = set(_SERIES_LEN_RE.findall(poly_text_raw))
    sx_series = set(_SERIES_LEN_RE.findall(sx_text_raw))
    if poly_series and sx_series and poly_series != sx_series:
        return "REJECTED", None, 0.99, "Esports series format mismatch"

    poly_scope_chk = classify_period_scope(
        poly.question,
        sport=sport,
        group1=poly.group_item_title,
        sports_market_type=str(getattr(poly, "sports_market_type", "") or ""),
    )
    sx_scope_chk = classify_period_scope(
        sx_text_raw,
        sport=sport,
        market_type=sx.market_type,
        group1=sx_group1,
    )
    scope_reason = subperiod_scope_mismatch(poly_text_raw, sx_text_raw, poly_scope_chk, sx_scope_chk)
    if scope_reason:
        return "REJECTED", None, 0.99, scope_reason

    # 3. Void/push outcome hard exclude (ignore SX standard NO_CONTEST / NO_GAME / NO_GAME_OR_EVEN cancel clauses)
    void_up = sx.outcome_void_name.strip().upper()
    if void_up not in {"", "NO_CONTEST", "NO_GAME", "NO_GAME_OR_EVEN", "CANCELLED", "CANCELED"}:
        return "REJECTED", None, 0.99, f"SX Bet has draw/push void outcome ({sx.outcome_void_name})"

    poly_kind, poly_line = _classify_poly_kind_and_line(poly)
    sx_kind, sx_line = _classify_sx_kind_and_line(sx)
    if poly_kind != sx_kind:
        return "REJECTED", None, 0.99, f"Market kind mismatch ({poly_kind} vs {sx_kind})"

    o1_low = sx.outcome_one_name.strip().lower()
    o2_low = sx.outcome_two_name.strip().lower()
    t1_norm = normalize_name(sx.team_one_name)
    t2_norm = normalize_name(sx.team_two_name)
    poly_norm_all = normalize_name(f"{poly.event_title} {poly.question}")

    # Require distinctive tokens for BOTH teams/players to appear in Polymarket event/question
    t1_toks = _distinctive_tokens(sx.team_one_name)
    t2_toks = _distinctive_tokens(sx.team_two_name)
    poly_toks = set(poly_norm_all.split())
    if not t1_toks or not t2_toks or t1_norm == t2_norm:
        return "AMBIGUOUS", None, 0.0, ""
    if not (t1_toks & poly_toks) or not (t2_toks & poly_toks):
        return "AMBIGUOUS", None, 0.0, ""

    # Tight kickoff window required for deterministic promotion (30 min)
    within_30m = abs(poly.kickoff_ts - sx.kickoff_ts) <= 1800
    if len(poly.outcomes) != 2 or len(poly.clob_token_ids) != 2:
        return "AMBIGUOUS", None, 0.0, ""

    pc0 = parse_poly_canonical(poly, outcome_idx=0)
    sc1 = parse_sx_canonical(sx, sx_side=1)

    # 4. Pre-reject Soccer 3-way / DNB draw traps deterministically
    if (
        sport == "soccer"
        and poly_kind == "moneyline"
        and pc0.market_family not in {"BTTS", "BINARY_YES_NO_EVENT"}
        and sc1.market_family not in {"BTTS", "BINARY_YES_NO_EVENT"}
    ):
        is_sx_not_dc = o2_low.startswith("not ") or o1_low.startswith("not ")
        if not is_sx_not_dc:
            return "REJECTED", None, 0.99, "Soccer moneyline SX market lacks explicit 'Not Team' 2-way coverage (DNB draw trap)"
        # Ensure Poly "Will X win" asks about the SAME team as SX's Double Chance base team
        poly_outs_low = [o.strip().lower() for o in poly.outcomes]
        if (
            poly_outs_low == ["yes", "no"]
            and sx.market_type == 1
            and o2_low.startswith("not ")
            and o1_low not in {"tie", "draw"}
            and o2_low not in {"not tie", "not draw"}
        ):
            target_team = sx.outcome_one_name
            other_team = sx.team_two_name if normalize_name(sx.team_one_name) == normalize_name(target_team) else sx.team_one_name
            g_clean = poly.group_item_title.strip()
            win_subj_m = re.search(r"\bwill\s+(.+?)\s+(?:win|beat)\b", poly.question, re.IGNORECASE)
            subj_raw = (
                g_clean
                if (g_clean and g_clean.lower() not in {"draw", "tie"})
                else (win_subj_m.group(1) if win_subj_m else poly.question)
            )
            q_norm = normalize_name(subj_raw)
            target_score = _team_match_score(target_team, q_norm)
            other_score = _team_match_score(other_team, q_norm)
            if target_score < 0.8 or other_score >= target_score:
                return "REJECTED", None, 0.98, "Soccer 2-way split teams do not align (draw double-loss/win trap)"
            if within_30m:
                yes_idx = 0
                pair = MatchedPair(
                    match_key=f"{poly.clob_token_ids[yes_idx]}:{sx.market_hash}:2",
                    sport=sport,
                    league=sx.league_label,
                    event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                    kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                    poly_event_id=poly.event_id,
                    poly_market_id=poly.market_id,
                    poly_condition_id=poly.condition_id,
                    poly_question=poly.question,
                    poly_outcome=poly.outcomes[yes_idx],
                    poly_token_id=poly.clob_token_ids[yes_idx],
                    poly_event_slug=poly.event_slug,
                    sx_event_id=sx.event_id,
                    sx_market_hash=sx.market_hash,
                    sx_market_type=sx.market_type,
                    sx_outcome_one=sx.outcome_one_name,
                    sx_outcome_two=sx.outcome_two_name,
                    sx_side=2,
                    sx_target_outcome_name=sx.outcome_two_name,
                    sx_line=sx.line,
                    settlement_rule="90min_reg_time_team_vs_not_team_auto",
                    confidence=0.98,
                    matched_at_ts=time.time(),
                    market_family="BINARY_1X2_LEG",
                    period_scope="REGULATION",
                    verified_by="deterministic",
                )
                canon_ok, canon_reason = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=yes_idx,
                    sx_side=2,
                    allow_player_props=allow_player_props,
                    allow_spreads=allow_spreads,
                )
                if not canon_ok:
                    return "REJECTED", None, 0.99, canon_reason
                return "MATCHED", pair, 0.98, "Deterministic 2-way soccer Team vs Not Team match"
        if poly_outs_low == ["yes", "no"] and (o1_low in {"tie", "draw"} and o2_low in {"not tie", "not draw"}) and ("draw" in poly_text_raw or "tie" in poly_text_raw):
            if within_30m:
                pair = MatchedPair(
                    match_key=f"{poly.clob_token_ids[0]}:{sx.market_hash}:2",
                    sport=sport,
                    league=sx.league_label,
                    event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                    kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                    poly_event_id=poly.event_id,
                    poly_market_id=poly.market_id,
                    poly_condition_id=poly.condition_id,
                    poly_question=poly.question,
                    poly_outcome=poly.outcomes[0],
                    poly_token_id=poly.clob_token_ids[0],
                    poly_event_slug=poly.event_slug,
                    sx_event_id=sx.event_id,
                    sx_market_hash=sx.market_hash,
                    sx_market_type=sx.market_type,
                    sx_outcome_one=sx.outcome_one_name,
                    sx_outcome_two=sx.outcome_two_name,
                    sx_side=2,
                    sx_target_outcome_name=sx.outcome_two_name,
                    sx_line=sx.line,
                    settlement_rule="90min_reg_time_draw_vs_not_tie_auto",
                    confidence=0.98,
                    matched_at_ts=time.time(),
                    market_family="BINARY_1X2_LEG",
                    period_scope="REGULATION",
                    verified_by="deterministic",
                )
                canon_ok, canon_reason = validate_canonical_pair(poly, sx, poly_idx=0, sx_side=2, allow_player_props=allow_player_props, allow_spreads=allow_spreads)
                if not canon_ok:
                    return "REJECTED", None, 0.99, canon_reason
                return "MATCHED", pair, 0.98, "Deterministic 2-way soccer Draw vs Not Tie match"
        return "AMBIGUOUS", None, 0.0, ""

    if not within_30m:
        return "AMBIGUOUS", None, 0.0, ""

    # 4b. BTTS (Both Teams To Score) deterministic binary match
    if pc0.market_family == "BTTS" or sc1.market_family == "BTTS":
        if pc0.market_family != sc1.market_family:
            return "REJECTED", None, 0.99, "BTTS cannot pair against non-BTTS market"
        for p_idx in (0, 1):
            for sx_side_cand in (1, 2):
                ok_c, _ = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=p_idx,
                    sx_side=sx_side_cand,
                    allow_player_props=allow_player_props,
                    allow_spreads=allow_spreads,
                )
                if ok_c:
                    sx_target = sx.outcome_one_name if sx_side_cand == 1 else sx.outcome_two_name
                    pair = MatchedPair(
                        match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side_cand}",
                        sport=sport,
                        league=sx.league_label,
                        event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                        kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                        poly_event_id=poly.event_id,
                        poly_market_id=poly.market_id,
                        poly_condition_id=poly.condition_id,
                        poly_question=poly.question,
                        poly_outcome=poly.outcomes[p_idx],
                        poly_token_id=poly.clob_token_ids[p_idx],
                        poly_event_slug=poly.event_slug,
                        sx_event_id=sx.event_id,
                        sx_market_hash=sx.market_hash,
                        sx_market_type=sx.market_type,
                        sx_outcome_one=sx.outcome_one_name,
                        sx_outcome_two=sx.outcome_two_name,
                        sx_side=sx_side_cand,  # type: ignore[arg-type]
                        sx_target_outcome_name=sx_target,
                        sx_line=sx.line,
                        settlement_rule=f"{pc0.period_scope}_btts_auto",
                        confidence=0.98,
                        matched_at_ts=time.time(),
                        market_family="BTTS",
                        period_scope=pc0.period_scope,
                        verified_by="deterministic",
                    )
                    return "MATCHED", pair, 0.98, "Deterministic BTTS binary match"
        return "REJECTED", None, 0.99, "BTTS outcomes do not form Yes/No complement"

    # 4c. Player Prop Over/Under .5 deterministic match (only when enabled)
    if pc0.market_family == "PLAYER_PROP_HALF" or sc1.market_family == "PLAYER_PROP_HALF":
        if not allow_player_props:
            return "REJECTED", None, 0.99, "Player props are disabled by strict matching policy"
        for p_idx in (0, 1):
            for sx_side_cand in (1, 2):
                ok_c, _ = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=p_idx,
                    sx_side=sx_side_cand,
                    allow_player_props=True,
                    allow_spreads=allow_spreads,
                )
                if ok_c:
                    sx_target = sx.outcome_one_name if sx_side_cand == 1 else sx.outcome_two_name
                    pair = MatchedPair(
                        match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side_cand}",
                        sport=sport,
                        league=sx.league_label,
                        event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                        kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                        poly_event_id=poly.event_id,
                        poly_market_id=poly.market_id,
                        poly_condition_id=poly.condition_id,
                        poly_question=poly.question,
                        poly_outcome=poly.outcomes[p_idx],
                        poly_token_id=poly.clob_token_ids[p_idx],
                        poly_event_slug=poly.event_slug,
                        sx_event_id=sx.event_id,
                        sx_market_hash=sx.market_hash,
                        sx_market_type=sx.market_type,
                        sx_outcome_one=sx.outcome_one_name,
                        sx_outcome_two=sx.outcome_two_name,
                        sx_side=sx_side_cand,  # type: ignore[arg-type]
                        sx_target_outcome_name=sx_target,
                        sx_line=sx.line,
                        settlement_rule=f"player_prop_{pc0.stat_type}_{pc0.line}_auto",
                        confidence=0.98,
                        matched_at_ts=time.time(),
                        market_family="PLAYER_PROP_HALF",
                        period_scope=pc0.period_scope,
                        verified_by="deterministic",
                    )
                    return "MATCHED", pair, 0.98, f"Deterministic player prop ({pc0.player_name} {pc0.stat_type} {pc0.line})"
        return "REJECTED", None, 0.99, "Player prop stat/player/line/side mismatch"

    # 4d. Team Total Over/Under .5 deterministic match
    if pc0.market_family == "TEAM_TOTAL_HALF" or sc1.market_family == "TEAM_TOTAL_HALF":
        if pc0.market_family != sc1.market_family:
            return "REJECTED", None, 0.99, "Team Total cannot pair against Game Total"
        for p_idx in (0, 1):
            for sx_side_cand in (1, 2):
                ok_c, _ = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=p_idx,
                    sx_side=sx_side_cand,
                    allow_player_props=allow_player_props,
                    allow_spreads=allow_spreads,
                )
                if ok_c:
                    sx_target = sx.outcome_one_name if sx_side_cand == 1 else sx.outcome_two_name
                    pair = MatchedPair(
                        match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side_cand}",
                        sport=sport,
                        league=sx.league_label,
                        event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                        kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                        poly_event_id=poly.event_id,
                        poly_market_id=poly.market_id,
                        poly_condition_id=poly.condition_id,
                        poly_question=poly.question,
                        poly_outcome=poly.outcomes[p_idx],
                        poly_token_id=poly.clob_token_ids[p_idx],
                        poly_event_slug=poly.event_slug,
                        sx_event_id=sx.event_id,
                        sx_market_hash=sx.market_hash,
                        sx_market_type=sx.market_type,
                        sx_outcome_one=sx.outcome_one_name,
                        sx_outcome_two=sx.outcome_two_name,
                        sx_side=sx_side_cand,  # type: ignore[arg-type]
                        sx_target_outcome_name=sx_target,
                        sx_line=sx.line,
                        settlement_rule=f"team_total_{pc0.target_entity}_{pc0.line}_auto",
                        confidence=0.98,
                        matched_at_ts=time.time(),
                        market_family="TEAM_TOTAL_HALF",
                        period_scope=pc0.period_scope,
                        verified_by="deterministic",
                    )
                    return "MATCHED", pair, 0.98, f"Deterministic team total ({pc0.target_entity} {pc0.line})"
        return "REJECTED", None, 0.99, "Team Total team/line/side mismatch"

    # 4e. Generic mutually-exclusive Binary Yes/No event markets (e.g., Overtime Yes/No)
    if pc0.market_family == "BINARY_YES_NO_EVENT" and sc1.market_family == "BINARY_YES_NO_EVENT":
        for p_idx in (0, 1):
            for sx_side_cand in (1, 2):
                ok_c, _ = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=p_idx,
                    sx_side=sx_side_cand,
                    allow_player_props=allow_player_props,
                    allow_spreads=allow_spreads,
                )
                if ok_c:
                    sx_target = sx.outcome_one_name if sx_side_cand == 1 else sx.outcome_two_name
                    pair = MatchedPair(
                        match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side_cand}",
                        sport=sport,
                        league=sx.league_label,
                        event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                        kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                        poly_event_id=poly.event_id,
                        poly_market_id=poly.market_id,
                        poly_condition_id=poly.condition_id,
                        poly_question=poly.question,
                        poly_outcome=poly.outcomes[p_idx],
                        poly_token_id=poly.clob_token_ids[p_idx],
                        poly_event_slug=poly.event_slug,
                        sx_event_id=sx.event_id,
                        sx_market_hash=sx.market_hash,
                        sx_market_type=sx.market_type,
                        sx_outcome_one=sx.outcome_one_name,
                        sx_outcome_two=sx.outcome_two_name,
                        sx_side=sx_side_cand,  # type: ignore[arg-type]
                        sx_target_outcome_name=sx_target,
                        sx_line=sx.line,
                        settlement_rule=f"{pc0.period_scope}_binary_yes_no_auto",
                        confidence=0.97,
                        matched_at_ts=time.time(),
                        market_family="BINARY_YES_NO_EVENT",
                        period_scope=pc0.period_scope,
                        verified_by="deterministic",
                    )
                    return "MATCHED", pair, 0.97, f"Deterministic binary Yes/No event ({sc1.target_entity})"
        return "REJECTED", None, 0.99, "Binary Yes/No proposition or polarity mismatch"

    # 5. Half-point Totals (Over/Under .5) across all sports (strictly Game Total, NEVER Team Total)
    if poly_kind == "total" and _is_polymarket_team_total(poly.question, poly.group_item_title):
        return "REJECTED", None, 0.99, "Polymarket Team Total cannot pair against SX Bet Game Total"

    if poly_kind == "total" and poly_line is not None and sx_line is not None:
        if (
            sx.market_type in {995, 1196, 1200}
            or _has_colon_subject_prop(poly.question)
            or any(kw in sx_text_raw for kw in _PLAYER_PROP_KEYWORDS)
            or not (o1_low.startswith(("over", "under")) and o2_low.startswith(("over", "under")))
        ):
            return "REJECTED", None, 0.99, "Player prop total cannot pair with game/different-player total"
        if abs(poly_line - sx_line) < 1e-6 and abs((poly_line % 1.0) - 0.5) < 1e-6:
            poly_lows = [o.strip().lower() for o in poly.outcomes]
            over_idx = next((i for i, o in enumerate(poly_lows) if o == "over" or o.startswith("over ")), None)
            under_idx = next((i for i, o in enumerate(poly_lows) if o == "under" or o.startswith("under ")), None)
            if over_idx is not None and under_idx is not None:
                if sport == "tennis":
                    pm_is_sets = "total sets" in poly_text_raw or "sets o/u" in poly_text_raw
                    sx_is_sets = "(sets)" in sx_text_raw or sx.market_type == 165
                    if pm_is_sets != sx_is_sets:
                        return "REJECTED", None, 0.99, "Tennis total unit mismatch (sets vs games)"
                p_idx = over_idx
                sx_side: int | None = 2 if "under" in o2_low else (1 if "under" in o1_low else None)
                if sx_side in (1, 2):
                    sx_target = sx.outcome_one_name if sx_side == 1 else sx.outcome_two_name
                    pair = MatchedPair(
                        match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side}",
                        sport=sport,
                        league=sx.league_label,
                        event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                        kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                        poly_event_id=poly.event_id,
                        poly_market_id=poly.market_id,
                        poly_condition_id=poly.condition_id,
                        poly_question=poly.question,
                        poly_outcome=poly.outcomes[p_idx],
                        poly_token_id=poly.clob_token_ids[p_idx],
                        poly_event_slug=poly.event_slug,
                        sx_event_id=sx.event_id,
                        sx_market_hash=sx.market_hash,
                        sx_market_type=sx.market_type,
                        sx_outcome_one=sx.outcome_one_name,
                        sx_outcome_two=sx.outcome_two_name,
                        sx_side=sx_side,  # type: ignore[arg-type]
                        sx_target_outcome_name=sx_target,
                        sx_line=sx.line,
                        settlement_rule=f"half_point_total_{poly_line}_auto",
                        confidence=0.98,
                        matched_at_ts=time.time(),
                        market_family="TOTAL_HALF",
                        period_scope=classify_period_scope(f"{poly.question} {sx.outcome_one_name}", sport=sport, market_type=sx.market_type),
                        verified_by="deterministic",
                    )
                    canon_ok, canon_reason = validate_canonical_pair(
                        poly,
                        sx,
                        poly_idx=p_idx,
                        sx_side=sx_side,
                        allow_player_props=allow_player_props,
                        allow_spreads=allow_spreads,
                    )
                    if not canon_ok:
                        return "REJECTED", None, 0.99, canon_reason
                    return "MATCHED", pair, 0.98, f"Deterministic half-point total ({poly_line})"

    # 6. Half-point Spreads / Asian Handicaps across all sports
    if poly_kind == "spread" and poly_line is not None and sx_line is not None:
        if sport == "tennis":
            pm_is_sets = "set handicap" in poly_text_raw or "sets" in poly_text_raw
            pm_is_games = "game handicap" in poly_text_raw or "games" in poly_text_raw
            sx_is_sets = "(sets)" in sx_text_raw or sx.market_type == 866
            if pm_is_sets and not sx_is_sets:
                return "REJECTED", None, 0.99, "Tennis unit mismatch: Polymarket Set Handicap vs SX Game Handicap"
            if pm_is_games and sx_is_sets:
                return "REJECTED", None, 0.99, "Tennis unit mismatch: Polymarket Game Handicap vs SX Set Handicap"
        if abs(poly_line - sx_line) < 1e-6 and abs((poly_line % 1.0) - 0.5) < 1e-6:
            for p_idx in (0, 1):
                for sx_side_cand in (1, 2):
                    sx_target = sx.outcome_one_name if sx_side_cand == 1 else sx.outcome_two_name
                    if validate_spread_complement(poly.question, poly.outcomes[p_idx], sx_target):
                        # Confirm Poly outcome and SX target actually refer to opposite fixture teams
                        s_same = _team_match_score(poly.outcomes[p_idx], sx_target)
                        other_sx = sx.outcome_two_name if sx_side_cand == 1 else sx.outcome_one_name
                        s_opp = _team_match_score(poly.outcomes[p_idx], other_sx)
                        if s_opp >= 0.8 and s_same < s_opp:
                            pair = MatchedPair(
                                match_key=f"{poly.clob_token_ids[p_idx]}:{sx.market_hash}:{sx_side_cand}",
                                sport=sport,
                                league=sx.league_label,
                                event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                                kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                                poly_event_id=poly.event_id,
                                poly_market_id=poly.market_id,
                                poly_condition_id=poly.condition_id,
                                poly_question=poly.question,
                                poly_outcome=poly.outcomes[p_idx],
                                poly_token_id=poly.clob_token_ids[p_idx],
                                poly_event_slug=poly.event_slug,
                                sx_event_id=sx.event_id,
                                sx_market_hash=sx.market_hash,
                                sx_market_type=sx.market_type,
                                sx_outcome_one=sx.outcome_one_name,
                                sx_outcome_two=sx.outcome_two_name,
                                sx_side=sx_side_cand,  # type: ignore[arg-type]
                                sx_target_outcome_name=sx_target,
                                sx_line=sx.line,
                                settlement_rule=f"half_point_spread_{poly_line}_auto",
                                confidence=0.98,
                                matched_at_ts=time.time(),
                                market_family="SPREAD_HALF",
                                period_scope=classify_period_scope(f"{poly.question} {sx.outcome_one_name}", sport=sport, market_type=sx.market_type),
                                verified_by="deterministic",
                            )
                            canon_ok, canon_reason = validate_canonical_pair(
                                poly,
                                sx,
                                poly_idx=p_idx,
                                sx_side=sx_side_cand,
                                allow_player_props=allow_player_props,
                                allow_spreads=allow_spreads,
                            )
                            if not canon_ok:
                                return "REJECTED", None, 0.99, canon_reason
                            return "MATCHED", pair, 0.98, f"Deterministic half-point spread ({poly_line})"
            return "REJECTED", None, 0.99, "Spread sides do not form opposite-sign complement"

    # 6b. Guard Hockey against 3-way regulation markets that can settle as Draw
    if sport == "hockey" and poly_kind == "moneyline":
        hockey_combined = f"{poly_text_raw} {sx_text_raw}"
        if any(k in hockey_combined for k in ("3-way", "3 way", "regulation", "60 min", "draw")):
            return "REJECTED", None, 0.99, "Hockey 3-way/regulation market cannot pair cleanly"

    # 7. Naturally 2-Way Sports Moneyline (zero draw possibility: NBA, Tennis, MMA, Esports, NFL, MLB, 2-way Hockey, etc.)
    if poly_kind == "moneyline" and sport in _NATURALLY_TWO_WAY_SPORTS:
        p0, p1 = poly.outcomes[0], poly.outcomes[1]
        if p0.strip().lower() not in {"yes", "no"} and p1.strip().lower() not in {"yes", "no"}:
            m01 = _team_match_score(p0, sx.outcome_one_name)
            m02 = _team_match_score(p0, sx.outcome_two_name)
            m11 = _team_match_score(p1, sx.outcome_one_name)
            m12 = _team_match_score(p1, sx.outcome_two_name)
            if m01 >= 0.8 and m12 >= 0.8 and m02 < 0.3 and m11 < 0.3:
                sx_side_ml = 2
                sx_target = sx.outcome_two_name
            elif m02 >= 0.8 and m11 >= 0.8 and m01 < 0.3 and m12 < 0.3:
                sx_side_ml = 1
                sx_target = sx.outcome_one_name
            else:
                sx_side_ml = 0
                sx_target = ""
            if sx_side_ml in (1, 2):
                pair = MatchedPair(
                    match_key=f"{poly.clob_token_ids[0]}:{sx.market_hash}:{sx_side_ml}",
                    sport=sport,
                    league=sx.league_label,
                    event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                    kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                    poly_event_id=poly.event_id,
                    poly_market_id=poly.market_id,
                    poly_condition_id=poly.condition_id,
                    poly_question=poly.question,
                    poly_outcome=p0,
                    poly_token_id=poly.clob_token_ids[0],
                    poly_event_slug=poly.event_slug,
                    sx_event_id=sx.event_id,
                    sx_market_hash=sx.market_hash,
                    sx_market_type=sx.market_type,
                    sx_outcome_one=sx.outcome_one_name,
                    sx_outcome_two=sx.outcome_two_name,
                    sx_side=sx_side_ml,  # type: ignore[arg-type]
                    sx_target_outcome_name=sx_target,
                    sx_line=sx.line,
                    settlement_rule="natural_2way_full_game_incl_ot_auto",
                    confidence=0.98,
                    matched_at_ts=time.time(),
                    market_family="MONEYLINE_2WAY",
                    period_scope=classify_period_scope(poly.question, sport=sport, market_type=sx.market_type),
                    verified_by="deterministic",
                )
                canon_ok, canon_reason = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=0,
                    sx_side=sx_side_ml,
                    allow_player_props=allow_player_props,
                    allow_spreads=allow_spreads,
                )
                if not canon_ok:
                    return "REJECTED", None, 0.99, canon_reason
                return "MATCHED", pair, 0.98, f"Deterministic 2-way {sport} moneyline"

    return "AMBIGUOUS", None, 0.0, ""


def _classify_poly_kind_and_line(m: PolymarketMarket) -> tuple[str, float | None]:
    """Classify Polymarket market into ('total' | 'spread' | 'moneyline', line_abs)."""
    q_low = m.question.lower()
    g_low = m.group_item_title.lower()
    outcomes_low = " ".join(o.lower() for o in m.outcomes)

    if ("over" in outcomes_low and "under" in outcomes_low) or "o/u" in q_low or "total" in q_low:
        match = _LINE_NUM_RE.search(f"{g_low} {q_low}")
        return "total", (abs(float(match.group(1))) if match else None)

    if "spread" in q_low or "handicap" in q_low or re.search(r"[+-]\d+\.5\b", f"{g_low} {q_low} {outcomes_low}"):
        match = re.search(r"([+-]?\d+\.5)\b", f"{g_low} {q_low} {outcomes_low}")
        return "spread", (abs(float(match.group(1))) if match else None)

    return "moneyline", None


def _classify_sx_kind_and_line(m: SXBetMarket) -> tuple[str, float | None]:
    """Classify SX Bet market into ('total' | 'spread' | 'moneyline', line_abs)."""
    o1 = m.outcome_one_name.lower()
    o2 = m.outcome_two_name.lower()
    if m.line is not None:
        if "over" in o1 or "under" in o2 or "over" in o2:
            return "total", abs(m.line)
        return "spread", abs(m.line)
    return "moneyline", None


def _is_poly_market_eligible(
    m: PolymarketMarket,
    now_ts: float,
    post_kickoff_track_sec: float = 14400.0,
    *,
    allow_player_props: bool = False,
) -> bool:
    if (now_ts - m.kickoff_ts) > post_kickoff_track_sec:
        return False
    if not is_poly_market_allowlisted(m, canonicalize_sport(m.sport_tags + [m.event_slug, m.event_title])):
        return False
    # Exclude futures/long-dated season markets (>14 days out)
    if (m.kickoff_ts - now_ts) > 14 * 86400:
        return False
    q_low = m.question.lower()
    title_low = m.event_title.lower()
    if any(kw in q_low or kw in title_low for kw in _FUTURES_EXCL_KEYWORDS):
        return False
    # Exclude explicit draw markets ONLY if not strictly 2-outcome Yes/No binary leg
    poly_outs_low = [o.strip().lower() for o in m.outcomes]
    if "draw" in q_low and poly_outs_low != ["yes", "no"] and ("end in a draw" in q_low or "tie" in q_low or m.group_item_title.lower() == "draw"):
        return False
    # Exclude player proposition O/U markets unless explicitly enabled
    if not allow_player_props and _has_colon_subject_prop(m.question):
        return False
    # Exclude whole-number spread/total lines where push can occur
    if _WHOLE_LINE_EXCL_RE.search(q_low):
        return False
    return True


def _is_sx_market_eligible(
    m: SXBetMarket,
    now_ts: float,
    post_kickoff_track_sec: float = 14400.0,
    *,
    allow_player_props: bool = False,
) -> bool:
    if (now_ts - m.kickoff_ts) > post_kickoff_track_sec:
        return False
    if (m.kickoff_ts - now_ts) > 14 * 86400:
        return False
    if not is_sx_type_allowlisted(
        canonicalize_sport([m.sport_label, m.league_label]), m.market_type, m.outcome_one_name, m.outcome_two_name
    ):
        return False
    if not _is_half_or_binary_line(m.line):
        return False
    o1 = m.outcome_one_name.strip().lower()
    o2 = m.outcome_two_name.strip().lower()
    if m.market_type in {995, 1196, 1200} and not allow_player_props:
        return False
    if not allow_player_props and any(kw in o1 or kw in o2 for kw in _PLAYER_PROP_KEYWORDS):
        return False
    # Named Over/Under: allow if it matches a team in the fixture (TEAM_TOTAL_HALF) OR allow_player_props=True
    if m.line is not None and ("over" in o1 or "under" in o1) and not o1.startswith(("over", "under")):
        subj_raw = re.split(r"\s+(?:over|under)\b", m.outcome_one_name, maxsplit=1, flags=re.IGNORECASE)[0]
        subj_norm = normalize_name(subj_raw)
        is_team_total = bool(
            subj_norm
            and (
                (m.team_one_name and _team_match_score(subj_norm, m.team_one_name) >= 0.85)
                or (m.team_two_name and _team_match_score(subj_norm, m.team_two_name) >= 0.85)
            )
        )
        if not is_team_total and not allow_player_props:
            return False
    # Exclude unhedged draw traps ("Draw" / "Tie" lacking explicit "Not ..." complement)
    if (o1 in {"draw", "tie"} or o2 == "tie") and not o2.startswith("not ") and not o1.startswith("not "):
        return False
    return True


def _token_overlap_score(poly: PolymarketMarket, sx: SXBetMarket) -> float:
    """Fast heuristic similarity between a Polymarket market and an SX Bet fixture."""
    poly_text = normalize_name(f"{poly.event_title} {poly.question} {' '.join(poly.outcomes)}")
    t1 = normalize_name(sx.team_one_name)
    t2 = normalize_name(sx.team_two_name)
    if not t1 or not t2:
        return 0.0

    # Strong signal: both normalized team names appear in Polymarket text
    if t1 in poly_text and t2 in poly_text:
        return 1.0

    poly_tokens = set(poly_text.split())
    t1_tokens = {tok for tok in t1.split() if len(tok) > 2}
    t2_tokens = {tok for tok in t2.split() if len(tok) > 2}
    # Both teams must have at least one distinctive token hit (handles e.g. 'Celtics vs Wizards' <-> 'Boston Celtics vs Washington Wizards')
    if t1_tokens and t2_tokens and (t1_tokens & poly_tokens) and (t2_tokens & poly_tokens):
        return 0.9

    sx_tokens = set(t1.split()) | set(t2.split())
    if not sx_tokens:
        return 0.0
    return len(poly_tokens & sx_tokens) / len(sx_tokens)


async def init_sqlite_db(db_path: Path) -> None:
    """Create SQLite schema for matched pairs, candidate decision cache, and arb events."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_path) as db:
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS matched_pairs (
                match_key TEXT PRIMARY KEY,
                poly_token_id TEXT NOT NULL,
                sx_market_hash TEXT NOT NULL,
                sx_side INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                kickoff_ts REAL NOT NULL,
                matched_at_ts REAL NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_decisions (
                pair_id TEXT PRIMARY KEY,
                poly_market_id TEXT NOT NULL,
                sx_market_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                reason TEXT NOT NULL,
                decided_at_ts REAL NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS arb_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_key TEXT NOT NULL,
                sport TEXT NOT NULL,
                event_title TEXT NOT NULL,
                poly_outcome TEXT NOT NULL,
                sx_target_outcome_name TEXT NOT NULL,
                arb_start_ts REAL NOT NULL,
                arb_end_ts REAL NOT NULL,
                duration_ms REAL NOT NULL,
                peak_net_roi REAL NOT NULL,
                peak_net_margin REAL NOT NULL,
                max_exec_usd REAL NOT NULL,
                poly_ask REAL NOT NULL,
                sx_odds REAL NOT NULL,
                stake_poly_usd REAL NOT NULL,
                stake_sx_usd REAL NOT NULL,
                expected_profit_usd REAL NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS executions (
                trade_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                match_key TEXT NOT NULL,
                event_name TEXT NOT NULL,
                status TEXT NOT NULL,
                trigger_ts_ms INTEGER NOT NULL,
                leg1_ack_ts_ms INTEGER NOT NULL,
                leg2_ack_ts_ms INTEGER NOT NULL,
                total_exec_ms REAL NOT NULL,
                poly_side TEXT NOT NULL,
                intended_poly_price REAL NOT NULL,
                actual_poly_fill_price REAL NOT NULL,
                poly_slippage_bps REAL NOT NULL,
                poly_shares_filled REAL NOT NULL,
                poly_usd_spent REAL NOT NULL,
                poly_order_id TEXT NOT NULL,
                sx_side INTEGER NOT NULL,
                intended_sx_odds REAL NOT NULL,
                actual_sx_fill_odds REAL NOT NULL,
                sx_slippage_bps REAL NOT NULL,
                sx_stake_usd REAL NOT NULL,
                sx_order_hash TEXT NOT NULL,
                intended_eff_cost REAL NOT NULL,
                actual_eff_cost REAL NOT NULL,
                intended_net_margin_pct REAL NOT NULL,
                actual_net_margin_pct REAL NOT NULL,
                expected_locked_profit_usd REAL NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS quarantined_pairs (
                match_key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                quarantined_at_ts REAL NOT NULL
            )
            """
        )
        await db.commit()


async def quarantine_pair_in_db(
    db_path: Path,
    pair: MatchedPair,
    *,
    status: str,
    reason: str,
    now_ts: float | None = None,
) -> None:
    """Quarantine a suspicious or invariant-failing pair and purge it from ``matched_pairs``."""
    ts = now_ts if now_ts is not None else time.time()
    await init_sqlite_db(db_path)
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO quarantined_pairs (match_key, status, reason, payload_json, quarantined_at_ts)
            VALUES (?, ?, ?, ?, ?)
            """,
            (pair.match_key, status, reason, pair.model_dump_json(), ts),
        )
        await db.execute("DELETE FROM matched_pairs WHERE match_key = ?", (pair.match_key,))
        await db.commit()


class _GeminiRateLimitError(Exception):
    """Raised when Gemini returns HTTP 429 RESOURCE_EXHAUSTED after retries."""


_RETRY_DELAY_RE = re.compile(r"(?:retryDelay['\":\s]+|retry\s+in\s+)(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def parse_retry_delay_sec(err_str: str, default_sec: float = 60.0) -> float:
    """Extract retry delay seconds from a Gemini 429 error string."""
    match = _RETRY_DELAY_RE.search(err_str)
    if not match:
        return default_sec
    val = float(match.group(1))
    return max(5.0, min(120.0, val)) + 1.0


class AsyncRpmPacer:
    """Async rate-limiter spacing consecutive Gemini API calls to stay under RPM quota."""

    def __init__(
        self,
        rpm: int = 4,
        *,
        buffer_sec: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if rpm < 1:
            raise ValueError(f"rpm must be >= 1, got {rpm}")
        self.interval_sec = (60.0 / float(rpm)) + buffer_sec
        self._clock = clock
        self._sleeper = sleeper
        self._lock = asyncio.Lock()
        self._last_call_ts: float | None = None

    async def acquire(self) -> float:
        """Wait if needed so calls are spaced by ``interval_sec``. Returns wait duration in seconds."""
        async with self._lock:
            now = self._clock()
            waited = 0.0
            if self._last_call_ts is not None:
                wait = (self._last_call_ts + self.interval_sec) - now
                if wait > 0.0:
                    await self._sleeper(wait)
                    waited = wait
            self._last_call_ts = self._clock()
            return waited


def build_genai_client(api_key: str, *, use_vertexai: bool = False) -> genai.Client | None:
    """Initialize Google GenAI client.

    Modern ``AQ.`` and ``AIza...`` keys authenticate directly with ``genai.Client(api_key=...)``
    unless ``GEMINI_USE_VERTEXAI=True`` is explicitly requested for a Vertex AI GCP project.
    """
    key = api_key.strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    if use_vertexai:
        logger.info("Initializing Gemini client in Vertex AI mode")
        return genai.Client(vertexai=True, api_key=key)
    return genai.Client(api_key=key)


class HybridMatcher:
    """Loop A: Periodic catalog discovery, deterministic bucketing, and Gemini verification."""

    def __init__(
        self,
        settings: Settings,
        poly_client: PolymarketClient,
        sx_client: SXBetClient,
        *,
        pacer: AsyncRpmPacer | None = None,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.poly_client = poly_client
        self.sx_client = sx_client
        self._genai_client = build_genai_client(
            settings.gemini_api_key,
            use_vertexai=settings.gemini_use_vertexai,
        )
        self._pacer = pacer or AsyncRpmPacer(rpm=settings.gemini_rpm_limit)
        self._sleeper = sleeper
        self._active_gemini_model: str = settings.gemini_model
        self._gemini_cooldown_until: float = 0.0
        self.last_discovery_ts: float = 0.0
        self.next_discovery_ts: float = 0.0
        # Ambiguous candidates awaiting Gemini (pair_id -> (poly, sx, sport)); rebuilt every discovery cycle
        self._gemini_queue: dict[str, tuple[PolymarketMarket, SXBetMarket, str]] = {}
        self.discovery_stats: dict[str, Any] = {
            "discovery_cycles": 0,
            "last_discovery_ts": 0.0,
            "last_discovery_duration_sec": 0.0,
            "last_discovery_error": "",
            "catalog_poly": 0,
            "catalog_sx": 0,
            "candidates_total": 0,
            "candidates_unseen": 0,
            "deterministic_matched_last": 0,
            "deterministic_rejected_last": 0,
            "active_pairs": 0,
            "pruned_started_last": 0,
            "gemini_queue": 0,
            "gemini_batches": 0,
            "last_gemini_batch_ts": 0.0,
            "last_gemini_batch_duration_sec": 0.0,
            "gemini_queried_last": 0,
            "gemini_promoted_last": 0,
            "gemini_rejected_last": 0,
            "gemini_queried_total": 0,
            "gemini_promoted_total": 0,
            "gemini_cooldown_until": 0.0,
            "discovery_interval_sec": float(settings.discovery_interval_sec),
            "gemini_batch_size": int(settings.gemini_verify_batch_size),
            "gemini_concurrency": int(settings.gemini_verify_concurrency),
            "gemini_rpm_limit": int(settings.gemini_rpm_limit),
        }

    def _is_started_or_dead(self, kickoff_ts: float, now: float) -> bool:
        """True for missing kickoff or fixtures inside the pre-match cutoff (pruned when PRUNE_STARTED_PAIRS)."""
        if not self.settings.prune_started_pairs:
            return False
        return kickoff_ts <= 0 or now >= kickoff_ts - float(self.settings.prematch_cutoff_sec)

    async def load_active_pairs(self, now_ts: float | None = None) -> list[MatchedPair]:
        """Load active pre-match & in-play pairs from SQLite (and fall back to JSON if DB empty)."""
        now = now_ts if now_ts is not None else time.time()
        min_keep_kickoff = now - self.settings.post_kickoff_track_sec
        await init_sqlite_db(self.settings.sqlite_db_path)
        pairs: list[MatchedPair] = []

        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            # Prune fixtures well past end of in-play tracking window
            await db.execute("DELETE FROM matched_pairs WHERE kickoff_ts <= ?", (min_keep_kickoff,))
            await db.commit()
            quarantined_keys: set[str] = set()
            async with db.execute("SELECT match_key FROM quarantined_pairs") as qcur:
                async for (qmk,) in qcur:
                    quarantined_keys.add(str(qmk))
            async with db.execute("SELECT payload_json FROM matched_pairs ORDER BY kickoff_ts ASC") as cursor:
                async for (payload_json,) in cursor:
                    try:
                        pair = MatchedPair.model_validate_json(payload_json)
                    except Exception:
                        continue
                    if pair.match_key in quarantined_keys:
                        continue
                    if self._is_started_or_dead(pair.kickoff_ts, now):
                        continue
                    ok_fast, _ = validate_matched_pair_fast(
                        pair,
                        allow_player_props=self.settings.enable_player_props,
                        allow_spreads=self.settings.enable_spreads,
                    )
                    if ok_fast:
                        pairs.append(_attach_polarity_labels(pair))

        if not pairs and self.settings.matched_pairs_json_path.exists():
            try:
                raw = orjson.loads(self.settings.matched_pairs_json_path.read_bytes())
                if isinstance(raw, list):
                    for item in raw:
                        pair = MatchedPair.model_validate(item)
                        if pair.kickoff_ts <= min_keep_kickoff or self._is_started_or_dead(pair.kickoff_ts, now):
                            continue
                        ok_fb, _ = validate_matched_pair_fast(
                            pair,
                            allow_player_props=self.settings.enable_player_props,
                            allow_spreads=self.settings.enable_spreads,
                        )
                        if ok_fb:
                            pairs.append(_attach_polarity_labels(pair))
            except Exception as exc:
                logger.warning("Failed to load fallback matched_pairs.json: %s", exc)

        return pairs

    async def _load_decided_pair_ids(self) -> set[str]:
        decided: set[str] = set()
        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            async with db.execute("SELECT pair_id FROM candidate_decisions") as cursor:
                async for (pid,) in cursor:
                    decided.add(str(pid))
        return decided

    async def _load_matched_sx_event_ids(self) -> set[str]:
        matched_evs: set[str] = set()
        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            async with db.execute("SELECT payload_json FROM matched_pairs") as cursor:
                async for (raw_json,) in cursor:
                    try:
                        ev_id = str(orjson.loads(raw_json).get("sx_event_id") or "")
                        if ev_id:
                            matched_evs.add(ev_id)
                    except Exception:
                        continue
        return matched_evs

    async def _save_decision_and_pair(
        self,
        pair_id: str,
        poly_market_id: str,
        sx_market_hash: str,
        status: str,
        confidence: float,
        reason: str,
        matched_pair: MatchedPair | None,
        now_ts: float,
    ) -> None:
        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO candidate_decisions
                (pair_id, poly_market_id, sx_market_hash, status, confidence, reason, decided_at_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pair_id, poly_market_id, sx_market_hash, status, confidence, reason, now_ts),
            )
            if matched_pair is not None:
                async with db.execute(
                    "SELECT 1 FROM quarantined_pairs WHERE match_key = ?",
                    (matched_pair.match_key,),
                ) as qchk:
                    is_q = await qchk.fetchone()
                if is_q is None:
                    await db.execute(
                        """
                        INSERT OR REPLACE INTO matched_pairs
                        (match_key, poly_token_id, sx_market_hash, sx_side, payload_json, kickoff_ts, matched_at_ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            matched_pair.match_key,
                            matched_pair.poly_token_id,
                            matched_pair.sx_market_hash,
                            matched_pair.sx_side,
                            matched_pair.model_dump_json(),
                            matched_pair.kickoff_ts,
                            now_ts,
                        ),
                    )
            await db.commit()

    def _export_matched_pairs_json(self, pairs: list[MatchedPair]) -> None:
        out_path = self.settings.matched_pairs_json_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".json.tmp")
        payload = [p.model_dump() for p in pairs]
        tmp_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
        tmp_path.replace(out_path)

    def _build_gemini_prompt(self, poly: PolymarketMarket, sx: SXBetMarket) -> str:
        poly_outcomes = [
            {"outcome": o, "token_id": tid}
            for o, tid in zip(poly.outcomes, poly.clob_token_ids)
        ]
        return (
            "You are a strict quantitative sports-arbitrage market verification engine.\n"
            "Verify whether these two markets represent the EXACT SAME pre-match fixture and whether "
            "selecting ONE Polymarket outcome and ONE SX Bet outcome creates a risk-free 2-way "
            "complementary arbitrage pair (100% outcome coverage, zero draw-loss trap, identical settlement rules).\n\n"
            "HARD REJECTION RULES:\n"
            "1. Reject if teams/players, gender (Men vs Women), or age/reserve squad (U21/Reserves) differ.\n"
            "2. Reject if settlement rules differ (e.g. 90-min Regular Time vs 'To Advance' incl. Extra Time/Penalties, "
            "or different tennis retirement / NBA OT rules).\n"
            "3. Reject if a Draw causes BOTH chosen legs to lose (e.g., Team A Win on Poly + Team B Win on SX in a 3-way match). "
            "Note: 'Team A Wins (Yes)' on Poly paired with 'Not Team A / Draw or Team B' on SX IS strictly 2-way and VALID.\n"
            "4. Reject whole-number totals/handicaps (e.g. Over 2.0) unless push/void rules are identical.\n"
            "5. Only return confidence >= 0.95 if completely unambiguous.\n\n"
            f"POLYMARKET CANDIDATE:\n"
            f"- Event Title: {poly.event_title}\n"
            f"- Question: {poly.question}\n"
            f"- Group Item Title: {poly.group_item_title}\n"
            f"- Country / League / Sport Tags: {poly.sport_tags} (slug={poly.event_slug})\n"
            f"- Kickoff Unix UTC: {int(poly.kickoff_ts)}\n"
            f"- Outcomes & Token IDs: {orjson.dumps(poly_outcomes).decode('utf-8')}\n\n"
            f"SX BET CANDIDATE:\n"
            f"- Sport / Country / League: {sx.sport_label} / {sx.league_label}\n"
            f"- Team One: {sx.team_one_name}\n"
            f"- Team Two: {sx.team_two_name}\n"
            f"- Market Hash: {sx.market_hash}\n"
            f"- Market Type Code: {sx.market_type}\n"
            f"- Line: {sx.line}\n"
            f"- Outcome 1 (sx_side=1): {sx.outcome_one_name}\n"
            f"- Outcome 2 (sx_side=2): {sx.outcome_two_name}\n"
            f"- Void Rule: {sx.outcome_void_name}\n"
            f"- Kickoff Unix UTC: {int(sx.kickoff_ts)}\n"
        )

    async def _verify_with_gemini(self, poly: PolymarketMarket, sx: SXBetMarket) -> GeminiMatchResponse | None:
        try:
            return await self._verify_with_gemini_raise_429(poly, sx)
        except _GeminiRateLimitError:
            return None

    async def _verify_with_gemini_raise_429(self, poly: PolymarketMarket, sx: SXBetMarket) -> GeminiMatchResponse | None:
        if self._genai_client is None:
            return None

        prompt = self._build_gemini_prompt(poly, sx)

        def _call(model_name: str) -> GeminiMatchResponse | None:
            resp = self._genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeminiMatchResponse,
                    temperature=0.0,
                ),
            )
            if isinstance(resp.parsed, GeminiMatchResponse):
                return resp.parsed
            if resp.text:
                return GeminiMatchResponse.model_validate_json(resp.text)
            return None

        max_retries = 2
        fallback_chain = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash")
        tried_models: set[str] = set()

        def _next_fallback(current: str) -> str | None:
            for cand in fallback_chain:
                if cand != current and cand not in tried_models:
                    return cand
            return None

        attempt = 0
        while attempt <= max_retries:
            await self._pacer.acquire()
            tried_models.add(self._active_gemini_model)
            try:
                return await asyncio.to_thread(_call, self._active_gemini_model)
            except Exception as exc:
                err_str = str(exc)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    delay = parse_retry_delay_sec(err_str, default_sec=60.0)
                    nxt = _next_fallback(self._active_gemini_model)
                    if delay > 65.0 and nxt is not None:
                        logger.warning(
                            "Gemini 429 long quota stall (%.1fs) on %s; failing over to %s",
                            delay,
                            self._active_gemini_model,
                            nxt,
                        )
                        self._active_gemini_model = nxt
                        continue
                    if attempt < max_retries:
                        logger.warning(
                            "Gemini 429 rate limit (%s vs %s); sleeping %.1fs before retry %d/%d",
                            poly.market_id,
                            sx.market_hash,
                            delay,
                            attempt + 1,
                            max_retries,
                        )
                        await self._sleeper(delay)
                        attempt += 1
                        continue
                    raise _GeminiRateLimitError(err_str) from exc
                if "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower():
                    if attempt < max_retries:
                        delay = min(30.0, 2.0 * (2**attempt)) + random.uniform(0.0, 1.0)
                        logger.warning(
                            "Gemini 503 unavailable (%s vs %s); backoff %.1fs before retry %d/%d",
                            poly.market_id, sx.market_hash, delay, attempt + 1, max_retries,
                        )
                        await self._sleeper(delay)
                        attempt += 1
                        continue
                    # Defer via the same cooldown path as 429 so the candidate is retried later, never dropped
                    raise _GeminiRateLimitError(err_str) from exc
                if "404" in err_str or "NOT_FOUND" in err_str:
                    nxt = _next_fallback(self._active_gemini_model)
                    if nxt is not None:
                        logger.warning(
                            "Model %s unavailable (%s); switching to %s",
                            self._active_gemini_model,
                            exc,
                            nxt,
                        )
                        self._active_gemini_model = nxt
                        continue
                logger.warning("Gemini match call failed (%s vs %s): %s", poly.market_id, sx.market_hash, exc)
                return None
        return None

    def find_candidate_pairs(
        self,
        poly_markets: list[PolymarketMarket],
        sx_markets: list[SXBetMarket],
        *,
        now_ts: float | None = None,
        min_overlap: float = 0.55,
    ) -> list[tuple[PolymarketMarket, SXBetMarket, str]]:
        """Deterministically bucket & filter candidate pairs by ``(sport, kickoff_bucket ± 1h)``."""
        now = now_ts if now_ts is not None else time.time()
        post_track = self.settings.post_kickoff_track_sec
        bucket_sec = self.settings.kickoff_bucket_sec

        sx_buckets: dict[tuple[str, int], list[SXBetMarket]] = defaultdict(list)
        for sx in sx_markets:
            if not _is_sx_market_eligible(
                sx,
                now,
                post_kickoff_track_sec=post_track,
                allow_player_props=self.settings.enable_player_props,
            ):
                continue
            sport = canonicalize_sport([sx.sport_label, sx.league_label])
            b = int(sx.kickoff_ts // bucket_sec)
            sx_buckets[(sport, b)].append(sx)

        candidates: list[tuple[PolymarketMarket, SXBetMarket, str]] = []
        for poly in poly_markets:
            if not _is_poly_market_eligible(
                poly,
                now,
                post_kickoff_track_sec=post_track,
                allow_player_props=self.settings.enable_player_props,
            ):
                continue
            sport = canonicalize_sport(poly.sport_tags + [poly.event_slug, poly.event_title])
            b = int(poly.kickoff_ts // bucket_sec)

            # Search buckets within ±1 hour (3600s)
            if poly.kickoff_ts <= 0:
                continue
            nearby_sx: list[SXBetMarket] = []
            for offset in (-1, 0, 1):
                nearby_sx.extend(sx_buckets.get((sport, b + offset), []))
                if sport == "other":
                    # If Polymarket lacked tags, still check all sports in same time window
                    for (s_key, b_key), items in sx_buckets.items():
                        if b_key == b + offset and s_key != "other":
                            nearby_sx.extend(items)

            poly_kind, poly_line = _classify_poly_kind_and_line(poly)
            if poly_kind == "spread" and not self.settings.enable_spreads:
                continue
            if self._is_started_or_dead(poly.kickoff_ts, now):
                continue
            for sx in nearby_sx:
                if sx.kickoff_ts <= 0 or abs(poly.kickoff_ts - sx.kickoff_ts) > 3600:
                    continue
                if self._is_started_or_dead(sx.kickoff_ts, now):
                    continue
                sx_kind, sx_line = _classify_sx_kind_and_line(sx)
                if poly_kind != sx_kind:
                    continue
                if sx_kind == "spread" and not self.settings.enable_spreads:
                    continue
                if poly_kind in {"total", "spread"} and (
                    poly_line is None or sx_line is None or abs(poly_line - sx_line) > 1e-6
                ):
                    continue
                if _token_overlap_score(poly, sx) >= min_overlap:
                    canon_sport = canonicalize_sport([sx.sport_label, sx.league_label])
                    candidates.append((poly, sx, canon_sport))

        # Prioritize naturally 2-outcome sports (Tennis, Basketball, American Football, Esports, MMA, Baseball)
        # and soonest kickoff so clean 2-way sports are discovered and verified continuously first.
        candidates.sort(
            key=lambda item: (
                0 if item[2] in _NATURALLY_TWO_WAY_SPORTS else 1,
                min(item[0].kickoff_ts, item[1].kickoff_ts),
                -_token_overlap_score(item[0], item[1]),
            )
        )
        return candidates

    async def _gemini_verify_one(
        self,
        poly: PolymarketMarket,
        sx: SXBetMarket,
        sport: str,
        stats: dict[str, int],
        sem: asyncio.Semaphore,
        quota_exhausted: asyncio.Event,
        batch_total: int,
    ) -> None:
        """Verify ONE ambiguous candidate with Gemini, gate it, and persist the decision (pos or neg)."""
        if quota_exhausted.is_set():
            return
        pair_id = f"{poly.market_id}:{sx.market_hash}"
        async with sem:
            if quota_exhausted.is_set():
                return
            stats["queried"] += 1
            try:
                verdict = await self._verify_with_gemini_raise_429(poly, sx)
            except _GeminiRateLimitError:
                if not quota_exhausted.is_set():
                    self._gemini_cooldown_until = time.time() + 300.0
                    logger.warning(
                        "Gemini 429 quota persisted after retries; entering 300s cooldown and pausing remaining %d candidates",
                        batch_total - stats["queried"],
                    )
                    quota_exhausted.set()
                return
            if verdict is None:
                return

            valid_token = verdict.poly_token_id in poly.clob_token_ids
            spread_ok = True
            canon_ok = False
            canon_reason = "Invalid token/side"
            if valid_token and verdict.sx_side in (1, 2):
                idx_chk = poly.clob_token_ids.index(verdict.poly_token_id)
                sx_target_chk = sx.outcome_one_name if verdict.sx_side == 1 else sx.outcome_two_name
                spread_ok = validate_spread_complement(poly.question, poly.outcomes[idx_chk], sx_target_chk)
                canon_ok, canon_reason = validate_canonical_pair(
                    poly,
                    sx,
                    poly_idx=idx_chk,
                    sx_side=verdict.sx_side,
                    allow_player_props=self.settings.enable_player_props,
                    allow_spreads=self.settings.enable_spreads,
                )

            is_promoted = (
                verdict.is_same_fixture
                and verdict.settlement_rules_match
                and verdict.is_strictly_two_way
                and verdict.confidence >= self.settings.min_match_confidence
                and valid_token
                and verdict.sx_market_hash == sx.market_hash
                and verdict.sx_side in (1, 2)
                and spread_ok
                and canon_ok
            )

            matched_pair: MatchedPair | None = None
            if is_promoted:
                stats["promoted"] += 1
                idx = poly.clob_token_ids.index(verdict.poly_token_id)
                poly_outcome = poly.outcomes[idx]
                sx_target = sx.outcome_one_name if verdict.sx_side == 1 else sx.outcome_two_name
                match_key = f"{verdict.poly_token_id}:{sx.market_hash}:{verdict.sx_side}"
                matched_pair = MatchedPair(
                    match_key=match_key,
                    sport=sport,
                    league=sx.league_label,
                    event_title=f"{sx.team_one_name} vs {sx.team_two_name}",
                    kickoff_ts=min(poly.kickoff_ts, sx.kickoff_ts),
                    poly_event_id=poly.event_id,
                    poly_market_id=poly.market_id,
                    poly_condition_id=poly.condition_id,
                    poly_question=poly.question,
                    poly_outcome=poly_outcome,
                    poly_token_id=verdict.poly_token_id,
                    poly_event_slug=poly.event_slug,
                    sx_event_id=sx.event_id,
                    sx_market_hash=sx.market_hash,
                    sx_market_type=sx.market_type,
                    sx_outcome_one=sx.outcome_one_name,
                    sx_outcome_two=sx.outcome_two_name,
                    sx_side=verdict.sx_side,
                    sx_target_outcome_name=sx_target,
                    sx_line=sx.line,
                    settlement_rule=verdict.settlement_rule_summary,
                    confidence=verdict.confidence,
                    matched_at_ts=time.time(),
                    market_family=parse_poly_canonical(poly, outcome_idx=idx).market_family,
                    period_scope=parse_poly_canonical(poly, outcome_idx=idx).period_scope,
                    verified_by="gemini",
                    poly_outcome_label=poly_outcome,
                    sx_taker_outcome_label=sx_target,
                    sx_is_outcome_one_taker=(verdict.sx_side == 1),
                    poly_fee_rate_bps=poly.fee_rate_bps,
                )
                matched_pair = stamp_settlement_fields(matched_pair, poly)
                pol_ok, pol_reason = verify_settlement_parity(matched_pair)[:2]
                if pol_ok:
                    pol_ok, pol_reason = verify_outcome_polarity(matched_pair, allow_spreads=self.settings.enable_spreads)
                if not pol_ok:
                    matched_pair = None
                    stats["promoted"] -= 1
                    stats["rejected"] += 1
                    verdict.reasoning = pol_reason
                else:
                    logger.info(
                        "Promoted pair [%.2f]: %s | Poly='%s' <-> SX='%s' (%s)",
                        verdict.confidence,
                        matched_pair.event_title,
                        poly_outcome,
                        sx_target,
                        verdict.settlement_rule_summary,
                    )
            else:
                stats["rejected"] += 1

            await self._save_decision_and_pair(
                pair_id=pair_id,
                poly_market_id=poly.market_id,
                sx_market_hash=sx.market_hash,
                status="MATCHED" if matched_pair else "REJECTED",
                confidence=verdict.confidence,
                reason=verdict.reasoning,
                matched_pair=matched_pair,
                now_ts=time.time(),
            )
            if stats["queried"] % 10 == 0 or stats["queried"] == batch_total:
                logger.info(
                    "Matcher progress: %d/%d queried (promoted=%d, rejected=%d)",
                    stats["queried"],
                    batch_total,
                    stats["promoted"],
                    stats["rejected"],
                )

    async def run_gemini_batch(self, *, max_items: int | None = None) -> dict[str, int]:
        """Decoupled Gemini pass: verify up to GEMINI_VERIFY_BATCH_SIZE queued candidates concurrently.

        Concurrency is bounded by GEMINI_VERIFY_CONCURRENCY *and* the shared RPM pacer; a persistent
        429 enters a 300s cooldown. Decisions (positive and negative) persist in ``candidate_decisions``
        so a candidate is never re-sent. Started/expired fixtures are dropped from the queue first.
        """
        out = {"queried": 0, "promoted": 0, "rejected": 0, "skipped": 0}
        ds = self.discovery_stats
        if self._genai_client is None or not self._gemini_queue:
            ds["gemini_queue"] = len(self._gemini_queue)
            return out
        now = time.time()
        if now < self._gemini_cooldown_until:
            ds["gemini_cooldown_until"] = self._gemini_cooldown_until
            return out
        t0 = time.perf_counter()
        try:
            decided = await self._load_decided_pair_ids()
        except Exception as exc:
            logger.warning("Gemini batch: decision cache read failed (%s); skipping batch", exc)
            return out
        for pid in list(self._gemini_queue):
            p, s, _sp = self._gemini_queue[pid]
            if pid in decided or self._is_started_or_dead(min(p.kickoff_ts, s.kickoff_ts), now):
                self._gemini_queue.pop(pid, None)
        items = sorted(self._gemini_queue.items(), key=lambda kv: min(kv[1][0].kickoff_ts, kv[1][1].kickoff_ts))
        limit = int(self.settings.gemini_verify_batch_size)
        if max_items is not None:
            limit = min(limit, int(max_items))
        batch = items[: max(0, limit)]
        if not batch:
            ds["gemini_queue"] = 0
            return out

        stats = {"queried": 0, "promoted": 0, "rejected": 0}
        sem = asyncio.Semaphore(max(1, int(self.settings.gemini_verify_concurrency)))
        quota_exhausted = asyncio.Event()
        results = await asyncio.gather(
            *(
                self._gemini_verify_one(p, s, sp, stats, sem, quota_exhausted, len(batch))
                for _pid, (p, s, sp) in batch
            ),
            return_exceptions=True,
        )
        for (pid, _v), r in zip(batch, results):
            if isinstance(r, BaseException) and not isinstance(r, Exception):
                raise r
            if isinstance(r, Exception):
                out["skipped"] += 1
                logger.warning("Gemini verify error for %s: %s", pid, r)
        try:
            decided_after = await self._load_decided_pair_ids()
            for pid, _v in batch:
                if pid in decided_after:
                    self._gemini_queue.pop(pid, None)
        except Exception:
            pass
        out["queried"] = stats["queried"]
        out["promoted"] = stats["promoted"]
        out["rejected"] = stats["rejected"]
        ds["gemini_batches"] += 1
        ds["last_gemini_batch_ts"] = time.time()
        ds["last_gemini_batch_duration_sec"] = round(time.perf_counter() - t0, 2)
        ds["gemini_queried_last"] = out["queried"]
        ds["gemini_promoted_last"] = out["promoted"]
        ds["gemini_rejected_last"] = out["rejected"]
        ds["gemini_queried_total"] += out["queried"]
        ds["gemini_promoted_total"] += out["promoted"]
        ds["gemini_queue"] = len(self._gemini_queue)
        ds["gemini_cooldown_until"] = self._gemini_cooldown_until
        logger.info(
            "Gemini batch done in %.1fs: queried=%d promoted=%d rejected=%d errors=%d | queue_left=%d (concurrency=%d, rpm=%d)",
            ds["last_gemini_batch_duration_sec"],
            out["queried"],
            out["promoted"],
            out["rejected"],
            out["skipped"],
            ds["gemini_queue"],
            int(self.settings.gemini_verify_concurrency),
            int(self.settings.gemini_rpm_limit),
        )
        return out

    async def run_once(
        self,
        *,
        drain: bool = False,
        default_batch_cap: int = 40,
        max_hours_ahead: float | None = None,
        run_gemini: bool = True,
    ) -> list[MatchedPair]:
        """Discovery + deterministic matching; ambiguous candidates are queued for Gemini.

        ``run_gemini=False`` (24/7 mode) returns immediately after the deterministic pass and leaves
        the queue to the decoupled :meth:`run_gemini_batch` worker.
        """
        now_ts = time.time()
        t_cycle0 = time.perf_counter()
        self.last_discovery_ts = now_ts
        await init_sqlite_db(self.settings.sqlite_db_path)

        poly_markets, sx_markets = await asyncio.gather(
            self.poly_client.fetch_prematch_binary_markets(
                now_ts=now_ts,
                include_v2=self.settings.poly_gamma_include_v2,
                post_kickoff_track_sec=self.settings.post_kickoff_track_sec,
            ),
            self.sx_client.fetch_active_prematch_markets(
                now_ts=now_ts,
                post_kickoff_track_sec=self.settings.post_kickoff_track_sec,
            ),
        )
        matched_sx_events = await self._load_matched_sx_event_ids()

        # New reverse SX-first discovery: search Polymarket directly for active unmatched SX fixtures
        # so games outside Gamma tag pagination/offset=2000 (e.g., La Liga, NCAA, J-League, K2) are found.
        search_fn = getattr(self.poly_client, "search_events_for_queries", None)
        if callable(search_fn) and sx_markets:
            unmatched_ev_sample: dict[str, SXBetMarket] = {}
            for sm in sx_markets:
                if (
                    sm.event_id
                    and sm.event_id not in matched_sx_events
                    and sm.event_id not in unmatched_ev_sample
                    and _is_sx_market_eligible(sm, now_ts, post_kickoff_track_sec=self.settings.post_kickoff_track_sec)
                    and sm.team_one_name
                    and sm.team_two_name
                ):
                    unmatched_ev_sample[sm.event_id] = sm
            unmatched_sorted = sorted(unmatched_ev_sample.values(), key=lambda x: x.kickoff_ts)
            queries: list[str] = []
            for sm in unmatched_sorted:
                q_team = re.sub(r"\s+(?:FC|SC|CF|FK|AC|W|\(W\))$", "", sm.team_one_name.strip(), flags=re.IGNORECASE).strip()
                if len(q_team) >= 3:
                    queries.append(q_team)
            if queries:
                try:
                    extra_poly = await search_fn(
                        queries,
                        now_ts=now_ts,
                        post_kickoff_track_sec=self.settings.post_kickoff_track_sec,
                    )
                    if extra_poly:
                        existing_keys = {(m.market_id, tuple(m.clob_token_ids)) for m in poly_markets}
                        added = 0
                        for pm in extra_poly:
                            pk = (pm.market_id, tuple(pm.clob_token_ids))
                            if pk not in existing_keys:
                                existing_keys.add(pk)
                                poly_markets.append(pm)
                                added += 1
                        if added > 0:
                            logger.info(
                                "SX-first reverse Polymarket search added %d binary markets from %d unmatched SX events",
                                added,
                                len(unmatched_sorted),
                            )
                except Exception as exc:
                    logger.debug("SX-first reverse Polymarket search skipped: %s", exc)

        logger.info(
            "Matcher catalog fetched: %d Polymarket binary pre-match, %d SX Bet pre-match",
            len(poly_markets),
            len(sx_markets),
        )
        # Read-only snapshot shared with the multi-venue dry-run engine (avoids a duplicate catalog sweep).
        self.last_catalog = (now_ts, list(poly_markets), list(sx_markets))

        decided_ids = await self._load_decided_pair_ids()
        # CPU-heavy O(n*m) scan over ~50k x ~9k markets: run in a worker thread so the event loop keeps answering
        # WebSocket pings (event-loop starvation caused SX "no pong" disconnects every ~8 min).
        candidates = await asyncio.to_thread(self.find_candidate_pairs, poly_markets, sx_markets, now_ts=now_ts)
        new_candidates = [
            (p, s, sp) for (p, s, sp) in candidates if f"{p.market_id}:{s.market_hash}" not in decided_ids
        ]
        if max_hours_ahead is not None and max_hours_ahead > 0:
            cutoff_ts = now_ts + max_hours_ahead * 3600.0
            new_candidates = [
                (p, s, sp) for (p, s, sp) in new_candidates if min(p.kickoff_ts, s.kickoff_ts) <= cutoff_ts
            ]
        next_24h_count = sum(
            1 for (p, s, _) in new_candidates if min(p.kickoff_ts, s.kickoff_ts) <= now_ts + 86400.0
        )
        total_unseen = len(new_candidates)
        stats = {"queried": 0, "auto_matched": 0, "auto_rejected": 0, "promoted": 0, "rejected": 0}
        ambiguous_candidates: list[tuple[PolymarketMarket, SXBetMarket, str]] = []

        # Fast deterministic pass across ALL unseen candidates (promotes clear 2-way NBA/Tennis/Spread/Total
        # markets and rejects obvious draw/period traps in <0.1s without burning Gemini quota)
        for p, s, sp in new_candidates:
            verdict_kind, auto_pair, auto_conf, auto_reason = deterministic_verify_pair(
                p,
                s,
                sp,
                allow_player_props=self.settings.enable_player_props,
                allow_spreads=self.settings.enable_spreads,
            )
            if verdict_kind == "MATCHED" and auto_pair is not None:
                auto_pair = _attach_polarity_labels(auto_pair, fee_rate_bps=p.fee_rate_bps)
                auto_pair = stamp_settlement_fields(auto_pair, p)
                pol_ok, pol_reason = verify_settlement_parity(auto_pair)[:2]
                if pol_ok:
                    pol_ok, pol_reason = verify_outcome_polarity(auto_pair, allow_spreads=self.settings.enable_spreads)
                if not pol_ok:
                    stats["auto_rejected"] += 1
                    stats["rejected"] += 1
                    await self._save_decision_and_pair(
                        pair_id=f"{p.market_id}:{s.market_hash}",
                        poly_market_id=p.market_id,
                        sx_market_hash=s.market_hash,
                        status="REJECTED",
                        confidence=0.99,
                        reason=pol_reason,
                        matched_pair=None,
                        now_ts=time.time(),
                    )
                    continue
                stats["auto_matched"] += 1
                stats["promoted"] += 1
                await self._save_decision_and_pair(
                    pair_id=f"{p.market_id}:{s.market_hash}",
                    poly_market_id=p.market_id,
                    sx_market_hash=s.market_hash,
                    status="MATCHED",
                    confidence=auto_conf,
                    reason=auto_reason,
                    matched_pair=auto_pair,
                    now_ts=time.time(),
                )
            elif verdict_kind == "REJECTED":
                stats["auto_rejected"] += 1
                stats["rejected"] += 1
                await self._save_decision_and_pair(
                    pair_id=f"{p.market_id}:{s.market_hash}",
                    poly_market_id=p.market_id,
                    sx_market_hash=s.market_hash,
                    status="REJECTED",
                    confidence=auto_conf,
                    reason=auto_reason,
                    matched_pair=None,
                    now_ts=time.time(),
                )
            else:
                ambiguous_candidates.append((p, s, sp))

        logger.info(
            "Matcher candidate pairs: %d total, %d unseen (%d in next 24h%s) | auto=(+%d/-%d) | Gemini queued=%d",
            len(candidates),
            total_unseen,
            next_24h_count,
            ", drain=True" if drain else "",
            stats["auto_matched"],
            stats["auto_rejected"],
            len(ambiguous_candidates),
        )
        self._gemini_queue = {f"{p.market_id}:{s.market_hash}": (p, s, sp) for (p, s, sp) in ambiguous_candidates}
        ds = self.discovery_stats
        ds["catalog_poly"] = len(poly_markets)
        ds["catalog_sx"] = len(sx_markets)
        ds["candidates_total"] = len(candidates)
        ds["candidates_unseen"] = total_unseen
        ds["deterministic_matched_last"] = stats["auto_matched"]
        ds["deterministic_rejected_last"] = stats["auto_rejected"]
        ds["gemini_queue"] = len(self._gemini_queue)

        if run_gemini:
            g = await self.run_gemini_batch(max_items=None if drain else default_batch_cap)
            stats["queried"] += g["queried"]
            stats["promoted"] += g["promoted"]
            stats["rejected"] += g["rejected"]

        active_pairs = await self.load_active_pairs(now_ts=time.time())
        self._export_matched_pairs_json(active_pairs)
        ds = self.discovery_stats
        ds["discovery_cycles"] += 1
        ds["last_discovery_ts"] = time.time()
        ds["last_discovery_duration_sec"] = round(time.perf_counter() - t_cycle0, 2)
        ds["active_pairs"] = len(active_pairs)
        ds["last_discovery_error"] = ""
        logger.info(
            "Matcher cycle complete: queried=%d promoted=%d rejected=%d active_pairs=%d",
            stats["queried"],
            stats["promoted"],
            stats["rejected"],
            len(active_pairs),
        )
        return active_pairs


async def _run_gemini_smoke_test(settings: Settings) -> int:
    client = build_genai_client(settings.gemini_api_key, use_vertexai=settings.gemini_use_vertexai)
    if client is None:
        print("ERROR: GEMINI_API_KEY is missing in .env", file=sys.stderr)
        return 1

    sample_poly = PolymarketMarket(
        event_id="smoke_ev",
        event_title="Los Angeles Lakers vs Boston Celtics",
        event_slug="nba-lal-bos",
        sport_tags=["Basketball", "NBA"],
        market_id="smoke_poly_m1",
        condition_id="0xsmoke",
        question="NBA: Los Angeles Lakers vs Boston Celtics - Moneyline",
        group_item_title="",
        outcomes=["Lakers", "Celtics"],
        clob_token_ids=["111111", "222222"],
        outcome_prices=[0.48, 0.52],
        kickoff_ts=time.time() + 7200,
        neg_risk=False,
    )
    sample_sx = SXBetMarket(
        event_id="smoke_sx_ev",
        market_hash="0xsmokesx",
        market_type=52,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="Los Angeles Lakers",
        team_two_name="Boston Celtics",
        outcome_one_name="Los Angeles Lakers",
        outcome_two_name="Boston Celtics",
        outcome_void_name="",
        line=None,
        kickoff_ts=time.time() + 7200,
    )
    matcher = HybridMatcher(settings, PolymarketClient(), SXBetClient())
    resp = await matcher._verify_with_gemini(sample_poly, sample_sx)
    if resp is None:
        print("ERROR: Gemini smoke test failed to return a valid GeminiMatchResponse", file=sys.stderr)
        return 1
    print("Gemini smoke test PASSED:")
    print(resp.model_dump_json(indent=2))
    return 0


async def _run_matcher_once_cli(
    settings: Settings, *, drain: bool = False, max_hours_ahead: float | None = None
) -> int:
    poly = PolymarketClient(
        gamma_url=settings.poly_gamma_api_url,
        clob_url=settings.poly_clob_api_url,
        ws_url=settings.poly_ws_url,
        sports_tag_id=settings.poly_sports_tag_id,
        proxy_url=settings.poly_proxy_url,
    )
    sx = SXBetClient(
        api_url=settings.sx_api_url,
        ws_url=settings.sx_ws_url,
        api_key=settings.sx_api_key,
    )
    try:
        matcher = HybridMatcher(settings, poly, sx)
        pairs = await matcher.run_once(drain=drain, max_hours_ahead=max_hours_ahead)
        print(f"\nActive verified matched pairs: {len(pairs)}")
        for idx, p in enumerate(pairs[:15], start=1):
            print(
                f"  [{idx}] {p.event_title} | kickoff={int(p.kickoff_ts)} | "
                f"Poly('{p.poly_question}' -> '{p.poly_outcome}') <-> "
                f"SX('{p.sx_target_outcome_name}', side={p.sx_side}) | "
                f"rule={p.settlement_rule} | conf={p.confidence:.2f}"
            )
        return 0
    finally:
        await asyncio.gather(poly.close(), sx.close(), return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Matcher CLI (Gemini smoke test & single discovery pass).")
    parser.add_argument("--test-gemini", action="store_true", help="Run a 1-call GeminiMatchResponse smoke test.")
    parser.add_argument("--once", action="store_true", help="Run a single live discovery + matching pass.")
    parser.add_argument("--drain", action="store_true", help="Process all uncached candidate pairs without batch cap.")
    parser.add_argument("--hours", type=float, default=None, help="Only verify unseen candidates kicking off within N hours.")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    if args.test_gemini:
        raise SystemExit(asyncio.run(_run_gemini_smoke_test(settings)))
    if args.once:
        raise SystemExit(asyncio.run(_run_matcher_once_cli(settings, drain=args.drain, max_hours_ahead=args.hours)))
    parser.print_help()


if __name__ == "__main__":
    main()
