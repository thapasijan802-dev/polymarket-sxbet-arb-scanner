"""Deterministic cross-venue team normalization + persistent alias cache (zero-Gemini matching).

Builds on ``matcher.normalize_name`` (ASCII fold, club affix strip, city/alias maps) and adds:
- US pro-league nickname / acronym expansion ("Knicks", "NYK" -> "new york knicks"),
- token-set fuzzy matching restricted to a strict kickoff window,
- a SQLite alias cache so a resolved (venue, raw name) -> canonical mapping is reused forever.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import logging
from pathlib import Path
from contextlib import closing
import sqlite3
import threading
import time

from matcher import normalize_name

logger = logging.getLogger(__name__)

KICKOFF_WINDOW_SEC = 15 * 60

# league -> [(full canonical name, nickname, acronyms...)]
_PRO_TEAMS: dict[str, list[tuple[str, ...]]] = {
    "basketball": [
        ("atlanta hawks", "hawks", "atl"), ("boston celtics", "celtics", "bos"), ("brooklyn nets", "nets", "bkn", "bk"),
        ("charlotte hornets", "hornets", "cha"), ("chicago bulls", "bulls", "chi"), ("cleveland cavaliers", "cavaliers", "cle", "cavs"),
        ("dallas mavericks", "mavericks", "dal", "mavs"), ("denver nuggets", "nuggets", "den"), ("detroit pistons", "pistons", "det"),
        ("golden state warriors", "warriors", "gsw", "gs"), ("houston rockets", "rockets", "hou"), ("indiana pacers", "pacers", "ind"),
        ("los angeles clippers", "clippers", "lac"), ("los angeles lakers", "lakers", "lal"), ("memphis grizzlies", "grizzlies", "mem"),
        ("miami heat", "heat", "mia"), ("milwaukee bucks", "bucks", "mil"), ("minnesota timberwolves", "timberwolves", "min", "wolves"),
        ("new orleans pelicans", "pelicans", "nop", "no"), ("new york knicks", "knicks", "nyk", "ny"), ("oklahoma city thunder", "thunder", "okc"),
        ("orlando magic", "magic", "orl"), ("philadelphia 76ers", "76ers", "phi", "sixers"), ("phoenix suns", "suns", "phx"),
        ("portland trail blazers", "trail blazers", "por", "blazers"), ("sacramento kings", "kings", "sac"),
        ("san antonio spurs", "spurs", "sas", "sa"), ("toronto raptors", "raptors", "tor"), ("utah jazz", "jazz", "uta"),
        ("washington wizards", "wizards", "was", "wsh"),
    ],
    "american_football": [
        ("arizona cardinals", "cardinals", "ari"), ("atlanta falcons", "falcons", "atl"), ("baltimore ravens", "ravens", "bal"),
        ("buffalo bills", "bills", "buf"), ("carolina panthers", "panthers", "car"), ("chicago bears", "bears", "chi"),
        ("cincinnati bengals", "bengals", "cin"), ("cleveland browns", "browns", "cle"), ("dallas cowboys", "cowboys", "dal"),
        ("denver broncos", "broncos", "den"), ("detroit lions", "lions", "det"), ("green bay packers", "packers", "gb"),
        ("houston texans", "texans", "hou"), ("indianapolis colts", "colts", "ind"), ("jacksonville jaguars", "jaguars", "jax"),
        ("kansas city chiefs", "chiefs", "kc"), ("las vegas raiders", "raiders", "lv"), ("los angeles chargers", "chargers", "lac"),
        ("los angeles rams", "rams", "lar", "la"), ("miami dolphins", "dolphins", "mia"), ("minnesota vikings", "vikings", "min"),
        ("new england patriots", "patriots", "ne"), ("new orleans saints", "saints", "no"), ("new york giants", "giants", "nyg"),
        ("new york jets", "jets", "nyj"), ("philadelphia eagles", "eagles", "phi"), ("pittsburgh steelers", "steelers", "pit"),
        ("san francisco 49ers", "49ers", "sf", "niners"), ("seattle seahawks", "seahawks", "sea"), ("tampa bay buccaneers", "buccaneers", "tb", "bucs"),
        ("tennessee titans", "titans", "ten"), ("washington commanders", "commanders", "was", "wsh"),
    ],
    "hockey": [
        ("anaheim ducks", "ducks", "ana"), ("boston bruins", "bruins", "bos"), ("buffalo sabres", "sabres", "buf"),
        ("calgary flames", "flames", "cgy"), ("carolina hurricanes", "hurricanes", "car"), ("chicago blackhawks", "blackhawks", "chi"),
        ("colorado avalanche", "avalanche", "col"), ("columbus blue jackets", "blue jackets", "cbj"), ("dallas stars", "stars", "dal"),
        ("detroit red wings", "red wings", "det"), ("edmonton oilers", "oilers", "edm"), ("florida panthers", "panthers", "fla"),
        ("los angeles kings", "kings", "lak"), ("minnesota wild", "wild", "min"), ("montreal canadiens", "canadiens", "mtl"),
        ("nashville predators", "predators", "nsh"), ("new jersey devils", "devils", "njd"), ("new york islanders", "islanders", "nyi"),
        ("new york rangers", "rangers", "nyr"), ("ottawa senators", "senators", "ott"), ("philadelphia flyers", "flyers", "phi"),
        ("pittsburgh penguins", "penguins", "pit"), ("san jose sharks", "sharks", "sjs"), ("seattle kraken", "kraken", "sea"),
        ("st louis blues", "blues", "stl"), ("tampa bay lightning", "lightning", "tbl"), ("toronto maple leafs", "maple leafs", "tor"),
        ("utah mammoth", "mammoth", "uta"), ("vancouver canucks", "canucks", "van"), ("vegas golden knights", "golden knights", "vgk"),
        ("washington capitals", "capitals", "wsh"), ("winnipeg jets", "jets", "wpg"),
    ],
    "baseball": [
        ("arizona diamondbacks", "diamondbacks", "ari"), ("atlanta braves", "braves", "atl"), ("baltimore orioles", "orioles", "bal"),
        ("boston red sox", "red sox", "bos"), ("chicago cubs", "cubs", "chc"), ("chicago white sox", "white sox", "cws"),
        ("cincinnati reds", "reds", "cin"), ("cleveland guardians", "guardians", "cle"), ("colorado rockies", "rockies", "col"),
        ("detroit tigers", "tigers", "det"), ("houston astros", "astros", "hou"), ("kansas city royals", "royals", "kc"),
        ("los angeles angels", "angels", "laa"), ("los angeles dodgers", "dodgers", "lad"), ("miami marlins", "marlins", "mia"),
        ("milwaukee brewers", "brewers", "mil"), ("minnesota twins", "twins", "min"), ("new york mets", "mets", "nym"),
        ("new york yankees", "yankees", "nyy"), ("athletics", "athletics", "ath", "oak"), ("philadelphia phillies", "phillies", "phi"),
        ("pittsburgh pirates", "pirates", "pit"), ("san diego padres", "padres", "sd"), ("san francisco giants", "giants", "sf"),
        ("seattle mariners", "mariners", "sea"), ("st louis cardinals", "cardinals", "stl"), ("tampa bay rays", "rays", "tb"),
        ("texas rangers", "rangers", "tex"), ("toronto blue jays", "blue jays", "tor"), ("washington nationals", "nationals", "wsh"),
    ],
}

# Soccer/club spellings that ASCII-folding alone does not unify
_EXTRA_ALIASES: dict[str, str] = {
    "bayern munchen": "bayern munich", "munchen": "munich", "koln": "cologne", "inter milan": "inter",
    "internazionale": "inter", "man utd": "manchester united", "man united": "manchester united",
    "man city": "manchester city", "spurs": "tottenham", "tottenham hotspur": "tottenham", "wolves": "wolverhampton",
    "wolverhampton wanderers": "wolverhampton", "psg": "paris saint germain", "paris sg": "paris saint germain",
    "atletico madrid": "atletico", "atl madrid": "atletico", "sporting cp": "sporting", "sporting lisbon": "sporting",
}

_LOOKUP: dict[str, dict[str, str]] = {}
for _sport, _rows in _PRO_TEAMS.items():
    _m: dict[str, str] = {}
    for _row in _rows:
        _full = normalize_name(_row[0])
        for _alias in _row:
            _m.setdefault(_alias, _full)
            _m.setdefault(normalize_name(_alias), _full)
        # "<city> <nickname>" variants normalized identically to venue strings
        _m.setdefault(normalize_name(_row[0]), _full)
    _LOOKUP[_sport] = _m


def canonical_team(name: str, sport: str = "") -> str:
    """Return a stable canonical key for ``name`` (US pro nickname/acronym expansion + club alias folding)."""
    base = normalize_name(name or "")
    if not base:
        return ""
    league = _LOOKUP.get(sport)
    if league:
        if base in league:
            return league[base]
        raw_low = (name or "").strip().lower().rstrip(".")
        if raw_low in league:
            return league[raw_low]
    for k, v in _EXTRA_ALIASES.items():
        if base == k:
            return v
        if f" {k} " in f" {base} ":
            base = f" {base} ".replace(f" {k} ", f" {v} ").strip()
    return base


def team_similarity(a: str, b: str, sport: str = "") -> float:
    """Token-set similarity in ``[0, 1]`` between two canonicalized team names."""
    ca, cb = canonical_team(a, sport), canonical_team(b, sport)
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0
    ta, tb = set(ca.split()), set(cb.split())
    inter = ta & tb
    if inter and (ta <= tb or tb <= ta):
        # "knicks" vs "new york knicks" handled by lookup; containment here covers "aston villa" vs "villa"
        distinctive = {t for t in inter if len(t) >= 4}
        return 0.92 if distinctive else 0.6
    sorted_a, sorted_b = " ".join(sorted(ta)), " ".join(sorted(tb))
    return SequenceMatcher(None, sorted_a, sorted_b).ratio()


def teams_alignment(
    a_home: str, a_away: str, b_home: str, b_away: str, sport: str = "", *, threshold: float = 0.9
) -> str | None:
    """Return ``"direct"`` (a_home==b_home), ``"swapped"`` (a_home==b_away) or ``None`` when not the same fixture."""
    d1, d2 = team_similarity(a_home, b_home, sport), team_similarity(a_away, b_away, sport)
    s1, s2 = team_similarity(a_home, b_away, sport), team_similarity(a_away, b_home, sport)
    direct = min(d1, d2) >= threshold
    swapped = min(s1, s2) >= threshold
    if direct and not swapped:
        return "direct"
    if swapped and not direct:
        return "swapped"
    return None


def kickoff_compatible(a_ts: float, b_ts: float, window_sec: float = KICKOFF_WINDOW_SEC) -> bool:
    return a_ts > 0 and b_ts > 0 and abs(a_ts - b_ts) <= window_sec


class AliasCache:
    """Persistent SQLite map of resolved fixture matches: (venue_a, id_a, venue_b, id_b) -> alignment."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._mem: dict[tuple[str, str, str, str], str] = {}
        self._pending: dict[tuple[str, str, str, str], str] = {}
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as c, c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS xv_alias_cache ("
                "venue_a TEXT, key_a TEXT, venue_b TEXT, key_b TEXT, alignment TEXT, created_ts REAL, "
                "PRIMARY KEY (venue_a, key_a, venue_b, key_b))"
            )
            for va, ka, vb, kb, al in c.execute("SELECT venue_a, key_a, venue_b, key_b, alignment FROM xv_alias_cache"):
                self._mem[(va, ka, vb, kb)] = al

    def get(self, va: str, ka: str, vb: str, kb: str) -> str | None:
        return self._mem.get((va, ka, vb, kb))

    def put(self, va: str, ka: str, vb: str, kb: str, alignment: str) -> None:
        key = (va, ka, vb, kb)
        if self._mem.get(key) == alignment:
            return
        self._mem[key] = alignment
        self._pending[key] = alignment
        if len(self._pending) >= 500:
            self.flush()

    def flush(self) -> None:
        """Persist pending entries in ONE explicitly closed connection (no per-row file descriptors)."""
        if not self._pending:
            return
        now = time.time()
        rows = [(*k, al, now) for k, al in self._pending.items()]
        self._pending.clear()
        try:
            with self._lock, closing(sqlite3.connect(self.db_path, timeout=5.0)) as c, c:
                c.executemany("INSERT OR REPLACE INTO xv_alias_cache VALUES (?,?,?,?,?,?)", rows)
        except sqlite3.Error as exc:
            logger.warning("alias cache flush failed (%d rows): %s", len(rows), exc)

    def __len__(self) -> int:
        return len(self._mem)
