"""Multi-venue DRY-RUN arbitrage engine over ``VenueAdapter`` (Polymarket, SX Bet, BetDEX, Limitless).

One generic matcher/evaluator covers all 6 venue pairs — no pairwise scanners. It NEVER submits orders:
simulated fills are written to SQLite, and ``submit_live`` hard-fails unless every involved adapter declares
``supports_live_execution`` (and even then live routing stays with the Poly<->SX ``ArbExecutor``).

Poly<->SX is skipped here by default because the existing live-capable pipeline already covers it; its pair
counts are reported from that pipeline.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

from team_norm import AliasCache, kickoff_compatible, team_similarity, teams_alignment
from venues.base import (
    SUPPORTED_FAMILIES,
    CanonicalVenueMarket,
    LiveExecutionBlocked,
    QuoteMap,
    VenueAdapter,
    VenueQuote,
    assert_live_execution_allowed,
)

logger = logging.getLogger(__name__)

VENUE_ORDER = ("polymarket", "sxbet", "betdex", "limitless")
ALL_VENUE_PAIRS: tuple[tuple[str, str], ...] = (
    ("polymarket", "sxbet"),
    ("polymarket", "betdex"),
    ("sxbet", "betdex"),
    ("polymarket", "limitless"),
    ("sxbet", "limitless"),
    ("betdex", "limitless"),
)
PRESTART_PRUNE_SEC = 120.0
QUOTE_MAX_AGE_SEC = 20.0
# Per-venue hard budgets: one slow/failing venue can never stall the engine loop or the other venues
DISCOVERY_VENUE_TIMEOUT_SEC = 90.0
QUOTE_VENUE_TIMEOUT_SEC = 45.0
VENUE_LABEL = {"polymarket": "Poly", "sxbet": "SX", "betdex": "BetDEX", "limitless": "Limitless"}
SIM_FILL_DEDUP_SEC = 2 * 3600.0
_TIE_POSSIBLE = frozenset({"american_football", "soccer"})


def pair_label(va: str, vb: str) -> str:
    names = {"polymarket": "Poly", "sxbet": "SX", "betdex": "BetDEX", "limitless": "Limitless"}
    return f"{names.get(va, va)}↔{names.get(vb, vb)}"


def raw_implied(q: VenueQuote) -> float:
    """Fee-free implied cost per $1 payout (for gross margin)."""
    if q.price_kind == "prob":
        return q.raw_price
    if q.price_kind == "back_decimal":
        return 1.0 / q.raw_price
    return (q.raw_price - 1.0) / q.raw_price  # lay: liability / (liability + backer stake)


@dataclass(slots=True)
class CrossVenuePair:
    pair_id: str
    venue_a: str
    venue_b: str
    mkt_a: CanonicalVenueMarket
    mkt_b: CanonicalVenueMarket
    # side of mkt_b that represents the SAME proposition as mkt_a side "a"
    b_same_as_a: str

    @property
    def family(self) -> str:
        return self.mkt_a.market_family

    def combos(self) -> list[tuple[str, str]]:
        """(side on A, opposite-proposition side on B) for both directions."""
        same = self.b_same_as_a
        other = "b" if same == "a" else "a"
        return [("a", other), ("b", same)]


def side_alignment(ma: CanonicalVenueMarket, mb: CanonicalVenueMarket) -> str | None:
    """Return which side of ``mb`` matches ``ma`` side ``a`` (same proposition), else None (refuse)."""
    if ma.market_family == "BINARY_1X2_LEG":
        sa, sb = ma.subject.lower(), mb.subject.lower()
        if sa == "draw" or sb == "draw":
            return "a" if sa == sb else None
        return "a" if team_similarity(ma.subject, mb.subject, ma.sport) >= 0.9 else None
    s_aa = team_similarity(ma.side_a, mb.side_a, ma.sport)
    s_ab = team_similarity(ma.side_a, mb.side_b, ma.sport)
    s_ba = team_similarity(ma.side_b, mb.side_a, ma.sport)
    s_bb = team_similarity(ma.side_b, mb.side_b, ma.sport)
    if min(s_aa, s_bb) >= 0.9 and max(s_ab, s_ba) < 0.9:
        return "a"
    if min(s_ab, s_ba) >= 0.9 and max(s_aa, s_bb) < 0.9:
        return "b"
    return None


def compatibility_reject(ma: CanonicalVenueMarket, mb: CanonicalVenueMarket) -> str:
    """Hard settlement-compatibility gate between two venue markets ("" = compatible)."""
    if ma.sport != mb.sport:
        return "sport mismatch"
    if ma.market_family != mb.market_family or ma.market_family not in SUPPORTED_FAMILIES:
        return f"family mismatch ({ma.market_family} vs {mb.market_family})"
    if ma.period_scope != mb.period_scope or "UNKNOWN" in (ma.period_scope, mb.period_scope):
        return f"period_scope mismatch ({ma.period_scope} vs {mb.period_scope})"
    if ma.line_value != mb.line_value:
        return f"line mismatch ({ma.line_value} vs {mb.line_value})"
    if ma.market_family == "MONEYLINE_2WAY" and ma.sport in _TIE_POSSIBLE:
        if "UNVERIFIED" in (ma.tie_rule, mb.tie_rule) or ma.tie_rule != mb.tie_rule:
            return f"tie settlement mismatch ({ma.tie_rule} vs {mb.tie_rule})"
    return ""


def evaluate_combo(qa: VenueQuote, qb: VenueQuote) -> dict[str, float]:
    eff = qa.cost + qb.cost
    gross = 1.0 - (raw_implied(qa) + raw_implied(qb))
    payout = min(qa.max_payout, qb.max_payout)
    return {
        "eff_cost": eff,
        "gross_margin": gross,
        "net_margin": 1.0 - eff,
        "max_usd_size": payout * eff,
        "max_payout": payout,
    }


class MultiVenueEngine:
    def __init__(
        self,
        adapters: list[VenueAdapter],
        db_path: Path | str,
        *,
        min_net_margin: float = 0.005,
        blocked_sports: frozenset[str] = frozenset(),
        skip_pairs: frozenset[tuple[str, str]] = frozenset({("polymarket", "sxbet")}),
        sim_stake_cap_usd: float = 5.0,
        max_net_margin: float = 0.08,
        discovery_interval_sec: float = 90.0,
        incremental_interval_sec: float = 30.0,
        quote_interval_sec: float = 10.0,
        dry_run: bool = True,
        startup_delay_sec: float = 0.0,
        sync_max_age_sec: float = 90.0,
        sync_max_skew_sec: float = 60.0,
    ) -> None:
        self.startup_delay_sec = startup_delay_sec
        # Same definition as the Poly<->SX scanner: both legs <= heartbeat age and leg timestamps <= skew apart
        self.sync_max_age_sec = sync_max_age_sec
        self.sync_max_skew_sec = sync_max_skew_sec
        self._rows_cache: tuple[float, list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None
        self._match_sig: tuple[Any, ...] = ()
        self.adapters = {a.venue_id: a for a in adapters}
        self.db_path = str(db_path)
        self.min_net_margin = min_net_margin
        self.max_net_margin = max_net_margin
        self.blocked_sports = blocked_sports
        self.skip_pairs = skip_pairs
        self.sim_stake_cap_usd = sim_stake_cap_usd
        self.discovery_interval_sec = discovery_interval_sec
        self.incremental_interval_sec = incremental_interval_sec
        self.quote_interval_sec = quote_interval_sec
        self.dry_run = dry_run
        self.markets: dict[str, dict[str, CanonicalVenueMarket]] = defaultdict(dict)
        self.pairs: dict[str, CrossVenuePair] = {}
        self.quotes: dict[str, QuoteMap] = defaultdict(dict)
        self._open: dict[tuple[str, str], dict[str, Any]] = {}
        self._last_fill: dict[str, float] = {}
        self.cycle_stats: dict[str, Any] = {
            "full_discoveries": 0,
            "incremental_discoveries": 0,
            "quote_cycles": 0,
            "last_discovery_ts": 0.0,
            "rejects": defaultdict(int),
            "venue_errors": {},
        }
        self.external_pair_counts: dict[tuple[str, str], dict[str, int]] = {}
        # Optional provider of counts for venue pairs owned by another pipeline (Poly<->SX live scanner)
        self.external_counts_fn: Any | None = None
        self._init_db()
        self.alias_cache = AliasCache(self.db_path)

    # ---------- persistence ----------
    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as c, c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS xv_pairs (
                    pair_id TEXT PRIMARY KEY, venue_a TEXT, venue_b TEXT, sport TEXT, market_family TEXT,
                    period_scope TEXT, line_value REAL, market_a TEXT, market_b TEXT, title_a TEXT, title_b TEXT,
                    side_a_a TEXT, side_a_b TEXT, b_same_as_a TEXT, kickoff_ts REAL, matched_ts REAL, active INTEGER);
                CREATE TABLE IF NOT EXISTS xv_arb_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, pair_id TEXT, venue_a TEXT, venue_b TEXT, sport TEXT,
                    market_family TEXT, period_scope TEXT, event_title TEXT, leg_a TEXT, leg_b TEXT,
                    raw_a REAL, kind_a TEXT, raw_b REAL, kind_b TEXT, cost_a REAL, cost_b REAL,
                    gross_margin REAL, net_margin REAL, peak_net_margin REAL, max_usd_size REAL,
                    start_ts REAL, end_ts REAL, duration_ms REAL, outcome TEXT);
                CREATE TABLE IF NOT EXISTS xv_sim_fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, mode TEXT, pair_id TEXT, venue_a TEXT, venue_b TEXT,
                    sport TEXT, market_family TEXT, event_title TEXT, leg_a TEXT, leg_b TEXT, raw_a REAL, raw_b REAL,
                    cost_a REAL, cost_b REAL, gross_margin REAL, net_margin REAL, max_usd_size REAL,
                    stake_usd REAL, expected_profit_usd REAL, notes TEXT);
                """
            )

    def _exec(self, sql: str, args: tuple[Any, ...]) -> None:
        self._exec_many(sql, [args])

    def _exec_many(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        """One short-lived, explicitly closed connection per batch (never one fd per row)."""
        if not rows:
            return
        try:
            with closing(sqlite3.connect(self.db_path, timeout=5.0)) as c, c:
                c.executemany(sql, rows)
        except sqlite3.Error as exc:
            logger.warning("xvenue sqlite write failed (%d rows): %s", len(rows), exc)

    # ---------- discovery & matching ----------
    async def discover(self, now: float | None = None, *, incremental: bool = False) -> None:
        now = now or time.time()
        res = await asyncio.gather(
            *(
                asyncio.wait_for(ad.fetch_markets(now, incremental=incremental), timeout=DISCOVERY_VENUE_TIMEOUT_SEC)
                for ad in self.adapters.values()
            ),
            return_exceptions=True,
        )
        for ad, r in zip(self.adapters.values(), res):
            if isinstance(r, BaseException):
                self.cycle_stats["venue_errors"][ad.venue_id] = f"{type(r).__name__}: {r}"[:200]
                logger.warning("xvenue %s discovery failed: %s", ad.venue_id, r)
                continue
            fresh = {cm.market_id: cm for cm in r if cm.kickoff_ts - now > PRESTART_PRUNE_SEC}
            if incremental:
                self.markets[ad.venue_id].update(fresh)
            else:
                self.markets[ad.venue_id] = fresh
            self.cycle_stats["venue_errors"].pop(ad.venue_id, None)
        # prune started (<2 min to kickoff) everywhere
        for vid in list(self.markets):
            self.markets[vid] = {k: v for k, v in self.markets[vid].items() if v.kickoff_ts - now > PRESTART_PRUNE_SEC}
        sig = tuple((vid, len(m), hash(frozenset(m))) for vid, m in sorted(self.markets.items()))
        if sig != self._match_sig:
            t_m = time.perf_counter()
            self.match_all(now)
            self.cycle_stats["last_match_sec"] = round(time.perf_counter() - t_m, 2)
            self._match_sig = sig
        else:
            self.cycle_stats["match_skipped"] = int(self.cycle_stats.get("match_skipped") or 0) + 1
        key = "incremental_discoveries" if incremental else "full_discoveries"
        self.cycle_stats[key] += 1
        self.cycle_stats["last_discovery_ts"] = now

    def _active_venue_pairs(self) -> list[tuple[str, str]]:
        return [p for p in ALL_VENUE_PAIRS if p not in self.skip_pairs and p[0] in self.adapters and p[1] in self.adapters]

    def match_all(self, now: float) -> None:
        new_pairs: dict[str, CrossVenuePair] = {}
        rejects: dict[str, int] = defaultdict(int)
        for va, vb in self._active_venue_pairs():
            ma_list, mb_list = list(self.markets[va].values()), list(self.markets[vb].values())
            # bucket B by (sport, family, kickoff hour) to keep matching ~O(n)
            buckets: dict[tuple[str, str, int], list[CanonicalVenueMarket]] = defaultdict(list)
            for mb in mb_list:
                for h in (int(mb.kickoff_ts // 3600) - 1, int(mb.kickoff_ts // 3600), int(mb.kickoff_ts // 3600) + 1):
                    buckets[(mb.sport, mb.market_family, h)].append(mb)
            for ma in ma_list:
                if ma.sport in self.blocked_sports:
                    continue
                for mb in buckets.get((ma.sport, ma.market_family, int(ma.kickoff_ts // 3600)), []):
                    if not kickoff_compatible(ma.kickoff_ts, mb.kickoff_ts):
                        continue
                    cached = self.alias_cache.get(va, ma.market_id, vb, mb.market_id)
                    if cached == "reject":
                        continue
                    if cached is None:
                        if teams_alignment(ma.home_team, ma.away_team, mb.home_team, mb.away_team, ma.sport) is None:
                            continue
                    reason = compatibility_reject(ma, mb)
                    if reason:
                        rejects[reason.split(" (")[0]] += 1
                        self.alias_cache.put(va, ma.market_id, vb, mb.market_id, "reject")
                        continue
                    same = side_alignment(ma, mb)
                    if same is None:
                        rejects["side alignment ambiguous"] += 1
                        continue
                    self.alias_cache.put(va, ma.market_id, vb, mb.market_id, f"same:{same}")
                    pid = hashlib.sha1(f"{va}|{ma.market_id}|{vb}|{mb.market_id}".encode()).hexdigest()[:16]
                    new_pairs[pid] = CrossVenuePair(pid, va, vb, ma, mb, same)
        added = set(new_pairs) - set(self.pairs)
        self._exec_many(
            "INSERT OR REPLACE INTO xv_pairs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)",
            [
                (
                    pid, p.venue_a, p.venue_b, p.mkt_a.sport, p.family, p.mkt_a.period_scope, p.mkt_a.line_value,
                    p.mkt_a.market_id, p.mkt_b.market_id, p.mkt_a.title, p.mkt_b.title, p.mkt_a.side_a,
                    p.mkt_a.side_b, p.b_same_as_a, p.mkt_a.kickoff_ts, now,
                )
                for pid, p in ((pid, new_pairs[pid]) for pid in added)
            ],
        )
        self.alias_cache.flush()
        self.pairs = new_pairs
        self.cycle_stats["rejects"] = rejects
        if added:
            logger.info("xvenue matched %d new cross-venue pairs (active=%d)", len(added), len(self.pairs))

    # ---------- quoting & evaluation ----------
    async def refresh_quotes(self) -> None:
        need: dict[str, dict[str, CanonicalVenueMarket]] = defaultdict(dict)
        for p in self.pairs.values():
            need[p.venue_a][p.mkt_a.market_id] = p.mkt_a
            need[p.venue_b][p.mkt_b.market_id] = p.mkt_b
        vids = list(need)
        res = await asyncio.gather(
            *(
                asyncio.wait_for(self.adapters[v].fetch_quotes(list(need[v].values())), timeout=QUOTE_VENUE_TIMEOUT_SEC)
                for v in vids
            ),
            return_exceptions=True,
        )
        for v, r in zip(vids, res):
            if isinstance(r, BaseException):
                self.cycle_stats["venue_errors"][v] = f"quotes {type(r).__name__}: {r}"[:200]
                continue
            self.quotes[v] = r

    def evaluate_all(self, now: float | None = None) -> list[dict[str, Any]]:
        now = now or time.time()
        live: set[tuple[str, str]] = set()
        opened: list[dict[str, Any]] = []
        for p in self.pairs.values():
            for sa, sb in p.combos():
                qa = self.quotes[p.venue_a].get((p.mkt_a.market_id, sa))  # type: ignore[arg-type]
                qb = self.quotes[p.venue_b].get((p.mkt_b.market_id, sb))  # type: ignore[arg-type]
                if not qa or not qb or not self._synced(qa, qb, now):
                    continue
                ev = evaluate_combo(qa, qb)
                if ev["net_margin"] < self.min_net_margin:
                    continue
                key = (p.pair_id, sa)
                live.add(key)
                win = self._open.get(key)
                if win is None:
                    win = {
                        "pair": p, "sa": sa, "sb": sb, "qa": qa, "qb": qb, "ev": ev, "start": now, "peak": ev["net_margin"],
                    }
                    self._open[key] = win
                    opened.append(win)
                    self._on_open(win, now)
                else:
                    win.update(qa=qa, qb=qb, ev=ev)
                    win["peak"] = max(win["peak"], ev["net_margin"])
        for key in [k for k in self._open if k not in live]:
            self._close(self._open.pop(key), now)
        return opened

    def _leg_desc(self, m: CanonicalVenueMarket, side: str, q: VenueQuote) -> str:
        label = m.side_a if side == "a" else m.side_b
        return f"{label} @ {q.raw_price:.4f} ({q.price_kind})"

    def _on_open(self, win: dict[str, Any], now: float) -> None:
        p: CrossVenuePair = win["pair"]
        ev, qa, qb = win["ev"], win["qa"], win["qb"]
        outcome, notes = "SIMULATED", ""
        if ev["net_margin"] > self.max_net_margin:
            outcome, notes = "QUARANTINE_SUSPICIOUS_MARGIN", f"net {ev['net_margin']:.2%} > {self.max_net_margin:.0%}"
        elif p.mkt_a.sport in self.blocked_sports:
            outcome, notes = "BLOCKED_SPORT", p.mkt_a.sport
        elif now - self._last_fill.get(p.pair_id, 0.0) < SIM_FILL_DEDUP_SEC:
            outcome, notes = "DEDUP_LOCKED", ""
        elif ev["max_usd_size"] < 1.0:
            outcome, notes = "SKIP_THIN_LIQUIDITY", f"max ${ev['max_usd_size']:.2f}"
        win["outcome"] = outcome
        logger.info(
            "XV ARB OPEN | %s | %s (%s) | %s + %s | gross=%.2f%% net=%.2f%% max=$%.2f | %s",
            pair_label(p.venue_a, p.venue_b), p.mkt_a.title[:60], p.mkt_a.sport,
            self._leg_desc(p.mkt_a, win["sa"], qa), self._leg_desc(p.mkt_b, win["sb"], qb),
            ev["gross_margin"] * 100, ev["net_margin"] * 100, ev["max_usd_size"], outcome,
        )
        if outcome != "SIMULATED":
            return
        self._last_fill[p.pair_id] = now
        stake = min(self.sim_stake_cap_usd, ev["max_usd_size"])
        self._exec(
            "INSERT INTO xv_sim_fills (ts, mode, pair_id, venue_a, venue_b, sport, market_family, event_title, leg_a, leg_b, "
            "raw_a, raw_b, cost_a, cost_b, gross_margin, net_margin, max_usd_size, stake_usd, expected_profit_usd, notes) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                now, "DRY_RUN", p.pair_id, p.venue_a, p.venue_b, p.mkt_a.sport, p.family, p.mkt_a.title,
                self._leg_desc(p.mkt_a, win["sa"], qa), self._leg_desc(p.mkt_b, win["sb"], qb), qa.raw_price, qb.raw_price,
                qa.cost, qb.cost, ev["gross_margin"], ev["net_margin"], ev["max_usd_size"], stake,
                stake * ev["net_margin"] / max(ev["eff_cost"], 1e-9),
                "simulated equal-payout fill" + "".join(f" | fee_model[{q.venue_id}]={q.fee_model}" for q in (qa, qb) if q.fee_model),
            ),
        )

    def _close(self, win: dict[str, Any], now: float) -> None:
        p: CrossVenuePair = win["pair"]
        ev, qa, qb = win["ev"], win["qa"], win["qb"]
        self._exec(
            "INSERT INTO xv_arb_events (pair_id, venue_a, venue_b, sport, market_family, period_scope, event_title, leg_a, leg_b, "
            "raw_a, kind_a, raw_b, kind_b, cost_a, cost_b, gross_margin, net_margin, peak_net_margin, max_usd_size, start_ts, "
            "end_ts, duration_ms, outcome) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                p.pair_id, p.venue_a, p.venue_b, p.mkt_a.sport, p.family, p.mkt_a.period_scope, p.mkt_a.title,
                self._leg_desc(p.mkt_a, win["sa"], qa), self._leg_desc(p.mkt_b, win["sb"], qb), qa.raw_price, qa.price_kind,
                qb.raw_price, qb.price_kind, qa.cost, qb.cost, ev["gross_margin"], ev["net_margin"], win["peak"],
                ev["max_usd_size"], win["start"], now, (now - win["start"]) * 1000.0, win.get("outcome", ""),
            ),
        )

    # ---------- unified scanner rows & per-venue-pair stats ----------
    def _best_combo(self, p: CrossVenuePair, now: float) -> tuple[VenueQuote, VenueQuote, str, str, dict[str, float]] | None:
        best = None
        for sa, sb in p.combos():
            qa = self.quotes[p.venue_a].get((p.mkt_a.market_id, sa))  # type: ignore[arg-type]
            qb = self.quotes[p.venue_b].get((p.mkt_b.market_id, sb))  # type: ignore[arg-type]
            if not qa or not qb:
                continue
            ev = evaluate_combo(qa, qb)
            if best is None or ev["net_margin"] > best[4]["net_margin"]:
                best = (qa, qb, sa, sb, ev)
        return best

    def _synced(self, qa: VenueQuote, qb: VenueQuote, now: float) -> bool:
        return (
            now - qa.ts <= self.sync_max_age_sec
            and now - qb.ts <= self.sync_max_age_sec
            and abs(qa.ts - qb.ts) <= self.sync_max_skew_sec
        )

    def _rows_and_stats(self, max_age_sec: float = 5.0) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Compute rows + per-pair stats ONCE per window (dashboard polls these every second per client)."""
        now = time.time()
        if self._rows_cache is None or now - self._rows_cache[0] > max_age_sec:
            self._rows_cache = (now, self._compute_rows(now), self._compute_pair_stats(now))
        return self._rows_cache[1], self._rows_cache[2]

    def market_rows(self, now: float | None = None) -> list[dict[str, Any]]:
        return self._rows_and_stats()[0]

    def venue_pair_stats(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        return self._rows_and_stats()[1]

    def _compute_rows(self, now: float) -> list[dict[str, Any]]:
        """One row per cross-venue pair in the same unified shape as the Poly<->SX scanner rows."""
        rows: list[dict[str, Any]] = []
        for p in self.pairs.values():
            label = pair_label(p.venue_a, p.venue_b)
            best = self._best_combo(p, now)
            row: dict[str, Any] = {
                "match_key": f"xv:{p.pair_id}",
                "venue_pair": label,
                "event_title": p.mkt_a.title if p.family == "MONEYLINE_2WAY" else f"{p.mkt_a.home_team} vs {p.mkt_a.away_team}",
                "sport": p.mkt_a.sport,
                "league": p.mkt_a.league or p.mkt_b.league,
                "market_family": p.family,
                "period_scope": p.mkt_a.period_scope,
                "kickoff_ts": p.mkt_a.kickoff_ts,
                "dry_run_only": not (
                    getattr(self.adapters.get(p.venue_a), "supports_live_execution", False)
                    and getattr(self.adapters.get(p.venue_b), "supports_live_execution", False)
                ),
                "micro_eligible": False,
                "has_quotes": False,
                "is_non_stale": False,
                "net_margin_pct": None,
                "gross_margin_pct": None,
                "max_exec_usd": 0.0,
                "leg_a": {"venue": VENUE_LABEL.get(p.venue_a, p.venue_a), "selection": p.mkt_a.side_a, "price": None, "kind": ""},
                "leg_b": {"venue": VENUE_LABEL.get(p.venue_b, p.venue_b), "selection": p.mkt_b.side_a, "price": None, "kind": ""},
                "eligible_badge": "WAITING",
            }
            if best is not None:
                qa, qb, sa, sb, ev = best
                synced = self._synced(qa, qb, now)
                row.update(
                    has_quotes=True,
                    is_non_stale=synced,
                    skew_sec=round(abs(qa.ts - qb.ts), 1),
                    net_margin_pct=round(ev["net_margin"] * 100.0, 3),
                    gross_margin_pct=round(ev["gross_margin"] * 100.0, 3),
                    max_exec_usd=round(ev["max_usd_size"], 2),
                    leg_a={
                        "venue": VENUE_LABEL.get(p.venue_a, p.venue_a),
                        "selection": p.mkt_a.side_a if sa == "a" else p.mkt_a.side_b,
                        "price": qa.raw_price,
                        "kind": qa.price_kind,
                        "fee_model": qa.fee_model,
                    },
                    leg_b={
                        "venue": VENUE_LABEL.get(p.venue_b, p.venue_b),
                        "selection": p.mkt_b.side_a if sb == "a" else p.mkt_b.side_b,
                        "price": qb.raw_price,
                        "kind": qb.price_kind,
                        "fee_model": qb.fee_model,
                    },
                    eligible_badge=(
                        "SKEW" if not synced
                        else ("SUSPECT" if ev["net_margin"] > self.max_net_margin
                              else ("DRY_RUN_ONLY" if ev["net_margin"] >= self.min_net_margin else "MARGIN"))
                    ),
                )
            rows.append(row)
        return rows

    def _compute_pair_stats(self, now: float) -> dict[str, dict[str, Any]]:
        """``{label: {active, synced, best_net_margin_pct}}`` for every engine-owned venue pair."""
        out: dict[str, dict[str, Any]] = {}
        for va, vb in self._active_venue_pairs():
            out[pair_label(va, vb)] = {"active": 0, "synced": 0, "best_net_margin_pct": None}
        for p in self.pairs.values():
            st = out.setdefault(pair_label(p.venue_a, p.venue_b), {"active": 0, "synced": 0, "best_net_margin_pct": None})
            st["active"] += 1
            best = self._best_combo(p, now)
            if best is None:
                continue
            qa, qb, _sa, _sb, ev = best
            if self._synced(qa, qb, now):
                st["synced"] += 1
                pct = ev["net_margin"] * 100.0
                if st["best_net_margin_pct"] is None or pct > st["best_net_margin_pct"]:
                    st["best_net_margin_pct"] = round(pct, 3)
        return out

    def venue_health(self) -> dict[str, dict[str, Any]]:
        h: dict[str, dict[str, Any]] = {}
        for vid, ad in self.adapters.items():
            err = self.cycle_stats["venue_errors"].get(vid, "") or (getattr(ad, "stats", {}) or {}).get("last_error", "")
            h[VENUE_LABEL.get(vid, vid)] = {
                "ok": not err and (len(self.markets.get(vid, {})) > 0),
                "markets": len(self.markets.get(vid, {})),
                "quotes": len(self.quotes.get(vid, {})),
                "error": err,
                "live_capable": bool(getattr(ad, "supports_live_execution", False)),
            }
        return h

    # ---------- live hard block ----------
    async def submit_live(self, pair: CrossVenuePair, *_args: Any, **_kwargs: Any) -> None:
        """Never used by the engine; exists so a mis-wiring fails closed."""
        assert_live_execution_allowed(self.adapters[pair.venue_a], self.adapters[pair.venue_b])
        raise LiveExecutionBlocked("multi-venue engine is simulate-only; live orders route via ArbExecutor")

    # ---------- loop ----------
    async def run(self, stop_event: asyncio.Event) -> None:
        try:
            await self._run_loop(stop_event)
        finally:
            await asyncio.gather(*(a.close() for a in self.adapters.values()), return_exceptions=True)

    async def _run_loop(self, stop_event: asyncio.Event) -> None:
        # Let the live Poly<->SX scanner finish its startup resync burst first (fd / socket peak)
        if self.startup_delay_sec > 0:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.startup_delay_sec)
                return
            except asyncio.TimeoutError:
                pass
        last_full = last_inc = 0.0
        while not stop_event.is_set():
            now = time.time()
            try:
                t0 = time.perf_counter()
                if now - last_full >= self.discovery_interval_sec:
                    await self.discover(now)
                    last_full = last_inc = now
                elif now - last_inc >= self.incremental_interval_sec:
                    await self.discover(now, incremental=True)
                    last_inc = now
                t1 = time.perf_counter()
                if self.pairs:
                    await self.refresh_quotes()
                    self.evaluate_all()
                    self._rows_cache = None
                t2 = time.perf_counter()
                self.cycle_stats["last_discover_sec"] = round(t1 - t0, 2)
                self.cycle_stats["last_quote_sec"] = round(t2 - t1, 2)
                self.cycle_stats["last_cycle_end_ts"] = time.time()
                if self.cycle_stats["quote_cycles"] % 6 == 0:
                    logger.info(
                        "xvenue cycle | discover %.2fs (match %.2fs, skipped=%s) | quotes %.2fs | pairs=%d",
                        t1 - t0, self.cycle_stats.get("last_match_sec", 0.0), self.cycle_stats.get("match_skipped", 0),
                        t2 - t1, len(self.pairs),
                    )
                self.cycle_stats["quote_cycles"] += 1
            except Exception as exc:  # never let the dry-run engine take down the service
                logger.warning("xvenue cycle error: %s: %s", type(exc).__name__, exc)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.quote_interval_sec)
            except asyncio.TimeoutError:
                pass

    # ---------- reporting ----------
    def summary(self) -> dict[str, Any]:
        if self.external_counts_fn is not None:
            try:
                self.external_pair_counts = self.external_counts_fn()
            except Exception as exc:
                logger.debug("external pair counts unavailable: %s", exc)
        by_pair: dict[str, dict[str, int]] = {}
        for va, vb in ALL_VENUE_PAIRS:
            lbl = pair_label(va, vb)
            if (va, vb) in self.external_pair_counts:
                by_pair[lbl] = dict(self.external_pair_counts[(va, vb)])
                continue
            fam_counts: dict[str, int] = defaultdict(int)
            for p in self.pairs.values():
                if (p.venue_a, p.venue_b) == (va, vb):
                    fam_counts[p.family] += 1
            by_pair[lbl] = {"total": sum(fam_counts.values()), **fam_counts}
        return {
            "venues": {
                v: {
                    "markets": len(self.markets.get(v, {})),
                    "quotes": len(self.quotes.get(v, {})),
                    "live_capable": bool(getattr(self.adapters[v], "supports_live_execution", False)),
                    "error": self.cycle_stats["venue_errors"].get(v, ""),
                    **{k: val for k, val in (getattr(self.adapters[v], "stats", {}) or {}).items() if k in {"enabled", "fee_source", "last_error", "fee_models", "fee_error"}},
                }
                for v in self.adapters
            },
            "pair_counts": by_pair,
            "active_pairs": len(self.pairs),
            "open_windows": [
                {
                    "venue_pair": pair_label(w["pair"].venue_a, w["pair"].venue_b),
                    "event": w["pair"].mkt_a.title,
                    "sport": w["pair"].mkt_a.sport,
                    "family": w["pair"].family,
                    "leg_a": self._leg_desc(w["pair"].mkt_a, w["sa"], w["qa"]),
                    "leg_b": self._leg_desc(w["pair"].mkt_b, w["sb"], w["qb"]),
                    "gross_margin": w["ev"]["gross_margin"],
                    "net_margin": w["ev"]["net_margin"],
                    "max_usd_size": w["ev"]["max_usd_size"],
                    "outcome": w.get("outcome", ""),
                }
                for w in self._open.values()
            ],
            "stats": {k: (dict(v) if isinstance(v, defaultdict) else v) for k, v in self.cycle_stats.items()},
        }


def iter_pairs_by_venue(pairs: dict[str, CrossVenuePair]) -> dict[str, list[CrossVenuePair]]:
    out: dict[str, list[CrossVenuePair]] = defaultdict(list)
    for p in pairs.values():
        out[pair_label(p.venue_a, p.venue_b)].append(p)
    return out


__all__ = [
    "ALL_VENUE_PAIRS",
    "CrossVenuePair",
    "MultiVenueEngine",
    "compatibility_reject",
    "evaluate_combo",
    "iter_pairs_by_venue",
    "pair_label",
    "raw_implied",
    "side_alignment",
]
