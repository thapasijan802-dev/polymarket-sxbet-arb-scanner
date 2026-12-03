"""``VenueAdapter`` wrappers around the existing Polymarket / SX Bet clients.

Both reuse the matcher's last catalog sweep (``HybridMatcher.last_catalog``) instead of re-fetching 50k+
markets, and reuse the venue-native settlement classifiers so canonical family/scope can never drift from
the live Poly<->SX pipeline. Live orders still flow ONLY through ``ArbExecutor`` (SX-first safeguards).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import re
import time
from typing import Any

from matcher import (
    _POLY_WIN_Q_RE,
    _split_event_teams,
    canonicalize_sport,
    classify_poly_settlement,
    classify_sx_settlement,
)
from math_engine import compute_poly_effective_cost, compute_sx_effective_cost
from venues.base import CanonicalVenueMarket, QuoteMap, VenueAdapter, VenueQuote

SNAPSHOT_TTL_SEC = 25.0
CatalogFn = Callable[[], tuple[float, list[Any], list[Any]] | None]

# Polymarket resolves a tied 2-way game 50-50; SX Bet voids (NO_CONTEST refund)
_TIE_POSSIBLE = frozenset({"american_football", "soccer"})


class PolymarketAdapter(VenueAdapter):
    venue_id = "polymarket"
    supports_live_execution = True  # only via ArbExecutor; the multi-venue engine itself never submits

    def __init__(self, poly_client: Any, catalog_fn: CatalogFn, *, default_fee_rate: float = 0.05) -> None:
        self.client = poly_client
        self.catalog_fn = catalog_fn
        self.default_fee_rate = default_fee_rate
        self._conv_cache: tuple[float, list[CanonicalVenueMarket]] | None = None
        self.stats: dict[str, Any] = {"markets": 0, "quotes": 0, "errors": 0}

    def taker_fee_fn(self, raw_price: float, *, price_kind: str = "prob", fee_rate: float | None = None) -> float:
        return compute_poly_effective_cost(raw_price, self.default_fee_rate if fee_rate is None else fee_rate)[1]

    def to_canonical(self, pm: Any) -> CanonicalVenueMarket | None:
        if len(pm.outcomes) != 2 or len(pm.clob_token_ids) != 2:
            return None
        sport = canonicalize_sport(list(pm.sport_tags) + [pm.event_slug, pm.event_title])
        if sport in {"", "other"}:
            return None
        fam, scope, _rule = classify_poly_settlement(
            sport, pm.sports_market_type, pm.question, pm.group_item_title, [pm.outcomes[0]]
        )
        home, away = _split_event_teams(pm.event_title)
        if not home or not away:
            return None
        outs_low = [o.strip().lower() for o in pm.outcomes]
        base = dict(
            venue_id=self.venue_id, market_id=pm.market_id, sport=sport, league=" ".join(pm.sport_tags[:2]),
            home_team=home, away_team=away, kickoff_ts=pm.kickoff_ts, period_scope=scope, line_value=None,
            title=pm.question, quote_keys={"a": pm.clob_token_ids[0], "b": pm.clob_token_ids[1]},
            raw={"fee_rate_bps": pm.fee_rate_bps},
        )
        if fam == "MONEYLINE_2WAY" and outs_low != ["yes", "no"]:
            return CanonicalVenueMarket(
                market_family=fam, side_a=pm.outcomes[0], side_b=pm.outcomes[1],
                tie_rule="HALF" if sport in _TIE_POSSIBLE else "NA", **base,
            )
        if fam == "BINARY_1X2_LEG" and outs_low == ["yes", "no"]:
            q = pm.question.strip()
            if re.search(r"\b(?:draw|tie)\b", q, re.IGNORECASE) and not _POLY_WIN_Q_RE.search(q):
                subject = "draw"
            else:
                wm = _POLY_WIN_Q_RE.search(q)
                if not wm:
                    return None
                subject = wm.group(1).strip()
            return CanonicalVenueMarket(
                market_family=fam, side_a=f"{subject} - Yes", side_b=f"{subject} - No", subject=subject, **base
            )
        return None

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        cat = self.catalog_fn()
        if not cat:
            return []
        if self._conv_cache is not None and self._conv_cache[0] == cat[0]:
            return list(self._conv_cache[1])  # same catalog sweep: zero CPU re-conversion
        out: list[CanonicalVenueMarket] = []
        for i, pm in enumerate(cat[1]):
            cm = self.to_canonical(pm)
            if cm is not None:
                out.append(cm)
            if i and i % 2000 == 0:
                await asyncio.sleep(0)  # 50k-market conversion must never monopolise the event loop
        self._conv_cache = (cat[0], out)
        self.stats["markets"] = len(out)
        return list(out)

    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> QuoteMap:
        tokens = [t for cm in markets for t in (cm.quote_keys["a"], cm.quote_keys["b"])]
        if not tokens:
            return {}
        try:
            books = await self.client.fetch_books_snapshot(tokens)
        except Exception:
            self.stats["errors"] += 1
            return {}
        now = time.time()
        out: QuoteMap = {}
        for cm in markets:
            for side in ("a", "b"):
                tok = cm.quote_keys[side]
                best = books.get(tok)
                if not best or not (0.0 < best[0] < 1.0) or best[1] <= 0:
                    continue
                fee = self.client.get_token_fee_rate(tok, self.default_fee_rate) if hasattr(self.client, "get_token_fee_rate") else self.default_fee_rate
                out[(cm.market_id, side)] = VenueQuote(
                    self.venue_id, cm.market_id, side, self.taker_fee_fn(best[0], fee_rate=fee), best[0], "prob", best[1], now  # type: ignore[arg-type]
                )
        self.stats["quotes"] = len(out)
        return out


class SXBetAdapter(VenueAdapter):
    venue_id = "sxbet"
    supports_live_execution = True  # only via ArbExecutor; the multi-venue engine itself never submits

    def __init__(self, sx_client: Any, catalog_fn: CatalogFn, *, win_fee: float = 0.01) -> None:
        self.client = sx_client
        self.catalog_fn = catalog_fn
        self.win_fee = win_fee
        self._snap_cache: dict[str, tuple[float, Any, Any]] = {}
        self._conv_cache: tuple[float, list[CanonicalVenueMarket]] | None = None
        self.stats: dict[str, Any] = {"markets": 0, "quotes": 0, "errors": 0}

    def taker_fee_fn(self, raw_price: float, *, price_kind: str = "back_decimal") -> float:
        return compute_sx_effective_cost(raw_price, self.win_fee)[1]

    def to_canonical(self, sm: Any) -> CanonicalVenueMarket | None:
        sport = canonicalize_sport([sm.sport_label, sm.league_label])
        if sport in {"", "other"}:
            return None
        fam, scope, _rule = classify_sx_settlement(sport, sm.market_type, sm.outcome_one_name, sm.outcome_two_name)
        if not sm.team_one_name or not sm.team_two_name:
            return None
        base = dict(
            venue_id=self.venue_id, market_id=sm.market_hash, sport=sport, league=sm.league_label,
            home_team=sm.team_one_name, away_team=sm.team_two_name, kickoff_ts=sm.kickoff_ts, period_scope=scope,
            line_value=None, title=f"{sm.team_one_name} vs {sm.team_two_name} [{sm.market_type}]",
            quote_keys={"hash": sm.market_hash},
        )
        if fam == "MONEYLINE_2WAY" and sm.line is None:
            return CanonicalVenueMarket(
                market_family=fam, side_a=sm.outcome_one_name, side_b=sm.outcome_two_name, tie_rule="VOID", **base
            )
        if fam == "BINARY_1X2_LEG" and sm.outcome_two_name.strip().lower().startswith("not "):
            subj = re.sub(r"\(.*?\)", "", sm.outcome_one_name).strip()
            subject = "draw" if subj.lower() in {"tie", "draw"} else subj
            return CanonicalVenueMarket(
                market_family=fam, side_a=sm.outcome_one_name, side_b=sm.outcome_two_name, subject=subject, **base
            )
        return None

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        cat = self.catalog_fn()
        if not cat:
            return []
        if self._conv_cache is not None and self._conv_cache[0] == cat[0]:
            return list(self._conv_cache[1])
        out: list[CanonicalVenueMarket] = []
        for i, sm in enumerate(cat[2]):
            cm = self.to_canonical(sm)
            if cm is not None:
                out.append(cm)
            if i and i % 2000 == 0:
                await asyncio.sleep(0)
        self._conv_cache = (cat[0], out)
        self.stats["markets"] = len(out)
        return list(out)

    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> QuoteMap:
        hashes = [cm.market_id for cm in markets]
        if not hashes:
            return {}
        now = time.time()
        # TTL cache: never re-fetch a book fresher than SNAPSHOT_TTL_SEC (the live scanner already hammers the
        # same REST endpoint; this engine must not double the load). Fetches also share the client-wide cap.
        stale = [h for h in hashes if now - self._snap_cache.get(h, (0.0, None, None))[0] > SNAPSHOT_TTL_SEC]
        # Oldest-first, 60-hash chunks cached as they land: a quote-budget cut-off keeps every finished chunk
        stale.sort(key=lambda h: self._snap_cache.get(h, (0.0, None, None))[0])
        for i in range(0, len(stale), 60):
            fresh = await self.client.fetch_orderbooks_snapshots(stale[i : i + 60], concurrency=4)
            t = time.time()
            for h, (a, b) in fresh.items():
                self._snap_cache[h] = (t, a, b)
        now = time.time()
        live = set(hashes)
        for h in [k for k in self._snap_cache if k not in live]:
            del self._snap_cache[h]
        snaps = {h: (v[1], v[2]) for h, v in self._snap_cache.items() if now - v[0] <= 2 * SNAPSHOT_TTL_SEC}
        fetched_at = {h: v[0] for h, v in self._snap_cache.items()}
        out: QuoteMap = {}
        for cm in markets:
            s1, s2 = snaps.get(cm.market_id, (None, None))
            for side, best in (("a", s1), ("b", s2)):
                if not best or best[0] <= 1.0 or best[1] <= 0:
                    continue
                out[(cm.market_id, side)] = VenueQuote(
                    self.venue_id, cm.market_id, side, self.taker_fee_fn(best[0]), best[0], "back_decimal", best[1] * best[0],
                    fetched_at.get(cm.market_id, now),  # type: ignore[arg-type]
                )
        self.stats["quotes"] = len(out)
        return out
