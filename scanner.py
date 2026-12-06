"""Fast-loop scanner: RAM orderbook, stale-data guard, reconnect resync, and arb lifespan logger."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import logging
import time
from typing import Any
from urllib.parse import quote_plus

import aiosqlite
import httpx

from config import Settings
from executor import TradeExecutor, size_micro_bankroll_trade
from matcher import infer_market_family, infer_period_scope, quarantine_pair_in_db, validate_matched_pair_fast
from math_engine import evaluate_arb_fast
from models import ArbEvent, MatchedPair
from venues.polymarket import PolymarketClient
from venues.sxbet import SXBetClient

logger = logging.getLogger(__name__)

VENUE_GRACE_SEC = 20.0
PRICE_HISTORY_POINTS = 160

CSV_HEADERS = [
    "match_key",
    "sport",
    "event_title",
    "poly_outcome",
    "sx_target_outcome_name",
    "arb_start_ts",
    "arb_end_ts",
    "duration_ms",
    "peak_net_roi",
    "peak_net_margin",
    "max_exec_usd",
    "poly_ask",
    "sx_odds",
    "stake_poly_usd",
    "stake_sx_usd",
    "expected_profit_usd",
]

_SX_SPORT_SLUGS: dict[str, str] = {
    "basketball": "basketball",
    "soccer": "soccer",
    "tennis": "tennis",
    "american_football": "football",
    "hockey": "hockey",
    "esports": "esports",
    "baseball": "baseball",
    "mma": "mma",
    "boxing": "boxing",
    "cricket": "cricket",
    "darts": "darts",
    "rugby": "rugby",
    "golf": "golf",
    "crypto": "crypto",
}


def build_venue_urls(pair: MatchedPair) -> tuple[str, str]:
    """Return direct browser URLs for ``(polymarket_url, sxbet_url)``."""
    if pair.poly_event_slug:
        poly_url = f"https://polymarket.com/event/{pair.poly_event_slug}"
    else:
        poly_url = f"https://polymarket.com/search?_q={quote_plus(pair.poly_question or pair.event_title)}"
    sx_slug = _SX_SPORT_SLUGS.get(pair.sport, "")
    sx_url = f"https://sx.bet/{sx_slug}" if sx_slug else "https://sx.bet"
    return poly_url, sx_url


@dataclass(slots=True)
class ActiveArbWindow:
    """Tracks an open arbitrage window until it closes or becomes stale."""

    pair: MatchedPair
    arb_start_ts: float
    peak_net_roi: float
    peak_net_margin: float
    max_exec_usd: float
    poly_ask: float
    sx_odds: float
    stake_poly_usd: float
    stake_sx_usd: float
    expected_profit_usd: float


class ArbScanner:
    """Loop B: Event-driven RAM orderbook & sub-millisecond arbitrage evaluator."""

    def __init__(
        self,
        settings: Settings,
        poly_client: PolymarketClient,
        sx_client: SXBetClient,
        executor: TradeExecutor | None = None,
    ) -> None:
        self.settings = settings
        self.poly_client = poly_client
        self.sx_client = sx_client
        self.executor = executor

        # Hot-path plain Python dict: LIVE_BOOK[match_key] -> dict of primitive floats
        self.LIVE_BOOK: dict[str, dict[str, float]] = {}

        # Pair lookup maps
        self._pairs: dict[str, MatchedPair] = {}
        self._poly_index: dict[str, list[str]] = defaultdict(list)
        self._sx_index: dict[tuple[str, int], list[str]] = defaultdict(list)

        # Venue sync flags (cleared on disconnect, restored after REST resync)
        self._venue_ready: dict[str, bool] = {"polymarket": False, "sxbet": False}

        # Active arb windows for deduplication & lifespan measurement
        self._active_arbs: dict[str, ActiveArbWindow] = {}

        # Hot-path telemetry counters (read & reset every 30s off the hot path)
        self._ticks_evaluated: int = 0
        self._ticks_stale_skipped: int = 0

        # Non-blocking background persistence queue (never write I/O on hot tick path)
        self._event_queue: asyncio.Queue[ArbEvent] = asyncio.Queue(maxsize=10_000)
        self._alert_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1_000)
        self._http_alert_client: httpx.AsyncClient | None = None
        # In-memory live dual-venue price history per match_key for dashboard charting
        # Compact (ts, poly_ask, sx_odds, eff_cost) tuples: ~3,000 pairs x 240 dicts was ~250 MB (RSS crept to 1.5 GB)
        self._price_history: dict[str, deque[tuple[float, float, float, float]]] = {}
        # Pre-verified O(1) pair identity cache so hot-path trigger adds ~0.1us overhead
        self._verified_pair_cache: dict[str, tuple[bool, str]] = {}
        self._quarantined_pairs: dict[str, dict[str, Any]] = {}
        self.last_hot_refresh_ts: float = 0.0
        self.last_full_refresh_ts: float = 0.0
        self.last_full_refresh_duration_sec: float = 0.0
        self.last_full_refresh_venue_sec: dict[str, float | str] = {}
        self._venue_down_since: dict[str, float] = {}
        self.venue_refresh_timeouts: dict[str, int] = {}

    def update_pairs(self, pairs: list[MatchedPair]) -> None:
        """Hot-swap active matched pairs without dropping running WebSocket streams."""
        new_pairs = {p.match_key: p for p in pairs}
        new_poly_idx: dict[str, list[str]] = defaultdict(list)
        new_sx_idx: dict[tuple[str, int], list[str]] = defaultdict(list)

        new_verified_cache: dict[str, tuple[bool, str]] = {}
        for mk, pair in new_pairs.items():
            if mk in self._quarantined_pairs:
                continue
            new_poly_idx[pair.poly_token_id].append(mk)
            new_sx_idx[(pair.sx_market_hash, pair.sx_side)].append(mk)
            new_verified_cache[mk] = validate_matched_pair_fast(
                pair,
                allow_player_props=self.settings.enable_player_props,
                allow_spreads=self.settings.enable_spreads,
            )
            if mk not in self.LIVE_BOOK:
                self.LIVE_BOOK[mk] = {
                    "poly_ask": 0.0,
                    "poly_size": 0.0,
                    "poly_ts": 0.0,
                    "sx_odds": 0.0,
                    "sx_size": 0.0,
                    "sx_ts": 0.0,
                }

        active_pairs = {mk: p for mk, p in new_pairs.items() if mk not in self._quarantined_pairs}
        # Remove expired/dropped/quarantined keys
        for stale_mk in list(self.LIVE_BOOK):
            if stale_mk not in active_pairs:
                self._close_arb_window(stale_mk, time.time())
                self.LIVE_BOOK.pop(stale_mk, None)
                self._price_history.pop(stale_mk, None)

        self._pairs = active_pairs
        self._poly_index = new_poly_idx
        self._sx_index = new_sx_idx
        self._verified_pair_cache = new_verified_cache

    def _evict_quarantined_pair(self, match_key: str, now_ts: float | None = None) -> None:
        """Immediately remove a quarantined pair from RAM orderbooks and hot tick indexes."""
        ts = now_ts if now_ts is not None else time.time()
        self._close_arb_window(match_key, ts)
        pair = self._pairs.pop(match_key, None)
        self.LIVE_BOOK.pop(match_key, None)
        self._price_history.pop(match_key, None)
        self._verified_pair_cache.pop(match_key, None)
        if pair is not None:
            p_list = self._poly_index.get(pair.poly_token_id)
            if p_list and match_key in p_list:
                p_list[:] = [mk for mk in p_list if mk != match_key]
                if not p_list:
                    self._poly_index.pop(pair.poly_token_id, None)
            s_key = (pair.sx_market_hash, pair.sx_side)
            s_list = self._sx_index.get(s_key)
            if s_list and match_key in s_list:
                s_list[:] = [mk for mk in s_list if mk != match_key]
                if not s_list:
                    self._sx_index.pop(s_key, None)

    def prune_expired_pairs(self, now_ts: float | None = None) -> int:
        """Drop settled/expired pairs past kickoff grace window so WS shards auto-unsubscribe."""
        ts = now_ts if now_ts is not None else time.time()
        post_track = float(self.settings.post_kickoff_track_sec)
        expired_keys = [
            mk for mk, pair in self._pairs.items() if (ts - pair.kickoff_ts) > post_track
        ]
        if not expired_keys:
            return 0
        for mk in expired_keys:
            self._close_arb_window(mk, ts)
            self._pairs.pop(mk, None)
            self.LIVE_BOOK.pop(mk, None)
            self._price_history.pop(mk, None)
            self._verified_pair_cache.pop(mk, None)

        new_poly_idx: dict[str, list[str]] = defaultdict(list)
        new_sx_idx: dict[tuple[str, int], list[str]] = defaultdict(list)
        for mk, pair in self._pairs.items():
            new_poly_idx[pair.poly_token_id].append(mk)
            new_sx_idx[(pair.sx_market_hash, pair.sx_side)].append(mk)
        self._poly_index = new_poly_idx
        self._sx_index = new_sx_idx
        logger.info("Pruned %d expired pairs from hot memory (%d active remaining)", len(expired_keys), len(self._pairs))
        return len(expired_keys)

    def get_poly_token_ids(self) -> list[str]:
        return list(self._poly_index.keys())

    def get_sx_market_hashes(self) -> list[str]:
        return list({mh for (mh, _) in self._sx_index.keys()})

    def wipe_venue(self, venue: str) -> None:
        """Transient WS drop: mark the venue NOT ready (no execution) but keep quotes for a short grace period.

        Arb windows close immediately and nothing can execute while ``ready=False``; quotes are only zeroed if the
        venue is still down after ``VENUE_GRACE_SEC`` (ghost-odds prevention without blinding on every "no pong").
        """
        self._venue_ready[venue] = False
        now_ts = time.time()
        self._venue_down_since[venue] = now_ts
        for mk in list(self.LIVE_BOOK):
            self._close_arb_window(mk, now_ts)
        try:
            asyncio.get_running_loop().call_later(VENUE_GRACE_SEC, self._expire_grace, venue, now_ts)
        except RuntimeError:  # no loop (unit tests): zero immediately
            self._zero_venue_quotes(venue)

    def _expire_grace(self, venue: str, down_ts: float) -> None:
        if not self._venue_ready.get(venue) and self._venue_down_since.get(venue) == down_ts:
            self._zero_venue_quotes(venue)

    def _zero_venue_quotes(self, venue: str) -> None:
        for mk, entry in self.LIVE_BOOK.items():
            if venue == "polymarket":
                entry["poly_ask"] = 0.0
                entry["poly_size"] = 0.0
                entry["poly_ts"] = 0.0
            elif venue == "sxbet":
                entry["sx_odds"] = 0.0
                entry["sx_size"] = 0.0
                entry["sx_ts"] = 0.0

    async def resync_polymarket(self, token_ids: list[str]) -> None:
        """Fetch fresh Polymarket CLOB batch snapshot into RAM before enabling WS ticks."""
        if not token_ids:
            self._venue_ready["polymarket"] = True
            return
        quotes = await self.poly_client.fetch_books_snapshot(token_ids)
        now_ts = time.time()
        for tid, (ask, size) in quotes.items():
            for mk in self._poly_index.get(tid, ()):
                entry = self.LIVE_BOOK.get(mk)
                if entry is not None:
                    entry["poly_ask"] = ask
                    entry["poly_size"] = size
                    entry["poly_ts"] = now_ts
        self._venue_ready["polymarket"] = True
        for idx, tid in enumerate(quotes):
            for mk in self._poly_index.get(tid, ()):
                self.evaluate_arb(mk, now_ts)
            if idx and idx % 250 == 0:
                await asyncio.sleep(0)

    async def resync_sxbet(self, market_hashes: list[str]) -> None:
        """Fetch fresh SX Bet orderbook-v3 snapshots into RAM before enabling WS ticks."""
        if not market_hashes:
            self._venue_ready["sxbet"] = True
            return
        # Chunked: each chunk is applied as soon as it lands, so a sweep cut off by its time budget keeps every
        # quote it already fetched (previously a timeout discarded the whole 2.8k-hash sweep).
        chunk = 200
        for i in range(0, len(market_hashes), chunk):
            await self._apply_sx_snapshots(await self.sx_client.fetch_orderbooks_snapshots(market_hashes[i : i + chunk]))
        self._venue_ready["sxbet"] = True

    async def _apply_sx_snapshots(self, snapshots: dict) -> None:
        now_ts = time.time()
        for mh, (side1, side2) in snapshots.items():
            if side1 is not None:
                for mk in self._sx_index.get((mh, 1), ()):
                    entry = self.LIVE_BOOK.get(mk)
                    if entry is not None:
                        entry["sx_odds"] = side1[0]
                        entry["sx_size"] = side1[1]
                        entry["sx_ts"] = now_ts
            if side2 is not None:
                for mk in self._sx_index.get((mh, 2), ()):
                    entry = self.LIVE_BOOK.get(mk)
                    if entry is not None:
                        entry["sx_odds"] = side2[0]
                        entry["sx_size"] = side2[1]
                        entry["sx_ts"] = now_ts
        for idx, mh in enumerate(snapshots):
            for side in (1, 2):
                for mk in self._sx_index.get((mh, side), ()):
                    self.evaluate_arb(mk, now_ts)
            if idx and idx % 250 == 0:
                await asyncio.sleep(0)

    def on_poly_tick(self, token_id: str, ask_price: float, ask_size: float, now_ts: float) -> None:
        """Hot-path Polymarket tick handler."""
        for mk in self._poly_index.get(token_id, ()):
            entry = self.LIVE_BOOK.get(mk)
            if entry is None:
                continue
            entry["poly_ask"] = ask_price
            entry["poly_size"] = ask_size
            entry["poly_ts"] = now_ts
            self.evaluate_arb(mk, now_ts)

    def on_sx_tick(
        self, market_hash: str, sx_side: int, taker_odds: float, taker_size_usd: float, now_ts: float
    ) -> None:
        """Hot-path SX Bet tick handler."""
        for mk in self._sx_index.get((market_hash, sx_side), ()):
            entry = self.LIVE_BOOK.get(mk)
            if entry is None:
                continue
            entry["sx_odds"] = taker_odds
            entry["sx_size"] = taker_size_usd
            entry["sx_ts"] = now_ts
            self.evaluate_arb(mk, now_ts)

    def evaluate_arb(self, match_key: str, now_ts: float | None = None) -> bool:
        """Pure in-memory hot-path evaluation with stale-data, pre-match, and lifespan tracking."""
        if match_key in self._quarantined_pairs:
            return False
        ts = now_ts if now_ts is not None else time.time()
        entry = self.LIVE_BOOK.get(match_key)
        pair = self._pairs.get(match_key)
        if entry is None or pair is None:
            return False

        # Track pre-match and active in-play games until end of tracking window
        if (ts - pair.kickoff_ts) > self.settings.post_kickoff_track_sec:
            self._close_arb_window(match_key, ts)
            return False

        # Both sockets must be synced
        if not (self._venue_ready["polymarket"] and self._venue_ready["sxbet"]):
            self._close_arb_window(match_key, ts)
            return False

        poly_ts = entry["poly_ts"]
        sx_ts = entry["sx_ts"]
        if poly_ts <= 0.0 or sx_ts <= 0.0:
            self._close_arb_window(match_key, ts)
            return False

        # Stale-data guard: reject skewed or timed-out venue feeds
        if abs(poly_ts - sx_ts) > self.settings.stale_tick_max_diff_sec:
            self._ticks_stale_skipped += 1
            self._close_arb_window(match_key, ts)
            return False
        hb_timeout = self.settings.heartbeat_timeout_sec
        if (ts - poly_ts) > hb_timeout or (ts - sx_ts) > hb_timeout:
            self._ticks_stale_skipped += 1
            self._close_arb_window(match_key, ts)
            return False

        self._ticks_evaluated += 1
        p_poly = entry["poly_ask"]
        poly_size = entry["poly_size"]
        o_sx = entry["sx_odds"]
        sx_size = entry["sx_size"]

        poly_fee_rate = self.poly_client.get_token_fee_rate(pair.poly_token_id, self.settings.poly_fee_rate)
        res = evaluate_arb_fast(
            p_poly=p_poly,
            poly_size_shares=poly_size,
            o_sx=o_sx,
            sx_size_usd=sx_size,
            poly_fee_rate=poly_fee_rate,
            sx_win_fee=self.settings.sx_win_fee,
            min_net_margin=self.settings.min_net_margin,
            max_cap_usd=self.settings.max_cap_usd,
        )
        self._record_price_point(match_key, ts, p_poly, o_sx, res.p_total)

        if not res.is_arb:
            self._close_arb_window(match_key, ts)
            return False

        # Suspicious-margin circuit breaker (> MAX_NET_MARGIN, e.g. 8% -> likely mismatched market)
        if self.settings.max_net_margin > 0.0 and res.net_margin > self.settings.max_net_margin + 1e-9:
            already_q = match_key in self._quarantined_pairs
            q_reason = f"Suspicious net margin {res.net_margin*100:.2f}% > {self.settings.max_net_margin*100:.2f}%"
            self._quarantined_pairs[match_key] = {
                "match_key": match_key,
                "event_title": pair.event_title,
                "sport": pair.sport,
                "market_family": infer_market_family(pair),
                "poly_question": pair.poly_question,
                "poly_outcome": pair.poly_outcome,
                "poly_line": pair.poly_line if pair.poly_line is not None else (abs(pair.sx_line) if pair.sx_line is not None else None),
                "sx_event": f"{pair.sx_outcome_one} vs {pair.sx_outcome_two}",
                "sx_target_outcome_name": pair.sx_target_outcome_name,
                "sx_line": pair.sx_line,
                "status": "QUARANTINE_SUSPICIOUS_MARGIN",
                "reason": q_reason,
                "net_margin_pct": res.net_margin * 100.0,
                "ts": ts,
            }
            self._evict_quarantined_pair(match_key, ts)
            if not already_q:
                logger.critical("QUARANTINE_SUSPICIOUS_MARGIN | %s | %s", pair.event_title, q_reason)
                if (
                self.executor is not None
                and pair.kickoff_ts > 0
                and ts < (pair.kickoff_ts - float(self.settings.prematch_cutoff_sec))
            ):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = None
                    if loop is not None:
                        loop.create_task(
                            self.executor.on_arb_signal(
                                pair,
                                res,
                                p_poly=p_poly,
                                poly_size_shares=poly_size,
                                o_sx=o_sx,
                                sx_size_usd=sx_size,
                            )
                        )
            return False

        # Ultra-fast O(1) RAM identity check (~0.1us cached) before opening arb or triggering orders
        cached_ok = self._verified_pair_cache.get(match_key)
        if cached_ok is None:
            cached_ok = validate_matched_pair_fast(
                pair,
                allow_player_props=self.settings.enable_player_props,
                allow_spreads=self.settings.enable_spreads,
            )
            self._verified_pair_cache[match_key] = cached_ok
        if not cached_ok[0]:
            already_q = match_key in self._quarantined_pairs
            self._quarantined_pairs[match_key] = {
                "match_key": match_key,
                "event_title": pair.event_title,
                "sport": pair.sport,
                "market_family": infer_market_family(pair),
                "poly_question": pair.poly_question,
                "poly_outcome": pair.poly_outcome,
                "poly_line": pair.poly_line if pair.poly_line is not None else (abs(pair.sx_line) if pair.sx_line is not None else None),
                "sx_event": f"{pair.sx_outcome_one} vs {pair.sx_outcome_two}",
                "sx_target_outcome_name": pair.sx_target_outcome_name,
                "sx_line": pair.sx_line,
                "status": "ABORT_INVARIANT_MISMATCH",
                "reason": cached_ok[1],
                "net_margin_pct": res.net_margin * 100.0,
                "ts": ts,
            }
            self._evict_quarantined_pair(match_key, ts)
            if not already_q:
                logger.warning("HOT_PATH_PAIR_REJECTED | %s | %s", pair.event_title, cached_ok[1])
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    loop.create_task(
                        quarantine_pair_in_db(
                            self.settings.sqlite_db_path,
                            pair,
                            status="ABORT_INVARIANT_MISMATCH",
                            reason=cached_ok[1],
                            now_ts=ts,
                        )
                    )
            return False

        win = self._active_arbs.get(match_key)
        if win is None:
            self._active_arbs[match_key] = ActiveArbWindow(
                pair=pair,
                arb_start_ts=ts,
                peak_net_roi=res.net_roi,
                peak_net_margin=res.net_margin,
                max_exec_usd=res.max_exec_usd,
                poly_ask=p_poly,
                sx_odds=o_sx,
                stake_poly_usd=res.stake_poly_usd,
                stake_sx_usd=res.stake_sx_usd,
                expected_profit_usd=res.expected_profit_usd,
            )
            msg = (
                f"ARB OPEN | {pair.event_title} ({pair.sport}) | "
                f"Poly '{pair.poly_outcome}' @{p_poly:.4f} ({poly_size:.1f}sh) + "
                f"SX '{pair.sx_target_outcome_name}' @{o_sx:.4f} (${sx_size:.1f}) | "
                f"ROI={res.net_roi*100:.2f}% MaxUSD=${res.max_exec_usd:.2f} "
                f"(S_poly=${res.stake_poly_usd:.2f}, S_sx=${res.stake_sx_usd:.2f})"
            )
            logger.info(msg)
            self._enqueue_alert(msg)

            if (
                self.executor is not None
                and pair.kickoff_ts > 0
                and ts < (pair.kickoff_ts - float(self.settings.prematch_cutoff_sec))
            ):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    loop.create_task(
                        self.executor.on_arb_signal(
                            pair,
                            res,
                            p_poly=p_poly,
                            poly_size_shares=poly_size,
                            o_sx=o_sx,
                            sx_size_usd=sx_size,
                        )
                    )
        else:
            if res.net_roi > win.peak_net_roi:
                win.peak_net_roi = res.net_roi
                win.peak_net_margin = res.net_margin
                win.max_exec_usd = res.max_exec_usd
                win.poly_ask = p_poly
                win.sx_odds = o_sx
                win.stake_poly_usd = res.stake_poly_usd
                win.stake_sx_usd = res.stake_sx_usd
                win.expected_profit_usd = res.expected_profit_usd

        return True

    def _close_arb_window(self, match_key: str, end_ts: float) -> None:
        win = self._active_arbs.pop(match_key, None)
        if win is None:
            return
        duration_ms = max(0.0, (end_ts - win.arb_start_ts) * 1000.0)
        event = ArbEvent(
            match_key=match_key,
            sport=win.pair.sport,
            event_title=win.pair.event_title,
            poly_outcome=win.pair.poly_outcome,
            sx_target_outcome_name=win.pair.sx_target_outcome_name,
            arb_start_ts=win.arb_start_ts,
            arb_end_ts=end_ts,
            duration_ms=duration_ms,
            peak_net_roi=win.peak_net_roi,
            peak_net_margin=win.peak_net_margin,
            max_exec_usd=win.max_exec_usd,
            poly_ask=win.poly_ask,
            sx_odds=win.sx_odds,
            stake_poly_usd=win.stake_poly_usd,
            stake_sx_usd=win.stake_sx_usd,
            expected_profit_usd=win.expected_profit_usd,
        )
        logger.info(
            "ARB CLOSED | %s | lifespan=%.1fms | peak_roi=%.2f%% | max_usd=$%.2f",
            event.event_title,
            event.duration_ms,
            event.peak_net_roi * 100.0,
            event.max_exec_usd,
        )
        try:
            self._event_queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("Arb event queue full; dropping closed arb telemetry for %s", match_key)

    def _enqueue_alert(self, text: str) -> None:
        if not (self.settings.telegram_bot_token and self.settings.telegram_chat_id):
            return
        try:
            self._alert_queue.put_nowait(text)
        except asyncio.QueueFull:
            pass

    def flush_open_arbs(self) -> None:
        """Close all currently open arb windows (e.g., on graceful shutdown)."""
        now_ts = time.time()
        for mk in list(self._active_arbs):
            self._close_arb_window(mk, now_ts)

    def _append_csv_sync(self, event: ArbEvent) -> None:
        csv_path = self.settings.arbs_csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(CSV_HEADERS)
            writer.writerow([
                event.match_key,
                event.sport,
                event.event_title,
                event.poly_outcome,
                event.sx_target_outcome_name,
                f"{event.arb_start_ts:.6f}",
                f"{event.arb_end_ts:.6f}",
                f"{event.duration_ms:.2f}",
                f"{event.peak_net_roi:.6f}",
                f"{event.peak_net_margin:.6f}",
                f"{event.max_exec_usd:.2f}",
                f"{event.poly_ask:.6f}",
                f"{event.sx_odds:.6f}",
                f"{event.stake_poly_usd:.2f}",
                f"{event.stake_sx_usd:.2f}",
                f"{event.expected_profit_usd:.4f}",
            ])

    async def _persistence_worker(self, stop_event: asyncio.Event) -> None:
        """Background writer draining closed ArbEvents to CSV & SQLite off the hot path."""
        self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            while not (stop_event.is_set() and self._event_queue.empty()):
                try:
                    event = await asyncio.wait_for(self._event_queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                try:
                    await asyncio.to_thread(self._append_csv_sync, event)
                    await db.execute(
                        """
                        INSERT INTO arb_events (
                            match_key, sport, event_title, poly_outcome, sx_target_outcome_name,
                            arb_start_ts, arb_end_ts, duration_ms, peak_net_roi, peak_net_margin,
                            max_exec_usd, poly_ask, sx_odds, stake_poly_usd, stake_sx_usd, expected_profit_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event.match_key,
                            event.sport,
                            event.event_title,
                            event.poly_outcome,
                            event.sx_target_outcome_name,
                            event.arb_start_ts,
                            event.arb_end_ts,
                            event.duration_ms,
                            event.peak_net_roi,
                            event.peak_net_margin,
                            event.max_exec_usd,
                            event.poly_ask,
                            event.sx_odds,
                            event.stake_poly_usd,
                            event.stake_sx_usd,
                            event.expected_profit_usd,
                        ),
                    )
                    await db.commit()
                except Exception as exc:
                    logger.error("Failed to persist arb event: %s", exc)
                finally:
                    self._event_queue.task_done()

    async def _telegram_worker(self, stop_event: asyncio.Event) -> None:
        if not (self.settings.telegram_bot_token and self.settings.telegram_chat_id):
            await stop_event.wait()
            return

        url = f"https://api.telegram.org/bot{self.settings.telegram_bot_token}/sendMessage"
        async with httpx.AsyncClient(http2=True, timeout=5.0) as client:
            while not (stop_event.is_set() and self._alert_queue.empty()):
                try:
                    msg = await asyncio.wait_for(self._alert_queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                try:
                    await client.post(url, json={"chat_id": self.settings.telegram_chat_id, "text": msg})
                except Exception as exc:
                    logger.debug("Telegram alert failed: %s", exc)
                finally:
                    self._alert_queue.task_done()

    def build_telemetry_snapshot(self, now_ts: float | None = None) -> dict[str, object]:
        """Compute 30-second live book & closest-spread telemetry completely off the hot tick path."""
        ts = now_ts if now_ts is not None else time.time()
        ticks_eval = self._ticks_evaluated
        ticks_stale = self._ticks_stale_skipped
        self._ticks_evaluated = 0
        self._ticks_stale_skipped = 0

        stale_diff_limit = self.settings.stale_tick_max_diff_sec
        hb_timeout = self.settings.heartbeat_timeout_sec
        live_rows: list[tuple[float, dict[str, object]]] = []
        quoted_rows: list[tuple[float, dict[str, object]]] = []

        for mk, entry in list(self.LIVE_BOOK.items()):
            pair = self._pairs.get(mk)
            if pair is None or (ts - pair.kickoff_ts) > self.settings.post_kickoff_track_sec:
                continue
            poly_ts = entry["poly_ts"]
            sx_ts = entry["sx_ts"]
            p_poly = entry["poly_ask"]
            poly_size = entry["poly_size"]
            o_sx = entry["sx_odds"]
            sx_size = entry["sx_size"]
            if poly_ts <= 0.0 or sx_ts <= 0.0 or p_poly <= 0.0 or o_sx <= 1.0:
                continue

            is_non_stale = (
                abs(poly_ts - sx_ts) <= stale_diff_limit
                and (ts - poly_ts) <= hb_timeout
                and (ts - sx_ts) <= hb_timeout
            )
            res = evaluate_arb_fast(
                p_poly=p_poly,
                poly_size_shares=poly_size,
                o_sx=o_sx,
                sx_size_usd=sx_size,
                poly_fee_rate=self.settings.poly_fee_rate,
                sx_win_fee=self.settings.sx_win_fee,
                min_net_margin=self.settings.min_net_margin,
                max_cap_usd=self.settings.max_cap_usd,
            )
            row = (
                res.p_total,
                {
                    "match_key": mk,
                    "event_title": pair.event_title,
                    "poly_ask": p_poly,
                    "sx_odds": o_sx,
                    "effective_total_cost": res.p_total,
                    "net_margin_pct": res.net_margin * 100.0,
                    "max_executable_usd": res.max_exec_usd,
                    "skew_sec": abs(poly_ts - sx_ts),
                    "is_non_stale": is_non_stale,
                },
            )
            quoted_rows.append(row)
            if is_non_stale:
                live_rows.append(row)

        source_rows = live_rows if live_rows else quoted_rows
        source_rows.sort(key=lambda item: item[0])
        top3 = [row for _, row in source_rows[:3]]
        family_counts: dict[str, int] = {}
        for pair in self._pairs.values():
            fam = infer_market_family(pair)
            family_counts[fam] = family_counts.get(fam, 0) + 1
        return {
            "total_pairs": len(self._pairs),
            "live_two_sided_pairs": len(live_rows),
            "two_sided_quoted_pairs": len(quoted_rows),
            "ticks_evaluated": ticks_eval,
            "ticks_stale_skipped": ticks_stale,
            "top_spreads": top3,
            "family_counts": family_counts,
            "active_sports_count": int(getattr(self.sx_client, "active_sports_count", 0) or 0),
            "active_leagues_count": int(getattr(self.sx_client, "active_leagues_count", 0) or 0),
            "ws_sockets_open": int(getattr(self.poly_client, "ws_sockets_open", 0) or 0),
        }

    def _record_price_point(self, match_key: str, ts: float, p_poly: float, o_sx: float, eff_cost: float) -> None:
        if p_poly <= 0.0 or o_sx <= 1.0:
            return
        hist = self._price_history.get(match_key)
        if hist is None:
            hist = deque(maxlen=PRICE_HISTORY_POINTS)
            self._price_history[match_key] = hist
        if hist:
            last = hist[-1]
            if (ts - last[0]) < 2.0 and abs(last[3] - eff_cost) < 0.0005 and abs(last[1] - p_poly) < 0.0005:
                return
        hist.append((round(ts, 2), round(p_poly, 4), round(o_sx, 4), round(eff_cost, 4)))

    def get_price_history_snapshot(self, match_keys: list[str]) -> dict[str, list[dict[str, float]]]:
        """Return lightweight in-memory dual-venue price series for selected dashboard markets."""
        out: dict[str, list[dict[str, float]]] = {}
        for mk in match_keys:
            hist = self._price_history.get(mk)
            if hist:
                out[mk] = [
                    {"ts": t, "poly_ask": pa, "sx_odds": so, "sx_prob": round(1.0 / so, 4) if so > 0 else 0.0, "eff_cost": ec}
                    for (t, pa, so, ec) in hist
                ]
        return out

    def peek_counters(self) -> dict[str, int]:
        """Return current tick counters without resetting them (for dashboard polling)."""
        return {
            "ticks_evaluated": self._ticks_evaluated,
            "ticks_stale_skipped": self._ticks_stale_skipped,
        }

    def get_dashboard_markets_snapshot(self, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Return all active matched pairs with live spread & $1.50 micro-bankroll eligibility."""
        ts = now_ts if now_ts is not None else time.time()
        stale_diff_limit = self.settings.stale_tick_max_diff_sec
        hb_timeout = self.settings.heartbeat_timeout_sec
        rows: list[tuple[tuple[int, float, float], dict[str, Any]]] = []

        for mk, pair in self._pairs.items():
            poly_url, sx_url = build_venue_urls(pair)
            fam = infer_market_family(pair)
            pscope = infer_period_scope(pair)
            poly_label = pair.poly_outcome_label or pair.poly_outcome
            sx_label = pair.sx_taker_outcome_label or pair.sx_target_outcome_name
            sx_match_desc = f"{pair.sx_outcome_one} vs {pair.sx_outcome_two}"
            entry = self.LIVE_BOOK.get(mk)
            if not entry:
                rows.append(
                    (
                        (1, 999.0, pair.kickoff_ts),
                        {
                            "match_key": mk,
                            "sport": pair.sport,
                            "league": pair.league,
                            "event_title": pair.event_title,
                            "kickoff_ts": pair.kickoff_ts,
                            "sx_market_type": pair.sx_market_type,
                            "market_family": fam,
                            "period_scope": pscope,
                            "verified_by": pair.verified_by,
                            "poly_question": pair.poly_question,
                            "poly_outcome": pair.poly_outcome,
                "poly_line": pair.poly_line if pair.poly_line is not None else (abs(pair.sx_line) if pair.sx_line is not None else None),
                            "poly_outcome_label": poly_label,
                            "sx_taker_outcome_label": sx_label,
                            "sx_match_desc": sx_match_desc,
                            "sx_line": pair.sx_line,
                            "poly_url": poly_url,
                            "sx_url": sx_url,
                            "poly_ask": 0.0,
                            "poly_size": 0.0,
                            "sx_target_outcome_name": pair.sx_target_outcome_name,
                            "sx_odds": 0.0,
                            "sx_size": 0.0,
                            "eff_cost": 0.0,
                            "net_margin_pct": 0.0,
                            "max_exec_usd": 0.0,
                            "micro_eligible": False,
                            "eligible_badge": "NO QUOTES",
                            "micro_reason": "No book quotes yet",
                            "is_non_stale": False,
                            "skew_sec": 0.0,
                        },
                    )
                )
                continue

            poly_ts = entry["poly_ts"]
            sx_ts = entry["sx_ts"]
            p_poly = entry["poly_ask"]
            poly_size = entry["poly_size"]
            o_sx = entry["sx_odds"]
            sx_size = entry["sx_size"]

            if poly_ts <= 0.0 or sx_ts <= 0.0 or p_poly <= 0.0 or o_sx <= 1.0:
                rows.append(
                    (
                        (1, 998.0, pair.kickoff_ts),
                        {
                            "match_key": mk,
                            "sport": pair.sport,
                            "league": pair.league,
                            "event_title": pair.event_title,
                            "kickoff_ts": pair.kickoff_ts,
                            "sx_market_type": pair.sx_market_type,
                            "market_family": fam,
                            "period_scope": pscope,
                            "verified_by": pair.verified_by,
                            "poly_question": pair.poly_question,
                            "poly_outcome": pair.poly_outcome,
                "poly_line": pair.poly_line if pair.poly_line is not None else (abs(pair.sx_line) if pair.sx_line is not None else None),
                            "poly_outcome_label": poly_label,
                            "sx_taker_outcome_label": sx_label,
                            "sx_match_desc": sx_match_desc,
                            "sx_line": pair.sx_line,
                            "poly_url": poly_url,
                            "sx_url": sx_url,
                            "poly_ask": p_poly,
                            "poly_size": poly_size,
                            "sx_target_outcome_name": pair.sx_target_outcome_name,
                            "sx_odds": o_sx,
                            "sx_size": sx_size,
                            "eff_cost": 0.0,
                            "net_margin_pct": 0.0,
                            "max_exec_usd": 0.0,
                            "micro_eligible": False,
                            "eligible_badge": "1-SIDED",
                            "micro_reason": "Waiting for two-sided quote",
                            "is_non_stale": False,
                            "skew_sec": 0.0,
                        },
                    )
                )
                continue

            skew_sec = abs(poly_ts - sx_ts)
            is_non_stale = (
                skew_sec <= stale_diff_limit
                and (ts - poly_ts) <= hb_timeout
                and (ts - sx_ts) <= hb_timeout
            )
            poly_fee_rate = self.poly_client.get_token_fee_rate(pair.poly_token_id, self.settings.poly_fee_rate)
            res = evaluate_arb_fast(
                p_poly=p_poly,
                poly_size_shares=poly_size,
                o_sx=o_sx,
                sx_size_usd=sx_size,
                poly_fee_rate=poly_fee_rate,
                sx_win_fee=self.settings.sx_win_fee,
                min_net_margin=self.settings.min_net_margin,
                max_cap_usd=self.settings.max_cap_usd,
            )
            min_shares, tick_size = self.poly_client.get_token_constraints(pair.poly_token_id)
            plan = size_micro_bankroll_trade(
                p_poly=p_poly,
                poly_size_shares=poly_size,
                o_sx=o_sx,
                sx_size_usd=sx_size,
                res=res,
                max_total_stake_usd=self.settings.max_total_stake_usd,
                min_stake_per_leg_usd=self.settings.min_stake_per_leg_usd,
                max_stake_per_leg_usd=self.settings.max_stake_per_leg_usd,
                poly_min_order_size=min_shares,
                poly_tick_size=tick_size,
                max_slippage_bps=self.settings.max_slippage_bps,
            )
            is_suspect_margin = self.settings.max_net_margin > 0.0 and res.net_margin > self.settings.max_net_margin + 1e-9
            poly_book_usd = poly_size * p_poly
            if (pair.sport or "").strip().lower() in self.settings.blocked_sports:
                # Display matches execution: the executor's BLOCKED_SPORTS gate rejects these, so never "qualifying"
                eligible_badge = "BLOCKED_SPORT"
                micro_eligible = False
                micro_reason = f"Sport '{pair.sport}' is in BLOCKED_SPORTS: never executed"
            elif is_suspect_margin:
                eligible_badge = f"MARGIN >{self.settings.max_net_margin*100:.0f}% SUSPECT"
                micro_eligible = False
                micro_reason = f"SUSPECT MARGIN ({res.net_margin*100:.2f}% > {self.settings.max_net_margin*100:.0f}%): quarantined from execution"
            elif not is_non_stale:
                eligible_badge = "SKEW"
                micro_eligible = False
                micro_reason = f"Stale/skewed quote ({skew_sec:.1f}s)"
            elif not res.is_arb:
                eligible_badge = f"MARGIN <{self.settings.min_net_margin*100:.1f}%"
                micro_eligible = False
                micro_reason = f"Net margin {res.net_margin*100:.2f}% < {self.settings.min_net_margin*100:.2f}%"
            elif poly_book_usd < self.settings.min_stake_per_leg_usd or sx_size < self.settings.min_stake_per_leg_usd:
                eligible_badge = "LIQ <$1"
                micro_eligible = False
                micro_reason = f"Thin depth (Poly ${poly_book_usd:.2f}, SX ${sx_size:.2f})"
            elif not plan.eligible:
                eligible_badge = f"CAP (>${self.settings.max_stake_per_leg_usd:.0f} / <${self.settings.min_stake_per_leg_usd:.0f})"
                micro_eligible = False
                micro_reason = plan.reason
            else:
                eligible_badge = "YES"
                micro_eligible = True
                micro_reason = "OK"

            rows.append(
                (
                    (0, res.p_total, pair.kickoff_ts),
                    {
                        "match_key": mk,
                        "sport": pair.sport,
                        "league": pair.league,
                        "event_title": pair.event_title,
                        "kickoff_ts": pair.kickoff_ts,
                        "sx_market_type": pair.sx_market_type,
                        "market_family": fam,
                        "period_scope": pscope,
                        "verified_by": pair.verified_by,
                        "poly_question": pair.poly_question,
                        "poly_outcome": pair.poly_outcome,
                "poly_line": pair.poly_line if pair.poly_line is not None else (abs(pair.sx_line) if pair.sx_line is not None else None),
                        "poly_outcome_label": poly_label,
                        "sx_taker_outcome_label": sx_label,
                        "sx_match_desc": sx_match_desc,
                        "sx_line": pair.sx_line,
                        "poly_url": poly_url,
                        "sx_url": sx_url,
                        "poly_ask": p_poly,
                        "poly_size": poly_size,
                        "sx_target_outcome_name": pair.sx_target_outcome_name,
                        "sx_odds": o_sx,
                        "sx_size": sx_size,
                        "eff_cost": res.p_total,
                        "net_margin_pct": res.net_margin * 100.0,
                        "max_exec_usd": res.max_exec_usd,
                        "micro_eligible": micro_eligible,
                        "eligible_badge": eligible_badge,
                        "micro_reason": micro_reason,
                        "is_non_stale": is_non_stale,
                        "skew_sec": skew_sec,
                    },
                )
            )

        rows.sort(key=lambda item: item[0])
        return [row for _, row in rows]

    def get_quarantined_pairs_snapshot(self) -> list[dict[str, Any]]:
        """Return RAM-quarantined pairs (suspicious >8% margin or Layer-4 invariant failure)."""
        items = list(self._quarantined_pairs.values())
        items.sort(key=lambda item: float(item.get("ts") or 0.0), reverse=True)
        return items[:100]

    def log_telemetry_snapshot(self, now_ts: float | None = None) -> dict[str, object]:
        """Log concise 30-second scanner health & top-3 closest spreads."""
        snap = self.build_telemetry_snapshot(now_ts=now_ts)
        top_spreads: list[dict[str, object]] = snap["top_spreads"]  # type: ignore[assignment]
        lines = [
            (
                "TELEMETRY (30s) | pairs=%d | two_sided_quoted=%d | fresh_sync=%d | "
                "ticks_eval=%d | stale_skipped=%d | venue_ready=(poly:%s, sx:%s)"
            )
            % (
                snap["total_pairs"],
                snap["two_sided_quoted_pairs"],
                snap["live_two_sided_pairs"],
                snap["ticks_evaluated"],
                snap["ticks_stale_skipped"],
                self._venue_ready["polymarket"],
                self._venue_ready["sxbet"],
            )
        ]
        if not top_spreads:
            lines.append("  Top-3 Tightest Spreads: (no two-sided quotes in LIVE_BOOK yet)")
        else:
            for idx, row in enumerate(top_spreads, start=1):
                tag = "SYNC" if row["is_non_stale"] else f"SKEW {row['skew_sec']:.1f}s"
                lines.append(
                    "  #%d [%s] %s | poly_ask=%.4f | sx_odds=%.4f | eff_cost=%.4f | net_margin=%+.2f%% | max_exec=$%.2f"
                    % (
                        idx,
                        tag,
                        row["match_key"],
                        row["poly_ask"],
                        row["sx_odds"],
                        row["effective_total_cost"],
                        row["net_margin_pct"],
                        row["max_executable_usd"],
                    )
                )
        logger.info("\n".join(lines))
        return snap

    async def _telemetry_loop(self, stop_event: asyncio.Event, interval_sec: float = 30.0) -> None:
        """Background 30-second status logger off the hot tick path."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
                break
            except asyncio.TimeoutError:
                self.log_telemetry_snapshot()

    async def _periodic_rest_refresh_loop(self, stop_event: asyncio.Event, interval_sec: float = 30.0) -> None:
        """Continuously re-snapshot active matched books via REST (SX first, Poly immediately after) so timestamps align."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
                break
            except asyncio.TimeoutError:
                pass
            token_ids = self.get_poly_token_ids()
            market_hashes = self.get_sx_market_hashes()
            if not token_ids and not market_hashes:
                continue
            try:
                t_sync = time.perf_counter()
                budget = max(180.0, 6.0 * float(interval_sec))
                jobs: dict[str, Any] = {}
                if market_hashes:
                    jobs["sxbet"] = self.resync_sxbet(market_hashes)
                if token_ids:
                    jobs["polymarket"] = self.resync_polymarket(token_ids)
                durations = await self._run_venue_jobs(jobs, budget)
                elapsed = time.perf_counter() - t_sync
                self.last_full_refresh_ts = time.time()
                self.last_full_refresh_duration_sec = round(elapsed, 2)
                self.last_full_refresh_venue_sec = durations
                logger.info(
                    "Continuous price sync OK (%.1fs) | %d SX hashes & %d Poly tokens refreshed | per-venue %s",
                    elapsed,
                    len(market_hashes),
                    len(token_ids),
                    {k: v for k, v in durations.items()},
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic REST quote refresh error: %s", exc)

    async def _run_venue_jobs(self, jobs: dict[str, Any], budget_sec: float) -> dict[str, float | str]:
        """Run per-venue refresh coroutines concurrently, each under its own ``wait_for`` budget and try/except.

        A slow or failing venue (SX ConnectTimeouts, a Poly CLOB stall) is cut off at ``budget_sec`` and logged; it
        can never hang the sweep loop or hold back the other venue. Returns per-venue seconds (or an error tag).
        """

        async def _one(name: str, coro: Any) -> tuple[str, float | str]:
            t0 = time.perf_counter()
            try:
                await asyncio.wait_for(coro, timeout=budget_sec)
                return name, round(time.perf_counter() - t0, 1)
            except asyncio.TimeoutError:
                self.venue_refresh_timeouts[name] = self.venue_refresh_timeouts.get(name, 0) + 1
                logger.warning("%s quote refresh exceeded %.0fs budget; cut off (other venues unaffected)", name, budget_sec)
                return name, "timeout"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("%s quote refresh failed: %s: %s", name, type(exc).__name__, exc)
                return name, f"error:{type(exc).__name__}"

        if not jobs:
            return {}
        return dict(await asyncio.gather(*(_one(n, c) for n, c in jobs.items())))

    def hot_tier_instruments(self, n: int) -> tuple[list[str], list[str]]:
        """Poly tokens & SX hashes of the ``n`` pairs closest to an arb (lowest raw implied sum)."""
        if n <= 0:
            return [], []
        scored: list[tuple[float, str]] = []
        for mk, entry in self.LIVE_BOOK.items():
            p = float(entry.get("poly_ask") or 0.0)
            o = float(entry.get("sx_odds") or 0.0)
            implied = (p + 1.0 / o) if (0.0 < p < 1.0 and o > 1.0) else 9.0
            scored.append((implied, mk))
        scored.sort()
        toks: list[str] = []
        hashes: list[str] = []
        for _imp, mk in scored[:n]:
            pair = self._pairs.get(mk)
            if pair is None:
                continue
            toks.append(pair.poly_token_id)
            hashes.append(pair.sx_market_hash)
        return list(dict.fromkeys(toks)), list(dict.fromkeys(hashes))

    async def _hot_tier_refresh_loop(self, stop_event: asyncio.Event, interval_sec: float = 3.0) -> None:
        """Every ~3s re-snapshot the near-arb tier so its quote freshness stays ~0-5s (full sweep covers the rest)."""
        n = int(self.settings.quote_hot_tier_size)
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
                break
            except asyncio.TimeoutError:
                pass
            if n <= 0:
                continue
            toks, hashes = self.hot_tier_instruments(n)
            if not toks and not hashes:
                continue
            try:
                jobs: dict[str, Any] = {}
                if hashes:
                    jobs["sxbet"] = self.resync_sxbet(hashes)
                if toks:
                    jobs["polymarket"] = self.resync_polymarket(toks)
                await self._run_venue_jobs(jobs, budget_sec=25.0)
                self.last_hot_refresh_ts = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Hot-tier quote refresh error: %s", exc)

    async def _gc_loop(self, stop_event: asyncio.Event, interval_sec: float = 600.0) -> None:
        """Periodic garbage collection of expired markets so WebSocket shards auto-unsubscribe."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
                break
            except asyncio.TimeoutError:
                self.prune_expired_pairs()
                self.prune_memory()

    def prune_memory(self) -> dict[str, int]:
        """Drop per-token/per-hash caches for instruments no longer tracked (bounded RSS on 24/7 runs)."""
        active_toks = set(self.get_poly_token_ids())
        active_hashes = set(self.get_sx_market_hashes())
        books = getattr(self.poly_client, "_books", None)
        n_books = n_vers = n_hist = 0
        if isinstance(books, dict):
            for tid in [t for t in books if t not in active_toks]:
                books.pop(tid, None)
                n_books += 1
        versions = getattr(self.sx_client, "_versions", None)
        if isinstance(versions, dict):
            for h in [h for h in versions if h not in active_hashes]:
                versions.pop(h, None)
                n_vers += 1
        for mk in [m for m in self._price_history if m not in self._pairs]:
            self._price_history.pop(mk, None)
            n_hist += 1
        return {"poly_books": n_books, "sx_versions": n_vers, "price_history": n_hist}

    async def run(self, stop_event: asyncio.Event) -> None:
        """Run both venue WebSocket streams and background persistence workers concurrently."""
        poly_task = asyncio.create_task(
            self.poly_client.stream_orderbooks(
                get_token_ids=self.get_poly_token_ids,
                on_tick=self.on_poly_tick,
                on_disconnect=lambda: self.wipe_venue("polymarket"),
                on_resync=self.resync_polymarket,
                heartbeat_timeout_sec=self.settings.heartbeat_timeout_sec,
                stop_event=stop_event,
            ),
            name="poly_ws_stream",
        )
        sx_task = asyncio.create_task(
            self.sx_client.stream_orderbooks(
                get_market_hashes=self.get_sx_market_hashes,
                on_tick=self.on_sx_tick,
                on_disconnect=lambda: self.wipe_venue("sxbet"),
                on_resync=self.resync_sxbet,
                heartbeat_timeout_sec=self.settings.heartbeat_timeout_sec,
                poll_interval_sec=self.settings.sx_rest_poll_interval_sec,
                stop_event=stop_event,
            ),
            name="sx_ws_stream",
        )
        persist_task = asyncio.create_task(self._persistence_worker(stop_event), name="arb_persist_worker")
        tg_task = asyncio.create_task(self._telegram_worker(stop_event), name="telegram_worker")
        telemetry_task = asyncio.create_task(self._telemetry_loop(stop_event), name="telemetry_worker")
        rest_refresh_task = asyncio.create_task(
            self._periodic_rest_refresh_loop(stop_event, interval_sec=float(self.settings.quote_full_refresh_sec)),
            name="rest_refresh_worker",
        )
        hot_refresh_task = asyncio.create_task(
            self._hot_tier_refresh_loop(stop_event, interval_sec=float(self.settings.quote_hot_refresh_sec)),
            name="hot_refresh_worker",
        )
        gc_task = asyncio.create_task(self._gc_loop(stop_event, interval_sec=600.0), name="gc_worker")

        try:
            await asyncio.gather(poly_task, sx_task, persist_task, tg_task, telemetry_task, rest_refresh_task, hot_refresh_task, gc_task)
        finally:
            self.flush_open_arbs()
