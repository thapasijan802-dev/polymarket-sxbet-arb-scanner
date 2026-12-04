"""Polymarket Gamma REST discovery, CLOB batch snapshots, and CLOB WebSocket stream."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import logging
import time
from typing import Any

import httpx
import orjson
import websockets

logger = logging.getLogger(__name__)

# Polymarket CLOB batch limit per POST /books request & max assets per WS connection
POLY_BOOKS_BATCH_SIZE = 500
POLY_HEARTBEAT_INTERVAL_SEC = 10.0
POLY_WS_MAX_ASSETS_PER_SOCKET = 400


def shard_token_ids(token_ids: list[str], max_per_socket: int = POLY_WS_MAX_ASSETS_PER_SOCKET) -> list[list[str]]:
    """Split ``token_ids`` deterministically into shards of at most ``max_per_socket`` tokens."""
    unique = list(dict.fromkeys(tid for tid in token_ids if tid))
    if not unique:
        return []
    size = max(1, int(max_per_socket))
    return [unique[i : i + size] for i in range(0, len(unique), size)]


@dataclass(slots=True)
class PolymarketMarket:
    """Normalized pre-match 2-way Polymarket market candidate."""

    event_id: str
    event_title: str
    event_slug: str
    sport_tags: list[str]
    market_id: str
    condition_id: str
    question: str
    group_item_title: str
    outcomes: list[str]
    clob_token_ids: list[str]
    outcome_prices: list[float]
    kickoff_ts: float
    neg_risk: bool
    fee_rate_bps: int = 0
    from_reverse_search: bool = False
    sports_market_type: str = ""
    line: float | None = None


def _parse_json_list(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, (str, bytes)):
        stripped = raw.strip() if isinstance(raw, str) else raw.strip()
        if not stripped:
            return []
        try:
            parsed = orjson.loads(stripped)
            return parsed if isinstance(parsed, list) else []
        except orjson.JSONDecodeError:
            return []
    return []


def _parse_gamma_line(raw: Any) -> float | None:
    """Parse Gamma's numeric ``line`` field; None when absent or non-finite."""
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _parse_iso_timestamp(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.isdigit():
        val = float(text)
        return val / 1000.0 if val > 1e12 else val
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _extract_best_ask_from_levels(asks: list[dict[str, Any]]) -> tuple[float, float] | None:
    """Extract best ask ``(price, size)`` from Polymarket CLOB ask levels.

    Polymarket sorts asks descending (best/lowest ask is the LAST element),
    but we inspect endpoints and scan valid positive levels defensively.
    """
    if not asks:
        return None

    # Fast check when asks are cleanly sorted descending (documented CLOB behavior)
    if len(asks) >= 2:
        try:
            p_first = float(asks[0]["price"])
            p_last = float(asks[-1]["price"])
            s_last = float(asks[-1]["size"])
            if p_last <= p_first and s_last > 0.0 and 0.0 < p_last < 1.0:
                # Verify neighbor isn't strictly lower just in case
                p_prev = float(asks[-2]["price"])
                if p_last <= p_prev:
                    return p_last, s_last
        except (KeyError, TypeError, ValueError):
            pass

    best_price = 2.0
    best_size = 0.0
    for lvl in asks:
        try:
            price = float(lvl["price"])
            size = float(lvl["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 < price < 1.0 and size > 0.0 and price < best_price:
            best_price = price
            best_size = size
    return (best_price, best_size) if best_price < 1.0 and best_size > 0.0 else None


class _LocalTokenBook:
    """In-memory ask ladder for a single Polymarket CLOB token."""

    __slots__ = ("asks", "best_price", "best_size")

    def __init__(self) -> None:
        self.asks: dict[float, float] = {}
        self.best_price: float = 0.0
        self.best_size: float = 0.0

    def replace_asks(self, raw_asks: list[dict[str, Any]]) -> tuple[float, float] | None:
        asks: dict[float, float] = {}
        best_p = 2.0
        best_s = 0.0
        for lvl in raw_asks:
            try:
                p = float(lvl["price"])
                s = float(lvl["size"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0.0 < p < 1.0 and s > 0.0:
                asks[p] = s
                if p < best_p:
                    best_p = p
                    best_s = s
        self.asks = asks
        if best_p < 1.0 and best_s > 0.0:
            self.best_price = best_p
            self.best_size = best_s
            return best_p, best_s
        self.best_price = 0.0
        self.best_size = 0.0
        return None

    def apply_ask_delta(self, price: float, size: float) -> tuple[float, float] | None:
        if not (0.0 < price < 1.0):
            return (self.best_price, self.best_size) if self.best_price > 0.0 else None
        if size <= 0.0:
            self.asks.pop(price, None)
            if price == self.best_price or self.best_price == 0.0:
                self._recompute_best()
        else:
            self.asks[price] = size
            if self.best_price == 0.0 or price < self.best_price:
                self.best_price = price
                self.best_size = size
            elif price == self.best_price:
                self.best_size = size
        return (self.best_price, self.best_size) if self.best_price > 0.0 else None

    def _recompute_best(self) -> None:
        if not self.asks:
            self.best_price = 0.0
            self.best_size = 0.0
            return
        best_p = min(self.asks)
        self.best_price = best_p
        self.best_size = self.asks[best_p]


TickCallback = Callable[[str, float, float, float], None]
ResyncCallback = Callable[[list[str]], Awaitable[None]]

PUSD_CONTRACT_ADDRESS = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
POLYGON_PUBLIC_RPCS: tuple[str, ...] = (
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon.drpc.org",
    "https://1rpc.io/matic",
)


def fetch_pusd_onchain_balance(
    address: str,
    *,
    rpc_urls: tuple[str, ...] = POLYGON_PUBLIC_RPCS,
    timeout: float = 8.0,
) -> float | None:
    """Query Polygon ``pUSD`` (6 decimals) ``balanceOf(address)`` across public RPC fallbacks."""
    clean = address.strip()
    if not clean.startswith("0x") or len(clean) != 42:
        return None
    call_data = "0x70a08231" + ("0" * 24) + clean[2:].lower()
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_call",
        "params": [{"to": PUSD_CONTRACT_ADDRESS, "data": call_data}, "latest"],
    }
    for rpc_url in rpc_urls:
        try:
            with httpx.Client(timeout=timeout) as http:
                resp = http.post(rpc_url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            raw_hex = body.get("result")
            if isinstance(raw_hex, str) and raw_hex.startswith("0x"):
                return int(raw_hex, 16) / 1e6
        except Exception:
            continue
    return None


def resolve_poly_proxy_wallet(
    eoa_address: str,
    *,
    gamma_url: str = "https://gamma-api.polymarket.com",
    proxy_url: str = "",
    timeout: float = 10.0,
) -> str | None:
    """Resolve the active Polymarket ``proxyWallet`` linked to signer ``eoa_address`` via Gamma."""
    if not eoa_address:
        return None
    try:
        with httpx.Client(proxy=proxy_url or None, timeout=timeout) as http:
            resp = http.get(f"{gamma_url.rstrip('/')}/public-profile", params={"address": eoa_address})
            if resp.status_code != 200:
                return None
            data = resp.json()
        proxy_wallet = str((data or {}).get("proxyWallet") or "").strip()
        return proxy_wallet or None
    except Exception:
        return None


def fetch_clob_collateral_balance(
    client: Any,
    *,
    signature_type: int,
    funder_address: str = "",
    refresh_allowance: bool = True,
) -> dict[str, Any]:
    """Refresh CLOB collateral cache and fall back to ``sig_type=3`` / on-chain ``pUSD`` if CLOB reads ``0``."""
    try:
        from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams
    except ImportError:
        from py_clob_client.clob_types import AssetType, BalanceAllowanceParams  # type: ignore[no-redef]

    if refresh_allowance:
        try:
            client.update_balance_allowance(
                BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=signature_type)
            )
        except Exception:
            pass

    bal_resp: Any = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=signature_type)
    )
    raw_bal = float((bal_resp or {}).get("balance") or 0.0)
    clob_usd = raw_bal / 1e6 if raw_bal > 100 or "." not in str((bal_resp or {}).get("balance") or "0") else raw_bal
    allowances_cnt = len(bal_resp.get("allowances") or {}) if isinstance(bal_resp, dict) else 0
    source = f"clob_sig_{signature_type}"
    effective_usd = clob_usd

    if effective_usd <= 0.0 and signature_type == 1:
        try:
            if refresh_allowance:
                client.update_balance_allowance(
                    BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=3)
                )
            alt_resp: Any = client.get_balance_allowance(
                BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=3)
            )
            alt_raw = float((alt_resp or {}).get("balance") or 0.0)
            alt_usd = alt_raw / 1e6
            if alt_usd > 0.0:
                effective_usd = alt_usd
                clob_usd = alt_usd
                source = "clob_sig_3_fallback"
        except Exception:
            pass

    pusd_usd: float | None = None
    if effective_usd <= 0.0 and funder_address:
        pusd_usd = fetch_pusd_onchain_balance(funder_address)
        if pusd_usd is not None and pusd_usd > 0.0:
            effective_usd = pusd_usd
            source = "polygon_pusd_rpc"

    return {
        "balance_usd": effective_usd,
        "clob_balance_usd": clob_usd,
        "pusd_onchain_usd": pusd_usd,
        "allowances_count": allowances_cnt,
        "source": source,
    }


def configure_clob_http_proxy(proxy_url: str) -> None:
    """Route ``py-clob-client-v2`` / ``py-clob-client`` REST calls through ``proxy_url`` without global env proxies."""
    proxy = proxy_url.strip()
    if not proxy:
        return
    for mod_name in ("py_clob_client_v2.http_helpers.helpers", "py_clob_client.http_helpers.helpers"):
        try:
            mod = __import__(mod_name, fromlist=["_http_client"])
            old_client = getattr(mod, "_http_client", None)
            if old_client is not None and hasattr(old_client, "close"):
                try:
                    old_client.close()
                except Exception:
                    pass
            setattr(mod, "_http_client", httpx.Client(http2=True, proxy=proxy, timeout=15.0))
        except ImportError:
            continue


class PolymarketClient:
    """Async Polymarket Gamma + CLOB REST/WebSocket client."""

    def __init__(
        self,
        gamma_url: str = "https://gamma-api.polymarket.com",
        clob_url: str = "https://clob.polymarket.com",
        ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market",
        sports_tag_id: int = 100639,
        proxy_url: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.gamma_url = gamma_url.rstrip("/")
        self.clob_url = clob_url.rstrip("/")
        self.ws_url = ws_url
        self.sports_tag_id = sports_tag_id
        self.proxy_url = proxy_url.strip()
        self._owns_client = http_client is None
        # Keep public Gamma catalog & batch /books reads DIRECT (zero paid proxy bandwidth);
        # route only geoblock checks and authenticated CLOB order execution via `proxy_url`.
        self.http = http_client or httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(12.0, connect=6.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=50, keepalive_expiry=15.0),
        )
        self.proxy_http = (
            httpx.AsyncClient(
                http2=True,
                proxy=self.proxy_url,
                timeout=httpx.Timeout(12.0, connect=6.0),
            )
            if (http_client is None and self.proxy_url)
            else self.http
        )
        self._books: dict[str, _LocalTokenBook] = {}
        # Cache (min_order_size_shares, tick_size) and feeRateBps per token_id
        self._constraints: dict[str, tuple[float, float]] = {}
        self._token_fee_bps: dict[str, int] = {}
        self._sports_tag_cache: list[int] = []
        self._sports_tag_cache_ts: float = 0.0
        self._public_search_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self.ws_sockets_open: int = 0

    def get_token_constraints(self, token_id: str) -> tuple[float, float]:
        """Return ``(min_order_size_shares, tick_size)`` for ``token_id`` (defaults ``(5.0, 0.01)``)."""
        return self._constraints.get(token_id, (5.0, 0.01))

    def get_token_fee_rate(self, token_id: str, default_fee_rate: float = 0.05) -> float:
        """Return conservative effective ``fee_rate`` for ``fee = fee_rate * p * (1 - p)``."""
        bps = self._token_fee_bps.get(token_id)
        if bps is None:
            return default_fee_rate
        if bps > 0:
            # 1000 bps sports fee -> 0.05 curve factor (or higher if bps > 1000)
            return max(default_fee_rate, float(bps) / 20_000.0)
        return default_fee_rate

    async def fetch_token_fee_bps(self, token_id: str) -> int | None:
        """Query CLOB ``/fee-rate?token_id=...`` dynamically and cache ``base_fee`` bps."""
        try:
            resp = await self.http.get(
                f"{self.clob_url}/fee-rate",
                params={"token_id": token_id},
            )
            if resp.status_code != 200:
                return None
            body = orjson.loads(resp.content)
            if isinstance(body, dict) and body.get("base_fee") is not None:
                bps = int(float(body["base_fee"]))
                self._token_fee_bps[token_id] = bps
                return bps
        except Exception:
            return None
        return None

    def _cache_book_constraints(self, asset_id: str, book: dict[str, Any]) -> None:
        try:
            min_sz = float(book.get("min_order_size") or 5.0)
        except (TypeError, ValueError):
            min_sz = 5.0
        try:
            tick_sz = float(book.get("tick_size") or 0.01)
        except (TypeError, ValueError):
            tick_sz = 0.01
        if min_sz > 0.0 and tick_sz > 0.0:
            self._constraints[asset_id] = (min_sz, tick_sz)
        raw_bps = book.get("feeRateBps") or book.get("fee_rate_bps") or book.get("base_fee")
        if raw_bps is not None:
            try:
                self._token_fee_bps[asset_id] = int(float(raw_bps))
            except (TypeError, ValueError):
                pass

    async def check_geoblock(self, geoblock_url: str = "https://polymarket.com/api/geoblock") -> dict[str, Any]:
        """Query Polymarket geoblock status endpoint (through proxy when configured)."""
        resp = await self.proxy_http.get(geoblock_url)
        resp.raise_for_status()
        data = orjson.loads(resp.content)
        return data if isinstance(data, dict) else {"blocked": True, "error": "invalid_response"}

    async def close(self) -> None:
        if self._owns_client:
            await self.http.aclose()
            if self.proxy_http is not self.http:
                await self.proxy_http.aclose()

    async def _get_dynamic_sports_tag_ids(self, now_ts: float) -> list[int]:
        """Discover league/country primary tags from Gamma ``/sports`` (cached 1h)."""
        if self._sports_tag_cache and (now_ts - self._sports_tag_cache_ts) < 3600.0:
            return self._sports_tag_cache
        discovered: list[int] = []
        seen: set[int] = set()
        try:
            resp = await self.http.get(f"{self.gamma_url}/sports")
            if resp.status_code == 200:
                rows = orjson.loads(resp.content)
                if isinstance(rows, list):
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        raw_tags = str(row.get("tags") or "")
                        for part in raw_tags.split(","):
                            part_s = part.strip()
                            if part_s.isdigit():
                                tid = int(part_s)
                                if tid not in {1, self.sports_tag_id} and tid not in seen:
                                    seen.add(tid)
                                    discovered.append(tid)
        except Exception:
            return self._sports_tag_cache
        if discovered:
            self._sports_tag_cache = discovered
            self._sports_tag_cache_ts = now_ts
        return self._sports_tag_cache

    async def fetch_prematch_binary_markets(
        self,
        *,
        now_ts: float | None = None,
        limit: int = 100,
        max_pages: int = 20,
        gamma_version: str | None = None,
        include_v2: bool = True,
        post_kickoff_track_sec: float = 14400.0,
        include_extra_sport_tags: bool = True,
    ) -> list[PolymarketMarket]:
        """Fetch active pre-match & in-play strictly 2-outcome Polymarket sports markets.

        Queries general sports plus parent sport/country/league tags (Soccer, Tennis, NBA,
        NCAAF/NCAAB, EPL/UCL/UEL/COL, Serie A/Bundesliga/Ligue 1/La Liga/Saudi/Swiss/Scottish/etc.,
        Hockey/NHL/KHL/SHL, Esports CS2/Valorant/Dota2, NFL, MMA, Cricket, MLB) to bypass Gamma's
        ``offset=2000`` limit on single tags, and supports both ``clobTokenIds`` and V2 ``positionIds``.
        """
        now = now_ts if now_ts is not None else time.time()
        query_passes: list[tuple[int, str | None, str, int, int]] = [
            (self.sports_tag_id, gamma_version, "id", max_pages, limit),
            (self.sports_tag_id, gamma_version, "volume", min(4, max_pages), min(25, limit)),
        ]
        if include_v2 and gamma_version != "v2":
            query_passes.append((self.sports_tag_id, "v2", "id", min(5, max_pages), limit))
        if include_extra_sport_tags and self.sports_tag_id == 100639 and max_pages >= 10:
            # Parent sport tags (up to 6 pages) + targeted country/league/specialty tags (up to 2 pages each)
            parent_tags = (100350, 864, 745, 100088, 899, 102908, 64, 450, 279, 517, 100381, 21, 100219, 102193, 102897, 102393)
            league_tags = (
                100351, 101178, 100149, 306, 1234, 101787, 102763, 100618, 1494, 102070,
                101735, 101772, 102650, 105704, 102872, 102643, 104319, 104930, 105931,
                102562, 102448, 102870, 102593, 105242, 104388, 102669, 103095, 102906,
                105938, 100780, 101672, 102366, 104073, 103805, 103811, 105941, 105942,
            )
            seen_extra: set[int] = {self.sports_tag_id}
            for extra_tag in parent_tags:
                if extra_tag not in seen_extra:
                    seen_extra.add(extra_tag)
                    query_passes.append((extra_tag, gamma_version, "id", min(6, max_pages), limit))
            dynamic_tags = await self._get_dynamic_sports_tag_ids(now)
            for extra_tag in (*league_tags, *dynamic_tags[:80]):
                if extra_tag not in seen_extra:
                    seen_extra.add(extra_tag)
                    query_passes.append((extra_tag, gamma_version, "id", min(2, max_pages), limit))

        results: list[PolymarketMarket] = []
        seen_markets: set[tuple[str, tuple[str, ...]]] = set()

        def _collect_events(events: list[dict[str, Any]]) -> None:
            self._append_events_to_markets(
                events=events,
                seen_markets=seen_markets,
                results=results,
                now=now,
                post_kickoff_track_sec=post_kickoff_track_sec,
            )

        async def _fetch_gamma_page(
            tag_id: int, version_tag: str | None, order_field: str, page_limit: int, offset: int
        ) -> list[dict[str, Any]]:
            params: dict[str, Any] = {
                "active": "true",
                "closed": "false",
                "tag_id": tag_id,
                "limit": page_limit,
                "offset": offset,
                "order": order_field,
                "ascending": "false",
            }
            if version_tag:
                params["version"] = version_tag
            resp = await self.http.get(f"{self.gamma_url}/events", params=params)
            if resp.status_code == 422:
                return []
            resp.raise_for_status()
            try:
                events = orjson.loads(resp.content)
            except orjson.JSONDecodeError:
                events = json.loads(resp.text)
            return events if isinstance(events, list) else []

        for tag_id, version_tag, order_field, page_cap, page_limit in query_passes:
            batch_size = 5
            done_pass = False
            for start_page in range(0, page_cap, batch_size):
                if done_pass:
                    break
                end_page = min(page_cap, start_page + batch_size)
                page_lists = await asyncio.gather(
                    *(
                        _fetch_gamma_page(tag_id, version_tag, order_field, page_limit, p_idx * page_limit)
                        for p_idx in range(start_page, end_page)
                    )
                )
                for events in page_lists:
                    if not events:
                        done_pass = True
                        continue
                    if len(events) < page_limit:
                        done_pass = True
                    _collect_events(events)

        return results

    def _append_events_to_markets(
        self,
        *,
        events: list[dict[str, Any]],
        seen_markets: set[tuple[str, tuple[str, ...]]],
        results: list[PolymarketMarket],
        now: float,
        post_kickoff_track_sec: float,
        from_reverse_search: bool = False,
    ) -> None:
        """Extract strictly 2-way active pre-match markets from raw Gamma event objects."""
        for ev in events:
            if not isinstance(ev, dict):
                continue
            if ev.get("closed") or ev.get("archived"):
                continue

            ev_kickoff = (
                _parse_iso_timestamp(ev.get("startTime"))
                or _parse_iso_timestamp(ev.get("eventStartTime"))
                or _parse_iso_timestamp(ev.get("startDate"))
            )
            tags = [
                str(t.get("label") or t.get("slug") or "")
                for t in (ev.get("tags") or [])
                if isinstance(t, dict)
            ]
            ev_id = str(ev.get("id") or "")
            ev_title = str(ev.get("title") or "").strip()
            ev_slug = str(ev.get("slug") or "").strip()

            for m in ev.get("markets") or []:
                if not isinstance(m, dict):
                    continue
                if m.get("closed") or not m.get("active", True):
                    continue
                if m.get("acceptingOrders") is False or m.get("enableOrderBook") is False:
                    continue

                kickoff = (
                    _parse_iso_timestamp(m.get("gameStartTime"))
                    or _parse_iso_timestamp(m.get("eventStartTime"))
                    or _parse_iso_timestamp(m.get("startTime"))
                    or ev_kickoff
                )
                if kickoff is None or (now - kickoff) > post_kickoff_track_sec:
                    continue

                outcomes = [str(o).strip() for o in _parse_json_list(m.get("outcomes"))]
                raw_token_ids = _parse_json_list(m.get("clobTokenIds")) or _parse_json_list(m.get("positionIds"))
                token_ids = [str(t).strip() for t in raw_token_ids]
                raw_prices = _parse_json_list(m.get("outcomePrices"))

                if len(outcomes) != 2 or len(token_ids) != 2:
                    continue
                if any(not tid for tid in token_ids):
                    continue

                market_id = str(m.get("id") or "")
                dedupe_key = (market_id, tuple(token_ids))
                if dedupe_key in seen_markets:
                    continue
                seen_markets.add(dedupe_key)

                prices: list[float] = []
                for p in raw_prices:
                    try:
                        prices.append(float(p))
                    except (TypeError, ValueError):
                        prices.append(0.0)

                raw_fee = m.get("feeRateBps") or m.get("takerBaseFee") or m.get("base_fee") or 0
                try:
                    fee_bps = int(float(raw_fee))
                except (TypeError, ValueError):
                    fee_bps = 0
                if fee_bps > 0:
                    for tid in token_ids:
                        self._token_fee_bps[tid] = fee_bps

                results.append(
                    PolymarketMarket(
                        event_id=ev_id,
                        event_title=ev_title,
                        event_slug=ev_slug,
                        sport_tags=[t for t in tags if t],
                        market_id=market_id,
                        condition_id=str(m.get("conditionId") or ""),
                        question=str(m.get("question") or ev_title).strip(),
                        group_item_title=str(m.get("groupItemTitle") or "").strip(),
                        outcomes=outcomes,
                        clob_token_ids=token_ids,
                        outcome_prices=prices,
                        kickoff_ts=kickoff,
                        neg_risk=bool(m.get("negRisk", False)),
                        fee_rate_bps=fee_bps,
                        from_reverse_search=from_reverse_search,
                        sports_market_type=str(m.get("sportsMarketType") or "").strip(),
                        line=_parse_gamma_line(m.get("line")),
                    )
                )

    async def search_events_for_queries(
        self,
        queries: list[str],
        *,
        now_ts: float | None = None,
        post_kickoff_track_sec: float = 14400.0,
        concurrency: int = 12,
        cache_ttl_sec: float = 900.0,
        max_fresh_queries: int = 180,
    ) -> list[PolymarketMarket]:
        """Targeted Gamma ``/public-search`` discovery for unmatched SX Bet teams/leagues."""
        now = now_ts if now_ts is not None else time.time()
        clean_queries = list(dict.fromkeys(q.strip() for q in queries if q and len(q.strip()) >= 3))
        if not clean_queries:
            return []

        results: list[PolymarketMarket] = []
        seen_markets: set[tuple[str, tuple[str, ...]]] = set()
        to_fetch: list[str] = []

        for q in clean_queries:
            cached = self._public_search_cache.get(q.lower())
            if cached is not None and (now - cached[0]) < cache_ttl_sec:
                self._append_events_to_markets(
                    events=cached[1],
                    seen_markets=seen_markets,
                    results=results,
                    now=now,
                    post_kickoff_track_sec=post_kickoff_track_sec,
                    from_reverse_search=True,
                )
            elif len(to_fetch) < max_fresh_queries:
                to_fetch.append(q)

        if to_fetch:
            sem = asyncio.Semaphore(concurrency)

            async def _search_one(q: str) -> None:
                async with sem:
                    try:
                        resp = await self.http.get(
                            f"{self.gamma_url}/public-search",
                            params={"q": q, "events_status": "active"},
                        )
                        if resp.status_code != 200:
                            return
                        body = orjson.loads(resp.content)
                        events = body.get("events") if isinstance(body, dict) else []
                        if not isinstance(events, list):
                            events = []
                        if len(self._public_search_cache) >= 4000:
                            self._public_search_cache.clear()
                        self._public_search_cache[q.lower()] = (now, events)
                        self._append_events_to_markets(
                            events=events,
                            seen_markets=seen_markets,
                            results=results,
                            now=now,
                            post_kickoff_track_sec=post_kickoff_track_sec,
                            from_reverse_search=True,
                        )
                    except Exception:
                        return

            await asyncio.gather(*(_search_one(q) for q in to_fetch))

        return results

    async def fetch_books_snapshot(self, token_ids: list[str]) -> dict[str, tuple[float, float]]:
        """Batch-fetch CLOB orderbooks via ``POST /books`` and update local ladders.

        Returns ``{token_id: (best_ask_price, best_ask_size)}`` for tokens with ask liquidity.
        """
        unique_ids = list(dict.fromkeys(tid for tid in token_ids if tid))
        best_quotes: dict[str, tuple[float, float]] = {}

        for i in range(0, len(unique_ids), POLY_BOOKS_BATCH_SIZE):
            chunk = unique_ids[i : i + POLY_BOOKS_BATCH_SIZE]
            payload = [{"token_id": tid} for tid in chunk]
            resp = await self.http.post(
                f"{self.clob_url}/books",
                content=orjson.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            books = orjson.loads(resp.content)
            if not isinstance(books, list):
                continue

            for book in books:
                if not isinstance(book, dict):
                    continue
                asset_id = str(book.get("asset_id") or "")
                if not asset_id:
                    continue
                self._cache_book_constraints(asset_id, book)
                asks = book.get("asks") or []
                ladder = self._books.setdefault(asset_id, _LocalTokenBook())
                best = ladder.replace_asks(asks)
                if best is None:
                    best = _extract_best_ask_from_levels(asks)
                if best is not None:
                    best_quotes[asset_id] = best

        return best_quotes

    def reset_local_books(self) -> None:
        self._books.clear()

    def _handle_ws_payload(self, payload: Any, now_ts: float, on_tick: TickCallback) -> None:
        if isinstance(payload, list):
            for item in payload:
                self._handle_ws_payload(item, now_ts, on_tick)
            return
        if not isinstance(payload, dict):
            return

        event_type = payload.get("event_type") or payload.get("type")

        if event_type == "book":
            asset_id = str(payload.get("asset_id") or "")
            if not asset_id:
                return
            self._cache_book_constraints(asset_id, payload)
            asks = payload.get("asks") or []
            ladder = self._books.setdefault(asset_id, _LocalTokenBook())
            best = ladder.replace_asks(asks)
            if best is not None:
                on_tick(asset_id, best[0], best[1], now_ts)
            else:
                on_tick(asset_id, 0.0, 0.0, now_ts)

        elif event_type == "price_change":
            changes = payload.get("price_changes") or payload.get("changes") or []
            for ch in changes:
                if not isinstance(ch, dict):
                    continue
                asset_id = str(ch.get("asset_id") or payload.get("asset_id") or "")
                side = str(ch.get("side") or "").upper()
                if not asset_id or side not in {"SELL", "ASK"}:
                    continue
                try:
                    price = float(ch["price"])
                    size = float(ch["size"])
                except (KeyError, TypeError, ValueError):
                    continue
                ladder = self._books.setdefault(asset_id, _LocalTokenBook())
                best = ladder.apply_ask_delta(price, size)
                if best is not None:
                    on_tick(asset_id, best[0], best[1], now_ts)
                else:
                    on_tick(asset_id, 0.0, 0.0, now_ts)

        elif event_type == "best_bid_ask":
            asset_id = str(payload.get("asset_id") or "")
            if not asset_id:
                return
            try:
                best_ask = float(payload.get("best_ask") or 0.0)
                best_size = float(payload.get("best_ask_size") or 0.0)
            except (TypeError, ValueError):
                return
            if 0.0 < best_ask < 1.0 and best_size > 0.0:
                ladder = self._books.setdefault(asset_id, _LocalTokenBook())
                ladder.asks[best_ask] = best_size
                ladder.best_price = best_ask
                ladder.best_size = best_size
                on_tick(asset_id, best_ask, best_size, now_ts)

    async def _run_ws_shard(
        self,
        shard_idx: int,
        get_shard_tokens: Callable[[], list[str]],
        on_tick: TickCallback,
        on_disconnect: Callable[[], None],
        on_resync: ResyncCallback,
        *,
        heartbeat_timeout_sec: float = 15.0,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Persistent WebSocket worker for a single ``<= 400``-asset shard with hot subscribe/unsubscribe."""
        backoff = 1.0
        while not (stop_event and stop_event.is_set()):
            shard_tokens = list(dict.fromkeys(tid for tid in get_shard_tokens() if tid))
            if not shard_tokens:
                await asyncio.sleep(1.0)
                continue

            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=None,
                    close_timeout=5.0,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    self.ws_sockets_open += 1
                    logger.info("Polymarket WS shard #%d connected; resyncing %d tokens", shard_idx, len(shard_tokens))
                    await on_resync(shard_tokens)

                    sub_msg = orjson.dumps(
                        {
                            "assets_ids": shard_tokens,
                            "type": "market",
                            "custom_feature_enabled": True,
                        }
                    ).decode("utf-8")
                    await ws.send(sub_msg)
                    backoff = 1.0
                    subscribed = set(shard_tokens)

                    async def _heartbeat_loop() -> None:
                        while True:
                            await asyncio.sleep(POLY_HEARTBEAT_INTERVAL_SEC)
                            await ws.send("PING")

                    hb_task = asyncio.create_task(_heartbeat_loop())
                    try:
                        while not (stop_event and stop_event.is_set()):
                            raw = await asyncio.wait_for(ws.recv(), timeout=heartbeat_timeout_sec)
                            now_ts = time.time()
                            if not raw or raw in {"PONG", "PING", "{}"}:
                                continue
                            try:
                                parsed = orjson.loads(raw)
                            except orjson.JSONDecodeError:
                                continue
                            self._handle_ws_payload(parsed, now_ts, on_tick)

                            current_ids = set(get_shard_tokens())
                            new_ids = sorted(current_ids - subscribed)
                            removed_ids = sorted(subscribed - current_ids)
                            if new_ids:
                                await on_resync(new_ids)
                                await ws.send(
                                    orjson.dumps({"operation": "subscribe", "assets_ids": new_ids}).decode("utf-8")
                                )
                                subscribed.update(new_ids)
                            if removed_ids:
                                await ws.send(
                                    orjson.dumps({"operation": "unsubscribe", "assets_ids": removed_ids}).decode("utf-8")
                                )
                                subscribed.difference_update(removed_ids)
                    finally:
                        self.ws_sockets_open = max(0, self.ws_sockets_open - 1)
                        hb_task.cancel()
                        await asyncio.gather(hb_task, return_exceptions=True)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Polymarket WS shard #%d disconnected (%s: %s); wiping shard books and backing off %.1fs",
                    shard_idx,
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                for tid in shard_tokens:
                    self._books.pop(tid, None)
                on_disconnect()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    async def stream_orderbooks(
        self,
        get_token_ids: Callable[[], list[str]],
        on_tick: TickCallback,
        on_disconnect: Callable[[], None],
        on_resync: ResyncCallback,
        *,
        heartbeat_timeout_sec: float = 15.0,
        max_assets_per_socket: int = POLY_WS_MAX_ASSETS_PER_SOCKET,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Manage sharded Polymarket WebSocket connections (<= 400 assets/socket) with hot-reload."""
        self.reset_local_books()
        shard_assignments: dict[int, list[str]] = {}
        shard_tasks: dict[int, asyncio.Task[None]] = {}
        assigned_set: set[str] = set()

        def _sync_shards() -> None:
            current_unique = list(dict.fromkeys(tid for tid in get_token_ids() if tid))
            current_set = set(current_unique)
            # Prune expired/removed tokens from existing shard assignments
            for s_idx, lst in list(shard_assignments.items()):
                kept = [tid for tid in lst if tid in current_set]
                shard_assignments[s_idx] = kept
            assigned_set.intersection_update(current_set)

            # Assign newly discovered tokens into underfilled shards or create new shards
            new_tokens = [tid for tid in current_unique if tid not in assigned_set]
            for tid in new_tokens:
                placed = False
                for s_idx in sorted(shard_assignments):
                    if len(shard_assignments[s_idx]) < max_assets_per_socket:
                        shard_assignments[s_idx].append(tid)
                        assigned_set.add(tid)
                        placed = True
                        break
                if not placed:
                    next_idx = (max(shard_assignments) + 1) if shard_assignments else 0
                    shard_assignments[next_idx] = [tid]
                    assigned_set.add(tid)

            for s_idx, lst in list(shard_assignments.items()):
                if lst and s_idx not in shard_tasks:
                    shard_tasks[s_idx] = asyncio.create_task(
                        self._run_ws_shard(
                            s_idx,
                            lambda idx=s_idx: shard_assignments.get(idx, []),
                            on_tick,
                            on_disconnect,
                            on_resync,
                            heartbeat_timeout_sec=heartbeat_timeout_sec,
                            stop_event=stop_event,
                        ),
                        name=f"poly_ws_shard_{s_idx}",
                    )

        try:
            while not (stop_event and stop_event.is_set()):
                _sync_shards()
                # Also surface any unexpected shard task failure cleanly
                for s_idx, t in list(shard_tasks.items()):
                    if t.done():
                        shard_tasks.pop(s_idx, None)
                if stop_event is not None:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=2.0)
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(2.0)
        finally:
            for t in shard_tasks.values():
                t.cancel()
            if shard_tasks:
                await asyncio.gather(*shard_tasks.values(), return_exceptions=True)
            self.ws_sockets_open = 0
