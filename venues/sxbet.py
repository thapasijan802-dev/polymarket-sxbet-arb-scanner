"""SX Bet REST market discovery, orderbook-v3 snapshot, and Centrifugo WebSocket client."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import random
import time
from typing import Any

import httpx
import orjson
import websockets

from math_engine import sx_maker_level_to_taker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SXBetMarket:
    """Normalized pre-match SX Bet market candidate."""

    event_id: str
    market_hash: str
    market_type: int
    sport_label: str
    league_label: str
    team_one_name: str
    team_two_name: str
    outcome_one_name: str
    outcome_two_name: str
    outcome_void_name: str
    line: float | None
    kickoff_ts: float
    group1: str = ""


def _parse_sx_gametime(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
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
    return None


def extract_sx_taker_best_sides(book_payload: dict[str, Any]) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Convert raw SX Bet maker-frame orderbook into best taker quotes for Outcome 1 & Outcome 2.

    CRITICAL SX Bet Frame Rule:
    - Maker orders resting in ``outcomeOne`` are backing Outcome 1, so a TAKER matching
      them is betting on Outcome 2 (``sx_side = 2``).
    - Maker orders resting in ``outcomeTwo`` are backing Outcome 2, so a TAKER matching
      them is betting on Outcome 1 (``sx_side = 1``).

    Returns ``(best_for_taker_side_1, best_for_taker_side_2)``, where each entry is
    ``(taker_decimal_odds, max_taker_stake_usd)`` or ``None``.
    """

    def _best_taker_from_maker_levels(levels: list[dict[str, Any]]) -> tuple[float, float] | None:
        best_odds = 0.0
        best_stake = 0.0
        for lvl in levels:
            if not isinstance(lvl, dict):
                continue
            raw_odds = lvl.get("percentageOdds")
            raw_size = lvl.get("size")
            if raw_odds is None or raw_size is None:
                continue
            try:
                converted = sx_maker_level_to_taker(raw_odds, raw_size)
            except (TypeError, ValueError):
                continue
            if converted is None:
                continue
            odds, stake_usd = converted
            if odds > best_odds:
                best_odds = odds
                best_stake = stake_usd
        return (best_odds, best_stake) if best_odds > 1.0 and best_stake > 0.0 else None

    maker_on_one = book_payload.get("outcomeOne") or []
    maker_on_two = book_payload.get("outcomeTwo") or []

    # Taker betting Outcome 1 matches makers on Outcome 2; taker betting Outcome 2 matches makers on Outcome 1.
    taker_side_1 = _best_taker_from_maker_levels(maker_on_two)
    taker_side_2 = _best_taker_from_maker_levels(maker_on_one)
    return taker_side_1, taker_side_2


_SNAPSHOT_RETRIES = 2
_RETRYABLE_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.ConnectError,
    httpx.ConnectTimeout,  # NOT a ConnectError subclass: previously never retried (~3 failures/min on EC2)
    httpx.WriteTimeout,
    httpx.ReadTimeout,
    httpx.PoolTimeout,
)
# Client-wide cap on in-flight snapshot GETs across ALL callers (periodic sweep, hot tier, WS resync, multi-venue
# engine). Per-call semaphores multiplied (16 x callers) and exceeded the keep-alive pool, forcing a fresh TCP+TLS
# handshake per burst request -> ConnectTimeout. Pool below is sized to this cap so connections are reused.
SNAPSHOT_GLOBAL_CONCURRENCY = 20
POOL_RECYCLE_FAILURES = 20
try:  # h2 may surface ConnectionTerminated raw if a caller injects an HTTP/2 client
    from h2.exceptions import ProtocolError as _H2ProtocolError

    _RETRYABLE_TRANSPORT_ERRORS += (_H2ProtocolError,)
except ImportError:  # pragma: no cover
    pass

# (market_hash, sx_side, taker_decimal_odds, taker_size_usd, now_ts)
SXTickCallback = Callable[[str, int, float, float, float], None]
SXResyncCallback = Callable[[list[str]], Awaitable[None]]


class SXBetClient:
    """Async SX Bet REST + Centrifugo WebSocket client."""

    def __init__(
        self,
        api_url: str = "https://api.sx.bet",
        ws_url: str = "wss://realtime.sx.bet/connection/websocket",
        api_key: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.ws_url = ws_url
        self.api_key = api_key
        self._owns_client = http_client is None
        headers = {"x-sx-api-key": api_key} if api_key else {}
        # HTTP/1.1 on purpose: SX Bet sends HTTP/2 GOAWAY (last_stream_id=19999) after ~10k streams per
        # connection, which killed every in-flight snapshot multiplexed on it (ConnectionTerminated bursts).
        # General client: catalog sweeps (~30 paginated sport queries per discovery), leagues, realtime token.
        self.http = http_client or httpx.AsyncClient(
            http2=False,
            headers=headers,
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8, keepalive_expiry=15.0),
        )
        # Dedicated orderbook-snapshot client: its own warm keep-alive pool sized to the global cap, so a catalog
        # burst can never starve quote refreshes (that contention stretched the full sweep from ~40s to 282s).
        self._snap_headers = headers
        self._snap_http = http_client or self._make_snap_client()
        self._snap_failures: list[float] = []
        self._last_recycle_ts = 0.0
        self.pool_recycles = 0
        self._snap_sem = asyncio.Semaphore(SNAPSHOT_GLOBAL_CONCURRENCY)
        self.snapshot_retries = 0
        self._versions: dict[str, str] = {}
        # Global REST backoff after SX Bet returns 429 (shared by all snapshot callers)
        self.rate_limited_until: float = 0.0
        self.rate_limit_hits: int = 0
        self.active_leagues: list[dict[str, Any]] = []
        self.active_sports_count: int = 0
        self.active_leagues_count: int = 0

    def _make_snap_client(self) -> httpx.AsyncClient:
        # Short keep-alive: SX closes idle sockets server-side; long expiry left them in CLOSE-WAIT inside the pool.
        return httpx.AsyncClient(
            http2=False,
            headers=self._snap_headers,
            timeout=httpx.Timeout(10.0, connect=5.0, pool=10.0),
            limits=httpx.Limits(
                max_connections=SNAPSHOT_GLOBAL_CONCURRENCY + 4,
                max_keepalive_connections=SNAPSHOT_GLOBAL_CONCURRENCY,
                keepalive_expiry=15.0,
            ),
        )

    def _note_pool_failure(self) -> None:
        """Rebuild the snapshot pool when PoolTimeout/ConnectTimeout spike (dead sockets wedged in the pool)."""
        now = time.time()
        self._snap_failures = [t for t in self._snap_failures if now - t < 60.0]
        self._snap_failures.append(now)
        if not self._owns_client or len(self._snap_failures) < POOL_RECYCLE_FAILURES or now - self._last_recycle_ts < 60.0:
            return
        old = self._snap_http
        self._snap_http = self._make_snap_client()
        self._last_recycle_ts = now
        self._snap_failures.clear()
        self.pool_recycles += 1
        logger.warning("SX snapshot pool recycled (#%d) after %d pool/connect timeouts in 60s", self.pool_recycles, POOL_RECYCLE_FAILURES)

        async def _close_old() -> None:
            try:
                await old.aclose()
            except Exception:
                pass

        try:
            asyncio.get_running_loop().create_task(_close_old())
        except RuntimeError:
            pass

    async def close(self) -> None:
        if self._owns_client:
            await self.http.aclose()
            await self._snap_http.aclose()

    def _headers(self) -> dict[str, str]:
        return {"x-sx-api-key": self.api_key} if self.api_key else {}

    async def _fetch_sport_pages(
        self,
        *,
        sport_id: int | None,
        now_ts: float,
        max_pages: int,
        post_kickoff_track_sec: float = 14400.0,
    ) -> list[SXBetMarket]:
        """Paginate active pre-match SX Bet markets for a single ``sportId`` (or all if None)."""
        markets: list[SXBetMarket] = []
        next_key: str | None = None

        for _ in range(max_pages):
            params: dict[str, Any] = {}
            if sport_id is not None:
                params["sportIds"] = str(sport_id)
            if next_key:
                params["paginationKey"] = next_key

            resp = await self.http.get(
                f"{self.api_url}/markets/active",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            body = orjson.loads(resp.content)
            data = body.get("data") if isinstance(body, dict) else {}
            if not isinstance(data, dict):
                break

            raw_markets = data.get("markets") or []
            for m in raw_markets:
                if not isinstance(m, dict):
                    continue
                status = str(m.get("status") or "ACTIVE").upper()
                if status not in {"ACTIVE", ""}:
                    continue

                kickoff = _parse_sx_gametime(m.get("gameTime"))
                if kickoff is None or (now_ts - kickoff) > post_kickoff_track_sec:
                    continue

                market_hash = str(m.get("marketHash") or "").strip()
                outcome_one = str(m.get("outcomeOneName") or "").strip()
                outcome_two = str(m.get("outcomeTwoName") or "").strip()
                if not market_hash or not outcome_one or not outcome_two:
                    continue

                raw_line = m.get("line")
                line_val: float | None = None
                if raw_line is not None and raw_line != "":
                    try:
                        line_val = float(raw_line)
                    except (TypeError, ValueError):
                        line_val = None
                    if line_val is not None and not math.isfinite(line_val):
                        line_val = None

                markets.append(
                    SXBetMarket(
                        event_id=str(m.get("sportXeventId") or m.get("eventId") or ""),
                        market_hash=market_hash,
                        market_type=int(m.get("type") or 0),
                        sport_label=str(m.get("sportLabel") or "").strip(),
                        league_label=str(m.get("leagueLabel") or "").strip(),
                        team_one_name=str(m.get("teamOneName") or "").strip(),
                        team_two_name=str(m.get("teamTwoName") or "").strip(),
                        outcome_one_name=outcome_one,
                        outcome_two_name=outcome_two,
                        outcome_void_name=str(m.get("outcomeVoidName") or "").strip(),
                        line=line_val,
                        kickoff_ts=kickoff,
                        group1=str(m.get("group1") or "").strip(),
                    )
                )

            next_key = data.get("nextKey")
            if not next_key or not raw_markets:
                break

        return markets

    async def fetch_active_leagues(self) -> list[dict[str, Any]]:
        """Fetch all active SX Bet sports & leagues from ``/leagues/active``."""
        try:
            resp = await self.http.get(f"{self.api_url}/leagues/active", headers=self._headers())
            if resp.status_code != 200:
                return self.active_leagues
            body = orjson.loads(resp.content)
            leagues = body.get("data") if isinstance(body, dict) else []
            if isinstance(leagues, list):
                self.active_leagues = [lg for lg in leagues if isinstance(lg, dict)]
                self.active_leagues_count = len(self.active_leagues)
                sport_ids = {int(lg["sportId"]) for lg in self.active_leagues if lg.get("sportId") is not None}
                self.active_sports_count = len(sport_ids)
        except Exception as exc:
            logger.debug("SX Bet /leagues/active fetch skipped: %s", exc)
        return self.active_leagues

    async def fetch_active_prematch_markets(
        self,
        *,
        now_ts: float | None = None,
        max_pages: int = 250,
        post_kickoff_track_sec: float = 14400.0,
    ) -> list[SXBetMarket]:
        """Concurrently fetch active pre-match & in-play SX Bet markets across all active leagues/sports."""
        now = now_ts if now_ts is not None else time.time()
        leagues = await self.fetch_active_leagues()
        known_sids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 20, 21, 22, 26, 28, 30}
        for lg in leagues:
            if lg.get("sportId") is not None:
                try:
                    known_sids.add(int(lg["sportId"]))
                except (TypeError, ValueError):
                    pass
        sport_ids = tuple(sorted(known_sids))
        per_sport_cap = max(25, min(120, max_pages))
        batches = await asyncio.gather(
            *(
                self._fetch_sport_pages(
                    sport_id=sid,
                    now_ts=now,
                    max_pages=per_sport_cap,
                    post_kickoff_track_sec=post_kickoff_track_sec,
                )
                for sid in sport_ids
            ),
            return_exceptions=True,
        )
        dedup: dict[str, SXBetMarket] = {}
        ok_count = 0
        for batch in batches:
            if isinstance(batch, list):
                ok_count += 1
                for m in batch:
                    dedup[m.market_hash] = m
        if ok_count == 0:
            # Fallback to single un-filtered stream if sportIds filter failed
            return await self._fetch_sport_pages(
                sport_id=None,
                now_ts=now,
                max_pages=max_pages,
                post_kickoff_track_sec=post_kickoff_track_sec,
            )
        return list(dedup.values())

    async def fetch_orderbook_snapshot(
        self, market_hash: str
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None, str]:
        """Fetch raw maker-frame orderbook snapshot for one marketHash via ``/orderbook-v3/snapshot/market``."""
        if time.time() < self.rate_limited_until:
            raise RuntimeError("SX Bet REST backoff active (429)")
        resp: httpx.Response | None = None
        for attempt in range(_SNAPSHOT_RETRIES + 1):
            try:
                async with self._snap_sem:
                    resp = await self._snap_http.get(
                        f"{self.api_url}/orderbook-v3/snapshot/market",
                        params={"marketHash": market_hash},
                        headers=self._headers(),
                    )
                break
            except _RETRYABLE_TRANSPORT_ERRORS:
                # Idempotent GET: dropped/reset connection or connect timeout -> jittered retry on a fresh connection.
                if attempt >= _SNAPSHOT_RETRIES:
                    raise
                self.snapshot_retries += 1
                await asyncio.sleep(0.05 * (attempt + 1) + random.uniform(0.0, 0.1))
        assert resp is not None
        if resp.status_code == 429:
            self.rate_limit_hits += 1
            retry_after = resp.headers.get("retry-after")
            try:
                wait = float(retry_after) if retry_after else 0.0
            except ValueError:
                wait = 0.0
            wait = max(wait, min(120.0, 15.0 * (2 ** min(self.rate_limit_hits - 1, 3))))
            if time.time() + wait > self.rate_limited_until:
                self.rate_limited_until = time.time() + wait
                logger.warning("SX Bet 429 Too Many Requests: pausing REST snapshots for %.0fs", wait)
            raise RuntimeError("SX Bet 429 Too Many Requests")
        resp.raise_for_status()
        self.rate_limit_hits = 0
        body = orjson.loads(resp.content)
        data = body.get("data") if isinstance(body, dict) and "data" in body else body
        if not isinstance(data, dict):
            return None, None, ""
        version = str(data.get("version") or "")
        if version:
            self._versions[market_hash] = version
        side1, side2 = extract_sx_taker_best_sides(data)
        return side1, side2, version

    async def fetch_orderbooks_snapshots(
        self, market_hashes: list[str], *, concurrency: int = 16
    ) -> dict[str, tuple[tuple[float, float] | None, tuple[float, float] | None]]:
        """Concurrently fetch REST snapshots for all matched marketHashes (skipped while 429 backoff is active)."""
        if time.time() < self.rate_limited_until:
            return {}
        unique_hashes = list(dict.fromkeys(h for h in market_hashes if h))
        sem = asyncio.Semaphore(concurrency)
        results: dict[str, tuple[tuple[float, float] | None, tuple[float, float] | None]] = {}

        async def _one(mh: str) -> None:
            async with sem:
                if time.time() < self.rate_limited_until:
                    return
                try:
                    s1, s2, _ = await self.fetch_orderbook_snapshot(mh)
                    results[mh] = (s1, s2)
                except Exception as exc:
                    if isinstance(exc, (httpx.PoolTimeout, httpx.ConnectTimeout)):
                        self._note_pool_failure()
                    if "429" not in str(exc):
                        logger.warning("SX Bet snapshot failed for %s: %s: %s", mh, type(exc).__name__, exc)

        await asyncio.gather(*(_one(mh) for mh in unique_hashes))
        return results

    async def _fetch_realtime_token(self) -> str:
        if not self.api_key:
            return ""
        resp = await self.http.get(
            f"{self.api_url}/user/realtime-token-v3/api-key",
            headers=self._headers(),
        )
        resp.raise_for_status()
        body = orjson.loads(resp.content)
        if not isinstance(body, dict):
            return ""
        data = body.get("data")
        if isinstance(data, dict) and data.get("token"):
            return str(data["token"])
        if isinstance(data, str) and data:
            return data
        return str(body.get("token") or "")

    async def poll_orderbooks_rest(
        self,
        get_market_hashes: Callable[[], list[str]],
        on_tick: SXTickCallback,
        on_disconnect: Callable[[], None],
        on_resync: SXResyncCallback,
        *,
        poll_interval_sec: float = 2.0,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Fallback 2-second REST snapshot polling loop when ``SX_API_KEY`` is absent."""
        logger.warning(
            "SX_API_KEY is not set; SX Bet V3 Centrifugo WebSocket requires a realtime token. "
            "Add a free V3 key from sx.bet -> Account -> Overview to .env (SX_API_KEY=...). "
            "Falling back to %.1fs REST snapshot polling on /orderbook-v3/snapshot/market.",
            poll_interval_sec,
        )
        backoff = 1.0
        initialized = False

        while not (stop_event and stop_event.is_set()):
            market_hashes = list(dict.fromkeys(h for h in get_market_hashes() if h))
            if not market_hashes:
                initialized = False
                await asyncio.sleep(poll_interval_sec)
                continue

            try:
                if not initialized:
                    await on_resync(market_hashes)
                    initialized = True
                else:
                    snapshots = await self.fetch_orderbooks_snapshots(market_hashes)
                    now_ts = time.time()
                    for mh, (side1, side2) in snapshots.items():
                        if side1 is not None:
                            on_tick(mh, 1, side1[0], side1[1], now_ts)
                        else:
                            on_tick(mh, 1, 0.0, 0.0, now_ts)
                        if side2 is not None:
                            on_tick(mh, 2, side2[0], side2[1], now_ts)
                        else:
                            on_tick(mh, 2, 0.0, 0.0, now_ts)
                backoff = 1.0
                await asyncio.sleep(poll_interval_sec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("SX Bet REST poll error (%s); wiping quotes and backing off %.1fs", exc, backoff)
                initialized = False
                on_disconnect()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    def reset_versions(self) -> None:
        self._versions.clear()

    def _is_newer_version(self, market_hash: str, version: str) -> bool:
        if not version:
            return True
        prev = self._versions.get(market_hash)
        if not prev:
            self._versions[market_hash] = version
            return True
        # SX Bet versions are zero-padded monotonic strings; compare int if same/numeric, else lexical
        if version.isdigit() and prev.isdigit():
            if int(version) <= int(prev):
                return False
        elif version <= prev:
            return False
        self._versions[market_hash] = version
        return True

    def _handle_centrifugo_pub(self, channel: str, data: dict[str, Any], now_ts: float, on_tick: SXTickCallback) -> None:
        if not channel.startswith("orderbook_v3:"):
            return
        market_hash = str(data.get("marketHash") or channel.split(":", 1)[1])
        version = str(data.get("version") or "")
        if not self._is_newer_version(market_hash, version):
            return

        side1, side2 = extract_sx_taker_best_sides(data)
        if side1 is not None:
            on_tick(market_hash, 1, side1[0], side1[1], now_ts)
        else:
            on_tick(market_hash, 1, 0.0, 0.0, now_ts)

        if side2 is not None:
            on_tick(market_hash, 2, side2[0], side2[1], now_ts)
        else:
            on_tick(market_hash, 2, 0.0, 0.0, now_ts)

    async def stream_orderbooks(
        self,
        get_market_hashes: Callable[[], list[str]],
        on_tick: SXTickCallback,
        on_disconnect: Callable[[], None],
        on_resync: SXResyncCallback,
        *,
        heartbeat_timeout_sec: float = 15.0,
        poll_interval_sec: float = 2.0,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Stream SX Bet V3 Centrifugo WebSocket if ``SX_API_KEY`` is set, else poll REST every 2s."""
        if not self.api_key:
            await self.poll_orderbooks_rest(
                get_market_hashes=get_market_hashes,
                on_tick=on_tick,
                on_disconnect=on_disconnect,
                on_resync=on_resync,
                poll_interval_sec=poll_interval_sec,
                stop_event=stop_event,
            )
            return

        backoff = 1.0
        while not (stop_event and stop_event.is_set()):
            market_hashes = list(dict.fromkeys(h for h in get_market_hashes() if h))
            if not market_hashes:
                await asyncio.sleep(2.0)
                continue

            try:
                # Resync REST snapshots BEFORE opening Centrifugo WS so slow snapshot fetches
                # never trigger Centrifugo close 3502 (registered stale) before `connect` handshake.
                self.reset_versions()
                await on_resync(market_hashes)
                token = await self._fetch_realtime_token()
                if not token:
                    raise RuntimeError("SX Bet realtime-token-v3 returned empty token")
                async with websockets.connect(
                    self.ws_url,
                    additional_headers=self._headers(),
                    ping_interval=None,
                    close_timeout=5.0,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    logger.info("SX Bet Centrifugo WS connected; subscribing to %d markets", len(market_hashes))

                    cmd_id = 1
                    connect_payload: dict[str, Any] = {"id": cmd_id, "connect": {"token": token}}
                    await ws.send(orjson.dumps(connect_payload).decode("utf-8"))
                    connect_reply = await asyncio.wait_for(ws.recv(), timeout=10.0)
                    logger.debug("SX Bet Centrifugo connect reply: %s", connect_reply)

                    sub_id_to_channel: dict[int, str] = {}
                    # Batch subscribe commands in newline-delimited frames so Centrifugo processes fast
                    batch_lines: list[str] = []
                    for mh in market_hashes:
                        cmd_id += 1
                        channel = f"orderbook_v3:{mh}"
                        sub_id_to_channel[cmd_id] = channel
                        batch_lines.append(orjson.dumps({"id": cmd_id, "subscribe": {"channel": channel}}).decode("utf-8"))
                        if len(batch_lines) >= 100:
                            await ws.send("\n".join(batch_lines))
                            batch_lines.clear()
                    if batch_lines:
                        await ws.send("\n".join(batch_lines))

                    backoff = 1.0
                    subscribed = set(market_hashes)

                    recv_timeout = max(heartbeat_timeout_sec, 35.0)
                    while not (stop_event and stop_event.is_set()):
                        raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                        now_ts = time.time()
                        # Centrifugo can batch multiple newline-separated JSON frames
                        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                        for line in text.splitlines():
                            stripped = line.strip()
                            if not stripped:
                                continue
                            if stripped == "{}":
                                # Centrifugo server ping -> echo empty JSON pong
                                await ws.send("{}")
                                continue
                            try:
                                msg = orjson.loads(stripped)
                            except orjson.JSONDecodeError:
                                continue
                            if not isinstance(msg, dict):
                                continue
                            # Handle Centrifugo subscribe reply with recovered publications
                            sub_reply = msg.get("subscribe")
                            reply_id = msg.get("id")
                            if isinstance(sub_reply, dict) and isinstance(reply_id, int):
                                ch = sub_id_to_channel.get(reply_id, "")
                                for pub_item in sub_reply.get("publications") or []:
                                    if isinstance(pub_item, dict) and isinstance(pub_item.get("data"), dict):
                                        self._handle_centrifugo_pub(ch, pub_item["data"], now_ts, on_tick)
                                continue
                            # Server-initiated push
                            push = msg.get("push") or msg
                            channel = push.get("channel")
                            pub = push.get("pub")
                            if channel and isinstance(pub, dict) and isinstance(pub.get("data"), dict):
                                self._handle_centrifugo_pub(str(channel), pub["data"], now_ts, on_tick)

                        # Subscribe dynamically if matcher discovered new pairs & unsubscribe expired ones
                        current_hashes = set(get_market_hashes())
                        new_hashes = sorted(current_hashes - subscribed)
                        removed_hashes = sorted(subscribed - current_hashes)
                        if new_hashes:
                            asyncio.create_task(on_resync(new_hashes))
                            batch_new: list[str] = []
                            for mh in new_hashes:
                                cmd_id += 1
                                channel = f"orderbook_v3:{mh}"
                                sub_id_to_channel[cmd_id] = channel
                                batch_new.append(
                                    orjson.dumps({"id": cmd_id, "subscribe": {"channel": channel}}).decode("utf-8")
                                )
                                if len(batch_new) >= 100:
                                    await ws.send("\n".join(batch_new))
                                    batch_new.clear()
                            if batch_new:
                                await ws.send("\n".join(batch_new))
                            subscribed.update(new_hashes)
                        if removed_hashes:
                            batch_unsub: list[str] = []
                            for mh in removed_hashes:
                                cmd_id += 1
                                channel = f"orderbook_v3:{mh}"
                                batch_unsub.append(
                                    orjson.dumps({"id": cmd_id, "unsubscribe": {"channel": channel}}).decode("utf-8")
                                )
                                if len(batch_unsub) >= 100:
                                    await ws.send("\n".join(batch_unsub))
                                    batch_unsub.clear()
                            if batch_unsub:
                                await ws.send("\n".join(batch_unsub))
                            subscribed.difference_update(removed_hashes)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "SX Bet WS disconnected (%s: %s); quotes kept in 20s grace, reconnecting in %.1fs",
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                self.reset_versions()
                on_disconnect()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)
