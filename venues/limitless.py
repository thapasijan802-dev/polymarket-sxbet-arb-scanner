"""Limitless Exchange adapter (venue #4) — public REST markets/orderbooks, dry-run only.

Verified live against ``https://api.limitless.exchange`` (2026-12-03):
- ``GET /markets/active?page=N&limit<=25`` lists markets; sports carry property ``domain=sport`` and
  ``sport-type`` (basketball / nfl / tennis / football ...). ``metadata`` is a Python-literal string with
  ``homeTeam`` / ``awayTeam`` / ``startMatchTimestampInUTC`` / ``outcomeLabels``.
- ``marketType == "single"`` + ``tokens.yes/no`` = 2-way moneyline; YES pays ``outcomeLabels['0']`` (home).
- ``marketType == "group"`` with ``metadata.marketType == "match_winner"`` = soccer 1X2: one YES/NO
  sub-market per leg (home / away / Draw), settled on 90 min + stoppage (REGULATION).
- ``GET /markets/{slug}/orderbook`` returns the YES-token book; ``size`` is raw 6-decimal USDC share units.
  Buying NO at ``1 - best_bid`` consumes YES bids.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import logging
import os
import re
from datetime import datetime, timezone
import time
from typing import Any

import httpx
import orjson

from math_engine import LIMITLESS_FALLBACK_FEE_RATE, limitless_cost, limitless_cost_for_module
from venues.base import CanonicalVenueMarket, QuoteMap, VenueAdapter, VenueQuote

logger = logging.getLogger(__name__)

LIMITLESS_SIZE_SCALE = 1e6
_PAGE_LIMIT = 25
_MAX_PAGES = 40
_INCREMENTAL_PAGES = 4

_SPORT_MAP = {
    "basketball": "basketball",
    "nba": "basketball",
    "nfl": "american_football",
    "american-football": "american_football",
    "tennis": "tennis",
    "football": "soccer",
    "soccer": "soccer",
    "hockey": "hockey",
    "nhl": "hockey",
    "baseball": "baseball",
    "mlb": "baseball",
    "mma": "mma",
    "ufc": "mma",
    "esports": "esports",
}
# Sports whose 2-way moneyline can tie; Limitless resolves a tie 50-50 ("HALF")
_TIE_POSSIBLE = frozenset({"american_football", "soccer"})
_HTML_RE = re.compile(r"<[^>]+>")


def parse_limitless_metadata(raw: Any) -> dict[str, Any]:
    """``metadata`` arrives as a Python-literal string (single quotes, True/False); parse it safely."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        val = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        try:
            val = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return {}
    return val if isinstance(val, dict) else {}


def _props(m: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in m.get("properties") or []:
        if isinstance(p, dict) and p.get("propertyKeySlug"):
            out[str(p["propertyKeySlug"])] = [str(v) for v in (p.get("value") or [])]
    return out


def limitless_book_best(book: dict[str, Any]) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return ``(best_yes_ask, best_yes_bid)`` as ``(price, shares)`` from a raw YES-token orderbook.

    ``size`` is raw 6-decimal units -> shares = size / 1e6. Asks are sorted low->high (best = lowest),
    bids high->low (best = highest) regardless of the order the API returns them in.
    """

    def _levels(raw: Any) -> list[tuple[float, float]]:
        lv: list[tuple[float, float]] = []
        for x in raw or []:
            if not isinstance(x, dict):
                continue
            try:
                px = float(x.get("price"))
                sz = float(x.get("size")) / LIMITLESS_SIZE_SCALE
            except (TypeError, ValueError):
                continue
            if 0.0 < px < 1.0 and sz > 0.0:
                lv.append((px, sz))
        return lv

    asks = sorted(_levels(book.get("asks")), key=lambda t: t[0])
    bids = sorted(_levels(book.get("bids")), key=lambda t: t[0], reverse=True)
    return (asks[0] if asks else None), (bids[0] if bids else None)


class LimitlessAdapter(VenueAdapter):
    venue_id = "limitless"
    supports_live_execution = False

    def __init__(
        self,
        api_url: str = "https://api.limitless.exchange",
        *,
        http_client: httpx.AsyncClient | None = None,
        fee_rate: float | None = None,
        concurrency: int = 6,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self._owns = http_client is None
        self.http = http_client or httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_connections=12, max_keepalive_connections=6, keepalive_expiry=30.0),
            headers={"User-Agent": "arb-scanner/1.0"},
        )
        env_rate = os.getenv("LIMITLESS_TAKER_FEE_RATE")
        self.fee_rate = fee_rate if fee_rate is not None else (float(env_rate) if env_rate else LIMITLESS_FALLBACK_FEE_RATE)
        self._api_key = os.getenv("LIMITLESS_API_KEY", "").strip()
        self._api_secret = os.getenv("LIMITLESS_API_SECRET", "").strip()
        self._fee_bps_cache: dict[str, float] = {}
        self._fee_retry_after = 0.0
        self._sem = asyncio.Semaphore(concurrency)
        self.backoff_until = 0.0
        self.rate_limit_hits = 0
        self.stats: dict[str, Any] = {"markets": 0, "quotes": 0, "errors": 0, "fee_source": "fallback_curve"}

    # ---------- fees ----------
    def taker_fee_fn(
        self,
        raw_price: float,
        *,
        price_kind: str = "prob",
        fee_bps: float | None = None,
        fee_module_type: str | None = "COLLATERAL",
    ) -> float:
        return limitless_cost_for_module(raw_price, fee_module_type, curve_rate=self.fee_rate, fee_bps=fee_bps)[0]

    def _hmac_headers(self, method: str, path_with_query: str, body: str = "", *, decode_secret: bool = True) -> dict[str, str]:
        """``lmts-*`` HMAC headers: sign ts, METHOD, path?query and body joined by newlines, with the base64-decoded secret."""
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        msg = "\n".join([ts, method.upper(), path_with_query, body]).encode()
        try:
            key = base64.b64decode(self._api_secret, validate=True) if decode_secret else self._api_secret.encode()
        except Exception:
            key = self._api_secret.encode()
        sig = base64.b64encode(hmac.new(key, msg, hashlib.sha256).digest()).decode()
        return {"lmts-api-key": self._api_key, "lmts-timestamp": ts, "lmts-signature": sig}

    async def _venue_fee_bps(self, slug: str, price: float) -> float | None:
        """Authenticated ``/orders/estimate-fees`` effectiveFeeBps (only when keys exist); None -> fallback curve.

        Cached per market slug; a failed lookup is not retried for 10 minutes so auth problems never add latency.
        """
        if not (self._api_key and self._api_secret):
            return None
        if slug in self._fee_bps_cache:
            return self._fee_bps_cache[slug]
        if time.time() < self._fee_retry_after:
            return None
        # BUY (side=0), $10 collateral budget in 6-decimal base units, price as string
        path = f"/orders/estimate-fees?marketSlug={slug}&side=0&amount=10000000&price={price:.3f}"
        try:
            r = await self.http.get(f"{self.api_url}{path}", headers=self._hmac_headers("GET", path))
            if r.status_code != 200:
                self.stats["fee_error"] = f"HTTP {r.status_code}"
                self._fee_retry_after = time.time() + 600.0
                return None
            bps = float(orjson.loads(r.content).get("effectiveFeeBps"))
        except Exception as exc:
            self.stats["fee_error"] = type(exc).__name__
            self._fee_retry_after = time.time() + 600.0
            return None
        self._fee_bps_cache[slug] = bps
        self.stats["fee_source"] = "venue_effectiveFeeBps"
        self.stats.pop("fee_error", None)
        return bps

    # ---------- HTTP ----------
    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if time.time() < self.backoff_until:
            raise RuntimeError("Limitless 429 backoff active")
        for attempt in range(3):
            try:
                r = await self.http.get(f"{self.api_url}{path}", params=params)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout):
                if attempt == 2:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))
                continue
            if r.status_code == 429:
                self.rate_limit_hits += 1
                try:
                    wait = float(r.headers.get("retry-after") or 0.0)
                except ValueError:
                    wait = 0.0
                wait = max(wait, min(120.0, 5.0 * (2 ** min(self.rate_limit_hits - 1, 4))))
                self.backoff_until = time.time() + wait
                logger.warning("Limitless 429: backing off %.0fs", wait)
                raise RuntimeError("Limitless 429")
            r.raise_for_status()
            self.rate_limit_hits = 0
            return orjson.loads(r.content)
        raise RuntimeError("unreachable")

    # ---------- markets ----------
    def parse_market(self, m: dict[str, Any], now_ts: float) -> list[CanonicalVenueMarket]:
        """Map one raw Limitless market (single moneyline or 1X2 group) into canonical markets."""
        props = _props(m)
        if "sport" not in props.get("domain", []):
            return []
        raw_sport = (props.get("sport-type") or [""])[0].lower()
        md = parse_limitless_metadata(m.get("metadata"))
        sport = _SPORT_MAP.get(raw_sport) or _SPORT_MAP.get(str(md.get("sportType") or "").lower(), "")
        if not sport:
            return []
        home = str(md.get("homeTeam") or md.get("player1Name") or "").strip()
        away = str(md.get("awayTeam") or md.get("player2Name") or "").strip()
        kickoff = float(md.get("startMatchTimestampInUTC") or 0.0)
        if not home or not away or kickoff <= 0:
            return []
        league = str(md.get("leagueNameFull") or md.get("tournamentName") or md.get("leagueName") or md.get("seriesSlug") or "")
        title = str(m.get("title") or "")
        mtype = str(m.get("marketType") or "")
        out: list[CanonicalVenueMarket] = []

        if mtype == "single" and isinstance(m.get("tokens"), dict):
            bmt = str(md.get("binaryMarketType") or "").lower()
            is_ml = bool(md.get("nbaMoneyline") or md.get("nflMoneyline") or md.get("nhlMoneyline") or bmt == "moneyline")
            if not is_ml:
                return []
            labels = md.get("outcomeLabels") if isinstance(md.get("outcomeLabels"), dict) else {}
            yes_label = str(labels.get("0") or labels.get(0) or "").strip()
            no_label = str(labels.get("1") or labels.get(1) or "").strip()
            if not yes_label:
                # Tennis: description resolves 'player1Name' first; require title to start with player1 (home)
                if not title.lower().startswith(home.lower()):
                    return []
                yes_label, no_label = home, away
            if {yes_label.lower(), no_label.lower()} != {home.lower(), away.lower()}:
                return []
            out.append(
                CanonicalVenueMarket(
                    venue_id=self.venue_id,
                    market_id=str(m.get("slug")),
                    sport=sport,
                    league=league,
                    home_team=home,
                    away_team=away,
                    kickoff_ts=kickoff,
                    market_family="MONEYLINE_2WAY",
                    period_scope="FULL_INCL_OT",
                    line_value=None,
                    side_a=yes_label,
                    side_b=no_label,
                    tie_rule="HALF" if sport in _TIE_POSSIBLE else "NA",
                    title=title,
                    quote_keys={"slug": str(m.get("slug"))},
                    raw={"yes_token": m["tokens"].get("yes"), "no_token": m["tokens"].get("no"),
                         "fee_module_type": (m.get("venue") or {}).get("feeModuleType")},
                )
            )
        elif mtype == "group" and str(md.get("marketType") or "") == "match_winner" and sport == "soccer":
            for sm in m.get("markets") or []:
                if not isinstance(sm, dict) or not isinstance(sm.get("tokens"), dict):
                    continue
                desc = _HTML_RE.sub(" ", str(sm.get("description") or "")).lower()
                if "90 minutes" not in desc and "regular time" not in desc:
                    continue  # unverified settlement window -> never guess REGULATION
                leg = str(sm.get("title") or "").strip()
                subject = "draw" if leg.lower() in {"draw", "tie"} else leg
                out.append(
                    CanonicalVenueMarket(
                        venue_id=self.venue_id,
                        market_id=str(sm.get("slug")),
                        sport=sport,
                        league=league,
                        home_team=home,
                        away_team=away,
                        kickoff_ts=kickoff,
                        market_family="BINARY_1X2_LEG",
                        period_scope="REGULATION",
                        line_value=None,
                        side_a=f"{leg} - Yes",
                        side_b=f"{leg} - No",
                        subject=subject,
                        title=f"{title} | {leg}",
                        quote_keys={"slug": str(sm.get("slug"))},
                        raw={"yes_token": sm["tokens"].get("yes"), "no_token": sm["tokens"].get("no"),
                             "fee_module_type": (sm.get("venue") or m.get("venue") or {}).get("feeModuleType")},
                    )
                )
        return out

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        pages = _INCREMENTAL_PAGES if incremental else _MAX_PAGES
        params_base: dict[str, Any] = {"limit": _PAGE_LIMIT}
        if incremental:
            params_base["sortBy"] = "newest"
        out: list[CanonicalVenueMarket] = []
        for page in range(1, pages + 1):
            body = await self._get_json("/markets/active", {**params_base, "page": page})
            data = body.get("data") if isinstance(body, dict) else None
            if not data:
                break
            for m in data:
                if isinstance(m, dict):
                    out.extend(self.parse_market(m, now_ts))
            if len(data) < _PAGE_LIMIT:
                break
        self.stats["markets"] = len(out)
        return out

    # ---------- quotes ----------
    def _mk_quote(self, cm: CanonicalVenueMarket, side: str, px: float, shares: float, fee_bps: float | None, now: float) -> VenueQuote:
        cost, model = limitless_cost_for_module(
            px, cm.raw.get("fee_module_type"), curve_rate=self.fee_rate, fee_bps=fee_bps
        )
        self.stats.setdefault("fee_models", {})
        self.stats["fee_models"][model] = self.stats["fee_models"].get(model, 0) + 1
        return VenueQuote(self.venue_id, cm.market_id, side, cost, px, "prob", shares, now, model)  # type: ignore[arg-type]

    async def _quote_one(self, cm: CanonicalVenueMarket, now: float) -> list[VenueQuote]:
        slug = cm.quote_keys.get("slug", cm.market_id)
        async with self._sem:
            book = await self._get_json(f"/markets/{slug}/orderbook")
        now = time.time()  # honest per-book timestamp (not the start of a 30s batch)
        if not isinstance(book, dict):
            return []
        ask, bid = limitless_book_best(book)
        quotes: list[VenueQuote] = []
        if ask is not None:
            fee_bps = await self._venue_fee_bps(slug, ask[0])
            quotes.append(
                self._mk_quote(cm, "a", ask[0], ask[1], fee_bps, now)
            )
        if bid is not None and bid[0] < 1.0:
            no_px = round(1.0 - bid[0], 6)
            if 0.0 < no_px < 1.0:
                fee_bps = await self._venue_fee_bps(slug, no_px)
                quotes.append(
                    self._mk_quote(cm, "b", no_px, bid[1], fee_bps, now)
                )
        return quotes

    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> QuoteMap:
        now = time.time()
        res = await asyncio.gather(*(self._quote_one(cm, now) for cm in markets), return_exceptions=True)
        out: QuoteMap = {}
        for r in res:
            if isinstance(r, BaseException):
                self.stats["errors"] += 1
                continue
            for q in r:
                out[(q.market_id, q.side)] = q
        self.stats["quotes"] = len(out)
        return out

    async def close(self) -> None:
        if self._owns:
            await self.http.aclose()
