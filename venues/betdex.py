"""BetDEX exchange adapter (venue #3) — dry-run only (``supports_live_execution = False``).

API shapes follow the ``betdex`` Python client (PyPI 0.2.2) for ``https://prod.api.btdx.io``:
- ``POST /sessions {appId, apiKey[, walletId]}`` -> ``{"sessions": [{accessToken, refreshToken,
  accessExpiresAt, refreshExpiresAt}]}``; ``POST /sessions/refresh {refreshToken}``; Bearer auth on all reads.
- ``GET /markets`` (camelCase filters, lists comma-joined, page size <= 2000) returns ``markets`` plus side-loaded
  ``marketOutcomes`` / ``events`` / ``eventGroups`` / ``subcategories`` / ``categories`` / ``marketTypes``,
  linked through ``{"ref": "<list>.id", "ids": [...]}`` document references.
- ``GET /market-prices?marketIds=a,b`` -> ``{"prices": [{marketId, prices: [{side, outcomeId, price, amount}]}]}``.

CRITICAL side semantics (``side`` describes the RESTING order already on the book):
- ``side == "Against"`` at ``price`` -> liquidity WE can BACK that outcome at ``price`` (stake up to ``amount``).
- ``side == "For"``     at ``price`` -> liquidity WE can LAY that outcome at ``price`` (backer stake ``amount``,
  our liability ``amount * (price - 1)``).
Commission: 1% of net winning profit (``math_engine.betdex_back_cost`` / ``betdex_lay_cost``).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import os
import re
import time
from typing import Any

import httpx
import orjson

from math_engine import BETDEX_PROFIT_COMMISSION, betdex_back_cost, betdex_lay_cost
from venues.base import CanonicalVenueMarket, QuoteMap, VenueAdapter, VenueQuote

logger = logging.getLogger(__name__)

_SESSION_REFRESH_MARGIN_SEC = 300.0  # refresh 5 min before the ~30 min access-token expiry
_PRICES_BATCH = 50
_PAGE_SIZE = 500
_MAX_PAGES = 20
_SUBPERIOD_RE = re.compile(r"\b(half|1h|2h|quarter|q[1-4]|period|set\s*\d|map\s*\d|inning|first\s+\d)\b", re.IGNORECASE)
_RESULT_TYPE_RE = re.compile(r"(full[\s_-]*time[\s_-]*result|match[\s_-]*result|1x2|three[\s_-]*way|3[\s_-]*way)", re.IGNORECASE)
_MONEYLINE_TYPE_RE = re.compile(r"(moneyline|money[\s_-]*line|match[\s_-]*winner|winner|head[\s_-]*to[\s_-]*head|h2h)", re.IGNORECASE)
_HANDICAP_TOTAL_RE = re.compile(r"(handicap|spread|total|over|under|o/u)", re.IGNORECASE)

_SPORT_HINTS = (
    ("american football", "american_football"),
    ("nfl", "american_football"),
    ("basketball", "basketball"),
    ("nba", "basketball"),
    ("ice hockey", "hockey"),
    ("hockey", "hockey"),
    ("baseball", "baseball"),
    ("tennis", "tennis"),
    ("mma", "mma"),
    ("ufc", "mma"),
    ("boxing", "boxing"),
    ("esports", "esports"),
    ("soccer", "soccer"),
    ("football", "soccer"),
)


def _ts(raw: Any) -> float:
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _ref_ids(doc: dict[str, Any], key: str) -> list[str]:
    ref = doc.get(key)
    if isinstance(ref, dict):
        # Live API uses underscore-prefixed keys (``_ref`` / ``_ids``); the client docs show plain ``ids``
        return [str(x) for x in (ref.get("_ids") or ref.get("ids") or [])]
    return []


def betdex_best_levels(
    prices: list[dict[str, Any]], outcome_id: str
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return ``(best_back, best_lay)`` as ``(decimal_price, amount)`` for ``outcome_id``.

    best_back = highest-priced resting ``Against`` level (we BACK into it);
    best_lay  = lowest-priced resting ``For`` level (we LAY into it). Sides are never inverted.
    """
    backs: list[tuple[float, float]] = []
    lays: list[tuple[float, float]] = []
    for lv in prices:
        if not isinstance(lv, dict) or str(lv.get("outcomeId")) != outcome_id:
            continue
        try:
            px = float(lv.get("price"))
            amt = float(lv.get("amount"))
        except (TypeError, ValueError):
            continue
        if px <= 1.0 or amt <= 0.0:
            continue
        side = lv.get("side")
        if side == "Against":
            backs.append((px, amt))
        elif side == "For":
            lays.append((px, amt))
    best_back = max(backs, key=lambda t: t[0]) if backs else None
    best_lay = min(lays, key=lambda t: t[0]) if lays else None
    return best_back, best_lay


def back_quote(venue: str, market_id: str, side: str, odds: float, amount: float, now: float, commission: float) -> VenueQuote:
    """BACK at ``odds`` with stake up to ``amount`` -> payout capacity ``amount * odds``."""
    return VenueQuote(venue, market_id, side, betdex_back_cost(odds, commission), odds, "back_decimal", amount * odds, now)  # type: ignore[arg-type]


def lay_quote(venue: str, market_id: str, side: str, odds: float, amount: float, now: float, commission: float) -> VenueQuote:
    """LAY at ``odds`` against backer stake ``amount``: liability ``amount*(odds-1)``, payout ``liability + amount*(1-c)``."""
    payout = amount * (odds - 1.0) + amount * (1.0 - commission)
    return VenueQuote(venue, market_id, side, betdex_lay_cost(odds, commission), odds, "lay_decimal", payout, now)  # type: ignore[arg-type]


class BetDexAdapter(VenueAdapter):
    venue_id = "betdex"
    supports_live_execution = False

    def __init__(
        self,
        api_url: str = "https://prod.api.btdx.io",
        *,
        http_client: httpx.AsyncClient | None = None,
        commission: float = BETDEX_PROFIT_COMMISSION,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.commission = commission
        self._app_id = os.getenv("BETDEX_APP_ID", "").strip()
        self._api_key = os.getenv("BETDEX_API_KEY", "").strip()
        self._wallet_id = os.getenv("BETDEX_WALLET_ID", "").strip()
        self._owns = http_client is None
        self.http = http_client or httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5, keepalive_expiry=30.0),
        )
        self._access_token = ""
        self._refresh_token = ""
        self._access_exp = 0.0
        self._refresh_exp = 0.0
        self._auth_lock = asyncio.Lock()
        # REST budget guard: <= 5,000 req/min venue cap (we stay far below with a 1,000/min self-limit)
        self._req_window: list[float] = []
        self._outcomes: dict[str, list[dict[str, Any]]] = {}
        self.stats: dict[str, Any] = {"enabled": self.enabled, "markets": 0, "quotes": 0, "errors": 0, "last_error": ""}

    @property
    def enabled(self) -> bool:
        return bool(self._app_id and self._api_key)

    def taker_fee_fn(self, raw_price: float, *, price_kind: str = "back_decimal") -> float:
        if price_kind == "lay_decimal":
            return betdex_lay_cost(raw_price, self.commission)
        return betdex_back_cost(raw_price, self.commission)

    # ---------- auth ----------
    def _store_session(self, body: Any) -> None:
        sessions = body.get("sessions") if isinstance(body, dict) else None
        if not sessions:
            raise RuntimeError("BetDEX session response missing 'sessions'")
        s = sessions[0]
        self._access_token = str(s.get("accessToken") or "")
        self._refresh_token = str(s.get("refreshToken") or "")
        self._access_exp = _ts(s.get("accessExpiresAt")) or (time.time() + 1800.0)
        self._refresh_exp = _ts(s.get("refreshExpiresAt"))
        if not self._access_token:
            raise RuntimeError("BetDEX session response missing accessToken")

    async def _ensure_session(self) -> None:
        if self._access_token and time.time() < self._access_exp - _SESSION_REFRESH_MARGIN_SEC:
            return
        async with self._auth_lock:
            if self._access_token and time.time() < self._access_exp - _SESSION_REFRESH_MARGIN_SEC:
                return
            if self._refresh_token and time.time() < self._refresh_exp - 60.0:
                r = await self.http.post(f"{self.api_url}/sessions/refresh", json={"refreshToken": self._refresh_token})
                if r.status_code < 400:
                    self._store_session(orjson.loads(r.content))
                    return
            body: dict[str, str] = {"appId": self._app_id, "apiKey": self._api_key}
            if self._wallet_id:
                body["walletId"] = self._wallet_id
            r = await self.http.post(f"{self.api_url}/sessions", json=body)
            if r.status_code >= 400:
                # Never log the request body (secrets); status + server error title only
                title = ""
                try:
                    title = str(orjson.loads(r.content).get("title") or "")
                except Exception:
                    pass
                raise RuntimeError(f"BetDEX /sessions HTTP {r.status_code} {title}".strip())
            self._store_session(orjson.loads(r.content))
            logger.info("BetDEX session established (access token expires in %.0fs)", self._access_exp - time.time())

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        now = time.time()
        self._req_window = [t for t in self._req_window if now - t < 60.0]
        if len(self._req_window) >= 1000:
            raise RuntimeError("BetDEX self-imposed REST budget reached (1000/min)")
        self._req_window.append(now)
        await self._ensure_session()
        clean = {k: (",".join(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items() if v is not None}
        r = await self.http.get(f"{self.api_url}{path}", params=clean, headers={"Authorization": f"Bearer {self._access_token}"})
        if r.status_code == 401:
            self._access_token = ""
            await self._ensure_session()
            r = await self.http.get(f"{self.api_url}{path}", params=clean, headers={"Authorization": f"Bearer {self._access_token}"})
        r.raise_for_status()
        return orjson.loads(r.content)

    # ---------- markets ----------
    def parse_markets_page(self, body: dict[str, Any], now_ts: float) -> list[CanonicalVenueMarket]:
        """Map one ``GET /markets`` page (with side-loaded documents) into canonical markets."""
        by_id = lambda key: {str(d.get("id")): d for d in (body.get(key) or []) if isinstance(d, dict)}  # noqa: E731
        outcomes, events, groups = by_id("marketOutcomes"), by_id("events"), by_id("eventGroups")
        subcats, cats, mtypes = by_id("subcategories"), by_id("categories"), by_id("marketTypes")
        out: list[CanonicalVenueMarket] = []
        for m in body.get("markets") or []:
            if not isinstance(m, dict):
                continue
            if m.get("status") != "Open" or m.get("suspended") or m.get("inPlayStatus") == "InPlay":
                continue
            ev = next((events[i] for i in _ref_ids(m, "event") if i in events), None)
            if not ev:
                continue
            kickoff = _ts(ev.get("expectedStartTime"))
            if kickoff <= 0:
                continue
            grp = next((groups[i] for i in _ref_ids(ev, "eventGroup") if i in groups), {})
            sub = next((subcats[i] for i in _ref_ids(grp, "subcategory") if i in subcats), {})
            cat = next((cats[i] for i in _ref_ids(sub, "category") if i in cats), {})
            sport_text = f"{cat.get('name', '')} {sub.get('name', '')}".lower()
            sport = next((canon for hint, canon in _SPORT_HINTS if hint in sport_text), "")
            if not sport:
                continue
            mtype_id = next(iter(_ref_ids(m, "marketType")), "")
            type_text = f"{mtype_id} {mtypes.get(mtype_id, {}).get('id', '')} {m.get('name', '')}"
            if _SUBPERIOD_RE.search(type_text) or _HANDICAP_TOTAL_RE.search(type_text) or m.get("marketValue"):
                continue  # only full-game moneyline / 1X2 legs in the cross-venue engine
            outs = sorted(
                (outcomes[i] for i in _ref_ids(m, "marketOutcomes") if i in outcomes),
                key=lambda o: int(o.get("ordering") or 0),
            )
            ev_name = str(ev.get("name") or "")
            teams = re.split(r"\s+(?:v|vs\.?|@)\s+", ev_name, maxsplit=1, flags=re.IGNORECASE)
            if len(teams) != 2:
                continue
            home, away = teams[0].strip(), teams[1].strip()
            if "@" in ev_name:
                home, away = away, home  # "Away @ Home" convention
            mid = str(m.get("id"))
            self._outcomes[mid] = outs
            titles = [str(o.get("title") or "").strip() for o in outs]
            low = [t.lower() for t in titles]
            is_two_way = len(outs) == 2 and "draw" not in low and "tie" not in low
            if is_two_way and (sport != "soccer" or _MONEYLINE_TYPE_RE.search(type_text) is not None):
                out.append(
                    CanonicalVenueMarket(
                        venue_id=self.venue_id, market_id=mid, sport=sport, league=str(grp.get("name") or sub.get("name") or ""),
                        home_team=home, away_team=away, kickoff_ts=kickoff, market_family="MONEYLINE_2WAY",
                        period_scope="FULL_INCL_OT", line_value=None, side_a=titles[0], side_b=titles[1],
                        tie_rule="UNVERIFIED", title=f"{ev_name} | {m.get('name', '')}",
                        quote_keys={"a": str(outs[0].get("id")), "b": str(outs[1].get("id"))},
                    )
                )
            elif len(outs) == 3 and sport == "soccer" and ("draw" in low) and _RESULT_TYPE_RE.search(type_text):
                for o, t in zip(outs, titles):
                    subject = "draw" if t.lower() in {"draw", "tie"} else t
                    out.append(
                        CanonicalVenueMarket(
                            venue_id=self.venue_id, market_id=f"{mid}:{o.get('id')}", sport=sport,
                            league=str(grp.get("name") or sub.get("name") or ""), home_team=home, away_team=away,
                            kickoff_ts=kickoff, market_family="BINARY_1X2_LEG", period_scope="REGULATION", line_value=None,
                            side_a=f"{t} - Back", side_b=f"{t} - Lay", subject=subject,
                            title=f"{ev_name} | {t}", quote_keys={"market": mid, "outcome": str(o.get("id"))},
                        )
                    )
        return out

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        if not self.enabled:
            self.stats["last_error"] = "disabled: BETDEX_APP_ID / BETDEX_API_KEY not set"
            return []
        horizon = now_ts + (6 * 3600 if incremental else 7 * 86400)
        out: list[CanonicalVenueMarket] = []
        for page in range(1 if incremental else _MAX_PAGES):
            body = await self._get(
                "/markets",
                {
                    "statuses": ["Open"],
                    "inPlayStatuses": ["PrePlay", "NotApplicable"],
                    "published": "true",
                    "fromDateTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
                    "toDateTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(horizon)),
                    "page": page,
                    "size": _PAGE_SIZE,
                },
            )
            if not isinstance(body, dict):
                break
            out.extend(self.parse_markets_page(body, now_ts))
            if len(body.get("markets") or []) < _PAGE_SIZE:
                break
        self.stats["markets"] = len(out)
        return out

    # ---------- quotes ----------
    def quotes_from_prices(self, cm: CanonicalVenueMarket, levels: list[dict[str, Any]], now: float) -> list[VenueQuote]:
        q: list[VenueQuote] = []
        c = self.commission
        if cm.market_family == "MONEYLINE_2WAY":
            for side in ("a", "b"):
                back = betdex_best_levels(levels, cm.quote_keys[side])[0]
                lay_other = betdex_best_levels(levels, cm.quote_keys["b" if side == "a" else "a"])[1]
                cands: list[VenueQuote] = []
                if back:
                    cands.append(back_quote(self.venue_id, cm.market_id, side, back[0], back[1], now, c))
                if lay_other:  # laying the opponent == backing this side on a 2-outcome market
                    cands.append(lay_quote(self.venue_id, cm.market_id, side, lay_other[0], lay_other[1], now, c))
                if cands:
                    q.append(min(cands, key=lambda x: x.cost))
        else:
            back, lay = betdex_best_levels(levels, cm.quote_keys["outcome"])
            if back:
                q.append(back_quote(self.venue_id, cm.market_id, "a", back[0], back[1], now, c))
            if lay:
                q.append(lay_quote(self.venue_id, cm.market_id, "b", lay[0], lay[1], now, c))
        return q

    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> QuoteMap:
        if not self.enabled or not markets:
            return {}
        now = time.time()
        native_ids = list(dict.fromkeys(cm.quote_keys.get("market", cm.market_id) for cm in markets))
        books: dict[str, list[dict[str, Any]]] = {}
        for i in range(0, len(native_ids), _PRICES_BATCH):
            try:
                body = await self._get("/market-prices", {"marketIds": native_ids[i : i + _PRICES_BATCH]})
            except Exception as exc:
                self.stats["errors"] += 1
                self.stats["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
                continue
            for book in (body.get("prices") if isinstance(body, dict) else None) or []:
                if isinstance(book, dict):
                    books[str(book.get("marketId"))] = list(book.get("prices") or [])
        out: QuoteMap = {}
        for cm in markets:
            levels = books.get(cm.quote_keys.get("market", cm.market_id))
            if levels is None:
                continue
            for qq in self.quotes_from_prices(cm, levels, now):
                out[(qq.market_id, qq.side)] = qq
        self.stats["quotes"] = len(out)
        return out

    async def close(self) -> None:
        if self._owns:
            await self.http.aclose()
