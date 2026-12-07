"""Polymarket PAPER copy-trader (simulation only).

SAFETY: this module cannot place orders. It imports no executor / signing / wallet code, reads no credentials, and
only calls PUBLIC endpoints (Data API v2 trades/positions, CLOB book/markets). It refuses to start unless the
service ``.env`` has ``DRY_RUN=True`` and ``LIVE_TRADING_ENABLED=False``.

Pipeline
  discover  global ``/v2/trades`` sample -> candidate wallets
  evaluate  ``/v2/positions`` (closed/open) + user trades -> hard filters (no market makers / arb bots / scalpers)
  track     top-N eligible wallets, polled politely for NEW first-entry BUYs (never historical trades)
  simulate  wait 5-30s -> CLOB book VWAP -> skip if > 2c worse than the wallet's fill -> taker fee -> fixed paper stake
  mirror    wallet SELLs close the paper position proportionally at the bid VWAP (taker fee)
  settle    CLOB market ``closed`` + token ``winner`` -> payout; mark-to-market for open positions
  compare   every copy is paired with a random same-category / similar-price bet (flat baseline), same stake & fees
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import sqlite3
import statistics
import time
from typing import Any

import httpx

from dbutil import configure_sqlite, write_conn, write_many

logger = logging.getLogger("copypaper")

LIVE_ORDERS_ENABLED = False  # structural constant: there is no code path in this module that submits an order

DATA_API = "https://data-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

STATUS_OPEN, STATUS_CLOSED_EXIT, STATUS_RESOLVED, STATUS_SKIPPED = "OPEN", "CLOSED_EXIT", "RESOLVED", "SKIPPED"
KIND_COPY, KIND_BASELINE = "COPY", "BASELINE"
EVAL_VERSION = 3  # 3 = min 60 trades per copied category + positive overall ROI


# ====================================================================== config
def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    return int(_f(name, default))


@dataclass(slots=True)
class CopyConfig:
    max_wallets: int = 20
    stake_usd: float = 2.0
    delay_min_s: int = 5
    delay_max_s: int = 30
    max_slippage: float = 0.05  # copy the PICK, not the exact price: skip only if our fill is >5c worse than the wallet's
    fee_rate: float = 0.05
    poll_sec: float = 15.0
    discover_sec: float = 30.0
    eval_gap_sec: float = 8.0
    settle_sec: float = 300.0
    api_rps: float = 4.0  # global polite ceiling (Data API /v2/trades limit is 300 req / 10s = 30 rps)
    max_open: int = 60
    min_trade_notional: float = 20.0
    min_resolved: int = 25
    min_category_n: int = 60  # a category slice with fewer resolved trades is noise (frosique1: 26 crypto trades hid a -1% ROI wallet)
    min_overall_roi: float = 0.0
    min_roi: float = 0.03
    min_win_rate: float = 0.50
    max_two_sided_pct: float = 0.10
    max_median_entry_price: float = 0.90  # favourite-scoopers (buy 0.95+ for pennies) lose to taker fees + slippage when copied
    max_trades_per_day: float = 60.0
    min_median_invested: float = 15.0
    max_median_invested: float = 10_000.0
    min_hold_to_resolution: float = 0.50
    price_lo: float = 0.20  # longshots (<20c) were 13% win-rate / -$11.9 over 8 paper copies and are fee-heavy; baseline lottery wins distorted the edge
    price_hi: float = 0.97
    max_per_condition: int = 1  # never stack several tracked wallets onto the same market (correlated, same outcome risk)
    stale_pending_s: float = 120.0  # an entry executed this long after it was due (stalled loop / restart) is no longer the copied price
    wallet_stop_usd: float = 6.0  # demote a tracked wallet whose realized copy P&L falls to -this ...
    wallet_stop_min_closed: int = 5  # ... after at least this many closed copies
    halt_drawdown_usd: float = 25.0  # stop opening new copies once realized copy P&L is down this much
    exclude_categories: tuple[str, ...] = ("crypto_short", "esports")
    candidate_cap: int = 600
    reeval_hours: float = 24.0
    data_api: str = DATA_API
    clob_api: str = CLOB_API

    @classmethod
    def from_env(cls) -> "CopyConfig":
        ex = os.getenv("COPY_EXCLUDE_CATEGORIES", "crypto_short,esports")
        c = cls(
            max_wallets=max(1, min(50, _i("COPY_MAX_WALLETS", 20))),
            stake_usd=min(5.0, max(1.0, _f("COPY_STAKE_USD", 2.0))),
            delay_min_s=max(1, _i("COPY_DELAY_MIN_S", 5)),
            delay_max_s=max(2, _i("COPY_DELAY_MAX_S", 30)),
            max_slippage=_f("COPY_MAX_SLIPPAGE", 0.05),
            fee_rate=_f("COPY_FEE_RATE", 0.05),
            poll_sec=max(5.0, _f("COPY_POLL_SEC", 15.0)),
            max_open=_i("COPY_MAX_OPEN", 60),
            price_lo=min(0.9, max(0.01, _f("COPY_PRICE_LO", 0.20))),
            max_per_condition=max(1, _i("COPY_MAX_PER_CONDITION", 1)),
            stale_pending_s=max(10.0, _f("COPY_STALE_PENDING_S", 120.0)),
            wallet_stop_usd=max(1.0, _f("COPY_WALLET_STOP_USD", 6.0)),
            halt_drawdown_usd=max(1.0, _f("COPY_HALT_DRAWDOWN_USD", 25.0)),
            exclude_categories=tuple(x.strip() for x in ex.split(",") if x.strip()),
        )
        c.delay_max_s = max(c.delay_max_s, c.delay_min_s)
        return c


# ====================================================================== pure helpers
_SPORT_PREFIX = {
    "nba", "wnba", "cbb", "ncaab", "nfl", "cfb", "ncaaf", "mlb", "nhl", "epl", "ucl", "uel", "laliga", "la-liga", "seriea", "serie-a",
    "bundesliga", "ligue1", "mls", "efl", "atp", "wta", "ufc", "mma", "box", "f1", "pga", "lpga", "cricket", "ipl", "rugby", "nascar",
}
_ESPORT_PREFIX = {"cs2", "csgo", "lol", "dota", "dota2", "val", "valorant", "r6", "cod", "ow", "sc2"}
_SPORT_WORDS = (" vs. ", " vs ", "o/u", "spread:", "moneyline", "both teams to score", "to win on 20", " fc ", "grand prix", "open:")
_POLITICS_WORDS = ("election", "president", "senate", "congress", "trump", "biden", "governor", "primary", "nominee", "prime minister", "tariff", "fed ")
_CRYPTO_WORDS = ("bitcoin", "ethereum", "solana", "xrp", "dogecoin", "crypto", "btc", "eth ")


def classify_category(slug: str = "", title: str = "", event_slug: str = "") -> str:
    """Coarse category: sports / esports / politics / crypto / crypto_short / other."""
    s = (slug or event_slug or "").lower()
    t = (title or "").lower()
    if "up or down" in t or "updown" in s or re.search(r"\b\d{1,2}:\d{2}(am|pm)-\d{1,2}:\d{2}(am|pm)\b", t):
        return "crypto_short"
    prefix = s.split("-", 1)[0] if s else ""
    if prefix in _ESPORT_PREFIX or "counter-strike" in t or "league of legends" in t or "dota" in t or "valorant" in t:
        return "esports"
    if prefix in _SPORT_PREFIX or any(w in f" {t} " for w in _SPORT_WORDS):
        return "sports"
    if any(w in t for w in _POLITICS_WORDS):
        return "politics"
    if any(w in t for w in _CRYPTO_WORDS):
        return "crypto"
    return "other"


def _num(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def entry_delay_s(key: str, lo: int = 5, hi: int = 30) -> int:
    """Deterministic spread over [lo, hi] seconds (reproducible per trade, covers the whole 5-30s range)."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
    return lo + h % (hi - lo + 1)


def taker_fee_usd(shares: float, price: float, rate: float) -> float:
    """Polymarket taker fee: ``shares * rate * p * (1 - p)`` (same model as the arb bot's cost math)."""
    p = min(max(price, 0.0), 1.0)
    return max(0.0, shares * rate * p * (1.0 - p))


def parse_levels(levels: Any) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lv in levels or []:
        if isinstance(lv, dict):
            px, sz = _num(lv.get("price")), _num(lv.get("size"))
            if 0.0 < px < 1.0 and sz > 0.0:
                out.append((px, sz))
    return out


def vwap_buy(asks: list[tuple[float, float]], stake_usd: float) -> dict[str, float] | None:
    """Walk the asks (lowest first) spending ``stake_usd``; returns shares/vwap/spent/best or None if depth is short."""
    if not asks or stake_usd <= 0:
        return None
    best = min(p for p, _ in asks)
    remaining, shares, spent = stake_usd, 0.0, 0.0
    for px, sz in sorted(asks):
        take_usd = min(remaining, px * sz)
        shares += take_usd / px
        spent += take_usd
        remaining -= take_usd
        if remaining <= 1e-9:
            break
    if remaining > 1e-6 or shares <= 0:
        return None  # not enough depth to fill the full paper stake -> never a partial/optimistic fill
    return {"shares": shares, "vwap": spent / shares, "spent": spent, "best_ask": best}


def vwap_sell(bids: list[tuple[float, float]], shares: float) -> dict[str, float] | None:
    """Walk the bids (highest first) selling ``shares``; None when the book cannot absorb them."""
    if not bids or shares <= 0:
        return None
    remaining, proceeds = shares, 0.0
    for px, sz in sorted(bids, reverse=True):
        take = min(remaining, sz)
        proceeds += take * px
        remaining -= take
        if remaining <= 1e-9:
            break
    if remaining > 1e-6:
        return None
    return {"proceeds": proceeds, "vwap": proceeds / shares, "best_bid": max(p for p, _ in bids)}


def decide_entry(
    *, leader_price: float, asks: list[tuple[float, float]], stake_usd: float, cfg: CopyConfig
) -> tuple[str, dict[str, float] | str]:
    """``("OPEN", fill)`` or ``("SKIPPED", reason)``; slippage = our VWAP fill minus the wallet's own fill price."""
    if not asks:
        return STATUS_SKIPPED, "NO_ASK_LIQUIDITY"
    fill = vwap_buy(asks, stake_usd)
    if fill is None:
        return STATUS_SKIPPED, "DEPTH_TOO_THIN"
    if not (cfg.price_lo <= fill["vwap"] <= cfg.price_hi):
        return STATUS_SKIPPED, "PRICE_OUT_OF_RANGE"
    slip = fill["vwap"] - leader_price
    if slip > cfg.max_slippage + 1e-12:
        return STATUS_SKIPPED, f"SLIPPAGE_GT_{int(cfg.max_slippage * 100)}C"
    fee = taker_fee_usd(fill["shares"], fill["vwap"], cfg.fee_rate)
    return STATUS_OPEN, {**fill, "slippage": slip, "fee": fee, "cost": fill["spent"] + fee}


def settle_value(market: dict[str, Any] | None, token_id: str) -> float | None:
    """Payout per share (1.0 / 0.0 / 0.5) once the CLOB market is closed and a winner is flagged; else None."""
    if not market or not market.get("closed"):
        return None
    toks = market.get("tokens") or []
    mine = next((t for t in toks if str(t.get("token_id")) == str(token_id)), None)
    if mine is None:
        return None
    if any(t.get("winner") is True for t in toks):
        return 1.0 if mine.get("winner") is True else 0.0
    if market.get("is_50_50_outcome"):
        return 0.5
    px = _num(mine.get("price"), -1.0)
    return 1.0 if px >= 0.99 else (0.0 if 0.0 <= px <= 0.01 else None)


def position_pnl(row: dict[str, Any], mark_price: float | None = None, payout_per_share: float | None = None) -> float:
    """Net P&L of a paper position: cash already received + value of shares still held - total entry cost."""
    held = _num(row.get("shares_open"))
    if payout_per_share is not None:
        remaining = held * payout_per_share
    elif mark_price is not None:
        remaining = held * mark_price
    else:
        remaining = 0.0 if row.get("status") in (STATUS_RESOLVED, STATUS_CLOSED_EXIT) else held * _num(row.get("vwap"))
    return _num(row.get("proceeds_usd")) + remaining - _num(row.get("cost_usd"))


# ---------------------------------------------------------------------- wallet evaluation
@dataclass(slots=True)
class WalletStats:
    n_resolved: int = 0
    trades_per_day: float = 0.0
    two_sided_pct: float = 0.0
    median_invested: float = 0.0
    hold_to_resolution: float = 0.0
    median_entry_price: float = 0.0
    overall_roi: float = 0.0
    categories: dict[str, dict[str, float]] = field(default_factory=dict)


def _invested(row: dict[str, Any]) -> float:
    inv = _num(row.get("avg_price")) * _num(row.get("total_size"))
    return inv if inv > 0 else _num(row.get("total_cost_usdc"))


def compute_wallet_stats(closed: list[dict], open_: list[dict], trades: list[dict]) -> WalletStats:
    """Per-wallet track record from Data API v2 rows (closed positions are the resolved/realized history)."""
    st = WalletStats()
    cats: dict[str, list[tuple[float, float, float]]] = {}  # cat -> [(time, invested, pnl)]
    invs: list[float] = []
    entry_px: list[float] = []
    extreme = 0
    resolved_rows: list[tuple[dict, float]] = [(r, _num(r.get("realized_pnl"))) for r in closed]
    # Resolved-but-unredeemed positions (status REDEEMABLE / price at 0 or 1) live in the OPEN list. Losers are almost
    # never redeemed, so ignoring them hides most of a wallet's losses; their P&L is the position's total_pnl.
    for r in open_:
        cp = _num(r.get("current_price"), 0.5)
        if str(r.get("status", "")).upper() == "REDEEMABLE" or cp <= 0.01 or cp >= 0.99:
            resolved_rows.append((r, _num(r.get("total_pnl"), _num(r.get("realized_pnl")))))
    for r, pnl in resolved_rows:
        inv = _invested(r)
        if inv <= 0:
            continue
        cat = classify_category(r.get("slug", ""), r.get("title", ""), r.get("event_slug", ""))
        t = _num(r.get("last_event_at"))
        cats.setdefault(cat, []).append((t, inv, pnl))
        invs.append(inv)
        entry_px.append(_num(r.get("avg_price")))
        cp = _num(r.get("current_price"), 0.5)
        if cp >= 0.99 or cp <= 0.01:
            extreme += 1
    st.n_resolved = len(invs)
    _tot_inv = sum(x[1] for rows_ in cats.values() for x in rows_)
    st.overall_roi = sum(x[2] for rows_ in cats.values() for x in rows_) / _tot_inv if _tot_inv > 0 else 0.0
    st.median_invested = statistics.median(invs) if invs else 0.0
    st.median_entry_price = statistics.median(entry_px) if entry_px else 0.0
    st.hold_to_resolution = extreme / len(invs) if invs else 0.0
    for cat, rows in cats.items():
        rows.sort()
        half = len(rows) // 2

        def _roi(rs: list[tuple[float, float, float]]) -> float:
            inv = sum(x[1] for x in rs)
            return sum(x[2] for x in rs) / inv if inv > 0 else 0.0

        st.categories[cat] = {
            "n": float(len(rows)),
            "roi": _roi(rows),
            "win_rate": sum(1 for x in rows if x[2] > 0) / len(rows),
            "roi_h1": _roi(rows[:half]) if half else 0.0,
            "roi_h2": _roi(rows[half:]) if len(rows) - half else 0.0,
            "invested": sum(x[1] for x in rows),
        }
    by_cond: dict[str, set[str]] = {}
    for r in list(closed) + list(open_):
        by_cond.setdefault(str(r.get("condition_id")), set()).add(str(r.get("token_id")))
    if by_cond:
        st.two_sided_pct = sum(1 for toks in by_cond.values() if len(toks) >= 2) / len(by_cond)
    ts = sorted(_num(t.get("timestamp")) for t in trades if _num(t.get("timestamp")) > 0)
    if len(ts) >= 5:
        st.trades_per_day = (len(ts) - 1) / max(ts[-1] - ts[0], 60.0) * 86400.0
    return st


def evaluate_wallet(st: WalletStats, cfg: CopyConfig) -> tuple[bool, str, list[str], float]:
    """Hard filters -> ``(eligible, reason, allowed_categories, score)``; no market makers / arb bots / scalpers."""
    if st.trades_per_day > cfg.max_trades_per_day:
        return False, f"HIGH_FREQUENCY({st.trades_per_day:.0f}/day)", [], 0.0
    if st.two_sided_pct > cfg.max_two_sided_pct:
        return False, f"TWO_SIDED_MM_OR_ARB({st.two_sided_pct:.0%})", [], 0.0
    if st.n_resolved < cfg.min_resolved:
        return False, f"TOO_FEW_RESOLVED({st.n_resolved})", [], 0.0
    if st.hold_to_resolution < cfg.min_hold_to_resolution:
        return False, f"EXITS_EARLY({st.hold_to_resolution:.0%} held to resolution)", [], 0.0
    if st.median_entry_price > cfg.max_median_entry_price:
        return False, f"FAVORITE_SCOOPER(median entry {st.median_entry_price:.2f})", [], 0.0
    if not (cfg.min_median_invested <= st.median_invested <= cfg.max_median_invested):
        return False, f"UNCOPYABLE_SIZE(median ${st.median_invested:.0f})", [], 0.0
    if st.overall_roi < cfg.min_overall_roi:
        return False, f"OVERALL_ROI_NEGATIVE({st.overall_roi:.1%})", [], 0.0
    allowed: list[str] = []
    score = 0.0
    for cat, c in st.categories.items():
        if cat in cfg.exclude_categories:
            continue
        if c["n"] >= max(cfg.min_resolved, cfg.min_category_n) and c["roi"] >= cfg.min_roi and c["win_rate"] >= cfg.min_win_rate and c["roi_h1"] > 0 and c["roi_h2"] > 0:
            allowed.append(cat)
            score = max(score, c["roi"] * min(1.0, c["n"] / 100.0) * (1.0 - st.two_sided_pct))
    if not allowed:
        return False, "NO_CATEGORY_TRACK_RECORD", [], 0.0
    return True, "OK", sorted(allowed), score


# ====================================================================== storage
SCHEMA = """
CREATE TABLE IF NOT EXISTS cp_wallets (
  wallet TEXT PRIMARY KEY, name TEXT, status TEXT, reason TEXT, categories TEXT, n_resolved INTEGER, win_rate REAL, roi REAL,
  two_sided_pct REAL, trades_per_day REAL, median_invested REAL, score REAL, volume_sample REAL, hedges INTEGER DEFAULT 0,
  first_seen_ts REAL, evaluated_ts REAL, tracked_ts REAL);
CREATE TABLE IF NOT EXISTS cp_leader_pos (
  wallet TEXT, token_id TEXT, condition_id TEXT, size REAL, entry_price REAL, entry_ts REAL, category TEXT, paper_id INTEGER,
  PRIMARY KEY (wallet, token_id));
CREATE TABLE IF NOT EXISTS cp_paper (
  id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, wallet TEXT, name TEXT, token_id TEXT, condition_id TEXT, title TEXT, slug TEXT,
  outcome TEXT, category TEXT, leader_price REAL, leader_ts REAL, detect_ts REAL, exec_ts REAL, delay_s REAL, latency_s REAL,
  best_ask REAL, vwap REAL, slippage REAL, shares REAL, shares_open REAL, stake_usd REAL, fee_usd REAL, cost_usd REAL,
  proceeds_usd REAL DEFAULT 0, mark_price REAL, status TEXT, skip_reason TEXT, exit_ts REAL, resolved_ts REAL, payout_usd REAL,
  pnl_usd REAL, pair_id INTEGER);
CREATE INDEX IF NOT EXISTS ix_cp_paper_status ON cp_paper(kind, status);
CREATE INDEX IF NOT EXISTS ix_cp_paper_detect ON cp_paper(detect_ts);
CREATE TABLE IF NOT EXISTS cp_equity (ts REAL, kind TEXT, pnl_usd REAL, open_n INTEGER, closed_n INTEGER, deployed_usd REAL,
  PRIMARY KEY (ts, kind));
CREATE TABLE IF NOT EXISTS cp_state (key TEXT PRIMARY KEY, value TEXT, updated_ts REAL);
"""


def init_db(db_path: Any) -> None:
    configure_sqlite(db_path)
    with write_conn(db_path) as c:
        c.executescript(SCHEMA)


def _ro(db_path: Any) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    c.row_factory = sqlite3.Row
    return c


def set_state(db_path: Any, **kv: Any) -> None:
    now = time.time()
    write_many(db_path, "INSERT OR REPLACE INTO cp_state VALUES (?,?,?)", [(k, json.dumps(v), now) for k, v in kv.items()])


def get_state(db_path: Any) -> dict[str, Any]:
    try:
        with _ro(db_path) as c:
            return {r["key"]: json.loads(r["value"]) for r in c.execute("SELECT key, value FROM cp_state")}
    except (sqlite3.Error, ValueError):
        return {}


# ====================================================================== polite API client
class RateLimiter:
    def __init__(self, rps: float) -> None:
        self.min_gap = 1.0 / max(0.1, rps)
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.min_gap
        if wait > 0:
            await asyncio.sleep(wait)


class PolyPublicApi:
    """Data API v2 + CLOB public reads with a global rate ceiling, Retry-After handling and bounded retries."""

    def __init__(self, cfg: CopyConfig, http: httpx.AsyncClient | None = None) -> None:
        self.cfg = cfg
        self._owns = http is None
        self.http = http or httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(15.0, connect=6.0),
            limits=httpx.Limits(max_connections=6, max_keepalive_connections=3, keepalive_expiry=15.0),
            headers={"User-Agent": "paper-copy-research/1.0"},
        )
        self.limiter = RateLimiter(cfg.api_rps)
        self.requests = 0
        self.errors = 0

    async def close(self) -> None:
        if self._owns:
            await self.http.aclose()

    async def _get(self, base: str, path: str, params: dict[str, Any] | None = None) -> Any:
        last: Exception | None = None
        for attempt in range(4):
            await self.limiter.acquire()
            self.requests += 1
            try:
                r = await self.http.get(f"{base}{path}", params=params)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = exc
                self.errors += 1
                await asyncio.sleep(min(10.0, 0.5 * 2**attempt))
                continue
            if r.status_code == 410:
                raise RuntimeError(f"{path}: endpoint retired (HTTP 410) - Data API v2 only")
            if r.status_code == 429:
                try:
                    wait = float(r.headers.get("retry-after") or 0.0)
                except ValueError:
                    wait = 0.0
                await asyncio.sleep(min(60.0, max(wait, 2.0 * 2**attempt)))
                last = RuntimeError("HTTP 429")
                continue
            if r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code}")
                self.errors += 1
                await asyncio.sleep(min(10.0, 1.0 * 2**attempt))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{path}: HTTP {r.status_code}")
            return r.json()
        raise RuntimeError(f"{path}: failed after retries ({last})")

    async def trades(self, user: str | None = None, limit: int = 100, cursor: str | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {"limit": limit}
        if user:
            p["user"] = user
        if cursor:
            p["cursor"] = cursor
        return await self._get(self.cfg.data_api, "/v2/trades", p)

    async def positions(self, user: str, status: str | None = None, limit: int = 500, max_pages: int = 4, sort_by: str | None = "TIMESTAMP") -> list[dict]:
        """Most recent positions first. NEVER rely on the default sort: ``status=closed`` defaults to REALIZED_PNL DESC
        (the biggest winners first), which makes every wallet look like it never loses."""
        rows: list[dict] = []
        cursor: str | None = None
        for _ in range(max_pages):
            p: dict[str, Any] = {"user": user, "limit": limit}
            if sort_by:
                p["sort_by"] = sort_by
            if status:
                p["status"] = status
            if cursor:
                p["cursor"] = cursor
            d = await self._get(self.cfg.data_api, "/v2/positions", p)
            rows.extend(d.get("data") or [])
            pg = d.get("pagination") or {}
            cursor = pg.get("next_cursor")
            if not pg.get("has_more") or not cursor:
                break
        return rows

    async def book(self, token_id: str) -> dict[str, Any]:
        return await self._get(self.cfg.clob_api, "/book", {"token_id": token_id})

    async def market(self, condition_id: str) -> dict[str, Any]:
        return await self._get(self.cfg.clob_api, f"/markets/{condition_id}")


def trade_key(t: dict[str, Any]) -> str:
    return f"{t.get('transaction_hash')}:{t.get('token_id')}:{t.get('side')}:{t.get('size')}:{t.get('price')}:{t.get('timestamp')}"


# ====================================================================== engine
@dataclass(slots=True)
class Pending:
    due: float
    type: str  # ENTRY | EXIT
    wallet: str
    token_id: str
    condition_id: str
    leader_price: float
    leader_ts: float
    detect_ts: float
    delay_s: float
    title: str = ""
    slug: str = ""
    outcome: str = ""
    category: str = ""
    name: str = ""
    fraction: float = 1.0
    paper_id: int = 0
    attempts: int = 0


class CopyPaperEngine:
    def __init__(self, db_path: Any, cfg: CopyConfig, api: PolyPublicApi | None = None, rng: random.Random | None = None) -> None:
        self.db_path = db_path
        self.cfg = cfg
        self.api = api or PolyPublicApi(cfg)
        self.rng = rng or random.Random()
        init_db(db_path)
        self._migrate_eval_version()
        self.pending: list[Pending] = []
        self.reservoir: deque[dict[str, Any]] = deque(maxlen=1200)
        self._seen: dict[str, deque[str]] = {}
        self._seen_set: dict[str, set[str]] = {}
        self._start_ts: dict[str, float] = {}
        self._allowed: dict[str, set[str]] = {}
        self.stop = asyncio.Event()
        self.counters = {"discover": 0, "evaluated": 0, "polls": 0, "entries": 0, "skips": 0, "exits": 0, "settled": 0, "errors": 0}
        self._load_tracked()

    def _migrate_eval_version(self) -> None:
        """Scoring v2 (time-ordered slices + unredeemed losers). Anything selected under v1 is re-evaluated from scratch and
        v1 paper trades are discarded so the forward test only contains wallets that pass the corrected filter."""
        if get_state(self.db_path).get("eval_version") == EVAL_VERSION:
            return
        with write_conn(self.db_path) as c:
            c.execute("UPDATE cp_wallets SET status='candidate', evaluated_ts=NULL, reason='re-evaluation (scoring v2)', score=0 "
                      "WHERE status IN ('tracked','eligible')")
            for tbl in ("cp_paper", "cp_leader_pos", "cp_equity"):
                c.execute(f"DELETE FROM {tbl}")
        set_state(self.db_path, eval_version=EVAL_VERSION)
        logger.warning("scoring v%d migration: tracked/eligible wallets reset for re-evaluation; v1 paper trades discarded", EVAL_VERSION)

    # ------------------------------------------------------------ persistence helpers
    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with _ro(self.db_path) as c:
            return c.execute(sql, args).fetchall()

    def _load_tracked(self) -> None:
        for r in self._q("SELECT wallet, categories FROM cp_wallets WHERE status='tracked'"):
            self._allowed[r["wallet"]] = set(json.loads(r["categories"] or "[]"))

    def tracked_wallets(self) -> list[str]:
        return list(self._allowed)

    # ------------------------------------------------------------ discovery & evaluation
    async def discover_once(self) -> int:
        d = await self.api.trades(limit=200)
        rows = d.get("data") or []
        added: dict[str, tuple[str, float]] = {}
        now = time.time()
        for t in rows:
            cat = classify_category(t.get("slug", ""), t.get("title", ""), t.get("event_slug", ""))
            px, sz = _num(t.get("price")), _num(t.get("size"))
            if cat != "crypto_short" and 0.05 <= px <= 0.95:
                self.reservoir.append({"token_id": str(t.get("token_id")), "condition_id": str(t.get("condition_id")), "price": px,
                                       "title": t.get("title", ""), "slug": t.get("slug", ""), "category": cat, "outcome": t.get("outcome", ""), "ts": now})
            if cat in self.cfg.exclude_categories or px * sz < self.cfg.min_trade_notional:
                continue
            w = str(t.get("proxy_wallet", "")).lower()
            if w:
                prev = added.get(w, (str(t.get("name") or t.get("pseudonym") or ""), 0.0))
                added[w] = (prev[0], prev[1] + px * sz)
        sql = ("INSERT INTO cp_wallets (wallet, name, status, volume_sample, first_seen_ts) VALUES (?, ?, 'candidate', ?, ?) "
               "ON CONFLICT(wallet) DO UPDATE SET volume_sample = volume_sample + excluded.volume_sample")
        write_many(self.db_path, sql, [(w, n, v, now) for w, (n, v) in added.items()])
        with write_conn(self.db_path) as c:
            c.execute(
                "DELETE FROM cp_wallets WHERE status='candidate' AND wallet NOT IN "
                "(SELECT wallet FROM cp_wallets WHERE status='candidate' ORDER BY volume_sample DESC LIMIT ?)", (self.cfg.candidate_cap,))
        self.counters["discover"] += 1
        return len(added)

    def _next_to_evaluate(self) -> str | None:
        cutoff = time.time() - self.cfg.reeval_hours * 3600
        r = self._q("SELECT wallet FROM cp_wallets WHERE status IN ('tracked','eligible') AND evaluated_ts < ? ORDER BY evaluated_ts LIMIT 1", (cutoff,))
        if r:
            return r[0]["wallet"]
        r = self._q("SELECT wallet FROM cp_wallets WHERE status='candidate' AND evaluated_ts IS NULL ORDER BY volume_sample DESC LIMIT 1")
        return r[0]["wallet"] if r else None

    async def evaluate_wallet_once(self, wallet: str | None = None) -> str | None:
        wallet = wallet or self._next_to_evaluate()
        if not wallet:
            return None
        closed = await self.api.positions(wallet, status="closed", max_pages=4)
        open_ = await self.api.positions(wallet, max_pages=4)
        trades = (await self.api.trades(user=wallet, limit=200)).get("data") or []
        st = compute_wallet_stats(closed, open_, trades)
        ok, reason, allowed, score = evaluate_wallet(st, self.cfg)
        pool = {k: v for k, v in st.categories.items() if k in allowed} or st.categories
        best = max(pool.items(), key=lambda kv: kv[1]["n"], default=(None, {}))[1]
        status = "eligible" if ok else "rejected"
        prev = self._q("SELECT status FROM cp_wallets WHERE wallet=?", (wallet,))
        if prev and prev[0]["status"] == "tracked" and ok:
            status = "tracked"
        with write_conn(self.db_path) as c:
            c.execute(
                "UPDATE cp_wallets SET status=?, reason=?, categories=?, n_resolved=?, win_rate=?, roi=?, two_sided_pct=?, trades_per_day=?, "
                "median_invested=?, score=?, evaluated_ts=? WHERE wallet=?",
                (status, reason, json.dumps(allowed), st.n_resolved, best.get("win_rate", 0.0), best.get("roi", 0.0), st.two_sided_pct,
                 st.trades_per_day, st.median_invested, score, time.time(), wallet),
            )
        self.counters["evaluated"] += 1
        self.rebalance()
        return f"{wallet[:10]}.. {status} ({reason})"

    def rebalance(self) -> None:
        """Track the top-N eligible wallets by score; newly tracked wallets start at 'now' (never copy history)."""
        rows = self._q("SELECT wallet, status, categories FROM cp_wallets WHERE status IN ('tracked','eligible') ORDER BY score DESC")
        top = rows[: self.cfg.max_wallets]
        top_set = {r["wallet"] for r in top}
        now = time.time()
        with write_conn(self.db_path) as c:
            for r in rows:
                if r["wallet"] in top_set and r["status"] != "tracked":
                    c.execute("UPDATE cp_wallets SET status='tracked', tracked_ts=? WHERE wallet=?", (now, r["wallet"]))
                elif r["wallet"] not in top_set and r["status"] == "tracked":
                    c.execute("UPDATE cp_wallets SET status='eligible' WHERE wallet=?", (r["wallet"],))
        self._allowed = {r["wallet"]: set(json.loads(r["categories"] or "[]")) for r in top}

    # ------------------------------------------------------------ following tracked wallets
    def _is_seen(self, wallet: str, key: str) -> bool:
        return key in self._seen_set.get(wallet, ())

    def _mark_seen(self, wallet: str, key: str) -> None:
        dq = self._seen.setdefault(wallet, deque(maxlen=400))
        st = self._seen_set.setdefault(wallet, set())
        if len(dq) == dq.maxlen:
            st.discard(dq[0])
        dq.append(key)
        st.add(key)

    async def poll_wallet_once(self, wallet: str) -> int:
        first = wallet not in self._start_ts
        rows: list[dict] = []
        cursor: str | None = None
        for _ in range(3):
            d = await self.api.trades(user=wallet, limit=50, cursor=cursor)
            page = d.get("data") or []
            rows.extend(page)
            pg = d.get("pagination") or {}
            cursor = pg.get("next_cursor")
            if not pg.get("has_more") or not cursor or any(self._is_seen(wallet, trade_key(t)) for t in page):
                break
        self.counters["polls"] += 1
        if first:  # baseline: everything that already exists is history -> never copied
            for t in rows:
                self._mark_seen(wallet, trade_key(t))
            self._start_ts[wallet] = time.time()
            return 0
        new = [t for t in rows if not self._is_seen(wallet, trade_key(t)) and _num(t.get("timestamp")) >= self._start_ts[wallet] - 120]
        for t in new:
            self._mark_seen(wallet, trade_key(t))
        n = 0
        for t in sorted(new, key=lambda x: _num(x.get("timestamp"))):
            n += self.on_leader_trade(wallet, t)
        return n

    def on_leader_trade(self, wallet: str, t: dict[str, Any], now: float | None = None) -> int:
        """Turn one new trade of a tracked wallet into pending paper actions; returns number queued."""
        now = now or time.time()
        token, cond = str(t.get("token_id")), str(t.get("condition_id"))
        side = str(t.get("side", "")).upper()
        px, sz, ts = _num(t.get("price")), _num(t.get("size")), _num(t.get("timestamp"))
        cat = classify_category(t.get("slug", ""), t.get("title", ""), t.get("event_slug", ""))
        pos = self._q("SELECT * FROM cp_leader_pos WHERE wallet=? AND token_id=?", (wallet, token))
        if side == "BUY":
            if pos and pos[0]["size"] > 1e-9:  # adding to an existing position: not a new entry
                with write_conn(self.db_path) as c:
                    c.execute("UPDATE cp_leader_pos SET size=size+? WHERE wallet=? AND token_id=?", (sz, wallet, token))
                return 0
            other = self._q("SELECT 1 FROM cp_leader_pos WHERE wallet=? AND condition_id=? AND token_id<>? AND size>1e-9", (wallet, cond, token))
            if other:  # buying the opposite outcome of a market already held = hedging (market maker / arb signature)
                with write_conn(self.db_path) as c:
                    c.execute("UPDATE cp_wallets SET hedges=COALESCE(hedges,0)+1 WHERE wallet=?", (wallet,))
                    c.execute("INSERT OR REPLACE INTO cp_leader_pos VALUES (?,?,?,?,?,?,?,0)", (wallet, token, cond, sz, px, ts, cat))
                    h = c.execute("SELECT hedges FROM cp_wallets WHERE wallet=?", (wallet,)).fetchone()[0]
                    if h >= 3:
                        c.execute("UPDATE cp_wallets SET status='rejected', reason='LIVE_TWO_SIDED(3 hedges)' WHERE wallet=?", (wallet,))
                        self._allowed.pop(wallet, None)
                return 0
            with write_conn(self.db_path) as c:
                c.execute("INSERT OR REPLACE INTO cp_leader_pos VALUES (?,?,?,?,?,?,?,0)", (wallet, token, cond, sz, px, ts, cat))
            allowed = self._allowed.get(wallet, set())
            if cat not in allowed:
                self._record_skip(KIND_COPY, wallet, t, cat, px, ts, now, "CATEGORY_NOT_ALLOWED")
                return 0
            delay = entry_delay_s(trade_key(t), self.cfg.delay_min_s, self.cfg.delay_max_s)
            self.pending.append(Pending(due=now + delay, type="ENTRY", wallet=wallet, token_id=token, condition_id=cond, leader_price=px,
                                        leader_ts=ts, detect_ts=now, delay_s=delay, title=t.get("title", ""), slug=t.get("slug", ""),
                                        outcome=t.get("outcome", ""), category=cat, name=str(t.get("name") or t.get("pseudonym") or "")))
            return 1
        if side == "SELL" and pos and pos[0]["size"] > 1e-9:
            before = pos[0]["size"]
            frac = min(1.0, sz / before) if before > 0 else 1.0
            with write_conn(self.db_path) as c:
                c.execute("UPDATE cp_leader_pos SET size=MAX(0, size-?) WHERE wallet=? AND token_id=?", (sz, wallet, token))
            paper = self._q("SELECT id FROM cp_paper WHERE kind='COPY' AND wallet=? AND token_id=? AND status='OPEN'", (wallet, token))
            if paper:
                delay = entry_delay_s("x" + trade_key(t), self.cfg.delay_min_s, self.cfg.delay_max_s)
                self.pending.append(Pending(due=now + delay, type="EXIT", wallet=wallet, token_id=token, condition_id=cond, leader_price=px,
                                            leader_ts=ts, detect_ts=now, delay_s=delay, fraction=frac, paper_id=paper[0]["id"], category=cat))
                return 1
        return 0

    def _record_skip(self, kind: str, wallet: str, t: dict, cat: str, px: float, ts: float, now: float, reason: str, **extra: Any) -> None:
        with write_conn(self.db_path) as c:
            c.execute(
                "INSERT INTO cp_paper (kind, wallet, name, token_id, condition_id, title, slug, outcome, category, leader_price, leader_ts, detect_ts, "
                "status, skip_reason, stake_usd, pnl_usd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'SKIPPED',?,0,0)",
                (kind, wallet, str(t.get("name") or t.get("pseudonym") or ""), str(t.get("token_id")), str(t.get("condition_id")), t.get("title", ""),
                 t.get("slug", ""), t.get("outcome", ""), cat, px, ts, now, reason),
            )
        self.counters["skips"] += 1

    # ------------------------------------------------------------ executing the pending queue
    def _open_count(self) -> int:
        return self._q("SELECT COUNT(*) AS n FROM cp_paper WHERE kind='COPY' AND status='OPEN'")[0]["n"]

    def _realized_copy_pnl(self) -> float:
        return float(self._q("SELECT COALESCE(SUM(pnl_usd),0) AS s FROM cp_paper WHERE kind='COPY' AND status IN ('RESOLVED','CLOSED_EXIT')")[0]["s"])

    def enforce_wallet_stops(self) -> int:
        """Demote tracked wallets whose own realized copy P&L breached the stop (their track record stopped transferring)."""
        stopped = 0
        for r in self._q("SELECT wallet, COUNT(*) AS n, SUM(pnl_usd) AS pnl FROM cp_paper WHERE kind='COPY' AND status IN ('RESOLVED','CLOSED_EXIT') "
                         "GROUP BY wallet"):
            if r["wallet"] in self._allowed and r["n"] >= self.cfg.wallet_stop_min_closed and (r["pnl"] or 0.0) <= -self.cfg.wallet_stop_usd:
                with write_conn(self.db_path) as c:
                    c.execute("UPDATE cp_wallets SET status='rejected', reason=? WHERE wallet=?", (f"COPY_DRAWDOWN_STOP({r['pnl']:.2f} over {r['n']})", r["wallet"]))
                self._allowed.pop(r["wallet"], None)
                stopped += 1
        if stopped:
            self.rebalance()
        return stopped

    async def run_due(self, now: float | None = None) -> int:
        now = now or time.time()
        due = [p for p in self.pending if p.due <= now][:3]
        due_ids = {id(p) for p in due}
        self.pending = [p for p in self.pending if id(p) not in due_ids]
        for p in due:
            try:
                if p.type == "ENTRY":
                    await self.execute_entry(p)
                else:
                    await self.execute_exit(p)
            except Exception as exc:
                self.counters["errors"] += 1
                logger.warning("pending %s failed: %s", p.type, exc)
        return len(due)

    async def execute_entry(self, p: Pending) -> None:
        now = time.time()
        stub = {"token_id": p.token_id, "condition_id": p.condition_id, "title": p.title, "slug": p.slug, "outcome": p.outcome, "name": p.name}
        skip = lambda why: self._record_skip(KIND_COPY, p.wallet, stub, p.category, p.leader_price, p.leader_ts, p.detect_ts, why)  # noqa: E731
        if now - p.due > self.cfg.stale_pending_s:
            return skip("STALE_PENDING")
        if p.wallet not in self._allowed:  # demoted/rejected while the entry was queued
            return skip("WALLET_NO_LONGER_TRACKED")
        if self._realized_copy_pnl() <= -self.cfg.halt_drawdown_usd:
            return skip("DRAWDOWN_HALT")
        if self._q("SELECT COUNT(*) AS n FROM cp_paper WHERE kind='COPY' AND condition_id=? AND status='OPEN'", (p.condition_id,))[0]["n"] >= self.cfg.max_per_condition:
            return skip("CONDITION_ALREADY_COPIED")
        if self._open_count() >= self.cfg.max_open:
            return self._record_skip(KIND_COPY, p.wallet, stub, p.category, p.leader_price, p.leader_ts, p.detect_ts, "MAX_OPEN_REACHED")
        if self._q("SELECT 1 FROM cp_paper WHERE kind='COPY' AND wallet=? AND token_id=? AND status='OPEN'", (p.wallet, p.token_id)):
            return self._record_skip(KIND_COPY, p.wallet, stub, p.category, p.leader_price, p.leader_ts, p.detect_ts, "ALREADY_OPEN")
        book = await self.api.book(p.token_id)
        asks = parse_levels(book.get("asks"))
        status, res = decide_entry(leader_price=p.leader_price, asks=asks, stake_usd=self.cfg.stake_usd, cfg=self.cfg)
        if status == STATUS_SKIPPED:
            return self._record_skip(KIND_COPY, p.wallet, stub, p.category, p.leader_price, p.leader_ts, p.detect_ts, str(res))
        fill: dict[str, float] = res  # type: ignore[assignment]
        copy_id = self._insert_open(KIND_COPY, p, fill, now, pair_id=None)
        with write_conn(self.db_path) as c:
            c.execute("UPDATE cp_leader_pos SET paper_id=? WHERE wallet=? AND token_id=?", (copy_id, p.wallet, p.token_id))
        self.counters["entries"] += 1
        await self._open_baseline(p, copy_id)

    def _insert_open(self, kind: str, p: Pending, fill: dict[str, float], now: float, pair_id: int | None, wallet: str | None = None) -> int:
        with write_conn(self.db_path) as c:
            cur = c.execute(
                "INSERT INTO cp_paper (kind, wallet, name, token_id, condition_id, title, slug, outcome, category, leader_price, leader_ts, detect_ts, "
                "exec_ts, delay_s, latency_s, best_ask, vwap, slippage, shares, shares_open, stake_usd, fee_usd, cost_usd, proceeds_usd, mark_price, "
                "status, pair_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?, 'OPEN', ?)",
                (kind, wallet or p.wallet, p.name, p.token_id, p.condition_id, p.title, p.slug, p.outcome, p.category, p.leader_price, p.leader_ts,
                 p.detect_ts, now, p.delay_s, now - p.leader_ts if p.leader_ts else None, fill["best_ask"], fill["vwap"], fill["slippage"],
                 fill["shares"], fill["shares"], fill["spent"], fill["fee"], fill["cost"], fill["vwap"], pair_id),
            )
            return int(cur.lastrowid)

    async def _open_baseline(self, p: Pending, copy_id: int) -> None:
        """Pair each copy with a random same-category bet at a similar price (same stake, fee model, held to resolution)."""
        pool = [r for r in self.reservoir if r["category"] == p.category and r["token_id"] != p.token_id and r["condition_id"] != p.condition_id
                and abs(r["price"] - p.leader_price) <= 0.15]
        self.rng.shuffle(pool)
        for cand in pool[:3]:
            try:
                book = await self.api.book(cand["token_id"])
            except Exception:
                continue
            status, res = decide_entry(leader_price=cand["price"], asks=parse_levels(book.get("asks")), stake_usd=self.cfg.stake_usd, cfg=self.cfg)
            if status != STATUS_OPEN:
                continue
            bp = Pending(due=0, type="ENTRY", wallet="baseline", token_id=cand["token_id"], condition_id=cand["condition_id"], leader_price=cand["price"],
                         leader_ts=0.0, detect_ts=p.detect_ts, delay_s=p.delay_s, title=cand["title"], slug=cand["slug"], outcome=cand["outcome"],
                         category=cand["category"], name="random baseline")
            self._insert_open(KIND_BASELINE, bp, res, time.time(), pair_id=copy_id)  # type: ignore[arg-type]
            return

    async def execute_exit(self, p: Pending) -> None:
        rows = self._q("SELECT * FROM cp_paper WHERE id=? AND status='OPEN'", (p.paper_id,))
        if not rows:
            return
        pos = rows[0]
        sell = pos["shares_open"] * (1.0 if p.fraction >= 0.999 else p.fraction)
        book = await self.api.book(p.token_id)
        res = vwap_sell(parse_levels(book.get("bids")), sell)
        if res is None:
            p.attempts += 1
            if p.attempts < 4:
                p.due = time.time() + 20
                self.pending.append(p)
            return  # could not exit (no bids) -> position is held to resolution
        fee = taker_fee_usd(sell, res["vwap"], self.cfg.fee_rate)
        remaining = max(0.0, pos["shares_open"] - sell)
        closed = remaining < 1e-6
        with write_conn(self.db_path) as c:
            c.execute("UPDATE cp_paper SET shares_open=?, proceeds_usd=proceeds_usd+?, status=?, exit_ts=?, mark_price=? WHERE id=?",
                      (0.0 if closed else remaining, res["proceeds"] - fee, STATUS_CLOSED_EXIT if closed else STATUS_OPEN, time.time(), res["best_bid"], p.paper_id))
            if closed:
                c.execute("UPDATE cp_paper SET pnl_usd = proceeds_usd - cost_usd WHERE id=?", (p.paper_id,))
        self.counters["exits"] += 1

    # ------------------------------------------------------------ settlement & marking
    async def settle_once(self) -> int:
        open_rows = self._q("SELECT id, token_id, condition_id, shares_open, proceeds_usd, cost_usd, vwap, status FROM cp_paper WHERE status='OPEN'")
        by_cond: dict[str, list[sqlite3.Row]] = {}
        for r in open_rows:
            by_cond.setdefault(r["condition_id"], []).append(r)
        settled = 0
        for cond, rows in by_cond.items():
            try:
                m = await self.api.market(cond)
            except Exception as exc:
                logger.debug("market lookup %s failed: %s", cond[:10], exc)
                continue
            for r in rows:
                val = settle_value(m, r["token_id"])
                if val is None:
                    continue
                pnl = position_pnl(dict(r), payout_per_share=val)
                with write_conn(self.db_path) as c:
                    c.execute("UPDATE cp_paper SET status='RESOLVED', resolved_ts=?, payout_usd=?, shares_open=0, mark_price=?, pnl_usd=? WHERE id=?",
                              (time.time(), r["shares_open"] * val, val, pnl, r["id"]))
                settled += 1
        self.counters["settled"] += settled
        self.enforce_wallet_stops()
        # mark-to-market the rest at the best bid (what an exit would realise)
        for r in self._q("SELECT id, token_id FROM cp_paper WHERE status='OPEN' ORDER BY id DESC LIMIT 120"):
            try:
                bids = parse_levels((await self.api.book(r["token_id"])).get("bids"))
            except Exception:
                continue
            if bids:
                write_many(self.db_path, "UPDATE cp_paper SET mark_price=? WHERE id=?", [(max(p for p, _ in bids), r["id"])])
        return settled

    def equity_snapshot(self) -> None:
        now = round(time.time(), 0)
        rows: list[tuple[Any, ...]] = []
        for kind in (KIND_COPY, KIND_BASELINE):
            pnl = 0.0
            open_n = closed_n = 0
            deployed = 0.0
            for r in self._q("SELECT * FROM cp_paper WHERE kind=? AND status<>'SKIPPED'", (kind,)):
                d = dict(r)
                if r["status"] == STATUS_OPEN:
                    pnl += position_pnl(d, mark_price=_num(r["mark_price"], _num(r["vwap"])))
                    open_n += 1
                    deployed += _num(r["cost_usd"])
                else:
                    pnl += _num(r["pnl_usd"])
                    closed_n += 1
            rows.append((now, kind, round(pnl, 4), open_n, closed_n, round(deployed, 2)))
        write_many(self.db_path, "INSERT OR REPLACE INTO cp_equity VALUES (?,?,?,?,?,?)", rows)

    # ------------------------------------------------------------ loops
    async def _guard(self, name: str, coro_fn: Any, interval: float) -> None:
        fails = 0
        while not self.stop.is_set():
            try:
                await coro_fn()
                fails = 0
                set_state(self.db_path, **{f"last_{name}_ts": time.time()})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                fails += 1
                self.counters["errors"] += 1
                logger.warning("%s loop error (#%d): %s", name, fails, exc)
                set_state(self.db_path, **{f"last_{name}_error": f"{type(exc).__name__}: {exc}"[:200]})
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=min(300.0, interval * (2 ** min(fails, 4))))
            except asyncio.TimeoutError:
                pass

    async def run(self) -> None:
        async def _discover() -> None:
            await self.discover_once()

        async def _evaluate() -> None:
            msg = await self.evaluate_wallet_once()
            if msg:
                logger.info("evaluated %s", msg)

        async def _poll() -> None:
            for w in list(self._allowed):
                if self.stop.is_set():
                    return
                try:
                    await self.poll_wallet_once(w)
                except Exception as exc:
                    self.counters["errors"] += 1
                    logger.debug("poll %s failed: %s", w[:10], exc)

        async def _exec() -> None:
            await self.run_due()

        async def _settle() -> None:
            n = await self.settle_once()
            self.equity_snapshot()
            logger.info("settle cycle: %d resolved | counters=%s | rss=%.0fMB", n, self.counters, rss_mb())
            set_state(self.db_path, counters=self.counters, rss_mb=round(rss_mb(), 1), tracked=len(self._allowed), pending=len(self.pending),
                      requests=self.api.requests, api_errors=self.api.errors, config=config_view(self.cfg))

        tasks = [
            asyncio.create_task(self._guard("discover", _discover, self.cfg.discover_sec)),
            asyncio.create_task(self._guard("evaluate", _evaluate, self.cfg.eval_gap_sec)),
            asyncio.create_task(self._guard("poll", _poll, self.cfg.poll_sec)),
            asyncio.create_task(self._guard("exec", _exec, 1.0)),
            asyncio.create_task(self._guard("settle", _settle, self.cfg.settle_sec)),
        ]
        try:
            await self.stop.wait()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.api.close()


def config_view(cfg: CopyConfig) -> dict[str, Any]:
    return {k: getattr(cfg, k) for k in ("max_wallets", "stake_usd", "delay_min_s", "delay_max_s", "max_slippage", "fee_rate", "poll_sec", "api_rps", "max_open", "min_resolved", "exclude_categories",
                                                  "price_lo", "max_per_condition", "stale_pending_s", "wallet_stop_usd", "halt_drawdown_usd")}


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


# ====================================================================== read-only view for the dashboard
def _bootstrap_lower(xs: list[float], q: float = 0.05, n: int = 2000, seed: int = 7) -> float:
    """q-quantile of the bootstrapped mean (one-sided lower bound)."""
    if not xs:
        return float("-inf")
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(q * n)]


def go_live_gate(db_path: Any, *, min_closed: int = 150, min_days: float = 14.0, min_wallets: int = 5, max_top_wallet_share: float = 0.40) -> dict[str, Any]:
    """Evidence gate for ever risking real money. Pure read; ``ready`` only when EVERY check passes on closed, fee-paid paper trades."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    try:
        with _ro(db_path) as c:
            copy = [dict(r) for r in c.execute(
                "SELECT id, wallet, pnl_usd, cost_usd, exec_ts FROM cp_paper WHERE kind='COPY' AND status IN ('RESOLVED','CLOSED_EXIT') AND cost_usd>0")]
            base = {r["pair_id"]: dict(r) for r in c.execute(
                "SELECT pair_id, pnl_usd, cost_usd FROM cp_paper WHERE kind='BASELINE' AND status IN ('RESOLVED','CLOSED_EXIT') AND cost_usd>0")}
            first = c.execute("SELECT MIN(exec_ts) AS t FROM cp_paper WHERE kind='COPY' AND exec_ts IS NOT NULL").fetchone()["t"]
    except sqlite3.Error as exc:
        return {"ready": False, "checks": [{"name": "db", "ok": False, "detail": str(exc)}]}
    rois = [_num(r["pnl_usd"]) / _num(r["cost_usd"], 1.0) for r in copy]
    add("closed copy trades", len(copy) >= min_closed, f"{len(copy)} / {min_closed}")
    days = (time.time() - first) / 86400.0 if first else 0.0
    add("forward-test duration", days >= min_days, f"{days:.1f} / {min_days:.0f} days")
    mean = sum(rois) / len(rois) if rois else 0.0
    lo = _bootstrap_lower(rois)
    add("ROI after fees > 0 (95% one-sided bootstrap)", bool(rois) and lo > 0, f"mean {mean:+.1%}, lower bound {lo:+.1%}" if rois else "no data")
    diffs = [_num(r["pnl_usd"]) / _num(r["cost_usd"], 1.0) - _num(base[r["id"]]["pnl_usd"]) / _num(base[r["id"]]["cost_usd"], 1.0) for r in copy if r["id"] in base]
    add("beats paired random baseline (mean ROI diff > 0)", len(diffs) >= min_closed // 2 and sum(diffs) / len(diffs) > 0,
        f"{len(diffs)} pairs, mean diff {(sum(diffs) / len(diffs)):+.1%}" if diffs else "no pairs")
    per: dict[str, list[float]] = {}
    for r in copy:
        per.setdefault(r["wallet"], []).append(_num(r["pnl_usd"]))
    active = [w for w, v in per.items() if len(v) >= 5]
    add("diversified (wallets with >=5 closed copies)", len(active) >= min_wallets, f"{len(active)} / {min_wallets}")
    gross = sum(x for v in per.values() for x in v if x > 0)
    top = max((sum(x for x in v if x > 0) for v in per.values()), default=0.0)
    add("profit not concentrated in one wallet", gross > 0 and top / gross <= max_top_wallet_share, f"top wallet {top / gross:.0%} of gross profit (max {max_top_wallet_share:.0%})" if gross > 0 else "no profit")
    return {"ready": all(x["ok"] for x in checks), "checks": checks}


def copy_payload(db_path: Any, hours: float = 168.0) -> dict[str, Any]:
    """Everything the 'Copy Paper' tab needs, read-only (safe to call from the dashboard process)."""
    out: dict[str, Any] = {"enabled": False}
    if not Path(str(db_path)).exists():
        return out
    try:
        with _ro(db_path) as c:
            names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "cp_paper" not in names:
                return out
            since = time.time() - hours * 3600
            out["enabled"] = True
            st = get_state(db_path)
            out["health"] = {k: st.get(k) for k in ("last_discover_ts", "last_evaluate_ts", "last_poll_ts", "last_exec_ts", "last_settle_ts", "rss_mb", "requests", "api_errors", "pending", "counters")}
            out["config"] = st.get("config") or {}
            wallets = c.execute("SELECT status, COUNT(*) n FROM cp_wallets GROUP BY status").fetchall()
            out["wallet_counts"] = {r["status"]: r["n"] for r in wallets}
            out["reject_reasons"] = [{"reason": re.sub(r"\(.*", "", r["reason"] or ""), "n": r["n"]} for r in c.execute(
                "SELECT reason, COUNT(*) n FROM cp_wallets WHERE status='rejected' GROUP BY reason ORDER BY n DESC LIMIT 200")]
            agg: dict[str, int] = {}
            for r in out["reject_reasons"]:
                agg[r["reason"]] = agg.get(r["reason"], 0) + r["n"]
            out["reject_reasons"] = [{"reason": k, "n": v} for k, v in sorted(agg.items(), key=lambda kv: -kv[1])][:8]
            out["wallets"] = [dict(r) for r in c.execute(
                "SELECT w.wallet, w.name, w.status, w.categories, w.n_resolved, w.win_rate, w.roi, w.two_sided_pct, w.trades_per_day, w.median_invested, "
                "w.score, w.tracked_ts, "
                "(SELECT COUNT(*) FROM cp_paper p WHERE p.wallet=w.wallet AND p.kind='COPY' AND p.status<>'SKIPPED') AS copies, "
                "(SELECT COALESCE(SUM(pnl_usd),0) FROM cp_paper p WHERE p.wallet=w.wallet AND p.kind='COPY' AND p.status IN ('RESOLVED','CLOSED_EXIT')) AS realized "
                "FROM cp_wallets w WHERE w.status IN ('tracked','eligible') ORDER BY (w.status='tracked') DESC, w.score DESC LIMIT 40")]
            summ: dict[str, Any] = {}
            for kind in (KIND_COPY, KIND_BASELINE):
                rows = [dict(r) for r in c.execute("SELECT * FROM cp_paper WHERE kind=? AND status<>'SKIPPED'", (kind,))]
                realized = sum(_num(r["pnl_usd"]) for r in rows if r["status"] != STATUS_OPEN)
                unreal = sum(position_pnl(r, mark_price=_num(r["mark_price"], _num(r["vwap"]))) for r in rows if r["status"] == STATUS_OPEN)
                done = [r for r in rows if r["status"] != STATUS_OPEN]
                summ[kind] = {
                    "trades": len(rows), "open": len(rows) - len(done), "closed": len(done), "realized_pnl": round(realized, 4),
                    "unrealized_pnl": round(unreal, 4), "total_pnl": round(realized + unreal, 4),
                    "win_rate": round(sum(1 for r in done if _num(r["pnl_usd"]) > 0) / len(done), 4) if done else None,
                    "deployed_usd": round(sum(_num(r["cost_usd"]) for r in rows), 2),
                    "avg_slippage": round(statistics.mean(_num(r["slippage"]) for r in rows), 4) if rows else None,
                    "avg_latency_s": round(statistics.mean(_num(r["latency_s"]) for r in rows if r["latency_s"] is not None), 1) if any(r["latency_s"] is not None for r in rows) else None,
                    "fees_usd": round(sum(_num(r["fee_usd"]) for r in rows), 4),
                }
            out["summary"] = summ
            out["gate"] = go_live_gate(db_path)
            out["skips"] = [{"reason": r["skip_reason"], "n": r["n"]} for r in c.execute(
                "SELECT skip_reason, COUNT(*) n FROM cp_paper WHERE status='SKIPPED' AND kind='COPY' GROUP BY 1 ORDER BY n DESC")]
            out["trades"] = [dict(r) for r in c.execute(
                "SELECT id, kind, wallet, name, title, outcome, category, leader_price, vwap, slippage, shares, cost_usd, fee_usd, latency_s, delay_s, "
                "status, skip_reason, pnl_usd, mark_price, proceeds_usd, shares_open, detect_ts, exec_ts, resolved_ts FROM cp_paper "
                "WHERE kind='COPY' AND detect_ts>=? ORDER BY detect_ts DESC LIMIT 80", (since,))]
            out["equity"] = {k: [[r["ts"], r["pnl_usd"]] for r in c.execute(
                "SELECT ts, pnl_usd FROM cp_equity WHERE kind=? AND ts>=? ORDER BY ts", (k, since))] for k in (KIND_COPY, KIND_BASELINE)}
    except sqlite3.Error as exc:
        out["error"] = str(exc)
    return out


# ====================================================================== entrypoint
def read_env_flags(env_path: Path) -> dict[str, str]:
    """Only the three non-secret keys this process needs; the file's other values are never read into memory."""
    want = {"DRY_RUN", "LIVE_TRADING_ENABLED", "SQLITE_DB_PATH"}
    out: dict[str, str] = {}
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in want:
                out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def assert_dry_run(flags: dict[str, str]) -> None:
    if flags.get("DRY_RUN", "True").lower() not in ("true", "1", "yes") or flags.get("LIVE_TRADING_ENABLED", "False").lower() in ("true", "1", "yes"):
        raise SystemExit("copypaper refuses to run: .env must have DRY_RUN=True and LIVE_TRADING_ENABLED=False")


async def _amain() -> None:
    base = Path(__file__).resolve().parent
    flags = read_env_flags(base / ".env")
    assert_dry_run(flags)
    db = Path(os.getenv("COPY_DB_PATH") or flags.get("SQLITE_DB_PATH") or base / "data" / "copytrader.db")
    if not db.is_absolute():
        db = base / db
    cfg = CopyConfig.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    eng = CopyPaperEngine(db, cfg)
    logger.info("PAPER copy-trader starting | db=%s | wallets<=%d | stake=$%.2f | delay=%d-%ds | max slippage=%.0fc | NO ORDERS EVER", db, cfg.max_wallets,
                cfg.stake_usd, cfg.delay_min_s, cfg.delay_max_s, cfg.max_slippage * 100)
    import signal

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, eng.stop.set)
        except NotImplementedError:
            pass
    await eng.run()


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
