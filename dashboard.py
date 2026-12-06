"""Local FastAPI dark-mode dashboard (127.0.0.1:8000) for live arb monitoring, slippage ledger, and kill switch."""

from __future__ import annotations

import asyncio
from contextlib import closing
import base64
from collections import deque
import csv
import json
import logging
import secrets
import sqlite3
import threading
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import httpx
from pydantic import BaseModel

from config import HARD_MAX_TOTAL_TRADE_USD, Settings, persist_env_updates
from active_bets import backfill_trade_history, fetch_trade_history, fetch_sqlite_activity, fetch_sqlite_trades, reconcile_active_bets
from executor import ArbExecutor
from report import generate_report
from scanner import ArbScanner
from venues.polymarket import PUSD_CONTRACT_ADDRESS

logger = logging.getLogger(__name__)

import hashlib as _hashlib  # noqa: E402

try:
    with open(__file__, "rb") as _fh:
        APP_VERSION = _hashlib.sha1(_fh.read()).hexdigest()[:10]
except OSError:  # pragma: no cover
    APP_VERSION = "dev"


class LiveLogHandler(logging.Handler):
    """Thread-safe ring buffer capturing bot search/price/execution logs for the live dashboard."""

    def __init__(self, maxlen: int = 200) -> None:
        super().__init__(level=logging.INFO)
        self._buf: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.last_search_ts: float | None = None
        self.last_price_ts: float | None = None

    def emit(self, record: logging.LogRecord) -> None:
        name = record.name or ""
        if name.startswith("httpx") or name.startswith("httpcore") or name.startswith("uvicorn"):
            return
        msg = record.getMessage()
        low_msg = msg.lower()
        if "matcher" in name or "market discovery" in low_msg or "catalog" in low_msg:
            cat = "SEARCH"
            self.last_search_ts = record.created
        elif "executor" in name:
            cat = "TRADE"
        elif "scanner" in name or "venues." in name or "price sync" in low_msg:
            cat = "PRICE"
            self.last_price_ts = record.created
        else:
            cat = "SYSTEM"
        entry = {
            "ts": float(record.created),
            "level": record.levelname,
            "logger": name,
            "category": cat,
            "msg": msg[:420],
        }
        with self._lock:
            self._buf.appendleft(entry)

    def recent(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._buf)[:limit]


LIVE_LOG_BUFFER = LiveLogHandler(maxlen=200)


def install_live_log_handler() -> LiveLogHandler:
    """Attach ``LIVE_LOG_BUFFER`` once to the root logger."""
    root = logging.getLogger()
    if LIVE_LOG_BUFFER not in root.handlers:
        root.addHandler(LIVE_LOG_BUFFER)
    return LIVE_LOG_BUFFER

TRANSFER_TOPIC0 = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
POLYGON_LOGS_RPC_URL = "https://polygon-bor-rpc.publicnode.com"
SX_ROLLUP_RPC_URL = "https://rpc-rollup.sx.technology"
SX_ROLLUP_USDC_CONTRACT = "0x6629Ce1Cf35Cc1329ebB4F63202F3f197b3F050B"


async def fetch_erc20_transfer_history(
    http_client: httpx.AsyncClient,
    *,
    rpc_url: str,
    token_address: str,
    watch_addresses: list[str],
    venue: str,
    symbol: str,
    explorer_base: str,
    lookback_blocks: int = 47500,
    chunk_size: int = 9500,
    block_time_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Query recent ERC-20 ``Transfer`` logs (deposits & withdrawals) via JSON-RPC ``eth_getLogs``."""
    clean_addrs = [
        a.strip().lower()
        for a in dict.fromkeys(watch_addresses)
        if a and a.strip().startswith("0x") and len(a.strip()) == 42
    ]
    if not clean_addrs:
        return []

    padded_addrs = ["0x" + ("0" * 24) + a[2:] for a in clean_addrs]
    pad_to_addr = {p: a for p, a in zip(padded_addrs, clean_addrs)}

    blk_resp = await http_client.post(
        rpc_url, json={"jsonrpc": "2.0", "id": 1, "method": "eth_blockNumber", "params": []}
    )
    blk_resp.raise_for_status()
    latest_blk = int(blk_resp.json()["result"], 16)
    start_blk = max(0, latest_blk - lookback_blocks)
    chunks = [
        (b, min(latest_blk, b + chunk_size - 1))
        for b in range(start_blk, latest_blk + 1, chunk_size)
    ]

    async def _query_chunk(from_b: int, to_b: int, direction: str) -> list[tuple[str, dict[str, Any]]]:
        topics = (
            [TRANSFER_TOPIC0, None, padded_addrs]
            if direction == "DEPOSIT"
            else [TRANSFER_TOPIC0, padded_addrs]
        )
        try:
            r = await http_client.post(
                rpc_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "eth_getLogs",
                    "params": [
                        {
                            "fromBlock": hex(from_b),
                            "toBlock": hex(to_b),
                            "address": token_address,
                            "topics": topics,
                        }
                    ],
                },
            )
            logs = r.json().get("result") or []
            return [(direction, lg) for lg in logs if isinstance(lg, dict)]
        except Exception:
            return []

    coros = [
        _query_chunk(fb, tb, direction)
        for fb, tb in chunks
        for direction in ("DEPOSIT", "WITHDRAWAL")
    ]
    chunk_results = await asyncio.gather(*coros)
    raw_events = [item for sub in chunk_results for item in sub]
    if not raw_events:
        return []

    unique_blocks = sorted({str(lg.get("blockNumber")) for _, lg in raw_events if lg.get("blockNumber")})
    block_ts: dict[str, float] = {}

    async def _fetch_blk_ts(blk_hex: str) -> None:
        try:
            br = await http_client.post(
                rpc_url,
                json={"jsonrpc": "2.0", "id": 1, "method": "eth_getBlockByNumber", "params": [blk_hex, False]},
            )
            ts_hex = ((br.json().get("result")) or {}).get("timestamp")
            if isinstance(ts_hex, str):
                block_ts[blk_hex] = float(int(ts_hex, 16))
        except Exception:
            pass

    await asyncio.gather(*(_fetch_blk_ts(bh) for bh in unique_blocks))

    now = time.time()
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for direction, lg in raw_events:
        tx_hash = str(lg.get("transactionHash") or "")
        log_idx = str(lg.get("logIndex") or "0")
        blk_hex = str(lg.get("blockNumber") or "0x0")
        blk_num = int(blk_hex, 16)
        topics = lg.get("topics") or []
        matched_topic = str(topics[2] if direction == "DEPOSIT" and len(topics) > 2 else topics[1] if len(topics) > 1 else "").lower()
        wallet_addr = pad_to_addr.get(matched_topic, clean_addrs[0])
        amount = int(str(lg.get("data") or "0x0"), 16) / 1e6
        ts = block_ts.get(blk_hex, now - max(0, latest_blk - blk_num) * block_time_sec)
        dedup[(tx_hash, log_idx)] = {
            "venue": venue,
            "symbol": symbol,
            "direction": direction,
            "amount_usd": amount,
            "address": wallet_addr,
            "ts": ts,
            "tx_hash": tx_hash,
            "explorer_url": f"{explorer_base}{tx_hash}" if tx_hash else "",
            "block_number": blk_num,
        }

    events = list(dedup.values())
    events.sort(key=lambda item: (item["ts"], item["block_number"]), reverse=True)
    return events


class KillSwitchRequest(BaseModel):
    engaged: bool
    reason: str = "dashboard_toggle"


class AuthUnlockRequest(BaseModel):
    pin: str


class ModeSwitchRequest(BaseModel):
    live: bool


class ConfigUpdateRequest(BaseModel):
    min_stake_per_leg_usd: float | None = None
    max_stake_per_leg_usd: float | None = None
    max_total_stake_usd: float | None = None
    min_net_margin: float | None = None
    max_net_margin: float | None = None
    max_daily_realized_loss_usd: float | None = None
    max_slippage_bps: float | None = None


class QuarantineClearRequest(BaseModel):
    match_key: str = ""


def _load_recent_executions_from_storage(settings: Settings, limit: int = 50) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if settings.sqlite_db_path.exists():
        try:
            with sqlite3.connect(settings.sqlite_db_path) as con:
                con.row_factory = sqlite3.Row
                cols = {r[1] for r in con.execute("PRAGMA table_info(executions)")}
                if cols:
                    for r in con.execute(
                        "SELECT * FROM executions ORDER BY trigger_ts_ms DESC LIMIT ?", (limit,)
                    ):
                        rows.append(dict(r))
        except Exception:
            pass

    if not rows and settings.trades_csv_path.exists():
        try:
            with settings.trades_csv_path.open("r", encoding="utf-8", newline="") as fh:
                all_rows = list(csv.DictReader(fh))
                rows = list(reversed(all_rows[-limit:]))
        except Exception:
            pass

    return rows


_VENUE_SHORT = {"polymarket": "Poly", "poly": "Poly", "sxbet": "SX", "sx": "SX", "betdex": "BetDEX", "limitless": "Limitless"}


def venue_pair_label(v1: Any, v2: Any) -> str:
    """``venue_a ↔ venue_b`` label for ledger rows (legacy rows without venues are Poly↔SX)."""
    a = _VENUE_SHORT.get(str(v1 or "").strip().lower(), str(v1 or "").strip())
    b = _VENUE_SHORT.get(str(v2 or "").strip().lower(), str(v2 or "").strip())
    if not a and not b:
        return "Poly↔SX"
    return f"{a or '?'}↔{b or '?'}"


def fetch_xvenue_fills(db_path: Any, limit: int = 50) -> list[dict[str, Any]]:
    """Recent simulated cross-venue fills from ``xv_sim_fills`` (empty if the table does not exist yet)."""
    import sqlite3 as _sq

    try:
        with _sq.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0) as c:
            c.row_factory = _sq.Row
            rows = c.execute(
                "SELECT ts, venue_a, venue_b, event_title, leg_a, leg_b, net_margin, gross_margin, max_usd_size, "
                "stake_usd, expected_profit_usd, sport, market_family FROM xv_sim_fills ORDER BY ts DESC LIMIT ?",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
    except _sq.Error:
        return []
    out = []
    for r in rows:
        d = dict(r)
        d["venue_pair"] = venue_pair_label(d["venue_a"], d["venue_b"])
        d["time_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(d["ts"]))
        out.append(d)
    return out


class DashboardState:
    """Shared read-only state provider for the FastAPI dashboard off the hot tick path."""

    def __init__(
        self,
        settings: Settings,
        scanner: ArbScanner,
        executor: ArbExecutor,
        matcher: Any | None = None,
    ) -> None:
        self.settings = settings
        self.scanner = scanner
        self.executor = executor
        self.matcher = matcher
        self.xvenue: Any | None = None  # MultiVenueEngine (dry-run), attached by main.py when enabled
        self.balances: dict[str, float | None] = {"poly_usdc": None, "sx_usdc": None}
        from balances import VenueBalanceStore

        self.bal_store = VenueBalanceStore(settings.sqlite_db_path)
        # Seed legacy keys from the persisted last-good values so a restart never shows "$--"
        self.balances["poly_usdc"] = self.bal_store.get("polymarket")
        self.balances["sx_usdc"] = self.bal_store.get("sxbet")
        self._last_extra_balance_refresh: float = 0.0
        self._bdx_bal_adapter: Any | None = None
        self._paper_cache: tuple[float, dict[str, Any]] | None = None
        self._last_balance_refresh: float = 0.0
        self._balance_refresh_task: asyncio.Task[Any] | None = None
        self.sx_wallet: str = ""
        self.transfers: list[dict[str, Any]] = []
        self._last_transfer_refresh: float = 0.0
        self._cached_report: Any | None = None
        self._last_report_refresh: float = 0.0

    async def refresh_transfers(self) -> list[dict[str, Any]]:
        """Refresh recent Polygon pUSD & SX Rollup USDC deposits/withdrawals (cached 60s)."""
        now = time.time()
        if (now - self._last_transfer_refresh) < 60.0:
            return self.transfers
        self._last_transfer_refresh = now

        poly_addrs = [a for a in (self.settings.poly_funder_address,) if a]
        sx_addrs = [a for a in (self.settings.sx_safe_address, self.sx_wallet) if a]

        async def _safe_poly() -> list[dict[str, Any]]:
            try:
                return await fetch_erc20_transfer_history(
                    self.executor.http,
                    rpc_url=POLYGON_LOGS_RPC_URL,
                    token_address=PUSD_CONTRACT_ADDRESS,
                    watch_addresses=poly_addrs,
                    venue="Polymarket",
                    symbol="pUSD",
                    explorer_base="https://polygonscan.com/tx/",
                    lookback_blocks=47500,
                    chunk_size=9500,
                    block_time_sec=2.0,
                )
            except Exception:
                return []

        async def _safe_sx() -> list[dict[str, Any]]:
            try:
                return await fetch_erc20_transfer_history(
                    self.executor.http,
                    rpc_url=SX_ROLLUP_RPC_URL,
                    token_address=SX_ROLLUP_USDC_CONTRACT,
                    watch_addresses=sx_addrs,
                    venue="SX Bet",
                    symbol="USDC",
                    explorer_base="https://explorerl2.sx.technology/tx/",
                    lookback_blocks=200000,
                    chunk_size=200000,
                    block_time_sec=2.0,
                )
            except Exception:
                return []

        poly_ev, sx_ev = await asyncio.gather(_safe_poly(), _safe_sx())
        merged = poly_ev + sx_ev
        merged.sort(key=lambda item: (item["ts"], item["block_number"]), reverse=True)
        self.transfers = merged[:25]
        return self.transfers

    async def refresh_balances(self) -> dict[str, float | None]:
        """Refresh USDC balances off the hot path (cached 30s)."""
        now = time.time()
        if (now - self._last_balance_refresh) < 30.0:
            return self.balances
        self._last_balance_refresh = now

        if self.settings.sx_api_key:
            try:
                resp = await self.executor.http.get(
                    f"{self.settings.sx_api_url}/user/balance-v3",
                    headers={"x-sx-api-key": self.settings.sx_api_key},
                )
                if resp.status_code == 200:
                    bals = (resp.json().get("data") or {}).get("balances") or []
                    for b in bals:
                        if isinstance(b, dict) and b.get("wallet"):
                            self.sx_wallet = str(b["wallet"])
                            break
                    self.balances["sx_usdc"] = sum(
                        max(0.0, (float(b.get("availableAmount") or 0) + float(b.get("pendingAvailableAmount") or 0)) / 1e6)
                        for b in bals
                        if isinstance(b, dict)
                    )
                    self.bal_store.update("sxbet", float(self.balances["sx_usdc"] or 0.0), "sx /user/balance-v3")
                else:
                    self.bal_store.mark_error("sxbet", f"HTTP {resp.status_code}")
            except Exception as exc:
                self.bal_store.mark_error("sxbet", type(exc).__name__)

        if self.settings.poly_private_key and (now - getattr(self, "_last_poly_balance_refresh", 0.0)) >= 120.0:
            self._last_poly_balance_refresh = now
            try:
                from venues.polymarket import fetch_clob_collateral_balance

                def _get_poly_bal() -> float:
                    client = self.executor._ensure_clob_client()
                    info = fetch_clob_collateral_balance(
                        client,
                        signature_type=self.settings.poly_signature_type,
                        funder_address=self.settings.poly_funder_address,
                        refresh_allowance=False,
                    )
                    return float(info.get("balance_usd") or 0.0)

                self.balances["poly_usdc"] = await asyncio.to_thread(_get_poly_bal)
                self.bal_store.update("polymarket", float(self.balances["poly_usdc"] or 0.0), "poly CLOB collateral")
            except Exception as exc:
                self.bal_store.mark_error("polymarket", type(exc).__name__)

        if now - self._last_extra_balance_refresh >= 120.0:
            self._last_extra_balance_refresh = now
            await self._refresh_new_venue_balances()

        try:
            await asyncio.wait_for(self.refresh_transfers(), timeout=3.5)
        except Exception:
            pass
        self.executor.update_cached_balances(self.balances.get("poly_usdc"), self.balances.get("sx_usdc"))
        return self.balances

    async def _refresh_new_venue_balances(self) -> None:
        """BetDEX (authenticated wallet) + Limitless (public Base USDC balanceOf). Failures keep last good value."""
        from balances import fetch_base_usdc_balance, fetch_betdex_balance

        try:
            if self._bdx_bal_adapter is None:
                from venues.betdex import BetDexAdapter

                self._bdx_bal_adapter = BetDexAdapter()
            if self._bdx_bal_adapter.enabled:
                bal = await asyncio.wait_for(fetch_betdex_balance(self._bdx_bal_adapter), timeout=15.0)
                self.bal_store.update("betdex", bal, "betdex /wallets/{id}")
            else:
                self.bal_store.mark_error("betdex", "BETDEX_* credentials not set")
        except Exception as exc:
            self.bal_store.mark_error("betdex", f"{type(exc).__name__}: {exc}"[:120])
        addr = self.settings.limitless_wallet_address
        if addr:
            try:
                bal = await asyncio.wait_for(fetch_base_usdc_balance(addr), timeout=15.0)
                self.bal_store.update("limitless", bal, "Base USDC balanceOf")
            except Exception as exc:
                self.bal_store.mark_error("limitless", f"{type(exc).__name__}: {exc}"[:120])
        else:
            self.bal_store.mark_error("limitless", "LIMITLESS_WALLET_ADDRESS not set")

    def paper_summary(self) -> dict[str, Any]:
        """Paper bankroll + simulated P&L across Poly<->SX dry-run fills and 4-venue simulated fills (cached 15s)."""
        now = time.time()
        if self._paper_cache and now - self._paper_cache[0] < 15.0:
            return self._paper_cache[1]
        by_pair: dict[str, dict[str, float]] = {}
        since = self._paper_start_ts()
        try:
            with sqlite3.connect(f"file:{self.settings.sqlite_db_path}?mode=ro", uri=True, timeout=3.0) as c:
                n, pnl = c.execute(
                    "SELECT COUNT(*), COALESCE(SUM(expected_locked_profit_usd),0) FROM executions "
                    "WHERE mode='DRY_RUN' AND status IN ('BOTH_FILLED','BOTH_FILLED_RECOVERED') AND trigger_ts_ms >= ?",
                    (int(since * 1000),),
                ).fetchone()
                by_pair["Poly↔SX"] = {"fills": int(n or 0), "pnl_usd": float(pnl or 0.0)}
                try:
                    for va, vb, n2, p2 in c.execute(
                        "SELECT venue_a, venue_b, COUNT(*), COALESCE(SUM(expected_profit_usd),0) FROM xv_sim_fills "
                        "WHERE ts >= ? GROUP BY 1,2",
                        (since,),
                    ):
                        by_pair[venue_pair_label(va, vb)] = {"fills": int(n2 or 0), "pnl_usd": float(p2 or 0.0)}
                except sqlite3.Error:
                    pass
        except sqlite3.Error:
            pass
        total_pnl = sum(v["pnl_usd"] for v in by_pair.values())
        try:
            from simcompare import summary as _mt_summary

            maker_taker = _mt_summary(self.settings.sqlite_db_path, since)
        except Exception:
            maker_taker = {}
        out = {
            "since_ts": since,
            "start_usd": float(self.settings.paper_bankroll_usd),
            "sim_pnl_usd": round(total_pnl, 4),
            "bankroll_usd": round(float(self.settings.paper_bankroll_usd) + total_pnl, 4),
            "sim_fills": int(sum(v["fills"] for v in by_pair.values())),
            "by_venue_pair": by_pair,
            "maker_taker": maker_taker,
        }
        self._paper_cache = (now, out)
        return out

    def _paper_start_ts(self) -> float:
        """Paper bankroll epoch: PAPER_START_TS env, else persisted first-seen time (old dry-run history excluded)."""
        cached = getattr(self, "_paper_since", None)
        if cached:
            return cached
        import os as _os

        env_ts = _os.getenv("PAPER_START_TS", "").strip()
        if env_ts:
            try:
                self._paper_since = float(env_ts)
                return self._paper_since
            except ValueError:
                pass
        ts = time.time()
        try:
            with closing(sqlite3.connect(self.settings.sqlite_db_path, timeout=3.0)) as c, c:
                c.execute("CREATE TABLE IF NOT EXISTS engine_state (key TEXT PRIMARY KEY, value TEXT, updated_at_ts REAL)")
                row = c.execute("SELECT value FROM engine_state WHERE key='paper_start_ts'").fetchone()
                if row:
                    ts = float(row[0])
                else:
                    c.execute("INSERT INTO engine_state VALUES ('paper_start_ts', ?, ?)", (str(ts), ts))
        except (sqlite3.Error, ValueError):
            pass
        self._paper_since = ts
        return ts

    def discovery_live(self, now: float) -> dict[str, Any]:
        """Truthful discovery clock: running-for when a cycle is in flight, otherwise a real countdown."""
        ds = getattr(self.matcher, "discovery_stats", {}) or {}
        in_prog = bool(ds.get("discovery_in_progress"))
        started = float(ds.get("discovery_started_at") or 0.0)
        nxt = float(getattr(self.matcher, "next_discovery_ts", 0.0) or 0.0)
        last_at = float(ds.get("last_discovery_at") or 0.0)
        return {
            "in_progress": in_prog,
            "running_for_s": round(now - started, 1) if in_prog and started else None,
            "last_discovery_at": last_at or None,
            "last_discovery_age_s": round(now - last_at, 1) if last_at else None,
            "next_discovery_in_s": None if in_prog else (max(0, int(round(nxt - now))) if nxt else None),
            "new_pairs_last_cycle": int(ds.get("new_pairs_last_cycle") or 0),
            "dropped_pairs_last_cycle": int(ds.get("dropped_pairs_last_cycle") or 0),
            "last_duration_s": ds.get("last_discovery_duration_sec"),
            "cycles_completed": int(ds.get("discovery_cycles_completed") or 0),
            "cycles_failed": int(ds.get("discovery_cycles_failed") or 0),
            "last_error": ds.get("last_discovery_error") or "",
        }

    def venue_pair_overview(self, markets: list[dict[str, Any]], now: float) -> dict[str, Any]:
        """Active / synced / best-net per venue pair (all 6) + per-venue health."""
        ps = [m for m in markets if m.get("venue_pair", "Poly↔SX") == "Poly↔SX"]
        ps_synced = [m for m in ps if m.get("is_non_stale") and (m.get("poly_ask") or 0) > 0 and (m.get("sx_odds") or 0) > 1]
        best = max((float(m.get("net_margin_pct") or -999) for m in ps_synced), default=None)
        pairs: dict[str, Any] = {
            "Poly↔SX": {"active": len(self.scanner._pairs), "synced": len(ps_synced), "best_net_margin_pct": None if best is None else round(best, 3)}
        }
        health: dict[str, Any] = {
            "Poly": {"ok": bool(self.scanner._venue_ready.get("polymarket")), "live_capable": True},
            "SX": {"ok": bool(self.scanner._venue_ready.get("sxbet")), "live_capable": True,
                   "refresh_timeouts": dict(getattr(self.scanner, "venue_refresh_timeouts", {}) or {})},
        }
        eng = self.xvenue
        if eng is not None:
            pairs.update(eng.venue_pair_stats(now))
            for k, v in eng.venue_health().items():
                health.setdefault(k, {}).update({"engine": v})
                if k in {"BetDEX", "Limitless"}:
                    health[k].update(ok=v["ok"], live_capable=False)
        for lbl in ("Poly↔SX", "Poly↔BetDEX", "SX↔BetDEX", "Poly↔Limitless", "SX↔Limitless", "BetDEX↔Limitless"):
            pairs.setdefault(lbl, {"active": 0, "synced": 0, "best_net_margin_pct": None})
        new24 = self.new_pairs_24h()
        for lbl, v in pairs.items():
            v["new_pairs_24h"] = int(new24.get(lbl, 0))
        return {
            "new_pairs_24h_total": int(sum(new24.values())),
            "pairs": pairs,
            "total_active": int(sum(v["active"] for v in pairs.values())),
            "total_synced": int(sum(v["synced"] for v in pairs.values())),
            "health": health,
        }

    def new_pairs_24h(self) -> dict[str, int]:
        """Pairs first matched in the last 24h per venue pair (matched_pairs + xv_pairs), cached 60s."""
        now = time.time()
        cached = getattr(self, "_new24_cache", None)
        if cached and now - cached[0] < 60.0:
            return cached[1]
        out: dict[str, int] = {}
        try:
            with sqlite3.connect(f"file:{self.settings.sqlite_db_path}?mode=ro", uri=True, timeout=3.0) as c:
                out["Poly↔SX"] = int(c.execute("SELECT COUNT(*) FROM matched_pairs WHERE matched_at_ts >= ?", (now - 86400,)).fetchone()[0])
                try:
                    for va, vb, n in c.execute("SELECT venue_a, venue_b, COUNT(*) FROM xv_pairs WHERE matched_ts >= ? GROUP BY 1,2", (now - 86400,)):
                        out[venue_pair_label(va, vb)] = int(n)
                except sqlite3.Error:
                    pass
        except sqlite3.Error:
            pass
        self._new24_cache = (now, out)
        return out

    def record_metrics(self, now: float | None = None) -> int:
        """Persist one time-series point per venue pair (charts). Returns rows written."""
        now = now or time.time()
        markets = self._poly_sx_rows()
        ov = self.venue_pair_overview(markets, now)
        rows = [(round(now, 1), lbl, int(v["active"]), int(v["synced"]), v["best_net_margin_pct"]) for lbl, v in ov["pairs"].items()]
        rows.append((round(now, 1), "ALL", ov["total_active"], ov["total_synced"], None))
        try:
            from dbutil import write_conn

            with write_conn(self.settings.sqlite_db_path) as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS dash_metrics (ts REAL, venue_pair TEXT, active INTEGER, synced INTEGER, "
                    "best_net_margin_pct REAL, PRIMARY KEY (ts, venue_pair))"
                )
                c.executemany("INSERT OR REPLACE INTO dash_metrics VALUES (?,?,?,?,?)", rows)
                c.execute("DELETE FROM dash_metrics WHERE ts < ?", (now - 3 * 86400,))
        except sqlite3.Error as exc:
            logger.warning("dash_metrics write failed: %s", exc)
            return 0
        return len(rows)

    def _poly_sx_rows(self) -> list[dict[str, Any]]:
        rows = self.scanner.get_dashboard_markets_snapshot()
        for m in rows:
            m.setdefault("venue_pair", "Poly↔SX")
        return rows

    def charts_payload(self, hours: float = 24.0) -> dict[str, Any]:
        since = time.time() - max(1.0, float(hours)) * 3600.0
        series: dict[str, list[list[Any]]] = {}
        breakdown: dict[str, dict[str, Any]] = {}
        thr = float(self.settings.min_net_margin) * 100.0
        try:
            with sqlite3.connect(f"file:{self.settings.sqlite_db_path}?mode=ro", uri=True, timeout=3.0) as c:
                try:
                    for ts, lbl, act, syn, best in c.execute(
                        "SELECT ts, venue_pair, active, synced, best_net_margin_pct FROM dash_metrics WHERE ts >= ? ORDER BY ts",
                        (since,),
                    ):
                        series.setdefault(lbl, []).append([ts, act, syn, best])
                except sqlite3.Error:
                    pass
                n, q = c.execute(
                    "SELECT COUNT(*), SUM(peak_net_margin >= ?) FROM arb_events WHERE arb_start_ts >= ?", (thr / 100.0, since)
                ).fetchone()
                breakdown["Poly↔SX"] = {"windows": int(n or 0), "qualifying_windows": int(q or 0)}
                try:
                    for va, vb, n2, q2 in c.execute(
                        "SELECT venue_a, venue_b, COUNT(*), SUM(peak_net_margin >= ?) FROM xv_arb_events WHERE start_ts >= ? GROUP BY 1,2",
                        (thr / 100.0, since),
                    ):
                        breakdown[venue_pair_label(va, vb)] = {"windows": int(n2 or 0), "qualifying_windows": int(q2 or 0)}
                except sqlite3.Error:
                    pass
        except sqlite3.Error:
            pass
        paper = self.paper_summary()
        for lbl in ("Poly↔SX", "Poly↔BetDEX", "SX↔BetDEX", "Poly↔Limitless", "SX↔Limitless", "BetDEX↔Limitless"):
            b = breakdown.setdefault(lbl, {"windows": 0, "qualifying_windows": 0})
            pp = paper["by_venue_pair"].get(lbl, {})
            b["sim_fills"] = int(pp.get("fills") or 0)
            b["sim_pnl_usd"] = round(float(pp.get("pnl_usd") or 0.0), 4)
        return {"hours": hours, "threshold_pct": thr, "series": series, "breakdown": breakdown, "paper": paper}

    def trigger_background_refresh(self) -> None:
        """Kick off balance/transfer refresh in the background so HTTP/WS snapshots never stall."""
        now = time.time()
        if (now - self._last_balance_refresh) < 30.0:
            return
        if self._balance_refresh_task is not None and not self._balance_refresh_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._balance_refresh_task = loop.create_task(self.refresh_balances())

    def discovery_status(self, now_ts: float | None = None) -> dict[str, Any]:
        """24/7 discovery, Gemini worker and quote-refresh telemetry (timestamps, ages, counts)."""
        now = now_ts if now_ts is not None else time.time()
        ds = dict(getattr(self.matcher, "discovery_stats", {}) or {})

        def _age(ts: float) -> float | None:
            return round(now - ts, 1) if ts and ts > 0 else None

        ds["last_discovery_age_sec"] = _age(float(ds.get("last_discovery_ts") or 0.0))
        ds["last_gemini_batch_age_sec"] = _age(float(ds.get("last_gemini_batch_ts") or 0.0))
        ds["next_discovery_ts"] = float(getattr(self.matcher, "next_discovery_ts", 0.0) or 0.0)
        ds["gemini_cooldown_remaining_sec"] = max(0.0, round(float(ds.get("gemini_cooldown_until") or 0.0) - now, 1))
        ds["quote_hot_refresh_sec"] = float(self.settings.quote_hot_refresh_sec)
        ds["quote_hot_tier_size"] = int(self.settings.quote_hot_tier_size)
        ds["quote_full_refresh_sec"] = float(self.settings.quote_full_refresh_sec)
        ds["last_hot_refresh_age_sec"] = _age(float(getattr(self.scanner, "last_hot_refresh_ts", 0.0) or 0.0))
        ds["last_full_refresh_age_sec"] = _age(float(getattr(self.scanner, "last_full_refresh_ts", 0.0) or 0.0))
        ds["last_full_refresh_duration_sec"] = float(getattr(self.scanner, "last_full_refresh_duration_sec", 0.0) or 0.0)
        ds["tracked_pairs"] = len(getattr(self.scanner, "_pairs", {}) or {})
        return ds

    def build_snapshot(self) -> dict[str, Any]:
        """Shared snapshot: rebuilt at most once per second no matter how many WS clients / tabs are connected."""
        now = time.time()
        cached = getattr(self, "_snap_cache", None)
        if cached is not None and now - cached[0] < 1.0:
            snap = dict(cached[1])
            snap["status"] = dict(snap["status"])  # callers mutate status (pin_unlocked)
            return snap
        snap = self._build_snapshot_uncached()
        self._snap_cache = (now, snap)
        out = dict(snap)
        out["status"] = dict(snap["status"])
        return out

    def _build_snapshot_uncached(self) -> dict[str, Any]:
        """Return complete dashboard JSON snapshot without blocking the scanner."""
        geo_blocked = self.executor.geoblock_info.get("blocked")
        if geo_blocked is True:
            geo_label = "BLOCKED"
        elif geo_blocked is False:
            geo_label = "ALLOWED"
        else:
            geo_label = "UNKNOWN"

        markets = self._poly_sx_rows()
        for m in markets:
            m["leg_a"] = {"venue": "Poly", "selection": m.get("poly_outcome"), "price": m.get("poly_ask"), "kind": "prob", "url": m.get("poly_url")}
            m["leg_b"] = {"venue": "SX", "selection": m.get("sx_target_outcome_name"), "price": m.get("sx_odds"), "kind": "back_decimal", "url": m.get("sx_url")}
            m["has_quotes"] = bool((m.get("poly_ask") or 0) > 0 and (m.get("sx_odds") or 0) > 1)
        poly_sx_markets = list(markets)
        if self.xvenue is not None:
            try:
                markets = markets + self.xvenue.market_rows()
            except Exception as exc:
                logger.warning("xvenue rows unavailable: %s", exc)
        snap_counts = self.scanner.peek_counters()

        ram_execs = self.executor.get_recent_records(50)
        storage_execs = _load_recent_executions_from_storage(self.settings, 50)
        seen_ids = {str(r.get("trade_id")) for r in ram_execs}
        executions = ram_execs + [r for r in storage_execs if str(r.get("trade_id")) not in seen_ids]
        executions = executions[:50]

        pair_map = self.scanner._pairs
        for row in executions:
            mk = str(row.get("match_key") or "")
            pair = pair_map.get(mk)
            if not row.get("sx_target_outcome_name"):
                row["sx_target_outcome_name"] = pair.sx_target_outcome_name if pair is not None else f"Side {row.get('sx_side', '?')}"
            if not row.get("poly_question") and pair is not None:
                row["poly_question"] = pair.poly_question
            if not row.get("sx_match_desc") and pair is not None:
                row["sx_match_desc"] = f"{pair.sx_outcome_one} vs {pair.sx_outcome_two} (t={pair.sx_market_type}, line={pair.sx_line})"

        quarantined = list(self.scanner.get_quarantined_pairs_snapshot())
        seen_q_keys = {str(q.get("match_key") or "") for q in quarantined}
        if self.settings.sqlite_db_path.exists():
            try:
                with sqlite3.connect(self.settings.sqlite_db_path) as con:
                    q_rows = con.execute(
                        "SELECT match_key, status, reason, payload_json, quarantined_at_ts FROM quarantined_pairs ORDER BY quarantined_at_ts DESC LIMIT 50"
                    ).fetchall()
                    for qmk, qst, qrsn, qpj, qts in q_rows:
                        if str(qmk) in seen_q_keys:
                            continue
                        try:
                            pd = json.loads(qpj) if qpj else {}
                        except Exception:
                            pd = {}
                        quarantined.append({
                            "match_key": qmk,
                            "event_title": pd.get("event_title", ""),
                            "sport": pd.get("sport", ""),
                            "market_family": pd.get("market_family", ""),
                            "poly_question": pd.get("poly_question", ""),
                            "poly_outcome": pd.get("poly_outcome", ""),
                            "sx_event": f"{pd.get('sx_outcome_one', '')} vs {pd.get('sx_outcome_two', '')}",
                            "sx_target_outcome_name": pd.get("sx_target_outcome_name", ""),
                            "sx_line": pd.get("sx_line"),
                            "status": qst,
                            "reason": qrsn,
                            "ts": qts,
                        })
            except Exception:
                pass

        now_ts = time.time()
        if self._cached_report is None or (now_ts - self._last_report_refresh) >= 15.0:
            self._cached_report = generate_report(self.settings)
            self._last_report_refresh = now_ts
        rep = self._cached_report
        day_start_ms = int((now_ts - (now_ts % 86400.0)) * 1000)
        locked_pnl = sum(
            float(e.get("expected_locked_profit_usd") or 0.0)
            for e in executions
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED", "BAILOUT_UNWOUND"} and e.get("mode") == "LIVE"
        )
        today_live_pnl = sum(
            float(e.get("expected_locked_profit_usd") or 0.0)
            for e in executions
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED", "BAILOUT_UNWOUND"}
            and e.get("mode") == "LIVE"
            and int(e.get("trigger_ts_ms") or 0) >= day_start_ms
        )
        dry_pnl = sum(
            float(e.get("expected_locked_profit_usd") or 0.0)
            for e in executions
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"} and e.get("mode") == "DRY_RUN"
        )
        live_execs = [e for e in executions if e.get("mode") == "LIVE"]
        bets_both_filled_live = sum(
            1 for e in live_execs if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"}
        )
        live_fills_today = sum(
            1
            for e in live_execs
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"}
            and int(e.get("trigger_ts_ms") or 0) >= day_start_ms
        )
        bets_placed_live = sum(
            1
            for e in live_execs
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED", "BAILOUT_UNWOUND", "UNHEDGED_CRITICAL"}
        )
        bets_placed_dry = sum(
            1 for e in executions if e.get("mode") == "DRY_RUN" and e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"}
        )

        family_counts: dict[str, int] = {}
        for m in markets:
            fam = str(m.get("market_family") or "MONEYLINE_2WAY")
            family_counts[fam] = family_counts.get(fam, 0) + 1
            ps = str(m.get("period_scope") or "")
            if ps and ps not in {"FULL_INCL_OT", "FULL_REGULATION"}:
                family_counts["PERIOD_SCOPE"] = family_counts.get("PERIOD_SCOPE", 0) + 1

        sx_cli = getattr(self.scanner, "sx_client", None)
        poly_cli = getattr(self.scanner, "poly_client", None)
        active_sports_count = int(getattr(sx_cli, "active_sports_count", 0) or 0)
        active_leagues_count = int(getattr(sx_cli, "active_leagues_count", 0) or 0)
        ws_sockets_open = int(getattr(poly_cli, "ws_sockets_open", 0) or 0)
        last_disc = float(getattr(self.matcher, "last_discovery_ts", 0.0) or LIVE_LOG_BUFFER.last_search_ts or 0.0)
        interval_sec = float(self.settings.discovery_interval_sec)
        next_disc = float(getattr(self.matcher, "next_discovery_ts", 0.0) or 0.0)
        if bool((getattr(self.matcher, "discovery_stats", {}) or {}).get("discovery_in_progress")):
            next_disc_in = None
        elif next_disc > 0.0:
            next_disc_in = max(0, int(round(next_disc - now_ts)))
        elif last_disc > 0.0:
            next_disc_in = max(0, int(round(last_disc + interval_sec - now_ts)))
        else:
            next_disc_in = None

        return {
            "ts": now_ts,
            "status": {
                "mode": "LIVE TRADING" if self.executor.is_live_active else "DRY RUN",
                "dry_run": self.settings.dry_run,
                "live_trading_enabled": self.settings.live_trading_enabled,
                "kill_switch_engaged": self.executor.kill_switch_engaged,
                "kill_switch_reason": self.executor.kill_switch_reason,
                "kill_switch_ts": self.executor.kill_switch_ts,
                "pin_required": bool(self.settings.dashboard_admin_pin),
                "geoblock": geo_label,
                "geoblock_country": self.executor.geoblock_info.get("country", ""),
                "poly_usdc": self.balances.get("poly_usdc"),
                "sx_usdc": self.balances.get("sx_usdc"),
                "poly_ready": self.scanner._venue_ready.get("polymarket", False),
                "sx_ready": self.scanner._venue_ready.get("sxbet", False),
                "ticks_evaluated": snap_counts["ticks_evaluated"],
                "ticks_stale_skipped": snap_counts["ticks_stale_skipped"],
                "max_stake_per_leg_usd": self.settings.max_stake_per_leg_usd,
                "active_sports_count": active_sports_count,
                "active_leagues_count": active_leagues_count,
                "tracked_pairs_count": len(self.scanner._pairs),
                "ws_sockets_open": ws_sockets_open,
                "last_discovery_ts": last_disc,
                "next_discovery_in_sec": next_disc_in,
                "family_counts": family_counts,
                "discovery": self.discovery_status(now_ts),
                "discovery_live": self.discovery_live(now_ts),
                "venue_balances": self.bal_store.snapshot(now_ts),
                "paper": self.paper_summary(),
                "venue_pairs": self.venue_pair_overview(poly_sx_markets, now_ts),
            },
            "config": {
                "min_stake_per_leg_usd": self.settings.min_stake_per_leg_usd,
                "max_stake_per_leg_usd": self.settings.max_stake_per_leg_usd,
                "max_total_stake_usd": self.settings.max_total_stake_usd,
                "min_net_margin": self.settings.min_net_margin,
                "max_net_margin": self.settings.max_net_margin,
                "max_daily_realized_loss_usd": self.settings.max_daily_realized_loss_usd,
                "max_slippage_bps": self.settings.max_slippage_bps,
            },
            "preflight": self.executor.last_preflight,
            "family_counts": family_counts,
            "markets": markets,
            "quarantined_pairs": quarantined[:50],
            "price_history": self.scanner.get_price_history_snapshot([str(m.get("match_key") or "") for m in markets[:100]]),
            "executions": executions,
            "transfers": self.transfers,
            "logs": LIVE_LOG_BUFFER.recent(150),
            "log_meta": {
                "last_search_ts": LIVE_LOG_BUFFER.last_search_ts,
                "last_price_ts": LIVE_LOG_BUFFER.last_price_ts,
            },
            "wallets": {
                "poly_funder": self.settings.poly_funder_address,
                "sx_safe": self.settings.sx_safe_address,
                "sx_proxy": self.sx_wallet,
            },
            "analytics": {
                "active_matched_pairs": rep.active_matched_pairs,
                "total_logged_windows": rep.total_logged_windows,
                "net_positive_windows": rep.net_positive_windows,
                "windows_ge_500ms": rep.windows_ge_500ms,
                "windows_lt_200ms": rep.windows_lt_200ms,
                "avg_lifespan_ms": rep.duration_median_ms,
                "peak_net_roi_pct": rep.peak_net_roi_pct,
                "cumulative_live_pnl_usd": locked_pnl,
                "today_live_pnl_usd": today_live_pnl,
                "cumulative_dry_pnl_usd": dry_pnl,
                "bets_both_filled_live": bets_both_filled_live,
                "live_fills_today": live_fills_today,
                "bets_placed_live": bets_placed_live,
                "bets_placed_dry": bets_placed_dry,
                "total_executions": len(executions),
            },
        }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="app-version" content="__APP_VERSION__" />
  <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate" />
  <title>TickHedge · 4-Venue Console (Poly · SX · BetDEX · Limitless)</title>
  <style>
    :root {
      --bg: #050505;
      --card: #0A0A0A;
      --surface: #111113;
      --border: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(255, 255, 255, 0.16);
      --text: #FFFFFF;
      --muted: #8A8A93;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 16px 20px 32px; -webkit-font-smoothing: antialiased; }
    .container { max-width: 1520px; margin: 0 auto; }

    .cmd-bar {
      display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 16px; margin-bottom: 14px;
    }
    .cmd-left { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .brand { font-size: 14px; font-weight: 700; letter-spacing: -0.02em; color: #fff; margin-right: 4px; }
    .status-badge {
      display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px;
      font-size: 12px; font-weight: 700; border: 1px solid var(--border); background: var(--surface);
    }
    .status-badge.live { color: var(--green); border-color: rgba(16,185,129,0.38); background: rgba(16,185,129,0.08); }
    .status-badge.dry { color: var(--amber); border-color: rgba(245,158,11,0.38); background: rgba(245,158,11,0.08); }
    .status-badge.paused { color: var(--red); border-color: rgba(239,68,68,0.45); background: rgba(239,68,68,0.12); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
    .ks-reason { font-size: 12px; color: #fca5a5; background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.25); padding: 4px 10px; border-radius: 8px; }

    .wallet-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .w-pill { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; color: var(--muted); }
    .w-pill strong { color: var(--text); font-weight: 600; margin-left: 4px; }

    .cmd-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    button.btn {
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    button.btn:hover { border-color: var(--border-strong); background: #19191d; }
    button.btn.primary { background: #ffffff; color: #050505; border-color: #ffffff; }
    button.btn.primary:hover { background: #e4e4e7; }
    button.btn.live-btn { background: rgba(16,185,129,0.14); color: var(--green); border-color: rgba(16,185,129,0.45); }
    button.btn.danger { background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.45); }
    button.btn.warn { background: rgba(245,158,11,0.14); color: var(--amber); border-color: rgba(245,158,11,0.45); }

    .tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
    .tab-btn {
      background: transparent; color: var(--muted); border: 1px solid transparent;
      border-radius: 8px; padding: 7px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
    }
    .tab-btn:hover { color: var(--text); background: var(--card); }
    .tab-btn.active { color: #050505; background: #ffffff; }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }

    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 12px; margin-bottom: 14px; }
    @media (max-width: 820px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi .val { font-size: 22px; font-weight: 700; margin-top: 6px; letter-spacing: -0.02em; }
    .kpi .sub { font-size: 11.5px; color: var(--muted); margin-top: 4px; }

    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; overflow-x: auto; }
    .panel-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
    .panel-head h2 { margin: 0; font-size: 14px; font-weight: 600; letter-spacing: -0.01em; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    input.ctrl, select.ctrl {
      background: var(--surface); border: 1px solid var(--border); color: var(--text);
      border-radius: 8px; padding: 6px 10px; font-size: 12.5px; outline: none;
    }
    input.ctrl:focus, select.ctrl:focus { border-color: var(--border-strong); }
    label.chk { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); cursor: pointer; }

    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; vertical-align: middle; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
    tr.mkt-row { cursor: pointer; transition: background 0.12s; }
    tr.mkt-row:hover { background: rgba(255,255,255,0.03); }
    .ev-title { font-weight: 600; color: #fff; font-size: 12.5px; }
    .ev-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }

    .badge { display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; border: 1px solid transparent; }
    .b-ok { background: rgba(16,185,129,0.12); color: var(--green); border-color: rgba(16,185,129,0.3); }
    .b-warn { background: rgba(245,158,11,0.12); color: var(--amber); border-color: rgba(245,158,11,0.3); }
    .b-bad { background: rgba(239,68,68,0.12); color: var(--red); border-color: rgba(239,68,68,0.3); }
    .b-muted { background: var(--surface); color: var(--muted); border-color: var(--border); }

    a.v-link {
      display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 5px;
      text-decoration: none; margin-right: 6px; background: var(--surface); color: #e4e4e7; border: 1px solid var(--border);
    }
    a.v-link:hover { border-color: var(--border-strong); color: #fff; }

    .log-box { background: #070708; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; max-height: 480px; overflow-y: auto; }
    .log-row { display: flex; gap: 10px; border-bottom: 1px solid rgba(255,255,255,0.05); padding: 6px 0; font-size: 12px; align-items: baseline; }
    .log-row:last-child { border-bottom: 0; }
    .log-ts { color: var(--muted); font-family: ui-monospace, monospace; font-size: 11px; flex: 0 0 auto; }
    .log-msg { color: #e4e4e7; word-break: break-word; }

    .backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.78); backdrop-filter: blur(4px); z-index: 9000; display: none; align-items: center; justify-content: center; padding: 16px; }
    .backdrop.open { display: flex; }
    .modal { background: var(--card); border: 1px solid var(--border-strong); border-radius: 14px; width: min(520px, 100%); padding: 20px; }
    .modal.wide { width: min(880px, 100%); }
    .modal h3 { margin: 0 0 8px 0; font-size: 16px; font-weight: 700; }
    .modal p { margin: 0 0 14px 0; font-size: 13px; color: var(--muted); line-height: 1.5; }
    .field { margin-bottom: 12px; }
    .field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
    .field input { width: 100%; background: var(--surface); border: 1px solid var(--border); color: #fff; border-radius: 8px; padding: 8px 10px; font-size: 13px; }
    .modal-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; }

    .drawer-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.72); z-index: 9000; display: none; justify-content: flex-end; }
    .drawer-backdrop.open { display: flex; }
    .drawer { width: min(400px, 100%); height: 100%; background: var(--card); border-left: 1px solid var(--border-strong); padding: 20px; overflow-y: auto; }

    .pf-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 14px; }
    .pf-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .pf-card .pf-k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .pf-card .pf-v { font-size: 14px; font-weight: 600; margin-top: 4px; }
    .table-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; font-size: 12px; color: var(--muted); }
    .w-pill .stale { margin-left: 5px; font-size: 10px; color: var(--amber); }
    .vp-strip { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 14px; }
    .vp-chip { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; }
    .vp-chip b { color: var(--text); }
    .vp-chip .sub { color: var(--muted); font-size: 11px; }
    .vh { display: inline-flex; align-items: center; gap: 5px; margin-right: 10px; font-size: 12px; }
    .vh .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
    .leg .vn { font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px; margin-right: 5px; border: 1px solid var(--border); }
    .chart-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 14px; }
    .chart-card h3 { font-size: 13px; margin: 0 0 8px; color: var(--text); }
    .chart-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); margin-top: 6px; }
    .chart-legend i { display: inline-block; width: 10px; height: 3px; margin-right: 4px; vertical-align: middle; }
  </style>
</head>
<body>
<div class="container">
  <div class="cmd-bar">
    <div class="cmd-left">
      <span class="brand">TickHedge</span>
      <span id="mode-badge" class="status-badge dry"><span class="dot"></span><span id="mode-text">LOADING</span></span>
      <span id="ks-reason-pill" class="ks-reason" style="display:none;"></span>
    </div>
    <div class="wallet-strip">
      <div class="w-pill">Polymarket <strong id="w-poly">$--</strong><span class="stale" id="ws-poly"></span></div>
      <div class="w-pill">SX Bet <strong id="w-sx">$--</strong><span class="stale" id="ws-sx"></span></div>
      <div class="w-pill">BetDEX <strong id="w-bdx">$--</strong><span class="stale" id="ws-bdx"></span></div>
      <div class="w-pill">Limitless <strong id="w-lmt">$--</strong><span class="stale" id="ws-lmt"></span></div>
      <div class="w-pill">Total <strong id="w-total">$--</strong></div>
      <div class="w-pill" title="Dry-run paper bankroll = start + simulated locked P&L across all venue pairs">Paper <strong id="w-paper">$--</strong> <span id="w-paper-pnl" style="font-size:11px;"></span></div>
      <div class="w-pill">Live P&amp;L (Today / All) <strong id="w-pnl">$0.00 / $0.00</strong></div>
    </div>
    <div class="cmd-actions">
      <button id="btn-unlock" class="btn" onclick="openPinModal()">Unlock Controls</button>
      <button id="btn-mode" class="btn live-btn" onclick="openModeModal()">Arm Live Trading</button>
      <button id="btn-ks" class="btn danger" onclick="toggleKillSwitch()">Trip Kill Switch</button>
      <button id="btn-preflight" class="btn" onclick="runPreflight()">Run Preflight</button>
      <button id="btn-settings" class="btn" onclick="openSettings()">Settings</button>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="scanner" onclick="switchTab('scanner', this)">Live Scanner</button>
    <button class="tab-btn" data-tab="active-bets" onclick="switchTab('active-bets', this); loadActiveBets();">Active Bets (<span id="active-bets-badge">0</span>)</button>
    <button class="tab-btn" data-tab="trades" onclick="switchTab('trades', this); loadLedger(false);">Trades &amp; P&amp;L</button>
    <button class="tab-btn" data-tab="charts" onclick="switchTab('charts', this); loadCharts();">Charts</button>
    <button class="tab-btn" data-tab="copy" onclick="switchTab('copy', this); loadCopy();">Copy Paper</button>
    <button class="tab-btn" data-tab="activity" onclick="switchTab('activity', this)">Activity Feed</button>
    <button class="tab-btn" data-tab="health" onclick="switchTab('health', this)">Health, Quarantine &amp; Cashflow</button>
    <button class="tab-btn" data-tab="glossary" onclick="switchTab('glossary', this)">Glossary</button>
  </div>

  <div id="tab-scanner" class="tab-pane active">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Total Active Pairs (6 venue pairs)</div><div class="val" id="kpi-pairs">0</div><div class="sub" id="kpi-sports">0 sports · 0 leagues</div></div>
      <div class="kpi"><div class="label">Live Synced Pairs</div><div class="val" id="kpi-synced">0</div><div class="sub" id="kpi-ws">Poly: -- · SX: --</div></div>
      <div class="kpi"><div class="label">Qualifying Arbs Now</div><div class="val" id="kpi-arbs">0</div><div class="sub" id="kpi-margin-range">Net 0.50%–8.00%</div></div>
      <div class="kpi"><div class="label">Live Fills (Today)</div><div class="val" id="kpi-fills">0</div><div class="sub" id="kpi-disc">Next sync: --</div></div>
    </div>
    <div id="venue-health" style="margin:0 0 8px;"></div>
    <div id="vp-strip" class="vp-strip"></div>

    <div class="panel">
      <div class="panel-head">
        <h2>Matched Markets</h2>
        <div class="controls">
          <select id="f-vpair" class="ctrl" onchange="renderLast()">
            <option value="ALL">All Venue Pairs</option>
            <option>Poly↔SX</option><option>Poly↔BetDEX</option><option>SX↔BetDEX</option>
            <option>Poly↔Limitless</option><option>SX↔Limitless</option><option>BetDEX↔Limitless</option>
          </select>
          <select id="f-sport" class="ctrl" onchange="renderLast()"><option value="ALL">All Sports</option></select>
          <select id="f-family" class="ctrl" onchange="renderLast()">
            <option value="ALL">All Market Types</option>
            <option value="MONEYLINE_2WAY">Moneyline (2-Way)</option>
            <option value="TOTAL_HALF">Game Totals (O/U)</option>
            <option value="BINARY_1X2_LEG">1X2 / Draw Leg</option>
            <option value="TEAM_TOTAL_HALF">Team Totals</option>
            <option value="SPREAD_HALF">Spreads (.5)</option>
          </select>
          <input id="f-search" class="ctrl" type="text" placeholder="Search team, event, league..." oninput="renderLast()" />
          <label class="chk"><input id="f-eligible" type="checkbox" onchange="renderLast()" /> Show Eligible Only</label>
          <select id="f-limit" class="ctrl" onchange="renderLast()">
            <option value="25" selected>25 rows</option>
            <option value="50">50 rows</option>
            <option value="100">100 rows</option>
            <option value="99999">All</option>
          </select>
        </div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Venue Pair</th>
            <th>Event &amp; League</th>
            <th>Leg A (Venue · Selection · Price)</th>
            <th>Leg B (Venue · Selection · Price)</th>
            <th>Net Margin</th>
            <th>Max Hedge $</th>
            <th>Freshness</th>
            <th>Why Not Traded?</th>
          </tr>
        </thead>
        <tbody id="scanner-body"></tbody>
      </table>
      <div class="table-foot">
        <span id="scanner-count">Showing 0 markets</span>
        <span>Click any row to open live dual-venue price chart</span>
      </div>
    </div>
  </div>

  <div id="tab-active-bets" class="tab-pane">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
      <div>
        <h3 style="margin:0;color:#ffffff;">Active Bets &amp; Live Market Tracker</h3>
        <div style="font-size:12px;color:#9ca3af;">Live reconciled positions across Polymarket &amp; SX Bet</div>
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn" id="btn-ab-open" onclick="setActiveBetsFilter('open')">Open / Live</button>
        <button class="btn" id="btn-ab-settled" onclick="setActiveBetsFilter('settled')">Recently Settled</button>
        <button class="btn" onclick="loadActiveBets()">Refresh</button>
      </div>
    </div>
    <div id="active-bets-container" style="display:grid;gap:12px;">
      <div style="padding:18px;background:#0A0A0A;border:1px solid rgba(255,255,255,0.12);border-radius:10px;color:#9ca3af;">Loading live positions...</div>
    </div>
  </div>

  <div id="tab-trades" class="tab-pane">
    <div class="panel">
      <div class="panel-head"><h2>Multi-Venue Dry-Run (Poly · SX · BetDEX · Limitless)</h2></div>
      <div id="xv-summary" style="overflow-x:auto;"><span style="color:#9ca3af;">Loading...</span></div>
      <h3 style="font-size:13px;color:#e5e7eb;margin:12px 0 6px;">Open cross-venue windows (net ≥ min margin)</h3>
      <div style="overflow-x:auto;"><table><thead><tr><th>Venue pair</th><th>Event</th><th>Leg A</th><th>Leg B</th><th>Gross</th><th>Net</th><th>Max $</th><th>Status</th></tr></thead>
      <tbody id="xv-windows"></tbody></table></div>
      <h3 style="font-size:13px;color:#e5e7eb;margin:12px 0 6px;">Simulated cross-venue fills (DRY_RUN)</h3>
      <div style="overflow-x:auto;"><table><thead><tr><th>Time (UTC)</th><th>Venue pair</th><th>Event</th><th>Leg A</th><th>Leg B</th><th>Net</th><th>Stake</th><th>Exp. profit</th></tr></thead>
      <tbody id="xv-fills"></tbody></table></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h2>Trade Ledger &amp; P&amp;L</h2>
        <div class="controls">
          <button id="lg-live-btn" class="btn primary" onclick="setLedgerFilter('live')">Live</button>
          <button id="lg-dry-btn" class="btn" onclick="setLedgerFilter('dry_run')">Dry-Run</button>
          <button class="btn" onclick="loadLedger(true)">Sync from venues</button>
        </div>
      </div>
      <div id="ledger-totals" style="font-size:12px;color:#d1d5db;margin:4px 0 10px;"></div>
      <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Time (UTC)</th><th>Event / Market</th><th>Leg 1</th><th>Leg 2</th>
            <th>Risked</th><th>Locked Profit</th><th>Realized P&amp;L</th><th>Status</th><th>Notes</th>
          </tr>
        </thead>
        <tbody id="ledger-body"><tr><td colspan="9" style="color:#9ca3af;">Loading ledger...</td></tr></tbody>
      </table>
      </div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h2>Execution History &amp; Slippage</h2>
        <div class="controls">
          <button id="t-live-btn" class="btn primary" onclick="setTradeFilter('LIVE')">Live Trades (Real Money)</button>
          <button id="t-dry-btn" class="btn" onclick="setTradeFilter('DRY_RUN')">Dry-Run Simulations</button>
        </div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Time (UTC)</th>
            <th>Event</th>
            <th>Polymarket (Tried → Filled)</th>
            <th>SX Bet (Tried → Filled)</th>
            <th>Total Stake</th>
            <th>Locked Profit</th>
            <th>Latency</th>
            <th>Status &amp; Order IDs</th>
          </tr>
        </thead>
        <tbody id="trades-body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-charts" class="tab-pane">
    <div class="panel">
      <div class="panel-head"><h2>Charts (dry-run telemetry, sampled every 60s)</h2>
        <div class="controls"><select id="ch-hours" class="ctrl" onchange="loadCharts()"><option value="6">6h</option><option value="24" selected>24h</option><option value="72">72h</option></select>
        <span id="ch-meta" style="font-size:11px;color:var(--muted);"></span></div></div>
      <div class="chart-card"><h3>Best Net Margin Over Time (per venue pair, synced quotes) — dashed line = min net margin</h3><div id="ch-margin"></div><div id="ch-margin-legend" class="chart-legend"></div></div>
      <div class="chart-card"><h3>Discovery &amp; Sync Health Over Time (all venue pairs)</h3><div id="ch-health"></div><div class="chart-legend"><span><i style="background:#60a5fa"></i>Active pairs</span><span><i style="background:#34d399"></i>Live-synced pairs</span></div></div>
      <div class="chart-card"><h3>Dry-Run Opportunities &amp; Simulated P&amp;L by Venue Pair</h3><div id="ch-breakdown"></div></div>
    </div>
  </div>

  <div id="tab-copy" class="tab-pane">
    <div class="panel">
      <div class="panel-head"><h2>Copy Paper &mdash; simulated copy-trading of vetted Polymarket wallets</h2>
        <div class="controls"><span class="badge b-warn">PAPER ONLY · NO ORDERS EVER</span><span id="cp-health" style="font-size:11px;color:var(--muted);"></span></div></div>
      <div id="cp-disabled" style="display:none;color:var(--muted);padding:14px;">The copy-trader has not written any data yet (service <span class="mono">arb-copypaper</span> not running?).</div>
      <div id="cp-body">
        <div class="kpi-grid" id="cp-kpis"></div>
        <div class="chart-card"><h3>Cumulative P&amp;L: Copy (vetted wallets) vs random same-category baseline <span style="color:var(--muted);font-weight:400;">(realized + unrealized, after fees &amp; slippage)</span></h3>
          <div id="cp-chart"></div>
          <div class="chart-legend"><span><i style="background:#34d399"></i>Copy</span><span><i style="background:#9ca3af"></i>Random baseline</span></div></div>
        <h3 style="font-size:13px;color:#e5e7eb;margin:12px 0 6px;">Tracked wallets <span style="color:var(--muted);font-weight:400;">(filters: one-sided, holds to resolution, real category record, not HF / market maker / arb)</span></h3>
        <div style="overflow-x:auto;"><table><thead><tr><th>Wallet</th><th>Status</th><th>Categories</th><th>Resolved</th><th>Win rate</th><th>ROI</th><th>Two-sided</th><th>Trades/day</th><th>Median $</th><th>Copies</th><th>Realized P&amp;L</th></tr></thead>
        <tbody id="cp-wallets"></tbody></table></div>
        <h3 style="font-size:13px;color:#e5e7eb;margin:12px 0 6px;">Recent simulated copies</h3>
        <div style="overflow-x:auto;"><table><thead><tr><th>Detected (UTC)</th><th>Wallet</th><th>Market / outcome</th><th>Whale px</th><th>Our fill</th><th>Slip</th><th>Delay / lag</th><th>Cost</th><th>Status</th><th>P&amp;L</th></tr></thead>
        <tbody id="cp-trades"></tbody></table></div>
        <div style="display:flex;gap:24px;flex-wrap:wrap;margin-top:12px;">
          <div><h3 style="font-size:13px;color:#e5e7eb;margin:0 0 6px;">Skipped copies</h3><div id="cp-skips" style="font-size:12px;color:#d1d5db;"></div></div>
          <div><h3 style="font-size:13px;color:#e5e7eb;margin:0 0 6px;">Wallets rejected</h3><div id="cp-rejects" style="font-size:12px;color:#d1d5db;"></div></div>
          <div><h3 style="font-size:13px;color:#e5e7eb;margin:0 0 6px;">Rules</h3><div id="cp-rules" style="font-size:12px;color:#9ca3af;max-width:520px;"></div></div>
        </div>
      </div>
    </div>
  </div>

  <div id="tab-activity" class="tab-pane">
    <div class="panel">
      <div class="panel-head">
        <h2>Live Activity Feed</h2>
        <div class="controls">
          <button class="btn primary" data-cat="ALL" onclick="setLogCat('ALL', this)">All</button>
          <button class="btn" data-cat="ORDERS" onclick="setLogCat('ORDERS', this)">Live Orders</button>
          <button class="btn" data-cat="SKIPPED" onclick="setLogCat('SKIPPED', this)">Skipped Reasons</button>
          <button class="btn" data-cat="KILL" onclick="setLogCat('KILL', this)">Kill Switch</button>
          <button class="btn" data-cat="SYNC" onclick="setLogCat('SYNC', this)">Market Sync</button>
        </div>
      </div>
      <div id="activity-box" class="log-box"></div>
    </div>
  </div>

  <div id="tab-health" class="tab-pane">
    <div class="panel">
      <div class="panel-head">
        <h2>Live Execution Preflight Readiness</h2>
        <button class="btn" onclick="runPreflight()">Re-run Preflight</button>
      </div>
      <div id="pf-grid" class="pf-grid"></div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2>Quarantined / Suspicious Pairs (&gt;8% Margin or Mismatch)</h2>
        <button class="btn warn" onclick="clearQuarantine('')">Clear Quarantine</button>
      </div>
      <table>
        <thead>
          <tr>
            <th>Event</th>
            <th>Polymarket</th>
            <th>SX Bet</th>
            <th>Reason</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody id="quarantine-body"></tbody>
      </table>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2>Wallet Deposits &amp; Withdrawals</h2>
        <span class="mono" style="font-size:11.5px;color:var(--muted);" id="wallet-addrs"></span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Time (UTC)</th>
            <th>Venue</th>
            <th>Direction</th>
            <th>Amount</th>
            <th>Tx Hash</th>
          </tr>
        </thead>
        <tbody id="transfers-body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-glossary" class="tab-pane">
    <div class="panel">
      <div class="panel-head">
        <h2>Trade Statuses (Trades &amp; P&amp;L)</h2>
        <span style="font-size:12px;color:var(--muted);">Plain-English meaning of every badge and term</span>
      </div>
      <table>
        <thead><tr><th>Term / Badge</th><th>Meaning</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-ok">BOTH_FILLED</span></td><td>Both Polymarket and SX Bet legs filled. Your profit is locked regardless of who wins.</td></tr>
          <tr><td><span class="badge b-ok">BOTH_FILLED_RECOVERED</span></td><td>Leg 1 filled and Leg 2 retried cleanly within tolerance; both sides are hedged.</td></tr>
          <tr><td><span class="badge b-warn">PREFLIGHT_ABORT_SAFE</span></td><td>Before placing any order, the bot re-checked live order books and saw the edge vanish (or fail checks). <strong>$0 spent, 0 risk.</strong></td></tr>
          <tr><td><span class="badge b-warn">LEG1_MISSED_SAFE</span></td><td>The first FOK order did not fill at the target price. Second leg was never sent. <strong>$0 spent</strong> (10s retry cooldown).</td></tr>
          <tr><td><span class="badge b-warn">DEDUP_LOCKED</span></td><td>This game &amp; line already traded recently within the 60-minute cooldown, preventing duplicate orders.</td></tr>
          <tr><td><span class="badge b-muted">SKIP_MIN_SIZE_OR_BUDGET</span></td><td>Equal-payout sizing fell outside your Min/Max Stake ($1–$5), venue minimum ($1 SX / 5sh Poly), or wallet balance.</td></tr>
          <tr><td><span class="badge b-bad">QUARANTINE_SUSPICIOUS_MARGIN</span></td><td>Spread exceeded <strong>Max Net Margin</strong> (e.g. &gt;8%). Blocked and quarantined to avoid stale quotes or mismatches.</td></tr>
          <tr><td><span class="badge b-warn">BAILOUT_UNWOUND</span></td><td>Leg 1 filled on Polymarket, Leg 2 failed on SX, so the bot immediately sold the Polymarket position back to limit risk.</td></tr>
          <tr><td><span class="badge b-bad">UNHEDGED_CRITICAL</span></td><td>One leg filled and the hedge/unwind failed. Trips the <strong>Kill Switch</strong> immediately to protect funds.</td></tr>
        </tbody>
      </table>
    </div>

    <div class="panel">
      <div class="panel-head"><h2>Scanner Badges, Market Types &amp; Controls</h2></div>
      <table>
        <thead><tr><th>Term / Badge</th><th>Meaning</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-ok">READY TO FIRE</span></td><td>All checks pass (net margin in range, synced, liquid, Live Trading armed).</td></tr>
          <tr><td><span class="badge b-ok">SYNC</span> / <span class="badge b-warn">Stale Quote</span></td><td><strong>SYNC</strong> = both venues updated within the freshness window. <strong>Stale Quote</strong> = one venue quote is older than the other.</td></tr>
          <tr><td><span class="badge b-muted">Margin &lt; X%</span></td><td>Combined fee-adjusted cost is above break-even or below your <strong>Min Net Margin</strong> target.</td></tr>
          <tr><td><span class="badge b-muted">Low Liq &lt;$1</span> / <span class="badge b-muted">Cap &gt;$5</span></td><td>Order book depth is under $1, or equal-payout sizing exceeds your Max Stake per Leg.</td></tr>
          <tr><td class="mono">MONEYLINE_2WAY</td><td>2-way match winner (no draw).</td></tr>
          <tr><td class="mono">TOTAL_HALF</td><td>Full-game Over/Under on a half-point line (.5) so there is never a tie/push.</td></tr>
          <tr><td class="mono">BINARY_1X2_LEG</td><td>Single soccer 1X2 leg (e.g., <em>Team A wins</em> vs <em>Team A does not win</em>, or <em>Draw</em> vs <em>Not Draw</em>).</td></tr>
          <tr><td class="mono">TEAM_TOTAL_HALF</td><td>Single-team Over/Under on a .5 line (never mixed with full-game totals).</td></tr>
          <tr><td class="mono">Net Margin / bps</td><td>Guaranteed profit % after Polymarket fee and SX 1% win fee. <strong>100 bps = 1.00%</strong> (slippage = fill vs trigger difference).</td></tr>
          <tr><td class="mono">Run Preflight</td><td>Verifies Austrian proxy, live balances, and <strong>EIP-712</strong> cryptographic dry-signing on both venues without spending money.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<div id="pin-modal" class="backdrop" onclick="if(event.target===this) closeModal('pin-modal')">
  <div class="modal">
    <h3>Unlock Controls</h3>
    <p>Enter your Admin PIN to unlock Live Mode switching, Kill Switch controls, Preflight, and Risk Settings.</p>
    <div class="field"><label>Admin PIN</label><input id="pin-input" type="password" placeholder="Enter Admin PIN" onkeydown="if(event.key==='Enter') submitPin()" /></div>
    <div id="pin-err" style="color:var(--red);font-size:12px;display:none;"></div>
    <div class="modal-foot">
      <button class="btn" onclick="closeModal('pin-modal')">Cancel</button>
      <button class="btn primary" onclick="submitPin()">Unlock</button>
    </div>
  </div>
</div>

<div id="mode-modal" class="backdrop" onclick="if(event.target===this) closeModal('mode-modal')">
  <div class="modal">
    <h3 id="mode-modal-title">Switch Execution Mode</h3>
    <p id="mode-modal-body"></p>
    <div id="mode-err" style="color:var(--red);font-size:12px;display:none;"></div>
    <div class="modal-foot">
      <button class="btn" onclick="closeModal('mode-modal')">Cancel</button>
      <button id="mode-confirm-btn" class="btn live-btn" onclick="confirmModeSwitch()">Confirm</button>
    </div>
  </div>
</div>

<div id="settings-drawer" class="drawer-backdrop" onclick="if(event.target===this) closeSettings()">
  <div class="drawer">
    <h3 style="margin:0 0 6px 0;">Risk &amp; Execution Settings</h3>
    <p style="margin:0 0 16px 0;font-size:12.5px;color:var(--muted);">Changes apply immediately in RAM and persist to <code>.env</code>.</p>
    <div class="field"><label>Min Stake per Leg (USD, &gt;= $1.00)</label><input id="cfg-min-leg" type="number" step="0.5" min="1" /></div>
    <div class="field"><label>Max Stake per Leg (USD, $1–$25)</label><input id="cfg-max-leg" type="number" step="0.5" min="1" max="25" /></div>
    <div class="field"><label>Min Net Margin (decimal, e.g. 0.005 = 0.50%)</label><input id="cfg-min-m" type="number" step="0.001" min="0.002" max="0.15" /></div>
    <div class="field"><label>Max Net Margin Circuit Breaker (e.g. 0.08 = 8.0%)</label><input id="cfg-max-m" type="number" step="0.005" min="0.01" max="0.15" /></div>
    <div class="field"><label>Max Daily Realized Loss Limit (USD)</label><input id="cfg-loss" type="number" step="1" min="1" max="100" /></div>
    <div class="field"><label>Max Slippage Tolerance (bps, 0–25)</label><input id="cfg-slip" type="number" step="1" min="0" max="25" /></div>
    <div id="cfg-err" style="color:var(--red);font-size:12px;display:none;"></div>
    <div class="modal-foot">
      <button class="btn" onclick="closeSettings()">Cancel</button>
      <button class="btn primary" onclick="saveSettings()">Save &amp; Apply</button>
    </div>
  </div>
</div>

<div id="chart-modal" class="backdrop" onclick="if(event.target===this) closeModal('chart-modal')">
  <div class="modal wide">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
      <div>
        <h3 id="cm-title">Price Chart</h3>
        <p id="cm-sub" style="margin-bottom:8px;"></p>
      </div>
      <div style="display:flex;gap:8px;">
        <a id="cm-poly-url" class="v-link" target="_blank" rel="noopener">Polymarket ↗</a>
        <a id="cm-sx-url" class="v-link" target="_blank" rel="noopener">SX Bet ↗</a>
        <button class="btn" onclick="closeModal('chart-modal')">Close</button>
      </div>
    </div>
    <div id="cm-stats" style="display:flex;flex-wrap:wrap;gap:18px;margin-bottom:10px;font-size:12.5px;"></div>
    <svg id="cm-svg" viewBox="0 0 840 240" style="width:100%;height:240px;background:#070708;border:1px solid var(--border);border-radius:10px;"></svg>
  </div>
</div>

<script>
let lastSnap = null;
let tradeModeFilter = 'LIVE';
let logCatFilter = 'ALL';
let chartMatchKey = '';
let adminPinToken = sessionStorage.getItem('arb_admin_pin') || '';

function esc(v) {
  return String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function fmtTs(sec) {
  if (!sec) return '--';
  return new Date(sec * 1000).toISOString().slice(11, 19) + 'Z';
}
function fmtDateTs(sec) {
  if (!sec) return '--';
  return new Date(sec * 1000).toISOString().slice(5, 16).replace('T', ' ') + ' UTC';
}
function switchTab(id, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-' + id).classList.add('active');
}
function openModal(id) { document.getElementById(id).classList.add('open'); }
function closeModal(id) { document.getElementById(id).classList.remove('open'); }
function openPinModal() {
  document.getElementById('pin-err').style.display = 'none';
  document.getElementById('pin-input').value = '';
  openModal('pin-modal');
  setTimeout(() => document.getElementById('pin-input').focus(), 50);
}
async function submitPin() {
  const pin = document.getElementById('pin-input').value;
  const r = await fetch('/api/auth/unlock', {
    method: 'POST', credentials: 'same-origin',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({pin})
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    const el = document.getElementById('pin-err');
    el.textContent = err.detail || 'Invalid Admin PIN';
    el.style.display = 'block';
    return;
  }
  adminPinToken = pin;
  try { sessionStorage.setItem('arb_admin_pin', pin); } catch (_) {}
  closeModal('pin-modal');
  refreshSnapshot();
}

function needPinOrRun(fn) {
  const st = (lastSnap || {}).status || {};
  if (st.pin_required && !st.pin_unlocked && !adminPinToken) {
    openPinModal();
    return;
  }
  fn();
}

async function apiPost(url, body) {
  const hdrs = {'Content-Type': 'application/json'};
  if (adminPinToken) hdrs['X-Admin-Pin'] = adminPinToken;
  const r = await fetch(url, {
    method: 'POST', credentials: 'same-origin',
    headers: hdrs,
    body: JSON.stringify(body || {})
  });
  if (r.status === 403) {
    adminPinToken = '';
    try { sessionStorage.removeItem('arb_admin_pin'); } catch (_) {}
    openPinModal();
    throw new Error('Admin PIN required');
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || ('HTTP ' + r.status));
  return data;
}

function openModeModal() {
  needPinOrRun(() => {
    const s = lastSnap || {};
    const st = s.status || {};
    const cfg = s.config || {};
    const pf = s.preflight || {};
    const goingLive = !!st.dry_run || !st.live_trading_enabled;
    document.getElementById('mode-err').style.display = 'none';
    document.getElementById('mode-modal-title').textContent = goingLive ? 'Arm Live Trading?' : 'Switch to Dry Run?';
    document.getElementById('mode-modal-body').innerHTML = goingLive
      ? `Stake cap: <strong>$${Number(cfg.min_stake_per_leg_usd||1).toFixed(2)}–$${Number(cfg.max_stake_per_leg_usd||5).toFixed(2)}</strong> per leg &middot; Net Margin: <strong>${(Number(cfg.min_net_margin||0.005)*100).toFixed(2)}%–${(Number(cfg.max_net_margin||0.08)*100).toFixed(1)}%</strong><br/>Preflight status: <strong>${pf.ready ? 'ALL CHECKS PASSED' : 'Will verify live signing before arming'}</strong>`
      : 'Switching to <strong>DRY RUN</strong> will immediately pause real-money order placement while keeping live quotes and simulated arbs active.';
    const btn = document.getElementById('mode-confirm-btn');
    btn.textContent = goingLive ? 'Arm Live Trading' : 'Switch to Dry Run';
    btn.className = goingLive ? 'btn live-btn' : 'btn warn';
    btn.dataset.targetLive = goingLive ? '1' : '0';
    openModal('mode-modal');
  });
}

async function confirmModeSwitch() {
  const goingLive = document.getElementById('mode-confirm-btn').dataset.targetLive === '1';
  try {
    await apiPost('/api/mode', {live: goingLive});
    closeModal('mode-modal');
    refreshSnapshot();
  } catch (e) {
    const el = document.getElementById('mode-err');
    el.textContent = e.message;
    el.style.display = 'block';
  }
}

function toggleKillSwitch() {
  needPinOrRun(async () => {
    const engaged = !!((lastSnap || {}).status || {}).kill_switch_engaged;
    await apiPost(engaged ? '/api/kill-switch/reset' : '/api/kill-switch/trip', {});
    refreshSnapshot();
  });
}

function runPreflight() {
  needPinOrRun(async () => {
    await apiPost('/api/preflight', {});
    refreshSnapshot();
  });
}

function openSettings() {
  needPinOrRun(() => {
    const cfg = (lastSnap || {}).config || {};
    document.getElementById('cfg-min-leg').value = cfg.min_stake_per_leg_usd ?? 1.0;
    document.getElementById('cfg-max-leg').value = cfg.max_stake_per_leg_usd ?? 5.0;
    document.getElementById('cfg-min-m').value = cfg.min_net_margin ?? 0.005;
    document.getElementById('cfg-max-m').value = cfg.max_net_margin ?? 0.08;
    document.getElementById('cfg-loss').value = cfg.max_daily_realized_loss_usd ?? 5.0;
    document.getElementById('cfg-slip').value = cfg.max_slippage_bps ?? 0;
    document.getElementById('cfg-err').style.display = 'none';
    document.getElementById('settings-drawer').classList.add('open');
  });
}
function closeSettings() { document.getElementById('settings-drawer').classList.remove('open'); }
async function saveSettings() {
  try {
    await apiPost('/api/config', {
      min_stake_per_leg_usd: Number(document.getElementById('cfg-min-leg').value),
      max_stake_per_leg_usd: Number(document.getElementById('cfg-max-leg').value),
      min_net_margin: Number(document.getElementById('cfg-min-m').value),
      max_net_margin: Number(document.getElementById('cfg-max-m').value),
      max_daily_realized_loss_usd: Number(document.getElementById('cfg-loss').value),
      max_slippage_bps: Number(document.getElementById('cfg-slip').value),
    });
    closeSettings();
    refreshSnapshot();
  } catch (e) {
    const el = document.getElementById('cfg-err');
    el.textContent = e.message;
    el.style.display = 'block';
  }
}

function clearQuarantine(mk) {
  needPinOrRun(async () => {
    await apiPost('/api/quarantine/clear', {match_key: mk || ''});
    refreshSnapshot();
  });
}

function setTradeFilter(mode) {
  tradeModeFilter = mode;
  document.getElementById('t-live-btn').className = mode === 'LIVE' ? 'btn primary' : 'btn';
  document.getElementById('t-dry-btn').className = mode === 'DRY_RUN' ? 'btn primary' : 'btn';
  renderLast();
}
function setLogCat(cat, btn) {
  logCatFilter = cat;
  document.querySelectorAll('[data-cat]').forEach(b => b.className = 'btn');
  btn.className = 'btn primary';
  renderLast();
}

function plainWhyNot(m, st, cfg) {
  if (m.venue_pair && m.venue_pair !== 'Poly↔SX') {
    const b2 = String(m.eligible_badge || '');
    if (!m.has_quotes) return ['Waiting Quotes', 'b-muted'];
    if (b2 === 'SKEW') return ['Stale Quote', 'b-warn'];
    if (b2 === 'SUSPECT') return ['Suspect >8%', 'b-bad'];
    if (b2 === 'DRY_RUN_ONLY') return ['Simulated (dry-run venue)', 'b-ok'];
    return [`Margin < ${(Number(cfg.min_net_margin||0.005)*100).toFixed(2)}%`, 'b-muted'];
  }
  if (m.micro_eligible) {
    if (st.kill_switch_engaged) return ['Kill Switch ON', 'b-bad'];
    if (st.dry_run || !st.live_trading_enabled) return ['Dry Run Mode', 'b-warn'];
    return ['READY TO FIRE', 'b-ok'];
  }
  const b = String(m.eligible_badge || '');
  if (b === 'BLOCKED_SPORT') return ['Blocked Sport', 'b-bad'];
  if (b.includes('SUSPECT')) return ['Suspect >8%', 'b-bad'];
  if (b === 'SKEW') return ['Stale Quote', 'b-warn'];
  if (b.startsWith('MARGIN')) return [`Margin < ${(Number(cfg.min_net_margin||0.005)*100).toFixed(2)}%`, 'b-muted'];
  if (b.startsWith('LIQ')) return ['Low Liq <$1', 'b-muted'];
  if (b.startsWith('CAP')) return [`Cap >$${Number(cfg.max_stake_per_leg_usd||5).toFixed(0)}`, 'b-muted'];
  return ['Waiting Quotes', 'b-muted'];
}

function openChart(mk) {
  chartMatchKey = mk;
  renderChart();
  openModal('chart-modal');
}

function renderChart() {
  if (!chartMatchKey || !lastSnap) return;
  const m = (lastSnap.markets || []).find(x => x.match_key === chartMatchKey);
  if (!m) return;
  document.getElementById('cm-title').textContent = `${m.event_title} · ${m.sport} / ${m.league || 'League'}`;
  document.getElementById('cm-sub').textContent = `${m.poly_question || ''} · Kickoff ${fmtDateTs(m.kickoff_ts)}`;
  document.getElementById('cm-poly-url').href = m.poly_url || 'https://polymarket.com';
  document.getElementById('cm-sx-url').href = m.sx_url || 'https://sx.bet';
  const hasQ = m.poly_ask > 0 && m.sx_odds > 1;
  document.getElementById('cm-stats').innerHTML = hasQ
    ? `<span>Poly (${esc(m.poly_outcome)}): <strong>$${m.poly_ask.toFixed(4)}</strong> (${m.poly_size.toFixed(1)}sh)</span>
       <span>SX (${esc(m.sx_target_outcome_name)}): <strong>${m.sx_odds.toFixed(4)}</strong> ($${m.sx_size.toFixed(2)})</span>
       <span>Net Margin: <strong style="color:${m.net_margin_pct>0?'var(--green)':'var(--muted)'}">${m.net_margin_pct>=0?'+':''}${m.net_margin_pct.toFixed(2)}%</strong></span>`
    : '<span style="color:var(--muted)">Waiting for two-sided quotes...</span>';
  const pts = ((lastSnap.price_history || {})[m.match_key]) || [];
  const svg = document.getElementById('cm-svg');
  if (!pts.length) {
    svg.innerHTML = '<text x="420" y="125" fill="#8A8A93" font-size="13" text-anchor="middle">Collecting live price history...</text>';
    return;
  }
  const vals = pts.flatMap(p => [p.poly_ask, p.sx_prob]);
  const minY = Math.max(0, Math.min(...vals) - 0.03);
  const maxY = Math.min(1, Math.max(...vals) + 0.03);
  const spanY = Math.max(0.05, maxY - minY);
  const xPx = i => 44 + (pts.length === 1 ? 380 : (i / (pts.length - 1)) * 770);
  const yPx = v => 18 + (1 - (v - minY) / spanY) * 195;
  const polyLine = pts.map((p, i) => `${xPx(i).toFixed(1)},${yPx(p.poly_ask).toFixed(1)}`).join(' ');
  const sxLine = pts.map((p, i) => `${xPx(i).toFixed(1)},${yPx(p.sx_prob).toFixed(1)}`).join(' ');
  svg.innerHTML = `
    <polyline fill="none" stroke="#ffffff" stroke-width="2" points="${polyLine}" />
    <polyline fill="none" stroke="#f59e0b" stroke-width="2" points="${sxLine}" />
    <text x="44" y="232" fill="#8A8A93" font-size="11">${fmtTs(pts[0].ts)}</text>
    <text x="814" y="232" fill="#8A8A93" font-size="11" text-anchor="end">${fmtTs(pts[pts.length-1].ts)} · White=Poly · Amber=SX</text>
  `;
}

const lastGoodBal = {};
function renderBalances(st) {
  const vb = st.venue_balances || {};
  const legacy = {polymarket: st.poly_usdc, sxbet: st.sx_usdc};
  const ids = {polymarket: ['w-poly','ws-poly'], sxbet: ['w-sx','ws-sx'], betdex: ['w-bdx','ws-bdx'], limitless: ['w-lmt','ws-lmt']};
  let total = 0, have = 0;
  Object.entries(ids).forEach(([v, [valId, stId]]) => {
    const b = vb[v] || {};
    let usd = (b.usd !== null && b.usd !== undefined) ? Number(b.usd) : (legacy[v] != null ? Number(legacy[v]) : null);
    if (usd !== null && !isNaN(usd)) lastGoodBal[v] = {usd, age: b.age_sec, stale: !!b.stale, err: b.error || ''};
    const g = lastGoodBal[v];
    document.getElementById(valId).textContent = g ? `$${g.usd.toFixed(2)}` : '$--';
    const stEl = document.getElementById(stId);
    if (g && (g.stale || (g.age != null && g.age > 300))) { stEl.textContent = `stale ${Math.round((g.age||0)/60)}m`; stEl.title = g.err || 'awaiting refresh'; }
    else { stEl.textContent = ''; stEl.title = g && g.err ? g.err : ''; }
    if (g) { total += g.usd; have += 1; }
  });
  document.getElementById('w-total').textContent = have ? `$${total.toFixed(2)}` : '$--';
  const pp = st.paper || {};
  if (pp.bankroll_usd !== undefined) {
    document.getElementById('w-paper').textContent = `$${Number(pp.bankroll_usd).toFixed(2)}`;
    const pnl = Number(pp.sim_pnl_usd || 0);
    const el = document.getElementById('w-paper-pnl');
    el.textContent = `(${pnl>=0?'+':'-'}$${Math.abs(pnl).toFixed(2)} sim · ${pp.sim_fills||0} fills since ${pp.since_ts ? new Date(pp.since_ts*1000).toISOString().slice(5,16).replace('T',' ')+'Z' : 'start'})`;
    el.style.color = pnl >= 0 ? 'var(--green)' : 'var(--red)';
  }
}

function venueLegCell(leg, fallbackUrl) {
  if (!leg) return '--';
  const p = leg.price;
  const priceTxt = (p === null || p === undefined || !(Number(p) > 0)) ? '--'
    : (leg.kind === 'prob' ? Number(p).toFixed(4) : `${Number(p).toFixed(3)}${leg.kind === 'lay_decimal' ? ' (lay)' : ' (dec)'}`);
  const url = leg.url || fallbackUrl || '';
  const link = url ? `<a class="v-link" href="${esc(url)}" target="_blank" onclick="event.stopPropagation()">↗</a>` : '';
  return `<span class="leg"><span class="vn">${esc(leg.venue||'')}</span>${link}<span class="mono">${esc(leg.selection||'')} @ ${priceTxt}</span></span>`;
}

function render(s) {
  lastSnap = s;
  const st = s.status || {};
  const cfg = s.config || {};
  const an = s.analytics || {};
  const markets = s.markets || [];

  const mb = document.getElementById('mode-badge');
  const mt = document.getElementById('mode-text');
  const ksPill = document.getElementById('ks-reason-pill');
  if (st.kill_switch_engaged) {
    mb.className = 'status-badge paused';
    mt.textContent = 'PAUSED — KILL SWITCH';
    ksPill.style.display = 'inline-block';
    ksPill.textContent = `${st.kill_switch_reason || 'Kill Switch engaged'}${st.kill_switch_ts ? ' @ ' + fmtDateTs(st.kill_switch_ts) : ''}`;
  } else if (!st.dry_run && st.live_trading_enabled) {
    mb.className = 'status-badge live';
    mt.textContent = 'LIVE TRADING';
    ksPill.style.display = 'none';
  } else {
    mb.className = 'status-badge dry';
    mt.textContent = 'DRY RUN';
    ksPill.style.display = 'none';
  }

  renderBalances(st);
  document.getElementById('w-pnl').textContent = `$${Number(an.today_live_pnl_usd||0).toFixed(2)} / $${Number(an.cumulative_live_pnl_usd||0).toFixed(2)}`;

  const btnUnlock = document.getElementById('btn-unlock');
  const isUnlocked = !!st.pin_unlocked || !!adminPinToken;
  if (st.pin_required) {
    btnUnlock.style.display = 'inline-block';
    btnUnlock.textContent = isUnlocked ? 'Controls Unlocked' : 'Unlock Controls';
    btnUnlock.className = isUnlocked ? 'btn' : 'btn primary';
  } else {
    btnUnlock.style.display = 'none';
  }
  const btnMode = document.getElementById('btn-mode');
  const isLive = !st.dry_run && st.live_trading_enabled;
  btnMode.textContent = isLive ? 'Switch to Dry Run' : 'Arm Live Trading';
  btnMode.className = isLive ? 'btn warn' : 'btn live-btn';
  const btnKs = document.getElementById('btn-ks');
  btnKs.textContent = st.kill_switch_engaged ? 'Reset Kill Switch' : 'Trip Kill Switch';
  btnKs.className = st.kill_switch_engaged ? 'btn warn' : 'btn danger';

  const vp = st.venue_pairs || {};
  const syncedCount = vp.total_synced != null ? vp.total_synced : markets.filter(m => m.is_non_stale && m.has_quotes).length;
  const qualCount = markets.filter(m => m.micro_eligible).length;
  document.getElementById('kpi-pairs').textContent = String(vp.total_active ?? st.tracked_pairs_count ?? markets.length);
  document.getElementById('kpi-sports').textContent = `${st.active_sports_count||0} sports · ${st.active_leagues_count||0} leagues`;
  document.getElementById('kpi-synced').textContent = String(syncedCount);
  document.getElementById('kpi-ws').textContent = `Poly: ${st.poly_ready?'OK':'WAIT'} · SX: ${st.sx_ready?'OK':'WAIT'}`;
  document.getElementById('kpi-arbs').textContent = String(qualCount);
  document.getElementById('kpi-margin-range').textContent = `Net ${(Number(cfg.min_net_margin||0.005)*100).toFixed(2)}%–${(Number(cfg.max_net_margin||0.08)*100).toFixed(1)}% · $${Number(cfg.min_stake_per_leg_usd||1).toFixed(0)}–$${Number(cfg.max_stake_per_leg_usd||5).toFixed(0)}/leg`;
  document.getElementById('kpi-fills').textContent = String(an.live_fills_today ?? 0);
  const dl = st.discovery_live || {};
  const ago = dl.last_discovery_age_s != null ? `last ${Math.round(dl.last_discovery_age_s)}s ago · +${dl.new_pairs_last_cycle||0} new` : 'first cycle pending';
  document.getElementById('kpi-disc').textContent = dl.in_progress
    ? `Discovering… ${Math.round(dl.running_for_s||0)}s · ${ago}`
    : (dl.next_discovery_in_s != null ? `Next discovery: ${dl.next_discovery_in_s}s · ${ago}` : 'Discovery starting');
  const vh = (vp.health) || {};
  document.getElementById('venue-health').innerHTML = ['Poly','SX','BetDEX','Limitless'].map(v => {
    const h = vh[v] || {}; const ok = !!h.ok;
    const err = (h.engine && h.engine.error) || '';
    return `<span class="vh" title="${esc(err)}"><span class="dot" style="background:${ok?'var(--green)':'var(--amber)'}"></span>${v}${h.live_capable===false?' <span style="font-size:10px;color:var(--muted)">(dry-run)</span>':''}</span>`;
  }).join('');
  const pairsObj = vp.pairs || {};
  document.getElementById('vp-strip').innerHTML = ['Poly↔SX','Poly↔BetDEX','SX↔BetDEX','Poly↔Limitless','SX↔Limitless','BetDEX↔Limitless'].map(k => {
    const x = pairsObj[k] || {active:0, synced:0};
    const best = x.best_net_margin_pct != null ? `${x.best_net_margin_pct>=0?'+':''}${Number(x.best_net_margin_pct).toFixed(2)}%` : '--';
    return `<div class="vp-chip"><b>${esc(k)}</b> <span class="mono">${x.active}</span> <span class="sub">active · ${x.synced} synced · best ${best}</span></div>`;
  }).join('');

  const sportSel = document.getElementById('f-sport');
  const curSport = sportSel.value || 'ALL';
  const sports = [...new Set(markets.map(m => m.sport).filter(Boolean))].sort();
  if (sportSel.options.length - 1 !== sports.length) {
    sportSel.innerHTML = '<option value="ALL">All Sports</option>' + sports.map(sp => `<option value="${esc(sp)}">${esc(sp)}</option>`).join('');
    sportSel.value = sports.includes(curSport) ? curSport : 'ALL';
  }

  const vpF = document.getElementById('f-vpair').value || 'ALL';
  const q = (document.getElementById('f-search').value || '').trim().toLowerCase();
  const famF = document.getElementById('f-family').value || 'ALL';
  const eligOnly = document.getElementById('f-eligible').checked;
  const lim = Number(document.getElementById('f-limit').value || 25);
  const filtered = markets.filter(m => {
    if (vpF !== 'ALL' && (m.venue_pair || 'Poly↔SX') !== vpF) return false;
    if (curSport !== 'ALL' && m.sport !== curSport) return false;
    if (famF !== 'ALL' && m.market_family !== famF) return false;
    if (eligOnly && !m.micro_eligible) return false;
    if (q && !`${m.event_title} ${m.league} ${m.poly_question||''} ${m.sport} ${(m.leg_a||{}).selection||''} ${(m.leg_b||{}).selection||''}`.toLowerCase().includes(q)) return false;
    return true;
  });
  const shown = filtered.slice(0, lim);
  document.getElementById('scanner-count').textContent = `Showing ${shown.length} of ${filtered.length} matched markets`;
  document.getElementById('scanner-body').innerHTML = shown.map(m => {
    const [whyTxt, whyCls] = plainWhyNot(m, st, cfg);
    const hasQ = m.has_quotes !== undefined ? !!m.has_quotes : (m.poly_ask > 0 && m.sx_odds > 1);
    const freshTxt = !hasQ ? '--' : (m.is_non_stale ? '<span class="badge b-ok">SYNC</span>' : `<span class="badge b-warn">${Number(m.skew_sec||0).toFixed(1)}s</span>`);
    const nm = Number(m.net_margin_pct);
    const mTxt = (hasQ && m.net_margin_pct !== null && !isNaN(nm)) ? `${nm>=0?'+':''}${nm.toFixed(2)}%` : '--';
    const isPS = (m.venue_pair || 'Poly↔SX') === 'Poly↔SX';
    const click = isPS ? `onclick="openChart('${esc(m.match_key)}')"` : '';
    const maxUsd = Number(m.max_exec_usd || 0);
    return `<tr class="mkt-row" ${click}>
      <td><span class="badge ${isPS?'b-ok':'b-muted'}">${esc(m.venue_pair||'Poly↔SX')}</span></td>
      <td><div class="ev-title">${esc(m.event_title)}</div><div class="ev-sub">${esc(m.sport)} · ${esc(m.league||'N/A')} · ${esc(m.market_family)}${m.period_scope && !/^FULL|^REGULATION/.test(m.period_scope) ? ' · '+esc(m.period_scope) : ''}</div></td>
      <td>${venueLegCell(m.leg_a, m.poly_url)}</td>
      <td>${venueLegCell(m.leg_b, m.sx_url)}</td>
      <td class="mono" style="color:${nm>0?'var(--green)':'var(--muted)'};font-weight:600;">${mTxt}</td>
      <td class="mono">${maxUsd>0?'$'+maxUsd.toFixed(2):'--'}</td>
      <td>${freshTxt}</td>
      <td><span class="badge ${whyCls}">${esc(whyTxt)}</span></td>
    </tr>`;
  }).join('') || '<tr><td colspan="8" style="color:var(--muted);text-align:center;padding:24px;">No matching markets</td></tr>';

  const execs = (s.executions || []).filter(e => e.mode === tradeModeFilter);
  document.getElementById('trades-body').innerHTML = execs.map(e => {
    const tot = Number(e.poly_usd_spent||0) + Number(e.sx_stake_usd||0);
    const pnl = Number(e.expected_locked_profit_usd||0);
    const stCls = String(e.status||'').includes('BOTH_FILLED') ? 'b-ok' : (String(e.status||'').includes('CRITICAL')||String(e.status||'').includes('QUARANTINE') ? 'b-bad' : 'b-warn');
    return `<tr>
      <td class="mono">${fmtDateTs((e.trigger_ts_ms||0)/1000)}</td>
      <td><div class="ev-title">${esc(e.event_name)}</div><div class="ev-sub">${esc(e.poly_question||'')}</div></td>
      <td class="mono">${esc(e.poly_side)}: $${Number(e.intended_poly_price||0).toFixed(3)} → $${Number(e.actual_poly_fill_price||0).toFixed(3)} (${Number(e.poly_slippage_bps||0).toFixed(0)}bps)</td>
      <td class="mono">${esc(e.sx_target_outcome_name||e.sx_side)}: ${Number(e.intended_sx_odds||0).toFixed(3)} → ${Number(e.actual_sx_fill_odds||0).toFixed(3)} (${Number(e.sx_slippage_bps||0).toFixed(0)}bps)</td>
      <td class="mono">$${tot.toFixed(2)}</td>
      <td class="mono" style="color:${pnl>0?'var(--green)':'var(--muted)'}">$${pnl.toFixed(2)} (${Number(e.intended_net_margin_pct||0).toFixed(2)}%)</td>
      <td class="mono">${Number(e.total_exec_ms||0).toFixed(0)}ms</td>
      <td><span class="badge ${stCls}">${esc(e.status)}</span><div class="ev-sub mono">${esc((e.poly_order_id||'').slice(0,12))} ${esc((e.sx_order_hash||'').slice(0,12))}</div></td>
    </tr>`;
  }).join('') || `<tr><td colspan="8" style="color:var(--muted);text-align:center;padding:24px;">No ${tradeModeFilter === 'LIVE' ? 'live real-money' : 'dry-run'} trades yet</td></tr>`;

  const keyMap = {};
  markets.forEach(m => { keyMap[m.match_key] = `${m.sport.toUpperCase()}: ${m.event_title} — ${m.poly_outcome}`; });
  const logs = (s.logs || []).filter(lg => {
    const msg = String(lg.msg || '');
    if (logCatFilter === 'ORDERS') return lg.category === 'TRADE' && !msg.includes('SKIP_') && !msg.includes('DEDUP_');
    if (logCatFilter === 'SKIPPED') return msg.includes('SKIP_') || msg.includes('DEDUP_') || msg.includes('PREFLIGHT_ABORT');
    if (logCatFilter === 'KILL') return msg.toLowerCase().includes('kill switch') || msg.includes('UNHEDGED');
    if (logCatFilter === 'SYNC') return lg.category === 'SEARCH' || msg.includes('Continuous price sync') || msg.includes('WS');
    return true;
  });
  document.getElementById('activity-box').innerHTML = logs.map(lg => {
    let txt = String(lg.msg || '');
    Object.keys(keyMap).forEach(k => { if (txt.includes(k)) txt = txt.split(k).join(keyMap[k]); });
    return `<div class="log-row"><span class="log-ts">${fmtTs(lg.ts)}</span><span class="badge b-muted">${esc(lg.category)}</span><span class="log-msg">${esc(txt)}</span></div>`;
  }).join('') || '<div style="color:var(--muted);padding:16px;">No matching log events</div>';

  const pf = s.preflight || {};
  const pfItems = [
    ['Proxy / Geoblock', pf.proxy_ok ? `OK (${pf.geoblock_country||'AT'})` : (st.geoblock || 'CHECK'), pf.proxy_ok],
    ['Polymarket Auth', pf.poly_auth_ok ? `OK ($${Number(pf.poly_balance_usd||0).toFixed(2)})` : (pf.poly_error || 'Not run'), pf.poly_auth_ok],
    ['Polymarket Signing', pf.poly_sign_ok ? 'EIP-712 OK' : (pf.poly_error || 'Not run'), pf.poly_sign_ok],
    ['SX Bet Auth', pf.sx_auth_ok ? `OK ($${Number(pf.sx_balance_usd||0).toFixed(2)})` : (pf.sx_error || 'Not run'), pf.sx_auth_ok],
    ['SX Bet Signing', pf.sx_sign_ok ? 'OBv3 EIP-712 OK' : (pf.sx_error || 'Not run'), pf.sx_sign_ok],
    ['WebSockets / Sync', `Poly:${st.poly_ready?'OK':'WAIT'} · SX:${st.sx_ready?'OK':'WAIT'} · Shards:${st.ws_sockets_open||0}`, st.poly_ready && st.sx_ready],
  ];
  document.getElementById('pf-grid').innerHTML = pfItems.map(([k, v, ok]) =>
    `<div class="pf-card"><div class="pf-k">${esc(k)}</div><div class="pf-v" style="color:${ok?'var(--green)':'var(--amber)'}">${esc(v)}</div></div>`
  ).join('');

  document.getElementById('quarantine-body').innerHTML = (s.quarantined_pairs || []).map(qp => `<tr>
    <td><div class="ev-title">${esc(qp.event_title||'Unknown')}</div><div class="ev-sub">${esc(qp.sport||'')} · ${esc(qp.market_family||'')}</div></td>
    <td class="mono">${esc(qp.poly_question||'')} (${esc(qp.poly_outcome||'')})</td>
    <td class="mono">${esc(qp.sx_event||'')} → ${esc(qp.sx_target_outcome_name||'')}</td>
    <td><span class="badge b-bad">${esc(qp.status)}</span> <span style="font-size:11.5px;color:var(--muted);">${esc(qp.reason||'')}</span></td>
    <td><button class="btn" onclick="clearQuarantine('${esc(qp.match_key)}')">Clear</button></td>
  </tr>`).join('') || '<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:18px;">No quarantined pairs</td></tr>';

  const w = s.wallets || {};
  document.getElementById('wallet-addrs').textContent = `Poly: ${w.poly_funder||'--'} · SX Safe: ${w.sx_safe||'--'}`;
  document.getElementById('transfers-body').innerHTML = (s.transfers || []).map(t => `<tr>
    <td class="mono">${fmtDateTs(t.ts)}</td>
    <td>${esc(t.venue)}</td>
    <td><span class="badge ${t.direction==='DEPOSIT'?'b-ok':'b-warn'}">${esc(t.direction)}</span></td>
    <td class="mono">$${Number(t.amount_usd||0).toFixed(2)} ${esc(t.symbol||'')}</td>
    <td class="mono"><a class="v-link" href="${esc(t.explorer_url||'#')}" target="_blank">${esc((t.tx_hash||'').slice(0,16))}... ↗</a></td>
  </tr>`).join('') || '<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:18px;">No recent on-chain transfers</td></tr>';

  if (document.getElementById('chart-modal').classList.contains('open')) renderChart();
}

function renderLast() { if (lastSnap) render(lastSnap); }

const VP_COLORS = {'Poly↔SX':'#60a5fa','Poly↔BetDEX':'#f472b6','SX↔BetDEX':'#fbbf24','Poly↔Limitless':'#34d399','SX↔Limitless':'#a78bfa','BetDEX↔Limitless':'#fb923c'};
function svgLineChart(lines, opts) {
  const W = 900, H = 220, L = 46, R = 10, T = 10, B = 24;
  const pts = lines.flatMap(l => l.points);
  if (!pts.length) return '<div style="color:var(--muted);font-size:12px;padding:20px;">No samples yet — the recorder writes one point per minute.</div>';
  const xs = pts.map(p => p[0]); let ys = pts.map(p => p[1]);
  if (opts.threshold != null) ys = ys.concat([opts.threshold]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 60);
  let y0 = Math.min(...ys), y1 = Math.max(...ys); if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.08; y0 -= pad; y1 += pad;
  const X = t => L + (t - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  let g = '';
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4; g += `<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2a2a33"/><text x="${L-4}" y="${Y(v)+3}" fill="#8A8A93" font-size="10" text-anchor="end">${v.toFixed(opts.decimals??0)}${opts.unit||''}</text>`; }
  for (let i = 0; i <= 4; i++) { const t = x0 + (x1 - x0) * i / 4; const d = new Date(t * 1000); g += `<text x="${X(t)}" y="${H-6}" fill="#8A8A93" font-size="10" text-anchor="middle">${String(d.getUTCHours()).padStart(2,'0')}:${String(d.getUTCMinutes()).padStart(2,'0')}Z</text>`; }
  if (opts.threshold != null) g += `<line x1="${L}" x2="${W-R}" y1="${Y(opts.threshold)}" y2="${Y(opts.threshold)}" stroke="#ef4444" stroke-dasharray="5,4"/><text x="${W-R}" y="${Y(opts.threshold)-4}" fill="#ef4444" font-size="10" text-anchor="end">+${Number(opts.threshold).toFixed(2)}% threshold</text>`;
  lines.forEach(l => { if (!l.points.length) return; const d = l.points.map((p, i) => `${i?'L':'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(''); g += `<path d="${d}" fill="none" stroke="${l.color}" stroke-width="1.8"/>`; });
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" preserveAspectRatio="none" style="display:block;">${g}</svg>`;
}
function cpPnl(v) { if (v === null || v === undefined || isNaN(Number(v))) return '--'; const n = Number(v); return `<span style="color:${n>=0?'var(--green)':'var(--red)'}">${n>=0?'+':'-'}$${Math.abs(n).toFixed(2)}</span>`; }
function loadCopy() {
  fetch('/api/copy', {credentials: 'same-origin'}).then(r => r.json()).then(d => {
    const off = document.getElementById('cp-disabled'), body = document.getElementById('cp-body');
    if (!d.enabled) { off.style.display = 'block'; body.style.display = 'none'; return; }
    off.style.display = 'none'; body.style.display = 'block';
    const S = d.summary || {}, C = S.COPY || {}, B = S.BASELINE || {}, H = d.health || {}, W = d.wallet_counts || {};
    const age = ts => ts ? Math.round(Date.now()/1000 - ts) + 's ago' : 'never';
    document.getElementById('cp-health').textContent = `poll ${age(H.last_poll_ts)} · discover ${age(H.last_discover_ts)} · settle ${age(H.last_settle_ts)} · RSS ${H.rss_mb ?? '--'} MB · API errors ${H.api_errors ?? 0}`;
    const edge = (C.total_pnl != null && B.total_pnl != null) ? (C.total_pnl - B.total_pnl) : null;
    const card = (l, v, s) => `<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="sub">${s||''}</div></div>`;
    document.getElementById('cp-kpis').innerHTML =
      card('Tracked wallets', `${W.tracked||0}`, `${W.eligible||0} eligible · ${W.candidate||0} queued · ${W.rejected||0} rejected`) +
      card('Paper positions', `${C.open||0} open`, `${C.closed||0} closed · $${(C.deployed_usd||0).toFixed(0)} deployed`) +
      card('Copy P&L', cpPnl(C.total_pnl), `realized ${cpPnl(C.realized_pnl)} · unrealized ${cpPnl(C.unrealized_pnl)}`) +
      card('Baseline P&L', cpPnl(B.total_pnl), `${B.trades||0} random same-category bets`) +
      card('Edge vs baseline', cpPnl(edge), C.win_rate != null ? `copy win rate ${(C.win_rate*100).toFixed(0)}% (${C.closed||0} closed)` : 'no closed copies yet') +
      card('Fills vs whale', C.avg_slippage != null ? `${(C.avg_slippage*100).toFixed(2)}¢ slip` : '--', C.avg_latency_s != null ? `avg ${C.avg_latency_s}s behind the whale · fees $${(C.fees_usd||0).toFixed(2)}` : '');
    const eq = d.equity || {};
    document.getElementById('cp-chart').innerHTML = svgLineChart([
      {color: '#34d399', points: (eq.COPY||[]).map(p => [p[0], Number(p[1])])},
      {color: '#9ca3af', points: (eq.BASELINE||[]).map(p => [p[0], Number(p[1])])},
    ], {unit: '$', decimals: 2});
    const short = w => (w||'').slice(0,6) + '…' + (w||'').slice(-4);
    document.getElementById('cp-wallets').innerHTML = (d.wallets||[]).map(w => `<tr><td class="mono" title="${esc(w.wallet)}">${esc(w.name||short(w.wallet))}<div class="ev-sub">${esc(short(w.wallet))}</div></td>
      <td><span class="badge ${w.status==='tracked'?'b-ok':'b-muted'}">${esc(w.status)}</span></td><td>${esc((JSON.parse(w.categories||'[]')).join(', '))}</td>
      <td class="mono">${w.n_resolved||0}</td><td class="mono">${((w.win_rate||0)*100).toFixed(0)}%</td><td class="mono">${((w.roi||0)*100).toFixed(1)}%</td>
      <td class="mono">${((w.two_sided_pct||0)*100).toFixed(0)}%</td><td class="mono">${Number(w.trades_per_day||0).toFixed(0)}</td><td class="mono">$${Number(w.median_invested||0).toFixed(0)}</td>
      <td class="mono">${w.copies||0}</td><td class="mono">${cpPnl(w.realized)}</td></tr>`).join('') || '<tr><td colspan="11" style="color:var(--muted);">No wallet has passed the filters yet — candidates are evaluated one every few seconds.</td></tr>';
    const fmt = ts => ts ? new Date(ts*1000).toISOString().slice(5,19).replace('T',' ') : '--';
    const stBadge = t => t.status==='OPEN' ? 'b-warn' : (t.status==='SKIPPED' ? 'b-muted' : (Number(t.pnl_usd)>=0 ? 'b-ok' : 'b-bad'));
    document.getElementById('cp-trades').innerHTML = (d.trades||[]).map(t => {
      const live = t.status==='OPEN' ? ((Number(t.proceeds_usd||0) + Number(t.shares_open||0)*Number(t.mark_price||t.vwap||0)) - Number(t.cost_usd||0)) : t.pnl_usd;
      return `<tr><td class="mono">${fmt(t.detect_ts)}</td><td class="mono">${esc(t.name||short(t.wallet))}</td><td><div class="ev-title">${esc((t.title||'').slice(0,60))}</div><div class="ev-sub">${esc(t.outcome||'')} · ${esc(t.category||'')}</div></td>
      <td class="mono">${Number(t.leader_price||0).toFixed(3)}</td><td class="mono">${t.vwap ? Number(t.vwap).toFixed(3) : '--'}</td><td class="mono">${t.slippage!=null ? (Number(t.slippage)*100).toFixed(1)+'¢' : '--'}</td>
      <td class="mono">${t.delay_s!=null ? Math.round(t.delay_s)+'s / '+(t.latency_s!=null?Math.round(t.latency_s)+'s':'--') : '--'}</td><td class="mono">${t.cost_usd ? '$'+Number(t.cost_usd).toFixed(2) : '--'}</td>
      <td><span class="badge ${stBadge(t)}">${esc(t.status==='SKIPPED' ? 'SKIP: '+t.skip_reason : t.status)}</span></td><td class="mono">${t.status==='SKIPPED' ? '--' : cpPnl(live)}</td></tr>`; }).join('') || '<tr><td colspan="10" style="color:var(--muted);">No copies yet — waiting for a tracked wallet to open a new position.</td></tr>';
    document.getElementById('cp-skips').innerHTML = (d.skips||[]).map(x => `${esc(x.reason)}: <b>${x.n}</b>`).join('<br>') || 'none';
    document.getElementById('cp-rejects').innerHTML = (d.reject_reasons||[]).map(x => `${esc(x.reason)}: <b>${x.n}</b>`).join('<br>') || 'none yet';
    const cf = d.config || {};
    document.getElementById('cp-rules').innerHTML = `Stake $${cf.stake_usd ?? '--'} per copy · wait ${cf.delay_min_s ?? '--'}–${cf.delay_max_s ?? '--'}s · skip if fill is > ${((cf.max_slippage||0)*100).toFixed(0)}¢ worse than the whale · taker fee ${(cf.fee_rate||0)*100}%·p·(1−p) · mirror exits · tracking ≤ ${cf.max_wallets ?? '--'} wallets · excluded: ${(cf.exclude_categories||[]).join(', ')}`;
  }).catch(() => {});
}
setInterval(() => { const pane = document.getElementById('tab-copy'); if (pane && pane.classList.contains('active')) loadCopy(); }, 30000);
function loadCharts() {
  const hrs = document.getElementById('ch-hours').value || 24;
  fetch(`/api/charts?hours=${hrs}`, {credentials: 'same-origin'}).then(r => r.json()).then(d => {
    const ser = d.series || {};
    const mLines = Object.keys(VP_COLORS).map(k => ({label: k, color: VP_COLORS[k], points: (ser[k]||[]).filter(p => p[3] !== null).map(p => [p[0], Number(p[3])])}));
    document.getElementById('ch-margin').innerHTML = svgLineChart(mLines, {threshold: d.threshold_pct, unit: '%', decimals: 1});
    document.getElementById('ch-margin-legend').innerHTML = mLines.map(l => `<span><i style="background:${l.color}"></i>${esc(l.label)} (${l.points.length})</span>`).join('');
    const all = ser['ALL'] || [];
    document.getElementById('ch-health').innerHTML = svgLineChart([
      {color: '#60a5fa', points: all.map(p => [p[0], Number(p[1])])},
      {color: '#34d399', points: all.map(p => [p[0], Number(p[2])])},
    ], {unit: '', decimals: 0});
    const bd = d.breakdown || {};
    const maxW = Math.max(1, ...Object.values(bd).map(x => x.windows || 0));
    document.getElementById('ch-breakdown').innerHTML = `<table><thead><tr><th>Venue pair</th><th>Arb windows (${hrs}h)</th><th>≥ threshold</th><th>Sim fills (all-time)</th><th>Sim P&amp;L</th></tr></thead><tbody>` +
      Object.keys(VP_COLORS).map(k => { const x = bd[k] || {}; const w = x.windows || 0; const pnl = Number(x.sim_pnl_usd || 0);
        return `<tr><td><span style="color:${VP_COLORS[k]}">■</span> ${esc(k)}</td><td><div style="display:flex;align-items:center;gap:6px;"><div style="height:8px;width:${Math.round(160*w/maxW)}px;background:${VP_COLORS[k]};border-radius:3px;"></div><span class="mono">${w}</span></div></td><td class="mono">${x.qualifying_windows||0}</td><td class="mono">${x.sim_fills||0}</td><td class="mono" style="color:${pnl>=0?'var(--green)':'var(--red)'}">${pnl>=0?'+':'-'}$${Math.abs(pnl).toFixed(2)}</td></tr>`; }).join('') + '</tbody></table>';
    const pts = (ser['ALL'] || []).length;
    document.getElementById('ch-meta').textContent = `${pts} samples · paper bankroll $${Number((d.paper||{}).bankroll_usd||0).toFixed(2)}`;
  }).catch(() => {});
}
setInterval(() => { const pane = document.getElementById('tab-charts'); if (pane && pane.classList.contains('active')) loadCharts(); }, 60000);
function refreshSnapshot() {
  fetch('/api/snapshot', {credentials: 'same-origin'}).then(r => r.json()).then(render);
}
function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
  ws.onmessage = ev => render(JSON.parse(ev.data));
  ws.onclose = () => setTimeout(connectWs, 1500);
}
let activeBetsMode = 'open';
let lastActiveBetsData = null;
function setActiveBetsFilter(mode) {
  activeBetsMode = mode;
  renderActiveBets(lastActiveBetsData);
}
function badgeColor(badge) {
  if (badge === 'HEDGED ARB') return 'background:rgba(16,185,129,0.18);color:#34d399;border:1px solid rgba(16,185,129,0.4);';
  if (badge === 'SETTLING / REDEEMABLE') return 'background:rgba(245,158,11,0.18);color:#fbbf24;border:1px solid rgba(245,158,11,0.4);';
  return 'background:rgba(239,68,68,0.18);color:#f87171;border:1px solid rgba(239,68,68,0.4);';
}
function money(v) { return (v===null||v===undefined||isNaN(Number(v))) ? '--' : ((Number(v)<0?'-':'') + '$' + Math.abs(Number(v)).toFixed(2)); }
function pnlColor(v) { if (v===null||v===undefined) return '#9ca3af'; return Number(v)>=0 ? '#34d399' : '#f87171'; }
function renderActiveBets(data) {
  const el = document.getElementById('active-bets-container');
  if (!el || !data) return;
  const badgeEl = document.getElementById('active-bets-badge');
  if (badgeEl) badgeEl.textContent = String(data.open_count || 0);
  const box = (inner) => `<div style="padding:18px;background:#0A0A0A;border:1px solid rgba(255,255,255,0.12);border-radius:10px;color:#9ca3af;">${inner}</div>`;
  if (data.errors && data.errors.length) { /* venue errors shown inline below */ }
  if (activeBetsMode === 'settled') {
    const rows = data.recently_settled || [];
    if (!rows.length) { el.innerHTML = box('No recently settled positions.'); return; }
    el.innerHTML = rows.map(r => `<div style="padding:14px;background:#0A0A0A;border:1px solid rgba(255,255,255,0.12);border-radius:10px;display:flex;justify-content:space-between;align-items:center;gap:12px;"><div><div style="font-size:11px;color:#9ca3af;">${esc(r.venue||'')}</div><div style="color:#fff;font-weight:600;">${esc(r.title)}</div><div style="font-size:12px;color:#9ca3af;">${esc(r.outcome)} · Stake ${money(r.stake_usd)} @ ${Number(r.avg_odds||0).toFixed(3)}</div></div><div style="text-align:right;"><div style="font-weight:700;color:${r.result&&r.result.startsWith('WON')?'#34d399':(r.result==='VOID'?'#9ca3af':'#f87171')};">${esc(r.result||'')}</div><div style="font-size:12px;color:${pnlColor(r.realized_pnl)};">${money(r.realized_pnl)}</div></div></div>`).join('');
    return;
  }
  const cards = data.active_bets || [];
  const errHtml = (data.errors && data.errors.length) ? `<div style="padding:8px;margin-bottom:8px;background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);border-radius:6px;font-size:12px;color:#fbbf24;">Venue fetch issues: ${esc(data.errors.join('; '))}</div>` : '';
  if (!cards.length) { el.innerHTML = errHtml + box('No open positions across Polymarket or SX Bet.'); return; }
  el.innerHTML = errHtml + cards.map(c => {
    const p = c.poly_leg, s = c.sx_leg;
    const pHtml = p ? `<div style="flex:1;min-width:240px;padding:12px;background:#050505;border:1px solid rgba(255,255,255,0.1);border-radius:8px;"><div style="font-size:11px;color:#9ca3af;">POLYMARKET</div><div style="color:#fff;font-weight:600;margin:4px 0;">${esc(p.outcome)} · ${Number(p.current_size).toFixed(2)} sh</div><div style="font-size:12px;color:#d1d5db;">${esc(p.title)}</div><div style="font-size:12px;color:#d1d5db;">Cost ${money(p.entry_cost_usdc)} · avg ${(p.avg_price*100).toFixed(1)}¢ → now ${(p.cur_price*100).toFixed(1)}¢ · Payout if wins ${money(p.potential_payout_usd)}</div><a href="${esc(p.url)}" target="_blank" style="font-size:11px;color:#fff;text-decoration:underline;">Open on Polymarket</a></div>` : '<div style="flex:1;min-width:240px;padding:12px;background:#050505;border:1px solid rgba(255,255,255,0.08);border-radius:8px;color:#6b7280;">No Polymarket leg</div>';
    const sHtml = s ? `<div style="flex:1;min-width:240px;padding:12px;background:#050505;border:1px solid rgba(255,255,255,0.1);border-radius:8px;"><div style="font-size:11px;color:#9ca3af;">SX BET · ${esc(s.status)}</div><div style="color:#fff;font-weight:600;margin:4px 0;">${esc(s.outcome)} · ${money(s.stake_usd)}</div><div style="font-size:12px;color:#d1d5db;">${esc(s.market_label)} · Odds ${Number(s.avg_odds).toFixed(3)} · Payout if wins ${money(s.potential_payout_usd)}</div><a href="${esc(s.url)}" target="_blank" style="font-size:11px;color:#fff;text-decoration:underline;">Open on SX Bet</a></div>` : '<div style="flex:1;min-width:240px;padding:12px;background:#050505;border:1px solid rgba(255,255,255,0.08);border-radius:8px;color:#6b7280;">No SX Bet leg</div>';
    const warn = c.warning ? `<div style="margin-top:8px;padding:8px;background:rgba(239,68,68,0.14);border:1px solid rgba(239,68,68,0.35);border-radius:6px;font-size:12px;color:#fca5a5;">${esc(c.warning)}</div>` : '';
    const locked = (c.locked_net_profit_usd===null||c.locked_net_profit_usd===undefined) ? '<b style="color:#9ca3af;">not locked</b>' : `<b style="color:${pnlColor(c.locked_net_profit_usd)};">${money(c.locked_net_profit_usd)}</b>`;
    return `<div style="padding:16px;background:#0A0A0A;border:1px solid rgba(255,255,255,0.14);border-radius:10px;"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;"><div style="color:#fff;font-weight:700;font-size:15px;">${esc(c.event_title)}</div><div style="display:flex;gap:8px;"><span style="padding:3px 8px;border-radius:999px;font-size:11px;background:rgba(255,255,255,0.08);color:#e5e7eb;">${esc(c.status_pill)}</span><span style="padding:3px 8px;border-radius:999px;font-size:11px;${badgeColor(c.hedge_badge)}">${esc(c.hedge_badge)}</span></div></div><div style="display:flex;gap:10px;flex-wrap:wrap;">${pHtml}${sHtml}</div><div style="margin-top:10px;font-size:12px;color:#d1d5db;display:flex;gap:16px;flex-wrap:wrap;"><span>Total Risked: <b>${money(c.total_risked_usd)}</b></span><span>Polymarket Payout: <b>${money(c.polymarket_payout_usd)}</b></span><span>SX Bet Payout: <b>${money(c.sx_payout_usd)}</b></span><span>Locked Net Profit: ${locked}</span></div>${warn}</div>`;
  }).join('');
}
let ledgerMode = 'live';
function setLedgerFilter(m) {
  ledgerMode = m;
  document.getElementById('lg-live-btn').classList.toggle('primary', m==='live');
  document.getElementById('lg-dry-btn').classList.toggle('primary', m==='dry_run');
  loadLedger(false);
}
function legCell(v, sel, px, stake, pay, fill) {
  if (!v) return '<span style="color:#6b7280;">—</span>';
  const pxTxt = v==='polymarket' ? `${(Number(px)*100).toFixed(1)}¢` : Number(px).toFixed(3);
  return `<div style="font-size:11px;color:#9ca3af;">${v==='polymarket'?'Polymarket':'SX Bet'} · ${esc(fill||'')}</div><div style="color:#fff;">${esc(sel||'')} @ ${pxTxt}</div><div style="font-size:11px;color:#d1d5db;">${money(stake)} → ${money(pay)}</div>`;
}
function renderLedger(d) {
  const body = document.getElementById('ledger-body');
  if (!body || !d) return;
  const t = d.totals || {};
  const tot = document.getElementById('ledger-totals');
  if (tot) tot.innerHTML = `${t.count||0} trades · Risked <b>${money(t.total_risked_usd)}</b> · Realized P&amp;L <b style="color:${pnlColor(t.realized_pnl_usd)};">${money(t.realized_pnl_usd)}</b> · ${Object.entries(t.by_status||{}).map(([k,v])=>esc(k)+': '+v).join(' · ')}`;
  const rows = d.trades || [];
  if (!rows.length) { body.innerHTML = '<tr><td colspan="9" style="color:#9ca3af;">No trades recorded yet.</td></tr>'; return; }
  const stColor = s => s==='HEDGED_SETTLED'||s==='HEDGED_OPEN' ? '#34d399' : (s==='DRY_RUN_SIMULATED' ? '#93c5fd' : '#f87171');
  body.innerHTML = rows.map(r => `<tr>
    <td class="mono">${esc((r.timestamp_utc||'').replace('T',' ').replace('Z',''))}</td>
    <td><div style="color:#fff;"><span class="mono" style="font-size:10px;color:#93c5fd;border:1px solid #1e3a8a;border-radius:4px;padding:0 4px;margin-right:6px;">${esc(r.venue_pair||'')}</span>${esc(r.event_title||'')}</div><div style="font-size:11px;color:#9ca3af;">${esc([r.sport,r.league,r.market_family,r.period_scope,(r.line_value!==null&&r.line_value!==undefined&&r.line_value!=='')?('line '+r.line_value):''].filter(Boolean).join(' · '))}</div></td>
    <td>${legCell(r.leg1_venue, r.leg1_selection_name, r.leg1_price_or_odds, r.leg1_stake_usd, r.leg1_expected_payout_usd, r.leg1_fill_status)}</td>
    <td>${legCell(r.leg2_venue, r.leg2_selection_name, r.leg2_price_or_odds, r.leg2_stake_usd, r.leg2_expected_payout_usd, r.leg2_fill_status)}</td>
    <td class="mono">${money(r.total_risked_usd)}</td>
    <td class="mono" style="color:${pnlColor(r.guaranteed_profit_usd)};">${money(r.guaranteed_profit_usd)}</td>
    <td class="mono" style="color:${pnlColor(r.realized_pnl_usd)};">${money(r.realized_pnl_usd)}</td>
    <td><span style="font-size:11px;font-weight:700;color:${stColor(r.settlement_status)};">${esc(r.settlement_status||'')}</span></td>
    <td style="font-size:11px;color:#fca5a5;max-width:280px;">${esc(r.error_reason||'')}</td></tr>`).join('');
}
function renderXvenue(d) {
  const sum = document.getElementById('xv-summary'), win = document.getElementById('xv-windows'), fills = document.getElementById('xv-fills');
  if (!sum || !d) return;
  if (!d.enabled) { sum.innerHTML = '<span style="color:#9ca3af;">Multi-venue engine disabled (XVENUE_ENABLED=False).</span>'; return; }
  const v = d.summary.venues || {};
  const venues = Object.entries(v).map(([k,x]) => `<span class="mono" style="margin-right:14px;">${esc(k)}: <b>${x.markets}</b> mkts · ${x.quotes} quotes ${x.live_capable?'<span style="color:#34d399;">live-capable</span>':'<span style="color:#fbbf24;">dry-run only</span>'}${x.error||x.last_error?` <span style="color:#f87171;">${esc(x.error||x.last_error)}</span>`:''}</span>`).join('');
  const pc = d.summary.pair_counts || {};
  const fams = ['MONEYLINE_2WAY','BINARY_1X2_LEG','TOTAL_HALF','SPREAD_HALF'];
  const rows = Object.entries(pc).map(([k,x]) => `<tr><td class="mono">${esc(k)}</td><td class="mono"><b>${x.total||0}</b></td>${fams.map(f=>`<td class="mono">${x[f]||0}</td>`).join('')}<td class="mono">${x.SUBPERIOD||0}</td></tr>`).join('');
  sum.innerHTML = `<div style="font-size:12px;color:#d1d5db;margin-bottom:8px;">${venues}</div>
    <table><thead><tr><th>Venue pair</th><th>Active pairs</th><th>Moneyline</th><th>1X2 leg</th><th>Total</th><th>Spread</th><th>Sub-period</th></tr></thead><tbody>${rows}</tbody></table>`;
  const ow = d.summary.open_windows || [];
  win.innerHTML = ow.length ? ow.map(w => `<tr><td class="mono">${esc(w.venue_pair)}</td><td>${esc(w.event)}</td><td>${esc(w.leg_a)}</td><td>${esc(w.leg_b)}</td><td class="mono">${(w.gross_margin*100).toFixed(2)}%</td><td class="mono" style="color:#34d399;">${(w.net_margin*100).toFixed(2)}%</td><td class="mono">${money(w.max_usd_size)}</td><td>${esc(w.outcome)}</td></tr>`).join('') : '<tr><td colspan="8" style="color:#9ca3af;">No open cross-venue windows.</td></tr>';
  const fl = d.fills || [];
  fills.innerHTML = fl.length ? fl.map(f => `<tr><td class="mono">${esc(f.time_utc)}</td><td class="mono">${esc(f.venue_pair)}</td><td>${esc(f.event_title)}</td><td>${esc(f.leg_a)}</td><td>${esc(f.leg_b)}</td><td class="mono">${(f.net_margin*100).toFixed(2)}%</td><td class="mono">${money(f.stake_usd)}</td><td class="mono" style="color:#34d399;">${money(f.expected_profit_usd)}</td></tr>`).join('') : '<tr><td colspan="8" style="color:#9ca3af;">No simulated cross-venue fills yet.</td></tr>';
}
function loadXvenue() {
  fetch('/api/xvenue', {credentials: 'same-origin'}).then(r => r.json()).then(renderXvenue).catch(() => {});
}
setInterval(loadXvenue, 10000);
setTimeout(loadXvenue, 500);
function loadLedger(refresh) {
  fetch(`/api/trades?mode=${ledgerMode}&limit=300${refresh?'&refresh=true':''}`, {credentials: 'same-origin'}).then(r => r.json()).then(renderLedger).catch(() => {});
}
function loadActiveBets() {
  fetch('/api/active-bets', {credentials: 'same-origin'}).then(r => r.json()).then(d => { lastActiveBetsData = d; renderActiveBets(d); }).catch(() => {});
}
function hydrateDurableHistory() {
  fetch('/api/trades?mode=all&limit=200', {credentials: 'same-origin'}).then(r => r.json()).catch(() => {});
  fetch('/api/activity?category=all&limit=200', {credentials: 'same-origin'}).then(r => r.json()).catch(() => {});
}
refreshSnapshot();
hydrateDurableHistory();
loadActiveBets();
loadLedger(false);
setInterval(loadActiveBets, 15000);
connectWs();
</script>
</body>
</html>
"""


def is_basic_auth_valid(settings: Settings, auth_header: str | None) -> bool:
    """Verify HTTP Basic Auth against ``settings.dashboard_user`` / ``settings.dashboard_password``."""
    if not settings.dashboard_password:
        return True
    if not auth_header or not auth_header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
        user, pwd = decoded.split(":", 1)
    except Exception:
        return False
    return secrets.compare_digest(user, settings.dashboard_user) and secrets.compare_digest(
        pwd, settings.dashboard_password
    )


def is_admin_pin_valid(settings: Settings, request: Request) -> bool:
    """Verify Admin PIN via ``X-Admin-Pin`` header or ``arb_admin_pin`` HttpOnly cookie."""
    pin = settings.dashboard_admin_pin
    if not pin:
        return True
    candidate = (request.headers.get("x-admin-pin") or request.cookies.get("arb_admin_pin") or "").strip()
    if not candidate:
        return False
    return secrets.compare_digest(candidate, pin)


def create_dashboard_app(state: DashboardState) -> FastAPI:
    """Create the FastAPI dashboard app bound to ``state`` with HTTP Basic + Admin PIN auth."""
    app = FastAPI(title="TickHedge Arbitrage Console")

    def _require_auth(request: Request) -> None:
        if not is_basic_auth_valid(state.settings, request.headers.get("authorization")):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized",
                headers={"WWW-Authenticate": 'Basic realm="TickHedge Arb Console"'},
            )

    def _require_admin_pin(request: Request) -> None:
        _require_auth(request)
        if not is_admin_pin_valid(state.settings, request):
            raise HTTPException(status_code=403, detail="Admin PIN required")

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(_require_auth)])
    async def index() -> HTMLResponse:
        return HTMLResponse(
            DASHBOARD_HTML.replace("__APP_VERSION__", APP_VERSION),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0", "X-App-Version": APP_VERSION},
        )

    @app.get("/api/copy", dependencies=[Depends(_require_auth)])
    async def api_copy(hours: float = 168.0) -> JSONResponse:
        from copypaper import copy_payload

        return JSONResponse(await asyncio.to_thread(copy_payload, state.settings.sqlite_db_path, hours))

    @app.get("/api/charts", dependencies=[Depends(_require_auth)])
    async def api_charts(hours: float = 24.0) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(state.charts_payload, hours))

    @app.get("/api/version")
    async def api_version() -> JSONResponse:
        return JSONResponse({"version": APP_VERSION})

    @app.get("/api/snapshot", dependencies=[Depends(_require_auth)])
    async def api_snapshot(request: Request) -> JSONResponse:
        state.trigger_background_refresh()
        snap = state.build_snapshot()
        snap["status"]["pin_unlocked"] = is_admin_pin_valid(state.settings, request)
        return JSONResponse(snap)

    @app.get("/api/status", dependencies=[Depends(_require_auth)])
    async def api_status() -> JSONResponse:
        ex = state.executor
        return JSONResponse({
            "ts": time.time(),
            "mode": "LIVE TRADING" if ex.is_live_active else "DRY RUN",
            "dry_run": state.settings.dry_run,
            "live_trading_enabled": state.settings.live_trading_enabled,
            "kill_switch_engaged": ex.kill_switch_engaged,
            "kill_switch_reason": ex.kill_switch_reason,
            "allow_soccer_1x2_binary": state.settings.allow_soccer_1x2_binary,
            "max_total_trade_usd": state.settings.max_total_trade_usd,
            "min_leg_stake_usd": state.settings.min_leg_stake_usd,
            "discovery": state.discovery_status(),
        })

    @app.get("/api/history/{match_key:path}", dependencies=[Depends(_require_auth)])
    async def api_history(match_key: str) -> JSONResponse:
        hist = state.scanner.get_price_history_snapshot([match_key]).get(match_key, [])
        return JSONResponse({"match_key": match_key, "points": hist})

    ledger_sync = {"ts": 0.0, "task": None, "last": {}}

    async def _ledger_sync() -> None:
        try:
            ledger_sync["last"] = await backfill_trade_history(state.settings, state.executor.http)
        except Exception as exc:
            ledger_sync["last"] = {"error": str(exc)}

    @app.get("/api/trades", dependencies=[Depends(_require_auth)])
    async def api_trades(mode: str = "all", limit: int = 200, include_skipped: bool = False, refresh: bool = False) -> JSONResponse:
        now = time.time()
        task = ledger_sync["task"]
        has_wallets = bool(state.settings.poly_funder_address or state.settings.sx_safe_address)
        if has_wallets and (refresh or now - ledger_sync["ts"] > 300.0) and (task is None or task.done()):
            ledger_sync["ts"] = now
            ledger_sync["task"] = asyncio.create_task(_ledger_sync())
            if refresh:
                try:
                    await asyncio.wait_for(asyncio.shield(ledger_sync["task"]), timeout=20.0)
                except asyncio.TimeoutError:
                    pass
        trades = await asyncio.to_thread(
            fetch_trade_history, state.settings.sqlite_db_path, mode, limit, include_skipped
        )
        totals = {
            "count": len(trades),
            "total_risked_usd": round(sum(float(t.get("total_risked_usd") or 0.0) for t in trades), 2),
            "realized_pnl_usd": round(sum(float(t["realized_pnl_usd"]) for t in trades if t.get("realized_pnl_usd") is not None), 2),
            "by_status": {},
        }
        for t in trades:
            st = str(t.get("settlement_status") or "")
            totals["by_status"][st] = totals["by_status"].get(st, 0) + 1
            t["venue_pair"] = venue_pair_label(t.get("leg1_venue"), t.get("leg2_venue"))
        return JSONResponse({
            "mode": mode, "count": len(trades), "trades": trades, "totals": totals,
            "last_venue_sync_ts": ledger_sync["ts"], "last_venue_sync": ledger_sync["last"],
        })

    @app.get("/api/xvenue", dependencies=[Depends(_require_auth)])
    async def api_xvenue(limit: int = 50) -> JSONResponse:
        eng = state.xvenue
        if eng is None:
            return JSONResponse({"enabled": False})
        fills = await asyncio.to_thread(fetch_xvenue_fills, state.settings.sqlite_db_path, limit)
        return JSONResponse({"enabled": True, "summary": eng.summary(), "fills": fills})

    @app.get("/api/executions", dependencies=[Depends(_require_auth)])
    async def api_executions(mode: str = "all", limit: int = 200) -> JSONResponse:
        rows = fetch_sqlite_trades(state.settings.sqlite_db_path, mode=mode, limit=limit)
        return JSONResponse({"mode": mode, "count": len(rows), "executions": rows})

    @app.get("/api/activity", dependencies=[Depends(_require_auth)])
    async def api_activity(category: str = "all", limit: int = 200) -> JSONResponse:
        items = fetch_sqlite_activity(state.settings.sqlite_db_path, category=category, limit=limit)
        return JSONResponse({"category": category, "count": len(items), "activity": items})

    @app.get("/api/active-bets", dependencies=[Depends(_require_auth)])
    async def api_active_bets() -> JSONResponse:
        data = await reconcile_active_bets(state.settings, state.executor.http)
        return JSONResponse(data)

    @app.post("/api/auth/unlock", dependencies=[Depends(_require_auth)])
    async def api_auth_unlock(req: AuthUnlockRequest) -> JSONResponse:
        pin = state.settings.dashboard_admin_pin
        if pin and not secrets.compare_digest(req.pin.strip(), pin):
            raise HTTPException(status_code=403, detail="Invalid Admin PIN")
        resp = JSONResponse({"unlocked": True})
        resp.set_cookie(
            key="arb_admin_pin",
            value=req.pin.strip() or "unlocked",
            httponly=True,
            samesite="lax",
            path="/",
            max_age=86400 * 7,
        )
        return resp

    @app.post("/api/auth/logout", dependencies=[Depends(_require_auth)])
    async def api_auth_logout() -> JSONResponse:
        resp = JSONResponse({"unlocked": False})
        resp.delete_cookie("arb_admin_pin", path="/")
        return resp

    @app.post("/api/kill-switch", dependencies=[Depends(_require_admin_pin)])
    async def api_kill_switch(req: KillSwitchRequest) -> JSONResponse:
        state.executor.set_kill_switch(req.engaged, reason=req.reason or "dashboard_toggle")
        return JSONResponse({
            "kill_switch_engaged": state.executor.kill_switch_engaged,
            "kill_switch_reason": state.executor.kill_switch_reason,
            "kill_switch_ts": state.executor.kill_switch_ts,
        })

    @app.post("/api/kill-switch/reset", dependencies=[Depends(_require_admin_pin)])
    async def api_kill_switch_reset() -> JSONResponse:
        state.executor.set_kill_switch(False, reason="Reset by admin")
        return JSONResponse({
            "kill_switch_engaged": state.executor.kill_switch_engaged,
            "kill_switch_reason": state.executor.kill_switch_reason,
            "kill_switch_ts": state.executor.kill_switch_ts,
        })

    @app.post("/api/kill-switch/trip", dependencies=[Depends(_require_admin_pin)])
    async def api_kill_switch_trip() -> JSONResponse:
        state.executor.set_kill_switch(True, reason="Paused by admin")
        return JSONResponse({
            "kill_switch_engaged": state.executor.kill_switch_engaged,
            "kill_switch_reason": state.executor.kill_switch_reason,
            "kill_switch_ts": state.executor.kill_switch_ts,
        })

    @app.post("/api/mode", dependencies=[Depends(_require_admin_pin)])
    async def api_mode(req: ModeSwitchRequest) -> JSONResponse:
        if req.live:
            if state.executor.geoblocked:
                raise HTTPException(status_code=400, detail="Cannot arm LIVE: Polymarket geoblock is active")
            if state.executor.kill_switch_engaged:
                raise HTTPException(status_code=400, detail="Cannot arm LIVE: Kill Switch is engaged (reset first)")
            if state.executor.poly_signing_blocked():
                raise HTTPException(
                    status_code=400,
                    detail=f"Cannot arm LIVE: Polymarket rejected order signatures ({state.executor.poly_signing_error[:120]}); "
                    "run a signing check after the venue issue is resolved",
                )
            sample_tid = next(iter(state.scanner.get_poly_token_ids()), "")
            pf = await state.executor.run_live_preflight(sample_poly_token_id=sample_tid)
            if not pf.get("ready"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Preflight failed: poly={pf.get('poly_error') or 'ok'}, sx={pf.get('sx_error') or 'ok'}",
                )
            state.settings.dry_run = False
            state.settings.live_trading_enabled = True
            persist_env_updates({"DRY_RUN": "False", "LIVE_TRADING_ENABLED": "True"})
        else:
            state.settings.dry_run = True
            state.settings.live_trading_enabled = False
            persist_env_updates({"DRY_RUN": "True", "LIVE_TRADING_ENABLED": "False"})
        return JSONResponse({
            "mode": "LIVE TRADING" if state.executor.is_live_active else "DRY RUN",
            "dry_run": state.settings.dry_run,
            "live_trading_enabled": state.settings.live_trading_enabled,
        })

    @app.post("/api/config", dependencies=[Depends(_require_admin_pin)])
    async def api_config(req: ConfigUpdateRequest) -> JSONResponse:
        s = state.settings
        min_leg = req.min_stake_per_leg_usd if req.min_stake_per_leg_usd is not None else s.min_stake_per_leg_usd
        max_leg = req.max_stake_per_leg_usd if req.max_stake_per_leg_usd is not None else s.max_stake_per_leg_usd
        max_tot = req.max_total_stake_usd if req.max_total_stake_usd is not None else s.max_total_stake_usd
        min_m = req.min_net_margin if req.min_net_margin is not None else s.min_net_margin
        max_m = req.max_net_margin if req.max_net_margin is not None else s.max_net_margin
        max_loss = req.max_daily_realized_loss_usd if req.max_daily_realized_loss_usd is not None else s.max_daily_realized_loss_usd
        slip = req.max_slippage_bps if req.max_slippage_bps is not None else s.max_slippage_bps

        if max_tot <= 0.0 or max_tot > HARD_MAX_TOTAL_TRADE_USD + 1e-9:
            raise HTTPException(status_code=422, detail=f"max_total_stake_usd must be in (0, {HARD_MAX_TOTAL_TRADE_USD:.2f}] (hard combined cap)")
        if max_tot < 2.0 * min_leg - 1e-9:
            raise HTTPException(status_code=422, detail="max_total_stake_usd must be >= 2 x min_stake_per_leg_usd")
        if min_leg < 1.0:
            raise HTTPException(status_code=422, detail="min_stake_per_leg_usd must be >= $1.00")
        if max_leg < min_leg or max_leg > 25.0:
            raise HTTPException(status_code=422, detail="max_stake_per_leg_usd must be between min_stake and $25.00")
        if min_m < 0.002 or min_m > 0.15:
            raise HTTPException(status_code=422, detail="min_net_margin must be between 0.002 (0.2%) and 0.15 (15%)")
        if max_m <= min_m or max_m > 0.15:
            raise HTTPException(status_code=422, detail="max_net_margin must be > min_net_margin and <= 0.15 (15%)")
        if max_loss < 1.0 or max_loss > 100.0:
            raise HTTPException(status_code=422, detail="max_daily_realized_loss_usd must be between $1.00 and $100.00")
        if slip < 0.0 or slip > 25.0:
            raise HTTPException(status_code=422, detail="max_slippage_bps must be between 0 and 25")

        s.min_stake_per_leg_usd = round(float(min_leg), 2)
        s.max_stake_per_leg_usd = round(float(max_leg), 2)
        s.max_total_stake_usd = round(min(float(max_tot), HARD_MAX_TOTAL_TRADE_USD), 2)
        s.max_total_trade_usd = s.max_total_stake_usd
        s.min_leg_stake_usd = s.min_stake_per_leg_usd
        s.min_net_margin = float(min_m)
        s.max_net_margin = float(max_m)
        s.max_daily_realized_loss_usd = round(float(max_loss), 2)
        s.max_slippage_bps = float(slip)
        persist_env_updates({
            "MIN_STAKE_PER_LEG_USD": f"{s.min_stake_per_leg_usd:.2f}",
            "MAX_STAKE_PER_LEG_USD": f"{s.max_stake_per_leg_usd:.2f}",
            "MAX_TOTAL_STAKE_USD": f"{s.max_total_stake_usd:.2f}",
            "MAX_TOTAL_TRADE_USD": f"{s.max_total_trade_usd:.2f}",
            "MIN_LEG_STAKE_USD": f"{s.min_leg_stake_usd:.2f}",
            "MIN_NET_MARGIN": f"{s.min_net_margin:.4f}",
            "MAX_NET_MARGIN": f"{s.max_net_margin:.4f}",
            "MAX_DAILY_REALIZED_LOSS_USD": f"{s.max_daily_realized_loss_usd:.2f}",
            "MAX_SLIPPAGE_BPS": f"{s.max_slippage_bps:.1f}",
        })
        return JSONResponse({
            "min_stake_per_leg_usd": s.min_stake_per_leg_usd,
            "max_stake_per_leg_usd": s.max_stake_per_leg_usd,
            "max_total_stake_usd": s.max_total_stake_usd,
            "min_net_margin": s.min_net_margin,
            "max_net_margin": s.max_net_margin,
            "max_daily_realized_loss_usd": s.max_daily_realized_loss_usd,
            "max_slippage_bps": s.max_slippage_bps,
        })

    @app.post("/api/preflight", dependencies=[Depends(_require_admin_pin)])
    async def api_preflight() -> JSONResponse:
        sample_tid = next(iter(state.scanner.get_poly_token_ids()), "")
        res = await state.executor.run_live_preflight(sample_poly_token_id=sample_tid)
        return JSONResponse(res)

    @app.post("/api/quarantine/clear", dependencies=[Depends(_require_admin_pin)])
    async def api_quarantine_clear(req: QuarantineClearRequest) -> JSONResponse:
        mk = req.match_key.strip()
        if mk:
            state.scanner._quarantined_pairs.pop(mk, None)
            state.executor._quarantined_keys.discard(mk)
            if state.settings.sqlite_db_path.exists():
                with sqlite3.connect(state.settings.sqlite_db_path) as con:
                    con.execute("DELETE FROM quarantined_pairs WHERE match_key = ?", (mk,))
                    con.commit()
        else:
            state.scanner._quarantined_pairs.clear()
            state.executor._quarantined_keys.clear()
            if state.settings.sqlite_db_path.exists():
                with sqlite3.connect(state.settings.sqlite_db_path) as con:
                    con.execute("DELETE FROM quarantined_pairs")
                    con.commit()
        return JSONResponse({"cleared": mk or "ALL"})

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        if not is_basic_auth_valid(state.settings, websocket.headers.get("authorization")):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        ws_pin = (websocket.cookies.get("arb_admin_pin") or "").strip()
        ws_unlocked = (not state.settings.dashboard_admin_pin) or (
            bool(ws_pin) and secrets.compare_digest(ws_pin, state.settings.dashboard_admin_pin)
        )
        try:
            while True:
                state.trigger_background_refresh()
                snap = state.build_snapshot()
                snap["status"]["pin_unlocked"] = ws_unlocked
                await websocket.send_json(snap)
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
