"""Local FastAPI dark-mode dashboard (127.0.0.1:8000) for live arb monitoring, slippage ledger, and kill switch."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import csv
import logging
import secrets
import sqlite3
import threading
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import httpx
from pydantic import BaseModel

from config import Settings
from executor import ArbExecutor
from report import generate_report
from scanner import ArbScanner
from venues.polymarket import PUSD_CONTRACT_ADDRESS

logger = logging.getLogger(__name__)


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
        self.balances: dict[str, float | None] = {"poly_usdc": None, "sx_usdc": None}
        self._last_balance_refresh: float = 0.0
        self.sx_wallet: str = ""
        self.transfers: list[dict[str, Any]] = []
        self._last_transfer_refresh: float = 0.0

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
            except Exception:
                pass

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
            except Exception:
                pass

        await self.refresh_transfers()
        self.executor.update_cached_balances(self.balances.get("poly_usdc"), self.balances.get("sx_usdc"))
        return self.balances

    def build_snapshot(self) -> dict[str, Any]:
        """Return complete dashboard JSON snapshot without blocking the scanner."""
        geo_blocked = self.executor.geoblock_info.get("blocked")
        if geo_blocked is True:
            geo_label = "BLOCKED"
        elif geo_blocked is False:
            geo_label = "ALLOWED"
        else:
            geo_label = "UNKNOWN"

        markets = self.scanner.get_dashboard_markets_snapshot()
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

        rep = generate_report(self.settings)
        locked_pnl = sum(
            float(e.get("expected_locked_profit_usd") or 0.0)
            for e in executions
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED", "BAILOUT_UNWOUND"} and e.get("mode") == "LIVE"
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
        bets_placed_live = sum(
            1
            for e in live_execs
            if e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED", "BAILOUT_UNWOUND", "UNHEDGED_CRITICAL"}
        )
        bets_placed_dry = sum(
            1 for e in executions if e.get("mode") == "DRY_RUN" and e.get("status") in {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"}
        )

        now_ts = time.time()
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
        interval_sec = float(min(max(self.settings.matcher_interval_sec, 1), 300))
        next_disc_in = max(0, int(round(last_disc + interval_sec - now_ts))) if last_disc > 0 else None

        return {
            "ts": now_ts,
            "status": {
                "mode": "LIVE TRADING" if self.executor.is_live_active else "DRY RUN",
                "dry_run": self.settings.dry_run,
                "live_trading_enabled": self.settings.live_trading_enabled,
                "kill_switch_engaged": self.executor.kill_switch_engaged,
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
            },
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
                "cumulative_dry_pnl_usd": dry_pnl,
                "bets_both_filled_live": bets_both_filled_live,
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
  <title>Polymarket × SX Bet Arbitrage Console</title>
  <style>
    :root {
      --bg: #0b0f17; --card: #121826; --border: #1f293d; --text: #e5edf8;
      --muted: #8b9bb4; --green: #10b981; --red: #ef4444; --amber: #f59e0b; --blue: #3b82f6;
    }
    * { box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 16px 20px; }
    .topbar { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
              background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; margin-bottom: 16px; }
    .pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .pill { padding: 5px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1a2335; border: 1px solid var(--border); }
    .pill.ok { color: var(--green); border-color: rgba(16,185,129,0.4); }
    .pill.warn { color: var(--amber); border-color: rgba(245,158,11,0.4); }
    .pill.bad { color: var(--red); border-color: rgba(239,68,68,0.45); background: rgba(239,68,68,0.12); }
    button.kill { background: var(--red); color: #fff; border: 0; border-radius: 8px; padding: 8px 14px; font-weight: 700; cursor: pointer; }
    button.kill.reset { background: var(--amber); color: #111; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
    .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 16px; overflow-x: auto; }
    .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px; }
    .panel-head h2 { margin: 0; font-size: 15px; }
    input.search, select.control { background: #0d1320; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 6px 10px; font-size: 12.5px; }
    input.search { width: 220px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .table-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; gap: 10px; font-size: 12px; color: var(--muted); }
    button.more-btn { background: #1a2335; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }
    button.more-btn:hover { border-color: var(--blue); color: #fff; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 8px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
    .pos { color: var(--green); font-weight: 600; }
    .neg { color: var(--muted); }
    .bad { color: var(--red); font-weight: 600; }
    .badge { padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; }
    .b-ok { background: rgba(16,185,129,0.15); color: var(--green); }
    .b-warn { background: rgba(245,158,11,0.15); color: var(--amber); }
    .b-bad { background: rgba(239,68,68,0.15); color: var(--red); }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
    .log-screen { background: #090d15; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; max-height: 210px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; line-height: 1.48; }
    .log-row { display: flex; gap: 8px; border-bottom: 1px solid rgba(31,41,61,0.45); padding: 3px 0; align-items: baseline; }
    .log-row:last-child { border-bottom: 0; }
    .log-ts { color: var(--muted); flex: 0 0 auto; }
    .log-msg { color: #dbe6f6; white-space: pre-wrap; word-break: break-word; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--green); margin-right: 6px; box-shadow: 0 0 6px var(--green); }
    tr.mkt-row { cursor: pointer; transition: background 0.12s; }
    tr.mkt-row:hover { background: rgba(59,130,246,0.10); }
    a.venue-link { display: inline-flex; align-items: center; gap: 3px; font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 5px; text-decoration: none; margin-right: 6px; border: 1px solid transparent; }
    a.venue-link.poly-link { color: #60a5fa; background: rgba(59,130,246,0.14); border-color: rgba(59,130,246,0.35); }
    a.venue-link.poly-link:hover { background: rgba(59,130,246,0.28); color: #fff; }
    a.venue-link.sx-link { color: #fbbf24; background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.35); }
    a.venue-link.sx-link:hover { background: rgba(245,158,11,0.28); color: #fff; }
    .modal-backdrop { position: fixed; inset: 0; background: rgba(6,9,15,0.84); backdrop-filter: blur(4px); z-index: 9999; display: none; align-items: center; justify-content: center; padding: 16px; }
    .modal-card { background: #101622; border: 1px solid #243047; border-radius: 14px; width: min(920px, 100%); padding: 18px 20px; box-shadow: 0 24px 60px rgba(0,0,0,0.75); }
    .poly-legend { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin: 8px 0 12px 0; }
    .poly-legend-item { display: flex; align-items: baseline; gap: 8px; background: #141c2c; border: 1px solid #222e44; border-radius: 9px; padding: 8px 12px; }
    .poly-legend-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; align-self: center; }
    .poly-legend-pct { font-size: 19px; font-weight: 800; }
    .chart-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 8px; font-size: 12px; color: var(--muted); }
    .family-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    button.fam-pill { background: #141c2c; border: 1px solid var(--border); color: var(--muted); border-radius: 999px; padding: 4px 10px; font-size: 11px; font-weight: 700; cursor: pointer; }
    button.fam-pill:hover { border-color: var(--blue); color: var(--text); }
    button.fam-pill.active { background: rgba(59,130,246,0.22); border-color: var(--blue); color: #fff; }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="pills">
      <strong style="font-size:15px;">Poly × SX Bet Arb Console</strong>
      <span id="mode-pill" class="pill warn">DRY RUN</span>
      <span id="geo-pill" class="pill">GEO: UNKNOWN</span>
      <span id="ws-pill" class="pill">WS: --</span>
      <span id="bal-pill" class="pill mono">Poly: $-- | SX: $--</span>
      <span id="tick-pill" class="pill mono">Eval: 0 | Stale: 0</span>
      <span id="disc-pill" class="pill mono">Sports: 0 | Leagues: 0 | Poly WS: 0</span>
    </div>
    <button id="kill-btn" class="kill" onclick="toggleKillSwitch()">ENGAGE KILL SWITCH</button>
  </div>

  <div class="grid">
    <div class="kpi"><div class="label">Verified Pairs</div><div id="kpi-pairs" class="val">0</div></div>
    <div class="kpi"><div class="label">Arb Windows (&ge; 500ms)</div><div id="kpi-wins" class="val">0 (0)</div></div>
    <div class="kpi"><div class="label">Bets Placed (Live / Total)</div><div id="kpi-bets" class="val mono">0 / 0</div></div>
    <div class="kpi"><div class="label">Live / Dry P&amp;L</div><div id="kpi-pnl" class="val mono">$0.00 / $0.00</div></div>
    <div class="kpi"><div class="label">Peak Net ROI</div><div id="kpi-roi" class="val">N/A</div></div>
    <div class="kpi"><div class="label">Median Lifespan</div><div id="kpi-life" class="val">N/A</div></div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2><span class="dot"></span>Live Bot Activity Logs (Market Search &amp; Price Tracking)</h2>
      <div class="controls">
        <span id="log-heartbeat" class="mono" style="color:var(--muted);">Search: -- | Price Sync: --</span>
        <select id="log-cat-filter" class="control" onchange="renderLast()" aria-label="Filter log category">
          <option value="">All Activity</option>
          <option value="SEARCH">Market Search</option>
          <option value="PRICE">Price Tracking</option>
          <option value="TRADE">Trades &amp; Guards</option>
        </select>
        <select id="log-limit-select" class="control" onchange="renderLast()" aria-label="Show more log lines">
          <option value="12" selected>Show: 12 Lines</option>
          <option value="30">Show: 30 Lines</option>
          <option value="80">Show: 80 Lines</option>
          <option value="200">Show: All</option>
        </select>
      </div>
    </div>
    <div id="live-logs-box" class="log-screen">Waiting for live engine logs...</div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>Live 2-Outcome Markets (Sorted by Tightest Effective Cost)</h2>
      <div class="controls">
        <select id="sport-filter" class="control" onchange="renderLast()" aria-label="Filter by sport">
          <option value="">All Sports</option>
          <option value="tennis">Tennis</option>
          <option value="basketball">Basketball</option>
          <option value="american_football">NFL / NCAAF</option>
          <option value="esports">Esports</option>
          <option value="soccer">Soccer</option>
          <option value="hockey">Hockey</option>
          <option value="mma">MMA / UFC</option>
          <option value="baseball">Baseball</option>
          <option value="volleyball">Volleyball</option>
          <option value="cricket">Cricket</option>
          <option value="darts">Darts</option>
          <option value="boxing">Boxing</option>
          <option value="rugby">Rugby</option>
          <option value="golf">Golf</option>
          <option value="crypto">Crypto</option>
          <option value="table_tennis">Table Tennis</option>
          <option value="chess">Chess</option>
        </select>
        <input id="filter-input" class="search" placeholder="Filter sport, league, or team..." oninput="renderLast()" />
        <select id="limit-select" class="control" onchange="renderLast()" aria-label="Show more rows">
          <option value="15" selected>Show: 15 (Show More)</option>
          <option value="50">Show: 50</option>
          <option value="100">Show: 100</option>
          <option value="250">Show: 250</option>
          <option value="99999">Show: All</option>
        </select>
      </div>
    </div>
    <div id="family-pill-bar" class="family-bar"></div>
    <table>
      <thead>
        <tr>
          <th>Event &amp; Kickoff (UTC)</th><th>Sport / Type</th><th>Polymarket Side &amp; Ask</th>
          <th>SX Bet Side &amp; Odds</th><th>Eff Cost</th><th>Net Margin</th><th>Max Exec</th>
          <th>Eligible? ($1+)</th><th>Freshness</th>
        </tr>
      </thead>
      <tbody id="markets-body"></tbody>
    </table>
    <div class="table-foot">
      <span id="markets-count">Showing 0 of 0 markets</span>
      <button id="show-more-btn" class="more-btn" onclick="showMoreRows()" style="display:none;">Show More (+50)</button>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>Executed Bets Ledger (Both Venues, Triggered vs. Bought Price &amp; P&amp;L)</h2>
      <div class="controls">
        <span id="exec-summary" class="mono" style="color:var(--muted);"></span>
        <select id="exec-mode-filter" class="control" onchange="renderLast()" aria-label="Filter execution mode">
          <option value="">All Modes</option>
          <option value="LIVE">LIVE Only</option>
          <option value="DRY_RUN">DRY_RUN Only</option>
        </select>
        <select id="exec-limit-select" class="control" onchange="renderLast()" aria-label="Show more executed bets">
          <option value="10" selected>Show: 10 (Show More)</option>
          <option value="25">Show: 25</option>
          <option value="50">Show: 50</option>
          <option value="99999">Show: All</option>
        </select>
      </div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Time / Mode</th><th>Event</th><th>Status</th>
          <th>Polymarket Bet Bought</th><th>SX Bet Bought</th>
          <th>Poly Price: Trigger &rarr; Bought</th>
          <th>SX Odds: Trigger &rarr; Bought</th>
          <th>Bet P&amp;L ($ / ROI)</th>
        </tr>
      </thead>
      <tbody id="exec-body"></tbody>
    </table>
    <div class="table-foot">
      <span id="exec-count">Showing 0 of 0 bets</span>
      <button id="exec-show-more-btn" class="more-btn" onclick="showMoreExecRows()" style="display:none;">Show More (+25)</button>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>Quarantined / Suspicious Pairs (Blocked by &gt;8% Margin or Layer-4 Invariant)</h2>
      <span id="quarantine-count" class="mono" style="color:var(--amber);">0 quarantined</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Detected (UTC)</th><th>Status</th><th>Event / Sport</th>
          <th>Polymarket Side</th><th>SX Bet Side</th><th>Reason / Margin</th>
        </tr>
      </thead>
      <tbody id="quarantine-body"></tbody>
    </table>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>On-Chain Deposits &amp; Withdrawals (Polygon pUSD &amp; SX Rollup USDC)</h2>
      <span id="wallets-note" class="mono" style="color:var(--muted);"></span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Time (UTC)</th><th>Venue / Token</th><th>Type</th>
          <th>Amount</th><th>Wallet</th><th>Tx Hash</th>
        </tr>
      </thead>
      <tbody id="transfers-body"></tbody>
    </table>
  </div>

  <div id="chart-modal" class="modal-backdrop" onclick="if (event.target === this) closeMarketChartModal()">
    <div class="modal-card">
      <div class="panel-head" style="margin-bottom:6px;">
        <div>
          <h2 id="modal-chart-title" style="margin:0;font-size:17px;">Live Market Price Chart</h2>
          <div id="modal-chart-sub" class="mono" style="color:var(--muted);font-size:11.5px;margin-top:4px;"></div>
        </div>
        <div class="controls">
          <a id="modal-poly-link" class="venue-link poly-link" href="https://polymarket.com" target="_blank" rel="noopener noreferrer">Open on Polymarket &#8599;</a>
          <a id="modal-sx-link" class="venue-link sx-link" href="https://sx.bet" target="_blank" rel="noopener noreferrer">Open on SX Bet &#8599;</a>
          <button class="more-btn" onclick="closeMarketChartModal()">Close &times;</button>
        </div>
      </div>
      <div id="modal-chart-stats" class="poly-legend"></div>
      <div class="chart-controls">
        <div class="controls">
          <button id="chart-scale-btn" class="more-btn" onclick="toggleChartScale()">Scale: 0%&ndash;100%</button>
          <label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" id="chart-eff-toggle" checked onchange="renderLast()" /> Show Eff Cost Line
          </label>
        </div>
        <span id="chart-hover-readout" class="mono">Hover chart for exact prices &middot; Auto-syncing live</span>
      </div>
      <svg id="modal-chart-svg" viewBox="0 0 860 270" onmousemove="onChartHover(event)" onmouseleave="clearChartHover()" style="width:100%;height:270px;background:#0a0f19;border:1px solid #1e293b;border-radius:10px;display:block;"></svg>
    </div>
  </div>

<script>
let lastSnap = null;
let selectedFamily = 'ALL';
const FAMILY_PILLS = [
  ['ALL', 'ALL'],
  ['MONEYLINE_2WAY', 'MONEYLINE'],
  ['BINARY_1X2_LEG', '1X2 BINARY'],
  ['SPREAD_HALF', 'SPREAD .5'],
  ['TOTAL_HALF', 'TOTAL .5'],
  ['BTTS', 'BTTS'],
  ['TEAM_TOTAL_HALF', 'TEAM TOTAL'],
  ['PERIOD_SCOPE', 'PERIOD/SET/MAP'],
  ['PLAYER_PROP_HALF', 'PROPS'],
  ['BINARY_YES_NO_EVENT', 'YES/NO EVENT'],
];
function setFamilyFilter(fam) { selectedFamily = fam; renderLast(); }
function fmtTs(ts) { return ts ? new Date(ts * 1000).toISOString().slice(5, 16).replace('T', ' ') : '--'; }
function fmtUsd(v) { return (v === null || v === undefined) ? '--' : '$' + Number(v).toFixed(2); }

async function toggleKillSwitch() {
  if (!lastSnap) return;
  const target = !lastSnap.status.kill_switch_engaged;
  await fetch('/api/kill-switch', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({engaged: target})
  });
}

function render(s) {
  lastSnap = s;
  const st = s.status;
  const modeEl = document.getElementById('mode-pill');
  modeEl.textContent = st.kill_switch_engaged ? 'KILL SWITCH ON' : st.mode;
  modeEl.className = 'pill ' + (st.kill_switch_engaged ? 'bad' : (st.mode === 'LIVE TRADING' ? 'ok' : 'warn'));

  const geoEl = document.getElementById('geo-pill');
  geoEl.textContent = 'GEO: ' + st.geoblock + (st.geoblock_country ? ' (' + st.geoblock_country + ')' : '');
  geoEl.className = 'pill ' + (st.geoblock === 'ALLOWED' ? 'ok' : (st.geoblock === 'BLOCKED' ? 'bad' : 'warn'));

  const wsEl = document.getElementById('ws-pill');
  wsEl.textContent = `WS Poly:${st.poly_ready ? 'OK' : 'DOWN'} | SX:${st.sx_ready ? 'OK' : 'DOWN'}`;
  wsEl.className = 'pill ' + (st.poly_ready && st.sx_ready ? 'ok' : 'warn');

  document.getElementById('bal-pill').textContent = `Poly: ${fmtUsd(st.poly_usdc)} | SX: ${fmtUsd(st.sx_usdc)}`;
  document.getElementById('tick-pill').textContent = `Eval: ${st.ticks_evaluated} | Stale: ${st.ticks_stale_skipped}`;
  const discNext = st.next_discovery_in_sec != null ? `${st.next_discovery_in_sec}s` : '--';
  document.getElementById('disc-pill').textContent = `Sports: ${st.active_sports_count || 0} | Leagues: ${st.active_leagues_count || 0} | Tracked: ${st.tracked_pairs_count ?? (s.markets || []).length} | Poly WS: ${st.ws_sockets_open || 0} | Next: ${discNext}`;

  const fCounts = st.family_counts || s.family_counts || {};
  const barEl = document.getElementById('family-pill-bar');
  if (barEl) {
    const totalMkts = (s.markets || []).length;
    barEl.innerHTML = FAMILY_PILLS.map(([key, label]) => {
      const cnt = key === 'ALL' ? totalMkts : (fCounts[key] || 0);
      const cls = selectedFamily === key ? 'fam-pill active' : 'fam-pill';
      return `<button class="${cls}" onclick="setFamilyFilter('${key}')">${label} (${cnt})</button>`;
    }).join('');
  }

  const kbtn = document.getElementById('kill-btn');
  kbtn.textContent = st.kill_switch_engaged ? 'RESET KILL SWITCH' : 'ENGAGE KILL SWITCH';
  kbtn.className = st.kill_switch_engaged ? 'kill reset' : 'kill';

  const a = s.analytics;
  document.getElementById('kpi-pairs').textContent = a.active_matched_pairs;
  document.getElementById('kpi-wins').textContent = `${a.net_positive_windows} (${a.windows_ge_500ms})`;
  document.getElementById('kpi-bets').textContent = `${a.bets_placed_live || 0} / ${a.total_executions || 0}`;
  document.getElementById('kpi-life').textContent = a.avg_lifespan_ms != null ? `${a.avg_lifespan_ms.toFixed(1)} ms` : 'N/A';
  document.getElementById('kpi-roi').textContent = a.peak_net_roi_pct != null ? `${a.peak_net_roi_pct.toFixed(2)}%` : 'N/A';
  const livePnl = Number(a.cumulative_live_pnl_usd || 0);
  const dryPnl = Number(a.cumulative_dry_pnl_usd || 0);
  document.getElementById('kpi-pnl').textContent = `${livePnl >= 0 ? '+' : '-'}$${Math.abs(livePnl).toFixed(2)} / $${dryPnl.toFixed(2)}`;

  const sp = (document.getElementById('sport-filter').value || '').toLowerCase();
  const q = (document.getElementById('filter-input').value || '').toLowerCase();
  const limitVal = Number(document.getElementById('limit-select').value || 15);
  const rowsAll = (s.markets || []).filter(m => {
    if (sp && (m.sport || '').toLowerCase() !== sp) return false;
    if (selectedFamily && selectedFamily !== 'ALL') {
      if (selectedFamily === 'PERIOD_SCOPE') {
        const ps = m.period_scope || '';
        if (!ps || ps === 'FULL_INCL_OT' || ps === 'FULL_REGULATION') return false;
      } else if ((m.market_family || 'MONEYLINE_2WAY') !== selectedFamily) {
        return false;
      }
    }
    return !q || `${m.sport} ${m.league} ${m.event_title} ${m.poly_question} ${m.market_family || ''} ${m.period_scope || ''}`.toLowerCase().includes(q);
  });
  const rows = rowsAll.slice(0, limitVal);
  document.getElementById('markets-count').textContent = `Showing ${rows.length} of ${rowsAll.length} matched markets`;
  const moreBtn = document.getElementById('show-more-btn');
  moreBtn.style.display = rowsAll.length > rows.length ? 'inline-block' : 'none';
  if (rowsAll.length > rows.length) {
    moreBtn.textContent = `Show More (${Math.min(50, rowsAll.length - rows.length)} more)`;
  }

  document.getElementById('markets-body').innerHTML = rows.map(m => {
    const mCls = m.net_margin_pct > 0 ? 'pos' : 'neg';
    const rawBadge = m.eligible_badge || (m.micro_eligible ? 'YES' : 'NO');
    let elBadgeCls = 'b-warn';
    if (rawBadge === 'YES') {
      const polyLow = st.poly_usdc !== null && st.poly_usdc !== undefined && Number(st.poly_usdc) < 1.02;
      const sxLow = st.sx_usdc !== null && st.sx_usdc !== undefined && Number(st.sx_usdc) < 1.00;
      if (polyLow || sxLow) {
        elBadgeCls = 'b-warn';
      } else {
        elBadgeCls = 'b-ok';
      }
    } else if (rawBadge.includes('SUSPECT')) {
      elBadgeCls = 'b-bad';
    }
    const displayBadge = (rawBadge === 'YES' && ((st.poly_usdc !== null && st.poly_usdc !== undefined && Number(st.poly_usdc) < 1.02) || (st.sx_usdc !== null && st.sx_usdc !== undefined && Number(st.sx_usdc) < 1.00))) ? 'BAL LOW' : rawBadge;
    const elBadge = `<span class="badge ${elBadgeCls}" title="${m.micro_reason || ''}">${displayBadge}</span>`;
    const frBadge = m.is_non_stale ? '<span class="badge b-ok">SYNC</span>' : `<span class="badge b-warn">SKEW ${m.skew_sec.toFixed(1)}s</span>`;
    const famBadge = m.market_family ? `<span class="badge" style="background:#1c273d;color:#93c5fd;margin-left:4px;">${m.market_family}</span>` : '';
    const scopeTxt = (m.period_scope && m.period_scope !== 'FULL_INCL_OT') ? ` <span style="color:var(--muted);font-size:10px;">[${m.period_scope}]</span>` : '';
    const pSub = m.poly_question ? `<div style="color:var(--muted);font-size:10.5px;white-space:normal;max-width:300px;">Poly: ${m.poly_question}</div>` : '';
    const sxSub = m.sx_match_desc ? `<div style="color:var(--muted);font-size:10.5px;white-space:normal;max-width:300px;">SX: ${m.sx_match_desc}${m.sx_line != null ? ' (line=' + m.sx_line + ')' : ''}</div>` : '';
    const pLbl = m.poly_outcome_label || m.poly_outcome;
    const sLbl = m.sx_taker_outcome_label || m.sx_target_outcome_name;
    return `<tr class="mkt-row" onclick="openMarketChartModal('${m.match_key}')" title="Click row for live price chart | Click Poly/SX badge to open venue">
      <td><div>${m.event_title}</div><div style="color:var(--muted);font-size:11px;">${fmtTs(m.kickoff_ts)} UTC</div></td>
      <td>${m.sport} / ${m.league || 'N/A'} (t=${m.sx_market_type})${famBadge}${scopeTxt}</td>
      <td class="mono"><a class="venue-link poly-link" href="${m.poly_url || 'https://polymarket.com'}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()" title="Open this market on Polymarket">Poly &#8599;</a>${pLbl} @ ${m.poly_ask.toFixed(4)} (${m.poly_size.toFixed(1)}sh)${pSub}</td>
      <td class="mono"><a class="venue-link sx-link" href="${m.sx_url || 'https://sx.bet'}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()" title="Open this market on SX Bet">SX &#8599;</a>${sLbl} @ ${m.sx_odds.toFixed(4)} ($${m.sx_size.toFixed(2)})${sxSub}</td>
      <td class="mono">${m.eff_cost.toFixed(4)}</td>
      <td class="mono ${mCls}">${m.net_margin_pct >= 0 ? '+' : ''}${m.net_margin_pct.toFixed(2)}%</td>
      <td class="mono">$${m.max_exec_usd.toFixed(2)}</td>
      <td>${elBadge}</td><td>${frBadge}</td>
    </tr>`;
  }).join('');

  document.getElementById('exec-summary').textContent = `Live Both-Filled: ${a.bets_both_filled_live || 0} | Live Placed: ${a.bets_placed_live || 0} | Total Log: ${a.total_executions || 0}`;
  const execModeFilter = (document.getElementById('exec-mode-filter').value || '');
  const execLimitVal = Number(document.getElementById('exec-limit-select').value || 10);
  const execAll = (s.executions || []).filter(e => !execModeFilter || e.mode === execModeFilter);
  const execRows = execAll.slice(0, execLimitVal);
  document.getElementById('exec-count').textContent = `Showing ${execRows.length} of ${execAll.length} executed bets`;
  const execMoreBtn = document.getElementById('exec-show-more-btn');
  execMoreBtn.style.display = execAll.length > execRows.length ? 'inline-block' : 'none';
  if (execAll.length > execRows.length) {
    execMoreBtn.textContent = `Show More (${Math.min(25, execAll.length - execRows.length)} more)`;
  }
  document.getElementById('exec-body').innerHTML = execRows.map(e => {
    const stCls = (e.status === 'BOTH_FILLED' || e.status === 'BOTH_FILLED_RECOVERED') ? 'b-ok' : (e.status === 'UNHEDGED_CRITICAL' || e.status === 'GEOBLOCKED' || e.status === 'QUARANTINE_SUSPICIOUS_MARGIN' || e.status === 'ABORT_INVARIANT_MISMATCH' ? 'b-bad' : 'b-warn');
    const polyFilled = Number(e.poly_usd_spent || 0) > 0;
    const sxFilled = Number(e.sx_stake_usd || 0) > 0;
    const polyBuyTxt = polyFilled ? `${e.poly_side || '--'} (${Number(e.poly_shares_filled).toFixed(2)}sh / $${Number(e.poly_usd_spent).toFixed(2)})` : `${e.poly_side || '--'} (Not Filled)`;
    const sxBuyTxt = sxFilled ? `${e.sx_target_outcome_name || ('Side ' + e.sx_side)} ($${Number(e.sx_stake_usd).toFixed(2)})` : `${e.sx_target_outcome_name || ('Side ' + e.sx_side)} (Not Filled)`;
    const polyBoughtPx = polyFilled ? `$${Number(e.actual_poly_fill_price).toFixed(4)}` : '--';
    const sxBoughtOdds = sxFilled ? `${Number(e.actual_sx_fill_odds).toFixed(4)}` : '--';
    const pnl = Number(e.expected_locked_profit_usd || 0);
    const pnlCls = pnl > 0 ? 'pos' : (pnl < 0 ? 'bad' : 'neg');
    const pnlSign = pnl > 0 ? '+' : (pnl < 0 ? '-' : '');
    const qSub = e.poly_question ? `<div style="color:var(--muted);font-size:11px;">Poly: ${e.poly_question}</div>` : '';
    const sxSub = e.sx_match_desc ? `<div style="color:var(--muted);font-size:11px;">SX: ${e.sx_match_desc}</div>` : '';
    return `<tr>
      <td><div class="mono">${fmtTs((e.trigger_ts_ms || 0) / 1000)} UTC</div><div><span class="badge b-warn">${e.mode}</span> <span style="color:var(--muted);font-size:11px;">${e.trade_id}</span></div></td>
      <td><div>${e.event_name}</div>${qSub}${sxSub}</td>
      <td><span class="badge ${stCls}">${e.status}</span></td>
      <td class="mono">${polyBuyTxt}</td>
      <td class="mono">${sxBuyTxt}</td>
      <td class="mono">$${Number(e.intended_poly_price).toFixed(4)} &rarr; ${polyBoughtPx} (${Number(e.poly_slippage_bps).toFixed(1)} bps)</td>
      <td class="mono">${Number(e.intended_sx_odds).toFixed(4)} &rarr; ${sxBoughtOdds} (${Number(e.sx_slippage_bps).toFixed(1)} bps)</td>
      <td class="mono ${pnlCls}">${pnlSign}$${Math.abs(pnl).toFixed(2)} (${Number(e.actual_net_margin_pct).toFixed(2)}%)</td>
    </tr>`;
  }).join('');

  const qRows = s.quarantined_pairs || [];
  document.getElementById('quarantine-count').textContent = `${qRows.length} quarantined`;
  document.getElementById('quarantine-body').innerHTML = qRows.length ? qRows.map(q => `<tr>
    <td class="mono">${fmtTs(q.ts)} UTC</td>
    <td><span class="badge b-bad">${q.status || 'QUARANTINED'}</span></td>
    <td><div>${q.event_title || '--'}</div><div style="color:var(--muted);font-size:11px;">${q.sport || ''} ${q.market_family ? '[' + q.market_family + ']' : ''}</div></td>
    <td class="mono">${q.poly_outcome || '--'}<div style="color:var(--muted);font-size:10.5px;">${q.poly_question || ''}</div></td>
    <td class="mono">${q.sx_target_outcome_name || '--'}<div style="color:var(--muted);font-size:10.5px;">${q.sx_event || ''}${q.sx_line != null ? ' (line=' + q.sx_line + ')' : ''}</div></td>
    <td style="white-space:normal;max-width:340px;color:var(--amber);">${q.reason || ''}</td>
  </tr>`).join('') : '<tr><td colspan="6" style="color:var(--muted);">No suspicious or mismatched pairs quarantined.</td></tr>';

  const w = s.wallets || {};
  document.getElementById('wallets-note').textContent = `Poly: ${(w.poly_funder || '--').slice(0,10)} | SX Safe: ${(w.sx_safe || '--').slice(0,10)}`;

  const lm = s.log_meta || {};
  const fmtTimeOnly = ts => ts ? new Date(ts * 1000).toISOString().slice(11, 19) + 'Z' : '--';
  document.getElementById('log-heartbeat').textContent = `Last Market Search: ${fmtTimeOnly(lm.last_search_ts)} | Last Price Sync: ${fmtTimeOnly(lm.last_price_ts)}`;
  const logCat = (document.getElementById('log-cat-filter').value || '');
  const logLim = Number(document.getElementById('log-limit-select').value || 12);
  const logAll = (s.logs || []).filter(l => !logCat || l.category === logCat);
  const logRows = logAll.slice(0, logLim);
  const logsEl = document.getElementById('live-logs-box');
  logsEl.innerHTML = logRows.length ? logRows.map(l => {
    const cCls = l.level === 'ERROR' || l.level === 'CRITICAL' ? 'b-bad' : (l.level === 'WARNING' ? 'b-warn' : (l.category === 'SEARCH' ? 'b-ok' : 'b-warn'));
    const txt = String(l.msg || '').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    return `<div class="log-row"><span class="log-ts">${fmtTimeOnly(l.ts)}</span><span class="badge ${cCls}">${l.category}</span><span class="log-msg">${txt}</span></div>`;
  }).join('') : '<div style="color:var(--muted);">No live engine logs matching filter yet...</div>';
  renderPriceChart(s, rowsAll);
  const trows = s.transfers || [];
  document.getElementById('transfers-body').innerHTML = trows.length ? trows.map(t => {
    const tCls = t.direction === 'DEPOSIT' ? 'b-ok' : 'b-bad';
    const shortTx = t.tx_hash ? `${t.tx_hash.slice(0,10)}...${t.tx_hash.slice(-6)}` : '--';
    const txCell = t.explorer_url ? `<a href="${t.explorer_url}" target="_blank" style="color:var(--blue);">${shortTx}</a>` : shortTx;
    return `<tr>
      <td class="mono">${fmtTs(t.ts)} UTC</td>
      <td>${t.venue} (${t.symbol})</td>
      <td><span class="badge ${tCls}">${t.direction}</span></td>
      <td class="mono">$${Number(t.amount_usd).toFixed(4)}</td>
      <td class="mono">${t.address.slice(0,10)}...${t.address.slice(-4)}</td>
      <td class="mono">${txCell}</td>
    </tr>`;
  }).join('') : '<tr><td colspan="6" style="color:var(--muted);">No recent pUSD / SX Rollup transfers in lookback window</td></tr>';
}
let selectedChartKey = '';
let chartModalOpen = false;
let chartFullScale = true;
let chartHoverIdx = -1;
let chartLastPts = [];
let remoteHistoryCache = {};
async function fetchSelectedHistory(mk) {
  if (!mk) return;
  try {
    const r = await fetch('/api/history/' + encodeURIComponent(mk), {credentials: 'same-origin'});
    if (r.ok) {
      const data = await r.json();
      if (data && Array.isArray(data.points)) {
        remoteHistoryCache[mk] = data.points;
        if (chartModalOpen && selectedChartKey === mk) renderLast();
      }
    }
  } catch (_e) {}
}
function toggleChartScale() {
  chartFullScale = !chartFullScale;
  const btn = document.getElementById('chart-scale-btn');
  if (btn) btn.textContent = chartFullScale ? 'Scale: 0%–100%' : 'Scale: Auto-Zoom';
  renderLast();
}
function openMarketChartModal(mk) {
  selectedChartKey = mk;
  chartModalOpen = true;
  chartHoverIdx = -1;
  const modal = document.getElementById('chart-modal');
  if (modal) modal.style.display = 'flex';
  fetchSelectedHistory(mk);
  renderLast();
}
function closeMarketChartModal() {
  chartModalOpen = false;
  chartHoverIdx = -1;
  const modal = document.getElementById('chart-modal');
  if (modal) modal.style.display = 'none';
}
document.addEventListener('keydown', ev => { if (ev.key === 'Escape' && chartModalOpen) closeMarketChartModal(); });
function selectChartMarket(mk) { openMarketChartModal(mk); }
function onChartHover(ev) {
  if (!chartLastPts.length) return;
  const svg = document.getElementById('modal-chart-svg');
  if (!svg) return;
  const rect = svg.getBoundingClientRect();
  const relX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 860;
  const padL = 20, padR = 54, plotW = 860 - padL - padR;
  const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
  chartHoverIdx = chartLastPts.length <= 1 ? 0 : Math.round(ratio * (chartLastPts.length - 1));
  const pt = chartLastPts[chartHoverIdx];
  const ro = document.getElementById('chart-hover-readout');
  if (pt && ro) {
    const tStr = new Date((pt.ts || 0) * 1000).toISOString().slice(11, 19) + 'Z';
    ro.textContent = `${tStr} | Poly ${(pt.poly_ask*100).toFixed(1)}% ($${pt.poly_ask.toFixed(4)}) | SX ${(pt.sx_prob*100).toFixed(1)}% (@${pt.sx_odds.toFixed(3)}) | Cost ${(pt.eff_cost*100).toFixed(2)}%`;
  }
  if (lastSnap) renderPriceChart(lastSnap, []);
}
function clearChartHover() {
  chartHoverIdx = -1;
  const ro = document.getElementById('chart-hover-readout');
  if (ro) ro.textContent = 'Hover chart for exact prices · Auto-syncing live';
  if (lastSnap) renderPriceChart(lastSnap, []);
}
function _buildChartSvgHtml(m, pts, tsNow) {
  chartLastPts = pts;
  const showEff = !document.getElementById('chart-eff-toggle') || document.getElementById('chart-eff-toggle').checked;
  const W = 860, H = 270, padL = 20, padR = 54, padT = 22, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const vals = pts.flatMap(p => showEff ? [p.poly_ask, p.sx_prob, p.eff_cost] : [p.poly_ask, p.sx_prob]);
  let minY = chartFullScale ? 0.0 : Math.max(0.0, Math.min(...vals) - 0.04);
  let maxY = chartFullScale ? 1.0 : Math.min(1.20, Math.max(...vals, showEff ? 1.0 : 0.0) + 0.04);
  if (chartFullScale && showEff) maxY = Math.max(1.0, Math.min(1.15, Math.max(...vals) + 0.02));
  if (maxY - minY < 0.08) { maxY = Math.min(1.2, minY + 0.08); }
  const yPx = v => (padT + (maxY - v) / (maxY - minY) * plotH).toFixed(1);
  const xPx = i => (padL + (pts.length <= 1 ? plotW * 0.5 : (i / (pts.length - 1)) * plotW)).toFixed(1);
  const polyPts = pts.map((p, i) => `${xPx(i)},${yPx(p.poly_ask)}`).join(' ');
  const sxPts = pts.map((p, i) => `${xPx(i)},${yPx(p.sx_prob)}`).join(' ');
  const effPts = pts.map((p, i) => `${xPx(i)},${yPx(p.eff_cost)}`).join(' ');
  const gridLevels = chartFullScale ? [0.0, 0.25, 0.50, 0.75, 1.0] : [minY, (minY + maxY) * 0.33, (minY + maxY) * 0.67, maxY];
  const gridHtml = gridLevels.map(lv => {
    const yy = yPx(lv);
    const isOne = Math.abs(lv - 1.0) < 0.001;
    return `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="${isOne ? '#10b981' : '#1e2a3f'}" stroke-dasharray="3 4" stroke-width="${isOne ? 1.2 : 1}"/>
      <text x="${W - padR + 8}" y="${Number(yy) + 4}" fill="${isOne ? '#10b981' : '#7f91ad'}" font-size="11" font-family="ui-monospace, monospace">${(lv * 100).toFixed(0)}%</text>`;
  }).join('');
  const yBase = yPx(minY);
  const polyArea = pts.length > 1 ? `${xPx(0)},${yBase} ${polyPts} ${xPx(pts.length - 1)},${yBase}` : '';
  const sxArea = pts.length > 1 ? `${xPx(0)},${yBase} ${sxPts} ${xPx(pts.length - 1)},${yBase}` : '';
  const t0 = new Date((pts[0].ts || tsNow) * 1000).toISOString().slice(11, 19) + 'Z';
  const tMid = new Date((pts[Math.floor(pts.length / 2)].ts || tsNow) * 1000).toISOString().slice(11, 19) + 'Z';
  const tEnd = new Date((pts[pts.length - 1].ts || tsNow) * 1000).toISOString().slice(11, 19) + 'Z';
  const hi = (chartHoverIdx >= 0 && chartHoverIdx < pts.length) ? chartHoverIdx : pts.length - 1;
  const focusP = pts[hi];
  const hx = xPx(hi);
  return `
    <defs>
      <linearGradient id="gPoly" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#3b82f6" stop-opacity="0.22"/><stop offset="100%" stop-color="#3b82f6" stop-opacity="0.0"/></linearGradient>
      <linearGradient id="gSx" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f59e0b" stop-opacity="0.16"/><stop offset="100%" stop-color="#f59e0b" stop-opacity="0.0"/></linearGradient>
    </defs>
    ${gridHtml}
    ${pts.length > 1 ? `
      <polygon points="${polyArea}" fill="url(#gPoly)"/>
      <polygon points="${sxArea}" fill="url(#gSx)"/>
      <polyline fill="none" stroke="#3b82f6" stroke-width="2.4" stroke-linejoin="round" points="${polyPts}"/>
      <polyline fill="none" stroke="#f59e0b" stroke-width="2.4" stroke-linejoin="round" points="${sxPts}"/>
      ${showEff ? `<polyline fill="none" stroke="#e2e8f0" stroke-width="1.6" stroke-dasharray="5 3" points="${effPts}"/>` : ''}
    ` : ''}
    ${chartHoverIdx >= 0 ? `<line x1="${hx}" y1="${padT}" x2="${hx}" y2="${H - padB}" stroke="#475569" stroke-width="1" stroke-dasharray="2 2"/>` : ''}
    <circle cx="${hx}" cy="${yPx(focusP.poly_ask)}" r="4.5" fill="#60a5fa" stroke="#0a0f19" stroke-width="1.5"/>
    <circle cx="${hx}" cy="${yPx(focusP.sx_prob)}" r="4.5" fill="#fbbf24" stroke="#0a0f19" stroke-width="1.5"/>
    ${showEff ? `<circle cx="${hx}" cy="${yPx(focusP.eff_cost)}" r="4" fill="${focusP.eff_cost < 1.0 ? '#10b981' : '#e2e8f0'}"/>` : ''}
    <text x="${padL}" y="${H - 7}" fill="#7f91ad" font-size="10.5">${t0}</text>
    <text x="${padL + plotW / 2}" y="${H - 7}" fill="#7f91ad" font-size="10.5" text-anchor="middle">${tMid}</text>
    <text x="${W - padR}" y="${H - 7}" fill="#7f91ad" font-size="10.5" text-anchor="end">${tEnd}</text>
  `;
}
function renderPriceChart(s, filteredRows) {
  if (!chartModalOpen) return;
  const allQuoted = (s.markets || []).filter(m => m.poly_ask > 0 && m.sx_odds > 1);
  const m = (s.markets || []).find(x => x.match_key === selectedChartKey) || allQuoted[0] || (filteredRows || [])[0];
  if (!m) {
    document.getElementById('modal-chart-title').textContent = 'Live Dual-Platform Price Chart';
    document.getElementById('modal-chart-sub').textContent = 'Waiting for dual-venue live quotes...';
    document.getElementById('modal-chart-stats').innerHTML = '';
    document.getElementById('modal-chart-svg').innerHTML = '<text x="430" y="135" fill="#8b9bb4" font-size="13" text-anchor="middle">Waiting for dual-venue live quotes...</text>';
    return;
  }
  selectedChartKey = m.match_key;
  const polyLnk = document.getElementById('modal-poly-link');
  const sxLnk = document.getElementById('modal-sx-link');
  if (polyLnk) polyLnk.href = m.poly_url || 'https://polymarket.com';
  if (sxLnk) sxLnk.href = m.sx_url || 'https://sx.bet';

  const hasQuotes = m.poly_ask > 0 && m.sx_odds > 1;
  let pts = ((s.price_history || {})[m.match_key]) || remoteHistoryCache[m.match_key] || [];
  if (!pts.length && hasQuotes) {
    pts = [{ts: s.ts, poly_ask: m.poly_ask, sx_odds: m.sx_odds, sx_prob: 1.0 / m.sx_odds, eff_cost: m.eff_cost}];
  } else if (!(s.price_history || {})[m.match_key] && hasQuotes) {
    fetchSelectedHistory(m.match_key);
  }
  const polyPct = (m.poly_ask * 100).toFixed(1);
  const sxPct = m.sx_odds > 1 ? ((100 / m.sx_odds)).toFixed(1) : '0.0';
  const effPct = (m.eff_cost * 100).toFixed(2);
  const statsHtml = hasQuotes ? `
    <div class="poly-legend-item">
      <span class="poly-legend-dot" style="background:#3b82f6;"></span>
      <div>
        <div style="font-size:11px;color:#93c5fd;font-weight:700;">Polymarket (${m.poly_outcome})</div>
        <div class="poly-legend-pct" style="color:#60a5fa;">${polyPct}% <span class="mono" style="font-size:12px;font-weight:500;color:var(--muted);">($${m.poly_ask.toFixed(4)} &middot; ${m.poly_size.toFixed(1)}sh)</span></div>
      </div>
    </div>
    <div class="poly-legend-item">
      <span class="poly-legend-dot" style="background:#f59e0b;"></span>
      <div>
        <div style="font-size:11px;color:#fcd34d;font-weight:700;">SX Bet (${m.sx_target_outcome_name})</div>
        <div class="poly-legend-pct" style="color:#fbbf24;">${sxPct}% <span class="mono" style="font-size:12px;font-weight:500;color:var(--muted);">(@ ${m.sx_odds.toFixed(4)} &middot; $${m.sx_size.toFixed(2)})</span></div>
      </div>
    </div>
    <div class="poly-legend-item">
      <span class="poly-legend-dot" style="background:${m.eff_cost < 1.0 ? '#10b981' : '#e2e8f0'};"></span>
      <div>
        <div style="font-size:11px;color:var(--muted);font-weight:700;">Effective Combined Cost</div>
        <div class="poly-legend-pct" style="color:${m.net_margin_pct > 0 ? '#10b981' : '#e5edf8'};">${effPct}% <span class="mono" style="font-size:12px;font-weight:600;">(Net ${m.net_margin_pct >= 0 ? '+' : ''}${m.net_margin_pct.toFixed(2)}%)</span></div>
      </div>
    </div>
  ` : '';
  document.getElementById('modal-chart-title').textContent = `${m.event_title} · ${m.sport} / ${m.league || 'N/A'}`;
  document.getElementById('modal-chart-sub').textContent = `${m.poly_question || m.event_title} | Kickoff: ${fmtTs(m.kickoff_ts)} UTC | Tracked Points: ${pts.length}`;
  document.getElementById('modal-chart-stats').innerHTML = statsHtml;
  document.getElementById('modal-chart-svg').innerHTML = pts.length ? _buildChartSvgHtml(m, pts, s.ts) : '<text x="430" y="135" fill="#8b9bb4" font-size="13" text-anchor="middle">Waiting for dual-venue live quotes...</text>';
}

function renderLast() { if (lastSnap) render(lastSnap); }
function showMoreRows() {
  const sel = document.getElementById('limit-select');
  const cur = Number(sel.value || 15);
  const nextVal = cur < 50 ? '50' : (cur < 100 ? '100' : (cur < 250 ? '250' : '99999'));
  sel.value = nextVal;
  renderLast();
}
function showMoreExecRows() {
  const sel = document.getElementById('exec-limit-select');
  const cur = Number(sel.value || 10);
  const nextVal = cur < 25 ? '25' : (cur < 50 ? '50' : '99999');
  sel.value = nextVal;
  renderLast();
}

function connectWs() {
  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${wsProto}//${location.host}/ws/live`);
  ws.onmessage = ev => render(JSON.parse(ev.data));
  ws.onclose = () => setTimeout(connectWs, 1500);
}
fetch('/api/snapshot', {credentials: 'same-origin'}).then(r => r.json()).then(render);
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


def create_dashboard_app(state: DashboardState) -> FastAPI:
    """Create the FastAPI dashboard app bound to ``state`` with optional HTTP Basic Auth."""
    app = FastAPI(title="TickHedge Arbitrage Console")

    def _require_auth(request: Request) -> None:
        if not is_basic_auth_valid(state.settings, request.headers.get("authorization")):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized",
                headers={"WWW-Authenticate": 'Basic realm="TickHedge Arb Console"'},
            )

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(_require_auth)])
    async def index() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML)

    @app.get("/api/snapshot", dependencies=[Depends(_require_auth)])
    async def api_snapshot() -> JSONResponse:
        await state.refresh_balances()
        return JSONResponse(state.build_snapshot())

    @app.get("/api/history/{match_key:path}", dependencies=[Depends(_require_auth)])
    async def api_history(match_key: str) -> JSONResponse:
        hist = state.scanner.get_price_history_snapshot([match_key]).get(match_key, [])
        return JSONResponse({"match_key": match_key, "points": hist})

    @app.post("/api/kill-switch", dependencies=[Depends(_require_auth)])
    async def api_kill_switch(req: KillSwitchRequest) -> JSONResponse:
        state.executor.set_kill_switch(req.engaged, reason="dashboard_toggle")
        return JSONResponse({"kill_switch_engaged": state.executor.kill_switch_engaged})

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        if not is_basic_auth_valid(state.settings, websocket.headers.get("authorization")):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            while True:
                await state.refresh_balances()
                await websocket.send_json(state.build_snapshot())
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
