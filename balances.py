"""4-venue balance store with last-known-good semantics + BetDEX / Limitless (Base USDC) readers.

A transient RPC/API failure NEVER replaces a valid balance with "unknown": the last good value is kept (and
persisted in SQLite ``engine_state`` so a restart does not blank the bar) and flagged ``stale`` with its age.
"""

from __future__ import annotations

from contextlib import closing
import json
import logging
import sqlite3
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

VENUES = ("polymarket", "sxbet", "betdex", "limitless")
STALE_AFTER_SEC = 300.0
_STATE_KEY = "venue_balances_v1"

BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
BASE_RPCS = ("https://mainnet.base.org", "https://base-rpc.publicnode.com")


class VenueBalanceStore:
    def __init__(self, db_path: Any | None = None) -> None:
        self.db_path = str(db_path) if db_path else ""
        self._b: dict[str, dict[str, Any]] = {v: {"usd": None, "ts": 0.0, "error": "", "source": ""} for v in VENUES}
        self._load()

    def _load(self) -> None:
        if not self.db_path:
            return
        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=3.0)) as c:
                row = c.execute("SELECT value FROM engine_state WHERE key=?", (_STATE_KEY,)).fetchone()
            if row:
                saved = json.loads(row[0])
                for v in VENUES:
                    if isinstance(saved.get(v), dict) and saved[v].get("usd") is not None:
                        self._b[v].update(usd=float(saved[v]["usd"]), ts=float(saved[v].get("ts") or 0.0), source=saved[v].get("source", ""))
        except (sqlite3.Error, ValueError, TypeError):
            pass

    def _save(self) -> None:
        if not self.db_path:
            return
        payload = json.dumps({v: {"usd": d["usd"], "ts": d["ts"], "source": d["source"]} for v, d in self._b.items()})
        try:
            from dbutil import write_conn

            with write_conn(self.db_path) as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS engine_state (key TEXT PRIMARY KEY, value TEXT, updated_at_ts REAL)"
                )
                c.execute("INSERT OR REPLACE INTO engine_state VALUES (?,?,?)", (_STATE_KEY, payload, time.time()))
        except sqlite3.Error as exc:
            logger.debug("balance persist failed: %s", exc)

    def update(self, venue: str, usd: float, source: str = "") -> None:
        """Record a SUCCESSFUL read (including a real 0.00)."""
        self._b[venue].update(usd=float(usd), ts=time.time(), error="", source=source)
        self._save()

    def mark_error(self, venue: str, error: str) -> None:
        """Record a FAILED read: keep the last good value untouched, just remember why it is getting stale."""
        self._b[venue]["error"] = str(error)[:160]

    def get(self, venue: str) -> float | None:
        return self._b[venue]["usd"]

    def snapshot(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        now = now or time.time()
        out: dict[str, dict[str, Any]] = {}
        for v, d in self._b.items():
            age = round(now - d["ts"], 1) if d["ts"] else None
            out[v] = {
                "usd": d["usd"],
                "ts": d["ts"],
                "age_sec": age,
                "stale": d["usd"] is not None and (age is None or age > STALE_AFTER_SEC),
                "error": d["error"],
                "source": d["source"],
            }
        return out


async def fetch_betdex_balance(adapter: Any) -> float:
    """Sum of BetDEX wallet ``balance`` across currencies (authenticated ``GET /wallets/{id}``). Empty list -> 0.0."""
    wid = getattr(adapter, "_wallet_id", "")
    if not wid:
        raise RuntimeError("BETDEX_WALLET_ID not set")
    body = await adapter._get(f"/wallets/{wid}", {})
    wallets = body.get("wallets") if isinstance(body, dict) else None
    if not wallets:
        raise RuntimeError("BetDEX wallet not found")
    return float(sum(float(b.get("balance") or 0.0) for b in (wallets[0].get("balances") or []) if isinstance(b, dict)))


async def fetch_base_usdc_balance(address: str, http: httpx.AsyncClient | None = None) -> float:
    """Read-only ERC-20 ``balanceOf`` for native Base USDC (6 decimals) via public Base RPCs (no auth)."""
    addr = address.strip().lower()
    if not (addr.startswith("0x") and len(addr) == 42):
        raise ValueError("invalid EVM address")
    data = "0x70a08231" + addr[2:].rjust(64, "0")
    own = http is None
    client = http or httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0))
    last: Exception | None = None
    try:
        for rpc in BASE_RPCS:
            try:
                r = await client.post(
                    rpc,
                    json={"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": BASE_USDC, "data": data}, "latest"]},
                )
                r.raise_for_status()
                return int(r.json()["result"], 16) / 1e6
            except Exception as exc:  # try the next public RPC
                last = exc
        raise RuntimeError(f"all Base RPCs failed: {type(last).__name__}")
    finally:
        if own:
            await client.aclose()
