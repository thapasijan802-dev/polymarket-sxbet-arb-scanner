"""Live & DRY_RUN Execution Engine ($1.50 Micro-Bankroll Mode) with Intended vs. Actual Price Telemetry."""

from __future__ import annotations

import asyncio
from collections import deque
import csv
from dataclasses import dataclass
import json
import logging
import math
import secrets
import sqlite3
import time
from typing import Any, Callable, Literal
import uuid

import aiosqlite
from eth_account import Account
from eth_account.messages import encode_typed_data
import httpx

from config import Settings
from matcher import quarantine_pair_in_db, validate_matched_pair_fast, verify_outcome_polarity, verify_settlement_parity
from math_engine import (
    HARD_MAX_TOTAL_TRADE_USD,
    SKIP_SIZE_INFEASIBLE,
    ArbMathResult,
    compute_optimal_arb_stakes,
    compute_poly_effective_cost,
    compute_sx_effective_cost,
    evaluate_arb_fast,
)
from models import ExecutionRecord, MatchedPair

logger = logging.getLogger(__name__)

POLY_EXCHANGE_MIN_USD = 1.00
POLY_LIMIT_MIN_SHARES = 5.0
SX_EXCHANGE_MIN_USD = 1.00
SX_DEFAULT_LADDER_STEP = 125

# Errors raised before any request bytes reach the server: safe to retry even a non-idempotent order POST.
_PRE_SEND_ERRORS: tuple[type[BaseException], ...] = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_ORDER_PRE_SEND_RETRIES = 1
_GET_RETRIES = 2
_GET_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.ReadTimeout,
    *_PRE_SEND_ERRORS,
)

TRADES_CSV_HEADERS = [
    "trade_id",
    "mode",
    "match_key",
    "event_name",
    "status",
    "trigger_ts_ms",
    "leg1_ack_ts_ms",
    "leg2_ack_ts_ms",
    "total_exec_ms",
    "poly_side",
    "intended_poly_price",
    "actual_poly_fill_price",
    "poly_slippage_bps",
    "poly_shares_filled",
    "poly_usd_spent",
    "poly_order_id",
    "sx_side",
    "intended_sx_odds",
    "actual_sx_fill_odds",
    "sx_slippage_bps",
    "sx_stake_usd",
    "sx_order_hash",
    "intended_eff_cost",
    "actual_eff_cost",
    "intended_net_margin_pct",
    "actual_net_margin_pct",
    "expected_locked_profit_usd",
    "notes",
]


def is_poly_signature_rejection(msg: str) -> bool:
    """Server-side signature rejection (not a liquidity/FOK miss): e.g. 'invalid POLY_1271 signature'."""
    low = str(msg).lower()
    if "signer address" in low:
        return True
    return "signature" in low and ("invalid" in low or "does not match" in low or "signer" in low)


def plan_sx_self_hedge(stake: float, odds: float, opp_odds: float, win_fee: float) -> tuple[float, float] | None:
    """Equalising opposite-side SX stake ``x`` and the resulting locked P&L for an existing back bet.

    Existing: back A for ``stake`` at ``odds``. Hedge: back not-A for ``x`` at ``opp_odds``.
    A wins:     stake*(odds-1)*(1-fee) - x
    not-A wins: x*(opp_odds-1)*(1-fee) - stake      -> equal when x = (W + stake) / (1 + (opp_odds-1)*(1-fee))
    """
    if stake <= 0.0 or odds <= 1.0 or opp_odds <= 1.0:
        return None
    w = stake * (odds - 1.0) * (1.0 - win_fee)
    x = round((w + stake) / (1.0 + (opp_odds - 1.0) * (1.0 - win_fee)), 2)
    return x, round(w - x, 4)


@dataclass(slots=True, frozen=True)
class MicroSizePlan:
    """Validated micro-bankroll execution sizing and leg order."""

    eligible: bool
    reason: str
    first_venue: str
    second_venue: str
    payout_shares: float
    poly_limit_price: float
    poly_usd_spend: float
    sx_min_taker_odds: float
    sx_stake_usd: float
    expected_profit_usd: float


@dataclass(slots=True, frozen=True)
class ExecutionPlan:
    """Compatibility plan structure for Phase 1/2 interfaces."""

    first_venue: str
    second_venue: str
    poly_limit_price: float
    poly_size_shares: float
    sx_stake_usd: float


def round_price_to_tick(price: float, tick_size: float) -> float:
    """Round price safely to Polymarket tick size without exceeding 0.99."""
    if tick_size <= 0.0:
        return min(0.99, max(0.01, round(price, 2)))
    decimals = max(0, min(6, int(round(-math.log10(tick_size))))) if tick_size < 1.0 else 0
    steps = math.floor((price + 1e-12) / tick_size)
    rounded = round(steps * tick_size, decimals)
    return min(0.99, max(tick_size, rounded))


def round_sx_odds_to_ladder(prob: float, ladder_step: int = SX_DEFAULT_LADDER_STEP) -> int:
    """Convert implied probability (0..1) into SX Bet V3 1e20 integer aligned to ``ladder_step * 1e15``."""
    step_units = max(1, int(ladder_step)) * 10**15
    raw = int(round(prob * 1e20))
    aligned = (raw // step_units) * step_units
    return max(step_units, min(10**20 - step_units, aligned))


def size_micro_bankroll_trade(
    *,
    p_poly: float,
    poly_size_shares: float,
    o_sx: float,
    sx_size_usd: float,
    res: ArbMathResult,
    max_total_stake_usd: float = HARD_MAX_TOTAL_TRADE_USD,
    min_stake_per_leg_usd: float = 1.00,
    max_stake_per_leg_usd: float = 0.0,
    sx_min_order_usd: float = SX_EXCHANGE_MIN_USD,
    poly_min_order_size: float = 5.0,
    poly_tick_size: float = 0.01,
    max_slippage_bps: float = 0.0,
    use_poly_limit_min_shares: bool = False,
    max_poly_wallet_usd: float | None = None,
    max_sx_wallet_usd: float | None = None,
    min_net_margin: float = 0.0,
    max_net_margin: float = 0.0,
    depth_cushion_mult: float = 1.0,
    dry_run_hard_cap_usd: float | None = None,
) -> MicroSizePlan:
    """Profit-maximizing equal-payout sizing under a HARD combined cap of ``min(max_total_stake_usd, $5.00)``.

    Delegates to :func:`math_engine.compute_optimal_arb_stakes`: ``P* = P_max`` bounded by the
    total cap, wallets (fee buffer), top-of-book depth (optionally divided by ``depth_cushion_mult``)
    and any legacy per-leg cap. Skips with ``SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP`` rather than ever
    exceeding $5.00 total or forcing an unbalanced hedge. SX Bet (thinner P2P book) is always Leg 1.
    """
    first_venue = "sxbet"
    second_venue = "polymarket"

    def _skip(reason: str) -> MicroSizePlan:
        return MicroSizePlan(
            eligible=False,
            reason=reason,
            first_venue=first_venue,
            second_venue=second_venue,
            payout_shares=0.0,
            poly_limit_price=p_poly,
            poly_usd_spend=0.0,
            sx_min_taker_odds=o_sx,
            sx_stake_usd=0.0,
            expected_profit_usd=0.0,
        )

    if res.c_poly <= 0.0 or res.c_sx <= 0.0 or not res.is_arb:
        return _skip("SKIP_MIN_SIZE_OR_BUDGET: non-positive arbitrage edge or invalid effective costs")

    min_leg = max(POLY_EXCHANGE_MIN_USD, SX_EXCHANGE_MIN_USD, min_stake_per_leg_usd, sx_min_order_usd)
    cushion = max(1.0, float(depth_cushion_mult))
    poly_depth_payout = max(0.0, poly_size_shares) / cushion
    sx_depth_payout = (max(0.0, sx_size_usd) / cushion) / res.c_sx
    if max_stake_per_leg_usd > 0.0:
        poly_depth_payout = min(poly_depth_payout, max_stake_per_leg_usd / res.c_poly)
        sx_depth_payout = min(sx_depth_payout, max_stake_per_leg_usd / res.c_sx)
    poly_min_payout = max(POLY_LIMIT_MIN_SHARES, poly_min_order_size) if use_poly_limit_min_shares else 0.0
    # Live: HARD $5 ceiling, always. Dry-run only: the caller may pass a paper ceiling (2 x DRY_RUN_MAX_STAKE_USD).
    hard_cap = HARD_MAX_TOTAL_TRADE_USD if dry_run_hard_cap_usd is None else float(dry_run_hard_cap_usd)
    cap = hard_cap if max_total_stake_usd <= 0.0 else min(max_total_stake_usd, hard_cap)

    opt = compute_optimal_arb_stakes(
        c_poly=res.c_poly,
        c_sx=res.c_sx,
        min_leg_stake_usd=min_leg,
        max_total_trade_usd=cap,
        hard_cap_usd=hard_cap,
        min_net_margin=min_net_margin,
        max_net_margin=max_net_margin,
        avail_poly_usd=max_poly_wallet_usd if (max_poly_wallet_usd is not None and max_poly_wallet_usd > 0.0) else None,
        avail_sx_usd=max_sx_wallet_usd if (max_sx_wallet_usd is not None and max_sx_wallet_usd > 0.0) else None,
        poly_depth_payout=poly_depth_payout,
        sx_depth_payout=sx_depth_payout,
        poly_min_payout_shares=poly_min_payout,
    )
    if not opt.feasible:
        return _skip(opt.reason)

    # Hard assertions immediately before any order can be built from this plan
    assert opt.stake_poly_usd + 1e-9 >= min_leg and opt.stake_sx_usd + 1e-9 >= min_leg
    assert opt.stake_poly_usd + opt.stake_sx_usd <= cap + 1e-9 <= hard_cap + 2e-9
    assert opt.profit_if_poly_wins >= 0.01 - 1e-9 and opt.profit_if_sx_wins >= 0.01 - 1e-9

    poly_cap_px = round_price_to_tick(p_poly * (1.0 + max_slippage_bps / 10_000.0), poly_tick_size)
    if poly_cap_px < p_poly:
        poly_cap_px = round_price_to_tick(p_poly, poly_tick_size) or p_poly
    sx_min_odds = max(1.001, o_sx * (1.0 - max_slippage_bps / 10_000.0))

    return MicroSizePlan(
        eligible=True,
        reason="OK",
        first_venue=first_venue,
        second_venue=second_venue,
        payout_shares=opt.payout_if_poly_wins,
        poly_limit_price=poly_cap_px,
        poly_usd_spend=opt.stake_poly_usd,
        sx_min_taker_odds=sx_min_odds,
        sx_stake_usd=opt.stake_sx_usd,
        expected_profit_usd=opt.guaranteed_profit_usd,
    )


class ArbExecutor:
    """Thin-leg-first FOK arbitrage executor with $1.50 micro-bankroll protection & audit telemetry."""

    def __init__(
        self,
        settings: Settings,
        *,
        poly_constraints_fn: Callable[[str], tuple[float, float]] | None = None,
        poly_fee_fn: Callable[[str], float] | None = None,
        clob_client: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._poly_constraints_fn = poly_constraints_fn or (lambda _tid: (5.0, 0.01))
        self._poly_fee_fn = poly_fee_fn or (lambda _tid: self.settings.poly_fee_rate)
        self._clob_client = clob_client
        self._owns_http = http_client is None
        # HTTP/1.1: SX Bet sends HTTP/2 GOAWAY after ~10k streams, which would reset an in-flight leg-2 order.
        self.http = http_client or httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=6, keepalive_expiry=15.0),
        )
        self._owns_poly_http = http_client is None
        self.poly_http = http_client or httpx.AsyncClient(
            http2=True,
            proxy=settings.poly_proxy_url or None,
            timeout=httpx.Timeout(12.0, connect=6.0),
        )

        self.geoblocked: bool = False
        self.geoblock_info: dict[str, Any] = {"blocked": None, "country": "", "region": "", "ip": ""}
        self.kill_switch_engaged: bool = False
        self.kill_switch_reason: str = ""
        self.kill_switch_ts: float = 0.0
        self.last_preflight: dict[str, Any] | None = None
        self._exec_lock = asyncio.Lock()
        self._in_flight: int = 0
        self._recent_records: deque[ExecutionRecord] = deque(maxlen=200)
        self._sx_metadata: dict[str, Any] | None = None
        self._cached_balances: dict[str, float | None] = {"poly_usdc": None, "sx_usdc": None}
        self._cached_balances_ts: float = 0.0
        self._dedup_locks: dict[str, float] = {}
        self._dedup_hydrated: bool = False
        self._quarantined_keys: set[str] = set()
        self._pair_verify_cache: dict[tuple[Any, ...], tuple[bool, str]] = {}
        self._exposure_snapshot: dict[str, Any] | None = None
        self._exposure_snapshot_ts: float = 0.0
        self._recovery_bypass_trade_id: str = ""
        # Polymarket signature circuit breaker (server rejecting valid-looking signed orders, e.g. POLY_1271 issue)
        self.poly_signing_broken_until: float = 0.0
        self.poly_signing_error: str = ""
        self._soccer_1x2_logged: set[str] = set()
        self._pair_cache: dict[str, MatchedPair] = {}
        self._hydrate_kill_switch_sync()

    @staticmethod
    def canonical_lock_key(pair: MatchedPair) -> str:
        """Build deduplication key ``(canonical_event_id, market_type, line)``."""
        from matcher import parse_sx_canonical, _split_event_teams

        ta, tb = _split_event_teams(pair.event_title)
        canon_ev = f"{pair.sport}:{'|'.join(sorted(t for t in (ta, tb) if t))}"
        o1 = pair.sx_outcome_one.strip().lower()
        if pair.sx_line is not None and ("over" in o1 or "under" in o1):
            mkt_type = "GAME_TOTAL"
        elif pair.sx_line is not None:
            mkt_type = "SPREAD"
        else:
            mkt_type = "MONEYLINE"
        line_key = f"{abs(pair.sx_line):.3f}" if pair.sx_line is not None else "ML"
        return f"{canon_ev}:{mkt_type}:{line_key}"

    def is_sport_blocked(self, pair: MatchedPair) -> bool:
        """True when ``pair.sport`` is listed in BLOCKED_SPORTS (e.g. thin esports books)."""
        return (pair.sport or "").strip().lower() in self.settings.blocked_sports

    def leg2_depth_required_usd(self, leg2_stake_usd: float) -> float:
        return max(float(self.settings.leg2_depth_mult) * float(leg2_stake_usd), float(self.settings.leg2_min_depth_usd))

    def is_soccer_1x2_blocked(self, pair: MatchedPair) -> bool:
        """True when a soccer 3-way leg pair must be excluded from execution by ALLOW_SOCCER_1X2_BINARY=False."""
        if self.settings.allow_soccer_1x2_binary:
            return False
        return pair.sport == "soccer" and (pair.market_family == "BINARY_1X2_LEG" or int(pair.sx_market_type or 0) == 1)

    def _get_sx_min_order_usd(self) -> float:
        """Return SX Bet minimum order size in USD from ``orderSizeMinimumBaseUnits`` metadata."""
        meta = self._sx_metadata or {}
        raw = (meta.get("activeAsset") or {}).get("orderSizeMinimumBaseUnits") or meta.get("orderSizeMinimumBaseUnits") or 0
        try:
            usd = float(raw) / 1e6 if float(raw) > 100 else float(raw)
        except (TypeError, ValueError):
            usd = 0.0
        return max(SX_EXCHANGE_MIN_USD, usd)

    def verify_pair_invariant_before_trade(
        self,
        pair: MatchedPair,
        *,
        p_poly: float = 0.0,
        o_sx: float = 0.0,
    ) -> tuple[bool, str]:
        """Layer 4 pre-trade invariant gate verifying all 6 canonical fields & polarity before Leg 1."""
        now_ts = time.time()
        if pair.kickoff_ts <= 0.0 or now_ts >= (pair.kickoff_ts - float(self.settings.prematch_cutoff_sec)):
            return False, "SKIP_INPLAY_OR_NEAR_START"
        if pair.period_scope == "UNKNOWN" or pair.market_family == "UNKNOWN":
            return False, "ABORT_INVARIANT_MISMATCH: UNKNOWN period_scope/market_family"
        parity_ok, parity_reason, _parity_key = verify_settlement_parity(pair)
        if not parity_ok:
            return False, f"ABORT_INVARIANT_MISMATCH: {parity_reason}"
        ok_fast, reason = validate_matched_pair_fast(
            pair,
            allow_player_props=self.settings.enable_player_props,
            allow_spreads=self.settings.enable_spreads,
        )
        if not ok_fast:
            return False, reason
        ok_pol, pol_reason = verify_outcome_polarity(pair, allow_spreads=self.settings.enable_spreads)
        if not ok_pol:
            return False, pol_reason
        if p_poly > 0.0 and o_sx > 1.0 and (p_poly + (1.0 / o_sx)) >= 1.0:
            return False, "no_raw_arb_at_invariant_check"
        return True, "OK"

    async def _check_daily_loss_breaker(self) -> tuple[bool, float]:
        """Compute realized 24h loss/unhedged exposure in SQLite and trip Kill Switch if >= cap."""
        max_loss = float(self.settings.max_daily_realized_loss_usd)
        cutoff_ms = int((time.time() - 86400.0) * 1000)
        if not self.settings.sqlite_db_path.exists():
            return False, 0.0
        total_loss = 0.0
        try:
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                async with db.execute(
                    """
                    SELECT status, poly_usd_spent, sx_stake_usd, expected_locked_profit_usd
                    FROM executions
                    WHERE mode = 'LIVE' AND trigger_ts_ms >= ?
                    """,
                    (cutoff_ms,),
                ) as cur:
                    async for status, p_usd, s_usd, pnl in cur:
                        if status == "UNHEDGED_CRITICAL":
                            total_loss += float(p_usd or 0.0) + float(s_usd or 0.0)
                        elif float(pnl or 0.0) < 0.0:
                            total_loss += abs(float(pnl))
        except Exception:
            return False, 0.0
        if max_loss > 0.0 and total_loss >= max_loss - 1e-6:
            self.set_kill_switch(True, reason=f"MAX_DAILY_REALIZED_LOSS_REACHED(${total_loss:.2f}>=${max_loss:.2f})")
            return True, total_loss
        return False, total_loss

    def verify_bet_fast(
        self,
        pair: MatchedPair,
        res: ArbMathResult,
        *,
        p_poly: float,
        o_sx: float,
    ) -> tuple[bool, str]:
        """Sub-millisecond RAM verification that both legs target the same market and form a valid net arb."""
        if p_poly <= 0.0 or p_poly >= 1.0 or o_sx <= 1.0:
            return False, f"invalid_live_prices(p_poly={p_poly},o_sx={o_sx})"
        raw_implied = p_poly + (1.0 / o_sx)
        if raw_implied >= 1.0:
            return False, f"no_raw_arb(implied={raw_implied:.4f}>=1.0)"
        s = self.settings
        if (
            not res.is_arb
            or res.p_total > (1.0 - s.min_net_margin + 1e-9)
            or (res.net_margin + 1e-9) < s.min_net_margin
        ):
            return False, f"insufficient_net_arb_margin({res.net_margin*100:.2f}%)"
        if s.max_net_margin > 0.0 and res.net_margin > s.max_net_margin + 1e-9:
            return False, f"QUARANTINE_SUSPICIOUS_MARGIN({res.net_margin*100:.2f}%>{s.max_net_margin*100:.2f}%)"

        cache_key = (
            pair.match_key,
            pair.poly_question,
            pair.poly_outcome,
            pair.sx_market_hash,
            pair.sx_outcome_one,
            pair.sx_outcome_two,
            pair.sx_side,
            pair.sx_target_outcome_name,
            pair.sx_line,
            pair.sx_market_type,
            pair.sport,
            pair.event_title,
            pair.poly_outcome_label,
            pair.sx_taker_outcome_label,
            pair.sx_is_outcome_one_taker,
            s.enable_player_props,
            s.enable_spreads,
        )
        cached = self._pair_verify_cache.get(cache_key)
        if cached is None:
            cached = validate_matched_pair_fast(
                pair,
                allow_player_props=s.enable_player_props,
                allow_spreads=s.enable_spreads,
            )
            if len(self._pair_verify_cache) >= 10_000:
                self._pair_verify_cache.clear()
            self._pair_verify_cache[cache_key] = cached
        return cached

    async def clear_dedup_locks(self) -> None:
        """Clear in-memory and SQLite deduplication locks (primarily for tests/reset)."""
        self._dedup_locks.clear()
        self._dedup_hydrated = False
        try:
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await db.execute("DELETE FROM execution_locks")
                try:
                    await db.execute("DELETE FROM active_event_locks")
                except Exception:
                    pass
                await db.commit()
        except Exception:
            pass

    async def is_dedup_locked(self, pair: MatchedPair, now_ts: float | None = None) -> bool:
        """Return True if an execution attempt already occurred on this market within ``dedup_lock_sec``."""
        if self.settings.dedup_lock_sec <= 0:
            return False
        now = now_ts if now_ts is not None else time.time()
        mode_prefix = "LIVE" if self.is_live_active else "DRY_RUN"
        lock_key = f"{mode_prefix}:{self.canonical_lock_key(pair)}"
        mem_exp = self._dedup_locks.get(lock_key, 0.0)
        if mem_exp > now:
            return True
        if self._dedup_hydrated:
            return False
        try:
            self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await db.execute(
                    "CREATE TABLE IF NOT EXISTS execution_locks (lock_key TEXT PRIMARY KEY, locked_until_ts REAL NOT NULL, trade_id TEXT NOT NULL, created_ts REAL NOT NULL)"
                )
                async with db.execute(
                    "SELECT lock_key, locked_until_ts FROM execution_locks WHERE locked_until_ts > ?", (now,)
                ) as cur:
                    rows = await cur.fetchall()
                    for rk, r_exp in rows:
                        self._dedup_locks[str(rk)] = float(r_exp)
                self._dedup_hydrated = True
                return self._dedup_locks.get(lock_key, 0.0) > now
        except Exception as exc:
            logger.debug("Dedup lock SQLite read fallback: %s", exc)
        return False

    async def acquire_dedup_lock(
        self,
        pair: MatchedPair,
        trade_id: str,
        now_ts: float | None = None,
        *,
        ttl_sec: float | None = None,
    ) -> None:
        """Persist deduplication lock in memory + SQLite scoped by mode (DRY_RUN vs LIVE)."""
        lock_sec = float(ttl_sec) if ttl_sec is not None else float(self.settings.dedup_lock_sec)
        if lock_sec <= 0:
            return
        now = now_ts if now_ts is not None else time.time()
        until_ts = now + lock_sec
        mode_prefix = "LIVE" if self.is_live_active else "DRY_RUN"
        lock_key = f"{mode_prefix}:{self.canonical_lock_key(pair)}"
        self._dedup_locks[lock_key] = until_ts
        try:
            self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await db.execute(
                    "CREATE TABLE IF NOT EXISTS execution_locks (lock_key TEXT PRIMARY KEY, locked_until_ts REAL NOT NULL, trade_id TEXT NOT NULL, created_ts REAL NOT NULL)"
                )
                await db.execute(
                    "INSERT OR REPLACE INTO execution_locks (lock_key, locked_until_ts, trade_id, created_ts) VALUES (?, ?, ?, ?)",
                    (lock_key, until_ts, trade_id, now),
                )
                await db.commit()
        except Exception as exc:
            logger.warning("Dedup lock SQLite persist warning: %s", exc)

    # ------------------------------------------------------------------
    # Single-shot exposure locks (persistent, WAL, settlement-released only)
    # ------------------------------------------------------------------
    _LOCK_BLOCKING_STATUSES = ("PENDING", "LOCKED_OPEN", "FILLED", "OPEN")

    @staticmethod
    def normalized_event_key(pair: MatchedPair) -> str:
        """``sport|kickoff_utc_date|teamA|teamB`` (teams normalized & sorted) — venue/title-order independent."""
        from datetime import datetime, timezone

        from matcher import _split_event_teams

        ta, tb = _split_event_teams(pair.event_title)
        teams = "|".join(sorted(t for t in (ta, tb) if t)) or " ".join(sorted(pair.event_title.lower().split()))
        day = datetime.fromtimestamp(pair.kickoff_ts, tz=timezone.utc).strftime("%Y-%m-%d") if pair.kickoff_ts > 0 else "nodate"
        return f"{pair.sport}|{day}|{teams}"

    @classmethod
    def canonical_pick_key(cls, pair: MatchedPair) -> tuple[str, str, str, str]:
        """``(normalized_event_key, market_family, period_scope, line_value)``."""
        from matcher import verify_settlement_parity

        ok, _reason, key = verify_settlement_parity(pair)
        fam = key[0] if ok else (pair.market_family or "UNKNOWN")
        scope = key[1] if ok else (pair.period_scope or "UNKNOWN")
        line_val = key[3] if ok else (f"{abs(pair.sx_line):.1f}" if pair.sx_line is not None else "NONE")
        return cls.normalized_event_key(pair), fam, scope, line_val

    @staticmethod
    def _event_lock_key(pair: MatchedPair) -> tuple[str, str, str]:
        ev, fam, scope, _line = ArbExecutor.canonical_pick_key(pair)
        return ev, fam, scope

    async def _ensure_lock_table(self, db: aiosqlite.Connection) -> None:
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute("PRAGMA busy_timeout=5000;")
        async with db.execute("PRAGMA table_info(active_event_locks)") as cur:
            cols = {str(r[1]) for r in await cur.fetchall()}
        if cols and "pick_key" not in cols:
            # Migrate legacy (event_key, market_family, period_scope)-keyed table WITHOUT dropping exposure
            legacy = f"active_event_locks_legacy_{int(time.time())}"
            await db.execute(f"ALTER TABLE active_event_locks RENAME TO {legacy}")
            cols = set()
            await self._create_lock_table(db)
            await db.execute(
                f"""
                INSERT OR IGNORE INTO active_event_locks (
                    lock_id, mode, event_key, market_family, period_scope, line_value, pick_key,
                    sx_market_hash, poly_condition_id, poly_token_id, match_key, event_title, kickoff_ts,
                    stake_usd, status, reason, created_ts, updated_ts
                )
                SELECT trade_id, mode, event_key, market_family, period_scope, 'ANY',
                       event_key || '#' || market_family || '#' || period_scope || '#ANY',
                       sx_market_hash, '', poly_token_id, '', event_key, 0.0, stake_usd,
                       CASE WHEN status IN ('PENDING','FILLED','OPEN','LOCKED_OPEN') THEN 'LOCKED_OPEN'
                            ELSE 'ABORTED_NO_FILL' END,
                       'migrated_from_legacy', created_ts, created_ts
                FROM {legacy}
                """
            )
        if not cols:
            await self._create_lock_table(db)

    @staticmethod
    async def _create_lock_table(db: aiosqlite.Connection) -> None:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS active_event_locks (
                lock_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                event_key TEXT NOT NULL,
                market_family TEXT NOT NULL,
                period_scope TEXT NOT NULL,
                line_value TEXT NOT NULL,
                pick_key TEXT NOT NULL,
                sx_market_hash TEXT NOT NULL,
                poly_condition_id TEXT NOT NULL,
                poly_token_id TEXT NOT NULL,
                match_key TEXT NOT NULL,
                event_title TEXT NOT NULL,
                kickoff_ts REAL NOT NULL,
                stake_usd REAL NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                created_ts REAL NOT NULL,
                updated_ts REAL NOT NULL
            )
            """
        )
        await db.execute("CREATE INDEX IF NOT EXISTS idx_ael_pick ON active_event_locks(pick_key, status)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_ael_event ON active_event_locks(event_key, status)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_ael_sx ON active_event_locks(sx_market_hash, status)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_ael_poly ON active_event_locks(poly_condition_id, poly_token_id, status)")

    async def _find_blocking_lock(self, db: aiosqlite.Connection, pair: MatchedPair, mode: str) -> tuple[str, str] | None:
        ev_key, fam, scope, line_val = self.canonical_pick_key(pair)
        pick_key = f"{ev_key}#{fam}#{scope}#{line_val}"
        placeholders = ",".join("?" for _ in self._LOCK_BLOCKING_STATUSES)
        cond_id = (pair.poly_condition_id or "").strip()
        async with db.execute(
            f"""
            SELECT lock_id, status, pick_key, event_key, sx_market_hash, poly_condition_id, poly_token_id
            FROM active_event_locks
            WHERE mode = ? AND status IN ({placeholders})
              AND (
                    pick_key = ?
                 OR event_key = ?
                 OR sx_market_hash = ?
                 OR poly_token_id = ?
                 OR (? != '' AND poly_condition_id = ?)
              )
            LIMIT 1
            """,
            (mode, *self._LOCK_BLOCKING_STATUSES, pick_key, ev_key, pair.sx_market_hash, pair.poly_token_id, cond_id, cond_id),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        lock_id, status, r_pick, r_ev, r_sx, r_cid, r_tok = (str(x or "") for x in row)
        if r_pick == pick_key:
            which = "canonical pick"
        elif r_sx == pair.sx_market_hash:
            which = "sx_market_hash"
        elif r_tok == pair.poly_token_id or (cond_id and r_cid == cond_id):
            which = "poly_condition_id/token_id"
        else:
            which = "event (same match)"
        return lock_id, f"SKIP_ALREADY_EXPOSED: {status} lock {lock_id} on {which} ({r_pick})"

    async def is_event_exposed(self, pair: MatchedPair, mode: str) -> tuple[bool, str]:
        """Read-only pre-dispatch check; FAILS CLOSED (exposed=True) if the lock store is unreadable."""
        try:
            self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await self._ensure_lock_table(db)
                await db.commit()
                hit = await self._find_blocking_lock(db, pair, mode)
            return (True, hit[1]) if hit else (False, "OK")
        except Exception as exc:
            logger.error("active_event_locks read failed (fail-closed) for %s: %s", pair.match_key, exc)
            return True, f"SKIP_ALREADY_EXPOSED: lock store unavailable, fail-closed ({exc})"

    async def check_and_acquire_event_lock(
        self,
        pair: MatchedPair,
        stake_usd: float,
        trade_id: str,
        mode: str = "LIVE",
    ) -> tuple[bool, str]:
        """Atomically (``BEGIN IMMEDIATE``) verify no exposure on pick/market/event and write a PENDING lock.

        Written BEFORE Leg 1 is sent. Never expires on a timer: only ``ABORTED_NO_FILL`` (Leg 1 filled
        nothing) or ``SETTLED`` (event settled + confirmed on both venues) stop it from blocking.
        Fails CLOSED on any SQLite error.
        """
        ev_key, fam, scope, line_val = self.canonical_pick_key(pair)
        pick_key = f"{ev_key}#{fam}#{scope}#{line_val}"
        now = time.time()
        try:
            self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.settings.sqlite_db_path, isolation_level=None) as db:
                await self._ensure_lock_table(db)
                await db.execute("BEGIN IMMEDIATE")
                try:
                    hit = await self._find_blocking_lock(db, pair, mode)
                    if hit is not None:
                        await db.execute("ROLLBACK")
                        return False, hit[1]
                    await db.execute(
                        """
                        INSERT INTO active_event_locks (
                            lock_id, mode, event_key, market_family, period_scope, line_value, pick_key,
                            sx_market_hash, poly_condition_id, poly_token_id, match_key, event_title, kickoff_ts,
                            stake_usd, status, reason, created_ts, updated_ts
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', '', ?, ?)
                        """,
                        (
                            trade_id, mode, ev_key, fam, scope, line_val, pick_key,
                            pair.sx_market_hash, (pair.poly_condition_id or "").strip(), pair.poly_token_id,
                            pair.match_key, pair.event_title, float(pair.kickoff_ts), float(stake_usd), now, now,
                        ),
                    )
                    await db.execute("COMMIT")
                except BaseException:
                    try:
                        await db.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            return True, "OK"
        except Exception as exc:
            logger.error("active_event_locks write failed (fail-closed) for %s: %s", pair.match_key, exc)
            return False, f"SKIP_ALREADY_EXPOSED: lock store unavailable, fail-closed ({exc})"

    async def update_event_lock_status(
        self,
        pair: MatchedPair,
        status: str,
        *,
        trade_id: str | None = None,
        reason: str = "",
    ) -> None:
        """Transition a lock (PENDING -> LOCKED_OPEN | ABORTED_NO_FILL, LOCKED_OPEN -> SETTLED)."""
        ev_key, fam, scope, line_val = self.canonical_pick_key(pair)
        pick_key = f"{ev_key}#{fam}#{scope}#{line_val}"
        try:
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await self._ensure_lock_table(db)
                if trade_id:
                    await db.execute(
                        "UPDATE active_event_locks SET status = ?, reason = ?, updated_ts = ? WHERE lock_id = ?",
                        (status, reason, time.time(), trade_id),
                    )
                else:
                    await db.execute(
                        "UPDATE active_event_locks SET status = ?, reason = ?, updated_ts = ? WHERE pick_key = ? AND status = 'PENDING'",
                        (status, reason, time.time(), pick_key),
                    )
                await db.commit()
        except Exception as exc:
            logger.error("active_event_locks status update to %s failed for %s: %s", status, pair.match_key, exc)

    async def settle_event_locks(self, lock_ids: list[str], reason: str) -> int:
        """Mark LOCKED_OPEN locks SETTLED (called only after settlement is confirmed on both venues)."""
        if not lock_ids:
            return 0
        try:
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await self._ensure_lock_table(db)
                placeholders = ",".join("?" for _ in lock_ids)
                cur = await db.execute(
                    f"UPDATE active_event_locks SET status = 'SETTLED', reason = ?, updated_ts = ? "
                    f"WHERE status = 'LOCKED_OPEN' AND lock_id IN ({placeholders})",
                    (reason, time.time(), *lock_ids),
                )
                await db.commit()
                return int(cur.rowcount or 0)
        except Exception as exc:
            logger.error("settle_event_locks failed: %s", exc)
            return 0

    async def reconcile_settled_locks(self, snapshot: dict[str, Any]) -> int:
        """Release LIVE locks only when SX shows the market settled AND Polymarket has no open (unredeemed) position."""
        settled_sx = {str(t.get("market_hash") or "") for t in (snapshot.get("recently_settled") or [])}
        open_sx = {str(t.get("market_hash") or "") for t in (snapshot.get("sx_open_trades") or [])}
        open_poly_tokens = {
            str(p.get("token_id") or "") for p in (snapshot.get("poly_positions") or []) if not p.get("redeemable")
        }
        if not snapshot.get("poly_fetch_ok") or not snapshot.get("sx_fetch_ok"):
            return 0
        now = time.time()
        to_settle: list[str] = []
        try:
            async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
                await self._ensure_lock_table(db)
                await db.commit()
                async with db.execute(
                    "SELECT lock_id, sx_market_hash, poly_token_id, kickoff_ts FROM active_event_locks "
                    "WHERE mode = 'LIVE' AND status = 'LOCKED_OPEN'"
                ) as cur:
                    for lock_id, sx_hash, tok, kick in await cur.fetchall():
                        if float(kick or 0.0) > now:
                            continue
                        if sx_hash in settled_sx and sx_hash not in open_sx and tok not in open_poly_tokens:
                            to_settle.append(str(lock_id))
        except Exception as exc:
            logger.error("reconcile_settled_locks read failed: %s", exc)
            return 0
        return await self.settle_event_locks(to_settle, "settled_confirmed_both_venues")

    async def check_exchange_exposure(self, pair: MatchedPair) -> tuple[bool, str]:
        """LIVE-only: block if either venue already shows an open position on this market/event (fail-closed)."""
        from active_bets import reconcile_active_bets
        from matcher import _split_event_teams, normalize_name

        now = time.time()
        snap = self._exposure_snapshot
        if snap is None or (now - self._exposure_snapshot_ts) > 20.0:
            try:
                snap = await reconcile_active_bets(self.settings, self.http)
            except Exception as exc:
                return True, f"SKIP_ALREADY_EXPOSED: exchange reconciliation failed, fail-closed ({exc})"
            self._exposure_snapshot = snap
            self._exposure_snapshot_ts = now
            try:
                await self.reconcile_settled_locks(snap)
            except Exception:
                pass
        if self.settings.poly_funder_address and not snap.get("poly_fetch_ok"):
            return True, "SKIP_ALREADY_EXPOSED: Polymarket positions unavailable, fail-closed"
        if self.settings.sx_safe_address and not snap.get("sx_fetch_ok"):
            return True, "SKIP_ALREADY_EXPOSED: SX Bet open trades unavailable, fail-closed"

        cond_id = (pair.poly_condition_id or "").strip().lower()
        for pos in snap.get("poly_positions") or []:
            if pos.get("redeemable"):
                continue
            if str(pos.get("token_id") or "") == pair.poly_token_id or (
                cond_id and str(pos.get("condition_id") or "").strip().lower() == cond_id
            ):
                return True, f"SKIP_ALREADY_EXPOSED: open Polymarket position on market {cond_id or pair.poly_token_id}"
        for t in snap.get("sx_open_trades") or []:
            if str(t.get("market_hash") or "") == pair.sx_market_hash:
                return True, f"SKIP_ALREADY_EXPOSED: open SX Bet trade on market {pair.sx_market_hash}"

        ta, tb = _split_event_teams(pair.event_title)
        if ta and tb:
            items = [*(snap.get("poly_positions") or []), *(snap.get("sx_open_trades") or [])]
            for it in items:
                if it.get("redeemable"):
                    continue
                title = normalize_name(str(it.get("title") or ""))
                if ta in title and tb in title:
                    return True, f"SKIP_ALREADY_EXPOSED: open venue position on same event ({it.get('title')})"
        return False, "OK"

    async def _send_telegram_alert(self, text: str) -> None:
        token = self.settings.telegram_bot_token
        chat_id = self.settings.telegram_chat_id
        if not (token and chat_id):
            return
        try:
            await self.http.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
            )
        except Exception as exc:
            logger.debug("Executor Telegram alert failed: %s", exc)

    def update_cached_balances(self, poly_usdc: float | None, sx_usdc: float | None) -> None:
        """Store latest background-refreshed wallet balances for 0ms pre-flight checks."""
        if poly_usdc is not None:
            self._cached_balances["poly_usdc"] = float(poly_usdc)
        if sx_usdc is not None:
            self._cached_balances["sx_usdc"] = float(sx_usdc)
        if poly_usdc is not None or sx_usdc is not None:
            self._cached_balances_ts = time.time()

    async def warm_up(self) -> None:
        """Pre-warm CLOB L2 client, SX /metadata/obv3, and wallet balances off the hot execution path."""
        try:
            if self.settings.poly_private_key:
                await asyncio.to_thread(self._ensure_clob_client)
        except Exception as exc:
            logger.warning("CLOB client pre-warm skipped: %s", exc)
        try:
            await self._fetch_sx_metadata()
        except Exception as exc:
            logger.warning("SX metadata pre-warm skipped: %s", exc)
        try:
            bals = await self._fetch_venue_balances()
            self.update_cached_balances(bals.get("poly_usdc"), bals.get("sx_usdc"))
        except Exception as exc:
            logger.warning("Balance pre-warm skipped: %s", exc)

    async def close(self) -> None:
        if self._owns_http:
            await self.http.aclose()
        if self._owns_poly_http and self.poly_http is not self.http:
            await self.poly_http.aclose()

    def _hydrate_kill_switch_sync(self) -> None:
        """Load persisted kill-switch state from SQLite ``engine_state`` if present."""
        if not self.settings.sqlite_db_path.exists():
            return
        try:
            with sqlite3.connect(self.settings.sqlite_db_path) as con:
                cols = {r[1] for r in con.execute("PRAGMA table_info(engine_state)")}
                if not cols:
                    return
                row = con.execute(
                    "SELECT value, updated_at_ts FROM engine_state WHERE key = 'kill_switch'"
                ).fetchone()
                if row:
                    payload = json.loads(row[0]) if isinstance(row[0], str) else {}
                    self.kill_switch_engaged = bool(payload.get("engaged", False))
                    self.kill_switch_reason = str(payload.get("reason") or "")
                    self.kill_switch_ts = float(payload.get("ts") or row[1] or 0.0)
        except Exception:
            pass

    def _persist_kill_switch_sync(self) -> None:
        """Persist kill-switch state + reason + timestamp in SQLite ``engine_state``."""
        try:
            self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.settings.sqlite_db_path) as con:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS engine_state (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at_ts REAL NOT NULL)"
                )
                payload = json.dumps(
                    {
                        "engaged": self.kill_switch_engaged,
                        "reason": self.kill_switch_reason,
                        "ts": self.kill_switch_ts,
                    }
                )
                con.execute(
                    "INSERT OR REPLACE INTO engine_state (key, value, updated_at_ts) VALUES ('kill_switch', ?, ?)",
                    (payload, self.kill_switch_ts or time.time()),
                )
                con.commit()
        except Exception as exc:
            logger.debug("Kill switch SQLite persist warning: %s", exc)

    def set_kill_switch(self, engaged: bool, reason: str = "manual") -> None:
        self.kill_switch_engaged = engaged
        self.kill_switch_reason = reason
        self.kill_switch_ts = time.time()
        self._persist_kill_switch_sync()
        logger.warning("Execution Kill Switch %s (%s)", "ENGAGED" if engaged else "RESET", reason)

    @property
    def is_live_active(self) -> bool:
        return (
            not self.settings.dry_run
            and self.settings.live_trading_enabled
            and not self.geoblocked
            and not self.kill_switch_engaged
        )

    async def verify_geoblock_guard(self) -> dict[str, Any]:
        """Hard startup/pre-trade geoblock check (via ``poly_proxy_url`` if set); forces ``dry_run=True`` if blocked."""
        try:
            resp = await self.poly_http.get(self.settings.poly_geoblock_url)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                data = {"blocked": True, "error": "invalid_json"}
        except Exception as exc:
            logger.warning("Polymarket geoblock check error (%s); treating as unverified", exc)
            data = {"blocked": None, "error": str(exc)}

        self.geoblock_info = data
        if data.get("blocked") is True:
            self.geoblocked = True
            if self.settings.live_trading_enabled or not self.settings.dry_run:
                logger.critical(
                    "GEOBLOCKED_ABORT | country=%s region=%s ip=%s | Forcing DRY_RUN=True and refusing live orders.",
                    data.get("country"),
                    data.get("region"),
                    data.get("ip"),
                )
            self.settings.dry_run = True
        else:
            self.geoblocked = False
        return data

    def _assert_live_allowed(self) -> None:
        if self.settings.dry_run:
            raise RuntimeError("Live execution is strictly disabled in Phase 1 (DRY_RUN=True).")
        if not self.settings.live_trading_enabled:
            raise RuntimeError("Live execution requires LIVE_TRADING_ENABLED=True.")
        if self.geoblocked:
            raise RuntimeError("GEOBLOCKED_ABORT: Polymarket API geoblock active.")
        if self.kill_switch_engaged and not self._recovery_bypass_trade_id:
            raise RuntimeError("Execution blocked: Emergency Kill Switch is engaged.")

    @staticmethod
    def build_execution_plan(pair: MatchedPair, res: ArbMathResult) -> ExecutionPlan:
        """Sequence the thinner-liquidity venue first to minimize one-legged exposure."""
        first_venue = "polymarket" if res.stake_poly_usd <= res.stake_sx_usd else "sxbet"
        second_venue = "sxbet" if first_venue == "polymarket" else "polymarket"
        poly_shares = res.stake_poly_usd / res.c_poly if res.c_poly > 0.0 else 0.0
        return ExecutionPlan(
            first_venue=first_venue,
            second_venue=second_venue,
            poly_limit_price=res.c_poly - res.poly_fee,
            poly_size_shares=poly_shares,
            sx_stake_usd=res.stake_sx_usd,
        )

    def _ensure_clob_client(self) -> Any:
        if self._clob_client is not None:
            return self._clob_client
        if not self.settings.poly_private_key:
            raise RuntimeError("POLY_PRIVATE_KEY is missing in .env")
        from venues.polymarket import configure_clob_http_proxy

        configure_clob_http_proxy(self.settings.poly_proxy_url)
        try:
            from py_clob_client_v2.client import ClobClient
            from py_clob_client_v2.clob_types import ApiCreds
        except ImportError:
            from py_clob_client.client import ClobClient  # type: ignore[no-redef]
            from py_clob_client.clob_types import ApiCreds  # type: ignore[no-redef]

        creds = None
        if self.settings.poly_api_key and self.settings.poly_api_secret and self.settings.poly_api_passphrase:
            creds = ApiCreds(
                api_key=self.settings.poly_api_key,
                api_secret=self.settings.poly_api_secret,
                api_passphrase=self.settings.poly_api_passphrase,
            )
        client = ClobClient(
            host=self.settings.poly_clob_api_url,
            chain_id=137,
            key=self.settings.poly_private_key,
            creds=creds,
            signature_type=self.settings.poly_signature_type,
            funder=self.settings.poly_funder_address or None,
        )
        if creds is None:
            creds = client.create_or_derive_api_key()
            client.set_api_creds(creds)
        self._clob_client = client
        return client

    async def refresh_poly_collateral_allowance(self) -> dict[str, Any]:
        """Call ``update_balance_allowance`` at startup and query CLOB / on-chain ``pUSD`` fallback."""
        if not self.settings.poly_private_key:
            return {"balance_usd": 0.0, "source": "no_poly_key"}
        from venues.polymarket import fetch_clob_collateral_balance

        def _refresh() -> dict[str, Any]:
            client = self._ensure_clob_client()
            return fetch_clob_collateral_balance(
                client,
                signature_type=self.settings.poly_signature_type,
                funder_address=self.settings.poly_funder_address,
                refresh_allowance=True,
            )

        return await asyncio.to_thread(_refresh)

    async def _fetch_sx_metadata(self) -> dict[str, Any]:
        if self._sx_metadata is not None:
            return self._sx_metadata
        resp = await self._http_get_retry(f"{self.settings.sx_api_url}/metadata/obv3")
        resp.raise_for_status()
        body = resp.json()
        self._sx_metadata = body.get("data") or {}
        return self._sx_metadata

    def sign_polymarket_eip712(
        self,
        token_id: str,
        price: float,
        size_shares: float,
        *,
        allow_dry_sign: bool = False,
    ) -> dict[str, Any]:
        """Sign a Polymarket CLOB FOK market order locally via EIP-712."""
        if not allow_dry_sign:
            self._assert_live_allowed()
        client = self._ensure_clob_client()
        try:
            from py_clob_client_v2.clob_types import MarketOrderArgs, OrderType
            from py_clob_client_v2.order_builder.constants import BUY
        except ImportError:
            from py_clob_client.clob_types import MarketOrderArgs, OrderType  # type: ignore[no-redef]
            from py_clob_client.order_builder.constants import BUY  # type: ignore[no-redef]

        amount_usdc = round(price * size_shares, 2)
        args = MarketOrderArgs(
            token_id=token_id,
            amount=amount_usdc,
            side=BUY,
            price=price,
            order_type=OrderType.FOK,
        )
        signed = client.create_market_order(args)
        return {"signed_order": signed, "order_type": OrderType.FOK, "amount_usdc": amount_usdc}

    def sign_sxbet_eip712(
        self,
        market_hash: str,
        sx_side: int,
        odds: float,
        stake_usd: float,
        *,
        metadata: dict[str, Any] | None = None,
        allow_dry_sign: bool = False,
    ) -> dict[str, Any]:
        """Sign an SX Bet V3 ``OBv3 Escrow`` order locally via EIP-712."""
        if not allow_dry_sign:
            self._assert_live_allowed()
        if not self.settings.sx_private_key:
            raise RuntimeError("SX_PRIVATE_KEY is missing in .env")
        meta = metadata or self._sx_metadata
        if not meta:
            raise RuntimeError("SX Bet /metadata/obv3 must be loaded before signing.")

        account = Account.from_key(self.settings.sx_private_key)
        domain = meta["domain"]
        base_token = (meta.get("activeAsset") or {}).get("baseToken") or meta.get("activeBaseToken")
        ladder_step = int(meta.get("oddsLadderStepSize") or SX_DEFAULT_LADDER_STEP)

        total_bet_size = str(max(1_000_000, int(round(stake_usd * 1e6))))
        pct_odds = str(round_sx_odds_to_ladder(1.0 / odds, ladder_step=ladder_step))
        salt = str(secrets.randbits(250))
        expiry = int(time.time()) + 300
        is_outcome_one = sx_side == 1

        types = {
            "Order": [
                {"name": "marketHash", "type": "bytes32"},
                {"name": "baseToken", "type": "address"},
                {"name": "totalBetSize", "type": "uint256"},
                {"name": "percentageOdds", "type": "uint256"},
                {"name": "salt", "type": "uint256"},
                {"name": "expiry", "type": "uint256"},
                {"name": "maker", "type": "address"},
                {"name": "isMakerBettingOutcomeOne", "type": "bool"},
            ]
        }
        message = {
            "marketHash": market_hash,
            "baseToken": base_token,
            "totalBetSize": int(total_bet_size),
            "percentageOdds": int(pct_odds),
            "salt": int(salt),
            "expiry": expiry,
            "maker": account.address,
            "isMakerBettingOutcomeOne": is_outcome_one,
        }
        signable = encode_typed_data(domain_data=domain, message_types=types, message_data=message)
        signed = Account.sign_message(signable, private_key=self.settings.sx_private_key)
        sig_hex = signed.signature.hex()
        order_sig = sig_hex if sig_hex.startswith("0x") else ("0x" + sig_hex)
        return {
            "orders": [
                {
                    "marketHash": market_hash,
                    "baseToken": base_token,
                    "totalBetSize": total_bet_size,
                    "percentageOdds": pct_odds,
                    "salt": salt,
                    "expiry": expiry,
                    "maker": account.address,
                    "isMakerBettingOutcomeOne": is_outcome_one,
                    "orderSignature": order_sig,
                    "timeInForce": "FOK",
                }
            ],
            "waitForOutcome": True,
        }

    async def _submit_poly_fok(self, pair: MatchedPair, limit_price: float, usd_spend: float) -> dict[str, Any]:
        """Submit Polymarket FOK market buy via ``py-clob-client-v2`` and resolve actual weighted fill."""
        client = self._ensure_clob_client()
        try:
            from py_clob_client_v2.clob_types import MarketOrderArgs, OrderType
            from py_clob_client_v2.order_builder.constants import BUY
        except ImportError:
            from py_clob_client.clob_types import MarketOrderArgs, OrderType  # type: ignore[no-redef]
            from py_clob_client.order_builder.constants import BUY  # type: ignore[no-redef]

        def _post() -> dict[str, Any]:
            args = MarketOrderArgs(
                token_id=pair.poly_token_id,
                amount=round(usd_spend, 2),
                side=BUY,
                price=limit_price,
                order_type=OrderType.FOK,
            )
            submit_ts = time.time()
            try:
                signed = client.create_market_order(args)
            except Exception as exc:
                logger.warning("Polymarket order build error for %s: %s", pair.match_key, exc)
                return {"filled": False, "order_id": "", "fill_price": limit_price, "shares_filled": 0.0,
                        "usd_spent": 0.0, "error": str(exc), "definitive_miss": True}
            try:
                res = client.post_order(signed, OrderType.FOK)
            except Exception as exc:
                msg = str(exc)
                # HTTP 4xx from the CLOB (e.g. "couldn't be fully filled") is a definitive reject;
                # timeouts/connection resets after sending are NOT - the order may have matched.
                definitive = "status_code=4" in msg or "fully filled or killed" in msg
                if not definitive:
                    rec = self._reconcile_poly_fill_sync(pair.poly_token_id, submit_ts)
                    if rec is not None:
                        return {"filled": True, "order_id": "", "fill_price": rec[1], "shares_filled": rec[0],
                                "usd_spent": rec[0] * rec[1], "reconciled": True}
                logger.warning("Polymarket FOK order error for %s: %s", pair.match_key, exc)
                if is_poly_signature_rejection(msg):
                    self.trip_poly_signing_breaker(msg)
                return {
                    "filled": False,
                    "order_id": "",
                    "fill_price": limit_price,
                    "shares_filled": 0.0,
                    "usd_spent": 0.0,
                    "error": msg,
                    "definitive_miss": definitive,
                }
            order_id = str((res or {}).get("orderID") or (res or {}).get("id") or "")
            status_str = str((res or {}).get("status") or "").upper()
            success = bool((res or {}).get("success")) and status_str not in {"CANCELED", "REJECTED", "UNMATCHED"}
            making = float((res or {}).get("makingAmount") or 0.0)
            taking = float((res or {}).get("takingAmount") or 0.0)
            if making > 1000:
                making /= 1e6
            if taking > 1000:
                taking /= 1e6

            if order_id and (taking <= 0.0 or making <= 0.0 or not success):
                for retry_idx in range(2):
                    if retry_idx > 0:
                        time.sleep(0.35)
                    try:
                        info = client.get_order(order_id)
                        if isinstance(info, dict):
                            size_matched = float(info.get("size_matched") or 0.0)
                            avg_px = float(info.get("price") or limit_price)
                            if size_matched > 0.0:
                                taking = size_matched
                                making = size_matched * avg_px
                                success = True
                                break
                    except Exception:
                        break

            if not (success and taking > 0.0):
                rec = self._reconcile_poly_fill_sync(pair.poly_token_id, submit_ts)
                if rec is not None:
                    taking, making, success = rec[0], rec[0] * rec[1], True
            fill_price = (making / taking) if taking > 0.0 and making > 0.0 else limit_price
            filled = success and taking > 0.0
            if filled and self.poly_signing_broken_until:
                self.clear_poly_signing_breaker()  # a real accepted+filled order proves signing works again
            definitive = filled or status_str in {"CANCELED", "CANCELLED", "REJECTED", "UNMATCHED"} or (
                not order_id and not bool((res or {}).get("success"))
            )
            return {
                "filled": filled,
                "order_id": order_id,
                "fill_price": fill_price,
                "shares_filled": taking,
                "usd_spent": making if making > 0.0 else (usd_spend if filled else 0.0),
                "raw": res,
                "definitive_miss": definitive,
                "error": "" if filled else f"unconfirmed status={status_str or 'none'}",
            }

        return await asyncio.to_thread(_post)

    def _reconcile_poly_fill_sync(self, token_id: str, since_ts: float) -> tuple[float, float] | None:
        """Ground truth via Data API v2 /trades: (shares, avg_price) BUY fills on ``token_id`` since ``since_ts``."""
        user = (self.settings.poly_funder_address or "").strip()
        if not user:
            return None
        for attempt in range(3):
            time.sleep(0.8 if attempt else 0.5)
            try:
                with httpx.Client(timeout=5.0) as c:
                    r = c.get("https://data-api.polymarket.com/v2/trades", params={"user": user, "limit": 25})
                if r.status_code != 200:
                    continue
                body = r.json()
                items = body.get("data") if isinstance(body, dict) else body
                shares = cost = 0.0
                for t in items or []:
                    if str(t.get("token_id") or t.get("asset") or "") != token_id:
                        continue
                    if str(t.get("side") or "").upper() != "BUY":
                        continue
                    if float(t.get("timestamp") or 0.0) < since_ts - 5.0:
                        continue
                    sz = float(t.get("size") or 0.0)
                    shares += sz
                    cost += sz * float(t.get("price") or 0.0)
                if shares > 0.0:
                    logger.warning("Polymarket /v2/trades reconciled fill %.4f sh @ %.4f on %s", shares, cost / shares, token_id)
                    return shares, cost / shares
            except Exception:
                continue
        return None

    async def _submit_poly_sell_bailout(self, pair: MatchedPair, shares_to_sell: float, min_bid_price: float) -> dict[str, Any]:
        """Unwind an unhedged Polymarket long outcome via FAK SELL into the live best bid."""
        client = self._ensure_clob_client()
        try:
            from py_clob_client_v2.clob_types import MarketOrderArgs, OrderType
            from py_clob_client_v2.order_builder.constants import SELL
        except ImportError:
            from py_clob_client.clob_types import MarketOrderArgs, OrderType  # type: ignore[no-redef]
            from py_clob_client.order_builder.constants import SELL  # type: ignore[no-redef]

        sell_shares = round(max(0.0, shares_to_sell), 2)
        if sell_shares <= 0.0:
            return {"filled": False, "error": "zero_shares"}

        def _post_sell() -> dict[str, Any]:
            args = MarketOrderArgs(
                token_id=pair.poly_token_id,
                amount=sell_shares,
                side=SELL,
                price=max(0.01, round(min_bid_price, 2)),
                order_type=OrderType.FAK,
            )
            signed = client.create_market_order(args)
            res = client.post_order(signed, OrderType.FAK)
            order_id = str((res or {}).get("orderID") or (res or {}).get("id") or "")
            status_str = str((res or {}).get("status") or "").upper()
            success = bool((res or {}).get("success")) and status_str not in {"CANCELED", "REJECTED", "UNMATCHED"}
            making = float((res or {}).get("makingAmount") or 0.0)
            taking = float((res or {}).get("takingAmount") or 0.0)
            if making > 1000:
                making /= 1e6
            if taking > 1000:
                taking /= 1e6
            # On SELL orders: makingAmount = shares sold, takingAmount = USDC proceeds.
            shares_sold = making if making > 0.0 else (sell_shares if success else 0.0)
            usd_recovered = taking if taking > 0.0 else (shares_sold * min_bid_price if success else 0.0)
            exit_px = (usd_recovered / shares_sold) if shares_sold > 0.0 and usd_recovered > 0.0 else min_bid_price
            return {
                "filled": success and usd_recovered > 0.0,
                "order_id": order_id,
                "exit_price": exit_px,
                "shares_sold": shares_sold,
                "usd_recovered": usd_recovered,
                "raw": res,
            }

        return await asyncio.to_thread(_post_sell)

    async def _sx_post_order(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        """POST an order, retrying ONLY errors where the request provably never reached SX (no double-fill risk)."""
        for attempt in range(_ORDER_PRE_SEND_RETRIES + 1):
            try:
                return await self.http.post(url, json=payload, headers=headers)
            except _PRE_SEND_ERRORS:
                if attempt >= _ORDER_PRE_SEND_RETRIES:
                    raise
                await asyncio.sleep(0.03)
        raise RuntimeError("unreachable")

    async def _http_get_retry(self, url: str, **kwargs: Any) -> httpx.Response:
        """Idempotent GET with bounded retry on dropped/reset connections."""
        for attempt in range(_GET_RETRIES + 1):
            try:
                return await self.http.get(url, **kwargs)
            except _GET_RETRYABLE_ERRORS:
                if attempt >= _GET_RETRIES:
                    raise
                await asyncio.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")

    async def _submit_sx_fok(self, pair: MatchedPair, min_taker_odds: float, stake_usd: float) -> dict[str, Any]:
        """Submit EIP-712 signed SX Bet V3 FOK order to ``POST /orders-v3``."""
        try:
            meta = await self._fetch_sx_metadata()
            submit_ts = time.time()
            payload = self.sign_sxbet_eip712(
                pair.sx_market_hash,
                pair.sx_side,
                min_taker_odds,
                stake_usd,
                metadata=meta,
            )
            headers = {"Content-Type": "application/json"}
            if self.settings.sx_api_key:
                headers["x-sx-api-key"] = self.settings.sx_api_key
        except Exception as exc:
            logger.warning("SX Bet order build error for %s: %s", pair.match_key, exc)
            return {"filled": False, "order_hash": "", "fill_odds": 0.0, "stake_usd": 0.0, "error": str(exc), "definitive_miss": True}
        try:
            resp = await self._sx_post_order(f"{self.settings.sx_api_url}/orders-v3", payload, headers)
        except Exception as exc:
            # Connect failures never reached SX; anything after the request was sent is ambiguous
            definitive = isinstance(exc, _PRE_SEND_ERRORS)
            logger.warning("SX Bet FOK order error for %s: %s", pair.match_key, exc)
            return {"filled": False, "order_hash": "", "fill_odds": 0.0, "stake_usd": 0.0, "error": str(exc), "definitive_miss": definitive}
        if resp.status_code >= 400:
            logger.error("SX Bet /orders-v3 HTTP %s: %s", resp.status_code, resp.text)
            return {"filled": False, "order_hash": "", "fill_odds": 0.0, "stake_usd": 0.0, "error": resp.text, "definitive_miss": True}
        body = resp.json()
        data = body.get("data") or body
        order_info = ((data.get("orders") or [None])[0] if isinstance(data, dict) else None) or data
        if not isinstance(order_info, dict):
            order_info = {}
        outcome = order_info.get("outcome") if isinstance(order_info.get("outcome"), dict) else {}
        outcome_state = str(outcome.get("state") or order_info.get("status") or "").upper()
        order_hash = str(order_info.get("orderId") or order_info.get("orderHash") or order_info.get("id") or "")

        rem_raw = float(outcome.get("remainingAmount") or order_info.get("remainingAmount") or 0.0)
        if rem_raw > 1000:
            rem_raw /= 1e6
        fill_amt = float(
            outcome.get("filledAmount")
            or order_info.get("filledAmount")
            or order_info.get("fillAmount")
            or order_info.get("matchedAmount")
            or 0.0
        )
        if fill_amt > 1000:
            fill_amt /= 1e6
        if fill_amt <= 0.0 and (
            outcome_state in {"FILLED", "MATCHED", "SUCCESS", "COMPLETE"}
            or (0.0 < rem_raw < stake_usd - 0.01)
        ):
            fill_amt = max(0.0, stake_usd - rem_raw)

        filled = (
            fill_amt >= 0.01
            and (
                outcome_state not in {"REJECTED", "FAILED", "EXPIRED", "UNMATCHED"}
                or fill_amt >= SX_EXCHANGE_MIN_USD - 1e-6
            )
            and (
                outcome_state in {"FILLED", "MATCHED", "SUCCESS", "COMPLETE"}
                or fill_amt >= SX_EXCHANGE_MIN_USD - 1e-6
                or (0.0 < rem_raw < stake_usd - 0.01)
            )
        )
        raw_pct = outcome.get("avgFillPercentageOdds") or order_info.get("avgFillPercentageOdds") or order_info.get("percentageOdds")
        if raw_pct:
            p_fill = float(raw_pct) / 1e20
            fill_odds = (1.0 / p_fill) if 0.0 < p_fill < 1.0 else min_taker_odds
        else:
            fill_odds = min_taker_odds

        # Ground-truth reconciliation against /trades-v3 so delayed/partial on-chain fills are never misreported as missed
        if not filled and self.settings.sx_safe_address:
            try:
                await asyncio.sleep(0.35)
                tr_resp = await self._http_get_retry(
                    f"{self.settings.sx_api_url}/trades-v3",
                    params={"bettor": self.settings.sx_safe_address},
                    headers=headers,
                )
                if tr_resp.status_code == 200:
                    tr_data = (tr_resp.json().get("data") or {})
                    for tr in tr_data.get("trades") or []:
                        if not isinstance(tr, dict):
                            continue
                        own_ids = [str(x) for x in (tr.get("ownOrderIds") or [])]
                        same_order = bool(order_hash and order_hash in own_ids)
                        same_mkt_side = (
                            str(tr.get("marketHash") or "") == pair.sx_market_hash
                            and bool(tr.get("isBettingOutcomeOne")) == (pair.sx_side == 1)
                        )
                        tr_ts = 0.0
                        raw_bt = str(tr.get("betTime") or tr.get("createdAt") or "")
                        if raw_bt:
                            try:
                                from datetime import datetime
                                tr_ts = datetime.fromisoformat(raw_bt.replace("Z", "+00:00")).timestamp()
                            except Exception:
                                tr_ts = 0.0
                        if same_order or (same_mkt_side and tr_ts >= submit_ts - 3.0):
                            rec_amt = float(tr.get("totalStake") or 0.0)
                            if rec_amt > 1000:
                                rec_amt /= 1e6
                            if rec_amt > 0.0:
                                filled = True
                                fill_amt = rec_amt
                                w_pct = float(tr.get("weightedAverageOdds") or 0.0)
                                p_tr = w_pct / 1e20 if w_pct > 1.0 else 0.0
                                if 0.0 < p_tr < 1.0:
                                    fill_odds = 1.0 / p_tr
                                logger.warning(
                                    "SX Bet /trades-v3 reconciled delayed/partial fill ($%.2f @ %.4f) for %s",
                                    fill_amt,
                                    fill_odds,
                                    pair.sx_market_hash,
                                )
                                break
            except Exception as exc:
                logger.debug("SX /trades-v3 reconciliation skipped: %s", exc)

        cancel_reason = str(outcome.get("cancelReason") or outcome.get("error") or order_info.get("error") or "")
        if not filled and cancel_reason:
            logger.info("SX Bet /orders-v3 not filled (%s): %s", outcome_state, cancel_reason)
        definitive = filled or bool(cancel_reason) or outcome_state in {
            "REJECTED", "FAILED", "EXPIRED", "UNMATCHED", "CANCELLED", "CANCELED", "NO_LIQUIDITY"
        }
        return {
            "filled": filled,
            "order_hash": order_hash,
            "fill_odds": fill_odds,
            "stake_usd": fill_amt if filled else 0.0,
            "error": cancel_reason or ("" if filled else f"unconfirmed state={outcome_state or 'none'}"),
            "raw": body,
            "definitive_miss": definitive,
        }

    async def run_live_preflight(self, sample_poly_token_id: str = "") -> dict[str, Any]:
        """Verify proxy, auth, balances, and EIP-712 dry-signing on both venues without posting orders."""
        ts = time.time()
        geo = await self.verify_geoblock_guard()
        proxy_ok = geo.get("blocked") is False

        poly_bal: float | None = None
        poly_allowances: int | None = None
        poly_auth_ok = False
        poly_sign_ok = False
        poly_err = ""
        if self.settings.poly_private_key:
            try:
                col = await self.refresh_poly_collateral_allowance()
                poly_bal = float(col.get("balance_usd") or 0.0)
                poly_allowances = int(col.get("allowances_count") or 0)
                poly_auth_ok = True
            except Exception as exc:
                poly_err = str(exc)

            try:
                def _dry_sign_poly() -> bool:
                    client = self._ensure_clob_client()
                    if sample_poly_token_id:
                        res = self.sign_polymarket_eip712(
                            sample_poly_token_id, 0.50, 2.0, allow_dry_sign=True
                        )
                        return res.get("signed_order") is not None
                    try:
                        from py_clob_client_v2.clob_types import OrderArgs
                        from py_clob_client_v2.order_builder.constants import BUY
                    except ImportError:
                        from py_clob_client.clob_types import OrderArgs  # type: ignore[no-redef]
                        from py_clob_client.order_builder.constants import BUY  # type: ignore[no-redef]
                    signed = client.create_order(
                        OrderArgs(token_id="1", price=0.50, size=2.0, side=BUY)
                    )
                    return signed is not None

                poly_sign_ok = await asyncio.to_thread(_dry_sign_poly)
                if poly_sign_ok:
                    poly_auth_ok = True
            except Exception as exc:
                poly_err = poly_err or str(exc)
        else:
            poly_err = "POLY_PRIVATE_KEY missing"

        sx_bal: float | None = None
        sx_min_usd = SX_EXCHANGE_MIN_USD
        sx_auth_ok = False
        sx_sign_ok = False
        sx_err = ""
        try:
            meta = await self._fetch_sx_metadata()
            sx_min_usd = self._get_sx_min_order_usd()
            if self.settings.sx_api_key:
                r = await self._http_get_retry(
                    f"{self.settings.sx_api_url}/user/balance-v3",
                    headers={"x-sx-api-key": self.settings.sx_api_key},
                )
                if r.status_code == 200:
                    bals = (r.json().get("data") or {}).get("balances") or []
                    sx_bal = sum(
                        max(0.0, (float(b.get("availableAmount") or 0) + float(b.get("pendingAvailableAmount") or 0)) / 1e6)
                        for b in bals
                        if isinstance(b, dict)
                    )
                    sx_auth_ok = True
                else:
                    sx_err = f"balance-v3 HTTP {r.status_code}"
            else:
                sx_err = "SX_API_KEY missing"

            if self.settings.sx_private_key and meta:
                dummy_hash = "0x" + ("11" * 32)
                payload = self.sign_sxbet_eip712(
                    dummy_hash, 1, 2.0, max(1.0, sx_min_usd), metadata=meta, allow_dry_sign=True
                )
                orders = payload.get("orders") or []
                sx_sign_ok = bool(orders and str(orders[0].get("orderSignature") or "").startswith("0x"))
            elif not self.settings.sx_private_key:
                sx_err = sx_err or "SX_PRIVATE_KEY missing"
        except Exception as exc:
            sx_err = sx_err or str(exc)

        if poly_bal is not None or sx_bal is not None:
            self.update_cached_balances(poly_bal, sx_bal)

        all_ok = bool(proxy_ok and poly_auth_ok and poly_sign_ok and sx_auth_ok and sx_sign_ok)
        result = {
            "ts": ts,
            "ready": all_ok,
            "proxy_ok": proxy_ok,
            "geoblock_country": str(geo.get("country") or ""),
            "poly_auth_ok": poly_auth_ok,
            "poly_sign_ok": poly_sign_ok,
            "poly_balance_usd": poly_bal,
            "poly_allowances": poly_allowances,
            "poly_error": poly_err,
            "sx_auth_ok": sx_auth_ok,
            "sx_sign_ok": sx_sign_ok,
            "sx_balance_usd": sx_bal,
            "sx_min_order_usd": sx_min_usd,
            "sx_error": sx_err,
        }
        self.last_preflight = result
        return result

    async def bailout_hedge(self, filled_venue: str, pair: MatchedPair, filled_size_usd: float) -> None:
        """Engage emergency kill switch and log critical unhedged exposure."""
        self._assert_live_allowed()
        self.set_kill_switch(True, reason=f"UNHEDGED_CRITICAL after {filled_venue} filled ${filled_size_usd:.2f}")

    async def on_arb_signal(
        self,
        pair: MatchedPair,
        res: ArbMathResult,
        *,
        p_poly: float,
        poly_size_shares: float,
        o_sx: float,
        sx_size_usd: float,
    ) -> ExecutionRecord | None:
        """Handle an arbitrage trigger in either DRY_RUN simulation or gated LIVE mode."""
        self.remember_pair(pair)
        if pair.match_key in self._quarantined_keys:
            return None
        if self.is_sport_blocked(pair):
            if pair.match_key not in self._soccer_1x2_logged:
                self._soccer_1x2_logged.add(pair.match_key)
                logger.info("BLOCKED_SPORT | %s (%s) excluded from execution by BLOCKED_SPORTS", pair.event_title, pair.sport)
            return None
        if self.is_soccer_1x2_blocked(pair):
            if pair.match_key not in self._soccer_1x2_logged:
                self._soccer_1x2_logged.add(pair.match_key)
                logger.info("SOCCER_1X2_DISABLED | %s | excluded from execution (ALLOW_SOCCER_1X2_BINARY=False)", pair.event_title)
            return None
        if self._in_flight >= self.settings.max_concurrent_live_trades:
            return None
        if self.is_live_active and self.poly_signing_blocked():
            if pair.match_key not in self._soccer_1x2_logged:
                self._soccer_1x2_logged.add(pair.match_key)
                logger.warning("POLY_SIGNING_BROKEN | %s | live leg-1 suppressed (%s)", pair.event_title, self.poly_signing_error[:120])
            return None

        async with self._exec_lock:
            if pair.match_key in self._quarantined_keys:
                return None
            if self._in_flight >= self.settings.max_concurrent_live_trades:
                return None
            self._in_flight += 1
            try:
                return await self._process_signal_locked(
                    pair,
                    res,
                    p_poly=p_poly,
                    poly_size_shares=poly_size_shares,
                    o_sx=o_sx,
                    sx_size_usd=sx_size_usd,
                )
            finally:
                self._in_flight -= 1

    async def _process_signal_locked(
        self,
        pair: MatchedPair,
        res: ArbMathResult,
        *,
        p_poly: float,
        poly_size_shares: float,
        o_sx: float,
        sx_size_usd: float,
    ) -> ExecutionRecord:
        trigger_ms = int(time.time() * 1000)
        trade_id = uuid.uuid4().hex[:12]
        mode: str = "LIVE" if self.is_live_active else "DRY_RUN"

        if self.geoblocked and self.settings.live_trading_enabled:
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="DRY_RUN",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="GEOBLOCKED",
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes="GEOBLOCKED_ABORT",
            )
            await self.persist_record(rec)
            return rec

        t_v0 = time.perf_counter()
        if self.settings.max_net_margin > 0.0 and res.net_margin > self.settings.max_net_margin + 1e-9:
            self._quarantined_keys.add(pair.match_key)
            q_reason = f"Suspicious net margin {res.net_margin*100:.2f}% > {self.settings.max_net_margin*100:.2f}% ceiling"
            logger.critical("QUARANTINE_SUSPICIOUS_MARGIN | %s | %s", pair.event_title, q_reason)
            await quarantine_pair_in_db(
                self.settings.sqlite_db_path,
                pair,
                status="QUARANTINE_SUSPICIOUS_MARGIN",
                reason=q_reason,
            )
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="QUARANTINE_SUSPICIOUS_MARGIN",
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=q_reason,
            )
            await self.persist_record(rec)
            return rec

        inv_ok, inv_reason = self.verify_pair_invariant_before_trade(pair, p_poly=p_poly, o_sx=o_sx)
        fast_ok, fast_reason = (True, "OK") if not inv_ok else self.verify_bet_fast(pair, res, p_poly=p_poly, o_sx=o_sx)
        verify_us = (time.perf_counter() - t_v0) * 1_000_000.0
        if not inv_ok or not fast_ok:
            block_reason = inv_reason if not inv_ok else fast_reason
            is_inv_fail = (not inv_ok) or (not fast_reason.startswith(("no_raw_arb", "insufficient_net_arb_margin", "invalid_live_prices")))
            is_suspect = fast_reason.startswith("QUARANTINE_SUSPICIOUS_MARGIN")
            quarantine_status = "QUARANTINE_SUSPICIOUS_MARGIN" if is_suspect else "ABORT_INVARIANT_MISMATCH"
            rec_status = "QUARANTINE_SUSPICIOUS_MARGIN" if is_suspect else "PREFLIGHT_ABORT_SAFE"
            if is_inv_fail or is_suspect:
                self._quarantined_keys.add(pair.match_key)
                await quarantine_pair_in_db(
                    self.settings.sqlite_db_path,
                    pair,
                    status=quarantine_status,
                    reason=block_reason,
                )
            logger.critical(
                "%s (%.1fus) | %s | Poly='%s' (%s) vs SX='%s' | %s",
                quarantine_status if is_inv_fail or is_suspect else "PREFLIGHT_ABORT_SAFE",
                verify_us,
                pair.event_title,
                pair.poly_question,
                pair.poly_outcome,
                pair.sx_target_outcome_name,
                block_reason,
            )
            prefix = f"{quarantine_status}" if (is_inv_fail or is_suspect) else "Fast runtime verification blocked order"
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status=rec_status,  # type: ignore[arg-type]
                trigger_ts_ms=trigger_ms,
                total_exec_ms=verify_us / 1000.0,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"{prefix} ({verify_us:.1f}us): {block_reason}",
            )
            await self.persist_record(rec)
            return rec

        if mode == "LIVE":
            tripped, daily_loss = await self._check_daily_loss_breaker()
            if tripped:
                rec = ExecutionRecord(
                    trade_id=trade_id,
                    mode="LIVE",
                    match_key=pair.match_key,
                    event_name=pair.event_title,
                    status="PREFLIGHT_ABORT_SAFE",
                    trigger_ts_ms=trigger_ms,
                    poly_side=pair.poly_outcome,
                    intended_poly_price=p_poly,
                    sx_side=pair.sx_side,
                    intended_sx_odds=o_sx,
                    intended_eff_cost=res.p_total,
                    intended_net_margin_pct=res.net_margin * 100.0,
                    notes=f"Daily realized loss limit reached (${daily_loss:.2f} >= ${self.settings.max_daily_realized_loss_usd:.2f}); Kill Switch engaged",
                )
                await self.persist_record(rec)
                return rec

        exposed, exposed_reason = await self.is_event_exposed(pair, mode)
        if exposed:
            logger.info("SKIP_ALREADY_EXPOSED | %s | %s", pair.event_title, exposed_reason)
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="SKIP_ALREADY_EXPOSED",
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=exposed_reason,
            )
            await self.persist_record(rec)
            return rec

        if await self.is_dedup_locked(pair):
            lock_key = self.canonical_lock_key(pair)
            logger.info("DEDUP_LOCKED | Skipping %s (%s) inside %ds cooldown", pair.event_title, lock_key, self.settings.dedup_lock_sec)
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="DEDUP_LOCKED",
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"Blocked by {self.settings.dedup_lock_sec}s dedup lock ({lock_key})",
            )
            await self.persist_record(rec)
            return rec

        logger.info(
            "MATCHED PAIR CHECK | Poly='%s' -> '%s' @ %.4f | SX='%s' vs '%s' -> '%s' @ %.4f (line=%s)",
            pair.poly_question,
            pair.poly_outcome,
            p_poly,
            pair.sx_outcome_one,
            pair.sx_outcome_two,
            pair.sx_target_outcome_name,
            o_sx,
            pair.sx_line,
        )

        min_shares, tick_size = self._poly_constraints_fn(pair.poly_token_id)
        # Paper sizing: dry-run only, explicitly enabled, and NEVER while live execution is active
        paper = bool(self.settings.dry_run_paper_sizing) and self.settings.dry_run and not self.is_live_active
        plan = size_micro_bankroll_trade(
            p_poly=p_poly,
            poly_size_shares=poly_size_shares,
            o_sx=o_sx,
            sx_size_usd=sx_size_usd,
            res=res,
            max_total_stake_usd=(2.0 * self.settings.dry_run_max_stake_usd) if paper else self.settings.max_total_stake_usd,
            min_stake_per_leg_usd=self.settings.dry_run_min_stake_usd if paper else self.settings.min_stake_per_leg_usd,
            max_stake_per_leg_usd=self.settings.dry_run_max_stake_usd if paper else self.settings.max_stake_per_leg_usd,
            dry_run_hard_cap_usd=(2.0 * self.settings.dry_run_max_stake_usd) if paper else None,
            sx_min_order_usd=self._get_sx_min_order_usd(),
            poly_min_order_size=min_shares,
            poly_tick_size=tick_size,
            max_slippage_bps=self.settings.max_slippage_bps,
            min_net_margin=self.settings.min_net_margin,
            max_net_margin=self.settings.max_net_margin,
        )

        if not plan.eligible:
            skip_status = SKIP_SIZE_INFEASIBLE if plan.reason.startswith(SKIP_SIZE_INFEASIBLE) else "SKIP_MIN_SIZE_OR_BUDGET"
            logger.info("%s | %s | %s", skip_status, pair.event_title, plan.reason)
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status=skip_status,  # type: ignore[arg-type]
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=plan.reason,
            )
            await self.persist_record(rec)
            return rec

        leg2_need = self.leg2_depth_required_usd(plan.poly_usd_spend)
        leg2_have = max(0.0, poly_size_shares) * max(0.0, p_poly)
        if plan.second_venue == "polymarket" and leg2_have + 1e-9 < leg2_need:
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode=mode,  # type: ignore[arg-type]
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="SKIP_THIN_LEG2_LIQUIDITY",
                trigger_ts_ms=trigger_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"SKIP_THIN_LEG2_LIQUIDITY: Polymarket depth ${leg2_have:.2f} < required ${leg2_need:.2f}",
            )
            await self.persist_record(rec)
            return rec

        if mode == "DRY_RUN":
            lock_ok, lock_reason = await self.check_and_acquire_event_lock(
                pair, plan.poly_usd_spend + plan.sx_stake_usd, trade_id, mode="DRY_RUN"
            )
            if not lock_ok:
                rec = ExecutionRecord(
                    trade_id=trade_id,
                    mode="DRY_RUN",
                    match_key=pair.match_key,
                    event_name=pair.event_title,
                    status="SKIP_ALREADY_EXPOSED",
                    trigger_ts_ms=trigger_ms,
                    poly_side=pair.poly_outcome,
                    intended_poly_price=p_poly,
                    sx_side=pair.sx_side,
                    intended_sx_odds=o_sx,
                    intended_eff_cost=res.p_total,
                    intended_net_margin_pct=res.net_margin * 100.0,
                    notes=lock_reason,
                )
                await self.persist_record(rec)
                return rec
            await self.update_event_lock_status(pair, "LOCKED_OPEN", trade_id=trade_id, reason="dry_run_simulated_fill")
            now_ms = int(time.time() * 1000)
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="DRY_RUN",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="BOTH_FILLED",
                trigger_ts_ms=trigger_ms,
                leg1_ack_ts_ms=now_ms,
                leg2_ack_ts_ms=now_ms,
                total_exec_ms=float(max(0, now_ms - trigger_ms)),
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                actual_poly_fill_price=p_poly,
                poly_slippage_bps=0.0,
                poly_shares_filled=plan.payout_shares,
                poly_usd_spent=plan.poly_usd_spend,
                poly_order_id=f"dry_poly_{trade_id}",
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                actual_sx_fill_odds=o_sx,
                sx_slippage_bps=0.0,
                sx_stake_usd=plan.sx_stake_usd,
                sx_order_hash=f"dry_sx_{trade_id}",
                intended_eff_cost=res.p_total,
                actual_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                actual_net_margin_pct=res.net_margin * 100.0,
                expected_locked_profit_usd=plan.expected_profit_usd,
                notes=f"Simulated thin-first={plan.first_venue}",
            )
            await self.persist_record(rec)
            return rec

        return await self._execute_live_sequential(pair, res, plan, trade_id, trigger_ms, p_poly, o_sx)

    async def execute_fok_pair(self, pair: MatchedPair, res: ArbMathResult) -> dict[str, Any]:
        """Public live FOK execution entrypoint (strictly raises if DRY_RUN=True)."""
        self._assert_live_allowed()
        self.remember_pair(pair)
        if self.is_soccer_1x2_blocked(pair):
            return {"status": "PREFLIGHT_ABORT_SAFE", "reason": "SOCCER_1X2_DISABLED"}
        if self.is_sport_blocked(pair):
            return {"status": "PREFLIGHT_ABORT_SAFE", "reason": f"BLOCKED_SPORT({pair.sport})"}
        p_poly = res.c_poly - res.poly_fee
        o_sx = 1.0 + ((1.0 / res.c_sx) - 1.0) / max(1e-9, (1.0 - self.settings.sx_win_fee))
        fast_ok, fast_reason = self.verify_bet_fast(pair, res, p_poly=p_poly, o_sx=o_sx)
        if not fast_ok:
            return {"status": "PREFLIGHT_ABORT_SAFE", "reason": fast_reason}
        min_shares, tick_size = self._poly_constraints_fn(pair.poly_token_id)
        plan = size_micro_bankroll_trade(
            p_poly=p_poly,
            poly_size_shares=res.stake_poly_usd / res.c_poly if res.c_poly > 0 else 0.0,
            o_sx=o_sx,
            sx_size_usd=res.stake_sx_usd,
            res=res,
            max_total_stake_usd=self.settings.max_total_stake_usd,
            min_stake_per_leg_usd=self.settings.min_stake_per_leg_usd,
            max_stake_per_leg_usd=self.settings.max_stake_per_leg_usd,
            poly_min_order_size=min_shares,
            poly_tick_size=tick_size,
            max_slippage_bps=self.settings.max_slippage_bps,
        )
        if not plan.eligible:
            return {"status": "SKIP_MIN_SIZE_OR_BUDGET", "reason": plan.reason}
        rec = await self._execute_live_sequential(pair, res, plan, uuid.uuid4().hex[:12], int(time.time() * 1000), p_poly, o_sx)
        return rec.model_dump()

    def _should_run_preflight_checks(self) -> bool:
        """Enable live REST preflight/recovery when live credentials exist or an injected test http_client is provided."""
        return bool(
            self.settings.preflight_live_enabled
            and (
                (self.settings.poly_private_key and self.settings.sx_api_key)
                or not self._owns_http
            )
        )

    async def _fetch_poly_book_summary(self, token_id: str, max_ask_price: float | None = None) -> dict[str, Any]:
        """Fetch live Polymarket public CLOB orderbook summary directly (without burning paid proxy quota)."""
        resp = await self._http_get_retry(
            f"{self.settings.poly_clob_api_url}/book",
            params={"token_id": token_id},
        )
        resp.raise_for_status()
        data = resp.json() if hasattr(resp, "json") else {}
        if not isinstance(data, dict):
            data = {}
        asks: list[tuple[float, float]] = []
        for a in data.get("asks") or []:
            try:
                px, sz = float(a.get("price") or 0.0), float(a.get("size") or 0.0)
                if 0.0 < px < 1.0 and sz > 0.0:
                    asks.append((px, sz))
            except (TypeError, ValueError):
                continue
        bids: list[tuple[float, float]] = []
        for b in data.get("bids") or []:
            try:
                px, sz = float(b.get("price") or 0.0), float(b.get("size") or 0.0)
                if 0.0 < px < 1.0 and sz > 0.0:
                    bids.append((px, sz))
            except (TypeError, ValueError):
                continue
        asks.sort(key=lambda item: item[0])
        bids.sort(key=lambda item: item[0], reverse=True)
        best_ask_px, best_ask_sz = asks[0] if asks else (0.0, 0.0)
        best_bid_px, best_bid_sz = bids[0] if bids else (0.0, 0.0)
        depth_at_cap = (
            sum(sz for px, sz in asks if px <= max_ask_price + 1e-9)
            if max_ask_price is not None
            else best_ask_sz
        )
        return {
            "asset_id": str(data.get("asset_id") or ""),
            "market": str(data.get("market") or ""),
            "best_ask_price": best_ask_px,
            "best_ask_size": best_ask_sz,
            "ask_depth_at_cap": depth_at_cap,
            "asks": asks,
            "best_bid_price": best_bid_px,
            "best_bid_size": best_bid_sz,
        }

    async def _fetch_sx_book_summary(self, market_hash: str, sx_side: int) -> dict[str, Any]:
        """Fetch live SX Bet V3 orderbook snapshot and compute taker odds/depth levels."""
        from venues.sxbet import sx_maker_level_to_taker

        headers = {"x-sx-api-key": self.settings.sx_api_key} if self.settings.sx_api_key else {}
        resp = await self._http_get_retry(
            f"{self.settings.sx_api_url}/orderbook-v3/snapshot/market",
            params={"marketHash": market_hash},
            headers=headers,
        )
        resp.raise_for_status()
        raw = resp.json() if hasattr(resp, "json") else {}
        payload = (raw.get("data") if isinstance(raw, dict) else None) or raw or {}
        maker_levels = (payload.get("outcomeTwo") if sx_side == 1 else payload.get("outcomeOne")) or []
        taker_levels: list[tuple[float, float]] = []
        for lvl in maker_levels:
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
            if converted is not None:
                taker_levels.append(converted)
        taker_levels.sort(key=lambda item: item[0], reverse=True)
        best_odds, best_size = taker_levels[0] if taker_levels else (0.0, 0.0)
        return {
            "best_odds": best_odds,
            "best_size_usd": best_size,
            "levels": taker_levels,
        }

    async def _fetch_venue_balances(self) -> dict[str, float | None]:
        """Fetch live spendable USDC balances on Polymarket and SX Bet in parallel."""
        poly_bal: float | None = None
        sx_bal: float | None = None

        async def _get_poly() -> float | None:
            if not self.settings.poly_private_key and self._clob_client is None:
                return None
            from venues.polymarket import fetch_clob_collateral_balance

            def _read() -> float:
                client = self._ensure_clob_client()
                info = fetch_clob_collateral_balance(
                    client,
                    signature_type=self.settings.poly_signature_type,
                    funder_address=self.settings.poly_funder_address,
                    refresh_allowance=False,
                )
                return float(info.get("balance_usd") or 0.0)

            return await asyncio.to_thread(_read)

        async def _get_sx() -> float | None:
            if not self.settings.sx_api_key:
                return None
            resp = await self._http_get_retry(
                f"{self.settings.sx_api_url}/user/balance-v3",
                headers={"x-sx-api-key": self.settings.sx_api_key},
            )
            resp.raise_for_status()
            bals = (resp.json().get("data") or {}).get("balances") or []
            return sum(
                max(0.0, float(b.get("availableAmount") or 0.0) / 1e6)
                for b in bals
                if isinstance(b, dict)
            )

        res_poly, res_sx = await asyncio.gather(_get_poly(), _get_sx(), return_exceptions=True)
        if isinstance(res_poly, (int, float)):
            poly_bal = float(res_poly)
        elif isinstance(res_poly, Exception):
            logger.warning("Preflight Poly balance fetch failed: %s", res_poly)
        if isinstance(res_sx, (int, float)):
            sx_bal = float(res_sx)
        elif isinstance(res_sx, Exception):
            logger.warning("Preflight SX balance fetch failed: %s", res_sx)
        return {"poly_usdc": poly_bal, "sx_usdc": sx_bal}

    async def _get_fast_balances(self) -> dict[str, float | None]:
        """Return cached balances in 0ms when fresh (<120s), else fetch live balances once."""
        now = time.time()
        p_cached = self._cached_balances.get("poly_usdc")
        s_cached = self._cached_balances.get("sx_usdc")
        need_poly = bool(self.settings.poly_private_key or self._clob_client is not None)
        need_sx = bool(self.settings.sx_api_key)
        if (now - self._cached_balances_ts) < 120.0:
            if (not need_poly or p_cached is not None) and (not need_sx or s_cached is not None):
                return {"poly_usdc": p_cached, "sx_usdc": s_cached}
        fresh = await self._fetch_venue_balances()
        self.update_cached_balances(fresh.get("poly_usdc"), fresh.get("sx_usdc"))
        return fresh

    async def _preflight_verify_live(
        self,
        pair: MatchedPair,
        plan: MicroSizePlan,
    ) -> tuple[bool, str, MicroSizePlan, ArbMathResult | None, float, float, dict[str, float | None]]:
        """Ultra-fast parallel pre-flight: fetch live REST books only (using cached metadata & 0ms balances)."""
        # Always fetch live top-of-book depth and wallet balances on both venues before sending any order
        poly_task = self._fetch_poly_book_summary(pair.poly_token_id, plan.poly_limit_price)
        sx_task = self._fetch_sx_book_summary(pair.sx_market_hash, pair.sx_side)
        meta_task = self._fetch_sx_metadata()
        bal_task = self._get_fast_balances()
        poly_book, sx_book, balances, _ = await asyncio.gather(
            poly_task,
            sx_task,
            bal_task,
            meta_task,
            return_exceptions=True,
        )

        if not isinstance(balances, dict):
            balances = {"poly_usdc": None, "sx_usdc": None}
        if isinstance(poly_book, Exception):
            return False, f"poly_book_err:{poly_book}", plan, None, 0.0, 0.0, balances
        if isinstance(sx_book, Exception):
            return False, f"sx_book_err:{sx_book}", plan, None, 0.0, 0.0, balances

        live_poly_px = float(poly_book.get("best_ask_price") or 0.0)
        live_sx_odds = float(sx_book.get("best_odds") or 0.0)
        if live_poly_px <= 0.0 or live_sx_odds <= 1.0:
            return False, "empty_live_book", plan, None, live_poly_px, live_sx_odds, balances

        book_asset_id = str(poly_book.get("asset_id") or "").strip()
        book_market_cid = str(poly_book.get("market") or "").strip()
        if book_asset_id and book_asset_id != pair.poly_token_id:
            return False, f"ABORT_INVARIANT_MISMATCH:asset_id_mismatch({book_asset_id}!={pair.poly_token_id})", plan, None, live_poly_px, live_sx_odds, balances
        if book_market_cid and pair.poly_condition_id and book_market_cid.lower() != pair.poly_condition_id.lower():
            return False, f"ABORT_INVARIANT_MISMATCH:condition_id_mismatch({book_market_cid}!={pair.poly_condition_id})", plan, None, live_poly_px, live_sx_odds, balances

        min_shares, tick_size = self._poly_constraints_fn(pair.poly_token_id)
        poly_cap_check = max(live_poly_px, plan.poly_limit_price)
        poly_depth_shares = sum(
            sz for px, sz in (poly_book.get("asks") or []) if px <= poly_cap_check + 1e-9
        )
        sx_min_odds_check = min(live_sx_odds, plan.sx_min_taker_odds)
        sx_depth_usd = sum(
            sz for odds, sz in (sx_book.get("levels") or []) if odds >= sx_min_odds_check - 1e-6
        )

        eff_poly_fee_rate = self._poly_fee_fn(pair.poly_token_id)
        live_res = evaluate_arb_fast(
            p_poly=live_poly_px,
            poly_size_shares=poly_depth_shares,
            o_sx=live_sx_odds,
            sx_size_usd=sx_depth_usd,
            poly_fee_rate=eff_poly_fee_rate,
            sx_win_fee=self.settings.sx_win_fee,
            min_net_margin=self.settings.min_net_margin,
            max_cap_usd=self.settings.max_cap_usd,
        )
        if not live_res.is_arb:
            return False, f"edge_gone_live(margin={live_res.net_margin*100:.2f}%)", plan, live_res, live_poly_px, live_sx_odds, balances
        if self.settings.max_net_margin > 0.0 and live_res.net_margin > self.settings.max_net_margin + 1e-9:
            return False, f"QUARANTINE_SUSPICIOUS_MARGIN(live_margin={live_res.net_margin*100:.2f}%>{self.settings.max_net_margin*100:.2f}%)", plan, live_res, live_poly_px, live_sx_odds, balances

        live_ok, live_fast_reason = self.verify_bet_fast(pair, live_res, p_poly=live_poly_px, o_sx=live_sx_odds)
        if not live_ok:
            return False, f"fast_verify_live_abort:{live_fast_reason}", plan, live_res, live_poly_px, live_sx_odds, balances

        sx_min_usd = self._get_sx_min_order_usd()
        leg_floor = max(POLY_EXCHANGE_MIN_USD, self.settings.min_stake_per_leg_usd)
        sx_floor = max(sx_min_usd, self.settings.min_stake_per_leg_usd)
        need_poly_pre = bool(self.settings.poly_private_key or self._clob_client is not None)
        need_sx_pre = bool(self.settings.sx_api_key)
        poly_usdc_pre = balances.get("poly_usdc")
        sx_usdc_pre = balances.get("sx_usdc")
        if need_poly_pre and poly_usdc_pre is None:
            return False, "poly_balance_unavailable", plan, live_res, live_poly_px, live_sx_odds, balances
        if poly_usdc_pre is not None and poly_usdc_pre < leg_floor * 1.02:
            return False, f"insufficient_poly_usdc(${poly_usdc_pre:.2f}<${leg_floor*1.02:.2f})", plan, live_res, live_poly_px, live_sx_odds, balances
        if need_sx_pre and sx_usdc_pre is None:
            return False, "sx_balance_unavailable", plan, live_res, live_poly_px, live_sx_odds, balances
        if sx_usdc_pre is not None and sx_usdc_pre < sx_floor:
            return False, f"insufficient_sx_usdc(${sx_usdc_pre:.2f}<${sx_floor:.2f})", plan, live_res, live_poly_px, live_sx_odds, balances

        live_plan = size_micro_bankroll_trade(
            p_poly=live_poly_px,
            poly_size_shares=poly_depth_shares,
            o_sx=live_sx_odds,
            sx_size_usd=sx_depth_usd,
            res=live_res,
            max_total_stake_usd=self.settings.max_total_stake_usd,
            min_stake_per_leg_usd=self.settings.min_stake_per_leg_usd,
            max_stake_per_leg_usd=self.settings.max_stake_per_leg_usd,
            sx_min_order_usd=sx_min_usd,
            poly_min_order_size=min_shares,
            poly_tick_size=tick_size,
            max_slippage_bps=self.settings.max_slippage_bps,
            max_poly_wallet_usd=balances.get("poly_usdc"),
            max_sx_wallet_usd=balances.get("sx_usdc"),
            min_net_margin=self.settings.min_net_margin,
            max_net_margin=self.settings.max_net_margin,
            depth_cushion_mult=max(1.0, float(self.settings.min_depth_cushion_mult)),
        )
        if not live_plan.eligible:
            return False, f"live_size_ineligible:{live_plan.reason}", live_plan, live_res, live_poly_px, live_sx_odds, balances

        mult = max(1.0, float(self.settings.min_depth_cushion_mult))
        req_poly_shares = live_plan.poly_usd_spend / max(1e-9, live_poly_px)
        if poly_depth_shares < req_poly_shares * mult:
            return (
                False,
                f"thin_poly_book({poly_depth_shares:.2f}<{req_poly_shares*mult:.2f})",
                live_plan,
                live_res,
                live_poly_px,
                live_sx_odds,
                balances,
            )
        if sx_depth_usd < live_plan.sx_stake_usd * mult:
            return (
                False,
                f"thin_sx_book(${sx_depth_usd:.2f}<${live_plan.sx_stake_usd*mult:.2f})",
                live_plan,
                live_res,
                live_poly_px,
                live_sx_odds,
                balances,
            )

        need_poly_check = bool(self.settings.poly_private_key or self._clob_client is not None)
        need_sx_check = bool(self.settings.sx_api_key)
        poly_usdc = balances.get("poly_usdc")
        sx_usdc = balances.get("sx_usdc")
        if need_poly_check and poly_usdc is None:
            return False, "poly_balance_unavailable", live_plan, live_res, live_poly_px, live_sx_odds, balances
        if poly_usdc is not None and poly_usdc < live_plan.poly_usd_spend * 1.02:
            return (
                False,
                f"insufficient_poly_usdc(${poly_usdc:.2f}<${live_plan.poly_usd_spend*1.02:.2f})",
                live_plan,
                live_res,
                live_poly_px,
                live_sx_odds,
                balances,
            )
        if need_sx_check and sx_usdc is None:
            return False, "sx_balance_unavailable", live_plan, live_res, live_poly_px, live_sx_odds, balances
        if sx_usdc is not None and sx_usdc < live_plan.sx_stake_usd:
            return (
                False,
                f"insufficient_sx_usdc(${sx_usdc:.2f}<${live_plan.sx_stake_usd:.2f})",
                live_plan,
                live_res,
                live_poly_px,
                live_sx_odds,
                balances,
            )

        return True, "OK", live_plan, live_res, live_poly_px, live_sx_odds, balances

    _BREAKER_KEY = "poly_signing_breaker"

    def _sync_breaker_from_db(self) -> None:
        """Shared across processes (service, one-off scripts) via SQLite engine_state; re-read at most every 15s."""
        now = time.time()
        if now - getattr(self, "_breaker_read_ts", 0.0) < 15.0:
            return
        self._breaker_read_ts = now
        try:
            with sqlite3.connect(f"file:{self.settings.sqlite_db_path}?mode=ro", uri=True, timeout=2.0) as c:
                row = c.execute("SELECT value FROM engine_state WHERE key=?", (self._BREAKER_KEY,)).fetchone()
            if row:
                d = json.loads(row[0])
                self.poly_signing_broken_until = float(d.get("until") or 0.0)
                self.poly_signing_error = str(d.get("error") or "")
        except (sqlite3.Error, ValueError, TypeError):
            pass

    def _persist_breaker(self) -> None:
        try:
            from dbutil import write_conn

            with write_conn(self.settings.sqlite_db_path) as c:
                c.execute("CREATE TABLE IF NOT EXISTS engine_state (key TEXT PRIMARY KEY, value TEXT, updated_at_ts REAL)")
                c.execute(
                    "INSERT OR REPLACE INTO engine_state VALUES (?,?,?)",
                    (self._BREAKER_KEY, json.dumps({"until": self.poly_signing_broken_until, "error": self.poly_signing_error}), time.time()),
                )
        except Exception as exc:
            logger.warning("poly signing breaker persist failed: %s", exc)
        self._breaker_read_ts = time.time()

    def poly_signing_blocked(self, now: float | None = None) -> bool:
        self._sync_breaker_from_db()
        return (now or time.time()) < self.poly_signing_broken_until

    def trip_poly_signing_breaker(self, err: str, hold_sec: float = 6 * 3600.0) -> None:
        """Polymarket rejected an order's SIGNATURE: halt live leg-1 sends (all processes) for ``hold_sec``."""
        self.poly_signing_broken_until = time.time() + hold_sec
        self.poly_signing_error = str(err)[:300]
        self._persist_breaker()
        logger.critical("POLYMARKET SIGNING BREAKER TRIPPED for %.0fh: %s", hold_sec / 3600.0, self.poly_signing_error)

    def clear_poly_signing_breaker(self) -> None:
        self.poly_signing_broken_until = 0.0
        self.poly_signing_error = ""
        self._persist_breaker()

    async def _sx_self_hedge(
        self, pair: MatchedPair, plan: MicroSizePlan, leg1_res: dict[str, Any], tol: float
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None, str] | None:
        """Back the opposite outcome of the SAME SX market at an equalising stake (pre-match only)."""
        stake = float(leg1_res.get("stake_usd") or 0.0)
        odds = float(leg1_res.get("fill_odds") or plan.sx_min_taker_odds)
        if stake <= 0.0 or odds <= 1.0 or time.time() >= pair.kickoff_ts:
            return None
        opp_side = 2 if pair.sx_side == 1 else 1
        opp_name = pair.sx_outcome_one if opp_side == 1 else pair.sx_outcome_two
        try:
            book = await self._fetch_sx_book_summary(pair.sx_market_hash, opp_side)
        except Exception as exc:
            logger.warning("SX self-hedge book fetch failed: %s", exc)
            return None
        o2 = float(book.get("best_odds") or 0.0)
        depth = float(book.get("best_size_usd") or 0.0)
        hedge = plan_sx_self_hedge(stake, odds, o2, self.settings.sx_win_fee)
        if hedge is None:
            return None
        x, locked = hedge
        loss_cap = max(0.10, tol * (stake + x))
        if x < SX_EXCHANGE_MIN_USD or x > HARD_MAX_TOTAL_TRADE_USD or depth < x or locked < -loss_cap:
            logger.warning(
                "SX self-hedge rejected: stake=$%.2f depth=$%.2f locked=%+.2f cap=-%.2f", x, depth, locked, loss_cap
            )
            return None
        opp_pair = pair.model_copy(update={"sx_side": opp_side, "sx_target_outcome_name": opp_name})
        res = await self._submit_sx_fok(opp_pair, max(1.001, o2 * 0.995), x)
        if not res.get("filled"):
            logger.warning("SX self-hedge FOK not filled: %s", res.get("error"))
            return None
        res = {**res, "self_hedge_stake": x, "self_hedge_side": opp_side, "locked_pnl": locked, "orig_stake": stake, "orig_odds": odds}
        note = (
            f"Polymarket leg failed; SX self-hedged: backed {opp_name!r} ${x:.2f} @ {res.get('fill_odds', o2):.4f} "
            f"against {pair.sx_target_outcome_name!r} ${stake:.2f} @ {odds:.4f} -> locked {locked:+.2f}"
        )
        return "SX_SELF_HEDGED", {}, res, note

    async def _recover_or_bailout_leg2(
        self,
        pair: MatchedPair,
        plan: MicroSizePlan,
        leg1_res: dict[str, Any],
        leg2_res: dict[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None, str]:
        """Attempt auto-hedge recovery on missed venue within max bailout slippage, or SELL unwind on Poly."""
        poly_res = leg1_res if plan.first_venue == "polymarket" else leg2_res
        sx_res = leg2_res if plan.first_venue == "polymarket" else leg1_res
        tol = max(0.0, float(self.settings.max_bailout_slippage_pct))

        if not self._should_run_preflight_checks():
            return "UNHEDGED_CRITICAL", poly_res, None, f"recovery_skipped_unconfigured({leg2_res.get('error') or 'no_fill'})"

        balances = await self._fetch_venue_balances()

        # Step A: Attempt immediate hedge recovery on the missed venue within bounded slippage tolerance
        if plan.second_venue == "sxbet":
            poly_fill_px = float(leg1_res.get("fill_price") or plan.poly_limit_price)
            poly_shares = float(leg1_res.get("shares_filled") or plan.payout_shares)
            try:
                sx_book = await self._fetch_sx_book_summary(pair.sx_market_hash, pair.sx_side)
                rec_odds = float(sx_book.get("best_odds") or 0.0)
                if rec_odds > 1.0 and poly_shares > 0.0:
                    _, c_poly = compute_poly_effective_cost(poly_fill_px, self.settings.poly_fee_rate)
                    _, c_sx = compute_sx_effective_cost(rec_odds, self.settings.sx_win_fee)
                    rec_eff_cost = c_poly + c_sx
                    rec_sx_stake = round(poly_shares * c_sx, 2)
                    if rec_sx_stake < SX_EXCHANGE_MIN_USD:
                        rec_sx_stake = SX_EXCHANGE_MIN_USD
                    sx_bal = balances.get("sx_usdc")
                    sx_bal_ok = sx_bal is None or sx_bal >= rec_sx_stake
                    sx_depth = float(sx_book.get("best_size_usd") or 0.0)
                    poly_usd_spent = float(leg1_res.get("usd_spent") or plan.poly_usd_spend)
                    total_cost_ratio = (poly_usd_spent + rec_sx_stake) / max(1e-9, poly_shares)
                    if rec_eff_cost <= 1.0 + tol and total_cost_ratio <= 1.0 + tol and sx_depth >= rec_sx_stake and sx_bal_ok:
                        rec_sx_min = max(1.001, rec_odds * 0.995)
                        rec_res = await self._submit_sx_fok(pair, rec_sx_min, rec_sx_stake)
                        if rec_res.get("filled"):
                            return (
                                "BOTH_FILLED_RECOVERED",
                                poly_res,
                                rec_res,
                                f"Recovered SX Leg2 @ {rec_res.get('fill_odds', rec_odds):.4f} (eff_cost={rec_eff_cost:.4f})",
                            )
            except Exception as exc:
                logger.warning("SX Leg2 recovery attempt failed: %s", exc)
        else:
            sx_fill_odds = float(leg1_res.get("fill_odds") or plan.sx_min_taker_odds)
            sx_stake = float(leg1_res.get("stake_usd") or plan.sx_stake_usd)
            try:
                poly_book = await self._fetch_poly_book_summary(pair.poly_token_id)
                rec_ask = float(poly_book.get("best_ask_price") or 0.0)
                if rec_ask > 0.0 and sx_stake > 0.0:
                    _, c_sx = compute_sx_effective_cost(sx_fill_odds, self.settings.sx_win_fee)
                    _, c_poly = compute_poly_effective_cost(rec_ask, self.settings.poly_fee_rate)
                    rec_eff_cost = c_poly + c_sx
                    target_shares = sx_stake / max(1e-9, c_sx)
                    rec_poly_spend = round(target_shares * rec_ask, 2)
                    if rec_poly_spend < POLY_EXCHANGE_MIN_USD:
                        rec_poly_spend = POLY_EXCHANGE_MIN_USD
                    poly_bal = balances.get("poly_usdc")
                    poly_bal_ok = poly_bal is None or poly_bal >= rec_poly_spend * 1.02
                    poly_depth = float(poly_book.get("best_ask_size") or 0.0)
                    total_cost_ratio = (sx_stake + rec_poly_spend) / max(1e-9, target_shares)
                    if rec_eff_cost <= 1.0 + tol and total_cost_ratio <= 1.0 + tol and poly_depth >= target_shares and poly_bal_ok:
                        rec_limit = min(0.99, round(rec_ask * 1.005, 2))
                        rec_res = await self._submit_poly_fok(pair, rec_limit, rec_poly_spend)
                        if rec_res.get("filled"):
                            return (
                                "BOTH_FILLED_RECOVERED",
                                rec_res,
                                sx_res,
                                f"Recovered Poly Leg2 @ {rec_res.get('fill_price', rec_ask):.4f} (eff_cost={rec_eff_cost:.4f})",
                            )
            except Exception as exc:
                logger.warning("Poly Leg2 recovery attempt failed: %s", exc)

        # Step C: Leg 1 filled on SX and Polymarket could not be completed -> back the OPPOSITE SX side so the
        # position is neutral (bounded locked loss) instead of leaving a naked one-sided bet.
        if plan.first_venue == "sxbet":
            hedged = await self._sx_self_hedge(pair, plan, leg1_res, tol)
            if hedged is not None:
                return hedged

        # Step B: If Leg 1 filled on Polymarket and SX hedge failed, unwind Polymarket outcome via FAK SELL
        if plan.first_venue == "polymarket":
            shares_filled = float(leg1_res.get("shares_filled") or 0.0)
            entry_px = float(leg1_res.get("fill_price") or plan.poly_limit_price)
            min_order_size, _ = self._poly_constraints_fn(pair.poly_token_id)
            try:
                poly_book = await self._fetch_poly_book_summary(pair.poly_token_id)
                best_bid = float(poly_book.get("best_bid_price") or 0.0)
                bid_size = float(poly_book.get("best_bid_size") or 0.0)
                if (
                    shares_filled >= min_order_size
                    and best_bid >= 0.02
                    and best_bid >= entry_px * 0.50
                    and bid_size >= shares_filled * 0.50
                ):
                    unwind = await self._submit_poly_sell_bailout(pair, shares_filled, best_bid)
                    if unwind.get("filled"):
                        return (
                            "BAILOUT_UNWOUND",
                            unwind,
                            None,
                            (
                                f"SX Leg2 failed ({leg2_res.get('error') or 'no_fill'}); "
                                f"unwound {unwind.get('shares_sold', shares_filled):.2f} Poly shares @ {unwind.get('exit_price', best_bid):.4f} "
                                f"(${unwind.get('usd_recovered', 0.0):.2f} recovered)"
                            ),
                        )
            except Exception as exc:
                logger.warning("Polymarket SELL bailout unwind failed: %s", exc)

        return "UNHEDGED_CRITICAL", poly_res, sx_res, f"CRITICAL: {plan.first_venue} filled, {plan.second_venue} failed FOK ({leg2_res.get('error') or 'no_fill'})."

    def _build_both_filled_record(
        self,
        *,
        status: Literal["BOTH_FILLED", "BOTH_FILLED_RECOVERED"],
        pair: MatchedPair,
        res: ArbMathResult,
        plan: MicroSizePlan,
        trade_id: str,
        trigger_ms: int,
        leg1_ack_ms: int,
        leg2_ack_ms: int,
        total_ms: float,
        p_poly: float,
        o_sx: float,
        poly_res: dict[str, Any],
        sx_res: dict[str, Any],
        notes: str,
    ) -> ExecutionRecord:
        actual_poly_px = float(poly_res.get("fill_price") or p_poly)
        actual_sx_odds = float(sx_res.get("fill_odds") or o_sx)
        poly_slip_bps = ((actual_poly_px - p_poly) / p_poly) * 10_000.0 if p_poly > 0 else 0.0
        sx_slip_bps = ((o_sx - actual_sx_odds) / o_sx) * 10_000.0 if o_sx > 0 else 0.0

        _, actual_c_poly = compute_poly_effective_cost(actual_poly_px, self._poly_fee_fn(pair.poly_token_id))
        _, actual_c_sx = compute_sx_effective_cost(actual_sx_odds, self.settings.sx_win_fee)
        actual_eff_cost = actual_c_poly + actual_c_sx
        actual_margin_pct = (1.0 - actual_eff_cost) * 100.0
        poly_spent = float(poly_res.get("usd_spent") or plan.poly_usd_spend)
        sx_spent = float(sx_res.get("stake_usd") or plan.sx_stake_usd)
        poly_shares = float(poly_res.get("shares_filled") or plan.payout_shares)
        locked_profit = min(poly_shares, sx_spent * (1.0 / actual_c_sx)) - (poly_spent + sx_spent)

        return ExecutionRecord(
            trade_id=trade_id,
            mode="LIVE",
            match_key=pair.match_key,
            event_name=pair.event_title,
            status=status,
            trigger_ts_ms=trigger_ms,
            leg1_ack_ts_ms=leg1_ack_ms,
            leg2_ack_ts_ms=leg2_ack_ms,
            total_exec_ms=total_ms,
            poly_side=pair.poly_outcome,
            intended_poly_price=p_poly,
            actual_poly_fill_price=actual_poly_px,
            poly_slippage_bps=poly_slip_bps,
            poly_shares_filled=poly_shares,
            poly_usd_spent=poly_spent,
            poly_order_id=str(poly_res.get("order_id") or ""),
            sx_side=pair.sx_side,
            intended_sx_odds=o_sx,
            actual_sx_fill_odds=actual_sx_odds,
            sx_slippage_bps=sx_slip_bps,
            sx_stake_usd=sx_spent,
            sx_order_hash=str(sx_res.get("order_hash") or ""),
            intended_eff_cost=res.p_total,
            actual_eff_cost=actual_eff_cost,
            intended_net_margin_pct=res.net_margin * 100.0,
            actual_net_margin_pct=actual_margin_pct,
            expected_locked_profit_usd=locked_profit,
            notes=notes,
        )

    async def prewarm_polymarket(self, token_id: str, *, timeout_sec: float = 4.0) -> tuple[bool, str]:
        """Warm CLOB auth + cached tick_size / neg_risk for ``token_id`` (no order is sent)."""
        try:
            client = self._ensure_clob_client()
        except Exception as exc:
            return False, f"clob_client:{exc}"

        def _warm() -> None:
            for meth in ("get_tick_size", "get_neg_risk", "get_fee_rate_bps"):
                fn = getattr(client, meth, None)
                if callable(fn):
                    try:
                        fn(token_id)
                    except TypeError:
                        pass

        try:
            await asyncio.wait_for(asyncio.to_thread(_warm), timeout=timeout_sec)
        except Exception as exc:
            return False, f"{type(exc).__name__}:{exc}"
        return True, "OK"

    def poly_leg2_limit_price(self, ask: float, plan: MicroSizePlan, tick: float = 0.01) -> float:
        """Largest cap in {ask+2c, ask+1c, ask} whose worst-case fill keeps Poly-wins profit >= 0."""
        cap = max(0.0, float(self.settings.poly_leg2_slippage_cap))
        steps = [round(cap, 4)]
        if cap > 0.01 + 1e-9:
            steps.append(0.01)
        steps.append(0.0)
        total = plan.poly_usd_spend + plan.sx_stake_usd
        for c in steps:
            px = min(0.99, round(ask + c, 4))
            px = round_price_to_tick(px, tick) if tick > 0 else px
            if px < ask:
                px = ask
            worst_shares = plan.poly_usd_spend / max(1e-9, px)
            if worst_shares - total >= 0.0:
                return px
        return ask

    async def final_leg2_check(self, pair: MatchedPair, plan: MicroSizePlan) -> tuple[bool, str, MicroSizePlan, float]:
        """Fetch the live Leg-2 (Polymarket) book, enforce depth buffer and set the 1-2c FOK price cap."""
        import dataclasses

        try:
            book = await self._fetch_poly_book_summary(pair.poly_token_id)
        except Exception as exc:
            return False, f"leg2_book_err:{exc}", plan, 0.0
        book_ts = time.time()
        ask = float(book.get("best_ask_price") or 0.0)
        if ask <= 0.0 or ask >= 1.0:
            return False, "SKIP_THIN_LEG2_LIQUIDITY: empty Polymarket book", plan, book_ts
        _min_sz, tick = self._poly_constraints_fn(pair.poly_token_id)
        limit_px = self.poly_leg2_limit_price(ask, plan, tick or 0.01)
        depth_usd = sum(px * sz for px, sz in (book.get("asks") or []) if px <= limit_px + 1e-9)
        need = self.leg2_depth_required_usd(plan.poly_usd_spend)
        if depth_usd + 1e-9 < need:
            return (
                False,
                f"SKIP_THIN_LEG2_LIQUIDITY: Polymarket depth ${depth_usd:.2f} <= {limit_px:.2f} < required ${need:.2f}",
                plan,
                book_ts,
            )
        return True, "OK", dataclasses.replace(plan, poly_limit_price=limit_px), book_ts

    @staticmethod
    def _filled_amount(venue: str, leg_res: dict[str, Any]) -> float:
        """USD actually committed on a leg (Polymarket usd_spent or SX stake_usd)."""
        if venue == "polymarket":
            amt = float(leg_res.get("usd_spent") or 0.0)
            if amt <= 0.0 and float(leg_res.get("shares_filled") or 0.0) > 0.0:
                amt = float(leg_res.get("shares_filled") or 0.0) * float(leg_res.get("fill_price") or 0.0)
            return amt
        return float(leg_res.get("stake_usd") or 0.0)

    def _leg_fill_ratio(self, venue: str, leg_res: dict[str, Any], plan: MicroSizePlan) -> float:
        """Fraction of the planned leg actually filled (Polymarket: shares vs spend/limit; SX: stake)."""
        if venue == "polymarket":
            min_shares = plan.poly_usd_spend / max(1e-9, plan.poly_limit_price)
            got = float(leg_res.get("shares_filled") or 0.0)
            return got / max(1e-9, min_shares)
        return float(leg_res.get("stake_usd") or 0.0) / max(1e-9, plan.sx_stake_usd)

    async def _execute_live_sequential(
        self,
        pair: MatchedPair,
        res: ArbMathResult,
        plan: MicroSizePlan,
        trade_id: str,
        trigger_ms: int,
        p_poly: float,
        o_sx: float,
    ) -> ExecutionRecord:
        self._assert_live_allowed()
        t0 = time.perf_counter()

        if self._should_run_preflight_checks():
            ok, pre_reason, live_plan, live_res, live_p_poly, live_o_sx, _ = await self._preflight_verify_live(pair, plan)
            if not ok:
                total_ms = (time.perf_counter() - t0) * 1000.0
                if pre_reason.startswith("QUARANTINE_SUSPICIOUS_MARGIN"):
                    st_pre = "QUARANTINE_SUSPICIOUS_MARGIN"
                    self._quarantined_keys.add(pair.match_key)
                    await quarantine_pair_in_db(self.settings.sqlite_db_path, pair, status=st_pre, reason=pre_reason)
                elif pre_reason.startswith("ABORT_INVARIANT_MISMATCH"):
                    st_pre = "ABORT_INVARIANT_MISMATCH"
                    self._quarantined_keys.add(pair.match_key)
                    await quarantine_pair_in_db(self.settings.sqlite_db_path, pair, status=st_pre, reason=pre_reason)
                else:
                    st_pre = "PREFLIGHT_ABORT_SAFE"
                rec = ExecutionRecord(
                    trade_id=trade_id,
                    mode="LIVE",
                    match_key=pair.match_key,
                    event_name=pair.event_title,
                    status=st_pre,  # type: ignore[arg-type]
                    trigger_ts_ms=trigger_ms,
                    total_exec_ms=total_ms,
                    poly_side=pair.poly_outcome,
                    intended_poly_price=live_p_poly or p_poly,
                    sx_side=pair.sx_side,
                    intended_sx_odds=live_o_sx or o_sx,
                    intended_eff_cost=live_res.p_total if live_res else res.p_total,
                    intended_net_margin_pct=(live_res.net_margin * 100.0) if live_res else (res.net_margin * 100.0),
                    notes=f"Preflight aborted cleanly ($0 spent): {pre_reason}",
                )
                await self.persist_record(rec)
                return rec
            plan = live_plan
            if live_res is not None:
                res = live_res
            p_poly = live_p_poly
            o_sx = live_o_sx

        def _abort(status: str, note: str) -> ExecutionRecord:
            return ExecutionRecord(
                trade_id=trade_id,
                mode="LIVE",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status=status,  # type: ignore[arg-type]
                trigger_ts_ms=trigger_ms,
                total_exec_ms=(time.perf_counter() - t0) * 1000.0,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=note,
            )

        if self.is_sport_blocked(pair):
            rec = _abort("PREFLIGHT_ABORT_SAFE", f"BLOCKED_SPORT({pair.sport}); $0 spent")
            await self.persist_record(rec)
            return rec

        leg2_book_ts = time.time()
        leg2_ok, leg2_reason = True, "OK"
        if self._should_run_preflight_checks():
            # Pre-warm Polymarket CLOB auth + tick_size + neg_risk BEFORE Leg 1 so Leg 2 fires instantly
            warm_ok, warm_reason = await self.prewarm_polymarket(pair.poly_token_id)
            if not warm_ok:
                rec = _abort("PREFLIGHT_ABORT_SAFE", f"Polymarket pre-warm failed ($0 spent): {warm_reason}")
                await self.persist_record(rec)
                return rec
            # Fresh Leg-2 (Polymarket) book: depth buffer + 1-2c FOK price cap that keeps worst case profitable
            leg2_ok, leg2_reason, plan, leg2_book_ts = await self.final_leg2_check(pair, plan)
        if not leg2_ok:
            st = "SKIP_THIN_LEG2_LIQUIDITY" if leg2_reason.startswith("SKIP_THIN_LEG2_LIQUIDITY") else "PREFLIGHT_ABORT_SAFE"
            rec = _abort(st, f"{leg2_reason} ($0 spent)")
            await self.persist_record(rec)
            return rec

        async def _run_leg(venue: str) -> dict[str, Any]:
            if venue == "polymarket":
                return await self._submit_poly_fok(pair, plan.poly_limit_price, plan.poly_usd_spend)
            return await self._submit_sx_fok(pair, plan.sx_min_taker_odds, plan.sx_stake_usd)

        # Write-ahead per-event exposure lock (zero repeat firing / cap breach)
        exch_exposed, exch_reason = await self.check_exchange_exposure(pair)
        if exch_exposed:
            lock_ok, lock_reason = False, exch_reason
        else:
            lock_ok, lock_reason = await self.check_and_acquire_event_lock(
                pair,
                plan.poly_usd_spend + plan.sx_stake_usd,
                trade_id,
                mode="LIVE",
            )
        if not lock_ok:
            total_ms = (time.perf_counter() - t0) * 1000.0
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="LIVE",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="SKIP_ALREADY_EXPOSED",
                trigger_ts_ms=trigger_ms,
                total_exec_ms=total_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=lock_reason,
            )
            await self.persist_record(rec)
            return rec

        # Leg-2 book must still be fresh at the instant Leg 1 fires
        if time.time() - leg2_book_ts > float(self.settings.leg2_max_book_age_sec):
            await self.update_event_lock_status(pair, "ABORTED_NO_FILL", trade_id=trade_id, reason="stale_leg2_book")
            rec = _abort("SKIP_THIN_LEG2_LIQUIDITY", f"SKIP_THIN_LEG2_LIQUIDITY: Leg-2 book older than {self.settings.leg2_max_book_age_sec:.1f}s at Leg-1 dispatch ($0 spent)")
            await self.persist_record(rec)
            return rec

        # Thinner-leg-first execution: SX Bet Leg 1, Polymarket Leg 2
        first_venue = plan.first_venue
        second_venue = plan.second_venue

        # Invalidate cached balances after any live order submission so next preflight reads fresh balances
        self._cached_balances_ts = 0.0
        # Leg 1 (stricter/fragile venue first: Polymarket FOK)
        try:
            leg1_res = await _run_leg(first_venue)
        except BaseException as exc:
            # Fill status unknown -> treat as exposed: keep lock, halt all live execution
            reason = f"LEG1_UNKNOWN_FILL_EXCEPTION trade_id={trade_id} {type(exc).__name__}: {exc}"
            await self.update_event_lock_status(pair, "LOCKED_OPEN", trade_id=trade_id, reason=reason)
            self.set_kill_switch(True, reason=reason)
            if not isinstance(exc, Exception):
                raise
            leg1_res = {"filled": False, "error": str(exc), "unknown": True}
        leg1_ack_ms = int(time.time() * 1000)

        leg1_filled_amt = self._filled_amount(first_venue, leg1_res)
        if not leg1_res.get("filled") and leg1_res.get("definitive_miss") is False and not leg1_res.get("unknown"):
            reason = f"LEG1_UNCONFIRMED_FILL trade_id={trade_id} ({first_venue} accepted order but fill not confirmed)"
            await self.update_event_lock_status(pair, "LOCKED_OPEN", trade_id=trade_id, reason=reason)
            self.set_kill_switch(True, reason=reason)
            leg1_res = {**leg1_res, "unknown": True}
        if leg1_res.get("unknown"):
            total_ms = (time.perf_counter() - t0) * 1000.0
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="LIVE",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="UNHEDGED_CRITICAL",
                trigger_ts_ms=trigger_ms,
                leg1_ack_ts_ms=leg1_ack_ms,
                total_exec_ms=total_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"Leg1 ({first_venue}) raised; fill unknown. Kill switch engaged; lock kept LOCKED_OPEN. {leg1_res.get('error', '')}",
            )
            await self.persist_record(rec)
            return rec

        if not leg1_res.get("filled") or leg1_filled_amt <= 0.0:
            # Clean miss: $0 spent -> lock becomes ABORTED_NO_FILL (non-blocking); 10s anti-hammer cooldown
            await self.update_event_lock_status(pair, "ABORTED_NO_FILL", trade_id=trade_id, reason=str(leg1_res.get("error") or "no_fill"))
            await self.acquire_dedup_lock(pair, trade_id, ttl_sec=10.0)
            total_ms = (time.perf_counter() - t0) * 1000.0
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="LIVE",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="LEG1_MISSED_SAFE",
                trigger_ts_ms=trigger_ms,
                leg1_ack_ts_ms=leg1_ack_ms,
                total_exec_ms=total_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"Leg1 ({first_venue}) FOK missed cleanly; $0 spent. {leg1_res.get('error', '')}".strip(),
            )
            await self.persist_record(rec)
            return rec

        # Leg 1 filled (> 0): exposure is real -> lock stays LOCKED_OPEN until settlement is confirmed
        await self.update_event_lock_status(pair, "LOCKED_OPEN", trade_id=trade_id, reason=f"leg1_{first_venue}_filled")
        leg1_ratio = self._leg_fill_ratio(first_venue, leg1_res, plan)
        leg1_partial = leg1_ratio < 0.98

        # Leg 2: atomic unhedged kill switch. ANY failure/reject/partial/exception persists KILL_SWITCH first.
        leg2_res: dict[str, Any] = {"filled": False, "error": "not_sent"}
        leg2_failure = ""
        leg2_partial = False
        try:
            if leg1_partial:
                leg2_failure = f"LEG1_PARTIAL_FILL(ratio={leg1_ratio:.3f}); Leg2 withheld"
            else:
                leg2_res = await _run_leg(second_venue)
                leg2_amt = self._filled_amount(second_venue, leg2_res)
                leg2_ratio = self._leg_fill_ratio(second_venue, leg2_res, plan)
                if not leg2_res.get("filled") or leg2_amt <= 0.0:
                    leg2_failure = f"LEG2_REJECTED_OR_UNFILLED({leg2_res.get('error') or 'no_fill'})"
                elif leg2_ratio < 0.98:
                    leg2_partial = True
                    leg2_failure = f"LEG2_PARTIAL_FILL(ratio={leg2_ratio:.3f})"
        except BaseException as exc:
            leg2_failure = f"LEG2_EXCEPTION({type(exc).__name__}: {exc})"
            leg2_res = {"filled": False, "error": str(exc)}
            if not isinstance(exc, Exception):
                self.set_kill_switch(True, reason=f"UNHEDGED trade_id={trade_id} {leg2_failure}")
                raise
        finally:
            if leg2_failure:
                self.set_kill_switch(True, reason=f"UNHEDGED trade_id={trade_id} {leg2_failure}")
                logger.critical("KILL SWITCH ENGAGED | %s | trade_id=%s | %s", pair.event_title, trade_id, leg2_failure)
        leg2_ack_ms = int(time.time() * 1000)

        poly_res = leg1_res if first_venue == "polymarket" else leg2_res
        sx_res = leg2_res if first_venue == "polymarket" else leg1_res

        leg2_unknown = bool(leg2_failure) and leg2_res.get("definitive_miss") is False
        if leg2_unknown:
            leg2_failure = f"{leg2_failure}; LEG2_FILL_UNCONFIRMED (verify venue manually)"
            self.set_kill_switch(True, reason=f"UNHEDGED trade_id={trade_id} {leg2_failure}")
        if leg2_failure:
            if leg1_partial or leg2_partial or leg2_unknown:
                outcome_status, rec_poly, rec_sx, rec_note = "UNHEDGED_CRITICAL", poly_res, sx_res, f"CRITICAL: {leg2_failure}"
            else:
                self._recovery_bypass_trade_id = trade_id
                try:
                    outcome_status, rec_poly, rec_sx, rec_note = await self._recover_or_bailout_leg2(
                        pair, plan, leg1_res, leg2_res
                    )
                finally:
                    self._recovery_bypass_trade_id = ""
            total_ms = (time.perf_counter() - t0) * 1000.0
            leg2_ack_ms = int(time.time() * 1000)

            if outcome_status == "BOTH_FILLED_RECOVERED" and rec_sx is not None:
                rec = self._build_both_filled_record(
                    status="BOTH_FILLED_RECOVERED",
                    pair=pair,
                    res=res,
                    plan=plan,
                    trade_id=trade_id,
                    trigger_ms=trigger_ms,
                    leg1_ack_ms=leg1_ack_ms,
                    leg2_ack_ms=leg2_ack_ms,
                    total_ms=total_ms,
                    p_poly=p_poly,
                    o_sx=o_sx,
                    poly_res=rec_poly,
                    sx_res=rec_sx,
                    notes=f"thin-first={plan.first_venue}; {rec_note}",
                )
                await self.persist_record(rec)
                return rec

            if outcome_status == "SX_SELF_HEDGED" and rec_sx is not None:
                self.set_kill_switch(True, reason=f"SX_SELF_HEDGED trade_id={trade_id} (Polymarket leg failed; position neutralised)")
                rec = ExecutionRecord(
                    trade_id=trade_id,
                    mode="LIVE",
                    match_key=pair.match_key,
                    event_name=pair.event_title,
                    status="SX_SELF_HEDGED",
                    trigger_ts_ms=trigger_ms,
                    leg1_ack_ts_ms=leg1_ack_ms,
                    leg2_ack_ts_ms=leg2_ack_ms,
                    total_exec_ms=total_ms,
                    poly_side=pair.poly_outcome,
                    sx_side=pair.sx_side,
                    intended_sx_odds=o_sx,
                    actual_sx_fill_odds=float(rec_sx.get("orig_odds") or 0.0),
                    sx_stake_usd=float(rec_sx.get("orig_stake") or 0.0) + float(rec_sx.get("self_hedge_stake") or 0.0),
                    sx_order_hash=str(rec_sx.get("order_hash") or ""),
                    intended_eff_cost=res.p_total,
                    intended_net_margin_pct=res.net_margin * 100.0,
                    expected_locked_profit_usd=float(rec_sx.get("locked_pnl") or 0.0),
                    notes=rec_note,
                )
                await self.persist_record(rec)
                logger.critical("SX_SELF_HEDGED | %s | trade_id=%s | %s", pair.event_title, trade_id, rec_note)
                return rec

            if outcome_status == "BAILOUT_UNWOUND":
                poly_entry_px = float(leg1_res.get("fill_price") or p_poly)
                poly_shares = float(leg1_res.get("shares_filled") or 0.0)
                poly_spent = float(leg1_res.get("usd_spent") or 0.0)
                recovered_usd = float(rec_poly.get("usd_recovered") or 0.0)
                realized_pnl = recovered_usd - poly_spent
                exit_px = float(rec_poly.get("exit_price") or 0.0)
                rec = ExecutionRecord(
                    trade_id=trade_id,
                    mode="LIVE",
                    match_key=pair.match_key,
                    event_name=pair.event_title,
                    status="BAILOUT_UNWOUND",
                    trigger_ts_ms=trigger_ms,
                    leg1_ack_ts_ms=leg1_ack_ms,
                    leg2_ack_ts_ms=leg2_ack_ms,
                    total_exec_ms=total_ms,
                    poly_side=pair.poly_outcome,
                    intended_poly_price=poly_entry_px,
                    actual_poly_fill_price=exit_px,
                    poly_shares_filled=poly_shares,
                    poly_usd_spent=poly_spent,
                    poly_order_id=str(rec_poly.get("order_id") or leg1_res.get("order_id") or ""),
                    sx_side=pair.sx_side,
                    intended_sx_odds=o_sx,
                    intended_eff_cost=res.p_total,
                    intended_net_margin_pct=res.net_margin * 100.0,
                    expected_locked_profit_usd=realized_pnl,
                    notes=rec_note,
                )
                await self.persist_record(rec)
                return rec

            if not self.kill_switch_engaged:
                self.set_kill_switch(True, reason=f"UNHEDGED_CRITICAL trade_id={trade_id}")
            crit_msg = (
                f"CRITICAL UNHEDGED EXPOSURE | {pair.event_title} | trade_id={trade_id} | "
                f"Leg1 ({plan.first_venue}) FILLED, Leg2 ({plan.second_venue}) FAILED! "
                f"Poly=${float(poly_res.get('usd_spent') or 0.0):.2f} ({float(poly_res.get('shares_filled') or 0.0):.2f}sh {pair.poly_outcome}), "
                f"SX=${float(sx_res.get('stake_usd') or 0.0):.2f} ({pair.sx_target_outcome_name}). Kill Switch ENGAGED."
            )
            logger.critical(crit_msg)
            await self._send_telegram_alert(crit_msg)
            rec = ExecutionRecord(
                trade_id=trade_id,
                mode="LIVE",
                match_key=pair.match_key,
                event_name=pair.event_title,
                status="UNHEDGED_CRITICAL",
                trigger_ts_ms=trigger_ms,
                leg1_ack_ts_ms=leg1_ack_ms,
                leg2_ack_ts_ms=leg2_ack_ms,
                total_exec_ms=total_ms,
                poly_side=pair.poly_outcome,
                intended_poly_price=p_poly,
                actual_poly_fill_price=float(poly_res.get("fill_price") or 0.0),
                poly_shares_filled=float(poly_res.get("shares_filled") or 0.0),
                poly_usd_spent=float(poly_res.get("usd_spent") or 0.0),
                poly_order_id=str(poly_res.get("order_id") or ""),
                sx_side=pair.sx_side,
                intended_sx_odds=o_sx,
                actual_sx_fill_odds=float(sx_res.get("fill_odds") or 0.0),
                sx_stake_usd=float(sx_res.get("stake_usd") or 0.0),
                sx_order_hash=str(sx_res.get("order_hash") or ""),
                intended_eff_cost=res.p_total,
                intended_net_margin_pct=res.net_margin * 100.0,
                notes=f"{rec_note} Kill switch engaged.",
            )
            await self.persist_record(rec)
            return rec

        total_ms = (time.perf_counter() - t0) * 1000.0
        # Immediately decrement cached balances so consecutive signals cannot double-spend before next background poll
        if self._cached_balances.get("poly_usdc") is not None:
            self._cached_balances["poly_usdc"] = max(0.0, float(self._cached_balances["poly_usdc"]) - float(poly_res.get("usd_spent") or plan.poly_usd_spend))
        if self._cached_balances.get("sx_usdc") is not None:
            self._cached_balances["sx_usdc"] = max(0.0, float(self._cached_balances["sx_usdc"]) - float(sx_res.get("stake_usd") or plan.sx_stake_usd))
        rec = self._build_both_filled_record(
            status="BOTH_FILLED",
            pair=pair,
            res=res,
            plan=plan,
            trade_id=trade_id,
            trigger_ms=trigger_ms,
            leg1_ack_ms=leg1_ack_ms,
            leg2_ack_ms=leg2_ack_ms,
            total_ms=total_ms,
            p_poly=p_poly,
            o_sx=o_sx,
            poly_res=poly_res,
            sx_res=sx_res,
            notes=f"thin-first={plan.first_venue}",
        )
        await self.persist_record(rec)
        return rec

    def _append_trade_csv_sync(self, rec: ExecutionRecord) -> None:
        csv_path = self.settings.trades_csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(TRADES_CSV_HEADERS)
            writer.writerow([
                rec.trade_id,
                rec.mode,
                rec.match_key,
                rec.event_name,
                rec.status,
                rec.trigger_ts_ms,
                rec.leg1_ack_ts_ms,
                rec.leg2_ack_ts_ms,
                f"{rec.total_exec_ms:.2f}",
                rec.poly_side,
                f"{rec.intended_poly_price:.6f}",
                f"{rec.actual_poly_fill_price:.6f}",
                f"{rec.poly_slippage_bps:.2f}",
                f"{rec.poly_shares_filled:.4f}",
                f"{rec.poly_usd_spent:.4f}",
                rec.poly_order_id,
                rec.sx_side,
                f"{rec.intended_sx_odds:.6f}",
                f"{rec.actual_sx_fill_odds:.6f}",
                f"{rec.sx_slippage_bps:.2f}",
                f"{rec.sx_stake_usd:.4f}",
                rec.sx_order_hash,
                f"{rec.intended_eff_cost:.6f}",
                f"{rec.actual_eff_cost:.6f}",
                f"{rec.intended_net_margin_pct:.4f}",
                f"{rec.actual_net_margin_pct:.4f}",
                f"{rec.expected_locked_profit_usd:.4f}",
                rec.notes,
            ])

    async def persist_record(self, rec: ExecutionRecord) -> None:
        """Persist to executions/CSV, then mirror into the human-readable ``trade_history`` ledger."""
        await self._persist_record_core(rec)
        try:
            from active_bets import execution_record_to_history_row, upsert_trade_history

            row = execution_record_to_history_row(rec, self._pair_cache.get(rec.match_key))
            await asyncio.to_thread(upsert_trade_history, self.settings.sqlite_db_path, row)
        except Exception as exc:
            logger.warning("trade_history write failed for %s: %s", rec.trade_id, exc)

    def remember_pair(self, pair: MatchedPair) -> None:
        if len(self._pair_cache) > 20_000:
            self._pair_cache.clear()
        self._pair_cache[pair.match_key] = pair

    async def _persist_record_core(self, rec: ExecutionRecord) -> None:
        """Persist execution record to RAM deque, ``logs/trades.csv``, and SQLite ``executions``."""
        self._recent_records.appendleft(rec)
        await asyncio.to_thread(self._append_trade_csv_sync, rec)
        self.settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.settings.sqlite_db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    trade_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    match_key TEXT NOT NULL,
                    event_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    trigger_ts_ms INTEGER NOT NULL,
                    leg1_ack_ts_ms INTEGER NOT NULL,
                    leg2_ack_ts_ms INTEGER NOT NULL,
                    total_exec_ms REAL NOT NULL,
                    poly_side TEXT NOT NULL,
                    intended_poly_price REAL NOT NULL,
                    actual_poly_fill_price REAL NOT NULL,
                    poly_slippage_bps REAL NOT NULL,
                    poly_shares_filled REAL NOT NULL,
                    poly_usd_spent REAL NOT NULL,
                    poly_order_id TEXT NOT NULL,
                    sx_side INTEGER NOT NULL,
                    intended_sx_odds REAL NOT NULL,
                    actual_sx_fill_odds REAL NOT NULL,
                    sx_slippage_bps REAL NOT NULL,
                    sx_stake_usd REAL NOT NULL,
                    sx_order_hash TEXT NOT NULL,
                    intended_eff_cost REAL NOT NULL,
                    actual_eff_cost REAL NOT NULL,
                    intended_net_margin_pct REAL NOT NULL,
                    actual_net_margin_pct REAL NOT NULL,
                    expected_locked_profit_usd REAL NOT NULL,
                    notes TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                INSERT OR REPLACE INTO executions (
                    trade_id, mode, match_key, event_name, status,
                    trigger_ts_ms, leg1_ack_ts_ms, leg2_ack_ts_ms, total_exec_ms,
                    poly_side, intended_poly_price, actual_poly_fill_price, poly_slippage_bps,
                    poly_shares_filled, poly_usd_spent, poly_order_id,
                    sx_side, intended_sx_odds, actual_sx_fill_odds, sx_slippage_bps,
                    sx_stake_usd, sx_order_hash,
                    intended_eff_cost, actual_eff_cost,
                    intended_net_margin_pct, actual_net_margin_pct, expected_locked_profit_usd, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.trade_id,
                    rec.mode,
                    rec.match_key,
                    rec.event_name,
                    rec.status,
                    rec.trigger_ts_ms,
                    rec.leg1_ack_ts_ms,
                    rec.leg2_ack_ts_ms,
                    rec.total_exec_ms,
                    rec.poly_side,
                    rec.intended_poly_price,
                    rec.actual_poly_fill_price,
                    rec.poly_slippage_bps,
                    rec.poly_shares_filled,
                    rec.poly_usd_spent,
                    rec.poly_order_id,
                    rec.sx_side,
                    rec.intended_sx_odds,
                    rec.actual_sx_fill_odds,
                    rec.sx_slippage_bps,
                    rec.sx_stake_usd,
                    rec.sx_order_hash,
                    rec.intended_eff_cost,
                    rec.actual_eff_cost,
                    rec.intended_net_margin_pct,
                    rec.actual_net_margin_pct,
                    rec.expected_locked_profit_usd,
                    rec.notes,
                ),
            )
            await db.commit()

    def get_recent_records(self, limit: int = 50) -> list[dict[str, Any]]:
        return [r.model_dump() for r in list(self._recent_records)[:limit]]


# Backward-compatible alias for existing imports
TradeExecutor = ArbExecutor
