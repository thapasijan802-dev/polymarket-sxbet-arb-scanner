"""Phase 2 Execution Engine Stub (STRICTLY DISABLED in Phase 1 / DRY_RUN=True).

Designed with clean interfaces for:
- EIP-712 local order signing (Polymarket CLOB + SX Bet V3)
- Thin-leg-first Fill-or-Kill (FOK) limit order sequencing
- Leg-risk bailout hedging if the second leg fails to fill
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

from config import Settings
from math_engine import ArbMathResult
from models import MatchedPair

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class ExecutionPlan:
    """Deterministic leg sequencing plan based on resting orderbook depth."""

    first_venue: str
    second_venue: str
    poly_limit_price: float
    poly_size_shares: float
    sx_stake_usd: float


class TradeExecutor:
    """Modular execution stub for Phase 2 live trading."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.dry_run:
            logger.warning(
                "DRY_RUN=False detected, but Phase 2 EIP-712 live execution is stubbed and will raise NotImplementedError."
            )

    def _assert_live_allowed(self) -> None:
        if self.settings.dry_run:
            raise RuntimeError("Live execution is strictly disabled in Phase 1 (DRY_RUN=True).")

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

    async def on_arb_signal(self, pair: MatchedPair, res: ArbMathResult) -> None:
        """Hook invoked by ArbScanner when a new arbitrage window opens."""
        if self.settings.dry_run:
            logger.debug("DRY_RUN active; ignoring execution signal for %s", pair.match_key)
            return
        await self.execute_fok_pair(pair, res)

    async def execute_fok_pair(self, pair: MatchedPair, res: ArbMathResult) -> dict[str, Any]:
        """Phase 2 stub: submit FOK limit orders thin-leg-first with bailout protection."""
        self._assert_live_allowed()
        _plan = self.build_execution_plan(pair, res)
        raise NotImplementedError(
            "Phase 2 live FOK execution is not implemented yet. Keep DRY_RUN=True during Phase 1."
        )

    def sign_polymarket_eip712(self, token_id: str, price: float, size_shares: float) -> dict[str, Any]:
        """Phase 2 stub: sign a Polymarket CLOB FOK order locally via EIP-712."""
        self._assert_live_allowed()
        raise NotImplementedError("Phase 2 Polymarket EIP-712 signing not implemented.")

    def sign_sxbet_eip712(self, market_hash: str, sx_side: int, odds: float, stake_usd: float) -> dict[str, Any]:
        """Phase 2 stub: sign an SX Bet V3 taker fill locally via EIP-712."""
        self._assert_live_allowed()
        raise NotImplementedError("Phase 2 SX Bet EIP-712 signing not implemented.")

    async def bailout_hedge(self, filled_venue: str, pair: MatchedPair, filled_size_usd: float) -> None:
        """Phase 2 stub: immediately unwind/hedge leg 1 if leg 2 FOK order rejects."""
        self._assert_live_allowed()
        raise NotImplementedError("Phase 2 leg-risk bailout hedge not implemented.")
