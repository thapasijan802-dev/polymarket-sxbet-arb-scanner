"""Venue-agnostic adapter interface + canonical cross-venue market schema.

Every venue maps its native markets into ``CanonicalVenueMarket`` and its native order-book levels into
``VenueQuote``. A quote's ``cost`` is the fee-inclusive dollars paid per $1 of payout if that side wins, so
for any two venues X/Y holding opposite sides of the same proposition:

    eff_cost = cost_X + cost_Y          (arb iff eff_cost < 1)
    net_margin = 1 - eff_cost

Sides are aligned per proposition:
- ``MONEYLINE_2WAY``: side ``a`` = ``side_a`` team wins, side ``b`` = ``side_b`` team wins.
- ``BINARY_1X2_LEG``: side ``a`` = ``subject`` happens (YES / back), side ``b`` = it does not (NO / lay).
"""

from __future__ import annotations

import abc
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

Side = Literal["a", "b"]

SUPPORTED_FAMILIES = frozenset({"MONEYLINE_2WAY", "BINARY_1X2_LEG"})


@dataclass(slots=True)
class CanonicalVenueMarket:
    """One venue market in canonical cross-venue form."""

    venue_id: str
    market_id: str
    sport: str
    league: str
    home_team: str
    away_team: str
    kickoff_ts: float
    market_family: str
    period_scope: str
    line_value: float | None
    side_a: str
    side_b: str
    subject: str = ""
    # How a tied game settles a 2-way market on this venue: "VOID" (refund), "HALF" (50-50) or "NA"
    tie_rule: str = "NA"
    title: str = ""
    quote_keys: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.venue_id}:{self.market_id}"


@dataclass(slots=True)
class VenueQuote:
    """Best fee-inclusive taker quote for one side of one canonical market."""

    venue_id: str
    market_id: str
    side: Side
    cost: float
    raw_price: float
    price_kind: Literal["prob", "back_decimal", "lay_decimal"]
    max_payout: float
    ts: float
    fee_model: str = ""

    @property
    def max_usd(self) -> float:
        return self.max_payout * self.cost


QuoteMap = dict[tuple[str, Side], VenueQuote]
QuoteCallback = Callable[[VenueQuote], None]


class LiveExecutionBlocked(RuntimeError):
    """Raised whenever a live order is attempted on a venue that is dry-run only."""


def assert_live_execution_allowed(*adapters: "VenueAdapter") -> None:
    """Hard block: every adapter on a live order path must declare ``supports_live_execution``."""
    for ad in adapters:
        if not getattr(ad, "supports_live_execution", False):
            raise LiveExecutionBlocked(f"{ad.venue_id}: live execution not supported (dry-run only venue)")


class VenueAdapter(abc.ABC):
    """Uniform venue interface used by the multi-venue dry-run engine."""

    venue_id: str = ""
    supports_live_execution: bool = False

    @abc.abstractmethod
    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        """Return active pre-match canonical markets (``incremental`` = cheap newest/soonest-only sweep)."""

    @abc.abstractmethod
    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> QuoteMap:
        """Return best fee-inclusive quotes keyed by ``(market_id, side)``."""

    @abc.abstractmethod
    def taker_fee_fn(self, raw_price: float, *, price_kind: str) -> float:
        """Convert a native price into fee-inclusive cost per $1 payout."""

    async def start_stream(
        self, markets: list[CanonicalVenueMarket], on_quote: QuoteCallback
    ) -> Awaitable[None] | None:
        """Optional push feed; default adapters are REST-polled by the engine."""
        return None

    async def submit_live_order(self, *_args: Any, **_kwargs: Any) -> Any:
        assert_live_execution_allowed(self)
        raise NotImplementedError(f"{self.venue_id}: live orders go through the Poly/SX executor only")

    async def close(self) -> None:
        return None
