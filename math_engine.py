"""Pure, allocation-free fee-adjusted arbitrage math and proportional stake allocator.

All hot-path functions operate on primitive floats without Pydantic overhead so
`evaluate_arb_fast` can run in microseconds per WebSocket tick.
"""

from __future__ import annotations

from dataclasses import dataclass

from models import ArbEvaluation

SX_ODDS_SCALE = 1e20
SX_USDC_SCALE = 1e6


@dataclass(slots=True, frozen=True)
class ArbMathResult:
    """Lightweight hot-path evaluation result."""

    is_arb: bool
    poly_fee: float
    c_poly: float
    sx_eff_odds: float
    c_sx: float
    p_total: float
    net_margin: float
    net_roi: float
    max_exec_usd: float
    stake_poly_usd: float
    stake_sx_usd: float
    expected_profit_usd: float


def compute_poly_effective_cost(p_poly: float, poly_fee_rate: float) -> tuple[float, float]:
    """Return ``(fee_poly, c_poly)`` for Polymarket best ask probability ``p_poly`` in ``(0, 1)``.

    Formula:
        fee_poly = POLY_FEE_RATE * p_poly * (1 - p_poly)
        c_poly = p_poly + fee_poly
    """
    if not (0.0 < p_poly < 1.0):
        raise ValueError(f"p_poly must be strictly in (0, 1), got {p_poly}")
    if poly_fee_rate < 0.0:
        raise ValueError(f"poly_fee_rate must be non-negative, got {poly_fee_rate}")
    fee_poly = poly_fee_rate * p_poly * (1.0 - p_poly)
    c_poly = p_poly + fee_poly
    return fee_poly, c_poly


def compute_sx_effective_cost(o_sx: float, sx_win_fee: float) -> tuple[float, float]:
    """Return ``(o_sx_eff, c_sx)`` for SX Bet decimal odds ``o_sx > 1.0``.

    Formula:
        O_sx_eff = 1 + (1 - SX_WIN_FEE) * (O_sx - 1)
        c_sx = 1 / O_sx_eff
    """
    if o_sx <= 1.0:
        raise ValueError(f"o_sx must be > 1.0, got {o_sx}")
    if not (0.0 <= sx_win_fee < 1.0):
        raise ValueError(f"sx_win_fee must be in [0, 1), got {sx_win_fee}")
    o_sx_eff = 1.0 + (1.0 - sx_win_fee) * (o_sx - 1.0)
    c_sx = 1.0 / o_sx_eff
    return o_sx_eff, c_sx


def sx_maker_level_to_taker(percentage_odds_raw: str | int, maker_size_raw: str | int) -> tuple[float, float] | None:
    """Convert an SX Bet maker-frame orderbook level into taker ``(decimal_odds, max_taker_stake_usd)``.

    In SX Bet's maker frame:
    - ``percentageOdds`` is the maker's implied probability scaled by 1e20.
    - A taker taking that order receives implied probability ``p_taker = 1 - p_maker``
      and decimal odds ``1 / p_taker``.
    - ``size`` is the resting maker stake in USDC base units (1e6). The taker stake
      needed to fill that maker stake is ``maker_stake_usd * p_taker / p_maker``.
    """
    p_maker = int(percentage_odds_raw) / SX_ODDS_SCALE
    maker_stake_usd = int(maker_size_raw) / SX_USDC_SCALE
    if p_maker <= 0.0 or p_maker >= 1.0 or maker_stake_usd <= 0.0:
        return None
    p_taker = 1.0 - p_maker
    taker_decimal_odds = 1.0 / p_taker
    taker_stake_usd = maker_stake_usd * (p_taker / p_maker)
    if taker_decimal_odds <= 1.0 or taker_stake_usd <= 0.0:
        return None
    return taker_decimal_odds, taker_stake_usd


def evaluate_arb_fast(
    p_poly: float,
    poly_size_shares: float,
    o_sx: float,
    sx_size_usd: float,
    *,
    poly_fee_rate: float = 0.05,
    sx_win_fee: float = 0.01,
    min_net_margin: float = 0.02,
    max_cap_usd: float = 500.0,
) -> ArbMathResult:
    """Evaluate fee-adjusted arbitrage edge and liquidity-capped proportional stakes.

    Returns an ``ArbMathResult`` even when ``is_arb`` is False so callers can
    inspect ``p_total`` and ``net_margin`` without branching.
    """
    if (
        p_poly <= 0.0
        or p_poly >= 1.0
        or o_sx <= 1.0
        or poly_size_shares <= 0.0
        or sx_size_usd <= 0.0
        or max_cap_usd <= 0.0
    ):
        return ArbMathResult(
            is_arb=False,
            poly_fee=0.0,
            c_poly=1.0,
            sx_eff_odds=1.0,
            c_sx=1.0,
            p_total=2.0,
            net_margin=-1.0,
            net_roi=-0.5,
            max_exec_usd=0.0,
            stake_poly_usd=0.0,
            stake_sx_usd=0.0,
            expected_profit_usd=0.0,
        )

    poly_fee = poly_fee_rate * p_poly * (1.0 - p_poly)
    c_poly = p_poly + poly_fee

    sx_eff_odds = 1.0 + (1.0 - sx_win_fee) * (o_sx - 1.0)
    c_sx = 1.0 / sx_eff_odds

    p_total = c_poly + c_sx
    net_margin = 1.0 - p_total
    net_roi = (1.0 / p_total) - 1.0
    is_arb = p_total <= (1.0 - min_net_margin) + 1e-12

    # Liquidity caps on total bankroll B:
    # - Polymarket: S_poly = B * (c_poly / p_total) <= poly_size_shares * c_poly  => B <= poly_size_shares * p_total
    # - SX Bet:     S_sx   = B * (c_sx / p_total)   <= sx_size_usd              => B <= sx_size_usd * (p_total / c_sx)
    poly_cap_usd = poly_size_shares * p_total
    sx_cap_usd = sx_size_usd * (p_total / c_sx)
    max_exec_usd = min(max_cap_usd, poly_cap_usd, sx_cap_usd)

    if max_exec_usd <= 0.0 or not is_arb:
        return ArbMathResult(
            is_arb=False,
            poly_fee=poly_fee,
            c_poly=c_poly,
            sx_eff_odds=sx_eff_odds,
            c_sx=c_sx,
            p_total=p_total,
            net_margin=net_margin,
            net_roi=net_roi,
            max_exec_usd=max(0.0, max_exec_usd),
            stake_poly_usd=0.0,
            stake_sx_usd=0.0,
            expected_profit_usd=0.0,
        )

    stake_poly_usd = max_exec_usd * (c_poly / p_total)
    stake_sx_usd = max_exec_usd * (c_sx / p_total)
    expected_profit_usd = max_exec_usd * net_roi

    return ArbMathResult(
        is_arb=True,
        poly_fee=poly_fee,
        c_poly=c_poly,
        sx_eff_odds=sx_eff_odds,
        c_sx=c_sx,
        p_total=p_total,
        net_margin=net_margin,
        net_roi=net_roi,
        max_exec_usd=max_exec_usd,
        stake_poly_usd=stake_poly_usd,
        stake_sx_usd=stake_sx_usd,
        expected_profit_usd=expected_profit_usd,
    )


def evaluate_arb_model(
    match_key: str,
    p_poly: float,
    poly_size_shares: float,
    o_sx: float,
    sx_size_usd: float,
    *,
    poly_fee_rate: float = 0.05,
    sx_win_fee: float = 0.01,
    min_net_margin: float = 0.02,
    max_cap_usd: float = 500.0,
) -> ArbEvaluation:
    """Pydantic-wrapped evaluation helper for logging, testing, and diagnostics."""
    res = evaluate_arb_fast(
        p_poly=p_poly,
        poly_size_shares=poly_size_shares,
        o_sx=o_sx,
        sx_size_usd=sx_size_usd,
        poly_fee_rate=poly_fee_rate,
        sx_win_fee=sx_win_fee,
        min_net_margin=min_net_margin,
        max_cap_usd=max_cap_usd,
    )
    return ArbEvaluation(
        match_key=match_key,
        is_arb=res.is_arb,
        poly_ask=p_poly,
        poly_size_shares=poly_size_shares,
        poly_fee=res.poly_fee,
        c_poly=res.c_poly,
        sx_odds=o_sx,
        sx_size_usd=sx_size_usd,
        sx_eff_odds=res.sx_eff_odds,
        c_sx=res.c_sx,
        p_total=res.p_total,
        net_margin=res.net_margin,
        net_roi=res.net_roi,
        max_exec_usd=res.max_exec_usd,
        stake_poly_usd=res.stake_poly_usd,
        stake_sx_usd=res.stake_sx_usd,
        expected_profit_usd=res.expected_profit_usd,
    )
