"""Pure, allocation-free fee-adjusted arbitrage math and proportional stake allocator.

All hot-path functions operate on primitive floats without Pydantic overhead so
`evaluate_arb_fast` can run in microseconds per WebSocket tick.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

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


BETDEX_PROFIT_COMMISSION = 0.01
LIMITLESS_FALLBACK_FEE_RATE = 0.05  # Polymarket sports-equivalent curve (Limitless mirrors Poly sports books)


def back_decimal_cost(odds: float, profit_commission: float) -> float:
    """Cost per $1 payout when BACKING at decimal ``odds`` with commission charged on net winning profit.

    Stake s wins s * (1 + (1 - c) * (odds - 1)); cost per $1 = 1 / (1 + (1 - c) * (odds - 1)).
    Identical in form to ``compute_sx_effective_cost`` (SX Bet also charges on winning profit).
    """
    if odds <= 1.0:
        raise ValueError(f"odds must be > 1.0, got {odds}")
    if not (0.0 <= profit_commission < 1.0):
        raise ValueError(f"commission must be in [0, 1), got {profit_commission}")
    return 1.0 / (1.0 + (1.0 - profit_commission) * (odds - 1.0))


def lay_decimal_cost(odds: float, profit_commission: float) -> float:
    """Cost per $1 payout when LAYING an outcome at decimal ``odds`` (i.e. buying "outcome does NOT happen").

    Laying backer stake b risks liability L = b * (odds - 1). If the outcome fails we keep L and win b,
    less commission on that profit: payout = L + b * (1 - c). Cost per $1 = L / payout
    = (odds - 1) / ((odds - 1) + (1 - c)).
    """
    if odds <= 1.0:
        raise ValueError(f"odds must be > 1.0, got {odds}")
    if not (0.0 <= profit_commission < 1.0):
        raise ValueError(f"commission must be in [0, 1), got {profit_commission}")
    return (odds - 1.0) / ((odds - 1.0) + (1.0 - profit_commission))


def betdex_back_cost(odds: float, commission: float = BETDEX_PROFIT_COMMISSION) -> float:
    """BetDEX BACK (``For``) cost per $1 payout: resting ``Against`` liquidity at ``odds``, 1% profit commission."""
    return back_decimal_cost(odds, commission)


def betdex_lay_cost(odds: float, commission: float = BETDEX_PROFIT_COMMISSION) -> float:
    """BetDEX LAY (``Against``) cost per $1 payout: resting ``For`` liquidity at ``odds``, 1% profit commission."""
    return lay_decimal_cost(odds, commission)


def limitless_cost(price: float, fee_rate: float = LIMITLESS_FALLBACK_FEE_RATE, *, fee_bps: float | None = None) -> float:
    """Limitless taker cost per $1 payout for a share bought at ``price`` in ``(0, 1)``.

    With a venue-reported ``fee_bps`` (``effectiveFeeBps`` from ``/orders/estimate-fees``) the fee is charged on
    notional: ``price * (1 + bps / 1e4)``. Without it we use a conservative price curve
    ``price + fee_rate * price * (1 - price)`` (1.5x Polymarket's sports taker rate) — never 0%.
    """
    if not (0.0 < price < 1.0):
        raise ValueError(f"price must be strictly in (0, 1), got {price}")
    if fee_bps is not None:
        return price * (1.0 + max(0.0, fee_bps) / 1e4)
    return price + max(0.0, fee_rate) * price * (1.0 - price)


LIMITLESS_LEGACY_FEE_BPS = 300.0  # official SDK signs feeRateBps=300 on non-collateral (legacy) venues: upper bound


def limitless_cost_for_module(
    price: float,
    fee_module_type: str | None,
    *,
    curve_rate: float = LIMITLESS_FALLBACK_FEE_RATE,
    fee_bps: float | None = None,
) -> tuple[float, str]:
    """Return ``(cost_per_$1_payout, fee_model)`` priced from the market's PUBLIC ``venue.feeModuleType``.

    - exact venue ``effectiveFeeBps`` (authenticated ``/orders/estimate-fees``) when available;
    - ``COLLATERAL`` (USDC fee module, price-curve fee): ``price + curve_rate * price * (1 - price)``;
    - legacy / missing module: flat ``LIMITLESS_LEGACY_FEE_BPS`` of notional.
    The curve coefficient and legacy rate are conservative assumptions until the authenticated fee is available;
    the returned ``fee_model`` label says which one priced the quote. Never 0%.
    """
    if not (0.0 < price < 1.0):
        raise ValueError(f"price must be strictly in (0, 1), got {price}")
    if fee_bps is not None:
        return price * (1.0 + max(0.0, fee_bps) / 1e4), "venue_effectiveFeeBps"
    if str(fee_module_type or "").upper() == "COLLATERAL":
        return limitless_cost(price, curve_rate), "collateral_curve_assumed"
    return price * (1.0 + LIMITLESS_LEGACY_FEE_BPS / 1e4), "legacy_flat_300bps_assumed"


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


# ---------------------------------------------------------------------------
# Equal-payout, profit-maximizing stake solver under a hard combined-stake cap
# ---------------------------------------------------------------------------

HARD_MAX_TOTAL_TRADE_USD = 5.00
SKIP_SIZE_INFEASIBLE = "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP"


@dataclass(slots=True, frozen=True)
class OptimalStakePlan:
    """Result of :func:`compute_optimal_arb_stakes` (stakes are cent-rounded when feasible)."""

    feasible: bool
    reason: str
    c_poly: float
    c_sx: float
    c_total: float
    p_min: float
    p_max: float
    payout_target: float
    stake_poly_usd: float
    stake_sx_usd: float
    total_stake_usd: float
    payout_if_poly_wins: float
    payout_if_sx_wins: float
    profit_if_poly_wins: float
    profit_if_sx_wins: float
    guaranteed_profit_usd: float
    payout_imbalance: float


def _infeasible(reason: str, c_poly: float, c_sx: float, p_min: float = 0.0, p_max: float = 0.0) -> OptimalStakePlan:
    return OptimalStakePlan(
        feasible=False,
        reason=reason,
        c_poly=c_poly,
        c_sx=c_sx,
        c_total=c_poly + c_sx,
        p_min=p_min,
        p_max=p_max,
        payout_target=0.0,
        stake_poly_usd=0.0,
        stake_sx_usd=0.0,
        total_stake_usd=0.0,
        payout_if_poly_wins=0.0,
        payout_if_sx_wins=0.0,
        profit_if_poly_wins=0.0,
        profit_if_sx_wins=0.0,
        guaranteed_profit_usd=0.0,
        payout_imbalance=0.0,
    )


def _round_stake_pair(raw_p: float, raw_s: float, cap: float) -> list[tuple[float, float]]:
    """Candidate cent roundings (nearest first, then floor) that never exceed ``cap`` combined."""
    out: list[tuple[float, float]] = []
    near_p = round(raw_p + 1e-9, 2)
    near_s = round(raw_s + 1e-9, 2)
    while near_p + near_s > cap + 1e-9:
        if near_p >= near_s:
            near_p = round(near_p - 0.01, 2)
        else:
            near_s = round(near_s - 0.01, 2)
    out.append((near_p, near_s))
    floor_p = math.floor(raw_p * 100.0 + 1e-9) / 100.0
    floor_s = math.floor(raw_s * 100.0 + 1e-9) / 100.0
    if (floor_p, floor_s) not in out:
        out.append((floor_p, floor_s))
    return out


def compute_optimal_arb_stakes(
    *,
    c_poly: float,
    c_sx: float,
    min_leg_stake_usd: float = 1.00,
    max_total_trade_usd: float = HARD_MAX_TOTAL_TRADE_USD,
    hard_cap_usd: float = HARD_MAX_TOTAL_TRADE_USD,
    min_net_margin: float = 0.005,
    max_net_margin: float = 0.08,
    avail_poly_usd: float | None = None,
    avail_sx_usd: float | None = None,
    poly_depth_payout: float | None = None,
    sx_depth_payout: float | None = None,
    poly_min_payout_shares: float = 0.0,
    balance_fee_buffer: float = 0.02,
    min_profit_usd: float = 0.01,
    max_payout_imbalance: float = 0.02,
) -> OptimalStakePlan:
    """Solve balanced (equal-payout) arbitrage stakes that maximize guaranteed dollar profit.

    ``c_poly`` / ``c_sx`` are fee-adjusted costs per $1 of guaranteed payout on each venue.
    For payout ``P``: ``S_p = P*c_poly``, ``S_s = P*c_sx`` and profit ``= P*(1 - C)``. Profit is
    linear in ``P`` so the optimum is ``P* = P_max``, bounded by the hard combined cap (never
    above $5.00), wallet balances (minus fee buffer) and top-of-book depth on both venues.
    Never forces an unbalanced hedge: returns ``SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP`` instead.
    """
    if not (c_poly > 0.0 and c_sx > 0.0) or not (math.isfinite(c_poly) and math.isfinite(c_sx)):
        return _infeasible(f"{SKIP_SIZE_INFEASIBLE}: invalid effective costs (c_poly={c_poly}, c_sx={c_sx})", c_poly, c_sx)

    cap = min(float(max_total_trade_usd), float(hard_cap_usd))
    if cap <= 0.0:
        return _infeasible(f"{SKIP_SIZE_INFEASIBLE}: non-positive total cap", c_poly, c_sx)
    min_leg = max(1.00, float(min_leg_stake_usd))

    c_total = c_poly + c_sx
    if c_total > (1.0 - min_net_margin) + 1e-12:
        return _infeasible(
            f"SKIP_MARGIN_BELOW_MIN: C={c_total:.5f} > {1.0 - min_net_margin:.5f} (net {(1.0 - c_total) * 100:.2f}%)",
            c_poly,
            c_sx,
        )
    if max_net_margin > 0.0 and c_total < (1.0 - max_net_margin) - 1e-12:
        return _infeasible(
            f"QUARANTINE_SUSPICIOUS_MARGIN: C={c_total:.5f} < {1.0 - max_net_margin:.5f} (net {(1.0 - c_total) * 100:.2f}%)",
            c_poly,
            c_sx,
        )

    p_min = max(min_leg / c_poly, min_leg / c_sx, max(0.0, poly_min_payout_shares))
    buf = max(0.0, min(0.5, balance_fee_buffer))
    # Per-leg USD ceilings from wallets & depth (rounded stakes may never exceed these)
    poly_leg_ceiling = math.inf
    sx_leg_ceiling = math.inf
    if avail_poly_usd is not None:
        poly_leg_ceiling = min(poly_leg_ceiling, max(0.0, avail_poly_usd) * (1.0 - buf))
    if avail_sx_usd is not None:
        sx_leg_ceiling = min(sx_leg_ceiling, max(0.0, avail_sx_usd) * (1.0 - buf))
    if poly_depth_payout is not None:
        poly_leg_ceiling = min(poly_leg_ceiling, max(0.0, poly_depth_payout) * c_poly)
    if sx_depth_payout is not None:
        sx_leg_ceiling = min(sx_leg_ceiling, max(0.0, sx_depth_payout) * c_sx)
    p_max = min(cap / c_total, poly_leg_ceiling / c_poly, sx_leg_ceiling / c_sx)

    if p_max + 1e-9 < p_min:
        return _infeasible(
            (
                f"{SKIP_SIZE_INFEASIBLE}: P_max={p_max:.4f} < P_min={p_min:.4f} "
                f"(${min_leg:.2f} min legs need ${p_min * c_total:.2f} total vs cap ${cap:.2f}; "
                f"c_poly={c_poly:.4f}, c_sx={c_sx:.4f})"
            ),
            c_poly,
            c_sx,
            p_min,
            p_max,
        )

    payout = p_max
    for s_p, s_s in _round_stake_pair(payout * c_poly, payout * c_sx, cap):
        total = round(s_p + s_s, 2)
        pay_p = s_p / c_poly
        pay_s = s_s / c_sx
        prof_p = pay_p - total
        prof_s = pay_s - total
        imbalance = abs(pay_p - pay_s) / max(pay_p, pay_s, 1e-9)
        if (
            s_p + 1e-9 >= min_leg
            and s_s + 1e-9 >= min_leg
            and s_p <= poly_leg_ceiling + 1e-9
            and s_s <= sx_leg_ceiling + 1e-9
            and total <= cap + 1e-9
            and total <= cap + 1e-9  # cap <= hard_cap_usd ($5 on every live path)
            and prof_p >= min_profit_usd - 1e-9
            and prof_s >= min_profit_usd - 1e-9
            and imbalance <= max_payout_imbalance + 1e-9
        ):
            return OptimalStakePlan(
                feasible=True,
                reason="OK",
                c_poly=c_poly,
                c_sx=c_sx,
                c_total=c_total,
                p_min=p_min,
                p_max=p_max,
                payout_target=payout,
                stake_poly_usd=s_p,
                stake_sx_usd=s_s,
                total_stake_usd=total,
                payout_if_poly_wins=pay_p,
                payout_if_sx_wins=pay_s,
                profit_if_poly_wins=prof_p,
                profit_if_sx_wins=prof_s,
                guaranteed_profit_usd=min(prof_p, prof_s),
                payout_imbalance=imbalance,
            )

    return _infeasible(
        (
            f"{SKIP_SIZE_INFEASIBLE}: rounded stakes fail post-rounding assertions "
            f"(legs>=${min_leg:.2f}, total<=${cap:.2f}, profit>=${min_profit_usd:.2f} on both outcomes, "
            f"imbalance<={max_payout_imbalance * 100:.1f}%) at P={payout:.4f}"
        ),
        c_poly,
        c_sx,
        p_min,
        p_max,
    )
