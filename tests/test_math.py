"""Unit tests for fee-adjusted arbitrage math, stake splitting, SX conversion, and edge cases."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math_engine import (
    compute_poly_effective_cost,
    compute_sx_effective_cost,
    evaluate_arb_fast,
    evaluate_arb_model,
    sx_maker_level_to_taker,
)


def test_polymarket_fee_formula() -> None:
    fee, c_poly = compute_poly_effective_cost(0.40, 0.05)
    # 0.05 * 0.40 * 0.60 = 0.012
    assert fee == pytest.approx(0.012, rel=1e-9)
    assert c_poly == pytest.approx(0.412, rel=1e-9)


def test_sx_bet_win_fee_formula() -> None:
    o_eff, c_sx = compute_sx_effective_cost(2.00, 0.01)
    # 1 + 0.99 * (2.00 - 1) = 1.99
    assert o_eff == pytest.approx(1.99, rel=1e-9)
    assert c_sx == pytest.approx(1.0 / 1.99, rel=1e-9)


def test_arb_detected_and_equal_payout_across_both_legs() -> None:
    # Poly ask 0.40 -> c_poly = 0.412
    # SX odds 1.90 -> O_eff = 1 + 0.99 * 0.90 = 1.891 -> c_sx = 0.5288207
    # P_total = 0.9408207 < 0.995 -> ARB!
    res = evaluate_arb_fast(
        p_poly=0.40,
        poly_size_shares=1000.0,
        o_sx=1.90,
        sx_size_usd=1000.0,
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        max_cap_usd=500.0,
    )
    assert res.is_arb is True
    assert res.max_exec_usd == pytest.approx(500.0, rel=1e-9)
    assert res.stake_poly_usd + res.stake_sx_usd == pytest.approx(500.0, rel=1e-9)

    # Payout if Poly wins: shares bought = stake_poly_usd / c_poly
    poly_payout = res.stake_poly_usd / res.c_poly
    # Payout if SX wins (net of 1% profit fee): stake_sx_usd * sx_eff_odds
    sx_payout = res.stake_sx_usd * res.sx_eff_odds
    assert poly_payout == pytest.approx(sx_payout, rel=1e-9)
    assert poly_payout - 500.0 == pytest.approx(res.expected_profit_usd, rel=1e-9)
    assert res.expected_profit_usd > 0.0


def test_fee_kills_apparent_naive_arb() -> None:
    # Naive sum: 0.48 + 1/1.96 = 0.48 + 0.510204 = 0.9902 < 1.00
    # After 5% poly fee: 0.48 + 0.05*0.48*0.52 = 0.49248
    # After 1% sx win fee: 1 + 0.99*0.96 = 1.9504 -> c_sx = 0.512715
    # P_total = 1.005195 > 0.995 -> NOT an arb!
    res = evaluate_arb_fast(
        p_poly=0.48,
        poly_size_shares=500.0,
        o_sx=1.96,
        sx_size_usd=500.0,
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        max_cap_usd=500.0,
    )
    assert res.is_arb is False
    assert res.p_total > 1.0


def test_min_net_margin_threshold_enforced() -> None:
    # Construct P_total between 0.995 and 1.000 -> must NOT trigger at min_net_margin=0.005
    res = evaluate_arb_fast(
        p_poly=0.45,
        poly_size_shares=500.0,
        o_sx=1.88,  # O_eff = 1.8712 -> c_sx = 0.534416; c_poly = 0.45 + 0.012375 = 0.462375; sum = 0.99679
        sx_size_usd=500.0,
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        max_cap_usd=500.0,
    )
    assert 0.995 < res.p_total < 1.0
    assert res.is_arb is False


def test_liquidity_depth_caps_polymarket_thin_leg() -> None:
    # Only 20 shares available on Polymarket at 0.40 -> max_exec_usd = 20 * P_total
    res = evaluate_arb_fast(
        p_poly=0.40,
        poly_size_shares=20.0,
        o_sx=1.95,
        sx_size_usd=5000.0,
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        max_cap_usd=500.0,
    )
    assert res.is_arb is True
    assert res.max_exec_usd == pytest.approx(20.0 * res.p_total, rel=1e-9)
    # Polymarket shares purchased must equal exactly 20.0
    assert (res.stake_poly_usd / res.c_poly) == pytest.approx(20.0, rel=1e-9)


def test_liquidity_depth_caps_sx_thin_leg() -> None:
    # Only $30 taker stake available on SX Bet
    res = evaluate_arb_fast(
        p_poly=0.40,
        poly_size_shares=5000.0,
        o_sx=1.95,
        sx_size_usd=30.0,
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        max_cap_usd=500.0,
    )
    assert res.is_arb is True
    assert res.stake_sx_usd == pytest.approx(30.0, rel=1e-9)
    assert res.max_exec_usd < 500.0


def test_sx_maker_level_to_taker_conversion() -> None:
    # Maker offers 20 USDC at p_maker = 0.20 (20 * 1e18)
    # Taker gets p_taker = 0.80 -> decimal odds 1.25, max taker stake = 20 * (0.80 / 0.20) = 80 USDC
    converted = sx_maker_level_to_taker("20000000000000000000", "20000000")
    assert converted is not None
    odds, taker_stake = converted
    assert odds == pytest.approx(1.25, rel=1e-9)
    assert taker_stake == pytest.approx(80.0, rel=1e-9)


def test_invalid_inputs_return_non_arb() -> None:
    for p, sz_p, o, sz_s in [
        (0.0, 100.0, 2.0, 100.0),
        (1.0, 100.0, 2.0, 100.0),
        (0.5, 0.0, 2.0, 100.0),
        (0.5, 100.0, 1.0, 100.0),
        (0.5, 100.0, 2.0, 0.0),
    ]:
        res = evaluate_arb_fast(p, sz_p, o, sz_s)
        assert res.is_arb is False
        assert res.max_exec_usd == 0.0


def test_evaluate_arb_model_wrapper() -> None:
    ev = evaluate_arb_model("tok1:0xhash:2", 0.40, 100.0, 1.90, 100.0)
    assert ev.match_key == "tok1:0xhash:2"
    assert ev.is_arb is True
    assert ev.net_roi > 0.0
