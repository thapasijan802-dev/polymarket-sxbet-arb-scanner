from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from active_bets import compute_hedge_and_payoff, ensure_history_tables, fetch_sqlite_trades
from config import Settings
from executor import ArbExecutor
from matcher import deterministic_verify_pair, validate_matched_pair_fast
from math_engine import ArbMathResult
from models import ExecutionRecord, MatchedPair
from venues.polymarket import PolymarketMarket
from venues.sxbet import SXBetMarket


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        gemini_api_key="",
        dry_run=False,
        live_trading_enabled=True,
        prematch_cutoff_sec=120.0,
        max_stake_per_leg_usd=5.0,
        sqlite_db_path=tmp_path / "arb.db",
        matched_pairs_json_path=tmp_path / "pairs.json",
        arbs_csv_path=tmp_path / "arbs.csv",
        trades_csv_path=tmp_path / "trades.csv",
    )


def _esports_pair(kickoff_offset: float = 3600.0, period_scope: str = "FULL_INCL_OT") -> MatchedPair:
    now = time.time()
    return MatchedPair(
        match_key="tok_nip:0xsx_nip:2",
        sport="esports",
        league="CS2",
        event_title="NIP vs Natus Vincere",
        kickoff_ts=now + kickoff_offset,
        poly_event_id="ev-nip",
        poly_market_id="pm-nip",
        poly_question="Counter-Strike: NIP vs Natus Vincere (BO3)",
        poly_outcome="NIP",
        poly_token_id="tok_nip",
        poly_sports_market_type="moneyline",
        sx_event_id="sx-ev-nip",
        sx_market_hash="0xsx_nip",
        sx_market_type=52,
        sx_outcome_one="NIP",
        sx_outcome_two="Natus Vincere",
        sx_side=2,
        sx_target_outcome_name="Natus Vincere",
        settlement_rule="full_match_incl_ot",
        confidence=0.99,
        matched_at_ts=now,
        market_family="MONEYLINE_2WAY",
        period_scope=period_scope,
    )


def test_esports_series_vs_map2_hard_rejected() -> None:
    now = time.time() + 7200.0
    poly_series = PolymarketMarket(
        event_id="ev-1",
        event_title="100 Thieves vs PVISION",
        event_slug="cs2-100t-pvision",
        sport_tags=["esports", "cs2"],
        market_id="pm-1",
        condition_id="0x1",
        question="Counter-Strike: 100 Thieves vs PVISION (BO3)",
        group_item_title="Moneyline",
        outcomes=["100 Thieves", "PVISION"],
        clob_token_ids=["tok-a", "tok-b"],
        outcome_prices=[0.45, 0.55],
        kickoff_ts=now,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_map2 = SXBetMarket(
        event_id="sx-1",
        market_hash="0xsx1",
        market_type=13372,
        sport_label="Esports",
        league_label="CS2",
        team_one_name="100 Thieves",
        team_two_name="PVISION",
        outcome_one_name="100 Thieves",
        outcome_two_name="PVISION",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now,
        group1="Map 2",
    )
    verdict, pair, _, reason = deterministic_verify_pair(poly_series, sx_map2, "esports")
    assert verdict == "REJECTED"
    assert pair is None
    assert "mismatch" in reason.lower() or "scope" in reason.lower()

    bad_pair = _esports_pair(kickoff_offset=3600.0, period_scope="FULL_INCL_OT").model_copy(
        update={"sx_market_type": 13372}
    )
    ok_fast, fast_reason = validate_matched_pair_fast(bad_pair)
    assert not ok_fast
    assert "mismatch" in fast_reason.lower() or "scope" in fast_reason.lower()


def test_prematch_cutoff_blocks_near_start_and_inplay(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ex = ArbExecutor(settings)
    near_pair = _esports_pair(kickoff_offset=60.0)
    ok, reason = ex.verify_pair_invariant_before_trade(near_pair, p_poly=0.45, o_sx=1.95)
    assert not ok
    assert reason == "SKIP_INPLAY_OR_NEAR_START"


def test_event_exposure_lock_blocks_repeat_firing(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ex = ArbExecutor(settings)
    pair = _esports_pair(kickoff_offset=3600.0)

    async def _run() -> None:
        ok1, _ = await ex.check_and_acquire_event_lock(pair, 2.25, "t1", mode="LIVE")
        assert ok1
        ok2, reason2 = await ex.check_and_acquire_event_lock(pair, 2.16, "t2", mode="LIVE")
        assert not ok2
        assert "SKIP_ALREADY_EXPOSED" in reason2

    asyncio.run(_run())


def test_leg1_fill_leg2_failure_trips_and_persists_kill_switch(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ex = ArbExecutor(settings)
    pair = _esports_pair(kickoff_offset=3600.0)
    res = ArbMathResult(
        is_arb=True,
        poly_fee=0.01,
        c_poly=0.46,
        sx_eff_odds=1.95,
        c_sx=0.51,
        p_total=0.97,
        net_margin=0.03,
        net_roi=0.0309,
        max_exec_usd=2.5,
        stake_poly_usd=1.15,
        stake_sx_usd=1.35,
        expected_profit_usd=0.08,
    )
    async def _sx_fill(_p: object, _o: float, stake: float) -> dict[str, object]:
        return {"filled": True, "order_hash": "0xsx-1", "fill_odds": 1.95, "stake_usd": stake}

    ex._submit_sx_fok = AsyncMock(side_effect=_sx_fill)
    ex._submit_poly_fok = AsyncMock(side_effect=RuntimeError("Polymarket timeout"))
    ex._recover_or_bailout_leg2 = AsyncMock(return_value=("UNHEDGED_CRITICAL", {}, {}, "Leg2 failed"))

    async def _run() -> None:
        rec = await ex.execute_fok_pair(pair, res)
        assert rec["status"] == "UNHEDGED_CRITICAL"
        assert ex.kill_switch_engaged is True

    asyncio.run(_run())


def test_trade_history_persists_in_sqlite(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ensure_history_tables(settings.sqlite_db_path)
    ex = ArbExecutor(settings)
    rec = ExecutionRecord(
        trade_id="tr-persist-1",
        mode="LIVE",
        match_key="mk-1",
        event_name="NIP vs Natus Vincere",
        status="BOTH_FILLED",
        trigger_ts_ms=int(time.time() * 1000),
        poly_usd_spent=1.00,
        sx_stake_usd=2.16,
    )
    asyncio.run(ex.persist_record(rec))
    rows = fetch_sqlite_trades(settings.sqlite_db_path, mode="live", limit=50)
    assert len(rows) == 1
    assert rows[0]["trade_id"] == "tr-persist-1"


def test_active_bets_hedge_integrity_and_payoff() -> None:
    hedged = compute_hedge_and_payoff(
        {"entry_cost_usdc": 1.0, "current_size": 2.5, "period_scope": "FULL_MATCH"},
        {"stake_usd": 1.3, "potential_payout_usd": 2.5, "period_scope": "FULL_MATCH"},
    )
    assert hedged["hedge_badge"] == "HEDGED ARB"
    assert hedged["total_risked_usd"] == 2.30

    mismatch = compute_hedge_and_payoff(
        {"entry_cost_usdc": 1.0, "current_size": 2.5, "period_scope": "FULL_MATCH"},
        {"stake_usd": 1.3, "potential_payout_usd": 2.5, "period_scope": "MAP_2"},
    )
    assert mismatch["hedge_badge"] == "SCOPE MISMATCH"
    assert "mismatch" in mismatch["warning"].lower()
