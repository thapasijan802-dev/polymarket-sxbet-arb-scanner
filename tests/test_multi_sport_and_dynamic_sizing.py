"""Multi-sport allowlist parity, single-shot exposure locks, atomic kill switch and $1-$5 dynamic sizing."""

from __future__ import annotations

import asyncio
import itertools
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import matcher
from config import HARD_MAX_TOTAL_TRADE_USD, Settings, _resolve_min_leg_stake, _resolve_total_trade_cap
from executor import ArbExecutor, size_micro_bankroll_trade
from math_engine import compute_optimal_arb_stakes, evaluate_arb_fast
from matcher import (
    SX_TYPE_ALLOWLIST,
    classify_poly_settlement,
    classify_sx_settlement,
    deterministic_verify_pair,
    validate_matched_pair_fast,
    verify_settlement_parity,
)
from models import MatchedPair
from venues.polymarket import PolymarketMarket
from venues.sxbet import SXBetMarket

KICK = 2_000_000_000.0


# ---------------------------------------------------------------------------
# Fixture builders (venue-native shapes as observed live on 2026-12-01)
# ---------------------------------------------------------------------------


def _poly(
    *,
    smt: str,
    question: str,
    outcomes: list[str],
    title: str = "Team Alpha vs. Team Beta",
    tags: list[str] | None = None,
    group_item_title: str = "",
    market_id: str = "pm",
) -> PolymarketMarket:
    return PolymarketMarket(
        event_id=f"ev-{market_id}",
        event_title=title,
        event_slug=f"slug-{market_id}",
        sport_tags=tags or ["Basketball", "NBA"],
        market_id=market_id,
        condition_id=f"0xcond-{market_id}",
        question=question,
        group_item_title=group_item_title,
        outcomes=outcomes,
        clob_token_ids=[f"tok-{market_id}-0", f"tok-{market_id}-1"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=KICK,
        neg_risk=False,
        sports_market_type=smt,
    )


def _sx(
    *,
    sx_type: int,
    o1: str,
    o2: str,
    sport_label: str = "Basketball",
    league: str = "NBA",
    t1: str = "Team Alpha",
    t2: str = "Team Beta",
    line: float | None = None,
    market_hash: str = "0xsx",
) -> SXBetMarket:
    return SXBetMarket(
        event_id=f"sxev-{market_hash}",
        market_hash=market_hash,
        market_type=sx_type,
        sport_label=sport_label,
        league_label=league,
        team_one_name=t1,
        team_two_name=t2,
        outcome_one_name=o1,
        outcome_two_name=o2,
        outcome_void_name="NO_CONTEST",
        line=line,
        kickoff_ts=KICK,
    )


def _pair(
    *,
    sport: str,
    smt: str,
    sx_type: int,
    poly_question: str = "Team Alpha vs. Team Beta",
    poly_outcome: str = "Team Alpha",
    o1: str = "Team Alpha",
    o2: str = "Team Beta",
    sx_side: int = 2,
    sx_line: float | None = None,
    kickoff_ts: float | None = None,
    key: str = "k",
    group_item_title: str = "",
) -> MatchedPair:
    now = time.time()
    return MatchedPair(
        match_key=f"tok-{key}:0x{key}:{sx_side}",
        sport=sport,
        league="L",
        event_title="Team Alpha vs Team Beta",
        kickoff_ts=kickoff_ts if kickoff_ts is not None else now + 6 * 3600.0,
        poly_event_id=f"ev-{key}",
        poly_market_id=f"pm-{key}",
        poly_condition_id=f"0xcond-{key}",
        poly_question=poly_question,
        poly_outcome=poly_outcome,
        poly_token_id=f"tok-{key}",
        poly_sports_market_type=smt,
        poly_group_item_title=group_item_title,
        sx_event_id=f"sxev-{key}",
        sx_market_hash=f"0x{key}",
        sx_market_type=sx_type,
        sx_outcome_one=o1,
        sx_outcome_two=o2,
        sx_side=sx_side,  # type: ignore[arg-type]
        sx_target_outcome_name=o1 if sx_side == 1 else o2,
        sx_line=sx_line,
        settlement_rule="test",
        confidence=0.99,
        matched_at_ts=now,
    )


def _settings(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = dict(
        dry_run=True,
        min_net_margin=0.005,
        max_net_margin=0.08,
        max_total_trade_usd=5.00,
        max_total_stake_usd=5.00,
        min_leg_stake_usd=1.00,
        min_stake_per_leg_usd=1.00,
        max_stake_per_leg_usd=5.00,
        enable_spreads=True,
        sqlite_db_path=tmp_path / "arb.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
        matched_pairs_json_path=tmp_path / "pairs.json",
    )
    base.update(kw)
    return Settings(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Valid matches across sports (end-to-end deterministic matcher + allowlist stamp)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sport,poly_kw,sx_kw,expect",
    [
        (
            "tennis",
            dict(smt="moneyline", question="Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"], tags=["Tennis", "ATP"]),
            dict(sx_type=52, o1="Team Alpha", o2="Team Beta", sport_label="Tennis", league="ATP"),
            ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER"),
        ),
        (
            "basketball",
            dict(smt="moneyline", question="Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"]),
            dict(sx_type=226, o1="Team Alpha", o2="Team Beta"),
            ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER"),
        ),
        (
            "basketball",
            dict(smt="spreads", question="Spread: Team Alpha (-4.5)", outcomes=["Team Alpha", "Team Beta"]),
            dict(sx_type=342, o1="Team Alpha -4.5", o2="Team Beta +4.5", line=-4.5),
            ("SPREAD_HALF", "FULL_INCL_OT", "HANDICAP_POINTS"),
        ),
        (
            "basketball",
            dict(smt="totals", question="Team Alpha vs. Team Beta: O/U 221.5", outcomes=["Over", "Under"]),
            dict(sx_type=28, o1="Over 221.5", o2="Under 221.5", line=221.5),
            ("TOTAL_HALF", "FULL_INCL_OT", "TOTAL_POINTS"),
        ),
        (
            "soccer",
            dict(smt="totals", question="Team Alpha vs. Team Beta: O/U 2.5", outcomes=["Over", "Under"], tags=["Soccer", "EPL"]),
            dict(sx_type=2, o1="Over 2.5", o2="Under 2.5", sport_label="Soccer", league="EPL", line=2.5),
            ("TOTAL_HALF", "REGULATION", "TOTAL_GOALS"),
        ),
        (
            "soccer",
            dict(smt="spreads", question="Spread: Team Alpha (-0.5)", outcomes=["Team Alpha", "Team Beta"], tags=["Soccer", "EPL"]),
            dict(sx_type=3, o1="Team Alpha -0.5", o2="Team Beta +0.5", sport_label="Soccer", league="EPL", line=-0.5),
            ("SPREAD_HALF", "REGULATION", "HANDICAP_GOALS"),
        ),
        (
            "volleyball",
            dict(smt="moneyline", question="Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"], tags=["Volleyball"]),
            dict(sx_type=52, o1="Team Alpha", o2="Team Beta", sport_label="Volleyball", league="Superliga"),
            ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER"),
        ),
        (
            "hockey",
            dict(smt="moneyline", question="Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"], tags=["Hockey", "NHL"]),
            dict(sx_type=226, o1="Team Alpha", o2="Team Beta", sport_label="Hockey", league="NHL"),
            ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER"),
        ),
        (
            "mma",
            dict(smt="moneyline", question="UFC: Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"], tags=["UFC"]),
            dict(sx_type=52, o1="Team Alpha", o2="Team Beta", sport_label="Mixed Martial Arts", league="UFC"),
            ("MONEYLINE_2WAY", "FULL_INCL_OT", "WINNER"),
        ),
    ],
)
def test_valid_multi_sport_matches(sport: str, poly_kw: dict, sx_kw: dict, expect: tuple[str, str, str]) -> None:
    poly = _poly(**poly_kw)
    sx = _sx(**sx_kw)
    verdict, pair, _, reason = deterministic_verify_pair(poly, sx, sport, allow_spreads=True)
    assert verdict == "MATCHED" and pair is not None, reason
    assert (pair.market_family, pair.period_scope, pair.settlement_rule_code) == expect
    ok, why, key = verify_settlement_parity(pair)
    assert ok, why
    assert key[:3] == expect
    ok_fast, fast_reason = validate_matched_pair_fast(pair, allow_spreads=True)
    assert ok_fast, fast_reason


def test_soccer_btts_matches_only_once_sx_type_is_allowlisted(monkeypatch: pytest.MonkeyPatch) -> None:
    """No SX BTTS type was observed live -> rejected today; matches the moment an operator allowlists it."""
    pair = _pair(
        sport="soccer",
        smt="both_teams_to_score",
        sx_type=9999,
        poly_question="Team Alpha vs. Team Beta: Both Teams to Score",
        poly_outcome="Yes",
        o1="Both Teams To Score - Yes",
        o2="Both Teams To Score - No",
    )
    ok, why, _ = verify_settlement_parity(pair)
    assert not ok and "not allowlisted" in why

    soccer = dict(SX_TYPE_ALLOWLIST["soccer"])
    soccer[9999] = ("BTTS", "REGULATION", "BTTS", "test")
    monkeypatch.setitem(SX_TYPE_ALLOWLIST, "soccer", soccer)
    ok2, why2, key2 = verify_settlement_parity(pair)
    assert ok2, why2
    assert key2 == ("BTTS", "REGULATION", "BTTS", "NONE")
    ok_fast, fast_reason = validate_matched_pair_fast(pair)
    assert ok_fast, fast_reason


# ---------------------------------------------------------------------------
# 2. Hard rejections
# ---------------------------------------------------------------------------


def test_soccer_three_way_win_vs_draw_no_bet_rejected() -> None:
    poly = _poly(
        smt="moneyline",
        question="Will Team Alpha win on 2033-05-18?",
        outcomes=["Yes", "No"],
        group_item_title="Team Alpha",
        tags=["Soccer", "EPL"],
    )
    sx_dnb = _sx(sx_type=52, o1="Team Alpha", o2="Team Beta", sport_label="Soccer", league="EPL")
    verdict, pair, _, _ = deterministic_verify_pair(poly, sx_dnb, "soccer")
    assert verdict == "REJECTED" and pair is None
    assert classify_sx_settlement("soccer", 52) == ("UNKNOWN", "UNKNOWN", "UNKNOWN")

    p = _pair(sport="soccer", smt="moneyline", sx_type=52, poly_question="Will Team Alpha win on 2033-05-18?", poly_outcome="Yes")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "not allowlisted" in why


def test_soccer_three_way_win_vs_to_advance_rejected() -> None:
    win_leg = classify_poly_settlement("soccer", "moneyline", "Will Team Alpha win on 2033-05-18?", outcomes=["Yes", "No"])
    advance = classify_sx_settlement("soccer", 88)
    assert win_leg == ("BINARY_1X2_LEG", "REGULATION", "WIN_3WAY_LEG")
    assert advance == ("TO_ADVANCE", "FULL_INCL_OT", "ADVANCE")
    p = _pair(sport="soccer", smt="moneyline", sx_type=88, poly_question="Will Team Alpha win on 2033-05-18?", poly_outcome="Yes")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "market_family mismatch" in why


@pytest.mark.parametrize(
    "sx_type,smt,question,line,o1,o2",
    [
        (28, "totals", "Team Alpha vs. Team Beta: O/U 220.0", 220.0, "Over 220.0", "Under 220.0"),
        (342, "spreads", "Spread: Team Alpha (-3.0)", -3.0, "Team Alpha -3.0", "Team Beta +3.0"),
        (342, "spreads", "Spread: Team Alpha (-0.25)", -0.25, "Team Alpha -0.25", "Team Beta +0.25"),
        (28, "totals", "Team Alpha vs. Team Beta: O/U 220.75", 220.75, "Over 220.75", "Under 220.75"),
    ],
)
def test_integer_and_quarter_lines_rejected(sx_type: int, smt: str, question: str, line: float, o1: str, o2: str) -> None:
    p = _pair(sport="basketball", smt=smt, sx_type=sx_type, poly_question=question, poly_outcome="Over" if "Over" in o1 else "Team Alpha", o1=o1, o2=o2, sx_line=line)
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "line" in why.lower()
    ok_fast, _ = validate_matched_pair_fast(p, allow_spreads=True)
    assert not ok_fast


@pytest.mark.parametrize("sport", ["basketball", "hockey"])
def test_regulation_vs_full_incl_ot_rejected(sport: str) -> None:
    p = _pair(sport=sport, smt="moneyline", sx_type=226, poly_question="Team Alpha vs. Team Beta (Regulation Time)")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "period_scope mismatch" in why
    assert "REGULATION" in why and "FULL_INCL_OT" in why


def test_tennis_set1_vs_full_match_rejected() -> None:
    p = _pair(sport="tennis", smt="moneyline", sx_type=202, o1="Team Alpha (1st Period)", o2="Team Beta (1st Period)")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "period_scope mismatch" in why and "SET_1" in why
    # And Set Spread never pairs with Game Spread
    p2 = _pair(sport="tennis", smt="tennis_set_handicap", sx_type=201, poly_question="Set Handicap: Team Alpha (-1.5) vs Team Beta (+1.5)", o1="Team Alpha -1.5", o2="Team Beta +1.5", sx_line=-1.5)
    ok2, why2, _ = verify_settlement_parity(p2)
    assert not ok2 and "settlement_rule mismatch" in why2


def test_esports_map2_vs_series_rejected() -> None:
    p = _pair(sport="esports", smt="moneyline", sx_type=13372, poly_question="Counter-Strike: Team Alpha vs Team Beta (BO3)")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok and "period_scope mismatch" in why and "MAP_2" in why
    p_ok = _pair(sport="esports", smt="child_moneyline", sx_type=13372, poly_question="Counter-Strike: Team Alpha vs Team Beta - Map 2 Winner")
    ok2, why2, key2 = verify_settlement_parity(p_ok)
    assert ok2, why2
    assert key2[1] == "MAP_2"


def test_unknown_types_never_fall_back_to_moneyline() -> None:
    assert classify_sx_settlement("basketball", 52) == ("UNKNOWN", "UNKNOWN", "UNKNOWN")
    assert classify_sx_settlement("basketball", 63) == ("UNKNOWN", "UNKNOWN", "UNKNOWN")  # 1H ML can tie
    assert classify_sx_settlement("esports", 999_999) == ("UNKNOWN", "UNKNOWN", "UNKNOWN")
    assert classify_poly_settlement("basketball", "", "Team Alpha vs. Team Beta", outcomes=["Team Alpha", "Team Beta"]) == (
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
    )
    assert classify_poly_settlement("soccer", "total_corners", "O/U 9.5 Total Corners", outcomes=["Over", "Under"])[0] == "UNKNOWN"
    assert classify_poly_settlement("basketball", "first_half_moneyline", "1H Moneyline")[0] == "UNKNOWN"


def test_prematch_cutoff_blocks_within_120s_and_missing_kickoff(tmp_path: Path) -> None:
    ex = ArbExecutor(_settings(tmp_path, prematch_cutoff_sec=120.0))
    near = _pair(sport="basketball", smt="moneyline", sx_type=226, kickoff_ts=time.time() + 90.0)
    assert ex.verify_pair_invariant_before_trade(near)[1] == "SKIP_INPLAY_OR_NEAR_START"
    missing = _pair(sport="basketball", smt="moneyline", sx_type=226, kickoff_ts=0.0)
    assert ex.verify_pair_invariant_before_trade(missing)[1] == "SKIP_INPLAY_OR_NEAR_START"
    bad_scope = _pair(sport="esports", smt="moneyline", sx_type=13372)
    ok, why = ex.verify_pair_invariant_before_trade(bad_scope)
    assert not ok and why.startswith("ABORT_INVARIANT_MISMATCH")


# ---------------------------------------------------------------------------
# 3. Single-bet lock (persistent, restart-safe, never timer-expired)
# ---------------------------------------------------------------------------


def test_single_shot_lock_blocks_repeat_after_2h_and_restart(tmp_path: Path) -> None:
    settings = _settings(tmp_path, dedup_lock_sec=3600)
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226, key="nba1")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)
    assert res.is_arb

    async def _run() -> None:
        ex1 = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        first = await ex1.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert first is not None and first.status == "BOTH_FILLED", first and first.notes
        assert first.poly_usd_spent + first.sx_stake_usd <= HARD_MAX_TOTAL_TRADE_USD + 1e-9
        await ex1.close()

        # 2 hours later the 3600s timer lock has expired, but the exposure lock has NOT
        later = time.time() + 7200.0
        with patch("executor.time.time", return_value=later):
            ex2 = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
            dup = await ex2.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
            await ex2.close()
        assert dup is not None and dup.status == "SKIP_ALREADY_EXPOSED", dup and dup.notes

        # Different pick on the same match (total vs moneyline, new hashes) is ALSO blocked (same event)
        other_pick = _pair(
            sport="basketball",
            smt="totals",
            sx_type=28,
            key="nba1tot",
            poly_question="Team Alpha vs. Team Beta: O/U 221.5",
            poly_outcome="Over",
            o1="Over 221.5",
            o2="Under 221.5",
            sx_line=221.5,
            kickoff_ts=pair.kickoff_ts,
        )
        ex3 = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        exposed, why = await ex3.is_event_exposed(other_pick, "DRY_RUN")
        assert exposed and "SKIP_ALREADY_EXPOSED" in why
        # Same SX market hash under a different event title is blocked by the venue-market key
        same_hash = pair.model_copy(update={"event_title": "Gamma vs Delta", "poly_token_id": "tok-x", "poly_condition_id": "0xother"})
        exposed2, why2 = await ex3.is_event_exposed(same_hash, "DRY_RUN")
        assert exposed2 and "sx_market_hash" in why2
        # Same Polymarket condition id is blocked too
        same_cond = pair.model_copy(update={"event_title": "Gamma vs Delta", "sx_market_hash": "0xnew", "poly_token_id": "tok-y"})
        exposed3, why3 = await ex3.is_event_exposed(same_cond, "DRY_RUN")
        assert exposed3 and "poly_condition_id" in why3
        # DRY_RUN locks never block LIVE mode
        exposed_live, _ = await ex3.is_event_exposed(pair, "LIVE")
        assert exposed_live is False
        await ex3.close()

    asyncio.run(_run())


def test_lock_store_failure_fails_closed(tmp_path: Path) -> None:
    bad_dir = tmp_path / "is_a_dir.db"
    bad_dir.mkdir()
    ex = ArbExecutor(_settings(tmp_path, sqlite_db_path=bad_dir))
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226)

    async def _run() -> None:
        ok, why = await ex.check_and_acquire_event_lock(pair, 2.5, "t1", mode="LIVE")
        assert not ok and "fail-closed" in why
        exposed, why2 = await ex.is_event_exposed(pair, "LIVE")
        assert exposed and "fail-closed" in why2

    asyncio.run(_run())


def _live_settings(tmp_path: Path, name: str) -> Settings:
    return _settings(
        tmp_path,
        dry_run=False,
        live_trading_enabled=True,
        preflight_live_enabled=False,
        sqlite_db_path=tmp_path / f"{name}.db",
        trades_csv_path=tmp_path / f"{name}.csv",
    )


def test_leg1_clean_miss_marks_aborted_no_fill_and_allows_retry(tmp_path: Path) -> None:
    settings = _live_settings(tmp_path, "miss")
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226, key="miss")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        sx_calls: list[float] = []

        async def _poly(_p: MatchedPair, _px: float, spend: float) -> dict[str, object]:
            sx_calls.append(spend)
            return {"filled": True, "fill_price": 0.45, "shares_filled": spend / 0.45, "usd_spent": spend}

        with (
            patch.object(ex, "_submit_sx_fok", return_value={"filled": False, "error": "NO_LIQUIDITY", "definitive_miss": True}),
            patch.object(ex, "_submit_poly_fok", side_effect=_poly),
        ):
            rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "LEG1_MISSED_SAFE"
        assert sx_calls == []  # SX rejected -> Polymarket never touched
        assert ex.kill_switch_engaged is False
        exposed, _ = await ex.is_event_exposed(pair, "LIVE")
        assert exposed is False  # ABORTED_NO_FILL never blocks
        ok, _ = await ex.check_and_acquire_event_lock(pair, 2.5, "retry", mode="LIVE")
        assert ok
        await ex.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "leg2_behavior,reason_fragment",
    [
        ("reject", "LEG2_REJECTED_OR_UNFILLED"),
        ("partial", "LEG2_PARTIAL_FILL"),
        ("raise", "LEG2_EXCEPTION"),
    ],
)
def test_leg2_failure_persists_kill_switch_and_keeps_lock(tmp_path: Path, leg2_behavior: str, reason_fragment: str) -> None:
    settings = _live_settings(tmp_path, f"leg2_{leg2_behavior}")
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226, key=f"l2{leg2_behavior}")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _sx(_p: MatchedPair, _o: float, stake: float) -> dict[str, object]:
        return {"filled": True, "fill_odds": 2.15, "stake_usd": stake, "order_hash": "0xs1"}

    async def _poly(_p: MatchedPair, _px: float, spend: float) -> dict[str, object]:
        if leg2_behavior == "raise":
            raise RuntimeError("poly timeout")
        if leg2_behavior == "partial":
            return {"filled": True, "fill_price": 0.45, "shares_filled": spend / 0.45 * 0.5, "usd_spent": spend * 0.5, "order_id": "p-part"}
        return {"filled": False, "error": "REJECTED", "definitive_miss": True}

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        with patch.object(ex, "_submit_poly_fok", side_effect=_poly), patch.object(ex, "_submit_sx_fok", side_effect=_sx):
            rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "UNHEDGED_CRITICAL", rec and rec.notes
        assert ex.kill_switch_engaged is True
        assert reason_fragment in ex.kill_switch_reason
        assert ex.is_live_active is False
        exposed, why = await ex.is_event_exposed(pair, "LIVE")
        assert exposed and "LOCKED_OPEN" in why
        await ex.close()

        # Kill switch survives restart (persisted in SQLite engine_state)
        ex2 = ArbExecutor(settings)
        assert ex2.kill_switch_engaged is True
        assert reason_fragment in ex2.kill_switch_reason
        await ex2.close()

    asyncio.run(_run())


def test_settlement_confirmation_is_the_only_lock_release(tmp_path: Path) -> None:
    settings = _live_settings(tmp_path, "settle")
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226, key="settle", kickoff_ts=time.time() + 3 * 3600)

    async def _run() -> None:
        ex = ArbExecutor(settings)
        ok, _ = await ex.check_and_acquire_event_lock(pair, 2.5, "tset", mode="LIVE")
        assert ok
        await ex.update_event_lock_status(pair, "LOCKED_OPEN", trade_id="tset")
        snap_open = {
            "poly_fetch_ok": True,
            "sx_fetch_ok": True,
            "poly_positions": [{"token_id": pair.poly_token_id, "redeemable": False}],
            "sx_open_trades": [{"market_hash": pair.sx_market_hash}],
            "recently_settled": [],
        }
        snap_settled = {
            "poly_fetch_ok": True,
            "sx_fetch_ok": True,
            "poly_positions": [],
            "sx_open_trades": [],
            "recently_settled": [{"market_hash": pair.sx_market_hash}],
        }
        # Before kickoff: nothing releases, even with a "settled" snapshot
        assert await ex.reconcile_settled_locks(snap_settled) == 0
        with patch("executor.time.time", return_value=pair.kickoff_ts + 4 * 3600):
            assert await ex.reconcile_settled_locks(snap_open) == 0
            assert (await ex.is_event_exposed(pair, "LIVE"))[0] is True
            assert await ex.reconcile_settled_locks({**snap_settled, "sx_fetch_ok": False}) == 0
            assert await ex.reconcile_settled_locks(snap_settled) == 1
        assert (await ex.is_event_exposed(pair, "LIVE"))[0] is False
        await ex.close()

    asyncio.run(_run())


def test_live_exchange_position_blocks_dispatch(tmp_path: Path) -> None:
    settings = _live_settings(tmp_path, "exch")
    pair = _pair(sport="basketball", smt="moneyline", sx_type=226, key="exch")
    ex = ArbExecutor(settings)
    ex._exposure_snapshot = {
        "poly_fetch_ok": True,
        "sx_fetch_ok": True,
        "poly_positions": [],
        "sx_open_trades": [{"market_hash": pair.sx_market_hash, "title": "x"}],
        "recently_settled": [],
    }
    ex._exposure_snapshot_ts = time.time()
    exposed, why = asyncio.run(ex.check_exchange_exposure(pair))
    assert exposed and "open SX Bet trade" in why
    ex._exposure_snapshot = {**ex._exposure_snapshot, "sx_open_trades": [], "poly_positions": [{"token_id": "z", "condition_id": pair.poly_condition_id, "title": "x"}]}
    exposed2, why2 = asyncio.run(ex.check_exchange_exposure(pair))
    assert exposed2 and "Polymarket" in why2


# ---------------------------------------------------------------------------
# 4. Dynamic $1-$5 profit-maximizing sizing
# ---------------------------------------------------------------------------


def test_solver_unequal_split_fills_5usd_cap() -> None:
    plan = compute_optimal_arb_stakes(c_poly=0.42, c_sx=1 / 1.85)
    assert plan.feasible, plan.reason
    assert plan.stake_poly_usd == pytest.approx(2.19, abs=0.011)
    assert plan.stake_sx_usd == pytest.approx(2.81, abs=0.011)
    assert plan.total_stake_usd <= 5.00 + 1e-9
    assert plan.total_stake_usd >= 4.98
    assert plan.profit_if_poly_wins >= 0.01 and plan.profit_if_sx_wins >= 0.01
    assert plan.payout_imbalance <= 0.02


def test_solver_depth_limited_partial_scaling() -> None:
    plan = compute_optimal_arb_stakes(c_poly=1.15 / 2.6, c_sx=1.35 / 2.6, poly_depth_payout=2.6)
    assert plan.feasible, plan.reason
    assert (plan.stake_poly_usd, plan.stake_sx_usd) == (pytest.approx(1.15), pytest.approx(1.35))
    assert plan.total_stake_usd == pytest.approx(2.50)
    # Same result when SX depth is the binding constraint
    plan_sx = compute_optimal_arb_stakes(c_poly=1.15 / 2.6, c_sx=1.35 / 2.6, sx_depth_payout=2.6)
    assert plan_sx.total_stake_usd == pytest.approx(2.50)


def test_solver_skewed_odds_skip_instead_of_exceeding_cap() -> None:
    plan = compute_optimal_arb_stakes(c_poly=0.15, c_sx=1 / 1.22)
    assert plan.feasible is False
    assert plan.reason.startswith("SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP")
    res = evaluate_arb_fast(p_poly=0.15, poly_size_shares=500.0, o_sx=1.22, sx_size_usd=500.0, poly_fee_rate=0.0, sx_win_fee=0.0, min_net_margin=0.005)
    micro = size_micro_bankroll_trade(p_poly=0.15, poly_size_shares=500.0, o_sx=1.22, sx_size_usd=500.0, res=res)
    assert micro.eligible is False and "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP" in micro.reason


def test_solver_margin_bounds_and_balance_limits() -> None:
    assert compute_optimal_arb_stakes(c_poly=0.50, c_sx=0.499).feasible is False  # 0.1% < 0.5% min
    suspicious = compute_optimal_arb_stakes(c_poly=0.40, c_sx=0.45)  # 15% edge > 8% breaker
    assert suspicious.feasible is False and "SUSPICIOUS" in suspicious.reason
    capped = compute_optimal_arb_stakes(c_poly=0.47, c_sx=0.50, avail_poly_usd=1.60)
    assert capped.feasible and capped.stake_poly_usd <= 1.60 * 0.98 + 1e-9


def test_solver_never_exceeds_5usd_on_any_odds_grid() -> None:
    prices = [0.05, 0.12, 0.25, 0.33, 0.42, 0.5, 0.61, 0.73, 0.88, 0.95]
    odds = [1.05, 1.22, 1.5, 1.85, 2.0, 2.4, 3.1, 4.5, 8.0, 15.0]
    feasible = 0
    for p, o in itertools.product(prices, odds):
        for depth in (None, 1.0, 2.6, 50.0):
            plan = compute_optimal_arb_stakes(c_poly=p, c_sx=1.0 / o, poly_depth_payout=depth, max_total_trade_usd=50.0)
            assert plan.total_stake_usd <= HARD_MAX_TOTAL_TRADE_USD + 1e-9
            if plan.feasible:
                feasible += 1
                assert plan.stake_poly_usd >= 1.00 - 1e-9 and plan.stake_sx_usd >= 1.00 - 1e-9
                assert round(plan.stake_poly_usd + plan.stake_sx_usd, 2) <= 5.00
                assert plan.profit_if_poly_wins >= 0.01 - 1e-9 and plan.profit_if_sx_wins >= 0.01 - 1e-9
                assert plan.payout_imbalance <= 0.02 + 1e-9
    assert feasible > 0


def test_executor_sizing_wrapper_enforces_hard_cap_even_if_caller_passes_more() -> None:
    res = evaluate_arb_fast(p_poly=0.42, poly_size_shares=1000.0, o_sx=1.85, sx_size_usd=1000.0, min_net_margin=0.005)
    plan = size_micro_bankroll_trade(p_poly=0.42, poly_size_shares=1000.0, o_sx=1.85, sx_size_usd=1000.0, res=res, max_total_stake_usd=25.0)
    assert plan.eligible, plan.reason
    assert plan.first_venue == "sxbet"
    assert plan.poly_usd_spend + plan.sx_stake_usd <= 5.00 + 1e-9
    assert plan.poly_usd_spend >= 1.00 and plan.sx_stake_usd >= 1.00


def test_config_hard_clamps_total_trade_and_min_leg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_TOTAL_TRADE_USD", "25")
    assert _resolve_total_trade_cap() == pytest.approx(5.00)
    monkeypatch.setenv("MAX_TOTAL_TRADE_USD", "3.5")
    assert _resolve_total_trade_cap() == pytest.approx(3.50)
    monkeypatch.delenv("MAX_TOTAL_TRADE_USD")
    monkeypatch.setenv("MAX_TOTAL_STAKE_USD", "9")
    assert _resolve_total_trade_cap() == pytest.approx(5.00)
    monkeypatch.setenv("MIN_LEG_STAKE_USD", "0.25")
    assert _resolve_min_leg_stake() == pytest.approx(1.00)
    s = Settings()
    assert s.max_total_trade_usd == pytest.approx(5.00)
    assert s.min_leg_stake_usd == pytest.approx(1.00)
    assert s.min_net_margin == pytest.approx(0.005)
    assert s.max_net_margin == pytest.approx(0.08)
    assert s.prematch_cutoff_sec == pytest.approx(120.0)
    with pytest.raises(Exception):
        Settings(max_total_trade_usd=5.01)


def test_allowlist_table_is_explicit_and_report_ready() -> None:
    assert matcher.SX_TYPE_ALLOWLIST["soccer"].get(52) is None  # DNB never allowlisted
    for sport, rows in SX_TYPE_ALLOWLIST.items():
        for sx_type, (fam, scope, rule, prov) in rows.items():
            assert fam in matcher.CANONICAL_MARKET_FAMILIES, (sport, sx_type)
            assert scope != "UNKNOWN" and rule != "UNKNOWN"
            assert prov in {"live", "doc"}


# ---------------------------------------------------------------------------
# 5. Soccer 3-way (SX type=1) MECE proof + ALLOW_SOCCER_1X2_BINARY guard
# ---------------------------------------------------------------------------


def _soccer_leg(**kw: object) -> MatchedPair:
    base: dict[str, object] = dict(
        sport="soccer",
        smt="moneyline",
        sx_type=1,
        poly_question="Will Team Alpha win on 2033-05-18?",
        poly_outcome="Yes",
        o1="Team Alpha",
        o2="Not Team Alpha",
        sx_side=2,
        key="soc",
    )
    base.update(kw)
    return _pair(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kw",
    [
        # Poly "Team A wins" YES vs SX "Not Team B": Draw/B-win -> Poly loses; B-win -> SX loses too
        dict(o1="Team Beta", o2="Not Team Beta"),
        # Poly YES A vs SX side backing Team A as well (same-side)
        dict(sx_side=1),
        # Poly NO A vs SX "Not A" (both lose when A wins? no: both win on draw, both lose on A) -> same-side
        dict(poly_outcome="No"),
        # Negation note names the wrong opponent
        dict(o2="Not Team Alpha (Draw or Team Gamma)"),
        # Negation note omits the draw
        dict(o2="Not Team Alpha (Team Beta)"),
        # Draw question vs a team leg
        dict(poly_question="Will Team Alpha vs. Team Beta end in a draw?"),
        # Win question vs Tie leg
        dict(o1="Tie", o2="Not tie"),
        # "To advance" / half-time propositions are never full-time 3-way legs
        dict(poly_question="Will Team Alpha win at halftime?"),
    ],
)
def test_soccer_3way_non_mece_pairs_rejected(kw: dict) -> None:
    p = _soccer_leg(**kw)
    ok, why, _ = verify_settlement_parity(p)
    assert not ok, why
    assert any(k in why for k in ("REJECT_SOCCER_3WAY_MISMATCH", "not allowlisted", "settlement_rule mismatch"))


def test_soccer_team_a_yes_vs_sx_team_b_two_way_outcomes_rejected() -> None:
    """SX 'Team A'/'Team B' (no draw coverage) is never a valid hedge for a 3-way YES leg."""
    p = _soccer_leg(o1="Team Alpha", o2="Team Beta")
    ok, why, _ = verify_settlement_parity(p)
    assert not ok
    ok_fast, _ = validate_matched_pair_fast(p)
    assert not ok_fast


@pytest.mark.parametrize(
    "kw",
    [
        dict(),  # YES A  + Not A
        dict(o2="Not Team Alpha (Draw or Team Beta)"),  # YES A + Not A (Draw or B)
        dict(poly_question="Will Team Alpha vs. Team Beta end in a draw?", o1="Tie", o2="Not tie"),  # YES draw + Not tie
        dict(poly_outcome="No", sx_side=1),  # NO A + A
    ],
)
def test_soccer_3way_mece_pairs_pass_parity(kw: dict) -> None:
    p = _soccer_leg(**kw)
    ok, why, key = verify_settlement_parity(p)
    assert ok, why
    assert key[0] == "BINARY_1X2_LEG" and key[1] == "REGULATION"


def test_allow_soccer_1x2_binary_guard_blocks_execution_until_enabled(tmp_path: Path) -> None:
    assert Settings().allow_soccer_1x2_binary is False
    pair = _soccer_leg()
    assert validate_matched_pair_fast(pair)[0] is True
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex_off = ArbExecutor(_settings(tmp_path, sqlite_db_path=tmp_path / "off.db"))
        assert ex_off.is_soccer_1x2_blocked(pair) is True
        rec_off = await ex_off.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec_off is None
        await ex_off.close()

        ex_on = ArbExecutor(_settings(tmp_path, sqlite_db_path=tmp_path / "on.db", allow_soccer_1x2_binary=True))
        assert ex_on.is_soccer_1x2_blocked(pair) is False
        rec_on = await ex_on.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec_on is not None and rec_on.status == "BOTH_FILLED", rec_on and rec_on.notes
        await ex_on.close()

        # Safer soccer binary markets (.5 totals) are NOT affected by the guard
        tot = _pair(sport="soccer", smt="totals", sx_type=2, key="soctot", poly_question="Team Alpha vs. Team Beta: O/U 2.5",
                    poly_outcome="Over", o1="Over 2.5", o2="Under 2.5", sx_line=2.5)
        assert ArbExecutor(_settings(tmp_path, sqlite_db_path=tmp_path / "t.db")).is_soccer_1x2_blocked(tot) is False

    asyncio.run(_run())
