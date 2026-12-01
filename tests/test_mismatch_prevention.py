from __future__ import annotations

import asyncio
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings
from executor import ArbExecutor, size_micro_bankroll_trade
from matcher import (
    deterministic_verify_pair,
    init_sqlite_db,
    validate_canonical_pair,
    validate_matched_pair_fast,
    verify_outcome_polarity,
)
from math_engine import compute_poly_effective_cost, compute_sx_effective_cost, evaluate_arb_fast
from models import MatchedPair
from scripts.audit_and_purge_pairs import audit_and_purge_sqlite
from venues.polymarket import PolymarketClient, PolymarketMarket
from venues.sxbet import SXBetClient, SXBetMarket


def _poly(
    *,
    market_id: str = "pm-1",
    question: str = "Boston Celtics vs. New York Knicks",
    event_title: str = "Boston Celtics vs. New York Knicks",
    outcomes: list[str] | None = None,
    token_ids: list[str] | None = None,
    group_item_title: str = "",
    sport_tags: list[str] | None = None,
    kickoff_ts: float = 2_000_000_000.0,
    fee_rate_bps: int = 1000,
    from_reverse_search: bool = False,
) -> PolymarketMarket:
    return PolymarketMarket(
        event_id="ev-1",
        event_title=event_title,
        event_slug="test-event",
        sport_tags=sport_tags if sport_tags is not None else ["basketball", "nba"],
        market_id=market_id,
        condition_id="0xcond-1",
        question=question,
        group_item_title=group_item_title,
        outcomes=outcomes or ["Boston Celtics", "New York Knicks"],
        clob_token_ids=token_ids or ["tok-0", "tok-1"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=kickoff_ts,
        neg_risk=False,
        fee_rate_bps=fee_rate_bps,
        from_reverse_search=from_reverse_search,
    )


def _sx(
    *,
    market_hash: str = "0xsx1",
    sport_label: str = "Basketball",
    league_label: str = "NBA",
    team_one: str = "Boston Celtics",
    team_two: str = "New York Knicks",
    outcome_one: str = "Boston Celtics",
    outcome_two: str = "New York Knicks",
    market_type: int = 52,
    line: float | None = None,
    kickoff_ts: float = 2_000_000_000.0,
) -> SXBetMarket:
    return SXBetMarket(
        event_id="sx-ev-1",
        market_hash=market_hash,
        market_type=market_type,
        sport_label=sport_label,
        league_label=league_label,
        team_one_name=team_one,
        team_two_name=team_two,
        outcome_one_name=outcome_one,
        outcome_two_name=outcome_two,
        outcome_void_name="NO_GAME_OR_EVEN",
        line=line,
        kickoff_ts=kickoff_ts,
    )


def test_reproduce_yesterdays_exact_losing_mismatches_blocked() -> None:
    # 1. Emmett Johnson Receptions O/U 4.5 (Poly) vs Ray Davis O/U 4.5 (SX t=1200) -> BLOCKED
    p_emmett = _poly(
        market_id="7299065",
        question="Emmett Johnson: Receptions O/U 4.5",
        event_title="Buffalo Bills vs. Kansas City Chiefs",
        outcomes=["Over", "Under"],
        sport_tags=["american football", "nfl"],
    )
    sx_ray = _sx(
        market_hash="0x41d0699e",
        sport_label="Football",
        league_label="NFL",
        team_one="Buffalo Bills",
        team_two="Kansas City Chiefs",
        outcome_one="Ray Davis Over 4.5",
        outcome_two="Ray Davis Under 4.5",
        market_type=1200,
        line=4.5,
    )
    ok_can, reason = validate_canonical_pair(p_emmett, sx_ray, poly_idx=0, sx_side=2, allow_player_props=True)
    assert ok_can is False
    v_det, pair_det, _, _ = deterministic_verify_pair(p_emmett, sx_ray, "american_football", allow_player_props=True)
    assert v_det == "REJECTED" and pair_det is None

    # 2. Jonah Coleman Receptions O/U 4.5 (Poly) vs Adam Trautman O/U 4.5 (SX t=1196) -> BLOCKED
    p_jonah = _poly(
        market_id="7298366",
        question="Jonah Coleman: Receptions O/U 4.5",
        event_title="Pittsburgh Steelers vs. Denver Broncos",
        outcomes=["Over", "Under"],
        sport_tags=["american football", "nfl"],
    )
    sx_adam = _sx(
        market_hash="0x980903ac",
        sport_label="Football",
        league_label="NFL",
        team_one="Pittsburgh Steelers",
        team_two="Denver Broncos",
        outcome_one="Adam Trautman Over 4.5",
        outcome_two="Adam Trautman Under 4.5",
        market_type=1196,
        line=4.5,
    )
    ok_can2, _ = validate_canonical_pair(p_jonah, sx_adam, poly_idx=0, sx_side=2, allow_player_props=True)
    assert ok_can2 is False

    # 3. Carrarese vs Juve Stabia: SS Juve Stabia O/U 2.5 (Team Total) vs Full Game O/U 2.5 -> BLOCKED
    p_juve_tt = _poly(
        market_id="7328379",
        question="Carrarese Calcio vs. SS Juve Stabia: SS Juve Stabia O/U 2.5",
        event_title="Carrarese Calcio vs. SS Juve Stabia",
        group_item_title="SS Juve Stabia O/U 2.5",
        outcomes=["Over", "Under"],
        sport_tags=["soccer", "serie-b"],
    )
    sx_game_tot = _sx(
        market_hash="0x3dc75c24",
        sport_label="Soccer",
        league_label="Serie B",
        team_one="Carrarese",
        team_two="Juve Stabia",
        outcome_one="Over 2.5",
        outcome_two="Under 2.5",
        market_type=2,
        line=2.5,
    )
    ok_tt, _ = validate_canonical_pair(p_juve_tt, sx_game_tot, poly_idx=0, sx_side=2)
    assert ok_tt is False
    v_tt, pair_tt, _, _ = deterministic_verify_pair(p_juve_tt, sx_game_tot, "soccer")
    assert v_tt == "REJECTED" and pair_tt is None


def test_layer1_dates_squads_periods_and_lines_strictly_rejected() -> None:
    # Two different dates (> 3600s) for same teams rejected
    p_date1 = _poly(kickoff_ts=2_000_000_000.0)
    sx_date2 = _sx(kickoff_ts=2_000_007_200.0)  # 2h apart -> rejected under 3600s gate
    ok, reason = validate_canonical_pair(p_date1, sx_date2, poly_idx=0, sx_side=2)
    assert ok is False and "3600" in reason

    # Women / U21 / Reserves / II vs senior teams rejected
    for tag in ("(W)", "U21", "Reserves", "II"):
        p_sub = _poly(
            question=f"Arsenal {tag} vs Chelsea {tag}",
            event_title=f"Arsenal {tag} vs Chelsea {tag}",
            outcomes=["Yes", "No"],
            sport_tags=["soccer", "epl"],
        )
        sx_sen = _sx(
            sport_label="Soccer",
            league_label="EPL",
            team_one="Arsenal",
            team_two="Chelsea",
            outcome_one="Arsenal",
            outcome_two="Not Arsenal",
            market_type=1,
        )
        v_sub, _, _, _ = deterministic_verify_pair(p_sub, sx_sen, "soccer")
        assert v_sub == "REJECTED"

    # FULL_REG vs FULL_OT and 1H vs FULL rejected
    p_1h = _poly(question="1st Half Total O/U 105.5", outcomes=["Over", "Under"])
    sx_full = _sx(outcome_one="Over 105.5", outcome_two="Under 105.5", market_type=28, line=105.5)
    v_1h, _, _, _ = deterministic_verify_pair(p_1h, sx_full, "basketball")
    assert v_1h == "REJECTED"

    # .0 / .25 / .75 lines rejected
    for bad_line in (2.0, 2.25, 2.75):
        p_l = _poly(question=f"Total O/U {bad_line}", outcomes=["Over", "Under"])
        sx_l = _sx(outcome_one=f"Over {bad_line}", outcome_two=f"Under {bad_line}", market_type=28, line=bad_line)
        ok_l, _ = validate_canonical_pair(p_l, sx_l, poly_idx=0, sx_side=2)
        assert ok_l is False


def test_layer3_sx_polarity_inversion_caught_and_rejected() -> None:
    now = time.time() + 3600.0
    # Over on Poly paired with Over on SX (backing same side twice!) -> rejected
    bad_same_ou = MatchedPair(
        match_key="t0:0xm:1",
        sport="basketball",
        league="NBA",
        event_title="Boston Celtics vs New York Knicks",
        kickoff_ts=now,
        poly_event_id="ev1",
        poly_market_id="m1",
        poly_condition_id="0xc1",
        poly_question="Total O/U 220.5",
        poly_outcome="Over",
        poly_token_id="t0",
        sx_event_id="sx1",
        sx_market_hash="0xm",
        sx_market_type=28,
        sx_outcome_one="Over 220.5",
        sx_outcome_two="Under 220.5",
        sx_side=1,
        sx_target_outcome_name="Over 220.5",
        sx_line=220.5,
        settlement_rule="tot",
        confidence=0.98,
        matched_at_ts=now,
        market_family="TOTAL_HALF",
        period_scope="FULL_INCL_OT",
        poly_outcome_label="Over",
        sx_taker_outcome_label="Over 220.5",
        sx_is_outcome_one_taker=True,
    )
    ok_pol, _ = verify_outcome_polarity(bad_same_ou)
    assert ok_pol is False
    ok_fast, _ = validate_matched_pair_fast(bad_same_ou)
    assert ok_fast is False

    # Same team backed on both ML legs -> rejected
    bad_same_ml = bad_same_ou.model_copy(
        update={
            "poly_question": "Boston Celtics vs New York Knicks",
            "poly_outcome": "Boston Celtics",
            "poly_outcome_label": "Boston Celtics",
            "sx_market_type": 52,
            "sx_outcome_one": "Boston Celtics",
            "sx_outcome_two": "New York Knicks",
            "sx_side": 1,
            "sx_target_outcome_name": "Boston Celtics",
            "sx_taker_outcome_label": "Boston Celtics",
            "sx_line": None,
            "market_family": "MONEYLINE_2WAY",
        }
    )
    assert verify_outcome_polarity(bad_same_ml)[0] is False


def test_suspicious_margin_over_8pct_quarantines_and_blocks(tmp_path: Path) -> None:
    now = time.time() + 3600.0
    pair = MatchedPair(
        match_key="t0:0xm:2",
        sport="basketball",
        league="NBA",
        event_title="Lakers vs Celtics",
        kickoff_ts=now,
        poly_event_id="ev1",
        poly_market_id="m1",
        poly_condition_id="0xc1",
        poly_question="Lakers vs Celtics",
        poly_outcome="Lakers",
        poly_token_id="t0",
        sx_event_id="sx1",
        sx_market_hash="0xm",
        sx_market_type=52,
        sx_outcome_one="Lakers",
        sx_outcome_two="Celtics",
        sx_side=2,
        sx_target_outcome_name="Celtics",
        sx_line=None,
        settlement_rule="2way",
        confidence=0.98,
        matched_at_ts=now,
        market_family="MONEYLINE_2WAY",
        period_scope="FULL_INCL_OT",
        poly_outcome_label="Lakers",
        sx_taker_outcome_label="Celtics",
        sx_is_outcome_one_taker=False,
    )
    # 15% fake margin (poly=0.35 + sx=2.05) MUST quarantine & abort
    res_suspect = evaluate_arb_fast(p_poly=0.35, poly_size_shares=100.0, o_sx=2.05, sx_size_usd=100.0, min_net_margin=0.005)
    assert res_suspect.is_arb is True and res_suspect.net_margin > 0.08

    settings = Settings(
        dry_run=False,
        live_trading_enabled=True,
        min_net_margin=0.005,
        max_net_margin=0.08,
        min_stake_per_leg_usd=1.00,
        max_stake_per_leg_usd=5.00,
        max_total_stake_usd=5.00,
        sqlite_db_path=tmp_path / "q.sqlite",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
    poly_mock = AsyncMock()
    sx_mock = AsyncMock()
    with (
        patch.object(ex, "_submit_poly_fok", poly_mock),
        patch.object(ex, "_submit_sx_fok", sx_mock),
    ):
        rec = asyncio.run(ex.on_arb_signal(pair, res_suspect, p_poly=0.35, poly_size_shares=100.0, o_sx=2.05, sx_size_usd=100.0))
        rec_dup = asyncio.run(ex.on_arb_signal(pair, res_suspect, p_poly=0.35, poly_size_shares=100.0, o_sx=2.05, sx_size_usd=100.0))
    assert rec is not None
    assert rec.status == "QUARANTINE_SUSPICIOUS_MARGIN"
    assert rec_dup is None
    assert poly_mock.await_count == 0 and sx_mock.await_count == 0
    with sqlite3.connect(settings.sqlite_db_path) as con:
        q_cnt = con.execute("SELECT COUNT(*) FROM quarantined_pairs WHERE match_key = ?", (pair.match_key,)).fetchone()[0]
        ex_cnt = con.execute("SELECT COUNT(*) FROM executions WHERE match_key = ?", (pair.match_key,)).fetchone()[0]
    assert q_cnt == 1
    assert ex_cnt == 1
    asyncio.run(ex.close())


def test_scanner_evicts_quarantined_pair_on_first_tick(tmp_path: Path) -> None:
    from scanner import ArbScanner

    now = time.time() + 3600.0
    pair = MatchedPair(
        match_key="t0:0xm:2",
        sport="tennis",
        league="ATP",
        event_title="Player A vs Player B",
        kickoff_ts=now,
        poly_event_id="ev1",
        poly_market_id="m1",
        poly_condition_id="0xc1",
        poly_question="Player A vs Player B",
        poly_outcome="Player A",
        poly_token_id="t0",
        sx_event_id="sx1",
        sx_market_hash="0xm",
        sx_market_type=52,
        sx_outcome_one="Player A",
        sx_outcome_two="Player B",
        sx_side=2,
        sx_target_outcome_name="Player B",
        sx_line=None,
        settlement_rule="2way",
        confidence=0.98,
        matched_at_ts=now,
        market_family="MONEYLINE_2WAY",
        period_scope="FULL_INCL_OT",
        poly_outcome_label="Player A",
        sx_taker_outcome_label="Player B",
        sx_is_outcome_one_taker=False,
    )
    settings = Settings(
        min_net_margin=0.005,
        max_net_margin=0.08,
        sqlite_db_path=tmp_path / "sc.sqlite",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    poly_c = PolymarketClient()
    sx_c = SXBetClient()
    scanner = ArbScanner(settings, poly_c, sx_c)
    scanner.update_pairs([pair])
    scanner._venue_ready["polymarket"] = True
    scanner._venue_ready["sxbet"] = True
    scanner.LIVE_BOOK[pair.match_key] = {
        "poly_ask": 0.35,
        "poly_size": 100.0,
        "poly_ts": now,
        "sx_odds": 2.05,
        "sx_size": 100.0,
        "sx_ts": now,
    }
    assert scanner.evaluate_arb(pair.match_key, now_ts=now) is False
    assert pair.match_key in scanner._quarantined_pairs
    assert pair.match_key not in scanner._pairs
    assert pair.match_key not in scanner.LIVE_BOOK
    assert pair.poly_token_id not in scanner._poly_index
    scanner.update_pairs([pair])
    assert pair.match_key not in scanner._pairs
    asyncio.run(poly_c.close())
    asyncio.run(sx_c.close())


def test_post_fee_math_and_bounded_1_to_5_usd_sizing() -> None:
    poly_client = PolymarketClient()
    poly_client._token_fee_bps["tok-sports"] = 1000
    fee_rate = poly_client.get_token_fee_rate("tok-sports", 0.05)
    assert fee_rate == pytest.approx(0.05)

    p_poly = 0.45
    o_sx = 2.15
    fee_p, c_poly = compute_poly_effective_cost(p_poly, fee_rate)
    assert fee_p == pytest.approx(0.05 * 0.45 * 0.55)
    o_sx_eff, c_sx = compute_sx_effective_cost(o_sx, 0.01)
    assert o_sx_eff == pytest.approx(1.0 + (2.15 - 1.0) * 0.99)

    res = evaluate_arb_fast(
        p_poly=p_poly,
        poly_size_shares=100.0,
        o_sx=o_sx,
        sx_size_usd=100.0,
        poly_fee_rate=fee_rate,
        sx_win_fee=0.01,
        min_net_margin=0.005,
    )
    assert res.c_poly == pytest.approx(c_poly)
    assert res.c_sx == pytest.approx(c_sx)

    plan = size_micro_bankroll_trade(
        p_poly=p_poly,
        poly_size_shares=100.0,
        o_sx=o_sx,
        sx_size_usd=100.0,
        res=res,
        max_total_stake_usd=5.00,
        min_stake_per_leg_usd=1.00,
        max_stake_per_leg_usd=5.00,
        poly_min_order_size=1.0,
        poly_tick_size=0.01,
    )
    assert plan.eligible is True
    assert 1.00 <= plan.poly_usd_spend <= 5.00
    assert 1.00 <= plan.sx_stake_usd <= 5.00
    # Post-fee payout on Poly win vs SX win equal within cent rounding
    poly_win_payout = plan.poly_usd_spend / c_poly
    sx_win_payout = plan.sx_stake_usd * o_sx_eff
    assert abs(poly_win_payout - sx_win_payout) < 0.05
    assert min(poly_win_payout, sx_win_payout) > (plan.poly_usd_spend + plan.sx_stake_usd)
    asyncio.run(poly_client.close())


def test_audit_and_purge_sqlite_removes_unsafe_pairs(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.sqlite"
    asyncio.run(init_sqlite_db(db_path))
    now = time.time() + 3600.0

    safe_pair = MatchedPair(
        match_key="t-ok:0xok:2",
        sport="basketball",
        league="NBA",
        event_title="Lakers vs Celtics",
        kickoff_ts=now,
        poly_event_id="e1",
        poly_market_id="m1",
        poly_condition_id="0xc1",
        poly_question="Lakers vs Celtics",
        poly_outcome="Lakers",
        poly_token_id="t-ok",
        poly_sports_market_type="moneyline",
        sx_event_id="se1",
        sx_market_hash="0xok",
        sx_market_type=226,
        sx_outcome_one="Lakers",
        sx_outcome_two="Celtics",
        sx_side=2,
        sx_target_outcome_name="Celtics",
        sx_line=None,
        settlement_rule="2way",
        confidence=0.98,
        matched_at_ts=now,
    )
    bad_tt_pair = safe_pair.model_copy(
        update={
            "match_key": "t-bad-tt:0xbad1:2",
            "sport": "soccer",
            "event_title": "Carrarese vs Juve Stabia",
            "poly_question": "Carrarese vs Juve Stabia: SS Juve Stabia O/U 2.5",
            "poly_outcome": "Over",
            "sx_outcome_one": "Over 2.5",
            "sx_outcome_two": "Under 2.5",
            "sx_market_type": 2,
            "sx_side": 2,
            "sx_target_outcome_name": "Under 2.5",
            "sx_line": 2.5,
        }
    )
    bad_whole_pair = safe_pair.model_copy(
        update={
            "match_key": "t-bad-line:0xbad2:2",
            "poly_question": "Total O/U 220.0",
            "poly_outcome": "Over",
            "sx_outcome_one": "Over 220.0",
            "sx_outcome_two": "Under 220.0",
            "sx_market_type": 28,
            "sx_side": 2,
            "sx_target_outcome_name": "Under 220.0",
            "sx_line": 220.0,
        }
    )

    with sqlite3.connect(db_path) as con:
        for p in (safe_pair, bad_tt_pair, bad_whole_pair):
            con.execute(
                "INSERT INTO matched_pairs (match_key, poly_token_id, sx_market_hash, sx_side, payload_json, kickoff_ts, matched_at_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (p.match_key, p.poly_token_id, p.sx_market_hash, p.sx_side, p.model_dump_json(), p.kickoff_ts, now),
            )
        con.commit()

    report = audit_and_purge_sqlite(db_path, allow_player_props=False, allow_spreads=False)
    assert report["before"] == 3
    assert report["after"] == 1
    assert report["purged"] == 2
    assert len(report["sample"]) == 1
