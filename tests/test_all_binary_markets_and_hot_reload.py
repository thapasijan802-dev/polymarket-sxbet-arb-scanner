from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

import httpx

from config import Settings
from dashboard import DashboardState
from executor import ArbExecutor
from matcher import (
    HybridMatcher,
    classify_period_scope,
    deterministic_verify_pair,
    is_strict_half_line,
    parse_poly_canonical,
    parse_sx_canonical,
    validate_canonical_pair,
)
from models import MatchedPair
from scanner import ArbScanner
from venues.polymarket import PolymarketClient, PolymarketMarket, shard_token_ids
from venues.sxbet import SXBetClient, SXBetMarket


def _poly_mkt(
    *,
    market_id: str = "pm-1",
    event_id: str = "pe-1",
    question: str = "Boston Celtics vs. New York Knicks",
    event_title: str = "Boston Celtics vs. New York Knicks",
    outcomes: list[str] | None = None,
    token_ids: list[str] | None = None,
    group_item_title: str = "",
    sport_tags: list[str] | None = None,
    kickoff_ts: float = 2_000_000_000.0,
    sports_market_type: str = "moneyline",
) -> PolymarketMarket:
    return PolymarketMarket(
        event_id=event_id,
        event_title=event_title,
        event_slug="celtics-vs-knicks",
        sport_tags=sport_tags if sport_tags is not None else ["basketball", "nba"],
        market_id=market_id,
        condition_id=f"0xcond-{market_id}",
        question=question,
        group_item_title=group_item_title,
        outcomes=outcomes or ["Boston Celtics", "New York Knicks"],
        clob_token_ids=token_ids or [f"tok-{market_id}-0", f"tok-{market_id}-1"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=kickoff_ts,
        neg_risk=False,
        sports_market_type=sports_market_type,
    )


def _sx_mkt(
    *,
    market_hash: str = "0xsx1",
    event_id: str = "se-1",
    sport_label: str = "Basketball",
    league_label: str = "NBA",
    team_one: str = "Boston Celtics",
    team_two: str = "New York Knicks",
    outcome_one: str = "Boston Celtics",
    outcome_two: str = "New York Knicks",
    outcome_void: str = "NO_CONTEST",
    market_type: int = 226,
    line: float | None = None,
    kickoff_ts: float = 2_000_000_000.0,
) -> SXBetMarket:
    return SXBetMarket(
        market_hash=market_hash,
        event_id=event_id,
        sport_label=sport_label,
        league_label=league_label,
        team_one_name=team_one,
        team_two_name=team_two,
        outcome_one_name=outcome_one,
        outcome_two_name=outcome_two,
        outcome_void_name=outcome_void,
        market_type=market_type,
        line=line,
        kickoff_ts=kickoff_ts,
    )


def test_strict_half_line_and_period_scope_classification() -> None:
    assert is_strict_half_line(2.5) is True
    assert is_strict_half_line(-4.5) is True
    assert is_strict_half_line(2.0) is False
    assert is_strict_half_line(2.25) is False
    assert is_strict_half_line(2.75) is False
    assert is_strict_half_line(None) is False

    assert classify_period_scope("1st Half Total O/U 105.5", sport="basketball") == "HALF_1"
    assert classify_period_scope("1st Set Total Games O/U 9.5", sport="tennis") == "SET_1"
    assert classify_period_scope("Map 2 Winner", sport="esports") == "MAP_2"
    assert classify_period_scope("Regulation Only Winner", sport="hockey") == "REGULATION"
    assert classify_period_scope("Match Winner Incl. Overtime", sport="hockey") == "FULL_INCL_OT"


def test_deterministic_all_eight_market_families() -> None:
    """Allowlisted families MATCH with venue-native IDs; families outside the allowlist are REJECTED."""
    # 1. MONEYLINE_2WAY (SX type 226 = 12 incl. OT <-> Poly 'moneyline')
    ml_poly = _poly_mkt(market_id="ml")
    ml_sx = _sx_mkt(market_hash="0xml", market_type=226)
    v, pair, _, reason = deterministic_verify_pair(ml_poly, ml_sx, "basketball")
    assert v == "MATCHED" and pair is not None, reason
    assert pair.market_family == "MONEYLINE_2WAY"
    assert pair.period_scope == "FULL_INCL_OT"
    assert pair.settlement_rule_code == "WINNER"
    assert pair.verified_by == "deterministic"

    # 2a. BINARY_1X2_LEG (Soccer Team vs Not Team, SX type 1)
    s_team_poly = _poly_mkt(
        market_id="s1",
        question="Will Arsenal win vs Chelsea?",
        event_title="Arsenal vs Chelsea",
        outcomes=["Yes", "No"],
        group_item_title="Arsenal",
        sport_tags=["soccer", "epl"],
    )
    s_team_sx = _sx_mkt(
        market_hash="0xs1",
        sport_label="Soccer",
        league_label="EPL",
        team_one="Arsenal",
        team_two="Chelsea",
        outcome_one="Arsenal",
        outcome_two="Not Arsenal",
        market_type=1,
    )
    v, pair, _, reason = deterministic_verify_pair(s_team_poly, s_team_sx, "soccer")
    assert v == "MATCHED" and pair is not None, reason
    assert pair.market_family == "BINARY_1X2_LEG"
    assert pair.period_scope == "REGULATION"
    assert pair.settlement_rule_code == "WIN_3WAY_LEG"

    # 2b. BINARY_1X2_LEG (Soccer Draw Yes vs Not Tie)
    s_draw_poly = _poly_mkt(
        market_id="sd",
        question="Will Arsenal vs Chelsea end in a draw?",
        event_title="Arsenal vs Chelsea",
        outcomes=["Yes", "No"],
        group_item_title="Draw",
        sport_tags=["soccer", "epl"],
    )
    s_draw_sx = _sx_mkt(
        market_hash="0xsd",
        sport_label="Soccer",
        league_label="EPL",
        team_one="Arsenal",
        team_two="Chelsea",
        outcome_one="Tie",
        outcome_two="Not Tie",
        market_type=1,
    )
    v, pair, _, reason = deterministic_verify_pair(s_draw_poly, s_draw_sx, "soccer")
    assert v == "MATCHED" and pair is not None, reason
    assert pair.market_family == "BINARY_1X2_LEG"
    assert pair.settlement_rule_code == "DRAW_3WAY_LEG"

    # 3. SPREAD_HALF (SX 342 AH incl. OT <-> Poly 'spreads')
    sp_poly = _poly_mkt(
        market_id="sp",
        question="Spread: Boston Celtics (-4.5)",
        outcomes=["Boston Celtics -4.5", "New York Knicks +4.5"],
        sports_market_type="spreads",
    )
    sp_sx = _sx_mkt(
        market_hash="0xsp",
        outcome_one="Boston Celtics -4.5",
        outcome_two="New York Knicks +4.5",
        market_type=342,
        line=-4.5,
    )
    v, pair, _, reason = deterministic_verify_pair(sp_poly, sp_sx, "basketball", allow_spreads=True)
    assert v == "MATCHED" and pair is not None, reason
    assert pair.market_family == "SPREAD_HALF"
    assert pair.sx_side == 2

    # 4. TOTAL_HALF on HALF_1 (SX 77 <-> Poly 'first_half_totals')
    tot_poly = _poly_mkt(
        market_id="tot1h",
        question="1st Half Total O/U 105.5",
        outcomes=["Over", "Under"],
        sports_market_type="first_half_totals",
    )
    tot_sx = _sx_mkt(
        market_hash="0xtot1h",
        outcome_one="Over 105.5 (1st Half)",
        outcome_two="Under 105.5 (1st Half)",
        market_type=77,
        line=105.5,
    )
    v, pair, _, reason = deterministic_verify_pair(tot_poly, tot_sx, "basketball")
    assert v == "MATCHED" and pair is not None, reason
    assert pair.market_family == "TOTAL_HALF"
    assert pair.period_scope == "HALF_1"

    # 5. BTTS: no SX Bet BTTS type id was observed live -> NOT allowlisted -> rejected (zero guessing)
    btts_poly = _poly_mkt(
        market_id="btts",
        question="Arsenal vs Chelsea: Both Teams to Score",
        event_title="Arsenal vs Chelsea",
        outcomes=["Yes", "No"],
        sport_tags=["soccer", "epl"],
        sports_market_type="both_teams_to_score",
    )
    btts_sx = _sx_mkt(
        market_hash="0xbtts",
        sport_label="Soccer",
        league_label="EPL",
        team_one="Arsenal",
        team_two="Chelsea",
        outcome_one="Both Teams To Score - Yes",
        outcome_two="Both Teams To Score - No",
        market_type=77,
    )
    v, pair, _, reason = deterministic_verify_pair(btts_poly, btts_sx, "soccer")
    assert v == "REJECTED" and pair is None
    assert "not allowlisted" in reason.lower()

    # 6. Team totals / 7. player props / 8. yes-no event props are outside the canonical families -> REJECTED
    tt_poly = _poly_mkt(
        market_id="tt",
        question="Boston Celtics vs. New York Knicks: Boston Celtics Over 112.5",
        outcomes=["Over", "Under"],
        group_item_title="Boston Celtics Total O/U 112.5",
        sports_market_type="team_totals",
    )
    tt_sx = _sx_mkt(
        market_hash="0xtt",
        outcome_one="Boston Celtics Over 112.5",
        outcome_two="Boston Celtics Under 112.5",
        market_type=28,
        line=112.5,
    )
    v, pair, _, _ = deterministic_verify_pair(tt_poly, tt_sx, "basketball")
    assert v == "REJECTED" and pair is None

    pp_poly = _poly_mkt(
        market_id="pp",
        question="Jayson Tatum: Points O/U 27.5 (Boston Celtics vs. New York Knicks)",
        outcomes=["Over", "Under"],
        sports_market_type="points",
    )
    pp_sx = _sx_mkt(
        market_hash="0xpp",
        outcome_one="Jayson Tatum Over 27.5 Points",
        outcome_two="Jayson Tatum Under 27.5 Points",
        market_type=1196,
        line=27.5,
    )
    for allow in (False, True):
        v_pp, pair_pp, _, _ = deterministic_verify_pair(pp_poly, pp_sx, "basketball", allow_player_props=allow)
        assert v_pp == "REJECTED" and pair_pp is None

    ot_poly = _poly_mkt(
        market_id="ot",
        question="Will Boston Celtics vs. New York Knicks go to Overtime?",
        outcomes=["Yes", "No"],
        sports_market_type="basketball_game_overtime",
    )
    ot_sx = _sx_mkt(
        market_hash="0xot",
        outcome_one="Overtime - Yes",
        outcome_two="Overtime - No",
        market_type=46,
    )
    v, pair, _, _ = deterministic_verify_pair(ot_poly, ot_sx, "basketball")
    assert v == "REJECTED" and pair is None


def test_anti_trap_guards_reject_whole_lines_reg_vs_ot_subgroups_and_mismatches() -> None:
    # Whole line (.0) and quarter line (.25) rejected
    whole_poly = _poly_mkt(question="Total O/U 220.0", outcomes=["Over", "Under"])
    whole_sx = _sx_mkt(outcome_one="Over 220.0", outcome_two="Under 220.0", market_type=2, line=220.0)
    ok, _ = validate_canonical_pair(whole_poly, whole_sx, poly_idx=0, sx_side=2)
    assert ok is False

    # Team total vs Game total cross-match rejected
    tt_poly = _poly_mkt(
        question="Boston Celtics vs. New York Knicks: Boston Celtics Total O/U 112.5",
        outcomes=["Over", "Under"],
    )
    game_tot_sx = _sx_mkt(outcome_one="Over 112.5", outcome_two="Under 112.5", market_type=2, line=112.5)
    v, _, _, _ = deterministic_verify_pair(tt_poly, game_tot_sx, "basketball")
    assert v == "REJECTED"

    # Hockey FULL_REGULATION vs FULL_INCL_OT rejected
    hk_poly = _poly_mkt(
        question="Rangers vs Devils (Regulation Only)",
        event_title="New York Rangers vs New Jersey Devils",
        outcomes=["New York Rangers", "New Jersey Devils"],
        sport_tags=["hockey", "nhl"],
    )
    hk_sx = _sx_mkt(
        sport_label="Hockey",
        league_label="NHL",
        team_one="New York Rangers",
        team_two="New Jersey Devils",
        outcome_one="New York Rangers",
        outcome_two="New Jersey Devils",
        market_type=52,
    )
    assert parse_poly_canonical(hk_poly).period_scope == "REGULATION"
    assert parse_sx_canonical(hk_sx).period_scope == "FULL_INCL_OT"
    v, _, _, _ = deterministic_verify_pair(hk_poly, hk_sx, "hockey")
    assert v == "REJECTED"

    # Women vs Men subgroup mismatch rejected
    w_poly = _poly_mkt(
        question="Arsenal (W) vs Chelsea (W)",
        event_title="Arsenal (W) vs Chelsea (W)",
        outcomes=["Yes", "No"],
        sport_tags=["soccer", "wsl"],
    )
    m_sx = _sx_mkt(
        sport_label="Soccer",
        league_label="EPL",
        team_one="Arsenal",
        team_two="Chelsea",
        outcome_one="Arsenal",
        outcome_two="Not Arsenal",
        market_type=1,
    )
    v, _, _, _ = deterministic_verify_pair(w_poly, m_sx, "soccer")
    assert v == "REJECTED"

    # Binary Yes/No proposition mismatch (Overtime vs Red Card) rejected
    ot_poly = _poly_mkt(question="Will Boston Celtics vs. New York Knicks go to Overtime?", outcomes=["Yes", "No"])
    rc_sx = _sx_mkt(outcome_one="Red Card - Yes", outcome_two="Red Card - No", market_type=46)
    v, _, _, _ = deterministic_verify_pair(ot_poly, rc_sx, "basketball")
    assert v == "REJECTED"


def test_zero_gemini_deterministic_bypass(tmp_path: Path) -> None:
    now = time.time() + 7200.0
    poly_mkts = [
        _poly_mkt(market_id="m1", token_ids=["t1a", "t1b"], kickoff_ts=now),
        _poly_mkt(
            market_id="m2",
            question="Total O/U 221.5",
            outcomes=["Over", "Under"],
            token_ids=["t2a", "t2b"],
            kickoff_ts=now,
            sports_market_type="totals",
        ),
    ]
    sx_mkts = [
        _sx_mkt(market_hash="0xm1", market_type=226, kickoff_ts=now),
        _sx_mkt(
            market_hash="0xm2",
            outcome_one="Over 221.5",
            outcome_two="Under 221.5",
            market_type=28,
            line=221.5,
            kickoff_ts=now,
        ),
    ]

    poly_client = PolymarketClient(gamma_url="https://gamma-api.polymarket.com", clob_url="https://clob.polymarket.com", ws_url="wss://ws")
    sx_client = SXBetClient(api_url="https://api.sx.bet", api_key="test")
    poly_client.fetch_prematch_binary_markets = AsyncMock(return_value=poly_mkts)  # type: ignore[method-assign]
    poly_client.search_events_for_queries = AsyncMock(return_value=[])  # type: ignore[method-assign]
    sx_client.fetch_active_prematch_markets = AsyncMock(return_value=sx_mkts)  # type: ignore[method-assign]

    settings = Settings(
        sqlite_db_path=tmp_path / "db.sqlite",
        matched_pairs_json_path=tmp_path / "pairs.json",
        gemini_api_key="dummy-key-never-called",
        dry_run=True,
    )
    matcher = HybridMatcher(settings=settings, poly_client=poly_client, sx_client=sx_client)
    matcher._verify_with_gemini_raise_429 = AsyncMock(side_effect=AssertionError("Gemini must NOT be called"))  # type: ignore[method-assign]

    pairs = asyncio.run(matcher.run_once())
    assert len(pairs) == 2
    assert {p.market_family for p in pairs} == {"MONEYLINE_2WAY", "TOTAL_HALF"}
    assert all(p.verified_by == "deterministic" for p in pairs)
    matcher._verify_with_gemini_raise_429.assert_not_called()
    asyncio.run(poly_client.close())
    asyncio.run(sx_client.close())


def test_ws_sharding_gc_and_dashboard_family_metrics(tmp_path: Path) -> None:
    # 1. Sharding > 400 tokens -> 3 shards of 400 / 400 / 50 with dedup
    raw_tokens = [f"tok-{i}" for i in range(850)] + ["tok-0", "tok-10"]
    shards = shard_token_ids(raw_tokens, max_per_socket=400)
    assert [len(s) for s in shards] == [400, 400, 50]
    flat = [t for s in shards for t in s]
    assert len(flat) == 850 and len(set(flat)) == 850

    # 2. Scanner GC removes expired markets and updates subscribed token/hash lists
    now = time.time()
    expired_pair = MatchedPair(
        match_key="tok-old:0xold:2",
        sport="basketball",
        league="NBA",
        event_title="Old Game",
        kickoff_ts=now - 20000.0,
        poly_event_id="e-old",
        poly_market_id="m-old",
        poly_condition_id="0xcold",
        poly_question="Old Game",
        poly_outcome="Boston Celtics",
        poly_token_id="tok-old",
        sx_event_id="se-old",
        sx_market_hash="0xold",
        sx_market_type=52,
        sx_outcome_one="Boston Celtics",
        sx_outcome_two="New York Knicks",
        sx_side=2,
        sx_target_outcome_name="New York Knicks",
        sx_line=None,
        settlement_rule="2way",
        confidence=0.98,
        matched_at_ts=now - 25000.0,
        market_family="MONEYLINE_2WAY",
        period_scope="FULL_INCL_OT",
        verified_by="deterministic",
    )
    active_pair = MatchedPair(
        match_key="tok-live:0xlive:2",
        sport="soccer",
        league="EPL",
        event_title="Arsenal vs Chelsea",
        kickoff_ts=now + 3600.0,
        poly_event_id="e-live",
        poly_market_id="m-live",
        poly_condition_id="0xclive",
        poly_question="Both Teams to Score?",
        poly_outcome="Yes",
        poly_token_id="tok-live",
        sx_event_id="se-live",
        sx_market_hash="0xlive",
        sx_market_type=77,
        sx_outcome_one="Both Teams To Score - Yes",
        sx_outcome_two="Both Teams To Score - No",
        sx_side=2,
        sx_target_outcome_name="Both Teams To Score - No",
        sx_line=None,
        settlement_rule="btts",
        confidence=0.98,
        matched_at_ts=now,
        market_family="BTTS",
        period_scope="REGULATION",
        verified_by="deterministic",
    )

    settings = Settings(
        sqlite_db_path=tmp_path / "s.sqlite",
        matched_pairs_json_path=tmp_path / "pairs.json",
        post_kickoff_track_sec=14400.0,
    )
    poly_client = PolymarketClient(gamma_url="https://gamma-api.polymarket.com", clob_url="https://clob.polymarket.com", ws_url="wss://ws")
    poly_client.ws_sockets_open = 3
    sx_client = SXBetClient(api_url="https://api.sx.bet", api_key="test")
    sx_client.active_sports_count = 23
    sx_client.active_leagues_count = 66
    executor = ArbExecutor(settings=settings, poly_constraints_fn=lambda _tid: (1.0, 0.01), http_client=httpx.AsyncClient())
    scanner = ArbScanner(settings=settings, poly_client=poly_client, sx_client=sx_client, executor=executor)
    scanner.update_pairs([expired_pair, active_pair])
    assert set(scanner.get_poly_token_ids()) == {"tok-old", "tok-live"}

    pruned = scanner.prune_expired_pairs(now_ts=now)
    assert pruned == 1
    assert scanner.get_poly_token_ids() == ["tok-live"]
    assert scanner.get_sx_market_hashes() == ["0xlive"]

    matcher = HybridMatcher(settings=settings, poly_client=poly_client, sx_client=sx_client)
    matcher.last_discovery_ts = now - 3.0
    dash = DashboardState(settings=settings, scanner=scanner, executor=executor, matcher=matcher)
    snap = dash.build_snapshot()
    assert snap["status"]["active_sports_count"] == 23
    assert snap["status"]["active_leagues_count"] == 66
    assert snap["status"]["tracked_pairs_count"] == 1
    assert snap["status"]["ws_sockets_open"] == 3
    assert snap["family_counts"]["BTTS"] == 1
    assert snap["markets"][0]["market_family"] == "BTTS"
    assert snap["markets"][0]["verified_by"] == "deterministic"

    asyncio.run(executor.close())
    asyncio.run(poly_client.close())
    asyncio.run(sx_client.close())
