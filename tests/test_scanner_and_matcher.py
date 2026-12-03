"""Unit tests for Polymarket/SX Bet parsing, matcher bucketing, scanner stale/ghost guards, and executor."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings
from executor import TradeExecutor
from matcher import (
    HybridMatcher,
    _is_poly_market_eligible,
    _is_sx_market_eligible,
    build_genai_client,
    canonicalize_sport,
    deterministic_verify_pair,
    normalize_name,
    init_sqlite_db,
    normalize_name,
    validate_canonical_pair,
)
from math_engine import evaluate_arb_fast
from models import MatchedPair
from scanner import ArbScanner
from venues.polymarket import PolymarketClient, PolymarketMarket, _extract_best_ask_from_levels
from venues.sxbet import SXBetClient, SXBetMarket, extract_sx_taker_best_sides


def _sample_pair(kickoff_offset_sec: float = 3600.0) -> MatchedPair:
    return MatchedPair(
        match_key="tok_yes:0xabc:2",
        sport="soccer",
        league="EPL",
        event_title="Arsenal vs Chelsea",
        kickoff_ts=time.time() + kickoff_offset_sec,
        poly_event_id="ev1",
        poly_market_id="m1",
        poly_condition_id="0xcond",
        poly_question="Will Arsenal win?",
        poly_outcome="Yes",
        poly_token_id="tok_yes",
        poly_sports_market_type="moneyline",
        sx_event_id="sx_ev1",
        sx_market_hash="0xabc",
        sx_market_type=1,
        sx_outcome_one="Arsenal",
        sx_outcome_two="Not Arsenal (Draw or Chelsea)",
        sx_side=2,
        sx_target_outcome_name="Not Arsenal (Draw or Chelsea)",
        sx_line=None,
        settlement_rule="90min_reg_time",
        confidence=0.98,
        matched_at_ts=time.time(),
    )


def test_polymarket_descending_asks_best_ask_is_last() -> None:
    asks = [
        {"price": "0.65", "size": "100"},
        {"price": "0.55", "size": "80"},
        {"price": "0.42", "size": "50"},
    ]
    best = _extract_best_ask_from_levels(asks)
    assert best == (0.42, 50.0)


def test_sx_maker_frame_side_inversion() -> None:
    # Makers in outcomeOne are backing Outcome 1 at p_maker=0.50 (stake 20 USDC)
    # -> Taker betting Outcome 2 (sx_side=2) gets odds 2.00 for 20 USDC taker stake.
    # Makers in outcomeTwo are backing Outcome 2 at p_maker=0.40 (stake 40 USDC)
    # -> Taker betting Outcome 1 (sx_side=1) gets p_taker=0.60 -> odds 1.6667 for 40*(0.6/0.4)=60 USDC.
    payload = {
        "outcomeOne": [{"percentageOdds": "50000000000000000000", "size": "20000000"}],
        "outcomeTwo": [{"percentageOdds": "40000000000000000000", "size": "40000000"}],
    }
    side1, side2 = extract_sx_taker_best_sides(payload)
    assert side1 is not None and side2 is not None
    assert side1[0] == pytest.approx(1.0 / 0.60, rel=1e-6)
    assert side1[1] == pytest.approx(60.0, rel=1e-6)
    assert side2[0] == pytest.approx(2.0, rel=1e-6)
    assert side2[1] == pytest.approx(20.0, rel=1e-6)


def test_matcher_normalization_and_bucketing() -> None:
    assert normalize_name("Manchester United FC") == "manchester united"
    assert normalize_name("Man Utd") == "manchester united"
    assert normalize_name("Paris SG") == "paris saint germain"
    assert canonicalize_sport(["Premier League"]) == "soccer"
    assert canonicalize_sport(["Football", "Premier League"]) == "soccer"
    assert canonicalize_sport(["Football", "NFL"]) == "american_football"
    assert canonicalize_sport(["Football", "NCAAF"]) == "american_football"
    assert canonicalize_sport(["Tennis", "ATP"]) == "tennis"
    assert canonicalize_sport(["Basketball", "NBA"]) == "basketball"

    now = 1_800_000_000.0
    poly_ok = PolymarketMarket(
        event_id="e1",
        event_title="Man Utd vs Chelsea",
        event_slug="epl-man-utd-chelsea",
        sport_tags=["Soccer", "EPL"],
        market_id="pm1",
        condition_id="0x1",
        question="Will Manchester United FC win?",
        group_item_title="Manchester United",
        outcomes=["Yes", "No"],
        clob_token_ids=["tok1", "tok2"],
        outcome_prices=[0.45, 0.55],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_ok = SXBetMarket(
        event_id="se1",
        market_hash="0xhash1",
        market_type=1,
        sport_label="Football",
        league_label="EPL",
        team_one_name="Manchester United",
        team_two_name="Chelsea FC",
        outcome_one_name="Manchester United",
        outcome_two_name="Not Manchester United",
        outcome_void_name="",
        line=None,
        kickoff_ts=now + 3900,
    )
    sx_whole_line = SXBetMarket(
        event_id="se1",
        market_hash="0xhash_whole",
        market_type=3,
        sport_label="Football",
        league_label="EPL",
        team_one_name="Manchester United",
        team_two_name="Chelsea FC",
        outcome_one_name="Over 2.0",
        outcome_two_name="Under 2.0",
        outcome_void_name="Exact 2 goals",
        line=2.0,
        kickoff_ts=now + 3900,
    )

    settings = Settings()
    matcher = HybridMatcher(settings, PolymarketClient(), SXBetClient())
    candidates = matcher.find_candidate_pairs([poly_ok], [sx_ok, sx_whole_line], now_ts=now)
    assert len(candidates) == 1
    assert candidates[0][1].market_hash == "0xhash1"


def test_scanner_stale_guard_ghost_wipe_and_lifespan(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=tmp_path / "test.db",
        arbs_csv_path=tmp_path / "arbs.csv",
        stale_tick_max_diff_sec=2.0,
        heartbeat_timeout_sec=15.0,
    )
    scanner = ArbScanner(settings, PolymarketClient(), SXBetClient())
    pair = _sample_pair(kickoff_offset_sec=3600.0)
    scanner.update_pairs([pair])
    scanner._venue_ready["polymarket"] = True
    scanner._venue_ready["sxbet"] = True

    t0 = time.time()
    # Stale skew (> 2.0s difference) must NOT trigger arb
    scanner.on_poly_tick("tok_yes", 0.40, 200.0, t0 - 3.0)
    scanner.on_sx_tick("0xabc", 2, 1.95, 200.0, t0)
    assert pair.match_key not in scanner._active_arbs

    # Fresh synchronized ticks open an arb window
    scanner.on_poly_tick("tok_yes", 0.40, 200.0, t0 + 0.1)
    assert pair.match_key in scanner._active_arbs

    # Reconnect wipe immediately closes the arb window and zeroes Poly fields
    scanner.wipe_venue("polymarket")
    assert pair.match_key not in scanner._active_arbs
    assert scanner.LIVE_BOOK[pair.match_key]["poly_ask"] == 0.0
    assert scanner._event_queue.qsize() == 1
    closed = scanner._event_queue.get_nowait()
    assert closed.duration_ms >= 0.0


def test_executor_strictly_disabled_in_phase_1() -> None:
    settings = Settings(dry_run=True)
    executor = TradeExecutor(settings)
    pair = _sample_pair()
    res = evaluate_arb_fast(0.40, 100.0, 1.95, 100.0)
    with pytest.raises(RuntimeError, match="DRY_RUN=True"):
        asyncio.run(executor.execute_fok_pair(pair, res))
    with pytest.raises(RuntimeError, match="DRY_RUN=True"):
        executor.sign_polymarket_eip712("tok_yes", 0.40, 50.0)


def test_build_genai_client_detects_vertex_aq_prefix() -> None:
    assert build_genai_client("") is None
    with patch("matcher.genai.Client") as mock_client:
        build_genai_client("AQ.Ab8RN6TestKey")
        mock_client.assert_called_once_with(api_key="AQ.Ab8RN6TestKey")

    with patch("matcher.genai.Client") as mock_client:
        build_genai_client("AQ.Ab8RN6TestVertexKey", use_vertexai=True)
        mock_client.assert_called_once_with(vertexai=True, api_key="AQ.Ab8RN6TestVertexKey")

    with patch("matcher.genai.Client") as mock_client:
        build_genai_client("AIzaSyTestStandardKey")
        mock_client.assert_called_once_with(api_key="AIzaSyTestStandardKey")


def test_polymarket_v2_position_ids_and_sx_snapshot_market_path() -> None:
    now = 1_800_000_000.0

    def _poly_handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("version") == "v2":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "ev2",
                        "title": "Team A vs Team B",
                        "slug": "team-a-b",
                        "startTime": str(int(now + 3600)),
                        "tags": [{"label": "Tennis"}],
                        "markets": [
                            {
                                "id": "m_v2",
                                "question": "Team A vs Team B",
                                "outcomes": '["Team A", "Team B"]',
                                "positionIds": ["pos_1", "pos_2"],
                                "outcomePrices": '["0.5", "0.5"]',
                                "active": True,
                                "closed": False,
                            }
                        ],
                    }
                ],
            )
        return httpx.Response(200, json=[])

    async def _check() -> None:
        poly_http = httpx.AsyncClient(transport=httpx.MockTransport(_poly_handler))
        poly = PolymarketClient(http_client=poly_http)
        markets = await poly.fetch_prematch_binary_markets(now_ts=now, include_v2=True)
        await poly_http.aclose()
        assert len(markets) == 1
        assert markets[0].clob_token_ids == ["pos_1", "pos_2"]

        seen_paths: list[str] = []

        def _sx_handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.url.path == "/orderbook-v3/snapshot/market":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "version": "10",
                            "outcomeOne": [{"percentageOdds": "50000000000000000000", "size": "10000000"}],
                            "outcomeTwo": [],
                        },
                    },
                )
            if request.url.path == "/user/realtime-token-v3/api-key":
                return httpx.Response(200, json={"status": {"code": 200}, "data": {"token": "jwt_tok_123"}})
            return httpx.Response(404)

        sx_http = httpx.AsyncClient(transport=httpx.MockTransport(_sx_handler))
        sx = SXBetClient(api_key="test_sx_key", http_client=sx_http)
        s1, s2, ver = await sx.fetch_orderbook_snapshot("0xhash")
        tok = await sx._fetch_realtime_token()
        await sx_http.aclose()
        assert "/orderbook-v3/snapshot/market" in seen_paths
        assert s1 is None and s2 == pytest.approx((2.0, 10.0), rel=1e-6)
        assert ver == "10"
        assert tok == "jwt_tok_123"

    asyncio.run(_check())


def test_scanner_telemetry_top3_tightest_spreads_and_stale_counters(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=tmp_path / "tel.db",
        arbs_csv_path=tmp_path / "tel.csv",
        stale_tick_max_diff_sec=2.0,
        heartbeat_timeout_sec=15.0,
    )
    scanner = ArbScanner(settings, PolymarketClient(), SXBetClient())
    pairs = []
    for idx in range(4):
        p = _sample_pair(kickoff_offset_sec=3600.0)
        p = p.model_copy(
            update={
                "match_key": f"tok_{idx}:0xhash_{idx}:2",
                "poly_token_id": f"tok_{idx}",
                "sx_market_hash": f"0xhash_{idx}",
            }
        )
        pairs.append(p)

    scanner.update_pairs(pairs)
    scanner._venue_ready["polymarket"] = True
    scanner._venue_ready["sxbet"] = True

    t0 = time.time()
    # Pair 0: stale skew -> skipped counter increments, excluded from live_two_sided_pairs
    scanner.on_poly_tick("tok_0", 0.40, 100.0, t0 - 5.0)
    scanner.on_sx_tick("0xhash_0", 2, 2.00, 100.0, t0)

    # Pairs 1..3: live non-stale quotes with decreasing tightness
    scanner.on_poly_tick("tok_1", 0.50, 100.0, t0)
    scanner.on_sx_tick("0xhash_1", 2, 1.95, 100.0, t0)
    scanner.on_poly_tick("tok_2", 0.42, 100.0, t0)
    scanner.on_sx_tick("0xhash_2", 2, 1.90, 100.0, t0)  # Tightest (arb)
    scanner.on_poly_tick("tok_3", 0.55, 100.0, t0)
    scanner.on_sx_tick("0xhash_3", 2, 1.80, 100.0, t0)

    snap = scanner.log_telemetry_snapshot(now_ts=t0 + 0.1)
    assert snap["total_pairs"] == 4
    assert snap["live_two_sided_pairs"] == 3
    assert snap["ticks_stale_skipped"] == 1
    assert snap["ticks_evaluated"] == 3
    top3 = snap["top_spreads"]
    assert len(top3) == 3
    assert top3[0]["match_key"] == "tok_2:0xhash_2:2"
    assert top3[0]["effective_total_cost"] < top3[1]["effective_total_cost"] < top3[2]["effective_total_cost"]

    # Counters reset after telemetry snapshot
    snap2 = scanner.build_telemetry_snapshot(now_ts=t0 + 0.2)
    assert snap2["ticks_evaluated"] == 0
    assert snap2["ticks_stale_skipped"] == 0


def test_tennis_set_handicap_rejects_sx_game_handicap() -> None:
    from matcher import deterministic_verify_pair

    now = 1_800_000_000.0
    pm = PolymarketMarket(
        event_id="ev_t1",
        event_title="Semen Pankin vs Petr Bar Biryukov",
        event_slug="tennis-pankin-biryukov",
        sport_tags=["Tennis"],
        market_id="pm_t1",
        condition_id="0xt1",
        question="Set Handicap: Semen Pankin (-1.5) vs Petr Bar Biryukov (+1.5)",
        group_item_title="",
        outcomes=["Semen Pankin", "Petr Bar Biryukov"],
        clob_token_ids=["tok_p", "tok_b"],
        outcome_prices=[0.4, 0.6],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="tennis_set_handicap",
    )
    sx_games = SXBetMarket(
        event_id="sx_t1",
        market_hash="0xsx_games",
        market_type=201,
        sport_label="Tennis",
        league_label="ITF",
        team_one_name="Semen Pankin",
        team_two_name="Petr Bar Biryukov",
        outcome_one_name="Semen Pankin -1.5",
        outcome_two_name="Petr Bar Biryukov +1.5",
        outcome_void_name="",
        line=1.5,
        kickoff_ts=now + 3600,
    )
    sx_sets = SXBetMarket(
        event_id="sx_t1",
        market_hash="0xsx_sets",
        market_type=866,
        sport_label="Tennis",
        league_label="ITF",
        team_one_name="Semen Pankin",
        team_two_name="Petr Bar Biryukov",
        outcome_one_name="Semen Pankin -1.5 (sets)",
        outcome_two_name="Petr Bar Biryukov +1.5 (sets)",
        outcome_void_name="",
        line=1.5,
        kickoff_ts=now + 3600,
    )
    vk_bad, _, _, rsn_bad = deterministic_verify_pair(pm, sx_games, "tennis")
    assert vk_bad == "REJECTED"
    assert "unit mismatch" in rsn_bad.lower() or "settlement_rule mismatch" in rsn_bad.lower()
    vk_ok, pair_ok, _, _ = deterministic_verify_pair(pm, sx_sets, "tennis")
    assert vk_ok == "MATCHED" and pair_ok is not None
    assert pair_ok.sx_target_outcome_name == "Petr Bar Biryukov +1.5 (sets)"

    # Reversed-sign handicap (where both legs end up same sign -1.5 / +1.5) must be REJECTED
    sx_sets_rev = dataclasses.replace(
        sx_sets,
        outcome_one_name="Semen Pankin +1.5 (sets)",
        outcome_two_name="Petr Bar Biryukov -1.5 (sets)",
    )
    vk_rev, pair_rev, _, _ = deterministic_verify_pair(pm, sx_sets_rev, "tennis")
    assert vk_rev == "REJECTED" and pair_rev is None

    # Verify Tennis Total Sets ("Over 2.5" / "Under 2.5") matches SX t=165 (sets), rejects t=166 (games),
    # and SX t=995 player props are filtered out.
    from matcher import _is_sx_market_eligible

    sx_prop = SXBetMarket(
        event_id="sx_p1",
        market_hash="0xprop",
        market_type=995,
        sport_label="Football",
        league_label="NFL",
        team_one_name="Detroit Lions",
        team_two_name="Chicago Bears",
        outcome_one_name="Tyler Conklin - Yes",
        outcome_two_name="Tyler Conklin - No",
        outcome_void_name="",
        line=None,
        kickoff_ts=now + 3600,
    )
    assert _is_sx_market_eligible(sx_prop, now) is False

    pm_sets_ou = PolymarketMarket(
        event_id="ev_t2",
        event_title="Da Silva vs Duran",
        event_slug="tennis-silva-duran",
        sport_tags=["Tennis"],
        market_id="pm_t2",
        condition_id="0xt2",
        question="Lucas Da Silva vs. Diego Duran: Total Sets O/U 2.5",
        group_item_title="",
        outcomes=["Over 2.5", "Under 2.5"],
        clob_token_ids=["tok_o", "tok_u"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="tennis_set_totals",
    )
    sx_sets_ou = SXBetMarket(
        event_id="sx_t2",
        market_hash="0xsx_ou_sets",
        market_type=165,
        sport_label="Tennis",
        league_label="Challenger",
        team_one_name="Lucas Andrade da Silva",
        team_two_name="Diego Duran",
        outcome_one_name="Over 2.5 (sets)",
        outcome_two_name="Under 2.5 (sets)",
        outcome_void_name="",
        line=2.5,
        kickoff_ts=now + 3600,
    )
    vk_ou, pair_ou, _, _ = deterministic_verify_pair(pm_sets_ou, sx_sets_ou, "tennis")
    assert vk_ou == "MATCHED" and pair_ou is not None


def test_hockey_two_way_and_inplay_tracking_until_end(tmp_path) -> None:
    """Verify 2-way KHL/NL Hockey matches cleanly, 3-way regulation is rejected, and started games stay tracked."""
    now = time.time()
    pm_khl = PolymarketMarket(
        event_id="ev_khl",
        event_title="HC Spartak Moscow vs Torpedo Nizhny Novgorod",
        event_slug="khl-spartak-torpedo",
        sport_tags=["Hockey", "KHL", "Russia"],
        market_id="pm_khl",
        condition_id="0xkhl",
        question="HC Spartak Moscow vs Torpedo Nizhny Novgorod",
        group_item_title="",
        outcomes=["Spartak Moscow", "Torpedo Nizhny Novgorod"],
        clob_token_ids=["tok_spartak", "tok_torpedo"],
        outcome_prices=[0.55, 0.45],
        kickoff_ts=now - 1800,  # Already in-play (30m past kickoff)
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_khl = SXBetMarket(
        event_id="sx_khl",
        market_hash="0xsx_khl",
        market_type=226,
        sport_label="Hockey",
        league_label="KHL",
        team_one_name="Spartak Moscow",
        team_two_name="Torpedo",
        outcome_one_name="Spartak Moscow",
        outcome_two_name="Torpedo",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now - 1800,
    )
    vk_khl, pair_khl, _, _ = deterministic_verify_pair(pm_khl, sx_khl, "hockey")
    assert vk_khl == "MATCHED" and pair_khl is not None
    assert pair_khl.sx_side == 2
    assert pair_khl.poly_token_id == "tok_spartak"

    # Reject 3-way / regulation Hockey markets cleanly
    pm_khl_3way = dataclasses.replace(pm_khl, question="HC Spartak Moscow vs Torpedo (3-Way Regulation)")
    vk_3way, _, _, reason_3way = deterministic_verify_pair(pm_khl_3way, sx_khl, "hockey")
    assert vk_3way == "REJECTED"
    # Rejected either by the explicit 3-way guard or (earlier) by strict REGULATION vs FULL_INCL_OT scope equality
    assert "3-way" in reason_3way.lower() or "regulation vs full_incl_ot" in reason_3way.lower()

    settings = Settings(
        gemini_api_key="",
        poly_fee_rate=0.05,
        sx_win_fee=0.01,
        min_net_margin=0.005,
        post_kickoff_track_sec=14400.0,
        prune_started_pairs=False,  # legacy in-play tracking mode
        sqlite_db_path=tmp_path / "db.sqlite",
        matched_pairs_json_path=tmp_path / "pairs.json",
        arbs_csv_path=tmp_path / "arbs.csv",
        trades_csv_path=tmp_path / "trades.csv",
    )

    async def _check() -> None:
        poly_c = PolymarketClient()
        sx_c = SXBetClient()
        try:
            await init_sqlite_db(settings.sqlite_db_path)
            matcher = HybridMatcher(settings, poly_c, sx_c)
            candidates = matcher.find_candidate_pairs([pm_khl], [sx_khl], now_ts=now)
            assert len(candidates) == 1
            await matcher._save_decision_and_pair(
                pair_id="pm_khl:0xsx_khl",
                poly_market_id=pm_khl.market_id,
                sx_market_hash=sx_khl.market_hash,
                status="MATCHED",
                confidence=0.98,
                reason="test",
                matched_pair=pair_khl,
                now_ts=now,
            )
            loaded = await matcher.load_active_pairs(now_ts=now)
            assert len(loaded) == 1

            scanner = ArbScanner(settings, poly_c, sx_c)
            scanner.update_pairs(loaded)
            scanner._venue_ready["polymarket"] = True
            scanner._venue_ready["sxbet"] = True
            scanner.on_poly_tick("tok_spartak", 0.50, 20.0, now)
            scanner.on_sx_tick("0xsx_khl", 2, 2.20, 20.0, now)
            assert scanner.evaluate_arb("tok_spartak:0xsx_khl:2", now_ts=now) is True

            # Past 4-hour post_kickoff_track_sec window -> stop evaluating & prune
            expired_now = now + 20000.0
            assert scanner.evaluate_arb("tok_spartak:0xsx_khl:2", now_ts=expired_now) is False
            assert await matcher.load_active_pairs(now_ts=expired_now) == []
        finally:
            await poly_c.close()
            await sx_c.close()

    asyncio.run(_check())


def test_player_prop_ou_cross_match_blocked() -> None:
    """Verify SX player prop O/U (e.g. t=1196) and Poly player props cannot pair with team totals or wrong players."""
    now = time.time()
    pm_team = PolymarketMarket(
        event_id="ev_det",
        event_title="Bears vs. Lions",
        event_slug="nfl-chi-det",
        sport_tags=["Football", "NFL"],
        market_id="pm_det",
        condition_id="0xdet",
        question="Bears vs. Lions: O/U 24.5",
        group_item_title="",
        outcomes=["Over", "Under"],
        clob_token_ids=["tok_o", "tok_u"],
        outcome_prices=[0.4, 0.6],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    pm_player = PolymarketMarket(
        event_id="ev_det2",
        event_title="Bears vs. Lions",
        event_slug="nfl-chi-det",
        sport_tags=["Football", "NFL"],
        market_id="pm_p",
        condition_id="0xp",
        question="Evan Engram: Receptions O/U 4.5",
        group_item_title="",
        outcomes=["Over", "Under"],
        clob_token_ids=["tok_po", "tok_pu"],
        outcome_prices=[0.4, 0.6],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_player = SXBetMarket(
        event_id="sx_det",
        market_hash="0xsx_player",
        market_type=1196,
        sport_label="Football",
        league_label="NFL",
        team_one_name="Detroit Lions",
        team_two_name="Chicago Bears",
        outcome_one_name="Kalif Raymond Over 24.5",
        outcome_two_name="Kalif Raymond Under 24.5",
        outcome_void_name="NO_CONTEST",
        line=24.5,
        kickoff_ts=now + 3600,
    )
    assert _is_sx_market_eligible(sx_player, now) is False
    assert _is_poly_market_eligible(pm_player, now) is False
    vk, pair, _, _ = deterministic_verify_pair(pm_team, sx_player, "american_football")
    assert vk == "REJECTED" and pair is None

    # Generic colon player prop ('Aaron Rodgers: Passing Attempts O/U 31.5') must never match game totals
    pm_pa = dataclasses.replace(pm_player, question="Aaron Rodgers: Passing Attempts O/U 31.5")
    sx_game_ou = dataclasses.replace(
        sx_player,
        market_hash="0xsx_game_ou",
        market_type=28,
        outcome_one_name="Over 31.5",
        outcome_two_name="Under 31.5",
        line=31.5,
    )
    assert _is_poly_market_eligible(pm_pa, now) is False
    vk_pa, pair_pa, _, _ = deterministic_verify_pair(pm_pa, sx_game_ou, "american_football")
    assert vk_pa == "REJECTED" and pair_pa is None

    # Abbreviated multi-signed spread ('Map Handicap: HT (-1.5) vs XMETA (+1.5)') must reject same-sign '-1.5' trap!
    pm_ht = PolymarketMarket(
        event_id="ev_ht",
        event_title="Hype Tech vs XMETA",
        event_slug="cs2-ht-xmeta",
        sport_tags=["Esports"],
        market_id="pm_ht",
        condition_id="0xht",
        question="Map Handicap: HT (-1.5) vs XMETA (+1.5)",
        group_item_title="",
        outcomes=["Hype Tech", "XMETA"],
        clob_token_ids=["tok_ht", "tok_xm"],
        outcome_prices=[0.4, 0.6],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_xm_minus = SXBetMarket(
        event_id="sx_ht",
        market_hash="0xsx_ht",
        market_type=342,
        sport_label="Esports",
        league_label="CS2",
        team_one_name="Hype Tech",
        team_two_name="XMETA",
        outcome_one_name="Hype Tech +1.5",
        outcome_two_name="XMETA -1.5",
        outcome_void_name="NO_CONTEST",
        line=1.5,
        kickoff_ts=now + 3600,
    )
    vk_ht, pair_ht, _, _ = deterministic_verify_pair(pm_ht, sx_xm_minus, "esports")
    assert vk_ht == "REJECTED" and pair_ht is None


def test_canonical_validator_rejects_stat_mismatches_and_non_opposing_sides() -> None:
    """Verify hard Python gate rejects Receptions vs Rec Yds, Over vs Over, and disabled spreads/props."""
    now = time.time()
    # 1. Receptions 4.5 vs Receiving Yards 4.5 even if player props ever enabled -> MUST reject on stat_type mismatch!
    pm_rec = PolymarketMarket(
        event_id="ev_nfl",
        event_title="Steelers vs. Broncos",
        event_slug="nfl-pit-den",
        sport_tags=["Football", "NFL"],
        market_id="pm_rec",
        condition_id="0xrec",
        question="Evan Engram: Receptions O/U 4.5",
        group_item_title="",
        outcomes=["Over", "Under"],
        clob_token_ids=["tok_ro", "tok_ru"],
        outcome_prices=[0.45, 0.55],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_rec_yds = SXBetMarket(
        event_id="sx_nfl",
        market_hash="0xsx_yds",
        market_type=1196,
        sport_label="Football",
        league_label="NFL",
        team_one_name="Pittsburgh Steelers",
        team_two_name="Denver Broncos",
        outcome_one_name="Evan Engram Over 4.5",
        outcome_two_name="Evan Engram Under 4.5",
        outcome_void_name="NO_CONTEST",
        line=4.5,
        kickoff_ts=now + 3600,
    )
    ok_prop_dis, reason_dis = validate_canonical_pair(pm_rec, sx_rec_yds, poly_idx=0, sx_side=2, allow_player_props=False)
    assert ok_prop_dis is False and "disabled" in reason_dis.lower()

    ok_stat, reason_stat = validate_canonical_pair(pm_rec, sx_rec_yds, poly_idx=0, sx_side=2, allow_player_props=True)
    assert ok_stat is False and "stat_type" in reason_stat.lower()

    # 2. Same-side non-opposing totals (Over vs Over) MUST be rejected!
    pm_gt = dataclasses.replace(pm_rec, question="Steelers vs. Broncos: O/U 44.5")
    sx_gt = dataclasses.replace(sx_rec_yds, market_type=28, outcome_one_name="Over 44.5", outcome_two_name="Under 44.5", line=44.5)
    ok_same, reason_same = validate_canonical_pair(pm_gt, sx_gt, poly_idx=0, sx_side=1)
    assert ok_same is False and "non-opposing" in reason_same.lower()
    ok_opp, _ = validate_canonical_pair(pm_gt, sx_gt, poly_idx=0, sx_side=2)
    assert ok_opp is True

    # 3. Same-side Moneyline (Team A vs Team A) rejected; opposing (Team A vs Team B) accepted
    pm_ml = PolymarketMarket(
        event_id="ev_nba",
        event_title="Heat vs 76ers",
        event_slug="nba-mia-phi",
        sport_tags=["Basketball", "NBA"],
        market_id="pm_ml",
        condition_id="0xml",
        question="Heat vs 76ers",
        group_item_title="",
        outcomes=["Heat", "76ers"],
        clob_token_ids=["tok_h", "tok_76"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_ml = SXBetMarket(
        event_id="sx_nba",
        market_hash="0xsx_ml",
        market_type=226,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="Miami Heat",
        team_two_name="Philadelphia 76ers",
        outcome_one_name="Miami Heat",
        outcome_two_name="Philadelphia 76ers",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now + 3600,
    )
    ok_ml_same, reason_ml_same = validate_canonical_pair(pm_ml, sx_ml, poly_idx=0, sx_side=1)
    assert ok_ml_same is False and "non-opposing" in reason_ml_same.lower()
    ok_ml_opp, _ = validate_canonical_pair(pm_ml, sx_ml, poly_idx=0, sx_side=2)
    assert ok_ml_opp is True


def test_team_and_city_normalization_for_cross_league_fixtures() -> None:
    """Verify NBA Spurs vs EPL Tottenham separation, city aliases (Moskva->Moscow), and Esports xXx tags."""
    now = time.time()

    # 1. NBA Lakers vs. Spurs must NOT be poisoned into 'tottenham hotspur'
    assert normalize_name("Spurs") == "spurs"
    assert normalize_name("San Antonio Spurs") == "san antonio spurs"
    pm_nba = PolymarketMarket(
        event_id="ev_nba_sas",
        event_title="Lakers vs. Spurs",
        event_slug="nba-lal-sas",
        sport_tags=["Basketball", "NBA"],
        market_id="pm_nba_sas",
        condition_id="0xnbasas",
        question="Lakers vs. Spurs",
        group_item_title="",
        outcomes=["Lakers", "Spurs"],
        clob_token_ids=["tok_lal", "tok_sas"],
        outcome_prices=[0.48, 0.52],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_nba = SXBetMarket(
        event_id="sx_nba_sas",
        market_hash="0xsx_nba_sas",
        market_type=226,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="San Antonio Spurs",
        team_two_name="L.A. Lakers",
        outcome_one_name="San Antonio Spurs",
        outcome_two_name="L.A. Lakers",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now + 3600,
    )
    vk_nba, pair_nba, _, reason_nba = deterministic_verify_pair(pm_nba, sx_nba, "basketball")
    assert vk_nba == "MATCHED", reason_nba
    assert pair_nba is not None
    # Poly outcome 0 ("Lakers") pairs with SX side 1 ("San Antonio Spurs")
    assert pair_nba.poly_outcome == "Lakers"
    assert pair_nba.sx_target_outcome_name == "San Antonio Spurs"

    # 2. KHL Moskva -> Moscow token translation
    assert normalize_name("CSKA Moskva") == "cska moscow"
    pm_khl = PolymarketMarket(
        event_id="ev_khl",
        event_title="Spartak Moscow vs. CSKA Moscow",
        event_slug="khl-spr-cska",
        sport_tags=["Hockey", "KHL"],
        market_id="pm_khl",
        condition_id="0xkhl",
        question="Spartak Moscow vs. CSKA Moscow",
        group_item_title="",
        outcomes=["Spartak Moscow", "CSKA Moscow"],
        clob_token_ids=["tok_sp", "tok_cs"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_khl = SXBetMarket(
        event_id="sx_khl",
        market_hash="0xsx_khl",
        market_type=226,
        sport_label="Hockey",
        league_label="KHL",
        team_one_name="HC Spartak Moscow",
        team_two_name="CSKA Moskva",
        outcome_one_name="HC Spartak Moscow",
        outcome_two_name="CSKA Moskva",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now + 3600,
    )
    ok_khl, reason_khl = validate_canonical_pair(pm_khl, sx_khl, poly_idx=0, sx_side=2)
    assert ok_khl is True, reason_khl

    # 3. Esports xXx wrapper stripping
    assert normalize_name("xXxMasterProMegaTeamxXx") == "masterpromegateam"
    assert normalize_name("MasterProMegaTeam") == "masterpromegateam"

    # 4. WNCAA women's 'W' vs '(W)' subgroup alignment
    pm_w = PolymarketMarket(
        event_id="ev_w",
        event_title="Xavier Musketeers vs. Santa Clara Broncos (W)",
        event_slug="wncaa-xav-scu",
        sport_tags=["Basketball", "NCAA", "CWBB"],
        market_id="pm_w",
        condition_id="0xw",
        question="Xavier Musketeers vs. Santa Clara Broncos (W)",
        group_item_title="",
        outcomes=["Xavier Musketeers", "Santa Clara Broncos"],
        clob_token_ids=["tok_x", "tok_s"],
        outcome_prices=[0.4, 0.6],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_w = SXBetMarket(
        event_id="sx_w",
        market_hash="0xsx_w",
        market_type=226,
        sport_label="Basketball",
        league_label="WNCAA",
        team_one_name="Santa Clara Broncos W",
        team_two_name="Xavier Musketeers W",
        outcome_one_name="Santa Clara Broncos W",
        outcome_two_name="Xavier Musketeers W",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now + 3600,
    )
    vk_w, pair_w, _, reason_w = deterministic_verify_pair(pm_w, sx_w, "basketball")
    assert vk_w == "MATCHED" and pair_w is not None, reason_w

    # 5. Athletic Club == Athletic Bilbao & SX-driven /public-search parsing
    assert normalize_name("Athletic Club") == "athletic bilbao"
    assert normalize_name("Suwon Bluewings") == "suwon samsung bluewings"

    def _mock_search(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/public-search":
            return httpx.Response(
                200,
                json={
                    "events": [
                        {
                            "id": "ev_ps_1",
                            "title": "Kashiwa Reysol vs. Sanfrecce Hiroshima",
                            "slug": "j1-kas-hir",
                            "startTime": "2099-12-01T10:00:00Z",
                            "closed": False,
                            "tags": [{"label": "Soccer"}, {"label": "J-League"}],
                            "markets": [
                                {
                                    "id": "m_ps_1",
                                    "conditionId": "0xps1",
                                    "question": "Kashiwa Reysol vs. Sanfrecce Hiroshima: O/U 2.5",
                                    "outcomes": ["Over", "Under"],
                                    "clobTokenIds": ["tok_ps_o", "tok_ps_u"],
                                    "outcomePrices": ["0.5", "0.5"],
                                    "active": True,
                                    "closed": False,
                                }
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def _run_search() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_search))
        pm_c = PolymarketClient(http_client=client)
        found = await pm_c.search_events_for_queries(["Kashiwa Reysol"], now_ts=now, post_kickoff_track_sec=14400.0)
        assert len(found) == 1
        assert found[0].event_slug == "j1-kas-hir"
        assert found[0].market_id == "m_ps_1"
        await client.aclose()

    asyncio.run(_run_search())
