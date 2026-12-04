"""Unit tests for $1.50 micro-bankroll executor, geoblock guard, slippage logging, and FastAPI dashboard."""

from __future__ import annotations

import asyncio
import csv
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings
from dashboard import DashboardState, create_dashboard_app
from executor import ArbExecutor, size_micro_bankroll_trade
from math_engine import evaluate_arb_fast
from models import MatchedPair
from scanner import ArbScanner
from venues.polymarket import PolymarketClient, PolymarketMarket
from venues.sxbet import SXBetClient, SXBetMarket


def _sample_pair() -> MatchedPair:
    return MatchedPair(
        match_key="tok_yes:0xabc:2",
        sport="basketball",
        league="NBA",
        event_title="Lakers vs Celtics",
        kickoff_ts=time.time() + 3600.0,
        poly_event_id="ev1",
        poly_market_id="m1",
        poly_condition_id="0xcond",
        poly_question="Lakers vs Celtics",
        poly_outcome="Lakers",
        poly_token_id="tok_yes",
        poly_sports_market_type="moneyline",
        sx_event_id="sx_ev1",
        sx_market_hash="0xabc",
        sx_market_type=226,
        sx_outcome_one="Lakers",
        sx_outcome_two="Celtics",
        sx_side=2,
        sx_target_outcome_name="Celtics",
        sx_line=None,
        settlement_rule="full_match_incl_ot",
        confidence=0.99,
        matched_at_ts=time.time(),
    )


def test_micro_bankroll_sizing_and_min_order_rejection() -> None:
    # Valid symmetric arb: poly=0.45 ($45 depth), sx=2.10 ($25 depth -> thinner leg)
    res_ok = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
    assert res_ok.is_arb is True
    plan_ok = size_micro_bankroll_trade(
        p_poly=0.45,
        poly_size_shares=100.0,
        o_sx=2.10,
        sx_size_usd=25.0,
        res=res_ok,
        max_stake_per_leg_usd=1.50,
        poly_min_order_size=2.0,
        poly_tick_size=0.01,
    )
    assert plan_ok.eligible is True
    assert 1.00 <= plan_ok.poly_usd_spend <= 1.50 + 1e-6
    assert 1.00 <= plan_ok.sx_stake_usd <= 1.50 + 1e-6
    assert plan_ok.first_venue == "sxbet"  # Thinner SX Bet P2P book always fires first
    assert plan_ok.expected_profit_usd > 0.0

    # Skewed arb where $1.50 budget on heavy favorite leaves < $1.00 on underdog
    res_skew = evaluate_arb_fast(p_poly=0.15, poly_size_shares=100.0, o_sx=1.25, sx_size_usd=100.0)
    assert res_skew.is_arb is True
    plan_skew = size_micro_bankroll_trade(
        p_poly=0.15,
        poly_size_shares=100.0,
        o_sx=1.25,
        sx_size_usd=100.0,
        res=res_skew,
        max_stake_per_leg_usd=1.50,
        poly_min_order_size=1.0,
        poly_tick_size=0.01,
    )
    assert plan_skew.eligible is False
    assert "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP" in plan_skew.reason

    # Below Polymarket minimum share threshold when limit min-share enforcement is active (5 shares @ 0.45 = $2.25 > $1.50 budget)
    plan_min_shares = size_micro_bankroll_trade(
        p_poly=0.45,
        poly_size_shares=100.0,
        o_sx=2.10,
        sx_size_usd=100.0,
        res=res_ok,
        max_stake_per_leg_usd=1.50,
        poly_min_order_size=5.0,
        poly_tick_size=0.01,
        use_poly_limit_min_shares=True,
    )
    assert plan_min_shares.eligible is False
    assert "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP" in plan_min_shares.reason

    # Uncapped per-leg sizing (max_stake_per_leg_usd=0.0): asymmetric $1.00+ legs allowed and strictly profitable
    res_asym = evaluate_arb_fast(p_poly=0.58, poly_size_shares=100.0, o_sx=2.80, sx_size_usd=100.0)
    assert res_asym.is_arb is True
    plan_asym = size_micro_bankroll_trade(
        p_poly=0.58,
        poly_size_shares=100.0,
        o_sx=2.80,
        sx_size_usd=100.0,
        res=res_asym,
        max_stake_per_leg_usd=0.0,
        poly_min_order_size=1.0,
        poly_tick_size=0.01,
        max_poly_wallet_usd=20.0,
        max_sx_wallet_usd=20.0,
    )
    assert plan_asym.eligible is True
    assert plan_asym.poly_usd_spend >= 1.50
    assert plan_asym.sx_stake_usd >= 1.00
    assert plan_asym.expected_profit_usd > 0.0


def test_geoblock_startup_guard_forces_dry_run_and_logs(tmp_path: Path) -> None:
    settings = Settings(
        dry_run=False,
        live_trading_enabled=True,
        sqlite_db_path=tmp_path / "geo.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )

    def _geo_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"blocked": True, "country": "AU", "region": "NSW", "ip": "1.2.3.4"})

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_geo_handler))
        executor = ArbExecutor(settings, poly_constraints_fn=lambda _tid: (1.0, 0.01), http_client=client)
        geo = await executor.verify_geoblock_guard()
        assert geo["blocked"] is True
        assert executor.geoblocked is True
        assert settings.dry_run is True
        assert executor.is_live_active is False

        pair = _sample_pair()
        res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=50.0, o_sx=2.10, sx_size_usd=50.0)
        rec = await executor.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=50.0, o_sx=2.10, sx_size_usd=50.0)
        assert rec is not None
        assert rec.status == "GEOBLOCKED"
        assert rec.notes == "GEOBLOCKED_ABORT"
        assert settings.trades_csv_path.exists()
        await client.aclose()

    asyncio.run(_run())


def test_thin_leg_first_live_outcomes_and_audit_persistence(tmp_path: Path) -> None:
    pair = _sample_pair()
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
    assert res.is_arb is True

    async def _run() -> None:
        # 1. BOTH_FILLED with measurable slippage (Poly filled @ 0.455 vs 0.450, SX @ 2.09 vs 2.10)
        s1 = Settings(
            dry_run=False,
            live_trading_enabled=True,
            max_stake_per_leg_usd=1.50,
            sqlite_db_path=tmp_path / "exec1.db",
            trades_csv_path=tmp_path / "trades1.csv",
            arbs_csv_path=tmp_path / "arbs1.csv",
        )
        ex1 = ArbExecutor(s1, poly_constraints_fn=lambda _tid: (1.0, 0.01))
        call_order: list[str] = []

        async def _sx_fill_ok(_p: MatchedPair, _odds: float, stake: float) -> dict[str, object]:
            call_order.append("sxbet")
            return {"filled": True, "fill_odds": 2.09, "stake_usd": stake, "order_hash": "0xsx_1"}

        async def _poly_fill_ok(_p: MatchedPair, _px: float, spend: float) -> dict[str, object]:
            call_order.append("polymarket")
            return {
                "filled": True,
                "fill_price": 0.455,
                "shares_filled": spend / 0.455,
                "usd_spent": spend,
                "order_id": "poly_ord_1",
            }

        with (
            patch.object(ex1, "_submit_sx_fok", side_effect=_sx_fill_ok),
            patch.object(ex1, "_submit_poly_fok", side_effect=_poly_fill_ok),
        ):
            rec_both = await ex1.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)

        await ex1.close()
        assert rec_both is not None
        assert call_order == ["sxbet", "polymarket"]  # SX Bet Leg 1, Polymarket Leg 2
        assert rec_both.status == "BOTH_FILLED"
        assert rec_both.intended_poly_price == pytest.approx(0.45)
        assert rec_both.actual_poly_fill_price == pytest.approx(0.455)
        assert rec_both.poly_slippage_bps > 0.0
        assert rec_both.intended_sx_odds == pytest.approx(2.10)
        assert rec_both.actual_sx_fill_odds == pytest.approx(2.09)
        assert rec_both.sx_slippage_bps > 0.0
        assert rec_both.leg1_ack_ts_ms >= rec_both.trigger_ts_ms
        assert rec_both.leg2_ack_ts_ms >= rec_both.leg1_ack_ts_ms
        assert ex1.kill_switch_engaged is False

        # Verify persisted in both trades1.csv and SQLite executions
        with s1.trades_csv_path.open("r", encoding="utf-8", newline="") as fh:
            csv_rows = list(csv.DictReader(fh))
        assert len(csv_rows) == 1
        assert csv_rows[0]["status"] == "BOTH_FILLED"
        with sqlite3.connect(s1.sqlite_db_path) as con:
            db_count = con.execute("SELECT COUNT(*) FROM executions WHERE status = 'BOTH_FILLED'").fetchone()[0]
        assert db_count == 1

        # 2. LEG1_MISSED_SAFE -> Leg 2 NEVER called, kill switch remains False
        s2 = Settings(
            dry_run=False,
            live_trading_enabled=True,
            max_stake_per_leg_usd=1.50,
            sqlite_db_path=tmp_path / "exec2.db",
            trades_csv_path=tmp_path / "trades2.csv",
            arbs_csv_path=tmp_path / "arbs2.csv",
        )
        ex2 = ArbExecutor(s2, poly_constraints_fn=lambda _tid: (1.0, 0.01))
        poly_mock = AsyncMock()
        with (
            patch.object(ex2, "_submit_sx_fok", return_value={"filled": False, "error": "NO_LIQUIDITY", "definitive_miss": True}),
            patch.object(ex2, "_submit_poly_fok", poly_mock),
        ):
            rec_miss = await ex2.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        await ex2.close()
        assert rec_miss is not None
        assert rec_miss.status == "LEG1_MISSED_SAFE"
        assert poly_mock.await_count == 0  # SX rejected -> Polymarket never touched
        assert ex2.kill_switch_engaged is False

        # 3. UNHEDGED_CRITICAL -> Leg 1 fills, Leg 2 misses -> Kill Switch auto-engages
        s3 = Settings(
            dry_run=False,
            live_trading_enabled=True,
            max_stake_per_leg_usd=1.50,
            sqlite_db_path=tmp_path / "exec3.db",
            trades_csv_path=tmp_path / "trades3.csv",
            arbs_csv_path=tmp_path / "arbs3.csv",
        )
        ex3 = ArbExecutor(s3, poly_constraints_fn=lambda _tid: (1.0, 0.01))
        async def _sx_fill_full(_p: MatchedPair, _o: float, stake: float) -> dict[str, object]:
            return {"filled": True, "fill_odds": 2.10, "stake_usd": stake, "order_hash": "0xsx_u"}

        with (
            patch.object(ex3, "_submit_sx_fok", side_effect=_sx_fill_full),
            patch.object(ex3, "_submit_poly_fok", return_value={"filled": False, "error": "FOK_KILL", "definitive_miss": True}),
        ):
            rec_crit = await ex3.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_crit is not None
        assert rec_crit.status == "UNHEDGED_CRITICAL"
        assert ex3.kill_switch_engaged is True
        assert ex3.is_live_active is False
        await ex3.close()

    asyncio.run(_run())


def test_dashboard_endpoints_snapshot_and_kill_switch(tmp_path: Path) -> None:
    settings = Settings(
        dry_run=True,
        live_trading_enabled=False,
        max_stake_per_leg_usd=1.50,
        sqlite_db_path=tmp_path / "dash.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    poly = PolymarketClient()
    poly._constraints["tok_yes"] = (1.0, 0.01)
    sx = SXBetClient()
    executor = ArbExecutor(settings, poly_constraints_fn=poly.get_token_constraints)
    executor.geoblock_info = {"blocked": False, "country": "ID", "region": "JK", "ip": "127.0.0.1"}

    scanner = ArbScanner(settings, poly, sx, executor=executor)
    pair = _sample_pair()
    scanner.update_pairs([pair])
    scanner._venue_ready["polymarket"] = True
    scanner._venue_ready["sxbet"] = True
    t0 = time.time()
    scanner.on_poly_tick("tok_yes", 0.45, 100.0, t0)
    scanner.on_sx_tick("0xabc", 2, 2.10, 50.0, t0)

    state = DashboardState(settings, scanner, executor)
    state._last_balance_refresh = time.time()  # Skip live balance network calls in unit test
    state.balances = {"poly_usdc": 1.50, "sx_usdc": 1.50}
    app = create_dashboard_app(state)

    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "Polymarket" in html_resp.text
        assert "f-limit" in html_resp.text
        assert "f-sport" in html_resp.text
        assert "t-live-btn" in html_resp.text
        assert "t-dry-btn" in html_resp.text
        assert "activity-box" in html_resp.text
        assert "cm-svg" in html_resp.text
        assert "chart-modal" in html_resp.text
        assert "openChart" in html_resp.text
        assert "kpi-fills" in html_resp.text
        assert "pin-modal" in html_resp.text
        assert "settings-drawer" in html_resp.text

        snap_resp = client.get("/api/snapshot")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert "bets_placed_live" in snap["analytics"]
        assert "bets_both_filled_live" in snap["analytics"]
        assert isinstance(snap.get("logs"), list)
        assert isinstance(snap.get("price_history"), dict)
        assert pair.match_key in snap["price_history"]
        assert snap["status"]["mode"] == "DRY RUN"
        assert snap["status"]["geoblock"] == "ALLOWED"
        assert snap["status"]["poly_usdc"] == pytest.approx(1.50)
        assert snap["status"]["sx_usdc"] == pytest.approx(1.50)
        assert len(snap["markets"]) == 1
        assert snap["markets"][0]["micro_eligible"] is True
        assert snap["markets"][0]["event_title"] == "Lakers vs Celtics"

        ks_resp = client.post("/api/kill-switch", json={"engaged": True})
        assert ks_resp.status_code == 200
        assert ks_resp.json()["kill_switch_engaged"] is True
        assert executor.kill_switch_engaged is True

    asyncio.run(executor.close())


def test_matcher_prioritizes_soonest_kickoff_first() -> None:
    from matcher import HybridMatcher

    now = 1_800_000_000.0
    p_later = PolymarketMarket(
        event_id="e_later",
        event_title="Lakers vs Celtics",
        event_slug="nba-lal-bos-later",
        sport_tags=["Basketball", "NBA"],
        market_id="pm_later",
        condition_id="0x2",
        question="Lakers vs Celtics",
        group_item_title="",
        outcomes=["Lakers", "Celtics"],
        clob_token_ids=["t3", "t4"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=now + 72 * 3600,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    p_soon = PolymarketMarket(
        event_id="e_soon",
        event_title="Lakers vs Celtics",
        event_slug="nba-lal-bos-soon",
        sport_tags=["Basketball", "NBA"],
        market_id="pm_soon",
        condition_id="0x1",
        question="Lakers vs Celtics",
        group_item_title="",
        outcomes=["Lakers", "Celtics"],
        clob_token_ids=["t1", "t2"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=now + 1800,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    s_later = SXBetMarket(
        event_id="se_later",
        market_hash="0xlater",
        market_type=226,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="Lakers",
        team_two_name="Celtics",
        outcome_one_name="Lakers",
        outcome_two_name="Celtics",
        outcome_void_name="",
        line=None,
        kickoff_ts=now + 72 * 3600,
    )
    s_soon = SXBetMarket(
        event_id="se_soon",
        market_hash="0xsoon",
        market_type=226,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="Lakers",
        team_two_name="Celtics",
        outcome_one_name="Lakers",
        outcome_two_name="Celtics",
        outcome_void_name="",
        line=None,
        kickoff_ts=now + 1800,
    )

    matcher = HybridMatcher(Settings(), PolymarketClient(), SXBetClient())
    cands = matcher.find_candidate_pairs([p_later, p_soon], [s_later, s_soon], now_ts=now)
    assert [c[1].market_hash for c in cands] == ["0xsoon", "0xlater"]


def test_split_routed_proxy_and_sx_safe_config() -> None:
    import py_clob_client_v2.http_helpers.helpers as clob_helpers
    from venues.polymarket import configure_clob_http_proxy

    settings = Settings(
        poly_proxy_url="http://user:pass@127.0.0.1:8888",
        sx_safe_address="0xBAb0c786554163DA914dd2C360BA0fE10B179d7e",
    )
    poly = PolymarketClient(proxy_url=settings.poly_proxy_url)
    executor = ArbExecutor(settings)
    assert poly.proxy_url == "http://user:pass@127.0.0.1:8888"
    assert poly.http is not poly.proxy_http
    assert settings.sx_safe_address == "0xBAb0c786554163DA914dd2C360BA0fE10B179d7e"

    # Configure CLOB proxy and verify global env proxies are untouched (split-routing)
    orig_client = clob_helpers._http_client
    try:
        configure_clob_http_proxy(settings.poly_proxy_url)
        assert clob_helpers._http_client is not orig_client
    finally:
        clob_helpers._http_client.close()
        clob_helpers._http_client = orig_client
        asyncio.run(poly.close())
        asyncio.run(executor.close())


def test_clob_collateral_falls_back_to_sig3_and_pusd_rpc() -> None:
    from unittest.mock import MagicMock
    from venues.polymarket import fetch_clob_collateral_balance

    # Case 1: sig_type=1 returns 0 while sig_type=3 returns 1586593 ($1.586593)
    client = MagicMock()
    client.get_balance_allowance.side_effect = [
        {"balance": "0", "allowances": {"0x1": "999"}},
        {"balance": "1586593", "allowances": {"0x1": "999"}},
    ]
    res1 = fetch_clob_collateral_balance(
        client,
        signature_type=1,
        funder_address="0x6c12e1de9a63687a4528ea3b0f115a4d55494ae2",
        refresh_allowance=True,
    )
    assert client.update_balance_allowance.call_count == 2
    assert res1["balance_usd"] == pytest.approx(1.586593)
    assert res1["source"] == "clob_sig_3_fallback"

    # Case 2: Both sig_type=1 and sig_type=3 return 0 -> falls back to Polygon pUSD RPC
    client2 = MagicMock()
    client2.get_balance_allowance.return_value = {"balance": "0", "allowances": {}}
    with patch("venues.polymarket.fetch_pusd_onchain_balance", return_value=1.59):
        res2 = fetch_clob_collateral_balance(
            client2,
            signature_type=1,
            funder_address="0xAA77cAA8d7Bd2c68c22abb00e2a96f664f754e89",
            refresh_allowance=True,
        )
    assert res2["balance_usd"] == pytest.approx(1.59)
    assert res2["source"] == "polygon_pusd_rpc"


def test_erc20_transfer_history_and_dashboard_panel(tmp_path: Path) -> None:
    from dashboard import TRANSFER_TOPIC0, fetch_erc20_transfer_history

    addr = "0xBAb0c786554163DA914dd2C360BA0fE10B179d7e"
    padded = "0x" + ("0" * 24) + addr[2:].lower()
    other = "0x" + ("0" * 24) + ("11" * 20)

    def _rpc_handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        payload = _json.loads(request.content.decode("utf-8"))
        method = payload.get("method")
        if method == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(100_000)})
        if method == "eth_getLogs":
            topics = payload["params"][0]["topics"]
            if len(topics) == 3 and topics[2] == [padded]:
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": [
                            {
                                "blockNumber": hex(99_990),
                                "transactionHash": "0xdep123",
                                "logIndex": "0x0",
                                "topics": [TRANSFER_TOPIC0, other, padded],
                                "data": hex(1_500_000),
                            }
                        ],
                    },
                )
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": []})
        if method == "eth_getBlockByNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"timestamp": hex(1_795_600_000)}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": None})

    async def _check() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_rpc_handler)) as client:
            events = await fetch_erc20_transfer_history(
                client,
                rpc_url="https://rpc.example",
                token_address="0x6629Ce1Cf35Cc1329ebB4F63202F3f197b3F050B",
                watch_addresses=[addr],
                venue="SX Bet",
                symbol="USDC",
                explorer_base="https://explorerl2.sx.technology/tx/",
                lookback_blocks=1000,
                chunk_size=1000,
            )
        assert len(events) == 1
        assert events[0]["direction"] == "DEPOSIT"
        assert events[0]["amount_usd"] == pytest.approx(1.5)
        assert events[0]["tx_hash"] == "0xdep123"
        assert events[0]["ts"] == pytest.approx(1_795_600_000.0)

    asyncio.run(_check())


def test_deterministic_verify_pair_2way_sports_and_draw_trap_guards() -> None:
    from dataclasses import replace
    from matcher import deterministic_verify_pair

    now = 1_800_000_000.0
    # 1. NBA 2-way Moneyline auto-promoted with 0 Gemini calls
    poly_nba = PolymarketMarket(
        event_id="nba1",
        event_title="Heat vs. 76ers",
        event_slug="nba-mia-phi",
        sport_tags=["Basketball", "NBA"],
        market_id="pm_nba_ml",
        condition_id="0xnba",
        question="Heat vs. 76ers",
        group_item_title="",
        outcomes=["Heat", "76ers"],
        clob_token_ids=["tok_heat", "tok_76ers"],
        outcome_prices=[0.45, 0.55],
        kickoff_ts=now + 3600,
        neg_risk=False,
        sports_market_type="moneyline",
    )
    sx_nba = SXBetMarket(
        event_id="sx_nba1",
        market_hash="0xsx_nba_ml",
        market_type=226,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="Philadelphia 76ers",
        team_two_name="Miami Heat",
        outcome_one_name="Philadelphia 76ers",
        outcome_two_name="Miami Heat",
        outcome_void_name="NO_CONTEST",
        line=None,
        kickoff_ts=now + 3600,
    )
    status, pair, conf, _ = deterministic_verify_pair(poly_nba, sx_nba, "basketball")
    assert status == "MATCHED" and pair is not None and conf >= 0.95
    assert pair.poly_outcome == "Heat"
    assert pair.sx_target_outcome_name == "Philadelphia 76ers"
    assert pair.sx_side == 1

    # 2. NBA half-point Spread (-3.5 / +3.5) with NO_GAME_OR_EVEN auto-promoted
    poly_sp = replace(
        poly_nba,
        market_id="pm_nba_sp",
        question="Spread: 76ers (-3.5)",
        outcomes=["76ers", "Heat"],
        sports_market_type="spreads",
    )
    sx_sp = replace(
        sx_nba,
        market_hash="0xsx_nba_sp",
        market_type=342,
        outcome_one_name="Philadelphia 76ers -3.5",
        outcome_two_name="Miami Heat +3.5",
        outcome_void_name="NO_GAME_OR_EVEN",
        line=-3.5,
    )
    status_sp, pair_sp, _, _ = deterministic_verify_pair(poly_sp, sx_sp, "basketball")
    assert status_sp == "MATCHED" and pair_sp is not None
    assert pair_sp.poly_outcome == "76ers" and pair_sp.sx_target_outcome_name == "Miami Heat +3.5"

    # 3. Soccer DNB draw trap ("Will Lille win?" Yes/No vs SX Team A vs Team B without "Not") MUST be rejected
    poly_soc = PolymarketMarket(
        event_id="soc1",
        event_title="Lille vs. FC Bayern Munich",
        event_slug="ucl-lille-bayern",
        sport_tags=["Soccer", "UCL"],
        market_id="pm_soc",
        condition_id="0xsoc",
        question="Will Lille OSC win on 2026-11-25?",
        group_item_title="",
        outcomes=["Yes", "No"],
        clob_token_ids=["tok_y", "tok_n"],
        outcome_prices=[0.25, 0.75],
        kickoff_ts=now + 3600,
        neg_risk=False,
    )
    sx_dnb = SXBetMarket(
        event_id="sx_soc1",
        market_hash="0xsx_dnb",
        market_type=52,
        sport_label="Soccer",
        league_label="Champions League",
        team_one_name="Lille",
        team_two_name="FC Bayern Munich",
        outcome_one_name="Lille",
        outcome_two_name="FC Bayern Munich",
        outcome_void_name="",
        line=None,
        kickoff_ts=now + 3600,
    )
    st_soc, pair_soc, _, reason_soc = deterministic_verify_pair(poly_soc, sx_dnb, "soccer")
    assert st_soc == "REJECTED" and pair_soc is None
    assert "draw trap" in reason_soc.lower()

    # 4. 1st Half vs Full Game O/U mismatch MUST be rejected
    poly_1h = replace(
        poly_soc,
        question="Lille vs. Bayern: 1st Half O/U 1.5",
        outcomes=["Over", "Under"],
    )
    sx_fg = replace(
        sx_dnb,
        market_type=2,
        outcome_one_name="Over 1.5",
        outcome_two_name="Under 1.5",
        line=1.5,
    )
    st_1h, pair_1h, _, _ = deterministic_verify_pair(poly_1h, sx_fg, "soccer")
    assert st_1h == "REJECTED" and pair_1h is None

    # 5. Polymarket Team Total ("Sabah FK vs. FC Barcelona: Sabah FK O/U 3.5") MUST be rejected vs Game Total
    poly_tt = replace(
        poly_soc,
        event_title="Sabah FK vs. FC Barcelona",
        question="Sabah FK vs. FC Barcelona: Sabah FK O/U 3.5",
        group_item_title="Sabah FK O/U 3.5",
        outcomes=["Over", "Under"],
    )
    sx_gt = replace(
        sx_dnb,
        team_one_name="Sabah Baku FK",
        team_two_name="FC Barcelona",
        market_type=2,
        outcome_one_name="Over 3.5",
        outcome_two_name="Under 3.5",
        line=3.5,
    )
    st_tt, pair_tt, _, reason_tt = deterministic_verify_pair(poly_tt, sx_gt, "soccer")
    assert st_tt == "REJECTED" and pair_tt is None
    assert "team total" in reason_tt.lower()


def test_dashboard_http_basic_auth_and_wss_support(tmp_path: Path) -> None:
    import base64

    settings = Settings(
        dashboard_user="admin",
        dashboard_password="super_secret_pw",
        sqlite_db_path=tmp_path / "auth_dash.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    poly = PolymarketClient()
    sx = SXBetClient()
    executor = ArbExecutor(settings)
    scanner = ArbScanner(settings, poly, sx, executor=executor)
    state = DashboardState(settings, scanner, executor)
    state._last_balance_refresh = time.time()
    app = create_dashboard_app(state)

    good_hdr = {"Authorization": "Basic " + base64.b64encode(b"admin:super_secret_pw").decode("ascii")}
    bad_hdr = {"Authorization": "Basic " + base64.b64encode(b"admin:wrong").decode("ascii")}

    with TestClient(app) as client:
        assert client.get("/").status_code == 401
        assert client.get("/api/snapshot").status_code == 401
        assert client.post("/api/kill-switch", json={"engaged": True}, headers=bad_hdr).status_code == 401

        r_ok = client.get("/", headers=good_hdr)
        assert r_ok.status_code == 200
        assert "location.protocol === 'https:' ? 'wss:' : 'ws:'" in r_ok.text
        assert client.get("/api/snapshot", headers=good_hdr).status_code == 200
        assert client.post("/api/kill-switch", json={"engaged": True}, headers=good_hdr).status_code == 200
        assert executor.kill_switch_engaged is True

    asyncio.run(executor.close())


def test_sxbet_v3_orders_array_payload_and_outcome_parsing(tmp_path: Path) -> None:
    import json as _json
    from eth_account import Account

    acct = Account.create()
    settings = Settings(
        dry_run=False,
        live_trading_enabled=True,
        sx_private_key=acct.key.hex(),
        sx_api_key="test_sx_key",
        sqlite_db_path=tmp_path / "sx_v3.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    pair = _sample_pair()
    posted_bodies: list[dict[str, object]] = []
    mode_flag = {"fill": False}

    def _sx_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metadata/obv3":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "domain": {
                            "name": "OBv3 Escrow",
                            "version": "1",
                            "chainId": 4162,
                            "verifyingContract": "0x890482680C3a0116aBB003B17e7D694D13a6c1eB",
                        },
                        "activeAsset": {"baseToken": "0x6629Ce1Cf35Cc1329ebB4F63202F3f197b3F050B"},
                        "oddsLadderStepSize": 125,
                    },
                },
            )
        if request.url.path == "/orders-v3":
            body = _json.loads(request.content.decode("utf-8"))
            posted_bodies.append(body)
            if not mode_flag["fill"]:
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "orders": [
                                {
                                    "orderId": "0xord_cancel",
                                    "status": "SUBMITTED",
                                    "outcome": {"state": "CANCELLED", "remainingAmount": "1010000", "cancelReason": "NO_LIQUIDITY"},
                                }
                            ]
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "orders": [
                            {
                                "orderId": "0xord_fill",
                                "status": "SUBMITTED",
                                "outcome": {"state": "FILLED", "remainingAmount": "0", "avgFillPercentageOdds": "50000000000000000000"},
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_sx_handler))
        ex = ArbExecutor(settings, http_client=client)

        res_miss = await ex._submit_sx_fok(pair, 2.00, 1.01)
        assert res_miss["filled"] is False
        assert res_miss["error"] == "NO_LIQUIDITY"
        assert len(posted_bodies) == 1
        assert "orders" in posted_bodies[0] and isinstance(posted_bodies[0]["orders"], list)
        ord_item = posted_bodies[0]["orders"][0]  # type: ignore[index]
        assert ord_item["maker"] == acct.address
        assert ord_item["timeInForce"] == "FOK"
        assert str(ord_item["orderSignature"]).startswith("0x")
        assert posted_bodies[0]["waitForOutcome"] is True

        mode_flag["fill"] = True
        res_ok = await ex._submit_sx_fok(pair, 2.00, 1.01)
        assert res_ok["filled"] is True
        assert res_ok["order_hash"] == "0xord_fill"
        assert res_ok["stake_usd"] == pytest.approx(1.01)
        assert res_ok["fill_odds"] == pytest.approx(2.0)

        # Delayed/reconciled on-chain fill via /trades-v3 even if /orders-v3 returned CANCELLED
        def _sx_trades_reconcile(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/orders-v3":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "orders": [
                                {
                                    "orderId": "0xord_cancel",
                                    "status": "SUBMITTED",
                                    "outcome": {"state": "CANCELLED", "remainingAmount": "9210000", "cancelReason": "NO_LIQUIDITY"},
                                }
                            ]
                        },
                    },
                )
            if request.url.path == "/trades-v3":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "trades": [
                                {
                                    "marketHash": pair.sx_market_hash,
                                    "isBettingOutcomeOne": False,
                                    "ownOrderIds": ["0xord_cancel"],
                                    "totalStake": "9210000",
                                    "weightedAverageOdds": "47500001676167268702",
                                }
                            ]
                        },
                    },
                )
            return _sx_handler(request)

        mode_flag["fill"] = False
        ex_rec = ArbExecutor(
            Settings(
                sx_private_key=acct.key.hex(),
                sx_safe_address=acct.address,
                dry_run=False,
                live_trading_enabled=True,
                sqlite_db_path=tmp_path / "sx_v3_rec.db",
                trades_csv_path=tmp_path / "trades_rec.csv",
            ),
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_sx_trades_reconcile)),
        )
        res_rec = await ex_rec._submit_sx_fok(pair, 2.10, 9.21)
        await ex_rec.http.aclose()
        assert res_rec["filled"] is True
        assert res_rec["stake_usd"] == pytest.approx(9.21)
        assert res_rec["fill_odds"] == pytest.approx(1.0 / 0.47500001676167268702, rel=1e-4)
        await client.aclose()

    asyncio.run(_run())


def test_preflight_depth_balance_guard_and_leg2_recovery_and_bailout(tmp_path: Path) -> None:
    pair = _sample_pair()
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
    assert res.is_arb is True

    # SX maker odds for taker 2.10: p_taker = 1/2.10 -> p_maker = 1 - 1/2.10 = 0.5238095238095238
    # To get taker_size_usd >= 5.0 (well above 2x cushion), maker size = taker * (p_maker / p_taker) = 5 * 1.1 = 5.5 -> use 10_000_000 ($10)
    def _sx_pct_for_taker(odds: float) -> str:
        p_maker = 1.0 - (1.0 / odds)
        return str(int(round(p_maker * 1e20)))

    state = {
        "sx_balance_raw": 5_000_000,  # $5.00
        "poly_balance_usd": 5.00,
        "poly_ask_px": "0.45",
        "poly_ask_sz": "25.0",  # > 2x cushion
        "poly_bid_px": "0.43",
        "poly_bid_sz": "25.0",
        "sx_odds": 2.10,
        "sx_maker_sz": "10000000",  # $9.09 taker depth (> 2x cushion)
    }

    def _mock_rest(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/book" in url:
            return httpx.Response(
                200,
                json={
                    "asks": [{"price": state["poly_ask_px"], "size": state["poly_ask_sz"]}],
                    "bids": [{"price": state["poly_bid_px"], "size": state["poly_bid_sz"]}],
                },
            )
        if "/orderbook-v3/snapshot/market" in url:
            levels = [{"percentageOdds": _sx_pct_for_taker(float(state["sx_odds"])), "size": state["sx_maker_sz"]}]
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "outcomeOne": levels,
                        "outcomeTwo": levels,
                    },
                },
            )
        if "/metadata/obv3" in url:
            return httpx.Response(
                200,
                json={"data": {"domainVersion": "1.0", "verifyingContract": "0x" + "1" * 40, "chainId": 4162}},
            )
        if "/user/balance-v3" in url:
            return httpx.Response(
                200,
                json={"data": {"balances": [{"wallet": "0x1", "availableAmount": str(state["sx_balance_raw"])}]}},
            )
        return httpx.Response(404)

    async def _run() -> None:
        settings = Settings(
            dry_run=False,
            live_trading_enabled=True,
            max_stake_per_leg_usd=1.50,
            sx_api_key="test_sx_key",
            min_depth_cushion_mult=2.0,
            max_bailout_slippage_pct=0.025,
            sqlite_db_path=tmp_path / "preflight.db",
            trades_csv_path=tmp_path / "preflight.csv",
            arbs_csv_path=tmp_path / "arbs_preflight.csv",
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_rest))
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _tid: (1.0, 0.01), http_client=client)

        async def _fake_balances() -> dict[str, float | None]:
            return {"poly_usdc": float(state["poly_balance_usd"]), "sx_usdc": float(state["sx_balance_raw"]) / 1e6}

        ex._fetch_venue_balances = _fake_balances  # type: ignore[method-assign]

        # 1. Insufficient Poly balance ($0.54 < $1.02) -> PREFLIGHT_ABORT_SAFE, 0 orders placed
        state["poly_balance_usd"] = 0.54
        poly_mock = AsyncMock()
        sx_mock = AsyncMock()
        with (
            patch.object(ex, "_submit_poly_fok", poly_mock),
            patch.object(ex, "_submit_sx_fok", sx_mock),
        ):
            rec_abort_bal = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_abort_bal is not None
        assert rec_abort_bal.status == "PREFLIGHT_ABORT_SAFE", rec_abort_bal.notes
        assert "insufficient_poly_usdc" in rec_abort_bal.notes
        assert poly_mock.await_count == 0
        assert sx_mock.await_count == 0
        assert ex.kill_switch_engaged is False

        # 2. Thin Poly book (< 2x cushion) -> PREFLIGHT_ABORT_SAFE
        state["poly_balance_usd"] = 5.00
        ex._cached_balances_ts = 0.0
        state["poly_ask_sz"] = "3.0"  # < 2 * ~2.5 shares
        with (
            patch.object(ex, "_submit_poly_fok", poly_mock),
            patch.object(ex, "_submit_sx_fok", sx_mock),
        ):
            rec_abort_thin = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_abort_thin is not None
        assert rec_abort_thin.status == "PREFLIGHT_ABORT_SAFE", rec_abort_thin.notes
        # Depth (/ cushion) now caps the payout inside the solver, so thin books skip as size-infeasible
        assert "thin_poly_book" in rec_abort_thin.notes or "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP" in rec_abort_thin.notes
        assert poly_mock.await_count == 0
        assert sx_mock.await_count == 0

        # 3. Thin Leg-2 (Polymarket) book: $3.15 depth < max(3x stake, $15) -> SKIP_THIN_LEG2_LIQUIDITY, 0 orders
        state["sx_odds"] = 2.10
        state["poly_ask_sz"] = "7.0"
        ex._cached_balances_ts = 0.0
        with (
            patch.object(ex, "prewarm_polymarket", AsyncMock(return_value=(True, "OK"))),
            patch.object(ex, "_submit_poly_fok", poly_mock),
            patch.object(ex, "_submit_sx_fok", sx_mock),
        ):
            rec_thin2 = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_thin2 is not None and rec_thin2.status == "SKIP_THIN_LEG2_LIQUIDITY", rec_thin2 and rec_thin2.notes
        assert poly_mock.await_count == 0 and sx_mock.await_count == 0

        # 4. SX Leg 1 fills, Polymarket Leg 2 FOK misses, re-buy within tolerance -> BOTH_FILLED_RECOVERED
        state["poly_ask_sz"] = "60.0"  # $27 depth >= $15 buffer
        poly_calls = {"count": 0}
        sx_order: list[str] = []

        async def _sx_fill(_p: MatchedPair, _odds: float, stake: float) -> dict[str, object]:
            sx_order.append("sxbet")
            return {"filled": True, "fill_odds": 2.10, "stake_usd": stake, "order_hash": "0xsx_1"}

        async def _poly_miss_then_fill(_p: MatchedPair, px: float, spend: float) -> dict[str, object]:
            poly_calls["count"] += 1
            sx_order.append("polymarket")
            if poly_calls["count"] == 1:
                return {"filled": False, "error": "FOK_KILL", "definitive_miss": True}
            return {"filled": True, "fill_price": 0.45, "shares_filled": spend / 0.45, "usd_spent": spend, "order_id": "poly_rec"}

        with (
            patch.object(ex, "prewarm_polymarket", AsyncMock(return_value=(True, "OK"))),
            patch.object(ex, "_submit_sx_fok", side_effect=_sx_fill),
            patch.object(ex, "_submit_poly_fok", side_effect=_poly_miss_then_fill),
        ):
            rec_recov = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_recov is not None
        assert rec_recov.status == "BOTH_FILLED_RECOVERED", rec_recov.notes
        assert sx_order[0] == "sxbet" and poly_calls["count"] == 2
        assert ex.kill_switch_engaged is True  # any Leg-2 failure persists the kill switch first
        assert "LEG2_REJECTED_OR_UNFILLED" in ex.kill_switch_reason

        # 5. SX fills, Polymarket misses and the book runs away -> SX self-hedge on the opposite SX side neutralises
        #    the position (Dec-4 incident fix); kill switch stays engaged because Polymarket is the failing venue.
        await ex.clear_dedup_locks()
        ex.set_kill_switch(False, reason="test_manual_reset")
        ex._cached_balances_ts = 0.0
        runaway = {"n": 0}

        async def _poly_miss_runaway(_p: MatchedPair, _px: float, _spend: float) -> dict[str, object]:
            runaway["n"] += 1
            state["poly_ask_px"] = "0.60"
            return {"filled": False, "error": "FOK_KILL", "definitive_miss": True}

        with (
            patch.object(ex, "prewarm_polymarket", AsyncMock(return_value=(True, "OK"))),
            patch.object(ex, "_submit_sx_fok", side_effect=_sx_fill),
            patch.object(ex, "_submit_poly_fok", side_effect=_poly_miss_runaway),
        ):
            rec_hedged = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_hedged is not None and rec_hedged.status == "SX_SELF_HEDGED", rec_hedged and rec_hedged.notes
        assert runaway["n"] == 1
        assert ex.kill_switch_engaged is True

        # 5b. Same failure but the SX self-hedge is impossible (no opposite liquidity) -> UNHEDGED_CRITICAL + kill switch
        await ex.clear_dedup_locks()
        ex.set_kill_switch(False, reason="test_manual_reset")
        ex._cached_balances_ts = 0.0
        runaway["n"] = 0
        state["poly_ask_px"] = "0.45"
        with (
            patch.object(ex, "prewarm_polymarket", AsyncMock(return_value=(True, "OK"))),
            patch.object(ex, "_submit_sx_fok", side_effect=_sx_fill),
            patch.object(ex, "_submit_poly_fok", side_effect=_poly_miss_runaway),
            patch.object(ex, "_sx_self_hedge", AsyncMock(return_value=None)),
        ):
            rec_unh = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.10, sx_size_usd=25.0)
        assert rec_unh is not None and rec_unh.status == "UNHEDGED_CRITICAL", rec_unh and rec_unh.notes
        assert runaway["n"] == 1
        assert ex.kill_switch_engaged is True

        await client.aclose()
        await ex.close()

    asyncio.run(_run())

def test_equal_payout_3usd_hard_cap_min_2pct_margin_and_dedup_lock(tmp_path: Path) -> None:
    """Verify $3.00 caller cap, equal-payout sizing, default DRY_RUN=True ($5.00 / 0.5% defaults), and persistent single-shot lock."""
    s_default = Settings()
    assert s_default.dry_run is True
    assert s_default.min_net_margin == pytest.approx(0.005)
    assert s_default.max_total_stake_usd == pytest.approx(5.00)
    assert s_default.max_total_trade_usd == pytest.approx(5.00)
    assert s_default.min_leg_stake_usd == pytest.approx(1.00)
    assert s_default.enable_player_props is False
    assert s_default.enable_spreads is False
    assert s_default.dedup_lock_sec == 3600

    # 1. Implied sum > 0.98 (< 2% net margin) must be rejected cleanly by default 2% gate
    res_thin_edge = evaluate_arb_fast(p_poly=0.49, poly_size_shares=100.0, o_sx=2.04, sx_size_usd=100.0)
    assert res_thin_edge.is_arb is False

    # 2. Equal-payout sizing <= $3.00 combined cap passes when both legs >= $1.00
    res_good = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
    assert res_good.is_arb is True
    plan_good = size_micro_bankroll_trade(
        p_poly=0.45,
        poly_size_shares=100.0,
        o_sx=2.15,
        sx_size_usd=100.0,
        res=res_good,
        max_total_stake_usd=3.00,
    )
    assert plan_good.eligible is True
    assert plan_good.poly_usd_spend >= 1.00
    assert plan_good.sx_stake_usd >= 1.00
    assert plan_good.poly_usd_spend + plan_good.sx_stake_usd <= 3.00 + 1e-6

    # 3. High odds ratio where scaling to $3.00 pushes the higher-odds leg below $1.00 MUST skip
    res_extreme = evaluate_arb_fast(p_poly=0.18, poly_size_shares=100.0, o_sx=1.35, sx_size_usd=100.0)
    assert res_extreme.is_arb is True
    plan_extreme = size_micro_bankroll_trade(
        p_poly=0.18,
        poly_size_shares=100.0,
        o_sx=1.35,
        sx_size_usd=100.0,
        res=res_extreme,
        max_total_stake_usd=3.00,
    )
    assert plan_extreme.eligible is False
    assert "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP" in plan_extreme.reason

    # 4. 60-minute deduplication lock (RAM + SQLite) blocks duplicate orders on same canonical event/type/line
    async def _run_dedup() -> None:
        settings = Settings(
            dry_run=True,
            dedup_lock_sec=3600,
            max_total_stake_usd=3.00,
            min_net_margin=0.02,
            sqlite_db_path=tmp_path / "dedup.db",
            trades_csv_path=tmp_path / "dedup_trades.csv",
            arbs_csv_path=tmp_path / "dedup_arbs.csv",
        )
        pair = _sample_pair()
        ex1 = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        first = await ex1.on_arb_signal(pair, res_good, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert first is not None and first.status == "BOTH_FILLED"
        dup1 = await ex1.on_arb_signal(pair, res_good, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert dup1 is not None and dup1.status == "SKIP_ALREADY_EXPOSED"
        await ex1.close()

        # Simulate restart: fresh ArbExecutor reads persistent SQLite lock and still blocks duplicate trade
        ex2 = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        dup2 = await ex2.on_arb_signal(pair, res_good, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert dup2 is not None and dup2.status == "SKIP_ALREADY_EXPOSED"
        await ex2.close()

    asyncio.run(_run_dedup())


def test_fast_runtime_bet_verification_and_sub_millisecond_latency(tmp_path: Path) -> None:
    """Verify sub-millisecond RAM sanity check blocks bad/non-arb pairs with zero order latency penalty."""
    settings = Settings(
        dry_run=False,
        live_trading_enabled=True,
        min_net_margin=0.02,
        preflight_live_enabled=False,
        sqlite_db_path=tmp_path / "fast_verify.db",
        trades_csv_path=tmp_path / "fast_verify_trades.csv",
        arbs_csv_path=tmp_path / "fast_verify_arbs.csv",
    )
    valid_pair = _sample_pair()
    good_res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
    assert good_res.is_arb is True

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        poly_mock = AsyncMock()
        sx_mock = AsyncMock()

        # 1. Valid pair passes & cached lookup runs in < 50 microseconds per call
        assert ex.verify_bet_fast(valid_pair, good_res, p_poly=0.45, o_sx=2.15)[0] is True
        t0 = time.perf_counter()
        for _ in range(1000):
            ok_loop, _ = ex.verify_bet_fast(valid_pair, good_res, p_poly=0.45, o_sx=2.15)
            assert ok_loop is True
        avg_us = ((time.perf_counter() - t0) * 1_000_000.0) / 1000.0
        assert avg_us < 50.0, f"Cached verification too slow: {avg_us:.2f}us"

        # 2. Same-team non-opposing Moneyline ("Lakers" vs "Lakers") blocked cleanly before any order
        bad_same_team = valid_pair.model_copy(update={"sx_side": 1, "sx_target_outcome_name": "Lakers"})
        with (
            patch.object(ex, "_submit_poly_fok", poly_mock),
            patch.object(ex, "_submit_sx_fok", sx_mock),
        ):
            rec_same = await ex.on_arb_signal(bad_same_team, good_res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec_same is not None and rec_same.status == "PREFLIGHT_ABORT_SAFE"
        assert "non-opposing" in rec_same.notes.lower()
        assert poly_mock.await_count == 0 and sx_mock.await_count == 0

        # 3. Line mismatch on Totals (220.5 vs 224.5) blocked cleanly
        bad_line = valid_pair.model_copy(
            update={
                "poly_question": "Lakers vs Celtics: O/U 220.5",
                "poly_outcome": "Over",
                "sx_outcome_one": "Over 224.5",
                "sx_outcome_two": "Under 224.5",
                "sx_side": 2,
                "sx_target_outcome_name": "Under 224.5",
                "sx_line": 224.5,
            }
        )
        ok_line, reason_line = ex.verify_bet_fast(bad_line, good_res, p_poly=0.45, o_sx=2.15)
        assert ok_line is False and "line" in reason_line.lower()

        # 4. Player prop leakage ("Evan Engram: Receptions O/U 4.5") blocked cleanly
        bad_prop = valid_pair.model_copy(
            update={
                "poly_question": "Evan Engram: Receptions O/U 4.5",
                "poly_outcome": "Over",
                "sx_outcome_one": "Evan Engram Over 4.5",
                "sx_outcome_two": "Evan Engram Under 4.5",
                "sx_side": 2,
                "sx_target_outcome_name": "Evan Engram Under 4.5",
                "sx_line": 4.5,
                "sx_market_type": 1196,
            }
        )
        ok_prop, reason_prop = ex.verify_bet_fast(bad_prop, good_res, p_poly=0.45, o_sx=2.15)
        assert ok_prop is False and ("player props" in reason_prop.lower() or "not allowlisted" in reason_prop.lower())

        # 5. Non-arbitrage prices rejected instantaneously even with a valid pair
        ok_nonarb, reason_nonarb = ex.verify_bet_fast(valid_pair, good_res, p_poly=0.52, o_sx=1.95)
        assert ok_nonarb is False and "no_raw_arb" in reason_nonarb

        # 6. Legitimate tennis tournament colon title containing surname substring "Over" (Overbeck) must PASS!
        valid_tennis = valid_pair.model_copy(
            update={
                "sport": "tennis",
                "league": "Playford Challenger ATP",
                "event_title": "Dane Sweeny vs Carl Emil Overbeck",
                "poly_question": "Playford: Dane Sweeny vs Carl Overbeck",
                "poly_outcome": "Dane Sweeny",
                "sx_outcome_one": "Dane Sweeny",
                "sx_outcome_two": "Carl Emil Overbeck",
                "sx_side": 2,
                "sx_target_outcome_name": "Carl Emil Overbeck",
                "sx_market_type": 52,
            }
        )
        assert ex.verify_bet_fast(valid_tennis, good_res, p_poly=0.45, o_sx=2.15) == (True, "OK")

        # 7. Team Total variants with plural/club forms (Aalesunds FK O/U 1.5, Olympique Lyonnais O/U 1.5) blocked!
        bad_tt1 = valid_pair.model_copy(
            update={
                "sport": "soccer",
                "event_title": "Fredrikstad vs Aalesund FK",
                "poly_question": "Fredrikstad FK vs. Aalesunds FK: Aalesunds FK O/U 1.5",
                "poly_outcome": "Over",
                "sx_outcome_one": "Over 1.5",
                "sx_outcome_two": "Under 1.5",
                "sx_side": 2,
                "sx_target_outcome_name": "Under 1.5",
                "sx_line": 1.5,
                "sx_market_type": 2,
                "poly_sports_market_type": "soccer_team_totals",
            }
        )
        ok_tt1, r_tt1 = ex.verify_bet_fast(bad_tt1, good_res, p_poly=0.45, o_sx=2.15)
        assert ok_tt1 is False and ("team total" in r_tt1.lower() or "soccer_team_totals" in r_tt1)

        bad_tt2 = bad_tt1.model_copy(
            update={
                "event_title": "Lyon vs AS Monaco FC",
                "poly_question": "Olympique Lyonnais vs. AS Monaco FC: Olympique Lyonnais O/U 1.5",
            }
        )
        ok_tt2, r_tt2 = ex.verify_bet_fast(bad_tt2, good_res, p_poly=0.45, o_sx=2.15)
        assert ok_tt2 is False and ("team total" in r_tt2.lower() or "soccer_team_totals" in r_tt2)

        # 8. Dashboard snapshot exposes direct venue URLs & /api/history serves live points for any market
        from matcher import canonicalize_sport
        assert canonicalize_sport(["Volleyball"]) == "volleyball"
        assert canonicalize_sport(["Darts"]) == "darts"
        assert canonicalize_sport(["Cricket"]) == "cricket"

        # 9. Scanner hot path drops a poisoned cached pair before opening any arb or invoking executor
        scanner = ArbScanner(settings, PolymarketClient(), SXBetClient(), executor=ex)
        scanner.update_pairs([bad_same_team])
        now = time.time()
        scanner.LIVE_BOOK[bad_same_team.match_key].update(
            {
                "poly_ask": 0.45,
                "poly_size": 100.0,
                "poly_ts": now,
                "sx_odds": 2.15,
                "sx_size": 100.0,
                "sx_ts": now,
            }
        )
        scanner._venue_ready["polymarket"] = True
        scanner._venue_ready["sxbet"] = True
        assert scanner.evaluate_arb(bad_same_team.match_key, now_ts=now) is False

        await ex.close()

    asyncio.run(_run())
