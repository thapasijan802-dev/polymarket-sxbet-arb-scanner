from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from eth_account import Account
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings
from dashboard import DashboardState, create_dashboard_app
from executor import ArbExecutor
from report import generate_report
from scanner import ArbScanner
from venues.polymarket import PolymarketClient
from venues.sxbet import SXBetClient


def _make_state(tmp_path: Path, *, admin_pin: str = "482910") -> DashboardState:
    acct = Account.create()
    settings = Settings(
        dry_run=True,
        live_trading_enabled=False,
        min_net_margin=0.005,
        max_net_margin=0.08,
        min_stake_per_leg_usd=1.00,
        max_stake_per_leg_usd=5.00,
        max_total_stake_usd=10.00,
        max_daily_realized_loss_usd=5.00,
        max_slippage_bps=0.0,
        dashboard_admin_pin=admin_pin,
        poly_private_key=acct.key.hex(),
        poly_signature_type=3,
        poly_funder_address=acct.address,
        sx_private_key=acct.key.hex(),
        sx_api_key="test-sx-key",
        sx_safe_address=acct.address,
        sqlite_db_path=tmp_path / "dash.db",
        matched_pairs_json_path=tmp_path / "pairs.json",
        arbs_csv_path=tmp_path / "arbs.csv",
        trades_csv_path=tmp_path / "trades.csv",
    )
    poly_c = PolymarketClient()
    sx_c = SXBetClient()
    ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
    sc = ArbScanner(settings, poly_c, sx_c, executor=ex)
    return DashboardState(settings, sc, ex)


def test_kill_switch_persistence_and_admin_pin_protection(tmp_path: Path) -> None:
    st = _make_state(tmp_path, admin_pin="918273")
    st.executor.set_kill_switch(True, reason="UNHEDGED_CRITICAL test")
    assert st.executor.kill_switch_engaged is True
    assert st.executor.kill_switch_reason == "UNHEDGED_CRITICAL test"
    assert st.executor.kill_switch_ts > 0.0

    # Re-instantiate ArbExecutor -> persisted kill-switch state & reason restored
    ex2 = ArbExecutor(st.settings)
    assert ex2.kill_switch_engaged is True
    assert ex2.kill_switch_reason == "UNHEDGED_CRITICAL test"
    assert ex2.kill_switch_ts > 0.0

    app = create_dashboard_app(st)
    client = TestClient(app)

    # All mutating endpoints reject without Admin PIN
    for method, url, body in [
        ("post", "/api/mode", {"live": True}),
        ("post", "/api/kill-switch", {"engaged": False}),
        ("post", "/api/kill-switch/reset", {}),
        ("post", "/api/kill-switch/trip", {}),
        ("post", "/api/config", {"max_stake_per_leg_usd": 4.0}),
        ("post", "/api/preflight", {}),
        ("post", "/api/quarantine/clear", {}),
    ]:
        r = getattr(client, method)(url, json=body)
        assert r.status_code == 403, f"Expected 403 for {url}, got {r.status_code}"

    # Wrong PIN rejected
    assert client.post("/api/auth/unlock", json={"pin": "000000"}).status_code == 403

    # Valid PIN unlocks via HttpOnly cookie and allows reset
    assert client.post("/api/auth/unlock", json={"pin": "918273"}).status_code == 200
    r_reset = client.post("/api/kill-switch/reset", json={})
    assert r_reset.status_code == 200
    assert r_reset.json()["kill_switch_engaged"] is False

    # Also works via X-Admin-Pin header without cookie
    c2 = TestClient(app)
    r_trip = c2.post("/api/kill-switch/trip", json={}, headers={"X-Admin-Pin": "918273"})
    assert r_trip.status_code == 200 and r_trip.json()["kill_switch_engaged"] is True

    asyncio.run(st.executor.close())
    asyncio.run(ex2.close())
    asyncio.run(st.scanner.poly_client.close())
    asyncio.run(st.scanner.sx_client.close())


def test_bogus_over_8pct_roi_excluded_from_report_metrics(tmp_path: Path) -> None:
    db_path = tmp_path / "rep.db"
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            CREATE TABLE arb_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_key TEXT, sport TEXT, event_title TEXT, poly_outcome TEXT,
                sx_target_outcome_name TEXT, arb_start_ts REAL, arb_end_ts REAL,
                duration_ms REAL, peak_net_roi REAL, peak_net_margin REAL,
                max_exec_usd REAL, poly_ask REAL, sx_odds REAL,
                stake_poly_usd REAL, stake_sx_usd REAL, expected_profit_usd REAL
            )
            """
        )
        # Bogus 4106.62% outlier row (margin 97.6% > 8%)
        con.execute(
            "INSERT INTO arb_events (match_key, sport, event_title, duration_ms, peak_net_roi, peak_net_margin, max_exec_usd) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("bad:1:2", "soccer", "Olympique Marseille vs Levski Sofia", 500.0, 41.0662, 0.9762, 3.2),
        )
        # Legitimate 1.25% arb row
        con.execute(
            "INSERT INTO arb_events (match_key, sport, event_title, duration_ms, peak_net_roi, peak_net_margin, max_exec_usd) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("ok:1:2", "tennis", "Player A vs Player B", 800.0, 0.0125, 0.0123, 25.0),
        )
        con.commit()

    settings = Settings(
        min_net_margin=0.005,
        max_net_margin=0.08,
        sqlite_db_path=db_path,
        matched_pairs_json_path=tmp_path / "none.json",
        arbs_csv_path=tmp_path / "none.csv",
    )
    rep = generate_report(settings)
    assert rep.net_positive_windows == 1
    assert rep.peak_net_roi_pct == pytest.approx(1.25)


def test_live_preflight_dry_sign_and_config_bounds(tmp_path: Path) -> None:
    st = _make_state(tmp_path, admin_pin="555111")
    app = create_dashboard_app(st)
    client = TestClient(app)
    headers = {"X-Admin-Pin": "555111"}

    # Config bounds validation
    assert client.post("/api/config", json={"min_stake_per_leg_usd": 0.50}, headers=headers).status_code == 422
    assert client.post("/api/config", json={"max_stake_per_leg_usd": 30.0}, headers=headers).status_code == 422
    assert client.post("/api/config", json={"min_net_margin": 0.0005}, headers=headers).status_code == 422
    assert client.post("/api/config", json={"max_slippage_bps": 40.0}, headers=headers).status_code == 422

    r_ok = client.post(
        "/api/config",
        json={
            "min_stake_per_leg_usd": 1.0,
            "max_stake_per_leg_usd": 5.0,
            "min_net_margin": 0.005,
            "max_net_margin": 0.08,
            "max_daily_realized_loss_usd": 5.0,
            "max_slippage_bps": 10.0,
        },
        headers=headers,
    )
    assert r_ok.status_code == 200
    assert st.settings.max_slippage_bps == pytest.approx(10.0)

    # Dry-sign preflight for both Polymarket (sig_type=3) & SX Bet OBv3 EIP-712
    fake_clob = MagicMock()
    fake_clob.create_order.return_value = {"signature": "0xpoly_sig"}
    st.executor._clob_client = fake_clob

    import types
    fake_clob_pkg = types.ModuleType("py_clob_client_v2")
    fake_clob_types = types.ModuleType("py_clob_client_v2.clob_types")
    fake_clob_types.OrderArgs = lambda **kw: kw  # type: ignore[attr-defined]
    fake_clob_consts = types.ModuleType("py_clob_client_v2.order_builder.constants")
    fake_clob_consts.BUY = "BUY"  # type: ignore[attr-defined]
    fake_clob_ob = types.ModuleType("py_clob_client_v2.order_builder")

    fake_meta = {
        "domain": {
            "name": "SX Bet",
            "version": "6.0",
            "chainId": 4162,
            "verifyingContract": "0x1111111111111111111111111111111111111111",
        },
        "activeAsset": {"baseToken": "0x2222222222222222222222222222222222222222", "orderSizeMinimumBaseUnits": "1000000"},
        "oddsLadderStepSize": 25000000000000000,
    }

    async def _fake_get(url: str, *args, **kwargs):
        req = httpx.Request("GET", url)
        if "balance-v3" in url:
            return httpx.Response(200, json={"data": {"balances": [{"availableAmount": "11700000", "pendingAvailableAmount": "0"}]}}, request=req)
        return httpx.Response(200, json={"data": fake_meta}, request=req)

    with (
        patch.dict(
            sys.modules,
            {
                "py_clob_client_v2": fake_clob_pkg,
                "py_clob_client_v2.clob_types": fake_clob_types,
                "py_clob_client_v2.order_builder": fake_clob_ob,
                "py_clob_client_v2.order_builder.constants": fake_clob_consts,
            },
        ),
        patch.object(st.executor, "verify_geoblock_guard", new=AsyncMock(return_value={"blocked": False, "country": "AT"})),
        patch.object(st.executor, "refresh_poly_collateral_allowance", new=AsyncMock(return_value={"balance_usd": 6.20, "allowances_count": 4})),
        patch.object(st.executor.http, "get", side_effect=_fake_get),
    ):
        r_pf = client.post("/api/preflight", json={}, headers=headers)
    assert r_pf.status_code == 200
    pf = r_pf.json()
    assert pf["ready"] is True, f"Preflight failed: {pf}"
    assert pf["proxy_ok"] is True
    assert pf["poly_sign_ok"] is True
    assert pf["sx_sign_ok"] is True
    assert pf["poly_balance_usd"] == pytest.approx(6.20)
    assert pf["sx_balance_usd"] == pytest.approx(11.70)

    asyncio.run(st.executor.close())
    asyncio.run(st.scanner.poly_client.close())
    asyncio.run(st.scanner.sx_client.close())
