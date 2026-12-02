"""Polymarket Data API v2 + SX /trades-v3 reconciliation, trade_history ledger, and SX-first execution guards."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import active_bets
from active_bets import (
    backfill_trade_history,
    fetch_trade_history,
    parse_poly_v2_position,
    parse_poly_v2_trade,
    parse_sx_trade,
    reconcile_active_bets,
    resolve_sx_metadata,
)
from config import Settings
from executor import ArbExecutor, MicroSizePlan
from math_engine import evaluate_arb_fast
from models import MatchedPair

NOW = time.time()
POLY_USER = "0xpolyuser"
SX_USER = "0xsxuser"

# Shapes copied from live API responses (2026-12-02), addresses replaced
POS_1WIN = {
    "proxy_wallet": POLY_USER, "token_id": "tok1win", "condition_id": "0xc1win", "current_size": 5.1617, "avg_price": 0.6799,
    "entry_cost_usdc": 3.5099, "entry_fees_usdc": 0.05616, "total_cost_usdc": 3.56606, "current_price": 0.78,
    "current_value": 4.0261, "total_size": 5.1617, "realized_pnl": 0.0, "unrealized_pnl": 0.5161, "total_pnl": 0.5161,
    "status": "OPEN", "redeemable": False, "title": "Dota 2: 1win vs Froglings - Game 2 Winner",
    "slug": "dota2-1win-frogli-2026-12-02-game2", "event_slug": "dota2-1win-frogli-2026-12-02",
    "event_title": "Dota 2: 1win vs Froglings (BO3)", "outcome": "1win", "outcome_index": 0,
}
POS_REDEEM_WON = {
    "token_id": "tokwon", "condition_id": "0xcw", "current_size": 2.2727, "avg_price": 0.44, "total_cost_usdc": 1.0279,
    "current_price": 1.0, "status": "REDEEMABLE", "redeemable": True, "title": "Counter-Strike: Liquid vs MIBR (BO3)",
    "outcome": "Liquid", "total_pnl": 1.2448, "event_slug": "cs2-liq-mibr",
}
POS_GHOST = {"token_id": "tokghost", "current_size": 0.0, "status": "OPEN", "title": "ghost", "outcome": "x"}
POS_IDS_ONLY = {"position_ids": ["tokA", "tokB"], "outcome_index": 1, "current_size": 1.0, "avg_price": 0.5,
                "status": "OPEN", "title": "A vs B", "outcome": "B"}

SX_FROGLINGS_OPEN = {
    "tradeId": "0xtradefrog0000000000", "marketHash": "0xmkfrog", "isBettingOutcomeOne": False, "ownOrderIds": ["0xordfrog"],
    "totalStake": "1490000", "totalReturn": "5115879", "netTotalReturn": "5079243",
    "weightedAverageOdds": "29129041853416590000", "status": "LOCKED", "betTime": "2026-12-01T15:46:08.000Z",
    "gameTime": "2026-12-02T10:00:00.000Z", "settlement": None,
}
SX_GHOST = {**SX_FROGLINGS_OPEN, "tradeId": "0xghost", "totalStake": "0", "marketHash": "0xmkghost"}
SX_CANCELLED = {**SX_FROGLINGS_OPEN, "tradeId": "0xcanc", "status": "CANCELLED", "marketHash": "0xmkcanc"}
SX_SETTLED_WIN = {
    "tradeId": "0xtradeyfp00000000000", "marketHash": "0xmkyfp", "isBettingOutcomeOne": False, "ownOrderIds": ["0xordyfp"],
    "totalStake": "1320000", "totalReturn": "2974647", "netTotalReturn": "2958000",
    "weightedAverageOdds": "44374000000000000000", "status": "SETTLED", "betTime": "2026-12-01T17:50:23.000Z",
    "settlement": {"outcome": 2, "settleReturnAmount": "2958000"},
}
META = {
    "0xmkfrog": {"marketHash": "0xmkfrog", "type": 13372, "outcomeOneName": "1w Team", "outcomeTwoName": "Froglings",
                 "teamOneName": "1w Team", "teamTwoName": "Froglings", "sportLabel": "E Sports", "leagueLabel": "Dota 2", "line": None},
    "0xmkyfp": {"marketHash": "0xmkyfp", "type": 52, "outcomeOneName": "YFP Gaming", "outcomeTwoName": "Oafs",
                "teamOneName": "YFP Gaming", "teamTwoName": "Oafs", "sportLabel": "E Sports", "leagueLabel": "Valorant", "line": None},
}


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        dry_run=True, sqlite_db_path=tmp_path / "arb.db", trades_csv_path=tmp_path / "t.csv", arbs_csv_path=tmp_path / "a.csv",
        matched_pairs_json_path=tmp_path / "p.json", poly_funder_address=POLY_USER, sx_safe_address=SX_USER, sx_api_key="k",
    )
    base.update(kw)
    return Settings(**base)


def _venue_transport(*, poly_open: list[dict], poly_closed: list[dict], poly_trades: list[dict], sx_trades: list[dict],
                     meta: dict[str, dict], seen: list[str], markets_find_ok: bool = True) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen.append(req.url.path)
        if req.url.host == "data-api.polymarket.com":
            if not req.url.path.startswith("/v2/"):
                return httpx.Response(410, json={"error": "gone"})
            if req.url.path == "/v2/positions":
                rows = poly_closed if req.url.params.get("status") == "closed" else poly_open
                return httpx.Response(200, json={"data": rows, "pagination": {}})
            if req.url.path == "/v2/trades":
                return httpx.Response(200, json={"data": poly_trades, "pagination": {}})
        if "/trades-v3" in url:
            return httpx.Response(200, json={"status": "success", "data": {"trades": sx_trades}})
        if "/markets/find" in url:
            if not markets_find_ok:
                return httpx.Response(500)
            hashes = (req.url.params.get("marketHashes") or "").split(",")
            return httpx.Response(200, json={"status": "success", "data": [meta[h] for h in hashes if h in meta]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def test_poly_v2_position_and_trade_parsing() -> None:
    p = parse_poly_v2_position(POS_1WIN)
    assert p is not None and p["token_id"] == "tok1win" and p["status"] == "OPEN"
    assert p["current_size"] == pytest.approx(5.1617, abs=1e-3) and p["entry_cost_usdc"] == pytest.approx(3.56606, abs=1e-3)
    assert p["period_scope"] == "MAP_2"  # "Game 2 Winner" is a map-level market
    won = parse_poly_v2_position(POS_REDEEM_WON)
    assert won is not None and won["won"] is True and won["redeemable"] is True
    assert parse_poly_v2_position(POS_GHOST) is None
    ids_only = parse_poly_v2_position(POS_IDS_ONLY)
    assert ids_only is not None and ids_only["token_id"] == "tokB"
    t = parse_poly_v2_trade({"token_id": "tok1win", "side": "BUY", "size": 5.161765, "price": 0.68, "timestamp": 1796139971,
                             "title": "Dota 2: 1win vs Froglings - Game 2 Winner", "outcome": "1win", "transaction_hash": "0xtx"})
    assert t is not None and t["usd"] == pytest.approx(5.161765 * 0.68) and t["ts"] == 1796139971
    assert parse_poly_v2_trade({"size": 0, "price": 0.5}) is None


def test_sx_trade_parsing_metadata_labels_and_ghost_filter() -> None:
    leg = parse_sx_trade(SX_FROGLINGS_OPEN, META["0xmkfrog"])
    assert leg is not None
    assert leg["title"] == "Dota 2: 1w Team vs Froglings — Map 2 Winner (Froglings)"
    assert leg["outcome"] == "Froglings" and leg["stake_usd"] == pytest.approx(1.49)
    assert leg["avg_odds"] == pytest.approx(1 / 0.2912904185, rel=1e-4)
    assert leg["is_open"] is True and leg["settled"] is False and leg["realized_pnl"] is None
    assert leg["period_scope"] == "MAP_2"
    assert parse_sx_trade(SX_GHOST, None) is None
    assert parse_sx_trade(SX_CANCELLED, None) is None
    won = parse_sx_trade(SX_SETTLED_WIN, META["0xmkyfp"])
    assert won is not None and won["won"] is True and won["realized_pnl"] == pytest.approx(2.958 - 1.32)
    lost = parse_sx_trade({**SX_SETTLED_WIN, "settlement": {"outcome": 1}}, META["0xmkyfp"])
    assert lost is not None and lost["realized_pnl"] == pytest.approx(-1.32)
    void = parse_sx_trade({**SX_SETTLED_WIN, "settlement": {"outcome": 0}}, META["0xmkyfp"])
    assert void is not None and void["void"] is True and void["realized_pnl"] == 0.0


def test_sx_metadata_resolution_api_then_local_sqlite_fallback(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = settings.sqlite_db_path
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE matched_pairs (match_key TEXT, poly_token_id TEXT, sx_market_hash TEXT, sx_side INT, payload_json TEXT, kickoff_ts REAL, matched_at_ts REAL)")
        con.execute("INSERT INTO matched_pairs VALUES (?,?,?,?,?,?,?)", ("k", "t", "0xlocal", 2, json.dumps({
            "sx_market_hash": "0xlocal", "sx_market_type": 226, "sx_outcome_one": "Lakers", "sx_outcome_two": "Celtics",
            "event_title": "Lakers vs Celtics", "sport": "basketball", "league": "NBA", "sx_line": None}), 0, 0))
    active_bets._SX_META_CACHE.clear()
    seen: list[str] = []

    async def _run() -> dict[str, dict]:
        async with httpx.AsyncClient(transport=_venue_transport(poly_open=[], poly_closed=[], poly_trades=[], sx_trades=[],
                                                                  meta=META, seen=seen, markets_find_ok=False)) as http:
            return await resolve_sx_metadata(["0xlocal"], settings, http)

    meta = asyncio.run(_run())
    assert meta["0xlocal"]["teamOneName"] == "Lakers" and meta["0xlocal"]["type"] == 226

    async def _run2() -> dict[str, dict]:
        async with httpx.AsyncClient(transport=_venue_transport(poly_open=[], poly_closed=[], poly_trades=[], sx_trades=[],
                                                                  meta=META, seen=seen)) as http:
            return await resolve_sx_metadata(["0xmkfrog"], settings, http)

    assert asyncio.run(_run2())["0xmkfrog"]["type"] == 13372


# ---------------------------------------------------------------------------
# Active Bets reconciliation
# ---------------------------------------------------------------------------


def test_reconcile_active_bets_v2_pairs_hedge_and_drops_ghosts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    active_bets._SX_META_CACHE.clear()
    seen: list[str] = []
    transport = _venue_transport(
        poly_open=[POS_1WIN, POS_REDEEM_WON, POS_GHOST], poly_closed=[], poly_trades=[],
        sx_trades=[SX_FROGLINGS_OPEN, SX_GHOST, SX_CANCELLED, SX_SETTLED_WIN], meta=META, seen=seen,
    )

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=transport) as http:
            return await reconcile_active_bets(settings, http)

    data = asyncio.run(_run())
    assert all(p.startswith("/v2/") for p in seen if p in {"/positions", "/trades", "/closed-positions"} or p.startswith("/v2"))
    assert "/positions" not in seen and "/closed-positions" not in seen
    assert data["poly_fetch_ok"] and data["sx_fetch_ok"]
    assert data["open_count"] == 1  # ghost $0 + cancelled excluded; settled moved out
    card = data["active_bets"][0]
    assert card["poly_leg"]["outcome"] == "1win" and card["sx_leg"]["outcome"] == "Froglings"
    assert card["event_title"] == "Dota 2: 1w Team vs Froglings — Map 2 Winner"
    assert card["hedge_badge"] == "HEDGED ARB"
    assert card["total_risked_usd"] == pytest.approx(3.57 + 1.49, abs=0.01)
    assert card["polymarket_payout_usd"] == pytest.approx(5.16, abs=0.01)
    assert card["sx_payout_usd"] == pytest.approx(5.08, abs=0.01)
    assert card["locked_net_profit_usd"] == pytest.approx(5.08 - 5.06, abs=0.02)
    results = {r["title"]: r["result"] for r in data["recently_settled"]}
    assert results["Valorant: YFP Gaming vs Oafs — Match Winner (Oafs)"] == "WON"
    assert any(r["venue"] == "Polymarket" and r["result"].startswith("WON") for r in data["recently_settled"])
    assert all("0x" not in c["event_title"] for c in data["active_bets"])


# ---------------------------------------------------------------------------
# trade_history ledger
# ---------------------------------------------------------------------------


def _pair(sport: str = "basketball", key: str = "nba") -> MatchedPair:
    return MatchedPair(
        match_key=f"tok-{key}:0x{key}:2", sport=sport, league="NBA", event_title="Team Alpha vs Team Beta",
        kickoff_ts=time.time() + 6 * 3600, poly_event_id="e", poly_market_id=f"pm-{key}", poly_condition_id=f"0xc-{key}",
        poly_question="Team Alpha vs. Team Beta", poly_outcome="Team Alpha", poly_token_id=f"tok-{key}",
        poly_sports_market_type="moneyline", sx_event_id="se", sx_market_hash=f"0x{key}",
        sx_market_type=226 if sport != "esports" else 52, sx_outcome_one="Team Alpha", sx_outcome_two="Team Beta",
        sx_side=2, sx_target_outcome_name="Team Beta", sx_line=None, settlement_rule="t", confidence=0.99, matched_at_ts=time.time(),
    )


def test_trade_history_persists_dry_run_and_hides_skips_by_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pair = _pair()
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "BOTH_FILLED"
        dup = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert dup is not None and dup.status == "SKIP_ALREADY_EXPOSED"
        await ex.close()

    asyncio.run(_run())
    rows = fetch_trade_history(settings.sqlite_db_path, "dry_run", 50)
    assert len(rows) == 1
    r = rows[0]
    assert r["settlement_status"] == "DRY_RUN_SIMULATED" and r["mode"] == "DRY_RUN"
    assert r["leg1_venue"] == "sxbet" and r["leg2_venue"] == "polymarket"
    assert r["leg1_selection_name"] == "Team Beta" and r["leg2_selection_name"] == "Team Alpha"
    assert r["sport"] == "basketball" and r["market_family"] == "" or r["market_family"] is not None
    assert r["total_risked_usd"] <= 5.0 + 1e-9 and r["guaranteed_profit_usd"] > 0
    assert r["timestamp_utc"].endswith("Z")
    all_rows = fetch_trade_history(settings.sqlite_db_path, "all", 50, include_not_executed=True)
    assert {x["settlement_status"] for x in all_rows} == {"DRY_RUN_SIMULATED", "NOT_EXECUTED"}


def test_backfill_from_venues_hedged_scope_mismatch_and_single_leg(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    active_bets._SX_META_CACHE.clear()
    poly_trades = [
        {"token_id": "tok1win", "side": "BUY", "size": 5.161765, "price": 0.68, "timestamp": 1796139971,
         "title": "Dota 2: 1win vs Froglings - Game 2 Winner", "outcome": "1win", "transaction_hash": "0xpolytx1win0000"},
        {"token_id": "tokyfp", "side": "BUY", "size": 3.037736, "price": 0.53, "timestamp": 1796147428,
         "title": "Valorant: YFP Gaming vs Oafs (BO3) - VCT Americas", "outcome": "YFP Gaming", "transaction_hash": "0xpolytxyfp00000"},
        {"token_id": "tokbb", "side": "BUY", "size": 5.784314, "price": 0.51, "timestamp": 1796184994,
         "title": "Counter-Strike: BetBoom Team vs Nemiga (BO3)", "outcome": "BetBoom Team", "transaction_hash": "0xpolytxbb000000"},
    ]
    pos_closed_yfp = {"token_id": "tokyfp", "current_size": 3.037736, "avg_price": 0.53, "total_cost_usdc": 1.61, "current_price": 0.0,
                      "status": "CLOSED", "title": "Valorant: YFP Gaming vs Oafs (BO3)", "outcome": "YFP Gaming", "total_pnl": -1.61}
    pos_bb = {"token_id": "tokbb", "current_size": 5.7802, "avg_price": 0.51, "total_cost_usdc": 2.95, "current_price": 0.55,
              "status": "OPEN", "title": "Counter-Strike: BetBoom Team vs Nemiga (BO3)", "outcome": "BetBoom Team", "total_pnl": 0.2}
    seen: list[str] = []
    transport = _venue_transport(
        poly_open=[POS_1WIN, pos_bb], poly_closed=[pos_closed_yfp], poly_trades=poly_trades,
        sx_trades=[SX_FROGLINGS_OPEN, {**SX_SETTLED_WIN, "betTime": "2026-12-01T17:50:23.000Z"}, SX_GHOST], meta=META, seen=seen,
    )

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=transport) as http:
            return await backfill_trade_history(settings, http)

    out = asyncio.run(_run())
    assert out["rows"] == 3
    rows = {r["event_title"].split(" (Poly")[0]: r for r in fetch_trade_history(settings.sqlite_db_path, "live", 50)}
    frog = rows["1w Team vs Froglings"]
    assert frog["settlement_status"] == "HEDGED_OPEN" and frog["leg2_venue"] == "polymarket"
    assert frog["leg1_selection_name"] == "Froglings" and frog["leg2_selection_name"] == "1win"
    assert frog["total_risked_usd"] == pytest.approx(1.49 + 5.161765 * 0.68, abs=0.01)
    yfp = rows["YFP Gaming vs Oafs"]
    assert yfp["settlement_status"] == "HEDGED_SETTLED"
    assert yfp["realized_pnl_usd"] == pytest.approx((2.958 - 1.32) + (-1.61), abs=0.01)
    bb = rows["Counter-Strike: BetBoom Team vs Nemiga (BO3)"]
    assert bb["settlement_status"] == "UNHEDGED_FAILED" and "no SX Bet hedge" in bb["error_reason"]


def test_backfill_flags_series_vs_map_scope_mismatch(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    active_bets._SX_META_CACHE.clear()
    meta = {"0xmknip": {"marketHash": "0xmknip", "type": 13372, "outcomeOneName": "NIP", "outcomeTwoName": "Natus Vincere",
                        "teamOneName": "NIP", "teamTwoName": "Natus Vincere", "sportLabel": "E Sports", "leagueLabel": "CS2"}}
    sx = {**SX_SETTLED_WIN, "tradeId": "0xtradenip000000000", "marketHash": "0xmknip", "betTime": "2026-11-30T11:06:00.000Z"}
    poly = [{"token_id": "toknip", "side": "BUY", "size": 3.33, "price": 0.3, "timestamp": 1796036823,
             "title": "Counter-Strike: NIP vs Natus Vincere (BO3) - PGL Major", "outcome": "NIP", "transaction_hash": "0xtxnip"}]
    seen: list[str] = []
    transport = _venue_transport(poly_open=[], poly_closed=[], poly_trades=poly, sx_trades=[sx], meta=meta, seen=seen)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=transport) as http:
            await backfill_trade_history(settings, http)

    asyncio.run(_run())
    r = fetch_trade_history(settings.sqlite_db_path, "live", 10)[0]
    assert r["settlement_status"] == "UNHEDGED_FAILED" and "SCOPE MISMATCH" in r["error_reason"]


# ---------------------------------------------------------------------------
# Execution guards: BLOCKED_SPORTS, SKIP_THIN_LEG2_LIQUIDITY, SX-first
# ---------------------------------------------------------------------------


def test_blocked_sports_esports_never_executes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from config import get_settings

    monkeypatch.setenv("BLOCKED_SPORTS", "esports, Table_Tennis")
    get_settings.cache_clear()
    try:
        assert get_settings().blocked_sports == frozenset({"esports", "table_tennis"})
    finally:
        get_settings.cache_clear()
    settings = _settings(tmp_path, blocked_sports=frozenset({"esports"}))
    pair = _pair("esports", "cs")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        poly, sx = AsyncMock(), AsyncMock()
        with patch.object(ex, "_submit_poly_fok", poly), patch.object(ex, "_submit_sx_fok", sx):
            assert await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0) is None
        assert poly.await_count == 0 and sx.await_count == 0
        assert ex.is_sport_blocked(_pair("basketball", "nb")) is False
        await ex.close()

    asyncio.run(_run())


def test_skip_thin_leg2_liquidity_dry_run_and_live_book(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pair = _pair(key="thin")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=20.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(settings, poly_constraints_fn=lambda _t: (1.0, 0.01))
        rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=20.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "SKIP_THIN_LEG2_LIQUIDITY"  # $9.00 < max(3x stake, $15)
        assert ex.leg2_depth_required_usd(2.0) == pytest.approx(15.0)
        assert ex.leg2_depth_required_usd(6.0) == pytest.approx(18.0)

        plan = MicroSizePlan(eligible=True, reason="OK", first_venue="sxbet", second_venue="polymarket", payout_shares=5.4,
                             poly_limit_price=0.45, poly_usd_spend=2.40, sx_min_taker_odds=2.15, sx_stake_usd=2.50, expected_profit_usd=0.3)
        thin = {"best_ask_price": 0.45, "asks": [(0.45, 10.0), (0.46, 5.0)]}
        deep = {"best_ask_price": 0.45, "asks": [(0.45, 30.0), (0.46, 20.0), (0.60, 500.0)]}
        with patch.object(ex, "_fetch_poly_book_summary", AsyncMock(return_value=thin)):
            ok, why, _p, ts = await ex.final_leg2_check(pair, plan)
        assert not ok and why.startswith("SKIP_THIN_LEG2_LIQUIDITY") and time.time() - ts < 2.0
        with patch.object(ex, "_fetch_poly_book_summary", AsyncMock(return_value=deep)):
            ok2, why2, plan2, _ = await ex.final_leg2_check(pair, plan)
        assert ok2, why2
        assert 0.45 < plan2.poly_limit_price <= 0.47  # 1-2c cap above the ask
        worst_shares = plan2.poly_usd_spend / plan2.poly_limit_price
        assert worst_shares >= plan2.poly_usd_spend + plan2.sx_stake_usd  # cap never makes the hedge lose
        await ex.close()

    asyncio.run(_run())


def test_poly_leg2_cap_shrinks_when_margin_is_thin(tmp_path: Path) -> None:
    ex = ArbExecutor(_settings(tmp_path))
    plan = MicroSizePlan(eligible=True, reason="OK", first_venue="sxbet", second_venue="polymarket", payout_shares=5.0,
                         poly_limit_price=0.48, poly_usd_spend=2.40, sx_min_taker_odds=2.0, sx_stake_usd=2.50, expected_profit_usd=0.1)
    # 2.40/0.50 = 4.8 < 4.90 total; 2.40/0.49 = 4.898 < 4.90; only the bare ask keeps worst case >= 0
    assert ex.poly_leg2_limit_price(0.48, plan) == pytest.approx(0.48)
    roomy = MicroSizePlan(eligible=True, reason="OK", first_venue="sxbet", second_venue="polymarket", payout_shares=5.0,
                          poly_limit_price=0.40, poly_usd_spend=2.00, sx_min_taker_odds=2.0, sx_stake_usd=2.50, expected_profit_usd=0.4)
    assert ex.poly_leg2_limit_price(0.40, roomy) == pytest.approx(0.42)


def _live(tmp_path: Path, name: str) -> Settings:
    # No wallet addresses -> exchange-exposure check has nothing to fetch (it fails CLOSED when wallets are set but unreachable)
    return _settings(tmp_path, dry_run=False, live_trading_enabled=True, preflight_live_enabled=False,
                     poly_funder_address="", sx_safe_address="",
                     sqlite_db_path=tmp_path / f"{name}.db", trades_csv_path=tmp_path / f"{name}.csv")


def test_sx_first_order_and_sx_reject_never_touches_polymarket(tmp_path: Path) -> None:
    pair = _pair(key="sxf")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(_live(tmp_path, "sxf"), poly_constraints_fn=lambda _t: (1.0, 0.01))
        order: list[str] = []

        async def _sx(_p: MatchedPair, _o: float, stake: float) -> dict[str, Any]:
            order.append("sxbet")
            return {"filled": True, "fill_odds": 2.15, "stake_usd": stake, "order_hash": "0xs"}

        async def _poly(_p: MatchedPair, _px: float, spend: float) -> dict[str, Any]:
            order.append("polymarket")
            return {"filled": True, "fill_price": 0.45, "shares_filled": spend / 0.45, "usd_spent": spend, "order_id": "p"}

        with patch.object(ex, "_submit_sx_fok", side_effect=_sx), patch.object(ex, "_submit_poly_fok", side_effect=_poly):
            rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "BOTH_FILLED" and order == ["sxbet", "polymarket"]
        row = fetch_trade_history(ex.settings.sqlite_db_path, "live", 5)[0]
        assert row["settlement_status"] == "HEDGED_OPEN" and row["leg1_venue"] == "sxbet" and row["leg1_fill_status"] == "FILLED"
        await ex.close()

        ex2 = ArbExecutor(_live(tmp_path, "sxrej"), poly_constraints_fn=lambda _t: (1.0, 0.01))
        poly_mock = AsyncMock()
        with patch.object(ex2, "_submit_sx_fok", AsyncMock(return_value={"filled": False, "error": "NO_LIQUIDITY", "definitive_miss": True})), \
             patch.object(ex2, "_submit_poly_fok", poly_mock):
            rec2 = await ex2.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec2 is not None and rec2.status == "LEG1_MISSED_SAFE" and poly_mock.await_count == 0
        assert ex2.kill_switch_engaged is False
        await ex2.close()

    asyncio.run(_run())


def test_unconfirmed_sx_fill_is_unknown_exposure_not_clean_miss(tmp_path: Path) -> None:
    """Regression for 2026-12-02: an accepted order whose fill was not confirmed was logged LEG1_MISSED_SAFE."""
    pair = _pair(key="unk")
    res = evaluate_arb_fast(p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0, min_net_margin=0.005)

    async def _run() -> None:
        ex = ArbExecutor(_live(tmp_path, "unk"), poly_constraints_fn=lambda _t: (1.0, 0.01))
        poly_mock = AsyncMock()
        with patch.object(ex, "_submit_sx_fok", AsyncMock(return_value={"filled": False, "order_hash": "0xacc", "error": "unconfirmed state=none", "definitive_miss": False})), \
             patch.object(ex, "_submit_poly_fok", poly_mock):
            rec = await ex.on_arb_signal(pair, res, p_poly=0.45, poly_size_shares=100.0, o_sx=2.15, sx_size_usd=100.0)
        assert rec is not None and rec.status == "UNHEDGED_CRITICAL"
        assert ex.kill_switch_engaged is True and "LEG1_UNCONFIRMED_FILL" in ex.kill_switch_reason
        assert poly_mock.await_count == 0
        exposed, why = await ex.is_event_exposed(pair, "LIVE")
        assert exposed and "LOCKED_OPEN" in why
        await ex.close()

    asyncio.run(_run())


def test_backfill_flags_mismatched_player_props_and_bailout_round_trips(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    active_bets._SX_META_CACHE.clear()
    meta = {"0xmkray": {"marketHash": "0xmkray", "type": 1200, "outcomeOneName": "Ray Davis Over 4.5",
                        "outcomeTwoName": "Ray Davis Under 4.5", "teamOneName": "Buffalo Bills", "teamTwoName": "Kansas City Chiefs",
                        "sportLabel": "Football", "leagueLabel": "NFL", "line": 4.5}}
    sx = {**SX_SETTLED_WIN, "tradeId": "0xtraderay000000000", "marketHash": "0xmkray", "isBettingOutcomeOne": False,
          "ownOrderIds": ["0xordray"], "betTime": "2026-11-26T11:58:54.000Z"}
    poly = [
        {"token_id": "tokjc", "side": "BUY", "size": 2.72973, "price": 0.37, "timestamp": 1795694330,
         "title": "Jonah Coleman: Receptions O/U 4.5", "outcome": "Over", "transaction_hash": "0xtxjc"},
        {"token_id": "tokbb", "side": "BUY", "size": 5.115941, "price": 0.69, "timestamp": 1796189657,
         "title": "Counter-Strike: BetBoom Team vs Nemiga (BO3)", "outcome": "BetBoom Team", "transaction_hash": "0xtxbbbuy"},
        {"token_id": "tokbb", "side": "SELL", "size": 5.12, "price": 0.68, "timestamp": 1796189660,
         "title": "Counter-Strike: BetBoom Team vs Nemiga (BO3)", "outcome": "BetBoom Team", "transaction_hash": "0xtxbbsell"},
    ]
    db = settings.sqlite_db_path
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as con:  # the old bot paired these two legs in its executions table
        con.execute("CREATE TABLE executions (trade_id TEXT, mode TEXT, sx_order_hash TEXT, match_key TEXT)")
        con.execute("INSERT INTO executions VALUES ('t-ray','LIVE','0xordray','tokjc:0xmkray:2')")
    seen: list[str] = []
    transport = _venue_transport(poly_open=[], poly_closed=[], poly_trades=poly, sx_trades=[sx], meta=meta, seen=seen)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=transport) as http:
            await backfill_trade_history(settings, http)

    asyncio.run(_run())
    rows = {r["trade_id"]: r for r in fetch_trade_history(db, "live", 10)}
    ray = rows["t-ray"]
    assert ray["settlement_status"] == "UNHEDGED_FAILED" and "MISMATCHED LEGS" in ray["error_reason"]
    bb = next(r for r in rows.values() if "BetBoom" in r["event_title"])
    assert "Bailout" in bb["error_reason"]
    assert bb["realized_pnl_usd"] == pytest.approx(5.12 * 0.68 - 5.115941 * 0.69, abs=0.01)
