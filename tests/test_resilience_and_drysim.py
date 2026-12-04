"""Leak/recovery fixes, SQLite serialization, memory pruning, dry-run paper sizing, maker-taker simulation."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3
import threading
import time

import httpx
import pytest

from config import Settings
from executor import ArbExecutor, size_micro_bankroll_trade
from math_engine import HARD_MAX_TOTAL_TRADE_USD, evaluate_arb_fast
from scanner import ArbScanner
from simcompare import MODES, leg_costs, size_payout, summary
from venues.polymarket import PolymarketClient
from venues.sxbet import POOL_RECYCLE_FAILURES, SXBetClient


def _scanner(tmp_path: Path) -> ArbScanner:
    settings = Settings(dry_run=True, live_trading_enabled=False, sqlite_db_path=tmp_path / "d.db",
                        trades_csv_path=tmp_path / "t.csv", arbs_csv_path=tmp_path / "a.csv")
    return ArbScanner(settings, PolymarketClient(), SXBetClient(), executor=ArbExecutor(settings))


# ---------------------------------------------------------------- WS drop grace + recovery


def test_ws_drop_keeps_quotes_in_grace_then_zeroes_if_still_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scanner as scanner_mod

    monkeypatch.setattr(scanner_mod, "VENUE_GRACE_SEC", 0.1)
    sc = _scanner(tmp_path)
    sc.LIVE_BOOK["k"] = {"poly_ask": 0.5, "poly_size": 10.0, "poly_ts": 1.0, "sx_odds": 2.1, "sx_size": 5.0, "sx_ts": 1.0}

    async def _run() -> tuple[float, float]:
        sc._venue_ready["sxbet"] = True
        sc.wipe_venue("sxbet")
        during = sc.LIVE_BOOK["k"]["sx_odds"]
        await asyncio.sleep(0.25)
        return during, sc.LIVE_BOOK["k"]["sx_odds"]

    during, after = asyncio.run(_run())
    assert sc._venue_ready["sxbet"] is False  # never executable while down
    assert during == 2.1 and after == 0.0  # kept through grace, zeroed once grace expired with venue still down


def test_ws_drop_recovered_within_grace_keeps_quotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scanner as scanner_mod

    monkeypatch.setattr(scanner_mod, "VENUE_GRACE_SEC", 0.1)
    sc = _scanner(tmp_path)
    sc.LIVE_BOOK["k"] = {"poly_ask": 0.5, "poly_size": 10.0, "poly_ts": 1.0, "sx_odds": 2.1, "sx_size": 5.0, "sx_ts": 1.0}

    async def _run() -> float:
        sc.wipe_venue("sxbet")
        sc._venue_ready["sxbet"] = True  # resync succeeded inside grace
        await asyncio.sleep(0.25)
        return sc.LIVE_BOOK["k"]["sx_odds"]

    assert asyncio.run(_run()) == 2.1


def test_sweep_refreshes_sx_even_when_not_ready(tmp_path: Path) -> None:
    """Overnight deadlock: not-ready SX was never re-snapshotted by the sweeps -> blind for 6+ hours."""
    sc = _scanner(tmp_path)
    sc._venue_ready["sxbet"] = False
    sc._venue_ready["polymarket"] = True
    called = {"sx": 0}

    async def fake_resync(hashes: list) -> None:
        called["sx"] += 1
        sc._venue_ready["sxbet"] = True

    async def noop(_t: list) -> None:
        return None

    sc.resync_sxbet = fake_resync  # type: ignore[method-assign]
    sc.resync_polymarket = noop  # type: ignore[method-assign]
    sc.get_sx_market_hashes = lambda: ["0xa"]  # type: ignore[method-assign]
    sc.get_poly_token_ids = lambda: ["t"]  # type: ignore[method-assign]

    async def _run() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(sc._periodic_rest_refresh_loop(stop, interval_sec=0.05))
        await asyncio.sleep(0.2)
        stop.set()
        await task

    asyncio.run(_run())
    assert called["sx"] >= 1 and sc._venue_ready["sxbet"] is True


def test_sx_pool_recycled_after_timeout_spike() -> None:
    async def _run() -> tuple[int, bool]:
        c = SXBetClient(api_key="k")
        first = c._snap_http
        for _ in range(POOL_RECYCLE_FAILURES):
            c._note_pool_failure()
        await asyncio.sleep(0.05)
        recycled = c._snap_http is not first
        await c.close()
        return c.pool_recycles, recycled

    n, recycled = asyncio.run(_run())
    assert n == 1 and recycled
    c2 = SXBetClient(api_key="k")
    assert c2._snap_http._transport._pool._keepalive_expiry == pytest.approx(15.0)
    assert c2.http._transport._pool._keepalive_expiry == pytest.approx(15.0)
    asyncio.run(c2.close())


# ---------------------------------------------------------------- SQLite + memory


def test_serialized_writer_survives_concurrent_threads(tmp_path: Path) -> None:
    from dbutil import configure_sqlite, write_many

    db = tmp_path / "w.db"
    assert configure_sqlite(db)["journal_mode"].lower() == "wal"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE t (a INTEGER)")
    oks: list[bool] = []

    def worker(n: int) -> None:
        oks.append(write_many(db, "INSERT INTO t VALUES (?)", [(n * 100 + i,) for i in range(50)]))

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 400
    assert all(oks)


def test_prune_memory_drops_untracked_instrument_caches(tmp_path: Path) -> None:
    sc = _scanner(tmp_path)
    sc.poly_client._books["old_tok"] = object()  # type: ignore[assignment]
    sc.sx_client._versions["0xold"] = "1"
    sc._price_history["gone"] = []  # type: ignore[assignment]
    out = sc.prune_memory()
    assert out == {"poly_books": 1, "sx_versions": 1, "price_history": 1}
    assert "old_tok" not in sc.poly_client._books and "0xold" not in sc.sx_client._versions


# ---------------------------------------------------------------- dry-run sizing (live untouched)


def _lopsided_res():  # the 17 overnight "under-$5" skips: c_poly 0.866 / c_sx 0.12
    return evaluate_arb_fast(p_poly=0.86, poly_size_shares=200.0, o_sx=8.421, sx_size_usd=50.0, min_net_margin=0.005)


def test_live_sizing_keeps_hard_5usd_cap() -> None:
    res = _lopsided_res()
    plan = size_micro_bankroll_trade(p_poly=0.86, poly_size_shares=200.0, o_sx=8.421, sx_size_usd=50.0, res=res,
                                     max_total_stake_usd=50.0, min_stake_per_leg_usd=1.0)
    assert plan.eligible is False and "SKIP_SIZE_INFEASIBLE" in plan.reason  # live: still impossible under $5
    assert HARD_MAX_TOTAL_TRADE_USD == 5.0


def test_dry_run_paper_sizing_per_leg_cap_is_the_binding_knob() -> None:
    """The overnight $8.23 arb needs ~$7.23 on the Poly leg: $5/leg still skips it, $8/leg (cap $16) sizes it."""
    res = _lopsided_res()
    kw = dict(p_poly=0.86, poly_size_shares=200.0, o_sx=8.421, sx_size_usd=50.0, res=res, min_stake_per_leg_usd=1.0)
    at5 = size_micro_bankroll_trade(**kw, max_total_stake_usd=10.0, max_stake_per_leg_usd=5.0, dry_run_hard_cap_usd=10.0)
    assert at5.eligible is False and "P_min=8.3468" in at5.reason
    at8 = size_micro_bankroll_trade(**kw, max_total_stake_usd=16.0, max_stake_per_leg_usd=8.0, dry_run_hard_cap_usd=16.0)
    assert at8.eligible is True, at8.reason
    assert at8.sx_stake_usd >= 1.0 and at8.poly_usd_spend <= 8.0 + 1e-6 and at8.poly_usd_spend + at8.sx_stake_usd <= 16.0 + 1e-6


def test_executor_uses_paper_sizing_only_in_dry_run(tmp_path: Path) -> None:
    s = Settings(dry_run=True, live_trading_enabled=False, sqlite_db_path=tmp_path / "e.db")
    ex = ArbExecutor(s)
    assert ex.is_live_active is False and s.dry_run_min_stake_usd == 1.0 and s.dry_run_max_stake_usd == 5.0
    assert s.paper_bankroll_usd == pytest.approx(100.0) and s.dry_run_maker_taker_sim is True
    assert s.dry_run_paper_sizing is False  # explicit opt-in; production get_settings() enables it via env default
    from config import get_settings

    assert get_settings().dry_run_paper_sizing is True
    asyncio.run(ex.http.aclose())


# ---------------------------------------------------------------- maker-taker simulation


def test_leg_costs_fee_models() -> None:
    c = leg_costs(0.40, 2.6, 0.05, 0.01)
    tt_poly, tt_sx = c["TAKER_TAKER"]
    assert tt_poly == pytest.approx(0.40 + 0.05 * 0.40 * 0.60)  # Poly sports taker fee rate*p*(1-p)
    assert tt_sx == pytest.approx(1.0 / (1.0 + 0.99 * 1.6))  # SX 1% on winning profit
    assert c["MAKER_POLY_TAKER_SX"] == (pytest.approx(0.40), pytest.approx(tt_sx))  # maker: 0 fee
    assert c["MAKER_SX_TAKER_POLY"][1] == pytest.approx(1.0 / 2.6)
    for m in MODES:
        assert sum(c[m]) <= sum(c["TAKER_TAKER"]) + 1e-12  # maker modes are never costlier


def test_size_payout_respects_min_legs_cap_and_depth() -> None:
    assert size_payout(0.866, 0.12, 200.0, 400.0, min_leg=1.0, max_total=5.0) == 0.0  # infeasible at $5
    p = size_payout(0.866, 0.12, 200.0, 400.0, min_leg=1.0, max_total=10.0)
    assert p > 0 and p * (0.866 + 0.12) <= 10.0 + 1e-9 and p * 0.12 >= 1.0
    assert size_payout(0.5, 0.48, 3.0, 400.0, min_leg=1.0, max_total=10.0) == pytest.approx(3.0)  # depth bound


def test_maker_taker_sim_records_and_summarizes(tmp_path: Path) -> None:
    from simcompare import MakerTakerSim

    sc = _scanner(tmp_path)
    pair = type("P", (), {"sport": "basketball", "event_title": "A vs B", "poly_token_id": "t"})()
    sc._pairs["mk"] = pair  # type: ignore[assignment]
    now = time.time()
    # taker-taker: 0.47 + 0.0125 fee + 1/(1+0.99*1.08)=0.4833 -> 1.0% net; maker variants better
    sc.LIVE_BOOK["mk"] = {"poly_ask": 0.47, "poly_size": 100.0, "poly_ts": now, "sx_odds": 2.08, "sx_size": 40.0, "sx_ts": now}
    sim = MakerTakerSim(sc.settings, sc)
    st = sim.run_once(now)
    assert st["synced_evaluated"] == 1 and st["new_rows"] == 3
    assert sim.run_once(now + 5)["new_rows"] == 0  # 2h dedup per (pair, mode)
    out = summary(sc.settings.sqlite_db_path, now - 10)
    assert out["TAKER_TAKER"]["filled"] == 1 and out["TAKER_TAKER"]["pnl_usd"] > 0
    assert out["MAKER_POLY_TAKER_SX"]["pnl_usd"] >= out["TAKER_TAKER"]["pnl_usd"]
    sc._pairs["mk"].sport = "esports"  # type: ignore[attr-defined]
    sc.settings.blocked_sports = frozenset({"esports"})
    assert sim.run_once(now + 9000)["synced_evaluated"] == 0  # blocked sports never simulated


# ---------------------------------------------------------------- one-leg failure protection (Dec-4 incident)


def test_plan_sx_self_hedge_matches_manual_hedge_a() -> None:
    from executor import plan_sx_self_hedge

    x, locked = plan_sx_self_hedge(2.97, 1.7021276094276094, 2.3880597014925375, 0.01)
    assert x == pytest.approx(2.12, abs=0.01)  # the exact stake computed for hedge A
    assert locked == pytest.approx(-0.06, abs=0.01)
    assert plan_sx_self_hedge(0.0, 1.7, 2.3, 0.01) is None and plan_sx_self_hedge(2.0, 1.7, 1.0, 0.01) is None


def test_poly_signature_rejection_detection() -> None:
    from executor import is_poly_signature_rejection

    assert is_poly_signature_rejection("PolyApiException[status_code=400, error_message={'error': 'invalid POLY_1271 signature: signature does not match order hash'}]")
    assert is_poly_signature_rejection("signer address has to be the address of the API KEY")
    assert not is_poly_signature_rejection("order couldn't be fully filled or killed")
    assert not is_poly_signature_rejection("insufficient balance")


def test_signing_breaker_persists_across_processes_and_blocks_live_leg1(tmp_path: Path) -> None:
    s = Settings(dry_run=True, live_trading_enabled=False, sqlite_db_path=tmp_path / "b.db")
    a, b = ArbExecutor(s), ArbExecutor(s)
    assert not a.poly_signing_blocked() and not b.poly_signing_blocked()
    a.trip_poly_signing_breaker("invalid POLY_1271 signature")
    b._breaker_read_ts = 0.0  # force re-read (normally <=15s)
    assert b.poly_signing_blocked() and "POLY_1271" in b.poly_signing_error  # second process sees it
    a.clear_poly_signing_breaker()
    b._breaker_read_ts = 0.0
    assert not b.poly_signing_blocked()
    for ex in (a, b):
        asyncio.run(ex.http.aclose())


def test_sx_self_hedge_neutralises_failed_poly_leg(tmp_path: Path) -> None:
    from executor import MicroSizePlan
    from models import MatchedPair

    s = Settings(dry_run=True, live_trading_enabled=False, sqlite_db_path=tmp_path / "h.db")
    ex = ArbExecutor(s)
    pair = MatchedPair(
        match_key="t:0xh:2", sport="esports", league="CS", event_title="Team Falcons vs NIP", kickoff_ts=time.time() + 3600,
        poly_event_id="e", poly_market_id="m", poly_condition_id="c", poly_question="Map Handicap: FAL (-1.5) vs NIP (+1.5)",
        poly_outcome="Team Falcons", poly_token_id="t", sx_event_id="s", sx_market_hash="0xh", sx_market_type=3,
        sx_outcome_one="Team Falcons -1.5", sx_outcome_two="NIP +1.5", sx_side=2, sx_target_outcome_name="NIP +1.5",
        sx_line=-1.5, settlement_rule="r", confidence=0.99, matched_at_ts=time.time(),
    )
    plan = MicroSizePlan(eligible=True, reason="", first_venue="sxbet", second_venue="polymarket", payout_shares=5.0,
                         poly_limit_price=0.39, poly_usd_spend=1.95, sx_min_taker_odds=1.70, sx_stake_usd=2.97, expected_profit_usd=0.04)
    sent: dict = {}

    async def fake_book(h: str, side: int) -> dict:
        assert side == 1  # the OPPOSITE outcome of the filled SX side
        return {"best_odds": 2.388, "best_size_usd": 12.56}

    async def fake_fok(p: MatchedPair, min_odds: float, stake: float) -> dict:
        sent.update(side=p.sx_side, target=p.sx_target_outcome_name, stake=stake)
        return {"filled": True, "fill_odds": 2.388, "stake_usd": stake, "order_hash": "0xhedge"}

    ex._fetch_sx_book_summary = fake_book  # type: ignore[method-assign]
    ex._submit_sx_fok = fake_fok  # type: ignore[method-assign]
    out = asyncio.run(ex._sx_self_hedge(pair, plan, {"stake_usd": 2.97, "fill_odds": 1.7021}, 0.025))
    assert out is not None and out[0] == "SX_SELF_HEDGED"
    assert sent == {"side": 1, "target": "Team Falcons -1.5", "stake": pytest.approx(2.12, abs=0.01)}
    assert out[2]["locked_pnl"] == pytest.approx(-0.06, abs=0.01)

    async def bad_book(h: str, side: int) -> dict:  # hedge would lock a large loss -> refuse, stay CRITICAL
        return {"best_odds": 1.30, "best_size_usd": 50.0}

    ex._fetch_sx_book_summary = bad_book  # type: ignore[method-assign]
    assert asyncio.run(ex._sx_self_hedge(pair, plan, {"stake_usd": 2.97, "fill_odds": 1.7021}, 0.025)) is None
    asyncio.run(ex.http.aclose())
