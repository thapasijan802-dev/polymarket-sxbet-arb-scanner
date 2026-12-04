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
