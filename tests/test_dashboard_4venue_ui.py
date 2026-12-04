"""Discovery clock, per-venue isolation, sticky 4-venue balances, unified scanner rows, charts, cache busting."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from balances import VenueBalanceStore, fetch_base_usdc_balance, fetch_betdex_balance
from config import Settings
from dashboard import DashboardState, create_dashboard_app
from executor import ArbExecutor
from main import DISCOVERY_MIN_GAP_SEC, record_discovery_cycle
from scanner import ArbScanner
from models import MatchedPair
from venues.base import CanonicalVenueMarket, VenueAdapter, VenueQuote
from venues.polymarket import PolymarketClient
from venues.sxbet import SXBetClient
from xvenue import MultiVenueEngine

def _sample_pair() -> MatchedPair:
    return MatchedPair(
        match_key="tok_yes:0xabc:2", sport="basketball", league="NBA", event_title="Lakers vs Celtics",
        kickoff_ts=time.time() + 3600.0, poly_event_id="ev1", poly_market_id="m1", poly_condition_id="0xcond",
        poly_question="Lakers vs Celtics", poly_outcome="Lakers", poly_token_id="tok_yes", poly_sports_market_type="moneyline",
        sx_event_id="sx_ev1", sx_market_hash="0xabc", sx_market_type=226, sx_outcome_one="Lakers", sx_outcome_two="Celtics",
        sx_side=2, sx_target_outcome_name="Celtics", sx_line=None, settlement_rule="full_match_incl_ot", confidence=0.99,
        matched_at_ts=time.time(),
    )


# ---------------------------------------------------------------- discovery clock


def test_discovery_countdown_is_real_even_when_cycle_overruns_interval() -> None:
    stats: dict = {}
    t0 = 1000.0
    # 130s cycle with a 90s interval used to pin "Next discovery: 0s"; now a real >=20s countdown follows
    nxt = record_discovery_cycle(stats, started=t0, finished=t0 + 130, before={"a"}, after={"a", "b", "c"}, ok=True, interval_sec=90)
    assert nxt == t0 + 130 + DISCOVERY_MIN_GAP_SEC
    assert stats["new_pairs_last_cycle"] == 2 and stats["discovery_in_progress"] is False
    assert stats["last_discovery_at"] == t0 + 130 and stats["discovery_cycles_completed"] == 1
    # fast cycle keeps the 90s start-to-start cadence
    nxt2 = record_discovery_cycle(stats, started=2000.0, finished=2030.0, before={"a"}, after={"a"}, ok=True, interval_sec=90)
    assert nxt2 == 2090.0 and stats["new_pairs_last_cycle"] == 0 and stats["discovery_cycles_completed"] == 2
    # failed cycle counts as failed, reports 0 new pairs
    record_discovery_cycle(stats, started=3000.0, finished=3010.0, before={"a"}, after={"a", "z"}, ok=False, interval_sec=90)
    assert stats["discovery_cycles_failed"] == 1 and stats["new_pairs_last_cycle"] == 0


# ---------------------------------------------------------------- per-venue isolation


def _scanner(tmp_path: Path) -> tuple[Settings, ArbScanner, ArbExecutor]:
    settings = Settings(
        dry_run=True,
        live_trading_enabled=False,
        sqlite_db_path=tmp_path / "dash.db",
        trades_csv_path=tmp_path / "trades.csv",
        arbs_csv_path=tmp_path / "arbs.csv",
    )
    poly = PolymarketClient()
    sx = SXBetClient()
    executor = ArbExecutor(settings)
    executor.geoblock_info = {"blocked": False, "country": "ID", "region": "JK", "ip": "127.0.0.1"}
    scanner = ArbScanner(settings, poly, sx, executor=executor)
    return settings, scanner, executor


def test_slow_venue_refresh_is_cut_off_without_blocking_the_other(tmp_path: Path) -> None:
    _settings, scanner, _ex = _scanner(tmp_path)

    async def _run() -> dict:
        async def slow() -> None:
            await asyncio.sleep(30)

        async def fast() -> None:
            await asyncio.sleep(0.01)

        async def boom() -> None:
            raise httpx.ConnectTimeout("nope")

        t0 = time.time()
        out = await scanner._run_venue_jobs({"sxbet": slow(), "polymarket": fast(), "betdex": boom()}, budget_sec=0.3)
        assert time.time() - t0 < 2.0
        return out

    out = asyncio.run(_run())
    assert out["sxbet"] == "timeout" and isinstance(out["polymarket"], float) and out["betdex"].startswith("error:")
    assert scanner.venue_refresh_timeouts["sxbet"] == 1


def test_xvenue_engine_survives_hanging_venue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import xvenue

    monkeypatch.setattr(xvenue, "DISCOVERY_VENUE_TIMEOUT_SEC", 0.2)

    class _Hang(VenueAdapter):
        venue_id = "betdex"

        async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list:
            await asyncio.sleep(30)
            return []

        async def fetch_quotes(self, markets: list) -> dict:
            return {}

        def taker_fee_fn(self, raw_price: float, *, price_kind: str = "prob") -> float:
            return raw_price

    class _Ok(_Hang):
        venue_id = "limitless"

        async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list:
            return [CanonicalVenueMarket("limitless", "l1", "basketball", "", "A", "B", time.time() + 7200,
                                         "MONEYLINE_2WAY", "FULL_INCL_OT", None, "A", "B")]

    eng = MultiVenueEngine([_Hang(), _Ok()], tmp_path / "x.db")
    t0 = time.time()
    asyncio.run(eng.discover())
    assert time.time() - t0 < 2.0
    assert len(eng.markets["limitless"]) == 1 and "TimeoutError" in eng.cycle_stats["venue_errors"]["betdex"]


# ---------------------------------------------------------------- balances


def test_balance_store_keeps_last_good_on_error_and_survives_restart(tmp_path: Path) -> None:
    db = tmp_path / "b.db"
    st = VenueBalanceStore(db)
    st.update("polymarket", 13.20, "clob")
    st.update("betdex", 0.0, "wallet")  # a real zero is a valid value, never "$--"
    st.mark_error("polymarket", "ReadTimeout")
    snap = st.snapshot()
    assert snap["polymarket"]["usd"] == 13.20 and snap["polymarket"]["error"] == "ReadTimeout"
    assert snap["betdex"]["usd"] == 0.0 and snap["limitless"]["usd"] is None
    snap_later = st.snapshot(time.time() + 400)
    assert snap_later["polymarket"]["stale"] is True
    st2 = VenueBalanceStore(db)  # restart
    assert st2.get("polymarket") == 13.20 and st2.get("betdex") == 0.0


def test_base_usdc_balance_six_decimals_and_rpc_fallback() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)  # first public RPC down -> second one used
        assert b"0x70a08231" in req.content and b"8d9fa5f1b2ec2bcabf1c1c20283e6822ca2939c7" in req.content
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(12_345_678)})

    async def _run() -> float:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await fetch_base_usdc_balance("0x8d9fa5f1b2ec2bcabf1c1c20283e6822ca2939c7", http=c)

    assert asyncio.run(_run()) == pytest.approx(12.345678)
    with pytest.raises(ValueError):
        asyncio.run(fetch_base_usdc_balance("not-an-address"))


def test_betdex_wallet_balance_sum_and_empty_is_zero() -> None:
    class _A:
        _wallet_id = "w1"

        def __init__(self, body: dict) -> None:
            self.body = body

        async def _get(self, path: str, params: dict) -> dict:
            assert path == "/wallets/w1"
            return self.body

    assert asyncio.run(fetch_betdex_balance(_A({"wallets": [{"balances": []}]}))) == 0.0
    assert asyncio.run(fetch_betdex_balance(_A({"wallets": [{"balances": [{"balance": 7.5}, {"balance": 2.5}]}]}))) == 10.0


# ---------------------------------------------------------------- unified rows, API, charts, cache busting


class _FakeAd(VenueAdapter):
    def __init__(self, vid: str, live: bool, mk: list, costs: dict) -> None:
        self.venue_id, self.supports_live_execution, self._m, self._c = vid, live, mk, costs

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list:
        return list(self._m)

    async def fetch_quotes(self, markets: list) -> dict:
        now = time.time()
        return {(mid, sd): VenueQuote(self.venue_id, mid, sd, c, c, "prob", 50.0, now) for (mid, sd), c in self._c.items()}

    def taker_fee_fn(self, raw_price: float, *, price_kind: str = "prob") -> float:
        return raw_price


def _mkt(v: str, mid: str, ko: float) -> CanonicalVenueMarket:
    return CanonicalVenueMarket(v, mid, "basketball", "NBA", "Lakers", "Celtics", ko, "MONEYLINE_2WAY", "FULL_INCL_OT", None, "Lakers", "Celtics")


def test_dashboard_api_exposes_4_venue_rows_balances_discovery_and_no_cache(tmp_path: Path) -> None:
    settings, scanner, executor = _scanner(tmp_path)
    pair = _sample_pair()
    scanner.update_pairs([pair])
    scanner._venue_ready.update(polymarket=True, sxbet=True)
    t0 = time.time()
    scanner.on_poly_tick("tok_yes", 0.45, 100.0, t0)
    scanner.on_sx_tick("0xabc", 2, 2.10, 50.0, t0)

    ko = time.time() + 7200
    eng = MultiVenueEngine(
        [
            _FakeAd("polymarket", True, [_mkt("polymarket", "p", ko)], {("p", "a"): 0.50, ("p", "b"): 0.52}),
            _FakeAd("betdex", False, [_mkt("betdex", "b", ko)], {("b", "a"): 0.53, ("b", "b"): 0.47}),
        ],
        settings.sqlite_db_path,
    )
    asyncio.run(eng.discover())
    asyncio.run(eng.refresh_quotes())

    class _M:
        discovery_stats = {"discovery_in_progress": False, "last_discovery_at": time.time() - 10, "new_pairs_last_cycle": 4}
        next_discovery_ts = time.time() + 45

    state = DashboardState(settings, scanner, executor, matcher=_M())
    state._last_balance_refresh = time.time()
    state.xvenue = eng
    state.bal_store.update("polymarket", 13.2)
    state.bal_store.update("sxbet", 13.7)
    state.bal_store.update("betdex", 0.0)
    state.bal_store.update("limitless", 0.0)
    app = create_dashboard_app(state)
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200 and "no-store" in r.headers["cache-control"]
        assert "__APP_VERSION__" not in r.text and r.headers["x-app-version"] in r.text
        for marker in ("f-vpair", "Leg A (Venue", "w-bdx", "w-lmt", "w-paper", "tab-charts", "vp-strip"):
            assert marker in r.text, marker
        snap = client.get("/api/snapshot").json()
        st = snap["status"]
        dl = st["discovery_live"]
        assert dl["in_progress"] is False and 40 <= dl["next_discovery_in_s"] <= 45 and dl["new_pairs_last_cycle"] == 4
        assert {k: v["usd"] for k, v in st["venue_balances"].items()} == {"polymarket": 13.2, "sxbet": 13.7, "betdex": 0.0, "limitless": 0.0}
        vp = st["venue_pairs"]["pairs"]
        assert set(vp) == {"Poly↔SX", "Poly↔BetDEX", "SX↔BetDEX", "Poly↔Limitless", "SX↔Limitless", "BetDEX↔Limitless"}
        assert {k: vp["Poly↔BetDEX"][k] for k in ("active", "synced", "best_net_margin_pct")} == {"active": 1, "synced": 1, "best_net_margin_pct": pytest.approx(3.0)}  # Poly Lakers 0.50 + BetDEX Celtics 0.47
        rows = snap["markets"]
        xv = [m for m in rows if m["venue_pair"] == "Poly↔BetDEX"]
        assert len(xv) == 1 and xv[0]["leg_a"]["venue"] == "Poly" and xv[0]["leg_b"]["venue"] == "BetDEX"
        assert xv[0]["dry_run_only"] is True and xv[0]["micro_eligible"] is False
        ps = [m for m in rows if m["venue_pair"] == "Poly↔SX"]
        assert ps and ps[0]["leg_a"]["venue"] == "Poly" and ps[0]["leg_b"]["venue"] == "SX"
        assert st["paper"]["start_usd"] == pytest.approx(100.0)
        assert state.record_metrics() == 7  # 6 venue pairs + ALL
        ch = client.get("/api/charts?hours=24").json()
        assert ch["threshold_pct"] == pytest.approx(0.5) and len(ch["series"]["ALL"]) == 1
        assert set(ch["breakdown"]) >= {"Poly↔SX", "BetDEX↔Limitless"}


def test_discovery_running_state_never_shows_zero_countdown(tmp_path: Path) -> None:
    settings, scanner, executor = _scanner(tmp_path)

    class _M:
        discovery_stats = {"discovery_in_progress": True, "discovery_started_at": time.time() - 37}
        next_discovery_ts = time.time() - 50  # stale target in the past

    state = DashboardState(settings, scanner, executor, matcher=_M())
    dl = state.discovery_live(time.time())
    assert dl["in_progress"] is True and dl["next_discovery_in_s"] is None and 36 <= dl["running_for_s"] <= 39


def test_sx_sweep_cut_off_by_budget_keeps_already_fetched_chunks(tmp_path: Path) -> None:
    _settings, scanner, _ex = _scanner(tmp_path)
    calls = {"n": 0}

    async def fake_fetch(hashes: list, **_kw: object) -> dict:
        calls["n"] += 1
        if calls["n"] >= 2:
            await asyncio.sleep(30)  # second chunk hangs -> budget cuts the sweep
        return {h: ((2.0, 10.0), (2.0, 10.0)) for h in hashes}

    applied: list[int] = []

    async def spy_apply(snaps: dict) -> None:
        applied.append(len(snaps))

    scanner.sx_client.fetch_orderbooks_snapshots = fake_fetch  # type: ignore[method-assign]
    scanner._apply_sx_snapshots = spy_apply  # type: ignore[method-assign]
    out = asyncio.run(scanner._run_venue_jobs({"sxbet": scanner.resync_sxbet([f"0x{i}" for i in range(450)])}, budget_sec=0.3))
    assert out["sxbet"] == "timeout"
    assert applied == [200]  # the first 200-hash chunk landed and was kept despite the cut-off


def test_engine_sync_uses_honest_timestamps_and_skew(tmp_path: Path) -> None:
    eng = MultiVenueEngine([], tmp_path / "x.db", sync_max_age_sec=90.0, sync_max_skew_sec=60.0)
    now = time.time()
    q = lambda ts: VenueQuote("v", "m", "a", 0.5, 0.5, "prob", 10.0, ts)  # noqa: E731
    assert eng._synced(q(now - 30), q(now - 5), now) is True
    assert eng._synced(q(now - 95), q(now - 5), now) is False  # too old
    assert eng._synced(q(now - 80), q(now - 5), now) is False  # legs 75s apart > 60s skew


def test_snapshot_is_built_once_per_second_for_all_clients(tmp_path: Path) -> None:
    settings, scanner, executor = _scanner(tmp_path)
    state = DashboardState(settings, scanner, executor)
    state._last_balance_refresh = time.time()
    n = {"builds": 0}
    real = state._build_snapshot_uncached

    def counting() -> dict:
        n["builds"] += 1
        return real()

    state._build_snapshot_uncached = counting  # type: ignore[method-assign]
    a = state.build_snapshot()
    b = state.build_snapshot()
    a["status"]["pin_unlocked"] = True  # per-client mutation must not leak into the shared copy
    assert n["builds"] == 1 and "pin_unlocked" not in b["status"]


def test_blocked_sport_rows_never_count_as_qualifying(tmp_path: Path) -> None:
    """Dashboard 'Qualifying Arbs Now' must match execution: BLOCKED_SPORTS rows are never micro_eligible."""
    settings = Settings(dry_run=True, live_trading_enabled=False, sqlite_db_path=tmp_path / "q.db",
                        trades_csv_path=tmp_path / "t.csv", arbs_csv_path=tmp_path / "a.csv",
                        blocked_sports=frozenset({"basketball"}), min_net_margin=0.005)
    scanner = ArbScanner(settings, PolymarketClient(), SXBetClient(), executor=ArbExecutor(settings))
    scanner.update_pairs([_sample_pair()])  # basketball pair
    t0 = time.time()
    scanner.on_poly_tick("tok_yes", 0.45, 100.0, t0)
    scanner.on_sx_tick("0xabc", 2, 2.10, 50.0, t0)  # a real arb: 0.45 + fee + 1/(1+0.99*1.10)
    rows = scanner.get_dashboard_markets_snapshot()
    assert rows and all(r["micro_eligible"] is False for r in rows)
    assert rows[0]["eligible_badge"] == "BLOCKED_SPORT"
