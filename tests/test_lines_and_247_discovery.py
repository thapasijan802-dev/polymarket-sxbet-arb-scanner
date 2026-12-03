"""Exact line_value parity (Over X.5 vs Under Y.5) + 24/7 decoupled discovery / Gemini worker resilience."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

import main as main_mod
from config import Settings
from executor import ArbExecutor
from matcher import (
    HybridMatcher,
    _GeminiRateLimitError,
    deterministic_verify_pair,
    extract_poly_line,
    init_sqlite_db,
    stamp_settlement_fields,
    validate_matched_pair_fast,
    verify_settlement_parity,
)
from models import MatchedPair
from venues.polymarket import PolymarketClient, PolymarketMarket
from venues.sxbet import SXBetClient, SXBetMarket


def _total_pair(*, q: str, sx_line: float | None, o1: str, o2: str, poly_line: float | None = None, sport: str = "soccer",
                kickoff_offset: float = 6 * 3600.0, key: str = "tot") -> MatchedPair:
    now = time.time()
    return MatchedPair(
        match_key=f"tok-{key}:0x{key}:2",
        sport=sport,
        league="L",
        event_title="Blackpool vs Luton Town",
        kickoff_ts=now + kickoff_offset,
        poly_event_id="e",
        poly_market_id=f"pm-{key}",
        poly_condition_id=f"0xc-{key}",
        poly_question=q,
        poly_outcome="Over",
        poly_token_id=f"tok-{key}",
        poly_sports_market_type="totals",
        poly_line=poly_line,
        sx_event_id="se",
        sx_market_hash=f"0x{key}",
        sx_market_type=2 if sport == "soccer" else 28,
        sx_outcome_one=o1,
        sx_outcome_two=o2,
        sx_side=2,
        sx_target_outcome_name=o2,
        sx_line=sx_line,
        settlement_rule="t",
        confidence=0.99,
        matched_at_ts=now,
    )


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        dry_run=True,
        sqlite_db_path=tmp_path / "arb.db",
        matched_pairs_json_path=tmp_path / "pairs.json",
        trades_csv_path=tmp_path / "t.csv",
        arbs_csv_path=tmp_path / "a.csv",
        gemini_api_key="",
    )
    base.update(kw)
    return Settings(**base)


# ---------------------------------------------------------------------------
# 1. Line parity
# ---------------------------------------------------------------------------


def test_over_2_5_vs_under_0_5_rejected_matcher_and_executor(tmp_path: Path) -> None:
    bad = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 2.5", sx_line=0.5, o1="Over 0.5", o2="Under 0.5")
    ok, why, _ = verify_settlement_parity(bad)
    assert not ok and "line_value mismatch" in why
    assert validate_matched_pair_fast(bad)[0] is False
    ex = ArbExecutor(_settings(tmp_path))
    ok_inv, why_inv = ex.verify_pair_invariant_before_trade(bad)
    assert not ok_inv and why_inv.startswith("ABORT_INVARIANT_MISMATCH") and "line" in why_inv

    good = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 2.5", sx_line=2.5, o1="Over 2.5", o2="Under 2.5")
    ok2, why2, key2 = verify_settlement_parity(good)
    assert ok2, why2
    assert key2[3] == "2.5"
    assert validate_matched_pair_fast(good)[0] is True
    assert ex.verify_pair_invariant_before_trade(good) == (True, "OK")


def test_stamped_poly_line_beats_question_text_and_sx_text_must_agree() -> None:
    # Gamma line 2.5 stamped on the pair even though the question text lacks a number
    no_num = _total_pair(q="Blackpool FC vs. Luton Town FC: Total Goals", sx_line=0.5, o1="Over 0.5", o2="Under 0.5", poly_line=2.5)
    ok, why, _ = verify_settlement_parity(no_num)
    assert not ok and "line_value mismatch" in why
    # SX outcome text says 2.5 but the SX numeric line says 0.5 -> internal SX mismatch
    sx_drift = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 0.5", sx_line=0.5, o1="Over 2.5", o2="Under 2.5")
    ok2, why2, _ = verify_settlement_parity(sx_drift)
    assert not ok2 and "inside SX outcomes" in why2


def test_missing_or_ambiguous_total_line_is_unknown_line() -> None:
    missing = _total_pair(q="Blackpool FC vs. Luton Town FC: Total Goals", sx_line=2.5, o1="Over 2.5", o2="Under 2.5")
    ok, why, _ = verify_settlement_parity(missing)
    assert not ok and "UNKNOWN_LINE" in why
    no_sx = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 2.5", sx_line=None, o1="Over", o2="Under")
    ok2, why2, _ = verify_settlement_parity(no_sx)
    assert not ok2 and "UNKNOWN_LINE" in why2
    assert extract_poly_line("O/U 2.5 or 3.5?") is None
    assert extract_poly_line("Blackpool vs Luton: O/U 2.5", "O/U 2.5", 2.5) == 2.5
    assert extract_poly_line("Blackpool vs Luton: O/U 2.5", "", 3.5) is None  # Gamma line disagrees with text
    whole = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 2.0", sx_line=2.0, o1="Over 2.0", o2="Under 2.0")
    assert verify_settlement_parity(whole)[0] is False


def test_gamma_line_parsed_and_stamped_end_to_end() -> None:
    client = PolymarketClient()
    results: list[PolymarketMarket] = []
    now = time.time()
    iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 7200))
    ev = {
        "id": "ev1",
        "title": "Blackpool FC vs. Luton Town FC",
        "slug": "efl-bla-lut",
        "startTime": iso,
        "tags": [{"label": "Soccer"}],
        "markets": [
            {
                "id": "m1",
                "conditionId": "0xc1",
                "question": "Blackpool FC vs. Luton Town FC: O/U 2.5",
                "groupItemTitle": "O/U 2.5",
                "outcomes": '["Over", "Under"]',
                "clobTokenIds": '["t-over", "t-under"]',
                "outcomePrices": '["0.5", "0.5"]',
                "sportsMarketType": "totals",
                "line": 2.5,
            }
        ],
    }
    client._append_events_to_markets(events=[ev], seen_markets=set(), results=results, now=now, post_kickoff_track_sec=14400.0)
    assert len(results) == 1 and results[0].line == 2.5
    poly = results[0]

    def _sx(line: float) -> SXBetMarket:
        return SXBetMarket(
            event_id="se", market_hash=f"0x{line}", market_type=2, sport_label="Soccer", league_label="EFL",
            team_one_name="Blackpool", team_two_name="Luton Town", outcome_one_name=f"Over {line}",
            outcome_two_name=f"Under {line}", outcome_void_name="", line=line, kickoff_ts=poly.kickoff_ts,
        )

    v_bad, p_bad, _, _ = deterministic_verify_pair(poly, _sx(0.5), "soccer")
    assert v_bad == "REJECTED" and p_bad is None
    v_ok, p_ok, _, r_ok = deterministic_verify_pair(poly, _sx(2.5), "soccer")
    assert v_ok == "MATCHED" and p_ok is not None, r_ok
    assert p_ok.poly_line == 2.5 and p_ok.sx_line == 2.5
    restamped = stamp_settlement_fields(p_ok, poly)
    assert verify_settlement_parity(restamped)[0] is True


# ---------------------------------------------------------------------------
# 2. 24/7 discovery + Gemini worker
# ---------------------------------------------------------------------------


def _pm(mid: str, kickoff: float) -> PolymarketMarket:
    return PolymarketMarket(
        event_id=f"e{mid}", event_title="Team Alpha vs. Team Beta", event_slug=mid, sport_tags=["Tennis"], market_id=mid,
        condition_id=f"0x{mid}", question="Team Alpha vs. Team Beta", group_item_title="", outcomes=["Team Alpha", "Team Beta"],
        clob_token_ids=[f"{mid}-a", f"{mid}-b"], outcome_prices=[0.5, 0.5], kickoff_ts=kickoff, neg_risk=False,
        sports_market_type="moneyline",
    )


def _sxm(h: str, kickoff: float) -> SXBetMarket:
    return SXBetMarket(
        event_id=f"s{h}", market_hash=h, market_type=52, sport_label="Tennis", league_label="ATP", team_one_name="Team Alpha",
        team_two_name="Team Beta", outcome_one_name="Team Alpha", outcome_two_name="Team Beta", outcome_void_name="",
        line=None, kickoff_ts=kickoff,
    )


def test_gemini_batch_concurrency_errors_ratelimit_and_pruning(tmp_path: Path) -> None:
    settings = _settings(tmp_path, gemini_verify_batch_size=150, gemini_verify_concurrency=4, prematch_cutoff_sec=120.0)
    matcher = HybridMatcher(settings, PolymarketClient(), SXBetClient())
    matcher._genai_client = object()  # pretend configured
    now = time.time()
    live = {f"pm{i}:0x{i}": (_pm(f"pm{i}", now + 7200), _sxm(f"0x{i}", now + 7200), "tennis") for i in range(12)}
    started = {"pmS:0xS": (_pm("pmS", now + 30), _sxm("0xS", now + 30), "tennis")}
    matcher._gemini_queue = {**live, **started}

    inflight = {"now": 0, "max": 0}
    calls: list[str] = []

    async def _fake_verify(poly: PolymarketMarket, sx: SXBetMarket) -> Any:
        calls.append(poly.market_id)
        inflight["now"] += 1
        inflight["max"] = max(inflight["max"], inflight["now"])
        try:
            await asyncio.sleep(0.01)
            if poly.market_id == "pm3":
                raise RuntimeError("transient network hiccup")
            return None  # unparseable verdict -> no decision
        finally:
            inflight["now"] -= 1

    matcher._verify_with_gemini_raise_429 = _fake_verify  # type: ignore[method-assign]

    async def _run() -> None:
        await init_sqlite_db(settings.sqlite_db_path)
        out = await matcher.run_gemini_batch()
        assert "pmS" not in calls  # started fixture pruned before any Gemini call
        assert "pmS:0xS" not in matcher._gemini_queue
        assert len(calls) == 12
        assert inflight["max"] <= 4
        assert out["skipped"] == 1  # the RuntimeError was isolated, batch completed
        assert matcher.discovery_stats["gemini_batches"] == 1

        async def _rl(_p: PolymarketMarket, _s: SXBetMarket) -> Any:
            raise _GeminiRateLimitError("429")

        matcher._verify_with_gemini_raise_429 = _rl  # type: ignore[method-assign]
        await matcher.run_gemini_batch()
        assert matcher._gemini_cooldown_until > time.time() + 200
        calls.clear()
        matcher._verify_with_gemini_raise_429 = _fake_verify  # type: ignore[method-assign]
        out3 = await matcher.run_gemini_batch()  # in cooldown -> no calls
        assert out3["queried"] == 0 and calls == []

    asyncio.run(_run())


def test_run_once_queues_ambiguous_without_calling_gemini_in_247_mode(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    poly_client = PolymarketClient()
    sx_client = SXBetClient()
    now = time.time()
    poly_client.fetch_prematch_binary_markets = AsyncMock(return_value=[_pm("pmq", now + 7200)])  # type: ignore[method-assign]
    poly_client.search_events_for_queries = AsyncMock(return_value=[])  # type: ignore[method-assign]
    # Team names differ enough that the deterministic pass is ambiguous -> queued for Gemini
    sx_client.fetch_active_prematch_markets = AsyncMock(return_value=[SXBetMarket(  # type: ignore[method-assign]
        event_id="sq", market_hash="0xq", market_type=52, sport_label="Tennis", league_label="ATP",
        team_one_name="T. Alpha", team_two_name="Team Beta", outcome_one_name="T. Alpha", outcome_two_name="Team Beta",
        outcome_void_name="", line=None, kickoff_ts=now + 7200)])
    matcher = HybridMatcher(settings, poly_client, sx_client)
    matcher._genai_client = object()
    matcher._verify_with_gemini_raise_429 = AsyncMock(side_effect=AssertionError("must not be called inline"))  # type: ignore[method-assign]
    asyncio.run(matcher.run_once(run_gemini=False))
    ds = matcher.discovery_stats
    assert ds["discovery_cycles"] == 1 and ds["last_discovery_ts"] > 0
    assert ds["catalog_poly"] == 1 and ds["catalog_sx"] == 1
    matcher._verify_with_gemini_raise_429.assert_not_called()


def test_load_active_pairs_prunes_started_and_missing_kickoff(tmp_path: Path) -> None:
    settings = _settings(tmp_path, prematch_cutoff_sec=120.0)
    matcher = HybridMatcher(settings, PolymarketClient(), SXBetClient())
    ok_pair = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 2.5", sx_line=2.5, o1="Over 2.5", o2="Under 2.5", key="ok")
    near = _total_pair(q="Blackpool FC vs. Luton Town FC: O/U 3.5", sx_line=3.5, o1="Over 3.5", o2="Under 3.5", key="near", kickoff_offset=60.0)

    async def _run() -> list[MatchedPair]:
        await init_sqlite_db(settings.sqlite_db_path)
        for p in (ok_pair, near):
            await matcher._save_decision_and_pair(
                pair_id=f"{p.poly_market_id}:{p.sx_market_hash}", poly_market_id=p.poly_market_id,
                sx_market_hash=p.sx_market_hash, status="MATCHED", confidence=0.99, reason="t", matched_pair=p, now_ts=time.time(),
            )
        return await matcher.load_active_pairs()

    loaded = asyncio.run(_run())
    assert [p.match_key for p in loaded] == [ok_pair.match_key]


def test_discovery_and_gemini_loops_survive_errors(tmp_path: Path) -> None:
    stop = asyncio.Event()

    class _FakeMatcher:
        def __init__(self) -> None:
            self.discovery_stats: dict[str, Any] = {}
            self.next_discovery_ts = 0.0
            self.calls = 0
            self.g_calls = 0

        async def run_once(self, **_kw: Any) -> list[MatchedPair]:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("gamma 502")
            stop.set()
            return []

        async def run_gemini_batch(self, **_kw: Any) -> dict[str, int]:
            self.g_calls += 1
            if self.g_calls == 1:
                raise RuntimeError("gemini 500")
            return {"queried": 0, "promoted": 0}

        async def load_active_pairs(self) -> list[MatchedPair]:
            return []

    class _FakeScanner:
        def __init__(self) -> None:
            self.updates = 0

        def update_pairs(self, _pairs: list[MatchedPair]) -> None:
            self.updates += 1

    fm, fs = _FakeMatcher(), _FakeScanner()

    async def _run() -> None:
        await asyncio.wait_for(
            asyncio.gather(
                main_mod._matcher_loop(fm, fs, 0.01, stop),  # type: ignore[arg-type]
                main_mod._gemini_loop(fm, fs, stop, idle_sec=0.05),  # type: ignore[arg-type]
            ),
            timeout=10.0,
        )

    asyncio.run(_run())
    assert fm.calls == 2 and fs.updates == 1
    assert "gamma 502" in fm.discovery_stats["last_discovery_error"]
    assert fm.g_calls >= 2


def test_new_247_config_defaults() -> None:
    s = Settings()
    assert s.discovery_interval_sec == pytest.approx(90.0)
    assert s.gemini_verify_batch_size == 150
    assert s.gemini_verify_concurrency == 8
    assert s.prune_started_pairs is True
    assert s.quote_hot_refresh_sec == pytest.approx(5.0)
    assert s.quote_full_refresh_sec == pytest.approx(30.0)


def test_sx_429_triggers_global_rest_backoff() -> None:
    from venues.sxbet import SXBetClient

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "20"})

    async def _run() -> None:
        client = SXBetClient(api_key="k", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        out = await client.fetch_orderbooks_snapshots([f"0x{i}" for i in range(50)], concurrency=1)
        assert out == {}
        assert client.rate_limited_until > time.time() + 15
        assert calls["n"] == 1  # first 429 pauses every remaining request
        assert await client.fetch_orderbooks_snapshots(["0xa"]) == {}
        assert calls["n"] == 1
        await client.http.aclose()

    asyncio.run(_run())


def test_sx_snapshot_retries_on_connection_terminated() -> None:
    from venues.sxbet import SXBetClient

    calls = {"n": 0}
    book = {"data": {"version": "7", "outcomeOne": [], "outcomeTwo": []}}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.RemoteProtocolError("<ConnectionTerminated error_code:0, last_stream_id:19999>", request=req)
        return httpx.Response(200, json=book)

    async def _run() -> None:
        client = SXBetClient(api_key="k", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        out = await client.fetch_orderbooks_snapshots(["0xabc"], concurrency=1)
        assert "0xabc" in out
        assert calls["n"] == 2
        await client.http.aclose()

    asyncio.run(_run())


def test_sx_snapshot_gives_up_after_bounded_retries() -> None:
    from venues import sxbet

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.RemoteProtocolError("terminated", request=req)

    async def _run() -> None:
        client = sxbet.SXBetClient(api_key="k", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        assert await client.fetch_orderbooks_snapshots(["0xabc"], concurrency=1) == {}
        assert calls["n"] == sxbet._SNAPSHOT_RETRIES + 1
        await client.http.aclose()

    asyncio.run(_run())


def test_sx_default_client_uses_http11_bounded_pool() -> None:
    from venues.sxbet import SXBetClient

    async def _run() -> None:
        client = SXBetClient(api_key="k")
        pool = client._snap_http._transport._pool
        assert pool._http2 is False
        from venues.sxbet import SNAPSHOT_GLOBAL_CONCURRENCY

        # Pool sized to the client-wide snapshot cap so every in-flight connection is kept alive and reused
        assert pool._max_connections == SNAPSHOT_GLOBAL_CONCURRENCY + 4
        assert pool._max_keepalive_connections == SNAPSHOT_GLOBAL_CONCURRENCY + 4
        assert pool._keepalive_expiry == pytest.approx(60.0)
        await client.close()

    asyncio.run(_run())
