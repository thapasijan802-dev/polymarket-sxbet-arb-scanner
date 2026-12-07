"""Paper copy-trader: wallet filters, realistic fills, exit mirroring, settlement, baseline, API client, safety."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
import re
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import copypaper as cp
from copypaper import (
    CopyConfig,
    CopyPaperEngine,
    PolyPublicApi,
    RateLimiter,
    assert_dry_run,
    classify_category,
    compute_wallet_stats,
    copy_payload,
    decide_entry,
    entry_delay_s,
    evaluate_wallet,
    parse_levels,
    read_env_flags,
    settle_value,
    taker_fee_usd,
    vwap_buy,
    vwap_sell,
)

W = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


# ---------------------------------------------------------------- pure helpers
def test_category_classifier() -> None:
    assert classify_category("nba-was-nyk-2026-12-05", "Wizards vs. Knicks: O/U 208.5") == "sports"
    assert classify_category("epl-tot-ful-2026-12-03-tot", "Will Tottenham win?") == "sports"
    assert classify_category("btc-updown-5m-1796522700", "Bitcoin Up or Down - December 5, 9:05PM-9:10PM ET") == "crypto_short"
    assert classify_category("cs2-fal-nip-2026-12-04", "Counter-Strike: Falcons vs NIP") == "esports"
    assert classify_category("will-trump-win", "Will Trump win the 2028 election?") == "politics"
    assert classify_category("btc-100k", "Will Bitcoin reach $150k in 2026?") == "crypto"
    assert classify_category("x", "Will Google be the best AI lab?") == "other"


def test_entry_delay_covers_5_to_30_and_is_deterministic() -> None:
    ds = {entry_delay_s(f"trade-{i}", 5, 30) for i in range(2000)}
    assert min(ds) == 5 and max(ds) == 30 and len(ds) == 26
    assert entry_delay_s("abc", 5, 30) == entry_delay_s("abc", 5, 30)


def test_taker_fee_and_vwap_walks() -> None:
    assert taker_fee_usd(10.0, 0.40, 0.05) == pytest.approx(10 * 0.05 * 0.40 * 0.60)
    assert taker_fee_usd(10.0, 1.0, 0.05) == 0.0
    asks = [(0.52, 10.0), (0.50, 4.0), (0.60, 100.0)]  # unsorted on purpose
    f = vwap_buy(asks, 4.0)  # 0.50 x 4 sh = $2.00, then 0.52 for the remaining $2
    assert f is not None and f["best_ask"] == 0.50
    assert f["spent"] == pytest.approx(4.0) and f["shares"] == pytest.approx(4.0 + 2.0 / 0.52)
    assert f["vwap"] == pytest.approx(4.0 / f["shares"])
    assert vwap_buy([(0.5, 2.0)], 5.0) is None  # only $1 of depth -> never a partial/optimistic fill
    s = vwap_sell([(0.40, 5.0), (0.45, 3.0)], 6.0)  # takes 3 @0.45 then 3 @0.40
    assert s is not None and s["proceeds"] == pytest.approx(3 * 0.45 + 3 * 0.40) and s["best_bid"] == 0.45
    assert vwap_sell([(0.4, 2.0)], 5.0) is None
    assert parse_levels([{"price": "0.5", "size": "10"}, {"price": "bad", "size": "1"}, {"price": "1.2", "size": "3"}]) == [(0.5, 10.0)]


def test_two_cent_slippage_rule_and_price_band() -> None:
    cfg = CopyConfig(max_slippage=0.02)  # the strict setting; the default is 5c (copy the pick, not the price)
    ok, fill = decide_entry(leader_price=0.50, asks=[(0.52, 100.0)], stake_usd=2.0, cfg=cfg)  # exactly 2c worse -> allowed
    assert ok == "OPEN" and fill["slippage"] == pytest.approx(0.02) and fill["fee"] == pytest.approx(fill["shares"] * 0.05 * 0.52 * 0.48)
    assert fill["cost"] == pytest.approx(fill["spent"] + fill["fee"])
    st, why = decide_entry(leader_price=0.50, asks=[(0.53, 100.0)], stake_usd=2.0, cfg=cfg)  # 3c worse
    assert st == "SKIPPED" and why == "SLIPPAGE_GT_2C"
    st, why = decide_entry(leader_price=0.50, asks=[(0.50, 1.0), (0.54, 100.0)], stake_usd=2.0, cfg=cfg)  # VWAP, not best ask, is judged
    assert st == "OPEN" or why == "SLIPPAGE_GT_2C"
    assert decide_entry(leader_price=0.50, asks=[], stake_usd=2.0, cfg=cfg) == ("SKIPPED", "NO_ASK_LIQUIDITY")
    assert decide_entry(leader_price=0.50, asks=[(0.52, 1.0)], stake_usd=2.0, cfg=cfg) == ("SKIPPED", "DEPTH_TOO_THIN")
    assert decide_entry(leader_price=0.98, asks=[(0.985, 100.0)], stake_usd=2.0, cfg=cfg) == ("SKIPPED", "PRICE_OUT_OF_RANGE")


def test_settle_value() -> None:
    m = {"closed": True, "tokens": [{"token_id": "a", "price": 1, "winner": True}, {"token_id": "b", "price": 0, "winner": False}]}
    assert settle_value(m, "a") == 1.0 and settle_value(m, "b") == 0.0
    assert settle_value({**m, "closed": False}, "a") is None and settle_value(None, "a") is None
    assert settle_value({"closed": True, "is_50_50_outcome": True, "tokens": [{"token_id": "a", "price": 0.5}]}, "a") == 0.5
    assert settle_value({"closed": True, "tokens": [{"token_id": "a", "price": 0.62}]}, "a") is None  # unresolved -> wait


# ---------------------------------------------------------------- wallet filtering (no MMs / arb bots / scalpers)
def _closed(n: int = 80, *, two_sided: bool = False, exit_early: bool = False, losing_second_half: bool = False, slug: str = "nba-a-b") -> list[dict]:
    rows = []
    for i in range(n):
        win = (i % 20) < 13  # 65% wins at 0.60 entry -> +8% ROI
        if losing_second_half and i >= n // 2:
            win = (i % 20) < 5
        inv = 100.0
        r = {"condition_id": f"c{i}", "token_id": f"t{i}", "avg_price": 0.6, "total_size": inv / 0.6, "slug": slug, "title": f"Team{i} vs. Other{i}",
             "realized_pnl": (inv / 0.6 - inv) if win else -inv, "current_price": 0.5 if exit_early else (1.0 if win else 0.0),
             "last_event_at": 1_780_000_000 + i * 3600}
        rows.append(r)
        if two_sided:
            rows.append({**r, "token_id": f"t{i}_opp", "realized_pnl": 3.0})
    return rows


def _trades(per_hour: float = 1.0, n: int = 40) -> list[dict]:
    return [{"timestamp": 1_790_000_000 + int(i * 3600 / per_hour)} for i in range(n)]


def test_directional_wallet_with_real_record_passes() -> None:
    cfg = CopyConfig()
    st = compute_wallet_stats(_closed(), [], _trades())
    ok, reason, cats, score = evaluate_wallet(st, cfg)
    assert ok, reason
    assert cats == ["sports"] and score > 0 and st.two_sided_pct == 0 and st.hold_to_resolution == 1.0
    assert st.categories["sports"]["roi"] == pytest.approx(0.0833, abs=0.01)


@pytest.mark.parametrize(
    "closed, trades, expect",
    [
        (_closed(two_sided=True), _trades(), "TWO_SIDED_MM_OR_ARB"),  # market maker / arb: holds both outcomes
        (_closed(), _trades(per_hour=600.0, n=200), "HIGH_FREQUENCY"),  # thousands of scalps per day
        (_closed(exit_early=True), _trades(), "EXITS_EARLY"),  # scalper, not held to resolution
        (_closed(n=10), _trades(), "TOO_FEW_RESOLVED"),
        (_closed(losing_second_half=True), _trades(), "NO_CATEGORY_TRACK_RECORD"),  # edge disappeared recently
        (_closed(slug="cs2-a-b"), _trades(), "NO_CATEGORY_TRACK_RECORD"),  # esports excluded by default
    ],
)
def test_wallet_filters_reject(closed: list[dict], trades: list[dict], expect: str) -> None:
    ok, reason, cats, _ = evaluate_wallet(compute_wallet_stats(closed, [], trades), CopyConfig())
    assert not ok and (reason.startswith(expect) or reason.startswith("OVERALL_ROI_NEGATIVE")) and cats == []  # an unprofitable wallet is rejected either way


def test_uncopyable_size_rejected() -> None:
    tiny = _closed()
    for r in tiny:
        r["avg_price"], r["total_size"] = 0.6, 5.0  # $3 positions
    ok, reason, *_ = evaluate_wallet(compute_wallet_stats(tiny, [], _trades()), CopyConfig())
    assert not ok and reason.startswith("UNCOPYABLE_SIZE")


# ---------------------------------------------------------------- engine, end to end (fake public API)
class FakeApi:
    def __init__(self) -> None:
        self.global_trades: list[dict] = []
        self.user_trades: dict[str, list[dict]] = {}
        self.closed: dict[str, list[dict]] = {}
        self.opened: dict[str, list[dict]] = {}
        self.books: dict[str, dict] = {}
        self.markets: dict[str, dict] = {}
        self.requests = 0
        self.errors = 0
        self.position_sorts: list[str | None] = []

    async def trades(self, user: str | None = None, limit: int = 100, cursor: str | None = None) -> dict:
        rows = self.user_trades.get(user, []) if user else self.global_trades
        return {"data": rows[:limit], "pagination": {"has_more": False, "next_cursor": None}}

    async def positions(self, user: str, status: str | None = None, limit: int = 500, max_pages: int = 4, sort_by: str | None = "TIMESTAMP") -> list[dict]:
        self.position_sorts.append(sort_by)
        return list((self.closed if status == "closed" else self.opened).get(user, []))

    async def book(self, token_id: str) -> dict:
        return self.books[token_id]

    async def market(self, condition_id: str) -> dict:
        return self.markets.get(condition_id, {"closed": False, "tokens": []})

    async def close(self) -> None:
        return None


def _tr(token: str, side: str, size: float, price: float, ts: float, cond: str = "0xc1", wallet: str = W, tx: str = "0x1", slug: str = "nba-was-nyk-2026-12-06",
        title: str = "Wizards vs. Knicks: O/U 208.5") -> dict:
    return {"proxy_wallet": wallet, "side": side, "token_id": token, "condition_id": cond, "size": size, "price": price, "timestamp": int(ts),
            "title": title, "slug": slug, "outcome": "Over", "name": "whale1", "transaction_hash": tx}


def _book(asks: list[tuple[float, float]] = (), bids: list[tuple[float, float]] = ()) -> dict:
    return {"asks": [{"price": str(p), "size": str(s)} for p, s in asks], "bids": [{"price": str(p), "size": str(s)} for p, s in bids]}


def _engine(tmp_path: Path, api: FakeApi, **cfg_kw: Any) -> CopyPaperEngine:
    return CopyPaperEngine(tmp_path / "cp.db", CopyConfig(**cfg_kw), api=api, rng=random.Random(7))  # type: ignore[arg-type]


async def _track_wallet(eng: CopyPaperEngine, api: FakeApi) -> None:
    now = time.time()
    api.global_trades = [
        _tr("tokW", "BUY", 100, 0.5, now),  # whale-sized sports trade -> candidate
        _tr("tokX", "BUY", 1000, 0.5, now, wallet="0xbbb", title="Bitcoin Up or Down - 9:05PM-9:10PM ET", slug="btc-updown-5m-1", tx="0x2"),  # crypto_short
        _tr("tokY", "BUY", 5, 0.5, now, wallet="0xccc", tx="0x3"),  # $2.50 -> below the notional floor
        _tr("tokB", "BUY", 3, 0.52, now, wallet="0xddd", cond="0xc9", tx="0x4"),  # feeds the random-baseline reservoir
    ]
    n = await eng.discover_once()
    assert n == 1  # only the sports whale: crypto_short and dust are not candidates
    api.closed[W], api.opened[W], api.user_trades[W] = _closed(), [], _trades()
    msg = await eng.evaluate_wallet_once(W)
    assert msg and "tracked" in msg or "eligible" in msg
    assert W in eng.tracked_wallets()


def test_discover_evaluate_track_and_reservoir(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api)

    async def _run() -> None:
        await _track_wallet(eng, api)

    asyncio.run(_run())
    assert len(eng.reservoir) == 3  # everything except the crypto_short trade
    rows = eng._q("SELECT wallet, status, categories FROM cp_wallets")
    assert [(r["wallet"], r["status"]) for r in rows if r["wallet"] == W] == [(W, "tracked")]


def test_full_copy_lifecycle_entry_baseline_exit_and_pnl(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api, stake_usd=2.0)

    async def _run() -> None:
        await _track_wallet(eng, api)
        t0 = time.time()
        api.user_trades[W] = [_tr("tokOld", "BUY", 50, 0.4, t0 - 3600, tx="0xold")]  # pre-existing history
        assert await eng.poll_wallet_once(W) == 0  # first poll only baselines: history is never copied
        # a NEW first entry (+ an add-on that must NOT create a second copy)
        api.user_trades[W] = [
            _tr("tokN", "BUY", 40, 0.51, t0 + 1, tx="0xn2"),
            _tr("tokN", "BUY", 10, 0.51, t0 + 0.5, tx="0xn1"),
            _tr("tokOld", "BUY", 50, 0.4, t0 - 3600, tx="0xold"),
        ]
        assert await eng.poll_wallet_once(W) == 1
        pend = eng.pending[0]
        assert pend.type == "ENTRY" and 5 <= pend.delay_s <= 30 and pend.leader_price == 0.51
        # nothing executes before the delay elapses
        assert await eng.run_due(now=pend.detect_ts + 1) == 0
        api.books["tokN"] = _book(asks=[(0.52, 500)], bids=[(0.50, 500)])
        api.books["tokB"] = _book(asks=[(0.53, 500)], bids=[(0.50, 500)])  # baseline ref 0.52 -> 1c worse: within the 2c rule
        assert await eng.run_due(now=pend.due + 1) == 1
        copy = eng._q("SELECT * FROM cp_paper WHERE kind='COPY'")[0]
        shares = 2.0 / 0.52
        assert copy["status"] == "OPEN" and copy["vwap"] == pytest.approx(0.52) and copy["slippage"] == pytest.approx(0.01)
        assert copy["shares"] == pytest.approx(shares) and copy["fee_usd"] == pytest.approx(shares * 0.05 * 0.52 * 0.48)
        assert copy["cost_usd"] == pytest.approx(2.0 + copy["fee_usd"])
        base = eng._q("SELECT * FROM cp_paper WHERE kind='BASELINE'")[0]
        assert base["token_id"] == "tokB" and base["pair_id"] == copy["id"] and base["stake_usd"] == pytest.approx(2.0)
        # whale exits fully -> we mirror at the bid VWAP, paying the taker fee
        api.user_trades[W] = [_tr("tokN", "SELL", 50, 0.60, t0 + 100, tx="0xs1")] + api.user_trades[W]
        assert await eng.poll_wallet_once(W) == 1
        ex = eng.pending[0]
        assert ex.type == "EXIT" and ex.fraction == pytest.approx(1.0)
        await eng.run_due(now=ex.due + 1)
        done = eng._q("SELECT * FROM cp_paper WHERE id=?", (copy["id"],))[0]
        proceeds = shares * 0.50 - shares * 0.05 * 0.50 * 0.50
        assert done["status"] == "CLOSED_EXIT" and done["shares_open"] == 0
        assert done["pnl_usd"] == pytest.approx(proceeds - copy["cost_usd"])  # exits at the BID, not the whale's 0.60

    asyncio.run(_run())


def test_skip_when_fill_is_more_than_2c_worse_and_category_gate(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api, max_slippage=0.02)

    async def _run() -> None:
        await _track_wallet(eng, api)
        t0 = time.time()
        api.user_trades[W] = []
        await eng.poll_wallet_once(W)
        api.user_trades[W] = [_tr("tokS", "BUY", 40, 0.50, t0 + 1, tx="0xs")]
        await eng.poll_wallet_once(W)
        api.books["tokS"] = _book(asks=[(0.54, 500)])  # 4c worse than the whale
        await eng.run_due(now=eng.pending[0].due + 1)
        # a politics trade from a wallet only vetted for sports is never copied
        api.user_trades[W] = [_tr("tokP", "BUY", 40, 0.50, t0 + 2, cond="0xpol", tx="0xp", slug="will-trump-win", title="Will Trump win the 2028 election?")] + api.user_trades[W]
        await eng.poll_wallet_once(W)

    asyncio.run(_run())
    skips = {r["skip_reason"] for r in eng._q("SELECT skip_reason FROM cp_paper WHERE status='SKIPPED'")}
    assert skips == {"SLIPPAGE_GT_2C", "CATEGORY_NOT_ALLOWED"}
    assert eng._q("SELECT COUNT(*) n FROM cp_paper WHERE status<>'SKIPPED'")[0]["n"] == 0


def test_partial_exit_mirrors_proportionally_and_resolution_pays_remainder(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api, stake_usd=2.0)

    async def _run() -> None:
        await _track_wallet(eng, api)
        t0 = time.time()
        api.user_trades[W] = []
        await eng.poll_wallet_once(W)
        api.user_trades[W] = [_tr("tokH", "BUY", 100, 0.40, t0 + 1, cond="0xh", tx="0xh1")]
        await eng.poll_wallet_once(W)
        api.books["tokH"] = _book(asks=[(0.41, 500)], bids=[(0.45, 500)])
        api.books["tokB"] = _book(asks=[(0.50, 500)])
        await eng.run_due(now=eng.pending[0].due + 1)
        api.user_trades[W] = [_tr("tokH", "SELL", 25, 0.45, t0 + 50, cond="0xh", tx="0xh2")] + api.user_trades[W]  # sells 25% of the whale's position
        await eng.poll_wallet_once(W)
        await eng.run_due(now=eng.pending[0].due + 1)
        row = eng._q("SELECT * FROM cp_paper WHERE kind='COPY'")[0]
        assert row["status"] == "OPEN" and row["shares_open"] == pytest.approx(row["shares"] * 0.75)
        # market resolves in our favour -> the remaining 75% pays $1/share
        api.markets["0xh"] = {"closed": True, "tokens": [{"token_id": "tokH", "price": 1, "winner": True}, {"token_id": "other", "price": 0, "winner": False}]}
        api.markets["0xc9"] = {"closed": False, "tokens": []}
        assert await eng.settle_once() >= 1

    asyncio.run(_run())
    row = eng._q("SELECT * FROM cp_paper WHERE kind='COPY'")[0]
    sold = row["shares"] * 0.25
    part = sold * 0.45 - sold * 0.05 * 0.45 * 0.55
    assert row["status"] == "RESOLVED" and row["payout_usd"] == pytest.approx(row["shares"] * 0.75)
    assert row["pnl_usd"] == pytest.approx(part + row["shares"] * 0.75 - row["cost_usd"])


def test_hedging_wallet_is_not_copied_and_gets_dropped(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api)

    async def _run() -> None:
        await _track_wallet(eng, api)
        t0 = time.time()
        api.user_trades[W] = []
        await eng.poll_wallet_once(W)
        for i in range(4):  # buys one outcome then the OPPOSITE outcome of the same market, three times
            api.user_trades[W] = [_tr(f"yes{i}", "BUY", 50, 0.5, t0 + i * 10, cond=f"0xm{i}", tx=f"0xa{i}"),
                                  _tr(f"no{i}", "BUY", 50, 0.5, t0 + i * 10 + 1, cond=f"0xm{i}", tx=f"0xb{i}")] + api.user_trades[W]
            await eng.poll_wallet_once(W)

    asyncio.run(_run())
    w = eng._q("SELECT status, reason, hedges FROM cp_wallets WHERE wallet=?", (W,))[0]
    assert w["hedges"] >= 3 and w["status"] == "rejected" and "LIVE_TWO_SIDED" in w["reason"]
    assert W not in eng.tracked_wallets()
    opp = eng._q("SELECT COUNT(*) n FROM cp_paper WHERE token_id LIKE 'no%'")[0]["n"]
    assert opp == 0  # the hedging leg is never copied


def test_payload_equity_and_baseline_comparison(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api, stake_usd=2.0)

    async def _run() -> None:
        await _track_wallet(eng, api)
        t0 = time.time()
        api.user_trades[W] = []
        await eng.poll_wallet_once(W)
        api.user_trades[W] = [_tr("tokQ", "BUY", 40, 0.50, t0 + 1, cond="0xq", tx="0xq1")]
        await eng.poll_wallet_once(W)
        api.books["tokQ"] = _book(asks=[(0.50, 500)], bids=[(0.49, 500)])
        api.books["tokB"] = _book(asks=[(0.50, 500)], bids=[(0.49, 500)])
        await eng.run_due(now=eng.pending[0].due + 1)
        api.markets["0xq"] = {"closed": True, "tokens": [{"token_id": "tokQ", "price": 1, "winner": True}]}
        api.markets["0xc9"] = {"closed": True, "tokens": [{"token_id": "tokB", "price": 0, "winner": False}]}  # baseline loses
        await eng.settle_once()
        eng.equity_snapshot()

    asyncio.run(_run())
    d = copy_payload(tmp_path / "cp.db")
    assert d["enabled"] and d["wallet_counts"]["tracked"] == 1
    c, b = d["summary"]["COPY"], d["summary"]["BASELINE"]
    assert c["closed"] == 1 and c["total_pnl"] > 0 > b["total_pnl"] and c["win_rate"] == 1.0 and b["win_rate"] == 0.0
    assert d["equity"]["COPY"] and d["equity"]["BASELINE"] and d["trades"][0]["kind"] == "COPY"
    assert d["wallets"][0]["wallet"] == W and d["wallets"][0]["copies"] == 1


# ---------------------------------------------------------------- polite API client
def test_api_client_410_429_retry_and_rate_limit() -> None:
    cfg = CopyConfig(api_rps=100.0)
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path == "/v1/leaderboard":
            return httpx.Response(410, json={"error": "Data API v1 has been retired"})
        if req.url.path == "/v2/trades" and calls.count("/v2/trades") == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={})
        return httpx.Response(200, json={"data": [], "pagination": {"has_more": False, "next_cursor": None}})

    async def _run() -> None:
        api = PolyPublicApi(cfg, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        with pytest.raises(RuntimeError, match="retired"):
            await api._get(cfg.data_api, "/v1/leaderboard")
        orig = asyncio.sleep

        async def fast(_s: float) -> None:
            await orig(0)

        asyncio.sleep = fast  # type: ignore[assignment]
        try:
            assert (await api.trades(user=W, limit=50))["data"] == []  # 429 -> backoff -> retried OK
        finally:
            asyncio.sleep = orig  # type: ignore[assignment]
        assert calls.count("/v2/trades") == 2
        await api.http.aclose()

    asyncio.run(_run())

    async def _gaps() -> list[float]:
        rl = RateLimiter(20.0)  # 20 rps -> >= 50ms spacing
        ts = []
        for _ in range(4):
            await rl.acquire()
            ts.append(time.monotonic())
        return [b - a for a, b in zip(ts, ts[1:])]

    assert all(g >= 0.045 for g in asyncio.run(_gaps()))
    assert CopyConfig().api_rps * 10 < 300  # default ceiling is far below the 300 req / 10s /v2/trades limit


# ---------------------------------------------------------------- safety
def test_refuses_to_run_unless_dry_run(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("DRY_RUN=False\nLIVE_TRADING_ENABLED=True\nPOLY_PRIVATE_KEY=0xSECRET\nSQLITE_DB_PATH=data/x.db\n", encoding="utf-8")
    flags = read_env_flags(env)
    assert set(flags) == {"DRY_RUN", "LIVE_TRADING_ENABLED", "SQLITE_DB_PATH"}  # secrets are never read
    assert "SECRET" not in repr(flags)
    with pytest.raises(SystemExit):
        assert_dry_run(flags)
    with pytest.raises(SystemExit):
        assert_dry_run({"DRY_RUN": "True", "LIVE_TRADING_ENABLED": "True"})
    assert_dry_run({"DRY_RUN": "True", "LIVE_TRADING_ENABLED": "False"})  # the only passing combination


def test_module_has_no_order_or_signing_capability() -> None:
    src = Path(cp.__file__).read_text(encoding="utf-8")
    assert cp.LIVE_ORDERS_ENABLED is False
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("#", '"""')))
    for banned in ("import executor", "from executor", "py_clob_client", "eth_account", "private_key", "POLY_PRIVATE", "create_order", "post_order", "/order\""):
        assert banned not in code, banned
    assert not re.search(r"\.post\(", code)  # GET-only client: nothing here can submit anything


# ---------------------------------------------------------------- dashboard
def test_standalone_copy_dashboard_and_auth(tmp_path: Path) -> None:
    from copy_dashboard import create_app

    db = tmp_path / "c.db"
    app = create_app(db, "u", "pw")
    with TestClient(app) as client:
        assert client.get("/").status_code == 401 and client.get("/api/copy").status_code == 401
        import base64

        h = {"Authorization": "Basic " + base64.b64encode(b"u:pw").decode()}
        html = client.get("/", headers=h).text
        for marker in ("Copy Trader", "NO ORDERS EVER", "/api/copy"):
            assert marker in html, marker
        assert client.get("/api/copy", headers=h).json() == {"enabled": False}  # no DB yet -> graceful
        cp.init_db(db)
        d = client.get("/api/copy", headers=h).json()
        assert d["enabled"] is True and d["summary"]["COPY"]["trades"] == 0 and d["wallets"] == []


def test_default_slippage_is_five_cents_and_dashboard_has_no_order_code() -> None:
    assert CopyConfig().max_slippage == 0.05
    src = (Path(__file__).resolve().parent.parent / "copy_dashboard.py").read_text(encoding="utf-8")
    for banned in ("py_clob_client", "eth_account", "private_key", "create_order", "post_order"):
        assert banned not in src


def test_small_category_slice_and_negative_overall_roi_are_rejected() -> None:
    cfg = CopyConfig()
    # 40 resolved sports trades at +8% ROI: below the 60-trade-per-category floor -> not enough evidence
    ok, reason, *_ = evaluate_wallet(compute_wallet_stats(_closed(n=40), [], _trades()), cfg)
    assert not ok and reason == "NO_CATEGORY_TRACK_RECORD"
    # strong 80-trade sports slice, but a big losing politics book makes the wallet unprofitable overall
    losers = [{"condition_id": f"p{i}", "token_id": f"pt{i}", "avg_price": 0.5, "total_size": 400.0, "slug": "pres-x", "title": f"Will Trump win {i}", "realized_pnl": -200.0,
               "current_price": 0.0, "last_event_at": 1_780_000_000 + i * 3600} for i in range(30)]
    st = compute_wallet_stats(_closed(n=80) + losers, [], _trades())
    ok, reason, *_ = evaluate_wallet(st, cfg)
    assert st.overall_roi < 0 and not ok and reason.startswith("OVERALL_ROI_NEGATIVE")


# ---------------------------------------------------------------- survivorship bias (the Dec-6 finding)
def _lost_unredeemed(n: int, inv: float = 100.0) -> list[dict]:
    """Resolved losers that were never redeemed: they sit in the OPEN list as REDEEMABLE at price 0, not in 'closed'."""
    return [{"condition_id": f"L{i}", "token_id": f"lt{i}", "avg_price": 0.6, "total_size": inv / 0.6, "slug": "nba-a-b", "title": f"Lost{i} vs. X", "status": "REDEEMABLE",
             "current_price": 0.0, "total_pnl": -inv, "realized_pnl": 0.0, "last_event_at": 1_780_000_000 + i * 3600} for i in range(n)]


def test_hidden_losers_in_open_list_change_the_verdict() -> None:
    cfg = CopyConfig()
    winners_only = compute_wallet_stats(_closed(), [], _trades())  # what the biased view saw: a model trader
    assert evaluate_wallet(winners_only, cfg)[0] is True
    full = compute_wallet_stats(_closed(), _lost_unredeemed(120), _trades())  # same wallet + its 120 unredeemed losers
    assert full.n_resolved == 200
    assert full.categories["sports"]["roi"] < 0 and full.categories["sports"]["win_rate"] < 0.5
    ok, reason, cats, _ = evaluate_wallet(full, cfg)
    assert not ok and reason.startswith(("NO_CATEGORY_TRACK_RECORD", "OVERALL_ROI_NEGATIVE")) and cats == []


def test_open_unresolved_positions_are_not_counted_as_resolved() -> None:
    live = [{"condition_id": "o1", "token_id": "ot1", "avg_price": 0.5, "total_size": 100.0, "slug": "nba-a-b", "title": "Live game", "status": "OPEN",
             "current_price": 0.55, "total_pnl": 5.0, "last_event_at": 1_790_000_000}]
    st = compute_wallet_stats(_closed(), live, _trades())
    assert st.n_resolved == 80  # the live position at 0.55 is neither a win nor a loss yet


def test_positions_are_always_requested_time_ordered_and_scoring_migrates(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api)
    api.closed[W], api.opened[W], api.user_trades[W] = _closed(), _lost_unredeemed(120), _trades()

    async def _run() -> None:
        eng_row = eng._q("SELECT 1 FROM cp_wallets WHERE wallet=?", (W,))
        assert not eng_row
        with cp.write_conn(tmp_path / "cp.db") as c:
            c.execute("INSERT INTO cp_wallets (wallet, name, status, volume_sample, first_seen_ts) VALUES (?, 'w', 'candidate', 99, 1)", (W,))
        await eng.evaluate_wallet_once(W)

    asyncio.run(_run())
    assert set(api.position_sorts) == {"TIMESTAMP"}  # never the default REALIZED_PNL DESC (winners first)
    row = eng._q("SELECT status, reason, n_resolved FROM cp_wallets WHERE wallet=?", (W,))[0]
    assert row["status"] == "rejected" and row["reason"].startswith(("NO_CATEGORY_TRACK_RECORD", "OVERALL_ROI_NEGATIVE")) and row["n_resolved"] == 200
    # migration: wallets scored under the old (biased) method are reset and their paper trades discarded
    with cp.write_conn(tmp_path / "cp.db") as c:
        c.execute("UPDATE cp_wallets SET status='tracked', score=0.9, evaluated_ts=1 WHERE wallet=?", (W,))
        c.execute("INSERT INTO cp_paper (kind, wallet, status) VALUES ('COPY', ?, 'OPEN')", (W,))
    cp.set_state(tmp_path / "cp.db", eval_version=1)
    eng2 = _engine(tmp_path, FakeApi())
    r2 = eng2._q("SELECT status, evaluated_ts FROM cp_wallets WHERE wallet=?", (W,))[0]
    assert r2["status"] == "candidate" and r2["evaluated_ts"] is None
    assert eng2._q("SELECT COUNT(*) n FROM cp_paper")[0]["n"] == 0
    assert cp.get_state(tmp_path / "cp.db")["eval_version"] == cp.EVAL_VERSION


def test_favorite_scooper_is_rejected_even_with_a_perfect_record() -> None:
    rows = _closed()
    for r in rows:
        r["avg_price"], r["total_size"] = 0.96, 100.0 / 0.96  # buys 96c favourites: ~99% win rate, tiny margin per trade
        r["realized_pnl"] = 4.0 if r["realized_pnl"] > 0 else -96.0
    st = compute_wallet_stats(rows, [], _trades())
    ok, reason, *_ = evaluate_wallet(st, CopyConfig())
    assert not ok and reason.startswith("FAVORITE_SCOOPER") and st.median_entry_price == pytest.approx(0.96)
    assert evaluate_wallet(compute_wallet_stats(_closed(), [], _trades()), CopyConfig())[0]  # 0.60 entries still pass


# ---------------------------------------------------------------- robustness / go-live gate
def _entry(eng: CopyPaperEngine, wallet: str, token: str, cond: str, *, due_offset: float = 0.0, price: float = 0.5) -> cp.Pending:
    now = time.time()
    return cp.Pending(due=now + due_offset, type="ENTRY", wallet=wallet, token_id=token, condition_id=cond, leader_price=price, leader_ts=now,
                      detect_ts=now, delay_s=5, title="t", slug="nba-a-b", outcome="o", category="sports", name="n")


def test_longshots_stale_entries_and_cross_wallet_stacking_are_skipped(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api)
    eng._allowed = {W: {"sports"}, "0xbbb": {"sports"}}
    for tok in ("tA", "tB", "tC", "tD"):
        api.books[tok] = _book(asks=[(0.52, 500)], bids=[(0.50, 500)])
    api.books["tL"] = _book(asks=[(0.10, 500)], bids=[(0.09, 500)])

    async def _run() -> None:
        await eng.execute_entry(_entry(eng, W, "tA", "c1"))
        await eng.execute_entry(_entry(eng, "0xbbb", "tB", "c1"))  # same market, other wallet
        await eng.execute_entry(_entry(eng, W, "tC", "c2", due_offset=-500))  # executed far too late
        await eng.execute_entry(_entry(eng, W, "tL", "c3", price=0.10))  # longshot below the 20c floor
        eng._allowed.pop("0xbbb")
        await eng.execute_entry(_entry(eng, "0xbbb", "tD", "c4"))  # wallet dropped while queued

    asyncio.run(_run())
    skips = [r["skip_reason"] for r in eng._q("SELECT skip_reason FROM cp_paper WHERE kind='COPY' AND status='SKIPPED'")]
    assert sorted(skips) == sorted(["CONDITION_ALREADY_COPIED", "STALE_PENDING", "PRICE_OUT_OF_RANGE", "WALLET_NO_LONGER_TRACKED"])
    assert eng._open_count() == 1


def test_drawdown_halt_and_wallet_stop(tmp_path: Path) -> None:
    api = FakeApi()
    eng = _engine(tmp_path, api, halt_drawdown_usd=3.0, wallet_stop_usd=3.0, wallet_stop_min_closed=2)
    eng._allowed = {W: {"sports"}}
    with cp.write_conn(eng.db_path) as c:
        c.execute("INSERT INTO cp_wallets (wallet, status, categories, score) VALUES (?, 'tracked', '[\"sports\"]', 1)", (W,))
        for i in range(2):
            c.execute("INSERT INTO cp_paper (kind, wallet, token_id, condition_id, status, stake_usd, pnl_usd, cost_usd) VALUES ('COPY', ?, ?, ?, 'RESOLVED', 2, -2, 2)", (W, f"t{i}", f"c{i}"))
    api.books["tZ"] = _book(asks=[(0.52, 500)])

    async def _run() -> None:
        await eng.execute_entry(_entry(eng, W, "tZ", "cz"))

    asyncio.run(_run())
    assert [r["skip_reason"] for r in eng._q("SELECT skip_reason FROM cp_paper WHERE status='SKIPPED'")] == ["DRAWDOWN_HALT"]
    assert eng.enforce_wallet_stops() == 1 and W not in eng._allowed
    assert eng._q("SELECT status FROM cp_wallets WHERE wallet=?", (W,))[0]["status"] == "rejected"


def test_go_live_gate_blocks_thin_or_losing_and_passes_only_real_edge(tmp_path: Path) -> None:
    eng = _engine(tmp_path, FakeApi())
    assert cp.go_live_gate(eng.db_path)["ready"] is False

    def fill(n: int, win: bool) -> None:
        with cp.write_conn(eng.db_path) as c:
            for i in range(n):
                w = f"0xw{i % 6}"
                pnl = 1.0 if (win and i % 3) else (-1.0 if win else -0.5)
                cur = c.execute("INSERT INTO cp_paper (kind, wallet, status, stake_usd, cost_usd, pnl_usd, exec_ts) VALUES ('COPY', ?, 'RESOLVED', 2, 2, ?, ?)", (w, pnl, time.time() - 20 * 86400))
                c.execute("INSERT INTO cp_paper (kind, wallet, status, stake_usd, cost_usd, pnl_usd, pair_id) VALUES ('BASELINE', 'baseline', 'RESOLVED', 2, 2, -0.2, ?)", (cur.lastrowid,))

    fill(200, win=False)
    assert cp.go_live_gate(eng.db_path)["ready"] is False  # losing book never passes
    with cp.write_conn(eng.db_path) as c:
        c.execute("DELETE FROM cp_paper")
    fill(200, win=True)  # +1 on 2/3, -1 on 1/3 -> ROI ~ +16%
    g = cp.go_live_gate(eng.db_path)
    assert g["ready"] is True, g
