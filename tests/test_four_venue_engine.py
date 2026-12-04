"""4-venue dry-run upgrade: spreads/periods gates, BetDEX + Limitless math, cross-venue engine, live hard block."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import Any

import httpx
import orjson
import pytest

from math_engine import (
    betdex_back_cost,
    betdex_lay_cost,
    compute_sx_effective_cost,
    limitless_cost,
)
from matcher import (
    classify_period_scope,
    is_european_3way_handicap,
    is_strict_half_line,
    subperiod_scope_mismatch,
    validate_spread_complement,
)
from venues.base import CanonicalVenueMarket, LiveExecutionBlocked, VenueAdapter, VenueQuote, assert_live_execution_allowed
from venues.betdex import BetDexAdapter, betdex_best_levels
from venues.limitless import LIMITLESS_SIZE_SCALE, LimitlessAdapter, limitless_book_best, parse_limitless_metadata
from xvenue import MultiVenueEngine, compatibility_reject, evaluate_combo, side_alignment

# ---------------------------------------------------------------- spreads / 3-way / periods


def test_spread_polarity_requires_opposite_team_and_opposite_sign() -> None:
    q = "Spread: Lakers (-3.5)"
    assert validate_spread_complement(q, "Lakers", "Celtics +3.5") is True
    assert validate_spread_complement(q, "Lakers", "Lakers +3.5") is False  # same team, opposite sign
    assert validate_spread_complement(q, "Lakers", "Lakers -3.5") is False  # same team, same sign
    assert validate_spread_complement(q, "Lakers", "Celtics -3.5") is False  # opposite team, same sign
    for bad in (3.0, -7.0, 2.25, -1.75):
        assert is_strict_half_line(bad) is False
    assert is_strict_half_line(-3.5) and is_strict_half_line(10.5)


@pytest.mark.parametrize(
    "text",
    [
        "European Handicap: Arsenal -1",
        "3-Way Handicap Arsenal (-1)",
        "Handicap (3-Way): Chelsea +1",
        "Arsenal Handicap -1 / Draw (-1) / Chelsea +1",
    ],
)
def test_three_way_european_handicap_rejected(text: str) -> None:
    assert is_european_3way_handicap(text) is True


def test_asian_two_way_half_line_handicap_not_flagged_as_european() -> None:
    assert is_european_3way_handicap("Spread: Arsenal (-1.5)", "Arsenal", "Chelsea +1.5") is False


def test_cross_period_first_half_never_pairs_with_full_game() -> None:
    assert subperiod_scope_mismatch("1st half total o/u 105.5", "over 105.5", "HALF_1", "FULL_INCL_OT")
    assert subperiod_scope_mismatch("q1 spread", "lakers -3.5", "Q1", "FULL_INCL_OT")
    assert subperiod_scope_mismatch("q1 spread", "lakers -3.5", "Q1", "Q2")
    # Same period, different spellings -> compatible (the old literal-term filter rejected these)
    assert classify_period_scope("1H Total", sport="basketball") == classify_period_scope("1st Half Total", sport="basketball") == "HALF_1"
    assert classify_period_scope("Q1 Spread", sport="basketball") == classify_period_scope("1st Quarter Spread", sport="basketball") == "Q1"
    assert subperiod_scope_mismatch("1h total", "over 50.5", "HALF_1", "HALF_1") == ""


def test_sx_subperiod_type_scope_comes_from_allowlist_not_text() -> None:
    # SX Q1 spread (type 64) outcome text carries no period words; must classify Q1, never FULL_INCL_OT
    assert classify_period_scope("Lakers -3.5 Celtics +3.5", sport="basketball", market_type=64) == "Q1"
    assert classify_period_scope("Over 105.5 Under 105.5", sport="basketball", market_type=77) == "HALF_1"
    assert classify_period_scope("Over 220.5 Under 220.5", sport="basketball", market_type=28) == "FULL_INCL_OT"
    # Text period words still win over a (fake) full-game type id
    assert classify_period_scope("1st Half Total O/U 105.5", sport="basketball", market_type=28) == "HALF_1"


def test_engine_rejects_cross_period_and_tie_rule_mismatch() -> None:
    a = _cvm("polymarket", "p1", "MONEYLINE_2WAY", "Lakers", "Celtics")
    b = _cvm("limitless", "l1", "MONEYLINE_2WAY", "Lakers", "Celtics")
    b.period_scope = "HALF_1"
    assert "period_scope" in compatibility_reject(a, b)
    nfl_a = _cvm("sxbet", "s1", "MONEYLINE_2WAY", "Chiefs", "Rams", sport="american_football", tie_rule="VOID")
    nfl_b = _cvm("limitless", "l2", "MONEYLINE_2WAY", "Chiefs", "Rams", sport="american_football", tie_rule="HALF")
    assert "tie settlement" in compatibility_reject(nfl_a, nfl_b)


# ---------------------------------------------------------------- BetDEX


def test_betdex_against_is_back_and_for_is_lay_never_inverted() -> None:
    levels = [
        {"side": "Against", "outcomeId": "o1", "price": 2.10, "amount": 40.0},
        {"side": "Against", "outcomeId": "o1", "price": 2.05, "amount": 90.0},
        {"side": "For", "outcomeId": "o1", "price": 2.20, "amount": 25.0},
        {"side": "For", "outcomeId": "o1", "price": 2.30, "amount": 60.0},
        {"side": "Against", "outcomeId": "o2", "price": 1.80, "amount": 10.0},
    ]
    back, lay = betdex_best_levels(levels, "o1")
    assert back == (2.10, 40.0)  # best (highest) resting Against -> we BACK at 2.10
    assert lay == (2.20, 25.0)  # best (lowest) resting For -> we LAY at 2.20


def test_betdex_one_percent_profit_commission_math() -> None:
    # Back 2.10 with 1% on profit: payout per $1 stake = 1 + 0.99*1.10 = 2.089
    assert betdex_back_cost(2.10) == pytest.approx(1.0 / 2.089)
    assert betdex_back_cost(2.10) == pytest.approx(compute_sx_effective_cost(2.10, 0.01)[1])
    # Lay 2.20: liability 1.20 per $1 backer stake; win 1.20 + 0.99 -> cost = 1.20 / 2.19
    assert betdex_lay_cost(2.20) == pytest.approx(1.20 / 2.19)
    # Commission only ever increases cost
    assert betdex_back_cost(2.10) > 1 / 2.10
    assert betdex_lay_cost(2.20) > (2.20 - 1) / 2.20


def test_betdex_parse_markets_and_quotes() -> None:
    ad = BetDexAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    now = time.time()
    ko = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 7200))
    body = {
        "markets": [
            {"id": "m1", "status": "Open", "suspended": False, "inPlayStatus": "PrePlay", "name": "Moneyline",
             "event": {"ref": "events.id", "ids": ["e1"]}, "marketType": {"ref": "marketTypes.id", "ids": ["MONEYLINE"]},
             "marketOutcomes": {"ref": "marketOutcomes.id", "ids": ["o1", "o2"]}},
            {"id": "m2", "status": "Open", "suspended": False, "inPlayStatus": "PrePlay", "name": "Full Time Result",
             "event": {"ref": "events.id", "ids": ["e2"]}, "marketType": {"ref": "marketTypes.id", "ids": ["FOOTBALL_FULL_TIME_RESULT"]},
             "marketOutcomes": {"ref": "marketOutcomes.id", "ids": ["h", "d", "a"]}},
            {"id": "m3", "status": "Open", "suspended": False, "inPlayStatus": "PrePlay", "name": "1st Half Winner",
             "event": {"ref": "events.id", "ids": ["e1"]}, "marketType": {"ref": "marketTypes.id", "ids": ["FIRST_HALF_MONEYLINE"]},
             "marketOutcomes": {"ref": "marketOutcomes.id", "ids": ["o1", "o2"]}},
        ],
        "marketOutcomes": [
            {"id": "o1", "title": "Los Angeles Lakers", "ordering": 0}, {"id": "o2", "title": "Boston Celtics", "ordering": 1},
            {"id": "h", "title": "Arsenal", "ordering": 0}, {"id": "d", "title": "Draw", "ordering": 1}, {"id": "a", "title": "Chelsea", "ordering": 2},
        ],
        "events": [
            {"id": "e1", "name": "Los Angeles Lakers v Boston Celtics", "expectedStartTime": ko, "eventGroup": {"ref": "eventGroups.id", "ids": ["g1"]}},
            {"id": "e2", "name": "Arsenal v Chelsea", "expectedStartTime": ko, "eventGroup": {"ref": "eventGroups.id", "ids": ["g2"]}},
        ],
        "eventGroups": [{"id": "g1", "name": "NBA", "subcategory": {"ref": "subcategories.id", "ids": ["s1"]}},
                        {"id": "g2", "name": "EPL", "subcategory": {"ref": "subcategories.id", "ids": ["s2"]}}],
        "subcategories": [{"id": "s1", "name": "Basketball", "category": {"ref": "categories.id", "ids": ["c1"]}},
                          {"id": "s2", "name": "Football", "category": {"ref": "categories.id", "ids": ["c1"]}}],
        "categories": [{"id": "c1", "name": "Sports"}],
    }
    ms = ad.parse_markets_page(body, now)
    fams = sorted((m.market_family, m.period_scope) for m in ms)
    assert fams.count(("MONEYLINE_2WAY", "FULL_INCL_OT")) == 1  # 1st-half market m3 excluded
    assert fams.count(("BINARY_1X2_LEG", "REGULATION")) == 3
    ml = next(m for m in ms if m.market_family == "MONEYLINE_2WAY")
    assert ml.sport == "basketball" and ml.tie_rule == "UNVERIFIED"
    levels = [
        {"side": "Against", "outcomeId": "o1", "price": 1.90, "amount": 100.0},
        {"side": "For", "outcomeId": "o2", "price": 2.00, "amount": 50.0},  # lay Celtics @2.00 == back Lakers
        {"side": "Against", "outcomeId": "o2", "price": 2.02, "amount": 30.0},
    ]
    q = {x.side: x for x in ad.quotes_from_prices(ml, levels, now)}
    assert q["a"].cost == pytest.approx(min(betdex_back_cost(1.90), betdex_lay_cost(2.00)))
    assert q["b"].price_kind == "back_decimal" and q["b"].raw_price == 2.02
    draw = next(m for m in ms if m.subject == "draw")
    dq = {x.side: x for x in ad.quotes_from_prices(draw, [{"side": "Against", "outcomeId": "d", "price": 3.4, "amount": 20},
                                                              {"side": "For", "outcomeId": "d", "price": 3.6, "amount": 20}], now)}
    assert dq["a"].price_kind == "back_decimal" and dq["b"].price_kind == "lay_decimal"
    assert dq["b"].max_payout == pytest.approx(20 * 2.6 + 20 * 0.99)
    asyncio.run(ad.http.aclose())


def test_betdex_disabled_without_credentials_and_session_body(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("BETDEX_APP_ID", "BETDEX_API_KEY", "BETDEX_WALLET_ID"):
        monkeypatch.delenv(k, raising=False)
    ad = BetDexAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert ad.enabled is False and ad.supports_live_execution is False
    assert asyncio.run(ad.fetch_markets(time.time())) == []

    monkeypatch.setenv("BETDEX_APP_ID", "app-x")
    monkeypatch.setenv("BETDEX_API_KEY", "key-x")
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/sessions":
            seen["body"] = orjson.loads(req.content)
            exp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 1800))
            return httpx.Response(200, json={"sessions": [{"accessToken": "tok", "refreshToken": "r", "accessExpiresAt": exp, "refreshExpiresAt": exp}]})
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json={"markets": []})

    ad2 = BetDexAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert asyncio.run(ad2.fetch_markets(time.time())) == []
    assert seen["body"] == {"appId": "app-x", "apiKey": "key-x"}
    assert seen["auth"] == "Bearer tok"


# ---------------------------------------------------------------- Limitless


def test_limitless_six_decimal_size_scaling_and_sorting() -> None:
    book = {
        "asks": [{"price": 0.62, "size": 5_000_000}, {"price": 0.58, "size": 250_000_000}],
        "bids": [{"price": 0.50, "size": 1_500_000}, {"price": 0.55, "size": 12_340_000}],
    }
    ask, bid = limitless_book_best(book)
    assert ask == (0.58, 250.0)  # lowest ask, 250_000_000 / 1e6 shares
    assert bid == (0.55, pytest.approx(12.34))
    assert LIMITLESS_SIZE_SCALE == 1e6


def test_limitless_fee_never_zero_and_venue_bps_override() -> None:
    assert limitless_cost(0.5) > 0.5
    assert limitless_cost(0.5) == pytest.approx(0.5 + 0.05 * 0.25)
    assert limitless_cost(0.4, fee_bps=150) == pytest.approx(0.4 * 1.015)
    assert limitless_cost(0.5, fee_rate=0.0) == 0.5  # only when explicitly configured to zero
    with pytest.raises(ValueError):
        limitless_cost(1.0)


def test_limitless_parse_single_moneyline_and_1x2_group() -> None:
    ad = LimitlessAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    ko = int(time.time()) + 7200
    single = {
        "slug": "knicks-vs-bucks", "title": "Knicks vs. Bucks", "marketType": "single",
        "tokens": {"yes": "Y", "no": "N"},
        "properties": [{"propertyKeySlug": "domain", "value": ["sport"]}, {"propertyKeySlug": "sport-type", "value": ["basketball"]}],
        "metadata": f"{{'fee': True, 'awayTeam': 'Bucks', 'homeTeam': 'Knicks', 'nbaMoneyline': True, "
                    f"'outcomeLabels': {{'0': 'Knicks', '1': 'Bucks'}}, 'startMatchTimestampInUTC': {ko}}}",
    }
    [m] = ad.parse_market(single, time.time())
    assert (m.market_family, m.side_a, m.side_b, m.kickoff_ts) == ("MONEYLINE_2WAY", "Knicks", "Bucks", ko)
    group = {
        "slug": "epl-tot-ful", "title": "EPL, Tottenham vs Fulham", "marketType": "group",
        "properties": [{"propertyKeySlug": "domain", "value": ["sport"]}, {"propertyKeySlug": "sport-type", "value": ["football"]}],
        "metadata": f"{{'homeTeam': 'Tottenham', 'awayTeam': 'Fulham', 'marketType': 'match_winner', 'startMatchTimestampInUTC': {ko}}}",
        "markets": [
            {"slug": "tot", "title": "Tottenham", "tokens": {"yes": "1", "no": "2"}, "description": "<p>YES if Tottenham win after 90 minutes plus stoppage</p>"},
            {"slug": "draw", "title": "Draw", "tokens": {"yes": "3", "no": "4"}, "description": "draw after 90 minutes plus stoppage time"},
            {"slug": "ful", "title": "Fulham", "tokens": {"yes": "5", "no": "6"}, "description": "unverified settlement wording"},
        ],
    }
    legs = ad.parse_market(group, time.time())
    assert [(l.subject, l.period_scope) for l in legs] == [("Tottenham", "REGULATION"), ("draw", "REGULATION")]
    assert parse_limitless_metadata("not a dict") == {}
    asyncio.run(ad.http.aclose())


# ---------------------------------------------------------------- engine: best-of-N + live hard block


def _cvm(venue: str, mid: str, fam: str, home: str, away: str, *, sport: str = "basketball", tie_rule: str = "NA",
         subject: str = "", ko: float | None = None) -> CanonicalVenueMarket:
    return CanonicalVenueMarket(
        venue_id=venue, market_id=mid, sport=sport, league="", home_team=home, away_team=away,
        kickoff_ts=ko or (time.time() + 7200), market_family=fam,
        period_scope="REGULATION" if fam == "BINARY_1X2_LEG" else "FULL_INCL_OT", line_value=None,
        side_a=(f"{subject} - Yes" if subject else home), side_b=(f"{subject} - No" if subject else away),
        subject=subject, tie_rule=tie_rule, title=f"{home} vs {away}",
    )


class _FakeAdapter(VenueAdapter):
    def __init__(self, vid: str, live: bool, markets: list[CanonicalVenueMarket], costs: dict[tuple[str, str], tuple[float, float]]) -> None:
        self.venue_id = vid
        self.supports_live_execution = live
        self._m = markets
        self._c = costs

    async def fetch_markets(self, now_ts: float, *, incremental: bool = False) -> list[CanonicalVenueMarket]:
        return list(self._m)

    async def fetch_quotes(self, markets: list[CanonicalVenueMarket]) -> dict:
        now = time.time()
        return {
            (mid, side): VenueQuote(self.venue_id, mid, side, c, c, "prob", payout, now)  # type: ignore[arg-type]
            for (mid, side), (c, payout) in self._c.items()
        }

    def taker_fee_fn(self, raw_price: float, *, price_kind: str = "prob") -> float:
        return raw_price


def test_four_venue_best_of_n_matching_and_simulated_fill(tmp_path) -> None:
    ko = time.time() + 7200
    poly = _FakeAdapter("polymarket", True, [_cvm("polymarket", "p", "MONEYLINE_2WAY", "Los Angeles Lakers", "Boston Celtics", ko=ko)],
                        {("p", "a"): (0.52, 100), ("p", "b"): (0.50, 100)})
    sx = _FakeAdapter("sxbet", True, [_cvm("sxbet", "s", "MONEYLINE_2WAY", "Los Angeles Lakers", "Boston Celtics", ko=ko)],
                      {("s", "a"): (0.53, 100), ("s", "b"): (0.49, 100)})
    # BetDEX lists teams swapped; Limitless uses nicknames — both must align by team, not position
    bdx = _FakeAdapter("betdex", False, [_cvm("betdex", "b", "MONEYLINE_2WAY", "Boston Celtics", "Los Angeles Lakers", ko=ko + 300)],
                       {("b", "a"): (0.47, 100), ("b", "b"): (0.56, 100)})
    lmt = _FakeAdapter("limitless", False, [_cvm("limitless", "l", "MONEYLINE_2WAY", "Lakers", "Celtics", ko=ko - 600)],
                       {("l", "a"): (0.505, 40), ("l", "b"): (0.51, 40)})
    eng = MultiVenueEngine([poly, sx, bdx, lmt], tmp_path / "xv.db", min_net_margin=0.005)

    async def _run() -> None:
        await eng.discover()
        await eng.refresh_quotes()
        eng.evaluate_all()

    asyncio.run(_run())
    counts = eng.summary()["pair_counts"]
    for lbl in ("Poly↔BetDEX", "SX↔BetDEX", "Poly↔Limitless", "SX↔Limitless", "BetDEX↔Limitless"):
        assert counts[lbl]["total"] == 1, lbl
    assert counts["Poly↔SX"]["total"] == 0  # owned by the live Poly<->SX pipeline
    # Best combo: Lakers on Limitless 0.505 + Celtics on BetDEX 0.47 = 0.975 -> 2.5% net
    best = max(eng.summary()["open_windows"], key=lambda w: w["net_margin"])
    assert best["venue_pair"] == "BetDEX↔Limitless" and best["net_margin"] == pytest.approx(0.025)
    with sqlite3.connect(tmp_path / "xv.db") as c:
        rows = c.execute("SELECT venue_a, venue_b, mode, net_margin FROM xv_sim_fills").fetchall()
    assert rows and all(r[2] == "DRY_RUN" for r in rows)
    assert ("betdex", "limitless", "DRY_RUN", pytest.approx(0.025)) in [(a, b, m, n) for a, b, m, n in rows]


def test_side_alignment_refuses_ambiguous_and_handles_1x2_subjects() -> None:
    a = _cvm("polymarket", "p", "BINARY_1X2_LEG", "Arsenal", "Chelsea", sport="soccer", subject="Arsenal FC")
    b = _cvm("limitless", "l", "BINARY_1X2_LEG", "Arsenal", "Chelsea", sport="soccer", subject="Arsenal")
    d = _cvm("limitless", "l2", "BINARY_1X2_LEG", "Arsenal", "Chelsea", sport="soccer", subject="draw")
    assert side_alignment(a, b) == "a"
    assert side_alignment(a, d) is None
    ev = evaluate_combo(
        VenueQuote("x", "m", "a", 0.48, 0.47, "prob", 10, 0), VenueQuote("y", "m", "b", 0.50, 2.0, "back_decimal", 20, 0)
    )
    assert ev["net_margin"] == pytest.approx(0.02) and ev["gross_margin"] == pytest.approx(1 - 0.47 - 0.5)
    assert ev["max_usd_size"] == pytest.approx(10 * 0.98)


def test_dry_run_only_venues_can_never_submit_live_orders(tmp_path) -> None:
    bdx = BetDexAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    lmt = LimitlessAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    for ad in (bdx, lmt):
        assert ad.supports_live_execution is False
        with pytest.raises(LiveExecutionBlocked):
            asyncio.run(ad.submit_live_order())
        with pytest.raises(LiveExecutionBlocked):
            assert_live_execution_allowed(ad)
    poly = _FakeAdapter("polymarket", True, [], {})
    eng = MultiVenueEngine([poly, bdx, lmt], tmp_path / "xv.db")
    from xvenue import CrossVenuePair

    pair = CrossVenuePair("x", "polymarket", "betdex", _cvm("polymarket", "p", "MONEYLINE_2WAY", "A", "B"),
                          _cvm("betdex", "b", "MONEYLINE_2WAY", "A", "B"), "a")
    with pytest.raises(LiveExecutionBlocked):
        asyncio.run(eng.submit_live(pair))
    asyncio.run(bdx.http.aclose())
    asyncio.run(lmt.http.aclose())


# ---------------------------------------------------------------- executor HTTP/1.1 + safe order retry


def test_executor_sx_client_http11_and_order_retry_only_before_send() -> None:
    from config import Settings
    from executor import ArbExecutor

    ex = ArbExecutor(Settings())
    assert ex.http._transport._pool._http2 is False
    asyncio.run(ex.http.aclose())

    calls = {"n": 0}

    def pre_send(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused", request=req)
        return httpx.Response(200, json={"ok": True})

    ex2 = ArbExecutor(Settings(), http_client=httpx.AsyncClient(transport=httpx.MockTransport(pre_send)))
    r = asyncio.run(ex2._sx_post_order("https://api.sx.bet/orders-v3", {}, {}))
    assert r.status_code == 200 and calls["n"] == 2

    calls["n"] = 0

    def after_send(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.RemoteProtocolError("<ConnectionTerminated last_stream_id:19999>", request=req)

    ex3 = ArbExecutor(Settings(), http_client=httpx.AsyncClient(transport=httpx.MockTransport(after_send)))
    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(ex3._sx_post_order("https://api.sx.bet/orders-v3", {}, {}))
    assert calls["n"] == 1  # ambiguous after-send failure is NEVER retried (no double fill)


def test_alias_cache_batches_writes_and_persists(tmp_path) -> None:
    from team_norm import AliasCache

    db = tmp_path / "a.db"
    ac = AliasCache(db)
    for i in range(1200):  # > batch size: auto-flushes in batches, never one connection per row
        ac.put("polymarket", f"p{i}", "limitless", f"l{i}", "same:a")
    ac.flush()
    again = AliasCache(db)
    assert len(again) == 1200 and again.get("polymarket", "p7", "limitless", "l7") == "same:a"


def test_betdex_live_underscore_reference_keys_parse() -> None:
    """Live API wraps document references as {"_ref": ..., "_ids": [...]}; both spellings must parse."""
    from venues.betdex import _ref_ids

    assert _ref_ids({"event": {"_ref": "events.id", "_ids": ["80432"]}}, "event") == ["80432"]
    assert _ref_ids({"event": {"ref": "events.id", "ids": ["7"]}}, "event") == ["7"]
    assert _ref_ids({}, "event") == []
    ad = BetDexAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    now = time.time()
    ko = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 7200))
    body = {
        "markets": [{"id": "m1", "status": "Open", "suspended": False, "inPlayStatus": "PrePlay", "name": "Moneyline",
                     "marketValue": None, "event": {"_ref": "events.id", "_ids": ["e1"]},
                     "marketType": {"_ref": "marketTypes.id", "_ids": ["BBALL_MONEYLINE"]},
                     "marketOutcomes": {"_ref": "marketOutcomes.id", "_ids": ["o1", "o2"]}}],
        "marketOutcomes": [{"id": "o1", "title": "Knicks", "ordering": 0}, {"id": "o2", "title": "Bucks", "ordering": 1}],
        "events": [{"id": "e1", "name": "Knicks v Bucks", "expectedStartTime": ko, "eventGroup": {"_ref": "eventGroups.id", "_ids": ["NBA"]}}],
        "eventGroups": [{"id": "NBA", "name": "NBA", "subcategory": {"_ref": "subcategories.id", "_ids": ["BBALL"]}}],
        "subcategories": [{"id": "BBALL", "name": "Basketball", "category": {"_ref": "categories.id", "_ids": ["SPORTS"]}}],
        "categories": [{"id": "SPORTS", "name": "Sports"}],
    }
    [m] = ad.parse_markets_page(body, now)
    assert (m.sport, m.market_family, m.side_a, m.side_b) == ("basketball", "MONEYLINE_2WAY", "Knicks", "Bucks")
    asyncio.run(ad.http.aclose())


def test_limitless_hmac_signature_matches_official_sdk_algorithm(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import hashlib
    import hmac as _hmac

    secret = base64.b64encode(b"unit-test-secret-bytes").decode()
    monkeypatch.setenv("LIMITLESS_API_KEY", "tok123")
    monkeypatch.setenv("LIMITLESS_API_SECRET", secret)
    ad = LimitlessAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    h = ad._hmac_headers("get", "/orders/estimate-fees?marketSlug=x&side=0")
    assert h["lmts-api-key"] == "tok123" and h["lmts-timestamp"].endswith("Z") and "T" in h["lmts-timestamp"]
    msg = f"{h['lmts-timestamp']}\nGET\n/orders/estimate-fees?marketSlug=x&side=0\n"
    want = base64.b64encode(_hmac.new(base64.b64decode(secret), msg.encode(), hashlib.sha256).digest()).decode()
    assert h["lmts-signature"] == want
    asyncio.run(ad.http.aclose())


def test_limitless_fee_lookup_failure_falls_back_and_backs_off() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"message": "Invalid HMAC authentication"})

    ad = LimitlessAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    ad._api_key, ad._api_secret = "k", "c2VjcmV0"
    assert asyncio.run(ad._venue_fee_bps("slug-a", 0.5)) is None
    assert asyncio.run(ad._venue_fee_bps("slug-b", 0.5)) is None  # within 10-min backoff: no second request
    assert calls["n"] == 1 and ad.stats["fee_source"] == "fallback_curve" and ad.stats["fee_error"] == "HTTP 401"
    assert ad.taker_fee_fn(0.5) > 0.5  # still never 0% fee
    asyncio.run(ad.http.aclose())


# ---------------------------------------------------------------- pre-soak checks: SX pacing, shutdown, Limitless fees


def test_sx_global_concurrency_cap_across_callers_and_connect_timeout_retry() -> None:
    from venues.sxbet import SNAPSHOT_GLOBAL_CONCURRENCY, SXBetClient

    state = {"live": 0, "peak": 0, "calls": 0}
    body = {"data": {"version": "1", "outcomeOne": [], "outcomeTwo": []}}

    async def _run() -> SXBetClient:
        class _T(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                state["calls"] += 1
                if state["calls"] % 25 == 0:  # sprinkle ConnectTimeouts: must be retried, not dropped
                    raise httpx.ConnectTimeout("connect timed out", request=request)
                state["live"] += 1
                state["peak"] = max(state["peak"], state["live"])
                await asyncio.sleep(0.01)
                state["live"] -= 1
                return httpx.Response(200, json=body)

        c = SXBetClient(api_key="k", http_client=httpx.AsyncClient(transport=_T()))
        c._snap_sem = asyncio.Semaphore(SNAPSHOT_GLOBAL_CONCURRENCY)
        # three independent callers (periodic sweep, hot tier, multi-venue engine), each asking for 16-way concurrency
        outs = await asyncio.gather(*(c.fetch_orderbooks_snapshots([f"0x{n}{i}" for i in range(80)], concurrency=16) for n in range(3)))
        assert all(len(o) == 80 for o in outs)  # nothing lost to the injected ConnectTimeouts
        await c.http.aclose()
        return c

    c = asyncio.run(_run())
    assert state["peak"] <= SNAPSHOT_GLOBAL_CONCURRENCY < 3 * 16
    assert c.snapshot_retries >= 1


def test_sx_default_pool_sized_for_connection_reuse() -> None:
    from venues.sxbet import SNAPSHOT_GLOBAL_CONCURRENCY, SXBetClient

    async def _run() -> None:
        client = SXBetClient(api_key="k")
        pool = client._snap_http._transport._pool
        assert pool._http2 is False
        assert client.http._transport._pool is not pool  # catalog sweeps can never starve quote snapshots
        assert pool._max_keepalive_connections >= SNAPSHOT_GLOBAL_CONCURRENCY  # every in-flight conn can be kept alive
        assert pool._keepalive_expiry == pytest.approx(15.0)
        await client.close()

    asyncio.run(_run())


def test_sx_adapter_ttl_cache_does_not_refetch_fresh_books() -> None:
    from venues.poly_sx_adapters import SXBetAdapter

    class _C:
        def __init__(self) -> None:
            self.n = 0

        async def fetch_orderbooks_snapshots(self, hashes: list[str], *, concurrency: int = 16) -> dict:
            self.n += len(hashes)
            return {h: ((1.9, 50.0), (2.1, 40.0)) for h in hashes}

    cli = _C()
    ad = SXBetAdapter(cli, lambda: None)
    mk = [_cvm("sxbet", f"h{i}", "MONEYLINE_2WAY", "A", "B") for i in range(5)]
    q1 = asyncio.run(ad.fetch_quotes(mk))
    q2 = asyncio.run(ad.fetch_quotes(mk))
    assert cli.n == 5 and len(q1) == len(q2) == 10  # second pass served from the 25s cache


def test_run_until_stopped_cancels_stragglers_and_propagates_errors() -> None:
    from main import _run_until_stopped

    async def _scenario() -> list[str]:
        stop = asyncio.Event()
        log: list[str] = []

        async def quick() -> None:
            await stop.wait()
            log.append("quick-exit")

        async def stuck() -> None:  # e.g. a Gemini batch sleeping through backoff, ignoring stop_event
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                log.append("stuck-cancelled")
                raise

        asyncio.get_running_loop().call_later(0.05, stop.set)
        t0 = time.time()
        await _run_until_stopped([quick(), stuck()], stop, grace_sec=0.2)
        log.append("ok" if time.time() - t0 < 2.0 else "too-slow")
        return log

    assert asyncio.run(_scenario()) == ["quick-exit", "stuck-cancelled", "ok"]

    async def _boom() -> None:
        raise ValueError("worker failed")

    with pytest.raises(ValueError):
        asyncio.run(_run_until_stopped([_boom()], asyncio.Event(), grace_sec=0.1))


def test_limitless_tottenham_1x2_net_margin_reconciles_exactly() -> None:
    """Poly YES 0.55 / Limitless YES 0.566 are SAME-side asks (sum 1.116 is not a hedge). Real hedges:
    Poly NO 0.46 + Limitless YES 0.566, or Poly YES 0.55 + Limitless NO (1 - bid 0.524 = 0.476)."""
    from math_engine import compute_poly_effective_cost

    poly_no = compute_poly_effective_cost(0.46, 0.05)[1]
    lim_yes, model = __import__("math_engine").limitless_cost_for_module(0.566, "COLLATERAL")
    assert model == "collateral_curve_assumed"
    assert (1.0 - (0.46 + 0.566)) == pytest.approx(-0.026)  # gross -2.6%
    # -5.68% in the Dec-3 audit used the old 0.075 assumed curve; Poly-equivalent 0.05 curve gives -5.07%
    assert (1.0 - (poly_no + lim_yes)) * 100 == pytest.approx(-5.07, abs=0.01)
    poly_yes = compute_poly_effective_cost(0.55, 0.05)[1]
    lim_no = __import__("math_engine").limitless_cost_for_module(0.476, "COLLATERAL")[0]
    assert (1.0 - (poly_yes + lim_no)) * 100 == pytest.approx(-5.08, abs=0.01)


def test_limitless_fee_model_follows_public_fee_module_type() -> None:
    from math_engine import limitless_cost_for_module

    c_col, m_col = limitless_cost_for_module(0.5, "COLLATERAL")
    c_leg, m_leg = limitless_cost_for_module(0.5, None)
    c_bps, m_bps = limitless_cost_for_module(0.5, None, fee_bps=100)
    assert (m_col, m_leg, m_bps) == ("collateral_curve_assumed", "legacy_flat_300bps_assumed", "venue_effectiveFeeBps")
    assert c_col == pytest.approx(0.5 + 0.05 * 0.25) and c_leg == pytest.approx(0.5 * 1.03) and c_bps == pytest.approx(0.505)
    assert min(c_col, c_leg, c_bps) > 0.5  # never a 0% fee

    ad = LimitlessAdapter(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    ko = int(time.time()) + 7200
    mk = lambda module: {  # noqa: E731
        "slug": "s", "title": "A vs. B", "marketType": "single", "tokens": {"yes": "Y", "no": "N"},
        "venue": {"feeModuleType": module},
        "properties": [{"propertyKeySlug": "domain", "value": ["sport"]}, {"propertyKeySlug": "sport-type", "value": ["basketball"]}],
        "metadata": f"{{'awayTeam': 'B', 'homeTeam': 'A', 'nbaMoneyline': True, 'outcomeLabels': {{'0': 'A', '1': 'B'}}, 'startMatchTimestampInUTC': {ko}}}",
    }
    [cm_col] = ad.parse_market(mk("COLLATERAL"), time.time())
    [cm_leg] = ad.parse_market(mk(None), time.time())
    assert cm_col.raw["fee_module_type"] == "COLLATERAL" and cm_leg.raw["fee_module_type"] is None
    q_col = ad._mk_quote(cm_col, "a", 0.5, 10.0, None, time.time())
    q_leg = ad._mk_quote(cm_leg, "a", 0.5, 10.0, None, time.time())
    assert (q_col.fee_model, q_leg.fee_model) == ("collateral_curve_assumed", "legacy_flat_300bps_assumed")
    asyncio.run(ad.http.aclose())
