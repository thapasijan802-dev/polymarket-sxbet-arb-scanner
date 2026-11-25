"""Unit tests for Gemini RPM pacing, 429 retry handling, and Go/No-Go report analyzer."""

from __future__ import annotations

import asyncio
import csv
import json
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings
from matcher import AsyncRpmPacer, HybridMatcher, _GeminiRateLimitError, parse_retry_delay_sec, validate_spread_complement
from models import GeminiMatchResponse
from report import format_report, generate_report
from scanner import CSV_HEADERS
from venues.polymarket import PolymarketClient, PolymarketMarket
from venues.sxbet import SXBetClient, SXBetMarket


def test_async_rpm_pacer_enforces_spacing() -> None:
    now = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    pacer = AsyncRpmPacer(rpm=4, buffer_sec=0.5, clock=lambda: now[0], sleeper=fake_sleep)

    async def _run() -> None:
        w1 = await pacer.acquire()
        assert w1 == 0.0
        now[0] += 2.0  # 2s elapsed since first call; needs 13.5s more to reach 15.5s interval
        w2 = await pacer.acquire()
        assert w2 == pytest.approx(13.5, rel=1e-9)
        assert sleeps == [pytest.approx(13.5, rel=1e-9)]

    asyncio.run(_run())


def test_parse_retry_delay_sec() -> None:
    assert parse_retry_delay_sec("Please retry in 46.43s.", default_sec=60.0) == pytest.approx(47.43)
    assert parse_retry_delay_sec("'retryDelay': '29s'", default_sec=60.0) == pytest.approx(30.0)
    assert parse_retry_delay_sec("unknown quota error", default_sec=60.0) == pytest.approx(60.0)


def test_gemini_429_retries_up_to_twice_then_trips_circuit_breaker() -> None:
    retry_sleeps: list[float] = []

    async def fake_retry_sleep(sec: float) -> None:
        retry_sleeps.append(sec)

    async def noop_sleep(_sec: float) -> None:
        return None

    settings = Settings(gemini_api_key="AQ.test", gemini_rpm_limit=60)
    pacer = AsyncRpmPacer(rpm=60, buffer_sec=0.0, sleeper=noop_sleep)
    matcher = HybridMatcher(settings, PolymarketClient(), SXBetClient(), pacer=pacer, sleeper=fake_retry_sleep)

    poly = PolymarketMarket(
        event_id="e1",
        event_title="A vs B",
        event_slug="a-b",
        sport_tags=["Basketball"],
        market_id="pm1",
        condition_id="0x1",
        question="A vs B",
        group_item_title="",
        outcomes=["A", "B"],
        clob_token_ids=["t1", "t2"],
        outcome_prices=[0.5, 0.5],
        kickoff_ts=time.time() + 3600,
        neg_risk=False,
    )
    sx = SXBetMarket(
        event_id="s1",
        market_hash="0xsx",
        market_type=52,
        sport_label="Basketball",
        league_label="NBA",
        team_one_name="A",
        team_two_name="B",
        outcome_one_name="A",
        outcome_two_name="B",
        outcome_void_name="",
        line=None,
        kickoff_ts=time.time() + 3600,
    )

    ok_resp = GeminiMatchResponse(
        is_same_fixture=True,
        settlement_rules_match=True,
        settlement_rule_summary="Full match incl OT",
        is_strictly_two_way=True,
        poly_token_id="t1",
        poly_outcome_name="A",
        sx_market_hash="0xsx",
        sx_side=2,
        confidence=0.99,
        reasoning="Exact match",
    )

    mock_client = MagicMock()
    # Fail twice with 429, succeed on 3rd attempt
    mock_client.models.generate_content.side_effect = [
        RuntimeError("429 RESOURCE_EXHAUSTED retry in 12s"),
        RuntimeError("429 RESOURCE_EXHAUSTED retry in 15s"),
        MagicMock(parsed=ok_resp, text=None),
    ]
    matcher._genai_client = mock_client

    res = asyncio.run(matcher._verify_with_gemini_raise_429(poly, sx))
    assert res is not None and res.confidence == 0.99
    assert retry_sleeps == [pytest.approx(13.0), pytest.approx(16.0)]

    # Now fail all 3 attempts -> trips _GeminiRateLimitError
    retry_sleeps.clear()
    mock_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    with pytest.raises(_GeminiRateLimitError):
        asyncio.run(matcher._verify_with_gemini_raise_429(poly, sx))
    assert len(retry_sleeps) == 2


def test_report_analyzer_metrics_and_empty_handling(tmp_path: Path) -> None:
    json_path = tmp_path / "matched_pairs.json"
    csv_path = tmp_path / "arbs.csv"
    db_path = tmp_path / "arb.db"
    settings = Settings(
        matched_pairs_json_path=json_path,
        arbs_csv_path=csv_path,
        sqlite_db_path=db_path,
        min_net_margin=0.005,
    )

    # Empty files handle gracefully
    empty_rep = generate_report(settings)
    assert empty_rep.active_matched_pairs == 0
    assert empty_rep.net_positive_windows == 0
    assert "N/A" in format_report(empty_rep, 0.005)

    # Populate matched_pairs.json + arbs.csv
    json_path.write_text(
        json.dumps([
            {"match_key": "mk1", "sport": "soccer", "sx_market_type": 1},
            {"match_key": "mk2", "sport": "basketball", "sx_market_type": 226},
        ]),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_HEADERS)
        # 1) >= 500ms net-positive soccer
        w.writerow(["mk1", "soccer", "A vs B", "Yes", "Not A", 1.0, 1.8, 800.0, 0.02, 0.019, 250.0, 0.4, 1.9, 100, 150, 5.0])
        # 2) < 200ms net-positive basketball
        w.writerow(["mk2", "basketball", "C vs D", "C", "D", 2.0, 2.15, 150.0, 0.04, 0.038, 100.0, 0.4, 2.0, 40, 60, 4.0])
        # 3) 300ms borderline soccer
        w.writerow(["mk1", "soccer", "A vs B", "Yes", "Not A", 3.0, 3.3, 300.0, 0.01, 0.009, 50.0, 0.4, 1.9, 20, 30, 0.5])
        # 4) Below min_net_margin (0.002 < 0.005) -> excluded from net_positive_windows
        w.writerow(["mk1", "soccer", "A vs B", "Yes", "Not A", 4.0, 4.6, 600.0, 0.002, 0.002, 500.0, 0.5, 1.9, 250, 250, 1.0])

    # Ensure sqlite db exists without arb_events rows so CSV fallback is exercised too
    with sqlite3.connect(db_path) as con:
        con.execute("CREATE TABLE IF NOT EXISTS matched_pairs (match_key TEXT PRIMARY KEY, payload_json TEXT)")
        con.commit()

    rep = generate_report(settings)
    assert rep.active_matched_pairs == 2
    assert rep.total_logged_windows == 4
    assert rep.net_positive_windows == 3
    assert rep.windows_ge_500ms == 1
    assert rep.windows_200_to_500ms == 1
    assert rep.windows_lt_200ms == 1
    assert rep.duration_min_ms == pytest.approx(150.0)
    assert rep.duration_median_ms == pytest.approx(300.0)
    assert rep.duration_max_ms == pytest.approx(800.0)
    assert rep.peak_net_roi_pct == pytest.approx(4.0)
    assert rep.liq_min_usd == pytest.approx(50.0)
    assert rep.liq_median_usd == pytest.approx(100.0)
    assert rep.liq_max_usd == pytest.approx(250.0)
    text = format_report(rep, 0.005)
    assert "sx_type=1" in text and "sx_type=226" in text


def test_validate_spread_complement_rejects_same_team_opposite_sign() -> None:
    # Bug caught during live audit: Spread: AS Roma (-1.5) [AS Roma] vs AS Roma +1.5 is NOT complementary!
    assert validate_spread_complement("Spread: AS Roma (-1.5)", "AS Roma", "AS Roma +1.5") is False
    # True complement: PSG (-1.5) vs AS Roma +1.5
    assert validate_spread_complement("Spread: Paris Saint-Germain FC (-1.5)", "Paris Saint-Germain FC", "AS Roma +1.5") is True
    # Opponent outcome on Polymarket: Spread: FC Barcelona (-2.5) [Sabah FK] = Sabah FK +2.5 vs FC Barcelona -2.5
    assert validate_spread_complement("Spread: FC Barcelona (-2.5)", "Sabah FK", "FC Barcelona -2.5") is True
    # Non-spread markets pass through
    assert validate_spread_complement("Will Lille OSC win?", "Yes", "Not Lille") is True
