"""Pydantic models for markets, matched pairs, order book ticks, Gemini responses, and arb events."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CanonicalMarket(BaseModel):
    """Strict normalized schema parsed from either venue prior to cross-venue verification."""

    sport: str
    league: str = ""
    event_date_utc: str
    team_a: str
    team_b: str
    market_type: Literal["MONEYLINE", "GAME_TOTAL", "SPREAD", "PLAYER_PROP", "OTHER"]
    stat_type: str
    line: float | None = None
    outcome_side: str
    player_name: str = ""
    market_family: str = ""
    period_scope: str = "FULL_INCL_OT"
    target_entity: str = ""


class MatchedPair(BaseModel):
    """A verified 2-way complementary market pair across Polymarket and SX Bet."""

    match_key: str = Field(description="Unique deterministic identifier: '{poly_token_id}:{sx_market_hash}:{sx_side}'")
    sport: str
    league: str = ""
    event_title: str
    kickoff_ts: float = Field(description="Scheduled start time as Unix epoch seconds (UTC)")

    # Polymarket leg
    poly_event_id: str
    poly_market_id: str
    poly_condition_id: str = ""
    poly_question: str
    poly_outcome: str
    poly_token_id: str
    poly_event_slug: str = ""

    # SX Bet leg (complementary outcome to poly_outcome)
    sx_event_id: str
    sx_market_hash: str
    sx_market_type: int
    sx_outcome_one: str
    sx_outcome_two: str
    sx_side: Literal[1, 2] = Field(
        description="SX Bet outcome index (1 or 2) that a taker backs as the exact complement to poly_outcome"
    )
    sx_target_outcome_name: str
    sx_line: float | None = None

    settlement_rule: str = Field(description="Verified matching settlement rule, e.g. 'full_match_incl_ot' or '90min_reg_time'")
    confidence: float = Field(ge=0.0, le=1.0)
    matched_at_ts: float
    market_family: str = ""
    period_scope: str = ""
    verified_by: str = "deterministic"
    poly_outcome_label: str = ""
    sx_taker_outcome_label: str = ""
    sx_is_outcome_one_taker: bool | None = None
    poly_fee_rate_bps: int = 0
    # Venue-native settlement descriptors re-classified at execution time against explicit allowlists
    poly_sports_market_type: str = ""
    poly_group_item_title: str = ""
    settlement_rule_code: str = ""
    poly_line: float | None = None


class OrderBookTick(BaseModel):
    """Normalized top-of-book quote from either venue."""

    venue: Literal["polymarket", "sxbet"]
    instrument_id: str  # poly_token_id or sx_market_hash
    price: float  # poly implied probability ask (0..1) OR sx taker decimal odds (>1)
    size_usd: float  # poly share count OR sx taker max stake in USDC
    ts: float  # local monotonic/epoch receipt timestamp in seconds


class ArbEvaluation(BaseModel):
    """Result of evaluating a single MatchedPair's current top-of-book prices."""

    match_key: str
    is_arb: bool
    poly_ask: float
    poly_size_shares: float
    poly_fee: float
    c_poly: float
    sx_odds: float
    sx_size_usd: float
    sx_eff_odds: float
    c_sx: float
    p_total: float
    net_margin: float
    net_roi: float
    max_exec_usd: float
    stake_poly_usd: float
    stake_sx_usd: float
    expected_profit_usd: float


class ArbEvent(BaseModel):
    """Closed (or logged) arbitrage window with full lifespan telemetry."""

    match_key: str
    sport: str
    event_title: str
    poly_outcome: str
    sx_target_outcome_name: str
    arb_start_ts: float
    arb_end_ts: float
    duration_ms: float
    peak_net_roi: float
    peak_net_margin: float
    max_exec_usd: float
    poly_ask: float
    sx_odds: float
    stake_poly_usd: float
    stake_sx_usd: float
    expected_profit_usd: float


class GeminiMatchResponse(BaseModel):
    """Structured output schema enforced on Gemini 2.5 Flash candidate matching."""

    is_same_fixture: bool = Field(
        description="True ONLY if both markets refer to the exact same sporting event, teams/players, gender, and age/reserve level."
    )
    settlement_rules_match: bool = Field(
        description="True ONLY if settlement rules are identical (e.g., both 90-min regular time, or both full game incl. OT/penalties; both 2-way with no draw loss trap)."
    )
    settlement_rule_summary: str = Field(
        description="Concise description of the common settlement rule, or mismatch reason if false."
    )
    is_strictly_two_way: bool = Field(
        description="True ONLY if the combined pair covers 100% of possible outcomes with zero draw/push/void mismatch risk."
    )
    poly_token_id: str = Field(description="Selected Polymarket CLOB token ID for the Polymarket leg.")
    poly_outcome_name: str = Field(description="Name of the selected Polymarket outcome.")
    sx_market_hash: str = Field(description="Matched SX Bet marketHash.")
    sx_side: int = Field(
        ge=1,
        le=2,
        description="1 if SX Bet outcomeOneName is the exact complement of poly_outcome_name; 2 if outcomeTwoName is the exact complement.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Match confidence from 0.0 to 1.0. Must be >= 0.95 only when teams, start time, line, gender, and settlement rules unambiguously align.",
    )
    reasoning: str = Field(description="Brief justification for the decision.")


class ExecutionRecord(BaseModel):
    """Audit row for every attempted arbitrage trade (DRY_RUN or LIVE), persisted to CSV & SQLite."""

    trade_id: str
    mode: Literal["LIVE", "DRY_RUN"]
    match_key: str
    event_name: str
    status: Literal[
        "BOTH_FILLED",
        "BOTH_FILLED_RECOVERED",
        "BAILOUT_UNWOUND",
        "LEG1_MISSED_SAFE",
        "PREFLIGHT_ABORT_SAFE",
        "UNHEDGED_CRITICAL",
        "SKIP_MIN_SIZE_OR_BUDGET",
        "DEDUP_LOCKED",
        "GEOBLOCKED",
        "QUARANTINE_SUSPICIOUS_MARGIN",
        "ABORT_INVARIANT_MISMATCH",
        "SKIP_INPLAY_OR_NEAR_START",
        "SKIP_ALREADY_EXPOSED",
        "SKIP_SIZE_INFEASIBLE_UNDER_5USD_CAP",
        "SKIP_THIN_LEG2_LIQUIDITY",
        "SX_SELF_HEDGED",
        "SKIP_POLY_SIGNING_BROKEN",
    ]
    trigger_ts_ms: int
    leg1_ack_ts_ms: int = 0
    leg2_ack_ts_ms: int = 0
    total_exec_ms: float = 0.0

    # Polymarket price audit
    poly_side: str = ""
    intended_poly_price: float = 0.0
    actual_poly_fill_price: float = 0.0
    poly_slippage_bps: float = 0.0
    poly_shares_filled: float = 0.0
    poly_usd_spent: float = 0.0
    poly_order_id: str = ""

    # SX Bet price audit
    sx_side: int = 1
    intended_sx_odds: float = 0.0
    actual_sx_fill_odds: float = 0.0
    sx_slippage_bps: float = 0.0
    sx_stake_usd: float = 0.0
    sx_order_hash: str = ""

    # P&L audit
    intended_eff_cost: float = 0.0
    actual_eff_cost: float = 0.0
    intended_net_margin_pct: float = 0.0
    actual_net_margin_pct: float = 0.0
    expected_locked_profit_usd: float = 0.0
    notes: str = ""
