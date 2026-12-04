"""Configuration loader for the 2-way Polymarket x SX Bet arbitrage scanner."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

# Absolute, non-configurable ceiling on combined stake (stake_poly + stake_sx) for any single trade.
HARD_MAX_TOTAL_TRADE_USD = 5.00


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(val: str | None, default: float) -> float:
    if val is None or val.strip() == "":
        return default
    return float(val)


def _parse_int(val: str | None, default: int) -> int:
    if val is None or val.strip() == "":
        return default
    return int(val)


class Settings(BaseModel):
    """Runtime settings populated from environment variables / `.env`."""

    dry_run: bool = Field(default=True)
    live_trading_enabled: bool = Field(default=False)
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_use_vertexai: bool = Field(default=False)
    gemini_rpm_limit: int = Field(default=15, ge=1)

    poly_fee_rate: float = Field(default=0.05, ge=0.0, le=0.5)
    sx_win_fee: float = Field(default=0.01, ge=0.0, le=0.5)
    min_net_margin: float = Field(default=0.005, ge=0.0, le=0.5)
    max_net_margin: float = Field(default=0.08, ge=0.0, le=1.0)
    max_cap_usd: float = Field(default=500.0, gt=0.0)
    # Canonical names: MAX_TOTAL_TRADE_USD (hard-clamped to $5.00) and MIN_LEG_STAKE_USD.
    # ``max_total_stake_usd`` / ``min_stake_per_leg_usd`` are kept as synchronized aliases for older callers.
    max_total_trade_usd: float = Field(default=5.00, gt=0.0, le=HARD_MAX_TOTAL_TRADE_USD)
    min_leg_stake_usd: float = Field(default=1.00, ge=1.00)
    max_total_stake_usd: float = Field(default=5.00, ge=0.0, le=HARD_MAX_TOTAL_TRADE_USD)
    min_stake_per_leg_usd: float = Field(default=1.00, ge=0.0)
    max_stake_per_leg_usd: float = Field(default=5.00, ge=0.0)
    max_concurrent_live_trades: int = Field(default=1, ge=1)
    max_daily_realized_loss_usd: float = Field(default=5.00, gt=0.0)
    max_slippage_bps: float = Field(default=0.0, ge=0.0)
    preflight_live_enabled: bool = Field(default=True)
    min_depth_cushion_mult: float = Field(default=2.0, ge=1.0, le=20.0)
    max_bailout_slippage_pct: float = Field(default=0.025, ge=0.0, le=0.25)
    dedup_lock_sec: int = Field(default=3600, ge=0)
    enable_player_props: bool = Field(default=False)
    enable_spreads: bool = Field(default=False)
    # Soccer 3-way legs (SX type=1 {X, Not X} vs Poly "Will X win?"/draw) stay out of execution until verified
    allow_soccer_1x2_binary: bool = Field(default=False)
    # Sports never executed (comma list in BLOCKED_SPORTS, canonical names e.g. "esports")
    blocked_sports: frozenset[str] = Field(default_factory=frozenset)
    # Polymarket Leg 2 FOK price cap above the live ask (USD per share, 0.01-0.02)
    poly_leg2_slippage_cap: float = Field(default=0.02, ge=0.0, le=0.05)
    # Leg-2 liquidity buffer: depth_usd >= max(LEG2_DEPTH_MULT * stake, LEG2_MIN_DEPTH_USD) from a <= LEG2_MAX_BOOK_AGE_SEC book
    leg2_depth_mult: float = Field(default=3.0, ge=1.0, le=20.0)
    leg2_min_depth_usd: float = Field(default=15.0, ge=0.0)
    leg2_max_book_age_sec: float = Field(default=2.0, gt=0.0, le=30.0)

    matcher_interval_sec: int = Field(default=5, ge=1)
    discovery_interval_sec: float = Field(default=90.0, ge=10.0)
    gemini_verify_batch_size: int = Field(default=150, ge=1, le=1000)
    gemini_verify_concurrency: int = Field(default=8, ge=1, le=32)
    prune_started_pairs: bool = Field(default=True)
    # Multi-venue (BetDEX / Limitless) simulate-only engine; never places orders
    xvenue_enabled: bool = Field(default=True)
    paper_bankroll_usd: float = Field(default=100.0, ge=0.0)
    dry_run_min_stake_usd: float = Field(default=1.0, ge=1.0)
    dry_run_max_stake_usd: float = Field(default=5.0, ge=1.0, le=50.0)
    dry_run_maker_taker_sim: bool = Field(default=True)
    # Field default False keeps direct Settings() on live-equivalent sizing; production env default is True
    dry_run_paper_sizing: bool = Field(default=False)
    limitless_wallet_address: str = Field(default="")
    xvenue_venues: frozenset[str] = Field(default_factory=lambda: frozenset({"polymarket", "sxbet", "betdex", "limitless"}))
    xvenue_quote_interval_sec: float = Field(default=10.0, ge=2.0)
    xvenue_incremental_interval_sec: float = Field(default=30.0, ge=10.0)
    quote_hot_refresh_sec: float = Field(default=5.0, ge=1.0)
    quote_hot_tier_size: int = Field(default=50, ge=0, le=2000)
    quote_full_refresh_sec: float = Field(default=30.0, ge=5.0)
    prematch_cutoff_sec: float = Field(default=120.0, ge=0.0)
    post_kickoff_track_sec: float = Field(default=14400.0, ge=0.0)
    stale_tick_max_diff_sec: float = Field(default=2.0, gt=0.0)
    heartbeat_timeout_sec: float = Field(default=15.0, gt=1.0)
    min_match_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    kickoff_bucket_sec: int = Field(default=3600, ge=300)

    poly_private_key: str = Field(default="")
    poly_signature_type: int = Field(default=1, ge=0, le=3)
    poly_funder_address: str = Field(default="")
    poly_api_key: str = Field(default="")
    poly_api_secret: str = Field(default="")
    poly_api_passphrase: str = Field(default="")
    poly_proxy_url: str = Field(default="")

    sx_api_key: str = Field(default="")
    sx_private_key: str = Field(default="")
    sx_safe_address: str = Field(default="")
    sx_rest_poll_interval_sec: float = Field(default=2.0, ge=0.5)
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    poly_gamma_api_url: str = Field(default="https://gamma-api.polymarket.com")
    poly_clob_api_url: str = Field(default="https://clob.polymarket.com")
    poly_ws_url: str = Field(default="wss://ws-subscriptions-clob.polymarket.com/ws/market")
    poly_geoblock_url: str = Field(default="https://polymarket.com/api/geoblock")
    poly_sports_tag_id: int = Field(default=100639)
    poly_gamma_include_v2: bool = Field(default=True)

    sx_api_url: str = Field(default="https://api.sx.bet")
    sx_ws_url: str = Field(default="wss://realtime.sx.bet/connection/websocket")

    sqlite_db_path: Path = Field(default=BASE_DIR / "data" / "arb_scanner.db")
    matched_pairs_json_path: Path = Field(default=BASE_DIR / "data" / "matched_pairs.json")
    arbs_csv_path: Path = Field(default=BASE_DIR / "logs" / "arbs.csv")
    trades_csv_path: Path = Field(default=BASE_DIR / "logs" / "trades.csv")
    dashboard_host: str = Field(default="127.0.0.1")
    dashboard_port: int = Field(default=8000, ge=1, le=65535)
    dashboard_user: str = Field(default="admin")
    dashboard_password: str = Field(default="")
    dashboard_admin_pin: str = Field(default="")
    log_level: str = Field(default="INFO")


def persist_env_updates(updates: dict[str, str], env_path: Path | None = None) -> None:
    """Safely update or append key=value pairs in ``.env`` without disturbing other entries."""
    target = env_path or (BASE_DIR / ".env")
    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(line)
    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _resolve_total_trade_cap() -> float:
    raw = os.getenv("MAX_TOTAL_TRADE_USD")
    if raw is None or raw.strip() == "":
        raw = os.getenv("MAX_TOTAL_STAKE_USD")
    val = _parse_float(raw, HARD_MAX_TOTAL_TRADE_USD)
    if val <= 0.0:
        val = HARD_MAX_TOTAL_TRADE_USD
    return min(val, HARD_MAX_TOTAL_TRADE_USD)


def _resolve_min_leg_stake() -> float:
    raw = os.getenv("MIN_LEG_STAKE_USD")
    if raw is None or raw.strip() == "":
        raw = os.getenv("MIN_STAKE_PER_LEG_USD")
    return max(1.00, _parse_float(raw, 1.00))


def _resolve_path(raw: str | None, default: Path) -> Path:
    if not raw or not raw.strip():
        return default
    p = Path(raw.strip())
    return p if p.is_absolute() else (BASE_DIR / p)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load `.env` once and return validated Settings."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)

    return Settings(
        dry_run=_parse_bool(os.getenv("DRY_RUN"), True),
        live_trading_enabled=_parse_bool(os.getenv("LIVE_TRADING_ENABLED"), False),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        gemini_use_vertexai=_parse_bool(os.getenv("GEMINI_USE_VERTEXAI"), False),
        gemini_rpm_limit=_parse_int(os.getenv("GEMINI_RPM_LIMIT"), 15),
        poly_fee_rate=_parse_float(os.getenv("POLY_FEE_RATE"), 0.05),
        sx_win_fee=_parse_float(os.getenv("SX_WIN_FEE"), 0.01),
        min_net_margin=_parse_float(os.getenv("MIN_NET_MARGIN"), 0.005),
        max_net_margin=_parse_float(os.getenv("MAX_NET_MARGIN"), 0.08),
        max_cap_usd=_parse_float(os.getenv("MAX_CAP_USD"), 500.0),
        max_total_trade_usd=_resolve_total_trade_cap(),
        min_leg_stake_usd=_resolve_min_leg_stake(),
        max_total_stake_usd=_resolve_total_trade_cap(),
        min_stake_per_leg_usd=_resolve_min_leg_stake(),
        max_stake_per_leg_usd=_parse_float(os.getenv("MAX_STAKE_PER_LEG_USD"), 5.00),
        max_concurrent_live_trades=_parse_int(os.getenv("MAX_CONCURRENT_LIVE_TRADES"), 1),
        max_daily_realized_loss_usd=_parse_float(os.getenv("MAX_DAILY_REALIZED_LOSS_USD"), 5.00),
        max_slippage_bps=_parse_float(os.getenv("MAX_SLIPPAGE_BPS"), 0.0),
        preflight_live_enabled=_parse_bool(os.getenv("PREFLIGHT_LIVE_ENABLED"), True),
        min_depth_cushion_mult=_parse_float(os.getenv("MIN_DEPTH_CUSHION_MULT"), 2.0),
        max_bailout_slippage_pct=_parse_float(os.getenv("MAX_BAILOUT_SLIPPAGE_PCT"), 0.025),
        dedup_lock_sec=_parse_int(os.getenv("DEDUP_LOCK_SEC"), 3600),
        enable_player_props=_parse_bool(os.getenv("ENABLE_PLAYER_PROPS"), False),
        enable_spreads=_parse_bool(os.getenv("ENABLE_SPREADS"), False),
        allow_soccer_1x2_binary=_parse_bool(os.getenv("ALLOW_SOCCER_1X2_BINARY"), False),
        blocked_sports=frozenset(
            x.strip().lower() for x in (os.getenv("BLOCKED_SPORTS") or "").split(",") if x.strip()
        ),
        poly_leg2_slippage_cap=_parse_float(os.getenv("POLY_LEG2_SLIPPAGE_CAP"), 0.02),
        leg2_depth_mult=_parse_float(os.getenv("LEG2_DEPTH_MULT"), 3.0),
        leg2_min_depth_usd=_parse_float(os.getenv("LEG2_MIN_DEPTH_USD"), 15.0),
        leg2_max_book_age_sec=_parse_float(os.getenv("LEG2_MAX_BOOK_AGE_SEC"), 2.0),
        matcher_interval_sec=_parse_int(os.getenv("MATCHER_INTERVAL_SEC"), 5),
        discovery_interval_sec=_parse_float(os.getenv("DISCOVERY_INTERVAL_SEC"), 90.0),
        gemini_verify_batch_size=_parse_int(os.getenv("GEMINI_VERIFY_BATCH_SIZE"), 150),
        gemini_verify_concurrency=_parse_int(os.getenv("GEMINI_VERIFY_CONCURRENCY"), 8),
        prune_started_pairs=_parse_bool(os.getenv("PRUNE_STARTED_PAIRS"), True),
        xvenue_enabled=_parse_bool(os.getenv("XVENUE_ENABLED"), True),
        paper_bankroll_usd=_parse_float(os.getenv("DRY_RUN_PAPER_BANKROLL_USD") or os.getenv("PAPER_BANKROLL_USD"), 100.0),
        dry_run_min_stake_usd=max(1.0, _parse_float(os.getenv("DRY_RUN_MIN_STAKE_USD"), 1.0)),
        dry_run_max_stake_usd=min(50.0, max(1.0, _parse_float(os.getenv("DRY_RUN_MAX_STAKE_USD"), 5.0))),
        dry_run_maker_taker_sim=_parse_bool(os.getenv("DRY_RUN_MAKER_TAKER_SIM"), True),
        dry_run_paper_sizing=_parse_bool(os.getenv("DRY_RUN_PAPER_SIZING"), True),
        limitless_wallet_address=os.getenv("LIMITLESS_WALLET_ADDRESS", "").strip(),
        xvenue_venues=frozenset(
            x.strip().lower()
            for x in (os.getenv("XVENUE_VENUES") or "polymarket,sxbet,betdex,limitless").split(",")
            if x.strip()
        ),
        xvenue_quote_interval_sec=_parse_float(os.getenv("XVENUE_QUOTE_INTERVAL_SEC"), 10.0),
        xvenue_incremental_interval_sec=_parse_float(os.getenv("XVENUE_INCREMENTAL_INTERVAL_SEC"), 30.0),
        quote_hot_refresh_sec=_parse_float(os.getenv("QUOTE_HOT_REFRESH_SEC"), 5.0),
        quote_hot_tier_size=_parse_int(os.getenv("QUOTE_HOT_TIER_SIZE"), 50),
        quote_full_refresh_sec=_parse_float(os.getenv("QUOTE_FULL_REFRESH_SEC"), 30.0),
        prematch_cutoff_sec=_parse_float(os.getenv("PREMATCH_CUTOFF_SEC"), 120.0),
        post_kickoff_track_sec=_parse_float(os.getenv("POST_KICKOFF_TRACK_SEC"), 14400.0),
        stale_tick_max_diff_sec=_parse_float(os.getenv("STALE_TICK_MAX_DIFF_SEC"), 2.0),
        heartbeat_timeout_sec=_parse_float(os.getenv("HEARTBEAT_TIMEOUT_SEC"), 15.0),
        min_match_confidence=_parse_float(os.getenv("MIN_MATCH_CONFIDENCE"), 0.95),
        kickoff_bucket_sec=_parse_int(os.getenv("KICKOFF_BUCKET_SEC"), 3600),
        poly_private_key=os.getenv("POLY_PRIVATE_KEY", "").strip(),
        poly_signature_type=_parse_int(os.getenv("POLY_SIGNATURE_TYPE"), 1),
        poly_funder_address=os.getenv("POLY_FUNDER_ADDRESS", "").strip(),
        poly_api_key=os.getenv("POLY_API_KEY", "").strip(),
        poly_api_secret=os.getenv("POLY_API_SECRET", "").strip(),
        poly_api_passphrase=os.getenv("POLY_API_PASSPHRASE", "").strip(),
        poly_proxy_url=os.getenv("POLY_PROXY_URL", "").strip(),
        sx_api_key=os.getenv("SX_API_KEY", "").strip(),
        sx_private_key=os.getenv("SX_PRIVATE_KEY", "").strip(),
        sx_safe_address=os.getenv("SX_SAFE_ADDRESS", "").strip(),
        sx_rest_poll_interval_sec=_parse_float(os.getenv("SX_REST_POLL_INTERVAL_SEC"), 2.0),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        poly_gamma_api_url=os.getenv("POLY_GAMMA_API_URL", "https://gamma-api.polymarket.com").rstrip("/"),
        poly_clob_api_url=os.getenv("POLY_CLOB_API_URL", "https://clob.polymarket.com").rstrip("/"),
        poly_ws_url=os.getenv("POLY_WS_URL", "wss://ws-subscriptions-clob.polymarket.com/ws/market").strip(),
        poly_geoblock_url=os.getenv("POLY_GEOBLOCK_URL", "https://polymarket.com/api/geoblock").strip(),
        poly_sports_tag_id=_parse_int(os.getenv("POLY_SPORTS_TAG_ID"), 100639),
        poly_gamma_include_v2=_parse_bool(os.getenv("POLY_GAMMA_INCLUDE_V2"), True),
        sx_api_url=os.getenv("SX_API_URL", "https://api.sx.bet").rstrip("/"),
        sx_ws_url=os.getenv("SX_WS_URL", "wss://realtime.sx.bet/connection/websocket").strip(),
        sqlite_db_path=_resolve_path(os.getenv("SQLITE_DB_PATH"), BASE_DIR / "data" / "arb_scanner.db"),
        matched_pairs_json_path=_resolve_path(
            os.getenv("MATCHED_PAIRS_JSON_PATH"), BASE_DIR / "data" / "matched_pairs.json"
        ),
        arbs_csv_path=_resolve_path(os.getenv("ARBS_CSV_PATH"), BASE_DIR / "logs" / "arbs.csv"),
        trades_csv_path=_resolve_path(os.getenv("TRADES_CSV_PATH"), BASE_DIR / "logs" / "trades.csv"),
        dashboard_host=os.getenv("DASHBOARD_HOST", "127.0.0.1").strip() or "127.0.0.1",
        dashboard_port=_parse_int(os.getenv("DASHBOARD_PORT"), 8000),
        dashboard_user=os.getenv("DASHBOARD_USER", "admin").strip() or "admin",
        dashboard_password=os.getenv("DASHBOARD_PASSWORD", "").strip(),
        dashboard_admin_pin=os.getenv("DASHBOARD_ADMIN_PIN", "").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )
