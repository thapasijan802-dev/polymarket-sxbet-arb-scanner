"""Configuration loader for the 2-way Polymarket x SX Bet arbitrage scanner."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent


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
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3-flash-preview")
    gemini_use_vertexai: bool = Field(default=False)
    gemini_rpm_limit: int = Field(default=4, ge=1)

    poly_fee_rate: float = Field(default=0.05, ge=0.0, le=0.5)
    sx_win_fee: float = Field(default=0.01, ge=0.0, le=0.5)
    min_net_margin: float = Field(default=0.005, ge=0.0, le=0.5)
    max_cap_usd: float = Field(default=500.0, gt=0.0)

    matcher_interval_sec: int = Field(default=1200, ge=60)
    stale_tick_max_diff_sec: float = Field(default=2.0, gt=0.0)
    heartbeat_timeout_sec: float = Field(default=15.0, gt=1.0)
    min_match_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    kickoff_bucket_sec: int = Field(default=3600, ge=300)

    sx_api_key: str = Field(default="")
    sx_rest_poll_interval_sec: float = Field(default=2.0, ge=0.5)
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    poly_gamma_api_url: str = Field(default="https://gamma-api.polymarket.com")
    poly_clob_api_url: str = Field(default="https://clob.polymarket.com")
    poly_ws_url: str = Field(default="wss://ws-subscriptions-clob.polymarket.com/ws/market")
    poly_sports_tag_id: int = Field(default=100639)
    poly_gamma_include_v2: bool = Field(default=True)

    sx_api_url: str = Field(default="https://api.sx.bet")
    sx_ws_url: str = Field(default="wss://realtime.sx.bet/connection/websocket")

    sqlite_db_path: Path = Field(default=BASE_DIR / "data" / "arb_scanner.db")
    matched_pairs_json_path: Path = Field(default=BASE_DIR / "data" / "matched_pairs.json")
    arbs_csv_path: Path = Field(default=BASE_DIR / "logs" / "arbs.csv")
    log_level: str = Field(default="INFO")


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
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip() or "gemini-3-flash-preview",
        gemini_use_vertexai=_parse_bool(os.getenv("GEMINI_USE_VERTEXAI"), False),
        gemini_rpm_limit=_parse_int(os.getenv("GEMINI_RPM_LIMIT"), 4),
        poly_fee_rate=_parse_float(os.getenv("POLY_FEE_RATE"), 0.05),
        sx_win_fee=_parse_float(os.getenv("SX_WIN_FEE"), 0.01),
        min_net_margin=_parse_float(os.getenv("MIN_NET_MARGIN"), 0.005),
        max_cap_usd=_parse_float(os.getenv("MAX_CAP_USD"), 500.0),
        matcher_interval_sec=_parse_int(os.getenv("MATCHER_INTERVAL_SEC"), 1200),
        stale_tick_max_diff_sec=_parse_float(os.getenv("STALE_TICK_MAX_DIFF_SEC"), 2.0),
        heartbeat_timeout_sec=_parse_float(os.getenv("HEARTBEAT_TIMEOUT_SEC"), 15.0),
        min_match_confidence=_parse_float(os.getenv("MIN_MATCH_CONFIDENCE"), 0.95),
        kickoff_bucket_sec=_parse_int(os.getenv("KICKOFF_BUCKET_SEC"), 3600),
        sx_api_key=os.getenv("SX_API_KEY", "").strip(),
        sx_rest_poll_interval_sec=_parse_float(os.getenv("SX_REST_POLL_INTERVAL_SEC"), 2.0),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        poly_gamma_api_url=os.getenv("POLY_GAMMA_API_URL", "https://gamma-api.polymarket.com").rstrip("/"),
        poly_clob_api_url=os.getenv("POLY_CLOB_API_URL", "https://clob.polymarket.com").rstrip("/"),
        poly_ws_url=os.getenv("POLY_WS_URL", "wss://ws-subscriptions-clob.polymarket.com/ws/market").strip(),
        poly_sports_tag_id=_parse_int(os.getenv("POLY_SPORTS_TAG_ID"), 100639),
        poly_gamma_include_v2=_parse_bool(os.getenv("POLY_GAMMA_INCLUDE_V2"), True),
        sx_api_url=os.getenv("SX_API_URL", "https://api.sx.bet").rstrip("/"),
        sx_ws_url=os.getenv("SX_WS_URL", "wss://realtime.sx.bet/connection/websocket").strip(),
        sqlite_db_path=_resolve_path(os.getenv("SQLITE_DB_PATH"), BASE_DIR / "data" / "arb_scanner.db"),
        matched_pairs_json_path=_resolve_path(
            os.getenv("MATCHED_PAIRS_JSON_PATH"), BASE_DIR / "data" / "matched_pairs.json"
        ),
        arbs_csv_path=_resolve_path(os.getenv("ARBS_CSV_PATH"), BASE_DIR / "logs" / "arbs.csv"),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )
