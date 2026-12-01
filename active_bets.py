"""Durable SQLite trade/activity queries and live cross-venue Active Bets reconciliation."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx

from config import Settings

logger = logging.getLogger(__name__)


def ensure_history_tables(db_path: Path) -> None:
    """Ensure SQLite WAL mode and durable history tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS executions (
                trade_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                match_key TEXT NOT NULL,
                event_name TEXT NOT NULL,
                status TEXT NOT NULL,
                trigger_ts_ms INTEGER NOT NULL,
                leg1_ack_ts_ms INTEGER NOT NULL,
                leg2_ack_ts_ms INTEGER NOT NULL,
                total_exec_ms REAL NOT NULL,
                poly_side TEXT NOT NULL,
                intended_poly_price REAL NOT NULL,
                actual_poly_fill_price REAL NOT NULL,
                poly_slippage_bps REAL NOT NULL,
                poly_shares_filled REAL NOT NULL,
                poly_usd_spent REAL NOT NULL,
                poly_order_id TEXT NOT NULL,
                sx_side INTEGER NOT NULL,
                intended_sx_odds REAL NOT NULL,
                actual_sx_fill_odds REAL NOT NULL,
                sx_slippage_bps REAL NOT NULL,
                sx_stake_usd REAL NOT NULL,
                sx_order_hash TEXT NOT NULL,
                intended_eff_cost REAL NOT NULL,
                actual_eff_cost REAL NOT NULL,
                intended_net_margin_pct REAL NOT NULL,
                actual_net_margin_pct REAL NOT NULL,
                expected_locked_profit_usd REAL NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_executions_ts ON executions(trigger_ts_ms DESC);")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                category TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_activity_ts ON activity_logs(ts_ms DESC);")
        conn.commit()


def fetch_sqlite_trades(db_path: Path, mode: str = "all", limit: int = 200) -> list[dict[str, Any]]:
    """Load persisted trade executions from SQLite (never cleared on tab close)."""
    ensure_history_tables(db_path)
    mode_norm = str(mode or "all").strip().lower()
    lim = max(1, min(1000, int(limit)))
    where = ""
    params: list[Any] = []
    if mode_norm == "live":
        where = "WHERE mode = 'LIVE'"
    elif mode_norm in {"dry", "dry_run"}:
        where = "WHERE mode = 'DRY_RUN'"

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"SELECT * FROM executions {where} ORDER BY trigger_ts_ms DESC LIMIT ?",
            (*params, lim),
        )
        return [dict(r) for r in cur.fetchall()]


def fetch_sqlite_activity(db_path: Path, category: str = "all", limit: int = 200) -> list[dict[str, Any]]:
    """Load persisted bot activity logs from SQLite."""
    ensure_history_tables(db_path)
    cat_norm = str(category or "all").strip().lower()
    lim = max(1, min(1000, int(limit)))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if cat_norm != "all":
            cur = conn.execute(
                "SELECT id, ts_ms, category, level, message FROM activity_logs WHERE lower(category) = ? ORDER BY ts_ms DESC LIMIT ?",
                (cat_norm, lim),
            )
        else:
            cur = conn.execute(
                "SELECT id, ts_ms, category, level, message FROM activity_logs ORDER BY ts_ms DESC LIMIT ?",
                (lim,),
            )
        return [dict(r) for r in cur.fetchall()]


def _norm_event(text: str) -> str:
    return " ".join(sorted(str(text or "").lower().replace("vs.", "vs").split()))


def compute_hedge_and_payoff(
    poly_leg: dict[str, Any] | None,
    sx_leg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute Hedge Integrity badge and exact Outcome Payoff Matrix."""
    p_cost = float(poly_leg.get("entry_cost_usdc") or 0.0) if poly_leg else 0.0
    p_shares = float(poly_leg.get("current_size") or 0.0) if poly_leg else 0.0
    s_stake = float(sx_leg.get("stake_usd") or 0.0) if sx_leg else 0.0
    s_payout = float(sx_leg.get("potential_payout_usd") or 0.0) if sx_leg else 0.0
    total_risked = round(p_cost + s_stake, 2)

    if poly_leg and not sx_leg:
        badge = "SETTLING / REDEEMABLE" if poly_leg.get("redeemable") else "UNHEDGED"
        return {
            "hedge_badge": badge,
            "total_risked_usd": total_risked,
            "if_poly_wins_payout": round(p_shares, 2),
            "if_poly_wins_net": round(p_shares - total_risked, 2),
            "if_sx_wins_payout": 0.0,
            "if_sx_wins_net": round(-total_risked, 2),
            "warning": "Single-venue Polymarket position (no matching SX Bet hedge found).",
        }
    if sx_leg and not poly_leg:
        return {
            "hedge_badge": "UNHEDGED",
            "total_risked_usd": total_risked,
            "if_poly_wins_payout": 0.0,
            "if_poly_wins_net": round(-total_risked, 2),
            "if_sx_wins_payout": round(s_payout, 2),
            "if_sx_wins_net": round(s_payout - total_risked, 2),
            "warning": "Single-venue SX Bet position (no matching Polymarket hedge found).",
        }

    p_scope = str((poly_leg or {}).get("period_scope") or "FULL_MATCH")
    s_scope = str((sx_leg or {}).get("period_scope") or "FULL_MATCH")
    if p_scope != s_scope:
        badge = "SCOPE MISMATCH"
        warning = f"Scope mismatch ({p_scope} vs {s_scope}): both legs could lose or both could win!"
    elif abs(p_shares - s_payout) > max(1.0, total_risked * 0.35):
        badge = "UNHEDGED"
        warning = "Imbalanced payouts between Polymarket shares and SX Bet potential payout."
    else:
        badge = "HEDGED ARB"
        warning = ""

    return {
        "hedge_badge": badge,
        "total_risked_usd": total_risked,
        "if_poly_wins_payout": round(p_shares, 2),
        "if_poly_wins_net": round(p_shares - total_risked, 2),
        "if_sx_wins_payout": round(s_payout, 2),
        "if_sx_wins_net": round(s_payout - total_risked, 2),
        "warning": warning,
    }


async def reconcile_active_bets(settings: Settings, http: httpx.AsyncClient) -> dict[str, Any]:
    """Fetch open/unsettled positions from Polymarket Data API v2 & SX Bet V3 and reconcile."""
    poly_user = (settings.poly_funder_address or "").strip()
    sx_user = (settings.sx_safe_address or "").strip()
    poly_positions: list[dict[str, Any]] = []
    sx_open_trades: list[dict[str, Any]] = []
    sx_settled_trades: list[dict[str, Any]] = []
    poly_fetch_ok = not poly_user
    sx_fetch_ok = not sx_user

    if poly_user:
        try:
            resp = await http.get(
                "https://data-api.polymarket.com/v2/positions",
                params={"user": poly_user, "sizeThreshold": "0.01"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                raw = resp.json()
                items = raw if isinstance(raw, list) else (raw.get("data") or [])
                poly_fetch_ok = True
                for it in items:
                    sz = float(it.get("size") or it.get("currentSize") or 0.0)
                    if sz <= 0.0:
                        continue
                    avg_px = float(it.get("avgPrice") or 0.0)
                    cur_px = float(it.get("curPrice") or avg_px)
                    cost = float(it.get("initialValue") or (sz * avg_px))
                    val = float(it.get("currentValue") or (sz * cur_px))
                    poly_positions.append(
                        {
                            "token_id": str(it.get("asset") or it.get("tokenId") or ""),
                            "condition_id": str(it.get("conditionId") or it.get("condition_id") or ""),
                            "title": str(it.get("title") or it.get("question") or "Polymarket Position"),
                            "outcome": str(it.get("outcome") or ""),
                            "current_size": round(sz, 4),
                            "avg_price": round(avg_px, 4),
                            "cur_price": round(cur_px, 4),
                            "entry_cost_usdc": round(cost, 2),
                            "current_value_usdc": round(val, 2),
                            "unrealized_pnl": round(val - cost, 2),
                            "redeemable": bool(it.get("redeemable", False)),
                            "slug": str(it.get("eventSlug") or it.get("slug") or ""),
                            "period_scope": "FULL_MATCH",
                            "url": f"https://polymarket.com/event/{it.get('eventSlug') or it.get('slug') or ''}",
                        }
                    )
        except Exception as exc:
            logger.debug("Polymarket /v2/positions fetch failed: %s", exc)

    if sx_user:
        try:
            headers = {"x-sx-api-key": settings.sx_api_key} if settings.sx_api_key else {}
            resp = await http.get(
                f"{settings.sx_api_url}/trades-v3",
                params={"taker": sx_user, "pageSize": 50},
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                raw = resp.json()
                data = raw.get("data") if isinstance(raw, dict) else raw
                trades = data.get("trades", []) if isinstance(data, dict) else (data or [])
                sx_fetch_ok = True
                for t in trades:
                    settled = bool(t.get("settled", False))
                    stake = float(t.get("stake") or 0.0)
                    if stake > 1000:
                        stake /= 1e6
                    odds_raw = float(t.get("odds") or 0.0)
                    dec_odds = round(1e20 / odds_raw, 4) if odds_raw > 1e10 else (round(odds_raw, 4) if odds_raw > 1.0 else 0.0)
                    payout = round(stake * dec_odds, 2) if dec_odds > 1.0 else stake
                    item = {
                        "market_hash": str(t.get("marketHash") or ""),
                        "title": str(t.get("marketName") or t.get("teamOneName") or t.get("marketHash") or "SX Bet Trade"),
                        "outcome": str(t.get("bettingOutcome") or ("Outcome 1" if t.get("bettingOutcomeOne") else "Outcome 2")),
                        "stake_usd": round(stake, 2),
                        "avg_odds": dec_odds,
                        "potential_payout_usd": payout,
                        "settled": settled,
                        "won": t.get("won"),
                        "period_scope": "FULL_MATCH",
                        "url": "https://sx.bet",
                    }
                    if settled:
                        sx_settled_trades.append(item)
                    else:
                        sx_open_trades.append(item)
        except Exception as exc:
            logger.debug("SX Bet /trades-v3 fetch failed: %s", exc)

    # Group open positions into cards
    cards: list[dict[str, Any]] = []
    used_sx: set[int] = set()
    for p in poly_positions:
        p_norm = _norm_event(p["title"])
        matched_sx = None
        for idx, s in enumerate(sx_open_trades):
            if idx in used_sx:
                continue
            s_norm = _norm_event(s["title"])
            if p_norm and s_norm and (p_norm in s_norm or s_norm in p_norm):
                matched_sx = s
                used_sx.add(idx)
                break
        payoff = compute_hedge_and_payoff(p, matched_sx)
        cards.append(
            {
                "event_title": p["title"],
                "status_pill": "ENDED / REDEEMABLE" if p["redeemable"] else "OPEN / LIVE",
                "poly_leg": p,
                "sx_leg": matched_sx,
                **payoff,
            }
        )

    for idx, s in enumerate(sx_open_trades):
        if idx in used_sx:
            continue
        payoff = compute_hedge_and_payoff(None, s)
        cards.append(
            {
                "event_title": s["title"],
                "status_pill": "OPEN / LIVE",
                "poly_leg": None,
                "sx_leg": s,
                **payoff,
            }
        )

    return {
        "ts": time.time(),
        "open_count": len(cards),
        "active_bets": cards,
        "recently_settled": sx_settled_trades[:50],
        "poly_positions": poly_positions,
        "sx_open_trades": sx_open_trades,
        "poly_fetch_ok": poly_fetch_ok,
        "sx_fetch_ok": sx_fetch_ok,
    }
