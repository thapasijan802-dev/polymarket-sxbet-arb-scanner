"""Durable SQLite trade/activity queries and live cross-venue Active Bets reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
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


POLY_DATA_API = "https://data-api.polymarket.com"

# SX Bet market type -> human label ("{n}" = map/set number)
_SX_TYPE_LABELS: dict[int, str] = {
    1: "Full-Time Result Leg",
    2: "Total Goals",
    3: "Handicap",
    21: "1st Quarter Total",
    28: "Total (incl. OT)",
    29: "Total Rounds",
    45: "2nd Quarter Total",
    46: "3rd Quarter Total",
    52: "Match Winner",
    53: "1st Half Handicap",
    63: "1st Half Winner",
    64: "1st Quarter Handicap",
    65: "2nd Quarter Handicap",
    66: "3rd Quarter Handicap",
    77: "1st Half Total",
    88: "To Qualify",
    165: "Total Sets",
    166: "Total Games",
    201: "Game Handicap",
    202: "Set/Period 1 Winner",
    203: "Set/Period 2 Winner",
    204: "Set/Period 3 Winner",
    226: "Moneyline (incl. OT)",
    342: "Handicap (incl. OT)",
    866: "Set Handicap",
    995: "Player Prop (Yes/No)",
    1196: "Player Prop O/U",
    1200: "Player Prop O/U",
    1536: "Total Maps",
    2400: "Player Prop O/U",
}
for _n in range(1, 6):
    _SX_TYPE_LABELS[13370 + _n] = f"Map {_n} Winner"
    _SX_TYPE_LABELS[13377 + _n] = f"Map {_n} Round Handicap"
    _SX_TYPE_LABELS[13384 + _n] = f"Map {_n} Total Rounds"

# hash -> metadata (immutable per market, safe to cache for the process lifetime)
_SX_META_CACHE: dict[str, dict[str, Any]] = {}
_SX_OPEN_STATUSES = {"LOCKED", "ACTIVE", "PENDING", "OPEN", "UNSETTLED", "FILLED"}
_SX_DEAD_STATUSES = {"CANCELLED", "CANCELED", "FAILED", "REJECTED", "EXPIRED", "VOIDED_ORDER"}


def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if v == v else default


def _iso_to_ts(raw: Any) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v / 1000.0 if v > 1e12 else v
    txt = str(raw).strip()
    if not txt:
        return 0.0
    if txt.replace(".", "", 1).isdigit():
        v = float(txt)
        return v / 1000.0 if v > 1e12 else v
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _ts_to_iso(ts: float) -> str:
    if ts <= 0:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sx_type_label(sx_type: int) -> str:
    return _SX_TYPE_LABELS.get(int(sx_type or 0), f"Market type {sx_type}")


def _canonical_sport(*labels: str) -> str:
    try:
        from matcher import canonicalize_sport

        return canonicalize_sport([x for x in labels if x])
    except Exception:
        return (labels[0] if labels else "") or "other"


def _sx_scope(sport: str, sx_type: int) -> str:
    try:
        from matcher import classify_sx_settlement

        fam, scope, _rule = classify_sx_settlement(sport, int(sx_type or 0))
        if scope != "UNKNOWN":
            return _norm_scope(scope)
    except Exception:
        pass
    if 13371 <= int(sx_type or 0) <= 13389:
        return f"MAP_{(int(sx_type) - 13371) % 7 + 1}"
    return "FULL_MATCH"


def _poly_scope(title: str, sport: str) -> str:
    try:
        from matcher import classify_period_scope

        scope = classify_period_scope(title, sport=sport)
        return "FULL_MATCH" if scope in {"FULL_INCL_OT", "FULL_MATCH"} else scope
    except Exception:
        return "FULL_MATCH"


def _norm_scope(scope: str) -> str:
    return "FULL_MATCH" if scope in {"FULL_INCL_OT", "FULL_MATCH", "", None} else scope


def _team_score(a: str, b: str) -> float:
    try:
        from matcher import _team_match_score

        return _team_match_score(a, b)
    except Exception:
        return 1.0 if a.strip().lower() in b.strip().lower() else 0.0


def _sx_subject(selection: str) -> str:
    """Player/team subject of an SX selection ('Ray Davis Under 4.5' -> 'Ray Davis')."""
    import re as _re

    return _re.split(r"\s+(?:over|under|[+-]\d)", selection, maxsplit=1, flags=_re.IGNORECASE)[0].strip()


def legs_same_proposition(sx_leg: dict[str, Any], poly_title: str) -> bool:
    """True when the Polymarket title is about the same fixture AND (for props) the same player."""
    title = poly_title or ""
    if sx_leg.get("sx_type") in {995, 1196, 1200, 2400}:
        subj = _sx_subject(str(sx_leg.get("outcome") or ""))
        return bool(subj) and _team_score(subj, title.split(":", 1)[0]) >= 0.85
    return _event_matches((sx_leg.get("team_one", ""), sx_leg.get("team_two", "")), title)


def _event_matches(teams: tuple[str, str], text: str) -> bool:
    t1, t2 = teams
    if not t1 or not t2 or not text:
        return False
    return _team_score(t1, text) >= 0.7 and _team_score(t2, text) >= 0.7


# ---------------------------------------------------------------------------
# Venue parsers
# ---------------------------------------------------------------------------


def parse_poly_v2_position(it: dict[str, Any]) -> dict[str, Any] | None:
    """Parse one Data API v2 ``/v2/positions`` row (snake_case); None for empty/ghost rows."""
    token_id = str(it.get("token_id") or it.get("asset") or "")
    if not token_id:
        ids = it.get("clob_token_ids") or it.get("position_ids") or []
        if isinstance(ids, list) and ids:
            idx = int(_f(it.get("outcome_index"), 0))
            token_id = str(ids[idx] if 0 <= idx < len(ids) else ids[0])
    status = str(it.get("status") or "").upper() or ("REDEEMABLE" if it.get("redeemable") else "OPEN")
    cur_size = _f(it.get("current_size", it.get("size")))
    total_size = _f(it.get("total_size"), cur_size)
    cost = _f(it.get("total_cost_usdc"), _f(it.get("entry_cost_usdc"), cur_size * _f(it.get("avg_price"))))
    if status == "OPEN" and cur_size <= 0.0:
        return None
    title = str(it.get("title") or it.get("question") or "Polymarket position")
    event_title = str(it.get("event_title") or title)
    sport = _canonical_sport(str(it.get("event_slug") or it.get("slug") or ""), title)
    cur_price = _f(it.get("current_price"), _f(it.get("avg_price")))
    resolved = status in {"REDEEMABLE", "CLOSED"}
    won = None
    if resolved and cur_size > 0:
        won = cur_price >= 0.99 if (cur_price >= 0.99 or cur_price <= 0.01) else None
    slug = str(it.get("event_slug") or it.get("slug") or "")
    return {
        "venue": "polymarket",
        "token_id": token_id,
        "condition_id": str(it.get("condition_id") or ""),
        "title": title,
        "event_title": event_title,
        "outcome": str(it.get("outcome") or ""),
        "sport": sport,
        "status": status,
        "current_size": round(cur_size, 4),
        "total_size": round(total_size, 4),
        "avg_price": round(_f(it.get("avg_price")), 4),
        "cur_price": round(cur_price, 4),
        "entry_cost_usdc": round(cost, 4),
        "current_value_usdc": round(_f(it.get("current_value"), cur_size * cur_price), 4),
        "unrealized_pnl": round(_f(it.get("unrealized_pnl")), 4),
        "realized_pnl": round(_f(it.get("realized_pnl")), 4),
        "total_pnl": round(_f(it.get("total_pnl")), 4),
        "redeemable": bool(it.get("redeemable")) or status == "REDEEMABLE",
        "resolved": resolved,
        "won": won,
        "potential_payout_usd": round(cur_size, 4),
        "period_scope": _poly_scope(title, sport),
        "url": f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com",
    }


def parse_poly_v2_trade(it: dict[str, Any]) -> dict[str, Any] | None:
    size = _f(it.get("size"))
    price = _f(it.get("price"))
    if size <= 0.0 or price <= 0.0:
        return None
    return {
        "token_id": str(it.get("token_id") or it.get("asset") or ""),
        "condition_id": str(it.get("condition_id") or ""),
        "side": str(it.get("side") or "").upper(),
        "size": size,
        "price": price,
        "usd": size * price,
        "ts": _iso_to_ts(it.get("timestamp")),
        "title": str(it.get("title") or ""),
        "outcome": str(it.get("outcome") or ""),
        "tx": str(it.get("transaction_hash") or ""),
        "slug": str(it.get("event_slug") or it.get("slug") or ""),
    }


def parse_sx_trade(t: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, Any] | None:
    """Parse one SX ``/trades-v3`` row; None for $0 / cancelled ghost rows."""
    status = str(t.get("status") or "").upper()
    stake = _f(t.get("totalStake"))
    if stake > 1000:
        stake /= 1e6
    if stake <= 0.0 or status in _SX_DEAD_STATUSES:
        return None
    raw_odds = _f(t.get("weightedAverageOdds"))
    p_taker = raw_odds / 1e20 if raw_odds > 1.0 else raw_odds
    dec_odds = (1.0 / p_taker) if 0.0 < p_taker < 1.0 else 0.0
    gross = _f(t.get("totalReturn"))
    gross = gross / 1e6 if gross > 1000 else gross
    net = _f(t.get("netTotalReturn"))
    net = net / 1e6 if net > 1000 else net
    if gross <= 0.0 and dec_odds > 1.0:
        gross = stake * dec_odds
    if net <= 0.0:
        net = gross
    meta = meta or {}
    side_one = bool(t.get("isBettingOutcomeOne"))
    bet_outcome = 1 if side_one else 2
    selection = str(meta.get("outcomeOneName") if side_one else meta.get("outcomeTwoName") or "") or f"Outcome {bet_outcome}"
    sx_type = int(_f(meta.get("type"), 0))
    team1 = str(meta.get("teamOneName") or "")
    team2 = str(meta.get("teamTwoName") or "")
    sport_label = str(meta.get("sportLabel") or "")
    league = str(meta.get("leagueLabel") or "")
    sport = _canonical_sport(sport_label, league)
    market_label = sx_type_label(sx_type) if sx_type else "Market"
    match_title = f"{team1} vs {team2}" if team1 and team2 else str(t.get("marketHash") or "")
    league_prefix = league or sport_label or "SX Bet"
    settlement = t.get("settlement") or {}
    settled = status == "SETTLED"
    won: bool | None = None
    void = False
    if settled:
        so = int(_f(settlement.get("outcome"), -1))
        if so == 0:
            void = True
        elif so in (1, 2):
            won = so == bet_outcome
    if settled:
        pnl = 0.0 if void else ((net - stake) if won else -stake)
    else:
        pnl = None
    return {
        "venue": "sxbet",
        "trade_id": str(t.get("tradeId") or ""),
        "order_ids": [str(x) for x in (t.get("ownOrderIds") or [])],
        "market_hash": str(t.get("marketHash") or ""),
        "sx_type": sx_type,
        "sport": sport,
        "sport_label": sport_label,
        "league": league,
        "team_one": team1,
        "team_two": team2,
        "match_title": match_title,
        "market_label": market_label,
        "title": f"{league_prefix}: {match_title} — {market_label} ({selection})",
        "outcome": selection,
        "stake_usd": round(stake, 4),
        "avg_odds": round(dec_odds, 4),
        "potential_payout_usd": round(net, 4),
        "status": status,
        "settled": settled,
        "is_open": (not settled) and (status in _SX_OPEN_STATUSES or status == ""),
        "won": won,
        "void": void,
        "realized_pnl": None if pnl is None else round(pnl, 4),
        "bet_ts": _iso_to_ts(t.get("betTime") or t.get("createdAt")),
        "game_ts": _iso_to_ts(t.get("gameTime") or meta.get("gameTime")),
        "line": meta.get("line"),
        "period_scope": _sx_scope(sport, sx_type),
        "url": "https://sx.bet",
    }


# ---------------------------------------------------------------------------
# SX metadata resolution (local SQLite first, then /markets/find)
# ---------------------------------------------------------------------------


def _local_sx_meta(db_path: Path, hashes: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not db_path.exists() or not hashes:
        return out
    want = set(hashes)
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            for (pj,) in conn.execute("SELECT payload_json FROM matched_pairs"):
                try:
                    p = json.loads(pj)
                except Exception:
                    continue
                h = str(p.get("sx_market_hash") or "")
                if h not in want or h in out:
                    continue
                teams = str(p.get("event_title") or "").split(" vs ", 1)
                out[h] = {
                    "marketHash": h,
                    "type": p.get("sx_market_type"),
                    "outcomeOneName": p.get("sx_outcome_one"),
                    "outcomeTwoName": p.get("sx_outcome_two"),
                    "teamOneName": teams[0].strip() if len(teams) == 2 else "",
                    "teamTwoName": teams[1].strip() if len(teams) == 2 else "",
                    "sportLabel": p.get("sport") or "",
                    "leagueLabel": p.get("league") or "",
                    "line": p.get("sx_line"),
                    "_source": "local",
                }
    except Exception as exc:
        logger.debug("local SX metadata lookup failed: %s", exc)
    return out


async def resolve_sx_metadata(
    hashes: list[str], settings: Settings, http: httpx.AsyncClient
) -> dict[str, dict[str, Any]]:
    """Return ``marketHash -> SX market metadata`` using cache, local SQLite, then ``/markets/find``."""
    uniq = [h for h in dict.fromkeys(hashes) if h]
    out = {h: _SX_META_CACHE[h] for h in uniq if h in _SX_META_CACHE}
    missing = [h for h in uniq if h not in out]
    if missing:
        headers = {"x-sx-api-key": settings.sx_api_key} if settings.sx_api_key else {}
        for i in range(0, len(missing), 30):
            chunk = missing[i : i + 30]
            try:
                r = await http.get(
                    f"{settings.sx_api_url}/markets/find",
                    params={"marketHashes": ",".join(chunk)},
                    headers=headers,
                    timeout=10.0,
                )
                if r.status_code == 200:
                    body = r.json()
                    data = body.get("data") if isinstance(body, dict) else body
                    for m in data or []:
                        if isinstance(m, dict) and m.get("marketHash"):
                            _SX_META_CACHE[str(m["marketHash"])] = m
                            out[str(m["marketHash"])] = m
            except Exception as exc:
                logger.debug("SX /markets/find failed: %s", exc)
        still = [h for h in missing if h not in out]
        for h, m in _local_sx_meta(settings.sqlite_db_path, still).items():
            out[h] = m
    return out


# ---------------------------------------------------------------------------
# Venue fetchers
# ---------------------------------------------------------------------------


async def _get_json(http: httpx.AsyncClient, url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    r = await http.get(url, params=params, headers=headers or {}, timeout=12.0)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} {url}")
    return r.json()


def _items(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, list):
        return [x for x in body if isinstance(x, dict)]
    if isinstance(body, dict):
        data = body.get("data")
        if isinstance(data, dict):
            data = data.get("trades") or data.get("positions") or []
        return [x for x in (data or []) if isinstance(x, dict)]
    return []


async def fetch_venue_snapshot(settings: Settings, http: httpx.AsyncClient) -> dict[str, Any]:
    """Fetch raw Polymarket v2 positions (open + closed) / trades and SX /trades-v3 for the configured wallets."""
    poly_user = (settings.poly_funder_address or "").strip()
    sx_user = (settings.sx_safe_address or "").strip()
    snap: dict[str, Any] = {
        "poly_open": [], "poly_closed": [], "poly_trades": [], "sx_trades": [],
        "poly_fetch_ok": not poly_user, "sx_fetch_ok": not sx_user, "errors": [],
    }
    if poly_user:
        try:
            snap["poly_open"] = _items(await _get_json(http, f"{POLY_DATA_API}/v2/positions", {"user": poly_user, "limit": 500}))
            snap["poly_fetch_ok"] = True
        except Exception as exc:
            snap["errors"].append(f"poly_positions:{exc}")
        try:
            snap["poly_closed"] = _items(
                await _get_json(http, f"{POLY_DATA_API}/v2/positions", {"user": poly_user, "status": "closed", "limit": 500})
            )
        except Exception as exc:
            snap["errors"].append(f"poly_closed:{exc}")
        try:
            snap["poly_trades"] = _items(await _get_json(http, f"{POLY_DATA_API}/v2/trades", {"user": poly_user, "limit": 500}))
        except Exception as exc:
            snap["errors"].append(f"poly_trades:{exc}")
    if sx_user:
        headers = {"x-sx-api-key": settings.sx_api_key} if settings.sx_api_key else {}
        try:
            snap["sx_trades"] = _items(
                await _get_json(http, f"{settings.sx_api_url}/trades-v3", {"bettor": sx_user, "pageSize": 100}, headers)
            )
            snap["sx_fetch_ok"] = True
        except Exception as exc:
            snap["sx_fetch_ok"] = False
            snap["errors"].append(f"sx_trades:{exc}")
    return snap


# ---------------------------------------------------------------------------
# Active Bets reconciliation
# ---------------------------------------------------------------------------


def _exec_token_by_sx_order(db_path: Path) -> dict[str, str]:
    """``sx_order_hash -> poly_token_id`` from persisted executions (exact pairing of past trades)."""
    out: dict[str, str] = {}
    if not db_path.exists():
        return out
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            for oh, mk in conn.execute("SELECT sx_order_hash, match_key FROM executions WHERE sx_order_hash != ''"):
                out[str(oh)] = str(mk).split(":", 1)[0]
    except Exception:
        pass
    return out


def build_active_bets(
    poly_positions: list[dict[str, Any]],
    sx_legs: list[dict[str, Any]],
    *,
    token_by_sx_order: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group open legs into per-event cards; return ``(open_cards, settled_rows)``."""
    token_by_sx_order = token_by_sx_order or {}
    open_poly = [p for p in poly_positions if p["status"] == "OPEN" and p["current_size"] > 0]
    open_sx = [s for s in sx_legs if s["is_open"]]
    used_poly: set[int] = set()
    cards: list[dict[str, Any]] = []

    for s in open_sx:
        match_idx = None
        tokens = {token_by_sx_order[o] for o in s["order_ids"] if o in token_by_sx_order}
        for i, p in enumerate(open_poly):
            if i in used_poly:
                continue
            if p["token_id"] in tokens or _event_matches((s["team_one"], s["team_two"]), f"{p['event_title']} {p['title']}"):
                match_idx = i
                break
        p = open_poly[match_idx] if match_idx is not None else None
        if match_idx is not None:
            used_poly.add(match_idx)
        cards.append(_card(p, s))
    for i, p in enumerate(open_poly):
        if i not in used_poly:
            cards.append(_card(p, None))

    settled: list[dict[str, Any]] = []
    for s in sx_legs:
        if s["settled"]:
            settled.append({
                "venue": "SX Bet", "title": s["title"], "outcome": s["outcome"], "stake_usd": s["stake_usd"],
                "avg_odds": s["avg_odds"], "won": s["won"], "void": s["void"],
                "result": "VOID" if s["void"] else ("WON" if s["won"] else "LOST"),
                "realized_pnl": s["realized_pnl"], "market_hash": s["market_hash"], "ts": s["bet_ts"],
            })
    for p in poly_positions:
        if p["status"] in {"REDEEMABLE", "CLOSED"}:
            res = "REDEEM PENDING" if p["redeemable"] else "CLOSED"
            if p["won"] is True:
                res = "WON" + (" (redeem pending)" if p["redeemable"] else "")
            elif p["won"] is False:
                res = "LOST"
            settled.append({
                "venue": "Polymarket", "title": p["title"], "outcome": p["outcome"],
                "stake_usd": p["entry_cost_usdc"], "avg_odds": (1.0 / p["avg_price"]) if p["avg_price"] > 0 else 0.0,
                "won": p["won"], "void": False, "result": res, "realized_pnl": p["total_pnl"],
                "token_id": p["token_id"], "ts": 0.0,
            })
    settled.sort(key=lambda r: r.get("ts") or 0.0, reverse=True)
    return cards, settled


def _card(p: dict[str, Any] | None, s: dict[str, Any] | None) -> dict[str, Any]:
    payoff = compute_hedge_and_payoff(p, s)
    poly_pay = round(float(p["current_size"]), 2) if p else 0.0
    sx_pay = round(float(s["potential_payout_usd"]), 2) if s else 0.0
    hedged = payoff["hedge_badge"] == "HEDGED ARB"
    locked = round(min(poly_pay, sx_pay) - payoff["total_risked_usd"], 2) if hedged else None
    if s:
        title = f"{s['league'] or s['sport_label'] or 'SX Bet'}: {s['match_title']} — {s['market_label']}"
    else:
        title = p["title"] if p else "Position"
    return {
        "event_title": title,
        "sport": (s or p or {}).get("sport", ""),
        "status_pill": "OPEN / LIVE",
        "poly_leg": p,
        "sx_leg": s,
        "polymarket_payout_usd": poly_pay,
        "sx_payout_usd": sx_pay,
        "locked_net_profit_usd": locked,
        **payoff,
    }


async def reconcile_active_bets(settings: Settings, http: httpx.AsyncClient) -> dict[str, Any]:
    """Reconcile open/settled positions from Polymarket Data API v2 and SX Bet /trades-v3 (+ market metadata)."""
    snap = await fetch_venue_snapshot(settings, http)
    poly_positions = [x for x in (parse_poly_v2_position(i) for i in snap["poly_open"] + snap["poly_closed"]) if x]
    seen_tok: set[tuple[str, str]] = set()
    dedup_poly: list[dict[str, Any]] = []
    for p in poly_positions:
        k = (p["token_id"], p["status"])
        if k not in seen_tok:
            seen_tok.add(k)
            dedup_poly.append(p)
    meta = await resolve_sx_metadata([str(t.get("marketHash") or "") for t in snap["sx_trades"]], settings, http)
    sx_legs = [x for x in (parse_sx_trade(t, meta.get(str(t.get("marketHash") or ""))) for t in snap["sx_trades"]) if x]
    cards, settled = build_active_bets(
        dedup_poly, sx_legs, token_by_sx_order=_exec_token_by_sx_order(settings.sqlite_db_path)
    )
    return {
        "ts": time.time(),
        "open_count": len(cards),
        "active_bets": cards,
        "recently_settled": settled[:100],
        # Keys consumed by executor exposure / settlement-lock reconciliation
        "poly_positions": [p for p in dedup_poly if p["status"] in {"OPEN", "REDEEMABLE"}],
        "sx_open_trades": [s for s in sx_legs if s["is_open"]],
        "poly_fetch_ok": snap["poly_fetch_ok"],
        "sx_fetch_ok": snap["sx_fetch_ok"],
        "errors": snap["errors"],
    }


# ---------------------------------------------------------------------------
# trade_history ledger
# ---------------------------------------------------------------------------

TRADE_HISTORY_COLUMNS = (
    "trade_id", "timestamp_utc", "ts", "mode", "source", "match_key", "sport", "league", "event_title",
    "market_family", "period_scope", "line_value",
    "leg1_venue", "leg1_selection_name", "leg1_price_or_odds", "leg1_stake_usd", "leg1_expected_payout_usd",
    "leg1_order_id", "leg1_fill_status",
    "leg2_venue", "leg2_selection_name", "leg2_price_or_odds", "leg2_stake_usd", "leg2_expected_payout_usd",
    "leg2_order_id", "leg2_fill_status",
    "total_risked_usd", "guaranteed_profit_usd", "realized_pnl_usd", "settlement_status", "exec_status",
    "error_reason", "updated_ts",
)


def ensure_trade_history_table(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trade_history (
            trade_id TEXT PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            ts REAL NOT NULL,
            mode TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'executor',
            match_key TEXT NOT NULL DEFAULT '',
            sport TEXT NOT NULL DEFAULT '',
            league TEXT NOT NULL DEFAULT '',
            event_title TEXT NOT NULL DEFAULT '',
            market_family TEXT NOT NULL DEFAULT '',
            period_scope TEXT NOT NULL DEFAULT '',
            line_value REAL,
            leg1_venue TEXT NOT NULL DEFAULT '',
            leg1_selection_name TEXT NOT NULL DEFAULT '',
            leg1_price_or_odds REAL NOT NULL DEFAULT 0,
            leg1_stake_usd REAL NOT NULL DEFAULT 0,
            leg1_expected_payout_usd REAL NOT NULL DEFAULT 0,
            leg1_order_id TEXT NOT NULL DEFAULT '',
            leg1_fill_status TEXT NOT NULL DEFAULT '',
            leg2_venue TEXT NOT NULL DEFAULT '',
            leg2_selection_name TEXT NOT NULL DEFAULT '',
            leg2_price_or_odds REAL NOT NULL DEFAULT 0,
            leg2_stake_usd REAL NOT NULL DEFAULT 0,
            leg2_expected_payout_usd REAL NOT NULL DEFAULT 0,
            leg2_order_id TEXT NOT NULL DEFAULT '',
            leg2_fill_status TEXT NOT NULL DEFAULT '',
            total_risked_usd REAL NOT NULL DEFAULT 0,
            guaranteed_profit_usd REAL,
            realized_pnl_usd REAL,
            settlement_status TEXT NOT NULL,
            exec_status TEXT NOT NULL DEFAULT '',
            error_reason TEXT NOT NULL DEFAULT '',
            updated_ts REAL NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trade_history_ts ON trade_history(ts DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trade_history_status ON trade_history(settlement_status)")


def upsert_trade_history(db_path: Path, row: dict[str, Any]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    full = {c: row.get(c) for c in TRADE_HISTORY_COLUMNS}
    full["updated_ts"] = time.time()
    for c in TRADE_HISTORY_COLUMNS:
        if full[c] is None and c not in {"line_value", "guaranteed_profit_usd", "realized_pnl_usd"}:
            full[c] = 0.0 if c.endswith(("_usd", "_odds", "ts")) else ""
    cols = ", ".join(TRADE_HISTORY_COLUMNS)
    ph = ", ".join("?" for _ in TRADE_HISTORY_COLUMNS)
    with sqlite3.connect(db_path, timeout=10.0) as conn:
        ensure_trade_history_table(conn)
        conn.execute(f"INSERT OR REPLACE INTO trade_history ({cols}) VALUES ({ph})", [full[c] for c in TRADE_HISTORY_COLUMNS])
        conn.commit()


def fetch_trade_history(
    db_path: Path, mode: str = "all", limit: int = 200, include_not_executed: bool = False
) -> list[dict[str, Any]]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    lim = max(1, min(2000, int(limit)))
    where: list[str] = []
    params: list[Any] = []
    m = str(mode or "all").strip().lower()
    if m == "live":
        where.append("mode = 'LIVE'")
    elif m in {"dry", "dry_run"}:
        where.append("mode = 'DRY_RUN'")
    if not include_not_executed:
        where.append("settlement_status != 'NOT_EXECUTED'")
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with sqlite3.connect(db_path, timeout=10.0) as conn:
        ensure_trade_history_table(conn)
        conn.commit()
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f"SELECT * FROM trade_history {clause} ORDER BY ts DESC LIMIT ?", (*params, lim)).fetchall()
    return [dict(r) for r in rows]


_HEDGED_EXEC = {"BOTH_FILLED", "BOTH_FILLED_RECOVERED"}
_UNHEDGED_EXEC = {"UNHEDGED_CRITICAL", "BAILOUT_UNWOUND"}


def execution_record_to_history_row(rec: Any, pair: Any | None = None) -> dict[str, Any]:
    """Map an ``ExecutionRecord`` (+ optional ``MatchedPair``) to a ``trade_history`` row."""
    status = str(rec.status)
    mode = str(rec.mode)
    if mode == "DRY_RUN" and status in _HEDGED_EXEC:
        settlement = "DRY_RUN_SIMULATED"
    elif status in _HEDGED_EXEC:
        settlement = "HEDGED_OPEN"
    elif status in _UNHEDGED_EXEC:
        settlement = "UNHEDGED_FAILED"
    else:
        settlement = "NOT_EXECUTED"
    notes = str(rec.notes or "")
    poly_first = "thin-first=polymarket" in notes
    poly_px = float(rec.actual_poly_fill_price or rec.intended_poly_price or 0.0)
    sx_odds = float(rec.actual_sx_fill_odds or rec.intended_sx_odds or 0.0)
    poly_stake = float(rec.poly_usd_spent or 0.0)
    sx_stake = float(rec.sx_stake_usd or 0.0)
    poly_payout = float(rec.poly_shares_filled or 0.0)
    sx_payout = sx_stake * sx_odds if sx_odds > 1.0 else 0.0
    executed = settlement != "NOT_EXECUTED"

    def _fill(amt: float) -> str:
        if not executed:
            return "NOT_SENT"
        return "FILLED" if amt > 0 else ("MISSED" if status in _UNHEDGED_EXEC else "NOT_SENT")

    poly_leg = {
        "venue": "polymarket", "selection_name": rec.poly_side or (pair.poly_outcome if pair else ""),
        "price_or_odds": poly_px, "stake_usd": poly_stake, "expected_payout_usd": poly_payout,
        "order_id": rec.poly_order_id or "", "fill_status": _fill(poly_stake),
    }
    sx_sel = pair.sx_target_outcome_name if pair else f"Side {rec.sx_side}"
    sx_leg = {
        "venue": "sxbet", "selection_name": sx_sel, "price_or_odds": sx_odds, "stake_usd": sx_stake,
        "expected_payout_usd": sx_payout, "order_id": rec.sx_order_hash or "", "fill_status": _fill(sx_stake),
    }
    l1, l2 = (poly_leg, sx_leg) if poly_first else (sx_leg, poly_leg)
    total = poly_stake + sx_stake
    guaranteed = round(min(poly_payout, sx_payout) - total, 4) if settlement in {"HEDGED_OPEN", "DRY_RUN_SIMULATED"} else None
    ts = float(rec.trigger_ts_ms or 0) / 1000.0
    row: dict[str, Any] = {
        "trade_id": rec.trade_id, "timestamp_utc": _ts_to_iso(ts), "ts": ts, "mode": mode, "source": "executor",
        "match_key": rec.match_key, "event_title": rec.event_name,
        "sport": getattr(pair, "sport", "") or "", "league": getattr(pair, "league", "") or "",
        "market_family": getattr(pair, "market_family", "") or "", "period_scope": getattr(pair, "period_scope", "") or "",
        "line_value": (abs(pair.sx_line) if pair is not None and pair.sx_line is not None else None),
        "total_risked_usd": round(total, 4), "guaranteed_profit_usd": guaranteed,
        "realized_pnl_usd": float(rec.expected_locked_profit_usd) if status == "BAILOUT_UNWOUND" else None,
        "settlement_status": settlement, "exec_status": status,
        "error_reason": "" if settlement in {"HEDGED_OPEN", "DRY_RUN_SIMULATED"} else notes[:500],
    }
    for i, leg in ((1, l1), (2, l2)):
        for k, v in leg.items():
            row[f"leg{i}_{k}"] = v
    return row


async def backfill_trade_history(settings: Settings, http: httpx.AsyncClient) -> dict[str, Any]:
    """Rebuild LIVE ``trade_history`` rows from venue truth (Polymarket v2 + SX /trades-v3).

    SX trades are paired with Polymarket BUY fills on the same event (exact token via persisted
    executions when available, else team-name match) within +-20 min. Rows keep the executor's
    trade_id when the SX order hash is known, so venue data enriches the original record.
    """
    snap = await fetch_venue_snapshot(settings, http)
    if not (snap["poly_fetch_ok"] or snap["sx_fetch_ok"]):
        return {"rows": 0, "errors": snap["errors"]}
    db = settings.sqlite_db_path
    positions = [x for x in (parse_poly_v2_position(i) for i in snap["poly_open"] + snap["poly_closed"]) if x]
    pos_by_token: dict[str, dict[str, Any]] = {}
    for p in positions:
        prev = pos_by_token.get(p["token_id"])
        if prev is None or p["status"] == "OPEN":
            pos_by_token[p["token_id"]] = p
    ptrades = [x for x in (parse_poly_v2_trade(i) for i in snap["poly_trades"]) if x]
    buys = sorted([t for t in ptrades if t["side"] == "BUY"], key=lambda t: t["ts"])
    sells = [t for t in ptrades if t["side"] == "SELL"]
    buy_total_by_tok: dict[str, float] = {}
    for b in buys:
        buy_total_by_tok[b["token_id"]] = buy_total_by_tok.get(b["token_id"], 0.0) + b["size"]
    meta = await resolve_sx_metadata([str(t.get("marketHash") or "") for t in snap["sx_trades"]], settings, http)
    sx_legs = [x for x in (parse_sx_trade(t, meta.get(str(t.get("marketHash") or ""))) for t in snap["sx_trades"]) if x]

    exec_by_order: dict[str, tuple[str, str]] = {}
    if db.exists():
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                for tid, oh, mk in conn.execute(
                    "SELECT trade_id, sx_order_hash, match_key FROM executions WHERE mode='LIVE' AND sx_order_hash != ''"
                ):
                    exec_by_order[str(oh)] = (str(tid), str(mk).split(":", 1)[0])
        except Exception:
            pass

    used_buys: set[int] = set()

    used_sells: set[int] = set()

    def _unwind_sell(b: dict[str, Any]) -> dict[str, Any] | None:
        for j, sl in enumerate(sells):
            if j in used_sells or sl["token_id"] != b["token_id"]:
                continue
            if 0 <= sl["ts"] - b["ts"] <= 600 and abs(sl["size"] - b["size"]) <= 0.05 * b["size"]:
                used_sells.add(j)
                return sl
        return None

    def _poly_leg_pnl(b: dict[str, Any]) -> tuple[float | None, bool]:
        if b.get("_unwound") is not None:
            return round(b["_unwound"]["usd"] - b["usd"], 4), True
        pos = pos_by_token.get(b["token_id"])
        if pos is None:
            return None, False
        resolved = pos["status"] in {"REDEEMABLE", "CLOSED"}
        share = b["size"] / max(1e-9, buy_total_by_tok.get(b["token_id"], b["size"]))
        if resolved:
            return round(pos["total_pnl"] * share, 4), True
        sold = sum(s["usd"] for s in sells if s["token_id"] == b["token_id"] and abs(s["ts"] - b["ts"]) < 3600)
        if sold > 0 and pos["current_size"] <= 0:
            return round(sold * share - b["usd"], 4), True
        return None, False

    for b in buys:
        sl = _unwind_sell(b)
        b["_unwound"] = sl
        if sl is not None:
            buy_total_by_tok[b["token_id"]] = max(1e-9, buy_total_by_tok.get(b["token_id"], 0.0) - b["size"])

    rows = 0
    for s in sx_legs:
        exec_hit = next((exec_by_order[o] for o in s["order_ids"] if o in exec_by_order), None)
        tok = exec_hit[1] if exec_hit else ""
        best = None
        for i, b in enumerate(buys):
            if i in used_buys or abs(b["ts"] - s["bet_ts"]) > 1200:
                continue
            if (tok and b["token_id"] == tok) or (not tok and _event_matches((s["team_one"], s["team_two"]), b["title"])):
                if best is None or abs(b["ts"] - s["bet_ts"]) < abs(buys[best]["ts"] - s["bet_ts"]):
                    best = i
        b = buys[best] if best is not None else None
        if best is not None:
            used_buys.add(best)
        poly_pnl, poly_resolved = _poly_leg_pnl(b) if b else (None, False)
        p_scope = _norm_scope(_poly_scope(b["title"], s["sport"])) if b else ""
        s_scope = _norm_scope(s["period_scope"])
        error = ""
        if b is None:
            settlement = "UNHEDGED_FAILED"
            error = "Single-leg SX Bet position (no Polymarket hedge found)"
        elif not legs_same_proposition(s, b["title"]):
            settlement = "UNHEDGED_FAILED"
            error = f"MISMATCHED LEGS: SX '{s['outcome']}' vs Polymarket '{b['title']}' (not a hedge)"
        elif p_scope != s_scope:
            settlement = "UNHEDGED_FAILED"
            error = f"SCOPE MISMATCH: Polymarket {p_scope} vs SX Bet {s_scope} (not a true hedge)"
        else:
            settlement = "HEDGED_SETTLED" if (s["settled"] and poly_resolved) else "HEDGED_OPEN"
        pnl_parts = [s["realized_pnl"]] + ([poly_pnl] if b else [])
        realized = round(sum(x for x in pnl_parts if x is not None), 4) if all(x is not None for x in pnl_parts) else None
        poly_payout = b["size"] if b else 0.0
        total = s["stake_usd"] + (b["usd"] if b else 0.0)
        guaranteed = round(min(poly_payout, s["potential_payout_usd"]) - total, 4) if settlement.startswith("HEDGED") else None
        tid = exec_hit[0] if exec_hit else f"bf_sx_{s['trade_id'][2:14]}"
        row = {
            "trade_id": tid, "timestamp_utc": _ts_to_iso(s["bet_ts"]), "ts": s["bet_ts"], "mode": "LIVE",
            "source": "venue_backfill", "match_key": "", "sport": s["sport"], "league": s["league"],
            "event_title": s["match_title"], "market_family": s["market_label"], "period_scope": s_scope,
            "line_value": s["line"],
            "leg1_venue": "sxbet", "leg1_selection_name": s["outcome"], "leg1_price_or_odds": s["avg_odds"],
            "leg1_stake_usd": s["stake_usd"], "leg1_expected_payout_usd": s["potential_payout_usd"],
            "leg1_order_id": (s["order_ids"] or [s["trade_id"]])[0], "leg1_fill_status": "FILLED",
            "leg2_venue": "polymarket" if b else "", "leg2_selection_name": (b["outcome"] if b else ""),
            "leg2_price_or_odds": (b["price"] if b else 0.0), "leg2_stake_usd": (round(b["usd"], 4) if b else 0.0),
            "leg2_expected_payout_usd": (round(b["size"], 4) if b else 0.0), "leg2_order_id": (b["tx"] if b else ""),
            "leg2_fill_status": "FILLED" if b else "NOT_FOUND",
            "total_risked_usd": round(total, 4), "guaranteed_profit_usd": guaranteed, "realized_pnl_usd": realized,
            "settlement_status": settlement, "exec_status": "VENUE_BACKFILL", "error_reason": error,
        }
        if b and (p_scope != s_scope or error.startswith("MISMATCHED")):
            row["event_title"] = f"{s['match_title']} (Poly: {b['title']})"
        upsert_trade_history(db, row)
        rows += 1

    for i, b in enumerate(buys):
        if i in used_buys:
            continue
        pnl, _res = _poly_leg_pnl(b)
        sport = _canonical_sport(b["slug"], b["title"])
        upsert_trade_history(db, {
            "trade_id": f"bf_poly_{(b['tx'] or str(int(b['ts'])))[2:14]}", "timestamp_utc": _ts_to_iso(b["ts"]),
            "ts": b["ts"], "mode": "LIVE", "source": "venue_backfill", "sport": sport, "event_title": b["title"],
            "period_scope": _norm_scope(_poly_scope(b["title"], sport)), "line_value": None,
            "leg1_venue": "polymarket", "leg1_selection_name": b["outcome"], "leg1_price_or_odds": b["price"],
            "leg1_stake_usd": round(b["usd"], 4), "leg1_expected_payout_usd": round(b["size"], 4),
            "leg1_order_id": b["tx"], "leg1_fill_status": "FILLED",
            "leg2_venue": "", "leg2_fill_status": "NOT_FOUND",
            "total_risked_usd": round(b["usd"], 4), "guaranteed_profit_usd": None, "realized_pnl_usd": pnl,
            "settlement_status": "UNHEDGED_FAILED", "exec_status": "VENUE_BACKFILL",
            "error_reason": (
                f"Bailout: bought {b['size']:.2f} sh @ {b['price']:.3f}, sold @ {b['_unwound']['price']:.3f} (no SX Bet leg)"
                if b.get("_unwound") is not None
                else "Single-leg Polymarket position (no SX Bet hedge found)"
            ),
        })
        rows += 1
    return {"rows": rows, "errors": snap["errors"], "sx_legs": len(sx_legs), "poly_buys": len(buys)}
