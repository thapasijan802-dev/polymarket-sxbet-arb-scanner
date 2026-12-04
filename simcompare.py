"""Dry-run Taker-Taker vs Maker-Taker comparison on live-synced Poly<->SX quotes (simulation only, never orders).

Fee models (no inflation):
- Polymarket sports taker: ``fee = rate * p * (1 - p)`` per share (rate = token fee rate, default 0.05); maker: 0.
- SX Bet taker: 1% commission on winning net profit; maker: 0%.

Maker-Taker is an OPTIMISTIC upper bound: it assumes the resting maker order fills at today's touch price, which
ignores queue position and adverse selection. Rows are labelled so the two modes can be compared honestly.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any

from dbutil import write_many

logger = logging.getLogger(__name__)

MODES = ("TAKER_TAKER", "MAKER_POLY_TAKER_SX", "MAKER_SX_TAKER_POLY")
DEDUP_SEC = 2 * 3600.0


def leg_costs(p_poly: float, o_sx: float, poly_fee_rate: float, sx_fee: float) -> dict[str, tuple[float, float]]:
    """``mode -> (c_poly, c_sx)`` cost per $1 payout for each leg."""
    c_poly_taker = p_poly + poly_fee_rate * p_poly * (1.0 - p_poly)
    c_sx_taker = 1.0 / (1.0 + (1.0 - sx_fee) * (o_sx - 1.0))
    return {
        "TAKER_TAKER": (c_poly_taker, c_sx_taker),
        "MAKER_POLY_TAKER_SX": (p_poly, c_sx_taker),
        "MAKER_SX_TAKER_POLY": (c_poly_taker, 1.0 / o_sx),
    }


def size_payout(c_poly: float, c_sx: float, poly_depth_payout: float, sx_depth_payout: float, *, min_leg: float, max_total: float) -> float:
    """Largest equal payout P satisfying depth, the paper total cap, and each leg >= ``min_leg`` USD (0 if infeasible)."""
    eff = c_poly + c_sx
    p_max = min(poly_depth_payout, sx_depth_payout, max_total / eff)
    p_min = max(min_leg / c_poly, min_leg / c_sx)
    return p_max if p_max >= p_min else 0.0


class MakerTakerSim:
    def __init__(self, settings: Any, scanner: Any) -> None:
        self.settings = settings
        self.scanner = scanner
        self.db_path = str(settings.sqlite_db_path)
        self._last: dict[tuple[str, str], float] = {}
        self.last_stats: dict[str, Any] = {}
        self._ensure_table()

    def _ensure_table(self) -> None:
        from dbutil import write_conn

        try:
            with write_conn(self.db_path) as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS sim_compare (ts REAL, match_key TEXT, sport TEXT, event_title TEXT, mode TEXT, "
                    "net_margin_pct REAL, stake_usd REAL, profit_usd REAL, p_poly REAL, o_sx REAL, note TEXT)"
                )
                c.execute("CREATE INDEX IF NOT EXISTS ix_sim_compare_ts ON sim_compare(ts)")
        except sqlite3.Error as exc:
            logger.warning("sim_compare init failed: %s", exc)

    def run_once(self, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        s = self.settings
        min_net, max_net = float(s.min_net_margin), float(s.max_net_margin)
        min_leg, max_total = float(s.dry_run_min_stake_usd), 2.0 * float(s.dry_run_max_stake_usd)
        hb, skew_lim = float(s.heartbeat_timeout_sec), float(s.stale_tick_max_diff_sec)
        rows: list[tuple[Any, ...]] = []
        evaluated = 0
        qual = {m: 0 for m in MODES}
        for mk, e in list(self.scanner.LIVE_BOOK.items()):
            pair = self.scanner._pairs.get(mk)
            if pair is None or pair.sport in s.blocked_sports:
                continue
            p, o = float(e.get("poly_ask") or 0.0), float(e.get("sx_odds") or 0.0)
            pt, st = float(e.get("poly_ts") or 0.0), float(e.get("sx_ts") or 0.0)
            if not (0.0 < p < 1.0 and o > 1.0) or now - pt > hb or now - st > hb or abs(pt - st) > skew_lim:
                continue
            evaluated += 1
            rate = self.scanner.poly_client.get_token_fee_rate(pair.poly_token_id, s.poly_fee_rate)
            poly_depth = float(e.get("poly_size") or 0.0)  # shares == payout units
            sx_depth = float(e.get("sx_size") or 0.0) * o  # taker stake USD -> payout
            for mode, (cp, cs) in leg_costs(p, o, rate, s.sx_win_fee).items():
                net = 1.0 - (cp + cs)
                if not (min_net <= net <= max_net):
                    continue
                qual[mode] += 1
                if now - self._last.get((mk, mode), 0.0) < DEDUP_SEC:
                    continue
                payout = size_payout(cp, cs, poly_depth, sx_depth, min_leg=min_leg, max_total=max_total)
                if payout <= 0.0:
                    note = "SKIP_SIZE_INFEASIBLE (min legs vs paper cap/depth)"
                    stake = profit = 0.0
                else:
                    stake = payout * (cp + cs)
                    profit = payout * net
                    note = "simulated" if mode == "TAKER_TAKER" else "simulated (optimistic: maker filled at touch)"
                self._last[(mk, mode)] = now
                rows.append((now, mk, pair.sport, pair.event_title, mode, round(net * 100, 4), round(stake, 4), round(profit, 5), p, o, note))
        if rows:
            write_many(self.db_path, "INSERT INTO sim_compare VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        for k in [k for k, t in self._last.items() if now - t > DEDUP_SEC]:
            self._last.pop(k, None)
        self.last_stats = {"ts": now, "synced_evaluated": evaluated, "qualifying_now": qual, "new_rows": len(rows)}
        return self.last_stats


def summary(db_path: Any, since: float) -> dict[str, Any]:
    out: dict[str, Any] = {m: {"opportunities": 0, "filled": 0, "skipped_size": 0, "stake_usd": 0.0, "pnl_usd": 0.0} for m in MODES}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0) as c:
            for mode, n, filled, stake, pnl in c.execute(
                "SELECT mode, COUNT(*), SUM(stake_usd > 0), COALESCE(SUM(stake_usd),0), COALESCE(SUM(profit_usd),0) "
                "FROM sim_compare WHERE ts >= ? GROUP BY mode",
                (since,),
            ):
                out[mode] = {
                    "opportunities": int(n or 0),
                    "filled": int(filled or 0),
                    "skipped_size": int((n or 0) - (filled or 0)),
                    "stake_usd": round(float(stake), 2),
                    "pnl_usd": round(float(pnl), 4),
                }
    except sqlite3.Error:
        pass
    return out
