"""24-Hour Go/No-Go Analyzer for logged Polymarket x SX Bet arbitrage windows."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
import statistics
from typing import Any

import orjson

from config import Settings, get_settings


@dataclass(slots=True)
class ArbSummaryReport:
    """Aggregated statistics across matched pairs and logged arbitrage windows."""

    active_matched_pairs: int
    total_logged_windows: int
    net_positive_windows: int
    windows_ge_500ms: int
    windows_200_to_500ms: int
    windows_lt_200ms: int
    duration_min_ms: float | None
    duration_median_ms: float | None
    duration_p95_ms: float | None
    duration_max_ms: float | None
    peak_net_roi_pct: float | None
    avg_net_roi_pct: float | None
    liq_min_usd: float | None
    liq_median_usd: float | None
    liq_max_usd: float | None
    breakdown_by_sport_type: list[dict[str, Any]]


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(pct * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _load_matched_pair_metadata(settings: Settings) -> tuple[int, dict[str, dict[str, Any]]]:
    """Return ``(active_pair_count, {match_key: metadata})`` from matched_pairs.json / SQLite."""
    meta: dict[str, dict[str, Any]] = {}
    json_path = settings.matched_pairs_json_path
    if json_path.exists():
        try:
            raw = orjson.loads(json_path.read_bytes())
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("match_key"):
                        meta[str(item["match_key"])] = item
        except Exception:
            pass

    if not meta and settings.sqlite_db_path.exists():
        try:
            with sqlite3.connect(settings.sqlite_db_path) as con:
                for (payload_json,) in con.execute("SELECT payload_json FROM matched_pairs"):
                    item = orjson.loads(payload_json)
                    if isinstance(item, dict) and item.get("match_key"):
                        meta[str(item["match_key"])] = item
        except Exception:
            pass

    return len(meta), meta


def _load_arb_rows(settings: Settings) -> list[dict[str, Any]]:
    """Load arb window rows preferring SQLite ``arb_events`` and falling back to ``logs/arbs.csv``."""
    rows: list[dict[str, Any]] = []
    if settings.sqlite_db_path.exists():
        try:
            with sqlite3.connect(settings.sqlite_db_path) as con:
                con.row_factory = sqlite3.Row
                cols = {r[1] for r in con.execute("PRAGMA table_info(arb_events)")}
                if cols:
                    for r in con.execute("SELECT * FROM arb_events"):
                        rows.append(dict(r))
        except Exception:
            pass

    if not rows and settings.arbs_csv_path.exists():
        try:
            with settings.arbs_csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for r in reader:
                    rows.append({
                        "match_key": r.get("match_key", ""),
                        "sport": r.get("sport", "unknown"),
                        "event_title": r.get("event_title", ""),
                        "duration_ms": float(r.get("duration_ms") or 0.0),
                        "peak_net_roi": float(r.get("peak_net_roi") or 0.0),
                        "peak_net_margin": float(r.get("peak_net_margin") or 0.0),
                        "max_exec_usd": float(r.get("max_exec_usd") or 0.0),
                    })
        except Exception:
            pass

    return rows


def generate_report(settings: Settings) -> ArbSummaryReport:
    """Compute Go/No-Go lifespan, ROI, liquidity, and breakdown statistics."""
    active_count, pair_meta = _load_matched_pair_metadata(settings)
    rows = _load_arb_rows(settings)

    max_margin = settings.max_net_margin if settings.max_net_margin > 0.0 else 1.0
    net_pos_rows = [
        r
        for r in rows
        if settings.min_net_margin < float(r.get("peak_net_margin") or 0.0) <= (max_margin + 1e-9)
    ]

    durations = sorted(float(r.get("duration_ms") or 0.0) for r in net_pos_rows)
    rois_pct = [float(r.get("peak_net_roi") or 0.0) * 100.0 for r in net_pos_rows]
    liqs = [float(r.get("max_exec_usd") or 0.0) for r in net_pos_rows]

    ge_500 = sum(1 for d in durations if d >= 500.0)
    mid_200_500 = sum(1 for d in durations if 200.0 <= d < 500.0)
    lt_200 = sum(1 for d in durations if d < 200.0)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in net_pos_rows:
        mk = str(r.get("match_key") or "")
        sport = str(r.get("sport") or pair_meta.get(mk, {}).get("sport") or "unknown")
        sx_type = pair_meta.get(mk, {}).get("sx_market_type")
        type_label = f"sx_type={sx_type}" if sx_type is not None else "sx_type=unknown"
        grouped[(sport, type_label)].append(r)

    breakdown: list[dict[str, Any]] = []
    for (sport, type_label), items in sorted(grouped.items()):
        d_list = [float(i.get("duration_ms") or 0.0) for i in items]
        r_list = [float(i.get("peak_net_roi") or 0.0) * 100.0 for i in items]
        l_list = [float(i.get("max_exec_usd") or 0.0) for i in items]
        breakdown.append({
            "sport": sport,
            "market_type": type_label,
            "windows": len(items),
            "ge_500ms": sum(1 for d in d_list if d >= 500.0),
            "median_duration_ms": statistics.median(d_list),
            "peak_roi_pct": max(r_list),
            "median_liq_usd": statistics.median(l_list),
        })

    return ArbSummaryReport(
        active_matched_pairs=active_count,
        total_logged_windows=len(rows),
        net_positive_windows=len(net_pos_rows),
        windows_ge_500ms=ge_500,
        windows_200_to_500ms=mid_200_500,
        windows_lt_200ms=lt_200,
        duration_min_ms=min(durations) if durations else None,
        duration_median_ms=statistics.median(durations) if durations else None,
        duration_p95_ms=_percentile(durations, 0.95),
        duration_max_ms=max(durations) if durations else None,
        peak_net_roi_pct=max(rois_pct) if rois_pct else None,
        avg_net_roi_pct=statistics.mean(rois_pct) if rois_pct else None,
        liq_min_usd=min(liqs) if liqs else None,
        liq_median_usd=statistics.median(liqs) if liqs else None,
        liq_max_usd=max(liqs) if liqs else None,
        breakdown_by_sport_type=breakdown,
    )


def format_report(rep: ArbSummaryReport, min_net_margin: float) -> str:
    """Format an ArbSummaryReport as a readable terminal dashboard."""
    def _fmt(val: float | None, suffix: str = "", prefix: str = "") -> str:
        return "N/A" if val is None else f"{prefix}{val:.2f}{suffix}"

    lines = [
        "",
        "=== 24-Hour Arbitrage Go/No-Go Report ===",
        f"Active Verified Pairs (matched_pairs.json): {rep.active_matched_pairs}",
        f"Total Logged Windows:                       {rep.total_logged_windows}",
        f"Net-Positive Windows (> {min_net_margin*100:.2f}% margin):   {rep.net_positive_windows}",
        "",
        "--- Lifespan Distribution (Execution Feasibility) ---",
        f"  >= 500ms (EU VPS executable): {rep.windows_ge_500ms}",
        f"  200ms - 499ms (borderline):   {rep.windows_200_to_500ms}",
        f"  < 200ms (too fast for retail):{rep.windows_lt_200ms}",
        f"  Duration ms (min / med / p95 / max): "
        f"{_fmt(rep.duration_min_ms)} / {_fmt(rep.duration_median_ms)} / "
        f"{_fmt(rep.duration_p95_ms)} / {_fmt(rep.duration_max_ms)}",
        "",
        "--- Edge & Liquidity ---",
        f"  Peak Net ROI %:  {_fmt(rep.peak_net_roi_pct, '%')}",
        f"  Avg Net ROI %:   {_fmt(rep.avg_net_roi_pct, '%')}",
        f"  Executable USD (min / med / max): "
        f"{_fmt(rep.liq_min_usd, prefix='$')} / {_fmt(rep.liq_median_usd, prefix='$')} / {_fmt(rep.liq_max_usd, prefix='$')}",
        "",
        "--- Breakdown by Sport & Market Type ---",
    ]
    if not rep.breakdown_by_sport_type:
        lines.append("  (no net-positive arbitrage windows recorded yet)")
    else:
        lines.append(
            f"  {'Sport':<14} {'Market Type':<16} {'Win':>5} {'>=500ms':>8} {'Med ms':>10} {'Peak ROI':>9} {'Med Liq':>10}"
        )
        for row in rep.breakdown_by_sport_type:
            lines.append(
                f"  {row['sport']:<14} {row['market_type']:<16} {row['windows']:>5} "
                f"{row['ge_500ms']:>8} {row['median_duration_ms']:>10.1f} "
                f"{row['peak_roi_pct']:>8.2f}% ${row['median_liq_usd']:>9.2f}"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze logged 2-way arbitrage windows (Go/No-Go report).")
    parser.add_argument("--csv", type=Path, default=None, help="Override path to arbs.csv")
    parser.add_argument("--db", type=Path, default=None, help="Override path to arb_scanner.db")
    args = parser.parse_args()

    settings = get_settings()
    if args.csv is not None:
        settings = settings.model_copy(update={"arbs_csv_path": args.csv})
    if args.db is not None:
        settings = settings.model_copy(update={"sqlite_db_path": args.db})

    rep = generate_report(settings)
    print(format_report(rep, settings.min_net_margin))


if __name__ == "__main__":
    main()
