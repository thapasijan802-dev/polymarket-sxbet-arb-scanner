"""Plain-text summary of the paper copy-trader run (read-only). Usage: python copy_report.py [db_path] [hours]"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from copypaper import copy_payload


def main() -> None:
    db = sys.argv[1] if len(sys.argv) > 1 else os.getenv("COPY_DB_PATH", "data/copytrader.db")
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 24.0
    d = copy_payload(db, hours)
    if not d.get("enabled"):
        print("no data")
        return
    S, C, B = d["summary"], d["summary"].get("COPY", {}), d["summary"].get("BASELINE", {})
    print(f"== copy-trader paper report ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, window {hours:.0f}h)")
    print("wallets:", d["wallet_counts"], "| API errors:", d["health"].get("api_errors"), "| RSS MB:", d["health"].get("rss_mb"))
    print("COPY    :", {k: C.get(k) for k in ("trades", "open", "closed", "win_rate", "realized_pnl", "unrealized_pnl", "total_pnl", "avg_slippage", "avg_latency_s", "fees_usd", "deployed_usd")})
    print("BASELINE:", {k: B.get(k) for k in ("trades", "open", "closed", "win_rate", "realized_pnl", "unrealized_pnl", "total_pnl")})
    if C.get("total_pnl") is not None and B.get("total_pnl") is not None:
        print(f"EDGE vs baseline: {C['total_pnl'] - B['total_pnl']:+.2f} USD")
    print("skips:", d["skips"])
    g = d.get("gate", {})
    print(f"GO-LIVE GATE: {'READY' if g.get('ready') else 'NOT READY'}")
    for x in g.get("checks", []):
        print(f"  [{'x' if x['ok'] else ' '}] {x['name']}: {x['detail']}")
    print("tracked wallets:")
    for w in d["wallets"]:
        if w["status"] == "tracked":
            print(f"  {w['name'] or w['wallet'][:10]:<20} {w['wallet']} copies={w.get('copies', 0)} realized={w.get('realized')}")
    print("top reject reasons:", d["reject_reasons"][:6])


if __name__ == "__main__":
    main()
