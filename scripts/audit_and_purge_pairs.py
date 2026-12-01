"""Audit SQLite ``matched_pairs`` against strict Layers 1-3 equivalence & polarity rules and purge unsafe pairs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sqlite3
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Settings, get_settings
from matcher import (
    SX_TYPE_ALLOWLIST,
    _attach_polarity_labels,
    infer_market_family,
    validate_matched_pair_fast,
    verify_outcome_polarity,
    verify_settlement_parity,
)
from models import MatchedPair


def _classify_purge_reason(reason: str) -> str:
    low = reason.lower()
    if "line_value mismatch" in low or "unknown_line" in low or "half line" in low or "quarter" in low:
        return "line_value_mismatch_or_unknown_line"
    if "settlement parity" in low or "not allowlisted" in low or "unknown polymarket" in low:
        return "settlement_parity_or_unknown_type"
    if "player prop" in low:
        return "disabled_player_prop"
    if "spreads are disabled" in low:
        return "disabled_spread"
    if "subgroup" in low or "women" in low or "u21" in low or "reserve" in low:
        return "squad_qualifier_mismatch"
    if "kickoff" in low or "timestamp" in low or "date" in low:
        return "date_delta_or_missing_kickoff"
    if "team total" in low or "market_type" in low or "stat_type" in low or "period_scope" in low or "settlement scope" in low or "line" in low:
        return "market_family_period_or_line_mismatch"
    if "polarity" in low or "complement" in low or "non-opposing" in low or "double-chance" in low or "draw" in low:
        return "outcome_polarity_failure"
    if "team" in low or "sport" in low:
        return "participant_or_sport_mismatch"
    return f"other:{reason[:48]}"


def audit_and_purge_sqlite(
    db_path: Path,
    *,
    allow_player_props: bool = False,
    allow_spreads: bool = False,
    dry_run: bool = False,
    reset_rejected_decisions: bool = False,
) -> dict[str, object]:
    """Audit all SQLite ``matched_pairs`` rows, quarantine/delete invalid ones, and return summary."""
    if not db_path.exists():
        return {"before": 0, "after": 0, "purged": 0, "by_reason": {}, "sample": [], "by_sport_family": {}, "rejected_decisions_reset": 0}

    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS quarantined_pairs (
            match_key TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            quarantined_at_ts REAL NOT NULL
        )
        """
    )
    rows = con.execute("SELECT match_key, payload_json FROM matched_pairs ORDER BY kickoff_ts ASC").fetchall()
    before_count = len(rows)
    now_ts = time.time()

    surviving: list[MatchedPair] = []
    reset_count = 0
    purged_keys: list[tuple[str, str, str, str]] = []
    by_reason: Counter[str] = Counter()

    for mk, raw_json in rows:
        try:
            pair = MatchedPair.model_validate_json(raw_json)
        except Exception as exc:
            bucket = "corrupt_json"
            by_reason[bucket] += 1
            purged_keys.append((str(mk), "AUDIT_PURGED", str(exc), str(raw_json)))
            continue

        if pair.kickoff_ts <= 0:
            bucket = "date_delta_or_missing_kickoff"
            by_reason[bucket] += 1
            purged_keys.append((pair.match_key, "AUDIT_PURGED", "Missing kickoff_ts", raw_json))
            continue

        pair = _attach_polarity_labels(pair)
        ok_fast, reason = validate_matched_pair_fast(
            pair,
            allow_player_props=allow_player_props,
            allow_spreads=allow_spreads,
        )
        if ok_fast:
            ok_par, par_reason, _ = verify_settlement_parity(pair)
            if not ok_par:
                ok_fast, reason = False, f"Settlement parity reject: {par_reason}"
        if ok_fast:
            ok_pol, pol_reason = verify_outcome_polarity(pair, allow_spreads=allow_spreads)
            if not ok_pol:
                ok_fast = False
                reason = pol_reason

        if not ok_fast:
            bucket = _classify_purge_reason(reason)
            by_reason[bucket] += 1
            purged_keys.append((pair.match_key, "AUDIT_PURGED", reason, raw_json))
        else:
            surviving.append(pair)

    if not dry_run:
        for qmk, qst, qrsn, qpj in purged_keys:
            # Parity-only purges (legacy rows lacking allowlist stamps) are re-evaluable: the matcher
            # re-derives them under the stricter gate, so they must NOT be permanently quarantined.
            if _classify_purge_reason(qrsn) not in {"settlement_parity_or_unknown_type", "line_value_mismatch_or_unknown_line"}:
                con.execute(
                    """
                    INSERT OR REPLACE INTO quarantined_pairs (match_key, status, reason, payload_json, quarantined_at_ts)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (qmk, qst, qrsn, qpj, now_ts),
                )
            con.execute("DELETE FROM matched_pairs WHERE match_key = ?", (qmk,))
            try:
                qp = MatchedPair.model_validate_json(qpj)
                # Let the matcher re-evaluate this candidate with allowlist stamping on the next cycle
                con.execute(
                    "DELETE FROM candidate_decisions WHERE pair_id = ?",
                    (f"{qp.poly_market_id}:{qp.sx_market_hash}",),
                )
            except Exception:
                pass
        if reset_rejected_decisions:
            cur = con.execute("DELETE FROM candidate_decisions WHERE status = 'REJECTED'")
            reset_count = int(cur.rowcount or 0)
        # Refresh surviving JSON payloads so polarity labels are populated
        for p in surviving:
            con.execute(
                "UPDATE matched_pairs SET payload_json = ? WHERE match_key = ?",
                (p.model_dump_json(), p.match_key),
            )
        con.commit()
    con.close()

    json_fallback = db_path.parent / "matched_pairs.json"
    if not dry_run and json_fallback.exists():
        json_fallback.write_text(
            json.dumps([p.model_dump() for p in surviving], indent=2),
            encoding="utf-8",
        )

    sample = [
        {
            "sport": p.sport,
            "family": infer_market_family(p),
            "poly": f"{p.poly_question} -> [{p.poly_outcome}]",
            "sx": f"{p.sx_outcome_one} vs {p.sx_outcome_two} (t={p.sx_market_type}, line={p.sx_line}) -> [{p.sx_target_outcome_name}]",
        }
        for p in surviving[:20]
    ]
    by_sport_family: Counter[str] = Counter(f"{p.sport} / {p.market_family or infer_market_family(p)}" for p in surviving)
    return {
        "by_sport_family": dict(sorted(by_sport_family.items())),
        "rejected_decisions_reset": reset_count,
        "before": before_count,
        "after": len(surviving),
        "purged": len(purged_keys),
        "by_reason": dict(by_reason.most_common()),
        "sample": sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit & purge unsafe SQLite matched_pairs.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect without deleting rows.")
    parser.add_argument(
        "--reset-rejected-decisions",
        action="store_true",
        help="Delete cached REJECTED candidate decisions so newly allowlisted sports/markets are re-evaluated.",
    )
    parser.add_argument("--print-allowlist", action="store_true", help="Print the SX Bet type allowlist table.")
    args = parser.parse_args()

    settings: Settings = get_settings()
    res = audit_and_purge_sqlite(
        settings.sqlite_db_path,
        allow_player_props=settings.enable_player_props,
        allow_spreads=settings.enable_spreads,
        dry_run=args.dry_run,
        reset_rejected_decisions=args.reset_rejected_decisions,
    )
    print(f"DB: {settings.sqlite_db_path}")
    print(f"Total pairs BEFORE audit : {res['before']}")
    print(f"Verified SAFE surviving  : {res['after']}")
    print(f"Purged unsafe pairs      : {res['purged']}")
    print("Purged breakdown by failure reason:")
    for rsn, cnt in (res["by_reason"] or {}).items():
        print(f"  - {rsn}: {cnt}")
    print(f"Cached REJECTED decisions reset: {res['rejected_decisions_reset']}")
    print("Verified surviving pairs by sport / market_family:")
    for k, v in (res["by_sport_family"] or {}).items():
        print(f"  - {k}: {v}")
    if args.print_allowlist:
        print("\nSX Bet type allowlist (sport: type -> family / scope / rule [provenance]):")
        for sport_key in sorted(SX_TYPE_ALLOWLIST):
            for t_id, (fam, scope, rule, prov) in sorted(SX_TYPE_ALLOWLIST[sport_key].items()):
                print(f"  {sport_key:18s} {t_id:>6d} -> {fam} / {scope} / {rule} [{prov}]")
    print("\n20-Pair Side-by-Side Verification Sample (Surviving):")
    for idx, item in enumerate(res["sample"], start=1):
        print(f"  [{idx:02d}] ({item['sport']} / {item['family']})")
        print(f"       Poly: {item['poly']}")
        print(f"       SX  : {item['sx']}")


if __name__ == "__main__":
    main()
