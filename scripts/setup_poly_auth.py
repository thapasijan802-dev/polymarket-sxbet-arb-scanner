"""L1/L2 Polymarket API credential derivation, balance check, and geoblock verifier."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BASE_DIR, get_settings
from venues.polymarket import configure_clob_http_proxy

try:
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams
except ImportError:  # pragma: no cover - fallback for older py-clob-client
    from py_clob_client.client import ClobClient  # type: ignore[no-redef]
    from py_clob_client.clob_types import AssetType, BalanceAllowanceParams  # type: ignore[no-redef]


def _upsert_env_vars(env_path: Path, updates: dict[str, str]) -> None:
    """Safely insert or update KEY=VALUE entries in ``.env`` without dropping comments."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    remaining = dict(updates)
    out: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                out.append(f"{key}={remaining.pop(key)}")
                continue
        out.append(line)

    for key, val in remaining.items():
        out.append(f"{key}={val}")

    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _mask(secret: str) -> str:
    if not secret:
        return "(empty)"
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


def fetch_sx_usdc_balance(api_url: str, sx_api_key: str) -> tuple[float | None, str]:
    """Return ``(spendable_usdc, wallet_address)`` from SX Bet V3 ``/user/balance-v3``."""
    if not sx_api_key:
        return None, ""
    with httpx.Client(http2=True, timeout=10.0) as client:
        resp = client.get(f"{api_url.rstrip('/')}/user/balance-v3", headers={"x-sx-api-key": sx_api_key})
        resp.raise_for_status()
        body = resp.json()
    balances = (body.get("data") or {}).get("balances") or []
    total_usdc = 0.0
    wallet = ""
    for item in balances:
        if not isinstance(item, dict):
            continue
        wallet = str(item.get("wallet") or item.get("userAddress") or wallet)
        avail = float(item.get("availableAmount") or 0) / 1e6
        pending = float(item.get("pendingAvailableAmount") or 0) / 1e6
        total_usdc += max(0.0, avail + pending)
    return total_usdc, wallet


def main() -> int:
    settings = get_settings()
    env_path = BASE_DIR / ".env"

    if not settings.poly_private_key:
        print("ERROR: POLY_PRIVATE_KEY is missing in .env", file=sys.stderr)
        return 1

    configure_clob_http_proxy(settings.poly_proxy_url)
    proxy_label = settings.poly_proxy_url.split("@")[-1] if settings.poly_proxy_url else "direct"
    funder = settings.poly_funder_address or None
    client = ClobClient(
        host=settings.poly_clob_api_url,
        chain_id=137,
        key=settings.poly_private_key,
        signature_type=settings.poly_signature_type,
        funder=funder,
    )
    eoa_addr = client.get_address()
    print(
        f"Polymarket Signer EOA: {eoa_addr} | signature_type={settings.poly_signature_type} | "
        f"funder={funder or '(auto/none)'} | poly_proxy={proxy_label}"
    )

    try:
        creds = client.create_or_derive_api_key()
        client.set_api_creds(creds)
        _upsert_env_vars(
            env_path,
            {
                "POLY_API_KEY": str(creds.api_key),
                "POLY_API_SECRET": str(creds.api_secret),
                "POLY_API_PASSPHRASE": str(creds.api_passphrase),
            },
        )
        print(
            "Polymarket L2 credentials derived and saved to .env "
            f"(POLY_API_KEY={_mask(str(creds.api_key))}, secret/passphrase saved masked)."
        )
    except Exception as exc:
        print(f"ERROR: Failed to derive Polymarket L2 API key: {exc}", file=sys.stderr)
        return 1

    # Check Polymarket USDC collateral balance
    try:
        bal_resp: Any = client.get_balance_allowance(
            BalanceAllowanceParams(
                asset_type=AssetType.COLLATERAL,
                signature_type=settings.poly_signature_type,
            )
        )
        raw_bal = float((bal_resp or {}).get("balance") or 0)
        poly_usdc = raw_bal / 1e6 if raw_bal > 100 else raw_bal
        print(
            f"Polymarket USDC Balance: ${poly_usdc:.4f} | "
            f"allowance_count={len(bal_resp.get('allowances') or {}) if isinstance(bal_resp, dict) else 'N/A'}"
        )
    except Exception as exc:
        print(f"Polymarket USDC Balance: unavailable ({exc})")

    # Test authenticated CLOB read / order-check & close-only endpoints against clob.polymarket.com
    try:
        closed_only = client.get_closed_only_mode()
        open_orders = client.get_open_orders()
        api_keys = client.get_api_keys()
        print(
            "Polymarket CLOB L2 Auth Check: PASSED | "
            f"closed_only={closed_only} | open_orders={len(open_orders) if isinstance(open_orders, list) else open_orders} | "
            f"api_keys_count={len(api_keys.get('apiKeys', api_keys)) if isinstance(api_keys, dict) else len(api_keys) if isinstance(api_keys, list) else 'ok'}"
        )
    except Exception as exc:
        print(f"Polymarket CLOB L2 Auth Check: FAILED ({exc})")

    # Check SX Bet USDC balance & signing key readiness
    try:
        sx_usdc, sx_wallet = fetch_sx_usdc_balance(settings.sx_api_url, settings.sx_api_key)
        sx_sig_status = "PRESENT" if settings.sx_private_key else "MISSING (required for live SX order signing)"
        if sx_usdc is None:
            print(f"SX Bet USDC Balance: skipped (SX_API_KEY not set) | SX_PRIVATE_KEY={sx_sig_status}")
        else:
            print(
                f"SX Bet USDC Balance: ${sx_usdc:.4f} (proxy={sx_wallet or 'N/A'}, "
                f"safe={settings.sx_safe_address or 'N/A'}) | SX_PRIVATE_KEY={sx_sig_status}"
            )
    except Exception as exc:
        print(f"SX Bet USDC Balance: unavailable ({exc})")

    # Check live Polymarket geoblock status via split-routed proxy
    try:
        with httpx.Client(proxy=settings.poly_proxy_url or None, timeout=12.0) as http:
            geo = http.get(settings.poly_geoblock_url).json()
        print(
            f"Polymarket Geoblock ({proxy_label}): blocked={geo.get('blocked')} | "
            f"country={geo.get('country')} | region={geo.get('region')} | ip={geo.get('ip')}"
        )
    except Exception as exc:
        print(f"Polymarket Geoblock: check failed ({exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
