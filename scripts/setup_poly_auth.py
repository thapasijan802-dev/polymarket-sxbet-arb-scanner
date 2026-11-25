"""L1/L2 Polymarket API credential derivation, balance check, and geoblock verifier."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BASE_DIR, get_settings
from venues.polymarket import (
    configure_clob_http_proxy,
    fetch_clob_collateral_balance,
    fetch_pusd_onchain_balance,
    resolve_poly_proxy_wallet,
)

try:
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams, OrderArgs
    from py_clob_client_v2.order_builder.constants import BUY
except ImportError:  # pragma: no cover - fallback for older py-clob-client
    from py_clob_client.client import ClobClient  # type: ignore[no-redef]
    from py_clob_client.clob_types import AssetType, BalanceAllowanceParams, OrderArgs  # type: ignore[no-redef]
    from py_clob_client.order_builder.constants import BUY  # type: ignore[no-redef]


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

    # Check Polymarket collateral balance (calls update_balance_allowance + pUSD RPC fallback)
    gamma_proxy = resolve_poly_proxy_wallet(
        eoa_addr,
        gamma_url=settings.poly_gamma_api_url,
        proxy_url=settings.poly_proxy_url,
    )
    try:
        col_info = fetch_clob_collateral_balance(
            client,
            signature_type=settings.poly_signature_type,
            funder_address=settings.poly_funder_address,
            refresh_allowance=True,
        )
        print(
            f"Polymarket Collateral ({funder or eoa_addr}, sig_type={settings.poly_signature_type}): "
            f"${col_info['balance_usd']:.6f} | clob=${col_info['clob_balance_usd']:.6f} | "
            f"source={col_info['source']} | allowances={col_info['allowances_count']}"
        )
    except Exception as exc:
        print(f"Polymarket Collateral Balance: unavailable ({exc})")

    # Explicit Polygon pUSD (0xC011...) RPC checks on configured funder and Gamma proxyWallet
    pusd_configured = fetch_pusd_onchain_balance(settings.poly_funder_address) if settings.poly_funder_address else None
    pusd_gamma = (
        fetch_pusd_onchain_balance(gamma_proxy)
        if gamma_proxy and gamma_proxy.lower() != settings.poly_funder_address.lower()
        else None
    )
    print(
        f"Polygon pUSD Balance (configured={settings.poly_funder_address or 'N/A'}): "
        f"${pusd_configured:.6f}" if pusd_configured is not None else "Polygon pUSD Balance: unavailable"
    )
    if gamma_proxy:
        proxy_bal = pusd_gamma if pusd_gamma is not None else pusd_configured
        print(
            f"Gamma Linked proxyWallet ({gamma_proxy}): "
            f"pUSD=${proxy_bal:.6f}" if proxy_bal is not None else f"Gamma Linked proxyWallet ({gamma_proxy}): pUSD=N/A"
        )

    # Dry-run create_order check comparing signature_type=1 vs signature_type=3
    try:
        with httpx.Client(proxy=settings.poly_proxy_url or None, timeout=10.0) as http:
            mk = http.get(f"{settings.poly_clob_api_url}/sampling-markets").json()
        sample_tok = str(mk["data"][0]["tokens"][0]["token_id"])
        test_funder = gamma_proxy if (gamma_proxy and (pusd_configured or 0.0) <= 0.0 and (pusd_gamma or 0.0) > 0.0) else (funder or eoa_addr)
        best_sig: int | None = None
        for sig_t in (1, 3):
            sig_client = ClobClient(
                host=settings.poly_clob_api_url,
                chain_id=137,
                key=settings.poly_private_key,
                creds=creds,
                signature_type=sig_t,
                funder=test_funder,
            )
            try:
                sig_client.update_balance_allowance(
                    BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=sig_t)
                )
            except Exception:
                pass
            sb = sig_client.get_balance_allowance(
                BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=sig_t)
            )
            sbal = float((sb or {}).get("balance") or 0.0) / 1e6
            if sbal > 0.0 and best_sig is None:
                best_sig = sig_t
            ord_obj = sig_client.create_order(OrderArgs(token_id=sample_tok, price=0.50, size=5.0, side=BUY))
            print(
                f"Dry-Run Order Test (funder={test_funder}, sig_type={sig_t}): "
                f"clob_bal=${sbal:.6f} | maker={getattr(ord_obj, 'maker', '?')} | "
                f"signer={getattr(ord_obj, 'signer', '?')} | signatureType={getattr(ord_obj, 'signatureType', '?')}"
            )
        if best_sig is not None and (
            test_funder.lower() != settings.poly_funder_address.lower() or best_sig != settings.poly_signature_type
        ):
            _upsert_env_vars(
                env_path,
                {"POLY_FUNDER_ADDRESS": test_funder, "POLY_SIGNATURE_TYPE": str(best_sig)},
            )
            print(
                f"Updated .env active Polymarket trading profile -> POLY_FUNDER_ADDRESS={test_funder}, "
                f"POLY_SIGNATURE_TYPE={best_sig}"
            )
    except Exception as exc:
        print(f"Dry-Run Order Sig Test: skipped/error ({exc})")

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

    # Check SX Bet USDC balance, signing key readiness & live OBv3 orderSizeMinimumBaseUnits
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
        with httpx.Client(http2=True, timeout=10.0) as http:
            meta_body = http.get(f"{settings.sx_api_url.rstrip('/')}/metadata/obv3").json()
        limits = ((meta_body or {}).get("data") or {}).get("limits") or {}
        min_units = int(limits.get("orderSizeMinimumBaseUnits") or 0)
        min_usd = min_units / 1e6
        clears = settings.max_stake_per_leg_usd >= min_usd > 0
        print(
            f"SX Bet OBv3 Limits: orderSizeMinimumBaseUnits={min_units} (${min_usd:.2f} USDC) | "
            f"minRestingOrderSize=${int(limits.get('minRestingOrderSizeBaseUnits') or 0)/1e6:.2f} | "
            f"max_stake=${settings.max_stake_per_leg_usd:.2f} clears_min={clears}"
        )
    except Exception as exc:
        print(f"SX Bet Balance/Limits Check: unavailable ({exc})")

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
