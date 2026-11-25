"""Warm HTTP/2 keep-alive & WebSocket handshake latency benchmark for Polymarket & SX Bet."""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from dataclasses import dataclass

import httpx
import websockets

from config import get_settings


@dataclass(slots=True)
class LatencyStats:
    target: str
    samples_ms: list[float]
    errors: int

    @property
    def min_ms(self) -> float:
        return min(self.samples_ms) if self.samples_ms else float("nan")

    @property
    def avg_ms(self) -> float:
        return sum(self.samples_ms) / len(self.samples_ms) if self.samples_ms else float("nan")

    @property
    def p95_ms(self) -> float:
        if not self.samples_ms:
            return float("nan")
        ordered = sorted(self.samples_ms)
        idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        return ordered[idx]

    @property
    def max_ms(self) -> float:
        return max(self.samples_ms) if self.samples_ms else float("nan")


async def benchmark_http_endpoint(
    client: httpx.AsyncClient,
    name: str,
    url: str,
    *,
    runs: int = 10,
    headers: dict[str, str] | None = None,
) -> LatencyStats:
    """Warm up 1 request (establish TCP/TLS/HTTP2), then time ``runs`` requests."""
    samples: list[float] = []
    errors = 0

    # Warm-up request (excluded from warm keep-alive latency stats)
    try:
        await client.get(url, headers=headers)
    except Exception:
        pass

    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            samples.append(elapsed_ms)
        except Exception:
            errors += 1

    return LatencyStats(target=name, samples_ms=samples, errors=errors)


async def benchmark_ws_handshake(name: str, ws_url: str, *, runs: int = 5) -> LatencyStats:
    """Measure TCP + TLS + WebSocket upgrade handshake latency."""
    samples: list[float] = []
    errors = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            async with websockets.connect(ws_url, open_timeout=5.0, close_timeout=2.0):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                samples.append(elapsed_ms)
        except Exception:
            errors += 1
    return LatencyStats(target=name, samples_ms=samples, errors=errors)


def _print_table(stats_list: list[LatencyStats]) -> None:
    print("\n=== Warm Venue Latency Benchmark ===")
    print(f"{'Target':<34} {'OK/Err':<10} {'Min (ms)':>10} {'Avg (ms)':>10} {'P95 (ms)':>10} {'Max (ms)':>10}")
    print("-" * 88)
    for st in stats_list:
        ok_err = f"{len(st.samples_ms)}/{st.errors}"
        print(
            f"{st.target:<34} {ok_err:<10} "
            f"{st.min_ms:>10.2f} {st.avg_ms:>10.2f} {st.p95_ms:>10.2f} {st.max_ms:>10.2f}"
        )
    print()


async def run_benchmark(*, runs: int = 10, include_ws: bool = False) -> list[LatencyStats]:
    settings = get_settings()
    sx_headers = {"x-sx-api-key": settings.sx_api_key} if settings.sx_api_key else None

    async with httpx.AsyncClient(http2=True, timeout=httpx.Timeout(12.0, connect=10.0)) as client:
        results = [
            await benchmark_http_endpoint(
                client,
                "clob.polymarket.com (/time)",
                f"{settings.poly_clob_api_url}/time",
                runs=runs,
            ),
            await benchmark_http_endpoint(
                client,
                "gamma-api.polymarket.com (/events)",
                f"{settings.poly_gamma_api_url}/events?active=true&closed=false&tag_id={settings.poly_sports_tag_id}&limit=1",
                runs=runs,
            ),
            await benchmark_http_endpoint(
                client,
                "api.sx.bet (/markets/active)",
                f"{settings.sx_api_url}/markets/active",
                runs=runs,
                headers=sx_headers,
            ),
        ]

    if include_ws:
        results.append(await benchmark_ws_handshake("WS clob.polymarket.com", settings.poly_ws_url))
        results.append(await benchmark_ws_handshake("WS realtime.sx.bet", settings.sx_ws_url))

    _print_table(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Polymarket and SX Bet REST/WS latency.")
    parser.add_argument("--runs", type=int, default=10, help="Number of warm HTTP requests per host (default: 10)")
    parser.add_argument("--ws", action="store_true", help="Also benchmark WebSocket handshake latency")
    args = parser.parse_args()
    asyncio.run(run_benchmark(runs=args.runs, include_ws=args.ws))


if __name__ == "__main__":
    main()
