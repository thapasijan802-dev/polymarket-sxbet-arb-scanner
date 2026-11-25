"""Async orchestrator running Loop A (periodic Matcher) and Loop B (continuous Scanner)."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from config import Settings, get_settings
from executor import TradeExecutor
from matcher import HybridMatcher
from scanner import ArbScanner
from venues.polymarket import PolymarketClient
from venues.sxbet import SXBetClient


def _install_fast_event_loop() -> str:
    """Install uvloop on Linux; fall back cleanly to default asyncio on Windows."""
    if sys.platform != "win32":
        try:
            import uvloop  # type: ignore[import-not-found]

            uvloop.install()
            return "uvloop"
        except ImportError:
            pass
    return "asyncio"


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def _matcher_loop(
    matcher: HybridMatcher,
    scanner: ArbScanner,
    interval_sec: int,
    stop_event: asyncio.Event,
) -> None:
    """Periodically refresh active markets and push verified 2-way pairs into RAM."""
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            break
        except asyncio.TimeoutError:
            pass

        try:
            pairs = await matcher.run_once()
            scanner.update_pairs(pairs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Periodic matcher cycle failed: %s", exc)


async def run_engine(settings: Settings) -> None:
    logger = logging.getLogger("arb_scanner.main")
    if not settings.dry_run:
        raise RuntimeError("Phase 1 strict constraint: DRY_RUN must be True.")

    logger.info(
        "Starting 2-Way Sports Arb Scanner | DRY_RUN=%s | poly_fee=%.4f | sx_win_fee=%.4f | min_margin=%.4f | max_cap=$%.2f",
        settings.dry_run,
        settings.poly_fee_rate,
        settings.sx_win_fee,
        settings.min_net_margin,
        settings.max_cap_usd,
    )

    poly_client = PolymarketClient(
        gamma_url=settings.poly_gamma_api_url,
        clob_url=settings.poly_clob_api_url,
        ws_url=settings.poly_ws_url,
        sports_tag_id=settings.poly_sports_tag_id,
    )
    sx_client = SXBetClient(
        api_url=settings.sx_api_url,
        ws_url=settings.sx_ws_url,
        api_key=settings.sx_api_key,
    )
    executor = TradeExecutor(settings)
    matcher = HybridMatcher(settings, poly_client, sx_client)
    scanner = ArbScanner(settings, poly_client, sx_client, executor=executor)

    stop_event = asyncio.Event()

    def _signal_handler() -> None:
        logger.info("Shutdown signal received; stopping scanner and flushing open arb windows...")
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows ProactorEventLoop does not support add_signal_handler; use signal.signal
            signal.signal(sig, lambda *_args: loop.call_soon_threadsafe(_signal_handler))
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_args: loop.call_soon_threadsafe(_signal_handler))

    try:
        # Seed from SQLite/JSON immediately so scanner starts without delay; run matcher if cache empty
        cached_pairs = await matcher.load_active_pairs()
        if cached_pairs:
            scanner.update_pairs(cached_pairs)
            logger.info("Loaded %d cached verified pairs from storage; starting scanner immediately", len(cached_pairs))
        else:
            try:
                initial_pairs = await matcher.run_once()
                scanner.update_pairs(initial_pairs)
            except Exception as exc:
                logger.warning("Initial matcher discovery failed: %s", exc)

        await asyncio.gather(
            scanner.run(stop_event),
            _matcher_loop(matcher, scanner, settings.matcher_interval_sec, stop_event),
        )
    finally:
        scanner.flush_open_arbs()
        await asyncio.gather(poly_client.close(), sx_client.close(), return_exceptions=True)
        logger.info("Shutdown complete.")


def main() -> None:
    settings = get_settings()
    _configure_logging(settings.log_level)
    loop_impl = _install_fast_event_loop()
    logging.getLogger("arb_scanner.main").info("Event loop backend: %s", loop_impl)
    try:
        asyncio.run(run_engine(settings))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
