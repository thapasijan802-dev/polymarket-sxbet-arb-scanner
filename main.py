"""Async orchestrator running Loop A (periodic Matcher) and Loop B (continuous Scanner)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from config import Settings, get_settings
from dashboard import DashboardState, create_dashboard_app
from executor import ArbExecutor
from matcher import HybridMatcher
from scanner import ArbScanner
from venues.polymarket import PolymarketClient
from venues.sxbet import SXBetClient

_FULL_SCOPES = frozenset({"FULL_MATCH", "FULL_INCL_OT", "REGULATION", "FULL_REGULATION"})


async def _run_until_stopped(coros: list, stop_event: asyncio.Event, *, grace_sec: float = 15.0) -> None:
    """Run worker coroutines; once ``stop_event`` is set give them ``grace_sec`` to exit, then cancel stragglers.

    Workers blocked in non-cancel-aware awaits (an in-flight Gemini batch sleeping on 429/503 backoff, a long
    discovery sweep) used to keep the process alive past systemd's 90s stop timeout -> SIGKILL, skipping
    ``flush_open_arbs`` / client shutdown. Real worker exceptions still propagate.
    """
    tasks = [asyncio.ensure_future(c) for c in coros]

    async def _reaper() -> None:
        await stop_event.wait()
        _done, pending = await asyncio.wait(tasks, timeout=grace_sec)
        for t in pending:
            t.cancel()

    reaper = asyncio.ensure_future(_reaper())
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        reaper.cancel()
    for r in results:
        if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError):
            raise r


def poly_sx_pair_counts(pairs: dict) -> dict[tuple[str, str], dict[str, int]]:
    """Poly<->SX active pair counts by market family (+ SUBPERIOD) from the live-capable scanner."""
    counts: dict[str, int] = {"total": 0}
    for p in pairs.values():
        fam = p.market_family or "UNKNOWN"
        counts[fam] = counts.get(fam, 0) + 1
        counts["total"] += 1
        if p.period_scope and p.period_scope not in _FULL_SCOPES:
            counts["SUBPERIOD"] = counts.get("SUBPERIOD", 0) + 1
    return {("polymarket", "sxbet"): counts}


def build_xvenue_engine(settings: Settings, matcher: HybridMatcher, poly_client, sx_client, scanner):
    """Assemble the simulate-only 4-venue engine (BetDEX / Limitless are never live-capable)."""
    from venues.betdex import BetDexAdapter
    from venues.limitless import LimitlessAdapter
    from venues.poly_sx_adapters import PolymarketAdapter, SXBetAdapter
    from xvenue import MultiVenueEngine

    catalog_fn = lambda: getattr(matcher, "last_catalog", None)  # noqa: E731
    adapters = []
    wanted = settings.xvenue_venues
    if "polymarket" in wanted:
        adapters.append(PolymarketAdapter(poly_client, catalog_fn, default_fee_rate=settings.poly_fee_rate))
    if "sxbet" in wanted:
        adapters.append(SXBetAdapter(sx_client, catalog_fn, win_fee=settings.sx_win_fee))
    if "betdex" in wanted:
        adapters.append(BetDexAdapter())
    if "limitless" in wanted:
        adapters.append(LimitlessAdapter())
    eng = MultiVenueEngine(
        adapters,
        settings.sqlite_db_path,
        min_net_margin=settings.min_net_margin,
        max_net_margin=settings.max_net_margin,
        blocked_sports=settings.blocked_sports,
        sim_stake_cap_usd=settings.max_total_trade_usd,
        discovery_interval_sec=settings.discovery_interval_sec,
        incremental_interval_sec=settings.xvenue_incremental_interval_sec,
        quote_interval_sec=settings.xvenue_quote_interval_sec,
        dry_run=True,
        startup_delay_sec=120.0,
        sync_max_age_sec=float(settings.heartbeat_timeout_sec),
        sync_max_skew_sec=float(settings.stale_tick_max_diff_sec),
    )
    eng.external_counts_fn = lambda: poly_sx_pair_counts(getattr(scanner, "_pairs", {}) or {})
    return eng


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
    from dashboard import install_live_log_handler

    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    install_live_log_handler()


DISCOVERY_MIN_GAP_SEC = 20.0


def process_rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def release_memory() -> float:
    """gc + glibc malloc_trim: returns freed arenas to the OS (long-running asyncio + threads fragment the heap)."""
    import ctypes
    import gc
    import sys as _sys

    gc.collect()
    if _sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
    return process_rss_mb()


async def _memory_hygiene_loop(stop_event: asyncio.Event, interval_sec: float = 300.0) -> None:
    log = logging.getLogger("memory")
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            break
        except asyncio.TimeoutError:
            pass
        before = process_rss_mb()
        after = await asyncio.to_thread(release_memory)
        log.info("memory hygiene | RSS %.0f MB -> %.0f MB", before, after)


async def _maker_taker_loop(sim, stop_event: asyncio.Event, interval_sec: float = 30.0) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            break
        except asyncio.TimeoutError:
            pass
        try:
            st = await asyncio.to_thread(sim.run_once)
            if st.get("new_rows"):
                logging.getLogger("simcompare").info("maker/taker sim | %s", st)
        except Exception as exc:
            logging.getLogger("simcompare").warning("maker/taker sim error: %s", exc)


def record_discovery_cycle(
    stats: dict, *, started: float, finished: float, before: set, after: set, ok: bool, interval_sec: float
) -> float:
    """Update discovery telemetry and return the next cycle start timestamp.

    Cycles are scheduled every ``interval_sec`` from their START; when a cycle overruns, the next one waits at least
    ``DISCOVERY_MIN_GAP_SEC`` so the countdown is real (never pinned at 0) and SX/Poly REST gets breathing room.
    """
    stats["discovery_in_progress"] = False
    stats["last_discovery_at"] = finished
    stats["last_discovery_duration_sec"] = round(finished - started, 1)
    stats["new_pairs_last_cycle"] = len(after - before) if ok else 0
    stats["dropped_pairs_last_cycle"] = len(before - after) if ok else 0
    stats["discovery_cycles_completed"] = int(stats.get("discovery_cycles_completed") or 0) + (1 if ok else 0)
    stats["discovery_cycles_failed"] = int(stats.get("discovery_cycles_failed") or 0) + (0 if ok else 1)
    return max(started + float(interval_sec), finished + min(DISCOVERY_MIN_GAP_SEC, float(interval_sec)))


async def _matcher_loop(
    matcher: HybridMatcher,
    scanner: ArbScanner,
    interval_sec: float,
    stop_event: asyncio.Event,
) -> None:
    """24/7 discovery worker: catalogs + deterministic pass, hard-capped per cycle so it can never freeze."""
    import time as _t

    log = logging.getLogger("matcher")
    budget = max(300.0, 3.0 * float(interval_sec))
    while not stop_event.is_set():
        t0 = _t.time()
        before = set(getattr(scanner, "_pairs", {}) or {})
        matcher.discovery_stats["discovery_in_progress"] = True
        matcher.discovery_stats["discovery_started_at"] = t0
        ok = False
        try:
            log.info("24/7 discovery cycle starting (interval=%.0fs, budget=%.0fs)", interval_sec, budget)
            pairs = await asyncio.wait_for(matcher.run_once(drain=False, run_gemini=False), timeout=budget)
            scanner.update_pairs(pairs)
            ok = True
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            matcher.discovery_stats["last_discovery_error"] = f"TimeoutError: cycle exceeded {budget:.0f}s budget"
            log.warning("Discovery cycle exceeded %.0fs budget; cancelled (loop continues)", budget)
        except Exception as exc:
            matcher.discovery_stats["last_discovery_error"] = f"{type(exc).__name__}: {exc}"[:300]
            logging.getLogger(__name__).exception("Discovery cycle failed (loop continues): %s", exc)
        finished = _t.time()
        after = set(getattr(scanner, "_pairs", {}) or {})
        next_ts = record_discovery_cycle(
            matcher.discovery_stats, started=t0, finished=finished, before=before, after=after, ok=ok, interval_sec=interval_sec
        )
        matcher.next_discovery_ts = next_ts
        log.info(
            "Discovery cycle %s in %.1fs | new_pairs=%d dropped=%d active=%d | next in %.0fs",
            "OK" if ok else "FAILED",
            finished - t0,
            matcher.discovery_stats.get("new_pairs_last_cycle", 0),
            matcher.discovery_stats.get("dropped_pairs_last_cycle", 0),
            len(after),
            next_ts - finished,
        )
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max(1.0, next_ts - _t.time()))
            break
        except asyncio.TimeoutError:
            pass


async def _gemini_loop(
    matcher: HybridMatcher,
    scanner: ArbScanner,
    stop_event: asyncio.Event,
    *,
    idle_sec: float = 10.0,
) -> None:
    """24/7 Gemini worker: drains the ambiguous-candidate queue in concurrent batches, never blocking discovery."""
    while not stop_event.is_set():
        worked = False
        try:
            res = await matcher.run_gemini_batch()
            worked = res.get("queried", 0) > 0
            if res.get("promoted", 0) > 0:
                scanner.update_pairs(await matcher.load_active_pairs())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Gemini batch failed (loop continues): %s", exc)
        if worked:
            await asyncio.sleep(0)
            continue
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=idle_sec)
            break
        except asyncio.TimeoutError:
            pass


async def _dashboard_loop(
    settings: Settings,
    scanner: ArbScanner,
    executor: ArbExecutor,
    stop_event: asyncio.Event,
    matcher: HybridMatcher | None = None,
    xvenue=None,
) -> None:
    """Run local FastAPI dashboard on 127.0.0.1:8000 off the scanner hot path."""
    import uvicorn

    state = DashboardState(settings, scanner, executor, matcher=matcher)
    state.xvenue = xvenue

    async def _metrics_recorder() -> None:
        """One chart sample per venue pair every 60s (dash_metrics); never allowed to break the dashboard."""
        while not stop_event.is_set():
            try:
                state.record_metrics()
            except Exception as exc:
                logging.getLogger(__name__).warning("metrics recorder error: %s", exc)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=60.0)
            except asyncio.TimeoutError:
                pass

    recorder = asyncio.create_task(_metrics_recorder())
    app = create_dashboard_app(state)
    config = uvicorn.Config(
        app,
        host=settings.dashboard_host,
        port=settings.dashboard_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    async def _watch_stop() -> None:
        await stop_event.wait()
        server.should_exit = True

    watcher = asyncio.create_task(_watch_stop())
    try:
        await server.serve()
    finally:
        watcher.cancel()
        recorder.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


async def run_engine(
    settings: Settings,
    *,
    live_flag: bool = False,
    enable_dashboard: bool = True,
    drain_init: bool = False,
) -> None:
    logger = logging.getLogger("arb_scanner.main")

    # Dual-key live execution safety gate: requires BOTH LIVE_TRADING_ENABLED=True AND --live CLI flag
    if live_flag:
        if not settings.live_trading_enabled:
            logger.warning("--live flag ignored because LIVE_TRADING_ENABLED=False in .env; forcing DRY_RUN=True")
            settings.dry_run = True
        else:
            settings.dry_run = False
    else:
        if not settings.dry_run:
            logger.warning("Running without --live CLI flag -> forcing DRY_RUN=True")
        settings.dry_run = True

    poly_client = PolymarketClient(
        gamma_url=settings.poly_gamma_api_url,
        clob_url=settings.poly_clob_api_url,
        ws_url=settings.poly_ws_url,
        sports_tag_id=settings.poly_sports_tag_id,
        proxy_url=settings.poly_proxy_url,
    )
    sx_client = SXBetClient(
        api_url=settings.sx_api_url,
        ws_url=settings.sx_ws_url,
        api_key=settings.sx_api_key,
    )
    executor = ArbExecutor(
        settings,
        poly_constraints_fn=poly_client.get_token_constraints,
        poly_fee_fn=lambda tid: poly_client.get_token_fee_rate(tid, settings.poly_fee_rate),
    )
    matcher = HybridMatcher(settings, poly_client, sx_client)
    scanner = ArbScanner(settings, poly_client, sx_client, executor=executor)

    geo = await executor.verify_geoblock_guard()
    logger.info("Polymarket geoblock check: %s", geo)
    if executor.geoblocked and (not settings.dry_run or settings.live_trading_enabled):
        logger.critical("GEOBLOCKED_ABORT | Polymarket geoblock active; forcing DRY_RUN=True")
        settings.dry_run = True

    if settings.poly_private_key:
        try:
            poly_col = await executor.refresh_poly_collateral_allowance()
            logger.info("Polymarket collateral check: %s", poly_col)
        except Exception as exc:
            logger.warning("Polymarket startup allowance refresh failed: %s", exc)
    await executor.warm_up()

    logger.info(
        "Starting 2-Way Sports Arb Engine | MODE=%s | max_stake_per_leg=$%.2f | min_margin=%.4f | dashboard=%s",
        "LIVE" if executor.is_live_active else "DRY_RUN",
        settings.max_stake_per_leg_usd,
        settings.min_net_margin,
        f"http://{settings.dashboard_host}:{settings.dashboard_port}" if enable_dashboard else "disabled",
    )

    stop_event = asyncio.Event()

    try:
        from dbutil import configure_sqlite

        logger.info("SQLite configured: %s", configure_sqlite(settings.sqlite_db_path))
    except Exception as exc:
        logger.warning("SQLite pragma setup failed: %s", exc)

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
        if cached_pairs and not drain_init:
            scanner.update_pairs(cached_pairs)
            logger.info("Loaded %d cached verified pairs from storage; starting scanner immediately", len(cached_pairs))
        else:
            try:
                initial_pairs = await matcher.run_once(drain=drain_init, run_gemini=False)
                scanner.update_pairs(initial_pairs)
            except Exception as exc:
                logger.warning("Initial matcher discovery failed: %s", exc)
                if cached_pairs:
                    scanner.update_pairs(cached_pairs)

        sample_tid = next(iter(scanner.get_poly_token_ids()), "")
        try:
            pf = await executor.run_live_preflight(sample_poly_token_id=sample_tid)
            logger.info("Startup live preflight: ready=%s poly_sign=%s sx_sign=%s", pf.get("ready"), pf.get("poly_sign_ok"), pf.get("sx_sign_ok"))
        except Exception as exc:
            logger.warning("Startup live preflight skipped: %s", exc)

        tasks = [
            scanner.run(stop_event),
            _matcher_loop(matcher, scanner, settings.discovery_interval_sec, stop_event),
            _gemini_loop(matcher, scanner, stop_event),
        ]
        tasks.append(_memory_hygiene_loop(stop_event))
        if settings.dry_run and settings.dry_run_maker_taker_sim:
            from simcompare import MakerTakerSim

            tasks.append(_maker_taker_loop(MakerTakerSim(settings, scanner), stop_event))
        xv_engine = None
        if settings.xvenue_enabled:
            try:
                xv_engine = build_xvenue_engine(settings, matcher, poly_client, sx_client, scanner)
                tasks.append(xv_engine.run(stop_event))
                logger.info("Multi-venue DRY-RUN engine enabled: venues=%s", sorted(xv_engine.adapters))
            except Exception as exc:
                logger.warning("Multi-venue engine disabled (init failed): %s", exc)
        if enable_dashboard:
            tasks.append(_dashboard_loop(settings, scanner, executor, stop_event, matcher=matcher, xvenue=xv_engine))
        await _run_until_stopped(tasks, stop_event, grace_sec=15.0)
    finally:
        scanner.flush_open_arbs()
        await asyncio.gather(executor.close(), poly_client.close(), sx_client.close(), return_exceptions=True)
        logger.info("Shutdown complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Polymarket x SX Bet 2-Way Sports Arbitrage Scanner & Executor")
    parser.add_argument("--live", action="store_true", help="Enable live FOK execution (also requires LIVE_TRADING_ENABLED=True in .env).")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable the local FastAPI dashboard on 127.0.0.1:8000.")
    parser.add_argument("--drain-init", action="store_true", help="Drain all uncached Gemini candidate pairs on startup before streaming.")
    args = parser.parse_args()

    settings = get_settings()
    _configure_logging(settings.log_level)
    loop_impl = _install_fast_event_loop()
    logging.getLogger("arb_scanner.main").info("Event loop backend: %s", loop_impl)
    try:
        asyncio.run(
            run_engine(
                settings,
                live_flag=args.live,
                enable_dashboard=not args.no_dashboard,
                drain_init=args.drain_init,
            )
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
