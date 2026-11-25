# Polymarket × SX Bet 2-Way Sports Arbitrage Scanner (Phase 1)

Ultra-low-latency, read-only (`DRY_RUN=True`) 2-way sports arbitrage discovery and real-time orderbook scanning engine across **Polymarket** and **SX Bet**.

## Architecture (Two-Loop Design)

- **Loop A (`matcher.py`) — Slow Loop (15–30 min):**
  - Fetches pre-match binary markets from Polymarket Gamma (`/events`, including `version=v2` `positionIds` fallback) and SX Bet (`/markets/active`).
  - Deterministically normalizes team names and buckets by `(sport, kickoff_bucket ± 1h)`, excluding live games, 3-way markets, and whole-number push lines.
  - Verifies unseen pairs using `gemini-2.5-flash` structured JSON output (`AQ.` Vertex Express Mode and `AIza...` AI Studio keys auto-detected) and persists decisions in SQLite + `matched_pairs.json`.
- **Loop B (`scanner.py`) — Fast Loop (Event-Driven):**
  - Seeds RAM (`LIVE_BOOK`) via Polymarket `POST /books` and SX Bet `GET /orderbook-v3/snapshot/market`.
  - Streams Polymarket CLOB WebSocket (`book`, `price_change`, `best_bid_ask`) and SX Bet V3 Centrifugo WebSocket (`orderbook_v3:{marketHash}` with `SX_API_KEY`, or 2s REST snapshot polling fallback if unset).
  - Enforces stale-data guards (`abs(poly_ts - sx_ts) <= 2.0s`), reconnect quote wiping + REST resync, fee-adjusted arbitrage math (`math_engine.py`), and non-blocking arb lifespan logging to `logs/arbs.csv` and SQLite.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env to set GEMINI_API_KEY (and optional SX_API_KEY)
```

### Verification Commands

```bash
# Run unit tests
python -m pytest -v

# Smoke-test Gemini structured matching (1 API call)
python matcher.py --test-gemini

# Measure warm HTTP/2 & WebSocket latency
python benchmark.py --ws

# Run a single discovery & matching pass
python matcher.py --once

# Start continuous scanner (DRY_RUN=True)
python main.py
```
