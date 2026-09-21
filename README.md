# polymarketv2

**English** | [Italiano](README_IT.md)

Paper-trading bot and backtester for Polymarket crypto **Up/Down** binary markets (`btc-updown-5m-…`, `btc-updown-4h-…`).
It connects to the real Chainlink and CLOB WebSocket feeds but **never sends a real order**: execution is a simulated
exchange, and every tick, trade print, signal and fill is logged.

It trades one rule: **in the final minute, take the book when the TWAP-aware probability disagrees with it by more than
25 points, and hold to expiry.** Everything else was tried and lost money (below).

## The contract

Since **2026-08-07 00:00 UTC** these markets resolve on Chainlink's 60-second TWAP, not on a point price:

- strike (`priceToBeat`) = oracle TWAP over the minute **before** the cycle starts;
- settlement = oracle TWAP over the **last** minute of the cycle; Up wins if settlement ≥ strike.

Checked on recorded oracle ticks against official outcomes: last-minute TWAP 148/149, whole-cycle TWAP 132/149. Before
that date strike and settlement were the first oracle print at the boundary (57/61 on May data). `src/core/twap.py`
applies the right convention by date; the bot also polls Gamma after each settlement and books a `SETTLE_ADJUST` row if
the venue disagrees with its reconstruction.

## Status (2026-09-21)

September 5m data, all under the TWAP rules: 259k trade prints, 416 cycles, 38 h.

| What | Result |
|---|---|
| Market making (resting quotes, removed) | Passive side loses ~6 c/contract to expiry in the 0.10–0.90 band; last live night −396 USD at official outcomes |
| Following the aggressor, 250 ms later, hold or exit at 60 s | −2 to −3 c/contract after fee; negative in both halves of the sample |
| **Last-minute rule, edge 0.25** (`scratch/lastmin_bt.py`) | 178 trades / 66 cycles, +2,593 USD at 100 contracts; both halves positive; t ≈ 2.7 per cycle on fills confirmed by real prints |

The last line is **in-sample**: 5 thresholds were tried and the best kept, on 64 cycles. The model is worse calibrated
than the book overall (Brier 0.124 vs 0.097) and only wins where they disagree sharply — typically spot crossing the
strike late while most of the average is already fixed. The parameters are frozen and the rule is running in paper to
be judged on data it has not seen. Treat it as a hypothesis until then.

History: the Hawkes–Merton pricer and an Avellaneda–Stoikov maker/taker router were the original strategy. Taker signals
were not executable at a 150–300 ms round trip (the book moves ~2 s before the oracle, Binance ~4 s before), and maker
fills were adversely selected. That code was deleted on 2026-09-21; it is in git history.

## Quickstart

Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Wxlddd/polymarketv2 && cd polymarketv2
cp .env.example .env
uv sync
uv run python main.py --strategy merton        # web dashboard at http://localhost:8080
uv run python main.py --strategy merton --term # Rich terminal dashboard instead
```

Trading starts at the **next** cycle boundary. Every value in `.env` has a default in `config/settings.py`; keys that no
longer exist are ignored.

## Running unattended

- **Windows**: just run it. The process holds a power request so the machine does not sleep (screen off is fine, closing the lid is not).
- **Linux VPS** (1 vCPU / 1 GB):

```ini
# /etc/systemd/system/polymarketv2.service
[Service]
WorkingDirectory=/opt/polymarketv2
ExecStart=/usr/local/bin/uv run python main.py --strategy merton
Restart=always
Environment=PYTHONUNBUFFERED=1
[Install]
WantedBy=multi-user.target
```

Set `WEB_SERVER_HOST=0.0.0.0` to reach the dashboard remotely (no auth: keep it behind SSH). Output per session:

```
logs/YYYY-MM-DD/merton/live_<unix_ts>/
├── ticks*.parquet   # every CLOB update (snapshot/delta) with oracle, external spot, reconciled top of book
├── prints*.parquet  # every YES trade print: price, size, aggressor side, exchange timestamp
├── signals.csv      # every last-minute signal: model p, market p, size, status (filled or rejection reason)
└── trades.csv       # every paper fill, settlement and SETTLE_ADJUST with P&L and capital
```

`logs/` is git-ignored.

## Backtesting

```bash
uv run python scratch/lastmin_bt.py                          # fast: the rule on every logs5m/ session, official outcomes
uv run python run_backtest.py --file logs5m/2026-09-21/merton/live_1789948781   # full replay of one session directory
```

`scratch/lastmin_bt.py` evaluates once a second, takes the touch 250 ms later if still at the limit, and settles on
Gamma's official outcome (cached in `scratch/outcomes_5m.json`). `run_backtest.py` replays a session through the same
router, paper client (book walk, fees, stochastic rejection) and shadow book used live, and settles on the reconstructed
TWAP.

## How it trades

```
Chainlink oracle WS ─┐
CLOB L2 WS (YES) ────┴─► ShadowOrderBook
                              │
   twap.last_minute_probability(oracle ticks, strike, t, expiry)      None outside the final minute
                              │
   LastMinuteRouter: 5 s ≤ τ ≤ 58 s and p − ask > 0.25  → IOC BUY_YES at the ask
                                         bid − p > 0.25  → IOC BUY_NO against the bid
                     ≤ 100 contracts, ≤ 3 entries per cycle, ≥ 1 s apart, held to settlement
```

The probability: with a fraction `w` of the final-minute average already realised at `A`, Up needs the rest of the path
to average above `K_eff = (K − w·A)/(1 − w)`; the rest is modelled as N(S, σ²·τ/3) around the last oracle print `S`,
with σ the std of 1 s oracle changes over the five minutes before the final minute.

The Hawkes–Merton probability is still computed each tick for the dashboard; it does not trade.

## Parameters

| Parameter | Default | Effect |
|---|---|---|
| `CYCLE_DURATION_SEC` / `MARKET_SLUG_TYPE` | `300` / `5m` | Series. `14400` / `4h` for the 4-hour market. Change both. |
| `INITIAL_CAPITAL` | `10000` | Paper cash. |
| `LASTMIN_EDGE` | `0.25` | Required gap between the probability and the touch. |
| `LASTMIN_TAU_MIN_SEC` / `LASTMIN_TAU_MAX_SEC` | `5` / `58` | Entry window. The feed rolls to the next market 5 s before expiry. |
| `LASTMIN_MAX_QTY` / `LASTMIN_MAX_ENTRIES` | `100` / `3` | Size per entry, entries per cycle. |
| `TAKER_FEE_MULTIPLIER` | `0.072` | Fee per contract = `0.072·p(1−p)`. |

The last-minute values were fixed before the out-of-sample run. Changing them on the same data re-introduces the bias.

## Validation scripts

No test runner; each script is standalone.

```bash
PYTHONPATH=. uv run python tests/verify_last_minute.py   # router → paper client → settlement
PYTHONPATH=. uv run python tests/verify_settlement.py    # TWAP strike/settlement, venue reconciliation
uv run python src/core/twap.py                           # contract convention and last-minute model
```

Also `verify_phase1/2/3.py`, `verify_data_collection.py`, `verify_binance_feed.py`, `verify_factory.py`, `verify_web_server.py`.

## Layout

```
main.py                  LiveOrchestrator (feeds, pricing, routing, settlement + reconciliation, UI)
run_backtest.py          replay CLI
config/settings.py       frozen config dataclasses
src/core/twap.py         contract convention, last-minute probability
src/execution/           engine.py (LastMinuteRouter), clients.py (paper exchange), shadow_book.py
src/strategies/          Hawkes–Merton pricer (dashboard only)
src/ingestion/           live_feeds.py, binance_feed.py, market_manager.py (slug, rollover, Gamma API)
src/backtest/runner.py   BacktestRunner
src/logging/recorder.py  parquet + csv recorder
src/ui/                  web_server.py + dashboard.html, dashboard.py (Rich)
scratch/                 lastmin_bt.py, analyze_trades.py, backfill_binance.py
tests/                   verify_*.py
```

## Known gaps

- The only positive result is in-sample on 64 cycles. It needs a few hundred new cycles before it means anything.
- Capacity is small: 100 contracts at the touch, and the touch is often thinner than that.
- The 4h market's contract terms were not checked against official outcomes; the rule was only backtested on 5m.
- Fill model is assumed, not measured: logistic rejection, 150–300 ms latency. Polymarket users report order delays on these markets; not measured here.
- One asset and one cycle length per process.
