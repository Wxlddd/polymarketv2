# polymarketv2

Paper-trading bot for Polymarket **BTC Up/Down** markets: the 5-minute series (`btc-updown-5m-…`) and the daily one
(`btc-updown-1d-…`). It reads the real Chainlink oracle and CLOB order book but **never sends an order**: fills come from
a simulated exchange with latency and fees, and every tick, trade print, signal and fill is logged.

It trades one rule: **in the final minute, take the book when the TWAP-aware probability disagrees with it by more
than 25 points, and hold to expiry.** Market making and following the aggressor were tried first and lost money.

## The contract

Since 2026-08-07 these markets resolve on Chainlink's 60-second TWAP:

- strike (`priceToBeat`) = oracle TWAP over the minute **before** the cycle starts;
- settlement = oracle TWAP over the **last** minute; Up wins if settlement ≥ strike.

`src/core/twap.py` applies the right convention by date. After each settlement the bot polls Gamma and books a
`SETTLE_ADJUST` row if the venue disagrees with its reconstruction.

## Status (2026-12-21)

| Evidence | Result |
|---|---|
| In-sample backtest, September 5m (64 cycles, `scratch/lastmin_bt.py`) | t ≈ 2.7 on fills confirmed by real prints; the parameters were chosen here and then frozen |
| Proxy backtest, Nov 30 – Dec 6 (1,699 cycles, Binance + basis as the oracle) | +16 c/contract at 250 ms latency, +9 c at 1 s, −1 c at 2 s |
| Live paper on the Chainlink oracle, out of sample (book read on time since 2026-12-15 14:25 UTC) | about −3 c/contract at 250 ms over the first week: no edge |
| Nowcast backtest on the bot's own week of recordings (`scratch/nowcast_bt.py`, pre-registered) | Chainlink only −0.9 c, Chainlink + Binance nowcast +11.1 c at 300 ms (t ≈ 2.6), ≈ +3–6 c at 1 s |
| Ten pre-registered variants, chosen on 12-15..18, tested on 12-19..21 | edge 0.35 the most stable (+23 c → +22 c, t ≈ 2.5 in the test half); in paper since 2026-12-21 15:00 UTC, the other nine re-run offline each week |
| Same week without Chainlink: Binance shifted 3 s and scaled to the published strike (the feed has needed a key since 2026-12-21 16:59 UTC, so the paper bot is not trading) | same outcome as the venue in 99.5% of cycles; edge 0.35 +20.4 c at 300 ms (t ≈ 2.6, only 34 cycles). In paper since 2026-12-25 12:20 UTC |

The edge depends on how quickly the order reaches the book. The paper exchange therefore delays every order by a sampled
latency, and also prices each signal at 0 / 250 / 1000 / 2000 ms (`probes.csv`); the daily report shows the net
cents per contract at each delay.

## Quickstart

Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Wxlddd/polymarketv2 && cd polymarketv2
cp .env.example .env          # the oracle needs CLOB API credentials: tools/clob_creds.py
uv sync
uv run python main.py         # 5m market, dashboard on http://localhost:8080
uv run python daily_main.py   # daily market (DAILY_MODEL=fhs|brownian)
```

The bot joins the cycle in progress: its strike comes from the oracle history or, failing that, from the published priceToBeat. Every `.env` value has a default in `config/settings.py`.

The Chainlink price stream is on Polymarket's PolyBolt WebSocket, which requires CLOB L2 credentials
(`CLOB_API_KEY/SECRET/PASSPHRASE`). `tools/clob_creds.py` derives them from a wallet key kept in a local, git-ignored file.

## How it trades

```
Chainlink oracle (PolyBolt WS) ─┐
CLOB L2 book, YES token (WS) ───┴─► ShadowOrderBook
                                         │
   twap.last_minute_probability(oracle ticks + Binance nowcast, strike, t, expiry)   None outside the final minute
                                         │
   LastMinuteRouter: 5 s ≤ τ ≤ 58 s and p − ask > 0.35 → IOC BUY_YES at the ask
                                        bid − p > 0.35 → IOC BUY_NO against the bid
                    ≤ 100 contracts, ≤ 3 entries per cycle, ≥ 1 s apart, held to settlement
                                         │
   PaperOrderQueue: the order meets the book after a lognormal latency (median 300 ms)
```

With a fraction `w` of the final-minute average already realised at `A`, Up needs the rest of the path to average above
`K_eff = (K − w·A)/(1 − w)`; the rest is modelled as N(S, σ²·τ/3) around the last oracle print. The daily market uses
`src/strategies/daily_model.py` (filtered historical simulation on Binance 1-minute returns) instead.

## Parameters

| Parameter | Default | Effect |
|---|---|---|
| `LASTMIN_EDGE` | `0.35` | Required gap between the probability and the touch (0.25 until 2026-12-21). |
| `LASTMIN_NOWCAST` | `True` | Price on the oracle carried forward by the Binance move since its last print. |
| `LASTMIN_TAU_MIN_SEC` / `LASTMIN_TAU_MAX_SEC` | `5` / `58` | Entry window. |
| `LASTMIN_MAX_QTY` / `LASTMIN_MAX_ENTRIES` | `100` / `3` | Size per entry, entries per cycle. |
| `TAKER_FEE_MULTIPLIER` | `0.05` | Fee per contract = `rate·p(1−p)`: 0.05 on 5m/15m crypto, 0.01 on the daily. |
| `PAPER_LATENCY_MEDIAN_MS` / `_SIGMA` / `_MAX_MS` | `300` / `0.6` / `3000` | Paper order latency (lognormal, capped). |
| `INITIAL_CAPITAL` | `10000` | Paper cash. |

## Running on a server

`deploy/` holds what runs the bots 24/7 on a small Linux VM:

- `push.sh` ships the committed HEAD (git archive) over SSH, installs the systemd units and the cron lines;
- `polymarket-5m.service`, `polymarket-daily@.service` (one instance per daily model), memory-capped;
- `polyvpn_nft.sh` optionally sends only the bots' traffic through a WireGuard interface, dropping it if the tunnel is down;
- `sync_drive.sh` copies the logs to Google Drive nightly (rclone); `tools/report.py --send` posts a daily Telegram summary;
- `open_ssh.sh` (Azure Cloud Shell) turns password login off, installs fail2ban and only then opens port 22.

Both bots serve the same dashboard; its **5M / DAILY** tabs switch between them (the daily one is on the next port). The dashboards bind to a private (Tailscale) address. `dashboard.ps1` opens them on `localhost:18080` / `18081` through
an SSH tunnel defined in your own `~/.ssh/config` (host `polyvm-dash` with two `LocalForward` lines), so the server's
address is never in the repository.

## Output

```
logs/YYYY-MM-DD/<strategy>/live_<unix_ts>/
├── ticks*.parquet   # every CLOB update with oracle, external spot, reconciled top of book
├── prints*.parquet  # every YES trade print: price, size, aggressor side, exchange timestamp
├── signals.csv      # every signal: model p, market p, size, status (filled or why not)
├── trades.csv       # every paper fill, settlement and SETTLE_ADJUST with P&L and capital
└── probes.csv       # each signal priced at 0/250/1000/2000 ms, with the cycle's payoff
```

## Backtesting and checks

```bash
uv run python scratch/lastmin_bt.py                    # the rule on every logs5m/ session, official outcomes
uv run python scratch/nowcast_bt.py <outcomes.json> <log dirs>   # Chainlink vs Binance nowcast on the bot's recordings
uv run python run_backtest.py --file <session>/ticks.parquet   # full replay through the live code path
PYTHONPATH=. uv run python tests/verify_last_minute.py # router → paper queue → settlement
PYTHONPATH=. uv run python tests/verify_settlement.py  # TWAP strike/settlement, venue reconciliation
uv run python tools/report.py --selftest
```

No test runner; every `tests/verify_*.py` is standalone (`verify_live_data_and_pricing.py` needs the live feeds).

## Layout

```
main.py                  5m orchestrator: feeds, pricing, routing, settlement, dashboard state
daily_main.py            daily-market orchestrator (same feeds, router, paper client)
run_backtest.py          replay CLI
config/settings.py       frozen config dataclasses
src/core/twap.py         contract convention, last-minute probability
src/execution/           engine.py (LastMinuteRouter), clients.py (paper exchange + latency queue), shadow_book.py
src/strategies/          Hawkes–Merton pricer (dashboard only), daily_model.py
src/ingestion/           live_feeds.py (PolyBolt oracle, CLOB), binance_feed.py, market_manager.py
src/backtest/runner.py   BacktestRunner
src/logging/recorder.py  parquet + csv recorder
src/ui/                  web_server.py + dashboard.html
tools/                   report.py (Telegram summary), clob_creds.py
scratch/                 research backtests
deploy/                  server scripts and units
tests/                   verify_*.py
```

## Known gaps

- The only clean evidence is in-sample (64 cycles) plus a proxy-oracle backtest; the live paper run is the real test.
- Capacity is small: 100 contracts at the touch, often thinner.
- The latency model is assumed, not measured from a location allowed to trade.
- When the feed rolls to the next market (5 s before expiry), paper orders still in flight are booked as unfilled.
