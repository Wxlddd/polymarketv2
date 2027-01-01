# Agent guidance for polymarketv2

This file is read by coding agents (Claude Code; `GEMINI.md` points Gemini CLI here). It describes how the repository actually works; the user-facing documentation is `README.md`.

## Commands

Package manager is `uv`. Python 3.13 (`.python-version`).

```bash
uv sync                                          # create .venv from uv.lock
uv run python main.py                            # live paper trading, web dashboard on :8080

uv run python run_backtest.py --file path/to/ticks.parquet
uv run python run_backtest.py --start "2026-09-17 10:00:00" --end "2026-09-17 12:00:00"

# Validation scripts are standalone (no test runner) and need the repo root on the path:
PYTHONPATH=. uv run python tests/verify_phase3.py           # pricer + vol calibrator
PYTHONPATH=. uv run python tests/verify_last_minute.py      # router -> paper client -> settlement
PYTHONPATH=. uv run python tests/verify_settlement.py       # TWAP strike/settlement + venue reconciliation
PYTHONPATH=. uv run python tests/verify_daily.py            # daily bot: rebuilt oracle, venue settlement
uv run python src/core/twap.py                              # contract convention + last-minute model

uv run python daily_main.py                      # paper trading on the daily TWAP market
uv run python scratch/daily_fetch.py && uv run python scratch/daily_bt.py   # daily-market model backtest
uv run python scratch/lastmin_bt.py   # fast signal-level backtest of the rule on logs5m/ (official outcomes; the September
                                      # sessions are archived on Drive, polymarketv2_archive/logs5m_2026-09: copy back first)
uv run python scratch/nowcast_bt.py <outcomes.json> <log dirs>   # same rule on the bot's own recordings, Chainlink vs Binance
                                      # nowcast; outcomes from Gamma (unreachable from Italy: fetch on the VM). Results in its docstring
uv run python scratch/calib_bt.py run <dir> <outcomes.json>   # can the model be calibrated on the past? walk-forward; results in its docstring
uv run python tools/report.py         # the daily Telegram summary, printed (incl. c/contract per probe latency)
```

`tests/verify_live_data_and_pricing.py` needs the live WebSocket feeds.

Configuration is `.env` (template `.env.example`), loaded once into frozen dataclasses by `config/settings.py`. `main.py` mutates a few fields through `__dict__` at runtime (token IDs, strategy name) — that is the only sanctioned way to change a frozen config.

## Per-tick data flow

```
BasisOracleFeed (Binance)   ClobOrderBookFeed (WS, YES token only)      [ChainlinkSpotFeed when CHAINLINK_API_KEY is set]
        └──────────┬──────────────┘
     LiveOrchestrator._clob_callback()                         main.py
     ShadowOrderBook.update_book()          -> OFI, V_hist/V_cons reconcile
     PaperOrderQueue.step(now)              -> orders whose sampled latency elapsed meet THIS book (awaited)
     DataRecorder.record_tick               -> incl. exchange_ts (lag = timestamp - exchange_ts)
     only inside [TAU_MIN, TAU_MAX], when lag <= BOOK_MAX_LAG_SEC, at most every ROUTE_EVERY_SEC (0.05 s, runner too):
       twap.last_minute_probability()       -> p_signal, on BasisOracleFeed.signal() (or Chainlink ticks + nowcast tick)
       ExecutionEngine.evaluate_and_route(context, p_hat=p_signal) -> 0 or 1 IOC instruction (none while one is in flight)
       PaperOrderQueue.submit()             -> due at now + lognormal latency; probed at 0/250/1000/2000 ms
     every DISPLAY_EVERY_SEC (0.25 s): vol, MertonStrategy.get_probability + EMA, console, dashboard (display only)
ClobOrderBookFeed trade prints -> DataRecorder.record_print (recorded only)
```

`src/backtest/runner.py` runs the trading part of this pipeline over a recorded session directory (instructions delayed by the same `sample_latency` in event time via a pending queue); it skips the Merton pricing, which no longer trades. If you change the orchestration in `main.py`, mirror it in the runner.

## Module map

| Path | Purpose |
|---|---|
| `main.py` | `LiveOrchestrator`: feeds, rollover loop, strike resolution loop, settlement task, UI state |
| `config/settings.py` | `SystemConfig` → `PolymarketConfig`, `MertonJumpDiffusionConfig`, `ArbitrageConfig`, `RiskConfig`, `MarketMakerConfig`, `WebServerConfig` |
| `src/core/interfaces.py` | `ISpotFeed`, `IOrderBook`, `IExecutionClient`, `IDataRecorder`, `OrderInstruction` |
| `src/core/market_context.py` | Frozen `MarketContext` (timestamp, spot, strike, tau, vol, ofi, L2 books) |
| `src/core/strike_manager.py` | Holds the presumed strike and locks it at expiry |
| `src/core/twap.py` | Contract convention (TWAP strike/settlement since 2026-08-07, point prices before), `contract_terms`, `last_minute_probability` |
| `src/ingestion/market_manager.py` | Next-expiry clock, slug `<ticker>-updown-<MARKET_SLUG_TYPE>-<expiry - CYCLE_DURATION_SEC>`, Gamma API lookup |
| `src/ingestion/live_feeds.py` | `ChainlinkSpotFeed`, `ClobOrderBookFeed` |
| `src/ingestion/basis_oracle.py` | `BasisOracleFeed`: the oracle rebuilt from Binance and the published strike, drop-in for `ChainlinkSpotFeed`; self-check with `uv run python src/ingestion/basis_oracle.py` |
| `src/strategies/merton_strategy.py` | `HighFrequencyVolatilityCalibrator`, `MicrostructuralState` (bivariate Hawkes), `HawkesMertonPricer` (GL64 Gil-Pelaez), `MertonStrategy` |
| `src/execution/engine.py` | `LastMinuteRouter` (the only trading rule); `ExecutionEngine` wraps client + router |
| `src/execution/shadow_book.py` | `ShadowOrderBook` + `ConsumptionTracker` |
| `src/execution/clients.py` | `MockExecutionClient` (IOC book walk, taker fee `rate·p(1−p)`, stochastic rejection, merge, settlement, venue reconciliation); `PaperOrderQueue` + `sample_latency` (paper latency, probes.csv) |
| `src/backtest/runner.py` | `BacktestRunner`, writes `summary.json` |
| `src/logging/recorder.py` | Parquet ticks + trade prints (buffered), CSV signals/trades (immediate), daily directory rollover |
| `src/ui/web_server.py`, `dashboard.html` | Web dashboard (HTTP + WS): market, last-minute rule, bot health (`bot_health`). Both bots serve the same page; its 5M/DAILY tabs show the other bot on the next port (8080/8081, tunnelled 18080/18081); the page keeps both WebSockets open, so switching is instant |

## Trading rule (`LastMinuteRouter`)

Market making was removed on 2026-09-21. On September 5m data (all under the TWAP rules) the passive side lost ~6 c/contract to expiry in the 0.10–0.90 band, and following the aggressor lost ~2 c after fee and latency. The one thing that backtested positive is: inside the final minute (`LASTMIN_TAU_MIN_SEC` ≤ tau ≤ `LASTMIN_TAU_MAX_SEC`), when `p_signal − best_ask > LASTMIN_EDGE` buy YES at the ask, when `best_bid − p_signal > LASTMIN_EDGE` buy NO against the bid; IOC for up to `LASTMIN_MAX_QTY`, at most `LASTMIN_MAX_ENTRIES` per cycle ≥ 1 s apart, held to settlement (no unwind, no resting orders). The parameters were fixed from a 64-cycle in-sample backtest (t ≈ 2.7 on print-confirmed fills) and are being judged out of sample; do not tune them on the data they were chosen from.

Since 2026-12-25 12:20 UTC (`VALID_SINCE` in `tools/report.py`) there is no Chainlink feed: `main.py` picks `BasisOracleFeed` whenever `CHAINLINK_API_KEY` is empty. oracle(s) ≈ Binance(s − 3 s) × basis, basis = published priceToBeat / Binance average over the strike minute (same shift); `p_signal` is evaluated at t + 3 s, up to where the oracle is already determined. The strike is only ever the published one (median 102 s into the cycle, too late in ~3% of cycles, which are not traded). Edge 0.35 as before. Evidence: arm `basis35` in `scratch/nowcast_bt.py`, +20.4 c at 300 ms, t 2.6, 34 cycles only, same week the edge was picked on.

With a Chainlink key (the rule from 2026-12-21 15:00 to 16:59 UTC) `p_signal` is `twap.last_minute_probability` on the oracle ticks plus one nowcast tick at now: last print × Binance now / Binance at the print's **payload** time (`spot_feed.ticks[-1][0]`); referenced at receive time the edge does not survive. Edge 0.35 (`deploy/polymarket-5m.service` sets it over `.env`). Chosen from the ten pre-registered variants in `scratch/nowcast_bt.py`; the others are re-run there on each new week, so the live bot runs one variant only. Before that: oracle only, edge 0.25, no edge out of sample. Fitting on the past does not rescue it (`scratch/calib_bt.py`, 16 days): the fitted parameters are stable, but on unseen days the calibrated model forecasts worse than the book mid, and tuning edge/tau/sigma went from about +1700 $ in sample to −611 $ after. Do not route on the Merton probability, and re-run `nowcast_bt.py` before any other change: the evidence is for this model only.

## Daily market (`daily_main.py`)

Series `btc-up-or-down-daily`. Since 2026-11-18 the event is `btc-updown-1d-<start ts>` and resolves on the Chainlink 60s TWAP at 12:00 ET (16:00/17:00 UTC with DST) vs the previous day's, priceToBeat on Gamma; before that it was `bitcoin-up-or-down-on-<month>-<d>[-<yyyy>]` on the Binance 1m close. The 12:00 ET boundary is not a multiple of the cycle on the epoch, so it has its own loop (reuses oracle/CLOB feeds, shadow book, paper client, `LastMinuteRouter`, recorder, `twap.contract_terms`). Probability: `src/strategies/daily_model.py` (`fhs` filtered historical simulation, or `brownian`) on Binance 1m vol, not Merton. Evidence: `scratch/daily_bt.py` on 124 days of the *old Binance-close* contract, ~30 independent entries, t ≈ 1.6–3, prices from `prices-history` not a book. A lead only.

## Oracle feed (PolyBolt)

Polymarket moved the RTDS price topics to PolyBolt (`wss://ws-live-v2.polymarket.com/ws`): every channel needs CLOB L2 credentials (`CLOB_API_KEY`, `CLOB_API_SECRET`, `CLOB_API_PASSPHRASE`, regenerate with `tools/clob_creds.py`). The docs also require a Chainlink Data Streams key for the Chainlink provider; enforced since 2026-12-21 16:59 UTC (`chainlink_key_required`, status 4010): without `CHAINLINK_API_KEY` no Chainlink price arrives. 5m recordings from then to 2026-12-25 12:20 have a frozen `oracle_price`; later ones have it null and `spot_price` = Binance × basis. The Chainlink arms of `nowcast_bt.py` need the real one. Measured from the VM: chainlink, pyth and binance each push 1 update/s; Chainlink arrives ~0.9 s after its own timestamp, Pyth ~0.14 s. `main.py` then runs on `BasisOracleFeed`; `daily_main.py` uses the same rebuilt oracle, recalibrated every 5 min on the strike of the current 5m market (until 2027-01-01 19:00 UTC it compared plain Binance with the Chainlink strike: 6–13 bp too high, every entry a YES), and books Gamma's outcome. `tests/verify_polybolt_parse.py` checks the message parsing.

## Server (24/7 paper)

`bash deploy/push.sh` ships HEAD (git archive) to the `polyvm` host of `~/.ssh/config` (VM public IP, SSH key only, fail2ban, NSG rule `AllowSSH-keyonly` from `deploy/open_ssh.sh`; `boston-paper-vm` over Tailscale also works but Tailscale on a PC that also runs a VPN is unreliable; `polyvm-dash` adds the dashboard forwards used by `dashboard.ps1`; key `~/.ssh/boston-paper-vm_key.pem`, 2 vCPU, 836 MB RAM, few GB free) into `~/polymarketv2`, installs the systemd units in `deploy/`, restarts them and writes the cron lines: `tools/report.py --send` at 08:00 UTC (Telegram, creds in `~/.telegram.env`) and `deploy/sync_drive.sh` at 03:00 UTC (needs an rclone remote `gdrive`), and `deploy/watchdog.sh` every 5 min (Telegram alert when a service stops, the VPN has no handshake, or the 5m bot logs no usable strike for 20 min; repeated every 6 h while it lasts, once more on recovery). When the VPN provider stops accepting the key, the user renews it with `ssh -t polyvm bash polymarketv2/deploy/vpn_rekey.sh` (asks for an account token; never handle that token yourself). Dashboards listen on the Tailscale IP only: 5m on :8080, daily fhs :8081 (systemd drop-in `polymarket-daily@fhs.service.d/web.conf` on the VM); 1 GB swapfile; only the bots go through a commercial WireGuard VPN: they run in `polyvpn.slice`, `deploy/polyvpn_nft.sh` marks their sockets 0x5151 into `wg-quick@wgvpn` (provider keys in `/etc/wireguard/wgvpn.conf`, `FwMark = 0x5152`, `Table = off`) and drops them if the tunnel is down. Switch: with `wg-quick@wgvpn` disabled the script removes the rules and the bots go out directly (off since 2026-12-14, when the provider stopped accepting the key). The provider's own client daemon stays disabled: a full-machine VPN connection breaks Tailscale and its kill switch once locked the VM out (recovered with `az vm repair`). The VM's region is geoblocked by Polymarket: paper only, never real orders from it. Set `DAILY_MODELS` to choose the daily variants. The VM also hosts the QTE/boston paper bot (`~/boston`, `paper_watch.sh` cron): leave it alone.

## Invariants — do not break

- **YES-only CLOB subscription.** NO prices are `1 − p_YES`. Subscribing to both tokens mixes NO bids into the top of book.
- **V_hist vs V_cons.** `get_market_top_of_book()` reads the untouched feed state; `get_sorted_bids/asks()` return `V_hist − V_cons`. Paper fills go through `paper_execute()` only.
- **Contract convention is dated.** Cycles starting at or after `twap.TWAP_SINCE` (2026-08-07 00:00 UTC) resolve on the 60 s oracle TWAP (strike = TWAP of the minute before start, settlement = TWAP of the last minute, "greater than or equal"); earlier cycles on the first oracle print at the boundary. Always go through `twap.strike_price` / `settlement_price`.
- **Keep the per-event path cheap; never route on a stale book.** The CLOB feed sends 1000–3000 events/s around boundaries and in the final minute. Until 2026-12-15 every event ran Merton pricing (~1 ms), the feed backlogged and the book was read 4–30 s late (up to 47 s), so the fresh oracle produced fake edges and all 5m paper PnL before then is invalid. Anything that is not book, paper queue, recording or the rule goes in the throttled display update. Even a bare receiver sees ~1 s upstream delay in bursts, hence the `BOOK_MAX_LAG_SEC` guard (both bots). The backtest runner has no feed-lag model: recorded `timestamp` is local receive time, so data recorded with a backlog carries it.
- **Awaited execution, never a sleep.** `_clob_callback` awaits `PaperOrderQueue.step` so fills are in V_cons before the next tick. Never `sleep` inside the book callback: it blocks the feed reader, and the order then meets its own signal's book (the paper had zero real latency until 2026-12-13 because of this).
- **Strike guard.** `MarketContext.strike_price is None` ⇒ strategy returns `None` and the router cancels everything (`SAFE`).
- **`strategy.get_probability` runs exactly once per tick.** `MicrostructuralState.update_state` adds the tick's OFI shock on every call; a second call at the same timestamp (dt = 0) double-counts the Hawkes excitation.
- **Recorded data semantics.** From 2026-12-21 16:59 to 2027-01-01 20:00 UTC the 5m bot recorded no tick until the strike was published (median 102 s into the cycle), the market's first snapshot included: a full replay of those days starts each cycle on an incomplete book, and `best_*` and the final minute are fine. `ticks.parquet` columns `bids_l2`/`asks_l2` are the raw feed update (snapshot or delta, flagged by `is_snapshot`), kept so the book can be replayed; `best_*` are the reconciled top of book after applying it. Files recorded before `is_snapshot` existed have `best_*` equal to the first level of the delta (unusable as top of book) and no snapshot flag; the runner then treats any update with ≥ 5 levels on both sides as a snapshot. `prints.parquet` holds YES `last_trade_price` events (local `timestamp`, `exchange_ts`, `price`, `size`, aggressor `side`) — the only ground truth for maker fills.
- **Cycle timing is config-driven.** Every boundary computation uses `CYCLE_DURATION_SEC` (`MarketManager.cycle_duration_sec` in `main.py`, `config.polymarket.CYCLE_DURATION_SEC` in the runner). Never hard-code 300.
- **Hawkes intensities are time-integrated in the CF.** `integrated_expected_intensity()` replaces `lambda * tau`; passing raw `lambda * tau` re-introduces the horizon-amplification bug.
- **`ExecutionEngine` and `LastMinuteRouter` use `__slots__`.** Add a slot before assigning a new attribute.
- **Settlement is reconciled with the venue.** After each settlement `_reconcile_settlement` polls Gamma, books a `SETTLE_ADJUST` row when the official outcome differs from the reconstructed one, and only then writes the cycle's `probes.csv` rows, so `payoff` is always official. It matters: the rebuilt oracle is wrong in under 1% of all cycles but was wrong in 20 of the 166 the rule signalled on (2026-12-25..2027-01-01), always against us. Payoffs recorded before 2027-01-01 19:00 UTC were ours; the 5m ones from 2026-12-25 12:20 were rewritten on the VM with the official outcome (`probes.csv.bak` keeps the original).

## History worth knowing

Commit `2324e84` consolidated the maker/taker engines into `ExecutionRouter`. That refactor left `main.py`, `run_backtest.py` and several `tests/verify_*.py` pointing at removed APIs (`ExecutionEngine(config)`, `evaluate_and_trade`, `client.execute_trade`, `src/execution/maker_execution`), so neither the live orchestrator nor the backtester could start. Those were repaired in the same change that introduced configurable cycle length, the time-integrated Hawkes intensity and the book-anchored, retried panic sweep. Old `README` text describing a "Kelly + Pin/Desync/PoF" engine referred to code that no longer exists. The Avellaneda–Stoikov maker/taker router (regimes A/B/C/REDUCE/PANIC), the print-driven maker fill model and the divergence velocity filter were deleted on 2026-09-21 together with their tests; see git history before that date if the maker question is ever reopened.
