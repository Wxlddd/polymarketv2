import logging
import time
from bisect import bisect_right
import os
import json
import numpy as np
import polars as pl
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from config.settings import SystemConfig
from src.core.market_context import MarketContext
from src.core.strike_manager import StrikeManager
from src.ingestion.market_manager import MarketManager
from src.ingestion.basis_oracle import DELTA, GRID_SEC, basis_from_strike, signal_ticks
from src.execution.shadow_book import ShadowOrderBook
from src.execution.clients import MockExecutionClient, sample_latency
from src.execution.engine import ExecutionEngine
from src.logging.recorder import DataRecorder
from src.core.twap import strike_price as twap_strike, settlement_price as twap_settlement, last_minute_probability, TWAP_SINCE

ROUTE_EVERY_SEC = 0.05   # = LiveOrchestrator.ROUTE_EVERY_SEC
# Recorded oracle times are receive times; live references Binance at the print's payload time, ~0.9 s earlier
ORACLE_RECV_DELAY_SEC = 0.9

logger = logging.getLogger("BacktestRunner")

class BacktestRunner:
    """
    Event-driven Historical Backtester.
    Replays ticks Level 2 + Spot price feeds through the live options pricing,
    shadow book proxy, and execution engine pipeline.
    """
    
    def __init__(self, config: SystemConfig):
        self.config = config

    def load_ticks_file(self, file_path: str) -> pl.DataFrame:
        """Loads historical ticks from a CSV or Parquet file (or directory of parquets) using Polars."""
        logger.info(f"[BacktestRunner] Loading tick logs from: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Ticks database not found: {file_path}")
            
        if os.path.isdir(file_path):
            # Load all parquet files in directory (handles chunked/recovery files)
            import glob
            # Only tick segments (ticks.parquet, ticks_002.parquet, ...). A session directory
            # also holds prints.parquet, whose schema would break the concat.
            files = glob.glob(os.path.join(file_path, "ticks*.parquet"))
            if not files:
                files = [f for f in glob.glob(os.path.join(file_path, "*.parquet"))
                         if os.path.basename(f) != "prints.parquet"]
            if not files:
                raise FileNotFoundError(f"No parquet files found in directory: {file_path}")
            files.sort()
            logger.info(f"[BacktestRunner] Found {len(files)} parquet files in directory. Merging...")
            dfs = []
            for f in files:
                try:
                    dfs.append(pl.read_parquet(f))
                except Exception as e:
                    logger.warning(f"[BacktestRunner] Failed to read {f}: {e}")
            if not dfs:
                 raise ValueError(f"Failed to load any valid parquet files from {file_path}")
            # diagonal: older sessions lack the oracle_price/ext_price columns added
            # when the external spot feed arrived; missing ones come back as null.
            df = pl.concat(dfs, how="diagonal")
        else:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".parquet":
                df = pl.read_parquet(file_path)
            else:
                df = pl.read_csv(file_path)
            
        df = df.sort("timestamp")

        # An ext_spot.parquet next to the segments (written by scratch/backfill_binance.py)
        # supplies the external spot for windows recorded before the feed existed, so the
        # oracle nowcast can be replayed instead of only run forward.
        if os.path.isdir(file_path):
            ext_path = os.path.join(file_path, "ext_spot.parquet")
            if os.path.exists(ext_path):
                ext = pl.read_parquet(ext_path).sort("timestamp")
                if "ext_price" in df.columns:
                    df = df.drop("ext_price")
                df = df.join_asof(ext, on="timestamp", strategy="backward")
                logger.info(f"[BacktestRunner] Joined {len(ext):,} external spot rows from ext_spot.parquet.")

        df = self._apply_oracle_nowcast(df)
        logger.info(f"[BacktestRunner] Successfully loaded {len(df)} historical ticks.")
        return df

    def _apply_oracle_nowcast(self, df: pl.DataFrame) -> pl.DataFrame:
        """Replace spot_price with the oracle carried forward by the external spot move
        since the oracle last printed — the same quantity the live orchestrator prices with.

        No external column, or the feature switched off, leaves the frame untouched, so a
        replay without Binance data behaves exactly as before.
        """
        if not self.config.binance.USE_FOR_PRICING or "ext_price" not in df.columns:
            return df
        if df["ext_price"].null_count() == len(df):
            return df
        if "oracle_price" in df.columns and df["oracle_price"].null_count() == len(df):
            return df           # recorded with the rebuilt oracle: spot_price is already Binance's level

        if "oracle_price" not in df.columns:
            df = df.with_columns(pl.col("spot_price").alias("oracle_price"))
        oracle = pl.col("oracle_price")
        df = df.with_columns(oracle.fill_null(strategy="forward").alias("_oracle"))
        # timestamp of the last oracle print: where the oracle value changed
        df = df.with_columns(
            pl.when(pl.col("_oracle") != pl.col("_oracle").shift(1))
              .then(pl.col("timestamp"))
              .otherwise(None)
              .fill_null(strategy="forward")
              .alias("_print_ts")
        )
        ref = (df.select(pl.col("timestamp").alias("_print_ts"), pl.col("ext_price").alias("_ext_at_print"))
                 .unique(subset="_print_ts", keep="first")
                 .sort("_print_ts"))
        df = df.sort("_print_ts").join_asof(ref, on="_print_ts", strategy="backward").sort("timestamp")

        df = df.with_columns(
            pl.when(pl.col("_ext_at_print").is_not_null()
                    & (pl.col("_ext_at_print") > 0)
                    & pl.col("ext_price").is_not_null())
              .then(pl.col("_oracle") * pl.col("ext_price") / pl.col("_ext_at_print"))
              .otherwise(pl.col("_oracle"))
              .alias("spot_price")
        )
        moved = (df["spot_price"] - df["_oracle"]).abs()
        logger.info(f"[BacktestRunner] Oracle nowcast applied: mean shift {moved.mean():.2f}, "
                    f"max {moved.max():.2f} USD")
        return df.drop(["_oracle", "_print_ts", "_ext_at_print"])

    async def run(self, df: pl.DataFrame, strategy_name: str = "merton", progress_callback=None) -> Dict[str, Any]:
        """
        Runs the event-driven backtest simulation.
        Streams historical ticks level by level, matching production execution pipelines.
        """
        logger.info(f"[BacktestRunner] Commencing historical replay simulation on {len(df)} ticks...")
        
        # 1. Initialize core system components
        recorder = DataRecorder(
            base_log_dir=self.config.LOG_DIR,
            strategy_name=strategy_name,
            run_id=f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            buffer_size=1000
        )
        
        shadow_book = ShadowOrderBook()
        client = MockExecutionClient(self.config, recorder, shadow_book)
        client.is_backtest = True
        # Same router as the live orchestrator, fed the same oracle-only probability.
        engine = ExecutionEngine(client, self.config)

        # Expiry tracker variables
        current_expiry: Optional[int] = None
        strike_manager: Optional[StrikeManager] = None

        # Shadow book: only the first tick of each 5-min cycle is a full snapshot.
        # Subsequent ticks are delta updates so that paper_execute depletions persist
        # across ticks.  Resetting to is_snapshot=True on every tick was the primary
        # cause of infinite-liquidity fills in the old backtest.
        cycle_snapshot_sent: bool = False

        # Parse data column arrays for fast iteration
        timestamps = df["timestamp"].to_numpy()
        spot_prices = df["spot_price"].to_numpy()
        ofis = df["ofi"].to_numpy() if "ofi" in df.columns else np.zeros(len(df))
        vols = df["volatility"].to_numpy() if "volatility" in df.columns else np.full(len(df), self.config.merton.DEFAULT_SIGMA)

        bids_l2_raw = df["bids_l2"].to_list()
        asks_l2_raw = df["asks_l2"].to_list()

        # Pre-parse and pre-convert L2 books to avoid interpreter overhead inside the loop
        bids_l2_parsed = []
        for x in bids_l2_raw:
            item = []
            if isinstance(x, str):
                try:
                    item = json.loads(x)
                except Exception:
                    pass
            elif x is not None:
                item = x
            bids_l2_parsed.append([(float(p), float(q)) for p, q in item])
            
        asks_l2_parsed = []
        for x in asks_l2_raw:
            item = []
            if isinstance(x, str):
                try:
                    item = json.loads(x)
                except Exception:
                    pass
            elif x is not None:
                item = x
            asks_l2_parsed.append([(float(p), float(q)) for p, q in item])

        # Snapshot flags: recorded explicitly by newer recorders. Older files lack the
        # column, and their first tick of a cycle is often a delta from the previous
        # market's feed rather than the new book; a raw update carrying >= 5 levels on
        # both sides is a book snapshot, price_change deltas carry a handful at most.
        has_snapshot_flags = "is_snapshot" in df.columns
        if has_snapshot_flags:
            snapshot_flags = [bool(x) for x in df["is_snapshot"].fill_null(False).to_list()]
        else:
            snapshot_flags = [len(b) >= 5 and len(a) >= 5 for b, a in zip(bids_l2_parsed, asks_l2_parsed)]

        # The contract settles on oracle TWAPs, so keep the raw oracle series (distinct
        # prints only) separate from the spot we price with.
        oracle_col = "oracle_price" if "oracle_price" in df.columns else "spot_price"
        _o = df.select("timestamp", oracle_col).drop_nulls()
        _o = _o.filter(pl.col(oracle_col) != pl.col(oracle_col).shift(1))
        oracle_times = _o["timestamp"].to_list()
        oracle_ticks = list(zip(oracle_times, _o[oracle_col].to_list()))
        # External spot for the rule's nowcast (LASTMIN_NOWCAST), as main.py._route_last_minute
        _x = df.select("timestamp", "ext_price").drop_nulls() if "ext_price" in df.columns else None
        x_t = _x["timestamp"].to_list() if _x is not None and self.config.last_minute.NOWCAST else []
        x_px = _x["ext_price"].to_list() if x_t else []

        # Recorded without the Chainlink feed (oracle_price null): rebuild the oracle as live does.
        rebuilt = "oracle_price" in df.columns and "ext_price" in df.columns and len(df) > 0 \
            and df["oracle_price"].null_count() == len(df)
        ext_now = df["ext_price"].to_list() if rebuilt else None
        raw, basis = [], None
        if rebuilt:
            _r = (df.select("timestamp", "ext_price", (pl.col("spot_price") / pl.col("ext_price")).alias("b"))
                  .drop_nulls().sort("timestamp"))
            _g = _r.group_by((pl.col("timestamp") / GRID_SEC).floor().alias("g"), maintain_order=True).last()
            all_raw = list(zip(_g["timestamp"].to_list(), _g["ext_price"].to_list()))
            all_t = [s for s, _ in all_raw]

        def rebuild_cycle(expiry, cycle):
            """(raw Binance, basis, strike, oracle ticks) of one cycle. The strike is not recorded, but
            spot_price / ext_price is the live basis, which gives it back.
            ponytail: in the ~3% of cycles whose strike came too late the basis is still the previous
            cycle's, so the replay may trade where live did not; record the strike if that matters."""
            r = all_raw[bisect_right(all_t, expiry - cycle - 120.0):bisect_right(all_t, expiry)]
            b = _r.filter(pl.col("timestamp").is_between(expiry - 60.0, expiry))["b"].median()
            unit = basis_from_strike(r, 1.0, expiry - cycle)      # 1 / Binance average over the strike minute
            if b is None or unit is None or abs(b - 1.0) < 1e-9:  # 1 = never calibrated
                return r, None, None, []
            return r, b, b / unit, [(s + DELTA, p * b) for s, p in r]

        total_ticks = len(df)
        capital_history = []
        trade_count = 0
        pending_orders = []
        last_route_t = 0.0
        
        # Simulation Loop (Chronological ticks stream)
        for i in range(total_ticks):
            if progress_callback and i % max(1, total_ticks // 100) == 0:
                progress_callback(int((i / total_ticks) * 100))
            t = float(timestamps[i])
            spot = float(spot_prices[i])
            ofi = float(ofis[i])
            vol = float(vols[i])

            bids_l2 = bids_l2_parsed[i]
            asks_l2 = asks_l2_parsed[i]

            # 2. Rollover boundary checks
            if current_expiry is None or t >= current_expiry:
                if current_expiry is not None and strike_manager is not None:
                    # Settle on the oracle TWAP of the final minute, as the venue does
                    settlement_strike = strike_manager.get_strike(t, spot)
                    settle_px = twap_settlement(oracle_ticks, current_expiry, oracle_times) or spot
                    client.settle_positions(settlement_price=settle_px, strike_price=settlement_strike, timestamp=t)

                # Roll to next cycle expiration (CYCLE_DURATION_SEC-aligned, e.g. 300s for 5m or 14400s for 4h)
                cycle = self.config.polymarket.CYCLE_DURATION_SEC
                current_expiry = int(t) - (int(t) % cycle) + cycle
                # Strike = oracle TWAP of the minute before the cycle starts (priceToBeat)
                # None when the oracle had an outage in the strike window: that cycle is not traded.
                if rebuilt:
                    raw, basis, cycle_strike, oracle_ticks = rebuild_cycle(current_expiry, cycle)
                    oracle_times = [s for s, _ in oracle_ticks]
                else:
                    cycle_strike = twap_strike(oracle_ticks, current_expiry - cycle, oracle_times)
                strike_manager = StrikeManager(presumed_strike=cycle_strike, expiration_timestamp=current_expiry)
                strike_manager.get_strike(t, spot)
                logger.info(f"[BacktestRunner] Rollover to cycle expiration: {current_expiry} | Strike K: {cycle_strike}")
                
                # New cycle → force a full snapshot for the shadow book
                cycle_snapshot_sent = False
                engine.reset()
            
            # 3. Update shadow order book proxy.
            # Recorded (or, in old files, detected) snapshots replace the book; everything
            # else is a delta, so paper_execute depletions persist between snapshots.
            # With recorded flags the new market's snapshot already arrived at subscription
            # (ROLLOVER_PREEMPT_SEC before expiry): forcing one here would replace that book
            # with a delta. Only files without flags need the forced reset.
            is_snap = snapshot_flags[i] or (not has_snapshot_flags and not cycle_snapshot_sent)
            shadow_book.update_book(bids_l2, asks_l2, is_snapshot=is_snap, timestamp=t)
            cycle_snapshot_sent = True
            
            # 3.5 Execute queued taker orders whose simulated network latency has elapsed.
            # Taker instructions are delayed in *event time* (not wall-clock) so the
            # replay stays instantaneous while still modelling the round trip (sample_latency, as live).
            ready_orders = [o for o in pending_orders if o["exec_time"] <= t]
            pending_orders = [o for o in pending_orders if o["exec_time"] > t]

            for order in sorted(ready_orders, key=lambda x: x["exec_time"]):
                res = await client.process_instruction(order["instruction"], order["context_state"])
                if res.get("success"):
                    trade_count += 1
            
            # 4. Last-minute rule, priced off the oracle ticks exactly as live. Only the
            #    TWAP contracts have a final minute to price.
            active_strike = strike_manager.get_strike(t, spot)
            tau_sec = max(0.0, current_expiry - t)
            if (active_strike is not None and tau_sec < 60.0 and current_expiry > TWAP_SINCE and not pending_orders
                    and t - last_route_t >= ROUTE_EVERY_SEC):   # as live: at most 20 Hz
                last_route_t = t
                ticks, times, t_known = oracle_ticks, oracle_times, t
                if rebuilt:
                    ticks, t_known = signal_ticks(raw, basis, t, ext_now[i]) if ext_now[i] else ([], t)
                    times = [s for s, _ in ticks]
                j = bisect_right(oracle_times, t) - 1
                if x_t and j >= 0 and not rebuilt:
                    a = bisect_right(x_t, oracle_times[j] - ORACLE_RECV_DELAY_SEC) - 1
                    b = bisect_right(x_t, t) - 1
                    if a >= 0 and t - x_t[b] <= self.config.binance.MAX_AGE_SEC and x_px[a] > 0:
                        lo = bisect_right(oracle_times, current_expiry - 420.0)
                        ticks = oracle_ticks[lo:j + 1] + [(t, oracle_ticks[j][1] * x_px[b] / x_px[a])]
                        times = oracle_times[lo:j + 1] + [t]
                p_signal = last_minute_probability(ticks, active_strike, t_known, current_expiry, times)
                if p_signal is not None:
                    context = MarketContext(
                        timestamp=t, spot_price=spot, strike_price=active_strike, tau_seconds=tau_sec,
                        volatility=vol, ofi=ofi,
                        bids_l2=shadow_book.get_sorted_bids(), asks_l2=shadow_book.get_sorted_asks())
                    for instr in engine.evaluate_and_route(context, p_hat=p_signal):
                        top_b_sh, top_a_sh = shadow_book.get_market_top_of_book()
                        p_mkt = 0.5 * (top_b_sh[0] + top_a_sh[0]) if (top_b_sh and top_a_sh) else p_signal
                        recorder.record_signal(
                            timestamp=t, spot_price=spot, strike=active_strike, model_prob=p_signal,
                            implied_prob=p_mkt, kelly_size=instr.qty, status=f"LASTMIN_{instr.side}")
                        # Execute after simulated network latency, in event time.
                        pending_orders.append({
                            "exec_time": t + sample_latency(self.config),
                            "instruction": instr,
                            "context_state": {"timestamp": t, "strike_price": active_strike,
                                              "volatility": vol, "limit_price": instr.price}
                        })

            # Track current equity using mid-price from REAL book for consistent MTM
            top_b, top_a = shadow_book.get_market_top_of_book()
            if top_b and top_a:
                ref_yes_price = 0.5 * (top_b[0] + top_a[0])
            elif top_b:
                ref_yes_price = top_b[0]
            else:
                ref_yes_price = 0.5
            equity = client.cash_balance + client.get_portfolio_value(ref_yes_price)
            capital_history.append(equity)
            
        # Force flush log files at completion
        recorder.flush()
        
        # Settle any remaining positions at simulation end
        if current_expiry is not None and strike_manager is not None:
            last_spot = float(spot_prices[-1])
            last_time = float(timestamps[-1])
            settlement_strike = strike_manager.get_strike(last_time, last_spot)
            settle_px = twap_settlement(oracle_ticks, min(current_expiry, last_time), oracle_times) or last_spot
            client.settle_positions(settlement_price=settle_px, strike_price=settlement_strike, timestamp=last_time)
            capital_history.append(client.cash_balance)
            recorder.flush()
 
        if progress_callback:
            progress_callback(100)
 
        # Compile final stats summary
        total_pnl = client.cash_balance - self.config.arbitrage.INITIAL_CAPITAL
        total_return_pct = total_pnl / self.config.arbitrage.INITIAL_CAPITAL * 100.0
        
        # Calculate max drawdown
        peak = self.config.arbitrage.INITIAL_CAPITAL
        max_dd = 0.0
        max_dd_usd = 0.0
        for eq in capital_history:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
            dd_usd = peak - eq
            if dd > max_dd:
                max_dd = dd
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
                
        # Downsample capital history for chart rendering performance (max 300 points)
        step = max(1, len(capital_history) // 300)
        downsampled_cap = [float(c) for c in capital_history[::step]]
        if capital_history and (len(capital_history) - 1) % step != 0:
            downsampled_cap.append(float(capital_history[-1]))

        # Calculate advanced performance metrics from client.realized_trades
        realized = client.realized_trades
        wins = [t for t in realized if t["pnl"] > 0.0]
        losses = [t for t in realized if t["pnl"] < 0.0]
        flats = [t for t in realized if t["pnl"] == 0.0]

        winning_trades = len(wins)
        losing_trades = len(losses)
        flat_trades = len(flats)
        total_realized_trades = len(realized)

        gross_profit = sum(t["pnl"] for t in wins)
        gross_loss = sum(abs(t["pnl"]) for t in losses)

        import math
        def safe_json_float(val: float) -> Any:
            if math.isinf(val) or math.isnan(val):
                return "N/A"
            return float(val)

        profit_factor = safe_json_float(gross_profit / gross_loss) if gross_loss > 0.0 else ("N/A" if gross_profit == 0.0 else "∞")
        win_rate_pct = (winning_trades / total_realized_trades * 100.0) if total_realized_trades > 0 else 0.0
        
        avg_win = gross_profit / winning_trades if winning_trades > 0 else 0.0
        avg_loss = gross_loss / losing_trades if losing_trades > 0 else 0.0
        
        win_loss_ratio = safe_json_float(avg_win / avg_loss) if avg_loss > 0.0 else ("N/A" if avg_win == 0.0 else "∞")

        serialized_trades = []
        for t in realized:
            serialized_trades.append({
                "timestamp": float(t["timestamp"]),
                "side": str(t["side"]),
                "qty": float(t["qty"]),
                "entry_price": float(t["entry_price"]),
                "exit_price": float(t["exit_price"]),
                "pnl": float(t["pnl"]),
                "won": bool(t["won"])
            })

        results = {
            "final_cash": client.cash_balance,
            "net_pnl": total_pnl,
            "total_return_pct": total_return_pct,
            "max_drawdown_pct": max_dd,
            "max_drawdown_usd": max_dd_usd,
            "total_trades": total_realized_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "flat_trades": flat_trades,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "win_rate_pct": win_rate_pct,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "win_loss_ratio": win_loss_ratio,
            "capital_history": downsampled_cap,
            "realized_trades": serialized_trades,
            "log_dir": recorder.log_dir
        }

        # Write summary.json to the backtest log directory
        summary_path = os.path.join(recorder.log_dir, "summary.json")
        summary_data = {
            "timestamp": datetime.now().isoformat(),
            "strategy": strategy_name,
            "ticks_processed": total_ticks,
            "initial_capital": self.config.arbitrage.INITIAL_CAPITAL,
            "final_cash": client.cash_balance,
            "net_pnl": total_pnl,
            "total_return_pct": total_return_pct,
            "max_drawdown_pct": max_dd,
            "max_drawdown_usd": max_dd_usd,
            "total_trades": total_realized_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "flat_trades": flat_trades,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "win_rate_pct": win_rate_pct,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "win_loss_ratio": win_loss_ratio,
            "realized_trades": serialized_trades
        }
        try:
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            logger.info(f"[BacktestRunner] Summary saved to: {summary_path}")
        except Exception as e:
            logger.error(f"[BacktestRunner] Failed to write summary.json: {e}")

        return results
