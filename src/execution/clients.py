import csv
import logging
import math
import os
import random
import time
from typing import Dict, Any, Optional, List, Tuple
from src.core.interfaces import IExecutionClient, IDataRecorder, OrderInstruction
from src.execution.shadow_book import ShadowOrderBook
from config.settings import SystemConfig

logger = logging.getLogger("MockExecutionClient")

class MockExecutionClient(IExecutionClient):
    """
    Mock/Paper Trading Execution Client.
    Manages a simulated balance and contract holdings, routes simulated executions,
    deducts liquidity from the ShadowOrderBook proxy, and logs events via the DataRecorder.
    """
    
    def __init__(self, config: SystemConfig, recorder: IDataRecorder, shadow_book: ShadowOrderBook):
        self.config = config
        self.recorder = recorder
        self.shadow_book = shadow_book
        
        self._cash_balance = config.arbitrage.INITIAL_CAPITAL
        
        # Position sizes in contract units (quantities)
        self.positions: Dict[str, float] = {"YES": 0.0, "NO": 0.0}
        # Average entry price per contract type
        self.entry_prices: Dict[str, float] = {"YES": 0.0, "NO": 0.0}
        
        # Realized exits/trades (SELL/SETTLE) tracking
        self.realized_trades: List[Dict[str, Any]] = []

        
    def _merge_positions(self) -> None:
        """Symmetric position merging: 1 YES + 1 NO = $1.00 cash."""
        qty_to_merge = min(self.positions["YES"], self.positions["NO"])
        if qty_to_merge > 0.0:
            self._cash_balance += qty_to_merge
            self.positions["YES"] -= qty_to_merge
            self.positions["NO"] -= qty_to_merge
            
            # Reset entry prices if positions are fully closed
            if self.positions["YES"] <= 1e-9:
                self.positions["YES"] = 0.0
                self.entry_prices["YES"] = 0.0
            if self.positions["NO"] <= 1e-9:
                self.positions["NO"] = 0.0
                self.entry_prices["NO"] = 0.0
                
            logger.info(f"[MockClient] Merged {qty_to_merge:.2f} YES and NO positions. Cash received: ${qty_to_merge:.2f}")
        
    @property
    def cash_balance(self) -> float:
        return self._cash_balance

    def get_position_size(self, side: str) -> float:
        """Returns the holding quantity of YES or NO contracts."""
        clean_side = side.upper().replace("BUY_", "").replace("SELL_", "")
        return self.positions.get(clean_side, 0.0)

    async def _execute_trade_internal(
        self, 
        side: str, 
        qty: float, 
        price: float, 
        ev: float, 
        expected_slippage_bps: float, 
        context_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Simulates HFT execution, performs bookkeeping, deducts shadow liquidity,
        and logs outcomes immediately: L2 walking, IOC behavior and stochastic rejection.
        Latency is not simulated here: callers delay the instruction (PaperOrderQueue live,
        the runner's pending queue in event time). Sleeping here blocked the CLOB reader, so
        the order always met the book of its own signal.
        """
        gas = self.config.arbitrage.GAS_FEE_USD
        top_bid, top_ask = self.shadow_book.get_top_of_book()
        
        if side == "SELL_YES" and qty > self.positions["YES"]:
            qty = self.positions["YES"]
        elif side == "SELL_NO" and qty > self.positions["NO"]:
            qty = self.positions["NO"]
            
        if qty <= 1e-9:
            return {"success": False, "reason": "INSUFFICIENT_POSITION"}

        # 1. Stochastic Rejection
        vol = context_state.get("volatility", self.config.merton.DEFAULT_SIGMA)
        # Beta coefficients for logistic rejection:
        # Base failure rate (approx 5% base -> logit -2.94)
        beta_0 = -3.0
        # Impact of size (e.g. 1000 contracts adds +1.0)
        beta_1 = 0.001
        # Impact of vol (e.g. vol of 1.0 adds +2.0)
        beta_2 = 2.0
        
        logit = beta_0 + beta_1 * qty + beta_2 * vol
        p_reject = 1.0 / (1.0 + math.exp(-logit))
        
        if random.random() < p_reject:
            logger.warning(f"[MockClient] Trade rejected stochastically (P_reject={p_reject:.2f})")
            return {"success": False, "reason": "STOCHASTIC_REJECTION"}

        limit_price = context_state.get("limit_price", price)
        
        # 2. L2 Book Walking for Fills (IOC)
        # level_fills records exact (price, qty) consumed at each level so that
        # paper_execute can register them precisely in the ConsumptionTracker.
        taker_fee_multiplier = self.config.arbitrage.TAKER_FEE_MULTIPLIER
        filled_qty = 0.0
        total_usd = 0.0
        total_taker_fee = 0.0
        remaining_qty = qty
        level_fills: list = []   # List[Tuple[float, float]] — (price, qty)
        exec_is_bid: bool = False  # True → consumed bid side

        if side == "BUY_YES":
            exec_is_bid = False  # consuming asks
            levels = self.shadow_book.get_sorted_asks()
            for p, q in levels:
                if p > limit_price:
                    break
                fill = min(remaining_qty, q)
                level_fills.append((p, fill))
                filled_qty += fill
                total_usd += fill * p
                total_taker_fee += fill * taker_fee_multiplier * p * (1.0 - p)
                remaining_qty -= fill
                if remaining_qty <= 1e-9:
                    break

        elif side == "BUY_NO":
            exec_is_bid = True  # consuming bids
            levels = self.shadow_book.get_sorted_bids()
            for p, q in levels:
                if p < limit_price:
                    break
                fill = min(remaining_qty, q)
                level_fills.append((p, fill))
                filled_qty += fill
                total_usd += fill * (1.0 - p)
                total_taker_fee += fill * taker_fee_multiplier * p * (1.0 - p)
                remaining_qty -= fill
                if remaining_qty <= 1e-9:
                    break

        elif side == "SELL_YES":
            exec_is_bid = True  # consuming bids
            levels = self.shadow_book.get_sorted_bids()
            for p, q in levels:
                if p < limit_price:
                    break
                fill = min(remaining_qty, q)
                level_fills.append((p, fill))
                filled_qty += fill
                total_usd += fill * p
                total_taker_fee += fill * taker_fee_multiplier * p * (1.0 - p)
                remaining_qty -= fill
                if remaining_qty <= 1e-9:
                    break

        elif side == "SELL_NO":
            exec_is_bid = False  # consuming asks
            levels = self.shadow_book.get_sorted_asks()
            for p, q in levels:
                if p > limit_price:
                    break
                fill = min(remaining_qty, q)
                level_fills.append((p, fill))
                filled_qty += fill
                total_usd += fill * (1.0 - p)
                total_taker_fee += fill * taker_fee_multiplier * p * (1.0 - p)
                remaining_qty -= fill
                if remaining_qty <= 1e-9:
                    break

        vwap_exec = total_usd / filled_qty if filled_qty > 0 else 0.0
        
        if (filled_qty * vwap_exec) < self.config.arbitrage.MIN_ORDER_USD:
            logger.warning(f"[MockClient] IOC fill too small: {filled_qty:.2f} at ${vwap_exec:.4f}")
            return {"success": False, "reason": "IOC_FILL_TOO_SMALL"}

        # Get market reference price
        p_market = limit_price
        if side == "BUY_YES":
            p_market = top_ask[0] if top_ask else limit_price
        elif side == "BUY_NO":
            p_market = (1.0 - top_bid[0]) if top_bid else limit_price
        elif side == "SELL_YES":
            p_market = top_bid[0] if top_bid else limit_price
        elif side == "SELL_NO":
            p_market = (1.0 - top_ask[0]) if top_ask else limit_price
            
        if side in ["BUY_YES", "BUY_NO"]:
            realized_slippage_bps = ((vwap_exec - p_market) / p_market) * 10000.0 if p_market > 0.0 else 0.0
        else:
            realized_slippage_bps = ((p_market - vwap_exec) / p_market) * 10000.0 if p_market > 0.0 else 0.0
            
        realized_pnl = 0.0
        
        # Bookkeeping based on trade side
        exec_ts = context_state.get("timestamp", 0.0)

        if side == "BUY_YES":
            cost = total_usd + gas + total_taker_fee
            if cost > self._cash_balance:
                logger.warning(f"[MockClient] BUY_YES rejected: Insufficient cash balance. Needed ${cost:.2f}, Balance: ${self._cash_balance:.2f}")
                return {"success": False, "reason": "INSUFFICIENT_FUNDS"}

            self._cash_balance -= cost
            cur_qty = self.positions["YES"]
            new_qty = cur_qty + filled_qty
            if new_qty > 0.0:
                self.entry_prices["YES"] = (self.entry_prices["YES"] * cur_qty + total_usd) / new_qty
            self.positions["YES"] = new_qty
            # Pass exact per-level fills to the ConsumptionTracker
            self.shadow_book.paper_execute(0.0, filled_qty, is_bid=exec_is_bid, fills=level_fills, timestamp=exec_ts)

        elif side == "BUY_NO":
            cost = total_usd + gas + total_taker_fee
            if cost > self._cash_balance:
                logger.warning(f"[MockClient] BUY_NO rejected: Insufficient cash. Needed ${cost:.2f}")
                return {"success": False, "reason": "INSUFFICIENT_FUNDS"}

            self._cash_balance -= cost
            cur_qty = self.positions["NO"]
            new_qty = cur_qty + filled_qty
            if new_qty > 0.0:
                self.entry_prices["NO"] = (self.entry_prices["NO"] * cur_qty + total_usd) / new_qty
            self.positions["NO"] = new_qty
            self.shadow_book.paper_execute(0.0, filled_qty, is_bid=exec_is_bid, fills=level_fills, timestamp=exec_ts)

        elif side == "SELL_YES":
            revenue = total_usd - gas - total_taker_fee
            self._cash_balance += revenue
            purchase_cost = filled_qty * self.entry_prices["YES"]
            realized_pnl = revenue - purchase_cost
            avg_entry_price = self.entry_prices["YES"]

            self.positions["YES"] -= filled_qty
            if self.positions["YES"] <= 1e-9:
                self.positions["YES"] = 0.0
                self.entry_prices["YES"] = 0.0
            self.shadow_book.paper_execute(0.0, filled_qty, is_bid=exec_is_bid, fills=level_fills, timestamp=exec_ts)
            
            self.realized_trades.append({
                "timestamp": exec_ts,
                "side": side,
                "qty": filled_qty,
                "entry_price": avg_entry_price,
                "exit_price": vwap_exec,
                "pnl": realized_pnl,
                "won": realized_pnl > 0.0
            })

        elif side == "SELL_NO":
            revenue = total_usd - gas - total_taker_fee
            self._cash_balance += revenue
            purchase_cost = filled_qty * self.entry_prices["NO"]
            realized_pnl = revenue - purchase_cost
            avg_entry_price = self.entry_prices["NO"]

            self.positions["NO"] -= filled_qty
            if self.positions["NO"] <= 1e-9:
                self.positions["NO"] = 0.0
                self.entry_prices["NO"] = 0.0
            self.shadow_book.paper_execute(0.0, filled_qty, is_bid=exec_is_bid, fills=level_fills, timestamp=exec_ts)
            
            self.realized_trades.append({
                "timestamp": exec_ts,
                "side": side,
                "qty": filled_qty,
                "entry_price": avg_entry_price,
                "exit_price": vwap_exec,
                "pnl": realized_pnl,
                "won": realized_pnl > 0.0
            })
            
        # Auto-merge positions to align with Polymarket blockchain cash settlements
        self._merge_positions()

        # Compute mid-price for consistent portfolio MTM, independent of which
        # side triggered the call.  Using the execution-side price (p_market) as the
        # YES reference caused the MTM to flip between bid and ask depending on
        # whether the trade was on YES or NO, producing artificial capital swings.
        top_bid_mtm, top_ask_mtm = self.shadow_book.get_market_top_of_book()
        if top_bid_mtm and top_ask_mtm:
            current_yes_price = 0.5 * (top_bid_mtm[0] + top_ask_mtm[0])
        elif top_bid_mtm:
            current_yes_price = top_bid_mtm[0]
        elif top_ask_mtm:
            current_yes_price = top_ask_mtm[0]
        else:
            current_yes_price = p_market if "YES" in side else (1.0 - p_market)
        self.recorder.record_trade(
            timestamp=context_state.get("timestamp", time.time()),
            side=side,
            qty=filled_qty,
            vwap=vwap_exec,
            p_market=p_market,
            expected_slippage_bps=expected_slippage_bps,
            realized_slippage_bps=realized_slippage_bps,
            ev=ev,
            strike=context_state.get("strike_price", 0.0),
            resolved_won=bool(realized_pnl > 0.0),
            pnl=realized_pnl,
            capital=self._cash_balance + self.get_portfolio_value(current_yes_price)
        )
        
        logger.info(
            f"[MockClient] Executed {side} | Qty: {filled_qty:.2f} | Avg Price: ${vwap_exec:.4f} | "
            f"Slippage: {realized_slippage_bps:.2f} bps | realized PnL: ${realized_pnl:+.2f} | "
            f"Cash: ${self._cash_balance:.2f}"
        )
        
        return {
            "success": True,
            "side": side,
            "qty": filled_qty,
            "price": vwap_exec,
            "realized_slippage_bps": realized_slippage_bps,
            "pnl": realized_pnl
        }

    def get_portfolio_value(self, current_yes_price: float) -> float:
        """Returns the mark-to-market value of open positions."""
        val = 0.0
        # MTM of YES contracts
        val += self.positions["YES"] * current_yes_price
        # MTM of NO contracts (complementary pricing)
        val += self.positions["NO"] * (1.0 - current_yes_price)
        return val

    def adjust_settlement(self, delta_cash: float, timestamp: float, strike: float,
                          official_up: bool, reason: str = "") -> None:
        """Correct a booked settlement to what the venue actually paid.

        Settlement is booked the moment the cycle expires, from our own reconstruction of
        the resolution price. The venue resolves a little later. When the two disagree the
        venue is right by definition, so the difference is applied to cash and written as
        its own SETTLE_ADJUST row, leaving the original booking visible in the ledger.
        """
        if abs(delta_cash) < 1e-12:
            return
        self._cash_balance += delta_cash
        self.recorder.record_trade(
            timestamp=timestamp,
            side="SETTLE_ADJUST",
            qty=abs(delta_cash),
            vwap=1.0 if official_up else 0.0,
            p_market=1.0 if official_up else 0.0,
            expected_slippage_bps=0.0,
            realized_slippage_bps=0.0,
            ev=0.0,
            strike=strike,
            resolved_won=official_up,
            pnl=delta_cash,
            capital=self._cash_balance
        )
        self.realized_trades.append({
            "timestamp": timestamp, "side": "SETTLE_ADJUST", "qty": abs(delta_cash),
            "entry_price": 0.0, "exit_price": 1.0 if official_up else 0.0,
            "pnl": delta_cash, "won": delta_cash > 0, "reason": reason,
        })
        logger.warning(f"[MockClient] Settlement corrected to the official outcome "
                       f"({'UP' if official_up else 'DOWN'}): {delta_cash:+.2f} USD. {reason}")

    def settle_positions(self, settlement_price: float, strike_price: float, timestamp: float) -> dict:
        """
        Settles all remaining holdings at expiration and resets contracts to zero.

        Returns a dict with a full breakdown:
        {
            "total_payout": float,       # gross cash received
            "net_pnl":      float,       # payout minus entry cost minus gas fees
            "yes": {                     # None if no YES position was open
                "qty": float,
                "entry_price": float,
                "payoff_per_contract": float,   # 1.0 or 0.0
                "gross_payoff": float,
                "cost_basis": float,
                "pnl": float,
                "won": bool
            } | None,
            "no": {                      # None if no NO position was open
                ...same fields...
            } | None,
        }
        """
        gas = self.config.arbitrage.GAS_FEE_USD
        total_payout = 0.0
        net_pnl = 0.0
        yes_summary = None
        no_summary = None

        # 1. Settle YES positions
        if self.positions["YES"] > 0.0:
            won = settlement_price >= strike_price   # the rule: Up if >= the strike
            payoff_per_contract = 1.0 if won else 0.0

            qty = self.positions["YES"]
            gross_payoff = qty * payoff_per_contract
            cost_basis = qty * self.entry_prices["YES"]
            pnl = gross_payoff - cost_basis - gas

            self._cash_balance += gross_payoff
            total_payout += gross_payoff
            net_pnl += pnl

            yes_summary = {
                "qty": qty,
                "entry_price": self.entry_prices["YES"],
                "payoff_per_contract": payoff_per_contract,
                "gross_payoff": gross_payoff,
                "cost_basis": cost_basis,
                "pnl": pnl,
                "won": won,
            }

            self.recorder.record_trade(
                timestamp=timestamp,
                side="SETTLE_YES",
                qty=qty,
                vwap=payoff_per_contract,
                p_market=payoff_per_contract,
                expected_slippage_bps=0.0,
                realized_slippage_bps=0.0,
                ev=0.0,
                strike=strike_price,
                resolved_won=won,
                pnl=pnl,
                capital=self._cash_balance
            )
            
            self.realized_trades.append({
                "timestamp": timestamp,
                "side": "SETTLE_YES",
                "qty": qty,
                "entry_price": self.entry_prices["YES"],
                "exit_price": payoff_per_contract,
                "pnl": pnl,
                "won": won
            })
            
            self.positions["YES"] = 0.0
            self.entry_prices["YES"] = 0.0

        # 2. Settle NO positions
        if self.positions["NO"] > 0.0:
            won = settlement_price < strike_price
            payoff_per_contract = 1.0 if won else 0.0

            qty = self.positions["NO"]
            gross_payoff = qty * payoff_per_contract
            cost_basis = qty * self.entry_prices["NO"]
            pnl = gross_payoff - cost_basis - gas

            self._cash_balance += gross_payoff
            total_payout += gross_payoff
            net_pnl += pnl

            no_summary = {
                "qty": qty,
                "entry_price": self.entry_prices["NO"],
                "payoff_per_contract": payoff_per_contract,
                "gross_payoff": gross_payoff,
                "cost_basis": cost_basis,
                "pnl": pnl,
                "won": won,
            }

            self.recorder.record_trade(
                timestamp=timestamp,
                side="SETTLE_NO",
                qty=qty,
                vwap=payoff_per_contract,
                p_market=payoff_per_contract,
                expected_slippage_bps=0.0,
                realized_slippage_bps=0.0,
                ev=0.0,
                strike=strike_price,
                resolved_won=won,
                pnl=pnl,
                capital=self._cash_balance
            )
            
            self.realized_trades.append({
                "timestamp": timestamp,
                "side": "SETTLE_NO",
                "qty": qty,
                "entry_price": self.entry_prices["NO"],
                "exit_price": payoff_per_contract,
                "pnl": pnl,
                "won": won
            })
            
            self.positions["NO"] = 0.0
            self.entry_prices["NO"] = 0.0

        return {
            "total_payout": total_payout,
            "net_pnl": net_pnl,
            "yes": yes_summary,
            "no": no_summary,
        }


    async def process_instruction(self, instruction: OrderInstruction, context_state: Dict[str, Any]) -> Dict[str, Any]:
        """Executes a NEW instruction as an IOC against the shadow book. There are no
        resting orders, so nothing else is accepted."""
        if instruction.action != "NEW":
            return {"success": False, "reason": f"UNSUPPORTED_{instruction.action}"}
        return await self._execute_trade_internal(
            side=instruction.side, qty=instruction.qty, price=instruction.price, ev=0.0,
            expected_slippage_bps=0.0, context_state=context_state)


def sample_latency(config: SystemConfig) -> float:
    """Signal-to-match delay in seconds: lognormal around the median, capped."""
    a = config.arbitrage
    ms = a.PAPER_LATENCY_MEDIAN_MS * math.exp(a.PAPER_LATENCY_SIGMA * random.gauss(0.0, 1.0))
    return min(ms, a.PAPER_LATENCY_MAX_MS) / 1000.0


def probe_fill(book: ShadowOrderBook, side: str, qty: float, limit: float, fee_rate: float):
    """What an IOC BUY would fill now, consuming nothing: (qty, contract vwap, fee per contract).
    `limit` is in YES terms, as in OrderInstruction (BUY_NO takes YES bids >= limit)."""
    buy_yes = side == "BUY_YES"
    filled = cost = fee = 0.0
    for p, q in (book.get_sorted_asks() if buy_yes else book.get_sorted_bids()):
        if (p > limit if buy_yes else p < limit) or filled >= qty - 1e-9:
            break
        f = min(qty - filled, q)
        filled += f
        cost += f * (p if buy_yes else 1.0 - p)
        fee += f * fee_rate * p * (1.0 - p)
    return filled, (cost / filled if filled else 0.0), (fee / filled if filled else 0.0)


PROBE_DELAYS = (0.0, 0.25, 1.0, 2.0)


class PaperOrderQueue:
    """Paper orders meet the book a sampled latency after their signal, as it is then.

    `step(now)` runs on every book update, after the book is applied and before new signals:
    due orders execute (awaited, so fills are in V_cons before the next tick) and each signal
    is also probed at PROBE_DELAYS — the same IOC priced at those latencies, nothing consumed.
    Probes are written to probes.csv with the outcome once the cycle settles, so one day of
    paper says how much edge is left at each latency.
    """

    def __init__(self, client: MockExecutionClient, config: SystemConfig):
        self.client, self.config = client, config
        self.orders: List[tuple] = []       # (due, instr, ctx, expiry, on_done, latency)
        self.probes: List[tuple] = []       # (due, signal_ts, delay, instr, expiry)
        self.done: Dict[float, list] = {}   # expiry -> probe result rows
        self.last_latency: Optional[float] = None
        self.fills = self.unfilled = 0      # dashboard health counters

    @property
    def busy(self) -> bool:
        return bool(self.orders)

    def submit(self, instr: OrderInstruction, ctx: Dict[str, Any], now: float, expiry: float, on_done) -> None:
        lat = sample_latency(self.config)
        self.orders.append((now + lat, instr, ctx, expiry, on_done, lat))
        self.probes += [(now + d, now, d, instr, expiry) for d in PROBE_DELAYS]
        self._run_probes(now)               # the 0 ms probe sees the signal's own book

    def _run_probes(self, now: float) -> None:
        due = [p for p in self.probes if p[0] <= now]
        self.probes = [p for p in self.probes if p[0] > now]
        rate = self.config.arbitrage.TAKER_FEE_MULTIPLIER
        for _, sig_ts, d, instr, expiry in due:
            q, vwap, fee = (0.0, 0.0, 0.0) if now >= expiry else \
                probe_fill(self.client.shadow_book, instr.side, instr.qty, instr.price, rate)
            self.done.setdefault(expiry, []).append(
                [sig_ts, expiry, instr.side, instr.price, instr.qty, int(d * 1000), round(now - sig_ts, 3), q, vwap, fee])

    async def step(self, now: float) -> None:
        self._run_probes(now)
        due = sorted((o for o in self.orders if o[0] <= now), key=lambda o: o[0])
        self.orders = [o for o in self.orders if o[0] > now]
        for _, instr, ctx, expiry, on_done, lat in due:
            res = ({"success": False, "reason": "EXPIRED"} if now >= expiry
                   else await self.client.process_instruction(instr, dict(ctx, timestamp=now)))
            self.last_latency = lat
            if res.get("success"):
                self.fills += 1
            else:
                self.unfilled += 1
            on_done(instr, res, lat)

    def drop(self, on_done_reason: str = "ROLLOVER") -> None:
        """New market: the old book is gone, so pending orders cannot fill."""
        for _, instr, _, _, on_done, lat in self.orders:
            on_done(instr, {"success": False, "reason": on_done_reason}, lat)
        self.orders, self.probes = [], []

    def settle(self, expiry: float, up: bool, log_dir: str) -> None:
        """Write the cycle's probes with their payoff (1 if the side bought won, else 0)."""
        rows = self.done.pop(expiry, [])
        if not rows:
            return
        path = os.path.join(log_dir, "probes.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["signal_ts", "expiry", "side", "limit", "qty", "delay_ms", "probe_lag",
                            "fill_qty", "vwap", "fee", "payoff"])
            for r in rows:
                w.writerow(r + [1.0 if (r[2] == "BUY_YES") == up else 0.0])
