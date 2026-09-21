"""Last-minute taker: the only trading rule.

Market making was removed after the September data (all under the TWAP rules) showed the
passive side losing ~6 cents per contract to expiry in the 0.10-0.90 band, and following
the aggressor losing ~2 cents after fee and latency. What survived a backtest is taking
the book inside the final minute when the TWAP-aware probability disagrees with it by a
wide margin, and holding to expiry (scratch/lastmin_bt.py).
"""
import logging
from typing import List, Optional

from config.settings import SystemConfig
from src.core.interfaces import IExecutionClient, OrderInstruction
from src.core.market_context import MarketContext

logger = logging.getLogger("LastMinute")


class LastMinuteRouter:
    """IOC at the touch when |p - touch| > edge, tau inside [tau_min, tau_max].

    At most `max_entries` per cycle, at least `min_gap_sec` apart (the backtest evaluated
    once a second), each for up to `max_qty` contracts. Positions are held to settlement:
    there is nothing to unwind and no resting order to cancel.
    """
    __slots__ = ('edge', 'tau_min', 'tau_max', 'max_qty', 'max_entries', 'min_gap_sec',
                 'min_order_usd', 'entries', 'last_entry_ts', 'last_p')

    def __init__(self, edge=0.25, tau_min=5.0, tau_max=58.0, max_qty=100.0, max_entries=3,
                 min_gap_sec=1.0, min_order_usd=1.0):
        self.edge = edge
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.max_qty = max_qty
        self.max_entries = max_entries
        self.min_gap_sec = min_gap_sec
        self.min_order_usd = min_order_usd
        self.reset()

    def reset(self) -> None:
        self.entries = 0
        self.last_entry_ts = float("-inf")
        self.last_p: Optional[float] = None

    def evaluate(self, p: Optional[float], context: MarketContext) -> List[OrderInstruction]:
        self.last_p = p
        if p is None or not context.bids_l2 or not context.asks_l2:
            return []
        if not (self.tau_min <= context.tau_seconds <= self.tau_max):
            return []
        if self.entries >= self.max_entries or context.timestamp - self.last_entry_ts < self.min_gap_sec:
            return []
        bid, ask = context.bids_l2[0][0], context.asks_l2[0][0]
        if p - ask > self.edge:
            instr = OrderInstruction("NEW", "BUY_YES", ask, self.max_qty, "", "LASTMIN")
            px = ask
        elif bid - p > self.edge:
            # Buying NO at 1 - bid; the IOC limit is the YES bid it consumes.
            instr = OrderInstruction("NEW", "BUY_NO", bid, self.max_qty, "", "LASTMIN")
            px = 1.0 - bid
        else:
            return []
        if self.max_qty * px < self.min_order_usd:
            return []
        self.entries += 1
        self.last_entry_ts = context.timestamp
        return [instr]


class ExecutionEngine:
    """Wraps the router with the client; `p_hat` is the last-minute probability for the tick
    (None outside the final minute), computed by the caller from the oracle ticks."""
    __slots__ = ('client', 'execution_router')

    def __init__(self, client: IExecutionClient, config: SystemConfig):
        self.client = client
        c = config.last_minute
        self.execution_router = LastMinuteRouter(
            edge=c.EDGE, tau_min=c.TAU_MIN_SEC, tau_max=c.TAU_MAX_SEC, max_qty=c.MAX_QTY,
            max_entries=c.MAX_ENTRIES, min_order_usd=config.arbitrage.MIN_ORDER_USD)

    def reset(self) -> None:
        self.execution_router.reset()

    def evaluate_and_route(self, context: MarketContext, p_hat: Optional[float] = None) -> List[OrderInstruction]:
        return self.execution_router.evaluate(p_hat, context)
