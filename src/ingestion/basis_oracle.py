"""The Chainlink oracle rebuilt from Binance, for when the Chainlink feed is not available.

PolyBolt has refused the Chainlink channel without a Data Streams key since 2026-12-21. The strike
Polymarket publishes for every cycle (priceToBeat) is itself a Chainlink average, over the minute
before the start, so it says how far Chainlink sits from Binance in that minute:

    basis        = priceToBeat / average of binance(s - DELTA) over the strike minute
    chainlink(s) ~ binance(s - DELTA) * basis

The oracle trails Binance by ~DELTA, so at time t it is known up to t + DELTA. On 1643 recorded
cycles this gave the venue's outcome in 99.5% of them; backtest in scratch/nowcast_bt.py ("basis35").
"""
import asyncio
import logging
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

logger = logging.getLogger("BasisOracle")

DELTA = 3.0          # seconds the oracle trails Binance; fixed on 2026-12-15..18, see nowcast_bt.py
GRID_SEC = 0.5
MAX_GAP_SEC = 10.0   # a longer hole in Binance makes the averages unknown
MAX_AGE_SEC = 2.0    # no signal on an older Binance price
WINDOW_SEC = 60.0


def basis_from_strike(raw, strike: float, cycle_start: float) -> Optional[float]:
    """Oracle / Binance ratio over the strike minute. `raw` is the time-sorted Binance series
    [(time, price)] on GRID_SEC; None when it does not cover the minute."""
    t0, t1 = cycle_start - WINDOW_SEC - DELTA, cycle_start - DELTA
    win = [(t, p) for t, p in raw if t0 <= t < t1]
    if not win or strike <= 0.0:
        return None
    edges = [t0] + [t for t, _ in win] + [t1]
    if max(b - a for a, b in zip(edges, edges[1:])) > MAX_GAP_SEC:
        return None
    return strike * len(win) / sum(p for _, p in win)


def signal_ticks(raw, basis: float, t: float, price: float) -> Tuple[List[Tuple[float, float]], float]:
    """(oracle ticks, time up to which they are known) for twap.last_minute_probability at time t.
    Uses nothing after t: the last tick is Binance's price now, which the oracle reaches at t + DELTA."""
    ticks = [(s + DELTA, p * basis) for s, p in raw if s < t]
    return ticks + [(t + DELTA, price * basis)], t + DELTA


class BasisOracleFeed:
    """Stands in for ChainlinkSpotFeed (same attributes). `ticks` is empty until a strike has
    calibrated the basis, so nothing is priced or settled on uncalibrated Binance."""

    def __init__(self, binance):
        self.binance = binance
        self.basis: Optional[float] = None
        # Not the Binance feed's own deque: at hundreds of ticks a second that holds a minute or two
        self.raw: Deque[Tuple[float, float]] = deque(maxlen=int(1200 / GRID_SEC))
        self._task: Optional[asyncio.Task] = None

    @property
    def price(self) -> Optional[float]:
        """The level now (the oracle DELTA from now). Plain Binance before the first strike: display only."""
        p = self.binance.price
        return None if p is None else p * (self.basis or 1.0)

    @property
    def last_updated(self) -> float:
        return self.binance._last_updated

    @property
    def is_connected(self) -> bool:
        return self.binance.is_connected

    @property
    def ticks(self) -> List[Tuple[float, float]]:
        return [(s + DELTA, p * self.basis) for s, p in self.raw] if self.basis else []

    def set_strike(self, strike: float, cycle_start: float) -> Optional[float]:
        """Calibrate on the published strike of the cycle in progress. None = Binance had a hole
        in the strike minute: the cycle must not be traded."""
        self.basis = basis_from_strike(self.raw, strike, cycle_start)
        return self.basis

    def signal(self, t: float) -> Tuple[List[Tuple[float, float]], float]:
        if not self.basis or self.binance.price is None or t - self.last_updated > MAX_AGE_SEC:
            return [], t
        return signal_ticks(self.raw, self.basis, t, self.binance.price)

    def get_last_tick_before(self, t: float) -> Optional[Tuple[float, float]]:
        return next((x for x in reversed(self.ticks) if x[0] < t), None)

    def get_first_tick_after(self, t: float) -> Optional[Tuple[float, float]]:
        return next((x for x in self.ticks if x[0] >= t), None)

    async def start(self) -> None:
        self._task = asyncio.create_task(self._sample())
        logger.warning("[BasisOracle] No CHAINLINK_API_KEY: oracle rebuilt from Binance and the published strike.")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _sample(self) -> None:
        while True:
            now = time.time()
            if self.binance.price is not None and now - self.last_updated <= MAX_AGE_SEC:
                self.raw.append((now, self.binance.price))
            await asyncio.sleep(GRID_SEC - now % GRID_SEC)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.core.twap import last_minute_probability, strike_price

    # Binance walks; the "true" oracle is Binance 3 s ago, 0.1% higher.
    import random
    rng = random.Random(1)
    E, px, raw = 1_797_000_000.0, 45_000.0, []
    for i in range(1000):
        raw.append((E - 500 + i * GRID_SEC, px)); px += rng.gauss(0, 2)
    truth = [(t + DELTA, p * 1.001) for t, p in raw]
    k = strike_price(truth, E - 300)
    b = basis_from_strike(raw, k, E - 300)
    assert abs(b - 1.001) < 1e-6, b
    # Same probability as with the true oracle, and nothing after t is used
    t = E - 30.0
    now = [p for s, p in raw if s <= t][-1]
    ticks, te = signal_ticks(raw, b, t, now)
    p = last_minute_probability(ticks, k, te, E)
    assert abs(p - last_minute_probability([x for x in truth if x[0] <= te], k, te, E)) < 1e-3
    assert (ticks, te) == signal_ticks([x for x in raw if x[0] <= t], b, t, now)
    # A hole in the strike minute, or no data there: no basis
    assert basis_from_strike([x for x in raw if not E - 350 < x[0] < E - 335], k, E - 300) is None
    assert basis_from_strike(raw[600:], k, E - 300) is None
    print("[OK] basis from the strike, no look-ahead, no basis on a gap")
