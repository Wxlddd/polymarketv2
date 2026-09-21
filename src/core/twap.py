"""How Polymarket's btc-updown contracts are actually defined.

The resolution source is Chainlink's `btc-usd-twap-60s` stream, and the published strike
(event.eventMetadata.priceToBeat) is the time-weighted average of the oracle over the 60s
BEFORE the cycle starts. Checked against 50 official strikes: median error 0.28 USD for
this formula, versus 11.87 USD for the first print after cycle start that the bot used.
A cycle's settlement price is the next cycle's strike, i.e. the same average over the 60s
before expiry.

The contract therefore pays "average of the last minute > average of the minute before the
start", not "spot at expiry > spot at start". Booking against point prices put the wrong
outcome on 14 of 83 settlements in one session.
"""
from bisect import bisect_left, bisect_right
from math import erf, sqrt
from statistics import pstdev
from typing import Optional, Sequence, Tuple

WINDOW_SEC = 60.0
# The oracle prints about once a second (p99.9 gap ~8 s on recorded sessions). A longer
# silence inside a window is a feed outage, and averaging the stale price across it gave
# a strike 13 USD off the published one.
MAX_GAP_SEC = 10.0
# The TWAP rules apply to cycles starting at or after 2026-08-07 00:00 UTC (bisected on
# Gamma: 23:55 on Aug 6 is the last cycle on point prices). Before that, strike and
# settlement were the first oracle print at or after the boundary (57/61 official outcomes
# on May data, vs 54/61 for the TWAP).
TWAP_SINCE = 1_786_060_800.0


def _point_price(ticks, t: float, times=None) -> Optional[float]:
    if times is None:
        times = [x for x, _ in ticks]
    i = bisect_left(times, t)
    return ticks[i][1] if i < len(times) else None


def oracle_twap(ticks: Sequence[Tuple[float, float]], t0: float, t1: float,
                times: Optional[Sequence[float]] = None,
                max_gap: float = MAX_GAP_SEC) -> Optional[float]:
    """Time-weighted average of the oracle step function over [t0, t1).

    `ticks` is a time-sorted sequence of (timestamp, price). The price in force at t0 is the
    last print at or before t0, so a print is needed before the window starts; without one
    the value is unknown and None is returned rather than a guess. The same goes for any
    stretch longer than `max_gap` without a print inside the window. Pass `times` (the
    timestamps alone) when calling repeatedly on a long series, so they are not rebuilt.
    """
    if t1 <= t0 or not ticks:
        return None
    if times is None:
        times = [t for t, _ in ticks]
    i = bisect_right(times, t0) - 1
    if i < 0 or t0 - times[i] > max_gap:
        return None
    j = bisect_right(times, t1) - 1          # last print at or before the window end
    if t1 - times[j] > max_gap or any(times[k + 1] - times[k] > max_gap for k in range(i, j)):
        return None
    acc = 0.0
    t = t0
    while t < t1:
        nxt = times[i + 1] if i + 1 < len(times) and times[i + 1] < t1 else t1
        acc += ticks[i][1] * (nxt - t)
        t = nxt
        i += 1
        if i >= len(times):
            acc += ticks[-1][1] * (t1 - t) if t < t1 else 0.0
            t = t1
    return acc / (t1 - t0)


def strike_price(ticks, cycle_start: float, times=None) -> Optional[float]:
    """The official priceToBeat: the oracle TWAP over the minute before the cycle starts."""
    if cycle_start < TWAP_SINCE:
        return _point_price(ticks, cycle_start, times)
    return oracle_twap(ticks, cycle_start - WINDOW_SEC, cycle_start, times)


def settlement_price(ticks, expiry: float, times=None) -> Optional[float]:
    """The price the cycle resolves on: the oracle TWAP over the minute before expiry."""
    if expiry <= TWAP_SINCE:
        return _point_price(ticks, expiry, times)
    return oracle_twap(ticks, expiry - WINDOW_SEC, expiry, times)


def contract_terms(strike: float, spot: float, tau_sec: float,
                   realized_avg: Optional[float]) -> Tuple[float, float]:
    """Map the TWAP contract onto a plain "spot at T > K" question a pricer can answer.

    Returns (effective_strike, effective_tau). With the settlement averaging the final
    minute, what matters is the variance of that average, not of the spot at expiry:

      tau >= 60s  nothing of the final average is fixed yet; its variance is that of the
                  spot out to T-60 plus a third of the last minute:  tau_eff = tau - 40
      tau <  60s  a fraction w = (60 - tau)/60 of the average is already realised at A, the
                  remainder is the mean of the path over tau seconds (variance tau/3), so
                  TWAP > K  <=>  M > (K - w*A)/(1 - w)  with  tau_eff = tau/3

    The two branches agree at tau = 60 (tau_eff = 20).
    """
    if tau_sec >= WINDOW_SEC or realized_avg is None:
        return strike, max(tau_sec - 40.0, 0.0) if tau_sec >= WINDOW_SEC else tau_sec / 3.0
    w = (WINDOW_SEC - tau_sec) / WINDOW_SEC
    if w >= 1.0 - 1e-9:
        return strike, 0.0
    k_eff = (strike - w * realized_avg) / (1.0 - w)
    return k_eff, tau_sec / 3.0


def last_minute_probability(ticks, strike: float, t: float, expiry: float,
                            times=None, stale_sec: float = 10.0) -> Optional[float]:
    """P(settlement TWAP >= strike) inside the final minute, from the oracle alone.

    The realised part of the average is fixed; the rest is the mean of a driftless path
    starting at the last print, ~N(S, sigma^2 * tau / 3). sigma is the std of 1 s oracle
    changes over the 5 minutes before the final minute. This is the model the last-minute
    backtest was run with (scratch/lastmin_bt.py); keep them identical.
    """
    tau = expiry - t
    if not 0.0 < tau < WINDOW_SEC or not ticks:
        return None
    if times is None:
        times = [x for x, _ in ticks]
    j = bisect_right(times, t) - 1
    if j < 0 or t - times[j] > stale_sec:
        return None
    grid = []
    for k in range(300):
        i = bisect_right(times, expiry - 360.0 + k) - 1
        if i < 0:
            return None
        grid.append(ticks[i][1])
    sigma = pstdev([b - a for a, b in zip(grid, grid[1:])])
    if sigma <= 0.0:
        return None
    realized = oracle_twap(ticks, expiry - WINDOW_SEC, t, times)
    if realized is None and tau < WINDOW_SEC - 1e-9:
        return None                          # part of the average is unknown
    k_eff, tau_eff = contract_terms(strike, ticks[j][1], tau, realized)
    z = (ticks[j][1] - k_eff) / (sigma * sqrt(tau_eff)) if tau_eff > 0 else (1e9 if ticks[j][1] >= k_eff else -1e9)
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


if __name__ == "__main__":
    def dense(t0, t1, price):
        """One print a second, like the real feed; `price` maps t to a value."""
        return [(float(t), price(t)) for t in range(int(t0), int(t1))]

    # Constant price: every average is that price.
    flat = dense(0, 80, lambda t: 100.0)
    assert abs(oracle_twap(flat, 10.0, 70.0) - 100.0) < 1e-9

    # Step at t=30 from 100 to 110 over [0,60): half the time at each.
    step = dense(0, 61, lambda t: 100.0 if t < 30 else 110.0)
    assert abs(oracle_twap(step, 0.0, 60.0) - 105.0) < 1e-9

    # Needs a print at or before the window start.
    assert oracle_twap([(50.0, 1.0)], 0.0, 60.0) is None
    # A feed outage inside the window makes the average unknown, not stale.
    assert oracle_twap([(-1.0, 100.0), (0.0, 100.0), (30.0, 110.0)], 0.0, 60.0) is None
    assert oracle_twap([(-90.0, 100.0), (61.0, 110.0)], 0.0, 60.0) is None

    # Strike and settlement are the same window convention.
    t = TWAP_SINCE
    step2 = [(t + a, p) for a, p in step]
    assert strike_price(step2, t + 60.0) == oracle_twap(step2, t, t + 60.0)
    assert settlement_price(step2, t + 60.0) == oracle_twap(step2, t, t + 60.0)

    # Continuity of the effective horizon at the start of the final minute.
    _, a = contract_terms(100.0, 100.0, 60.0, None)
    _, b = contract_terms(100.0, 100.0, 59.999, 100.0)
    assert abs(a - b) < 1e-2, (a, b)

    # Half the final minute realised above the strike lowers the bar for the rest.
    k_eff, _ = contract_terms(100.0, 100.0, 30.0, 104.0)
    assert k_eff < 100.0, k_eff        # (100 - 0.5*104)/0.5 = 96
    assert abs(k_eff - 96.0) < 1e-9
    # Before the switch, strike and settlement are point prices at the boundary.
    old = [(0.0, 100.0), (30.0, 110.0), (61.0, 120.0)]
    assert strike_price(old, 60.0) == 120.0 and settlement_price(old, 60.0) == 120.0
    new = dense(TWAP_SINCE - 90, TWAP_SINCE + 1, lambda t: 100.0 if t < TWAP_SINCE - 30 else 110.0)
    assert abs(strike_price(new, TWAP_SINCE) - 105.0) < 1e-9
    # Last-minute probability: a random walk around 100 with a strike of 100.
    import random
    random.seed(1)
    E = TWAP_SINCE + 3600.0
    walk, px = [], 100.0
    for k in range(400):
        px += random.gauss(0, 1)
        walk.append((E - 400 + k, px))
    p_mid = last_minute_probability(walk, walk[-31][1], E - 30.0, E)
    assert p_mid is not None and 0.0 < p_mid < 1.0
    # Far below / above the strike with the average mostly realised: near-certain.
    assert last_minute_probability(walk, walk[-31][1] + 50, E - 30.0, E) < 0.01
    assert last_minute_probability(walk, walk[-31][1] - 50, E - 30.0, E) > 0.99
    assert last_minute_probability(walk, 100.0, E - 90.0, E) is None       # outside the minute
    print("[OK] twap, strike/settlement convention, and contract terms")
