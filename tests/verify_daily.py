"""The daily bot without a Chainlink key: never prices plain Binance against a Chainlink strike,
keeps the book while the oracle is uncalibrated, and settles on the venue's result.

    PYTHONPATH=. uv run python tests/verify_daily.py
"""
import asyncio
import os
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="daily_check_")
os.environ.update(LOG_DIR=TMP, CHAINLINK_API_KEY="", WEB_SERVER_ENABLED="False", DAILY_MODEL="brownian")

import daily_main
from config.settings import SystemConfig
from src.ingestion.basis_oracle import DELTA

BASIS = 1 - 13e-4        # the gap measured on 2027-01-01
BIDS, ASKS = [(0.47, 500.0)], [(0.49, 600.0)]


async def main():
    o = daily_main.DailyOrchestrator(SystemConfig())
    assert o.rebuilt
    now = time.time()
    start = int(now) // 300 * 300
    px = 49_000.0
    o.binance._price, o.binance._last_updated = px, now
    o.oracle.raw.extend((start - 70 + 0.5 * i, px) for i in range(int(2 * (now - start + 70))))
    o.event = {"slug": "x", "end": now + 1800.0, "K": px * BASIS, "yes": "y", "no": "n"}

    # Uncalibrated: no price, no tick recorded, but the snapshot is in the book
    await o._on_book(BIDS, ASKS, True, now)
    assert o._spot() is None and o._p is None
    assert o.book.get_market_top_of_book()[0] == (0.47, 500.0)

    # A published 5m strike calibrates it
    async def strike(slug):
        assert slug.endswith(f"-updown-5m-{int(time.time()) // 300 * 300}"), slug
        return None, px * BASIS
    o.venue.fetch_resolution = strike
    task = asyncio.create_task(o._basis_loop())
    await asyncio.sleep(0.05)
    task.cancel()
    assert abs(o._spot() - px * BASIS) < 1e-6, o._spot()

    # Price at the strike: 50%, also inside the averaging minute (plain Binance would say "up")
    seen = []
    o.model.p_up = lambda s, k, m: seen.append((s, k, m)) or 0.5
    o._prob(o._spot(), o.event, now)
    assert abs(seen[-1][0] - seen[-1][1]) < 1e-6
    o._prob(o._spot(), dict(o.event, end=now + 30.0), now)
    assert abs(seen[-1][0] - seen[-1][1]) < 1e-3 and abs(seen[-1][2] * 60 - (30.0 - DELTA) / 3) < 1e-6, seen[-1]

    # Settlement: venue result (Down), YES loses
    o.client.positions["YES"], o.client.entry_prices["YES"] = 100.0, 0.4
    cash = o.client.cash_balance
    answers = iter([(None, None), (False, None)])

    async def outcome(slug):
        return next(answers)
    o.venue.fetch_resolution = outcome
    real, daily_main.asyncio.sleep = asyncio.sleep, lambda s: real(0)
    try:
        await o._settle(dict(o.event, end=now - 10.0))
    finally:
        daily_main.asyncio.sleep = real
    assert o.client.positions["YES"] == 0.0 and o.client.cash_balance <= cash
    print("[OK] daily bot: calibrated oracle only, book kept, venue settlement")


asyncio.run(main())
