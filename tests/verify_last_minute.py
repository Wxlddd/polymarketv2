"""The last-minute rule: when it trades, how much, and that the fill settles.

    PYTHONPATH=. uv run python tests/verify_last_minute.py
"""
import asyncio
import random

from config.settings import SystemConfig
from src.core.market_context import MarketContext
from src.execution.clients import MockExecutionClient
from src.execution.engine import ExecutionEngine
from src.execution.shadow_book import ShadowOrderBook

BIDS = [(0.45, 1000.0), (0.44, 2000.0)]
ASKS = [(0.47, 60.0), (0.48, 1500.0)]


class _Rec:
    def __init__(self):
        self.rows = []

    def record_trade(self, **k):
        self.rows.append(k)

    def record_signal(self, *a, **k):
        pass


def ctx(t, tau):
    return MarketContext(timestamp=t, spot_price=100.0, strike_price=100.0, tau_seconds=tau,
                         volatility=0.0, ofi=0.0, bids_l2=BIDS, asks_l2=ASKS)


async def main():
    random.seed(0)
    cfg = SystemConfig()
    book = ShadowOrderBook()
    book.update_book(BIDS, ASKS, is_snapshot=True)
    client = MockExecutionClient(cfg, _Rec(), book)
    client.is_backtest = True
    engine = ExecutionEngine(client, cfg)
    r = engine.execution_router
    edge = r.edge

    # 0. A delta updates the level it names and leaves the rest of the book alone. The
    #    backtester once treated every update as a snapshot and replayed a one-level book.
    probe = ShadowOrderBook()
    probe.update_book(BIDS, ASKS, is_snapshot=True)
    probe.update_book([(0.45, 900.0)], [], is_snapshot=False)
    assert probe.get_sorted_bids() == [(0.45, 900.0), (0.44, 2000.0)], probe.get_sorted_bids()
    assert len(probe.get_sorted_asks()) == 2
    print("[OK] a delta keeps the levels it does not name")

    # 1. Outside the final minute, or with no probability, nothing happens.
    assert engine.evaluate_and_route(ctx(0.0, 120.0), p_hat=0.99) == []
    assert engine.evaluate_and_route(ctx(0.0, 30.0), p_hat=None) == []
    assert engine.evaluate_and_route(ctx(0.0, r.tau_min - 1), p_hat=0.99) == []
    print("[OK] silent outside [tau_min, tau_max] and without a probability")

    # 2. Inside the window but under the edge: nothing.
    assert engine.evaluate_and_route(ctx(0.0, 30.0), p_hat=0.47 + edge - 0.01) == []
    assert engine.evaluate_and_route(ctx(0.0, 30.0), p_hat=0.45 - edge + 0.01) == []
    print(f"[OK] no trade when |p - touch| <= {edge}")

    # 3. Model far above the ask: buy YES at the ask; far below the bid: buy NO against the bid.
    (i,) = engine.evaluate_and_route(ctx(0.0, 30.0), p_hat=0.47 + edge + 0.01)
    assert (i.action, i.side, i.price, i.qty) == ("NEW", "BUY_YES", 0.47, r.max_qty), i
    r.reset()
    (j,) = engine.evaluate_and_route(ctx(0.0, 30.0), p_hat=0.45 - edge - 0.01)
    assert (j.side, j.price) == ("BUY_NO", 0.45), j
    print("[OK] BUY_YES at the ask / BUY_NO against the bid when the edge is exceeded")

    # 4. Entry cap and spacing.
    r.reset()
    fired = [engine.evaluate_and_route(ctx(t, 30.0), p_hat=0.99) for t in (0.0, 0.5, 1.0, 2.0, 3.0)]
    assert [len(f) for f in fired] == [1, 0, 1, 1, 0], [len(f) for f in fired]
    engine.reset()
    assert engine.evaluate_and_route(ctx(10.0, 30.0), p_hat=0.99), "reset must re-arm the next cycle"
    print(f"[OK] at most {r.max_entries} entries a cycle, >= {r.min_gap_sec}s apart, re-armed on reset")

    # 5. The IOC walks the book up to the limit only: 60 at 0.47, nothing at 0.48.
    res = await client.process_instruction(i, {"timestamp": 0.0, "strike_price": 100.0, "volatility": 0.0})
    assert res["success"] and abs(res["qty"] - 60.0) < 1e-9, res
    assert client.get_position_size("YES") == 60.0
    print("[OK] IOC fills only what rests at or better than the limit (60 of 100)")

    # 6. Held to expiry and settled: YES wins -> +60 cash.
    cash = client.cash_balance
    client.settle_positions(settlement_price=101.0, strike_price=100.0, timestamp=300.0)
    assert abs(client.cash_balance - (cash + 60.0)) < 1e-9 and client.get_position_size("YES") == 0.0
    print("[OK] position held to expiry settles at 1.00 per contract")

    # 7. Latency: the order meets the book as it is when it arrives, not the signal's book,
    #    and probes price the same IOC at each delay without consuming anything.
    import os, csv, tempfile
    from src.execution.clients import PaperOrderQueue, PROBE_DELAYS
    book = ShadowOrderBook()                  # fresh book: section 5 consumed the 0.47 level
    book.update_book(BIDS, ASKS, is_snapshot=True)
    client.shadow_book = book
    q = PaperOrderQueue(client, cfg)
    got = []
    q.submit(i, {"strike_price": 100.0, "volatility": 0.0}, 0.0, 300.0, lambda ins, res, lat: got.append((res, lat)))
    assert q.busy and not got
    book.update_book([], [(0.47, 0.0)], is_snapshot=False)      # the 0.47 ask is gone meanwhile
    await q.step(5.0)                                            # past every latency and probe
    (res, lat), = got
    assert not q.busy and 0.0 < lat <= cfg.arbitrage.PAPER_LATENCY_MAX_MS / 1000
    assert not res["success"] and res["reason"] == "IOC_FILL_TOO_SMALL", res
    d = tempfile.mkdtemp()
    q.settle(300.0, True, d)
    rows = list(csv.DictReader(open(os.path.join(d, "probes.csv"))))
    assert [int(r["delay_ms"]) for r in rows] == [int(x * 1000) for x in PROBE_DELAYS]
    assert float(rows[0]["fill_qty"]) == 60.0 and float(rows[-1]["fill_qty"]) == 0.0, rows
    assert abs(float(rows[0]["fee"]) - cfg.arbitrage.TAKER_FEE_MULTIPLIER * 0.47 * 0.53) < 1e-12
    print("[OK] delayed order meets the later book; probes: 60 at 0 ms, nothing once the ask left")

    print("\n=== Last-minute rule verified ===")


if __name__ == "__main__":
    asyncio.run(main())
