"""Paper trading on the daily "Bitcoin Up or Down on <date>" market.

Resolves on the Binance BTC/USDT 1m candle that opens at 12:00 ET: Up if its close is above the
previous day's. So the price is Binance, not Chainlink, and the 5m pipeline in main.py (TWAP
strike/settlement, oracle ticks) does not apply. This is a separate, smaller loop that reuses the
CLOB feed, shadow book, paper client, router and recorder.

    uv run python daily_main.py

Rule: inside the last DAILY_TAU_MAX_SEC, buy the side the model prefers when it beats the touch by
DAILY_EDGE, hold to settlement. Model: src/strategies/daily_model.py (DAILY_MODEL=fhs|brownian).
"""
import asyncio
import datetime as dt
import json
import logging
import sys
import time
from typing import Dict, Optional

import aiohttp

from config.settings import SystemConfig
from src.core.market_context import MarketContext
from src.execution.clients import MockExecutionClient
from src.execution.engine import LastMinuteRouter
from src.execution.shadow_book import ShadowOrderBook
from src.ingestion.binance_feed import BinanceSpotFeed
from src.ingestion.live_feeds import ClobOrderBookFeed
from src.ingestion.market_manager import MarketManager
from src.logging.recorder import DataRecorder
from src.strategies.daily_model import DailyModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("Daily")
HDR = {"User-Agent": "Mozilla/5.0"}
KLINES = "https://api.binance.com/api/v3/klines"


class DailyOrchestrator:
    def __init__(self, config: SystemConfig):
        self.config = config
        d = config.daily
        self.d = d
        self.recorder = DataRecorder(base_log_dir=config.LOG_DIR, strategy_name=f"daily_{d.MODEL}",
                                     run_id=f"live_{int(time.time())}", buffer_size=1000)
        self.binance = BinanceSpotFeed(config)
        self.book = ShadowOrderBook()
        self.client = MockExecutionClient(config, self.recorder, self.book)
        self.router = LastMinuteRouter(edge=d.EDGE, tau_min=d.TAU_MIN_SEC, tau_max=d.TAU_MAX_SEC,
                                       max_qty=d.MAX_QTY, max_entries=d.MAX_ENTRIES,
                                       min_order_usd=config.arbitrage.MIN_ORDER_USD)
        self.model = DailyModel(d.MODEL)
        self.venue = MarketManager(config)       # only for fetch_resolution
        self.closes: Dict[int, float] = {}       # candle open (s) -> close, closed candles only
        self.event: Optional[dict] = None
        self.clob: Optional[ClobOrderBookFeed] = None
        self._p: Optional[float] = None
        self._p_ts = 0.0
        self._tasks = []

    # ── data ────────────────────────────────────────────────────────────────
    async def _get(self, session, url):
        try:
            async with session.get(url, headers=HDR, timeout=15.0) as r:
                return await r.json() if r.status == 200 else None
        except Exception as e:
            log.warning(f"GET failed {url}: {e}")
            return None

    async def _load_klines(self, session, start_s: int) -> None:
        """Closed 1m candles from start_s to now (paged: Binance returns at most 1000)."""
        t = start_s * 1000
        while t < time.time() * 1000:
            rows = await self._get(session, f"{KLINES}?symbol={self.config.binance.SYMBOL.upper()}"
                                            f"&interval=1m&startTime={t}&limit=1000")
            if not rows:
                return
            for r in rows:
                if r[6] < time.time() * 1000:    # close time passed: the candle is final
                    self.closes[r[0] // 1000] = float(r[4])
            t = rows[-1][0] + 60000
            if len(rows) < 1000:
                return

    async def _kline_loop(self) -> None:
        async with aiohttp.ClientSession() as session:
            await self._load_klines(session, int(time.time()) - 4400 * 60)
            while True:
                self._refresh_model()
                await asyncio.sleep(30.0)
                await self._load_klines(session, int(time.time()) - 5 * 60)

    def _refresh_model(self) -> None:
        self.model.update([self.closes[k] for k in sorted(self.closes)])

    async def _find_event(self, session, now: float) -> Optional[dict]:
        """Earliest unexpired event among yesterday/today/tomorrow's slugs (no tz maths: the
        expiry comes from Gamma, which already knows about DST)."""
        today = dt.datetime.fromtimestamp(now, dt.timezone.utc).date()
        best = None
        for off in (-1, 0, 1):
            d = today + dt.timedelta(days=off)
            slug = f"bitcoin-up-or-down-on-{d:%B}-{d.day}-{d.year}".lower()
            ev = await self._get(session, f"https://gamma-api.polymarket.com/events?slug={slug}")
            if not ev or not ev[0].get("markets"):
                continue
            m = ev[0]["markets"][0]
            end = dt.datetime.fromisoformat(m["endDate"].replace("Z", "+00:00")).timestamp()
            k = (ev[0].get("eventMetadata") or {}).get("priceToBeat")
            if m.get("closed") or end <= now or k is None or not m.get("clobTokenIds"):
                continue
            tok = json.loads(m["clobTokenIds"])
            if best is None or end < best["end"]:
                best = {"slug": slug, "end": end, "K": float(k), "yes": tok[0], "no": tok[1]}
        return best

    # ── trading ─────────────────────────────────────────────────────────────
    async def _on_book(self, bids, asks, is_snapshot: bool) -> None:
        ev, now = self.event, time.time()
        spot = self.binance.price
        if ev is None or now >= ev["end"] or spot is None:
            return
        tau = ev["end"] - now
        ofi = self.book.update_book(bids, asks, is_snapshot, timestamp=now)   # always: deltas need the snapshot
        if tau > self.d.TAU_MAX_SEC:                 # hours of book we would never use
            return
        top_b, top_a = self.book.get_market_top_of_book()
        self.recorder.record_tick(now, spot, ofi, 0.0, bids, asks, top_bid=top_b, top_ask=top_a,
                                  is_snapshot=is_snapshot, oracle_price=spot, ext_price=spot)
        if self.d.TAU_MIN_SEC <= tau and now - self._p_ts >= 1.0 and self.binance.is_fresh:
            # tau counts to the end of the resolving candle, one minute after expiry
            self._p = self.model.p_up(spot, ev["K"], tau / 60.0 + 1.0)
            self._p_ts = now
        p = self._p if now - self._p_ts < 5.0 else None
        ctx = MarketContext(timestamp=now, spot_price=spot, strike_price=ev["K"], tau_seconds=tau,
                            volatility=0.0, ofi=ofi, bids_l2=self.book.get_sorted_bids(),
                            asks_l2=self.book.get_sorted_asks())
        for instr in self.router.evaluate(p, ctx):
            res = await self.client.process_instruction(instr, {"timestamp": now, "strike_price": ev["K"]})
            mid = 0.5 * (top_b[0] + top_a[0]) if top_b and top_a else p
            self.recorder.record_signal(
                timestamp=now, spot_price=spot, strike=ev["K"], model_prob=p, implied_prob=mid,
                kelly_size=res.get("qty", instr.qty),
                status=f"DAILY_{instr.side}" + ("" if res.get("success") else f"_{res.get('reason', 'FAILED')}"))
            if res.get("success"):
                log.info(f"[DAILY] p={p:.3f} {instr.side} {res['qty']:.1f} @ {res['price']:.4f} "
                         f"(spot {spot:,.2f} vs K {ev['K']:,.2f}, {tau/60:.1f} min left)")

    def _on_print(self, price, size, side, exchange_ts) -> None:
        ev = self.event
        if ev and ev["end"] - time.time() <= self.d.TAU_MAX_SEC:
            self.recorder.record_print(time.time(), price, size, side, exchange_ts)

    async def _subscribe(self, ev: dict) -> None:
        if self.clob:
            await self.clob.stop()
        self.config.polymarket.__dict__["YES_TOKEN_ID"] = ev["yes"]
        self.config.polymarket.__dict__["NO_TOKEN_ID"] = ev["no"]
        self.clob = ClobOrderBookFeed(self.config, self._on_book, trade_callback=self._on_print)
        await self.clob.start()

    # ── settlement ──────────────────────────────────────────────────────────
    async def _settle(self, ev: dict) -> None:
        await asyncio.sleep(max(0.0, ev["end"] + 62.0 - time.time()))   # candle closes at end + 60s
        final = None
        async with aiohttp.ClientSession() as session:
            for _ in range(10):
                rows = await self._get(session, f"{KLINES}?symbol={self.config.binance.SYMBOL.upper()}"
                                                f"&interval=1m&startTime={int(ev['end']) * 1000}&limit=1")
                if rows and rows[0][0] // 1000 == int(ev["end"]):
                    final = float(rows[0][4])
                    break
                await asyncio.sleep(5.0)
        if final is None:
            log.error(f"[SETTLE] {ev['slug']}: no Binance candle, positions left open")
            return
        q_yes, q_no = self.client.positions.get("YES", 0.0), self.client.positions.get("NO", 0.0)
        up = final > ev["K"]
        res = self.client.settle_positions(final, ev["K"], time.time())
        log.info(f"[SETTLE] {ev['slug']}: close {final:,.2f} vs K {ev['K']:,.2f} -> {'UP' if up else 'DOWN'} | "
                 f"YES {q_yes:.1f} NO {q_no:.1f} | net {res['net_pnl']:+.2f} | cash {self.client.cash_balance:,.2f}")
        if q_yes or q_no:
            for _ in range(40):                      # venue is the truth; ~20 min at 30s
                await asyncio.sleep(30.0)
                official, _ptb = await self.venue.fetch_resolution(ev["slug"])
                if official is None:
                    continue
                if official != up:
                    delta = (1.0 if official else -1.0) * (q_yes - q_no)
                    self.client.adjust_settlement(delta, time.time(), ev["K"], official,
                                                  reason=f"{ev['slug']}: booked {'UP' if up else 'DOWN'}")
                break

    # ── main loop ───────────────────────────────────────────────────────────
    async def run(self) -> None:
        await self.binance.start()
        self._tasks.append(asyncio.create_task(self._kline_loop()))
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    now = time.time()
                    if self.event is None or now >= self.event["end"]:
                        ev = await self._find_event(session, now)
                        if ev and (self.event is None or ev["slug"] != self.event["slug"]):
                            old, self.event = self.event, ev
                            if old:
                                self._tasks.append(asyncio.create_task(self._settle(old)))
                            self.router.reset()
                            self._p = None
                            await self._subscribe(ev)
                            log.info(f"[EVENT] {ev['slug']} K={ev['K']:,.2f} ends in {(ev['end']-now)/3600:.1f} h")
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.error(f"loop error: {e}")
                await asyncio.sleep(5.0)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self.clob:
            await self.clob.stop()
        await self.binance.stop()
        self.recorder.flush()


async def main() -> None:
    o = DailyOrchestrator(SystemConfig())
    try:
        await o.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await o.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
