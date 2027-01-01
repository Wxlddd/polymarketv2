"""Paper trading on the daily "Bitcoin Up or Down on <date>" market (series btc-up-or-down-daily).

Since 2026-11-18 the event is `btc-updown-1d-<start>` and resolves like the 5m cycles: the Chainlink
60s TWAP at 12:00 ET (16:00 or 17:00 UTC) >= the 60s TWAP at 12:00 ET the day before, which Gamma
publishes as priceToBeat. Before that it was `bitcoin-up-or-down-on-<date>` on the Binance 1m close
(scratch/daily_fetch.py / daily_bt.py backtest that older contract). The 12:00 ET boundary is not a
multiple of the cycle on the epoch, so main.py's clock cannot run it; this is a separate, smaller
loop that reuses the oracle and CLOB feeds, shadow book, paper client, router, recorder and twap.py.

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
from src.core.twap import contract_terms, oracle_twap, strike_price
from src.execution.clients import MockExecutionClient, PaperOrderQueue
from src.execution.engine import LastMinuteRouter
from src.execution.shadow_book import ShadowOrderBook
from src.ingestion.basis_oracle import DELTA, BasisOracleFeed, basis_from_strike
from src.ingestion.binance_feed import BinanceSpotFeed
from src.ingestion.live_feeds import ChainlinkSpotFeed, ClobOrderBookFeed
from src.ingestion.market_manager import MarketManager
from src.logging.recorder import DataRecorder
from src.strategies.daily_model import DailyModel
from src.ui.web_server import WebServer, bot_health

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("Daily")
HDR = {"User-Agent": "Mozilla/5.0"}
KLINES = "https://api.binance.com/api/v3/klines"
CAL_SEC = 300       # cycle of the 5m markets, whose published strikes calibrate the rebuilt oracle


class DailyOrchestrator:
    def __init__(self, config: SystemConfig):
        self.config = config
        d = config.daily
        self.d = d
        self.recorder = DataRecorder(base_log_dir=config.LOG_DIR, strategy_name=f"daily_{d.MODEL}",
                                     run_id=f"live_{int(time.time())}", buffer_size=1000)
        self.binance = BinanceSpotFeed(config)
        # Without a Data Streams key the oracle is Binance scaled to the last published 5m strike
        self.rebuilt = not config.polymarket.CHAINLINK_API_KEY
        self.oracle = BasisOracleFeed(self.binance) if self.rebuilt else ChainlinkSpotFeed(config)
        self.book = ShadowOrderBook()
        self.client = MockExecutionClient(config, self.recorder, self.book)
        self.queue = PaperOrderQueue(self.client, config)
        self.router = LastMinuteRouter(edge=d.EDGE, tau_min=d.TAU_MIN_SEC, tau_max=d.TAU_MAX_SEC,
                                       max_qty=d.MAX_QTY, max_entries=d.MAX_ENTRIES,
                                       min_order_usd=config.arbitrage.MIN_ORDER_USD)
        self.model = DailyModel(d.MODEL)
        self.venue = MarketManager(config)       # only for fetch_resolution (outcomes and strikes)
        self.closes: Dict[int, float] = {}       # candle open (s) -> close, closed candles only
        self.event: Optional[dict] = None
        self.clob: Optional[ClobOrderBookFeed] = None
        self._p: Optional[float] = None
        self._p_ts = 0.0
        self._tasks = []
        self.total_trades = 0
        self.last_decision = {"side": "WAIT", "size": 0.0, "vwap": 0.0, "reason": "starting"}
        self.web = WebServer(config, self) if config.web_server.ENABLED else None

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

    async def _basis_loop(self) -> None:
        """Recalibrate the rebuilt oracle on every 5m strike. The gap to Binance moved from 6 to 13 bp
        in a week (63 $), and comparing plain Binance with K made every entry a YES until 2027-01-01."""
        done = None
        while True:
            start = int(time.time()) // CAL_SEC * CAL_SEC
            if start != done:
                _, ptb = await self.venue.fetch_resolution(f"{self.config.TICKER.lower()}-updown-5m-{start}")
                if ptb:
                    done = start
                    basis = basis_from_strike(self.oracle.raw, float(ptb), start)
                    if basis:                # else keep the last one: it drifts by little in an hour
                        self.oracle.basis = basis
                        log.info(f"[BASIS] oracle {1e4 * (basis - 1):+.2f} bp from Binance")
            await asyncio.sleep(20.0)

    def _refresh_model(self) -> None:
        self.model.update([self.closes[k] for k in sorted(self.closes)])

    async def _find_event(self, session, now: float) -> Optional[dict]:
        """Earliest unexpired event that has started. 12:00 ET is 16:00 or 17:00 UTC depending
        on DST, so both are tried for yesterday/today/tomorrow instead of doing tz maths."""
        midnight = int(now) - int(now) % 86400
        best = None
        for end_guess in (midnight + off * 86400 + h * 3600 for off in (-1, 0, 1) for h in (16, 17)):
            start = end_guess - 86400
            if start > now:
                continue
            slug = f"{self.config.TICKER.lower()}-updown-1d-{start}"
            ev = await self._get(session, f"https://gamma-api.polymarket.com/events?slug={slug}")
            if not ev or not ev[0].get("markets"):
                continue
            m = ev[0]["markets"][0]
            end = dt.datetime.fromisoformat(m["endDate"].replace("Z", "+00:00")).timestamp()
            k = (ev[0].get("eventMetadata") or {}).get("priceToBeat")
            if k is None and not self.rebuilt:   # published a little after the start; rebuild it meanwhile
                k = strike_price(self.oracle.ticks, start)
            if m.get("closed") or end <= now or k is None or not m.get("clobTokenIds"):
                continue
            tok = json.loads(m["clobTokenIds"])
            if best is None or end < best["end"]:
                best = {"slug": slug, "end": end, "K": float(k), "yes": tok[0], "no": tok[1]}
        return best

    # ── trading ─────────────────────────────────────────────────────────────
    @property
    def _oracle_fresh(self) -> bool:
        return self.oracle.price is not None and time.time() - self.oracle.last_updated < 10.0

    def _spot(self) -> Optional[float]:
        """The oracle, or None. Never plain Binance: K is a Chainlink price and the two differ."""
        if not self._oracle_fresh or (self.rebuilt and not self.oracle.basis):
            return None
        return self.oracle.price

    def _prob(self, spot: float, ev: dict, now: float) -> Optional[float]:
        """P(settlement TWAP >= K): the TWAP contract mapped onto a spot question (twap.py)."""
        t = now + DELTA if self.rebuilt else now     # the rebuilt oracle is known DELTA ahead
        tau = ev["end"] - t
        realized = oracle_twap(self.oracle.ticks, ev["end"] - 60.0, t) if tau < 60.0 else None
        k_eff, tau_eff = contract_terms(ev["K"], spot, tau, realized)
        if k_eff <= 0.0:
            return 1.0
        return self.model.p_up(spot, k_eff, max(tau_eff, 1.0) / 60.0)

    async def _on_book(self, bids, asks, is_snapshot: bool, exch_ts=None) -> None:
        ev, now = self.event, time.time()
        # the book's own age (exchange time), so a backlogged feed shows as stale and does not trade
        self._book_ts, self._book_n = exch_ts or now, getattr(self, "_book_n", 0) + 1
        if ev is None or now >= ev["end"]:
            return
        tau = ev["end"] - now
        ofi = self.book.update_book(bids, asks, is_snapshot, timestamp=now)   # always: deltas need the snapshot
        await self.queue.step(now)                   # orders in flight meet this book
        spot = self._spot()
        if tau > self.d.TAU_MAX_SEC or spot is None:   # hours of book we would never use, or no oracle
            return
        top_b, top_a = self.book.get_market_top_of_book()
        self.recorder.record_tick(now, spot, ofi, 0.0, bids, asks, top_bid=top_b, top_ask=top_a,
                                  is_snapshot=is_snapshot, oracle_price=None if self.rebuilt else spot,
                                  ext_price=self.binance.price)
        if self.d.TAU_MIN_SEC <= tau and now - self._p_ts >= 1.0:
            self._p = self._prob(spot, ev, now)
            self._p_ts = now
        p = self._p if now - self._p_ts < 5.0 else None
        ctx = MarketContext(timestamp=now, spot_price=spot, strike_price=ev["K"], tau_seconds=tau,
                            volatility=0.0, ofi=ofi, bids_l2=self.book.get_sorted_bids(),
                            asks_l2=self.book.get_sorted_asks())
        self.last_decision = {"side": "WAIT", "size": 0.0, "vwap": 0.0,
                              "reason": f"p={p:.3f} needs |p - touch| > {self.d.EDGE:.2f}" if p is not None else "waiting for model"}
        if self.queue.busy:                          # one order in flight at a time
            return
        if exch_ts is None or now - exch_ts > self.config.arbitrage.BOOK_MAX_LAG_SEC:
            self.last_decision["reason"] = "book stale"
            return
        for instr in self.router.evaluate(p, ctx):
            self.last_decision = {"side": instr.side, "size": instr.qty, "vwap": instr.price,
                                  "reason": f"p={p:.3f}"}

            def on_done(instr, res, lat, t_sig=now, spot=spot, k=ev["K"], p=p, tau=tau):
                top_b, top_a = self.book.get_market_top_of_book()
                mid = 0.5 * (top_b[0] + top_a[0]) if top_b and top_a else p
                self.recorder.record_signal(
                    timestamp=t_sig, spot_price=spot, strike=k, model_prob=p, implied_prob=mid,
                    kelly_size=res.get("qty", instr.qty),
                    status=f"DAILY_{instr.side}" + ("" if res.get("success") else f"_{res.get('reason', 'FAILED')}"))
                if res.get("success"):
                    self.total_trades += 1
                    log.info(f"[DAILY] p={p:.3f} {instr.side} {res['qty']:.1f} @ {res['price']:.4f} after {lat * 1000:.0f} ms "
                             f"(spot {spot:,.2f} vs K {k:,.2f}, {tau/60:.1f} min left)")

            self.queue.submit(instr, {"timestamp": now, "strike_price": ev["K"]}, now, ev["end"], on_done)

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
        """Book the venue's own result: once a day there is no hurry to settle on our TWAP."""
        await asyncio.sleep(max(0.0, ev["end"] + 2.0 - time.time()))
        for _ in range(40):                          # ~20 min at 30s
            await asyncio.sleep(30.0)
            up, _ptb = await self.venue.fetch_resolution(ev["slug"])
            if up is not None:
                break
        else:
            log.error(f"[SETTLE] {ev['slug']}: no venue result, positions left open")
            return
        q_yes, q_no = self.client.positions.get("YES", 0.0), self.client.positions.get("NO", 0.0)
        self.queue.settle(ev["end"], up, self.recorder.log_dir)
        res = self.client.settle_positions(ev["K"] + (1.0 if up else -1.0), ev["K"], time.time())
        log.info(f"[SETTLE] {ev['slug']}: K {ev['K']:,.2f} -> {'UP' if up else 'DOWN'} | "
                 f"YES {q_yes:.1f} NO {q_no:.1f} | net {res['net_pnl']:+.2f} | cash {self.client.cash_balance:,.2f}")

    # ── dashboard ───────────────────────────────────────────────────────────
    def _push_state(self) -> None:
        """Same payload shape main.py sends, so the existing dashboard renders it unchanged."""
        ev, now = self.event, time.time()
        if ev is None:
            return
        tau = max(0.0, ev["end"] - now)
        spot = self._spot()
        if spot and tau > self.d.TAU_MAX_SEC and now - self._p_ts >= 15.0:
            self._p, self._p_ts = self._prob(spot, ev, now), now   # display only
        top_b, top_a = self.book.get_market_top_of_book()
        p_mkt = 0.5 * (top_b[0] + top_a[0]) if top_b and top_a else None
        qy, qn = self.client.get_position_size("YES"), self.client.get_position_size("NO")
        pos_val = self.client.get_portfolio_value(top_b[0] if top_b else 0.5)
        cash = self.client.cash_balance
        n = getattr(self, "_book_n", 0)
        n0, t0 = self.__dict__.setdefault("_rate_mark", (n, now))
        if now - t0 >= 5.0:
            self._rate_mark, self._book_rate = (n, now), (n - n0) / (now - t0)
        self.web.update_state({
            "type": "portfolio_state", "ticker": self.config.TICKER, "time_left": tau,
            "equity": cash + pos_val, "cash": cash, "pos_val": pos_val,
            "pnl": cash + pos_val - self.config.arbitrage.INITIAL_CAPITAL, "total_trades": self.total_trades,
            "oracle_live": self.oracle.is_connected, "spot_price": spot, "oracle_price": self.oracle.price,
            "ext_price": self.binance.price, "ext_live": self.binance.is_fresh, "strike": ev["K"],
            "p_fair": self._p, "p_market": p_mkt,
            "edge": self._p - p_mkt if self._p is not None and p_mkt is not None else None,
            "volatility": 0.0, "ofi": self.book.smoothed_ofi, "slug": ev["slug"], "condition_id": None,
            "bids_l2": self.book.get_sorted_bids()[:5], "asks_l2": self.book.get_sorted_asks()[:5],
            "latest_decision": self.last_decision, "pos_qty_yes": qy, "pos_qty_no": qn,
            "p_signal": self.router.last_p, "signal_edge": self.router.edge,
            "entries": self.router.entries, "max_entries": self.router.max_entries,
            "health": bot_health(now, self.oracle.last_updated, self.oracle.is_connected,
                                 getattr(self, "_book_ts", 0.0), getattr(self, "_book_rate", 0.0),
                                 self.binance.is_fresh, self.queue)})

    async def _web_loop(self) -> None:
        class ToWeb(logging.Handler):
            def emit(h, rec):
                self.web.broadcast_message({"type": "log_message", "message": rec.getMessage(),
                                            "log_type": "trade" if "[DAILY]" in rec.getMessage() else
                                            "settle" if "[SETTLE]" in rec.getMessage() else "system"})
        logging.getLogger().addHandler(ToWeb())
        await self.web.start()
        log.info(f"Dashboard on http://{self.config.web_server.HOST}:{self.config.web_server.PORT}")
        while True:
            try:
                self._push_state()
            except Exception as e:
                log.error(f"dashboard push: {e}")
            await asyncio.sleep(0.33)

    # ── main loop ───────────────────────────────────────────────────────────
    async def run(self) -> None:
        await self.oracle.start()
        await self.binance.start()
        self._tasks.append(asyncio.create_task(self._kline_loop()))
        if self.rebuilt:
            self._tasks.append(asyncio.create_task(self._basis_loop()))
        if self.web:
            self._tasks.append(asyncio.create_task(self._web_loop()))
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
                            self.queue.drop()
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
        if self.web:
            await self.web.stop()
        await self.oracle.stop()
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
