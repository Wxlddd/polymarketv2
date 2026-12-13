import asyncio
import json
import logging
import os
import time
from typing import Dict, Any, Set, Optional
from aiohttp import web
from config.settings import SystemConfig

logger = logging.getLogger("WebServer")

class WebServer:
    """
    Non-blocking HTTP and WebSocket server: hosts the dashboard and broadcasts the bot's
    state at a throttled rate. The backtest tab was removed on 2026-12-13 (run_backtest.py).
    """
    def __init__(self, config: SystemConfig, orchestrator: Any):
        self.config = config
        self.orchestrator = orchestrator
        # These live on WebServerConfig; reading them off PolymarketConfig always fell back
        # to the defaults, so WEB_SERVER_HOST / WEB_SERVER_PORT in .env did nothing.
        self.host = config.web_server.HOST
        self.port = int(config.web_server.PORT)

        # UI Broadcast throttling rate (Hz)
        self.throttle_hz = float(config.web_server.UI_BROADCAST_THROTTLE_HZ)
        self.broadcast_interval = 1.0 / self.throttle_hz
        
        self.app = web.Application()
        self.active_monitors: Set[web.WebSocketResponse] = set()
        
        # State buffering to enable throttling
        self.latest_state: Dict[str, Any] = {}
        self.state_dirty = False
        
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._broadcast_task: Optional[asyncio.Task] = None
        self._is_running = False

        # Register routes
        self.app.router.add_get("/", self.handle_index)
        self.app.router.add_get("/ws/dashboard", self.handle_ws)

    async def start(self) -> None:
        self._is_running = True
        self._runner = web.AppRunner(self.app)
        await self._runner.setup()
        
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        
        # Start the background throttled broadcast loop
        self._broadcast_task = asyncio.create_task(self._throttled_broadcast_loop())
        logger.warning(f"Bloomberg Terminal Dashboard hosted at: http://{self.host}:{self.port}")

    async def stop(self) -> None:
        self._is_running = False
        
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
                
        # Close all open WebSockets
        for ws in list(self.active_monitors):
            await ws.close(code=1001, message="Server shutting down")
            
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()
            
        logger.warning("Web Server successfully stopped.")

    def update_state(self, state: Dict[str, Any]) -> None:
        """
        Pushes the latest system state payload into the server buffer.
        Does NOT broadcast immediately (completely non-blocking for core loop).
        """
        self.latest_state = state
        self.state_dirty = True

    def broadcast_message(self, msg_dict: Dict[str, Any]) -> None:
        """
        Broadcasts an arbitrary message dictionary to all active WebSockets concurrently.
        Safe to call from synchronous code within the active event loop.
        """
        if not self._is_running or not self.active_monitors:
            return
        try:
            msg = json.dumps(msg_dict)
            for ws in list(self.active_monitors):
                queue = getattr(ws, "_send_queue", None)
                if queue is not None:
                    try:
                        queue.put_nowait(msg)
                    except asyncio.QueueFull:
                        # Drop message to prevent memory growth
                        pass
        except Exception as e:
            logger.error(f"Error broadcasting message: {e}")

    async def _throttled_broadcast_loop(self) -> None:
        """Throttled loop broadcasting state payloads to browsers at a fixed Hz cap."""
        while self._is_running:
            start_time = time.time()
            try:
                if self.state_dirty and self.active_monitors:
                    msg = json.dumps(self.latest_state)
                    for ws in list(self.active_monitors):
                        queue = getattr(ws, "_send_queue", None)
                        if queue is not None:
                            try:
                                queue.put_nowait(msg)
                            except asyncio.QueueFull:
                                # Drop state update to prevent memory growth
                                pass
                    self.state_dirty = False
            except Exception as e:
                logger.error(f"Error in throttled broadcast loop: {e}")
                
            elapsed = time.time() - start_time
            sleep_time = max(0.005, self.broadcast_interval - elapsed)
            await asyncio.sleep(sleep_time)

    async def handle_index(self, request: web.Request) -> web.Response:
        """Serves the static Bloomberg Terminal dashboard HTML file."""
        try:
            filepath = os.path.join(os.path.dirname(__file__), "dashboard.html")
            if not os.path.exists(filepath):
                return web.Response(text="dashboard.html not found.", status=404)
                
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            return web.Response(text=content, content_type="text/html")
        except Exception as e:
            return web.Response(text=f"Error loading dashboard: {e}", status=500)

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        """Manages WebSocket connection lifecycles."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        # Create a bounded queue for this connection
        queue = asyncio.Queue(maxsize=1000)
        ws._send_queue = queue
        self.active_monitors.add(ws)
        
        # Writer task for this specific WebSocket
        async def ws_writer():
            try:
                while not ws.closed:
                    msg = await queue.get()
                    try:
                        # Write with timeout to prune dead/stuck clients
                        await asyncio.wait_for(ws.send_str(msg), timeout=2.0)
                    except (asyncio.TimeoutError, Exception) as e:
                        logger.warning(f"WebSocket send timeout or failure: {e}. Closing connection.")
                        break
                    finally:
                        queue.task_done()
            except asyncio.CancelledError:
                pass
            finally:
                self.active_monitors.discard(ws)
                if not ws.closed:
                    await ws.close()

        writer_task = asyncio.create_task(ws_writer())
        
        # Send initial state immediately if available
        if self.latest_state:
            try:
                queue.put_nowait(json.dumps(self.latest_state))
            except Exception:
                pass
                
        try:
            async for msg in ws:
                # Do nothing, only server-to-client updates are needed
                pass
        finally:
            writer_task.cancel()
            try:
                await writer_task
            except Exception:
                pass
            self.active_monitors.discard(ws)
            
        return ws


_STARTED = time.time()


def _rss_mb() -> Optional[float]:
    """Resident memory of this process (Linux /proc; None elsewhere)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def bot_health(now: float, oracle_ts: float, oracle_live: bool, book_ts: float, book_rate: float,
               ext_live: bool, queue) -> Dict[str, Any]:
    """What the dashboard's BOT HEALTH panel shows. Ages are seconds since the last update."""
    return {
        "uptime_s": now - _STARTED,
        "oracle_age_s": now - oracle_ts if oracle_ts else None,
        "oracle_live": oracle_live,
        "book_age_s": now - book_ts if book_ts else None,
        "book_rate": book_rate,
        "ext_live": ext_live,
        "in_flight": len(queue.orders),
        "last_latency_ms": queue.last_latency * 1000 if queue.last_latency is not None else None,
        "fills": queue.fills,
        "unfilled": queue.unfilled,
        "rss_mb": _rss_mb(),
    }
