import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

# Load .env file automatically
load_dotenv()

@dataclass(frozen=True)
class PolymarketConfig:
    """Polymarket CLOB API, Spot feed and Contract Configurations."""
    # WebSocket Spot Feed settings (relay of Chainlink Oracle CEX median)
    INTERNAL_WSS_URL: str = field(default_factory=lambda: os.getenv("POLYMARKET_WSS_URL", "wss://ws-live-data.polymarket.com/"))
    INTERNAL_SUBSCRIBE_PAYLOAD: str = field(default_factory=lambda: os.getenv("POLYMARKET_WS_PAYLOAD", '{"type": "subscribe", "topic": "crypto_prices_chainlink"}'))
    # The RTDS price topics above moved to PolyBolt (late 2026), which needs CLOB API credentials
    # and, for the Chainlink provider, a Chainlink Data Streams key. With all four set the oracle
    # feed uses PolyBolt; without them it stays on the old URL, which no longer sends prices.
    POLYBOLT_URL: str = field(default_factory=lambda: os.getenv("POLYBOLT_URL", "wss://ws-live-v2.polymarket.com/ws"))
    CLOB_API_KEY: str = field(default_factory=lambda: os.getenv("CLOB_API_KEY", ""))
    CLOB_API_SECRET: str = field(default_factory=lambda: os.getenv("CLOB_API_SECRET", ""))
    CLOB_API_PASSPHRASE: str = field(default_factory=lambda: os.getenv("CLOB_API_PASSPHRASE", ""))
    CHAINLINK_API_KEY: str = field(default_factory=lambda: os.getenv("CHAINLINK_API_KEY", ""))

    # Polymarket CLOB Order Book WS & REST URL
    WS_URL: str = field(default_factory=lambda: os.getenv("CLOB_WS_URL", "wss://ws-subscriptions-clob.polymarket.com/ws/market"))
    REST_URL: str = field(default_factory=lambda: os.getenv("CLOB_REST_URL", "https://clob.polymarket.com"))

    # Active token IDs
    YES_TOKEN_ID: str = field(default_factory=lambda: os.getenv("YES_TOKEN_ID", "0xYourYesTokenId"))
    NO_TOKEN_ID: str = field(default_factory=lambda: os.getenv("NO_TOKEN_ID", "0xYourNoTokenId"))

    # Market cycle settings — Polymarket runs several parallel Up/Down cycle
    # lengths per ticker (e.g. "5m" every 300s, "4h" every 14400s). Both the
    # rollover clock and the deterministic event slug depend on these two
    # values, so they must be changed together when switching timeframes.
    # CYCLE_DURATION_SEC must be a divisor of 86400 (aligned to Unix epoch).
    CYCLE_DURATION_SEC: int = field(default_factory=lambda: int(os.getenv("CYCLE_DURATION_SEC", "300")))
    MARKET_SLUG_TYPE: str = field(default_factory=lambda: os.getenv("MARKET_SLUG_TYPE", "5m"))
    # The CLOB feed switches to the next cycle this many seconds before expiry, which also
    # means the expiring contract can no longer be traded from that moment on. Any
    # liquidation has to be finished before it.
    ROLLOVER_PREEMPT_SEC: float = field(default_factory=lambda: float(os.getenv("ROLLOVER_PREEMPT_SEC", "5.0")))

@dataclass(frozen=True)
class MertonJumpDiffusionConfig:
    """Merton Jump-Diffusion hyper-parameters for pricing calibration."""
    DEFAULT_LAMBDA: float = field(default_factory=lambda: float(os.getenv("DEFAULT_LAMBDA", "4000.0")))
    DEFAULT_MU_J: float = field(default_factory=lambda: float(os.getenv("DEFAULT_MU_J", "0.0001")))
    DEFAULT_SIGMA_J: float = field(default_factory=lambda: float(os.getenv("DEFAULT_SIGMA_J", "0.0015")))
    DEFAULT_SIGMA: float = field(default_factory=lambda: float(os.getenv("DEFAULT_SIGMA", "0.25")))
    VOL_ROLLING_WINDOW_SEC: int = field(default_factory=lambda: int(os.getenv("VOL_ROLLING_WINDOW_SEC", "300")))
    # OFI logit-shift parameters.
    # OFI enters the model as: p_final = sigmoid(logit(p_merton) + beta * ofi_z)
    # where ofi_z = smoothed_ofi / rolling_std(ofi) is the z-score of the smoothed OFI.
    # OFI_LOGIT_BETA: sensitivity — at p=0.5, a 1σ OFI event shifts p by ~beta/4 (small beta).
    #   beta=0.5 → 1σ OFI shifts ATM probability by ~12pp.
    #   beta=1.0 → 1σ OFI shifts ATM probability by ~23pp.
    # OFI_NORM_EMA_ALPHA: EMA decay for the rolling variance used to normalize OFI.
    OFI_LOGIT_BETA: float = field(default_factory=lambda: float(os.getenv("OFI_LOGIT_BETA", "0.5")))
    OFI_NORM_EMA_ALPHA: float = field(default_factory=lambda: float(os.getenv("OFI_NORM_EMA_ALPHA", "0.1")))
    # Half-life (seconds) for the time-based EMA applied to raw p_yes before the engine.
    # Time-based EMA ensures consistent smoothing regardless of CLOB tick rate.
    EMA_HALFLIFE_SEC: float = field(default_factory=lambda: float(os.getenv("EMA_HALFLIFE_SEC", "3.0")))
    
    # Hawkes stochastic intensity parameters
    HAWKES_LAMBDA_0: float = field(default_factory=lambda: float(os.getenv("HAWKES_LAMBDA_0", "4000.0")))
    HAWKES_KAPPA_SELF: float = field(default_factory=lambda: float(os.getenv("HAWKES_KAPPA_SELF", "3.0")))
    HAWKES_KAPPA_CROSS: float = field(default_factory=lambda: float(os.getenv("HAWKES_KAPPA_CROSS", "1.0")))
    HAWKES_BETA: float = field(default_factory=lambda: float(os.getenv("HAWKES_BETA", "5.0")))
    OFI_DRIFT_MULTIPLIER: float = field(default_factory=lambda: float(os.getenv("OFI_DRIFT_MULTIPLIER", "-1e-6")))
    USE_LOCAL_INFORMED_DRIFT: bool = field(default_factory=lambda: os.getenv("USE_LOCAL_INFORMED_DRIFT", "False").lower() == "true")

@dataclass(frozen=True)
class BinanceConfig:
    """External spot feed used to nowcast the Chainlink oracle (see src/ingestion/binance_feed.py).
    Public market data stream: no API key, no account."""
    ENABLED: bool = field(default_factory=lambda: os.getenv("BINANCE_ENABLED", "True").lower() == "true")
    # False keeps the feed recording but prices off the raw oracle, so the two can be compared.
    USE_FOR_PRICING: bool = field(default_factory=lambda: os.getenv("BINANCE_USE_FOR_PRICING", "True").lower() == "true")
    WS_URL: str = field(default_factory=lambda: os.getenv("BINANCE_WS_URL", "wss://stream.binance.com:9443/ws"))
    SYMBOL: str = field(default_factory=lambda: os.getenv("BINANCE_SYMBOL", "btcusdt"))
    # Older than this and the nowcast falls back to the plain oracle price.
    MAX_AGE_SEC: float = field(default_factory=lambda: float(os.getenv("BINANCE_MAX_AGE_SEC", "5.0")))


@dataclass(frozen=True)
class ArbitrageConfig:
    """Trading and capital sizing configurations."""
    INITIAL_CAPITAL: float = field(default_factory=lambda: float(os.getenv("INITIAL_CAPITAL", "10000.0")))
    GAS_FEE_USD: float = field(default_factory=lambda: float(os.getenv("GAS_FEE_USD", "0.03")))
    # Taker fee per contract = rate * p * (1 - p), the market's feeSchedule.rate on Gamma:
    # 0.05 for BTC 5m/15m, 0.01 for the daily (Dec 2026, docs.polymarket.com/trading/fees).
    TAKER_FEE_MULTIPLIER: float = field(default_factory=lambda: float(os.getenv("TAKER_FEE_MULTIPLIER", "0.05")))
    MIN_ORDER_USD: float = field(default_factory=lambda: float(os.getenv("MIN_ORDER_USD", "1.0")))
    # Paper order latency (signal -> match), lognormal: median * exp(sigma * N(0,1)), capped.
    PAPER_LATENCY_MEDIAN_MS: float = field(default_factory=lambda: float(os.getenv("PAPER_LATENCY_MEDIAN_MS", "300")))
    PAPER_LATENCY_SIGMA: float = field(default_factory=lambda: float(os.getenv("PAPER_LATENCY_SIGMA", "0.6")))
    PAPER_LATENCY_MAX_MS: float = field(default_factory=lambda: float(os.getenv("PAPER_LATENCY_MAX_MS", "3000")))
    # No signal is routed while the book we hold is older than this (local time - exchange
    # timestamp of the last book event). A backlogged feed (book 4-30 s late) once made a
    # fresh oracle look 25 points away from a market that had already moved.
    BOOK_MAX_LAG_SEC: float = field(default_factory=lambda: float(os.getenv("BOOK_MAX_LAG_SEC", "1.0")))

@dataclass(frozen=True)
class LastMinuteConfig:
    """The last-minute taker (src/execution/engine.py). Since 2026-12-21: Binance nowcast of the
    oracle and edge 0.35, the variant chosen after scratch/nowcast_bt.py (12-15..21). Before that
    edge 0.25 on the oracle alone (September backtest). Judge out of sample, do not tune in place."""
    EDGE: float = field(default_factory=lambda: float(os.getenv("LASTMIN_EDGE", "0.35")))
    # Price on the oracle carried forward by the Binance move since its last print (the print's
    # own time, not its receive time). False = the oracle alone.
    NOWCAST: bool = field(default_factory=lambda: os.getenv("LASTMIN_NOWCAST", "True").lower() == "true")
    TAU_MIN_SEC: float = field(default_factory=lambda: float(os.getenv("LASTMIN_TAU_MIN_SEC", "5.0")))
    TAU_MAX_SEC: float = field(default_factory=lambda: float(os.getenv("LASTMIN_TAU_MAX_SEC", "58.0")))
    MAX_QTY: float = field(default_factory=lambda: float(os.getenv("LASTMIN_MAX_QTY", "100.0")))
    MAX_ENTRIES: int = field(default_factory=lambda: int(os.getenv("LASTMIN_MAX_ENTRIES", "3")))

@dataclass(frozen=True)
class DailyConfig:
    """The daily 'Bitcoin Up or Down on <date>' market (daily_main.py), Chainlink 60s TWAP at
    12:00 ET since 2026-11-18. Not tuned: scratch/daily_bt.py (on the older Binance-close contract)
    used a 6c edge before fees, and the router ignores fees, so EDGE adds ~1c."""
    MODEL: str = field(default_factory=lambda: os.getenv("DAILY_MODEL", "fhs"))
    EDGE: float = field(default_factory=lambda: float(os.getenv("DAILY_EDGE", "0.07")))
    TAU_MIN_SEC: float = field(default_factory=lambda: float(os.getenv("DAILY_TAU_MIN_SEC", "5.0")))
    TAU_MAX_SEC: float = field(default_factory=lambda: float(os.getenv("DAILY_TAU_MAX_SEC", "3600.0")))
    MAX_QTY: float = field(default_factory=lambda: float(os.getenv("DAILY_MAX_QTY", "100.0")))
    MAX_ENTRIES: int = field(default_factory=lambda: int(os.getenv("DAILY_MAX_ENTRIES", "2")))

@dataclass(frozen=True)
class WebServerConfig:
    """Integrated HTTP and WebSocket server settings for Bloomberg Terminal UI."""
    ENABLED: bool = field(default_factory=lambda: os.getenv("WEB_SERVER_ENABLED", "True").lower() == "true")
    HOST: str = field(default_factory=lambda: os.getenv("WEB_SERVER_HOST", "localhost"))
    PORT: int = field(default_factory=lambda: int(os.getenv("WEB_SERVER_PORT", "8080")))
    UI_BROADCAST_THROTTLE_HZ: float = field(default_factory=lambda: float(os.getenv("UI_BROADCAST_THROTTLE_HZ", "4.0")))

@dataclass(frozen=True)
class SystemConfig:
    """Root configuration holding all sub-modules."""
    TICKER: str = field(default_factory=lambda: os.getenv("TICKER", "BTC").upper())
    LOG_DIR: str = field(default_factory=lambda: os.getenv("LOG_DIR", "logs"))
    STRATEGY_NAME: str = field(default_factory=lambda: os.getenv("STRATEGY_NAME", "merton"))
    
    polymarket: PolymarketConfig = field(default_factory=PolymarketConfig)
    binance: BinanceConfig = field(default_factory=BinanceConfig)
    merton: MertonJumpDiffusionConfig = field(default_factory=MertonJumpDiffusionConfig)
    arbitrage: ArbitrageConfig = field(default_factory=ArbitrageConfig)
    last_minute: LastMinuteConfig = field(default_factory=LastMinuteConfig)
    daily: DailyConfig = field(default_factory=DailyConfig)
    web_server: WebServerConfig = field(default_factory=WebServerConfig)

