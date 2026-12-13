"""PolyBolt price messages (shapes from docs.polymarket.com/migrate/rtds-to-polybolt) land in the
oracle tick cache the same way the old RTDS ones did."""
import asyncio, json, os
os.environ.update(CLOB_API_KEY="k", CLOB_API_SECRET="s", CLOB_API_PASSPHRASE="p", CHAINLINK_API_KEY="c")
from config.settings import SystemConfig
from src.ingestion.live_feeds import ChainlinkSpotFeed

async def main():
    f = ChainlinkSpotFeed(SystemConfig())
    assert f.polybolt and f.wss_url.startswith("wss://ws-live-v2") and f.frames[0]["op"] == "auth"
    assert f.frames[1]["subscriptions"][0]["filter"] == {"symbol": "btcusd", "provider": "chainlink"}
    await f._process_message(json.dumps({"v": 1, "channel": "price.crypto", "seq": 1, "ts": 1, "snapshot": True,
        "payload": {"symbol": "btcusd", "source": "chainlink", "data": [
            {"timestamp": 1_800_000_000_000, "value": 64000.0, "full_accuracy_value": "64000.50000000"}]}}))
    await f._process_message(json.dumps({"v": 1, "channel": "price.crypto", "seq": 2, "ts": 1_800_000_001_000,
        "payload": {"symbol": "btcusd", "value": 64001.0, "full_accuracy_value": "64001.25", "timestamp": 1_800_000_001_000, "source": "chainlink"}}))
    await f._process_message(json.dumps({"op": "error", "channel": "price.crypto", "code": "auth_required"}))
    assert f.ticks == [(1_800_000_000.0, 64000.5), (1_800_000_001.0, 64001.25)], f.ticks
    assert f.price == 64001.25
    print("polybolt parse ok")

asyncio.run(main())
