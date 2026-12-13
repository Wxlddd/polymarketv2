"""Reduce the Raven collector's raw data (Nov 30 - Dec 6, 2026) to what the last-minute backtest
needs, one file at a time so it runs in a few hundred MB:
  binance_1s.npz   Binance BTCUSDT mid, last value of each second (from bbo)
  poly_top.npz     Up-token best bid/ask after every price change in a cycle's last 70 s
  meta.json        cycle_start -> [price_to_beat, first ts_local it was seen]
    python raven_extract.py <raven data dir> <out dir>
"""
import glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

meta, up = {}, {}
for f in sorted(glob.glob(f"{src}/polymarket/BTC-UPDOWN-5M/poly_meta/**/*.parquet", recursive=True)):
    for r in pq.read_table(f, columns=["ts_local", "cycle_start", "up_token", "price_to_beat"]).to_pylist():
        c = int(r["cycle_start"])
        up[c] = r["up_token"]
        if r["price_to_beat"] is not None and (c not in meta or r["ts_local"] / 1e6 < meta[c][1]):
            meta[c] = [float(r["price_to_beat"]), r["ts_local"] / 1e6]
json.dump({"ptb": meta, "up": {str(k): v for k, v in up.items()}}, open(f"{out}/meta.json", "w"))

sec = {}
for f in sorted(glob.glob(f"{src}/binance_spot/BTCUSDT/bbo/**/*.parquet", recursive=True)):
    t = pq.read_table(f, columns=["ts_local", "bid_px", "ask_px"])
    ts = t["ts_local"].to_numpy() // 1_000_000
    mid = (t["bid_px"].to_numpy() + t["ask_px"].to_numpy()) / 2
    o = np.argsort(ts, kind="stable")
    ts, mid = ts[o], mid[o]
    last = np.r_[ts[1:] != ts[:-1], True]
    sec.update(zip(ts[last].tolist(), mid[last].tolist()))
k = np.array(sorted(sec)); np.savez(f"{out}/binance_1s.npz", t=k, mid=np.array([sec[x] for x in k]))

rows = []
for f in sorted(glob.glob(f"{src}/polymarket/BTC-UPDOWN-5M/poly_price_change/**/*.parquet", recursive=True)):
    t = pq.read_table(f, columns=["ts_local", "cycle_start", "asset_id", "best_bid", "best_ask"]).to_pydict()
    for ts, c, a, b, ak in zip(t["ts_local"], t["cycle_start"], t["asset_id"], t["best_bid"], t["best_ask"]):
        # only the last 70 s of each cycle: the rule trades inside the final minute
        if up.get(int(c)) == a and b is not None and ak is not None and ts / 1e6 >= int(c) + 230:
            rows.append((ts / 1e6, int(c), float(b), float(ak)))
rows.sort()
a = np.array(rows)
np.savez(f"{out}/poly_top.npz", t=a[:, 0], cycle=a[:, 1].astype(np.int64), bid=a[:, 2], ask=a[:, 3])
print(len(meta), "cycles with ptb,", len(k), "binance seconds,", len(rows), "book updates")
