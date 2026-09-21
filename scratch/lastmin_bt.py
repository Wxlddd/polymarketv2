"""Last-minute TWAP sniper backtest on Sept 5m data (all post-TWAP).
Model: src.core.twap.last_minute_probability (the one the bot trades on).
Taker: decide on the book at t, execute on the book 250 ms later only if the price is still <= limit.
Hold to expiry, settle on Gamma's official outcome. Fee 0.072*p*(1-p) per contract, gas 0.03 per order."""
import glob, json, os, sys, time, urllib.request
import numpy as np, polars as pl
sys.path.insert(0, ".")
from src.core.twap import last_minute_probability, strike_price

SCR = os.getenv("SCRATCH_DIR", os.path.dirname(os.path.abspath(__file__)))
LAT, FEE, GAS, QMAX = 0.25, 0.072, 0.03, float(os.getenv("QMAX", "100"))

def load(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "ticks*.parquet"))):
        try: out.append(pl.read_parquet(f).select("timestamp", "best_bid", "best_bid_qty", "best_ask", "best_ask_qty",
                                                  pl.col("oracle_price" if "oracle_price" in pl.read_parquet_schema(f) else "spot_price").alias("o")))
        except Exception: pass
    return out
parts = [x for d in sorted(glob.glob("logs5m/2026-09-2*/merton/live_*")) for x in load(d)]
df = pl.concat(parts).sort("timestamp").unique("timestamp", keep="last").sort("timestamp")
o = df.select("timestamp", "o").drop_nulls().filter(pl.col("o") != pl.col("o").shift(1))
ot = o["timestamp"].to_list(); ticks = list(zip(ot, o["o"].to_list())); ota = np.array(ot); opx = o["o"].to_numpy()
bk = df.drop_nulls(["best_bid", "best_ask"]).filter(pl.col("best_ask") > pl.col("best_bid"))
bt = bk["timestamp"].to_numpy(); bb, ba = bk["best_bid"].to_numpy(), bk["best_ask"].to_numpy()
bbq, baq = bk["best_bid_qty"].fill_null(0).to_numpy(), bk["best_ask_qty"].fill_null(0).to_numpy()

# official outcomes and published strikes (cached). Sessions recorded before 7512e09 lost
# the oracle for the seconds between the feed's switch to the next market and the cycle
# start, so the strike cannot always be rebuilt from them; the published one is the truth.
cache_f = os.path.join(SCR, "outcomes_5m.json")
ptb_f = os.path.join(SCR, "price_to_beat_5m.json")
cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
ptbs = json.load(open(ptb_f)) if os.path.exists(ptb_f) else {}
expiries = sorted({int(e) for e in (bt // 300 * 300 + 300)})
for E in expiries:
    if str(E) in cache and str(E) in ptbs: continue
    try:
        ev = json.load(urllib.request.urlopen(urllib.request.Request(
            f"https://gamma-api.polymarket.com/events?slug=btc-updown-5m-{E-300}", headers={"User-Agent": "Mozilla/5.0"}), timeout=20))
        m = ev[0]["markets"][0]
        cache[str(E)] = float(json.loads(m["outcomePrices"])[0]) if m.get("closed") else None
        ptbs[str(E)] = (ev[0].get("eventMetadata") or {}).get("priceToBeat")
    except Exception: cache.setdefault(str(E), None)
    time.sleep(0.05)
json.dump(cache, open(cache_f, "w"))
json.dump(ptbs, open(ptb_f, "w"))
STRIKE = os.getenv("STRIKE", "official")   # official | twap (rebuilt from the recorded oracle)

def book_at(t):
    i = np.searchsorted(bt, t, side="right") - 1
    return i if i >= 0 and t - bt[i] < 3 else None

rows, calib = [], []
for E in expiries:
    out = cache.get(str(E))
    if out not in (0.0, 1.0): continue
    K = ptbs.get(str(E)) if STRIKE == "official" else None
    K = K if K is not None else strike_price(ticks, E - 300, ot)
    if K is None: continue
    for tau in np.arange(58.0, 5.0, -1.0):
        t = E - tau
        i = book_at(t)
        p = last_minute_probability(ticks, K, t, E, ot)
        if i is None or p is None: continue
        calib.append((E, tau, p, (bb[i] + ba[i]) / 2, out))
        rows.append((E, tau, p, bb[i], ba[i], out))
cal = pl.DataFrame(calib, schema=["E", "tau", "p", "mid", "out"], orient="row")
print(f"strike source: {STRIKE}")
print(f"cycles with outcome+strike: {cal['E'].n_unique()}  evaluations: {len(cal)}")
print("Brier (lower=better) model vs book mid, last minute:",
      cal.select(((pl.col("p") - pl.col("out")) ** 2).mean().round(4).alias("model"),
                 ((pl.col("mid") - pl.col("out")) ** 2).mean().round(4).alias("book")).row(0))

def run(edge, tmin=5, tmax=58, max_entries=3):
    trades = []
    ent = {}
    for E, tau, p, b, a, out in rows:
        if not (tmin <= tau <= tmax) or ent.get(E, 0) >= max_entries: continue
        side = None
        if p - a > edge: side, lim = "YES", a
        elif b - p > edge: side, lim = "NO", b
        if side is None: continue
        k = book_at(E - tau + LAT)
        if k is None: continue
        if side == "YES":
            if ba[k] > lim: continue
            px, q = ba[k], min(QMAX, baq[k]); pay = out
        else:
            if bb[k] < lim: continue
            px, q = 1 - bb[k], min(QMAX, bbq[k]); pay = 1 - out
        if q <= 0: continue
        pnl = q * (pay - px) - q * FEE * px * (1 - px) - GAS
        trades.append((E, tau, side, px, q, pnl, p)); ent[E] = ent.get(E, 0) + 1
    return pl.DataFrame(trades, schema=["E", "tau", "side", "px", "q", "pnl", "p"], orient="row")

half = np.median(expiries)
print(f"\nQMAX={QMAX:.0f} contracts per entry, <=3 entries per cycle, latency {LAT*1000:.0f} ms")
print(f"{'edge':>5} {'trades':>6} {'cycles':>6} {'win%':>5} {'P&L $':>8} {'$/trade':>8} {'1st half':>9} {'2nd half':>9} {'worst cyc':>9} {'avg px':>6}")
for edge in (0.02, 0.05, 0.10, 0.15, 0.25):
    t = run(edge)
    if not len(t): print(f"{edge:5.2f} none"); continue
    pc = t.group_by("E").agg(pl.col("pnl").sum())
    h1 = t.filter(pl.col("E") <= half)["pnl"].sum(); h2 = t.filter(pl.col("E") > half)["pnl"].sum()
    print(f"{edge:5.2f} {len(t):6d} {t['E'].n_unique():6d} {100*(t['pnl']>0).mean():5.0f} {t['pnl'].sum():8.1f} "
          f"{t['pnl'].mean():8.2f} {h1:9.1f} {h2:9.1f} {pc['pnl'].min():9.1f} {t['px'].mean():6.2f}")
t = run(0.05)
if len(t):
    print("\nedge 0.05 by entry price bucket:")
    print(t.with_columns(pl.col("px").cut([0.1, 0.3, 0.7, 0.9]).alias("px_bucket")).group_by("px_bucket")
          .agg(pl.len().alias("n"), (pl.col("pnl") > 0).mean().round(2).alias("win"), pl.col("pnl").sum().round(1)).sort("px_bucket"))
    print("by tau bucket:")
    print(t.with_columns(pl.col("tau").cut([15, 30, 45]).alias("tau_b")).group_by("tau_b")
          .agg(pl.len().alias("n"), (pl.col("pnl") > 0).mean().round(2).alias("win"), pl.col("pnl").sum().round(1)).sort("tau_b"))
