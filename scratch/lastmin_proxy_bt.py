"""Last-minute rule with Binance standing in for the Chainlink oracle, on the Raven data
(Nov 30 - Dec 6, 2026: out of sample for the rule, whose parameters came from September).

Since PolyBolt the oracle needs a paid Chainlink key, so the live bot can only see Binance.
Proxy oracle = Binance mid (1 s) + basis, basis = priceToBeat - Binance TWAP of the same minute,
re-estimated every cycle as soon as the published strike appears (the previous cycle's before).
Strike = published priceToBeat; outcome = next cycle's priceToBeat >= this one's (a cycle's
settlement TWAP is the next one's strike). Same model, latency, fee and gas as lastmin_bt.py.
No queue sizes at the touch in this data: every fill is QMAX contracts, which flatters size.
    uv run python scratch/lastmin_proxy_bt.py scratch/raven_bt
"""
import json, math, os, sys, urllib.request
import numpy as np
sys.path.insert(0, ".")
from src.core.twap import last_minute_probability

D = sys.argv[1] if len(sys.argv) > 1 else "scratch/raven_bt"
LAT, FEE, GAS, QMAX = float(os.getenv("LAT", "0.25")), 0.072, 0.03, 100.0
NOBASIS = os.getenv("NOBASIS") == "1"     # robustness: raw Binance, no basis correction
meta = json.load(open(f"{D}/meta.json"))
ptb = {int(c): v for c, v in meta["ptb"].items()}            # cycle -> [K, first seen]
if not ptb:
    # the collector logged each cycle before Polymarket published its strike: ask Gamma.
    # Publication time is not recorded, so it is taken as start + 30 s (well before the final minute).
    cache_f = f"{D}/ptb_gamma.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    for c in sorted(int(x) for x in meta["up"]):
        if str(c) not in cache:
            try:
                ev = json.load(urllib.request.urlopen(urllib.request.Request(
                    f"https://gamma-api.polymarket.com/events?slug=btc-updown-5m-{c}",
                    headers={"User-Agent": "Mozilla/5.0"}), timeout=20))
                cache[str(c)] = ((ev[0].get("eventMetadata") or {}).get("priceToBeat") if ev else None)
            except Exception:
                continue
    json.dump(cache, open(cache_f, "w"))
    ptb = {int(c): [float(k), int(c) + 30] for c, k in cache.items() if k is not None}
bn = np.load(f"{D}/binance_1s.npz"); bt_s, bmid = bn["t"], bn["mid"]
pb = np.load(f"{D}/poly_top.npz"); pt, pc, pbid, pask = pb["t"], pb["cycle"], pb["bid"], pb["ask"]
bidx = {int(t): i for i, t in enumerate(bt_s)}


def bin_twap(t0, t1):
    v = [bmid[bidx[s]] for s in range(int(t0), int(t1)) if s in bidx]
    return sum(v) / len(v) if len(v) >= 50 else None


basis, prev = {}, None
for c in sorted(ptb):
    tw = bin_twap(c - 60, c)
    b = ptb[c][0] - tw if tw is not None else None
    # usable for this cycle's final minute only if published before it starts
    basis[c] = 0.0 if NOBASIS else b if b is not None and ptb[c][1] < c + 240 else prev
    prev = b if b is not None else prev


books = {}
for c in np.unique(pc):
    m = pc == c
    books[int(c)] = (pt[m], pbid[m], pask[m])


def book_at(c, t):
    if c not in books:
        return None
    ts, bid, ask = books[c]
    i = np.searchsorted(ts, t, side="right") - 1
    return (bid[i], ask[i]) if i >= 0 else None


rows = []
for c in sorted(ptb):
    E = c + 300
    if E not in ptb or basis.get(c) is None:
        continue
    K, out = ptb[c][0], 1.0 if ptb[E][0] >= ptb[c][0] else 0.0
    ticks = [(float(s), bmid[bidx[s]] + basis[c]) for s in range(E - 420, E) if s in bidx]
    times = [x for x, _ in ticks]
    for tau in range(58, 4, -1):
        t = E - tau
        p = last_minute_probability(ticks, K, t, E, times)
        bk = book_at(c, t)
        if p is not None and bk is not None:
            rows.append((c, tau, p, bk[0], bk[1], out))
print(f"cycles: {len({r[0] for r in rows})}  evaluations: {len(rows)}")
print("Brier model vs book mid:", round(np.mean([(r[2] - r[5]) ** 2 for r in rows]), 4),
      round(np.mean([((r[3] + r[4]) / 2 - r[5]) ** 2 for r in rows]), 4))
bias = [ptb[c][0] - bin_twap(c - 60, c) for c in ptb if bin_twap(c - 60, c) is not None]
print(f"basis Chainlink-Binance: mean {np.mean(bias):+.2f}  sd {np.std(bias):.2f}  "
      f"sd of cycle-to-cycle change {np.std(np.diff(bias)):.2f} $")


def run(edge, max_entries=3):
    tr, ent = [], {}
    for c, tau, p, b, a, out in rows:
        if ent.get(c, 0) >= max_entries:
            continue
        side = "YES" if p - a > edge else "NO" if b - p > edge else None
        if side is None:
            continue
        bk = book_at(c, c + 300 - tau + LAT)
        if bk is None:
            continue
        if side == "YES" and bk[1] <= a:
            px, pay = bk[1], out
        elif side == "NO" and bk[0] >= b:
            px, pay = 1 - bk[0], 1 - out
        else:
            continue
        tr.append((c, (pay - px) - FEE * px * (1 - px) - GAS / QMAX))
        ent[c] = ent.get(c, 0) + 1
    return tr


print(f"\n{'edge':>5} {'trades':>6} {'cycles':>6} {'win%':>5} {'c/contract':>10} {'t(cycle)':>8}")
for edge in (0.05, 0.10, 0.15, 0.25):
    tr = run(edge)
    if not tr:
        print(f"{edge:5.2f} none"); continue
    per = {}
    for c, x in tr:
        per[c] = per.get(c, 0) + x
    v = np.array(list(per.values()))
    t = v.mean() / (v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 2 else float("nan")
    print(f"{edge:5.2f} {len(tr):6d} {len(per):6d} {100*np.mean([x > 0 for _, x in tr]):5.0f} "
          f"{100*np.mean([x for _, x in tr]):10.2f} {t:8.2f}")
print("\n0.25 is the frozen live parameter; the others are shown only for shape.")
