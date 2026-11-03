"""Backtest of probability models on the daily 'Bitcoin Up or Down' markets (Binance 1m close, 12:00 ET).
Needs scratch/daily/data.json from daily_fetch.py. Compares models and the market itself at fixed
horizons before the end, and simulates buying the side the model likes at the market price."""
import json, math, sys
import numpy as np
D = json.load(open("scratch/daily/data.json"))
kl = {t: (o, c) for t, o, c in D["klines"]}
ts_all = sorted(kl); close = np.array([kl[t][1] for t in ts_all]); idx = {t: i for i, t in enumerate(ts_all)}
lr = np.diff(np.log(close))                       # lr[i] = return of candle ts_all[i+1]
HORIZONS = [360, 240, 120, 60, 30, 15, 10, 5, 3, 1, 0]   # minutes before the end
rng = np.random.default_rng(7)
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))

def sigma(i, w):                                   # per-minute vol from the w returns ending at candle i
    return float(np.std(lr[max(0, i - w):i])) or 1e-5

def p_brown(S, K, i, tau, w=120):
    return Phi(math.log(S / K) / (sigma(i, w) * math.sqrt(tau)))

def p_brown_mix(S, K, i, tau):                     # vol = max of short and long window: fatter-tail guard
    s = max(sigma(i, 60), sigma(i, 1440)); return Phi(math.log(S / K) / (s * math.sqrt(tau)))

def p_fhs(S, K, i, tau, w=60, hist=4320):          # filtered historical simulation: bootstrap standardised 1m returns
    lo = max(w + 1, i - hist)
    z = np.array([lr[j] / (np.std(lr[j - w:j]) or 1e-5) for j in range(lo, i, 3)])
    z = z / z.std()
    n = 3000; sims = rng.choice(z, size=(n, tau)).sum(axis=1) * sigma(i, w)
    return float(np.mean(math.log(S / K) + sims > 0))

def p_t4(S, K, i, tau, w=120):                     # Student-t(4) with matched variance
    nu = 4; z = math.log(S / K) / (sigma(i, w) * math.sqrt(tau)) * math.sqrt(nu / (nu - 2))
    x = rng.standard_t(nu, 200000); return float(np.mean(x < z))

MODELS = {"brown120": p_brown, "brownmix": p_brown_mix, "fhs": p_fhs}
rows = []                                           # (model/market, h, p, pm, outcome)
for e in D["events"]:
    end, K = e["end"], e["K"]
    if K is None or end - 3 * 86400 < ts_all[0] or end not in idx: continue
    out = 1.0 if e["up"] else 0.0
    hist = e["hist"]
    for h in HORIZONS:
        t = end - h * 60
        if t - 60 not in idx: continue
        i = idx[t - 60]; S = kl[t - 60][1]          # close of the candle ending at t: known at t
        ii = i                                      # lr index of that candle is i-1; returns up to it end at i-1+1
        pm = next((p for tt, p in reversed(hist) if tt <= t), None)
        if pm is None: continue
        tau = h + 1
        ps = {"market": pm, **{n: f(S, K, ii, tau) for n, f in MODELS.items()}}
        ps["blend(fhs,mkt)"] = 0.5 * ps["fhs"] + 0.5 * pm
        for n, p in ps.items(): rows.append((n, h, p, pm, out))

def brier(sel): return np.mean([(p - o) ** 2 for _, _, p, _, o in sel])
names = ["market", "brown120", "brownmix", "fhs", "blend(fhs,mkt)"]
print(f"events: {len(D['events'])}   Brier by horizon (lower = better)")
print("h(min)  n   " + "  ".join(f"{n:>14}" for n in names))
for h in HORIZONS:
    r = [brier([x for x in rows if x[0] == n and x[1] == h]) for n in names]
    n_ = len([x for x in rows if x[0] == "market" and x[1] == h])
    print(f"{h:>5} {n_:>4}  " + "  ".join(f"{v:14.4f}" for v in r))

fee = lambda p: 0.072 * p * (1 - p)
print("\nTrade sim: buy the side the model prefers at market +/-1c, fee 0.072p(1-p), held to settlement (cents/contract)")
print("model            edge   h      n   mean_c   t")
for n in names[1:]:
    for edge in (0.03, 0.06, 0.10):
        for hs in ([60, 30, 15, 10, 5, 3, 1, 0],):
            pn = []
            for _, h, p, pm, o in [x for x in rows if x[0] == n and x[1] in hs]:
                ya, na = pm + 0.01, 1 - (pm - 0.01)
                if p - ya - fee(ya) > edge: pn.append(o - ya - fee(ya))
                elif (1 - p) - na - fee(1 - na) > edge: pn.append((1 - o) - na - fee(1 - na))
            if len(pn) > 5:
                a = np.array(pn); print(f"{n:<16} {edge:.2f}  <=60  {len(a):>4}  {a.mean()*100:7.2f}  {a.mean()/(a.std()/math.sqrt(len(a))+1e-12):5.2f}")

print("\nOne entry per event (first qualifying horizon, scanning 60 -> 0 min), 6c edge: honest n")
by = {}
for n_, h, p, pm, o in rows: by.setdefault((n_, h), []).append((p, pm, o))
ev_rows = {}
for e in D["events"]: pass
for n in names[1:]:
    for hmax in (60, 15, 5):
        pn = []
        keyed = {}
        for x in rows:
            if x[0] == n and x[1] <= hmax: keyed.setdefault(id(x), x)
        # rows are appended event by event, horizon by horizon, so group by position
        seq = [x for x in rows if x[0] == n]
        for k in range(0, len(seq), len(HORIZONS)):
            for _, h, p, pm, o in seq[k:k + len(HORIZONS)]:
                if h > hmax: continue
                ya, na = pm + 0.01, 1 - (pm - 0.01)
                if p - ya - fee(ya) > 0.06: pn.append(o - ya - fee(ya)); break
                if (1 - p) - na - fee(1 - na) > 0.06: pn.append((1 - o) - na - fee(1 - na)); break
        if len(pn) > 3:
            a = np.array(pn); print(f"{n:<16} h<={hmax:<3} n={len(a):>3} mean={a.mean()*100:6.2f}c  t={a.mean()/(a.std()/math.sqrt(len(a))):.2f}")
