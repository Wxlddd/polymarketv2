"""Can the last-minute model be calibrated on the past? Walk-forward on the 5m recordings.

Pre-registered (2027-01-01, before looking at any result). Oracle = Binance rebuilt as in
src/ingestion/basis_oracle.py on every day, so the whole period uses one input. At t in the final minute:
    D  = expected settlement average - strike ($),  sd = model's std of it ($),  raw p = Phi(D / sd)
Every parameter used on a day is fitted on earlier days only (at least MIN_TRAIN), never on that day.
  raw35  the live rule: raw p, edge 0.35, no fitting
  grid   edge x tau_min x sigma multiplier (36 combinations): the best total PnL on the past days
  phys   p = Phi(D / sqrt((k*sd)^2 + s0^2)); k widens sigma, s0 is the $ error of the rebuilt oracle
  mix    logit p = a + b*logit(phys p) + c*logit(book mid): does the model know anything the book does not?
phys and mix trade when p - price - fee > MARGIN (0.05; 0.02 and 0.10 are sensitivity).
Verdict: mix (300 ms) is worth running only if net > 0 with cycle t > 2 AND its log loss beats the book
mid's with t > 2. Stationarity: k, s0, b, c fitted per block of days, with cycle-bootstrap intervals.

    uv run python scratch/calib_bt.py thin <out dir> <log dir> ...        # once, parallel
    uv run python scratch/calib_bt.py fill <out dir>                      # 2026-12-21..2027-01-01 only, ~6 min
    uv run python scratch/calib_bt.py run <out dir> <outcomes.json> ...

Result, 2026-12-17 .. 2027-01-01 (3032 cycles; 12-15/16 were not at hand), 11 unseen days, 300 ms, c/contract (t):
  raw35 -3.6 (-0.95)   grid -2.3 (-0.74)   phys -0.3 (-0.24)   mix .05 -0.6 (-0.15)   mix .02 +1.4 (0.85)
  The physics is stable: k 0.94 [0.90, 0.99], s0 1.6 $ [1.1, 2.0], similar in every block. So calibration
  is possible, but what it says is that the edge was overconfidence near the strike, not a mispriced book.
  The grid had +1559..1889 $ on the past each day with the combination it picked, and made -611 $ after.
  Log loss on unseen days: raw .1291, phys .1244, book mid .1140, mix .1106 (beats mid, t 4.0).
  Verdict: fails (needs net > 0 with t > 2). The calibrated model is worse than the book.
  Looked at afterwards: recalibrating the mid alone gives .1119 (t 3.2 on mid) and the model adds little to
  that (t 2.1); fitting on the last 3 days only is worse than on all the past (t 2.0), as if stationary;
  0 ms and 1000 ms do not change the verdict (mix .05 +0.8 and +1.8 c, t < 0.5).
"""
import glob, json, os, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
os.environ.setdefault("POLARS_MAX_THREADS", "1")
import numpy as np, polars as pl
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logit, ndtr

SINCE = 1797344705.0
DELTA, LAT, FEE, GAS, QMAX, MAX_ENT = 3.0, 0.3, 0.05, 0.03, 100.0, 3
TAUS = np.arange(58.0, 4.9, -0.5)
MIN_TRAIN, MARGIN = 5, 0.05
GRID = [(e, tm, k) for e in (.15, .25, .35, .45) for tm in (5, 15, 30) for k in (1.0, 1.5, 2.0)]
COLS = ["timestamp", "best_bid", "best_bid_qty", "best_ask", "best_ask_qty", "ext_price", "exchange_ts"]


# ── thin series: Binance at 2 Hz, the book at 10 Hz in the final minute ─────────────────────────────
def thin_one(f):
    try:
        d = pl.read_parquet(f, columns=COLS).filter(pl.col("timestamp") >= SINCE)
    except Exception as e:
        return f"{f}: {e}"
    x = d.select("timestamp", "ext_price").drop_nulls().group_by((pl.col("timestamp") * 4).floor().alias("k")).last().drop("k")
    b = (d.filter(pl.col("timestamp") % 300 >= 235).drop("ext_price").drop_nulls(["best_bid", "best_ask"])
          .filter(pl.col("best_ask") > pl.col("best_bid"))
          .group_by((pl.col("timestamp") * 20).floor().alias("k")).last().drop("k"))
    return x, b


def thin(out, dirs):
    files = sorted({f for d in dirs for f in glob.glob(os.path.join(d, "**", "ticks*.parquet"), recursive=True) if "merton" in f})
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(thin_one, files, chunksize=8))
    bad = [r for r in res if isinstance(r, str)]; res = [r for r in res if not isinstance(r, str)]
    print(len(files), "files,", len(bad), "unreadable", bad[:3])
    for i, n in enumerate("xb"):
        pl.concat([r[i] for r in res]).unique("timestamp", keep="last").sort("timestamp").write_parquet(os.path.join(out, f"calib_{n}.parquet"))


def klines(t):
    for k in range(4):
        try:
            u = f"https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1s&startTime={t * 1000}&limit=1000"
            return [(r[0] / 1000 + 1.0, float(r[4])) for r in json.load(urllib.request.urlopen(u, timeout=15))]
        except Exception as e:
            err = e; time.sleep(1 + k)
    raise err


def fill(out, _):
    """The bot recorded nothing until the strike was published (fixed 2027-01-01), so Binance's public 1 s
    closes stand in for the holes. Where both exist they agree to a median 0.005 $."""
    f = os.path.join(out, "calib_x.parquet"); x = pl.read_parquet(f); xt = x["timestamp"].to_numpy()
    have = set(np.unique(xt.astype(int)).tolist())
    todo = [t for t in range(int(xt[0]), int(xt[-1]), 1000) if sum(s not in have for s in range(t, t + 1000)) > 20]
    with ThreadPoolExecutor(8) as ex:
        k = np.array([r for z in ex.map(klines, todo) for r in z])
    i = np.searchsorted(xt, k[:, 0], side="right") - 1
    k = k[(i < 0) | (k[:, 0] - xt[i] > 1.0)]
    pl.concat([x, pl.DataFrame({"timestamp": k[:, 0], "ext_price": k[:, 1]})]).sort("timestamp").write_parquet(f)
    print(len(todo), "requests,", len(k), "seconds filled")


# ── one row per cycle and tau ────────────────────────────────────────────────────────────────────────
def build(out, outcome_files):
    oc = {}
    for f in outcome_files:
        oc.update(json.load(open(f)))
    x, b = (pl.read_parquet(os.path.join(out, f"calib_{n}.parquet")) for n in "xb")
    xt, xp = x["timestamp"].to_numpy(), x["ext_price"].to_numpy()
    bt, bb, ba = (b[c].to_numpy() for c in ("timestamp", "best_bid", "best_ask"))
    qb, qa = (b[c].fill_null(0).to_numpy() for c in ("best_bid_qty", "best_ask_qty"))
    lag = bt - b["exchange_ts"].fill_null(-1e18).to_numpy()
    rows = []
    for E in sorted(int(e) for e in oc):
        o = oc[str(E)]
        if o.get("out") not in (0.0, 1.0) or not o.get("k") or E - 430 < xt[0] or E > xt[-1]:
            continue
        K = float(o["k"])
        s = np.arange(E - 420, E + 0.1, 0.5)                          # oracle time; Binance DELTA earlier
        i = np.searchsorted(xt, s - DELTA, side="right") - 1
        if (s - DELTA - xt[i]).max() > 10:
            continue
        basis = K / xp[i][(s >= E - 360) & (s < E - 300)].mean()
        path = xp[i] * basis
        sec = path[(s >= E - 360) & (s < E - 60)][::2]
        sigma = np.diff(sec).std()
        if sigma <= 0:
            continue
        t = E - TAUS
        j = np.searchsorted(xt, t, side="right") - 1
        S = xp[j] * basis
        tk = np.minimum(t + DELTA, E)
        last = (s >= E - 60) & (s < E)
        cum, sl = np.r_[0, np.cumsum(path[last])], s[last]
        n = np.searchsorted(sl, tk)                                    # samples of the final minute already known
        w = n / len(sl)
        D = cum[n] / len(sl) + (1 - w) * S - K
        sd = np.maximum((1 - w) * sigma * np.sqrt(np.maximum(E - tk, 0) / 3), 1e-6)
        k0, k1 = np.searchsorted(bt, t, side="right") - 1, np.searchsorted(bt, t + LAT, side="right") - 1
        ok = (k0 >= 0) & (t - bt[k0] < 3) & (lag[k0] <= 1) & (t - xt[j] <= 2)
        rows.append(np.c_[np.full(len(t), E), TAUS, D, sd, bb[k0], ba[k0], bb[k1], ba[k1], qb[k1], qa[k1],
                          np.full(len(t), o["out"]), np.full(len(t), sigma)][ok])
    d = pl.DataFrame(np.concatenate(rows), schema=["E", "tau", "D", "sd", "bid", "ask", "bid1", "ask1", "qb", "qa", "out", "sigma"])
    return d.with_columns(((pl.col("E") - 1) // 86400).cast(pl.Int64).alias("day"), ((pl.col("bid") + pl.col("ask")) / 2).clip(.002, .998).alias("mid"))


# ── models ───────────────────────────────────────────────────────────────────────────────────────────
def phys(d, th):
    return ndtr(d["D"].to_numpy() / np.sqrt((np.exp(th[0]) * d["sd"].to_numpy()) ** 2 + np.exp(th[1]) ** 2))


def fit_phys(d, x0=(0.3, 0.5)):
    D, sd, sg = d["D"].to_numpy(), d["sd"].to_numpy(), 2 * d["out"].to_numpy() - 1
    return minimize(lambda th: -log_ndtr(sg * D / np.sqrt((np.exp(th[0]) * sd) ** 2 + np.exp(th[1]) ** 2)).mean(),
                    x0, method="Nelder-Mead", options=dict(xatol=1e-2, fatol=1e-6)).x


def feats(d, th):
    return np.c_[np.ones(d.height), logit(np.clip(phys(d, th), .002, .998)), logit(d["mid"].to_numpy())]


def fit_logit(X, y, it=12):
    w = np.zeros(X.shape[1])
    for _ in range(it):
        p = expit(X @ w)
        w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(w)), X.T @ (y - p))
    return w


def trade(d, p, edge, tau_min=5.0, fee_in_edge=True):
    """One row per fill, per the live rule: IOC at the touch seen at t, filled LAT later if still there."""
    bid, ask, tau, E = (d[c].to_numpy() for c in ("bid", "ask", "tau", "E"))
    f = (lambda q: FEE * q * (1 - q)) if fee_in_edge else (lambda q: 0.0)
    yes, no = p - ask - f(ask) > edge, bid - p - f(bid) > edge
    b1, a1, qb, qa, out = (d[c].to_numpy() for c in ("bid1", "ask1", "qb", "qa", "out"))
    tr, cur, n, last = [], None, 0, 1e9
    for i in np.flatnonzero((yes | no) & (tau >= tau_min)):
        if E[i] != cur:
            cur, n, last = E[i], 0, 1e9
        if n >= MAX_ENT or last - tau[i] < 1.0:
            continue
        last = tau[i]
        if yes[i]:
            if a1[i] > ask[i]: continue
            px, q, pay = a1[i], min(QMAX, qa[i]), out[i]
        else:
            if b1[i] < bid[i]: continue
            px, q, pay = 1 - b1[i], min(QMAX, qb[i]), 1 - out[i]
        if q * px < 1.0:
            continue
        n += 1
        tr.append((E[i], tau[i], px, q, pay, q * (pay - px - FEE * px * (1 - px)) - GAS, p[i] if yes[i] else 1 - p[i]))
    return pl.DataFrame(tr, schema=["E", "tau", "px", "q", "pay", "pnl", "p"], orient="row") if tr else None


def tstat(v):
    return v.mean() / v.std(ddof=1) * np.sqrt(len(v)) if len(v) > 2 else float("nan")


def line(name, tr):
    tr = [t for t in tr if t is not None]
    if not tr:
        return print(f"{name:22} no trades")
    t = pl.concat(tr); c = t.group_by("E").agg(pl.col("pnl").sum())["pnl"].to_numpy()
    print(f"{name:22} fills {t.height:5d} cyc {len(c):4d} px {t['px'].mean():.2f} p {t['p'].mean():.2f} won {t['pay'].mean():.2f} "
          f"{100 * t['pnl'].sum() / t['q'].sum():+6.1f} c/ct {t['pnl'].sum():+7.0f} $ t {tstat(c):+5.2f}  without best 5: {np.sort(c)[:-5].sum():+6.0f} $")


def ll(p, y):
    p = np.clip(p, .002, .998)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(args):
    d, seed = args
    rng = np.random.default_rng(seed)
    g = d.partition_by("E"); s = pl.concat([g[i] for i in rng.integers(0, len(g), len(g))])
    th = fit_phys(s); return np.r_[np.exp(th), fit_logit(feats(s, th), s["out"].to_numpy())]


def run(out, outcome_files):
    t0 = time.time()
    d = build(out, outcome_files); d.write_parquet(os.path.join(out, "calib_rows.parquet"))
    days = sorted(d["day"].unique().to_list())
    lab = lambda x: time.strftime("%m-%d", time.gmtime(x * 86400))
    print(f"{d['E'].n_unique()} cycles, {d.height:,} rows, {lab(days[0])}..{lab(days[-1])}  ({time.time()-t0:.0f}s)")

    print("\n== stationarity: fitted per block, 90% cycle-bootstrap interval ==\nblock         cyc  sigma$      k (1=model)          s0 $              b model            c book")
    fitd = d.filter(pl.col("tau") % 3 == 0)           # every 3 s is enough to fit
    blocks = np.array_split(days, 6)
    with ProcessPoolExecutor(6) as ex:
        for bl in list(blocks) + [days]:
            s = fitd.filter(pl.col("day").is_in(list(map(int, bl))))
            th = fit_phys(s); est = np.r_[np.exp(th), fit_logit(feats(s, th), s["out"].to_numpy())]
            bs = np.array(list(ex.map(boot, [(s, i) for i in range(30)])))
            q = np.quantile(bs, [.05, .95], axis=0)
            print(f"{lab(bl[0])}..{lab(bl[-1])} {s['E'].n_unique():5d} {s['sigma'].median():6.2f}  " +
                  "  ".join(f"{est[i]:5.2f} [{q[0,i]:5.2f},{q[1,i]:5.2f}]" for i in (0, 1, 3, 4)))

    print(f"\n== walk-forward: fitted on earlier days, traded on the next ({LAT*1000:.0f} ms) ==")
    raw = ndtr(d["D"].to_numpy() / d["sd"].to_numpy())
    grid_day = {}
    for g in GRID:
        t = trade(d, ndtr(d["D"].to_numpy() / d["sd"].to_numpy() / g[2]), g[0], g[1], False)
        grid_day[g] = {} if t is None else {k[0]: v for k, v in t.with_columns(((pl.col("E") - 1) // 86400).cast(pl.Int64).alias("day")).partition_by("day", as_dict=True).items()}
    T = {k: [] for k in ["raw35", "grid", "phys", "mix .02", "mix .05", "mix .10"]}; L, picks = [], []
    for n, day in enumerate(days):
        if n < MIN_TRAIN:
            continue
        tr, te = fitd.filter(pl.col("day") < day), d.filter(pl.col("day") == day)
        th = fit_phys(tr); w = fit_logit(feats(tr, th), tr["out"].to_numpy())
        pp, pm = phys(te, th), expit(feats(te, th) @ w)
        past = {g: sum(t["pnl"].sum() for q, t in gd.items() if q < day) for g, gd in grid_day.items()}
        best = max(past, key=past.get); got = grid_day[best].get(day); picks.append((lab(day), best, past[best], 0 if got is None else got["pnl"].sum()))
        T["grid"].append(None if got is None else got.drop("day"))
        r35 = grid_day[(.35, 5, 1.0)].get(day); T["raw35"].append(None if r35 is None else r35.drop("day"))
        T["phys"].append(trade(te, pp, MARGIN))
        for m in (.02, .05, .10):
            T[f"mix {m:.2f}".replace("0.", ".")].append(trade(te, pm, m))
        y = te["out"].to_numpy()
        L.append(te.select("E").with_columns(raw=ll(raw[(d["day"] == day).to_numpy()], y), phys=ll(pp, y), mix=ll(pm, y), mid=ll(te["mid"].to_numpy(), y)))
    for k, v in T.items():
        line(k, v)
    l = pl.concat(L).group_by("E").mean()
    print("\nlog loss on unseen days:", {c: round(l[c].mean(), 4) for c in ("raw", "phys", "mix", "mid")},
          "| mid - mix t %+.2f | mid - phys t %+.2f" % (tstat((l["mid"] - l["mix"]).to_numpy()), tstat((l["mid"] - l["phys"]).to_numpy())))
    print("\ngrid: day, (edge, tau_min, sigma x), $ on the past with it, $ that day")
    for p in picks:
        print("  ", p[0], p[1], f"{p[2]:+7.0f} {p[3]:+7.0f}")
    allp = {g: sum(t["pnl"].sum() for t in gd.values()) for g, gd in grid_day.items()}
    print("whole period, in sample: best", sorted(((round(v), g) for g, v in allp.items()), reverse=True)[:3], "| live rule", round(allp[(.35, 5, 1.0)]))
    print(f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    {"thin": thin, "fill": fill, "run": run}[sys.argv[1]](sys.argv[2], sys.argv[3:])
