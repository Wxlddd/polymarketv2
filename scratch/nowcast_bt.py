"""Last-minute rule on the 5m bot's own recordings: Chainlink only vs Chainlink + Binance nowcast.

Pre-registered (2026-12-21, before looking at any result):
  - data: ticks*.parquet of the 5m bot from 2026-12-15 14:25:05 UTC (book read on time), all of it,
    no tuning; the rule is the frozen one (edge 0.25, tau 5-58 s, <= 3 entries >= 1 s apart, 100 max).
  - arms: "chainlink" = twap.last_minute_probability on the oracle, as live;
          "nowcast"   = the same, with the current level replaced by oracle * binance(t) / binance(print).
    Primary nowcast reference = Binance at the print's own time (receive time - ORACLE_DELAY);
    "nowcast_recv" (reference at receive time, as main.py's _pricing_spot) is secondary.
  - verdict on 300 ms latency, net of fee 0.05 p(1-p) and 0.03 gas per order, cycle-level t.
    Nowcast "works" only if net > 0 with t > 2; otherwise it is a lead at most.
  - the chainlink arm must reproduce the live paper result (~ -7 c/contract) or the simulator is wrong.

Simplifications: the oracle print time is not recorded, so it is the first receive time minus
ORACLE_DELAY (0.9 s measured on the VM); fills take only the top level at fill time (conservative);
no stochastic rejection. Outcomes and strikes are Gamma's official ones.

    uv run python scratch/nowcast_bt.py <outcomes.json> <log dir> [<log dir> ...]

Result, 2026-12-15 14:25 -> 12-21 10:30 UTC (1684 cycles, 1064 with a clean final minute):
  simulator check: live signals re-priced to a median |dp| of 0.006; chainlink arm -0.9 c/contract
  at 300 ms vs -3.0 c for the live 250 ms probes (about 1 c optimistic on the same cycles).
  300 ms, c/contract (t on cycles):  chainlink -0.9 (-0.4)   nowcast +11.1 (+2.6)   nowcast_recv +2.7 (+1.1)
  delay 0.6 / 1.2 s: nowcast +6.6 (+1.9) / +12.7 (+2.5), both halves positive in all three.
  1000 ms: nowcast +2.6 to +5.6, t <= 1. The gain is at tau > 30 s; tau < 15 s loses.
  Brier, final minute: chainlink 0.080, nowcast 0.074, book mid 0.072.
  Verdict: passes the pre-registered bar on the primary arm, one week only, latency-critical; the
  reference must be the print's own time (nowcast_recv, i.e. main.py's last_updated, does not pass).
"""
import glob, json, os, sys
from bisect import bisect_right
import numpy as np, polars as pl
sys.path.insert(0, ".")
from src.core.twap import last_minute_probability

VALID_SINCE = 1797344705.0
ORACLE_DELAY = float(os.getenv("ORACLE_DELAY", "0.9"))   # sensitivity only, the verdict is on 0.9
BOOK_MAX_LAG, BIN_MAX_AGE = 1.0, 2.0
EDGE, TMIN, TMAX, MAX_ENT, QMAX = 0.25, 5.0, 58.0, 3, 100.0
FEE, GAS, MIN_USD, STEP = 0.05, 0.03, 1.0, 0.25
COLS = ["timestamp", "best_bid", "best_bid_qty", "best_ask", "best_ask_qty", "oracle_price", "ext_price", "exchange_ts"]


def load(dirs):
    """Three thin series, so a week of 1000-event/s recordings fits in memory: every oracle
    change, Binance at 20 Hz, and the book only around the final minute."""
    files = sorted({f for d in dirs for f in glob.glob(os.path.join(d, "**", "ticks*.parquet"), recursive=True) if "merton" in f})
    o, x, b = [], [], []
    for f in files:
        try:
            d = pl.read_parquet(f, columns=COLS).filter(pl.col("timestamp") >= VALID_SINCE)
        except Exception as e:
            print("skip", f, e); continue
        o.append(d.select("timestamp", "oracle_price").drop_nulls())
        x.append(d.select("timestamp", "ext_price").drop_nulls().group_by((pl.col("timestamp") * 20).floor().alias("k")).last().drop("k"))
        b.append(d.filter(pl.col("timestamp") % 300 >= 235).drop("oracle_price", "ext_price"))
    o = pl.concat(o).sort("timestamp")
    o = o.filter(pl.col("oracle_price") != pl.col("oracle_price").shift(1).fill_null(-1))
    return o, pl.concat(x).sort("timestamp"), pl.concat(b).unique("timestamp", keep="last").sort("timestamp")


def main():
    outcomes = json.load(open(sys.argv[1]))
    o, x, df = load(sys.argv[2:])
    print(f"book rows {df.height:,}  oracle prints {o.height:,}  from {df['timestamp'][0]:.0f} to {df['timestamp'][-1]:.0f}")

    o_recv = o["timestamp"].to_numpy(); o_px = o["oracle_price"].to_numpy(); o_ts = o_recv - ORACLE_DELAY
    x_t, x_px = x["timestamp"].to_numpy(), x["ext_price"].to_numpy()
    bk = df.drop_nulls(["best_bid", "best_ask"]).filter(pl.col("best_ask") > pl.col("best_bid"))
    bt = bk["timestamp"].to_numpy(); bb, ba = bk["best_bid"].to_numpy(), bk["best_ask"].to_numpy()
    bbq, baq = bk["best_bid_qty"].fill_null(0).to_numpy(), bk["best_ask_qty"].fill_null(0).to_numpy()
    blag = bt - bk["exchange_ts"].fill_null(-1e18).to_numpy()

    def book(t):
        i = np.searchsorted(bt, t, side="right") - 1
        return i if i >= 0 and t - bt[i] < 3 else None

    def binance(t):
        i = np.searchsorted(x_t, t, side="right") - 1
        return x_px[i] if i >= 0 and t - x_t[i] <= BIN_MAX_AGE else None

    def p_chainlink(K, t, E):
        lo = np.searchsorted(o_ts, E - 420)
        n = int(np.searchsorted(o_recv, t, side="right"))
        return last_minute_probability(list(zip(o_ts[lo:n].tolist(), o_px[lo:n].tolist())), K, t, E, o_ts[lo:n].tolist())

    # The simulator must see what the bot saw: p at the live signals' own times and strikes.
    sfiles = [f for d in sys.argv[2:] for f in glob.glob(os.path.join(d, "**", "signals.csv"), recursive=True) if "merton" in f]
    if sfiles:
        s = pl.concat([pl.read_csv(f, infer_schema_length=0) for f in sfiles]).unique()
        s = s.select(pl.col("timestamp", "strike", "model_prob").cast(pl.Float64)).filter(pl.col("timestamp") >= bt[0])
        d = [(mp, p_chainlink(K, t, (int(t) // 300 + 1) * 300)) for t, K, mp in s.iter_rows()]
        d = np.array([(a, b) for a, b in d if b is not None])
        if len(d):
            err = np.abs(d[:, 0] - d[:, 1])
            print(f"live signals re-priced: {len(d)}  |p_live - p_bt| median {np.median(err):.3f}  p90 {np.quantile(err, .9):.3f}  "
                  f"same side of the edge {np.mean((d[:, 1] > 0.5) == (d[:, 0] > 0.5)):.2f}")

    arms = ("chainlink", "nowcast", "nowcast_recv")
    lats = (0.0, 0.3, 1.0)
    trades = {(a, L): [] for a in arms for L in lats}
    calib, sig = [], []
    for E in sorted(int(e) for e in outcomes):
        oc = outcomes[str(E)]
        if oc.get("out") not in (0.0, 1.0) or not oc.get("k") or E - 360 < bt[0] or E > bt[-1]:
            continue
        out, K = oc["out"], float(oc["k"])
        lo, hi = np.searchsorted(o_ts, E - 420), np.searchsorted(o_ts, E + 1)
        cts, cpx, crecv = o_ts[lo:hi].tolist(), o_px[lo:hi].tolist(), o_recv[lo:hi]
        state = {(a, L): [0, -9.0, -9.0] for a in arms for L in lats}   # entries, last entry t, busy until
        for tau in np.arange(TMAX, TMIN - 1e-9, -STEP):
            t = E - tau
            i = book(t)
            if i is None or blag[i] > BOOK_MAX_LAG:
                continue
            n = int(np.searchsorted(crecv, t, side="right"))          # prints received by t
            if n == 0:
                continue
            ticks, times = list(zip(cts[:n], cpx[:n])), cts[:n]
            p = {"chainlink": last_minute_probability(ticks, K, t, E, times)}
            b_now = binance(t)
            for a, ref_t in (("nowcast", times[-1]), ("nowcast_recv", crecv[n - 1])):
                b_ref = binance(ref_t)
                if p["chainlink"] is None or b_now is None or b_ref is None:
                    p[a] = p["chainlink"]
                else:
                    nc = ticks[-1][1] * b_now / b_ref
                    p[a] = last_minute_probability(ticks + [(t, nc)], K, t, E, times + [t])
            if p["chainlink"] is None:
                continue
            calib.append((E, tau, p["chainlink"], p["nowcast"], (bb[i] + ba[i]) / 2, out))
            sig.append((t, p["chainlink"]))
            for a in arms:
                pa = p[a]
                if pa is None:
                    continue
                side = "YES" if pa - ba[i] > EDGE else "NO" if bb[i] - pa > EDGE else None
                if side is None:
                    continue
                lim = ba[i] if side == "YES" else bb[i]
                for L in lats:
                    st = state[(a, L)]
                    if st[0] >= MAX_ENT or t - st[1] < 1.0 or t < st[2]:
                        continue
                    st[1], st[2] = t, t + L
                    k = book(t + L)
                    if k is None or t + L >= E:
                        continue
                    if side == "YES":
                        if ba[k] > lim: continue
                        px, q, pay = ba[k], min(QMAX, baq[k]), out
                    else:
                        if bb[k] < lim: continue
                        px, q, pay = 1 - bb[k], min(QMAX, bbq[k]), 1 - out
                    if q * px < MIN_USD:
                        continue
                    st[0] += 1
                    fee = FEE * px * (1 - px)
                    trades[(a, L)].append((E, tau, side, px, q, pay, q * (pay - px - fee) - GAS, pa if side == "YES" else 1 - pa))

    cal = pl.DataFrame(calib, schema=["E", "tau", "p_cl", "p_nc", "mid", "out"], orient="row")
    print(f"cycles evaluated {cal['E'].n_unique()}, evaluations {cal.height:,}")
    print("Brier, last minute (lower = better):", cal.select(
        *[((pl.col(c) - pl.col("out")) ** 2).mean().round(4).alias(c) for c in ("p_cl", "p_nc", "mid")]).row(0, named=True))
    pl.DataFrame(sig, schema=["t", "p"], orient="row").write_parquet(os.getenv("SIG_OUT", "nowcast_bt_signals.parquet"))

    pl.DataFrame([(a, L) + r for (a, L), tr in trades.items() for r in tr],
                 schema=["arm", "lat", "E", "tau", "side", "px", "q", "pay", "pnl", "p"], orient="row"
                 ).write_parquet(os.getenv("TRADES_OUT", "nowcast_bt_trades.parquet"))
    print(f"\n{'arm':13} {'lat':>5} {'fills':>5} {'cyc':>4} {'px':>5} {'p':>5} {'won':>5} {'c/ct':>6} {'$':>8} {'t_cyc':>6} {'1st half':>9} {'2nd half':>9}")
    for (a, L), tr in trades.items():
        if not tr:
            print(f"{a:13} {int(L*1000):5d} none"); continue
        t = pl.DataFrame(tr, schema=["E", "tau", "side", "px", "q", "pay", "pnl", "p"], orient="row")
        pc = t.group_by("E").agg(pl.col("pnl").sum())["pnl"].to_numpy()
        tc = pc.mean() / pc.std(ddof=1) * np.sqrt(len(pc)) if len(pc) > 1 else float("nan")
        med = np.median(t["E"].to_numpy())
        c = 100 * t["pnl"].sum() / t["q"].sum()
        print(f"{a:13} {int(L*1000):5d} {t.height:5d} {len(pc):4d} {t['px'].mean():5.2f} {t['p'].mean():5.2f} {t['pay'].mean():5.2f} "
              f"{c:+6.1f} {t['pnl'].sum():+8.0f} {tc:+6.2f} {t.filter(pl.col('E') <= med)['pnl'].sum():+9.0f} {t.filter(pl.col('E') > med)['pnl'].sum():+9.0f}")


if __name__ == "__main__":
    main()
