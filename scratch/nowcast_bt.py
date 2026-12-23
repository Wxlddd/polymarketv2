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

Variants (added 2026-12-21, after the result below, each with its reason in VARIANTS): chosen on
period A (to 2026-12-19 00:00 UTC) by cycle t at 300 ms, tested on period B (after). Running ten
variants on one week inflates the best one; B is the only number that counts.
  300 ms, c/contract (t) in A -> B:  nowcast +13.6 (2.5) -> +9.0 (1.4)   nc_tau30 +32.2 (4.2) -> +11.1 (1.3, chosen)
  nc_tau15 +24.5 -> +11.3 (1.7)   nc_edge35 +23.4 -> +21.7 (2.5)   nc_sig15 +12.7 -> +10.0 (1.7)
  nc_edge15 +3.3 -> -4.4   nc_blend +5.8 -> +1.9   nc_1entry +16.1 -> +1.4
  Reading: the chosen variant does not beat the plain nowcast in B. What holds in both periods is
  "fewer, larger, earlier": a higher bar and no final seconds help, a lower bar hurts, i.e. the model
  is still overconfident. B is ~50 cycles: judge all variants again on the next week.

Without Chainlink (added 2026-12-23: PolyBolt has refused the feed without a key since 12-21 16:59 UTC).
"basis" rebuilds the oracle from Binance alone: chainlink(s) ~ binance(s - BASIS_DELTA) * K / (Binance
average over the strike minute, same shift), K being the published priceToBeat, itself a Chainlink
average. The oracle trails by BASIS_DELTA, so at t its path is known up to t + BASIS_DELTA.
  Fixed before any PnL: BASIS_DELTA = 3 s, the lowest settlement error on period A (rmse 1.5 $; same
  outcome as Gamma in 99.5% of 1643 cycles, our Chainlink rebuild 99.6%). K came in time in ~98% of
  cycles (median 102 s after the start). Primary arm: basis35 at 300 ms, against nc_edge35 on the
  same cycles; it replaces Chainlink only if net > 0 with t > 2 and positive in both periods.
  Result, 300 ms, c/contract (t), all / A / B:  basis35 +20.4 (2.6) / +28.7 (2.2) / +15.6 (1.6), 34 cycles;
  nc_edge35 +22.5 (4.0) / +23.4 / +21.7, 67 cycles.  basis25 +14.6 (2.5).  basis35 at 1000 ms +12.6 (1.4).
  Lag 2 / 4 s: basis35 +15.1 (2.4) / +14.7 (2.1).  Without its 5 best cycles basis35 keeps 447 of 1290 $.
  Verdict: passes. Caveats: 34 cycles, the same week edge 0.35 was picked on, p 0.73 vs 0.51 won.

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
from statistics import NormalDist
import numpy as np, polars as pl
sys.path.insert(0, ".")
from src.core.twap import last_minute_probability

VALID_SINCE = 1797344705.0
ORACLE_DELAY = float(os.getenv("ORACLE_DELAY", "0.9"))   # sensitivity only, the verdict is on 0.9
BASIS_DELTA = float(os.getenv("BASIS_DELTA", "3.0"))     # sensitivity only, the verdict is on 3.0
BOOK_MAX_LAG, BIN_MAX_AGE = 1.0, 2.0
EDGE, TMIN, TMAX, MAX_ENT, QMAX = 0.25, 5.0, 58.0, 3, 100.0
FEE, GAS, MIN_USD, STEP = 0.05, 0.03, 1.0, 0.25
ND = NormalDist()
SPLIT = 1797638400.0        # 2026-12-19 00:00 UTC: period A before (choose), period B after (test)
# Variants, fixed before running them (2026-12-21). Each has a reason that is not "it did well here":
# (name, probability, edge, tau min, tau max, max entries, sigma multiplier, weight on the model vs book mid)
VARIANTS = [
    ("chainlink",    "chainlink",    .25,  5, 58, 3, 1.0, 1.0),  # live today
    ("nowcast",      "nowcast",      .25,  5, 58, 3, 1.0, 1.0),  # the pre-registered nowcast arm
    ("nowcast_recv", "nowcast_recv", .25,  5, 58, 3, 1.0, 1.0),  # nowcast as main.py computes it today
    # Final 15 s: sigma*sqrt(tau/3) is a few dollars, so our own input errors (assumed oracle delay,
    # strike/settlement rebuild: 11 of 252 cycles disagreed with Gamma, missing prints) swing p 0.1 <-> 0.9.
    ("nc_tau15",     "nowcast",      .25, 15, 58, 3, 1.0, 1.0),
    # The Binance lead is news about the part of the average still to come: worth most early in the minute.
    ("nc_tau30",     "nowcast",      .25, 30, 58, 3, 1.0, 1.0),
    # 0.25 was set for the overconfident oracle-only model; the fee is <= 1.25 c, so 0.15 is still ample.
    ("nc_edge15",    "nowcast",      .15,  5, 58, 3, 1.0, 1.0),
    # The opposite reading: the side we buy still wins far less than p says, so ask for more.
    ("nc_edge35",    "nowcast",      .35,  5, 58, 3, 1.0, 1.0),
    # Overconfident in every bucket: the 1 s std of a smoothed oracle misses jumps and the nowcast's own
    # error, so widen the distribution, the direct fix for overconfidence.
    ("nc_sig15",     "nowcast",      .25,  5, 58, 3, 1.5, 1.0),
    # The book mid forecasts as well as the nowcast (Brier 0.072 vs 0.074): averaging two comparable
    # forecasts with different errors beats both; the half-weight halves the gap, hence edge 0.10.
    ("nc_blend",     "nowcast",      .10,  5, 58, 3, 1.0, 0.5),
    # Re-entries bet the same outcome again after the market did not come our way: weak evidence we were wrong.
    ("nc_1entry",    "nowcast",      .25,  5, 58, 1, 1.0, 1.0),
    # No Chainlink feed: Binance shifted and scaled to the published strike (see the docstring).
    ("basis35",      "basis",        .35,  5, 58, 3, 1.0, 1.0),
    ("basis25",      "basis",        .25,  5, 58, 3, 1.0, 1.0),
]
COLS = ["timestamp", "best_bid", "best_bid_qty", "best_ask", "best_ask_qty", "oracle_price", "ext_price", "exchange_ts"]


def load(dirs):
    """Three thin series, so a week of 1000-event/s recordings fits in memory: every oracle
    change, Binance at 20 Hz, and the book only around the final minute."""
    if cache := os.getenv("CACHE"):       # the three series, saved from an earlier load
        return tuple(pl.read_parquet(os.path.join(cache, f"c_{n}.parquet")) for n in "oxb")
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


def cycle_t(t):
    pc = t.group_by("E").agg(pl.col("pnl").sum())["pnl"].to_numpy()
    return pc.mean() / pc.std(ddof=1) * np.sqrt(len(pc)) if len(pc) > 1 else float("nan")


def period(t):
    if t.height < 2:
        return f"{'-':>7} {'-':>5}"
    return f"{100 * t['pnl'].sum() / t['q'].sum():+7.1f} {cycle_t(t):+5.2f}"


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

    arms = [v[0] for v in VARIANTS]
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
        # Binance on a 0.5 s grid, shifted and scaled to the strike; None if it has a hole > 10 s
        bs = np.arange(E - 420, E + 0.1, 0.5)
        bi = np.searchsorted(x_t, bs - BASIS_DELTA, side="right") - 1
        strike_min = (bs >= E - 360) & (bs < E - 300)
        bpx = None if bi[0] < 0 or (bs - BASIS_DELTA - x_t[bi]).max() > 10 else x_px[bi] * K / x_px[bi][strike_min].mean()
        bs = bs.tolist()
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
            p["basis"] = None
            if bpx is not None and b_now is not None:
                tk = t + BASIS_DELTA          # known up to here: nothing after Binance's price at t is used
                m = bisect_right(bs, tk)
                if tk < E:
                    p["basis"] = last_minute_probability(
                        list(zip(bs[:m], bpx[:m].tolist())) + [(tk, b_now * bpx[0] / x_px[bi[0]])], K, tk, E, bs[:m] + [tk])
            if p["chainlink"] is None:
                continue
            calib.append((E, tau, p["chainlink"], p["nowcast"], p["basis"], (bb[i] + ba[i]) / 2, out))
            sig.append((t, p["chainlink"]))
            mid = (bb[i] + ba[i]) / 2
            for a, src, edge, tmin, tmax, max_ent, sig_k, w in VARIANTS:
                pa = p[src]
                if pa is None or not tmin <= tau <= tmax:
                    continue
                if sig_k != 1.0:
                    pa = ND.cdf(ND.inv_cdf(min(max(pa, 1e-12), 1 - 1e-12)) / sig_k)
                pa = w * pa + (1 - w) * mid
                side = "YES" if pa - ba[i] > edge else "NO" if bb[i] - pa > edge else None
                if side is None:
                    continue
                lim = ba[i] if side == "YES" else bb[i]
                for L in lats:
                    st = state[(a, L)]
                    if st[0] >= max_ent or t - st[1] < 1.0 or t < st[2]:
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

    cal = pl.DataFrame(calib, schema=["E", "tau", "p_cl", "p_nc", "p_basis", "mid", "out"], orient="row", infer_schema_length=None)
    print(f"cycles evaluated {cal['E'].n_unique()}, evaluations {cal.height:,}")
    print("Brier, last minute (lower = better):", cal.select(
        *[((pl.col(c) - pl.col("out")) ** 2).mean().round(4).alias(c) for c in ("p_cl", "p_nc", "p_basis", "mid")]).row(0, named=True))
    pl.DataFrame(sig, schema=["t", "p"], orient="row").write_parquet(os.getenv("SIG_OUT", "nowcast_bt_signals.parquet"))

    pl.DataFrame([(a, L) + r for (a, L), tr in trades.items() for r in tr],
                 schema=["arm", "lat", "E", "tau", "side", "px", "q", "pay", "pnl", "p"], orient="row"
                 ).write_parquet(os.getenv("TRADES_OUT", "nowcast_bt_trades.parquet"))
    print(f"\n{'arm':13} {'lat':>5} {'fills':>5} {'cyc':>4} {'px':>5} {'p':>5} {'won':>5} {'c/ct':>6} {'$':>8} {'t_cyc':>6}"
          f" {'A c/ct':>7} {'A t':>5} {'B c/ct':>7} {'B t':>5}")
    for (a, L), tr in trades.items():
        if not tr:
            print(f"{a:13} {int(L*1000):5d} none"); continue
        t = pl.DataFrame(tr, schema=["E", "tau", "side", "px", "q", "pay", "pnl", "p"], orient="row")
        pc = t.group_by("E").agg(pl.col("pnl").sum())["pnl"].to_numpy()
        tc = pc.mean() / pc.std(ddof=1) * np.sqrt(len(pc)) if len(pc) > 1 else float("nan")
        c = 100 * t["pnl"].sum() / t["q"].sum()
        print(f"{a:13} {int(L*1000):5d} {t.height:5d} {len(pc):4d} {t['px'].mean():5.2f} {t['p'].mean():5.2f} {t['pay'].mean():5.2f} "
              f"{c:+6.1f} {t['pnl'].sum():+8.0f} {tc:+6.2f} {period(t.filter(pl.col('E') < SPLIT))} {period(t.filter(pl.col('E') >= SPLIT))}")

    # Selection rule, fixed before the run: among the nowcast variants, the best cycle t in period A at
    # 300 ms is the one to run in paper; period B is its test, against the plain nowcast arm.
    cand = {a: pl.DataFrame(trades[(a, 0.3)], schema=["E", "tau", "side", "px", "q", "pay", "pnl", "p"], orient="row")
            for a, src, *_ in VARIANTS if src == "nowcast" and trades[(a, 0.3)]}
    best = max(cand, key=lambda a: cycle_t(cand[a].filter(pl.col("E") < SPLIT)))
    print(f"\nchosen on period A: {best}  ->  period B (c/ct, t): {period(cand[best].filter(pl.col('E') >= SPLIT))}"
          f"   plain nowcast in B: {period(cand['nowcast'].filter(pl.col('E') >= SPLIT))}")

if __name__ == "__main__":
    main()
