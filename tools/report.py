"""Daily Telegram summary of every paper strategy under LOG_DIR.

PnL is read from the `capital` column of trades.csv (cash + mark-to-market after each row),
so it includes taker fees and gas, which the per-settlement `pnl` column leaves out. Each
process restart starts a new run at INITIAL_CAPITAL, so runs are summed, not chained.

    uv run python tools/report.py            # print
    uv run python tools/report.py --send     # also send to Telegram (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)
"""
import csv
import glob
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict

LOG_DIR = os.getenv("LOG_DIR", "logs")
CAPITAL = float(os.getenv("INITIAL_CAPITAL", "10000"))
DAY = 86400
# Results before these times are left out. 5m ("merton"): until the 2026-12-15 14:25 UTC deploy
# the book was read 4-30 s late, so its paper fills were not real (see CLAUDE.md invariants).
# From 2026-12-21 15:00 UTC the rule is Binance nowcast + edge 0.35; the oracle-only edge-0.25 week
# before it (no edge, about -3 c) is in scratch/nowcast_bt.py, so the clock restarts here.
# That rule ran two hours: no Chainlink price from 12-21 16:59 UTC. Since 2026-12-25 12:20 UTC the oracle is
# rebuilt from Binance (src/ingestion/basis_oracle.py), so the clock restarts once more.
# Daily: until 2027-01-01 19:00 UTC plain Binance was compared with a Chainlink strike (6-13 bp apart),
# so every entry was a YES; since then on the rebuilt oracle too.
VALID_SINCE = {"merton": 1798201200.0, "daily_fhs": 1798830000.0, "daily_brownian": 1798830000.0}
EDGES = (0.0, 0.1, 0.25, 0.3, 0.4, 1.01)     # buckets of |p - touch| at the signal


def load(log_dir=LOG_DIR):
    """{strategy: [run rows...]}, each run a list of trade dicts in time order."""
    runs = defaultdict(list)
    for path in glob.glob(os.path.join(log_dir, "*", "*", "*", "trades.csv")):
        strategy = path.split(os.sep)[-3]
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("capital")]
        if rows:
            runs[(strategy, path.split(os.sep)[-2])] += rows
    out = defaultdict(list)
    for (strategy, _), rows in runs.items():
        rows = sorted(rows, key=lambda r: float(r["timestamp"]))
        if float(rows[0]["timestamp"]) >= VALID_SINCE.get(strategy, 0.0):   # whole runs only: PnL is capital-based
            out[strategy].append(rows)
    return out


def by_edge(log_dir=LOG_DIR):
    """{strategy: [(lo, hi, fills, mean p of the side bought, win rate, net c/contract)]} for the
    fills actually made. Fills pair with their signals in order (one order in flight at a time);
    the outcome is the probes' payoff. Says whether bigger edges pay more and whether p is calibrated."""
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0, 0.0]))
    for sig_path in glob.glob(os.path.join(log_dir, "*", "*", "*", "signals.csv")):
        run = os.path.dirname(sig_path)
        strategy = run.split(os.sep)[-2]
        since = VALID_SINCE.get(strategy, 0.0)
        read = lambda name: list(csv.DictReader(open(os.path.join(run, name), newline="", encoding="utf-8"))) \
            if os.path.exists(os.path.join(run, name)) else []
        sigs = [r for r in read("signals.csv") if r["status"] in ("LASTMIN_BUY_YES", "LASTMIN_BUY_NO")]
        buys = [r for r in read("trades.csv") if r["side"].startswith("BUY")]
        probes = {}
        for r in read("probes.csv"):
            probes.setdefault(r["signal_ts"], r)
            if float(r["fill_qty"]) > 0 and float(probes[r["signal_ts"]]["fill_qty"]) <= 0:
                probes[r["signal_ts"]] = r
        for s, b in zip(sigs, buys):
            pr = probes.get(s["timestamp"])
            side = s["status"][len("LASTMIN_"):]
            if pr is None or b["side"] != side or float(s["timestamp"]) < since:
                continue
            yes = side == "BUY_YES"
            p = float(s["model_prob"]) if yes else 1.0 - float(s["model_prob"])
            touch = float(pr["limit"]) if yes else 1.0 - float(pr["limit"])
            px = float(b["vwap"])
            pv = float(pr["vwap"])
            rate = float(pr["fee"]) / (pv * (1 - pv)) if 0 < pv < 1 and float(pr["fee"]) > 0 else 0.05
            k = next(i for i in range(len(EDGES) - 1) if round(p - touch, 9) < EDGES[i + 1])
            a = acc[strategy][k]
            a[0] += 1
            a[1] += p
            a[2] += float(pr["payoff"])
            a[3] += 100 * (float(pr["payoff"]) - px - rate * px * (1 - px))
    return {s: [(EDGES[k], EDGES[k + 1], a[0], a[1] / a[0], a[2] / a[0], a[3] / a[0])
                for k, a in sorted(ks.items())] for s, ks in acc.items()}


def summarise(runs, now):
    total = day = 0.0
    cycles = []                       # per-cycle net result at the official outcome, for hit rate and t
    entries = entries_day = 0
    for rows in runs:
        cap0 = CAPITAL
        before = CAPITAL
        settles = defaultdict(float)  # strike (one per cycle) -> net result
        for r in rows:
            ts, cap = float(r["timestamp"]), float(r["capital"])
            if r["side"].startswith("BUY"):
                entries += 1
                entries_day += ts >= now - DAY
            if r["side"].startswith("SETTLE"):
                if r["side"] == "SETTLE_ADJUST":      # the venue's correction belongs to its own cycle, not a new one
                    settles[r.get("strike")] += float(r["pnl"])
                    cap0 += float(r["pnl"])
                else:
                    settles[r.get("strike")] += cap - cap0
                    cap0 = cap
            if ts < now - DAY:
                before = cap
        cycles += settles.values()
        last = float(rows[-1]["capital"])
        total += last - CAPITAL
        day += last - before
    t = None
    if len(cycles) > 2:
        m = sum(cycles) / len(cycles)
        sd = math.sqrt(sum((x - m) ** 2 for x in cycles) / (len(cycles) - 1))
        t = m / (sd / math.sqrt(len(cycles))) if sd > 0 else None
    wins = sum(x > 0 for x in cycles)
    return dict(total=total, day=day, entries=entries, entries_day=entries_day,
                n=len(cycles), wins=wins, t=t)


def latency(log_dir=LOG_DIR):
    """{strategy: {delay_ms: (net c/contract, signals filled, signals)}} from probes.csv: the same
    IOC priced 0/250/1000/2000 ms after each signal, after fee, against the cycle's outcome."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0, 0]))
    for path in glob.glob(os.path.join(log_dir, "*", "*", "*", "probes.csv")):
        strategy = path.split(os.sep)[-3]
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if float(r.get("signal_ts") or 0.0) < VALID_SINCE.get(strategy, 0.0):
                    continue
                a = acc[strategy][int(r["delay_ms"])]
                q = float(r["fill_qty"])
                a[0] += q * (float(r["payoff"]) - float(r["vwap"]) - float(r["fee"]))
                a[1] += q
                a[2] += q > 0
                a[3] += 1
    return {s: {d: (100 * a[0] / a[1] if a[1] else None, a[2], a[3]) for d, a in sorted(ds.items())}
            for s, ds in acc.items()}


def text(now=None):
    now = now or time.time()
    lines = [f"📊 polymarketv2 · {time.strftime('%d %b %H:%M UTC', time.gmtime(now))}"]
    data = load()
    lat = latency()
    edge = by_edge()
    if not data:
        return lines[0] + "\nNessun trade registrato." + health()
    for strategy in sorted(data):
        s = summarise(data[strategy], now)
        hit = f"{s['wins']}/{s['n']}" if s["n"] else "—"
        t = f"t={s['t']:.2f}" if s["t"] is not None else "t=—"
        lines.append(f"\n<b>{strategy}</b>\n24h: {s['day']:+.2f}$ · {s['entries_day']} ingressi\n"
                     f"totale: {s['total']:+.2f}$ · vinti {hit} · {t}")
        if strategy in lat:
            cells = [f"{d}ms {c:+.1f}c ({k}/{n})" if c is not None else f"{d}ms — (0/{n})"
                     for d, (c, k, n) in lat[strategy].items()]
            lines.append("latenza: " + " · ".join(cells))
        for lo, hi, n, p, win, c in edge.get(strategy, []):
            band = f"≥{lo:.2f}" if hi > 1 else f"{lo:.2f}–{hi:.2f}"
            lines.append(f"vantaggio {band}: {n} fill · p {p:.2f} vs vinti {win:.2f} · {c:+.1f}c")
    return "\n".join(lines) + health()


def health():
    """Service states and free disk, on the server only (systemd)."""
    if not shutil.which("systemctl"):
        return ""
    units = subprocess.run("systemctl list-units 'polymarket*' --all --no-legend --plain",
                           shell=True, capture_output=True, text=True).stdout.split("\n")
    states = [f"{'🟢' if ' active running' in u else '🔴'} {u.split()[0].replace('.service', '')}"
              for u in units if u.strip()]
    free = shutil.disk_usage(LOG_DIR).free / 1e9
    return "\n\n" + "\n".join(states) + f"\ndisco libero: {free:.1f} GB"


def send(msg):
    tok, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    data = urllib.parse.urlencode({"chat_id": chat, "text": msg, "parse_mode": "HTML"}).encode()
    urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data, timeout=20)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        import tempfile
        VALID_SINCE.clear()            # the sample data below has old dates
        d = tempfile.mkdtemp()
        run = os.path.join(d, "2026-12-12", "daily_fhs", "live_1")
        os.makedirs(run)
        now = 1_800_000_000
        with open(os.path.join(run, "trades.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "side", "strike", "pnl", "capital"])
            w.writerow([now - 2 * DAY, "BUY_YES", 1, 0, 9950])
            w.writerow([now - 2 * DAY + 60, "SETTLE_YES", 1, 0, 10040])    # +40 two days ago
            w.writerow([now - 3600, "BUY_NO", 2, 0, 10000])
            w.writerow([now - 3000, "SETTLE_NO", 2, 0, 10080])             # booked as a +40 win...
            w.writerow([now - 2900, "SETTLE_ADJUST", 2, -100, 9980])       # ...the venue says -60: still one cycle
        s = summarise(load(d)["daily_fhs"], now)
        assert (round(s["total"]), round(s["day"]), s["n"], s["wins"], s["entries_day"]) == (-20, -60, 2, 1, 1), s
        with open(os.path.join(run, "probes.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["delay_ms", "fill_qty", "vwap", "fee", "payoff"])
            w.writerow([0, 100, 0.40, 0.01, 1.0])      # +59c
            w.writerow([0, 100, 0.60, 0.01, 0.0])      # -61c
            w.writerow([1000, 0, 0.0, 0.0, 1.0])       # nothing left at the limit
        lt = latency(d)["daily_fhs"]
        assert abs(lt[0][0] - (-1.0)) < 1e-9 and lt[0][1:] == (2, 2) and lt[1000] == (None, 0, 1), lt
        run2 = os.path.join(d, "2026-12-12", "daily_brownian", "live_2")
        os.makedirs(run2)
        for name, rows in {
            "signals.csv": [["timestamp", "model_prob", "status"],
                            ["5.0", 0.30, "LASTMIN_BUY_NO"],                     # p(NO) 0.70 vs touch 0.40: edge 0.30
                            ["6.0", 0.30, "LASTMIN_BUY_NO_IOC_FILL_TOO_SMALL"]],  # not filled: ignored
            "trades.csv": [["timestamp", "side", "vwap", "capital"], [5.3, "BUY_NO", 0.40, 9960]],
            "probes.csv": [["signal_ts", "delay_ms", "limit", "fill_qty", "vwap", "fee", "payoff"],
                           ["5.0", 0, 0.60, 100, 0.40, 0.012, 1.0]],            # fee rate 0.05, NO won
        }.items():
            with open(os.path.join(run2, name), "w", newline="") as f:
                csv.writer(f).writerows(rows)
        (lo, hi, n, p, win, c), = by_edge(d)["daily_brownian"]
        assert (lo, hi, n, round(p, 2), win, round(c, 1)) == (0.3, 0.4, 1, 0.7, 1.0, 58.8), (lo, hi, n, p, win, c)
        print("report ok")
        sys.exit(0)
    msg = text()
    print(msg)
    if "--send" in sys.argv:
        send(msg)
