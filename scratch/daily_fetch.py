"""Downloads resolved daily 'Bitcoin Up or Down on <date>' events: strike/final, outcome, YES price
history for the last 6 h, and the Binance 1m klines they resolve on. Output: scratch/daily/data.json"""
import json, sys, time, urllib.request, datetime as dt
def g(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
        except Exception as e: time.sleep(1.5)
    return None
out, d = [], dt.date(2026, 7, 1)
while d < dt.date(2026, 11, 3):
    slug = f"bitcoin-up-or-down-on-{d.strftime('%B').lower()}-{d.day}-{d.year}"
    d += dt.timedelta(days=1)
    e = g("https://gamma-api.polymarket.com/events?slug=" + slug)
    if not e: continue
    e = e[0]; m = e["markets"][0]; md = e.get("eventMetadata") or {}
    if not m.get("closed") or m.get("umaResolutionStatus") != "resolved": continue
    end = int(dt.datetime.fromisoformat(m["endDate"].replace("Z", "+00:00")).timestamp())
    ups = json.loads(m["outcomePrices"]); up = float(ups[0]) > 0.5
    tok = json.loads(m["clobTokenIds"])[0]
    h = g(f"https://clob.polymarket.com/prices-history?market={tok}&startTs={end-6*3600}&endTs={end+120}&fidelity=1")
    hist = [(x["t"], x["p"]) for x in (h or {}).get("history", [])]
    out.append(dict(slug=slug, end=end, up=up, K=md.get("priceToBeat"), final=md.get("finalPrice"), hist=hist))
    print(slug, up, md.get("priceToBeat"), md.get("finalPrice"), len(hist), file=sys.stderr)
# klines: from first end-2d to last end+2min
t0 = (out[0]["end"] - 3 * 86400) * 1000; t1 = (out[-1]["end"] + 120) * 1000
k, t = [], t0
while t < t1:
    r = g(f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1m&startTime={t}&limit=1000")
    if not r: break
    k += [(x[0] // 1000, float(x[1]), float(x[4])) for x in r]; t = r[-1][0] + 60000
json.dump(dict(events=out, klines=k), open("scratch/daily/data.json", "w"))
print(len(out), "events,", len(k), "klines")
