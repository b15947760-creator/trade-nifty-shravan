#!/usr/bin/env python3
"""
Daily trade analysis app (Nifty/Sensex stocks, indices, Gold, Forex).

Setup:   pip install yfinance pandas requests feedparser anthropic
Env:     TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, ANTHROPIC_API_KEY (optional), CAPITAL (default 100000)

Usage:
  python trade_app.py scan            # all Nifty 50 stocks, daily-chart signals (run ~8:45 AM)
  python trade_app.py nifty           # Nifty + Sensex 9:20 opening-range plan (run 9:21 AM)
  python trade_app.py sym gold        # any instrument: gold, silver, crude, usdinr, eurusd, RELIANCE.NS ...
Output: Telegram message + dashboard.html (open in browser)
Educational tool only, not financial advice. Paper-trade it before using real money.
"""
import os, sys, json, html, datetime as dt
import requests, pandas as pd, yfinance as yf

CAPITAL = float(os.getenv("CAPITAL", "100000"))
RISK_PCT = 0.01          # risk 1% of capital per trade
ATR_MULT = 1.5           # stop loss = 1.5 x ATR
T1_R, T2_R = 2.0, 3.0    # targets in R multiples

# Edit this list when index composition changes. Sensex 30 stocks are almost all inside Nifty 50.
NIFTY50 = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL
CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HINDALCO HINDUNILVR ICICIBANK
INDIGO INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC POWERGRID RELIANCE SBILIFE SBIN
SHRIRAMFIN SUNPHARMA TATACONSUMER TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO""".split()

ALIAS = {"gold": "GC=F", "silver": "SI=F", "crude": "CL=F", "usdinr": "INR=X", "eurusd": "EURUSD=X",
         "gbpusd": "GBPUSD=X", "usdjpy": "JPY=X", "nifty": "^NSEI", "sensex": "^BSESN", "banknifty": "^NSEBANK"}

NEWS_FEEDS = ["https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
              "https://www.moneycontrol.com/rss/marketreports.xml"]

# ---------------- indicators ----------------
def indicators(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    df["ema20"], df["ema50"] = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    ls = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + g / ls.replace(0, 1e-9))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd"], df["macds"] = macd, macd.ewm(span=9, adjust=False).mean()
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["vr"] = v / v.rolling(20).mean()
    df["hh20"], df["ll20"] = h.rolling(20).max().shift(), l.rolling(20).min().shift()
    return df

def analyze(ticker, period="1y", interval="1d"):
    """Return a trade plan dict or None. Levels are computed by code, not guessed."""
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    if len(df) < 60:
        return None
    df = indicators(df.copy()); x, p = df.iloc[-1], df.iloc[-2]
    c = x.Close
    bull = sum([c > x.ema20, x.ema20 > x.ema50, 50 < x.rsi < 72, x.macd > x.macds,
                x.vr > 1.3 and c > p.Close, c >= x.hh20 * 0.995])
    bear = sum([c < x.ema20, x.ema20 < x.ema50, 28 < x.rsi < 50, x.macd < x.macds,
                x.vr > 1.3 and c < p.Close, c <= x.ll20 * 1.005])
    side = "BUY" if bull >= 4 and bull - bear >= 2 else "SELL" if bear >= 4 and bear - bull >= 2 else "WAIT"
    risk = ATR_MULT * x.atr
    s = 1 if side == "BUY" else -1
    plan = dict(sym=ticker.replace(".NS", ""), side=side, score=max(bull, bear), price=round(c, 2),
                rsi=round(x.rsi, 1), vr=round(x.vr, 2) if pd.notna(x.vr) else 0,
                entry=round(c, 2), sl=round(c - s * risk, 2), t1=round(c + s * T1_R * risk, 2),
                t2=round(c + s * T2_R * risk, 2), qty=int(CAPITAL * RISK_PCT / risk) if risk else 0)
    return plan

# ---------------- Nifty / Sensex 9:20 plan ----------------
def opening_plan(ticker):
    """Run after 9:20 AM IST. Uses the first 5-min candle (9:15-9:20) as opening range."""
    intr = yf.Ticker(ticker).history(period="1d", interval="5m")
    daily = analyze(ticker)
    if intr.empty:
        return None
    f, last = intr.iloc[0], intr.iloc[-1]
    hi, lo, px = round(f.High, 2), round(f.Low, 2), round(last.Close, 2)
    rng = hi - lo
    bias = daily["side"] if daily else "WAIT"
    state = "BUY triggered" if px > hi else "SELL triggered" if px < lo else "Inside range - wait"
    return dict(sym=ticker, bias=bias, price=px, first_high=hi, first_low=lo, state=state,
                buy=dict(entry=hi, sl=lo, t1=round(hi + 2 * rng, 2), t2=round(hi + 3 * rng, 2)),
                sell=dict(entry=lo, sl=hi, t1=round(lo - 2 * rng, 2), t2=round(lo - 3 * rng, 2)))

# ---------------- news + FII/DII ----------------
def fii_dii():
    try:
        s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0"
        s.get("https://www.nseindia.com", timeout=10)
        return s.get("https://www.nseindia.com/api/fiidiiTrading", timeout=10).json()
    except Exception as e:
        return f"FII/DII fetch failed: {e}"

def headlines(n=12):
    try:
        import feedparser
        out = []
        for u in NEWS_FEEDS:
            out += [e.title for e in feedparser.parse(u).entries[:n // 2]]
        return out
    except Exception:
        return []

def ai_view(signals):
    """Claude reads the code-computed signals + news + FII/DII and writes a Marathi market view."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return ""
    import anthropic
    prompt = ("तू भारतीय शेअर बाजाराचा विश्लेषक आहेस. खाली दिलेले signals (levels कोडने काढलेले आहेत, बदलू नको), "
              "FII/DII डेटा आणि बातम्या वाचून मराठीत ८-१० ओळींचा मार्केट व्ह्यू दे: एकूण कल, FII/DII चा अर्थ, "
              "कोणत्या signals ला बातम्या सपोर्ट करतात किंवा विरोध करतात, आणि मुख्य रिस्क. नवीन भाव/levels बनवू नको.\n\n"
              f"SIGNALS:\n{json.dumps(signals, default=str)[:6000]}\n\nFII/DII:\n{json.dumps(fii_dii(), default=str)[:1500]}\n\n"
              f"NEWS:\n" + "\n".join(headlines()))
    r = anthropic.Anthropic(api_key=key).messages.create(
        model="claude-sonnet-5-5", max_tokens=900, messages=[{"role": "user", "content": prompt}])
    return r.content[0].text

# ---------------- output ----------------
def fmt(p):
    return (f"{'🟢' if p['side']=='BUY' else '🔴'} {p['sym']} {p['side']} (score {p['score']}/6)\n"
            f"  Entry {p['entry']} | SL {p['sl']} | T1 {p['t1']} | T2 {p['t2']} | Qty {p['qty']}\n"
            f"  RSI {p['rsi']} | VolX {p['vr']}")

def telegram(text):
    t, cid = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (t and cid):
        print("(Telegram not configured)"); return
    for i in range(0, len(text), 3800):
        requests.post(f"https://api.telegram.org/bot{t}/sendMessage",
                      data={"chat_id": cid, "text": text[i:i + 3800]}, timeout=15)

def dashboard(title, body):
    page = (f"<meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><body style='font:15px system-ui;max-width:800px;margin:auto;padding:12px'>"
            f"<h2>{html.escape(title)} - {dt.datetime.now():%d %b %Y %H:%M}</h2><pre style='white-space:pre-wrap'>"
            f"{html.escape(body)}</pre><p><small>Educational only, not financial advice. Always use stop loss.</small></p>")
    open("dashboard.html", "w", encoding="utf-8").write(page)

DISC = "\n\n⚠️ शैक्षणिक विश्लेषण, आर्थिक सल्ला नाही. SL पाळा, प्रति ट्रेड १% पेक्षा जास्त रिस्क नको."

def main():
    a = sys.argv[1:] or ["scan"]
    if a[0] == "scan":
        res = [r for t in NIFTY50 if (r := safe(analyze, t + ".NS"))]
        picks = sorted([r for r in res if r["side"] != "WAIT"], key=lambda r: -r["score"])[:10]
        body = "TOP SIGNALS (Nifty 50 scan)\n\n" + ("\n\n".join(map(fmt, picks)) or "आज कोणताही मजबूत signal नाही.")
        body += f"\n\nस्कॅन: {len(res)} स्टॉक | BUY {sum(r['side']=='BUY' for r in res)} | SELL {sum(r['side']=='SELL' for r in res)}"
        body += "\n\n" + ai_view(picks)
    elif a[0] == "nifty":
        plans = [safe(opening_plan, t) for t in ("^NSEI", "^BSESN")]
        body = "९:२० OPENING RANGE PLAN\n"
        for p in filter(None, plans):
            body += (f"\n{p['sym']}  भाव {p['price']}  | Daily bias: {p['bias']} | {p['state']}\n"
                     f"  BUY  above {p['buy']['entry']}  SL {p['buy']['sl']}  T1 {p['buy']['t1']}  T2 {p['buy']['t2']}\n"
                     f"  SELL below {p['sell']['entry']}  SL {p['sell']['sl']}  T1 {p['sell']['t1']}  T2 {p['sell']['t2']}\n")
        body += "\nफक्त daily bias च्या दिशेनेच ट्रेड घ्या; range मध्ये असताना थांबा.\n\n" + ai_view(plans)
    else:
        t = ALIAS.get(a[1].lower(), a[1]) if len(a) > 1 else "GC=F"
        p = safe(analyze, t)
        body = fmt(p) if p else "डेटा मिळाला नाही."
        if p: body += "\n\n" + ai_view(p)
    body += DISC
    print(body); telegram(body); dashboard("Trade Dashboard", body)

def safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        print("skip", args, e); return None

if __name__ == "__main__":
    main()
