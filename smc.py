"""Price-action / SMC-ICT analysis engine (pure pandas, no UI)."""
import math
import numpy as np
from trade_app import indicators

def swings(df, k=3):
    h, l = df.High.values, df.Low.values
    out = []
    for i in range(k, len(df) - k):
        if h[i] == h[i-k:i+k+1].max(): out.append((i, float(h[i]), "H"))
        if l[i] == l[i-k:i+k+1].min(): out.append((i, float(l[i]), "L"))
    return out

def analyze(df):
    """df must already have indicators(). Returns dict with structure, zones, sweeps, signal and trade levels."""
    n = len(df)
    o, h, l, c, a = (df[k].values for k in ("Open", "High", "Low", "Close", "atr"))
    sw = swings(df)
    H = [s for s in sw if s[2] == "H"]; L = [s for s in sw if s[2] == "L"]
    trend = "range"
    if len(H) >= 2 and len(L) >= 2:
        if H[-1][1] > H[-2][1] and L[-1][1] > L[-2][1]: trend = "up"
        elif H[-1][1] < H[-2][1] and L[-1][1] < L[-2][1]: trend = "down"

    def first_break(level, start, up):
        for j in range(start + 1, n):
            if (c[j] > level) if up else (c[j] < level): return j
        return None

    ev = None  # fresh structure break within last 6 candles
    for sws, up in ((H[-1:], True), (L[-1:], False)):
        for (i, p, _) in sws:
            j = first_break(p, i, up)
            if j is not None and j >= n - 6:
                kind = "BOS" if (trend == "up") == up and trend != "range" else "CHoCH"
                cand = (j, f"{kind} {'↑' if up else '↓'}", p, i, up)
                if ev is None or cand[0] > ev[0]: ev = cand

    # equal highs / lows = liquidity pools
    eq = []
    rec = [s for s in sw if s[0] >= n - 60]
    for kind in ("H", "L"):
        pts = [s for s in rec if s[2] == kind]
        for x in range(len(pts)):
            for y in range(x + 1, len(pts)):
                if abs(pts[x][1] - pts[y][1]) / pts[x][1] < 0.0006:
                    eq.append((kind, (pts[x][1] + pts[y][1]) / 2, pts[x][0]))
    eq = eq[-3:]

    # liquidity sweeps (stop-hunt then close back inside) = reversal clue
    sweep = None
    for (i, p, _) in H[-3:]:
        for j in range(max(i + 1, n - 5), n):
            if h[j] > p and c[j] < p: sweep = (j, "BSL sweep ↓", p, False)
    for (i, p, _) in L[-3:]:
        for j in range(max(i + 1, n - 5), n):
            if l[j] < p and c[j] > p and (sweep is None or j > sweep[0]): sweep = (j, "SSL sweep ↑", p, True)

    # zones: FVG and order blocks that are still unmitigated
    zones = []
    for i in range(2, n):
        if l[i] > h[i-2] and (l[i] - h[i-2]) > 0.3 * a[i]:
            if i + 1 >= n or l[i+1:].min() > h[i-2]: zones.append(dict(kind="FVG", bull=True, i=i-2, lo=float(h[i-2]), hi=float(l[i])))
        elif h[i] < l[i-2] and (l[i-2] - h[i]) > 0.3 * a[i]:
            if i + 1 >= n or h[i+1:].max() < l[i-2]: zones.append(dict(kind="FVG", bull=False, i=i-2, lo=float(h[i]), hi=float(l[i-2])))
    fv = zones[-3:]; zones = []
    obs = []
    for i in range(1, n):
        body = abs(c[i] - o[i])
        if a[i] == a[i] and body > 1.5 * a[i]:
            if c[i] > o[i] and c[i-1] < o[i-1] and (i + 1 >= n or c[i+1:].min() > l[i-1]):
                obs.append(dict(kind="OB", bull=True, i=i-1, lo=float(l[i-1]), hi=float(h[i-1])))
            elif c[i] < o[i] and c[i-1] > o[i-1] and (i + 1 >= n or c[i+1:].max() < h[i-1]):
                obs.append(dict(kind="OB", bull=False, i=i-1, lo=float(l[i-1]), hi=float(h[i-1])))
    zones = fv + obs[-3:]

    # candle patterns on the last bar
    pat = None
    rng = h[-1] - l[-1] or 1e-9; body = abs(c[-1] - o[-1])
    if c[-1] > o[-1] and c[-2] < o[-2] and c[-1] >= o[-2] and o[-1] <= c[-2]: pat = ("Bullish Engulfing", True)
    elif c[-1] < o[-1] and c[-2] > o[-2] and c[-1] <= o[-2] and o[-1] >= c[-2]: pat = ("Bearish Engulfing", False)
    elif body < .35 * rng and (min(o[-1], c[-1]) - l[-1]) > .55 * rng: pat = ("Bullish Pin Bar", True)
    elif body < .35 * rng and (h[-1] - max(o[-1], c[-1])) > .55 * rng: pat = ("Bearish Pin Bar", False)

    x = df.iloc[-1]; px = float(c[-1])
    brk = "up" if px > x.hh20 else "down" if px < x.ll20 else None

    # ---- scoring ----
    bull, bear, why = 0, 0, []
    def add(side, pts, txt):
        nonlocal bull, bear
        if side: bull += pts
        else: bear += pts
        why.append(("🟢 " if side else "🔴 ") + txt)
    if px > x.ema20 > x.ema50: add(True, 1, "किंमत EMA20/EMA50 च्या वर (uptrend)")
    elif px < x.ema20 < x.ema50: add(False, 1, "किंमत EMA20/EMA50 च्या खाली (downtrend)")
    if x.macd > x.macds: add(True, 1, "MACD bullish")
    else: add(False, 1, "MACD bearish")
    if x.rsi > 75: add(False, 1, f"RSI {x.rsi:.0f} overbought (reversal शक्यता)")
    elif x.rsi < 25: add(True, 1, f"RSI {x.rsi:.0f} oversold (reversal शक्यता)")
    elif 52 < x.rsi <= 75: add(True, 1, f"RSI {x.rsi:.0f} मजबूत")
    elif 25 <= x.rsi < 48: add(False, 1, f"RSI {x.rsi:.0f} कमकुवत")
    if ev: add(ev[4], 2, f"Market structure: {ev[1]} @ {ev[2]:.0f}")
    if sweep: add(sweep[3], 2, f"Liquidity: {sweep[1]} @ {sweep[2]:.0f} (stop-hunt नंतर परत)")
    if pat: add(pat[1], 1, f"Price action: {pat[0]}")
    if brk == "up": add(True, 1, "20-candle high चा Breakout")
    elif brk == "down": add(False, 1, "20-candle low चा Breakdown")
    for z in zones:
        if z["lo"] <= px <= z["hi"]:
            add(z["bull"], 1, f"{'Bullish' if z['bull'] else 'Bearish'} {z['kind']} zone मध्ये किंमत")

    diff = bull - bear
    side = "BUY" if diff >= 3 else "SELL" if diff <= -3 else "WAIT"
    conf = "High" if abs(diff) >= 6 else "Medium" if abs(diff) >= 4 else "Low"

    # ---- levels (ATR + structure) ----
    atr = float(x.atr); lv = None
    if side != "WAIT":
        up = side == "BUY"
        opp = [p for (_, p, k) in (L if up else H) if (p < px if up else p > px)]
        struct = abs(px - (opp[-1] if opp else px - 1.5 * atr))
        risk = min(max(1.2 * atr, struct + .1 * atr), 3 * atr); s = 1 if up else -1
        lv = dict(entry=px, sl=px - s * risk, t1=px + s * 2 * risk, t2=px + s * 3 * risk, risk=risk)
    triggers = dict(up=float(H[-1][1]) if H else None, dn=float(L[-1][1]) if L else None)
    return dict(trend=trend, sw=sw, event=ev, sweep=sweep, eq=eq, zones=zones, pattern=pat, breakout=brk,
                bull=bull, bear=bear, side=side, conf=conf, why=why, lv=lv, atr=atr, px=px, trig=triggers)
