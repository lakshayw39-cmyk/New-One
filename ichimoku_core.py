"""
ichimoku_core.py — indicator + strategy engine (no Streamlit, no I/O).

Eleven strategies across two families:

  ICHIMOKU
    1  Kumo Pullback      cloud breakout -> pull back to Tenkan -> enter
    2  Chikou Reversal    TK cross + Chikou breakout, price still below the cloud
    3  TK Momentum        Tenkan > Kijun with both lines sloping up
    4  TK Cross           TK cross below/inside the cloud, Tenkan turning up
    5  MTF Sniper         higher-timeframe Ichimoku gate + pin-bar entry

  PRICE ACTION  (Rayner Teo set)
    6  False Break        momentum into support, sweep the low, close back above
    7  Buildup Breakout   range -> tight buildup at resistance -> break out
    8  Pre-Breakout       enter inside the buildup on a false break, before the move
    9  Retest             broken level retested from the other side, with rejection
   10  First Pullback     post-breakout flag, 20MA catches up, break the flag high
   11  Break of Structure downtrend structure fails at an area of value

Every strategy runs long AND short. All boolean series are plain numpy — nothing
relies on pandas boolean .shift(), which is the pandas 3.x object-dtype trap.

Pivot-based levels are strictly confirmed: a swing at bar j is only visible to
bar i when j <= i - PIVOT_RIGHT, so no level is ever used before the market
could have drawn it.
"""

import numpy as np
import pandas as pd

from universe import FALLBACK_UNIVERSE  # noqa: F401  (re-exported for the UI)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
TENKAN_P, KIJUN_P, SENKOU_P = 9, 26, 52
CHIKOU_SHIFT     = 26
SLOPE_LOOKBACK   = 3
SWING_LOOKBACK   = 10
ADX_PERIOD       = 14
ATR_PERIOD       = 14
PIVOT_LEFT       = 3
PIVOT_RIGHT      = 3
STOP_BUFFER      = 0.005     # % buffer under Kijun / swing
KIJUN_BUFFER     = 0.005     # % buffer on close-based trails
INITIAL_CAPITAL  = 100_000
POSITION_SIZE    = 5_000
MAX_POSITIONS    = 20
COMMISSION_SHARE = 0.005     # $/share, charged on entry and exit
MIN_BARS         = 200

TIMEFRAMES = {
    "15 min": ("15m", 59,   None),
    "1 Hour": ("1h",  729,  None),
    "4 Hour": ("1h",  729,  "4h"),
    "1 Day":  ("1d",  3650, None),
}
HTF_MAP = {"15 min": "1h", "1 Hour": "4h", "4 Hour": "1D", "1 Day": "1W"}

# ─── INDICATORS ───────────────────────────────────────────────────────────────
def ichimoku(df):
    hi, lo = df["High"], df["Low"]
    tenkan = (hi.rolling(TENKAN_P).max() + lo.rolling(TENKAN_P).min()) / 2
    kijun  = (hi.rolling(KIJUN_P).max()  + lo.rolling(KIJUN_P).min())  / 2
    senA   = ((tenkan + kijun) / 2).shift(CHIKOU_SHIFT)
    senB   = ((hi.rolling(SENKOU_P).max() + lo.rolling(SENKOU_P).min()) / 2
              ).shift(CHIKOU_SHIFT)
    return pd.DataFrame({
        "tenkan": tenkan, "kijun": kijun, "senA": senA, "senB": senB,
        "cloud_top": np.maximum(senA, senB),
        "cloud_bot": np.minimum(senA, senB),
    }, index=df.index)


def true_range(df):
    hi, lo, prev = df["High"], df["Low"], df["Close"].shift(1)
    return pd.concat([(hi - lo), (hi - prev).abs(), (lo - prev).abs()],
                     axis=1).max(axis=1)


def atr(df, period=ATR_PERIOD):
    return true_range(df).ewm(alpha=1/period, adjust=False).mean()


def adx(df, period=ADX_PERIOD):
    hi, lo = df["High"], df["Low"]
    up, dn = hi.diff(), -lo.diff()
    plus_dm  = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, period)
    plus_dm  = pd.Series(plus_dm,  index=df.index).ewm(alpha=1/period, adjust=False).mean()
    minus_dm = pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean()
    pdi = 100 * (plus_dm  / a.replace(0, np.nan))
    ndi = 100 * (minus_dm / a.replace(0, np.nan))
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/period, adjust=False).mean()


def _pivots(h, l, left=PIVOT_LEFT, right=PIVOT_RIGHT):
    """Swing highs / lows. A pivot at bar j is only CONFIRMED at bar j+right —
    callers must respect that (see _last_pivot)."""
    n = len(h)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    for j in range(left, n - right):
        if not np.isnan(h[j]) and h[j] >= np.nanmax(h[j-left:j+right+1]):
            ph[j] = True
        if not np.isnan(l[j]) and l[j] <= np.nanmin(l[j-left:j+right+1]):
            pl[j] = True
    return ph, pl


def _arrays(df, htf_rule="1D"):
    """Every array the strategies share."""
    df = df.sort_index()
    ichi = ichimoku(df)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    a = atr(df).to_numpy(float)
    ph, pl = _pivots(h, l)
    A = {
        "df": df, "dates": df.index, "n": len(df),
        "o": df["Open"].to_numpy(float), "h": h, "l": l,
        "c": df["Close"].to_numpy(float),
        "tenkan": ichi["tenkan"].to_numpy(float),
        "kijun": ichi["kijun"].to_numpy(float),
        "senA": ichi["senA"].to_numpy(float),
        "senB": ichi["senB"].to_numpy(float),
        "cloud_top": ichi["cloud_top"].to_numpy(float),
        "cloud_bot": ichi["cloud_bot"].to_numpy(float),
        "adx": adx(df).to_numpy(float),
        "atr": a,
        "sma20": df["Close"].rolling(20).mean().to_numpy(float),
        "sma50": df["Close"].rolling(50).mean().to_numpy(float),
        "piv_hi": ph, "piv_lo": pl,
        "htf_label": htf_rule,
    }
    # ATR percentile rank — Rayner's "volatility contraction leads to expansion"
    A["atr_pct"] = (pd.Series(a).rolling(100).rank(pct=True) * 100).to_numpy(float)

    # Higher-timeframe Ichimoku gate, lagged one HTF bar so nothing leaks back.
    try:
        htf = df.resample(htf_rule, label="left", closed="left").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last",
        }).dropna(how="any")
        hi_ = ichimoku(htf)
        hc, hh, hl = htf["Close"], htf["High"], htf["Low"]
        pairs = [
            ("htf_gate_long",  (hi_["tenkan"] > hi_["kijun"]) & (hc > hh.shift(CHIKOU_SHIFT))),
            ("htf_gate_short", (hi_["tenkan"] < hi_["kijun"]) & (hc < hl.shift(CHIKOU_SHIFT))),
            ("htf_bull",       hc > hi_["cloud_top"]),
            ("htf_bear",       hc < hi_["cloud_bot"]),
        ]
        for key, ser in pairs:
            lagged = ser.astype(bool).shift(1, fill_value=False)
            A[key] = (lagged.reindex(df.index, method="ffill")
                            .fillna(False).to_numpy(dtype=bool))
    except Exception:
        for key in ("htf_gate_long", "htf_gate_short", "htf_bull", "htf_bear"):
            A[key] = np.zeros(len(df), dtype=bool)
    return A


def _nan(*vals):
    return any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals)


# ─── PIVOT / LEVEL HELPERS (all confirmation-safe) ────────────────────────────
def _last_pivot(A, i, kind, lookback, min_age=PIVOT_RIGHT):
    """Most recent CONFIRMED pivot at or before bar i-min_age."""
    flags = A["piv_hi"] if kind == "high" else A["piv_lo"]
    prices = A["h"] if kind == "high" else A["l"]
    for j in range(i - max(min_age, PIVOT_RIGHT), max(0, i - lookback) - 1, -1):
        if j < 0:
            break
        if flags[j]:
            return j, float(prices[j])
    return None, np.nan


def _pivot_list(A, i, kind, lookback, min_age=PIVOT_RIGHT, count=4):
    """Up to `count` most recent confirmed pivots, newest first."""
    flags = A["piv_hi"] if kind == "high" else A["piv_lo"]
    prices = A["h"] if kind == "high" else A["l"]
    out = []
    for j in range(i - max(min_age, PIVOT_RIGHT), max(0, i - lookback) - 1, -1):
        if j < 0:
            break
        if flags[j]:
            out.append((j, float(prices[j])))
            if len(out) >= count:
                break
    return out


def _momentum_into(A, i, bars, direction):
    """Size of the move into the level over the last `bars` bars, in ATR."""
    if i - bars < 0 or _nan(A["atr"][i]) or A["atr"][i] <= 0:
        return 0.0
    if direction == "long":
        return (A["c"][i-bars] - float(np.nanmin(A["l"][i-bars:i+1]))) / A["atr"][i]
    return (float(np.nanmax(A["h"][i-bars:i+1])) - A["c"][i-bars]) / A["atr"][i]


def _strong_close(A, i, direction):
    o, h, l, c = A["o"][i], A["h"][i], A["l"][i], A["c"][i]
    if _nan(o, h, l, c) or h <= l:
        return False
    mid = (h + l) / 2
    return (c > o and c >= mid) if direction == "long" else (c < o and c <= mid)


def _is_pin(A, j, direction, body_max=0.34, wick_min=0.5):
    """Pin bar: small body, long wick on the rejection side."""
    o, h, l, c = A["o"][j], A["h"][j], A["l"][j], A["c"][j]
    if _nan(o, h, l, c) or h <= l:
        return False
    rng = h - l
    if abs(c - o) / rng > body_max:
        return False
    if direction == "long":
        return (min(o, c) - l) / rng >= wick_min
    return (h - max(o, c)) / rng >= wick_min


def _tight_range(A, a, b, atr_mult):
    """Do bars [a, b] form a tight consolidation relative to ATR?"""
    if a < 0 or b <= a or _nan(A["atr"][b]) or A["atr"][b] <= 0:
        return False, np.nan, np.nan
    hi = float(np.nanmax(A["h"][a:b+1]))
    lo = float(np.nanmin(A["l"][a:b+1]))
    if _nan(hi, lo):
        return False, np.nan, np.nan
    return ((hi - lo) / A["atr"][b] <= atr_mult), hi, lo


# ═══ 1 — KUMO PULLBACK ════════════════════════════════════════════════════════
def _pullback_flags(A, direction, P):
    """Cloud breakout ARMS the setup; the first pullback that wicks the Tenkan
    and closes back on the right side TRIGGERS it and disarms it."""
    max_age = P["max_age"]
    n = A["n"]
    c, h, l = A["c"], A["h"], A["l"]
    ct, cb = A["cloud_top"], A["cloud_bot"]
    t, k = A["tenkan"], A["kijun"]
    armed = np.zeros(n, dtype=bool)
    live, age = False, -1
    for i in range(1, n):
        if _nan(c[i], c[i-1], ct[i], ct[i-1], cb[i], cb[i-1], t[i], k[i]):
            continue
        if direction == "long":
            broke = (c[i-1] <= ct[i-1]) and (c[i] > ct[i]) and (t[i] > k[i])
        else:
            broke = (c[i-1] >= cb[i-1]) and (c[i] < cb[i]) and (t[i] < k[i])
        if broke:
            live, age = True, 0
            continue                       # never enter on the breakout bar
        if not live:
            continue
        age += 1
        dead = ((c[i] < ct[i]) or (t[i] <= k[i])) if direction == "long" \
            else ((c[i] > cb[i]) or (t[i] >= k[i]))
        if dead or age > max_age:
            live = False
            continue
        armed[i] = True
        trig = ((l[i] <= t[i]) and (c[i] > t[i]) and (c[i] > ct[i])) \
            if direction == "long" else \
            ((h[i] >= t[i]) and (c[i] < t[i]) and (c[i] < cb[i]))
        if trig:
            live = False                   # one entry per breakout
    return {"armed": armed}


def conds_pullback(A, i, P, direction, flags):
    t, k = A["tenkan"][i], A["kijun"][i]
    c, h, l = A["c"][i], A["h"][i], A["l"][i]
    ct, cb = A["cloud_top"][i], A["cloud_bot"][i]
    if _nan(t, k, c, ct, cb):
        return None
    armed = bool(flags["armed"][i])
    if direction == "long":
        return [("Kumo breakout live", armed), ("Tenkan > Kijun", t > k),
                ("Wick touched Tenkan", l <= t), ("Closed back > Tenkan", c > t),
                ("Still above kumo", c > ct)]
    return [("Kumo breakdown live", armed), ("Tenkan < Kijun", t < k),
            ("Wick touched Tenkan", h >= t), ("Closed back < Tenkan", c < t),
            ("Still below kumo", c < cb)]


def stop_kijun(A, i, P, direction):
    k = A["kijun"][i]
    if _nan(k):
        return np.nan
    return k * (1 - STOP_BUFFER) if direction == "long" else k * (1 + STOP_BUFFER)


# ═══ 2 — CHIKOU REVERSAL ══════════════════════════════════════════════════════
def _cross_flags(A, direction, P=None):
    t, k, n = A["tenkan"], A["kijun"], A["n"]
    out = np.zeros(n, dtype=bool)
    for j in range(1, n):
        if _nan(t[j], k[j], t[j-1], k[j-1]):
            continue
        out[j] = ((t[j] > k[j] and t[j-1] <= k[j-1]) if direction == "long"
                  else (t[j] < k[j] and t[j-1] >= k[j-1]))
    return out


def _chikou_ref(A, i, win, direction):
    """Price the Chikou span must clear. The Chikou for bar i plots at i-26,
    so it must clear the `win` candles ending there."""
    a, b = i - CHIKOU_SHIFT - win + 1, i - CHIKOU_SHIFT + 1
    if a < 0 or b <= a:
        return np.nan
    seg = A["h"][a:b] if direction == "long" else A["l"][a:b]
    if np.all(np.isnan(seg)):
        return np.nan
    return float(np.nanmax(seg)) if direction == "long" else float(np.nanmin(seg))


def conds_chikou(A, i, P, direction, flags):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp = A["tenkan"][i - P["slope_lb"]]
    c, ct, cb = A["c"][i], A["cloud_top"][i], A["cloud_bot"][i]
    ref = _chikou_ref(A, i, P["chikou_win"], direction)
    if _nan(t, k, tp, c, ct, cb, ref):
        return None
    recent = bool(flags[max(1, i - P["cross_lookback"]):i+1].any())
    m, lb, w = P["clean_margin"], P["cross_lookback"], P["chikou_win"]
    if direction == "long":
        return [(f"Gold cross ≤{lb} bars", recent), ("Tenkan > Kijun", t > k),
                ("Tenkan sloping up", t > tp),
                (f"Chikou clears {w} candle(s)", c > ref * (1 + m)),
                ("Price below kumo", c < cb)]
    return [(f"Death cross ≤{lb} bars", recent), ("Tenkan < Kijun", t < k),
            ("Tenkan sloping down", t < tp),
            (f"Chikou clears {w} candle(s)", c < ref * (1 - m)),
            ("Price above kumo", c > ct)]


def stop_kijun_or_swing(A, i, P, direction):
    """Kei's rule: stop beyond the Kijun OR the swing — take the wider."""
    k = A["kijun"][i]
    if _nan(k):
        return np.nan
    if direction == "long":
        lo = float(np.nanmin(A["l"][max(0, i-SWING_LOOKBACK):i+1]))
        return min(k, lo) * (1 - STOP_BUFFER)
    hi = float(np.nanmax(A["h"][max(0, i-SWING_LOOKBACK):i+1]))
    return max(k, hi) * (1 + STOP_BUFFER)


# ═══ 2b — TK CROSS (below the cloud) ══════════════════════════════════════════
# The bare momentum-shift signal: Tenkan crosses Kijun while price is still on
# the far side of the kumo. Deliberately UNCONFIRMED — no Chikou breakout, no
# slope filter. Kept as its own strategy so it can be A/B'd against Chikou
# Reversal, which is the same setup plus the Chikou confirmation. Same stop and
# the same exits, so any difference in the stats is the confirmation's doing.
def conds_tk_cross(A, i, P, direction, flags):
    t, k = A["tenkan"][i], A["kijun"][i]
    c, ct, cb = A["c"][i], A["cloud_top"][i], A["cloud_bot"][i]
    if _nan(t, k, c, ct, cb):
        return None
    crossed = bool(flags[i])
    if direction == "long":
        return [("Gold cross on this bar", crossed),
                ("Cross is below the kumo", t < cb),
                ("Price below the kumo", c < cb)]
    return [("Death cross on this bar", crossed),
            ("Cross is above the kumo", t > ct),
            ("Price above the kumo", c > ct)]


# ═══ 3 — TK MOMENTUM ══════════════════════════════════════════════════════════
def _tk_state(A, i, direction, slope_lb):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp, kp = A["tenkan"][i - slope_lb], A["kijun"][i - slope_lb]
    if _nan(t, k, tp, kp):
        return None
    if direction == "long":
        return (t > k) and (t > tp) and (k > kp)
    return (t < k) and (t < tp) and (k < kp)


def _tkmom_flags(A, direction, P):
    """True only where the aligned state FIRST becomes true — otherwise this is
    a persistent state and would fire on every bar of a trend."""
    slope_lb, n = P["slope_lb"], A["n"]
    fresh = np.zeros(n, dtype=bool)
    prev = False
    for i in range(slope_lb + 1, n):
        s = _tk_state(A, i, direction, slope_lb)
        if s is None:
            prev = False
            continue
        fresh[i] = s and not prev
        prev = s
    return fresh


def conds_tkmom(A, i, P, direction, flags):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp, kp = A["tenkan"][i - P["slope_lb"]], A["kijun"][i - P["slope_lb"]]
    if _nan(t, k, tp, kp):
        return None
    if direction == "long":
        return [("Tenkan > Kijun", t > k), ("Tenkan sloping up", t > tp),
                ("Kijun sloping up", k > kp), ("Fresh alignment", bool(flags[i]))]
    return [("Tenkan < Kijun", t < k), ("Tenkan sloping down", t < tp),
            ("Kijun sloping down", k < kp), ("Fresh alignment", bool(flags[i]))]


# ═══ 4 — MTF SNIPER ═══════════════════════════════════════════════════════════
# Higher timeframe supplies the Ichimoku context (TK aligned + Chikou breakout,
# lagged one HTF bar). This timeframe supplies the trigger: a pin bar, then the
# next bar takes out the pin's extreme. Stop beyond the pin. First exit is the
# Tenkan break, exactly as in the source method.
def conds_sniper(A, i, P, direction, flags):
    if i < 2:
        return None
    t, k = A["tenkan"][i], A["kijun"][i]
    if _nan(t, k, A["atr"][i]):
        return None
    j = i - 1
    is_pin = _is_pin(A, j, direction, P["pin_body_max"], P["pin_wick_min"])
    htf = A["htf_label"]
    if direction == "long":
        return [(f"HTF({htf}) TK+Chikou bullish", bool(A["htf_gate_long"][i])),
                ("Pin bar on prior candle", is_pin),
                ("Close takes out pin high", A["c"][i] > A["h"][j]),
                ("Tenkan > Kijun", t > k)]
    return [(f"HTF({htf}) TK+Chikou bearish", bool(A["htf_gate_short"][i])),
            ("Pin bar on prior candle", is_pin),
            ("Close takes out pin low", A["c"][i] < A["l"][j]),
            ("Tenkan < Kijun", t < k)]


def stop_pin(A, i, P, direction):
    j = i - 1
    buf = P["atr_stop_mult"] * A["atr"][i]
    if _nan(buf, A["l"][j], A["h"][j]):
        return np.nan
    return (A["l"][j] - buf) if direction == "long" else (A["h"][j] + buf)


# ═══ 5 — FALSE BREAK ══════════════════════════════════════════════════════════
def conds_false_break(A, i, P, direction, flags):
    if _nan(A["atr"][i]) or A["atr"][i] <= 0:
        return None
    kind = "low" if direction == "long" else "high"
    j, level = _last_pivot(A, i, kind, P["level_lookback"],
                           min_age=P["level_min_age"])
    if j is None or _nan(level):
        return None
    mom = _momentum_into(A, i, P["momentum_bars"], direction)
    look = P["sweep_bars"]
    a = max(0, i - look + 1)
    if direction == "long":
        return [("Support level in place", True),
                (f"Momentum into support ≥{P['momentum_atr']:g} ATR",
                 mom >= P["momentum_atr"]),
                (f"Low swept within {look} bars",
                 float(np.nanmin(A["l"][a:i+1])) < level),
                ("Closed back above support", A["c"][i] > level),
                ("Strong bullish close", _strong_close(A, i, "long"))]
    return [("Resistance level in place", True),
            (f"Momentum into resistance ≥{P['momentum_atr']:g} ATR",
             mom >= P["momentum_atr"]),
            (f"High swept within {look} bars",
             float(np.nanmax(A["h"][a:i+1])) > level),
            ("Closed back below resistance", A["c"][i] < level),
            ("Strong bearish close", _strong_close(A, i, "short"))]


def stop_atr_swing(A, i, P, direction):
    """Rayner's rule: never park the stop at the structure — give it
    `atr_stop_mult` ATR of room beyond the recent extreme."""
    a = max(0, i - P["sweep_bars"] + 1)
    buf = P["atr_stop_mult"] * A["atr"][i]
    if _nan(buf):
        return np.nan
    if direction == "long":
        return float(np.nanmin(A["l"][a:i+1])) - buf
    return float(np.nanmax(A["h"][a:i+1])) + buf


# ═══ 6 — BUILDUP BREAKOUT ═════════════════════════════════════════════════════
def _buildup(A, i, P, direction):
    """Range market, then a tight consolidation pressed against the boundary,
    with the 20MA caught up to the buildup's far edge. Everything is measured
    on bars strictly before i. Returns (ok, level, bu_hi, bu_lo)."""
    b_end = i - 1
    b_start = b_end - P["buildup_bars"] + 1
    r_end = b_start - 1
    r_start = r_end - P["range_bars"] + 1
    if r_start < 0 or _nan(A["atr"][i], A["sma20"][i]) or A["atr"][i] <= 0:
        return False, np.nan, np.nan, np.nan
    tight, bu_hi, bu_lo = _tight_range(A, b_start, b_end, P["buildup_atr"])
    r_hi = float(np.nanmax(A["h"][r_start:r_end+1]))
    r_lo = float(np.nanmin(A["l"][r_start:r_end+1]))
    if _nan(r_hi, r_lo, bu_hi, bu_lo) or r_hi <= 0:
        return False, np.nan, np.nan, np.nan
    ranged = (r_hi - r_lo) / r_hi <= P["range_pct"]
    if direction == "long":
        level = r_hi
        at_edge = bu_hi >= level * (1 - P["edge_tol"])
        ma_caught = A["sma20"][i] >= bu_lo
    else:
        level = r_lo
        at_edge = bu_lo <= level * (1 + P["edge_tol"])
        ma_caught = A["sma20"][i] <= bu_hi
    return bool(tight and ranged and at_edge and ma_caught), level, bu_hi, bu_lo


def conds_buildup(A, i, P, direction, flags):
    ok, level, bu_hi, bu_lo = _buildup(A, i, P, direction)
    if _nan(level):
        return None
    if direction == "long":
        return [(f"{P['range_bars']}-bar range", ok),
                ("Tight buildup at resistance", ok),
                ("20MA caught up to buildup low", ok),
                ("Closed above resistance", A["c"][i] > level),
                ("Strong bullish close", _strong_close(A, i, "long"))]
    return [(f"{P['range_bars']}-bar range", ok),
            ("Tight buildup at support", ok),
            ("20MA caught down to buildup high", ok),
            ("Closed below support", A["c"][i] < level),
            ("Strong bearish close", _strong_close(A, i, "short"))]


def stop_buildup(A, i, P, direction):
    _, _, bu_hi, bu_lo = _buildup(A, i, P, direction)
    buf = P["atr_stop_mult"] * A["atr"][i]
    if _nan(buf, bu_hi, bu_lo):
        return np.nan
    return (bu_lo - buf) if direction == "long" else (bu_hi + buf)


# ═══ 7 — PRE-BREAKOUT ═════════════════════════════════════════════════════════
# Get positioned INSIDE the buildup instead of paying for the breakout: buildup
# live, higher timeframe agreeing, trigger = a false break of the inner edge.
def conds_prebreak(A, i, P, direction, flags):
    ok, level, bu_hi, bu_lo = _buildup(A, i, P, direction)
    if _nan(level, bu_lo, bu_hi):
        return None
    htf = A["htf_label"]
    if direction == "long":
        return [("Buildup live at resistance", ok),
                (f"HTF({htf}) above kumo", bool(A["htf_bull"][i])),
                ("Wick broke the buildup low", A["l"][i] < bu_lo),
                ("Closed back inside the buildup", A["c"][i] > bu_lo),
                ("Still below the breakout level", A["c"][i] < level),
                ("Strong bullish close", _strong_close(A, i, "long"))]
    return [("Buildup live at support", ok),
            (f"HTF({htf}) below kumo", bool(A["htf_bear"][i])),
            ("Wick broke the buildup high", A["h"][i] > bu_hi),
            ("Closed back inside the buildup", A["c"][i] < bu_hi),
            ("Still above the breakdown level", A["c"][i] > level),
            ("Strong bearish close", _strong_close(A, i, "short"))]


# ═══ 8 — RETEST ═══════════════════════════════════════════════════════════════
def conds_retest(A, i, P, direction, flags):
    if _nan(A["atr"][i]) or A["atr"][i] <= 0:
        return None
    kind = "high" if direction == "long" else "low"
    j, level = _last_pivot(A, i, kind, P["level_lookback"],
                           min_age=P["level_min_age"])
    if j is None or _nan(level):
        return None
    tol = P["retest_tol"]
    seg = slice(j + PIVOT_RIGHT, i)
    pin = _is_pin(A, i, direction, P["pin_body_max"], P["pin_wick_min"])
    if direction == "long":
        return [("Level was broken upward", bool(np.any(A["c"][seg] > level))),
                ("Pulled back to the level", A["l"][i] <= level * (1 + tol)),
                ("Level held on the close", A["c"][i] > level * (1 - tol / 2)),
                ("Bullish rejection candle",
                 _strong_close(A, i, "long") or pin)]
    return [("Level was broken downward", bool(np.any(A["c"][seg] < level))),
            ("Rallied back to the level", A["h"][i] >= level * (1 - tol)),
            ("Level held on the close", A["c"][i] < level * (1 + tol / 2)),
            ("Bearish rejection candle", _strong_close(A, i, "short") or pin)]


def stop_atr_bar(A, i, P, direction):
    buf = P["atr_stop_mult"] * A["atr"][i]
    if _nan(buf):
        return np.nan
    return (A["l"][i] - buf) if direction == "long" else (A["h"][i] + buf)


# ═══ 9 — FIRST PULLBACK ═══════════════════════════════════════════════════════
def _flag(A, i, P, direction):
    """Small-range pullback (a flag) ending at bar i-1, with the 20MA caught up
    to the flag's far edge."""
    b_end, b_start = i - 1, i - P["flag_bars"]
    if b_start < 1 or _nan(A["atr"][i], A["sma20"][i]) or A["atr"][i] <= 0:
        return False, np.nan, np.nan
    rngs = A["h"][b_start:b_end+1] - A["l"][b_start:b_end+1]
    if len(rngs) == 0 or np.all(np.isnan(rngs)):
        return False, np.nan, np.nan
    calm = float(np.nanmean(rngs)) <= P["flag_atr"] * A["atr"][i]
    f_hi = float(np.nanmax(A["h"][b_start:b_end+1]))
    f_lo = float(np.nanmin(A["l"][b_start:b_end+1]))
    if _nan(f_hi, f_lo):
        return False, np.nan, np.nan
    ma_caught = (A["sma20"][i] >= f_lo) if direction == "long" \
        else (A["sma20"][i] <= f_hi)
    return bool(calm and ma_caught), f_hi, f_lo


def conds_first_pullback(A, i, P, direction, flags):
    ok, f_hi, f_lo = _flag(A, i, P, direction)
    if _nan(f_hi, f_lo):
        return None
    kind = "high" if direction == "long" else "low"
    # the breakout level must PREDATE the flag, or we end up testing a pivot
    # that sits inside the pullback we are trading
    j, level = _last_pivot(A, i, kind, P["level_lookback"],
                           min_age=P["flag_bars"] + P["level_min_age"])
    if j is None or _nan(level):
        return None
    seg = slice(j + PIVOT_RIGHT, i)
    if direction == "long":
        return [("Prior breakout in place", bool(np.any(A["c"][seg] > level))),
                (f"Quiet {P['flag_bars']}-bar pullback", ok),
                ("20MA caught up to the flag", ok),
                ("Closed above the flag high", A["c"][i] > f_hi),
                ("Strong bullish close", _strong_close(A, i, "long"))]
    return [("Prior breakdown in place", bool(np.any(A["c"][seg] < level))),
            (f"Quiet {P['flag_bars']}-bar pullback", ok),
            ("20MA caught down to the flag", ok),
            ("Closed below the flag low", A["c"][i] < f_lo),
            ("Strong bearish close", _strong_close(A, i, "short"))]


def stop_flag(A, i, P, direction):
    _, f_hi, f_lo = _flag(A, i, P, direction)
    buf = P["atr_stop_mult"] * A["atr"][i]
    if _nan(buf, f_hi, f_lo):
        return np.nan
    return (f_lo - buf) if direction == "long" else (f_hi + buf)


# ═══ 10 — BREAK OF STRUCTURE ══════════════════════════════════════════════════
def conds_bos(A, i, P, direction, flags):
    if _nan(A["atr"][i], A["sma50"][i]) or A["atr"][i] <= 0:
        return None
    highs = _pivot_list(A, i, "high", P["level_lookback"], count=3)
    lows = _pivot_list(A, i, "low", P["level_lookback"], count=3)
    if len(highs) < 3 or len(lows) < 3:
        return None
    at_value = abs(A["c"][i] - A["sma50"][i]) / A["atr"][i] <= P["value_atr"]
    vlab = f"At an area of value (≤{P['value_atr']:g} ATR from 50MA)"
    # Pivots are newest-first. The PRIOR structure is read from the two OLDER
    # swings; the structure break is the NEWEST swing turning against it.
    if direction == "long":
        prior = (highs[1][1] < highs[2][1]) and (lows[1][1] < lows[2][1])
        return [("Prior structure was bearish", prior),
                (vlab, at_value),
                ("Higher low formed", lows[0][1] > lows[1][1]),
                ("Closed above the last swing high", A["c"][i] > highs[0][1]),
                ("Strong bullish close", _strong_close(A, i, "long"))]
    prior = (highs[1][1] > highs[2][1]) and (lows[1][1] > lows[2][1])
    return [("Prior structure was bullish", prior),
            (vlab, at_value),
            ("Lower high formed", highs[0][1] < highs[1][1]),
            ("Closed below the last swing low", A["c"][i] < lows[0][1]),
            ("Strong bearish close", _strong_close(A, i, "short"))]


def stop_bos(A, i, P, direction):
    kind = "low" if direction == "long" else "high"
    lst = _pivot_list(A, i, kind, P["level_lookback"], count=1)
    buf = P["atr_stop_mult"] * A["atr"][i]
    if not lst or _nan(buf):
        return np.nan
    return (lst[0][1] - buf) if direction == "long" else (lst[0][1] + buf)


# ═══ 11 — TK CROSS ════════════════════════════════════════════════════════════
# The early entry: take the Tenkan/Kijun cross while price is still below or
# INSIDE the cloud, with the Tenkan already turning up as it crosses. No Chikou
# confirmation — deliberately earlier (and looser) than Chikou Reversal.
def conds_tkcross(A, i, P, direction, flags):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp = A["tenkan"][i - P["slope_lb"]]
    c, ct, cb = A["c"][i], A["cloud_top"][i], A["cloud_bot"][i]
    if _nan(t, k, tp, c, ct, cb):
        return None
    crossed = bool(flags[i])            # the cross happens ON this bar
    if direction == "long":
        return [("Below or inside the kumo", c <= ct),
                ("Tenkan crossed above Kijun", crossed),
                ("Tenkan sloping up into the cross", t > tp)]
    return [("Above or inside the kumo", c >= cb),
            ("Tenkan crossed below Kijun", crossed),
            ("Tenkan sloping down into the cross", t < tp)]


# ─── STRATEGY REGISTRY ────────────────────────────────────────────────────────
# runner       : which line the remainder trails once target 1 is banked
# trail_always : True = that exit is live from bar one, not only after target 1
STRATEGIES = {
    "Kumo Pullback": dict(
        family="Ichimoku", conds=conds_pullback, stop=stop_kijun,
        flags=lambda A, d, P: _pullback_flags(A, d, P),
        stop_kind="kijun_close", runner="kijun", trail_always=False,
        blurb="Close breaks above the kumo with Tenkan > Kijun, then price pulls "
              "back, wicks the **Tenkan** and closes back above it → enter at that "
              "close. Stop = a **close below the Kijun**. Runner trails the Kijun. "
              "One entry per breakout."),
    "Chikou Reversal": dict(
        family="Ichimoku", conds=conds_chikou, stop=stop_kijun_or_swing,
        flags=lambda A, d, P: _cross_flags(A, d),
        stop_kind="static", runner="kijun", trail_always=False,
        blurb="Recent **Tenkan/Kijun cross**, Tenkan sloping the right way, "
              "**Chikou span clear of the past candles**, price still on the far "
              "side of the cloud. Stop beyond the Kijun *or* the swing, whichever "
              "is wider. Runner trails the Kijun."),
    "TK Cross": dict(
        family="Ichimoku", conds=conds_tk_cross, stop=stop_kijun_or_swing,
        flags=lambda A, d, P: _cross_flags(A, d),
        stop_kind="static", runner="kijun", trail_always=False,
        blurb="The bare **Tenkan/Kijun cross while price is still below the "
              "kumo** — entered on the cross bar itself, with no Chikou "
              "confirmation and no slope filter. This is the signal most traders "
              "take too early, and it is here on purpose: it shares its stop and "
              "exits with **Chikou Reversal**, so running both side by side "
              "shows what the confirmation is worth. Note they are not strictly "
              "nested — this one fires on the cross bar itself, while Chikou "
              "Reversal accepts a cross anywhere in its lookback window."),
    "TK Momentum": dict(
        family="Ichimoku", conds=conds_tkmom, stop=stop_kijun,
        flags=lambda A, d, P: _tkmom_flags(A, d, P),
        stop_kind="kijun_close", runner="tk_cross", trail_always=True,
        blurb="**Tenkan > Kijun with both lines sloping up**, taken on the bar "
              "that alignment first appears. Stop = a close below the Kijun. "
              "Runner rides until **Tenkan crosses back below Kijun** — that cross "
              "is live from entry, not only after target 1."),
    "TK Cross": dict(
        family="Ichimoku", conds=conds_tkcross, stop=stop_kijun_or_swing,
        flags=lambda A, d, P: _cross_flags(A, d),
        stop_kind="static", runner="tk_cross", trail_always=True,
        blurb="The **early** entry: the Tenkan/Kijun cross taken while price is "
              "still **below or inside the kumo**, with the Tenkan already "
              "**sloping up as it crosses**. No Chikou confirmation — this is "
              "deliberately earlier than Chikou Reversal, which waits. Stop beyond "
              "the Kijun or the swing, whichever is wider. Exits on the reverse "
              "cross, live from entry."),
    "MTF Sniper": dict(
        family="Ichimoku", conds=conds_sniper, stop=stop_pin,
        flags=None, stop_kind="static", runner="tenkan", trail_always=True,
        blurb="**Higher timeframe** sets the context (Tenkan/Kijun aligned + "
              "Chikou breakout, lagged one HTF bar); **this** timeframe gives the "
              "trigger — a **pin bar**, then a close taking out the pin's extreme. "
              "Stop beyond the pin. First exit is the **Tenkan break**."),
    "False Break": dict(
        family="Price Action", conds=conds_false_break, stop=stop_atr_swing,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="Strong momentum into support, price **sweeps the low**, then closes "
              "strongly back above it — trading against the breakout crowd that "
              "just got trapped. Stop sits a full ATR beyond the sweep low, away "
              "from where everyone else parks theirs."),
    "Buildup Breakout": dict(
        family="Price Action", conds=conds_buildup, stop=stop_buildup,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="A **range**, then a **tight buildup pressed against resistance** "
              "with the 20MA caught up to the buildup's low, then a close through "
              "the level. The buildup is the tell: buyers still paying up at "
              "resistance."),
    "Pre-Breakout": dict(
        family="Price Action", conds=conds_prebreak, stop=stop_buildup,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="Get positioned **inside** the buildup rather than paying for the "
              "breakout: buildup live, higher timeframe agreeing, and a **false "
              "break of the buildup's inner edge** as the trigger. Tighter risk, "
              "lower hit rate."),
    "Retest": dict(
        family="Price Action", conds=conds_retest, stop=stop_atr_bar,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="A level breaks, then price comes back to it — old resistance as new "
              "support — and **rejects**. The entry you take when you missed the "
              "first move, instead of chasing it."),
    "First Pullback": dict(
        family="Price Action", conds=conds_first_pullback, stop=stop_flag,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="For when price never retests: a **quiet, small-range flag** after "
              "the breakout, the **20MA catching up** to the flag's low, then a "
              "close through the flag high."),
    "Break of Structure": dict(
        family="Price Action", conds=conds_bos, stop=stop_bos,
        flags=None, stop_kind="static", runner="sma20", trail_always=False,
        blurb="A sequence of lower highs and lower lows fails: a **higher low** "
              "forms and price closes **above the last swing high** — and it only "
              "counts at an **area of value** (near the 50MA), never mid-air."),
}

FAMILIES = ["Ichimoku", "Price Action"]

DEFAULTS = {
    "adx_min": 0, "clean_margin": 0.0, "cross_lookback": 15, "chikou_win": 1,
    "max_age": 26, "slope_lb": 3, "rr": 2.0, "max_risk_pct": 0.15,
    "min_risk_pct": 0.005, "atr_stop_mult": 1.0, "level_lookback": 60, "level_min_age": 5,
    "momentum_bars": 5, "momentum_atr": 1.5, "sweep_bars": 3,
    "range_bars": 60, "range_pct": 0.40, "buildup_bars": 10, "buildup_atr": 3.5,
    "edge_tol": 0.04, "flag_bars": 5, "flag_atr": 0.8, "retest_tol": 0.01,
    "value_atr": 2.0, "pin_body_max": 0.34, "pin_wick_min": 0.5,
    "max_value_atr": 0.0, "max_atr_pct": 100.0,
}


def params(**over):
    P = dict(DEFAULTS)
    P.update(over)
    return P


# ─── SIGNAL SCAN ──────────────────────────────────────────────────────────────
def _warmup(P):
    base = max(SENKOU_P + CHIKOU_SHIFT + P["chikou_win"],
               P["range_bars"] + P["buildup_bars"] + 5,
               P["level_lookback"], 100)
    return base + max(SLOPE_LOOKBACK, SWING_LOOKBACK, ADX_PERIOD,
                      P["slope_lb"]) + 2


def _global_filters(A, i, P):
    """Filters applied to every strategy: ADX floor, Rayner's 'don't trade far
    from an area of value', and his volatility-contraction preference."""
    if P["adx_min"] > 0 and (_nan(A["adx"][i]) or A["adx"][i] < P["adx_min"]):
        return False
    if P["max_value_atr"] > 0:
        if _nan(A["sma50"][i], A["atr"][i]) or A["atr"][i] <= 0:
            return False
        if abs(A["c"][i] - A["sma50"][i]) / A["atr"][i] > P["max_value_atr"]:
            return False
    if P["max_atr_pct"] < 100:
        if _nan(A["atr_pct"][i]) or A["atr_pct"][i] > P["max_atr_pct"]:
            return False
    return True


def make_flags(strat, A, direction, P):
    """Precompute a strategy's flag array once so callers can reuse it."""
    S = STRATEGIES[strat]
    return S["flags"](A, direction, P) if S["flags"] is not None else None


def find_signals(strat, ticker, df, P, direction, htf_rule="1D", A=None,
                 flags="auto"):
    if df is None or len(df) < MIN_BARS:
        return []
    if A is None:
        A = _arrays(df, htf_rule=htf_rule)
    S = STRATEGIES[strat]
    if flags == "auto":
        flags = make_flags(strat, A, direction, P)
    is_long = direction == "long"
    events = []
    for i in range(_warmup(P), A["n"]):
        cl = S["conds"](A, i, P, direction, flags)
        if cl is None or not all(bool(v) for _, v in cl):
            continue
        if not _global_filters(A, i, P):
            continue
        entry = float(A["c"][i])
        stop = S["stop"](A, i, P, direction)
        if _nan(stop):
            continue
        stop = float(stop)
        risk = (entry - stop) if is_long else (stop - entry)
        if risk <= 0 or risk / entry > P["max_risk_pct"]:
            continue
        # A stop sitting almost on top of the entry makes R meaningless: target 1
        # lands a few cents away and one gap through the stop scores -70R. Skip.
        if risk / entry < P["min_risk_pct"]:
            continue
        tp1 = entry + P["rr"] * risk if is_long else entry - P["rr"] * risk
        events.append({
            "ticker": ticker, "direction": direction, "strategy": strat,
            "entry_idx": i, "entry_date": A["dates"][i],
            "entry_price": entry, "init_stop": stop, "tp1": tp1,
            "risk_per_share": risk,
            "stop_kind": S["stop_kind"], "runner": S["runner"],
            "trail_always": S["trail_always"],
            "_close": A["c"], "_high": A["h"], "_low": A["l"],
            "_kijun": A["kijun"], "_tenkan": A["tenkan"],
            "_sma20": A["sma20"], "_sma50": A["sma50"],
            "_dates": A["dates"], "_n": A["n"],
        })
    return events


def latest_conditions(strat, df, P, direction, htf_rule="1D", A=None,
                      flags="auto"):
    if df is None or len(df) < MIN_BARS:
        return None
    if A is None:
        A = _arrays(df, htf_rule=htf_rule)
    i = A["n"] - 1
    if i < _warmup(P):
        return None
    S = STRATEGIES[strat]
    if flags == "auto":
        flags = make_flags(strat, A, direction, P)
    cl = S["conds"](A, i, P, direction, flags)
    if cl is None:
        return None
    return cl, float(A["c"][i]), float(A["adx"][i])


# ─── TRADE SIMULATION ─────────────────────────────────────────────────────────
_TRAIL_ARRAY = {"kijun": "_kijun", "tenkan": "_tenkan",
                "sma20": "_sma20", "sma50": "_sma50"}


def _trail_broken(e, t, is_long):
    """Has the runner's trailing line been closed through on bar t?"""
    runner, close = e["runner"], e["_close"]
    if runner == "tk_cross":
        tn, kj = e["_tenkan"][t], e["_kijun"][t]
        if _nan(tn, kj):
            return False, np.nan
        return ((tn < kj) if is_long else (tn > kj)), close[t]
    line = e[_TRAIL_ARRAY[runner]][t]
    if _nan(line):
        return False, np.nan
    broken = (close[t] < line * (1 - KIJUN_BUFFER) if is_long
              else close[t] > line * (1 + KIJUN_BUFFER))
    return broken, close[t]


def simulate_trade(e, shares, partial_frac):
    """Walk forward bar by bar from the entry bar. Order of checks each bar:
    hard stop → trailing exit → target 1. Stop-before-target is the conservative
    resolution when one bar could have done both."""
    close, high, low = e["_close"], e["_high"], e["_low"]
    kijun, dates = e["_kijun"], e["_dates"]
    n, i0 = e["_n"], e["entry_idx"]
    stop, tp1 = e["init_stop"], e["tp1"]
    is_long = e["direction"] == "long"
    sh1 = int(shares * partial_frac)
    sh2 = shares - sh1
    hit, legs = False, []

    for t in range(i0 + 1, n):
        rem = sh2 if hit else shares

        # 1 ── hard stop
        if e["stop_kind"] == "kijun_close":
            kj = kijun[t]
            broke = (not _nan(kj)) and (
                close[t] < kj * (1 - KIJUN_BUFFER) if is_long
                else close[t] > kj * (1 + KIJUN_BUFFER))
            px = close[t]
        else:
            broke = low[t] <= stop if is_long else high[t] >= stop
            px = stop
        if broke:
            # a stop taken out ABOVE entry is a trail, not a loss — label by fill
            good = px > e["entry_price"] if is_long else px < e["entry_price"]
            legs.append((px, dates[t], "trail" if (hit or good) else "stop", rem))
            return {"exit_date": dates[t], "legs": legs}

        # 2 ── trailing exit (after target 1, or from entry if trail_always)
        if hit or e["trail_always"]:
            tb, tpx = _trail_broken(e, t, is_long)
            if tb:
                legs.append((tpx, dates[t], f"{e['runner']}_exit", rem))
                return {"exit_date": dates[t], "legs": legs}

        # 3 ── target 1 partial
        if not hit:
            reached = high[t] >= tp1 if is_long else low[t] <= tp1
            if reached:
                hit = True
                legs.append((tp1, dates[t], "tp1", sh1))
                if sh2 <= 0:
                    return {"exit_date": dates[t], "legs": legs}

    legs.append((close[n-1], dates[n-1], "open_end", sh2 if hit else shares))
    return {"exit_date": dates[n-1], "legs": legs}


def run_backtest(all_events, partial_frac):
    all_events.sort(key=lambda x: x["entry_date"])
    cash, open_positions, closed = INITIAL_CAPITAL, [], []
    for e in all_events:
        ed = e["entry_date"]
        still = []
        for p in open_positions:
            if p["exit_date"] <= ed:
                cash += p["_exit_value"]
                closed.append(p)
            else:
                still.append(p)
        open_positions = still
        if len(open_positions) >= MAX_POSITIONS or cash < POSITION_SIZE:
            continue
        shares = int(POSITION_SIZE // e["entry_price"])
        if shares <= 0:
            continue
        cost = shares * e["entry_price"]
        cash -= cost
        sim = simulate_trade(e, shares, partial_frac)
        legs, exit_date = sim["legs"], sim["exit_date"]
        gross = sum(px * sh for px, _, _, sh in legs)
        fees = COMMISSION_SHARE * shares * 2
        pnl = (gross - cost - fees if e["direction"] == "long"
               else sum((e["entry_price"] - px) * sh
                        for px, _, _, sh in legs) - fees)
        open_positions.append({
            "ticker": e["ticker"], "strategy": e["strategy"],
            "direction": e["direction"], "entry_date": ed,
            "entry_price": round(e["entry_price"], 2), "shares": shares,
            "stop_loss": round(e["init_stop"], 2),
            "tp1_level": round(e["tp1"], 2),
            "risk_%": round(e["risk_per_share"] / e["entry_price"] * 100, 2),
            "exit_date": exit_date, "exit_price": round(gross / shares, 2),
            "exit_reason": "+".join(r for _, _, r, _ in legs),
            "pnl": round(pnl, 2),
            "R_multiple": round(pnl / (e["risk_per_share"] * shares), 2),
            "return_%": round(pnl / cost * 100, 2),
            "hold_hours": round((exit_date - ed).total_seconds() / 3600, 1),
            "_exit_value": cost + pnl,
        })
    closed.extend(open_positions)
    for p in closed:
        p.pop("_exit_value", None)
    return closed


def summarize(trades):
    """Standard report row for a set of trades."""
    if not trades:
        return None
    t = pd.DataFrame(trades)
    wins, losses = t[t["pnl"] > 0], t[t["pnl"] <= 0]
    gl = abs(losses["pnl"].sum())
    eq = t.sort_values("exit_date")["pnl"].cumsum() + INITIAL_CAPITAL
    dd = ((eq - eq.cummax()) / eq.cummax() * 100).min()
    return {
        "Trades": len(t),
        "P&L $": round(t["pnl"].sum(), 0),
        "Return %": round(t["pnl"].sum() / INITIAL_CAPITAL * 100, 2),
        "Win %": round(len(wins) / len(t) * 100, 1),
        "Profit factor": round(wins["pnl"].sum() / gl, 2) if gl else np.inf,
        "Expectancy $": round(t["pnl"].mean(), 0),
        "Avg R": round(t["R_multiple"].mean(), 2),
        "Max DD %": round(dd, 2),
    }
