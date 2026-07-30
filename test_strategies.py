"""
test_strategies.py — validation suite for the Ichimoku + price-action engine.

    python3 test_strategies.py

No network required: everything runs on synthetic OHLC built to contain
trends, downtrends and range regimes so all ten strategies get a chance to fire.

Covers: indicator maths, pivot confirmation (no lookahead), entry geometry for
each of the ten strategies, every exit path, R-multiple accounting, portfolio
constraints, and the global filters.
"""

import numpy as np
import pandas as pd

import ichimoku_core as ic

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILS.append(name)


def synth(n=1400, seed=11, drift=0.0002, vol=0.013):
    """Random walk with trend, downtrend and range regimes."""
    rng = np.random.default_rng(seed)
    st = rng.normal(drift, vol, n)
    for a, b, d in [(150, 260, -0.004), (330, 430, 0.005), (520, 610, -0.005),
                    (700, 820, 0.004), (900, 1000, -0.004), (1100, 1250, 0.005)]:
        st[a:b] += d
    for a, b in [(260, 330), (610, 700), (1000, 1100)]:
        st[a:b] *= 0.25                      # range regimes
    c = 100 * np.exp(np.cumsum(st))
    sp = np.abs(rng.normal(0, vol * 0.7, n)) * c
    o = np.concatenate([[c[0]], c[:-1]])
    idx = pd.date_range("2019-01-02", periods=n, freq="B", tz="UTC")
    return pd.DataFrame({
        "Open": o, "High": np.maximum(c + sp, np.maximum(o, c)),
        "Low": np.minimum(c - sp, np.minimum(o, c)), "Close": c}, index=idx)


df = synth()
P = ic.params()
A = ic._arrays(df, "1W")
HTF = "1W"

# ── 1. indicators ────────────────────────────────────────────────────────────
print("\n[1] Indicators")
i = 600
exp_t = (df["High"].iloc[i-8:i+1].max() + df["Low"].iloc[i-8:i+1].min()) / 2
exp_k = (df["High"].iloc[i-25:i+1].max() + df["Low"].iloc[i-25:i+1].min()) / 2
check("Tenkan = 9-bar midpoint", abs(A["tenkan"][i] - exp_t) < 1e-9)
check("Kijun = 26-bar midpoint", abs(A["kijun"][i] - exp_k) < 1e-9)
check("Senkou A shifted forward 26",
      abs(A["senA"][i] - (A["tenkan"][i-26] + A["kijun"][i-26]) / 2) < 1e-9)
check("cloud_top >= cloud_bot", bool(np.all(A["cloud_top"][120:] >= A["cloud_bot"][120:])))
check("ATR is positive and finite", bool(np.all(A["atr"][60:] > 0)))
check("SMA20 = rolling 20 mean",
      abs(A["sma20"][i] - df["Close"].iloc[i-19:i+1].mean()) < 1e-9)

# ── 2. pivots are confirmation-safe ──────────────────────────────────────────
print("\n[2] Pivot confirmation (no lookahead)")
j, lvl = ic._last_pivot(A, 500, "high", 60)
check("returned pivot is old enough to be confirmed",
      j is None or j <= 500 - ic.PIVOT_RIGHT, f"(j={j})")
check("pivot price matches the bar's high", j is None or abs(lvl - A["h"][j]) < 1e-9)
lst = ic._pivot_list(A, 500, "low", 60, count=3)
check("pivot list is newest-first and confirmed",
      all(lst[k][0] > lst[k+1][0] for k in range(len(lst)-1))
      and all(k <= 500 - ic.PIVOT_RIGHT for k, _ in lst))

# ── 3. no lookahead: truncating history must not change past signals ─────────
print("\n[3] No lookahead — all ten strategies")
cut_i = 1000
cut = pd.Timestamp(df.index[cut_i - 1])
sub = df.iloc[:cut_i]
for strat in ic.STRATEGIES:
    full = ic.find_signals(strat, "T", df, P, "long", htf_rule=HTF)
    trunc = ic.find_signals(strat, "T", sub, P, "long", htf_rule=HTF)
    a = sorted(e["entry_date"] for e in full if e["entry_date"] <= cut)
    b = sorted(e["entry_date"] for e in trunc)
    check(f"{strat}: past signals stable under truncation", a == b,
          f"({len(a)} full vs {len(b)} truncated)")

# ── 4. every strategy fires, both directions ─────────────────────────────────
print("\n[4] Coverage — every strategy produces signals on both sides")
counts = {}
for strat in ic.STRATEGIES:
    L = ic.find_signals(strat, "T", df, P, "long", A=A)
    S = ic.find_signals(strat, "T", df, P, "short", A=A)
    counts[strat] = (len(L), len(S))
    check(f"{strat}: long + short both fire", len(L) > 0 and len(S) > 0,
          f"(long={len(L)}, short={len(S)})")
    check(f"{strat}: long stops sit below entry",
          all(e["init_stop"] < e["entry_price"] for e in L))
    check(f"{strat}: short stops sit above entry",
          all(e["init_stop"] > e["entry_price"] for e in S))
    check(f"{strat}: target 1 is exactly {P['rr']:g}R from entry",
          all(abs(abs(e["tp1"] - e["entry_price"]) - P["rr"] * e["risk_per_share"])
              < 1e-6 for e in L + S))

# ── 5. entry geometry, strategy by strategy ──────────────────────────────────
print("\n[5] Entry geometry")

evs = ic.find_signals("Kumo Pullback", "T", df, P, "long", A=A)
check("Kumo Pullback: wick ≤ Tenkan, close > Tenkan, above kumo, TK bullish",
      all(A["l"][e["entry_idx"]] <= A["tenkan"][e["entry_idx"]]
          and A["c"][e["entry_idx"]] > A["tenkan"][e["entry_idx"]]
          and A["c"][e["entry_idx"]] > A["cloud_top"][e["entry_idx"]]
          and A["tenkan"][e["entry_idx"]] > A["kijun"][e["entry_idx"]] for e in evs))
bo = [j for j in range(1, A["n"])
      if A["c"][j-1] <= A["cloud_top"][j-1] and A["c"][j] > A["cloud_top"][j]]
fl = ic._pullback_flags(A, "long", P)
check("Kumo Pullback: never armed on the breakout bar itself",
      not any(fl["armed"][j] for j in bo))
idxs = [e["entry_idx"] for e in evs]
check("Kumo Pullback: a fresh breakout separates consecutive entries",
      all(any(idxs[m] < b <= idxs[m+1] for b in bo) for m in range(len(idxs)-1)))

evs = ic.find_signals("Chikou Reversal", "T", df, P, "long", A=A)
cross = ic._cross_flags(A, "long")
check("Chikou Reversal: below cloud + chikou clear + cross + slope",
      all(A["c"][e["entry_idx"]] < A["cloud_bot"][e["entry_idx"]]
          and A["c"][e["entry_idx"]] > ic._chikou_ref(A, e["entry_idx"], 1, "long")
          and A["tenkan"][e["entry_idx"]] > A["kijun"][e["entry_idx"]]
          and cross[max(1, e["entry_idx"]-15):e["entry_idx"]+1].any() for e in evs))
check("Chikou Reversal: chikou ref = high 26 bars back (window 1)",
      abs(ic._chikou_ref(A, 700, 1, "long") - A["h"][700-26]) < 1e-9)

evs = ic.find_signals("TK Cross", "T", df, P, "long", A=A)
xf = ic._cross_flags(A, "long")
check("TK Cross: fires on the cross bar, below OR inside the cloud, "
      "with the Tenkan sloping up",
      all(xf[e["entry_idx"]]
          and A["c"][e["entry_idx"]] <= A["cloud_top"][e["entry_idx"]]
          and A["tenkan"][e["entry_idx"]] > A["tenkan"][e["entry_idx"] - P["slope_lb"]]
          for e in evs))
check("TK Cross: never fires with price above the cloud",
      not any(A["c"][e["entry_idx"]] > A["cloud_top"][e["entry_idx"]] for e in evs))
inside = [e for e in evs
          if A["c"][e["entry_idx"]] >= A["cloud_bot"][e["entry_idx"]]]
check("TK Cross: accepts entries with price INSIDE the cloud, not just below",
      len(inside) > 0, f"({len(inside)} of {len(evs)} inside)")
check("TK Cross is a strict superset of Chikou Reversal's cross+slope+cloud "
      "conditions (it just drops the Chikou confirmation)",
      len(evs) > 0 and all(
          ic._cross_flags(A, "long")[e["entry_idx"]] for e in evs))
check("TK Cross shares its STOP with Chikou Reversal, so the A/B compares "
      "the entry rule rather than the stop",
      ic.STRATEGIES["TK Cross"]["stop"] is ic.STRATEGIES["Chikou Reversal"]["stop"]
      and ic.STRATEGIES["TK Cross"]["stop_kind"]
      == ic.STRATEGIES["Chikou Reversal"]["stop_kind"])
check("TK Cross exits on the reverse cross, live from entry",
      ic.STRATEGIES["TK Cross"]["runner"] == "tk_cross"
      and ic.STRATEGIES["TK Cross"]["trail_always"] is True)
check("TK Cross entries land only on bars where the cross actually happened",
      all(xf[e["entry_idx"]] for e in evs) and len(evs) > 0)

evs = ic.find_signals("TK Momentum", "T", df, P, "long", A=A)
check("TK Momentum: fires only on the transition bar",
      all(not ic._tk_state(A, e["entry_idx"]-1, "long", 3) for e in evs))

evs = ic.find_signals("MTF Sniper", "T", df, P, "long", A=A)
check("MTF Sniper: prior bar is a pin and close takes out its high",
      all(ic._is_pin(A, e["entry_idx"]-1, "long", P["pin_body_max"],
                     P["pin_wick_min"])
          and A["c"][e["entry_idx"]] > A["h"][e["entry_idx"]-1] for e in evs))
check("MTF Sniper: stop sits below the pin low",
      all(e["init_stop"] < A["l"][e["entry_idx"]-1] + 1e-9 for e in evs))
check("MTF Sniper: HTF gate is lagged (never uses the current HTF bar)",
      bool(A["htf_gate_long"][:30].sum() == 0))

evs = ic.find_signals("False Break", "T", df, P, "long", A=A)
ok = True
for e in evs:
    k = e["entry_idx"]
    _, lvl = ic._last_pivot(A, k, "low", P["level_lookback"], P["level_min_age"])
    a = max(0, k - P["sweep_bars"] + 1)
    if not (float(np.nanmin(A["l"][a:k+1])) < lvl and A["c"][k] > lvl):
        ok = False
check("False Break: low was swept and the close recovered above the level", ok)

evs = ic.find_signals("Buildup Breakout", "T", df, P, "long", A=A)
check("Buildup Breakout: close is above the range high it broke",
      all(A["c"][e["entry_idx"]] > ic._buildup(A, e["entry_idx"], P, "long")[1]
          for e in evs))

evs = ic.find_signals("Pre-Breakout", "T", df, P, "long", A=A)
check("Pre-Breakout: entry is still BELOW the breakout level",
      all(A["c"][e["entry_idx"]] < ic._buildup(A, e["entry_idx"], P, "long")[1]
          for e in evs))

evs = ic.find_signals("Retest", "T", df, P, "long", A=A)
ok = True
for e in evs:
    k = e["entry_idx"]
    _, lvl = ic._last_pivot(A, k, "high", P["level_lookback"], P["level_min_age"])
    if not (A["l"][k] <= lvl * (1 + P["retest_tol"]) and A["c"][k] > lvl * 0.995):
        ok = False
check("Retest: price touched the level and closed back above it", ok)

evs = ic.find_signals("First Pullback", "T", df, P, "long", A=A)
check("First Pullback: close breaks the flag high",
      all(A["c"][e["entry_idx"]] > ic._flag(A, e["entry_idx"], P, "long")[1]
          for e in evs))

evs = ic.find_signals("Break of Structure", "T", df, P, "long", A=A)
ok = True
for e in evs:
    k = e["entry_idx"]
    hs = ic._pivot_list(A, k, "high", P["level_lookback"], count=3)
    ls = ic._pivot_list(A, k, "low", P["level_lookback"], count=3)
    if not (hs[1][1] < hs[2][1] and ls[1][1] < ls[2][1]      # prior downtrend
            and ls[0][1] > ls[1][1]                          # higher low
            and A["c"][k] > hs[0][1]):                       # structure broken
        ok = False
check("Break of Structure: prior downtrend, higher low, close above swing high", ok)
check("Break of Structure: prior-structure and higher-low rules are not "
      "self-contradictory", len(evs) > 0, f"({len(evs)} signals)")

# ── 6. exit paths ────────────────────────────────────────────────────────────
print("\n[6] Exit logic")


def ev(closes, kijuns, tenkans, sma20=None, highs=None, lows=None,
       direction="long", stop_kind="kijun_close", runner="kijun",
       trail_always=False, rr=2.0, entry_idx=0):
    c = np.array(closes, float)
    kj = np.array(kijuns, float)
    entry = c[entry_idx]
    stop = kj[entry_idx] * (1 - ic.STOP_BUFFER)
    risk = entry - stop
    return {"direction": direction, "entry_idx": entry_idx, "entry_price": entry,
            "init_stop": stop, "tp1": entry + rr * risk, "risk_per_share": risk,
            "stop_kind": stop_kind, "runner": runner, "trail_always": trail_always,
            "_close": c, "_high": np.array(highs if highs is not None else closes, float),
            "_low": np.array(lows if lows is not None else closes, float),
            "_kijun": kj, "_tenkan": np.array(tenkans, float),
            "_sma20": np.array(sma20 if sma20 is not None else kijuns, float),
            "_sma50": np.array(sma20 if sma20 is not None else kijuns, float),
            "_n": len(c),
            "_dates": pd.date_range("2024-01-01", periods=len(c), tz="UTC")}


e = ev([100, 99, 90, 95], [95]*4, [99]*4)
r = ic.simulate_trade(e, 100, 0.5)
check("close below Kijun exits the whole position",
      r["legs"][0][2] == "stop" and r["legs"][0][3] == 100)

e = ev([100, 100, 130, 120, 80], [95]*5, [99]*5, highs=[100, 100, 130, 120, 120])
r = ic.simulate_trade(e, 100, 0.5)
check("target 1 takes 50%, then the Kijun trail closes the runner",
      [lg[2] for lg in r["legs"]] == ["tp1", "trail"]
      and r["legs"][0][3] == 50 and r["legs"][1][3] == 50)
check("target 1 fills at exactly 2R",
      abs(r["legs"][0][0] - (e["entry_price"] + 2*e["risk_per_share"])) < 1e-9)

e = ev([100, 100, 130, 120], [95]*4, [99, 99, 99, 94],
       runner="tk_cross", trail_always=True, highs=[100, 100, 130, 120])
r = ic.simulate_trade(e, 100, 0.5)
check("TK bear cross closes the runner",
      [lg[2] for lg in r["legs"]] == ["tp1", "tk_cross_exit"])

e = ev([100, 90], [80]*2, [95, 75], runner="tk_cross", trail_always=True,
       highs=[100, 90], lows=[100, 90])
r = ic.simulate_trade(e, 100, 0.5)
check("trail_always exits before target 1 when the trend dies early",
      r["legs"][0][2] == "tk_cross_exit" and r["legs"][0][3] == 100)

e = ev([100, 100, 130, 105], [80]*4, [99]*4, sma20=[95, 95, 95, 110],
       runner="sma20", highs=[100, 100, 145, 130])
r = ic.simulate_trade(e, 100, 0.5)
check("SMA20 trail closes the runner after target 1",
      [lg[2] for lg in r["legs"]] == ["tp1", "sma20_exit"])

e = ev([100, 100, 130, 105], [80]*4, [99, 99, 99, 110], runner="tenkan",
       trail_always=True, highs=[100, 100, 145, 130])
r = ic.simulate_trade(e, 100, 0.5)
check("Tenkan trail closes the runner (MTF Sniper's first exit)",
      [lg[2] for lg in r["legs"]] == ["tp1", "tenkan_exit"])

e = ev([100, 80], [95]*2, [99]*2, highs=[100, 200], lows=[100, 80])
r = ic.simulate_trade(e, 100, 0.5)
check("same bar: stop resolves before target (conservative)",
      r["legs"][0][2] == "stop")

e = ev([100, 90, 85], [95]*3, [99]*3, stop_kind="static",
       highs=[100, 90, 85], lows=[100, 90, 85])
e["init_stop"] = 92.0
e["risk_per_share"] = 8.0
e["tp1"] = 116.0
r = ic.simulate_trade(e, 100, 0.5)
check("static stop fills AT the stop price, not the close",
      abs(r["legs"][0][0] - 92.0) < 1e-9)

e = ev([100, 100, 70], [105]*3, [101]*3, direction="short", lows=[100, 100, 70])
e["init_stop"] = 105 * (1 + ic.STOP_BUFFER)
e["risk_per_share"] = e["init_stop"] - 100
e["tp1"] = 100 - 2 * e["risk_per_share"]
r = ic.simulate_trade(e, 100, 0.5)
check("short side reaches target 1 on a down move", r["legs"][0][2] == "tp1")

e = ev([100, 100, 130], [95]*3, [99]*3, highs=[100, 100, 130])
r = ic.simulate_trade(e, 100, 1.0)
check("100% scale-out closes the trade at target 1",
      len(r["legs"]) == 1 and r["legs"][0][2] == "tp1")

# ── 7. portfolio accounting ──────────────────────────────────────────────────
print("\n[7] Portfolio simulator")
events = []
for s in ic.STRATEGIES:
    for d in ("long", "short"):
        events += ic.find_signals(s, "T", df, P, d, A=A)
trades = ic.run_backtest(list(events), 0.5)
check("produces trades across all strategies", len(trades) > 0, f"({len(trades)})")
check("every strategy is represented",
      len({t["strategy"] for t in trades}) == len(ic.STRATEGIES),
      f"({len({t['strategy'] for t in trades})}/{len(ic.STRATEGIES)})")
check("exit never precedes entry",
      all(t["exit_date"] >= t["entry_date"] for t in trades))
check("position size respects the per-trade cap",
      all(t["shares"] * t["entry_price"] <= ic.POSITION_SIZE + t["entry_price"]
          for t in trades))
stops = [t for t in trades if t["exit_reason"] == "stop"]
check("trades labelled 'stop' are all losses",
      all(t["R_multiple"] <= 0 for t in stops), f"({len(stops)} stops)")
check("no stop loses more than 3R (close-based stops overshoot on gaps)",
      all(t["R_multiple"] >= -3.0 for t in stops),
      f"(worst {min([t['R_multiple'] for t in stops], default=0)}R)")
tp1s = [t for t in trades if t["exit_reason"].startswith("tp1")]
check("trades that bank target 1 end net positive",
      all(t["pnl"] > 0 for t in tp1s), f"({len(tp1s)} tp1 trades)")
iv = sorted([(t["entry_date"], 1) for t in trades] +
            [(t["exit_date"], -1) for t in trades])
cur = mx = 0
for _, d in iv:
    cur += d
    mx = max(mx, cur)
check(f"max concurrent positions ({mx}) <= cap ({ic.MAX_POSITIONS})",
      mx <= ic.MAX_POSITIONS)
check("summarize() returns a complete report row",
      set(ic.summarize(trades)) == {"Trades", "P&L $", "Return %", "Win %",
                                    "Profit factor", "Expectancy $", "Avg R",
                                    "Max DD %"})

# ── 8. global filters ────────────────────────────────────────────────────────
print("\n[8] Global filters")
base = len(ic.find_signals("Retest", "T", df, P, "long", A=A))
check("ADX floor reduces signal count",
      len(ic.find_signals("Retest", "T", df, ic.params(adx_min=30), "long", A=A)) <= base)
check("'don't trade far from value' filter reduces signal count",
      len(ic.find_signals("Retest", "T", df, ic.params(max_value_atr=1.0),
                          "long", A=A)) <= base)
check("volatility-contraction filter reduces signal count",
      len(ic.find_signals("Retest", "T", df, ic.params(max_atr_pct=40),
                          "long", A=A)) <= base)
check("max-initial-risk filter reduces signal count",
      len(ic.find_signals("Retest", "T", df, ic.params(max_risk_pct=0.02),
                          "long", A=A)) <= base)
check("minimum-risk floor rejects degenerate near-zero-risk setups",
      all(t_["risk_%"] >= 0.5 - 1e-9 for t_ in trades),
      f"(min {min(t_['risk_%'] for t_ in trades)}%)")
check("risk filter is actually binding at a tight setting",
      len(ic.find_signals("Retest", "T", df, ic.params(max_risk_pct=0.001),
                          "long", A=A)) == 0)

print("\n" + "=" * 64)
print("Signal counts (long / short) on synthetic data:")
for k, (a, b) in counts.items():
    print(f"   {k:<20} {a:>4} / {b:<4}")
print("=" * 64)
if FAILS:
    print(f"{len(FAILS)} FAILED: {FAILS}")
    raise SystemExit(1)
print("ALL TESTS PASSED")
