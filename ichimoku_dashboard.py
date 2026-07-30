"""
Ichimoku + Price Action Strategy Suite — LIVE DASHBOARD
=======================================================
Run locally:

    python3 -m streamlit run ichimoku_dashboard.py

Ten strategies in two families (see ichimoku_core.py for the rules and
README.md for the full spec). Four tabs: screener, backtest, chart, rules.
"""

import time
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

from ichimoku_core import (
    STRATEGIES, FAMILIES, TIMEFRAMES, HTF_MAP, FALLBACK_UNIVERSE,
    CHIKOU_SHIFT, INITIAL_CAPITAL, POSITION_SIZE, MAX_POSITIONS, MIN_BARS,
    _arrays, find_signals, latest_conditions, run_backtest, summarize, params,
    make_flags,
)

try:
    from yfinance import screen, EquityQuery
    HAS_SCREENER = True
except ImportError:
    HAS_SCREENER = False

# ─── PAGE ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Ichimoku + Price Action Suite", page_icon="☁️",
                   layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem;}
  [data-testid="stMetric"] {
      background: rgba(28, 33, 48, 0.55);
      border: 1px solid rgba(120, 140, 190, 0.25);
      border-radius: 10px; padding: 10px 14px;
  }
</style>
""", unsafe_allow_html=True)

# ─── DATA (cached) ────────────────────────────────────────────────────────────
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_universe(exchanges, min_cap_b, max_tickers):
    rows, source = [], "Yahoo screener"
    if HAS_SCREENER:
        codes = {"NYSE": ["NYQ"], "NASDAQ": ["NMS", "NGM", "NCM"], "TSX": ["TOR"]}
        for ex in exchanges:
            query = EquityQuery('and', [
                EquityQuery('is-in', ['exchange'] + codes[ex]),
                EquityQuery('gt', ['intradaymarketcap', min_cap_b * 1e9]),
            ])
            offset = 0
            while True:
                try:
                    res = screen(query, offset=offset, size=250,
                                 sortField="intradaymarketcap", sortAsc=False)
                    quotes = res.get("quotes", [])
                    if not quotes:
                        break
                    for q in quotes:
                        if "symbol" in q:
                            rows.append({"ticker": q["symbol"], "exchange": ex,
                                         "mktcap_b": q.get("marketCap", 0) / 1e9})
                    if len(quotes) < 250:
                        break
                    offset += 250
                    time.sleep(0.4)
                except Exception:
                    break
    if not rows:
        source = "built-in fallback list (Yahoo screener unavailable)"
        rows = [{"ticker": t, "exchange": ex, "mktcap_b": cap}
                for t, ex, cap in FALLBACK_UNIVERSE
                if ex in exchanges and cap >= min_cap_b]
    uni = (pd.DataFrame(rows).drop_duplicates("ticker")
             .sort_values("mktcap_b", ascending=False)
             .head(max_tickers).reset_index(drop=True))
    return uni, source


def _normalize(df, resample_rule):
    df = df.tz_convert("UTC") if df.index.tz is not None else df.tz_localize("UTC")
    df = df.sort_index()
    if resample_rule:
        df = df.resample(resample_rule).agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last",
        }).dropna(how="any")
    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_prices(tickers, interval, days, resample_rule):
    price_map = {}
    batch_size = 25 if interval != "1d" else 50
    batches = [list(tickers)[i:i+batch_size]
               for i in range(0, len(tickers), batch_size)]
    prog = st.progress(0.0, text="Downloading price data ...")
    for bi, batch in enumerate(batches):
        try:
            raw = yf.download(batch, period=f"{days}d", interval=interval,
                              auto_adjust=True, progress=False, threads=True)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    lvl = 1 if raw.columns.names[0] in ("Price", None) else 0
                    for tk in raw.columns.get_level_values(lvl).unique():
                        try:
                            sub = raw.xs(tk, axis=1, level=lvl).dropna(how="all")
                            if len(sub):
                                price_map[tk] = _normalize(sub, resample_rule)
                        except Exception:
                            pass
                elif len(batch) == 1:
                    price_map[batch[0]] = _normalize(raw, resample_rule)
        except Exception:
            pass
        prog.progress((bi + 1) / len(batches),
                      text=f"Downloading price data ... batch {bi+1}/{len(batches)}")
        time.sleep(0.2)
    prog.empty()
    return {t: d for t, d in price_map.items()
            if d is not None and len(d) >= MIN_BARS}


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
st.sidebar.title("☁️ Strategy Suite")
st.sidebar.caption(f"{len(STRATEGIES)} strategies · Ichimoku + price action")

tf_label = st.sidebar.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=3)
interval, max_days, resample_rule = TIMEFRAMES[tf_label]
HTF_RULE = HTF_MAP[tf_label]
st.sidebar.caption(f"Higher-timeframe confirmation: **{HTF_RULE}** (lagged 1 bar)")

dir_choice = st.sidebar.radio("Direction", ["Long", "Short", "Both"],
                              index=0, horizontal=True)
DIRECTIONS = {"Long": ["long"], "Short": ["short"],
              "Both": ["long", "short"]}[dir_choice]

st.sidebar.divider()
st.sidebar.subheader("Strategies")
picked = []
for fam in FAMILIES:
    names = [k for k, v in STRATEGIES.items() if v["family"] == fam]
    sel = st.sidebar.multiselect(fam, names, default=names, key=f"sel_{fam}")
    picked.extend(sel)
if not picked:
    st.sidebar.warning("Select at least one strategy.")

st.sidebar.divider()
st.sidebar.subheader("Universe")
today = datetime.now(timezone.utc).date()
earliest = today - timedelta(days=max_days)
dr = st.sidebar.date_input("Date range", value=(earliest, today),
                           min_value=earliest, max_value=today,
                           help=f"Yahoo caps {tf_label} history at {max_days} days.")
date_from, date_to = dr if isinstance(dr, tuple) and len(dr) == 2 else (earliest, today)
min_cap = st.sidebar.slider("Min market cap ($B)", 1, 200, 5)
exchanges = st.sidebar.multiselect("Exchanges", ["NYSE", "NASDAQ", "TSX"],
                                   default=["NYSE", "NASDAQ", "TSX"])
max_tickers = st.sidebar.slider("Universe size (top-N by cap)", 25, 1000, 100,
                                step=25, help="Scanning all 10 strategies costs "
                                              "roughly 0.5s per ticker.")

st.sidebar.divider()
st.sidebar.subheader("Exits")
RR = st.sidebar.slider("Target 1 (R multiple)", 1.0, 5.0, 2.0, 0.5)
PARTIAL = st.sidebar.slider("Scale out at target 1 (%)", 0, 100, 50, 10,
                            help="0% = pure runner · 100% = no runner") / 100
max_risk = st.sidebar.slider("Max initial risk (% of price)", 1, 25, 15) / 100
min_risk = st.sidebar.slider("Min initial risk (% of price)", 0.0, 3.0, 0.5, 0.1,
                             help="Rejects setups where the stop sits on top of "
                                  "the entry and R becomes meaningless.") / 100

st.sidebar.divider()
st.sidebar.subheader("Global filters")
adx_min = st.sidebar.slider("ADX minimum (0 = off)", 0, 40, 0)
max_value_atr = st.sidebar.slider("Max distance from 50MA in ATR (0 = off)",
                                  0.0, 8.0, 0.0, 0.5,
                                  help="Rayner's 'don't trade far from an area "
                                       "of value'.")
max_atr_pct = st.sidebar.slider("Max ATR percentile (100 = off)", 10, 100, 100, 5,
                                help="Volatility contraction leads to expansion — "
                                     "enter while ATR is still compressed.")

with st.sidebar.expander("Strategy parameters"):
    chikou_win = st.slider("Chikou clearance window", 1, 26, 1,
                           help="1 = the classic Chikou breakout. Above ~5 this "
                                "conflicts with 'price below the cloud' and "
                                "Chikou Reversal stops firing.")
    if chikou_win > 5:
        st.warning("Wide Chikou window conflicts with the below-cloud rule.")
    cross_lookback = st.slider("TK cross lookback (bars)", 5, 40, 15)
    max_age = st.slider("Pullback window (bars)", 5, 60, 26)
    slope_lb = st.slider("Slope lookback (bars)", 1, 10, 3)
    atr_stop_mult = st.slider("ATR stop buffer", 0.25, 3.0, 1.0, 0.25)
    level_lookback = st.slider("S/R level lookback (bars)", 20, 200, 60, 10)
    momentum_atr = st.slider("Momentum into level (ATR)", 0.5, 4.0, 1.5, 0.5)
    range_bars = st.slider("Range length (bars)", 20, 120, 60, 10)
    range_pct = st.slider("Max range width (%)", 10, 80, 40, 5) / 100
    buildup_bars = st.slider("Buildup length (bars)", 4, 20, 10)
    buildup_atr = st.slider("Buildup tightness (ATR)", 1.0, 6.0, 3.5, 0.5)
    flag_bars = st.slider("Flag length (bars)", 3, 12, 5)
    retest_tol = st.slider("Retest tolerance (%)", 0.2, 3.0, 1.0, 0.2) / 100
    value_atr = st.slider("Area-of-value width (ATR)", 0.5, 6.0, 2.0, 0.5)

P = params(rr=RR, max_risk_pct=max_risk, min_risk_pct=min_risk, adx_min=adx_min,
           max_value_atr=max_value_atr, max_atr_pct=float(max_atr_pct),
           chikou_win=chikou_win, cross_lookback=cross_lookback, max_age=max_age,
           slope_lb=slope_lb, atr_stop_mult=atr_stop_mult,
           level_lookback=level_lookback, momentum_atr=momentum_atr,
           range_bars=range_bars, range_pct=range_pct, buildup_bars=buildup_bars,
           buildup_atr=buildup_atr, flag_bars=flag_bars, retest_tol=retest_tol,
           value_atr=value_atr)

st.sidebar.divider()
auto_refresh = st.sidebar.toggle("🔴 Live auto-refresh", value=False)
refresh_min = st.sidebar.slider("Refresh every (min)", 1, 30, 5,
                                disabled=not auto_refresh)
if st.sidebar.button("↻ Force refresh (clear cache)", use_container_width=True):
    st.cache_data.clear()
    st.rerun()
if auto_refresh:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_min * 60 * 1000, key="live_refresh")
    except ImportError:
        st.sidebar.info("For auto-refresh: pip install streamlit-autorefresh")

# ─── MAIN ─────────────────────────────────────────────────────────────────────
st.title("Ichimoku + Price Action Strategy Suite")
st.caption(f"**{tf_label}** · **{dir_choice}** · {len(picked)} strategies · "
           f"{date_from} → {date_to} · target 1:{RR:g} · scale {PARTIAL*100:.0f}% · "
           f"updated {datetime.now().strftime('%H:%M:%S')}")

if not exchanges:
    st.info("Select at least one exchange in the sidebar.")
    st.stop()

try:
    with st.spinner("Building universe ..."):
        universe, uni_source = fetch_universe(tuple(sorted(exchanges)),
                                              min_cap, max_tickers)
    if universe.empty:
        st.error("No tickers matched. Lower the market-cap filter or add exchanges.")
        st.stop()
    days_needed = min((today - date_from).days + 1, max_days)
    price_map = fetch_prices(tuple(universe["ticker"]), interval,
                             days_needed, resample_rule)
    if not price_map:
        st.error("No price data downloaded — Yahoo may be throttling. Press "
                 "'↻ Force refresh' in a minute, or reduce the universe size.")
        st.stop()
    st.caption(f"Universe: **{len(universe)}** tickers ({uni_source}) · "
               f"price data for **{len(price_map)}**")
except Exception:
    st.error("Something failed while fetching data:")
    st.code(traceback.format_exc())
    st.stop()

cap_lookup = universe.set_index("ticker")["mktcap_b"].to_dict()

_ARR, _FLAGS = {}, {}


def arrays_for(tk):
    """Indicator arrays are shared by all ten strategies — compute once."""
    key = (tk, tf_label, HTF_RULE)
    if key not in _ARR:
        _ARR[key] = _arrays(price_map[tk], htf_rule=HTF_RULE)
    return _ARR[key]


def flags_for(tk, strat, d):
    """Flag arrays are an O(n) scan per strategy/direction. With a tab per
    strategy these would otherwise be rebuilt on every rerun."""
    key = (tk, strat, d, tf_label)
    if key not in _FLAGS:
        _FLAGS[key] = make_flags(strat, arrays_for(tk), d, P)
    return _FLAGS[key]


def bt_key(strat):
    return f"bt::{strat}::{tf_label}::{dir_choice}::{date_from}::{date_to}"


def run_one_backtest(strat, quiet=False):
    """Scan the universe for one strategy and simulate the portfolio."""
    lo = pd.Timestamp(date_from, tz="UTC")
    hi = pd.Timestamp(date_to, tz="UTC") + pd.Timedelta(days=1)
    evs, items = [], list(price_map.items())
    prog = None if quiet else st.progress(0.0, text=f"Backtesting {strat} ...")
    for n, (tk, df) in enumerate(items):
        try:
            A = arrays_for(tk)
        except Exception:
            continue
        for d in DIRECTIONS:
            try:
                evs.extend(find_signals(strat, tk, df, P, d, htf_rule=HTF_RULE,
                                        A=A, flags=flags_for(tk, strat, d)))
            except Exception:
                continue
        if prog is not None:
            prog.progress((n + 1) / len(items),
                          text=f"Backtesting {strat} ... {tk}")
    if prog is not None:
        prog.empty()
    evs = [e for e in evs if lo <= e["entry_date"] < hi]
    trades = run_backtest(evs, PARTIAL)
    st.session_state[bt_key(strat)] = trades
    return trades


# ─── TAB RENDERERS ────────────────────────────────────────────────────────────
def render_screener(strat):
    st.subheader(f"{strat} — latest {tf_label} bar · {dir_choice.lower()}")
    st.caption(STRATEGIES[strat]["blurb"])
    hits, near = [], []
    for tk, df in price_map.items():
        try:
            A = arrays_for(tk)
        except Exception:
            continue
        for d in DIRECTIONS:
            try:
                res = latest_conditions(strat, df, P, d, htf_rule=HTF_RULE,
                                        A=A, flags=flags_for(tk, strat, d))
            except Exception:
                continue
            if res is None:
                continue
            cl, close_px, adx_val = res
            passed, total = sum(bool(v) for _, v in cl), len(cl)
            row = {"Ticker": tk,
                   "Dir": "🟢 LONG" if d == "long" else "🔴 SHORT",
                   "Cap $B": round(cap_lookup.get(tk, 0), 1),
                   "Close": round(close_px, 2), "ADX": round(adx_val, 1),
                   **{lbl: ("✅" if v else "—") for lbl, v in cl},
                   "Passed": f"{passed}/{total}"}
            if passed == total:
                hits.append(row)
            elif passed >= total - 2:
                near.append(row)

    c1, c2 = st.columns(2)
    c1.metric("🔥 Full signals now", len(hits))
    c2.metric("👀 Near-setups (1–2 missing)", len(near))
    if hits:
        st.success("Every entry condition met on the last closed bar:")
        hdf = pd.DataFrame(hits)
        st.dataframe(hdf, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download signals CSV", hdf.to_csv(index=False).encode(),
            file_name=f"{strat.replace(' ', '_').lower()}_signals_"
                      f"{tf_label.replace(' ', '')}.csv",
            mime="text/csv", key=f"sig_dl_{strat}")
    else:
        st.info("Nothing meets every condition on the latest bar right now.")
    with st.expander(f"Near-setups — watchlist ({len(near)})"):
        if near:
            st.dataframe(pd.DataFrame(near).sort_values("Passed", ascending=False),
                         use_container_width=True, hide_index=True)
        else:
            st.write("Nothing close right now.")


def render_backtest(strat):
    st.subheader(f"{strat} — portfolio backtest · {tf_label} · {dir_choice.lower()}")
    st.caption(STRATEGIES[strat]["blurb"])
    key = bt_key(strat)
    c1, c2 = st.columns([1, 3])
    if c1.button("▶ Run backtest", key=f"run_{strat}", type="primary"):
        run_one_backtest(strat)
    if key in st.session_state:
        c2.caption("Cached for the current settings — change a setting and "
                   "re-run to refresh.")
    trades = st.session_state.get(key)

    if trades is None:
        st.info(f"Press **Run backtest** to simulate {strat}. Roughly "
                f"{0.05 * len(price_map):.0f}s for this universe.")
        return
    if not trades:
        st.warning("No trades in this window. Widen the date range, loosen the "
                   "filters, or raise the max-initial-risk cap.")
        return

    tdf = pd.DataFrame(trades).sort_values("entry_date").reset_index(drop=True)
    s = summarize(trades)
    m = st.columns(7)
    m[0].metric("Total P&L", f"${s['P&L $']:,.0f}", f"{s['Return %']:+.2f}%")
    m[1].metric("Trades", s["Trades"])
    m[2].metric("Win rate", f"{s['Win %']:.1f}%")
    m[3].metric("Profit factor", f"{s['Profit factor']:.2f}")
    m[4].metric("Expectancy", f"${s['Expectancy $']:,.0f}")
    m[5].metric("Avg R", f"{s['Avg R']:.2f}R")
    m[6].metric("Max drawdown", f"{s['Max DD %']:.2f}%")

    if dir_choice == "Both" and tdf["direction"].nunique() > 1:
        cols = st.columns(2)
        for col, d, icon in [(cols[0], "long", "🟢"), (cols[1], "short", "🔴")]:
            sub = tdf[tdf["direction"] == d]
            if len(sub):
                col.metric(f"{icon} {d.capitalize()} side",
                           f"${sub['pnl'].sum():,.0f}",
                           f"{len(sub)} trades · {(sub['pnl'] > 0).mean()*100:.0f}% win")

    eq = tdf.sort_values("exit_date").copy()
    eq["equity"] = INITIAL_CAPITAL + eq["pnl"].cumsum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq["exit_date"], y=eq["equity"], mode="lines",
                             name="Equity", line=dict(width=2, color="#2dd4a7")))
    fig.add_hline(y=INITIAL_CAPITAL, line_dash="dot", line_color="gray")
    fig.update_layout(height=320, template="plotly_dark",
                      title="Equity curve (realised, by exit time)",
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True, key=f"eq_{strat}")

    cA, cB = st.columns([1, 2])
    with cA:
        st.markdown("**Exit breakdown**")
        br = (tdf.groupby(["direction", "exit_reason"])["pnl"]
                 .agg(["count", "sum"]).reset_index())
        br.columns = ["Dir", "Exit path", "Trades", "P&L $"]
        st.dataframe(br, use_container_width=True, hide_index=True)
    with cB:
        st.markdown("**P&L by month**")
        mo = (tdf.assign(month=pd.to_datetime(tdf["entry_date"], utc=True)
                         .dt.to_period("M").astype(str))
                 .groupby("month")["pnl"].sum().reset_index())
        f2 = go.Figure(go.Bar(x=mo["month"], y=mo["pnl"],
                              marker_color=np.where(mo["pnl"] >= 0,
                                                    "#2dd4a7", "#f26d6d")))
        f2.update_layout(height=260, template="plotly_dark",
                         margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(f2, use_container_width=True, key=f"mo_{strat}")

    st.markdown("**All trades**")
    show = tdf.copy()
    for col in ("entry_date", "exit_date"):
        show[col] = pd.to_datetime(show[col], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(show, use_container_width=True, hide_index=True, height=400)
    st.download_button(
        "⬇ Download trades CSV", show.to_csv(index=False).encode(),
        file_name=f"{strat.replace(' ', '_').lower()}_{tf_label.replace(' ', '')}"
                  f"_{dir_choice.lower()}_trades.csv",
        mime="text/csv", key=f"dl_{strat}")


def render_compare():
    st.subheader("Compare every strategy that has been run")
    done = {s: st.session_state.get(bt_key(s)) for s in picked}
    done = {s: t for s, t in done.items() if t}
    if st.button("▶ Run all selected strategies", type="primary"):
        prog = st.progress(0.0, text="Running ...")
        for n, s in enumerate(picked):
            prog.progress(n / max(1, len(picked)), text=f"Running {s} ...")
            run_one_backtest(s, quiet=True)
        prog.empty()
        st.rerun()
    if not done:
        st.info("Run a backtest from any strategy tab, or press the button above "
                "to run them all.")
        return
    rows = [{"Strategy": s, "Family": STRATEGIES[s]["family"], **summarize(t)}
            for s, t in done.items()]
    st.dataframe(pd.DataFrame(rows).sort_values("Expectancy $", ascending=False),
                 use_container_width=True, hide_index=True)
    fig = go.Figure()
    for s, t in done.items():
        e = pd.DataFrame(t).sort_values("exit_date")
        e["equity"] = INITIAL_CAPITAL + e["pnl"].cumsum()
        fig.add_trace(go.Scatter(x=e["exit_date"], y=e["equity"], mode="lines",
                                 name=s, line=dict(width=1.8)))
    fig.add_hline(y=INITIAL_CAPITAL, line_dash="dot", line_color="gray")
    fig.update_layout(height=420, template="plotly_dark",
                      title="Equity curves side by side",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.18))
    st.plotly_chart(fig, use_container_width=True, key="eq_compare")


def render_chart():
    st.subheader("Chart inspector")
    tickers = sorted(price_map.keys())
    if not tickers:
        st.info("No price data loaded.")
        return
    c1, c2 = st.columns(2)
    tk = c1.selectbox("Ticker", tickers,
                      index=tickers.index("ABBV") if "ABBV" in tickers else 0)
    strat = c2.selectbox("Strategy", picked or list(STRATEGIES))
    df = price_map[tk]
    A = arrays_for(tk)
    idx = A["dates"]

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=idx, open=A["o"], high=A["h"], low=A["l"],
                                 close=A["c"], name=tk,
                                 increasing_line_color="#2dd4a7",
                                 decreasing_line_color="#f26d6d"))
    fig.add_trace(go.Scatter(x=idx, y=A["senA"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=idx, y=A["senB"], line=dict(width=0), fill="tonexty",
                             name="Kumo", hoverinfo="skip",
                             fillcolor="rgba(120,140,190,0.20)"))
    fig.add_trace(go.Scatter(x=idx, y=A["tenkan"], name="Tenkan",
                             line=dict(width=1.3, color="#4da3ff")))
    fig.add_trace(go.Scatter(x=idx, y=A["kijun"], name="Kijun",
                             line=dict(width=1.3, color="#c0392b")))
    fig.add_trace(go.Scatter(x=idx[:-CHIKOU_SHIFT], y=A["c"][CHIKOU_SHIFT:],
                             name="Chikou",
                             line=dict(width=1, color="#8fd18f", dash="dot")))
    fig.add_trace(go.Scatter(x=idx, y=A["sma20"], name="SMA20",
                             line=dict(width=1, color="#e6b800", dash="dash")))
    fig.add_trace(go.Scatter(x=idx, y=A["sma50"], name="SMA50",
                             line=dict(width=1, color="#b07cc6", dash="dash")))
    for d, sym, col in [("long", "triangle-up", "#2dd4a7"),
                        ("short", "triangle-down", "#f26d6d")]:
        if d not in DIRECTIONS:
            continue
        try:
            evs = find_signals(strat, tk, df, P, d, htf_rule=HTF_RULE, A=A,
                               flags=flags_for(tk, strat, d))
        except Exception:
            evs = []
        if evs:
            fig.add_trace(go.Scatter(
                x=[e["entry_date"] for e in evs],
                y=[e["entry_price"] for e in evs],
                mode="markers", name=f"{d} entry",
                text=[f"stop {e['init_stop']:.2f} · tp1 {e['tp1']:.2f}" for e in evs],
                marker=dict(symbol=sym, size=13, color=col,
                            line=dict(width=1, color="white"))))
    fig.update_layout(height=640, template="plotly_dark",
                      xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True, key="chartinspect")
    st.caption(STRATEGIES[strat]["blurb"])


def render_rules():
    st.subheader("Strategy reference")
    st.caption("Generated from the strategy registry, so it cannot drift "
               "from the code that runs.")
    for fam in FAMILIES:
        st.markdown(f"### {fam}")
        for name, S in STRATEGIES.items():
            if S["family"] != fam:
                continue
            trail = {"kijun": "Kijun", "tenkan": "Tenkan", "sma20": "20MA",
                     "sma50": "50MA", "tk_cross": "Tenkan/Kijun cross"}[S["runner"]]
            when = "live from entry" if S["trail_always"] else "after target 1"
            stop = ("a close beyond the Kijun" if S["stop_kind"] == "kijun_close"
                    else "a fixed level, hit intrabar")
            with st.expander(name):
                st.markdown(S["blurb"])
                st.markdown(f"- **Entry:** the signal bar's close\n"
                            f"- **Stop:** {stop}\n"
                            f"- **Target 1:** {RR:g}R, scaling out {PARTIAL*100:.0f}%\n"
                            f"- **Runner trail:** {trail} ({when})")
    st.divider()
    st.markdown(
        "**Shared mechanics.** Every strategy runs long and short, fills at the "
        "signal bar's close, sizes at a fixed dollar amount, and resolves "
        "stop-before-target when one bar could have done both. Swing levels come "
        "from confirmed pivots only — a swing at bar *j* is invisible until bar "
        "*j+3* — so no level is used before the market could have drawn it. A "
        "trailing exit filled **above** your entry is reported as a trail, not a "
        "stop, so the exit breakdown stays honest.")


# ─── TABS ─────────────────────────────────────────────────────────────────────
if not picked:
    st.info("Select at least one strategy in the sidebar.")
    st.stop()

SHORT = {"Kumo Pullback": "Kumo PB", "Chikou Reversal": "Chikou Rev",
         "TK Cross": "TK Cross", "TK Momentum": "TK Mom",
         "MTF Sniper": "MTF Sniper",
         "False Break": "False Brk", "Buildup Breakout": "Buildup",
         "Pre-Breakout": "Pre-Brk", "Retest": "Retest",
         "First Pullback": "1st PB", "Break of Structure": "BOS"}

labels, kinds = [], []
for s in picked:
    labels += [f"🔎 {SHORT.get(s, s)}", f"📊 {SHORT.get(s, s)} BT"]
    kinds += [("screen", s), ("bt", s)]
labels += ["🏁 Compare", "📉 Chart", "📖 Rules"]
kinds += [("compare", None), ("chart", None), ("rules", None)]

tabs = st.tabs(labels)
for tab, (kind, strat) in zip(tabs, kinds):
    with tab:
        if kind == "screen":
            render_screener(strat)
        elif kind == "bt":
            render_backtest(strat)
        elif kind == "compare":
            render_compare()
        elif kind == "chart":
            render_chart()
        else:
            render_rules()
