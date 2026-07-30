# ☁️ Ichimoku + Price Action Strategy Suite

A Streamlit dashboard that screens and backtests **eleven** strategies across
NYSE / NASDAQ / TSX equities on 15m, 1H, 4H and daily bars. Every strategy runs
long and short through one shared engine: no-lookahead signal scan →
event-driven portfolio simulator → standardised reporting.

---

## The eleven strategies

### Family: Ichimoku

**1 · Kumo Pullback** — the trend-continuation entry. Catch the first pullback
after a cloud breakout instead of chasing the breakout candle.

| | Long | Short |
|---|---|---|
| Arm | close breaks **above** the kumo, Tenkan > Kijun | close breaks **below**, Tenkan < Kijun |
| Trigger | a later bar wicks the **Tenkan** but closes back above it, still above the cloud | mirror |
| Stop | a **close below the Kijun** | a close above the Kijun |
| Runner | trails the Kijun | mirror |

The breakout *arms*; the first qualifying pullback *triggers* and disarms. One
entry per breakout — re-arming needs a fresh breakout. A setup dies if price
closes back into the cloud, if Tenkan crosses back under Kijun, or after the
pullback window expires. The breakout bar itself can never be the entry bar.

**2 · Chikou Reversal** — the early-reversal entry. The TK cross is only a
heads-up; the Chikou breakout is the trigger.

Recent Tenkan/Kijun cross · Tenkan sloping the right way · **Chikou span clear
of the past candles** · price still on the far side of the cloud. Stop beyond
the Kijun *or* the swing, whichever is wider. Runner trails the Kijun.

**3 · TK Cross** — the bare **Tenkan/Kijun cross while price is still below the
kumo**, entered on the cross bar itself. No Chikou confirmation, no slope filter.
This is the signal the source material explicitly says *not* to take, and it is
here on purpose: it shares its stop and its exits with Chikou Reversal, so
running the two side by side shows what the Chikou confirmation is actually
worth in P&L terms rather than in theory.

They are not strictly nested, though — TK Cross fires on the cross bar, while
Chikou Reversal accepts a cross anywhere in its lookback window and then waits
for the breakout. Treat it as a comparison, not a controlled experiment.

**4 · TK Momentum** — Tenkan > Kijun with **both lines sloping up**, taken on the
bar that alignment *first* appears. Stop = a close below the Kijun. Runner rides
until Tenkan crosses back below Kijun, and that cross is live from entry rather
than only after target 1 — if the trend dies at +0.8R, waiting for the Kijun
contradicts the rule that says the cross ends the trade.

**5 · MTF Sniper** — the higher timeframe supplies context (Tenkan/Kijun aligned
plus a Chikou breakout, lagged one HTF bar); *this* timeframe supplies the
trigger: a **pin bar**, then a close taking out the pin's extreme. Stop beyond
the pin. First exit is the **Tenkan break**, live from entry.

### Family: Price Action

**6 · False Break** — strong momentum into support, price **sweeps the low**,
then closes strongly back above it. You're trading against the breakout crowd
that just got trapped. Stop sits a full ATR beyond the sweep low — deliberately
away from where everyone else parks theirs.

**7 · Buildup Breakout** — a **range**, then a **tight buildup pressed against
resistance** with the 20MA caught up to the buildup's low, then a close through
the level. The buildup is the tell: buyers still paying up at resistance.

**8 · Pre-Breakout** — get positioned *inside* the buildup rather than paying for
the breakout: buildup live, higher timeframe agreeing, and a **false break of
the buildup's inner edge** as the trigger. Tighter risk, lower hit rate.

**9 · Retest** — a level breaks, price returns to it (old resistance as new
support) and **rejects**. The entry for when you missed the first move.

**10 · First Pullback** — for when price never retests: a **quiet, small-range
flag**, the **20MA catching up** to the flag's low, then a close through the flag
high.

**11 · Break of Structure** — a sequence of lower highs and lower lows fails: a
**higher low** forms and price closes **above the last swing high**. It only
counts at an **area of value** (near the 50MA), never mid-air.

### Rayner's techniques, wired in as global filters

The remaining ideas from that material aren't standalone strategies — they're
rules that apply across setups, so they live in the sidebar and gate every
strategy:

- **Don't trade far from an area of value** → max distance from the 50MA, in ATR.
- **Volatility contraction leads to expansion** → max ATR percentile, so you
  enter while range is still compressed and the stop is tight.
- **Don't park your stop at the structure** → all price-action stops sit
  `atr_stop_mult` ATR beyond the swing, not on it.
- **Quality over quantity** → min/max initial risk bounds.

---

## Things worth knowing before you trust a number

**Entries fill at the signal bar's close.** That's what the rules specify, but it
assumes you're watching into the bell. The honest alternative is the next bar's
open; on daily bars the gap is typically 20–40 bps per trade. Shift the fill in
`find_signals` if you want the conservative figure.

**The Chikou window fights the below-cloud rule.** *Chikou Reversal* defaults to
a clearance window of 1 — the classic reading, where the Chikou must clear the
candle it lands on 26 bars back. Widening it runs into geometry: the cloud at bar
*i* is built from price around bars *i−26* to *i−52*, exactly the region the
Chikou has to clear, so demanding the close exceed that whole region's high while
price is still *below* the cloud is near-contradictory. Measured on 900 bars of
synthetic data:

| window | long | short |
|---|---|---|
| 1 | 16 | 9 |
| 3 | 8 | 5 |
| 5 | 3 | 3 |
| 10 | 1 | 0 |
| 26 | **0** | **0** |

Keep it at 1–3. The sidebar warns above 5.

**Close-based stops overshoot.** "Close below the Kijun" is evaluated on closes,
so a gap can fill you well past 1R. Losses of 1.5–2R on stopped trades are
expected, not a bug.

**There's a minimum-risk floor.** When an entry sits almost exactly on the Kijun,
risk-per-share approaches zero, target 1 lands a few cents away, and one gap
through the stop scores −70R. The engine skips setups whose stop is closer than
`min_risk_pct` (default 0.5%) to the entry. This was caught by the test suite,
not by inspection.

**Stop vs trail labelling.** The Kijun and the moving averages rise with the
trend, so a trailing exit *above* your entry is a profitable trail, not a stop.
Exits are labelled by where they actually filled, which keeps the exit-path
breakdown and the win rate honest.

**Pivot levels are confirmation-safe.** A swing at bar *j* is invisible until bar
*j+3*, so no support/resistance level is ever used before the market could have
drawn it. This is the single easiest place to accidentally introduce lookahead in
a price-action backtest.

**Conservative same-bar resolution.** If one bar could have hit both the stop and
the target, the engine takes the stop.

**No pandas boolean `.shift()` in the signal path.** Every boolean series is
plain numpy, which sidesteps the pandas 3.x object-dtype trap.

**Commission** of $0.005/share on entry and exit.

---

## Files

| File | Purpose |
|---|---|
| `ichimoku_core.py` | Indicators, pivots, all eleven strategies, signal scan, trade simulator, portfolio backtest. No Streamlit, no I/O — importable from scripts and notebooks. |
| `ichimoku_dashboard.py` | Streamlit UI: universe, data fetch, screener / backtest / chart / rules tabs. |
| `universe.py` | ~200-ticker fallback list for when the Yahoo screener is unavailable. |
| `test_strategies.py` | 109 assertions: indicator maths, pivot confirmation, no-lookahead for all eleven strategies, entry geometry per strategy, every exit path, portfolio constraints, global filters. |
| `requirements.txt` · `.streamlit/config.toml` · `.gitignore` | Deployment. |

---

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run ichimoku_dashboard.py
```

Tests (no network needed — synthetic price data):

```bash
python3 test_strategies.py
```

The suite prints a signal-count table per strategy at the end. If a strategy
drops to zero after you change parameters, that table is where you'll see it.

## Deploy to Streamlit Community Cloud

1. Push this folder to a **public** GitHub repo.
2. [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select the repo/branch, set **Main file path** to `ichimoku_dashboard.py`.
4. Deploy — dependencies install from `requirements.txt`.

Two Cloud realities: the free tier gives ~1 GB RAM, so start with 100–200
tickers, not 1000; and Yahoo throttles hard from shared cloud IPs, so if price
data comes back empty, shrink the universe or hit **↻ Force refresh** after a
minute. The app falls back to the built-in ticker list whenever the screener is
unavailable.

---

## Tabs

Each strategy gets **its own pair of tabs**, plus three shared ones at the end:

- **🔎 `<Strategy>`** — that strategy's conditions evaluated on the last closed
  bar for every ticker, one column per condition with ✅/— so you can see exactly
  what is and isn't met, plus a near-setups watchlist (1–2 conditions away).
- **📊 `<Strategy>` BT** — full portfolio backtest for that strategy: metrics,
  equity curve, long/short split, exit-path breakdown, monthly P&L, trade list,
  CSV.
- **🏁 Compare** — leaderboard and overlaid equity curves for every strategy
  you've run, with a "run all selected" button.
- **📉 Chart** — candles, cloud, Tenkan/Kijun, Chikou, 20/50MA, with entry
  markers and stop/target annotations for the selected strategy.
- **📖 Rules** — the exact spec each strategy is running, generated from the
  registry so it can't drift from the code.

**Backtests run behind a button, per tab.** Streamlit renders every tab's body on
each interaction, so eagerly backtesting eleven strategies would mean a full
universe scan times eleven on every slider nudge. Each backtest tab therefore has
its own ▶ Run button and caches its result in session state. Indicator arrays and
flag scans are memoised per ticker, so the strategies share that work instead of
each paying for it.

Defaults: $100K capital, $5K per position, 20 concurrent max, target 1 at 2R
with a 50% scale-out.

---

*Backtested edge is not live edge. Nothing here is investment advice.*
