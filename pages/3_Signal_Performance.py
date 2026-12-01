import pickle
import re
from io import StringIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import yfinance as yf  # only used for the index benchmark
except Exception:  # pragma: no cover
    yf = None

st.set_page_config(page_title="Signal Performance", page_icon="📈", layout="wide")

HORIZONS = [7, 10, 15, 30, 45]
BLUE, RED, GREEN, GRAY = "#2a78d6", "#e34948", "#1baf7a", "#888780"
PRICE_FILES = ["groww_price_cache_2year.pkl", "groww_price_cache_5year.pkl"]

TEMPLATE_CSV = (
    "Date,Symbol,Marketcap,Sector\n"
    "01-09-2026,RELIANCE,Largecap,Energy\n"
    "03-09-2026,TATAMOTORS,Largecap,Auto\n"
    "08-09-2026,DIXON,Midcap,Consumer Durables\n"
)

# ------------------------------------------------------------------ look & feel
st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
#MainMenu, footer {visibility: hidden;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.1rem;}
h2, h3 {letter-spacing: -0.01em;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08);
    border: 1px solid rgba(128,128,128,0.22);
    padding: 14px 16px; border-radius: 12px;
}
[data-testid="stMetricLabel"] {opacity: 0.75;}
[data-testid="stMetricValue"] {font-weight: 650;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 8px 8px 0 0;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
.strip {opacity: 0.7; font-size: 0.85rem; margin-bottom: 1rem;}
.strip b {opacity: 1;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ price data (Groww cache)
def _store_sig():
    sig = []
    for f in PRICE_FILES:
        p = Path(f)
        sig.append((f, p.stat().st_mtime if p.exists() else 0))
    return tuple(sig)


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_store(sig):
    store = {}
    for f, _ in sig:
        p = Path(f)
        if not p.exists():
            continue
        try:
            with open(p, "rb") as fh:
                c = pickle.load(fh)
            store.update(c.get("data", {}))
        except Exception:
            continue
    return store


def load_price_store():
    return _load_store(_store_sig())


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_groww(symbol):
    """Fallback for symbols that are not in the cache files."""
    try:
        from pygrowwapi.client import GrowwClient

        candles = GrowwClient().history_price(symbol, "5year", "1day")
        if not candles:
            return None
        idx = pd.to_datetime([c.timestamp for c in candles])
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        d = pd.DataFrame(
            {
                "Open": [c.open for c in candles],
                "High": [c.high for c in candles],
                "Low": [c.low for c in candles],
                "Close": [c.close for c in candles],
                "Volume": [c.volume for c in candles],
            },
            index=idx.normalize(),
        )
        d = d[~d.index.duplicated(keep="last")].sort_index()
        return d.dropna(subset=["Close"])
    except Exception:
        return None


def get_ohlc(symbol, start):
    df = load_price_store().get(symbol)
    if df is None:
        df = fetch_groww(symbol)
    if df is None or df.empty:
        return None
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[df.index >= pd.Timestamp(start)]
    return df if not df.empty else None


def get_window(df, entry_idx, entry_date, n, mode):
    """Bars AFTER the entry day, up to horizon n. None if horizon not reached yet."""
    if mode == "Trading days":
        end = entry_idx + n
        if end >= len(df):
            return None
        return df.iloc[entry_idx + 1: end + 1]
    target = entry_date + pd.Timedelta(days=n)
    if df.index[-1] < target:
        return None
    w = df[(df.index > entry_date) & (df.index <= target)]
    return w if not w.empty else None


def simulate(w, entry, sl, tg, use_sl, use_tg):
    """Walk the window day by day. Returns (end_return%, max_return%).
    SL is checked before Target on the same day (conservative)."""
    sl_p = entry * (1 - sl / 100)
    tg_p = entry * (1 + tg / 100)
    opens, highs, lows, closes = (
        w["Open"].values, w["High"].values, w["Low"].values, w["Close"].values,
    )
    run_max = None
    for i in range(len(w)):
        if use_sl and opens[i] <= sl_p:  # gap-down: exit at the open, not at SL
            gap = (opens[i] / entry - 1) * 100
            return gap, ((run_max / entry - 1) * 100 if run_max is not None else gap)
        if use_sl and lows[i] <= sl_p:
            mx = (run_max / entry - 1) * 100 if run_max is not None else -sl
            return -sl, mx
        if use_tg and highs[i] >= tg_p:
            return tg, tg
        run_max = highs[i] if run_max is None else max(run_max, highs[i])
    return (closes[-1] / entry - 1) * 100, (run_max / entry - 1) * 100


SCENARIOS = {"sl": (True, False), "tg": (False, True), "sltg": (True, True)}


def build(raw, mode, sl, tg):
    rows = []
    bar = st.progress(0.0, text="Reading prices...")
    for k, r in enumerate(raw.itertuples(index=False)):
        out = {
            "date": r.date.date(), "symbol": r.symbol,
            "marketcap": r.marketcap, "sector": r.sector,
            "ticker": f"NSE:{r.symbol}",
        }
        df = get_ohlc(r.symbol, (r.date - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
        if df is not None:
            after = df[df.index >= r.date]
            if not after.empty:
                entry_date = after.index[0]
                entry_idx = df.index.get_loc(entry_date)
                entry = float(df["Close"].iloc[entry_idx])
                out["CMP"] = float(df["Close"].iloc[-1])
                out["cmp_date"] = df.index[-1]
                out["entry_price"] = entry
                out["entry_date"] = entry_date
                for n in HORIZONS:
                    w = get_window(df, entry_idx, entry_date, n, mode)
                    if w is None:
                        continue
                    end_ret, max_ret = simulate(w, entry, sl, tg, False, False)
                    out[f"price_{n}"] = float(w["Close"].iloc[-1])
                    out[f"ret_{n}%"] = end_ret
                    out[f"max_{n}%"] = max_ret
                    out[f"mae_{n}%"] = (w["Low"].min() / entry - 1) * 100
                    out[f"end_{n}"] = w.index[-1]
                    for sc, (u_sl, u_tg) in SCENARIOS.items():
                        e, m = simulate(w, entry, sl, tg, u_sl, u_tg)
                        out[f"x_end_{sc}_{n}%"] = e
                        out[f"x_max_{sc}_{n}%"] = m
        rows.append(out)
        if k % 25 == 0 or k == len(raw) - 1:
            bar.progress((k + 1) / len(raw), text=f"Analysing {k + 1}/{len(raw)}")
    bar.empty()
    return pd.DataFrame(rows)


def color(v):
    if pd.isna(v):
        return ""
    if v > 0:
        return "background-color:rgba(27,175,122,0.28)"
    if v < 0:
        return "background-color:rgba(227,73,72,0.28)"
    return ""


# ------------------------------------------------------------------ signal sources
def raw_from_scan():
    s = st.session_state.get("scan_signals")
    if s is None or len(s) == 0:
        return None
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(s["Date"]),
            "symbol": s["Symbol"].astype(str).str.upper(),
            "marketcap": "Unknown",
            "sector": "Unknown",
        }
    )
    return raw.sort_values("date").reset_index(drop=True)


def load_csv(up):
    raw = pd.read_csv(up, encoding="utf-8-sig")
    cols = {re.sub(r"[^a-z]", "", str(c).lower()): c for c in raw.columns}

    def pick(*names):
        for n in names:
            for k, orig in cols.items():
                if k == n or k.startswith(n):
                    return orig
        return None

    dcol = pick("date")
    scol = pick("symbol", "nsecode", "ticker", "stock", "name")
    if dcol is None or scol is None:
        st.error(f"Need a Date and a Symbol column. Columns found: {list(raw.columns)}")
        st.stop()
    mcol = pick("marketcap", "mcap", "cap")
    xcol = pick("sector", "industry")

    d = pd.to_datetime(raw[dcol], format="%Y-%m-%d", errors="coerce")
    bad = d.isna()
    if bad.any():
        d[bad] = pd.to_datetime(raw.loc[bad, dcol], dayfirst=True, errors="coerce")

    sym = (
        raw[scol].astype(str).str.strip().str.upper()
        .str.replace("NSE:", "", regex=False).str.replace(".NS", "", regex=False)
    )
    out = pd.DataFrame(
        {
            "date": d,
            "symbol": sym,
            "marketcap": raw[mcol].astype(str).str.strip().str.title() if mcol else "Unknown",
            "sector": raw[xcol].astype(str).str.strip() if xcol else "Unknown",
        }
    )
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ sidebar
PAGES = {"Trades": "📋", "Statistics": "📊", "Metrics": "🧮", "Charts": "📉"}

with st.sidebar:
    st.markdown("## 📈 Signal Performance")
    view = st.radio(
        "Navigate", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
        label_visibility="collapsed",
    )
    st.divider()
    source = st.radio("Signals from", ["Historical scan (page 2)", "Upload CSV"])
    raw = None
    if source == "Upload CSV":
        up = st.file_uploader("Signals CSV", type="csv", help="Columns: Date, Symbol (Marketcap, Sector optional)")
        if up is not None:
            raw = load_csv(up)
    else:
        raw = raw_from_scan()

    cap_options = sorted(raw["marketcap"].unique()) if raw is not None else []
    with st.expander("⚙️ Settings", expanded=True):
        mode = st.radio("Horizon counted in", ["Trading days", "Calendar days"], horizontal=True)
        s1, s2 = st.columns(2)
        sl = s1.number_input("Stop-loss %", min_value=0.5, max_value=50.0, value=5.0, step=0.5)
        tg = s2.number_input("Target %", min_value=0.5, max_value=200.0, value=10.0, step=0.5)
        cap = st.multiselect("Marketcap", cap_options, default=cap_options)
    run = st.button("▶  Run analysis", type="primary", width="stretch")
    status = st.empty()

# ------------------------------------------------------------------ empty state
if raw is None:
    st.title("📈 Signal Performance")
    st.caption("How did every signal perform after entry: returns, win rates, risk and index alpha.")
    if source == "Historical scan (page 2)":
        st.info(
            "No signals in this session yet. Open **Historical Signals** (page 2), run the scan, "
            "then come back here. Or switch to *Upload CSV* in the sidebar."
        )
    else:
        with st.container(border=True):
            st.markdown("**Expected CSV format** (Marketcap and Sector are optional)")
            st.dataframe(pd.read_csv(StringIO(TEMPLATE_CSV)), width="stretch", hide_index=True)
            st.download_button("⬇️ Download template", TEMPLATE_CSV, "signals_template.csv")
    st.stop()

raw = raw[raw["marketcap"].isin(cap)].reset_index(drop=True)
if raw.empty:
    st.warning("No signals match the Marketcap filter.")
    st.stop()

if not load_price_store():
    st.warning(
        "No price cache found next to the app (groww_price_cache_*.pkl). Run the scan on page 2 "
        "first. Missing symbols will be downloaded one by one, which is slow."
    )

if run:
    st.session_state["t3_res"] = build(raw, mode, sl, tg)
    st.session_state["t3_mode"] = mode
    st.session_state["t3_sl"] = sl
    st.session_state["t3_tg"] = tg
    st.session_state["t3_cap"] = list(cap)

if "t3_res" not in st.session_state:
    status.info("Ready. Click **Run analysis**.")
    st.title("📈 Signal Performance")
    st.info(f"{len(raw)} signals loaded. Click **▶ Run analysis** in the sidebar.")
    st.stop()

res = st.session_state["t3_res"]
used_mode = st.session_state["t3_mode"]
used_sl = st.session_state["t3_sl"]
used_tg = st.session_state["t3_tg"]
used_cap = st.session_state.get("t3_cap", cap)
ret_cols = [f"ret_{n}%" for n in HORIZONS if f"ret_{n}%" in res.columns]

if (mode, sl, tg, sorted(cap)) != (used_mode, used_sl, used_tg, sorted(used_cap)):
    status.warning("Settings changed. Click **Run analysis** to apply.")
else:
    status.success(f"{len(res)} signals analysed")

if not ret_cols:
    st.title("📈 Signal Performance")
    st.warning(
        "No signal has reached any horizon yet, or no price data was found for these symbols."
    )
    st.stop()


# ------------------------------------------------------------------ helpers
def header(title, sub):
    st.title(title)
    st.caption(sub)
    n_ok = int(res["entry_price"].notna().sum()) if "entry_price" in res.columns else 0
    asof = ""
    if "cmp_date" in res.columns and res["cmp_date"].notna().any():
        asof = f" · prices as of <b>{pd.to_datetime(res['cmp_date']).max():%d-%b-%Y}</b>"
    st.markdown(
        f"<div class='strip'><b>{len(res)}</b> signals · <b>{n_ok}</b> with price data · "
        f"horizons in <b>{used_mode.lower()}</b> · SL <b>{used_sl:g}%</b> · "
        f"Target <b>{used_tg:g}%</b>{asof}</div>",
        unsafe_allow_html=True,
    )


def show(chart, where=st):
    where.altair_chart(
        chart.configure_axis(
            gridColor=GRAY, gridOpacity=0.2, domain=False, tickSize=0, labelPadding=6
        ).configure_view(strokeWidth=0),
        width="stretch",
    )


RULE_KEYS = [None, "sl", "tg", "sltg"]


def rule_labels():
    return ["None", f"Stop-loss {used_sl:g}%", f"Target {used_tg:g}%", "SL + Target"]


def exit_rule(key):
    lab = st.radio("Exit rule", rule_labels(), horizontal=True, key=f"r_{key}")
    return RULE_KEYS[rule_labels().index(lab)]


def pick_rule(key):
    c1, c2 = st.columns([1, 3])
    n = c1.selectbox("Horizon (days)", HORIZONS, index=2, key=f"h_{key}")
    with c2:
        sc = exit_rule(key)
    return n, sc


def trade_table(n, sc):
    ec = f"ret_{n}%" if sc is None else f"x_end_{sc}_{n}%"
    if ec not in res.columns:
        return pd.DataFrame()
    t = pd.DataFrame(
        {
            "date": pd.to_datetime(res["date"]), "symbol": res["symbol"],
            "sector": res["sector"], "marketcap": res["marketcap"],
            "ret": res[ec], "mae": res[f"mae_{n}%"],
            "entry_date": res["entry_date"], "end": res[f"end_{n}"],
            "entry_price": res["entry_price"],
        }
    )
    return t.dropna(subset=["ret"]).sort_values("date").reset_index(drop=True)


def metrics(s):
    g, l = s[s > 0], s[s < 0]
    pf = g.sum() / abs(l.sum()) if len(l) else np.inf
    cum = pd.concat([pd.Series([0.0]), s.cumsum().reset_index(drop=True)], ignore_index=True)
    dd = (cum - cum.cummax()).min()
    streak = best = 0
    for v in s:
        streak = streak + 1 if v < 0 else 0
        best = max(best, streak)
    return {
        "trades": len(s),
        "win": len(g) / (len(g) + len(l)) * 100 if len(g) + len(l) else np.nan,
        "expectancy": s.mean(), "median": s.median(), "pf": pf,
        "avg_gain": g.mean() if len(g) else np.nan,
        "avg_loss": l.mean() if len(l) else np.nan,
        "max_dd": dd, "streak": best,
    }


def fmt_pct(v, plus=False):
    return "-" if pd.isna(v) else (f"{v:+.1f}%" if plus else f"{v:.1f}%")


@st.cache_data(ttl=3600, show_spinner=False)
def get_bench(ticker, start):
    if yf is None:
        return None
    try:
        df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


# ------------------------------------------------------------------ view: Trades
if view == "Trades":
    header("📋 Trades", "Entry vs forward returns for every signal.")

    cols = st.columns(len(ret_cols))
    for col, rc in zip(cols, ret_cols):
        s = res[rc].dropna()
        col.metric(
            f"{rc[4:-1]}-day avg", f"{s.mean():+.2f}%" if len(s) else "NA",
            f"Win rate {(s > 0).mean() * 100:.0f}%" if len(s) else None,
        )

    ov = pd.DataFrame(
        {
            "Horizon": [rc[4:-1] for rc in ret_cols],
            "Avg": [res[rc].mean() for rc in ret_cols],
            "Win": [(res[rc].dropna() > 0).mean() * 100 for rc in ret_cols],
        }
    )
    order = ov["Horizon"].tolist()
    o1, o2 = st.columns(2)
    with o1.container(border=True):
        st.markdown("**Average return by horizon**")
        b = alt.Chart(ov).encode(
            x=alt.X("Horizon:O", title="Days", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Avg:Q", title="Avg return %"),
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                color=alt.condition(alt.datum.Avg >= 0, alt.value(BLUE), alt.value(RED)),
                tooltip=["Horizon", alt.Tooltip("Avg:Q", format=".2f")],
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Avg:Q", format="+.1f"))
        )
    with o2.container(border=True):
        st.markdown("**Win rate by horizon**")
        b = alt.Chart(ov).encode(
            x=alt.X("Horizon:O", title="Days", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Win:Q", title="Win rate %", scale=alt.Scale(domain=[0, 100])),
        )
        half_line = (
            alt.Chart(pd.DataFrame({"y": [50]}))
            .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=BLUE).encode(
                tooltip=["Horizon", alt.Tooltip("Win:Q", format=".0f")]
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Win:Q", format=".0f"))
            + half_line
        )

    st.subheader("Detail")
    with st.expander("🔎 Filters"):
        f1, f2 = st.columns(2)
        q = f1.text_input("Symbol contains")
        secs = f2.multiselect("Sector", sorted(res["sector"].dropna().unique()))
    show_cols = [
        c for c in res.columns
        if not c.startswith(("max_", "x_", "mae_", "end_")) and c not in ("entry_date", "cmp_date")
    ]
    d = res[show_cols]
    if q:
        d = d[d["symbol"].str.contains(q.strip().upper(), na=False)]
    if secs:
        d = d[d["sector"].isin(secs)]
    st.caption(f"Showing {len(d)} of {len(res)} signals")
    fmt = {c: "{:+.2f}%" for c in ret_cols}
    fmt.update(
        {c: "{:.2f}" for c in d.columns if c.startswith("price_") or c in ("CMP", "entry_price")}
    )
    st.dataframe(
        d.style.map(color, subset=ret_cols).format(fmt, na_rep="-"),
        width="stretch", height=480, hide_index=True,
    )

    t1, t2 = st.tabs(["By Marketcap", "By Sector"])
    t1.dataframe(
        res.groupby("marketcap")[ret_cols].mean().round(2).style.map(color), width="stretch"
    )
    t2.dataframe(
        res.groupby("sector")[ret_cols].mean().round(2).style.map(color), width="stretch"
    )
    st.download_button(
        "⬇️ Download result CSV", res.to_csv(index=False).encode(), "signal_results.csv"
    )

# ------------------------------------------------------------------ view: Statistics
elif view == "Statistics":
    header("📊 Statistics", "Gain/loss counts, win rates and annualised ROI, same layout as your sheet.")
    sc = exit_rule("s")
    p_end, p_max = ("ret_", "max_") if sc is None else (f"x_end_{sc}_", f"x_max_{sc}_")
    days_in_year = 365

    def block(prefix):
        data = {}
        for n in HORIZONS:
            c = f"{prefix}{n}%"
            s = res[c].dropna() if c in res.columns else pd.Series(dtype=float)
            g, l = int((s > 0).sum()), int((s < 0).sum())
            data[n] = {
                "Gain Count": g,
                "Loss Count": l,
                "Win Rate": f"{g / (g + l) * 100:.0f}%" if g + l else "-",
                "ROI": f"{s.mean() * days_in_year / n:.0f}%" if len(s) else "-",
                "Avg": f"{s.mean():.2f}%" if len(s) else "-",
            }
        return pd.DataFrame(data)

    end_df, max_df = block(p_end), block(p_max)

    table = pd.concat(
        {
            "End Price": end_df.loc[["Gain Count", "Loss Count", "Win Rate", "Avg"]],
            "Max": max_df.loc[["Gain Count", "Loss Count", "Win Rate", "Avg"]],
            "Annualised ROI": pd.DataFrame(
                {"End Price": end_df.loc["ROI"], "Max": max_df.loc["ROI"]}
            ).T,
        }
    )
    table.columns = [str(c) for c in table.columns]
    table = table.astype(str)
    with st.container(border=True):
        st.dataframe(table, width="stretch", height=460)
    with st.expander("ℹ️ How to read this"):
        st.write(
            f"Horizon = {used_mode.lower()} after entry · Entry = close on signal day (or next "
            f"trading day) · End Price = close at horizon · Max = highest High inside the window · "
            f"Annualised ROI = average return × {days_in_year} / horizon"
            + (
                ""
                if sc is None
                else f" · SL {used_sl:g}% checked on daily Low, Target {used_tg:g}% on daily High; "
                "if both are touched the same day, SL is assumed to hit first"
            )
        )

    wr = pd.DataFrame(
        {
            "Horizon": [str(n) for n in HORIZONS],
            "Win": [
                float(end_df.loc["Win Rate", n].rstrip("%"))
                if end_df.loc["Win Rate", n] != "-" else 0
                for n in end_df.columns
            ],
        }
    )
    with st.container(border=True):
        st.markdown("**Win rate by horizon (End Price)**")
        b = alt.Chart(wr).encode(
            x=alt.X("Horizon:O", title="Days", sort=[str(n) for n in HORIZONS],
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Win:Q", title="Win rate %", scale=alt.Scale(domain=[0, 100])),
        )
        half_line = (
            alt.Chart(pd.DataFrame({"y": [50]}))
            .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=BLUE).encode(
                tooltip=["Horizon", alt.Tooltip("Win:Q", format=".0f")]
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Win:Q", format=".0f"))
            + half_line
        )

    # ---- benchmark comparison
    st.divider()
    st.subheader("📐 Benchmark comparison")
    st.caption(
        "Plain End Price return (no exit rules) vs the index over the same entry-to-exit dates "
        "of every trade. **Alpha** = stock return − index return."
    )

    bench_opts = {
        "Nifty 50": "^NSEI", "Nifty Smallcap 250": "NIFTYSMLCAP250.NS",
        "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS", "Custom ticker": "",
    }
    avail_h = [n for n in HORIZONS if f"ret_{n}%" in res.columns]

    with st.container(border=True):
        k1, k2, k3 = st.columns([2, 2, 1])
        bchoice = k1.selectbox("Benchmark", list(bench_opts))
        bticker = k2.text_input(
            "Yahoo ticker", value=bench_opts[bchoice] or "^NSEI",
            disabled=bchoice != "Custom ticker", key=f"bt_{bchoice}",
        )
        sel_h = (
            k3.selectbox("Horizon (days)", avail_h, index=min(2, len(avail_h) - 1))
            if avail_h else None
        )
        go_bench = st.toggle("Compare with benchmark", value=True)

    if go_bench and avail_h:
        start = (
            pd.to_datetime(res["entry_date"]).min() - pd.Timedelta(days=10)
        ).strftime("%Y-%m-%d")
        bser = get_bench(bticker, start)
        if bser is None:
            st.warning(
                f"Couldn't fetch {bticker} from Yahoo. Check the ticker or pick another benchmark."
            )
        else:
            frames, summary = {}, []
            for n in avail_h:
                d = res[["date", "symbol", "entry_date", f"end_{n}", f"ret_{n}%"]].dropna()
                if d.empty:
                    continue
                i0 = pd.DatetimeIndex(pd.to_datetime(d["entry_date"]))
                i1 = pd.DatetimeIndex(pd.to_datetime(d[f"end_{n}"]))
                bret = (bser.asof(i1).values / bser.asof(i0).values - 1) * 100
                f = pd.DataFrame(
                    {
                        "date": pd.to_datetime(d["date"]).values,
                        "symbol": d["symbol"].values,
                        "Stock": d[f"ret_{n}%"].values,
                        "Index": bret,
                    }
                )
                f = f.dropna().sort_values("date").reset_index(drop=True)
                if f.empty:
                    continue
                f["Alpha"] = f["Stock"] - f["Index"]
                frames[n] = f
                summary.append(
                    {
                        "Horizon": str(n), "Stock": f["Stock"].mean(),
                        "Index": f["Index"].mean(), "Alpha": f["Alpha"].mean(),
                        "Beat %": (f["Alpha"] > 0).mean() * 100, "Trades": len(f),
                    }
                )

            if not frames:
                st.info("Not enough completed trades to compare yet.")
            else:
                sm = pd.DataFrame(summary)
                h = sel_h if sel_h in frames else list(frames)[0]
                f = frames[h]

                st.markdown(f"##### {h}-day horizon vs {bchoice}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Avg stock return", fmt_pct(f["Stock"].mean(), True))
                m2.metric(f"Avg {bchoice}", fmt_pct(f["Index"].mean(), True))
                m3.metric(
                    "Alpha (avg)", fmt_pct(f["Alpha"].mean(), True),
                    delta=f"{f['Alpha'].mean():+.1f} pts", delta_color="normal",
                )
                m4.metric(
                    "Trades beating index", f"{(f['Alpha'] > 0).mean() * 100:.0f}%",
                    delta=f"{(f['Alpha'] > 0).sum()} of {len(f)}", delta_color="off",
                )

                t_h, t_t, t_o, t_d = st.tabs(
                    ["📊 By horizon", "🔵 Trade by trade", "📈 Alpha over time", "🧾 Table"]
                )

                with t_h:
                    long = sm.melt(
                        id_vars="Horizon", value_vars=["Stock", "Index"],
                        var_name="Series", value_name="Avg return %",
                    )
                    order = [str(n) for n in frames]
                    g1, g2 = st.columns(2)
                    g1.markdown("**Average return: stocks vs index**")
                    show(
                        alt.Chart(long).mark_bar(
                            cornerRadiusTopLeft=3, cornerRadiusTopRight=3
                        ).encode(
                            x=alt.X("Horizon:O", title="Days", sort=order,
                                    axis=alt.Axis(labelAngle=0)),
                            xOffset=alt.XOffset("Series:N"),
                            y=alt.Y("Avg return %:Q"),
                            color=alt.Color(
                                "Series:N", title=None,
                                scale=alt.Scale(domain=["Stock", "Index"], range=[BLUE, GRAY]),
                            ),
                            tooltip=["Horizon", "Series",
                                     alt.Tooltip("Avg return %:Q", format=".2f")],
                        ),
                        g1,
                    )

                    sm["Side"] = np.where(sm["Alpha"] >= 0, "Gain", "Loss")
                    g2.markdown("**Alpha by horizon (points)**")
                    abase = alt.Chart(sm).encode(
                        x=alt.X("Horizon:O", title="Days", sort=order,
                                axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Alpha:Q", title="Alpha %"),
                    )
                    show(
                        abase.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                            color=alt.Color(
                                "Side:N", legend=None,
                                scale=alt.Scale(domain=["Gain", "Loss"], range=[GREEN, RED]),
                            ),
                            tooltip=["Horizon", alt.Tooltip("Alpha:Q", format=".2f"),
                                     alt.Tooltip("Beat %:Q", format=".0f"), "Trades"],
                        )
                        + abase.mark_text(dy=-8, fontSize=11).encode(
                            text=alt.Text("Alpha:Q", format="+.1f")
                        ),
                        g2,
                    )

                with t_t:
                    f["Result"] = np.where(f["Alpha"] > 0, "Beat index", "Lagged index")
                    lim = float(max(abs(f["Stock"]).max(), abs(f["Index"]).max())) * 1.05
                    diag = pd.DataFrame({"x": [-lim, lim], "y": [-lim, lim]})
                    st.markdown(
                        "**Each dot = one trade.** Above the dashed line the stock beat the index."
                    )
                    dots = alt.Chart(f).mark_circle(size=70, opacity=0.75).encode(
                        x=alt.X("Index:Q", title=f"{bchoice} return %",
                                scale=alt.Scale(domain=[-lim, lim])),
                        y=alt.Y("Stock:Q", title="Stock return %",
                                scale=alt.Scale(domain=[-lim, lim])),
                        color=alt.Color(
                            "Result:N", title=None,
                            scale=alt.Scale(domain=["Beat index", "Lagged index"],
                                            range=[GREEN, RED]),
                        ),
                        tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                 alt.Tooltip("Stock:Q", format="+.1f"),
                                 alt.Tooltip("Index:Q", format="+.1f"),
                                 alt.Tooltip("Alpha:Q", format="+.1f")],
                    )
                    line45 = alt.Chart(diag).mark_line(strokeDash=[5, 4], color=GRAY).encode(
                        x="x:Q", y="y:Q"
                    )
                    show(line45 + dots)

                with t_o:
                    f["Cumulative alpha"] = f["Alpha"].cumsum()
                    f["Trade #"] = range(1, len(f) + 1)
                    st.markdown(
                        "**Cumulative alpha** (sum of trade alpha, by signal date). "
                        "Rising = you keep beating the index."
                    )
                    area = alt.Chart(f).mark_area(
                        color=BLUE, opacity=0.15, line={"color": BLUE, "strokeWidth": 2}
                    ).encode(
                        x=alt.X("Trade #:Q"),
                        y=alt.Y("Cumulative alpha:Q", title="Cumulative alpha %"),
                        tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                 alt.Tooltip("Alpha:Q", format="+.1f"),
                                 alt.Tooltip("Cumulative alpha:Q", format=".1f")],
                    )
                    zero = (
                        alt.Chart(pd.DataFrame({"y": [0]}))
                        .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
                    )
                    show(zero + area)

                    f["Side"] = np.where(f["Alpha"] >= 0, "Gain", "Loss")
                    st.markdown("**Alpha of each trade**")
                    show(
                        alt.Chart(f).mark_bar().encode(
                            x=alt.X("Trade #:O", axis=None),
                            y=alt.Y("Alpha:Q", title="Alpha %"),
                            color=alt.Color(
                                "Side:N", legend=None,
                                scale=alt.Scale(domain=["Gain", "Loss"], range=[GREEN, RED]),
                            ),
                            tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                     alt.Tooltip("Alpha:Q", format="+.1f")],
                        ).properties(height=180)
                    )

                with t_d:
                    tbl = sm.set_index("Horizon")[["Stock", "Index", "Alpha", "Beat %", "Trades"]]
                    tbl = tbl.rename(
                        columns={
                            "Stock": "Avg stock return",
                            "Index": f"Avg {bchoice} return",
                            "Alpha": "Alpha (avg)",
                            "Beat %": "Trades beating index",
                        }
                    ).T
                    st.dataframe(
                        tbl.style.format(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
                        width="stretch",
                    )
                    with st.expander(f"All {h}-day trades"):
                        st.dataframe(
                            f[["date", "symbol", "Stock", "Index", "Alpha"]]
                            .assign(date=f["date"].dt.date)
                            .style.map(color, subset=["Alpha"])
                            .format({"Stock": "{:.2f}%", "Index": "{:.2f}%", "Alpha": "{:+.2f}%"}),
                            width="stretch", hide_index=True, height=300,
                        )

# ------------------------------------------------------------------ view: Metrics
elif view == "Metrics":
    header(
        "🧮 Metrics",
        "Expectancy, risk and the best/worst trades for a chosen horizon and exit rule.",
    )
    n, sc = pick_rule("m")
    t = trade_table(n, sc)
    if t.empty:
        st.warning("No trades with data for this horizon yet.")
        st.stop()
    m = metrics(t["ret"])

    with st.container(border=True):
        st.markdown("**Returns**")
        r1 = st.columns(4)
        r1[0].metric("Expectancy / trade", fmt_pct(m["expectancy"], True))
        r1[1].metric("Median return", fmt_pct(m["median"], True))
        r1[2].metric("Avg gain", fmt_pct(m["avg_gain"], True))
        r1[3].metric("Avg loss", fmt_pct(m["avg_loss"], True))
    with st.container(border=True):
        st.markdown("**Quality**")
        r2 = st.columns(4)
        r2[0].metric("Win rate", fmt_pct(m["win"]))
        r2[1].metric("Profit factor", "∞" if np.isinf(m["pf"]) else f"{m['pf']:.2f}")
        r2[2].metric("Max drawdown", fmt_pct(m["max_dd"], True))
        r2[3].metric("Longest losing streak", f"{m['streak']} trades")
    with st.container(border=True):
        st.markdown("**Pain inside the window**")
        r3 = st.columns(4)
        r3[0].metric("Trades counted", m["trades"])
        r3[1].metric("Avg lowest dip", fmt_pct(t["mae"].mean(), True))
        r3[2].metric("Worst dip", fmt_pct(t["mae"].min(), True))
        r3[3].metric("Dipped below -SL", f"{(t['mae'] <= -used_sl).sum()}")

    with st.expander("ℹ️ How these are calculated"):
        st.write(
            "Expectancy = average return per trade · Profit factor = total gains ÷ total losses · "
            "Max drawdown = biggest fall of the running sum of trade returns, in order of signal "
            "date · Dip = lowest Low inside the horizon vs entry (measured without exit rules)."
        )

    cols = ["date", "symbol", "sector", "marketcap", "ret"]
    show_t = t[cols].assign(date=t["date"].dt.date).rename(columns={"ret": "return %"})
    fmt = {"return %": "{:+.2f}%"}
    a, b = st.columns(2)
    a.subheader("🏆 Best 5 trades")
    a.dataframe(
        show_t.nlargest(5, "return %").style.map(color, subset=["return %"]).format(fmt),
        width="stretch", hide_index=True,
    )
    b.subheader("💥 Worst 5 trades")
    b.dataframe(
        show_t.nsmallest(5, "return %").style.map(color, subset=["return %"]).format(fmt),
        width="stretch", hide_index=True,
    )

# ------------------------------------------------------------------ view: Charts
else:
    header(
        "📉 Charts",
        "Distribution, growth, sectors, single-stock candles, robustness and SL × Target grid.",
    )
    n, sc = pick_rule("c")
    t = trade_table(n, sc)
    if t.empty:
        st.warning("No trades with data for this horizon yet.")
        st.stop()
    t["win"] = np.where(t["ret"] >= 0, "Gain", "Loss")
    colour = alt.Scale(domain=["Gain", "Loss"], range=[BLUE, RED])

    tab_dist, tab_sec, tab_stock, tab_rob, tab_grid = st.tabs(
        ["📊 Distribution & growth", "🗺️ Sectors & time", "🕯️ Stock view",
         "🛡️ Robustness", "🎯 SL × Target"]
    )

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            step = st.slider("Bucket size (%)", 2, 10, 5)
            hist = (
                t.assign(bucket=(t["ret"] // step) * step)
                .groupby(["bucket", "win"]).size().reset_index(name="trades")
            )
            st.markdown("**Return distribution**")
            show(
                alt.Chart(hist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("bucket:Q", title="Return bucket (%)", bin=alt.Bin(step=step)),
                    y=alt.Y("trades:Q", title="Trades"),
                    color=alt.Color("win:N", scale=colour, legend=None),
                    tooltip=["bucket", "trades"],
                )
            )

        with c2.container(border=True):
            cum = t["ret"].cumsum().reset_index(drop=True)
            cdf = pd.DataFrame({"trade": range(1, len(cum) + 1), "cum": cum})
            trough_i = int((cum.cummax() - cum).idxmax())
            peak_val = cum.cummax().iloc[trough_i]
            peak_pos = int(cum.iloc[: trough_i + 1].idxmax())
            st.markdown("**Cumulative return** (sum of trade returns, by signal date)")
            line = alt.Chart(cdf).mark_line(color=BLUE, strokeWidth=2).encode(
                x=alt.X("trade:Q", title="Trade #"),
                y=alt.Y("cum:Q", title="Cumulative %"),
                tooltip=["trade", alt.Tooltip("cum:Q", format=".1f")],
            )
            dd = alt.Chart(
                pd.DataFrame({"a": [peak_pos + 1], "b": [trough_i + 1]})
            ).mark_rect(color=RED, opacity=0.15).encode(x="a:Q", x2="b:Q")
            show(dd + line)
            st.caption(f"Red band = max drawdown ({cum.iloc[trough_i] - peak_val:.1f} points).")

    with tab_sec:
        c3, c4 = st.columns(2)
        rows = []
        for h in HORIZONS:
            ec = f"ret_{h}%" if sc is None else f"x_end_{sc}_{h}%"
            if ec in res.columns:
                g = res.groupby("sector")[ec].mean().reset_index()
                g.columns = ["sector", "avg"]
                g["horizon"] = str(h)
                rows.append(g)
        with c3.container(border=True):
            st.markdown("**Average return, sector × horizon**")
            if rows:
                hm = pd.concat(rows)
                base = alt.Chart(hm).encode(
                    x=alt.X("horizon:O", title="Days", sort=[str(h) for h in HORIZONS]),
                    y=alt.Y("sector:N", title=None),
                )
                show(
                    base.mark_rect().encode(
                        color=alt.Color(
                            "avg:Q", scale=alt.Scale(scheme="redblue", domainMid=0), legend=None
                        )
                    )
                    + base.mark_text(fontSize=11).encode(text=alt.Text("avg:Q", format=".1f"))
                )
            if res["sector"].nunique() <= 1:
                st.caption("Signals from page 2 have no sector. Upload a CSV with a Sector "
                           "column to see this split.")

        with c4.container(border=True):
            mon = (
                t.assign(month=t["date"].dt.to_period("M").dt.to_timestamp())
                .groupby("month")["ret"].mean().reset_index()
            )
            mon["win"] = np.where(mon["ret"] >= 0, "Gain", "Loss")
            st.markdown("**Average return by signal month**")
            show(
                alt.Chart(mon).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("month:T", title=None, timeUnit="yearmonth"),
                    y=alt.Y("ret:Q", title="Avg return %"),
                    color=alt.Color("win:N", scale=colour, legend=None),
                    tooltip=[alt.Tooltip("month:T", format="%b %Y"),
                             alt.Tooltip("ret:Q", format=".1f")],
                )
            )

    with tab_stock:
        labels = [f"{r.symbol} · {r.date:%d-%b-%Y} · {r.ret:+.1f}%" for r in t.itertuples()]
        pick = st.selectbox("Trade", labels)
        r = t.iloc[labels.index(pick)]
        df = get_ohlc(r["symbol"], (r["date"] - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
        if df is None:
            st.warning("No price data for this stock.")
        else:
            lo = pd.Timestamp(r["entry_date"]) - pd.Timedelta(days=25)
            hi = pd.Timestamp(r["end"]) + pd.Timedelta(days=7)
            cd = df[(df.index >= lo) & (df.index <= hi)].reset_index()
            cd = cd.rename(columns={cd.columns[0]: "Date"})
            entry = float(r["entry_price"])
            k = st.columns(4)
            k[0].metric("Entry", f"{entry:.2f}")
            k[1].metric("Return", f"{r['ret']:+.2f}%")
            k[2].metric("Lowest dip", fmt_pct(r["mae"], True))
            k[3].metric("Sector", r["sector"])
            ysc = alt.Scale(zero=False)
            b = alt.Chart(cd).encode(
                x=alt.X("Date:T", title=None),
                color=alt.condition(
                    "datum.Close >= datum.Open", alt.value(BLUE), alt.value(RED)
                ),
            )
            wick = b.mark_rule().encode(y=alt.Y("Low:Q", scale=ysc, title="Price"), y2="High:Q")
            body = b.mark_bar(size=7).encode(y=alt.Y("Open:Q", scale=ysc), y2="Close:Q")
            lv = pd.DataFrame(
                {
                    "label": ["Entry", f"Stop-loss {used_sl:g}%", f"Target {used_tg:g}%"],
                    "price": [entry, entry * (1 - used_sl / 100), entry * (1 + used_tg / 100)],
                }
            )
            levels = alt.Chart(lv).mark_rule(strokeDash=[5, 4]).encode(
                y=alt.Y("price:Q", scale=ysc),
                color=alt.Color(
                    "label:N", title=None,
                    scale=alt.Scale(domain=lv["label"].tolist(), range=[GRAY, RED, GREEN]),
                ),
            )
            vline = alt.Chart(pd.DataFrame({"d": [pd.Timestamp(r["entry_date"])]})).mark_rule(
                color=GRAY, opacity=0.4
            ).encode(x="d:T")
            with st.container(border=True):
                show(wick + body + levels + vline)

    with tab_rob:
        st.markdown("**Does it hold up? First half vs second half**")
        half = len(t) // 2
        parts = {
            "First half": t.iloc[:half]["ret"],
            "Second half": t.iloc[half:]["ret"],
            "All": t["ret"],
        }
        rob = {}
        for k_, v in parts.items():
            mm = metrics(v)
            rob[k_] = {
                "Trades": mm["trades"],
                "Win rate": fmt_pct(mm["win"]),
                "Expectancy": fmt_pct(mm["expectancy"], True),
                "Profit factor": "∞" if np.isinf(mm["pf"]) else f"{mm['pf']:.2f}",
                "Avg gain": fmt_pct(mm["avg_gain"], True),
                "Avg loss": fmt_pct(mm["avg_loss"], True),
            }
        st.dataframe(pd.DataFrame(rob).astype(str), width="stretch")
        st.caption(
            "If the second half looks much worse than the first, the strategy may have been "
            "fitted to one market phase."
        )

    with tab_grid:
        st.markdown("**Stop-loss × Target grid**")
        st.caption(
            f"Re-runs every trade for the selected {n}-day horizon with each SL/Target pair "
            "(both rules on). Gap-down opens exit at the open."
        )
        SLS, TGS = [2, 3, 5, 7, 10], [5, 10, 15, 20, 30]
        if st.button("▶ Run grid"):
            wins = []
            bar = st.progress(0.0, text="Preparing trades...")
            recs = res.to_dict("records")
            for k_, rec in enumerate(recs):
                if pd.isna(rec.get("entry_date")):
                    continue
                dfx = get_ohlc(
                    rec["symbol"],
                    (pd.Timestamp(rec["date"]) - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                )
                if dfx is None:
                    continue
                ed = pd.Timestamp(rec["entry_date"])
                ei = dfx.index.get_loc(ed)
                w = get_window(dfx, ei, ed, n, used_mode)
                if w is not None:
                    wins.append((w, float(dfx["Close"].iloc[ei])))
                if k_ % 25 == 0 or k_ == len(recs) - 1:
                    bar.progress((k_ + 1) / len(recs))
            bar.empty()
            g = []
            for sl_v in SLS:
                for tg_v in TGS:
                    rr = pd.Series([simulate(w, e, sl_v, tg_v, True, True)[0] for w, e in wins])
                    mm = metrics(rr)
                    g.append(
                        {"SL %": sl_v, "Target %": tg_v, "Expectancy": mm["expectancy"],
                         "Win rate": mm["win"], "Trades": mm["trades"]}
                    )
            st.session_state["t3_grid"] = (n, pd.DataFrame(g))
        if "t3_grid" in st.session_state:
            gn, gdf = st.session_state["t3_grid"]
            st.write(f"Results for {gn}-day horizon")
            g_tabs = st.tabs(["Expectancy %", "Win rate %"])
            for tab, col, fmt_s in zip(g_tabs, ["Expectancy", "Win rate"], [".1f", ".0f"]):
                base = alt.Chart(gdf).encode(
                    x=alt.X("Target %:O"), y=alt.Y("SL %:O", sort="descending")
                )
                show(
                    base.mark_rect().encode(
                        color=alt.Color(
                            f"{col}:Q", legend=None,
                            scale=alt.Scale(
                                scheme="redblue", domainMid=0 if col == "Expectancy" else 50
                            ),
                        )
                    )
                    + base.mark_text(fontSize=12).encode(text=alt.Text(f"{col}:Q", format=fmt_s)),
                    tab,
                )
