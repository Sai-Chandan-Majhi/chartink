import datetime as dt
import itertools
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from pygrowwapi.client import GrowwClient

st.set_page_config(page_title="Historical Signals - RSI 52 + PSAR", layout="wide")
st.title("🕰️ Historical Signals – RSI 52 Cross + PSAR")

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://www.nseindia.com/",
    "Accept": "text/csv,*/*",
}
NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]
LOCAL_LIST = Path("EQUITY_L.csv")
CACHE_FILE = Path("groww_price_cache.pkl")
WEEK_MODE = "full week"  # set from the UI below
HIST_PERIOD = "2year"    # set from the UI below

CHARTINK_CLAUSE = (
    "( {cash} ( ( {cash} ( daily close >= ( weekly high - weekly low ) * 0.09 + weekly low "
    "and daily close < ( weekly high - weekly low ) * 0.146 + weekly low "
    "and daily rsi( 14 ) > 52 and 1 day ago rsi( 14 ) <= 52 "
    "and daily close > daily parabolic sar( 0.02 , 0.02 , 0.25 ) ) ) "
    "and ( {cash} ( daily close > 0 and daily volume > 0 ) ) "
    "and ( {166311} not( daily close > 0 ) ) "
    "and ( {167068} not( daily close > 0 ) ) "
    "and ( {45603} not( daily close > 0 ) ) ) )"
)


def split_symbols(text):
    seen = set()
    out = []
    for s in re.split(r"[\s,;]+", text.upper()):
        s = s.strip().removesuffix(".NS")
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------- Universe ----------------
def _parse_equity_csv(text_or_file):
    df = pd.read_csv(text_or_file)
    df.columns = [c.strip().upper() for c in df.columns]
    sym_col = next(c for c in df.columns if c in ("SYMBOL", "TICKER", "NSECODE"))
    name_col = "NAME OF COMPANY" if "NAME OF COMPANY" in df.columns else sym_col
    out = pd.DataFrame(
        {
            "Name": df[name_col].astype(str).str.strip(),
            "Symbol": df[sym_col].astype(str).str.strip().str.upper(),
        }
    )
    return out.drop_duplicates("Symbol").reset_index(drop=True)


@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_all():
    if LOCAL_LIST.exists():
        return _parse_equity_csv(LOCAL_LIST)
    last_err = None
    for url in NSE_URLS:
        try:
            r = requests.get(url, headers=UA, timeout=25)
            r.raise_for_status()
            return _parse_equity_csv(StringIO(r.text))
        except Exception as e:
            last_err = e
    raise RuntimeError(last_err)


# ---------------- Indicators ----------------
def rsi_wilder(close, n=14):
    """Wilder RSI seeded with a simple average."""
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    size = len(close)
    ag = np.full(size, np.nan)
    al = np.full(size, np.nan)
    if size > n:
        ag[n] = gain[1:n + 1].mean()
        al[n] = loss[1:n + 1].mean()
        for i in range(n + 1, size):
            ag[i] = (ag[i - 1] * (n - 1) + gain[i]) / n
            al[i] = (al[i - 1] * (n - 1) + loss[i]) / n
    rs = np.divide(ag, al, out=np.full(size, np.nan), where=al != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[(al == 0) & (ag > 0)] = 100.0
    return pd.Series(out, index=close.index)


def rsi_ewm(close, n=14):
    """Wilder RSI via exponential smoothing (no SMA seed)."""
    d = close.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def psar_mode(high, low, close, always_bull=False,
              af_start=0.02, af_step=0.02, af_max=0.25):
    h = high.values
    l = low.values
    c = close.values
    n = len(h)
    sar = np.zeros(n)
    if always_bull:
        bull = True
    else:
        bull = bool(c[1] >= c[0]) if n > 1 else True
    af = af_start
    ep = h[0] if bull else l[0]
    sar[0] = l[0] if bull else h[0]
    for i in range(1, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if bull:
            s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s:
                bull = False
                s = ep
                ep = l[i]
                af = af_start
            elif h[i] > ep:
                ep = h[i]
                af = min(af + af_step, af_max)
        else:
            s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s:
                bull = True
                s = ep
                ep = h[i]
                af = af_start
            elif l[i] < ep:
                ep = l[i]
                af = min(af + af_step, af_max)
        sar[i] = s
    return pd.Series(sar, index=high.index)


def psar(high, low, close):
    return psar_mode(high, low, close, always_bull=False)


def scan_parts(d):
    wk = d.index.to_period("W")
    if WEEK_MODE == "full week":
        wh = d.groupby(wk)["High"].transform("max")
        wl = d.groupby(wk)["Low"].transform("min")
    else:
        wh = d.groupby(wk)["High"].cummax()
        wl = d.groupby(wk)["Low"].cummin()
    r = rsi_wilder(d["Close"], 14)
    p = psar(d["High"], d["Low"], d["Close"])
    lower = (wh - wl) * 0.09 + wl
    upper = (wh - wl) * 0.146 + wl
    band_ok = (d["Close"] >= lower) & (d["Close"] < upper)
    rsi_x = (r > 52) & (r.shift(1) <= 52)
    psar_ok = d["Close"] > p
    out = pd.DataFrame(
        {
            "Close": d["Close"],
            "WkHigh": wh,
            "WkLow": wl,
            "Band %": (d["Close"] - wl) / (wh - wl) * 100,
            "RSI": r,
            "PrevRSI": r.shift(1),
            "PSAR": p,
            "BandOK": band_ok,
            "RSIcross": rsi_x,
            "PSARok": psar_ok,
        }
    )
    out["Signal"] = band_ok & rsi_x & psar_ok & (d["Volume"] > 0)
    return out


# ---------------- Calibration helpers ----------------
W_NAMES = ["week-to-date", "full week", "previous week"]
R_NAMES = ["RSI Wilder-SMA seed", "RSI EWM"]
P_NAMES = ["PSAR start by trend", "PSAR start up"]


def weekly_ranges(d):
    wk = d.index.to_period("W")
    wtd = (d.groupby(wk)["High"].cummax(), d.groupby(wk)["Low"].cummin())
    full = (
        d.groupby(wk)["High"].transform("max"),
        d.groupby(wk)["Low"].transform("min"),
    )
    wmax = d["High"].groupby(wk).max()
    wmin = d["Low"].groupby(wk).min()
    prev = (
        pd.Series(wmax.shift(1).reindex(wk).values, index=d.index),
        pd.Series(wmin.shift(1).reindex(wk).values, index=d.index),
    )
    return {W_NAMES[0]: wtd, W_NAMES[1]: full, W_NAMES[2]: prev}


def variant_signals(d):
    c = d["Close"]
    rs = {R_NAMES[0]: rsi_wilder(c), R_NAMES[1]: rsi_ewm(c)}
    ps = {
        P_NAMES[0]: psar_mode(d["High"], d["Low"], c, False),
        P_NAMES[1]: psar_mode(d["High"], d["Low"], c, True),
    }
    out = {}
    for wname, (wh, wl) in weekly_ranges(d).items():
        lower = (wh - wl) * 0.09 + wl
        upper = (wh - wl) * 0.146 + wl
        band = (c >= lower) & (c < upper)
        for rname, r in rs.items():
            cross = (r > 52) & (r.shift(1) <= 52)
            for pname, p in ps.items():
                sig = band & cross & (c > p) & (d["Volume"] > 0)
                out[(wname, rname, pname)] = sig.fillna(False)
    return out


# ---------------- Price data from Groww (daily disk cache) ----------------
_tls = threading.local()


def _client():
    if not hasattr(_tls, "c"):
        _tls.c = GrowwClient()
    return _tls.c


def fetch_history(sym):
    for attempt in range(3):
        try:
            candles = _client().history_price(sym, HIST_PERIOD, "1day")
            if not candles:
                return sym, None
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
            d = d.dropna(subset=["Close"])
            if len(d) >= 20:
                return sym, d
            return sym, None
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return sym, None


def load_history(symbols, retry_failed=False, workers=4):
    cache_file = Path(f"groww_price_cache_{HIST_PERIOD}.pkl")
    today = dt.date.today().isoformat()
    cache = {"date": today, "data": {}, "failed": set()}
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                c = pickle.load(f)
            if c.get("date") == today:
                cache = c
        except Exception:
            pass
    if retry_failed:
        cache["failed"] = set()

    todo = [
        s for s in symbols
        if s not in cache["data"] and s not in cache["failed"]
    ]
    if todo:
        bar = st.progress(0.0, text=f"Downloading 0/{len(todo)}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_history, s) for s in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                s, d = fut.result()
                if d is None:
                    cache["failed"].add(s)
                else:
                    cache["data"][s] = d
                if i % 20 == 0 or i == len(todo):
                    bar.progress(i / len(todo), text=f"Downloading {i}/{len(todo)}")
                if i % 300 == 0:
                    with open(cache_file, "wb") as f:
                        pickle.dump(cache, f)
        bar.empty()
        with open(cache_file, "wb") as f:
            pickle.dump(cache, f)

    ok = {s: cache["data"][s] for s in symbols if s in cache["data"]}
    return ok, len(symbols) - len(ok)


def trim_today(d, include_today):
    if not include_today and len(d) and d.index[-1].date() == dt.date.today():
        return d.iloc[:-1]
    return d


# ---------------- Chartink backtest (experimental) ----------------
def fetch_chartink_backtest():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    resp = s.get("https://chartink.com/backtest", timeout=20)
    html = resp.text
    m = (
        re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
        or re.search(r'content="([^"]+)"\s+name="csrf-token"', html)
    )
    if not m:
        raise RuntimeError(
            f"No CSRF token found (HTTP {resp.status_code}, final URL {resp.url}). "
            "Chartink probably requires login for backtests or blocked the request."
        )
    token = m.group(1)
    r = s.post(
        "https://chartink.com/backtest/process",
        data={"scan_clause": CHARTINK_CLAUSE},
        headers={
            "X-CSRF-TOKEN": token,
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://chartink.com/backtest",
        },
        timeout=60,
    )
    r.raise_for_status()
    res = r.json()
    meta = res.get("metaData", [{}])
    if isinstance(meta, list):
        meta = meta[0] if meta else {}
    if not isinstance(meta, dict):
        meta = {}
    times = meta.get("tradeTimes", [])
    lists = res.get("aggregatedStockList", [])
    rows = []
    for ts, stocks in zip(times, lists):
        unit = "ms" if ts > 1e11 else "s"
        date = pd.to_datetime(ts, unit=unit).date()
        if stocks and isinstance(stocks[0], dict):
            syms = [x.get("nsecode") or x.get("symbol") for x in stocks]
        else:
            syms = stocks[0::3]
        for x in syms:
            if x:
                rows.append({"Date": date, "Symbol": x})
    return pd.DataFrame(rows, columns=["Date", "Symbol"]), list(res.keys())


# ---------------- UI: controls ----------------
c1, c2, c3, c4 = st.columns(4)
months = c1.number_input("Months back", 1, 60, 9)
include_today = c2.checkbox(
    "Include today's candle", value=True,
    help="During market hours today's candle is incomplete.",
)
compare_ci = c3.checkbox("Compare with Chartink (experimental)", value=False)
retry_failed = c4.checkbox("Retry failed downloads", value=False)

d1, d2 = st.columns(2)
limit_n = d1.number_input("Test mode: only first N symbols (0 = all)", 0, 5000, 0)
workers = d2.slider(
    "Parallel downloads", 1, 8, 4,
    help="Lower this if Groww starts rejecting requests.",
)

WEEK_MODE = st.selectbox(
    "Weekly high/low definition",
    ["full week", "week-to-date"],
    index=0,
    help="'full week' matched Chartink's historical results in calibration "
    "(93% recall). It uses the whole week's range, including days after the "
    "signal day, so it cannot be traded in real time. 'week-to-date' is what "
    "you would actually see on that day.",
)

HIST_PERIOD = st.selectbox(
    "Price history to download",
    ["2year", "5year"],
    index=0,
    help="Choose 5year to scan up to ~4.5 years back (the first part is "
    "needed as warm-up for RSI and PSAR). Each choice has its own daily "
    "cache, so the first run after switching downloads everything again.",
)

f1, f2 = st.columns(2)
use_from = f1.checkbox(
    "Use a start date instead of 'Months back'", value=False,
    help="Handy to match the exact window of your Chartink list.",
)
from_date = f2.date_input(
    "Start date", value=dt.date.today() - dt.timedelta(days=240),
    disabled=not use_from,
)

try:
    uni = load_nse_all()
except Exception as e:
    st.error(
        f"Could not download the NSE stock list ({e}).\n\n"
        "Download EQUITY_L.csv from NSE (Market Data > Securities available "
        "for trading) and either save it next to this app as EQUITY_L.csv, "
        "or upload it below."
    )
    up = st.file_uploader("Upload EQUITY_L.csv", type=["csv"])
    if up is None:
        st.stop()
    uni = _parse_equity_csv(up)

with st.expander("➕ Add extra symbols (ETFs, anything missing from the NSE list)"):
    extra_txt = st.text_area(
        "Symbols separated by space, comma or new line", "ENIFTY SECLEDBETA"
    )
    existing = set(uni["Symbol"])
    extras = [s for s in split_symbols(extra_txt) if s not in existing]
    if extras:
        extra_df = pd.DataFrame({"Name": extras, "Symbol": extras})
        uni = pd.concat([uni, extra_df], ignore_index=True)

full_uni_syms = set(uni["Symbol"])
if limit_n:
    uni = uni.head(int(limit_n))

st.caption(
    f"Scan: **RSI 52 Cross + PSAR** ({WEEK_MODE}) | Data: Groww | "
    f"Universe: {len(uni)} NSE symbols (all series)"
)
run = st.button("▶️ Run historical scan", type="primary")

if use_from:
    cutoff = pd.Timestamp(from_date)
else:
    cutoff = pd.Timestamp(dt.date.today()) - pd.DateOffset(months=months)
names = dict(zip(uni["Symbol"], uni["Name"]))

# ---------------- Run scan ----------------
if run:
    hist, failed = load_history(tuple(uni["Symbol"]), retry_failed, workers)
    st.caption(
        f"Price data ready for {len(hist)} stocks; "
        f"{failed} failed or have too little history."
    )

    first_dates = [d.index[0] for d in hist.values()]
    if first_dates:
        typical_start = pd.Series(first_dates).median()
        if cutoff < typical_start + pd.Timedelta(days=120):
            st.warning(
                f"Your window starts close to the start of the downloaded "
                f"history ({typical_start.date()}). Signals in the first "
                f"months can be unreliable because RSI and PSAR have little "
                f"warm-up. Choose '5year' history or a later start date."
            )

    rows = []
    for sym, d in hist.items():
        try:
            d = trim_today(d, include_today)
            sig = scan_parts(d)["Signal"].fillna(False)
            sig = sig[sig & (sig.index >= cutoff)]
            cmp_ = d["Close"].iloc[-1]
            for date in sig.index:
                px = d.loc[date, "Close"]
                rows.append(
                    {
                        "Date": date.date(),
                        "Symbol": sym,
                        "Name": names.get(sym, sym),
                        "Ticker": f"{sym}.NS",
                        "Signal Price": round(px, 2),
                        "Current Price": round(cmp_, 2),
                        "Change Since Signal %": round((cmp_ - px) / px * 100, 2),
                    }
                )
        except Exception:
            continue

    if not rows:
        st.warning("No signals found in this period. Use 'Check my list' below to see why.")
    else:
        out = pd.DataFrame(rows).sort_values("Date", ascending=False)
        out = out.reset_index(drop=True)
        st.session_state["scan_signals"] = out.copy()  # used by page 3

        m1, m2, m3 = st.columns(3)
        m1.metric("Total signals", len(out))
        m2.metric("Unique stocks", out["Symbol"].nunique())
        avg_chg = out["Change Since Signal %"].mean()
        m3.metric("Avg change since signal", f"{avg_chg:.2f}%")

        month_key = pd.to_datetime(out["Date"]).dt.to_period("M").astype(str)
        st.caption("Signals per month")
        st.bar_chart(out.groupby(month_key).size())

        q = st.text_input("Search name / ticker")
        show = out
        if q:
            mask = out["Name"].str.contains(q, case=False) | out["Ticker"].str.contains(
                q, case=False
            )
            show = out[mask]

        st.dataframe(
            show.drop(columns=["Symbol"]),
            width="stretch",
            hide_index=True,
            column_config={
                "Change Since Signal %": st.column_config.NumberColumn(format="%.2f%%")
            },
        )
        st.download_button(
            "⬇️ Download CSV", show.to_csv(index=False), "historical_signals.csv"
        )

        if compare_ci:
            st.subheader("Chartink comparison")
            try:
                ci, keys = fetch_chartink_backtest()
                if ci.empty:
                    st.warning(f"Chartink returned no rows. Response keys: {keys}")
                else:
                    lo = ci["Date"].min()
                    hi = ci["Date"].max()
                    in_range = (out["Date"] >= lo) & (out["Date"] <= hi)
                    mine = out[in_range][["Date", "Symbol"]]
                    a = set(map(tuple, mine.values))
                    b = set(map(tuple, ci[["Date", "Symbol"]].drop_duplicates().values))
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Matched", len(a & b))
                    k2.metric("Only in our scan", len(a - b))
                    k3.metric("Only in Chartink", len(b - a))
                    t1, t2 = st.tabs(["Only in our scan", "Only in Chartink"])
                    t1.dataframe(
                        pd.DataFrame(sorted(a - b), columns=["Date", "Symbol"]),
                        hide_index=True,
                        width="stretch",
                    )
                    t2.dataframe(
                        pd.DataFrame(sorted(b - a), columns=["Date", "Symbol"]),
                        hide_index=True,
                        width="stretch",
                    )
            except Exception as e:
                st.warning(
                    f"Chartink comparison failed: {e}. The rest of the page is unaffected."
                )
else:
    st.info(
        "Tip: use test mode (e.g. 50 symbols) for a quick first run, "
        "then set it back to 0 for everything."
    )

# ---------------- Check my list ----------------
st.divider()
st.subheader("🧪 Check my list – why is a stock missing?")
st.caption(
    "Paste the symbols Chartink gave you. For each one this shows whether the "
    "stock is in the universe, whether Groww has data, and how many days each "
    "condition passed in the period."
)
mylist = st.text_area("Symbols (space, comma or new line separated)", height=120, key="mylist")
if st.button("Diagnose my list"):
    syms = split_symbols(mylist)
    if not syms:
        st.warning("Paste some symbols first.")
    else:
        hist_d, _ = load_history(tuple(syms), True, workers)
        rows = []
        for s in syms:
            row = {"Symbol": s}
            row["In NSE list"] = "✅" if s in full_uni_syms else "❌ not in list"
            if s not in hist_d:
                row["Groww data"] = "❌ none / too short"
                row["Signals"] = None
                row["Signal dates"] = ""
                row["Band days"] = None
                row["RSI-cross days"] = None
                row["PSAR days"] = None
                row["Band+RSI days"] = None
            else:
                dd = trim_today(hist_d[s], include_today)
                p = scan_parts(dd)
                w = p[p.index >= cutoff]
                dates = [x.strftime("%Y-%m-%d") for x in w[w["Signal"]].index]
                row["Groww data"] = f"✅ {len(dd)} bars"
                row["Signals"] = len(dates)
                row["Signal dates"] = ", ".join(dates)
                row["Band days"] = int(w["BandOK"].sum())
                row["RSI-cross days"] = int(w["RSIcross"].sum())
                row["PSAR days"] = int(w["PSARok"].sum())
                row["Band+RSI days"] = int((w["BandOK"] & w["RSIcross"]).sum())
            rows.append(row)
        diag = pd.DataFrame(rows)
        n_ok = int((diag["Signals"].fillna(0) > 0).sum())
        n_nodata = int(diag["Groww data"].str.startswith("❌").sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("Stocks checked", len(diag))
        k2.metric("Found by our scan", n_ok)
        k3.metric("No Groww data", n_nodata)
        st.dataframe(diag, hide_index=True, width="stretch")

# ---------------- Debug checker ----------------
with st.expander("🔍 Debug checker – inspect one stock day by day"):
    dsym = st.text_input("NSE symbol (e.g. IDEA, CDSL, ABB)").strip().upper()
    ndays = st.slider("Last N trading days", 10, 250, 40)
    if dsym:
        _, d = fetch_history(dsym)
        if d is None:
            st.error("No price data from Groww for this symbol.")
        else:
            view = scan_parts(trim_today(d, include_today)).round(2)
            st.dataframe(
                view.tail(ndays).sort_index(ascending=False), width="stretch"
            )

# ---------------- Calibration ----------------
st.divider()
st.subheader("🎯 Calibrate – which logic variant matches Chartink?")
st.caption(
    "Set test mode to 0 and run the historical scan once first, so prices for "
    "the whole market are cached. Paste the REAL Chartink symbols below. "
    "'Months back' should match the period they came from."
)
real_txt = st.text_area("REAL Chartink symbols (one per line)", height=150, key="real_list")
if st.button("Run calibration"):
    real = set(split_symbols(real_txt))
    if not real:
        st.warning("Paste the real symbols first.")
    else:
        with st.spinner("Testing 12 logic variants on every stock (uses cached prices)..."):
            hist_c, _ = load_history(tuple(uni["Symbol"]), False, workers)
            found = {}
            counts = {}
            for sym, d in hist_c.items():
                d = trim_today(d, include_today)
                try:
                    vs = variant_signals(d)
                except Exception:
                    continue
                for k, s in vs.items():
                    n = int(s[s.index >= cutoff].sum())
                    if n:
                        found.setdefault(k, set()).add(sym)
                        counts[k] = counts.get(k, 0) + n

        real_data = real & set(hist_c)
        missing_data = ", ".join(sorted(real - set(hist_c))) or "none"
        st.caption(
            f"Real symbols: {len(real)} | with Groww data: {len(real_data)} | "
            f"without data: {missing_data}"
        )
        rows = []
        for k in itertools.product(W_NAMES, R_NAMES, P_NAMES):
            S = found.get(k, set())
            hit = S & real_data
            rec = len(hit) / len(real_data) if real_data else 0
            prec = len(hit) / len(S) if S else 0
            f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0
            rows.append(
                {
                    "Weekly range": k[0],
                    "RSI": k[1],
                    "PSAR": k[2],
                    "Our unique stocks": len(S),
                    "Total signals": counts.get(k, 0),
                    "Matched real": len(hit),
                    "Recall %": round(rec * 100, 1),
                    "Precision %": round(prec * 100, 1),
                    "F1": round(f1, 3),
                }
            )
        res = pd.DataFrame(rows).sort_values("F1", ascending=False)
        res = res.reset_index(drop=True)
        st.dataframe(res, hide_index=True, width="stretch")

        best = (res.loc[0, "Weekly range"], res.loc[0, "RSI"], res.loc[0, "PSAR"])
        S = found.get(best, set())
        st.success(f"Best variant: {best[0]} + {best[1]} + {best[2]}")
        e1, e2 = st.columns(2)
        e1.text_area(
            "Real symbols MISSED by best variant",
            "\n".join(sorted(real_data - S)),
            height=200,
        )
        e2.text_area(
            "Extra symbols in ours (not in real list)",
            "\n".join(sorted(S - real)),
            height=200,
        )
