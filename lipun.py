import re
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Chartink Scan", layout="wide")

# ---------------- Scans ----------------
SCANS = {
    "RSI 52 Cross + PSAR": (
        "( {cash} ( ( {cash} ( daily close >= ( weekly high - weekly low ) * 0.09 + weekly low "
        "and daily close < ( weekly high - weekly low ) * 0.146 + weekly low "
        "and daily rsi( 14 ) > 52 and 1 day ago rsi( 14 ) <= 52 "
        "and daily close > daily parabolic sar( 0.02 , 0.02 , 0.25 ) ) ) "
        "and ( {cash} ( daily close > 0 and daily volume > 0 ) ) "
        "and ( {166311} not( daily close > 0 ) ) "
        "and ( {167068} not( daily close > 0 ) ) "
        "and ( {45603} not( daily close > 0 ) ) ) )"
    ),
    "Near 200-day High": (
        "( {cash} ( daily close * 1.1 > daily max( 200 , daily high ) "
        "and daily max( 30 , daily high ) <= 30 days ago max( 200 , daily high ) "
        "and daily volume > daily sma( volume,50 ) "
        "and daily close > 200 and daily close < 2000 ) )"
    ),
}


# ---------------- Chartink ----------------
@st.cache_data(ttl=300, show_spinner=False)
def run_chartink(scan_clause: str) -> pd.DataFrame:
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    html = s.get("https://chartink.com/screener/", timeout=20).text
    token = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)
    r = s.post(
        "https://chartink.com/screener/process",
        data={"scan_clause": scan_clause},
        headers={"X-CSRF-TOKEN": token, "Referer": "https://chartink.com/screener/"},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json().get("data", [])
    return pd.DataFrame(data)


# ---------------- yfinance enrichment ----------------
def cap_name(mcap_inr):
    if not mcap_inr:
        return "NA"
    cr = mcap_inr / 1e7  # rupees -> crore
    if cr >= 20000:
        return "Large Cap"
    if cr >= 5000:
        return "Mid Cap"
    return "Small Cap"


def get_info(sym):
    try:
        info = yf.Ticker(f"{sym}.NS").info
        return sym, info.get("sector", "NA"), cap_name(info.get("marketCap"))
    except Exception:
        return sym, "NA", "NA"


@st.cache_data(ttl=3600, show_spinner=False)
def get_meta(symbols: tuple) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(get_info, symbols))
    return pd.DataFrame(rows, columns=["Symbol", "Sector", "Marketcapname"])


def _fetch_one(sym):
    try:
        d = yf.Ticker(f"{sym}.NS").history(period="10d", interval="1d", auto_adjust=False)
        d = d.dropna(subset=["Close"])
        last, prev = d.iloc[-1], d.iloc[-2]
        return {
            "Symbol": sym,
            "Date": d.index[-1].date(),
            "Open": last["Open"],
            "High": last["High"],
            "Low": last["Low"],
            "Close": last["Close"],
            "Prev Close": prev["Close"],
        }
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_ohlc(symbols: tuple) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = [r for r in ex.map(_fetch_one, symbols) if r]
    cols = ["Symbol", "Date", "Open", "High", "Low", "Close", "Prev Close"]
    return pd.DataFrame(rows, columns=cols)


# ---------------- UI ----------------
st.title("📈 Chartink Scan Results")

top1, top2 = st.columns([3, 1])
scan_name = top1.selectbox("Select scan", list(SCANS.keys()))
if top2.button("🔄 Refresh", use_container_width=True):
    st.cache_data.clear()

try:
    with st.spinner("Running scan on Chartink..."):
        scan = run_chartink(SCANS[scan_name])
except Exception as e:
    st.error(f"Chartink request failed: {e}")
    st.stop()

if scan.empty or "nsecode" not in scan.columns:
    st.warning("No stocks match the scan right now.")
    st.stop()

symbols = tuple(scan["nsecode"].tolist())

with st.spinner(f"Fetching data for {len(symbols)} stocks..."):
    ohlc = get_ohlc(symbols)
    meta = get_meta(symbols)

if ohlc.empty:
    st.error("Could not fetch price data from Yahoo Finance. "
             "Check your internet connection or try again in a minute.")
    st.dataframe(scan)  # still show what Chartink returned
    st.stop()

df = (
    scan.rename(columns={"nsecode": "Symbol"})[["Symbol"]]
    .merge(ohlc, on="Symbol", how="left")
    .merge(meta, on="Symbol", how="left")
)
df["Change %"] = ((df["Close"] - df["Prev Close"]) / df["Prev Close"] * 100).round(2)
df = df[["Date", "Symbol", "Marketcapname", "Sector",
         "Close", "Open", "High", "Low", "Prev Close", "Change %"]]
df = df.rename(columns={"Close": "Current Price"}).round(2)

c1, c2 = st.columns(2)
c1.metric("Stocks found", len(df))
c2.metric("As of", dt.datetime.now().strftime("%d %b %Y %H:%M"))

f1, f2 = st.columns(2)
caps = f1.multiselect("Market cap", sorted(df["Marketcapname"].dropna().unique()))
secs = f2.multiselect("Sector", sorted(df["Sector"].dropna().unique()))
if caps:
    df = df[df["Marketcapname"].isin(caps)]
if secs:
    df = df[df["Sector"].isin(secs)]

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True,
    column_config={"Change %": st.column_config.NumberColumn(format="%.2f%%")},
)
st.download_button("⬇️ Download CSV", df.to_csv(index=False), "scan_results.csv")