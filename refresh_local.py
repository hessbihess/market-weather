"""Refresh Market Weather with CURRENT data — run this on your own computer.

Usage:
    pip install -r requirements.txt
    python refresh_local.py            # full S&P 500, ~2-3 min download
    python refresh_local.py --quick    # just the 8 featured stocks + SPY

Output: market_weather.html in this folder, with data through the last
trading day. Open it in any browser / host it anywhere.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

import site_gen

YEARS = 6  # history depth: enough for vol/trend percentiles to be meaningful


def get_tickers(quick: bool):
    if quick:
        return list(site_gen.TICKERS.keys()) + ["SPY"]
    try:
        os.makedirs("data", exist_ok=True)
        df = pd.read_csv(
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv")
        df.to_csv("data/constituents.csv", index=False)  # names for the search box
        return df["Symbol"].str.replace(".", "-", regex=False).tolist()
    except Exception as e:
        print("Could not fetch constituents list:", e)
        return list(site_gen.TICKERS.keys()) + ["SPY"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="featured stocks only")
    args = ap.parse_args()

    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Please run: pip install yfinance")

    tickers = get_tickers(args.quick)
    print(f"Downloading {len(tickers)} tickers ({YEARS}y daily)...")
    start = (pd.Timestamp.today() - pd.DateOffset(years=YEARS)).strftime("%Y-%m-%d")
    data = yf.download(tickers, start=start, auto_adjust=True, progress=True)
    px = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]

    # retry tickers that failed (e.g. Windows 'database is locked' cache hiccup)
    missing = [t for t in tickers if t not in px.columns or px[t].isna().all()]
    if missing:
        print(f"Retrying {len(missing)} failed tickers...")
        import time
        time.sleep(2)
        d2 = yf.download(missing, start=start, auto_adjust=True,
                         progress=False, threads=False)
        p2 = d2["Close"] if isinstance(d2.columns, pd.MultiIndex) else \
            d2[["Close"]].rename(columns={"Close": missing[0]})
        for t in p2.columns:
            if p2[t].notna().any():
                px[t] = p2[t]

    px = px.dropna(axis=1, how="all")
    print(f"Got {px.shape[1]} tickers, {px.shape[0]} days, through {px.index[-1].date()}")

    note = f"Live data via Yahoo Finance, {YEARS}-year daily history."
    # require ~3 years of history so percentile-based signals are meaningful
    site_gen.generate(px, note, min_days=750)
    site_gen.render_site(out_html="market_weather.html")
    print("\nDone → open market_weather.html")


if __name__ == "__main__":
    main()
