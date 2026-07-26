"""Generate plain-language dashboard data JSON from the DSP engine."""
import json
import numpy as np
import pandas as pd

from dsp import kalman_trend, kalman_forecast


def load_close(path="data/all_stocks_5yr.csv"):
    """Offline demo dataset (2013-2018)."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.pivot(index="date", columns="Name", values="close").sort_index()

TICKERS = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon",
    "JPM": "JPMorgan", "JNJ": "Johnson & Johnson", "XOM": "Exxon", "CAT": "Caterpillar",
}
SPARK_DAYS = 120
FC_DAYS = 21


def analyze(series: pd.Series, name: str):
    s = series.dropna()
    logp = np.log(s.to_numpy(dtype=float))
    lvl, slp, _ = kalman_trend(logp)
    trend_ann = float(slp[-1] * 252)

    ret = np.diff(logp)
    vol21 = pd.Series(ret).rolling(21).std() * np.sqrt(252)
    vol_now = float(vol21.iloc[-1])
    vol_pct = float((vol21.dropna() <= vol_now).mean() * 100)

    ma20 = s.rolling(20).mean()
    z = float(((s - ma20) / s.rolling(20).std()).iloc[-1])

    mean, std = kalman_forecast(logp, FC_DAYS)
    last = float(s.iloc[-1])
    fc_mid = float(np.exp(mean[-1]) / last - 1) * 100
    fc_lo = float(np.exp(mean[-1] - 1.96 * std[-1]) / last - 1) * 100
    fc_hi = float(np.exp(mean[-1] + 1.96 * std[-1]) / last - 1) * 100

    # categories
    trend = "rising" if trend_ann > 0.05 else ("falling" if trend_ann < -0.05 else "flat")
    turb = "calm" if vol_pct < 33 else ("stormy" if vol_pct > 67 else "normal")
    extreme = "overheated" if z > 2 else ("oversold" if z < -2 else "none")

    if extreme == "oversold":
        lean, lean_kind = "Bounce watch", "watch"
    elif trend == "rising" and extreme != "overheated":
        lean, lean_kind = "Lean positive", "good"
    elif trend == "falling":
        lean, lean_kind = "Lean cautious", "bad"
    else:
        lean, lean_kind = "Neutral", "neutral"

    phrases = {
        "rising": "prices have been climbing",
        "falling": "prices have been slipping",
        "flat": "prices are moving sideways",
    }
    turb_p = {
        "calm": "the ride is smoother than usual",
        "normal": "day-to-day swings are about average",
        "stormy": "day-to-day swings are bigger than usual",
    }
    summary = f"{phrases[trend].capitalize()}, and {turb_p[turb]}."
    if extreme == "oversold":
        summary += " The recent drop is unusually sharp — historically prices often bounced back within two weeks, though not always."
    elif extreme == "overheated":
        summary += " The recent run-up is unusually sharp — a pause or pullback would be normal."

    spark = s.iloc[-SPARK_DAYS:]
    fc_path_mid = (np.exp(mean) / last - 1) * 100
    fc_path_lo = (np.exp(mean - 1.96 * std) / last - 1) * 100
    fc_path_hi = (np.exp(mean + 1.96 * std) / last - 1) * 100

    return {
        "symbol": name,
        "trend": trend, "trend_ann_pct": round(trend_ann * 100, 1),
        "turbulence": turb, "vol_pct": round(vol_pct),
        "vol_ann_pct": round(vol_now * 100, 1),
        "extreme": extreme, "z": round(z, 2),
        "lean": lean, "lean_kind": lean_kind,
        "summary": summary,
        "last_price": round(last, 2),
        "fc_mid": round(fc_mid, 1), "fc_lo": round(fc_lo, 1), "fc_hi": round(fc_hi, 1),
        "spark_dates": [d.strftime("%Y-%m-%d") for d in spark.index],
        "spark": [round(float(v), 2) for v in spark],
        "fc_path": {
            "mid": [round(float(v), 2) for v in fc_path_mid],
            "lo": [round(float(v), 2) for v in fc_path_lo],
            "hi": [round(float(v), 2) for v in fc_path_hi],
        },
    }


def load_names():
    try:
        df = pd.read_csv("data/constituents.csv")
        return dict(zip(df["Symbol"], df["Security"]))
    except Exception:
        return {}


def generate(pxu: pd.DataFrame, data_note: str, min_days=1200):
    """Build dashboard_data.json from a date x ticker close-price frame."""
    good = pxu.columns[pxu.notna().sum() > min_days]
    pxu = pxu[good]
    # clean single-day spike glitches (bad split adjustments etc.)
    lr = np.log(pxu).diff()
    glitch = (lr.abs() > 0.30) & ((lr + lr.shift(-1)).abs() < 0.10)
    pxu = pxu.mask(glitch).interpolate(limit=2)

    # market composite: equal-weight index of the universe, base 100
    ew_ret = np.log(pxu).diff().mean(axis=1)
    market = pd.Series(100 * np.exp(ew_ret.fillna(0).cumsum()), index=pxu.index)

    names = load_names()
    mkt = analyze(market, "MARKET")
    stocks = [analyze(pxu[t], t) | {"company": TICKERS[t]}
              for t in TICKERS if t in pxu.columns]

    # full universe, compact payload (shared date axis; spark w/o dates)
    spark_dates = [d.strftime("%Y-%m-%d") for d in pxu.index[-SPARK_DAYS:]]
    universe = {}
    for t in pxu.columns:
        try:
            a = analyze(pxu[t], t)
        except Exception:
            continue
        universe[t] = {
            "name": names.get(t, t),
            "trend": a["trend"], "turbulence": a["turbulence"],
            "extreme": a["extreme"], "z": a["z"],
            "lean": a["lean"], "lean_kind": a["lean_kind"],
            "summary": a["summary"], "last_price": a["last_price"],
            "fc_mid": a["fc_mid"], "fc_lo": a["fc_lo"], "fc_hi": a["fc_hi"],
            "spark": a["spark"],
        }

    out = {
        "as_of": str(pxu.index[-1].date()),
        "data_note": data_note,
        "market": mkt,
        "stocks": stocks,
        "spark_dates": spark_dates,
        "universe": universe,
    }
    import os
    os.makedirs("output", exist_ok=True)
    with open("output/dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print("as of", out["as_of"], "| universe:", len(universe),
          "| json KB:", os.path.getsize("output/dashboard_data.json") // 1024)
    print("market:", mkt["trend"], mkt["turbulence"], mkt["lean"])
    return out


def render_site(template="site_template.html", out_html="output/market_weather.html"):
    data = open("output/dashboard_data.json", encoding="utf-8").read()
    tpl = open(template, encoding="utf-8").read()
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__DATA__*/", data))
    print("wrote", out_html)


def main():
    px = load_close()
    generate(px, "Demo dataset: S&P 500 daily prices Feb 2013 – Feb 2018 (historical sample).")
    render_site()


if __name__ == "__main__":
    main()
