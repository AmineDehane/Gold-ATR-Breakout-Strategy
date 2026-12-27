"""
Gold ATR Breakout Strategy (XAU/USD, 1-hour)

Entry : a 1-hour candle at least 2.5x the 200-bar ATR that closes in the outer 25% of its range.
        Green near the high = long. Red near the low = short. Enter at the next hour's open.
Exit  : 0.5% stop loss or 3.5% take profit, checked on 1-minute prices.
Size  : 100% of capital, one position at a time, no leverage.

Run   : pip install pandas numpy
        python gold_strategy.py
Needs git installed. The first run downloads the price data.
For education only. Not financial advice.
"""
import glob
import os
import subprocess

import numpy as np
import pandas as pd

# ───────── Settings ─────────
START, SPLIT = pd.Timestamp("2013-01-01"), pd.Timestamp("2025-01-01")  # out of sample starts at SPLIT
CAPITAL = 10_000
ATR_LEN, ATR_MULT, OUTER = 200, 2.5, 0.25
STOP, TARGET = 0.005, 0.035
FEE = 0.0002  # 0.02% per round trip

REPO = "https://github.com/parshant65-lang/Gold-XAUUSD-1m-{}-Historical-Data"
# Days when the source files are already in UTC. The rest use broker time (Eastern Europe).
UTC_DAYS = [("2025-01-07", "2025-01-08"), ("2025-03-24", "2025-04-01"), ("2025-04-07", "2025-05-01"),
            ("2025-05-20", "2025-05-21"), ("2025-05-26", "2025-05-28"), ("2025-06-16", "2025-07-01"),
            ("2025-07-03", "2025-07-07"), ("2025-07-13", "2025-09-18"), ("2025-10-01", "2100-01-01")]


# ───────── Data ─────────
def load_prices():
    files = []
    for years in ("2010-2014", "2015-2019", "2020-2025"):
        folder = os.path.join("data", years)
        if not os.path.isdir(folder):
            print("Downloading", years)
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO.format(years), folder], check=True)
        files += glob.glob(os.path.join(folder, "XAUUSD", "1m", "*", "*", "*.csv"))
    files = sorted(f for f in files if int(os.path.normpath(f).split(os.sep)[-3]) >= START.year - 1)
    cols = ["datetime_utc", "open", "high", "low", "close"]
    m = pd.concat([pd.read_csv(f, usecols=cols) for f in files])
    m.index = pd.to_datetime(m.pop("datetime_utc"))
    m = m[~m.index.duplicated()].sort_index()
    t = m.index
    is_utc = t.dayofweek == 6
    for a, b in UTC_DAYS:
        is_utc |= (t >= a) & (t < b)
    fixed = t.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").tz_localize(None)
    m.index = t.where(is_utc, fixed)
    m = m[m.index.notna()]
    if os.path.exists("recent_gold_minutes.csv"):  # optional: newer prices
        new = pd.read_csv("recent_gold_minutes.csv", index_col=0, parse_dates=True)
        m = pd.concat([m[m.index < new.index[0]], new])
    return m[~m.index.duplicated()].sort_index()


# ───────── Signals: 1 = long, -1 = short, 0 = none ─────────
def find_signals(m):
    h = m.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    prev = h.close.shift()
    tr = pd.concat([h.high - h.low, (h.high - prev).abs(), (h.low - prev).abs()], axis=1).max(axis=1).to_numpy()
    atr = np.full(len(h), np.nan)
    atr[ATR_LEN - 1] = tr[:ATR_LEN].mean()
    for i in range(ATR_LEN, len(h)):
        atr[i] = (atr[i - 1] * (ATR_LEN - 1) + tr[i]) / ATR_LEN
    size = h.high - h.low
    place = (h.close - h.low) / size.where(size > 0)  # 0 = closed at the low, 1 = at the high
    big = size >= ATR_MULT * pd.Series(atr, h.index).shift()
    h["signal"] = 0
    h.loc[big & (h.close > h.open) & (place >= 1 - OUTER), "signal"] = 1
    h.loc[big & (h.close < h.open) & (place <= OUTER), "signal"] = -1
    return h


# ───────── Backtest ─────────
def backtest(m, h, start, end, side=0):
    """side: 0 = long and short, 1 = longs only, -1 = shorts only."""
    m = m[(m.index >= start) & (m.index < end)]
    t, o, hi, lo, c = m.index.to_numpy(), *(m[k].to_numpy() for k in ("open", "high", "low", "close"))
    next_hour = pd.Series(h.index, h.index).shift(-1)
    picks = h.index[(h.signal != 0) if side == 0 else (h.signal == side)]
    trades, free = [], np.datetime64("1900-01-01")
    for s in picks:
        entry_time = next_hour[s]
        if pd.isna(entry_time) or s < start or entry_time >= end or np.datetime64(s + pd.Timedelta(hours=1)) < free:
            continue  # outside the test period, or still in a trade
        i, d = int(np.searchsorted(t, np.datetime64(entry_time))), int(h.signal[s])
        stop, target = o[i] * (1 - d * STOP), o[i] * (1 + d * TARGET)
        k, price, j = len(c) - 1, c[-1], i  # default: close at the last price
        while j < len(c):
            z = slice(j, j + 5000)
            hit = (lo[z] <= stop) | (hi[z] >= target) if d == 1 else (hi[z] >= stop) | (lo[z] <= target)
            if hit.any():
                k = j + int(hit.argmax())
                stopped = lo[k] <= stop if d == 1 else hi[k] >= stop
                level = stop if stopped else target
                worse = min if (d == 1) == stopped else max
                price = worse(o[k], level)  # if price gaps past the level, fill at the open
                break
            j += 5000
        free = t[k] + np.timedelta64(1, "m")
        trades.append((t[i], t[k], d, o[i], price, d * (price / o[i] - 1) - FEE))
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry", "exit", "net"])


def daily_balance(m, trades, start, end, cash):
    """Account value at each day's close (5 pm New York), including any open trade."""
    c = m.close[(m.index >= start) & (m.index < end)]
    day = (c.index.tz_localize("UTC").tz_convert("America/New_York") + pd.Timedelta(hours=7)).tz_localize(None).normalize()
    last = ~day.duplicated(keep="last")
    c, day = c[last], day[last]
    out, pos = np.empty(len(c)), 0
    for t in trades.itertuples():
        a, b = c.index.searchsorted(t.entry_time), c.index.searchsorted(t.exit_time)
        out[pos:a] = cash
        out[a:b] = cash * (1 + t.side * (c.to_numpy()[a:b] / t.entry - 1) - FEE)
        cash *= 1 + t.net
        pos = b
    out[pos:] = cash
    return pd.Series(out, day)


def stats(trades, bal):
    r = bal / bal.shift().fillna(CAPITAL) - 1
    yearly = np.sqrt(len(r) / ((bal.index[-1] - bal.index[0]).days / 365.25))
    win, loss = trades.net[trades.net > 0], trades.net[trades.net <= 0]
    streak = worst = 0
    for x in trades.net:
        streak = streak + 1 if x <= 0 else 0
        worst = max(worst, streak)
    return {"Trades": len(trades), "% profitable": f"{100 * len(win) / len(trades):.1f}%",
            "Net return": f"{100 * (bal.iloc[-1] / CAPITAL - 1):+.1f}%", "Profit factor": f"{win.sum() / -loss.sum():.2f}",
            "Sharpe": f"{r.mean() / r.std() * yearly:.2f}",
            "Sortino": f"{r.mean() / np.sqrt((r.clip(upper=0) ** 2).mean()) * yearly:.2f}",
            "Omega": f"{r.clip(lower=0).sum() / -r.clip(upper=0).sum():.2f}",
            "Max drawdown": f"{100 * (bal / bal.cummax().clip(lower=CAPITAL) - 1).min():.1f}%",
            "Longest losing streak": worst}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    prices = load_prices()
    hours = find_signals(prices)
    END = prices.index[-1] + pd.Timedelta(minutes=1)
    print(f"Prices: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    tables = {"In sample": {}, "Out of sample": {}}
    for name, side in (("All", 0), ("Long", 1), ("Short", -1)):
        first, second = backtest(prices, hours, START, SPLIT, side), backtest(prices, hours, SPLIT, END, side)
        a = daily_balance(prices, first, START, SPLIT, CAPITAL)
        b = daily_balance(prices, second, SPLIT, END, CAPITAL)
        tables["In sample"][name], tables["Out of sample"][name] = stats(first, a), stats(second, b)
        pd.concat([first, second]).to_csv(os.path.join("results", f"trades_{name.lower()}.csv"), index=False)
    for title, columns in tables.items():
        table = pd.DataFrame(columns)
        print(f"\n{title}\n{table.to_string()}")
        table.to_csv(os.path.join("results", title.lower().replace(" ", "_") + ".csv"))
    print("\nTables and trades are in the results folder.")
