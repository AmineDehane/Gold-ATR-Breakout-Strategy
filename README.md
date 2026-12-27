# Gold Big Candle Strategy

Trades gold (XAU/USD) in the direction of unusually large 1-hour candles.

## Rules
- **Signal:** candle is at least 2.5x the 200-bar ATR and closes in the outer 25% of its range
- **Long:** green, closes near the high. **Short:** red, closes near the low
- **Exit:** 0.5% stop loss or 3.5% take profit
- **Size:** 100% of capital, one position at a time, no leverage

## Results (after 0.02% fees per trade)

![All trades](images/all_trades.png)
![Long only vs buy and hold](images/long_vs_hold.png)

| | In sample, all | In sample, long | Out of sample, all | Out of sample, long |
|---|---|---|---|---|
| Period | 2013–2024 | 2013–2024 | 2025–Dec 2026 | 2025–Dec 2026 |
| Trades | 761 | 477 | 178 | 88 |
| Net return | +27.4% | +11.5% | +6.0% | +50.6% |
| Sharpe | 0.24 | 0.15 | 0.31 | 2.31 |
| Max drawdown | -23.5% | -29.3% | -14.7% | -6.1% |

## Limits
- The in-sample edge is close to zero, and results depend heavily on fees
- Long only made less than holding gold over the full period
- Overnight financing is not included

## Run it
    pip install pandas numpy matplotlib
    python gold_strategy.py

Price data: [parshant65-lang on GitHub](https://github.com/parshant65-lang), plus other free feeds for recent weeks.

For education only. Not financial advice.
