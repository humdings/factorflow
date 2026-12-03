"""Moving averages, returns, volatility, ranks, and z-scores.

Four synthetic symbols and six daily closes. Nothing here is a market feed.
Run from a checkout with factorflow installed:

    python examples/factors.py
"""

import numpy as np

import factorflow as ff

# One column per symbol. Rows are successive daily closes.
assets = ("AAA", "BBB", "CCC", "DDD")
close = np.array(
    [
        [10.0, 30.0, 5.0, 40.0],
        [12.0, 28.0, 5.0, 40.0],
        [14.0, 26.0, 8.0, 40.0],
        [16.0, 24.0, 8.0, 44.0],
        [18.0, 22.0, 11.0, 48.0],
        [15.0, 25.0, 9.0, 46.0],
    ]
)
day_ns = 86_400 * 1_000_000_000
times = ff.to_ns("2026-01-05T00:00:00+00:00") + np.arange(len(close)) * day_ns
panel = ff.Panel(times, assets, {"close": close})

price = ff.Column("close")
ret = price.pct_change(1)
pipe = ff.Pipeline(
    {
        "sma": price.rolling_mean(3),
        "ret": ret,
        "vol": ret.rolling_std(3),
        "rank": price.rank(ascending=False),  # 1 = highest close on that bar
        "z": price.zscore(),
    }
)

result = ff.BatchEngine().run(pipe, panel)
print("       " + " ".join(f"{name:>7}" for name in assets))
for column in ("sma", "ret", "vol", "rank", "z"):
    cells = " ".join(f"{value:7.3f}" for value in result.values[column][-1])
    print(f"{column:<6} {cells}")
