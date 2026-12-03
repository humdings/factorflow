"""Time bars and volume bars from a synthetic tick stream.

A few made-up trades, no data file. Run from a checkout with factorflow installed:

    python examples/bars.py
"""

import numpy as np

import factorflow as ff

NS = 1_000_000_000

# First three minutes of a continuous UTC clock.
grid = ff.BarGrid("24/7", "1min", grace=0)
starts, ends = grid.bars("2026-01-05", "2026-01-05")
starts, ends = starts[:3], ends[:3]

# ``asset`` indexes ("AAA", "BBB"). Timestamps are sorted. AAA prints 10, 11,
# then 12. BBB prints 20. All four trades fall in the first minute.
base = int(starts[0])
trades = ff.Trades(
    asset=np.array([0, 0, 1, 0]),
    ts=base + np.array([5, 20, 30, 45]) * NS,
    price=np.array([10.0, 11.0, 20.0, 12.0]),
    size=np.array([4.0, 6.0, 3.0, 2.0]),
)
clock = ff.build_time_bars(trades, ("AAA", "BBB"), starts, ends)

print("first minute")
print(f"{'':8}" + " ".join(f"{name:>6}" for name in clock.assets))
for column in ("open", "high", "low", "close", "volume"):
    cells = " ".join(f"{value:6.1f}" for value in clock.columns[column][0])
    print(f"{column:<8}{cells}")
print("AAA close, three minutes: ", clock.columns["close"][:, 0].tolist())
print("AAA volume, three minutes:", clock.columns["volume"][:, 0].tolist())

# One symbol. A volume bar closes every 30 shares. Nine trades of 10
# shares seal three bars and leave nothing open.
n_trades = 9
tick_ts = base + np.arange(n_trades) * NS
tick_px = 100.0 + np.arange(n_trades)
tick_sz = np.full(n_trades, 10.0)
bars, open_bar = ff.build_event_bars(tick_ts, tick_px, tick_sz, "volume", ff.Fixed(30))
print(f"volume bars: {len(bars)} sealed, open bar is {open_bar}")
for i in range(len(bars)):
    print(
        f"  bar {i}: close {bars['close'][i]:.0f}"
        f"  volume {bars['volume'][i]:.0f}"
        f"  ticks {int(bars['n_ticks'][i])}"
    )
