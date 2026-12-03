# factorflow

[![CI](https://github.com/humdings/factorflow/actions/workflows/ci.yml/badge.svg)](https://github.com/humdings/factorflow/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/factorflow)](https://pypi.org/project/factorflow/)
[![Docs](https://img.shields.io/badge/docs-github%20pages-blue)](https://humdings.github.io/factorflow/)

Point-in-time factors on bars: one expression for a research history and for the bar that is still forming.

## Why factorflow

- **The research pipeline is the live pipeline.** `BatchEngine` evaluates every row of a history. `LiveEngine` keeps that history and recomputes only the open bar. A sealed row matches the batch result on the same inputs. A revision of the open bar matches a batch run that treats that bar as final.
- **Ordinary factors, as expressions.** Moving averages, returns, rolling volatility, cross-sectional ranks and z-scores, screens. The shape follows [Zipline's Pipeline](https://github.com/quantopian/zipline). This is an independent implementation.
- **You bring the data.** Pass a `Panel` of bars, or build clock bars and tick, volume, or dollar bars from a trade stream.

## Install

Python 3.11 or newer. Version 0.1.0 is not on PyPI yet.

```bash
pip install "factorflow @ git+https://github.com/humdings/factorflow.git"
```

From a checkout:

```bash
pip install .
python examples/factors.py
python examples/bars.py
```

With [uv](https://docs.astral.sh/uv/): `uv sync`, then `uv run python examples/factors.py`. Tests, the notebook, and the docs site are extras: `pip install -e ".[dev]"`, `".[notebook]"`, and `".[docs]"`.

With Nix, from the flake: `nix develop` (uv and Python), `nix build`, `nix flake check`. Another project can take the overlay:

```nix
inputs.factorflow.url = "github:humdings/factorflow";
nixpkgs.overlays = [ inputs.factorflow.overlays.default ];
```

`python3.pkgs.factorflow` is then on that package set.

## Factors across a universe

Six synthetic daily closes, four symbols. The pipeline is a 3-bar moving average, a 1-bar return, the 3-bar standard deviation of those returns, a cross-sectional rank, and a cross-sectional z-score. A window that is not full yet is missing, so the script prints the last bar, where every column has a value. `result.frame()` is the long polars table of every bar and symbol.

`examples/factors.py`:

```python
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
```

```text
           AAA     BBB     CCC     DDD
sma     16.333  23.667   9.333  46.000
ret     -0.167   0.136  -0.182  -0.042
vol      0.174   0.125   0.284   0.079
rank     3.000   2.000   4.000   1.000
z       -0.539   0.077  -0.909   1.370
```

DDD's close, 46, is the high of the four names, so its rank is 1 and its z-score is positive. The moving average is the mean of the last three closes.

## Bars from a tick stream

Four synthetic trades, then a second one-symbol stream. The clock is the first three minutes of a 24/7 grid. AAA prints 10, then 11, then 12. BBB prints 20. All four trades fall in the first minute. The next two minutes repeat each close and store zero volume.

Volume bars close every 30 shares. Nine trades of 10 shares, priced 100 through 108, seal three bars and leave nothing open. Tick bars and dollar bars are the same call with `"tick"` or `"dollar"`.

`examples/bars.py`:

```python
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
```

```text
first minute
           AAA    BBB
open      10.0   20.0
high      12.0   20.0
low       10.0   20.0
close     12.0   20.0
volume    12.0    3.0
AAA close, three minutes:  [12.0, 12.0, 12.0]
AAA volume, three minutes: [12.0, 0.0, 0.0]
volume bars: 3 sealed, open bar is None
  bar 0: close 102  volume 30  ticks 3
  bar 1: close 105  volume 30  ticks 3
  bar 2: close 108  volume 30  ticks 3
```

## Concepts

### Panel and pipeline

A `Panel` is a dense time-by-asset block. `times` are bar-end timestamps in nanoseconds UTC. Each column is a `(T, N)` array. `Panel.from_frame` builds one from a long polars frame with `ts` and `asset` columns.

`Column("close")` reads a float column. `Column("sector", Classifier)` reads integer group codes (`-1` is missing). Arithmetic uses the usual operators. `<`, `<=`, `>`, and `>=` produce filters. Value equality is `price.eq(0)`. `==` compares term identity.

A `Pipeline` names the outputs and may set a `screen`. `BatchEngine().run(pipeline, panel)` returns a `BatchResult`. `result.values` holds the full `(T, N)` arrays, including rows a screen would drop. `result.frame()` is the long polars frame of rows that pass the screen.

A window that contains a missing value is missing. `rank`, `zscore`, `demean`, and `top` are cross-sectional and take `mask=` and `groupby=`. `rank` defaults to ascending, so 1 is the smallest value. `mean`, `sum`, `std`, and the other cross-sectional reductions broadcast the group statistic onto every asset in the group. The trailing window of the same statistic is `rolling_mean`, `rolling_std`, and the other `rolling_*` methods. `ewm_mean`, `ewm_std`, and the cumulative methods keep the previous value when the new observation is missing.

Other built-ins include `log`, `exp`, `sqrt`, `shift`, `delta`, `pct_change`, `ts_rank`, and `where(condition, a, b)`. The [API reference](https://humdings.github.io/factorflow/api/) is generated from the docstrings.

### Batch and live

`LiveEngine(pipeline, history, grid)` warms from sealed history and opens the next bar on the grid.

- `tick(asset, ts, price, size)` folds a trade into the open bar.
- `set_bar(...)` replaces one asset's open OHLCV when a feed already publishes the in-progress bar.
- `set_open(column, values)` sets a column that is not a bar field, such as a sector code.
- `revise()` recomputes the open row and returns a `Snapshot` with `is_open=True`.
- `seal()` commits that row and starts the next one.
- `advance(now)` seals every bar with `end + grace <= now`.

Each output carries an open/sealed flag (`Snapshot.is_open`, and an `is_open` column in frames). [`examples/quickstart.py`](examples/quickstart.py) warms a live engine, revises the open bar, seals it, and checks the sealed row against batch.

### Bars

A clock grid is a calendar times a frequency. `BarGrid("XNYS", "1min")` is the regular NYSE session (390 minutes on a full day, fewer on an early close). `BarGrid("24/7", "1min")` is a continuous UTC clock. `"5min"`, `"1h"`, and `"1d"` are the same idea. Bars are half-open `[start, end)` and labeled by `end`. `build_time_bars` aggregates a `Trades` stream (parallel arrays, sorted by timestamp) onto those bars.

`build_event_bars(ts, price, size, kind, threshold)` closes a bar when a measure reaches a threshold. The measure is 1 (tick), `size` (volume), or `price * size` (dollar). `Fixed(value)` holds the threshold constant. `AdaptiveDaily` sets each day's threshold from the mean daily measure over prior completed days only. Event bars are per asset. To rank names against each other, sample the last sealed event bar onto a shared grid with `sample_panel` (batch) or `AsofSampler` (live).

Bar rules, grace periods, overshoot, and the point-in-time threshold are in [Bars and time](docs/BARS.md) ([published copy](https://humdings.github.io/factorflow/BARS/)).

### Custom factors

Subclass `Factor` (or `Filter`, or `Classifier`). Set `inputs`, `window`, and `params`, and implement `compute(blocks, prev=None)`. `blocks[i]` has shape `(T_in, N)`. Return an array of shape `(T_in - window + 1, N)`. `params` is part of the term's identity, so two windows of the same class stay distinct nodes. `RangePos` in [`examples/quickstart.py`](examples/quickstart.py) is a complete example.

## A longer example

[`examples/quickstart.py`](examples/quickstart.py) is the walk this README used to inline. It builds a seeded random walk, scores a sector-relative return with a custom high-low range factor, checks that the sealed live row matches batch, then builds volume bars, clock bars, and an NYSE minute calendar (a full day, an early close, and a holiday).

```bash
python examples/quickstart.py
```

```text
sealed live row matches batch, including the custom factor
volume bars: 4 sealed, no open bar
clock bars: first minute traded, later minutes forward-filled the close
XNYS 1min bars: early close 210, regular session 390, holiday 0
```

`2026-11-26` is Thanksgiving (no session). `2026-11-27` closes early, 210 minute bars. A full session is 390.

![10-bar return from the quickstart's synthetic minute bars. The shaded minute is the open bar; the right panel is that bar revising as the last print moves.](docs/img/quickstart-return.png)

`factorflow.sim` builds a seeded market with a known factor model, so the engine can be checked without a data feed. Equities follow an exchange calendar. A second book trades every hour of the week.

```bash
python -m factorflow.sim validate --names 20 --history-days 40 --intraday-days 2
python -m factorflow.sim demo --names 20 --history-days 60 --intraday-days 2 --seconds 1 --speed 600
```

`validate` checks sealed live rows against batch. `demo` replays the last session and exits non-zero if any sealed row differs. [`examples/demo.ipynb`](examples/demo.ipynb) is that simulation with plots (`pip install -e ".[notebook]"`, then `python -m nbconvert --execute --to notebook --inplace examples/demo.ipynb`).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). Security reports go through [private vulnerability reporting](https://github.com/humdings/factorflow/security/advisories/new). See [SECURITY.md](SECURITY.md).

```bash
pytest
ruff check .
pyright
```

The API reference is generated from the docstrings. `pip install -e ".[docs]"` and `mkdocs build --strict` rebuild it. It is published to <https://humdings.github.io/factorflow/> once GitHub Pages is enabled. The PyPI badge starts working when the package is published.

## License

Apache License 2.0. Copyright 2026 David Edwards. See `LICENSE` and `NOTICE`.
