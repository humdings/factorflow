# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The package version is [semantic versioning](https://semver.org/).
`0.1.0` is the version in the tree. It is not tagged and not on PyPI yet.
The public API may change before 1.0.

## [0.1.0] - not yet tagged

Public release of the engine. Tag `v0.1.0` when publishing. Until 1.0, names and behavior may still change.

### Added

- `BatchEngine.run(..., chunk_rows=)` evaluates a long history in slices. Named outputs stay the full arrays and match the default run bit for bit. Other nodes keep only the trailing rows a live warm-up reads. The default, `chunk_rows=None`, still stores every node for the whole history.
- `Factor.winsorize(lower, upper)`, cross-sectional quantile clipping, with `mask` and `groupby`.
- `Factor.clip(lo, hi)`, an elementwise clip. NaN stays missing.
- `Factor.percentile_between(lo, hi)`, a filter on the ascending ordinal percentile.
- `Factor.quantiles(n)`, equal-count buckets `0 .. n - 1`, plus `deciles()` and `quintiles()`.
- `Factor.rank(method=...)`. The default stays `ordinal`. `average`, `min`, `max`, and `dense` assign one rank to tied values.
- `Factor.isfinite()` and `Factor.isnan()`. `isnan` is the same term as `isnull`.
- `min_periods` on the rolling methods. The default, and a count equal to the window, keep the strict window (any missing value makes the result missing).
- `Factor.exp`, the natural exponential, on the same full-row path as `log`.
- Rolling `median`, `quantile`, `skew`, `kurtosis`, `mad`, `count`, and `product`. A window that contains a NaN is NaN, same as the other rolling reductions. `quantile` takes a fraction in `[0, 1]`.
- Cross-sectional `mean`, `sum`, `median`, `std`, `var`, `min`, `max`, `quantile`, `skew`, `kurtosis`, `mad`, `count`, and `product`. They take `mask` and `groupby`, leave missing values out of the group, and broadcast the statistic onto the assets that entered it. `std` and `var` are the sample versions (divisor `count - 1`), matching `rolling_std` and `zscore`.
- `ewm_std`, with the same half-life and missing-value rule as `ewm_mean`. The deviation is NaN until two finite observations have been seen. After that it is the square root of the bias-included exponentially weighted variance.
- Cumulative `cumsum`, `cumprod`, `cummin`, and `cummax`. A missing observation keeps the running value, and the run starts at the first finite observation.
- Batch and live engines that agree on sealed rows.
- Clock-time bars (`BarGrid`, including exchange calendars and a 24/7 clock) and information-driven bars (tick, volume, dollar), with as-of sampling onto a shared clock.
- Term graph: `Factor`, `Filter`, `Classifier`, arithmetic, rolling and cross-sectional operators, `Pipeline`.
- `factorflow.sim`: a seeded synthetic market, replay against the batch engine, and validation helpers.
- README, contributing guide, NumPy-style docstrings, and an API reference (`mkdocs` / `mkdocstrings`).
- `examples/quickstart.py` on synthetic data.
- `examples/factors.py` and `examples/bars.py`, the short README listings. The longer walk stays in `examples/quickstart.py`.
- `pip install .` extras for `dev`, `notebook`, and `docs`, alongside the uv dependency groups.
- GitHub Actions: tests on Python 3.11–3.13 (Ubuntu and macOS), a Nix check, a Pages docs deploy, and a PyPI publish workflow that uses trusted publishing.

### Changed

- Term hashes are cached. A common-subexpression clone drops the cache when it swaps inputs, so identical expressions still merge.
- Rolling variance and covariance square and multiply in place. The arithmetic is still oldest-to-newest, and the results match the previous kernels bit for bit.

## [0.0.1] - 2026-11-02

Internal version of the same engine, before this public tree. Superseded by 0.1.0.
