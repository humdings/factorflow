# Performance

Numbers below are from one Linux x86_64 machine with 4 CPUs, Python 3.12.3, and
numpy 2.5.4. Nix is not installed in that environment, so the runs used
`uv run` after `uv sync --locked --group dev --group docs`. Repeat them with:

```bash
uv run python benchmarks/bench_minute.py
uv run python benchmarks/bench_batch.py
uv run python benchmarks/bench_batch.py --names 80 --factors 40 --history 2000 --repeats 2 --chunk-rows 128
```

`bench_minute.py` is the live benchmark: 500 names, 100 factors, 205 graph nodes,
390 one-minute bars. `bench_batch.py` is the same pipeline, repeated, and is the
throughput and memory measurement. The long-history command is a smaller graph
(80 names, 40 factors, 94 nodes, 2000 bars) used to show `chunk_rows`.

Results are bit-identical to the left-to-right window kernels. A contiguous
`add.reduce` along a window was faster, and so was a one-pass variance, but both
disagree with that accumulation on a one-column window. They are not used.
`tests/test_performance.py` compares the shipped kernels with an explicit
oldest-to-newest loop, including a single column and a non-contiguous array.

## Live latency

Median and 95th percentile over 200 iterations. Sparse is a revision after 25
names change. Full is the first revision of a fresh bar. Seal includes the final
revision and opening the next bar.

| Call | Before | After |
|---|---|---|
| revise, sparse | 9.99 ms median, 10.95 ms p95 | 8.02 ms median, 8.45 ms p95 |
| revise, full | 9.10 ms median, 9.67 ms p95 | 7.38 ms median, 7.96 ms p95 |
| seal | 1.32 ms median, 2.00 ms p95 | 0.61 ms median, 0.69 ms p95 |

The live engine looks terms up in dictionaries on every revision. The hash is
now cached on the term. A clone that swaps inputs drops the cache, so shared
subexpressions still merge.

## Batch throughput

Same 500 by 100 pipeline. The repeat median ignores the first call.

| | Before | After |
|---|---|---|
| `bench_minute` batch call | 1951 ms (live warm-up 1821 ms) | 1871 ms (live warm-up 1696 ms) |
| repeat median | 1763 ms (first call 2351 ms) | 1504 ms (first call 1600 ms) |
| asset-bars / s | 110,633 | 129,659 |
| output cells / s | 11.06 million | 12.97 million |
| tracemalloc peak | 310.7 MB | 310.7 MB |
| max RSS | 115,000 KB before, 426,004 KB after | 115,208 KB before, 424,972 KB after |

Variance and covariance still subtract the mean and accumulate squares oldest to
newest. The square and the product are written into a reused buffer, so those
kernels allocate less. The default batch run still stores every node for the
whole history, which is why the traced peak did not move.

## Chunked batch

`BatchEngine.run(..., chunk_rows=n)` evaluates `n` output rows at a time.
Named outputs and the screen are still full `(T, N)` arrays and match the
default run bit for bit, including recursive state. Every other node keeps
only the trailing rows a live warm-up would read. Stateless windows recompute
their overlap from the inputs on each slice. The default `chunk_rows=None`
is the single pass above.

On the 2000-bar run, one full pass traced 112.8 MB and the repeat median was
412 ms. `chunk_rows=128` traced 66.0 MB, and the timed call was 369 ms.
