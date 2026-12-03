"""Batch throughput and memory on the same minute pipeline as bench_minute.

    uv run python benchmarks/bench_batch.py [--names 500] [--factors 100] [--history 390]

Runs one warmup, then repeats the batch evaluation. Prints the median wall time,
asset-bars per second (``history * names / median``), output cells per second,
the tracemalloc peak of one repeat, and the process max RSS.

The repeat median is the throughput number. The first call is printed separately
because it pays for page faults and one-time imports inside the kernels.
"""

from __future__ import annotations

import argparse
import os
import platform
import resource
import statistics
import time
import tracemalloc

import numpy as np
from bench_minute import make_pipeline

import factorflow as ff


def _rss_kb() -> int:
    """Return the process maximum resident set, in kilobytes.

    Returns
    -------
    int
        ``ru_maxrss``. On Linux this is kilobytes and does not shrink after
        the allocator frees memory, so it is a high-water mark.
    """
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> None:
    """Time repeated batch runs and print throughput and memory.

    The panel matches ``bench_minute`` (seed 0, XNYS minute bars).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", type=int, default=500)
    ap.add_argument("--factors", type=int, default=100)
    ap.add_argument("--history", type=int, default=390)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--chunk-rows",
        type=int,
        default=None,
        help="also time BatchEngine.run(chunk_rows=...) and report its tracemalloc peak",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    n, t = args.names, args.history
    grid = ff.BarGrid("XNYS", "1min")
    _starts, ends = grid.bars("2026-10-26", "2026-10-30")
    ends = ends[:t] if len(ends) >= t else np.arange(t, dtype=np.int64)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (t, n)), axis=0))
    vol = rng.integers(100, 10_000, (t, n)).astype(float)
    cols = {
        "close": close,
        "open": close,
        "high": close * 1.001,
        "low": close * 0.999,
        "volume": vol,
        "dollar": vol * close,
        "n_ticks": np.ones((t, n)),
        "has_trade": np.ones((t, n), bool),
        "sector": np.tile(np.arange(n) % 11, (t, 1)),
    }
    panel = ff.Panel(ends, tuple(f"S{i:03d}" for i in range(n)), cols)
    pipe = make_pipeline(args.factors, ff.Column("sector", ff.Classifier))
    graph = ff.compile_pipeline(pipe)
    engine = ff.BatchEngine()

    rss_before = _rss_kb()
    t0 = time.perf_counter()
    engine.run(graph, panel)
    warmup = time.perf_counter() - t0
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        engine.run(graph, panel)
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    engine.run(graph, panel)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _rss_kb()

    median = statistics.median(times)
    bars = t * n
    cells = bars * args.factors
    print(
        f"factorflow batch  names={n} factors={args.factors} graph_nodes={len(graph.order)} "
        f"history={t} bars  repeats={args.repeats}"
    )
    print(
        f"python {platform.python_version()}  numpy {np.__version__}  "
        f"{platform.processor() or platform.machine()}  cpus={os.cpu_count()}"
    )
    print(f"  warmup (first call)          {warmup * 1e3:7.0f} ms")
    print(f"  repeat median                {median * 1e3:7.0f} ms   min {min(times) * 1e3:.0f} ms")
    print(f"  asset-bars / s               {bars / median:12.0f}")
    print(f"  output cells / s             {cells / median:12.0f}")
    print(f"  tracemalloc peak of one run  {peak / 1e6:7.1f} MB")
    print(f"  max RSS before               {rss_before:7d} KB")
    print(f"  max RSS after                {rss_after:7d} KB")
    if args.chunk_rows is not None:
        t0 = time.perf_counter()
        engine.run(graph, panel, chunk_rows=args.chunk_rows)
        chunk_s = time.perf_counter() - t0
        tracemalloc.start()
        engine.run(graph, panel, chunk_rows=args.chunk_rows)
        _current, chunk_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"  chunk_rows={args.chunk_rows:<16} {chunk_s * 1e3:7.0f} ms   peak {chunk_peak / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
