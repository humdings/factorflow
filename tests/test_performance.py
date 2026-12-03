"""Bit-identical kernel paths, hash caching, and chunked batch evaluation."""

import numpy as np
import pytest

import factorflow as ff
from factorflow import kernels as K
from tests.conftest import full_pipeline


def _sequential_sum(x: np.ndarray, w: int) -> np.ndarray:
    xx = np.ascontiguousarray(x, dtype=np.float64)
    t_out = xx.shape[0] - w + 1
    acc = xx[0:t_out].copy()
    for k in range(1, w):
        acc += xx[k : k + t_out]
    return acc


def _sequential_var(x: np.ndarray, w: int) -> np.ndarray:
    xx = np.ascontiguousarray(x, dtype=np.float64)
    total = _sequential_sum(xx, w)
    views = [xx[k : k + total.shape[0]] for k in range(w)]
    mean = total / w
    dev = views[0] - mean
    ss = dev * dev
    for k in range(1, w):
        dev = views[k] - mean
        ss += dev * dev
    return ss / (w - 1)


def _sequential_cov(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    aa = np.ascontiguousarray(a, dtype=np.float64)
    bb = np.ascontiguousarray(b, dtype=np.float64)
    sa, sb = _sequential_sum(aa, w), _sequential_sum(bb, w)
    va = [aa[k : k + sa.shape[0]] for k in range(w)]
    vb = [bb[k : k + sa.shape[0]] for k in range(w)]
    ma, mb = sa / w, sb / w
    acc = (va[0] - ma) * (vb[0] - mb)
    for k in range(1, w):
        acc += (va[k] - ma) * (vb[k] - mb)
    return acc / (w - 1)


def _sequential_tsrank(x: np.ndarray, w: int) -> np.ndarray:
    xx = np.ascontiguousarray(x, dtype=np.float64)
    t_out = xx.shape[0] - w + 1
    last = xx[w - 1 : w - 1 + t_out]
    cnt = np.zeros_like(last)
    nan = np.isnan(last)
    for k in range(w):
        block = xx[k : k + t_out]
        cnt += block <= last
        nan = nan | np.isnan(block)
    out = cnt / w
    out[nan] = np.nan
    return out


def test_rolling_kernels_match_left_to_right_accumulation():
    rng = np.random.default_rng(4)
    series = [
        rng.normal(size=(60, 7)),
        100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (40, 5)), axis=0)),
        np.asfortranarray(rng.normal(size=(25, 6))),
    ]
    with_nan = rng.normal(size=(30, 4))
    with_nan[2, 1] = np.nan
    with_nan[5:, 0] = np.nan
    series.append(with_nan)
    # A column subset is what a partial live revise passes in.
    wide = rng.normal(size=(36, 9))
    series.append(wide[:, np.array([0, 3, 8])])
    for x in series:
        y = rng.normal(size=x.shape)
        for w in (1, 2, 5, x.shape[0]):
            if w > x.shape[0]:
                continue
            np.testing.assert_array_equal(K.wsum(x, w), _sequential_sum(x, w))
            if w >= 2:
                np.testing.assert_array_equal(K.wvar(x, w), _sequential_var(x, w))
                np.testing.assert_array_equal(K.wcov(x, y, w), _sequential_cov(x, y, w))
            np.testing.assert_array_equal(K.wtsrank(x, w), _sequential_tsrank(x, w))


def test_cached_hash_still_merges_shared_nodes():
    x = ff.Column("close")
    y = ff.Column("close")
    shared = y.rolling_mean(3) + y.rolling_std(4)
    hash(shared)
    hash(y)
    pipe = ff.Pipeline({"a": x.rolling_mean(3) + x.rolling_std(4), "b": shared})
    graph = ff.compile_pipeline(pipe)
    rolls = [t for t in graph.order if type(t).__name__ == "Rolling"]
    assert len(rolls) == 2  # one mean, one std
    assert hash(shared) == hash(shared)


def _market(t: int, n: int) -> ff.Panel:
    rng = np.random.default_rng(2)
    close = 50 + np.cumsum(rng.normal(0, 0.2, (t, n)), axis=0)
    vol = rng.random((t, n)) * 100
    return ff.Panel(
        np.arange(t, dtype=np.int64),
        tuple(f"a{i}" for i in range(n)),
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": vol,
            "dollar": vol * close,
            "n_ticks": np.ones((t, n)),
            "has_trade": np.ones((t, n), dtype=bool),
            "sector": np.tile(np.arange(n, dtype=np.int64) % 3, (t, 1)),
        },
    )


def test_chunked_batch_matches_the_full_run():
    panel = _market(28, 4)
    graph = ff.compile_pipeline(full_pipeline())
    full = ff.BatchEngine().run(graph, panel)
    for rows in (1, 3, 7, 28, 100):
        got = ff.BatchEngine().run(graph, panel, chunk_rows=rows)
        for name in full.values:
            np.testing.assert_array_equal(got.values[name], full.values[name], err_msg=f"{name} chunk {rows}")
        assert got.screen is not None and full.screen is not None
        np.testing.assert_array_equal(got.screen, full.screen)
        for term, state in full.recursive_state.items():
            other = got.recursive_state[term]
            if state is None:
                assert other is None
            else:
                np.testing.assert_array_equal(other, state)
        for term, arr in got.nodes.items():
            whole = full.nodes[term]
            np.testing.assert_array_equal(arr, whole[-arr.shape[0] :], err_msg=type(term).__name__)
        for term in graph.outputs.values():
            assert got.nodes[term].shape == full.nodes[term].shape
        # A node that is only an input to something else keeps a tail, not the whole history.
        inner = next(t for t in graph.order if t not in graph.outputs.values() and t is not graph.screen)
        assert got.nodes[inner].shape[0] < panel.shape[0]


def test_chunk_rows_rejects_bad_values():
    panel = _market(4, 2)
    pipe = ff.Pipeline({"c": ff.Column("close")})
    engine = ff.BatchEngine()
    for bad in (0, -3, True):
        with pytest.raises(ValueError):
            engine.run(pipe, panel, chunk_rows=bad)  # type: ignore[arg-type]


def test_default_run_keeps_full_node_arrays():
    panel = _market(6, 2)
    result = ff.BatchEngine().run(ff.Pipeline({"c": ff.Column("close").rolling_mean(3)}), panel)
    for arr in result.nodes.values():
        assert arr.shape[0] == panel.shape[0]
