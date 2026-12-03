"""Winsorize, clip, percentile screens, quantile labels, rank methods, and min_periods."""

import math

import numpy as np
import pandas as pd
import pytest

import factorflow as ff
from factorflow import kernels as K

SQRT2 = math.sqrt(2.0)


def _panel(columns: dict[str, np.ndarray]) -> ff.Panel:
    sample = next(iter(columns.values()))
    t, n = sample.shape
    return ff.Panel(np.arange(t, dtype=np.int64), tuple(f"a{i}" for i in range(n)), columns)


def _run(columns: dict[str, np.ndarray], **outputs) -> dict[str, np.ndarray]:
    return ff.BatchEngine().run(ff.Pipeline(outputs), _panel(columns)).values


def _col(name: str = "x") -> ff.Factor:
    return ff.Column(name)


def _assert_live_equals_batch(columns: dict[str, np.ndarray], **outputs) -> None:
    """Every sealed live row, and one open revision, matches batch."""
    panel = _panel(columns)
    pipe = ff.Pipeline(outputs)
    batch = ff.BatchEngine().run(pipe, panel).values
    live = ff.LiveEngine(pipe, panel.head(0))
    last = panel.shape[0] - 1
    for i in range(panel.shape[0]):
        for name, arr in columns.items():
            live.set_open(name, arr[i])
        if i == last:
            snap = live.revise()
            assert snap.is_open
            for name, values in snap.values.items():
                np.testing.assert_array_equal(values, batch[name][i], err_msg=f"open {name}")
        sealed = live.seal(int(panel.times[i]))
        assert sealed.is_open is False
        for name, values in sealed.values.items():
            np.testing.assert_array_equal(values, batch[name][i], err_msg=f"sealed {name}")


def _skip_reference(x: np.ndarray, w: int, min_periods: int, reduce) -> np.ndarray:
    """Window that skips NaNs, including the leading warmup pads."""
    pad = np.concatenate([np.full((w - 1, x.shape[1]), np.nan), x], axis=0)
    out = np.empty(x.shape, dtype=np.float64)
    for t in range(x.shape[0]):
        block = pad[t : t + w]
        for j in range(x.shape[1]):
            vals = block[:, j]
            vals = vals[~np.isnan(vals)]
            out[t, j] = np.nan if vals.size < min_periods else reduce(vals)
    return out


def test_winsorize_clips_to_cross_sectional_quantiles():
    # Five points. q=0.25 lands on 2, q=0.75 lands on 4. 1 and 100 are pulled in.
    v = np.array([[1.0, 2.0, 3.0, 4.0, 100.0]])
    out = _run({"x": v}, w=_col().winsorize(0.25, 0.75))["w"][0]
    np.testing.assert_array_equal(out, [2.0, 2.0, 3.0, 4.0, 4.0])
    # lower 0 and upper 1 are the min and the max, so finite values are unchanged.
    same = _run({"x": v}, w=_col().winsorize(0, 1))["w"][0]
    np.testing.assert_array_equal(same, v[0])


def test_winsorize_respects_mask_groups_and_missing():
    # Group 0 eligible values are 1 and 2 (100 is masked). upper 0.5 is their midpoint, so 2 clips to 1.5.
    # Group 1 is 3 and 50. upper 0.5 is halfway from 3 to 50, so 50 clips to 26.5.
    v = np.array([[1.0, 100.0, 2.0, 3.0, 50.0, np.nan]])
    g = np.array([[0, 0, 0, 1, 1, 0]])
    mask = np.array([[True, False, True, True, True, True]])
    out = _run(
        {"x": v, "g": g, "m": mask},
        w=_col().winsorize(0.0, 0.5, mask=ff.Column("m", ff.Filter), groupby=ff.Column("g", ff.Classifier)),
    )["w"][0]
    np.testing.assert_array_equal(out, [1.0, np.nan, 1.5, 3.0, 26.5, np.nan])
    # A missing group code is dropped, same as the other cross-sectional reductions.
    g2 = np.array([[0, 0, -1]])
    dropped = _run(
        {"x": np.array([[1.0, 5.0, 9.0]]), "g": g2},
        w=_col().winsorize(0, 1, groupby=ff.Column("g", ff.Classifier)),
    )["w"][0]
    np.testing.assert_array_equal(dropped, [1.0, 5.0, np.nan])


def test_winsorize_rejects_bad_bounds():
    c = _col()
    with pytest.raises(ValueError):
        c.winsorize(0.8, 0.2)
    with pytest.raises(ValueError):
        c.winsorize(-0.1, 1)
    with pytest.raises(ValueError):
        c.winsorize(0, 1.5)
    with pytest.raises(ValueError):
        c.winsorize(True, 1)  # type: ignore[arg-type]


def test_clip_is_elementwise_and_keeps_missing():
    v = np.array([[-1.0, 0.5, 2.0, np.nan, np.inf, -np.inf]])
    out = _run({"x": v}, c=_col().clip(0, 1))["c"][0]
    np.testing.assert_array_equal(out, [0.0, 0.5, 1.0, np.nan, 1.0, 0.0])
    # A point already inside the interval is unchanged, including the sign of zero.
    same = _run({"x": np.array([[-0.0, 3.0]])}, c=_col().clip(-1, 4))["c"][0]
    assert same[0] == 0.0 and same[1] == 3.0
    with pytest.raises(ValueError):
        _col().clip(1, 0)
    with pytest.raises(ValueError):
        _col().clip(np.nan, 1)
    with pytest.raises(ValueError):
        _col().clip(True, 1)  # type: ignore[arg-type]


def test_percentile_between_uses_ordinal_rank_over_count():
    # Ranks 1..5, percentiles 0.2, 0.4, 0.6, 0.8, 1. Bounds are inclusive.
    v = np.array([[10.0, 1.0, 3.0, 8.0, 5.0]])
    # values: 1, 3, 5, 8, 10 at columns 1, 2, 4, 3, 0
    out = _run({"x": v}, p=_col().percentile_between(0.4, 0.8))["p"][0]
    np.testing.assert_array_equal(out, [False, False, True, True, True])
    # The whole range keeps every finite asset. A NaN is not in the range.
    wide = _run({"x": np.array([[1.0, np.nan, 3.0]])}, p=_col().percentile_between(0, 1))["p"][0]
    np.testing.assert_array_equal(wide, [True, False, True])


def test_percentile_between_is_per_group_and_honors_mask():
    # Group 0 values 1, 2, 3 → percentiles 1/3, 2/3, 1. Group 1 values 10, 30 → 0.5, 1.
    v = np.array([[1.0, 3.0, 2.0, 10.0, 30.0]])
    g = np.array([[0, 0, 0, 1, 1]])
    out = _run(
        {"x": v, "g": g},
        p=_col().percentile_between(0.5, 1.0, groupby=ff.Column("g", ff.Classifier)),
    )["p"][0]
    np.testing.assert_array_equal(out, [False, True, True, True, True])
    # Masked assets are not ranked and fail the screen.
    mask = np.array([[True, False, True, True]])
    screened = _run(
        {"x": np.array([[1.0, 100.0, 2.0, 3.0]]), "m": mask},
        p=_col().percentile_between(0, 1, mask=ff.Column("m", ff.Filter)),
    )["p"][0]
    np.testing.assert_array_equal(screened, [True, False, True, True])
    c = _col()
    with pytest.raises(ValueError):
        c.percentile_between(0.8, 0.2)
    with pytest.raises(ValueError):
        c.percentile_between(-0.01, 1)


def test_quantiles_are_equal_count_buckets_from_the_bottom():
    # Eight assets, four buckets: two each, lowest values are code 0.
    v = np.array([[8.0, 1.0, 3.0, 4.0, 2.0, 7.0, 5.0, 6.0]])
    labels = _run({"x": v}, q=_col().quantiles(4))["q"][0]
    # sorted values 1,2,3,4,5,6,7,8 → codes 0,0,1,1,2,2,3,3
    # columns:        1,4,2,3,6,7,5,0
    np.testing.assert_array_equal(labels, [3, 0, 1, 1, 0, 3, 2, 2])
    # Ties break by column order, the same rule as ordinal rank.
    tied = _run({"x": np.array([[1.0, 2.0, 2.0, 3.0]])}, q=_col().quantiles(2))["q"][0]
    np.testing.assert_array_equal(tied, [0, 0, 1, 1])
    # Fewer assets than buckets leaves some codes unused. Missing stays -1.
    sparse = _run({"x": np.array([[5.0, 1.0, np.nan]])}, q=_col().quantiles(4))["q"][0]
    np.testing.assert_array_equal(sparse, [2, 0, -1])


def test_deciles_and_quintiles_match_quantiles():
    v = np.arange(1, 11, dtype=np.float64).reshape(1, 10)
    out = _run({"x": v}, d=_col().deciles(), q=_col().quintiles(), n=_col().quantiles(10))
    np.testing.assert_array_equal(out["d"][0], np.arange(10))
    np.testing.assert_array_equal(out["q"][0], np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4]))
    np.testing.assert_array_equal(out["d"], out["n"])
    x = _col()
    graph = ff.compile_pipeline(ff.Pipeline({"a": x.deciles(), "b": x.quantiles(10), "c": x.quintiles()}))
    nodes = [t for t in graph.order if type(t).__name__ == "Quantiles"]
    assert len(nodes) == 2  # deciles and quantiles(10) are one node
    with pytest.raises(ValueError):
        x.quantiles(0)
    with pytest.raises(ValueError):
        x.quantiles(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        x.quantiles(2.5)  # type: ignore[arg-type]


def test_quantile_labels_follow_groups_and_masks():
    v = np.array([[1.0, 4.0, 2.0, 10.0, 30.0]])
    g = np.array([[0, 0, 0, 1, 1]])
    # Group 0 sorted 1, 2, 4 → two buckets floor((r-1)*2/3) = 0, 0, 1.
    # Group 1 sorted 10, 30 → 0, 1.
    labels = _run(
        {"x": v, "g": g},
        q=_col().quantiles(2, groupby=ff.Column("g", ff.Classifier)),
    )["q"][0]
    np.testing.assert_array_equal(labels, [0, 1, 0, 0, 1])
    mask = np.array([[True, False, True, True]])
    masked = _run(
        {"x": np.array([[1.0, 9.0, 2.0, 3.0]]), "m": mask},
        q=_col().quantiles(2, mask=ff.Column("m", ff.Filter)),
    )["q"][0]
    # Eligible 1, 2, 3. 9 is masked and does not take a bucket.
    np.testing.assert_array_equal(masked, [0, -1, 0, 1])
    # Membership in the bottom bucket is a filter and agrees with the codes.
    bottom = _run({"x": v}, f=_col().quintiles().eq(0))["f"][0]
    codes = _run({"x": v}, q=_col().quintiles())["q"][0]
    np.testing.assert_array_equal(bottom, codes == 0)


def test_rank_methods_break_ties_as_named():
    # Values 5, 1, 1, 4. The two 1s occupy ordinal ranks 1 and 2.
    v = np.array([[5.0, 1.0, 1.0, 4.0]])
    out = _run(
        {"x": v},
        ordinal=_col().rank(),
        named=_col().rank(method="ordinal"),
        average=_col().rank(method="average"),
        min=_col().rank(method="min"),
        max=_col().rank(method="max"),
        dense=_col().rank(method="dense"),
    )
    np.testing.assert_array_equal(out["ordinal"][0], [4, 1, 2, 3])
    np.testing.assert_array_equal(out["named"][0], out["ordinal"][0])
    np.testing.assert_array_equal(out["average"][0], [4, 1.5, 1.5, 3])
    np.testing.assert_array_equal(out["min"][0], [4, 1, 1, 3])
    np.testing.assert_array_equal(out["max"][0], [4, 2, 2, 3])
    np.testing.assert_array_equal(out["dense"][0], [3, 1, 1, 2])
    # Default stays ordinal, including the column-order tie break the kernel already had.
    legacy = np.array([3.0, 1.0, np.nan, 2.0, 2.0, 5.0])
    got = _run({"x": legacy.reshape(1, -1)}, r=_col().rank())["r"][0]
    np.testing.assert_array_equal(got, K.cs_rank(legacy, None, None))
    # Descending average: the two 1s share the high ranks 3 and 4.
    desc = _run({"x": v}, r=_col().rank(method="average", ascending=False))["r"][0]
    np.testing.assert_array_equal(desc, [1, 3.5, 3.5, 2])


def test_rank_methods_are_per_group_and_reject_unknown_names():
    v = np.array([[5.0, 5.0, 1.0, 2.0]])
    g = np.array([[0, 0, 1, 1]])
    out = _run(
        {"x": v, "g": g},
        dense=_col().rank(method="dense", groupby=ff.Column("g", ff.Classifier)),
        average=_col().rank(method="average", groupby=ff.Column("g", ff.Classifier)),
    )
    np.testing.assert_array_equal(out["dense"][0], [1, 1, 1, 2])
    np.testing.assert_array_equal(out["average"][0], [1.5, 1.5, 1, 2])
    x = _col()
    graph = ff.compile_pipeline(ff.Pipeline({"a": x.rank(), "b": x.rank(method="ordinal")}))
    ranks = [t for t in graph.order if getattr(t, "how", None) == "rank"]
    assert len(ranks) == 1
    with pytest.raises(ValueError):
        x.rank(method="first")


def test_isfinite_and_isnan():
    v = np.array([[1.0, np.nan, np.inf, -np.inf, 0.0]])
    out = _run({"x": v}, finite=_col().isfinite(), nan=_col().isnan(), null=_col().isnull())
    np.testing.assert_array_equal(out["finite"][0], [True, False, False, False, True])
    np.testing.assert_array_equal(out["nan"][0], [False, True, False, False, False])
    np.testing.assert_array_equal(out["nan"], out["null"])
    # notnull is true for infinities. isfinite is not.
    present = _run({"x": v}, p=_col().notnull())["p"][0]
    np.testing.assert_array_equal(present, [True, False, True, True, True])
    x = _col()
    graph = ff.compile_pipeline(ff.Pipeline({"a": x.isnull(), "b": x.isnan()}))
    assert len([t for t in graph.order if type(t).__name__ == "IsNull"]) == 1


def test_min_periods_default_matches_the_strict_window():
    x = np.array([[1.0], [np.nan], [3.0], [4.0], [5.0]])
    strict = _run(
        {"x": x},
        s=_col().rolling_sum(3),
        m=_col().rolling_mean(3),
        v=_col().rolling_var(3),
        c=_col().rolling_count(3),
    )
    same = _run(
        {"x": x},
        s=_col().rolling_sum(3, min_periods=3),
        m=_col().rolling_mean(3, min_periods=3),
        v=_col().rolling_var(3, min_periods=3),
        c=_col().rolling_count(3, min_periods=3),
    )
    for name in strict:
        np.testing.assert_array_equal(strict[name], same[name])
    # The NaN poisons every window that contains it. The last window is complete.
    np.testing.assert_array_equal(strict["s"][:, 0], [np.nan, np.nan, np.nan, np.nan, 12.0])


def test_min_periods_skips_missing_values_including_warmup():
    x = np.array([[1.0], [np.nan], [3.0], [4.0], [5.0]])
    out = _run(
        {"x": x},
        s=_col().rolling_sum(3, min_periods=2),
        m=_col().rolling_mean(3, min_periods=2),
        lo=_col().rolling_min(3, min_periods=1),
        c=_col().rolling_count(3, min_periods=2),
        p=_col().rolling_product(3, min_periods=2),
    )
    # Windows of 3, padded on the left. min_periods=2 needs two finite values.
    np.testing.assert_array_equal(out["s"][:, 0], [np.nan, np.nan, 4.0, 7.0, 12.0])
    np.testing.assert_array_equal(out["m"][:, 0], [np.nan, np.nan, 2.0, 3.5, 4.0])
    np.testing.assert_array_equal(out["lo"][:, 0], [1.0, 1.0, 1.0, 3.0, 3.0])
    np.testing.assert_array_equal(out["c"][:, 0], [np.nan, np.nan, 2.0, 2.0, 3.0])
    np.testing.assert_array_equal(out["p"][:, 0], [np.nan, np.nan, 3.0, 12.0, 60.0])
    ref = _skip_reference(x, 3, 2, lambda a: float(np.sum(a)))
    np.testing.assert_array_equal(out["s"], ref)


def test_min_periods_moments_use_the_finite_subset():
    # Last window of 4 is [nan, 3, 5, 7]. Three finite points, median 5, std of 3,5,7.
    x = np.array([[1.0], [np.nan], [3.0], [5.0], [7.0]])
    out = _run(
        {"x": x},
        med=_col().rolling_median(4, min_periods=3),
        q=_col().rolling_quantile(4, 0.5, min_periods=3),
        std=_col().rolling_std(4, min_periods=2),
        var=_col().rolling_var(4, min_periods=2),
        tsr=_col().ts_rank(4, min_periods=3),
    )
    assert out["med"][-1, 0] == 5.0
    assert out["q"][-1, 0] == 5.0
    # sample std of 3, 5, 7 is sqrt(4) = 2. variance is 4.
    assert out["std"][-1, 0] == pytest.approx(2.0)
    assert out["var"][-1, 0] == pytest.approx(4.0)
    # finite values 3, 5, 7 and the newest is 7, so the rank fraction is 1.
    assert out["tsr"][-1, 0] == pytest.approx(1.0)
    # One finite point is not a variance, even when min_periods asks for only one.
    early = _run({"x": x}, v=_col().rolling_var(4, min_periods=1))["v"][:, 0]
    assert np.isnan(early[0])
    # Window of 5 is the whole series. Finite values are 1, 1, 1, 4.
    skew_x = np.array([[1.0], [np.nan], [1.0], [1.0], [4.0]])
    skew = _run({"x": skew_x}, s=_col().rolling_skew(5, min_periods=3))["s"][-1, 0]
    assert skew == pytest.approx(float(pd.Series([1.0, 1.0, 1.0, 4.0]).skew()))
    kurt_x = np.array([[1.0], [2.0], [3.0], [4.0], [np.nan]])
    kurt = _run({"x": kurt_x}, k=_col().rolling_kurtosis(5, min_periods=4))["k"][-1, 0]
    assert kurt == pytest.approx(-1.2)
    mad = _run({"x": kurt_x}, m=_col().rolling_mad(5, min_periods=4))["m"][-1, 0]
    assert mad == 1.0


def test_min_periods_pairwise_corr_cov_and_beta():
    # Pairs (1, 1), (2, 2), and (4, 4). The row where b is missing drops out.
    # Both series move together on the pairs that remain, so corr and beta are 1.
    a = np.array([[1.0], [2.0], [3.0], [4.0]])
    b = np.array([[1.0], [2.0], [np.nan], [4.0]])
    out = _run(
        {"a": a, "b": b},
        corr=_col("a").rolling_corr(_col("b"), 4, min_periods=3),
        cov=_col("a").rolling_cov(_col("b"), 4, min_periods=3),
        beta=_col("a").rolling_beta(_col("b"), 4, min_periods=3),
        strict=_col("a").rolling_corr(_col("b"), 4),
    )
    assert out["corr"][-1, 0] == pytest.approx(1.0)
    assert out["beta"][-1, 0] == pytest.approx(1.0)
    assert np.isnan(out["strict"][-1, 0])
    # Sample covariance of the three pairs (1, 1), (2, 2), (4, 4).
    pairs_a = np.array([1.0, 2.0, 4.0])
    assert out["cov"][-1, 0] == pytest.approx(float(np.cov(pairs_a, pairs_a, ddof=1)[0, 1]))
    # The default beta is still the ratio of the two strict windows.
    beta = _col("a").rolling_beta(_col("b"), 5)
    assert type(beta).__name__ == "BinOp"
    relaxed = _col("a").rolling_beta(_col("b"), 5, min_periods=3)
    assert type(relaxed).__name__ == "Rolling2"
    assert relaxed.how == "beta"


def test_min_periods_on_complete_data_matches_the_default():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(18, 3))
    y = rng.normal(size=(18, 3))
    w = 6
    c, o = _col("x"), _col("y")
    got = _run(
        {"x": x, "y": y},
        s=c.rolling_sum(w, min_periods=1),
        m=c.rolling_mean(w, min_periods=2),
        v=c.rolling_var(w, min_periods=2),
        sd=c.rolling_std(w, min_periods=2),
        lo=c.rolling_min(w, min_periods=1),
        hi=c.rolling_max(w, min_periods=1),
        med=c.rolling_median(w, min_periods=1),
        q=c.rolling_quantile(w, 0.25, min_periods=1),
        sk=c.rolling_skew(w, min_periods=3),
        ku=c.rolling_kurtosis(w, min_periods=4),
        mad=c.rolling_mad(w, min_periods=1),
        n=c.rolling_count(w, min_periods=1),
        p=c.rolling_product(w, min_periods=1),
        tsr=c.ts_rank(w, min_periods=1),
        cov=c.rolling_cov(o, w, min_periods=2),
        corr=c.rolling_corr(o, w, min_periods=2),
        beta=c.rolling_beta(o, w, min_periods=2),
    )
    ref = _run(
        {"x": x, "y": y},
        s=c.rolling_sum(w),
        m=c.rolling_mean(w),
        v=c.rolling_var(w),
        sd=c.rolling_std(w),
        lo=c.rolling_min(w),
        hi=c.rolling_max(w),
        med=c.rolling_median(w),
        q=c.rolling_quantile(w, 0.25),
        sk=c.rolling_skew(w),
        ku=c.rolling_kurtosis(w),
        mad=c.rolling_mad(w),
        n=c.rolling_count(w),
        p=c.rolling_product(w),
        tsr=c.ts_rank(w),
        cov=c.rolling_cov(o, w),
        corr=c.rolling_corr(o, w),
        beta=c.rolling_beta(o, w),
    )
    # A full window (no pad, no missing value) matches the strict kernel bit for
    # bit. The first w - 1 rows still contain the warmup pads; those are skipped
    # and are covered by the warmup test, so they are not part of this check.
    for name in got:
        np.testing.assert_array_equal(got[name][w - 1 :], ref[name][w - 1 :], err_msg=name)


def test_min_periods_validation():
    c = _col()
    with pytest.raises(ValueError):
        c.rolling_sum(5, min_periods=0)
    with pytest.raises(ValueError):
        c.rolling_sum(5, min_periods=6)
    with pytest.raises(ValueError):
        c.rolling_mean(5, min_periods=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c.rolling_std(5, min_periods=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c.rolling_corr(c, 4, min_periods=0)


def test_live_matches_batch_for_the_new_operators():
    x = np.array(
        [
            [1.0, 4.0, np.nan, 2.0],
            [3.0, 1.0, 8.0, 2.0],
            [2.0, np.inf, 5.0, 0.0],
            [10.0, 2.0, 7.0, 6.0],
            [6.0, 5.0, 5.0, 1.0],
            [4.0, np.nan, 9.0, 3.0],
        ]
    )
    y = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, np.nan, 1.0, 0.0],
            [0.5, 1.5, 2.5, 3.5],
            [1.0, 1.0, 1.0, np.nan],
            [3.0, 2.0, 1.0, 0.5],
            [4.0, 3.0, 2.0, 1.0],
        ]
    )
    g = np.tile(np.array([0, 0, 1, 1], dtype=np.int64), (len(x), 1))
    m = np.ones_like(x, dtype=bool)
    m[2, 1] = False
    group = ff.Column("g", ff.Classifier)
    mask = ff.Column("m", ff.Filter)
    c, o = _col("x"), _col("y")
    _assert_live_equals_batch(
        {"x": x, "y": y, "g": g, "m": m},
        win=c.winsorize(0.25, 0.75, mask=mask, groupby=group),
        clip=c.clip(-1, 6),
        pct=c.percentile_between(0.25, 0.75, mask=mask, groupby=group),
        q=c.quantiles(3, mask=mask, groupby=group),
        dec=c.deciles(groupby=group),
        avg=c.rank(method="average", mask=mask, groupby=group),
        dense=c.rank(method="dense", ascending=False),
        finite=c.isfinite(),
        nan=c.isnan(),
        roll=c.rolling_mean(3, min_periods=2),
        corr=c.rolling_corr(o, 4, min_periods=3),
        beta=c.rolling_beta(o, 4, min_periods=2),
        bottom=c.quintiles(groupby=group).eq(0),
    )


def test_kernel_rank_methods_match_the_term():
    v = np.array([3.0, 1.0, np.nan, 2.0, 2.0, 5.0])
    g = np.array([0, 0, 0, 1, 1, -1])
    for method in ("average", "min", "max", "dense"):
        via_term = _run(
            {"x": v.reshape(1, -1), "g": g.reshape(1, -1)},
            r=_col().rank(method=method, groupby=ff.Column("g", ff.Classifier)),
        )["r"][0]
        np.testing.assert_array_equal(via_term, K.cs_rank(v, None, g, True, method))
    with pytest.raises(ValueError):
        K.cs_rank(v, None, None, method="ordinalish")
