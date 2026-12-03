"""Terms: the immutable, hashable nodes of a factor graph.

A term declares its ``inputs``, a ``window`` (how many rows of each input one output row
needs) and how to compute. Three kinds:

* :class:`Factor`, float64 (NaN = missing)
* :class:`Filter`, bool (False = excluded)
* :class:`Classifier`, int64 group codes (-1 = missing)

Every term implements ``compute(blocks, prev)``: ``blocks[i]`` holds ``T_in`` rows of input
``i`` and the result has ``T_in - window + 1`` rows. Batch calls it on the whole history,
live calls it on exactly ``window`` rows. Row-wise terms (cross-sectional, recursive) are
looped one row at a time in both executors, so both run identical code on identical data.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np

from factorflow import kernels as K

Scalar = int | float | bool


class Term:
    """A node in a factor graph.

    Terms are immutable. Two terms are the same computation when their class,
    ``params``, ``window``, and input identities match; the compiler uses that
    as the common-subexpression key. ``==`` is identity, not structural
    equality, so ``close == close`` is not a filter. Value comparisons are
    methods (:meth:`Factor.eq`).

    Subclasses set the class attributes and implement :meth:`compute` or
    :meth:`compute_row`.

    Attributes
    ----------
    kind : str
        ``"factor"``, ``"filter"``, ``"classifier"``, or ``"term"``.
    dtype : type
        Numpy dtype of the output. float64, bool, or int64.
    missing
        Fill used where a value does not exist yet. NaN, ``False``, or ``-1``.
    window : int
        How many input rows one output row needs, including the current row.
        A 5-bar rolling mean has window 5. A 1-bar lag has window 2, because
        the kernel sees the lagged row and the current row.
    columnwise : bool
        ``True`` when output column ``j`` depends only on input column ``j``.
        The live engine may then recompute dirty columns alone.
    rowwise : bool
        ``True`` when both executors loop one row at a time (cross-section
        and EWMA). Those terms implement :meth:`compute_row`.
    recursive : bool
        ``True`` when the term needs its own previous output (EWMA).
    inputs : tuple of Term
        Child nodes. Empty for leaves.
    params : tuple
        Extra identity: window kind, half-life, comparison symbol, constants.
        Must be hashable.
    """

    kind: ClassVar[str] = "term"
    dtype: ClassVar[type] = np.float64
    missing: ClassVar[Any] = np.nan
    window: int = 1
    #: output column j depends only on input column j (so dirty columns can be recomputed alone)
    columnwise: bool = True
    #: computed one row at a time (cross-sectional or recursive) in both executors
    rowwise: bool = False
    #: needs its own previous sealed output (EWMA)
    recursive: bool = False

    inputs: tuple[Term, ...] = ()
    params: tuple = ()

    # -- identity -------------------------------------------------------------------
    def _key(self) -> tuple:
        return (type(self).__name__, self.params, self.window, tuple(id(i) for i in self.inputs))

    def __hash__(self) -> int:
        """Hash the structural key (class, params, window, input identities).

        The hash is cached on the instance. Terms are immutable, so this stays
        valid. A common-subexpression clone that swaps inputs drops the cache.
        """
        cached = self.__dict__.get("_hash")
        if cached is None:
            cached = hash(self._key())
            self.__dict__["_hash"] = cached
        return cached

    def __eq__(self, other: object) -> bool:  # identity semantics; use .eq() for comparisons
        """Return whether ``other`` is this same node.

        Parameters
        ----------
        other : object
            Compared with ``is``, not by value.

        Returns
        -------
        bool
            ``True`` only when ``other`` is this object. Use :meth:`Factor.eq`
            to compare numeric values.
        """
        return self is other

    def __repr__(self) -> str:
        """Return ``ClassName(inputs, params)`` for debugging."""
        args = ", ".join([repr(i) for i in self.inputs] + [repr(p) for p in self.params])
        return f"{type(self).__name__}({args})"

    def compute(self, blocks: Sequence[np.ndarray], prev: np.ndarray | None = None) -> np.ndarray:
        """Evaluate the term on a block of rows.

        Parameters
        ----------
        blocks : sequence of ndarray
            ``blocks[i]`` has shape ``(T_in, N)`` and is input ``i``. For a
            windowed term, ``T_in`` is the padded history in batch and exactly
            ``window`` in live.
        prev : ndarray of shape (N,) or None, optional
            Previous output of a recursive term. Ignored by everyone else.

        Returns
        -------
        ndarray
            Shape ``(T_in - window + 1, N)`` for windowed terms, or ``(T_in, N)``
            when ``window`` is 1. Live keeps row 0 of that array, which is the
            only row when ``T_in == window``.

        Raises
        ------
        NotImplementedError
            The base class does not compute.
        """
        raise NotImplementedError

    def compute_row(
        self, rows: Sequence[np.ndarray], prev: np.ndarray | None
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Evaluate one row of a row-wise term.

        Parameters
        ----------
        rows : sequence of ndarray
            ``rows[i]`` has shape ``(1, N)`` or ``(window, N)``. Row-wise
            terms in this package read the last row.
        prev : ndarray of shape (N,) or None
            Previous sealed output for a recursive term, or ``None`` on the
            first row.

        Returns
        -------
        ndarray of shape (N,), or a tuple of that row and a state array
            The output row. A recursive term whose next step needs more than
            its own output returns ``(row, state)``. The next call receives
            ``state`` as ``prev``. Every other term returns the row alone,
            and a recursive term's row is its state.

        Raises
        ------
        NotImplementedError
            The base class does not compute.
        """
        raise NotImplementedError

    def nonnull(self) -> np.ndarray:  # pragma: no cover - helper for subclasses
        """Return a mask of values that are present.

        Returns
        -------
        ndarray of bool

        Raises
        ------
        NotImplementedError
            Subclasses that need this override it. The engines do not call it.
        """
        raise NotImplementedError


def _lift(x: Term | Scalar) -> Term:
    if isinstance(x, Term):
        return x
    return Constant(x)


def _fraction(q: float) -> float:
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise ValueError("quantile must be a fraction in [0, 1]")
    value = float(q)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("quantile must be a fraction in [0, 1]")
    return value


def _finite_scalar(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _min_periods(w: int, min_periods: int | None) -> int | None:
    """Return a skip count strictly below ``w``, or None for the strict window.

    ``None`` and ``w`` both mean "every value in the window must be present",
    which is the kernel the rolling methods call when this returns None.
    """
    if min_periods is None:
        return None
    if isinstance(min_periods, bool) or not isinstance(min_periods, int):
        raise ValueError("min_periods must be an integer or None")
    if min_periods < 1 or min_periods > w:
        raise ValueError(f"min_periods must be between 1 and {w}")
    if min_periods == w:
        return None
    return min_periods


def _bins(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    return n


_RANK_METHODS = frozenset({"ordinal", "average", "min", "max", "dense"})


# ====================================================================== kinds
class Factor(Term):
    """A floating-point expression. Missing values are NaN.

    Notes
    -----
    Arithmetic and comparisons build new terms; they do not look at data.
    ``close + 1`` is a term you can put in a :class:`~factorflow.graph.Pipeline`.
    Comparisons return a :class:`Filter`. ``==`` on two terms is identity
    (``is``); use :meth:`eq` to compare values.

    Examples
    --------
    >>> import factorflow as ff
    >>> close = ff.Column('close')
    >>> (close.pct_change(1) > 0).kind
    'filter'
    """

    kind = "factor"
    dtype = np.float64
    missing = np.nan

    # arithmetic
    def __add__(self, o):
        """Add a factor or a scalar, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self + o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.add, "+", self, _lift(o))

    def __radd__(self, o):
        """Add a scalar on the left, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self + o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.add, "+", _lift(o), self)

    def __sub__(self, o):
        """Subtract a factor or a scalar, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self - o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.sub, "-", self, _lift(o))

    def __rsub__(self, o):
        """Subtract this factor from a scalar, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self - o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.sub, "-", _lift(o), self)

    def __mul__(self, o):
        """Multiply by a factor or a scalar, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self * o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.mul, "*", self, _lift(o))

    def __rmul__(self, o):
        """Multiply a scalar on the left, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self * o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.mul, "*", _lift(o), self)

    def __truediv__(self, o):
        """Divide by a factor or a scalar, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self / o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.truediv, "/", self, _lift(o))

    def __rtruediv__(self, o):
        """Divide a scalar by this factor, elementwise.

        Parameters
        ----------
        o : Factor or int or float or bool
            The other operand. A number is broadcast to every asset and bar.

        Returns
        -------
        Factor
            ``self / o`` when this factor is on the left, otherwise the reflected form. NaN propagates.
        """
        return BinOp(operator.truediv, "/", _lift(o), self)

    def __neg__(self):
        """Negate every value.

        Returns
        -------
        Factor
            ``-self``. NaN stays NaN.
        """
        return Unary(np.negative, "neg", self)

    def __abs__(self):
        """Take the absolute value.

        Returns
        -------
        Factor
            ``abs(self)``.
        """
        return Unary(np.abs, "abs", self)

    # comparisons -> Filter
    def __lt__(self, o):
        """Test strictly less than.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self < o``. A comparison with NaN is False.
        """
        return Compare(operator.lt, "<", self, _lift(o))

    def __le__(self, o):
        """Test less than or equal.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self <= o``. A comparison with NaN is False.
        """
        return Compare(operator.le, "<=", self, _lift(o))

    def __gt__(self, o):
        """Test strictly greater than.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self > o``. A comparison with NaN is False.
        """
        return Compare(operator.gt, ">", self, _lift(o))

    def __ge__(self, o):
        """Test greater than or equal.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self >= o``. A comparison with NaN is False.
        """
        return Compare(operator.ge, ">=", self, _lift(o))

    def eq(self, o):
        """Test equality of values.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self == o`` as a filter. This is not Python ``==``, which tests node identity.
        """
        return Compare(operator.eq, "==", self, _lift(o))

    def ne(self, o):
        """Test inequality of values.

        Parameters
        ----------
        o : Factor or int or float or bool
            The value to compare against. A number is broadcast.

        Returns
        -------
        Filter
            ``self != o`` as a filter. A comparison with NaN is False.
        """
        return Compare(operator.ne, "!=", self, _lift(o))

    __hash__ = Term.__hash__

    def log(self) -> Factor:
        """Take the natural logarithm.

        Returns
        -------
        Factor
            ``log(self)``. Non-positive inputs are NaN. Computed on full rows so live and batch match.
        """
        return Unary(np.log, "log", self, columnwise=False)

    def sqrt(self) -> Factor:
        """Take the square root.

        Returns
        -------
        Factor
            ``sqrt(self)``. Negative inputs are NaN.
        """
        return Unary(np.sqrt, "sqrt", self)

    def exp(self) -> Factor:
        """Raise ``e`` to this factor.

        Returns
        -------
        Factor
            ``exp(self)``. NaN stays NaN. Overflow is inf. Computed on full
            rows so live and batch take the same path, as :meth:`log` does.
        """
        return Unary(np.exp, "exp", self, columnwise=False)

    def isnull(self) -> Filter:
        """Test for missing values.

        Returns
        -------
        Filter
            True where this factor is NaN.
        """
        return IsNull(self)

    def isnan(self) -> Filter:
        """Test for NaN.

        Returns
        -------
        Filter
            True where this factor is NaN. Infinities are not NaN, so this
            matches :meth:`isnull`.
        """
        return IsNull(self)

    def isfinite(self) -> Filter:
        """Test for finite values.

        Returns
        -------
        Filter
            True where this factor is a finite number. NaN and either
            infinity are False.
        """
        return IsFinite(self)

    def notnull(self) -> Filter:
        """Test for present values.

        Returns
        -------
        Filter
            True where this factor is not NaN.
        """
        return ~IsNull(self)

    def fillna(self, value: float) -> Factor:
        """Replace missing values.

        Parameters
        ----------
        value : float
            Replacement, in the same units as the factor. Applied where the value is NaN.

        Returns
        -------
        Factor
            ``self`` with NaNs replaced by ``value``.
        """
        return FillNa(self, float(value))

    def clip(self, lo: float, hi: float) -> Factor:
        """Clip every value to ``[lo, hi]``.

        Parameters
        ----------
        lo, hi : float
            Inclusive bounds. ``lo`` must be less than or equal to ``hi``.
            Both must be finite numbers.

        Returns
        -------
        Factor
            Values outside the interval are moved to the nearer bound.
            NaN stays NaN. Infinities are clipped.

        Raises
        ------
        ValueError
            If a bound is not a finite number, or ``lo > hi``.
        """
        lower, upper = _finite_scalar("lo", lo), _finite_scalar("hi", hi)
        if lower > upper:
            raise ValueError("clip lo must be <= hi")
        return Clip(self, lower, upper)

    # time series
    def shift(self, n: int = 1) -> Factor:
        """Lag by ``n`` bars.

        Parameters
        ----------
        n : int, optional
            Bars to look back. Default is 1. The first ``n`` rows are NaN.

        Returns
        -------
        Factor
            ``self`` from ``n`` bars earlier.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        return Shift(self, n)

    def delta(self, n: int = 1) -> Factor:
        """Subtract the value from ``n`` bars ago.

        Parameters
        ----------
        n : int, optional
            Bars to look back. Default is 1.

        Returns
        -------
        Factor
            ``self - self.shift(n)``.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        return self - self.shift(n)

    def pct_change(self, n: int = 1) -> Factor:
        """Return the fractional change over ``n`` bars.

        Parameters
        ----------
        n : int, optional
            Bars to look back. Default is 1.

        Returns
        -------
        Factor
            ``self / self.shift(n) - 1``. Dimensionless. NaN when the lagged value is 0 or missing.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        return self / self.shift(n) - 1.0

    def rolling_sum(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling sum.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Minimum number of finite values required in the window. ``None``
            (the default) keeps the strict rule: any missing value makes the
            result missing. An integer from 1 to ``w`` uses only the finite
            values, including the missing warmup before the window is full,
            and returns missing when fewer than ``min_periods`` of them are
            present. Passing ``w`` is the same rule as the default.

        Returns
        -------
        Factor
            the rolling sum.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "sum", min_periods=min_periods)

    def rolling_mean(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling mean.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. ``None`` requires a complete window.
            An integer averages the finite values once that many are present.

        Returns
        -------
        Factor
            the rolling mean.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "mean", min_periods=min_periods)

    def rolling_var(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling sample variance.

        Parameters
        ----------
        w : int
            Window length in bars. Must be at least 2. Divisor is ``count - 1``
            of the values that enter. With the default ``min_periods`` that
            count is ``w``.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. A variance still needs two finite
            values, so a smaller ``min_periods`` does not invent one.

        Returns
        -------
        Factor
            NaN when the window contains a NaN, unless ``min_periods`` allows
            the finite subset.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "var", min_periods=min_periods)

    def rolling_std(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling sample standard deviation.

        Parameters
        ----------
        w : int
            Window length in bars. Must be at least 2. Divisor is ``count - 1``
            of the values that enter.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_var`.

        Returns
        -------
        Factor
            NaN when the window contains a NaN, unless ``min_periods`` allows
            the finite subset.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "std", min_periods=min_periods)

    def rolling_min(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling minimum.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer takes the minimum of
            the finite values.

        Returns
        -------
        Factor
            the rolling minimum.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "min", min_periods=min_periods)

    def rolling_max(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling maximum.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer takes the maximum of
            the finite values.

        Returns
        -------
        Factor
            the rolling maximum.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "max", min_periods=min_periods)

    def rolling_median(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling median.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer takes the median of
            the finite values. An even count averages the two central ones.

        Returns
        -------
        Factor
            The median. An even window averages the two central order statistics.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "median", min_periods=min_periods)

    def rolling_quantile(self, w: int, q: float, *, min_periods: int | None = None) -> Factor:
        """Return a rolling quantile.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        q : float
            Fraction in ``[0, 1]``. ``0`` is the minimum, ``1`` is the maximum,
            and ``0.5`` is the median. A percentile is this fraction times 100.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer takes the quantile of
            the finite values.

        Returns
        -------
        Factor
            The linear quantile of each window.

        Raises
        ------
        ValueError
            If ``w < 1``, ``q`` is outside ``[0, 1]``, or ``min_periods`` is
            not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "quantile", _fraction(q), min_periods=min_periods)

    def rolling_skew(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling bias-adjusted skewness.

        Parameters
        ----------
        w : int
            Window length in bars. Must be at least 3. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. Skewness still needs three finite
            values. The adjustment uses that count, not ``w``.

        Returns
        -------
        Factor
            Fisher-Pearson skewness. A symmetric window is 0. No dispersion is NaN.

        Raises
        ------
        ValueError
            If ``w < 3``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "skew", min_periods=min_periods)

    def rolling_kurtosis(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling bias-adjusted excess kurtosis.

        Parameters
        ----------
        w : int
            Window length in bars. Must be at least 4. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. Kurtosis still needs four finite
            values. The adjustment uses that count, not ``w``.

        Returns
        -------
        Factor
            Excess kurtosis. A normal window is 0. No dispersion is NaN.

        Raises
        ------
        ValueError
            If ``w < 4``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "kurtosis", min_periods=min_periods)

    def rolling_mad(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling median absolute deviation.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer uses the finite values.

        Returns
        -------
        Factor
            Median of the absolute deviation from the window median.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "mad", min_periods=min_periods)

    def rolling_count(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the window length when the window is complete.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. ``None`` returns the float ``w``
            or NaN. An integer returns the number of finite values when that
            number is at least ``min_periods``, otherwise NaN.

        Returns
        -------
        Factor
            The float ``w`` when every value in the window is finite, otherwise
            NaN, unless ``min_periods`` is set. A missing bar inside the default
            window does not reduce the count; it makes the result missing.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "count", min_periods=min_periods)

    def rolling_product(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling product.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer multiplies the finite
            values, oldest to newest.

        Returns
        -------
        Factor
            The product, oldest to newest. Overflow is inf.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "product", min_periods=min_periods)

    def ts_rank(self, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the time-series rank of the current value inside the window.

        Parameters
        ----------
        w : int
            Window length in bars (rows), not calendar time. A window that contains a NaN is NaN.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer ranks the newest value
            among the finite ones and divides by that count. A missing newest
            value is missing.

        Returns
        -------
        Factor
            Fraction of the values in the window less than or equal to the newest
            value. With the default this is in ``(1/w, ..., 1)``.

        Raises
        ------
        ValueError
            If ``w < 1``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling(self, w, "tsrank", min_periods=min_periods)

    def rolling_cov(self, other: Factor, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling sample covariance with ``other``.

        Parameters
        ----------
        other : Factor
            The other series, paired asset by asset.
        w : int
            Window length in bars. Must be at least 2.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_sum`. An integer uses rows where both
            series are finite. Covariance still needs two such rows.

        Returns
        -------
        Factor
            Covariance. NaN if either window contains a NaN, unless
            ``min_periods`` allows the pairwise-complete rows.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling2(self, other, w, "cov", min_periods=min_periods)

    def rolling_corr(self, other: Factor, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling Pearson correlation with ``other``.

        Parameters
        ----------
        other : Factor
            The other series, paired asset by asset.
        w : int
            Window length in bars. Must be at least 2.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_cov`. Both standard deviations are
            taken on the same pairwise-complete rows.

        Returns
        -------
        Factor
            Correlation in ``[-1, 1]``. NaN if a window is constant or contains a NaN,
            unless ``min_periods`` allows the pairwise-complete rows.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        return Rolling2(self, other, w, "corr", min_periods=min_periods)

    def rolling_beta(self, market: Factor, w: int, *, min_periods: int | None = None) -> Factor:
        """Return the rolling regression slope on ``market``.

        Parameters
        ----------
        market : Factor
            The independent series. Usually a market return broadcast to every asset.
        w : int
            Window length in bars. Must be at least 2.
        min_periods : int or None, optional
            Same rule as :meth:`rolling_cov`. ``None`` is the ratio of the two
            strict windows. An integer fits the slope on rows where both series
            are finite.

        Returns
        -------
        Factor
            ``cov(self, market) / var(market)``. NaN when the market window has no variance.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is not an integer in ``1 .. w``.
        """
        if min_periods is None or _min_periods(w, min_periods) is None:
            return Rolling2(self, market, w, "cov") / Rolling(market, w, "var")
        return Rolling2(self, market, w, "beta", min_periods=min_periods)

    def ewm_mean(self, halflife: float) -> Factor:
        """Return the exponentially weighted mean.

        Parameters
        ----------
        halflife : float
            Half-life in bars. Must be positive. A half-life of 1 halves the previous mean each bar.

        Returns
        -------
        Factor
            Recursive mean. A NaN observation keeps the previous mean instead of wiping it.

        Raises
        ------
        ValueError
            If ``halflife <= 0``.
        """
        return EWMMean(self, halflife)

    def ewm_std(self, halflife: float) -> Factor:
        """Return the exponentially weighted standard deviation.

        Parameters
        ----------
        halflife : float
            Half-life in bars. Must be positive. The same half-life as
            :meth:`ewm_mean`.

        Returns
        -------
        Factor
            Square root of the bias-included exponentially weighted variance.
            A NaN observation keeps the previous deviation. The result is NaN
            until two finite observations have been seen.

        Raises
        ------
        ValueError
            If ``halflife <= 0``.
        """
        return EWMStd(self, halflife)

    def cumsum(self) -> Factor:
        """Return the cumulative sum.

        Returns
        -------
        Factor
            The running sum. It starts at the first finite value. A NaN keeps
            the sum instead of wiping it. Overflow is inf and stays inf.
        """
        return Cumulative(self, "sum")

    def cumprod(self) -> Factor:
        """Return the cumulative product.

        Returns
        -------
        Factor
            The running product. It starts at the first finite value. A NaN
            keeps the product. Overflow is inf and stays inf.
        """
        return Cumulative(self, "prod")

    def cummin(self) -> Factor:
        """Return the cumulative minimum.

        Returns
        -------
        Factor
            The smallest finite value seen so far. A NaN keeps the minimum.
        """
        return Cumulative(self, "min")

    def cummax(self) -> Factor:
        """Return the cumulative maximum.

        Returns
        -------
        Factor
            The largest finite value seen so far. A NaN keeps the maximum.
        """
        return Cumulative(self, "max")

    # cross-sectional
    def rank(
        self,
        *,
        mask: Filter | None = None,
        groupby: Classifier | None = None,
        ascending: bool = True,
        method: str = "ordinal",
    ) -> Factor:
        """Rank across assets on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.
        ascending : bool, optional
            ``True`` gives rank 1 to the smallest value. Default is ``True``.
        method : str, optional
            ``ordinal`` (the default) gives tied values distinct ranks and
            breaks the tie by column order, so existing results do not change.
            ``average``, ``min``, and ``max`` give every tied value the mean,
            lowest, or highest of those ordinal ranks. ``dense`` numbers the
            distinct values 1, 2, 3, ... with no gaps.

        Returns
        -------
        Factor
            Ranks inside each group. The default is ``1 .. k`` with ties broken
            by column order.

        Raises
        ------
        ValueError
            If ``method`` is not one of ``ordinal``, ``average``, ``min``,
            ``max``, or ``dense``.
        """
        if method not in _RANK_METHODS:
            raise ValueError("rank method must be 'ordinal', 'average', 'min', 'max', or 'dense'")
        return CrossSection(self, "rank", mask, groupby, ascending, method=method)

    def zscore(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Standardize across assets on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            ``(x - mean) / sample_std`` inside the group. NaN if the group
            has fewer than two values or zero dispersion.
        """
        return CrossSection(self, "zscore", mask, groupby)

    def demean(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Subtract the cross-sectional mean on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            ``x - group mean``. A group of one becomes 0.
        """
        return CrossSection(self, "demean", mask, groupby)

    def mean(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional mean on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The group mean, repeated on every eligible asset. A trailing mean
            is :meth:`rolling_mean`.
        """
        return CrossSection(self, "mean", mask, groupby)

    def sum(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional sum on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The group sum, in column order, repeated on every eligible asset.
        """
        return CrossSection(self, "sum", mask, groupby)

    def median(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional median on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The median of the eligible assets. An even count averages the two
            central values. A trailing median is :meth:`rolling_median`.
        """
        return CrossSection(self, "median", mask, groupby)

    def std(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional sample standard deviation on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Sample standard deviation, divisor ``count - 1``. A group with
            fewer than two values is NaN. Zero dispersion is 0.
        """
        return CrossSection(self, "std", mask, groupby)

    def var(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional sample variance on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Sample variance, divisor ``count - 1``. A group with fewer than
            two values is NaN.
        """
        return CrossSection(self, "var", mask, groupby)

    def min(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional minimum on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The smallest eligible value, repeated on every eligible asset.
        """
        return CrossSection(self, "min", mask, groupby)

    def max(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional maximum on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The largest eligible value, repeated on every eligible asset.
        """
        return CrossSection(self, "max", mask, groupby)

    def quantile(self, q: float, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast a cross-sectional quantile on this bar.

        Parameters
        ----------
        q : float
            Fraction in ``[0, 1]``. ``0.5`` is the median. A percentile is this
            fraction times 100.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The linear quantile of the eligible assets, repeated on each of them.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 1]``.
        """
        return CrossSection(self, "quantile", mask, groupby, q=_fraction(q))

    def skew(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional bias-adjusted skewness on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Fisher-Pearson skewness of the group. Fewer than three values, or
            no dispersion, is NaN.
        """
        return CrossSection(self, "skew", mask, groupby)

    def kurtosis(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional bias-adjusted excess kurtosis on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Excess kurtosis of the group. A normal group is 0. Fewer than four
            values, or no dispersion, is NaN.
        """
        return CrossSection(self, "kurtosis", mask, groupby)

    def mad(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional median absolute deviation on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Median of the absolute deviation from the group median. A group of
            one is 0.
        """
        return CrossSection(self, "mad", mask, groupby)

    def count(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast how many assets entered the cross-section.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The number of eligible assets in the group. An asset that is missing
            or masked is not counted and receives NaN.
        """
        return CrossSection(self, "count", mask, groupby)

    def product(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Factor:
        """Broadcast the cross-sectional product on this bar.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            The product of the eligible values, in column order. Overflow is inf.
        """
        return CrossSection(self, "product", mask, groupby)

    def winsorize(
        self,
        lower: float,
        upper: float,
        *,
        mask: Filter | None = None,
        groupby: Classifier | None = None,
    ) -> Factor:
        """Clip each asset to the cross-sectional quantiles.

        Parameters
        ----------
        lower, upper : float
            Quantile fractions in ``[0, 1]``. ``lower`` must be less than or
            equal to ``upper``. ``0`` is the group minimum and ``1`` is the
            group maximum. Interpolation is linear, the same rule as
            :meth:`quantile`.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Factor
            Each eligible asset, clipped to the group's ``[lower, upper]``
            quantiles. Assets that do not enter the group are NaN.

        Raises
        ------
        ValueError
            If a bound is outside ``[0, 1]``, or ``lower > upper``.
        """
        lo, hi = _fraction(lower), _fraction(upper)
        if lo > hi:
            raise ValueError("winsorize lower bound must be <= upper bound")
        return CrossSection(self, "winsorize", mask, groupby, bounds=(lo, hi))

    def percentile_between(
        self,
        lo: float,
        hi: float,
        *,
        mask: Filter | None = None,
        groupby: Classifier | None = None,
    ) -> Filter:
        """Keep assets whose percentile rank is inside ``[lo, hi]``.

        Parameters
        ----------
        lo, hi : float
            Inclusive bounds, fractions in ``[0, 1]``. ``lo`` must be less than
            or equal to ``hi``. A percentile of 10 is the fraction ``0.10``.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Filter
            True where the asset was ranked and ``lo <= rank / count <= hi``.
            The rank is the ascending ordinal rank (ties break by column order),
            and ``count`` is the size of the group, so the smallest asset is
            ``1 / count`` and the largest is 1. Everyone else is False.

        Raises
        ------
        ValueError
            If a bound is outside ``[0, 1]``, or ``lo > hi``.
        """
        lower, upper = _fraction(lo), _fraction(hi)
        if lower > upper:
            raise ValueError("percentile_between lo must be <= hi")
        return PercentileBetween(self, lower, upper, mask, groupby)

    def quantiles(
        self, n: int, *, mask: Filter | None = None, groupby: Classifier | None = None
    ) -> Classifier:
        """Label assets with equal-count buckets.

        Parameters
        ----------
        n : int
            Number of buckets, at least 1. Codes are ``0 .. n - 1``.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Classifier
            Bucket of each eligible asset. The lowest values are 0. The cut is
            ``(ordinal_rank - 1) * n // count``, so a tie follows ordinal rank
            (the earlier column gets the lower bucket). A group smaller than
            ``n`` leaves some codes unused. Assets that do not enter are ``-1``.

        Raises
        ------
        ValueError
            If ``n`` is not a positive integer.
        """
        return Quantiles(self, _bins(n), mask, groupby)

    def deciles(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Classifier:
        """Label assets with ten equal-count buckets.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Classifier
            :meth:`quantiles` with ``n = 10``.
        """
        return self.quantiles(10, mask=mask, groupby=groupby)

    def quintiles(self, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Classifier:
        """Label assets with five equal-count buckets.

        Parameters
        ----------
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Classifier
            :meth:`quantiles` with ``n = 5``.
        """
        return self.quantiles(5, mask=mask, groupby=groupby)

    def top(self, n: int, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Filter:
        """Keep the ``n`` largest values.

        Parameters
        ----------
        n : int
            How many names to keep, counted inside each group when ``groupby`` is set.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Filter
            True for assets whose descending rank is at most ``n``.
        """
        return self.rank(mask=mask, groupby=groupby, ascending=False) <= n

    def bottom(self, n: int, *, mask: Filter | None = None, groupby: Classifier | None = None) -> Filter:
        """Keep the ``n`` smallest values.

        Parameters
        ----------
        n : int
            How many names to keep, counted inside each group when ``groupby`` is set.
        mask : Filter or None, optional
            Who is eligible. ``None`` uses every finite value. Default is ``None``.
        groupby : Classifier or None, optional
            Group codes. ``None`` is one group. ``-1`` is missing and is dropped. Default is ``None``.

        Returns
        -------
        Filter
            True for assets whose ascending rank is at most ``n``.
        """
        return self.rank(mask=mask, groupby=groupby, ascending=True) <= n


class Filter(Term):
    """A boolean expression. Missing means False, so a missing value fails a screen.

    Notes
    -----
    ``&``, ``|``, and ``~`` combine filters. A bare ``True`` or ``False`` is accepted as the other operand.
    """

    kind = "filter"
    dtype = np.bool_
    missing = False

    def __and__(self, o):
        """Intersect with another filter.

        Parameters
        ----------
        o : Filter or bool
            The other mask. A bool is broadcast to every asset and bar.

        Returns
        -------
        Filter
            Elementwise boolean combination.

        Raises
        ------
        TypeError
            If ``o`` is not a filter or a bool.
        """
        return Logic(np.logical_and, "&", self, _as_filter(o))

    def __rand__(self, o):
        """Intersect, with this filter on the right.

        Parameters
        ----------
        o : Filter or bool
            The other mask. A bool is broadcast to every asset and bar.

        Returns
        -------
        Filter
            Elementwise boolean combination.

        Raises
        ------
        TypeError
            If ``o`` is not a filter or a bool.
        """
        return Logic(np.logical_and, "&", _as_filter(o), self)

    def __or__(self, o):
        """Union with another filter.

        Parameters
        ----------
        o : Filter or bool
            The other mask. A bool is broadcast to every asset and bar.

        Returns
        -------
        Filter
            Elementwise boolean combination.

        Raises
        ------
        TypeError
            If ``o`` is not a filter or a bool.
        """
        return Logic(np.logical_or, "|", self, _as_filter(o))

    def __ror__(self, o):
        """Union, with this filter on the right.

        Parameters
        ----------
        o : Filter or bool
            The other mask. A bool is broadcast to every asset and bar.

        Returns
        -------
        Filter
            Elementwise boolean combination.

        Raises
        ------
        TypeError
            If ``o`` is not a filter or a bool.
        """
        return Logic(np.logical_or, "|", _as_filter(o), self)

    def __invert__(self):
        """Invert the filter.

        Returns
        -------
        Filter
            True where this filter is False, including where it was missing.
        """
        return Not(self)

    def shift(self, n: int = 1) -> Filter:
        """Lag the filter by ``n`` bars.

        Parameters
        ----------
        n : int, optional
            Bars to look back. Default is 1. The first ``n`` rows are False.

        Returns
        -------
        Filter
            This filter from ``n`` bars earlier.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        return ShiftFilter(self, n)

    __hash__ = Term.__hash__


class Classifier(Term):
    """Integer group codes. ``-1`` is missing and is left out of grouped ranks and z-scores.

    Notes
    -----
    Build one with ``Column('sector', Classifier)``. Codes are whatever the caller stored in the panel.
    """

    kind = "classifier"
    dtype = np.int64
    missing = -1

    def eq(self, code: int) -> Filter:
        """Test membership in one code.

        Parameters
        ----------
        code : int
            Group code to match.

        Returns
        -------
        Filter
            True where the classifier equals ``code``.
        """
        return ClassifierEq(self, int(code))

    def isnull(self) -> Filter:
        """Test for a missing group code.

        Returns
        -------
        Filter
            True where the code is ``-1``.
        """
        return ClassifierEq(self, -1)

    __hash__ = Term.__hash__


def _as_filter(o) -> Filter:
    if isinstance(o, Filter):
        return o
    if isinstance(o, bool):
        return ConstFilter(o)
    raise TypeError(f"expected a Filter, got {type(o).__name__}")


# ====================================================================== leaves
class Column:
    """Factory for input columns: ``Column("close")``, ``Column("sector", Classifier)``."""

    _cache: ClassVar[dict[tuple[str, str], Term]] = {}

    def __new__(cls, name: str, kind: type[Term] = Factor) -> Any:  # type: ignore[misc]
        """Return the input term for a panel column.

        Parameters
        ----------
        cls : type
            Ignored. ``Column`` is a factory, not a container.
        name : str
            Column name in the :class:`~factorflow.panel.Panel`.
        kind : type, optional
            :class:`Factor` (default), :class:`Filter`, or :class:`Classifier`.

        Returns
        -------
        Term
            The same node every time for a given ``(name, kind)``.

        Raises
        ------
        KeyError
            If ``kind`` is not one of those three classes.
        """
        key = (name, kind.__name__)
        if key not in cls._cache:
            node_cls = {Factor: FactorInput, Filter: FilterInput, Classifier: ClassifierInput}[kind]
            cls._cache[key] = node_cls(name)
        return cls._cache[key]


class _Input:
    window = 1
    is_input = True

    def __init__(self, name: str):
        """Remember the column name.

        Parameters
        ----------
        name : str
            Panel column this leaf reads.
        """
        self.name = name
        self.params = (name,)

    def __repr__(self) -> str:
        """Return ``kind:name``, for example ``factor:close``.

        Returns
        -------
        str
            A short label.
        """
        return f"{self.kind}:{self.name}"  # type: ignore[attr-defined]

    def compute(self, blocks, prev=None):  # inputs are filled by the executor
        """Reject evaluation. The executors fill input terms from the panel.

        Raises
        ------
        RuntimeError
            Always. Inputs are not computed.
        """
        raise RuntimeError("input terms are not computed")


class FactorInput(_Input, Factor):
    """A float input column. Created by :class:`Column`, not called directly."""

    __hash__ = Term.__hash__


class FilterInput(_Input, Filter):
    """A boolean input column. Created by :class:`Column`, not called directly."""

    __hash__ = Term.__hash__


class ClassifierInput(_Input, Classifier):
    """An integer input column. Created by :class:`Column`, not called directly."""

    __hash__ = Term.__hash__


class BarData:
    """The standard bar fields produced by the bar builders."""

    open: Factor = Column("open")
    high: Factor = Column("high")
    low: Factor = Column("low")
    close: Factor = Column("close")
    volume: Factor = Column("volume")
    dollar: Factor = Column("dollar")
    n_ticks: Factor = Column("n_ticks")
    has_trade: Filter = Column("has_trade", Filter)
    FIELDS: ClassVar[tuple[str, ...]] = ("open", "high", "low", "close", "volume", "dollar", "n_ticks")


class Constant(Factor):
    """A scalar broadcast to every asset (it has no inputs and never changes)."""

    def __init__(self, value: Scalar):
        """Store a scalar that will be broadcast.

        Parameters
        ----------
        value : int or float or bool
            The constant. Stored as float.
        """
        self.value = float(value)
        self.params = (self.value,)

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Reject evaluation. Constants are folded into the parent operator.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("constants are folded into their parents")


class ConstFilter(Filter):
    """A broadcast boolean. Built when a filter is combined with ``True`` or ``False``."""

    def __init__(self, value: bool):
        """Store the boolean.

        Parameters
        ----------
        value : bool
            The constant mask.
        """
        self.value = bool(value)
        self.params = (self.value,)

    __hash__ = Term.__hash__


def _operand(t: Term, blocks: Sequence[np.ndarray], i: int):
    return t.value if isinstance(t, (Constant, ConstFilter)) else blocks[i]


def _real_inputs(*ts: Term) -> tuple[Term, ...]:
    return tuple(t for t in ts if not isinstance(t, (Constant, ConstFilter)))


# ====================================================================== elementwise
class _Elementwise:
    """Mixin: elementwise over inputs; constants are folded."""

    operands: tuple[Term, ...]

    def _args(self, blocks: Sequence[np.ndarray]):
        it = iter(blocks)
        return [t.value if isinstance(t, (Constant, ConstFilter)) else next(it) for t in self.operands]


class BinOp(_Elementwise, Factor):
    """Elementwise arithmetic node. Built by :class:`Factor` operators, not called directly."""

    def __init__(self, fn: Callable, sym: str, a: Term, b: Term):
        """Bind the operator and its two operands.

        Parameters
        ----------
        fn : callable
            The numpy or operator function.
        sym : str
            Symbol stored in the term identity, such as ``'+'``.
        a : Term
            Left operand. A :class:`Constant` is folded in and is not an input.
        b : Term
            Right operand.

        Raises
        ------
        TypeError
            If both operands are constants. Fold those before building a node.
        """
        if isinstance(a, Constant) and isinstance(b, Constant):
            raise TypeError("both operands are constants")
        self.fn, self.operands = fn, (a, b)
        self.inputs = _real_inputs(a, b)
        self.params = (sym, tuple(t.params if isinstance(t, Constant) else ("in",) for t in (a, b)))

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Apply the operator.

        Parameters
        ----------
        blocks : sequence of ndarray
            Inputs that are not constants, in input order. Shape ``(T, N)``.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Float64 result. Divide-by-zero and overflow become NaN, not exceptions.
        """
        a, b = self._args(blocks)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            return np.asarray(self.fn(a, b), dtype=np.float64)


class Unary(Factor):
    """Elementwise unary node, such as ``log``, ``exp``, ``sqrt``, ``neg``, or ``abs``."""

    def __init__(self, fn: Callable, name: str, a: Factor, columnwise: bool = True):
        """Bind the function.

        Parameters
        ----------
        fn : callable
            A numpy ufunc.
        name : str
            Name stored in the term identity.
        a : Factor
            The input.
        columnwise : bool, optional
            ``False`` for ``log`` and ``exp``. Those ufuncs are always computed
            on full rows so live and batch take the same path. Default is ``True``.
        """
        self.fn, self.inputs, self.params = fn, (a,), (name,)
        # transcendental ufuncs may take different SIMD paths for different array lengths,
        # so they are always computed on full rows (never on a column subset).
        self.columnwise = columnwise
        self.rowwise = not columnwise

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Apply the ufunc.

        Parameters
        ----------
        blocks : sequence of ndarray
            The single input.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Float64 result. Domain errors become NaN.
        """
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            return np.asarray(self.fn(blocks[0]), dtype=np.float64)

    def compute_row(self, rows, prev):
        """Apply the ufunc to the last row. Used when ``columnwise`` is False.

        Parameters
        ----------
        rows : sequence of ndarray
            Windows; the last row is evaluated.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of shape (N,)
            One row.
        """
        return self.compute([r[-1] for r in rows])


class FillNa(Factor):
    """Replace NaN with a constant. Built by :meth:`Factor.fillna`."""

    def __init__(self, a: Factor, value: float):
        """Store the input and the fill value.

        Parameters
        ----------
        a : Factor
            The input.
        value : float
            Replacement for NaN.
        """
        self.inputs, self.params, self.value = (a,), (value,), value

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Replace NaNs.

        Parameters
        ----------
        blocks : sequence of ndarray
            The input.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            ``value`` where the input is NaN, otherwise the input.
        """
        x = blocks[0]
        return np.where(np.isnan(x), self.value, x)


class Clip(Factor):
    """Elementwise clip. Built by :meth:`Factor.clip`."""

    def __init__(self, a: Factor, lo: float, hi: float):
        """Store the input and the inclusive bounds.

        Parameters
        ----------
        a : Factor
            The input.
        lo, hi : float
            Inclusive bounds, with ``lo <= hi``.
        """
        self.inputs, self.params = (a,), (lo, hi)
        self.lo, self.hi = lo, hi

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Clip the input.

        Parameters
        ----------
        blocks : sequence of ndarray
            The factor.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Values outside ``[lo, hi]`` moved to the nearer bound. NaN stays NaN.
        """
        return np.clip(blocks[0], self.lo, self.hi)


class Where(_Elementwise, Factor):
    """Conditional choice. Built by :func:`where`."""

    def __init__(self, cond: Filter, a: Factor | Scalar, b: Factor | Scalar):
        """Bind the condition and the two branches.

        Parameters
        ----------
        cond : Filter
            Which branch to take.
        a : Factor or scalar
            Value where ``cond`` is True.
        b : Factor or scalar
            Value where ``cond`` is False.
        """
        la, lb = _lift(a), _lift(b)
        self.operands = (cond, la, lb)
        self.inputs = _real_inputs(cond, la, lb)
        self.params = tuple(t.params if isinstance(t, Constant) else ("in",) for t in (la, lb))

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Select elements.

        Parameters
        ----------
        blocks : sequence of ndarray
            Non-constant operands.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Float64 ``np.where`` result.
        """
        c, a, b = self._args(blocks)
        return np.where(c, a, b).astype(np.float64)


def where(cond: Filter, a: Factor | Scalar, b: Factor | Scalar) -> Factor:
    """Choose ``a`` or ``b`` per element.

    Parameters
    ----------
    cond : Filter
        Where to take ``a``. False, including a missing filter, takes ``b``.
    a : Factor or int or float or bool
        Value where ``cond`` is True.
    b : Factor or int or float or bool
        Value where ``cond`` is False.

    Returns
    -------
    Factor
        ``a`` or ``b``, as float64.

    Examples
    --------
    >>> import factorflow as ff
    >>> ff.where(ff.Column('close') > 0, 1, 0).kind
    'factor'
    """
    return Where(cond, a, b)


class Compare(_Elementwise, Filter):
    """Elementwise comparison. Built by :class:`Factor` comparisons."""

    def __init__(self, fn: Callable, sym: str, a: Term, b: Term):
        """Bind the comparison.

        Parameters
        ----------
        fn : callable
            The comparison function.
        sym : str
            Symbol stored in the identity, such as ``'<'``.
        a : Term
            Left side.
        b : Term
            Right side.
        """
        self.fn, self.operands = fn, (a, b)
        self.inputs = _real_inputs(a, b)
        self.params = (sym, tuple(t.params if isinstance(t, Constant) else ("in",) for t in (a, b)))

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Compare the operands.

        Parameters
        ----------
        blocks : sequence of ndarray
            Non-constant operands.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            False where a comparison involves NaN.
        """
        a, b = self._args(blocks)
        with np.errstate(invalid="ignore"):
            return np.asarray(self.fn(a, b), dtype=np.bool_)


class Logic(_Elementwise, Filter):
    """Elementwise ``and`` or ``or`` of two filters."""

    def __init__(self, fn: Callable, sym: str, a: Filter, b: Filter):
        """Bind the boolean operator.

        Parameters
        ----------
        fn : callable
            ``np.logical_and`` or ``np.logical_or``.
        sym : str
            ``'&'`` or ``'|'``.
        a : Filter
            Left filter.
        b : Filter
            Right filter.
        """
        self.fn, self.operands = fn, (a, b)
        self.inputs = _real_inputs(a, b)
        self.params = (sym, tuple(t.params if isinstance(t, ConstFilter) else ("in",) for t in (a, b)))

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Combine the filters.

        Parameters
        ----------
        blocks : sequence of ndarray
            Non-constant operands.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            The combination.
        """
        a, b = self._args(blocks)
        return np.asarray(self.fn(a, b), dtype=np.bool_)


class Not(Filter):
    """Negation of a filter. Built by ``~``."""

    def __init__(self, a: Filter):
        """Store the filter to invert.

        Parameters
        ----------
        a : Filter
            The input.
        """
        self.inputs = (a,)

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Invert the mask.

        Parameters
        ----------
        blocks : sequence of ndarray
            The filter.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            The logical not.
        """
        return ~blocks[0]


class IsNull(Filter):
    """NaN test. Built by :meth:`Factor.isnull`."""

    def __init__(self, a: Factor):
        """Store the factor to test.

        Parameters
        ----------
        a : Factor
            The input.
        """
        self.inputs = (a,)

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Test for NaN.

        Parameters
        ----------
        blocks : sequence of ndarray
            The factor.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            True where the input is NaN.
        """
        return np.isnan(blocks[0])


class IsFinite(Filter):
    """Finite-value test. Built by :meth:`Factor.isfinite`."""

    def __init__(self, a: Factor):
        """Store the factor to test.

        Parameters
        ----------
        a : Factor
            The input.
        """
        self.inputs = (a,)

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Test for a finite number.

        Parameters
        ----------
        blocks : sequence of ndarray
            The factor.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            True where the input is finite. NaN and either infinity are False.
        """
        return np.isfinite(blocks[0])


class ClassifierEq(Filter):
    """Membership test. Built by :meth:`Classifier.eq` and :meth:`Classifier.isnull`."""

    def __init__(self, a: Classifier, code: int):
        """Store the classifier and the code.

        Parameters
        ----------
        a : Classifier
            The input.
        code : int
            Code to match. ``-1`` tests for missing.
        """
        self.inputs, self.params, self.code = (a,), (code,), code

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Compare codes.

        Parameters
        ----------
        blocks : sequence of ndarray
            The classifier, int64.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            True where the code equals ``self.code``.
        """
        return blocks[0] == self.code


# ====================================================================== time series
_ROLLING = {
    "sum": K.wsum,
    "mean": K.wmean,
    "var": K.wvar,
    "std": K.wstd,
    "min": K.wmin,
    "max": K.wmax,
    "median": K.wmedian,
    "skew": K.wskew,
    "kurtosis": K.wkurtosis,
    "mad": K.wmad,
    "count": K.wcount,
    "product": K.wprod,
    "tsrank": K.wtsrank,
}
_ROLLING_MIN = {"var": 2, "std": 2, "skew": 3, "kurtosis": 4}
_CROSS = {
    "mean": K.cs_mean,
    "sum": K.cs_sum,
    "median": K.cs_median,
    "std": K.cs_std,
    "var": K.cs_var,
    "min": K.cs_min,
    "max": K.cs_max,
    "skew": K.cs_skew,
    "kurtosis": K.cs_kurtosis,
    "mad": K.cs_mad,
    "count": K.cs_count,
    "product": K.cs_product,
}


class Rolling(Factor):
    """A one-input rolling window. Built by the ``rolling_*`` and :meth:`Factor.ts_rank` methods."""

    def __init__(self, a: Factor, w: int, how: str, q: float | None = None, min_periods: int | None = None):
        """Store the input, the window, and which reduction to run.

        Parameters
        ----------
        a : Factor
            The input.
        w : int
            Window length in bars.
        how : str
            One of ``sum``, ``mean``, ``var``, ``std``, ``min``, ``max``,
            ``median``, ``quantile``, ``skew``, ``kurtosis``, ``mad``,
            ``count``, ``product``, ``tsrank``.
        q : float or None, optional
            Quantile fraction. Required when ``how`` is ``quantile``.
        min_periods : int or None, optional
            Skip count. ``None`` and ``w`` keep the strict window. Stored only
            when it is strictly below ``w``, so the default term is unchanged.

        Raises
        ------
        ValueError
            If ``w`` is below the minimum for ``how``, a quantile is missing,
            or ``min_periods`` is out of range.
        """
        need = _ROLLING_MIN.get(how, 1)
        if w < need:
            raise ValueError(f"rolling_{how} needs a window >= {need}")
        mp = _min_periods(int(w), min_periods)
        if how == "quantile":
            if q is None:
                raise ValueError("rolling_quantile needs a quantile")
            q = float(q)
            self.params = (how, q) if mp is None else (how, q, mp)
        else:
            self.params = (how,) if mp is None else (how, mp)
        self.inputs, self.window, self.how, self.q = (a,), int(w), how, q
        self.min_periods = mp

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Run the windowed kernel.

        Parameters
        ----------
        blocks : sequence of ndarray
            The input, shape ``(T_in, N)``.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of shape (T_in - w + 1, N)
            The reduction. Same function batch and live call.
        """
        if self.min_periods is not None:
            if self.how == "quantile":
                if self.q is None:  # pragma: no cover - the constructor rejects this
                    raise ValueError("rolling_quantile needs a quantile")
                return K.wapply(blocks[0], self.window, "quantile", self.min_periods, self.q)
            return K.wapply(blocks[0], self.window, self.how, self.min_periods)
        if self.how == "quantile":
            if self.q is None:  # pragma: no cover - the constructor rejects this
                raise ValueError("rolling_quantile needs a quantile")
            return K.wquantile(blocks[0], self.window, self.q)
        return _ROLLING[self.how](blocks[0], self.window)


class Rolling2(Factor):
    """A two-input rolling window: covariance or correlation."""

    def __init__(self, a: Factor, b: Factor, w: int, how: str, min_periods: int | None = None):
        """Store the pair and the window.

        Parameters
        ----------
        a : Factor
            Left series.
        b : Factor
            Right series.
        w : int
            Window length in bars.
        how : str
            ``cov``, ``corr``, or ``beta``.
        min_periods : int or None, optional
            Skip count for pairwise-complete rows. ``None`` keeps the strict
            window and is not stored, so the default term is unchanged.

        Raises
        ------
        ValueError
            If ``w < 2``, or ``min_periods`` is out of range.
        """
        if w < 2:
            raise ValueError("a two-input rolling window must be >= 2")
        mp = _min_periods(int(w), min_periods)
        self.inputs, self.window, self.how, self.min_periods = (a, b), int(w), how, mp
        self.params = (how,) if mp is None else (how, mp)

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Run the two-series kernel.

        Parameters
        ----------
        blocks : sequence of ndarray
            The two inputs.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Covariance or correlation, shape ``(T_in - w + 1, N)``.
        """
        if self.min_periods is not None:
            return K.wapply2(blocks[0], blocks[1], self.window, self.how, self.min_periods)
        fn = K.wcov if self.how == "cov" else K.wcorr
        return fn(blocks[0], blocks[1], self.window)


class Shift(Factor):
    """A lag of a factor. Built by :meth:`Factor.shift`."""

    def __init__(self, a: Factor, n: int):
        """Store the lag.

        Parameters
        ----------
        a : Factor
            The input.
        n : int
            Bars to look back. The kernel window is ``n + 1``.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        if n < 1:
            raise ValueError("shift must be >= 1")
        self.inputs, self.window, self.params = (a,), int(n) + 1, ()

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Drop the last ``n`` rows of the block so each output lines up with its lag.

        Parameters
        ----------
        blocks : sequence of ndarray
            The input.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray
            Shape ``(T_in - n, N)``.
        """
        return K.wshift(blocks[0], self.window)


class ShiftFilter(Filter):
    """A lag of a filter. Built by :meth:`Filter.shift`. The leading rows are False, not NaN."""

    def __init__(self, a: Filter, n: int):
        """Store the lag.

        Parameters
        ----------
        a : Filter
            The input.
        n : int
            Bars to look back.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        if n < 1:
            raise ValueError("shift must be >= 1")
        self.inputs, self.window, self.params = (a,), int(n) + 1, ()

    __hash__ = Term.__hash__

    def compute(self, blocks, prev=None):
        """Lag the boolean block.

        Parameters
        ----------
        blocks : sequence of ndarray
            The filter.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool
            The lagged mask. Padding in batch is the filter's missing value, False.
        """
        return K.wshift(blocks[0], self.window).astype(np.bool_)


class EWMMean(Factor):
    """Exponentially weighted mean with a half-life in bars (recursive, O(1) per row)."""

    rowwise = True
    recursive = True

    def __init__(self, a: Factor, halflife: float):
        """Store the half-life and the matching smoothing weight.

        Parameters
        ----------
        a : Factor
            The input.
        halflife : float
            Half-life in bars. Must be positive.

        Raises
        ------
        ValueError
            If ``halflife <= 0``.
        """
        if halflife <= 0:
            raise ValueError("halflife must be > 0")
        self.inputs, self.params = (a,), (float(halflife),)
        self.alpha = K.ewm_alpha(float(halflife))

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Advance the mean by one row.

        Parameters
        ----------
        rows : sequence of ndarray
            The input window. The last row is the new observation.
        prev : ndarray of shape (N,) or None
            Previous mean. ``None`` starts at the observation.

        Returns
        -------
        ndarray of shape (N,)
            The updated mean. A NaN observation keeps ``prev``.
        """
        p = prev if prev is not None else np.full(rows[0].shape[-1], np.nan)
        return K.ewm_step(rows[0][-1], p, self.alpha)


class EWMStd(Factor):
    """Exponentially weighted standard deviation with a half-life in bars."""

    rowwise = True
    recursive = True

    def __init__(self, a: Factor, halflife: float):
        """Store the half-life and the matching smoothing weight.

        Parameters
        ----------
        a : Factor
            The input.
        halflife : float
            Half-life in bars. Must be positive.

        Raises
        ------
        ValueError
            If ``halflife <= 0``.
        """
        if halflife <= 0:
            raise ValueError("halflife must be > 0")
        self.inputs, self.params = (a,), (float(halflife),)
        self.alpha = K.ewm_alpha(float(halflife))

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Advance the deviation by one row.

        Parameters
        ----------
        rows : sequence of ndarray
            The input window. The last row is the new observation.
        prev : ndarray of shape (3, N) or None
            Previous mean, variance, and count. ``None`` starts the series.

        Returns
        -------
        tuple of ndarray
            The standard deviation, shape ``(N,)``, and the state, shape ``(3, N)``.
        """
        return K.ewm_std_step(rows[0][-1], prev, self.alpha)


class Cumulative(Factor):
    """A running sum, product, minimum, or maximum. A missing observation keeps the previous value."""

    rowwise = True
    recursive = True

    def __init__(self, a: Factor, how: str):
        """Store the reduction.

        Parameters
        ----------
        a : Factor
            The input.
        how : str
            ``sum``, ``prod``, ``min``, or ``max``.
        """
        self.inputs, self.params, self.how = (a,), (how,), how

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Advance the running value by one row.

        Parameters
        ----------
        rows : sequence of ndarray
            The input window. The last row is the new observation.
        prev : ndarray of shape (N,) or None
            Previous cumulative value. ``None`` starts at the observation.

        Returns
        -------
        ndarray of shape (N,)
            The updated value. A NaN observation keeps ``prev``.
        """
        return K.cum_step(rows[0][-1], prev, self.how)


# ====================================================================== cross-sectional
class CrossSection(Factor):
    """A reduction across assets on one bar.

    Built by :meth:`Factor.rank`, :meth:`Factor.zscore`, :meth:`Factor.demean`,
    and the other cross-sectional reductions (:meth:`Factor.mean`,
    :meth:`Factor.median`, :meth:`Factor.quantile`, and the rest).

    Notes
    -----
    ``columnwise`` is False: one changed asset recomputes the whole row,
    because every output depends on the group.
    """

    rowwise = True
    columnwise = False

    def __init__(
        self,
        a: Factor,
        how: str,
        mask: Filter | None,
        groupby: Classifier | None,
        ascending: bool = True,
        q: float | None = None,
        *,
        bounds: tuple[float, float] | None = None,
        method: str = "ordinal",
    ):
        """Bind the reduction and the optional mask and groups.

        Parameters
        ----------
        a : Factor
            Values to reduce.
        how : str
            ``rank``, ``zscore``, ``demean``, ``winsorize``, or a broadcast
            statistic such as ``mean``, ``median``, or ``quantile``.
        mask : Filter or None
            Who is eligible.
        groupby : Classifier or None
            Group codes.
        ascending : bool, optional
            Rank direction. Ignored except by rank. Default is ``True``.
        q : float or None, optional
            Quantile fraction when ``how`` is ``quantile``.
        bounds : tuple of float or None, optional
            ``(lower, upper)`` quantile fractions when ``how`` is ``winsorize``.
        method : str, optional
            Rank method. Ignored except by rank. ``ordinal`` is omitted from
            the identity so the default rank term does not change.
        """
        self.how, self.ascending, self.q = how, ascending, q
        self.bounds, self.method = bounds, method
        self.has_mask, self.has_groups = mask is not None, groupby is not None
        ins: list[Term] = [a]
        if mask is not None:
            ins.append(mask)
        if groupby is not None:
            ins.append(groupby)
        self.inputs = tuple(ins)
        extra: object = q if bounds is None else bounds
        self.params = (how, ascending, self.has_mask, self.has_groups, extra)
        if method != "ordinal":
            self.params = (*self.params, method)

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Reduce one cross-section.

        Parameters
        ----------
        rows : sequence of ndarray
            Value, then the mask if any, then the groups if any. The last row of each is used.
        prev : ndarray or None
            Ignored. Cross-sections have no memory.

        Returns
        -------
        ndarray of shape (N,)
            The reduction. Ineligible assets are NaN.
        """
        it = iter(r[-1] for r in rows)
        v = next(it)
        mask = next(it) if self.has_mask else None
        groups = next(it) if self.has_groups else None
        if self.how == "rank":
            return K.cs_rank(v, mask, groups, self.ascending, self.method)
        if self.how == "zscore":
            return K.cs_zscore(v, mask, groups)
        if self.how == "demean":
            return K.cs_demean(v, mask, groups)
        if self.how == "quantile":
            if self.q is None:  # pragma: no cover - the constructor stores a fraction
                raise ValueError("quantile needs a fraction")
            return K.cs_quantile(v, mask, groups, self.q)
        if self.how == "winsorize":
            if self.bounds is None:  # pragma: no cover - winsorize always passes bounds
                raise ValueError("winsorize needs bounds")
            return K.cs_winsorize(v, mask, groups, self.bounds[0], self.bounds[1])
        return _CROSS[self.how](v, mask, groups)


def _masked_inputs(a: Term, mask: Filter | None, groupby: Classifier | None) -> tuple[Term, ...]:
    ins: list[Term] = [a]
    if mask is not None:
        ins.append(mask)
    if groupby is not None:
        ins.append(groupby)
    return tuple(ins)


class PercentileBetween(Filter):
    """A cross-sectional percentile screen. Built by :meth:`Factor.percentile_between`."""

    rowwise = True
    columnwise = False

    def __init__(self, a: Factor, lo: float, hi: float, mask: Filter | None, groupby: Classifier | None):
        """Bind the factor, the inclusive bounds, and the optional mask and groups.

        Parameters
        ----------
        a : Factor
            Values to rank.
        lo, hi : float
            Inclusive percentile bounds, fractions in ``[0, 1]``.
        mask : Filter or None
            Who is eligible.
        groupby : Classifier or None
            Group codes.
        """
        self.lo, self.hi = lo, hi
        self.has_mask, self.has_groups = mask is not None, groupby is not None
        self.inputs = _masked_inputs(a, mask, groupby)
        self.params = (lo, hi, self.has_mask, self.has_groups)

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Screen one cross-section.

        Parameters
        ----------
        rows : sequence of ndarray
            Value, then the mask if any, then the groups if any.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of bool, shape (N,)
            True where the percentile rank is inside the bounds.
        """
        it = iter(r[-1] for r in rows)
        v = next(it)
        mask = next(it) if self.has_mask else None
        groups = next(it) if self.has_groups else None
        return K.cs_percentile_between(v, mask, groups, self.lo, self.hi)


class Quantiles(Classifier):
    """Equal-count buckets. Built by :meth:`Factor.quantiles`."""

    rowwise = True
    columnwise = False

    def __init__(self, a: Factor, n: int, mask: Filter | None, groupby: Classifier | None):
        """Bind the factor, the bucket count, and the optional mask and groups.

        Parameters
        ----------
        a : Factor
            Values to label.
        n : int
            Number of buckets. Codes run from 0 through ``n - 1``.
        mask : Filter or None
            Who is eligible.
        groupby : Classifier or None
            Group codes.
        """
        self.n = n
        self.has_mask, self.has_groups = mask is not None, groupby is not None
        self.inputs = _masked_inputs(a, mask, groupby)
        self.params = (n, self.has_mask, self.has_groups)

    __hash__ = Term.__hash__

    def compute_row(self, rows, prev):
        """Label one cross-section.

        Parameters
        ----------
        rows : sequence of ndarray
            Value, then the mask if any, then the groups if any.
        prev : ndarray or None
            Ignored.

        Returns
        -------
        ndarray of int64, shape (N,)
            Bucket codes. Assets that do not enter the group are ``-1``.
        """
        it = iter(r[-1] for r in rows)
        v = next(it)
        mask = next(it) if self.has_mask else None
        groups = next(it) if self.has_groups else None
        return K.cs_quantile_labels(v, mask, groups, self.n)
