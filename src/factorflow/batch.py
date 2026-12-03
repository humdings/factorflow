"""Batch executor: run a compiled pipeline over a whole :class:`~factorflow.panel.Panel`.

Batch and live share kernels. For a windowed term, this module prepends
``window - 1`` missing rows (the warmup) and calls ``compute`` once on the whole
history. The live engine instead calls the same ``compute`` on exactly ``window``
rows and keeps row 0 of the result. The arithmetic is the same; only the slice
of history differs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from factorflow.graph import Graph, Pipeline, compile_pipeline
from factorflow.panel import Panel
from factorflow.terms import Term, _Input


def _pad(x: np.ndarray, rows: int, missing) -> np.ndarray:
    """Prepend ``rows`` copies of ``missing`` so a window of length ``w`` can start at row 0.

    The first ``w - 1`` output rows then see a window that contains the missing
    value and come out missing. That is the warmup. ``rows`` is 0 for a term
    whose window is 1.
    """
    if rows <= 0:
        return x
    pad = np.full((rows, *x.shape[1:]), missing, dtype=x.dtype)
    return np.concatenate([pad, x], axis=0)


def input_array(panel: Panel, t: Term) -> np.ndarray:
    """Read one input term out of a panel.

    Parameters
    ----------
    panel : Panel
        History the pipeline is running on.
    t : Term
        An input term (a :class:`~factorflow.terms.Column` node). ``t.name``
        is the column name.

    Returns
    -------
    ndarray of shape (T, N)
        Contiguous array in the term's dtype.

    Raises
    ------
    KeyError
        If the panel has no column of that name.
    """
    name = t.name  # type: ignore[attr-defined]
    if name not in panel.columns:
        raise KeyError(f"panel has no column {name!r} (needed by the pipeline)")
    return np.ascontiguousarray(panel.columns[name], dtype=t.dtype)


def compute_node(
    t: Term, blocks: list[np.ndarray], prev: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate one term on a whole history.

    Parameters
    ----------
    t : Term
        The node to run. Not an input term.
    blocks : list of ndarray
        One ``(T, N)`` array per input, already aligned to the panel.
    prev : ndarray of shape (N,) or None
        Previous output for a recursive term. Batch starts with ``None``,
        so an EWMA starts at the first finite observation.

    Returns
    -------
    values : ndarray of shape (T, N)
        One output row per panel row.
    last : ndarray of shape (N,) or None
        The last row, kept as recursive state. ``None`` if the term is not
        recursive or the history is empty.

    Notes
    -----
    Row-wise terms (cross-section, EWMA, cumulative) loop one row at a time,
    which is the same loop the live engine runs for a single open row. A
    recursive term may return ``(row, state)`` when the next step needs more
    than the output; that state is what the next row and the live engine see
    as ``prev``. Windowed terms are padded by ``window - 1`` missing rows and
    then handed to ``compute``.
    """
    n_rows = blocks[0].shape[0]
    if t.rowwise:
        out = np.empty(blocks[0].shape, dtype=t.dtype)
        p = prev
        for r in range(n_rows):
            produced = t.compute_row([b[r : r + 1] for b in blocks], p)
            if isinstance(produced, tuple):
                row, p = produced
            else:
                row = produced
                p = row if t.recursive else None
            out[r] = row
        # ``p`` is the recursive state. For an EWMA it is the output row. For
        # a term that returns ``(row, state)`` it is the state, which can have
        # a different shape from the output.
        if t.recursive and n_rows and p is not None:
            return out, np.array(p, copy=True)
        return out, prev
    w = t.window
    padded = [_pad(b, w - 1, inp.missing) for b, inp in zip(blocks, t.inputs, strict=True)]
    return np.asarray(t.compute(padded), dtype=t.dtype), None


@dataclass
class BatchResult:
    """Everything :meth:`BatchEngine.run` computed.

    Parameters
    ----------
    times : ndarray of int64
        Bar ends, nanoseconds UTC. Same as the panel.
    assets : tuple of str
        Asset names, column order.
    values : dict of str to ndarray
        Named pipeline outputs, each ``(T, N)``. These are the full arrays,
        including rows a screen would drop and including warmup NaNs.
    screen : ndarray of bool, shape (T, N), or None
        The pipeline screen, or ``None`` if the pipeline has no screen.
    nodes : dict of Term to ndarray
        Every node's ``(T, N)`` values, including inputs. The live engine
        warms its ring buffers from this.
    recursive_state : dict of Term to ndarray or None
        Last sealed row of each recursive term.

    Examples
    --------
    >>> import numpy as np
    >>> import factorflow as ff
    >>> close = np.arange(6, dtype=float).reshape(3, 2)
    >>> panel = ff.Panel(np.arange(3), ("A", "B"), {"close": close})
    >>> out = ff.BatchEngine().run(ff.Pipeline({"lag": ff.Column("close").shift(1)}), panel)
    >>> out.values["lag"][2].tolist()
    [2.0, 3.0]
    """

    times: np.ndarray
    assets: tuple[str, ...]
    values: dict[str, np.ndarray]
    screen: np.ndarray | None
    nodes: dict[Term, np.ndarray]
    recursive_state: dict[Term, np.ndarray | None]

    def frame(self, open_last: bool = False) -> pl.DataFrame:
        """Stack the screened outputs into a long frame.

        Parameters
        ----------
        open_last : bool, optional
            If ``True``, the last bar is flagged ``is_open``. Use that when the
            last row was an open bar treated as final. Default is ``False``
            (every row sealed).

        Returns
        -------
        polars.DataFrame
            Columns ``ts`` (UTC datetime, ns), ``asset``, ``is_open``, then
            each output. Rows that fail the screen are omitted. With no screen,
            every asset and bar is present.
        """
        t, n = len(self.times), len(self.assets)
        keep = self.screen if self.screen is not None else np.ones((t, n), dtype=bool)
        ti, ai = np.nonzero(keep)
        is_open = np.zeros(ti.shape, dtype=bool)
        if open_last and t:
            is_open = ti == t - 1
        data = {
            "ts": pl.Series(self.times[ti]).cast(pl.Datetime("ns", "UTC")),
            "asset": [self.assets[i] for i in ai],
            "is_open": is_open,
        }
        for k, v in self.values.items():
            data[k] = v[ti, ai]
        return pl.DataFrame(data)


def _check_chunk_rows(chunk_rows: int) -> int:
    """Reject anything that is not a positive integer window of output rows."""
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    return chunk_rows


def _needed_spans(g: Graph, start: int, end: int) -> dict[Term, tuple[int, int]]:
    """Return the output-row span of each node required for result rows ``[start, end)``.

    A windowed node reads ``window - 1`` extra rows of each input. A recursive
    node does not recompute rows before ``start``; those stay in the tail kept
    from the previous chunk, so its inputs are not pulled back past ``start``.
    """
    need: dict[Term, tuple[int, int]] = {}
    roots = list(g.outputs.values())
    if g.screen is not None:
        roots.append(g.screen)
    for root in roots:
        need[root] = (start, end)
    for t in reversed(g.order):
        span = need.get(t)
        if span is None:
            continue
        ts, te = span
        compute_from = max(ts, start) if t.recursive and start > 0 else ts
        back = max(0, compute_from - (t.window - 1))
        for inp in t.inputs:
            prev = need.get(inp)
            if prev is None:
                need[inp] = (back, te)
            else:
                need[inp] = (min(prev[0], back), max(prev[1], te))
    return need


def _window_block(arr: np.ndarray, arr_start: int, ts: int, te: int, w: int, missing) -> np.ndarray:
    """Return the rows ``compute`` needs for output rows ``[ts, te)``.

    The block has length ``te - ts + w - 1``. Rows before the series starts are
    ``missing``, which is the same warmup pad a full-history run prepends.
    """
    a = ts - (w - 1)
    if a >= 0:
        return arr[a - arr_start : te - arr_start]
    pad_n = -a
    body = arr[: te - arr_start]
    pad = np.full((pad_n, arr.shape[1]), missing, dtype=arr.dtype)
    return np.concatenate([pad, body], axis=0)


def _input_slice(panel: Panel, t: Term, start: int, end: int) -> np.ndarray:
    """Read rows ``[start, end)`` of an input column, contiguous and in the term's dtype."""
    name = t.name  # type: ignore[attr-defined]
    if name not in panel.columns:
        raise KeyError(f"panel has no column {name!r} (needed by the pipeline)")
    return np.ascontiguousarray(panel.columns[name][start:end], dtype=t.dtype)


def _tail(arr: np.ndarray, arr_start: int, end: int, keep: int) -> tuple[int, np.ndarray]:
    """Keep the last ``keep`` rows of a span that ends at ``end``."""
    if keep <= 0:
        return end, arr[:0]
    tail_start = max(arr_start, end - keep)
    return tail_start, np.array(arr[tail_start - arr_start :], copy=True)


def _run_chunked(g: Graph, panel: Panel, chunk_rows: int) -> BatchResult:
    """Evaluate ``g`` in slices of ``chunk_rows`` output rows.

    Named outputs and the screen are still full ``(T, N)`` arrays, and they
    match a single-pass run bit for bit. Every other node is kept only as the
    trailing rows a live warm-up would read (``lookback`` rows, at least one
    when the panel is not empty). Recursive terms carry their state across
    chunks. Stateless terms recompute the overlap each chunk from the inputs.
    """
    t_rows = len(panel.times)
    n = len(panel.assets)
    retain = set(g.outputs.values())
    if g.screen is not None:
        retain.add(g.screen)
    full = {t: np.empty((t_rows, n), dtype=t.dtype) for t in retain}
    prev: dict[Term, np.ndarray | None] = {t: None for t in g.order if t.recursive}
    rec_tail: dict[Term, tuple[int, np.ndarray]] = {}
    last_produced: dict[Term, tuple[int, np.ndarray]] = {}

    for start in range(0, t_rows, chunk_rows):
        end = min(t_rows, start + chunk_rows)
        need = _needed_spans(g, start, end)
        produced: dict[Term, tuple[int, np.ndarray]] = {}
        for t in g.order:
            ts, te = need[t]
            if isinstance(t, _Input):
                produced[t] = (ts, _input_slice(panel, t, ts, te))
                continue
            if t.rowwise:
                comp_s = max(ts, start) if t.recursive and start > 0 else ts
                arr = np.empty((te - comp_s, n), dtype=t.dtype)
                blocks = []
                for inp in t.inputs:
                    istart, iarr = produced[inp]
                    blocks.append((istart, iarr))
                p = prev.get(t)
                for offset, r in enumerate(range(comp_s, te)):
                    rows = [iarr[r - istart : r - istart + 1] for istart, iarr in blocks]
                    got = t.compute_row(rows, p)
                    if isinstance(got, tuple):
                        row, p = got
                    else:
                        row = got
                        p = row if t.recursive else None
                    arr[offset] = row
                if t.recursive:
                    prev[t] = None if p is None else np.array(p, copy=True)
                    held = rec_tail.get(t)
                    if held is not None and held[0] < comp_s:
                        exposed = np.concatenate([held[1], arr], axis=0)
                        produced[t] = (held[0], exposed)
                    else:
                        produced[t] = (comp_s, arr)
                    keep = g.lookback[t] - 1
                    rec_tail[t] = _tail(produced[t][1], produced[t][0], te, max(keep, 1))
                else:
                    produced[t] = (comp_s, arr)
            else:
                blocks = []
                for inp in t.inputs:
                    istart, iarr = produced[inp]
                    blocks.append(_window_block(iarr, istart, ts, te, t.window, inp.missing))
                arr = np.asarray(t.compute(blocks), dtype=t.dtype)
                produced[t] = (ts, arr)
            if t in retain:
                ps, parr = produced[t]
                full[t][ps:te] = parr
        last_produced = produced

    nodes: dict[Term, np.ndarray] = {}
    for t in g.order:
        if t in retain:
            nodes[t] = full[t]
            continue
        keep = max(g.lookback[t] - 1, 1 if t_rows else 0)
        ps, parr = last_produced[t]
        _origin, tail = _tail(parr, ps, t_rows, keep)
        nodes[t] = tail
    rec = {t: prev[t] for t in g.order if t.recursive}
    outs = {k: full[v] for k, v in g.outputs.items()}
    screen = full[g.screen] if g.screen is not None else None
    return BatchResult(panel.times, panel.assets, outs, screen, nodes, rec)


class BatchEngine:
    """Run a pipeline on a whole panel in one pass.

    There is no constructor state. :meth:`run` compiles the pipeline if needed
    and evaluates nodes in height order.
    """

    def run(self, pipeline: Pipeline | Graph, panel: Panel, *, chunk_rows: int | None = None) -> BatchResult:
        """Evaluate ``pipeline`` on every row of ``panel``.

        Parameters
        ----------
        pipeline : Pipeline or Graph
            A :class:`~factorflow.graph.Pipeline`, or the graph from
            :func:`~factorflow.graph.compile_pipeline`.
        panel : Panel
            Must contain every input column the pipeline reads.
        chunk_rows : int or None, optional
            When ``None`` (the default), every node is computed in one pass and
            ``result.nodes`` holds the full ``(T, N)`` arrays. A positive integer
            evaluates the history in slices of that many output rows so the
            intermediate arrays stay bounded by the slice plus each window.
            Named outputs and the screen are still the full arrays, and they
            match the default run bit for bit. Other nodes in ``result.nodes``
            are only the trailing rows. An empty panel ignores this and uses
            the single pass.

        Returns
        -------
        BatchResult
            Full ``(T, N)`` outputs. The first ``window - 1`` rows of a
            windowed factor are missing.

        Raises
        ------
        KeyError
            If a required column is absent.
        TypeError
            If a pipeline column is a bare constant. Raised while compiling.
        ValueError
            If ``chunk_rows`` is not a positive integer.
        """
        g = pipeline if isinstance(pipeline, Graph) else compile_pipeline(pipeline)
        if chunk_rows is not None and len(panel.times) > 0:
            return _run_chunked(g, panel, _check_chunk_rows(chunk_rows))
        vals: dict[Term, np.ndarray] = {}
        rec: dict[Term, np.ndarray | None] = {}
        for t in g.order:
            if isinstance(t, _Input):
                vals[t] = input_array(panel, t)
                continue
            out, last = compute_node(t, [vals[i] for i in t.inputs], None)
            vals[t] = out
            if t.recursive:
                rec[t] = last
        outs = {k: vals[v] for k, v in g.outputs.items()}
        screen = vals[g.screen] if g.screen is not None else None
        return BatchResult(panel.times, panel.assets, outs, screen, vals, rec)
