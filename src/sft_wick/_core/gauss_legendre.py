"""Tensor Gauss–Legendre integration on causally ordered diagrams."""

from __future__ import annotations

import inspect
from functools import lru_cache
from math import fsum, isfinite
from typing import Any, Callable, Iterable

import numpy as np

from .causal_times import _causal_bounds, _causal_times, _batch_time_reader
from .eval_guards import _validate_gl_chunk_size
from .kink_geometry import _applied_cut_bounds, _constant_bounds, _kink_constant_cuts, _kink_orientations, _kink_pairs
from .reality import _BatchRealityAccumulator, _finite_or_raise
from .shifted_times import ShiftedBounds, ShiftedDomain
from .spatial import _topological_sort_times


#: Default maximum Gauss-Legendre nodes per batch.  A grid of at most this
#: many nodes is the eager grid; larger grids are evaluated in blocks, which
#: bounds their sample-batch workspace at no measured cost in wall time.
DEFAULT_GL_CHUNK_SIZE = 4096


@lru_cache(maxsize=32)
def _gauss_legendre_unit_rule(n_gauss):
    """Read-only, model-independent 1-D GL rules; never cache tensor grids."""
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(n_gauss)
    u, w = (nodes + 1) / 2, weights / 2
    u.setflags(write=False)
    w.setflags(write=False)
    return u, w


def _gl_tensor_blocks(nodes, weights, n_dimensions, chunk_size):
    """Yield IJ/C-order tensor nodes and weights using bounded workspace.

    Local counters plus mixed-radix offsets avoid a full Cartesian mesh.
    Weight columns are reduced in the same axis order as the eager rule.
    Python offsets keep even very large theoretical grids lazy.
    """
    chunk_size = _validate_gl_chunk_size(chunk_size)
    if chunk_size is None:
        mesh = np.meshgrid(*([nodes] * n_dimensions), indexing="ij")
        u = np.stack([m.ravel() for m in mesh], axis=-1)
        w_mesh = np.meshgrid(*([weights] * n_dimensions), indexing="ij")
        w = np.prod(np.stack([m.ravel() for m in w_mesh], axis=-1), axis=1)
        yield u, w
        return
    n = len(nodes)
    n_points = n**n_dimensions
    for start in range(0, n_points, chunk_size):
        size = min(chunk_size, n_points - start)
        u = np.empty((size, n_dimensions))
        w_columns = np.empty_like(u)
        carry = np.arange(size, dtype=np.intp)
        offset = start
        for axis in reversed(range(n_dimensions)):
            offset, digit = divmod(offset, n)
            shifted = carry + digit
            indices = shifted % n
            carry = shifted // n
            u[:, axis] = nodes[indices]
            w_columns[:, axis] = weights[indices]
        yield u, np.prod(w_columns, axis=1)


def _sum_gl_block_totals(totals: Iterable[float]) -> float:
    """Add GL block totals, agreeing with the eager grid's ``np.sum``.

    Finite totals go to ``math.fsum``, which rounds their sum once.
    Non-finite totals are combined by floating-point addition, which gives
    what the eager sum over the nodes gives: NaN when one is NaN or both
    infinities occur, otherwise the one infinity.  fsum would raise
    ``ValueError`` for ``inf`` and ``-inf`` together.  The weights sum to
    one, so the exact sum of the finite totals cannot exceed the largest
    node value in magnitude and fsum can overflow only within rounding of
    the float range; the floating-point sum over all blocks is returned
    then.  An exception raised while a block is evaluated, an
    ``OverflowError`` from a user callable included, propagates as it
    does from the eager grid, except a ``StopIteration``, which the
    generator over the blocks turns into ``RuntimeError`` (PEP 479).
    """
    finite_sum = 0.0
    special = None

    def finite_totals():
        nonlocal finite_sum, special
        for total in totals:
            if isfinite(total):
                finite_sum += total
                yield total
            else:
                special = total if special is None else special + total

    stream = finite_totals()
    try:
        exact = fsum(stream)
    except OverflowError:
        # fsum detects its own overflow while adding the total just yielded,
        # so the stream is still suspended at that yield.  An OverflowError
        # raised while a block was evaluated has finished the stream instead,
        # and belongs to the caller.
        if inspect.getgeneratorstate(stream) != inspect.GEN_SUSPENDED:
            raise
        for _ in stream:
            pass
        exact = finite_sum
    return exact if special is None else special



class GaussLegendreIntegral:
    """Deterministic integration for a diagram with spatial and time factors."""

    def _sum_kink_pieces(
        self,
        integrate_piece: Callable[..., tuple[float, float]],
        c_kink: bool,
        time_orderings: list,
        fixed_times: dict,
        t_min: float,
        t_ceiling: float,
        lambda_f: float,
        swept: list[str],
        extra_orderings: tuple,
        extra_bounds: tuple,
    ) -> tuple[float, float] | None:
        """The summed ``(value, error)`` of the pieces the time domain splits
        into at its next kink, or ``None`` when no kink is left.

        A split at kink pairs comes first: ordering one pair can give a
        variable two unordered parents, so the pairs are re-detected under
        the orderings added so far, and each pass orders at least one more
        pair.  Then the kinks against a fixed external time, one cut per
        pass: the cut resolves that variable against that time and the
        candidates are a property of the diagram.  So the recursion through
        ``integrate_piece(orderings, cuts)`` terminates.
        """
        if getattr(self.spatial, "time_lags", ()):
            domain = ShiftedDomain(
                self.spatial, reversed(self.spatial.time_integration_vars), swept,
                fixed_times, lambda_f, t_ceiling, t_min,
            )
            kinks = list(self._coupling_kink_pairs)
            if c_kink:
                kinks.extend((a, b) for a, b, _, _ in self.spatial.c_propagators)
            total = error = 0.0
            for panel in domain.panels(kinks):
                value, estimate = integrate_piece((), (), _shifted_panel=panel)
                total += value
                error += estimate
            return total, error
        pairs = self._kink_pairs_under(c_kink, time_orderings, swept=swept)
        if pairs:
            pieces = [
                (tuple(extra_orderings) + extra, extra_bounds)
                for extra in _kink_orientations(
                    self.spatial, pairs, time_orderings, swept=swept
                )
            ]
        else:
            cuts = self._kink_cuts_under(
                c_kink,
                time_orderings,
                fixed_times,
                t_min,
                t_ceiling,
                extra_bounds,
                swept=swept,
                swept_ceiling=lambda_f,
            )
            if not cuts:
                return None
            var, t_star = cuts[0]
            pieces = [
                (extra_orderings, tuple(extra_bounds) + ((var, side, t_star),))
                for side in ("le", "ge")
            ]
        total, total_err = 0.0, 0.0
        for orderings, bounds in pieces:
            val, err = integrate_piece(orderings, bounds)
            total += val
            total_err += err
        return total, total_err

    def _kink_pairs_under(
        self, c_kink: bool, time_orderings, swept=()
    ) -> list[tuple[str, str]]:
        """:func:`_kink_pairs` of this integrand under ``time_orderings``:
        the pairs at which :meth:`integrate_moment_gauss_legendre` and
        :meth:`integrate_moment_nquad` split the time domain.  ``swept``
        names the externals ``integrate_over`` sweeps, which pair like an
        integration variable (:func:`_split_vars`)."""
        return _kink_pairs(
            self.spatial,
            c_kink,
            time_orderings,
            self._coupling_kink_pairs,
            swept=swept,
        )

    def _kink_cuts_under(
        self,
        c_kink: bool,
        time_orderings,
        fixed_times,
        t_min: float,
        t_ceiling: float,
        extra_bounds=(),
        swept=(),
        swept_ceiling=None,
    ) -> list[tuple[str, float]]:
        """:func:`_kink_constant_cuts` of this integrand: the ``(variable,
        time)`` cuts at which :meth:`integrate_moment_gauss_legendre` and
        :meth:`integrate_moment_nquad` split the time domain against an
        external point pinned at a fixed time. A swept external is a variable
        too and may cross a fixed time; its own upper limit is
        ``swept_ceiling`` (the integration ceiling)."""
        if not fixed_times:
            return []
        bounds = _constant_bounds(
            self.spatial,
            time_orderings,
            fixed_times,
            t_min,
            t_ceiling,
            extra_bounds,
            swept=swept,
            swept_ceiling=swept_ceiling,
        )
        return _kink_constant_cuts(
            self.spatial,
            c_kink,
            bounds,
            fixed_times,
            time_orderings,
            self._coupling_kink_pairs,
            extra_bounds,
            swept=swept,
        )

    def integrate_moment_gauss_legendre(
        self,
        lambda_f: float,
        cache,
        t_min: float | None = None,
        direction: Any = 0,
        n_gauss: int = 8,
        positions: dict[str, float] | None = None,
        integrate_over: Any = None,
        external_times: dict[str, float] | None = None,
        _extra_orderings: tuple = (),
        _extra_bounds: tuple = (),
        gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
        *,
        _observe_gl_terms: Callable | None = None,
        _shifted_panel: ShiftedBounds | None = None,
    ) -> tuple[float, float]:
        """Tensor-product Gauss-Legendre quadrature on the causal
        simplex.

        The integrand is kinked where two times that the causal structure
        leaves unordered cross, if they are the two parents of one variable
        (a vertex with several ψ legs at one time), the two ends of a C
        propagator when C has a derivative jump on its time diagonal (white
        noise, a κ² with a ``|Δt|`` cusp, or a closed-form C that sets
        ``has_diagonal_kink`` or, unset, shows the jump to a numerical
        probe; see :func:`_c_has_diagonal_kink`), or two
        time arguments of a coupling callable that sets
        ``has_coincident_time_kinks`` (see
        :func:`_coupling_kink_candidates`).  The domain is then split at
        those diagonals and the results are added.  Each piece is smooth,
        and the convergence in ``n_gauss`` stays exponential instead of
        ``n^-2``.

        Two ends of a kink, two kinds of piece:

        * both ends integration variables: each consistent order of the
          pairs is its own causal sub-simplex (``_extra_orderings``), up to
          ``k!`` pieces for ``k`` mutually unordered times;
        * one end an external point pinned at a fixed time ``t*``: the
          variable's range ``[t_min, min(parents)]`` is cut in two,
          ``[t*, min(parents)]`` and ``[t_min, min(t*, parents)]``
          (``_extra_bounds``, as ``(variable, "le" | "ge", t*)``), two
          pieces per cut.  With every external at one time the cut lies on
          the boundary of the domain and is skipped, so only unequal
          external times pay for it.

        Both repeat inside each piece until no kink is left.

        Mirrors :meth:`integrate_moment_qmc_vectorized` node-for-node
        with the SAME causal-simplex mapping (parents → upper bounds →
        Jacobians) and the SAME vectorised batch path through
        :meth:`PropagatorCache.R_time_batch` and
        :meth:`PropagatorCache.C_at_batch`, but replaces the Sobol
        ``n_samples`` quasi-random nodes with the deterministic
        ``n_gauss^d`` tensor product of 1-D Gauss-Legendre nodes
        (mapped from ``[-1, 1]`` to ``[0, 1]``).

        For smooth integrands (a finite product of exponentials,
        the typical R/C/κ kernel structure) this gives **exponential
        convergence in n_gauss**, outperforming Sobol QMC at
        modest dimensionality.  In particular, demo2's FK channel
        (4D smooth integrand on a causal simplex of area
        ``t_f^2 / 2``) is dominated at large ``t_f`` by a narrow
        peak band of area ``~ σ_t/γ`` near the upper-right corner;
        Sobol QMC under-resolves it unless ``n_samples`` is very large,
        while ``n_gauss=8`` (4096 nodes for d=4) recovers the
        notebook's hand-derived value to ~5 sig figs.

        **Cost trade-off.**  Tensor-product GL scales as
        ``n_gauss^d``: fine for ``d ≤ 5`` (demo2 FK), fast at
        ``d ≤ 4``, and slow at ``d ≥ 7``.  For high-d integrands
        prefer ``method='qmc_vectorized'`` with a large ``n_samples``
        instead.

        Args:
            n_gauss: Number of GL nodes per dimension.  ``n=8`` is
                a good default (handles up to degree-15 polynomial
                exactly).
            positions, integrate_over: Same as
                :meth:`integrate_moment_qmc_vectorized`.
            gl_chunk_size: Positive maximum nodes per batch (default
                :data:`DEFAULT_GL_CHUNK_SIZE`, 4096), or ``None`` for the
                eager tensor grid at any size.  A grid of at most
                ``gl_chunk_size`` nodes is the eager grid.  Larger grids are
                evaluated in blocks: every node and kink piece is kept and
                the sample-batch workspace is bounded, but callback batch
                sizes and floating-point reduction order change, so
                vectorised hooks must return samplewise results independent
                of batch length.

        Returns:
            ``(estimate, 0.0)``.  GL is deterministic, so there is
            no statistical error to report.  The 0.0 mirrors the
            return shape of the QMC variants for downstream code; it is a
            placeholder, not an estimate or certificate of quadrature error
            or convergence.
        """
        gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
        t_min = self._admit(cache, t_min, positions, direction)
        spatial = self.spatial
        int_vars_pf = list(reversed(spatial.time_integration_vars))
        ext_integrated, fixed_times, t_ceiling = self._split_externals(
            integrate_over, lambda_f, external_times
        )
        n_total = len(ext_integrated) + len(int_vars_pf)

        if n_total == 0:
            # No integration variables, but callable couplings can still be
            # dynamic after R-absorption aliases their legs to fixed externals.
            val = self._evaluate_zero_dimensional(
                lambda_f,
                cache,
                direction=direction,
                positions=positions,
                external_times=external_times,
            )
            return (val, 0.0)

        time_orderings = list(spatial.time_orderings) + list(_extra_orderings)
        c_kink = _shifted_panel is None and self._c_kink_at(
            cache, t_min, t_ceiling, positions, direction
        )
        split = None if _shifted_panel is not None else self._sum_kink_pieces(
            lambda orderings, cuts, **panel: self.integrate_moment_gauss_legendre(
                lambda_f,
                cache,
                t_min=t_min,
                direction=direction,
                n_gauss=n_gauss,
                positions=positions,
                integrate_over=ext_integrated,
                external_times=external_times,
                _extra_orderings=orderings,
                _extra_bounds=cuts,
                **panel,
                gl_chunk_size=gl_chunk_size,
                **({} if _observe_gl_terms is None else {
                    "_observe_gl_terms": _observe_gl_terms,
                }),
            ),
            c_kink,
            time_orderings,
            fixed_times,
            t_min,
            t_ceiling,
            lambda_f,
            ext_integrated,
            _extra_orderings,
            _extra_bounds,
        )
        if split is not None:
            return split
        if _extra_orderings:
            int_vars_pf = list(
                reversed(
                    _topological_sort_times(
                        tuple(spatial.time_integration_vars), time_orderings
                    )
                )
            )

        u_1d, w_1d = _gauss_legendre_unit_rule(n_gauss)
        if gl_chunk_size is not None and int(n_gauss) ** n_total <= gl_chunk_size:
            gl_chunk_size = None  # one block is the eager grid

        # The causal mapping of the QMC path, with this piece's orderings
        # and cuts.
        bounds = _shifted_panel or _causal_bounds(
            spatial,
            int_vars_pf,
            ext_integrated,
            fixed_times,
            lambda_f,
            t_ceiling,
            t_min,
            orderings=time_orderings,
            cuts=_applied_cut_bounds(
                spatial, time_orderings, _extra_bounds, swept=ext_integrated
            ),
        )
        columns = {var: i for i, var in enumerate(ext_integrated + int_vars_pf)}
        where = "DiagramIntegrand.integrate_moment_gauss_legendre"
        lookup_C = self._c_lookup(cache, positions, direction, where)
        leg_x = (
            None
            if self.dynamic_coupling is None
            else self._leg_positions(positions, direction, where=where)
        )

        # One accumulator per final kink/causal leaf, matching the eager
        # batch's phase scope; no second evaluation of user callables.
        reality = (
            _BatchRealityAccumulator()
            if gl_chunk_size is not None and self.dynamic_coupling is not None
            else None
        )

        def evaluate_nodes(u, node_weights):
            times_arr, jacobians = _causal_times(bounds, u, columns)
            time_of = _batch_time_reader(
                times_arr, columns, fixed_times, lambda_f, spatial.equal_time_aliases, spatial.time_lags
            )
            values = self._values_at(
                cache,
                time_of,
                jacobians,
                lookup_C,
                leg_x,
                tag=" (dynamic coupling, gauss-legendre)",
                reality=reality,
            )
            # Each tensor-product node carries weight ``w_i = prod_d w_1d[i_d]``,
            # so the integral on the unit cube is a weighted sum, not the QMC
            # mean.  ``values`` already includes the causal-simplex Jacobian.
            weighted = values * node_weights
            if _observe_gl_terms is not None:
                _observe_gl_terms(weighted, n_total, values)
            return float(np.sum(weighted))

        blocks = _gl_tensor_blocks(u_1d, w_1d, n_total, gl_chunk_size)
        if gl_chunk_size is None:
            u, w = next(blocks)
            estimate = evaluate_nodes(u, w)
        else:
            estimate = _sum_gl_block_totals(evaluate_nodes(u, w) for u, w in blocks)
        if reality is not None:
            reality.validate()
        return (_finite_or_raise(estimate, " (gauss-legendre)"), 0.0)
