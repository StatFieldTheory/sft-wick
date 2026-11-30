"""Diagram values at quadrature samples, in ordered component summation."""

from __future__ import annotations

from typing import Any, Callable
from types import MethodType

import numpy as np

from .eval_guards import _select_C_batch
from .reality import (
    _BATCH_REALITY_PROJECT, _BatchRealityAccumulator, _isotropic_C,
    _real_batch_or_raise, _real_or_raise,
)
from .spatial import _kept_r_propagators


class ComponentContraction:
    """Select tensor components and fold their products in diagram order."""

    def _values_at(
        self,
        cache: Any,
        time_of: Callable[[str], np.ndarray],
        jacobians: np.ndarray,
        lookup_C: Callable,
        leg_x: dict[str, Any] | None,
        *,
        tag: str,
        couplings: Callable | None = None,
        reality: Any = None,
    ) -> np.ndarray:
        """The integrand at a batch of samples, zero where the Jacobian is.

        Args:
            time_of: ``label -> (n_samples,)`` times, resolving aliases.
            lookup_C: :meth:`_c_lookup`.  The lookup does not depend on the
                component assignment, so it is done once per propagator and
                the assignment loops only select components.
            leg_x: :meth:`_leg_positions` of a callable coupling.
            tag: names the method in the errors of a callable coupling.
            couplings: replaces ``evaluate_at_batch(label_t, label_x)`` of a
                callable coupling.
            reality: the accumulator of a chunked Gauss-Legendre grid.
        """
        n_samples = len(jacobians)
        r_product, r_batches = self._r_batches(cache, time_of, n_samples)
        c_batches = [
            (lookup_C(sp_l, sp_r, time_of(sp_l), time_of(sp_r)), il, ir)
            for sp_l, sp_r, il, ir in self.spatial.c_propagators
        ]
        if self.dynamic_coupling is None:
            values = self._static_values(
                c_batches, r_product, jacobians, r_batches=r_batches
            )
        else:
            label_t = self._leg_times(time_of)
            raw = (
                couplings(label_t, leg_x)
                if couplings is not None
                else self.dynamic_coupling.evaluate_at_batch(
                    label_t=label_t, label_x=leg_x, n_samples=n_samples
                )
            )
            # ``raw`` is (n_samples,) when the contraction is scalar, or
            # (n_samples,) + prop_shape when a κ leg index survives onto a
            # propagator; ``_dynamic_values`` handles both.
            values = self._dynamic_values(
                raw,
                c_batches,
                r_product,
                jacobians,
                where=tag,
                r_batches=r_batches,
                _reality=reality,
            )
        return np.where(jacobians > 0, values, 0.0)

    def _diag_c_leg(
        self,
        idx_name: str | None,
        idx_name_to_axis: dict[str, int],
    ) -> tuple[int | None, int | None]:
        """Classify one leg of a diagonal C propagator.

        Returns ``(axis, value)`` with at most one of them set:

        * ``(axis, None)``: the label is a propagator summation index and
          names an axis of the coupling array, to be contracted over.
        * ``(None, value)``: the label is pinned to a definite component,
          either by :attr:`fixed_indices` (an observable label such as
          ``a``) or as a 1-indexed literal.
        * ``(None, None)``: no component information; the caller falls back
          to the trace.

        Resolving against :attr:`fixed_indices` rather than an empty map is
        what keeps this path agreeing with :meth:`_evaluate_general` and the
        batched backends for observables like ``⟨φ_a(x) φ_b(y)⟩``.
        """
        if idx_name is None:
            return None, None
        axis = idx_name_to_axis.get(idx_name)
        if axis is not None:
            return axis, None
        return None, self._resolve_component(idx_name, self.fixed_indices)

    @classmethod
    def _r_entry(
        cls,
        il: str | None, ir: str | None, idx_map: dict[str, int]
    ) -> tuple[int, int] | None:
        """The entry a matrix R propagator selects at one component
        assignment, or ``None`` when a leg is unresolved and it contributes
        its trace."""
        if not (il and ir):
            return None
        a = cls._resolve_component(il, idx_map)
        b = cls._resolve_component(ir, idx_map)
        return None if a is None or b is None else (a, b)

    def _r_batches(
        self,
        cache: Any,
        times: Callable[[str], np.ndarray],
        n_samples: int,
    ) -> tuple[np.ndarray, list]:
        """The R factors of the batched integrators, ``(r_product,
        r_batches)``.

        A scalar R (``cache.model.iso_R``) carries no component index, so
        its factors multiply into the ``(n_samples,)`` ``r_product`` once.
        A matrix R's entry depends on the component assignment: each kept R
        propagator becomes one entry of ``r_batches``
        (:meth:`_matrix_r_batches`), ``r_product`` stays 1, and
        :meth:`_r_factor` selects the entries per assignment.  Absorbed R
        propagators are skipped either way.

        Args:
            times: ``label -> (n_samples,)`` time array, resolving
                equal-time aliases.
        """
        r_product = np.ones(n_samples)
        if not cache.model.iso_R:
            return r_product, self._matrix_r_batches(cache, times)
        for sl, sr in _kept_r_propagators(self.spatial):
            r_product *= cache.R_time_batch(times(sl), times(sr))
        return r_product, []

    def _matrix_r_batches(
        self,
        cache: Any,
        times: Callable[[str], np.ndarray],
    ) -> list[tuple[np.ndarray, str | None, str | None, np.ndarray]]:
        """``(R_batch, index_left, index_right, nonzero)`` per kept R
        propagator of a matrix-valued R.

        ``R_batch`` is ``cache.R_matrix_batch`` at the propagator's two
        times, ``(n_samples, N, N)``; ``nonzero[a, b]`` records whether
        entry ``(a, b)`` is non-zero at any sample, so an assignment that
        reads an entry that is zero everywhere (an off-diagonal entry of a
        diagonal R) is skipped without touching the sample axis.  The
        propagator objects come from :meth:`_kept_r_propagator_objects`, so
        two R propagators between the same two points keep their own
        indices.
        """
        out = []
        for p in self._kept_r_propagator_objects():
            # Kept while the next R is looked up: owned (see _owned_batch).
            R_b = self._own_batch(
                cache,
                "R_matrix_batch",
                cache.R_matrix_batch(times(p.spatial_left), times(p.spatial_right)),
            )
            out.append((R_b, p.index_left, p.index_right, np.any(R_b != 0.0, axis=0)))
        return out

    @classmethod
    def _r_factor(
        cls,
        r_product: np.ndarray,
        r_batches: list,
        idx_map: dict[str, int],
        *,
        _trace_memo: dict | None = None,
    ) -> np.ndarray | None:
        """``r_product`` times each matrix R factor at one component
        assignment, or ``None`` when one of those factors is zero at every
        sample.

        Resolves indices the way :meth:`_evaluate_r_product_general` does:
        entry ``R[:, a, b]`` when both legs resolve, the trace otherwise.
        With no matrix factors (a scalar R) ``r_product`` is returned as it
        is.
        """
        out = r_product
        for R_b, il, ir, nonzero in r_batches:
            entry = cls._r_entry(il, ir, idx_map)
            if entry is not None:
                if not nonzero[entry]:
                    return None
                out = out * R_b[(slice(None), *entry)]
                continue
            cached = None if _trace_memo is None else _trace_memo.get(id(R_b))
            if cached is None:
                trace = np.einsum("iaa->i", R_b)
                cached = (trace, bool(np.any(trace)))
                if _trace_memo is not None:
                    _trace_memo[id(R_b)] = cached
            trace, nonzero_trace = cached
            if not nonzero_trace:
                return None
            out = out * trace
        return out

    @classmethod
    def _c_product(
        cls,
        c_batches: "list[tuple[np.ndarray, str | None, str | None]]",
        idx_map: dict[str, int],
        n_samples: int,
        *,
        _reduction_memo: dict | None = None,
    ) -> np.ndarray:
        """Product of the C propagators at one component assignment, from
        batches whose lookup is already done."""
        cp = np.ones(n_samples)
        for C_batch, il, ir in c_batches:
            iso = il is None and ir is None
            a = None if iso else cls._resolve_component(il, idx_map)
            b = None if iso else cls._resolve_component(ir, idx_map)
            # A reduction that sums a batch recurs across the assignments.
            key = None
            if _reduction_memo is not None and (a is None or b is None):
                key = (id(C_batch), iso)
            factor = None if key is None else _reduction_memo.get(key)
            if factor is None:
                if iso:
                    factor = _isotropic_C(C_batch, batched=True)
                else:
                    factor = _select_C_batch(C_batch, a, b)
                if key is not None:
                    _reduction_memo[key] = factor
            cp = cp * factor
        return cp

    def _static_values(
        self,
        c_batches: "list[tuple[np.ndarray, str | None, str | None]]",
        r_product: np.ndarray,
        jacobians: np.ndarray,
        *,
        r_batches: list = (),
        where: str = " (coupling)",
    ) -> np.ndarray:
        """The integrand of a static coupling at every sample: the sum over
        the diagram's component assignments of coupling x R factors x C
        factors, times ``jacobians``.

        The static counterpart of :meth:`_dynamic_values`, shared by the
        QMC-vectorised and Gauss-Legendre integrators and
        :func:`integrate_two_point_qmc`.  ``c_batches`` holds the C lookups,
        ``r_product`` the scalar-R product and ``r_batches`` the matrix-R
        factors (see :meth:`_r_batches`).
        """
        coeff = self.coupling_array
        n_samples = int(r_product.shape[0])
        fi = self.fixed_indices
        prop_idx = self.diagram_term.propagator_indices
        if not prop_idx:
            c_val = _real_or_raise(coeff, self._e_psi, where=where)
            r_fac = self._r_factor(r_product, r_batches, fi)
            if r_fac is None:
                return np.zeros(n_samples)
            return r_fac * c_val * self._c_product(c_batches, fi, n_samples) * jacobians

        if self._contraction_backend == "einsum":
            dense = self._try_dense_contraction(
                coeff,
                prop_idx,
                fi,
                c_batches,
                r_product,
                jacobians,
                r_batches,
                self._e_psi,
            )
            if dense is not None:
                return dense

        memos = None, None
        if type(coeff) is not np.ndarray or coeff.ndim == 0 or coeff.size > 1:
            memos = self._batch_reduction_memos(
                coeff,
                c_batches,
                r_batches,
                r_product,
                jacobians,
                prop_idx,
            )

        def coefficient(pidx: tuple) -> Any:
            c_raw = coeff[pidx] if coeff.ndim > 0 else coeff
            # Only exact zeros are sparse: a small coefficient can multiply
            # a large kernel, so an absolute cutoff changes the observable.
            if c_raw == 0:
                return None
            return _real_or_raise(c_raw, self._e_psi, where=where)

        return self._fold_assignments(
            coefficient, c_batches, r_product, r_batches, memos, jacobians
        )

    def _fold_assignments(
        self,
        coefficient: Callable[[tuple], Any],
        c_batches: list,
        r_product: np.ndarray,
        r_batches: list,
        memos: tuple[dict | None, dict | None],
        jacobians: np.ndarray | None = None,
    ) -> np.ndarray:
        """The sum over the diagram's component assignments of
        ``coefficient(assignment)`` x R factors x C factors x ``jacobians``.
        ``coefficient`` returns ``None`` for an assignment that contributes
        nothing.  ``memos`` is :meth:`_batch_reduction_memos`.
        """
        n_samples = int(r_product.shape[0])
        fi = self.fixed_indices
        prop_idx = self.diagram_term.propagator_indices
        idx_names = [name for name, _ in prop_idx]
        prop_shape = tuple(dim for _, dim in prop_idx)
        r_memo, c_memo = memos
        r_keyword = {} if r_memo is None else {"_trace_memo": r_memo}
        c_keyword = {} if c_memo is None else {"_reduction_memo": c_memo}
        values = np.zeros(n_samples)
        for pidx in np.ndindex(*prop_shape):
            c_val = coefficient(pidx)
            if c_val is None:
                continue
            idx_map = {**fi, **dict(zip(idx_names, pidx))}
            r_fac = self._r_factor(r_product, r_batches, idx_map, **r_keyword)
            if r_fac is None:
                continue
            term = (
                c_val
                * r_fac
                * self._c_product(c_batches, idx_map, n_samples, **c_keyword)
            )
            values += term if jacobians is None else term * jacobians
        return values

    def _dynamic_values(
        self,
        couplings: np.ndarray,
        c_batches: "list[tuple[np.ndarray, str | None, str | None]]",
        r_product: np.ndarray,
        jacobians: np.ndarray | None = None,
        *,
        where: str = "",
        r_batches: list = (),
        _reality: _BatchRealityAccumulator | None = None,
    ) -> np.ndarray:
        """Combine a per-sample dynamic coupling with the C-propagator
        product: the dynamic counterpart of :meth:`_static_values`.

        ``couplings`` comes from
        :meth:`DynamicCouplingPromise.evaluate_at_batch` and is either

        * ``(n_samples,)``: the contraction collapsed to a scalar, so
          the C-propagator components are fixed by
          :attr:`fixed_indices` alone and one C-product suffices; or
        * ``(n_samples,) + prop_shape``: a κ leg index survived onto
          a C propagator (demo2's order-4 F³κ³), or onto a matrix-valued
          R.  Then the C-product depends on the index assignment, so we
          sum over ``np.ndindex(prop_shape)`` and rebuild it per
          assignment, mirroring the static prop-indexed branch exactly.

        ``c_batches`` holds ``(C_batch, index_left, index_right)`` per
        C propagator with the batched propagator lookup already done:
        the lookup does not depend on the component assignment, so
        hoisting it keeps the per-index loop to component selection.
        ``r_batches`` holds the matrix-R factors (see :meth:`_r_batches`),
        selected per assignment the same way.

        Returns the ``(n_samples,)`` real integrand, multiplied by
        ``jacobians`` when given.
        """
        n_samples = int(r_product.shape[0])
        fi = self.fixed_indices

        couplings = np.asarray(couplings)

        def real_values(raw, key):
            if _reality is not None:
                return _reality.project(raw, self._e_psi, where, key)
            return _real_batch_or_raise(raw, self._e_psi, where=where)

        if couplings.ndim <= 1:
            c_val = real_values(couplings, ())
            r_fac = self._r_factor(r_product, r_batches, fi)
            values = (
                np.zeros(n_samples)
                if r_fac is None
                else c_val * r_fac * self._c_product(c_batches, fi, n_samples)
            )
        else:
            prop_idx = self.diagram_term.propagator_indices
            prop_shape = tuple(dim for _, dim in prop_idx)
            if couplings.shape[1:] != prop_shape:
                raise ValueError(
                    f"dynamic coupling returned per-sample shape "
                    f"{couplings.shape[1:]}, but this diagram's "
                    f"propagator indices are {prop_idx} (shape "
                    f"{prop_shape}).  A callable κ must return the "
                    f"bare tensor over its OWN legs; the contraction "
                    f"onto propagator indices is done here."
                )
            native_projector = _reality is None
            if type(_reality) is _BatchRealityAccumulator:
                project = _reality.project
                native_projector = (
                    type(project) is MethodType
                    and project.__func__ is _BATCH_REALITY_PROJECT
                    and project.__self__ is _reality
                    and type(_reality._stats) is dict
                )
            memos = None, None
            if native_projector and couplings.size > n_samples:
                memos = self._batch_reduction_memos(
                    couplings,
                    c_batches,
                    r_batches,
                    r_product,
                    jacobians,
                    prop_idx,
                )

            def coefficient(pidx: tuple) -> Any:
                c_raw = couplings[(slice(None),) + pidx]
                return real_values(c_raw, pidx) if np.any(c_raw != 0) else None

            values = self._fold_assignments(
                coefficient, c_batches, r_product, r_batches, memos
            )

        if jacobians is not None:
            values = values * jacobians
        return values
