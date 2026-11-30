"""A diagram prepared for ordered contraction and deterministic integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

from .causal_times import _batch_time_reader, _resolve_external_times
from .contraction import ComponentContraction
from .eval_guards import _resolve_integrate_over, _select_C_batch
from .gauss_legendre import GaussLegendreIntegral
from .indices import literal_component, pinned_component
from .kink_geometry import _coupling_kink_candidates
from .reality import _isotropic_C, _real_or_raise
from .shifted_times import delayed_times
from .spatial import (
    SpatialStructure, _cache_r_type, _external_positions, _kept_r_propagators,
    _r_index_mismatch, _require_one_position_per_group, _retarded,
)

if TYPE_CHECKING:
    from .diagrams import DiagramTerm
    from .expressions import Propagator

def _integration_t_min(cache: Any, t_min: float | None) -> float:
    """The lower limit of every time integral: ``t_min`` of ``cache.model``,
    from which C was built, or 0 for a cache without one.

    Raises:
        ValueError: if an explicit ``t_min`` differs from the model's.
    """
    model_t_min = getattr(getattr(cache, "model", None), "t_min", None)
    if t_min is None:
        return 0.0 if model_t_min is None else float(model_t_min)
    if model_t_min is not None and float(t_min) != float(model_t_min):
        raise ValueError(
            f"t_min={t_min} differs from the propagator model's "
            f"t_min={model_t_min}, from which C was built."
        )
    return t_min


@dataclass(frozen=True)
class DiagramIntegrand(GaussLegendreIntegral, ComponentContraction):
    """A diagram's spatial structure and coupling tensor for numerical evaluation."""

    diagram_term: DiagramTerm
    spatial: SpatialStructure
    coupling_array: np.ndarray
    fixed_indices: dict[str, int] = field(default_factory=dict)
    dynamic_coupling: Any = None
    _contraction_backend: str = "ordered"

    @staticmethod
    def _own_batch(cache, name, value):
        return np.array(value, copy=True)

    @staticmethod
    def _lookup_positions(cache, name, left, right):
        return left, right

    @staticmethod
    def _r_times(cache, times):
        return dict(times)

    def _check_table(self, cache, directions):
        """Direct propagators evaluate the two requested positions."""

    def _require_c_sees_positions(self, cache, positions, direction):
        """Direct covariance evaluation requires no spatial table."""

    def _c_lookup(self, cache, positions, direction, where):
        group_x = self._resolve_group_x(self.spatial, positions, direction, where=where)
        at = self.spatial.direction_map
        def position(label, size):
            value = np.asarray(group_x[at[label]])
            if value.ndim == 1:
                return np.broadcast_to(value, (size, value.size))
            return value

        def covariance(left, right, t_l, t_r):
            return cache.C_at_batch(t_l, t_r, x1=position(left, len(t_l)), x2=position(right, len(t_r)))
        return covariance

    def _c_kink_at(self, cache, t_min, t_max, positions, direction, geometry=None):
        return bool(self.spatial.c_propagators) and cache.c_value_fn.has_diagonal_kink

    def _batch_reduction_memos(self, *args):
        return None, None

    def _try_dense_contraction(self, *args):
        return None

    @property
    def _e_psi(self) -> int:
        """Number of external response legs of the observable (``E_psi``).

        ``getattr`` with a default keeps this working for
        :class:`~sft_wick.perturbation.DiagramTerm` objects deserialised from
        before the field existed.
        """
        return getattr(self.diagram_term, "n_external_response", 0)

    @cached_property
    def _coupling_legs(self) -> tuple[str, ...]:
        """The labels a callable coupling may read, sorted: every point of
        the diagram, and each leg that no propagator attaches to.

        Raises:
            ValueError: if a leg is no external point, no integration
                variable and no alias of one, so that it has no time.
        """
        spatial = self.spatial
        promise = self.dynamic_coupling
        legs = set(spatial.direction_map)
        # A custom promise implements ``evaluate_at_batch`` alone and sees
        # the points of the diagram.
        for name in getattr(promise, "dynamic_values", ()):
            legs.update(promise.spatial_args_by_name[name])
        legs = sorted(legs)
        timed = set(spatial.external_points) | set(spatial.time_integration_vars)
        timed |= {non_rep for non_rep, _rep in spatial.equal_time_aliases}
        timed.update(delayed for delayed, _, _ in spatial.time_lags)
        unknown = [label for label in legs if label not in timed]
        if unknown:
            raise ValueError(
                f"callable coupling: the legs {unknown} have no time.  A leg "
                f"must be an external point of the diagram or one of its "
                f"integration variables."
            )
        return tuple(legs)

    def _leg_positions(
        self,
        positions: dict[str, Any] | None,
        default: Any,
        *,
        where: str,
    ) -> dict[str, Any]:
        """``{leg: position}`` for a callable coupling, the one rule for it.

        A leg sits at the coordinate of its direction group, which
        :meth:`_resolve_group_x` takes from ``positions``.  A leg of a group
        with no placed external point, and a leg that no propagator attaches
        to, sit at ``default`` (the ambient ``direction``).

        The rule does not depend on the cache.  A cache with no spatial table
        reads C by time, and that is a statement about C: the coupling is
        the user's function of position whatever the cache is.

        Raises:
            ValueError: as :meth:`_resolve_group_x`.
        """
        directions = self._resolve_group_x(
            self.spatial, positions, default, where=where
        )
        return self._legs_at(directions, default)

    def _legs_at(self, directions: dict[str, Any], default: Any) -> dict[str, Any]:
        """``{leg: position}`` from ``{direction_var: value}``."""
        direction_map = self.spatial.direction_map
        return {
            label: directions[direction_map[label]]
            if label in direction_map
            else default
            for label in self._coupling_legs
        }

    def _leg_times(self, time_of: Callable[[str], Any]) -> dict[str, Any]:
        """``{leg: time}``, one sample or one batch, from ``time_of(variable)``.

        A leg of an equal-time vertex and an R-absorbed leg read the variable
        of their representative, so ``time_of`` is never asked for an alias.
        """
        alias = dict(self.spatial.equal_time_aliases or ())
        return {
            label: time_of(alias.get(label, label)) for label in self._coupling_legs
        }

    def dynamic_coupling_array(
        self,
        times: dict[str, float],
        leg_positions: dict[str, Any],
    ) -> np.ndarray:
        """Materialise this sample's coupling tensor for a callable coupling.

        The scalar-loop counterpart of the batched backends' vectorised
        materialisation (:meth:`DynamicCouplingPromise.evaluate_at_batch`).
        It let a callable coupling be combined with a matrix-valued R while
        the batched backends still refused a matrix R.

        Args:
            times: ``{spatial_point: time}`` of this sample.
            leg_positions: ``{leg: position}`` from :meth:`_leg_positions`.
        """
        if self.spatial.time_lags:
            times = delayed_times(times, self.spatial.time_lags)
        return self.dynamic_coupling.evaluate_at(
            self._leg_times(times.__getitem__), leg_positions
        )

    @cached_property
    def _r_index_mismatches(self) -> tuple[str | None, str | None]:
        """:func:`_r_index_mismatch` against a matrix R and a scalar R,
        computed once because :meth:`evaluate` consults it on every call."""
        dt = self.diagram_term
        return (_r_index_mismatch(dt, False), _r_index_mismatch(dt, True))

    def _require_r_indices_match(self, cache: Any) -> None:
        """Raise ``ValueError`` if this diagram's R-propagator indices
        contradict ``cache``'s R type (see :func:`_r_index_mismatch`)."""
        iso_R = _cache_r_type(cache)
        if iso_R is not None and self._r_index_mismatches[iso_R]:
            raise ValueError(self._r_index_mismatches[iso_R])

    @cached_property
    def _unresolved_labels(self) -> tuple[str, ...]:
        """Labels on this diagram's propagators that are neither a summation
        index, nor pinned by :attr:`fixed_indices`, nor a numeric literal."""
        known = {name for name, _ in self.diagram_term.propagator_indices}
        known.update(self.fixed_indices)
        legs = [leg for _, _, il, ir in self.spatial.c_propagators for leg in (il, ir)]
        for prop in self._kept_r_propagator_objects():
            legs += [prop.index_left, prop.index_right]
        return tuple(
            sorted(
                {
                    leg
                    for leg in legs
                    if leg and leg not in known and literal_component(leg) is None
                }
            )
        )

    def _require_labels_resolved(self) -> None:
        """Raise ``KeyError`` for a component label that names nothing, as the
        coupling resolvers do.  Such a propagator would be read as its trace,
        which is no component of the observable."""
        if self._unresolved_labels:
            raise KeyError(
                f"Component labels {list(self._unresolved_labels)} on the "
                f"propagators of this diagram are not summation indices or "
                f"literals.  Pass them via the fixed_indices argument of "
                f"build_integrand()."
            )

    def _c_position_pairs(self, directions: dict[str, Any]) -> list[tuple]:
        """``(x_l, x_r)`` of each C propagator, from ``directions`` in either
        spelling :meth:`evaluate` takes."""
        at = self.spatial.direction_map
        return [
            (
                directions.get(at[sp_l], directions.get(sp_l)),
                directions.get(at[sp_r], directions.get(sp_r)),
            )
            for sp_l, sp_r, _, _ in self.spatial.c_propagators
        ]

    def _admit(
        self, cache: Any, t_min: float | None, positions: Any, direction: Any
    ) -> float:
        """What every integrator checks first: :meth:`_admit_times` and the
        position refusals.  A position conflict is refused whether or not
        this diagram reads a position (:meth:`_resolve_group_x`)."""
        self._resolve_group_x(self.spatial, positions, direction)
        self._require_c_sees_positions(cache, positions, direction)
        return self._admit_times(cache, t_min)

    def _admit_times(self, cache: Any, t_min: float | None) -> float:
        """The R and label refusals, and the lower time limit
        (:func:`_integration_t_min`), which it returns."""
        self._require_r_indices_match(cache)
        self._require_labels_resolved()
        return _integration_t_min(cache, t_min)

    @cached_property
    def _coupling_kink_pairs(self) -> tuple[tuple[str, str], ...]:
        """:func:`_coupling_kink_candidates` of this integrand: the pairs of
        time arguments of its callable couplings that declare
        ``has_coincident_time_kinks``.  Empty for a static coupling."""
        return _coupling_kink_candidates(self.spatial, self.dynamic_coupling)

    def _split_externals(
        self, integrate_over: Any, lambda_f: float, external_times: dict | None
    ) -> tuple[list[str], dict[str, float], float]:
        """``(swept externals, {fixed external: its time}, time ceiling)``:
        :func:`_resolve_integrate_over` and :func:`_resolve_external_times`
        of this diagram."""
        spatial = self.spatial
        points = list(spatial.external_points)
        chosen = _resolve_integrate_over(integrate_over, points)
        swept = [v for v in points if v in chosen]
        fixed = [v for v in points if v not in chosen]
        times, ceiling = _resolve_external_times(
            spatial, fixed, lambda_f, external_times, swept
        )
        return swept, times, ceiling

    def evaluate(
        self,
        times: dict[str, float],
        directions: dict[str, Any],
        cache: Any,
        coupling_array: np.ndarray | None = None,
    ) -> complex:
        """Evaluate the integrand at specific time + direction coordinates.

        Args:
            times: ``{spatial_point: time_value}`` for ALL spatial points.
                Aliased (non-representative) legs of equal-time non-local
                vertices may be absent --- their values are filled in from
                the canonical representatives inside this method.  A
                cache's ``R_product`` that is not the package's own
                receives a copy (:func:`_r_product_times`), so a write
                into it changes neither the C lookups nor this dict.
            directions: ``{direction_var: value}`` for independent direction
                variables (one per R-connected component, keyed by
                the representative name from ``spatial.direction_map``).
            cache: A :class:`PropagatorCache` for propagator evaluation.
            coupling_array: this sample's coupling tensor, overriding the
                static :attr:`coupling_array`.  Required when the integrand
                carries a spacetime-dependent (callable) coupling, since the
                static attribute is then a zeros placeholder;
                :meth:`dynamic_coupling_array` produces it.

        Returns:
            Scalar value of the integrand (complex if coupling is complex).

        Raises:
            NotImplementedError: if this integrand carries a spacetime-dependent
                (callable) coupling and no ``coupling_array`` was supplied.
                It would otherwise read the zeros placeholder and return 0.
            ValueError: if this diagram's R-propagator component indices
                contradict ``cache``'s R type, as for
                :func:`integrate_diagrams`.  Also if ``directions`` is
                written in the point-keyed spelling and places two points
                of one direction group at different coordinates; see
                :func:`_require_one_position_per_group`.  Also if a time-only
                C table does not hold the C at ``directions``, as for the
                integrators; see :func:`_require_time_table_holds`.
        """
        if self.dynamic_coupling is not None and coupling_array is None:
            raise NotImplementedError(
                "DiagramIntegrand.evaluate() cannot evaluate a "
                "spacetime-dependent (callable) coupling without an explicit "
                "`coupling_array`: the static attribute is a zeros "
                "placeholder on the dynamic path, so the result would "
                "silently be 0.  Pass coupling_array="
                "integrand.dynamic_coupling_array(times, leg_positions), where "
                "leg_positions maps each leg of the coupling to its position, "
                "or use method='gauss_legendre' / method='qmc_vectorized'."
            )
        self._require_r_indices_match(cache)
        self._require_labels_resolved()
        dt = self.diagram_term
        spatial = self.spatial
        # ``directions`` is normally keyed by direction variable, one entry
        # per group, and cannot express two positions in one group.  The C
        # lookups below fall back to the POINT's own name when the direction
        # variable is absent (``directions.get(dir_l, directions.get(sp_l))``),
        # which can, so check the point-keyed spelling here.
        _require_one_position_per_group(
            spatial, directions, where="DiagramIntegrand.evaluate"
        )
        self._check_table(cache, directions)
        coeff = self.coupling_array if coupling_array is None else coupling_array
        model = cache.model

        # An aliased leg reads its representative, as on the batched paths
        # (_batch_time_reader); the propagator lookups below (``cache.R_product``,
        # ``times[sp_l]`` etc.) then need no branch of their own.
        if spatial.time_lags:
            times = delayed_times(times, spatial.time_lags)
            origin = getattr(model, "t_min", None)
            if origin is not None and any(times[label] < origin for label, _, _ in spatial.time_lags):
                return 0j
        if spatial.equal_time_aliases:
            times = dict(times)
            for non_rep, rep in spatial.equal_time_aliases:
                if rep in times:
                    times[non_rep] = times[rep]

        # --- R product (scalar when iso_R) ---
        #
        # ``PropagatorCache.R_product`` is scalar-only.
        # For matrix-valued R, resolve component indices alongside the
        # C contraction below so order-0 R diagrams do not try to cast an
        # (N, N) matrix to float.  The C lookups below read ``times`` again,
        # so a user-written R_product receives a copy (_r_product_times).
        r_val = (
            cache.R_product(
                _kept_r_propagators(spatial), self._r_times(cache, times)
            )
            if model.iso_R
            else 1.0
        )

        # --- Evaluate C propagators ---
        prop_idx = dt.propagator_indices
        if not prop_idx:
            # No propagator indices → scalar coupling, evaluate C without
            # summation, but still honour the integrand's
            # ``fixed_indices`` (observable component labels like
            # ``a``, ``b``).  Without this an unresolved leg contracts
            # to the trace (:func:`_select_C_batch`) and picks up a
            # spurious factor of N at order 0 for
            # ``⟨φ_a(x) φ_b(y)⟩``-style observables.
            c_val = self._scalar_c_product(
                1.0, times, directions, cache, self.fixed_indices
            )
            if not model.iso_R:
                c_val *= self._evaluate_r_product_general(
                    times,
                    cache,
                    self.fixed_indices,
                )
            return complex(r_val * complex(coeff) * c_val)

        # --- Map each C propagator to its propagator-index axis ---
        idx_names = [name for name, _ in prop_idx]

        if model.iso_R and model.diag_C:
            return self._evaluate_diag_fast(
                r_val,
                times,
                directions,
                cache,
                {name: ax for ax, name in enumerate(idx_names)},
                coupling_array=coeff,
            )
        else:
            return self._evaluate_general(
                r_val,
                times,
                directions,
                cache,
                idx_names,
                coupling_array=coeff,
            )

    def _evaluate_diag_fast(
        self,
        r_val: float,
        times: dict[str, float],
        directions: dict[str, Any],
        cache: Any,
        idx_name_to_axis: dict[str, int],
        coupling_array: np.ndarray | None = None,
    ) -> complex:
        """Fast path for iso_R + diag_C case.

        Each C propagator contributes a diagonal vector; contraction is
        element-wise multiplication then summation.
        """
        spatial = self.spatial
        coeff = self.coupling_array if coupling_array is None else coupling_array
        n_axes = coeff.ndim

        contracted = coeff.copy()
        for sp_l, sp_r, il, ir in spatial.c_propagators:
            dir_l = spatial.direction_map[sp_l]
            dir_r = spatial.direction_map[sp_r]
            n_l, n_r = self._lookup_positions(
                cache,
                "C_diagonal",
                directions.get(dir_l, directions.get(sp_l)),
                directions.get(dir_r, directions.get(sp_r)),
            )
            c_diag = cache.C_diagonal(n_l, times[sp_l], n_r, times[sp_r])

            if il is None and ir is None:
                # iso_C stripped both legs; see :func:`_isotropic_C`.
                contracted = contracted * _isotropic_C(c_diag)
                continue

            ax_l, val_l = self._diag_c_leg(il, idx_name_to_axis)
            ax_r, val_r = self._diag_c_leg(ir, idx_name_to_axis)

            # A leg with no label makes the propagator contract to its trace,
            # as in the ``a is None`` branch of :func:`_select_C_batch`.
            # A label that names nothing is refused
            # earlier (:meth:`_require_labels_resolved`).
            if (ax_l is None and val_l is None) or (ax_r is None and val_r is None):
                contracted = contracted * c_diag.sum()
                continue

            # ``diag_C`` ⇒ ``C_{ab} = δ_{ab} c_diag[a]``, so the two legs are
            # tied by a Kronecker delta.  ``apply_diagonal(diag_C=True)``
            # merges them into one name, but a term expanded WITHOUT diag_C
            # and evaluated against a diag_C cache still arrives with
            # ``il != ir``; using ``il`` alone then keeps a cross-component
            # term that every other backend sets to zero.
            shape = [1] * n_axes
            if ax_l is not None and ax_r is not None:
                if ax_l == ax_r:
                    shape[ax_l] = len(c_diag)
                    factor = c_diag.reshape(shape)
                else:
                    # δ across two distinct summation axes.  ``np.diag`` is
                    # symmetric, so the axis order of the reshape is
                    # immaterial.
                    shape[ax_l] = shape[ax_r] = len(c_diag)
                    factor = np.diag(c_diag).reshape(shape)
            elif ax_l is not None or ax_r is not None:
                # One summed leg, one pinned: δ collapses the sum to the
                # single assignment where the summation index equals the pin.
                axis = ax_l if ax_l is not None else ax_r
                pinned = val_r if ax_l is not None else val_l
                one_hot = np.zeros_like(c_diag)
                one_hot[pinned] = c_diag[pinned]
                shape[axis] = len(c_diag)
                factor = one_hot.reshape(shape)
            else:
                # Both legs pinned (observable labels like ``a``/``b``, or
                # 1-indexed literals).
                factor = c_diag[val_l] if val_l == val_r else 0.0
            contracted = contracted * factor

        total = contracted.sum()
        return complex(r_val * total)

    def _evaluate_general(
        self,
        r_val: float,
        times: dict[str, float],
        directions: dict[str, Any],
        cache: Any,
        idx_names: list[str],
        coupling_array: np.ndarray | None = None,
    ) -> complex:
        """General path: explicit loop over propagator index combinations."""
        coeff = self.coupling_array if coupling_array is None else coupling_array
        dt = self.diagram_term
        prop_idx = dt.propagator_indices
        prop_shape = tuple(dim for _, dim in prop_idx)

        total = complex(0)
        for pidx in np.ndindex(*prop_shape):
            c_val = complex(coeff[pidx])
            if c_val == 0:
                continue

            # Merge the integrand's fixed component indices (e.g.
            # observable labels like ``a``, ``b``) into the
            # per-iteration summation ``idx_map``, matching the
            # vectorised path.  Without this merge, propagator legs
            # that reference observable labels contract to the trace
            # (:func:`_select_C_batch`, a spurious factor of N).
            idx_map = {
                **self.fixed_indices,
                **{name: val for name, val in zip(idx_names, pidx)},
            }

            c_val = self._scalar_c_product(c_val, times, directions, cache, idx_map)

            # For non-iso R: include R matrix elements
            if not cache.model.iso_R:
                c_val *= self._evaluate_r_product_general(times, cache, idx_map)

            total += c_val

        return r_val * total

    def _scalar_c_product(
        self,
        start: Any,
        times: dict[str, float],
        directions: dict[str, Any],
        cache: Any,
        idx_map: dict[str, int],
    ) -> Any:
        """``start`` times the C propagators at one sample and one component
        assignment.  Selection is :func:`_select_C_batch`, on a batch of one,
        so it is the batched integrators' selection."""
        spatial = self.spatial
        value = start
        for sp_l, sp_r, il, ir in spatial.c_propagators:
            dir_l = spatial.direction_map[sp_l]
            dir_r = spatial.direction_map[sp_r]
            n_l, n_r = self._lookup_positions(
                cache,
                "C_value",
                directions.get(dir_l, directions.get(sp_l)),
                directions.get(dir_r, directions.get(sp_r)),
            )
            C_mat = cache.C_value(n_l, times[sp_l], n_r, times[sp_r])
            if il is None and ir is None:
                value *= _isotropic_C(C_mat)
                continue
            a = self._resolve_component(il, idx_map)
            b = self._resolve_component(ir, idx_map)
            value *= _select_C_batch(np.asarray(C_mat)[np.newaxis], a, b)[0]
        return value

    def _evaluate_r_product_general(
        self,
        times: dict[str, float],
        cache: Any,
        idx_map: dict[str, int],
    ) -> complex:
        """Evaluate matrix-valued R propagators for one component assignment."""
        result: complex = 1.0
        for r_prop in self._kept_r_propagator_objects():
            sl, sr = r_prop.spatial_left, r_prop.spatial_right
            if not _retarded(times[sl], times[sr]):
                return complex(0.0)
            R_mat = np.asarray(cache.R_time(times[sl], times[sr]))
            entry = self._r_entry(r_prop.index_left, r_prop.index_right, idx_map)
            result *= complex(np.trace(R_mat) if entry is None else R_mat[entry])
        return result

    def _kept_r_propagator_objects(self) -> tuple[Propagator, ...]:
        """This diagram's R :class:`Propagator` objects, minus absorbed pairs.

        The object-level counterpart of :func:`_kept_r_propagators`, which
        yields only ``(spatial_left, spatial_right)`` endpoint pairs.

        Endpoints do not identify an R propagator: two of them can join the
        *same* two points while carrying different component indices --- a
        local vertex with two ψ legs produces exactly that, e.g.
        ``R_{i1 i3}(y_0, y_1) R_{i2 i4}(y_0, y_1)``.  Resolving indices by
        endpoint lookup returns the first match for both factors and
        silently evaluates ``R[j,l] * R[j,l]`` instead of
        ``R[j,l] * R[k,m]``, so the matrix-R product loop must walk the
        propagator objects and read each factor's own indices.

        :func:`analyze_spatial` builds ``spatial.r_propagators`` by walking
        ``diagram_term.propagators`` in order, so this sequence matches it
        element for element.  Absorbed propagators are filtered by
        endpoint, the same rule :func:`_kept_r_propagators` applies.
        """
        absorbed = set(self.spatial.r_absorbed_pairs)
        return tuple(
            p
            for p in self.diagram_term.propagators
            if p.kind == "R" and (p.spatial_left, p.spatial_right) not in absorbed
        )

    @staticmethod
    def _resolve_component(idx_name: str | None, idx_map: dict[str, int]) -> int | None:
        """Resolve a component index name to a 0-indexed integer."""
        return None if idx_name is None else pinned_component(idx_name, idx_map)

    @staticmethod
    def _resolve_group_x(
        spatial: "SpatialStructure",
        positions: dict[str, Any] | None,
        default: Any,
        *,
        where: str = "this evaluation",
    ) -> dict[str, Any]:
        """Map each direction group (by its direction-variable name) to
        a single spatial coordinate.

        Priority for each group:
        1.  If the group contains an external point whose position the
            caller specified in ``positions``, use that.
        2.  Otherwise fall back to ``default`` (typically 0 for
            integration-only groups, or whatever ``direction`` kwarg
            supplies for backward compat).

        This is what flows into ``cache.C_at_batch`` as the endpoint
        x-value when the cache has a spatial table built (of any
        homogeneity kind).

        ``positions`` values may be scalars (1-D / legacy) or
        arbitrary-dimensional vectors. The ``default`` likewise may
        be a scalar or a vector. The returned dict preserves whatever
        shape the user passed.  Downstream
        ``PropagatorCache.C_at_batch`` and the spatial Kappa2
        wrappers (``_SeparableTranslationKappa2``, ``_rotation_cos``,
        ...) all accept either form.

        Raises:
            ValueError: if ``positions`` places two points of one group at
                different coordinates.  Step 1 would then take whichever
                the ``frozenset`` yielded first, and that order changes
                with the labels and with ``PYTHONHASHSEED``; see
                :func:`_require_one_position_per_group`.
        """
        positions = _external_positions(spatial, positions)
        _require_one_position_per_group(spatial, positions, where=where)
        group_x: dict[str, Any] = {}
        for group in spatial.direction_groups:
            dvar_sample = spatial.direction_map[next(iter(group))]
            x_val: Any = default
            for p in group:
                if p in positions:
                    x_val = positions[p]
                    break
            group_x[dvar_sample] = x_val
        return group_x

    def _evaluate_zero_dimensional(
        self,
        lambda_f: float,
        cache: Any,
        *,
        direction: Any = 0,
        positions: dict[str, Any] | None = None,
        external_times: dict[str, float] | None = None,
    ) -> float:
        """Evaluate an integrand with no surviving time variables.

        Dynamic non-local couplings still need to be materialised here. This
        occurs for already-R-contracted vertices whose absorbed R legs alias
        directly onto fixed external points.
        """
        spatial = self.spatial
        _where = "DiagramIntegrand._evaluate_zero_dimensional"
        directions = self._resolve_group_x(spatial, positions, direction, where=_where)

        fixed_times, _ceiling = _resolve_external_times(
            spatial,
            spatial.external_points,
            lambda_f,
            external_times,
        )
        if self.dynamic_coupling is None:
            val = self.evaluate(fixed_times, directions, cache)
            return float(_real_or_raise(val, self._e_psi, where=" (zero-dimensional)"))

        time_of = _batch_time_reader(
            np.empty((1, 0)), {}, fixed_times, lambda_f, spatial.equal_time_aliases, spatial.time_lags
        )
        values = self._values_at(
            cache,
            time_of,
            np.ones(1),
            self._c_lookup(cache, positions, direction, _where),
            self._leg_positions(positions, direction, where=_where),
            tag=" (dynamic coupling, zero-dimensional)",
        )
        return float(values[0])
