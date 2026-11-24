"""Perturbative expansion driver.

The default moment target computes the raw series
sum_{n=0}^{N} (-1)^n / n! * <O * S_int^n>_{S_0},
using Wick's theorem for each order. It is a normalized moment only when
the vacuum partition function is one. The connected target selects
source-connected contributions under the linked-cluster assumptions.
"""

from __future__ import annotations

from collections.abc import Mapping as Mapping
from dataclasses import dataclass, field as field, replace
from functools import cached_property
from itertools import permutations, product
from math import factorial, prod
from typing import TYPE_CHECKING, NamedTuple as NamedTuple

import numpy as np

from . import wick as _wick  # noqa: F401 (legacy module alias)
from .action import Action
from ._util import require_bool
from ._connected import (
    ConnectedIncidence as ConnectedIncidence,
    connected_sequence_possible as connected_sequence_possible,
    validate_target,
)
from ._dense_contraction import DEFAULT_CONTRACTION_MAX_BYTES
from ._coupling_plan import (
    compile_coupling_plan,
    native_bindings,
    native_plan,
    native_scalar_symbol_reads,
    native_symbol_reads,
)
from .expressions import (
    ZERO as ZERO,
    Expr,
    ImaginaryUnit,
    IntegralOver as IntegralOver,
    KroneckerDelta,
    Product,
    Propagator as Propagator,
    Rational,
    Sum,
    SumOverIndex as SumOverIndex,
    Symbol,
    TimeDelta as TimeDelta,
    apply_response_phase as apply_response_phase,
    canonical_edge as canonical_edge,
    count_r as count_r,
    i_power as i_power,
    latex_integral,
    latex_sum as latex_sum,
)
from .fields import FieldOperator
from .indices import (
    IndexContext as IndexContext,
    fresh_names as fresh_names,
    literal_component as literal_component,
    pinned_component as pinned_component,
    observable_labels as observable_labels,
)
from .propagators import contract_pair as contract_pair, propagator as propagator
from .simplify import (
    _apply_index_sub,
    _canonical_diagram_form as _canonical_diagram_form,
    _match_propagators_after_spatial as _match_propagators_after_spatial,
    _try_add_index_perm as _try_add_index_perm,
    collect_by_diagram,
    diagonal_index_sub as diagonal_index_sub,
    diagonal_propagators as diagonal_propagators,
    expr_labels as expr_labels,
    simplify as simplify,
    strip_isotropic as strip_isotropic,
)
from .vertices import VertexInstance, all_operators as all_operators, equal_time_aliases as equal_time_aliases
from .wick import (
    Pairing as Pairing,
    SpatialSignature as SpatialSignature,
    wick_contract as wick_contract,
    wick_contract_spatial as wick_contract_spatial,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator as Iterator

    from .evaluate import DiagramIntegrand, SpatialStructure
    from matplotlib.figure import Figure as Figure

# Preserve the original module names for deep imports of the L0 API.
from ._core.coupling import _delta_component, _eval_symbolic, _resolve_index, build_static_integrand
from ._core.diagrams import (
    _leaves as _leaves, _symbols_in,
    DiagramInfo as _SymbolicInfo, DiagramTerm as _SymbolicTerm,
    PerturbativeResult as _SymbolicResult, _collect_index_order as _collect_index_order, _is_zero as _is_zero,
)
from ._core.observable import (
    ROUTING_MODES as ROUTING_MODES, check_distinct_external_labels, check_literal_component_labels,
    validate_routing,
)
from ._core.perturbation import RecordTypes, expand_orders
from ._core.routing import (
    _collect_grouped_wick as _collect_grouped_wick, _enumerate_component_routings, _extract_diagram_records as _extract_diagram_records,
    _fast_component_match as _fast_component_match,
)
from ._core.sequences import (
    _VertexSequence as _VertexSequence, _collect_r_absorbed_pairs as _collect_r_absorbed_pairs, _diagram_expression, _expression_sum,
    _instance_structure as _instance_structure, _order_zero_contracts as _order_zero_contracts,
    _pin_absorbed_leg_indices, _pure_coupling, _r_class_census, _refuse_empty_observable,
    _split_by_instance_structure as _split_by_instance_structure, _tally_order_zero, _vertex_sequences,
    _wick_contract_target as _wick_contract_target, _diagram_terms as _make_diagram_terms,
    _order_zero as _make_order_zero, _order_zero_term as _make_order_zero_term,
)
from ._plotting_api import DiagramDrawing, ResultDrawing, TermDisplay, _coeff_latex as _coeff_latex

class DiagramInfo(DiagramDrawing, _SymbolicInfo):
    __doc__ = _SymbolicInfo.__doc__


@dataclass(frozen=True, repr=False)
class DiagramTerm(TermDisplay, _SymbolicTerm):
    __doc__ = _SymbolicTerm.__doc__

    propagator_indices = _SymbolicTerm.propagator_indices
    coupling_only_indices = _SymbolicTerm.coupling_only_indices
    response_phase_factor = _SymbolicTerm.response_phase_factor

    @cached_property
    def _coupling_execution_plan(self):
        """Structure-only native plan, owned by this exact immutable term.

        Leave leaf/small trees and one-assignment cases on their original
        path; compilation cannot amortize there. Numeric inputs are never
        retained, and generated functions rebuild on ordinary pickling.
        """
        if type(self) is not DiagramTerm or type(self.summation_indices) is not tuple:
            return None
        for item in self.summation_indices:
            if (
                type(item) is not tuple
                or len(item) != 2
                or type(item[0]) is not str
                or type(item[1]) is not int
            ):
                return None
        if prod(dim for _, dim in self.summation_indices) < 4:
            return None
        return compile_coupling_plan(self.coupling_sum)

    def _eligible_plan(self):
        """The compiled coupling plan, when the sum is wide enough to gain
        from one: four or more top-level terms or factors.  The interpreter
        answers otherwise."""
        expr = self.coupling_sum
        wide = (
            type(expr) is Sum
            and type(expr.terms) is tuple
            and len(expr.terms) >= 4
        ) or (
            type(expr) is Product
            and type(expr.factors) is tuple
            and len(expr.factors) >= 4
        )
        return self._coupling_execution_plan if wide else None

    evaluate_coupling = _SymbolicTerm.evaluate_coupling

    def _scalar_coupling_backend(self, coupling_values, base_map, dtype):
        evaluate_symbolic = _eval_symbolic
        bind_indices = None
        plan = self._eligible_plan()
        if plan is not None:
            evaluate_symbolic = plan.scalar
            if (
                native_plan(plan)
                and plan.core.reuse_indices
                and native_bindings(coupling_values, base_map)
            ):
                if plan.core.reuse_symbol_reads and native_scalar_symbol_reads(
                    coupling_values, dtype
                ):

                    def _bind_reused_scalar_indices(index_map):
                        return plan.bind_indices(index_map, reuse_symbols=True)

                    bind_indices = _bind_reused_scalar_indices

                else:
                    bind_indices = plan.bind_indices
        return evaluate_symbolic, bind_indices

    def evaluate_coupling_batched(
        self,
        coupling_values_batched: dict,
        n_samples: int,
        fixed_indices: dict[str, int] | None = None,
    ) -> "np.ndarray":
        """Vectorised counterpart of :meth:`evaluate_coupling`.

        Same contract as :meth:`evaluate_coupling`, but every per-sample
        ``Symbol`` value carries a leading sample axis of length
        ``n_samples``.  Returns an array whose shape is
        ``(n_samples,) + prop_shape`` (or just ``(n_samples,)`` when
        there are no propagator indices).

        Args:
            coupling_values_batched: ``{name: ndarray}``; arrays may
                be either ``(n_samples, *kappa_shape)`` (dynamic /
                per-sample) or ``(*kappa_shape,)`` (static, broadcast
                across the sample axis).
            n_samples: Length of the sample axis.
            fixed_indices: Optional ``{index_name: int_value}`` for
                indices pinned by external constraints (e.g. observable
                component indices like ``{'a': 0}``).

        Returns:
            Complex / float array.  When this :class:`DiagramTerm` has
            propagator indices, the returned shape is
            ``(n_samples,) + prop_shape``.  Otherwise it is
            ``(n_samples,)``.

        Raises:
            NotImplementedError: If the symbolic ``coupling_sum``
                contains a node type the batched evaluator cannot
                handle.  Callers MUST catch this and fall back to a
                per-sample loop over :meth:`evaluate_coupling`.
        """
        phase = self.response_phase_factor()  # (-i)^n_response
        pref = phase * (
            self.rational_prefactor.numerator / self.rational_prefactor.denominator
        )
        base_map: dict[str, int] = dict(fixed_indices) if fixed_indices else {}

        dtype = self._coupling_dtype(pref, coupling_values_batched)

        prop_idx = self.propagator_indices
        coup_idx = self.coupling_only_indices
        prop_shape = tuple(dim for _, dim in prop_idx)
        coup_shape = tuple(dim for _, dim in coup_idx)

        evaluate_symbolic_batched = _eval_symbolic_batched
        bind_indices = None
        plan = self._eligible_plan()
        if plan is not None:
            evaluate_symbolic_batched = plan.batched
            if (
                native_plan(plan)
                and plan.core.reuse_indices
                and native_bindings(coupling_values_batched, base_map)
            ):
                if plan.core.reuse_symbol_reads and native_symbol_reads():

                    def bind_indices(index_map):
                        return plan.bind_indices(index_map, reuse_symbols=True)

                else:
                    bind_indices = plan.bind_indices

        def _sum_coupling_batched(prop_map: dict[str, int]) -> np.ndarray:
            """Evaluate ``coupling_sum`` for a fixed ``prop_map``,
            summing over the coupling-only indices.  Returns
            ``(n_samples,)``."""
            if not coup_idx:
                val = evaluate_symbolic_batched(
                    self.coupling_sum,
                    coupling_values_batched,
                    bind_indices(prop_map) if bind_indices else prop_map,
                    n_samples,
                )
                return np.broadcast_to(
                    np.asarray(val, dtype=dtype), (n_samples,)
                ).astype(dtype, copy=False)
            total = np.zeros(n_samples, dtype=dtype)
            for cidx in np.ndindex(*coup_shape):
                index_map = {
                    **prop_map,
                    **{name: v for (name, _), v in zip(coup_idx, cidx)},
                }
                val = evaluate_symbolic_batched(
                    self.coupling_sum,
                    coupling_values_batched,
                    bind_indices(index_map) if bind_indices else index_map,
                    n_samples,
                )
                total = total + np.asarray(val, dtype=dtype)
            return total

        if not prop_idx:
            val = _sum_coupling_batched(base_map)
            return (pref * val).astype(dtype, copy=False)

        result = np.zeros((n_samples,) + prop_shape, dtype=dtype)
        for pidx in np.ndindex(*prop_shape):
            prop_map = {
                **base_map,
                **{name: v for (name, _), v in zip(prop_idx, pidx)},
            }
            result[(slice(None),) + pidx] = _sum_coupling_batched(prop_map)
        return (pref * result).astype(dtype, copy=False)

    def to_latex_evaluated(
        self,
        coupling_values: dict,
        fixed_indices: dict[str, int] | None = None,
    ) -> str:
        r"""LaTeX with numerically evaluated coupling coefficients.

        Like :meth:`to_latex`, but replaces the symbolic coupling sum
        with the numerical coefficient array obtained from
        :meth:`evaluate_coupling`.  Summation indices that survive in
        the propagators are shown as explicit sums over the numerical
        coefficients; coupling-only indices are already contracted.

        Args:
            coupling_values: ``{name: numpy_array}`` for coupling tensors.
            fixed_indices: Optional pinned observable indices.

        Returns:
            LaTeX string with numerical coefficients.
        """
        coeff = self.evaluate_coupling(coupling_values, fixed_indices)
        if not self.response_phase:
            coeff = coeff / self.response_phase_factor()
        prop_idx = self.propagator_indices

        # Format propagators
        prop_latex = " ".join(p.to_latex() for p in (*self._time_deltas(), *self.propagators))

        # Wrap with integrals
        int_wrap = ""
        for var in reversed(self.integration_vars):
            int_wrap += latex_integral(var)

        if not prop_idx:
            # Scalar coefficient
            val = complex(coeff)
            # Format nicely
            if val.imag == 0:
                val_r = val.real
                if abs(val_r - round(val_r)) < 1e-10:
                    coeff_str = str(int(round(val_r)))
                else:
                    coeff_str = f"{val_r:.4g}"
            else:
                coeff_str = f"({val:.4g})"
            if coeff_str == "1":
                coeff_str = ""
            elif coeff_str == "-1":
                coeff_str = "-"
            return f"{int_wrap}{coeff_str} {prop_latex}"

        # Array coefficient: show as sum with explicit values
        idx_names = [name for name, _ in prop_idx]
        dims = [dim for _, dim in prop_idx]

        terms: list[str] = []
        for pidx in np.ndindex(*dims):
            c = complex(coeff[pidx])
            if abs(c) < 1e-14:
                continue
            if c.imag == 0:
                c_r = c.real
                if abs(c_r - round(c_r)) < 1e-10:
                    c_str = str(int(round(c_r)))
                else:
                    c_str = f"{c_r:.4g}"
            else:
                c_str = f"({c:.4g})"

            # Substitute index values into propagators
            sub = {name: str(val + 1) for name, val in zip(idx_names, pidx)}
            prop_parts = [
                _apply_index_sub(p, sub).to_latex() for p in self.propagators
            ]

            terms.append(f"{c_str}\\," + "\\,".join(prop_parts))

        if not terms:
            return "0"

        body = " + ".join(terms)
        # Fix double signs
        body = body.replace("+ -", "- ")
        return f"{int_wrap}{body}"

    def analyze_spatial(self) -> "SpatialStructure":
        """Analyze R-propagator connectivity and time orderings.

        Returns a :class:`~sft_wick.evaluate.SpatialStructure` describing
        direction identification groups, causal time orderings, and
        surviving integration variables.
        """
        from .evaluate import analyze_spatial

        return analyze_spatial(self)

    def build_integrand(
        self,
        coupling_values: dict,
        fixed_indices: dict[str, int] | None = None,
        *,
        contraction_backend: str = "ordered",
        contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
    ) -> "DiagramIntegrand":
        """Build a :class:`~sft_wick.evaluate.DiagramIntegrand` for numerical evaluation.

        Combines coupling coefficient evaluation (Step 1) with spatial
        structure analysis (Step 2) into a ready-to-evaluate object.

        Args:
            coupling_values: dict mapping coupling-symbol name → value.
                Each value is either:

                - a **numeric** ``numpy.ndarray`` of shape ``(N,)*rank``
                  (e.g. a spacetime-independent local-vertex coefficient
                  ``F``, or a placeholder for a non-local tensor whose
                  spacetime dependence is trivial),
                - a **callable** ``fn(n_list, t_list) → ndarray`` for
                  spacetime-dependent couplings (e.g. demo2's
                  ``κ^{(3)}(x₁,t₁; x₂,t₂; x₃,t₃)``).  Here ``n_list``
                  and ``t_list`` are length-``order`` sequences of the
                  vertex's ψ-leg positions and times, in the leg order
                  of the coupling-sum term being evaluated: axis ``l``
                  of the returned tensor belongs to the leg at
                  ``n_list[l]``, ``t_list[l]``.  A local vertex has one
                  point, so its lists have length 1.  The callable is
                  called once per distinct ``spatial_args`` tuple of its
                  symbol in ``coupling_sum``: per leg order, and per
                  vertex copy (and leg set) when the vertex occurs more
                  than once.

                When any value is callable the integrand enters a
                **per-QMC-sample** evaluation path (see
                :class:`~sft_wick.evaluate.DynamicCouplingPromise`);
                all-ndarray values keep the fast vectorised path.
            fixed_indices: Optional pinned index values for observable
                component labels (e.g. ``{'a': 1, 'b': 1}``).
            contraction_backend: ``"ordered"`` (default), ``"einsum"`` or
                ``"factorized"``. The last choice can prepare owned native
                static monomial factors without the dense coefficient. Reading
                its public ``coupling_array`` restores the genuine ordered
                ndarray and disables fusion. Integration wrappers must also
                receive ``contraction_backend="factorized"`` to retain fusion.
            contraction_max_bytes: Positive conservative array-payload budget.
                For factorized preparation, known native coefficient restoration
                above it raises before allocation. Rebuild with ordered or
                increase the budget when materialization is intended; unknown
                dynamic/custom shapes and process RSS are outside this bound.

        Returns:
            A :class:`DiagramIntegrand` that can evaluate the integrand at
            specific time/direction coordinates.
        """
        from .evaluate import (
            DiagramIntegrand,
            DynamicCouplingPromise,
            analyze_spatial,
        )

        from ._dense_contraction import validate_contraction_options

        validate_contraction_options(contraction_backend, contraction_max_bytes)
        spatial = analyze_spatial(self)

        fi = dict(fixed_indices) if fixed_indices else {}

        # Detect dynamic (callable) coupling values.
        dynamic_names = {
            name: fn
            for name, fn in coupling_values.items()
            if callable(fn) and not isinstance(fn, np.ndarray)
        }

        # Is this diagram affected by any callable coupling?  A
        # diagram that doesn't reference the callable's symbol
        # (e.g. the order-0 ``C(x,y)`` diagram when the user has
        # also declared a K non-local vertex for higher orders) can
        # go through the fully-static fast path, since the callable's
        # value is never needed.
        symbol_names_in_coupling = _collect_symbol_names(self.coupling_sum)
        active_dynamic = {
            name: fn
            for name, fn in dynamic_names.items()
            if name in symbol_names_in_coupling
        }

        if not active_dynamic:
            # No callable coupling is actually referenced, so strip
            # callables from coupling_values (they'd crash the
            # static evaluator) and evaluate statically.
            static_cv = {
                name: v
                for name, v in coupling_values.items()
                if name not in dynamic_names
            }
            if contraction_backend == "factorized":
                from ._factorized_coupling import try_build_factorized

                candidate = try_build_factorized(
                    self, spatial, static_cv, fi, contraction_max_bytes
                )
                if candidate is not None:
                    return candidate
            return build_static_integrand(
                self, static_cv, fi, spatial=spatial, integrand_type=DiagramIntegrand,
                _contraction_backend=contraction_backend, _contraction_max_bytes=contraction_max_bytes,
            )

        # Dynamic path.  Each occurrence of a callable symbol names its own
        # legs in ``spatial_args``.  The coupling sum of one non-local vertex
        # lists the symbol at every leg order the contraction produced,
        # K_{σ(abc)}(σ(y)), with each component index kept on its own leg, so
        # every term must be evaluated at its own leg order.  At order >= 2
        # the sum also lists every copy of a vertex (local or non-local) at
        # its own points, and routes the legs of non-local copies between
        # them, K(y_0, y_1, y_3) K(y_2, y_4, y_5) next to
        # K(y_0, y_1, y_2) K(y_3, y_4, y_5).  Every distinct
        # ``spatial_args`` tuple therefore gets a symbol of its own below and
        # is evaluated at its own points.  Up to 0.4.2 the callable was
        # evaluated once, at the first term's legs, and every term read that
        # tensor with its own indices: Σ_σ K_{σ(abc)}(y) instead of
        # Σ_σ K_{σ(abc)}(σ(y)).  Up to 0.5.0 a callable at more than one set
        # of points (two copies of one vertex) was refused.
        occurrences = _collect_symbol_occurrences(self.coupling_sum)
        for name in active_dynamic:
            if name not in occurrences:
                raise _no_spatial_args_error(name)

        static_values = {
            name: np.asarray(v)
            for name, v in coupling_values.items()
            if name not in dynamic_names
        }

        # One symbol per (callable, leg order): K@0, K@1, ...  The promise
        # evaluates each at its own legs and contracts the renamed sum, in
        # which every term reads the tensor of its own leg order.
        split_sum, legs_by_key = _split_callable_occurrences(
            self.coupling_sum,
            active_dynamic,
            reserved=set(coupling_values) | symbol_names_in_coupling,
        )
        promise = DynamicCouplingPromise(
            diagram_term=replace(self, coupling_sum=split_sum),
            static_values=static_values,
            dynamic_values={
                key: active_dynamic[name] for key, (name, _legs) in legs_by_key.items()
            },
            spatial_args_by_name={
                key: legs for key, (_name, legs) in legs_by_key.items()
            },
            fixed_indices=fi,
        )

        # Placeholder coupling_array so the existing vectorised code
        # that reads `ig.coupling_array` doesn't error before the
        # dynamic branch is taken.  The per-sample path fills in the
        # actual values.
        prop_shape = tuple(dim for _, dim in self.propagator_indices)
        placeholder = np.zeros(prop_shape, dtype=complex)

        return DiagramIntegrand(
            diagram_term=self,
            spatial=spatial,
            coupling_array=placeholder,
            fixed_indices=fi,
            dynamic_coupling=promise,
            _contraction_backend=contraction_backend,
            _contraction_max_bytes=contraction_max_bytes,
        )


class PerturbativeResult(ResultDrawing, _SymbolicResult[DiagramInfo, DiagramTerm]):
    __doc__ = _SymbolicResult.__doc__


_NATIVE_BUILD_INTEGRAND = DiagramTerm.__dict__["build_integrand"]
_NATIVE_BUILD_INTEGRAND_CODE = _NATIVE_BUILD_INTEGRAND.__code__

def _diagram_terms(seq, props, coupling, n_external_response, response_phase=True, *,
                   aligned_instances=False):
    return _make_diagram_terms(seq, props, coupling, n_external_response, response_phase,
                               aligned_instances=aligned_instances, term_type=DiagramTerm,
                               pin_absorbed=_pin_absorbed_leg_indices)


def _order_zero(observable, target, n_external_response, response_phase=True):
    return _make_order_zero(observable, target, n_external_response, response_phase,
                            term_type=DiagramTerm)


def _order_zero_term(props, n_external_response, response_phase=True):
    return _make_order_zero_term(props, n_external_response, response_phase, term_type=DiagramTerm)

def _collect_symbol_names(expr: Expr) -> set[str]:
    """Walk a coupling-sum tree and return the set of unique
    :class:`~sft_wick.expressions.Symbol` names present.

    Used by :meth:`DiagramTerm.build_integrand` to decide whether a
    callable coupling value is actually referenced by this
    particular diagram (so higher-order diagrams with the non-local
    vertex trigger the dynamic path, while lower-order ones keep
    the fast static path)."""
    return {s.name for s in _symbols_in(expr)}


def _collect_symbol_occurrences(expr: Expr) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Collect **every distinct** ``spatial_args`` tuple per Symbol name.

    A name mapping to more than one tuple means the coupling sits at
    more than one spacetime point in this diagram: two copies of a vertex at
    order >= 2, or a permutation-symmetrised non-local coupling sum.  A
    callable coupling then cannot be evaluated from a single coordinate tuple.

    Returns ``{name: (spatial_args, ...)}`` in first-seen order; symbols with
    no spatial args are omitted.
    """
    out: dict[str, list[tuple[str, ...]]] = {}
    for s in _symbols_in(expr):
        if s.spatial_args:
            seen = out.setdefault(s.name, [])
            args = tuple(s.spatial_args)
            if args not in seen:
                seen.append(args)
    return {k: tuple(v) for k, v in out.items()}


def _no_spatial_args_error(name: str) -> ValueError:
    """The error for a callable coupling whose symbol names no legs."""
    return ValueError(
        f"coupling_values['{name}'] is callable and the "
        f"symbol '{name}' appears in this diagram's "
        f"coupling_sum, but carries no spatial argument, so the "
        f"coordinates at which to evaluate it are unknown.  "
        f"Either pass '{name}' as an ndarray (a constant "
        f"coupling), or rebuild the Action so the vertex records "
        f"its point."
    )


def _split_callable_occurrences(
    expr: Expr,
    names: Iterable[str],
    reserved: Iterable[str] = (),
) -> tuple[Expr, dict[str, tuple[str, tuple[str, ...]]]]:
    """Give every leg order of a callable coupling its own symbol name.

    :meth:`DiagramTerm.build_integrand` evaluates a callable coupling at the
    coordinates of the legs listed in a symbol's ``spatial_args``, in that
    order.  The coupling sum of a non-local vertex lists one name at several
    leg orders, e.g. ``K_{abc}(y_0, y_1, y_2) + K_{bac}(y_1, y_0, y_2)``, and
    each term must be evaluated at its own.  The coupling evaluators look
    values up by symbol name, so each distinct ``(name, spatial_args)`` pair
    is renamed (``K@0``, ``K@1``, ... in first-seen order) and then reads its
    own tensor.  Index labels, leg labels and ``local`` are kept.

    Args:
        expr: a coupling sum.  ``Symbol``, ``Product`` and ``Sum`` nodes are
            rewritten; every other node is returned unchanged.
        names: the symbol names to split (the callable couplings).
        reserved: names already in use, which the new names avoid.

    Returns:
        ``(rewritten, legs_by_key)``: the rewritten expression, and
        ``{new_name: (name, spatial_args)}`` in first-seen order.

    Raises:
        ValueError: an occurrence of one of ``names`` carries no
            ``spatial_args``, so there is nowhere to evaluate it.
    """
    split = set(names)
    taken = set(reserved) | split
    key_of: dict[tuple[str, tuple[str, ...]], str] = {}
    legs_by_key: dict[str, tuple[str, tuple[str, ...]]] = {}
    count: dict[str, int] = {}

    def key_for(name: str, legs: tuple[str, ...]) -> str:
        if (name, legs) not in key_of:
            key = f"{name}@{count.get(name, 0)}"
            while key in taken:
                key += "'"
            count[name] = count.get(name, 0) + 1
            taken.add(key)
            key_of[(name, legs)] = key
            legs_by_key[key] = (name, legs)
        return key_of[(name, legs)]

    def rewrite(e: Expr) -> Expr:
        if isinstance(e, Symbol):
            if e.name not in split:
                return e
            if not e.spatial_args:
                raise _no_spatial_args_error(e.name)
            key = key_for(e.name, tuple(e.spatial_args))
            return Symbol(key, e.indices, e.spatial_args, e.local)
        if isinstance(e, Product):
            return Product(tuple(rewrite(f) for f in e.factors))
        if isinstance(e, Sum):
            return Sum(tuple(rewrite(t) for t in e.terms))
        return e

    return rewrite(expr), legs_by_key


_MAX_SYMBOL_PERMUTATIONS = factorial(7)


def compute_moment(
    observable: list[FieldOperator],
    action: Action,
    order: int,
    *,
    response_phase: bool = True,
    collect_topology: bool = True,
    diag_R: bool = False,
    diag_C: bool = False,
    iso_R: bool = False,
    iso_C: bool = False,
    target: str = "moment",
    certify: bool = False,
    routing: str = "enumerate",
) -> PerturbativeResult:
    r"""Compute the perturbative expansion of an observable.

    The default moment target evaluates the raw series

    .. math::

       \sum_{n=0}^{N} \frac{(-1)^n}{n!}\,
         \langle \mathcal{O}\, S_{\mathrm{int}}^{\,n} \rangle_{S_0}

    up to the requested perturbative order. For a normalized causal Itô
    MSR action, the vacuum partition function is one and this is the
    normalized moment. Generic raw actions need not have that property;
    the moment target does not insert a denominator. The connected target
    instead selects formal linked-cluster source contributions as described
    by the ``target`` argument and the connected-target guide.

    The expansion is Itô: :func:`~sft_wick.wick.r_vanishes` drops the
    equal-point :math:`R(x,x)` and every causal loop of R.  A Stratonovich
    SDE is computed in its Itô form (at L1,
    ``MultiplicativeImpulse(interpretation='stratonovich')``).  Setting
    :math:`\Theta(0)=\tfrac{1}{2}` without also emitting the Jacobian
    counter-term adds a spurious :math:`-k\,C(T,T)\,T/2` for a linear
    vertex (``test_F15_linear_vertex_reaches_the_stationary_value`` checks
    the value computed here).

    Args:
        observable: List of field operators defining the observable
            :math:`\mathcal{O}`.  A component label that is a numeric
            literal counts from 1 (``phi('1', 'x')`` is component 0); one
            outside ``1..n_components`` raises ``ValueError`` even when a
            later ``fixed_indices`` would pin it
            (:func:`check_literal_component_labels`).
        action: The interaction action :math:`S_{\mathrm{int}}`.
        order: Maximum perturbative order *N* to compute.
        response_phase: Whether the symbolic display shows the phase
            :math:`(-\mathrm{i})^n`, with *n* the number of response
            propagators of a term, the convention
            :math:`\langle\phi\,\psi\rangle = -\mathrm{i}\,R`.  It
            decides ``order_terms``, ``total`` and the LaTeX of each
            :class:`DiagramTerm`.  Numerical evaluation always applies the
            phase, since it is part of the value: this flag changes no
            number.
        collect_topology: If ``True``, group terms that share the
            same propagator spatial structure and factor out the
            propagators, summing the coupling coefficients with
            appropriately permuted indices.  If ``False``, build the
            expression pairing by pairing, with no
            :class:`DiagramTerm` above order 0;
            :meth:`~sft_wick.workflow.system.System.expand` refuses
            that, since it evaluates diagrams.
        diag_R: If ``True``, enforce diagonal response propagators
            :math:`R_{ij} = \delta_{ij} R`, eliminating one summation
            index per R propagator.
        diag_C: If ``True``, enforce diagonal correlation propagators
            :math:`C_{ij} = \delta_{ij} C`, eliminating one summation
            index per C propagator.
        iso_R: If ``True`` (implies ``diag_R``), further assume all
            diagonal R entries are equal, :math:`R_{ii} = R`.  The
            component index is dropped from R propagators entirely.
        iso_C: If ``True`` (implies ``diag_C``), the same for C.
        target: ``'moment'`` (default) keeps the legacy unnormalized
            expansion. ``'connected'`` keeps only diagrams connected through
            propagators and complete vertex instances, including nonlocal
            input-cumulant vertices. Each observable occurrence is a separate
            source insertion even at coincident coordinates. Under the
            linked-cluster assumptions this is the normalized formal source
            correlator; for a normalized causal Itô MSR action and physical
            insertions it is the joint cumulant. Generic raw actions need not
            have partition function one. This does not group composite
            observables or prove convergence/realizability of a probability law.
        routing: ``'enumerate'`` (default) expands each component routing.
            ``'multiplicity'`` averages same-role legs at local vertices and
            uses one weighted representative per typed topology class.
            At interacting orders, requires ``collect_topology=True``.
            Diagram records in this mode describe weighted representatives.
        certify: If ``True``, compare for every vertex sequence of every
            order the number of operator pairings the output stands for
            (the summed weight of its :class:`DiagramTerm` records and, on
            the enumeration path, the number of its :class:`DiagramInfo`
            records) with
            :func:`sft_wick._certify.count_valid_pairings`, which imports
            nothing from the package; check that
            :func:`~sft_wick.wick.r_classes` yields each R class once, that
            each class of labelled topologies has ``|G| / |Aut_V|``
            members, and that the multinomial coefficients of order ``n``
            add up to ``len(action.vertices) ** n``.  With
            ``collect_topology=False``, orders above 0 compare the number
            of DiagramInfo records only and have no class fields.  The
            record is :attr:`PerturbativeResult.certificate`, a
            :class:`~sft_wick.CountCertificate` with one row per sequence.
            With emitted terms and at most 14 operators per sequence,
            ``value_checks`` also compares synthetic contractions against an
            independent pairing sum. ``value_skip`` explains count-only rows.
            Its ``classes`` are the typed classes of the labelled
            topologies, which ``compute_moment_numerical`` emits;
            ``compute_moment`` groups its terms by another form, so its
            number of terms differs. The extra work depends on the number of
            eligible sequences and labelled pairings.
            The default is ``False``.

    Returns:
        A :class:`PerturbativeResult` containing order-by-order
        expressions, a combined total, and Feynman diagram information.

    Raises:
        CertificateError: With ``certify=True``, after the last order, when
            a check failed; its ``certificate`` holds every row and its
            ``failures`` one message per failed check.
        ValueError: With ``certify=True`` and an empty observable: the
            engines give the contraction of no operator the value 0, where
            the number of pairings is 1.
        TypeError: If ``certify`` is not a bool.
    """
    validate_target(target, observable)
    check_distinct_external_labels(observable, order)
    check_literal_component_labels(observable)
    certify = require_bool(certify, "certify", "compute_moment")
    validate_routing(routing)
    if routing == "multiplicity":
        if order > 0 and not collect_topology:
            raise ValueError("routing='multiplicity' requires collect_topology=True")
        terms, diagrams, certificate = _multiplicity_expansion(
            observable, action, order, target, "auto", certify,
            (diag_R, diag_C, iso_R, iso_C), response_phase, keep_diagrams=True,
        )
        expressions = {
            n: _expression_sum(_diagram_expression(dt) for dt in terms[n])
            for n in terms
        }
        return PerturbativeResult(
            expressions, _expression_sum(expressions.values()), diagrams, terms,
            target=target, certificate=certificate,
        )
    run = None
    if certify:
        run = _moment_certificate_run(
            observable, action, target, collect_topology, (diag_R, diag_C, iso_R, iso_C)
        )
    class_tap = None
    if run is not None:
        from ._certificate import SequenceClassTap
        class_tap = SequenceClassTap

    return expand_orders(
        observable, action, order, response_phase=response_phase, collect_topology=collect_topology,
        diag_R=diag_R, diag_C=diag_C, iso_R=iso_R, iso_C=iso_C, target=target,
        records=RecordTypes(PerturbativeResult, DiagramInfo, DiagramTerm, _diagram_terms),
        run=run,
        class_tap=class_tap, route_components=_enumerate_component_routings,
        collect_diagrams=collect_by_diagram,
    )

def _moment_certificate_run(observable, action, target, collect_topology, value_flags):
    """The certificate run of ``compute_moment(certify=True)``."""
    from ._canonical import BUILTIN_METHOD
    from ._certificate import CertificateRun

    _refuse_empty_observable(observable)
    if collect_topology:
        return CertificateRun("compute_moment", observable, action, target,
                              canonical=BUILTIN_METHOD.label, value_flags=value_flags)
    return CertificateRun("compute_moment/operator", observable, action, target,
                          value_flags=value_flags)

def _symmetrized_symbol(instance: VertexInstance) -> Expr:
    """Average the bare coupling over independent phi and psi permutations."""
    vertex = instance.vertex
    symbol = instance.coupling_symbol
    if not vertex.local and not vertex.leg_groups and vertex.leg_symmetry != "symmetrize":
        return symbol
    operators = instance.field_operators
    role_groups = [
        tuple(i for i, op in enumerate(operators) if op.field.is_physical == physical)
        for physical in (True, False)
    ]
    if vertex.leg_groups:
        # The topology counts all routings of the same field at one point.
        # An ordered tensor needs the exact average over just those slots.
        partition = (vertex.leg_groups if vertex.leg_symmetry == "symmetrize"
                     else vertex.slot_points)
        role_groups = [tuple(i for i in role if partition[i] == group)
                       for group in sorted(set(partition)) for role in role_groups]
    groups = []
    for positions in role_groups:
        if len(positions) < 2:
            continue
        if len({operators[i].field.n_components for i in positions}) != 1:
            raise ValueError("symmetric legs of one field role must have the same dimension")
        if (not operators[positions[0]].field.is_scalar
                or len({operators[i].spatial_arg for i in positions}) > 1):
            groups.append(positions)
    if not groups:
        return symbol
    count = prod(factorial(len(positions)) for positions in groups)
    if count > _MAX_SYMBOL_PERMUTATIONS:
        raise ValueError(
            f"routing='multiplicity' needs {count} permutations of {vertex.coupling!r}; "
            f"the explicit coupling average supports at most {_MAX_SYMBOL_PERMUTATIONS}. "
            "Use routing='enumerate'."
        )

    variants = []
    for choices in product(*(permutations(positions) for positions in groups)):
        assignment = list(range(len(operators)))
        for positions, permutation in zip(groups, choices, strict=True):
            for old, new in zip(positions, permutation, strict=True):
                assignment[old] = new
        routed = [operators[i] for i in assignment]
        variants.append(Symbol(
            symbol.name,
            tuple(op.component_index for op in routed if op.component_index is not None),
            symbol.spatial_args if vertex.local or (vertex.leg_groups and vertex.group_mode == "spacetime")
            else tuple(op.spatial_arg for op in routed),
            local=vertex.local,
        ))
    return Product((Rational(1, count), Sum(tuple(variants))))


def _multiplicity_expansion(
    observable, action, order, target, canonical, certify, flags,
    response_phase=True, *, keep_diagrams=False,
):
    """Construct one weighted term per typed orbit without component routing."""
    from ._canonical import SequenceLayout, _type_identity, make_keyer, resolve_canonical_method
    from ._multiplicity import weighted_topologies

    method = resolve_canonical_method(canonical, stacklevel=4)
    run = None
    if certify:
        _refuse_empty_observable(observable)
        from ._certificate import CertificateRun

        run = CertificateRun("multiplicity", observable, action, target,
                             canonical=method.label, value_flags=flags)
    diag_R, diag_C, iso_R, iso_C = flags
    n_external = sum(op.field.is_response for op in observable)
    result = {}
    diagrams = {}
    for n in range(order + 1):
        tally = None if run is None else run.begin_order(n)
        terms = []
        infos = []
        spans = []
        if n == 0:
            _, pairings, terms = _order_zero(observable, target, n_external, response_phase)
            if keep_diagrams:
                infos.extend(DiagramInfo(observable, [], p, Rational(1), 0) for p in pairings)
            if tally is not None:
                _tally_order_zero(tally, observable, target)
                spans.append((0, 0, len(terms), Rational(1), ()))
        for seq in _vertex_sequences(
            observable, action, n, target,
            combinations=None if tally is None else tally.combinations,
        ):
            start = len(terms)
            layout = SequenceLayout.from_sequence(seq, observable)
            keyer = make_keyer(layout, method)
            vertex_types = tuple(
                (tuple(instance.spatial_variables), (
                    *_type_identity(instance.vertex)[:5], instance.vertex.leg_symmetry,
                ))
                for instance in seq.instances
            )
            coupling = None
            if tally is not None:
                tally.add_r_classes(seq.index, *_r_class_census(seq.operators))
            for props, pairing, routes, copies in weighted_topologies(
                seq.operators, layout, keyer, seq.incidence,
            ):
                if seq.grouped_time_aliases and not seq.allows_r_edges(
                    (p.spatial_left, p.spatial_right) for p in props if p.kind == "R"
                ):
                    continue
                if coupling is None:
                    coupling = Product(tuple(_symmetrized_symbol(vi) for vi in seq.instances))
                coefficient = Rational(seq.prefactor.numerator * routes * copies,
                                       seq.prefactor.denominator)
                dt, = _diagram_terms(seq, tuple(props), coupling, n_external,
                                     response_phase, aligned_instances=True)
                terms.append(replace(
                    dt, rational_prefactor=coefficient, vertex_types=vertex_types,
                ))
                if keep_diagrams:
                    infos.append(DiagramInfo(observable, seq.instances, pairing, coefficient, n))
                if tally is not None:
                    tally.add_topology(seq.index, layout, keyer.key(props), props, count=copies)
            if tally is not None:
                spans.append((seq.index, start, len(terms), seq.prefactor, seq.instances))
        if any(flags):
            terms = [dt.apply_diagonal(diag_R=diag_R, diag_C=diag_C, iso_R=iso_R, iso_C=iso_C)
                     for dt in terms]
        if tally is not None:
            for index, a, b, prefactor, _ in spans:
                tally.add_terms(index, map(terms.__getitem__, range(a, b)), prefactor)
            run.end_order(tally, terms, ((i, a, b, vi) for i, a, b, _, vi in spans))
        result[n] = terms
        if keep_diagrams:
            diagrams[n] = infos
    if run is None:
        return result, diagrams, None
    certificate, error = run.outcome()
    if error is not None:
        result = diagrams = terms = infos = None
        raise error
    return result, diagrams, certificate

def _eval_symbolic_batched(
    expr: Expr,
    symbol_values_batched: dict,
    index_map: dict[str, int],
    n_samples: int,
) -> "np.ndarray":
    """Vectorised counterpart of :func:`_eval_symbolic`.

    Walks the symbolic expression tree once and returns an array of
    shape ``(n_samples,)`` instead of a scalar.  ``Symbol`` values in
    ``symbol_values_batched`` may carry a leading sample axis (so the
    array shape is ``(n_samples,) + (N,) * rank``); static (non-batched)
    arrays of shape ``(N,) * rank`` are also accepted and broadcast
    automatically.  All other node types collapse to scalars and are
    promoted to ``(n_samples,)`` only when the parent ``Product`` /
    ``Sum`` mixes them with a batched child.

    For node types that cannot be cheaply vectorised
    (``Propagator``, ``IntegralOver``, ``SumOverIndex``, ``DiracDelta``)
    a :class:`NotImplementedError` is raised so the caller can fall back
    to the scalar per-sample loop.  These nodes never appear in the
    ``coupling_sum`` of a :class:`DiagramTerm` (couplings are strictly
    products / sums of ``Symbol``, ``KroneckerDelta``, ``Rational`` and
    ``ImaginaryUnit`` after :func:`apply_response_phase`), so the
    fallback only triggers for unusual user inputs.

    Args:
        expr: The symbolic expression (typically a ``DiagramTerm``'s
            ``coupling_sum``).
        symbol_values_batched: ``{name: ndarray}`` mapping coupling
            symbol names to either ``(n_samples, *kappa_shape)`` arrays
            (dynamic / per-sample) or ``(*kappa_shape,)`` arrays
            (static, broadcast across the sample axis).
        index_map: ``{index_name: int_value}`` for component indices
            pinned by the caller (e.g. propagator-index outer loop or
            ``fixed_indices``).
        n_samples: Length of the sample axis.

    Returns:
        A complex or float ``(n_samples,)`` array.
    """
    if isinstance(expr, Rational):
        return expr.numerator / expr.denominator  # scalar; broadcast later
    if isinstance(expr, ImaginaryUnit):
        return 1j  # scalar; broadcast later
    if isinstance(expr, Symbol):
        arr = symbol_values_batched[expr.name]
        if not expr.indices:
            # No component index to address the array by.  Two cases
            # produce this, and they need different handling:
            #
            # * a genuinely scalar symbol: ``arr`` is already
            #   ``(n_samples,)`` or a bare scalar;
            # * a rank-m coupling in a SINGLE-COMPONENT system.  With
            #   ``n_components = 1`` there is nothing to sum over, so
            #   the simplifier elides the indices, but the coupling
            #   array keeps its rank-m shape, ``(1,) * m``, or
            #   ``(n_samples,) + (1,) * m`` from a callable.  Those
            #   trailing axes are length 1 by construction, so
            #   reshaping away is exact.  :func:`_eval_symbolic` has
            #   always tolerated this ("size-1 array in any shape");
            #   the batched path used to return the array whole and
            #   blow up in the caller's ``broadcast_to``.
            a = np.asarray(arr)
            if a.ndim == 0 or a.shape == (n_samples,):
                return arr
            if a.size == n_samples:
                return a.reshape(n_samples)
            if a.size == 1:
                return a.reshape(())
            raise ValueError(
                f"coupling {expr.name!r} carries no component index in "
                f"this term, so it must be a scalar per sample, but the "
                f"supplied array has shape {a.shape} (n_samples="
                f"{n_samples}).  A rank-m coupling reaches this branch "
                f"only in a single-component system, where every "
                f"component axis has length 1."
            )

        # Resolve component indices to integers (literal '1' → 0 etc.)
        idx = tuple(_resolve_index(i, index_map) for i in expr.indices)
        # Detect whether ``arr`` carries a leading sample axis.
        # rank of the static tensor is len(expr.indices); compare
        # ``arr.ndim`` to decide whether to prepend ``slice(None)``.
        if arr.ndim == len(idx) + 1:
            # Batched: arr shape is (n_samples,) + (N,)*rank.
            return arr[(slice(None),) + idx]
        if arr.ndim == len(idx):
            # Static: shape is (N,)*rank; return scalar, and the caller's
            # Product / Sum logic will broadcast.
            return arr[idx]
        raise ValueError(
            f"Symbol {expr.name!r} has rank {len(idx)} but the supplied "
            f"array has shape {arr.shape}; expected either rank or "
            f"rank+1 (with leading sample axis of length {n_samples})."
        )
    if isinstance(expr, KroneckerDelta):
        first = _delta_component(expr.index1, index_map)
        return 1.0 if first == _delta_component(expr.index2, index_map) else 0.0
    if isinstance(expr, Product):
        result: object = 1.0
        for f in expr.factors:
            result = result * _eval_symbolic_batched(
                f,
                symbol_values_batched,
                index_map,
                n_samples,
            )
        return result
    if isinstance(expr, Sum):
        terms = [
            _eval_symbolic_batched(
                t,
                symbol_values_batched,
                index_map,
                n_samples,
            )
            for t in expr.terms
        ]
        if not terms:
            return 0.0
        total = terms[0]
        for t in terms[1:]:
            total = total + t
        return total
    raise NotImplementedError(
        f"_eval_symbolic_batched: node type {type(expr).__name__} "
        "is not vectorisable; caller should fall back to the scalar "
        "per-sample loop."
    )

def compute_moment_numerical(
    observable: list[FieldOperator],
    action: Action,
    order: int,
    *,
    diag_R: bool = False,
    diag_C: bool = False,
    iso_R: bool = False,
    iso_C: bool = False,
    n_jobs: int = 1,
    target: str = "moment",
    canonical: str = "auto",
    certify: bool = False,
    routing: str = "enumerate",
) -> dict[int, list[DiagramTerm]]:
    r"""Compute diagram terms, grouping topologies by a canonical key.

    A faster alternative to :func:`compute_moment` that groups the labelled
    topologies of each vertex sequence by a graph canonical key
    (:mod:`sft_wick._canonical`) in place of the :math:`k!` search over
    relabellings, which makes order 6 feasible.  Two topologies share a
    key when a relabelling of the integrated points maps one onto the
    other while it keeps every vertex: points of one local vertex permute
    among themselves, and instances of one non-local vertex permute as
    whole leg tuples, leg by leg.  The terms are emitted class by class,
    one per component routing.

    Optionally parallelizes the canonical keys and component routing steps
    with ``joblib``, which is installed with the package.

    Args:
        observable: Field operators defining the observable.  A numeric
            literal component label counts from 1, as in
            :func:`compute_moment`.
        action: The interaction action.
        order: Maximum perturbative order.
        diag_R: Enforce diagonal R propagators.
        diag_C: Enforce diagonal C propagators.
        iso_R: Isotropic R (implies ``diag_R``).
        iso_C: Isotropic C (implies ``diag_C``).
        n_jobs: Number of parallel workers for the canonical keys and
            component routing.  ``1`` = sequential (default),
            ``-1`` = use all CPU cores.  Requires ``joblib``.
        target: ``'moment'`` (default) or ``'connected'``; the latter selects
            occurrence/vertex incidence before expensive canonicalization
            and routing when labels have distinct owners. Labels shared by
            different owners use exact per-routing filtering. The normalized
            formal source-correlator interpretation and its assumptions are
            described in :func:`compute_moment`.
        canonical: The method of the canonical keys.  ``'auto'`` (default)
            uses pynauty when it is installed (``pip install
            "sft-wick[nauty]"``) and the built-in method otherwise;
            ``'builtin'`` and ``'pynauty'`` select one.  Both give the same
            classes, so the same terms in the same order.  An installed
            pynauty that fails to import or is older than 2.8.8 gives a
            ``RuntimeWarning`` under ``'auto'`` and the built-in method.
            The method is chosen once per call; workers under ``n_jobs``
            use it as well.
        routing: ``'enumerate'`` (default) or ``'multiplicity'``.
            Multiplicity uses the leg averages and weighted representatives
            of :func:`compute_moment`` and runs serially.
        certify: If ``True``, check the counts and values of the output as
            :func:`compute_moment` does: the summed term weight of every
            vertex sequence against the standalone counter, the R classes,
            and the size of every class of the canonical grouping. Value
            checks use synthetic matrices keyed by role and, on the
            enumeration path, individual point, for sequences of at most
            14 operators. The point-dependent fixture is not invariant
            under the dummy-point relabellings of multiplicity routing. The
            certificates of the two key methods compare equal; their
            uncompared field ``canonical`` names the method and, for
            pynauty, its build.

    Returns:
        ``{order_n: [DiagramTerm, ...]}`` for each order with
        non-zero contributions.  Use :meth:`DiagramTerm.build_integrand`
        for numerical evaluation.  With ``certify=True`` the dict is a
        ``dict`` subclass whose attribute ``certificate`` is the
        :class:`~sft_wick.CountCertificate`; ``dict(result)`` drops it.

    Raises:
        ValueError: If two external operators share a spatial label at
            an interacting order.  This engine drives the same
            label-keyed :func:`sft_wick.wick.wick_contract_spatial` as
            :func:`compute_moment`, so it inherits the same collapse and
            must refuse the same spelling; see
            :func:`check_distinct_external_labels`.  Also if a numeric
            literal component label lies outside ``1..n_components``
            (:func:`check_literal_component_labels`), and if
            ``canonical`` is not ``'auto'``, ``'builtin'`` or
            ``'pynauty'``.  Also with ``certify=True`` and an empty
            observable: the engines give the contraction of no operator
            the value 0, where the number of pairings is 1.
        ImportError: If ``canonical='pynauty'`` and pynauty cannot be
            imported or is older than 2.8.8.
        CertificateError: With ``certify=True``, after the last order, when
            a check failed; its ``certificate`` holds every row and its
            ``failures`` one message per failed check.
        TypeError: If ``certify`` is not a bool.
    """
    validate_target(target, observable)
    check_distinct_external_labels(observable, order)
    check_literal_component_labels(observable)
    certify = require_bool(certify, "certify", "compute_moment_numerical")
    validate_routing(routing)
    if routing == "multiplicity":
        terms, _, certificate = _multiplicity_expansion(
            observable, action, order, target, canonical, certify,
            (diag_R, diag_C, iso_R, iso_C),
        )
        result = {n: diagrams for n, diagrams in terms.items() if diagrams}
        if certificate is None:
            return result
        from ._certificate import CertifiedTerms

        return CertifiedTerms(result, certificate=certificate)
    if certify:
        _refuse_empty_observable(observable)
    from ._canonical import (
        ClassGroups,
        SequenceLayout,
        make_keyer,
        resolve_canonical_method,
    )

    # stacklevel=3: a warning about a broken pynauty names the caller's line.
    method = resolve_canonical_method(canonical, stacklevel=3)
    run = None
    if certify:
        from ._certificate import CertificateRun

        run = CertificateRun("compute_moment_numerical", observable, action,
                             target, canonical=method.label,
                             value_flags=(diag_R, diag_C, iso_R, iso_C))
    # E_psi: response legs carried by the observable itself.  Fixes the
    # phase needed to rotate a diagram value onto the real axis.
    n_external = sum(1 for op in observable if op.field.is_response)

    diag_R = diag_R or iso_R
    diag_C = diag_C or iso_C

    result: dict[int, list[DiagramTerm]] = {}

    for n in range(order + 1):
        integrands: list[DiagramTerm] = (
            _order_zero(observable, target, n_external)[2] if n == 0 else []
        )
        tally = None if run is None else run.begin_order(n)
        # (index, term start, term end, prefactor, instances)
        spans: list[tuple] = []
        if tally is not None and n == 0:
            _tally_order_zero(tally, observable, target)
            spans.append((0, 0, len(integrands), Rational(1), ()))

        for seq in _vertex_sequences(
            observable, action, n, target,
            combinations=None if tally is None else tally.combinations,
        ):
            if tally is not None:
                tally.add_r_classes(seq.index, *_r_class_census(seq.operators))
                term_start = len(integrands)
            # Spatial topology enumeration
            spatial_results = seq.spatial_topologies()
            if not spatial_results:
                continue

            topo_list = list(spatial_results.values())
            keyer = make_keyer(SequenceLayout.from_sequence(seq, observable), method)

            def _process_topology(ref_props, rep_pairing):
                """Canonical key and pruned routing for one topology."""
                # The moment target keys before routing, as the legacy
                # pipeline did.  keyer.key is pure, so the order changes
                # only the work done, not the output.
                key = keyer.key(ref_props) if seq.incidence is None else None
                routing_records = _enumerate_component_routings(
                    ref_props,
                    rep_pairing,
                    seq.operators,
                    seq.points,
                )
                if seq.incidence is not None:
                    routing_records = seq.incidence.select_routings(routing_records)
                if not routing_records:
                    return None, []
                if key is None:
                    key = keyer.key(ref_props)
                return key, [props for props, _pairing in routing_records]

            # Run pipeline (parallel if beneficial).  Workers get the bound
            # keyer and never choose a method; only a missing joblib falls
            # back to the serial loop, so an import error inside a worker
            # is raised.
            run_parallel = n_jobs != 1 and len(topo_list) > 100
            if run_parallel:
                try:
                    from joblib import Parallel, delayed
                except ImportError:
                    run_parallel = False
            if run_parallel:
                topo_results = Parallel(n_jobs=n_jobs)(
                    delayed(_process_topology)(rp, p) for rp, p in topo_list
                )
            else:
                topo_results = [_process_topology(rp, p) for rp, p in topo_list]

            # Group by canonical key; a key of another method or another
            # sequence is refused.
            canon_groups = ClassGroups(keyer.prefix)
            for key, routings in topo_results:
                if routings:
                    canon_groups.add(key, routings)
            if tally is not None:
                for (ref_props, _pairing), (key, routings) in zip(
                    topo_list, topo_results
                ):
                    if routings:
                        tally.add_topology(seq.index, keyer.layout, key, ref_props)

            # One DiagramTerm per routing.  Each routing has its own
            # propagator component indices and the coupling uses the
            # vertex's static field ordering (the coupling IS a vertex
            # property; the routing only changes which propagator carries
            # which component index).
            coupling = _pure_coupling(seq.instances)
            for all_routing_props in canon_groups.groups():
                for props in all_routing_props:
                    integrands.extend(
                        _diagram_terms(seq, tuple(props), coupling, n_external)
                    )
            if tally is not None:
                spans.append((seq.index, term_start, len(integrands), seq.prefactor,
                              seq.instances))

        # Apply diagonal constraints
        if (diag_R or diag_C) and integrands:
            integrands = [
                dt.apply_diagonal(
                    diag_R=diag_R,
                    diag_C=diag_C,
                    iso_R=iso_R,
                    iso_C=iso_C,
                )
                for dt in integrands
            ]

        if tally is not None:
            # apply_diagonal keeps the order and the number of the terms.
            for index, a, b, prefactor, _instances in spans:
                tally.add_terms(index, map(integrands.__getitem__, range(a, b)),
                                prefactor)
            run.end_order(tally, integrands, (
                (i, a, b, instances) for i, a, b, _, instances in spans
            ))

        if integrands:
            result[n] = integrands

    if run is None:
        return result
    certificate, error = run.outcome()
    if error is not None:
        # The traceback keeps this frame: drop the output first.
        result = integrands = spans = tally = None
        spatial_results = topo_list = topo_results = canon_groups = None
        all_routing_props = props = routings = ref_props = _pairing = None
        raise error
    from ._certificate import CertifiedTerms

    return CertifiedTerms(result, certificate=certificate)


# Method identity witnesses for conservative dynamic sample-zero admission.
_NATIVE_COMPILE_PLAN = compile_coupling_plan
_NATIVE_COUPLING_METHODS = {
    name: DiagramTerm.__dict__[name]
    for name in (
        "evaluate_coupling",
        "evaluate_coupling_batched",
        "response_phase_factor",
        "propagator_indices",
        "coupling_only_indices",
        "_coupling_execution_plan",
    )
}
