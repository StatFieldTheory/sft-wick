"""Symbolic perturbation results and diagram records."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

import numpy as np

from .coupling import _eval_symbolic, build_static_integrand
from .expressions import (
    ZERO,
    Expr,
    ImaginaryUnit,
    IntegralOver,
    Product,
    Propagator,
    Rational,
    Sum,
    SumOverIndex,
    Symbol,
    TimeDelta,
    i_power,
)
from .fields import FieldOperator
from .indices import (
    fresh_names,
)
from .simplify import (
    _apply_index_sub,
    diagonal_index_sub,
    expr_labels,
    simplify,
    strip_isotropic,
)
from .vertices import VertexInstance
from .wick import (
    Pairing,
)


_InfoT = TypeVar("_InfoT", bound="DiagramInfo")
_TermT = TypeVar("_TermT", bound="DiagramTerm")


class PerturbativeResult(Generic[_InfoT, _TermT]):
    """Container for the result of a perturbative calculation.

    Stores the symbolic expression at each perturbative order together
    with the corresponding Feynman diagrams.

    Attributes:
        order_terms: Mapping from perturbative order *n* to the
            simplified expression for that order.
        total: Sum of all non-zero order contributions.
        diagrams_by_order: Mapping from perturbative order *n* to the
            list of :class:`DiagramInfo` records at that order.
        diagram_terms_by_order: Mapping from perturbative order *n* to its
            :class:`DiagramTerm` list, with no key for an order whose
            diagrams ``collect_topology=False`` did not build.
        certificate: The :class:`~sft_wick.CountCertificate` of a
            ``certify=True`` call, else ``None``.
    """

    # Class default also supplies metadata for old pickled moment results.
    target = "moment"
    # Likewise for results without a certificate, pickled ones included.
    certificate = None

    def __init__(
        self,
        order_terms: dict[int, Expr],
        total: Expr,
        diagrams_by_order: dict[int, list[_InfoT]],
        diagram_terms_by_order: dict[int, list[_TermT]] | None = None,
        target: str = "moment",
        certificate=None,
    ) -> None:
        self.order_terms = order_terms
        self.target = target
        self.total = total
        self.diagrams_by_order = diagrams_by_order
        self.diagram_terms_by_order: dict[int, list[_TermT]] = (
            diagram_terms_by_order or {}
        )
        if certificate is not None:
            self.certificate = certificate

    def order(self, n: int) -> Expr:
        """Get the contribution at a specific perturbative order.

        Args:
            n: The perturbative order (0, 1, 2, ...).

        Returns:
            The simplified expression at order *n*, or ``ZERO`` if that
            order has no contribution.
        """
        return self.order_terms.get(n, ZERO)

    def diagram_terms(self, order: int) -> list[_TermT]:
        """Structured diagram contributions for numerical evaluation.

        Each :class:`DiagramTerm` carries the propagators, coupling
        coefficient, prefactor, and index structure needed to evaluate
        a single Feynman diagram numerically.

        Populated when ``collect_topology=True`` (the default).

        Args:
            order: The perturbative order.

        Returns:
            List of :class:`DiagramTerm` at that order, or empty list.

        Raises:
            ValueError: when the order has an expression and no diagrams,
                as ``collect_topology=False`` leaves it above order 0.  An
                empty list integrates to 0.
        """
        terms = self.diagram_terms_by_order.get(order, [])
        if not terms and not _is_zero(self.order_terms.get(order, ZERO)):
            raise ValueError(
                f"Order {order} has an expression and no diagrams, which is "
                f"what collect_topology=False builds above order 0, so it "
                f"has no numerical evaluation.  Keep collect_topology on."
            )
        return terms


class DiagramInfo:
    """Lightweight record of a Feynman diagram for deferred construction.

    The actual :class:`~sft_wick.diagrams.FeynmanDiagram` graph is built
    lazily via :meth:`to_feynman_diagram` to avoid up-front cost when
    many diagrams are generated.

    Attributes:
        observable_ops: Field operators forming the observable.
        vertex_instances: Instantiated vertices contributing to this diagram.
        pairing: The Wick contraction pairing (tuple of index pairs).
        coefficient: Rational prefactor for this diagram.
        order: The perturbative order at which this diagram appears.
    """

    def __init__(
        self,
        observable_ops: list[FieldOperator],
        vertex_instances: list[VertexInstance],
        pairing: Pairing,
        coefficient: Rational,
        order: int,
    ) -> None:
        self.observable_ops = observable_ops
        self.vertex_instances = vertex_instances
        self.pairing = pairing
        self.coefficient = coefficient
        self.order = order


@dataclass(frozen=True)
class DiagramTerm:
    """A single Feynman diagram's contribution, structured for numerical evaluation.

    The full contribution is::

        rational_prefactor × response_phase_factor × coupling_sum × ∏ propagators

    summed over ``summation_indices`` and integrated over ``integration_vars``.

    Attributes:
        propagators: Tuple of propagators forming the diagram.
        coupling_sum: Symbolic coupling expression (sum of permuted
            couplings), **without** the rational prefactor.
        rational_prefactor: The ``(-1)^n / n! × multinomial`` coefficient.
        integration_vars: Spatial variables to integrate over.
        summation_indices: ``(index_name, dimension)`` pairs for component
            index summations.
        n_response: Number of R propagators (determines the response phase).
        response_phase: Whether :meth:`to_latex` and
            :meth:`to_latex_evaluated` show the response phase.  Display
            only: :meth:`evaluate_coupling` and everything numerical apply
            ``(-i)^n_response`` whatever this says, since the phase is part
            of the value of the diagram.
    """

    propagators: tuple[Propagator, ...]
    coupling_sum: Expr
    rational_prefactor: Rational
    integration_vars: tuple[str, ...]
    summation_indices: tuple[tuple[str, int], ...]
    n_response: int
    # Maps each non-representative internal spatial label to its
    # canonical time representative for equal_time NonLocalVertex
    # vertices. Default empty tuple means "no time aliasing"; the
    # m legs of each contributing vertex integrate independently
    # (the original sft-wick contract). When non-empty, the named
    # labels share a single time integration variable while keeping
    # independent spatial labels --- this is the equal-shell
    # cumulant case (see ``NonLocalVertex.equal_time``).
    equal_time_aliases: tuple[tuple[str, str], ...] = ()
    # ``(partner_label, leg_label)`` pairs identifying R-propagators
    # whose factor has been absorbed into an upstream ``κ^(m)_R``
    # callable (``NonLocalVertex(already_R_contracted=True)``). The
    # propagator stays in ``self.propagators`` so direction-group
    # union-find continues to identify the leg with its partner, but
    # the integrand R-product loop skips its R-factor (replaces by 1),
    # the leg time is aliased onto the partner via
    # ``equal_time_aliases``, and per-leg coupling lookups receive the
    # partner coordinates instead of the κ leg's own. Empty tuple ⇒
    # no R-absorption (original sft-wick contract).
    r_absorbed_pairs: tuple[tuple[str, str], ...] = ()
    #: Number of **external** response legs carried by the observable
    #: itself (``E_psi``).  Together with ``n_response`` this fixes the
    #: phase of the diagram: with ``n_R = sum_v n_psi(v) + E_psi`` and the
    #: package's ``(-i)^{n_R}`` factor, a diagram evaluates to
    #: ``i^{-E_psi} * (a real number)`` provided each vertex coupling
    #: carries the ``(+/-i)^{n_psi(v)}`` factor demanded by
    #: ``<phi psi> = -i R``.  So ``i^{E_psi}`` rotates the raw value onto
    #: the real axis; see :meth:`observable_phase_factor`.
    n_external_response: int = 0
    response_phase: bool = field(default=True, compare=False)
    #: Ordered point labels and source template identity for multiplicity
    #: terms. Legacy collected terms may have lost this assignment.
    vertex_types: tuple[tuple[tuple[str, ...], tuple], ...] = field(
        default=(), compare=False, repr=False,
    )
    # (point, anchor, lag) means t_point = t_anchor - lag.
    time_lags: tuple[tuple[str, str, float], ...] = ()
    # Template identity and ordered coordinates for each grouped occurrence.
    group_templates: tuple[tuple[str, tuple[str, ...], tuple[str, ...],
                                 tuple[int, ...], str], ...] = ()

    @property
    def propagator_indices(self) -> tuple[tuple[str, int], ...]:
        """Summation indices that appear in at least one propagator."""
        prop_idx_set: set[str] = set()
        for p in self.propagators:
            if p.index_left:
                prop_idx_set.add(p.index_left)
            if p.index_right:
                prop_idx_set.add(p.index_right)
        return tuple(item for item in self.summation_indices if item[0] in prop_idx_set)

    @property
    def coupling_only_indices(self) -> tuple[tuple[str, int], ...]:
        """Summation indices that appear only in the coupling sum, not in any propagator."""
        prop_idx_set: set[str] = set()
        for p in self.propagators:
            if p.index_left:
                prop_idx_set.add(p.index_left)
            if p.index_right:
                prop_idx_set.add(p.index_right)
        return tuple(
            item for item in self.summation_indices if item[0] not in prop_idx_set
        )

    @property
    def noise_power(self) -> int:
        """Formal weak-noise power of the diagram in the supplied MSR action.

        A covariance line contributes one power and a vertex with q response
        legs contributes q - 1. All covariance contributions, including
        initial Gaussian fluctuations, scale together. The coefficients of
        the lowered one-response drift vertices are held fixed.

        Each response vertex leg consumes one R line, including an absorbed
        R. Subtract the observable's response legs and one per vertex from
        the total R count to sum q - 1 over all vertices. A collected
        coupling monomial represents each vertex by one symbol.
        """
        covariance_lines = sum(prop.kind == "C" for prop in self.propagators)
        return (
            covariance_lines
            + self.n_response
            - self.n_external_response
            - _coupling_vertex_count(self.coupling_sum)
        )

    def spatial_topology(self) -> list[tuple[str, str, str]]:
        """Return ``(kind, spatial_left, spatial_right)`` for each propagator."""
        return [(p.kind, p.spatial_left, p.spatial_right) for p in self.propagators]

    def response_phase_factor(self) -> complex:
        """Return ``(-i)^n_response`` as a complex number."""
        return i_power(-self.n_response)

    def observable_phase_factor(self) -> complex:
        r"""Return ``i^{E_psi}``, the factor that rotates this diagram's raw
        value onto the real axis.

        **Reality theorem.**  Let the diagram have vertices ``v`` with
        ``n_psi(v)`` response legs, and let the observable carry ``E_psi``
        external response legs.  Every psi must contract into an R (because
        ``<psi psi> = 0``), so ``n_R = sum_v n_psi(v) + E_psi``.  If each
        vertex coupling carries the ``(+/-i)^{n_psi(v)}`` factor demanded by
        ``<phi psi> = -i R``, then::

            (-i)^{n_R} * i^{n_R - E_psi} = i^{-E_psi}

        so the value equals ``i^{-E_psi}`` times a real number.  Multiplying by
        ``i^{E_psi}`` therefore lands exactly on the real axis.  A residual
        imaginary part means the *action* is mis-specified.  Report it
        rather than guessing a sign.

        In particular ``E_psi = 0`` (an observable built only from physical
        fields) gives a strictly real value, which is why taking ``.real`` is
        correct there and taking ``abs()`` never is.
        """
        return i_power(self.n_external_response)

    def _coupling_dtype(self, pref: complex, coupling_values: dict) -> type:
        """``complex`` iff the prefactor, a supplied array or the coupling
        expression itself is imaginary, else ``float``.

        The expression counts because a real array times an ``I`` factor in
        ``coupling_sum`` is imaginary, and a ``float`` result would drop it.
        """
        if (
            isinstance(pref, complex)
            or any(np.iscomplexobj(v) for v in coupling_values.values())
            or any(isinstance(leaf, ImaginaryUnit) for leaf in _leaves(self.coupling_sum))
        ):
            return complex
        return float

    def evaluate_coupling(
        self,
        coupling_values: dict,
        fixed_indices: dict[str, int] | None = None,
    ) -> "np.ndarray":
        """Substitute numeric coupling tensor values and return an array.

        The output is indexed by **propagator indices** only.  For each
        combination of propagator index values the coupling sum is
        evaluated by summing over **coupling-only indices** (indices that
        appear in the coupling expression but in no propagator).  This
        matches the natural contraction order: fix the propagator legs,
        then sum the vertex factors internally.

        Args:
            coupling_values: ``{name: array}`` mapping coupling names to
                NumPy arrays.  For a rank-3 coupling ``F``, the array
                shape should be ``(N, N, N)`` where *N* is the number
                of field components.
            fixed_indices: Optional ``{index_name: int_value}`` for
                indices pinned by external constraints (e.g. observable
                component indices like ``{'1': 0}``).

        Returns:
            NumPy array with shape ``(dim_i0, dim_i1, ...)`` for the
            propagator indices, with ``rational_prefactor`` and the MSR
            response phase ``(-i)^n_response`` already applied.  Returns
            a 0-d array when there are no propagator indices.  The result
            is complex whenever ``n_response % 4 in {1, 3}`` or the
            coupling tensors are complex-valued.
        """
        import numpy as np

        phase = self.response_phase_factor()  # (-i)^n_response
        pref = phase * (
            self.rational_prefactor.numerator / self.rational_prefactor.denominator
        )
        base_map: dict[str, int] = dict(fixed_indices) if fixed_indices else {}
        dtype = self._coupling_dtype(pref, coupling_values)

        prop_idx = self.propagator_indices  # outer axes of result
        coup_idx = self.coupling_only_indices  # summed internally

        prop_shape = tuple(dim for _, dim in prop_idx)
        coup_shape = tuple(dim for _, dim in coup_idx)

        evaluate_symbolic, bind_indices = self._scalar_coupling_backend(coupling_values, base_map, dtype)

        def _sum_coupling(prop_map: dict[str, int]) -> "np.number":
            """Evaluate coupling_sum with prop_map fixed, summing over coup_idx."""
            if not coup_idx:
                return dtype(
                    evaluate_symbolic(
                        self.coupling_sum,
                        coupling_values,
                        bind_indices(prop_map) if bind_indices else prop_map,
                    )
                )
            total = dtype(0)
            for cidx in np.ndindex(*coup_shape):
                index_map = {
                    **prop_map,
                    **{name: v for (name, _), v in zip(coup_idx, cidx)},
                }
                total += dtype(
                    evaluate_symbolic(
                        self.coupling_sum,
                        coupling_values,
                        bind_indices(index_map) if bind_indices else index_map,
                    )
                )
            return total

        if not prop_idx:
            # No propagator indices → scalar result
            val = _sum_coupling(base_map)
            return np.array(pref * val, dtype=dtype)

        result = np.zeros(prop_shape, dtype=dtype)
        for pidx in np.ndindex(*prop_shape):
            prop_map = {**base_map, **{name: v for (name, _), v in zip(prop_idx, pidx)}}
            result[pidx] = _sum_coupling(prop_map)
        return pref * result


    def _scalar_coupling_backend(self, coupling_values, base_map, dtype):
        """Read each coupling directly during the ordered component sum."""
        return _eval_symbolic, None

    def analyze_spatial(self):
        """Resolve the diagram's spatial labels and propagator endpoints."""
        from .spatial import analyze_spatial
        return analyze_spatial(self)

    def build_integrand(self, coupling_values, fixed_indices=None):
        """Lower a diagram with static coupling tensors to a deterministic integrand."""
        return build_static_integrand(self, coupling_values, fixed_indices)

    def apply_diagonal(
        self: _TermT,
        *,
        diag_R: bool = False,
        diag_C: bool = False,
        iso_R: bool = False,
        iso_C: bool = False,
    ) -> _TermT:
        """Return a new term with diagonal (and optionally isotropic) propagator constraints applied.

        Eliminates summation indices that are pinned by diagonal
        propagators and substitutes index equalities into the coupling
        expression.  The delta constraint collapses the double sum into
        a single sum, so no extra factor is applied.

        With ``iso_R=True`` (implies ``diag_R=True``), the remaining equal
        component indices are stripped from R propagators entirely, expressing
        the assumption that all diagonal R entries are the same scalar R.

        Args:
            diag_R: Enforce diagonal response propagators.
            diag_C: Enforce diagonal correlation propagators.
            iso_R: Enforce isotropic (index-free) response propagators.
            iso_C: Enforce isotropic (index-free) correlation propagators.

        Returns:
            A new :class:`DiagramTerm` with reduced summation indices.
        """
        diag_R = diag_R or iso_R
        diag_C = diag_C or iso_C
        if not diag_R and not diag_C:
            return self

        sum_idx_set = {name for name, _ in self.summation_indices}

        # A summation index merged into another is exact, because
        # ``sum_i delta_{i, j} f(i) = f(j)``.  An observable index is pinned
        # by the caller through ``fixed_indices`` and is not summed, so a
        # merged observable pair keeps its KroneckerDelta: without it the
        # cross-pair (a != b) order-0 contribution would not vanish.
        sub, external_deltas = diagonal_index_sub(
            self.propagators, sum_idx_set, diag_R, diag_C
        )
        if not sub:
            stripped = tuple(
                strip_isotropic(p, iso_R, iso_C) for p in self.propagators
            )
            if stripped == self.propagators:
                return self
            return replace(self, propagators=stripped)

        eliminated = {idx for idx in sub if idx in sum_idx_set}

        # Update propagators
        new_props = [_apply_index_sub(p, sub) for p in self.propagators]

        # Update coupling sum and prepend any external-external
        # deltas BEFORE the index substitution, so the deltas
        # reference the ORIGINAL (pre-merge) index names that the
        # caller's ``fixed_indices`` will pin at evaluation time.
        substituted_coupling = simplify(_apply_index_sub(self.coupling_sum, sub))
        if external_deltas:
            if (
                isinstance(substituted_coupling, Rational)
                and substituted_coupling.numerator == 1
                and substituted_coupling.denominator == 1
            ):
                # Plain unity coupling: replace it with the delta product.
                if len(external_deltas) == 1:
                    new_coupling = external_deltas[0]
                else:
                    new_coupling = Product(tuple(external_deltas))
            elif isinstance(substituted_coupling, Product):
                new_coupling = Product(
                    tuple(external_deltas) + substituted_coupling.factors
                )
            else:
                new_coupling = Product(tuple(external_deltas) + (substituted_coupling,))
        else:
            new_coupling = substituted_coupling

        # Update summation indices (remove eliminated)
        new_sum_indices = tuple(
            (name, dim)
            for name, dim in self.summation_indices
            if name not in eliminated
        )

        # Isotropic: strip equal component indices from R/C propagators
        if iso_R or iso_C:
            new_props = [strip_isotropic(p, iso_R, iso_C) for p in new_props]

        # Canonical rename: surviving summation indices → i_0, i_1, … in appearance order.
        # Scan propagators first (left-to-right, left-index before right-index),
        # then coupling_sum for any index that only lives there.
        surviving_set = {name for name, _ in new_sum_indices}
        ordered: list[str] = []
        ordered_set: set[str] = set()
        for p in new_props:
            for idx in (p.index_left, p.index_right):
                if idx and idx in surviving_set and idx not in ordered_set:
                    ordered.append(idx)
                    ordered_set.add(idx)
        for idx in _collect_index_order(new_coupling, surviving_set):
            if idx not in ordered_set:
                ordered.append(idx)
                ordered_set.add(idx)
        # The new names skip every label of the term that is not renamed,
        # so an observable index or point spelled ``i_0`` is not captured.
        taken = expr_labels(new_coupling)
        for p in new_props:
            taken |= expr_labels(p)
        targets = fresh_names("i", len(ordered), taken - ordered_set)
        rename = dict(zip(ordered, targets))
        if rename:
            new_coupling = _apply_index_sub(new_coupling, rename)
            new_props = [_apply_index_sub(p, rename) for p in new_props]
            dim_map = dict(new_sum_indices)
            new_sum_indices = tuple((rename[name], dim_map[name]) for name in ordered)

        return replace(
            self,
            propagators=tuple(new_props),
            coupling_sum=new_coupling,
            summation_indices=new_sum_indices,
        )

    def _time_deltas(self):
        """The time measure of the explicit grouped occurrences."""
        labels = {p for _, points, _, _, _ in self.group_templates for p in points}
        return tuple(TimeDelta(a, b) for a, b in self.equal_time_aliases if a in labels) + tuple(
            TimeDelta(a, b, d) for a, b, d in self.time_lags
        )


def _collect_index_order(expr: Expr, summation_set: set[str]) -> list[str]:
    """Return summation index names that appear in *expr*, in DFS first-appearance order."""
    seen: list[str] = []
    seen_set: set[str] = set()

    def _visit(e: Expr) -> None:
        if isinstance(e, Symbol):
            for idx in e.indices:
                if idx in summation_set and idx not in seen_set:
                    seen.append(idx)
                    seen_set.add(idx)
        elif isinstance(e, Propagator):
            for idx in (e.index_left, e.index_right):
                if idx and idx in summation_set and idx not in seen_set:
                    seen.append(idx)
                    seen_set.add(idx)
        elif isinstance(e, Product):
            for child in e.factors:
                _visit(child)
        elif isinstance(e, Sum):
            for child in e.terms:
                _visit(child)

    _visit(expr)
    return seen


def _is_zero(expr: Expr) -> bool:
    return isinstance(expr, Rational) and expr.is_zero


def _leaves(expr: Expr) -> list[Expr]:
    """The nodes of ``expr`` that hold no other node, in reading order."""
    found: list[Expr] = []

    def walk(e: Expr) -> None:
        if isinstance(e, Product):
            for f in e.factors:
                walk(f)
        elif isinstance(e, Sum):
            for t in e.terms:
                walk(t)
        elif isinstance(e, (SumOverIndex, IntegralOver)):
            walk(e.body)
        else:
            found.append(e)

    walk(expr)
    return found


def _coupling_vertex_count(expr: Expr) -> int:
    """A coupling monomial contains one symbol for each vertex occurrence."""
    if isinstance(expr, Symbol):
        return 1
    if isinstance(expr, Product):
        return sum(_coupling_vertex_count(factor) for factor in expr.factors)
    if isinstance(expr, Sum):
        counts = {
            _coupling_vertex_count(term) for term in expr.terms if not _is_zero(term)
        }
        if len(counts) > 1:
            raise ValueError("a diagram's coupling sum has mixed vertex counts")
        return next(iter(counts), 0)
    if isinstance(expr, (SumOverIndex, IntegralOver)):
        return _coupling_vertex_count(expr.body)
    return 0


def _symbols_in(expr: Expr) -> list[Symbol]:
    """Every :class:`Symbol` occurrence in ``expr``, in reading order.

    The one walker of the coupling symbols.  A term of a coupling sum lists
    the copies of its vertices in the order of their instances, however the
    legs moved between them.
    """
    return [leaf for leaf in _leaves(expr) if isinstance(leaf, Symbol)]
