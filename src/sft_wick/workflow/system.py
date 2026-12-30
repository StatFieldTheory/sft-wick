"""``System``: the top-level user-facing spec for a stochastic-field
problem.  Lowers high-level specification objects to raw
``PropagatorModel`` / ``Field`` / ``Vertex`` / ``Action`` / etc.
"""

from __future__ import annotations

import collections.abc
import math
import re
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Generator, Iterable

import numpy as np

from sft_wick.action import Action
from sft_wick.evaluate import (
    DEFAULT_C_N_GAUSS,
    DEFAULT_N_GRID_T,
    PropagatorModel,
    _table_slack,
)
from sft_wick._c_table_certificate import DEFAULT_TABLE_RTOL
from sft_wick.fields import Field, FieldOperator
from sft_wick.indices import literal_component
from sft_wick.perturbation import DiagramTerm, check_distinct_external_labels
from sft_wick.vertices import Vertex

from ._messages import shown
from ._native_protocol import capture_native_protocol as _capture_native_protocol
from ._initial_state import InitialState, _InitialCovariance, _InitialResponse
from ._initial_mean import (
    _ObservableMean,
    _PropagatedMean,
    _TranslatedCoupling,
    translated_vertex_names,
)
from ._kramers_moyal import KramersMoyalVertex
from ._grouped import GroupedVertex
from ._markov_embedding import _EmbeddedR
from .specs import (
    _flag,
    ConstantImpulse,
    DiagonalA,
    FieldSpec,
    GaussianNoise,
    LinearOp,
    LocalVertex,
    MultiplicativeImpulse,
    NonLocalVertex,
    SeparableRotation,
    SeparableTranslation,
)

if TYPE_CHECKING:
    from ._driving import Cumulant
    from .expansion import Expansion
    from .propagators import Propagators


#: Offsets from ``t_min`` at which R, κ² and σ² are probed for off-diagonal
#: component entries, and the positions used for κ² and σ².  Irregular
#: values, so that a kernel is unlikely to vanish off the diagonal at every
#: probe point by coincidence.  The position pairs are: one point, the
#: origin and another point, two points of opposite sign, and two distinct
#: points of the same sign.  The last is the only pair that a kernel
#: defined at positive positions can be read at, and the only one where the
#: angle between two non-zero positions is 0.
_PROBE_TIME_PAIRS = ((0.37, 0.0), (1.3, 0.55), (2.9, 1.7), (0.8, 0.8), (4.1, 0.2))
_PROBE_POSITION_PAIRS = ((0.0, 0.0), (0.0, 0.43), (1.1, -0.7), (0.9, 0.35))
_OFFDIAG_RTOL = 1e-12

# Bump when the meaning of the symbolic expansion cache payload changes.
_EXPANSION_KEY_SCHEMA = "sft-wick-expansion/1"

def _limit_noise_power(result, maximum):
    """Select one view of the full symbolic and numeric expansion."""
    from sft_wick.perturbation import (
        PerturbativeResult,
        _diagram_expression,
        _expression_sum,
    )

    terms_by_order, infos_by_order, expressions = {}, {}, {}
    for order, expression in result.order_terms.items():
        terms = result.diagram_terms(order)
        selected = [term for term in terms if term.noise_power <= maximum]
        terms_by_order[order] = selected
        infos_by_order[order] = [
            info for info in result.diagrams_by_order[order]
            if len(info.pairing) - len(info.vertex_instances)
            - sum(op.is_response for op in info.observable_ops) <= maximum
        ]
        expressions[order] = (
            expression if len(selected) == len(terms)
            else _expression_sum(_diagram_expression(term) for term in selected)
        )
    total = (
        result.total if expressions == result.order_terms
        else _expression_sum(expressions.values())
    )
    return PerturbativeResult(
        expressions, total, infos_by_order, terms_by_order,
        target=result.target, certificate=result.certificate,
    )


_DIAG_R_REFUSAL = (
    "R(t, t') of this system has off-diagonal component entries (a dense "
    "drift, e.g. ExplicitR(iso_R=False)), and diag_R=True keeps only R_aa, "
    "which would give a wrong result without an error.  Pass diag_R=False "
    "to System.expand, and diag_C=False as well: C = ∫ R κ² R is then dense "
    "too."
)

_DIAG_C_REFUSAL = (
    "C of this system has off-diagonal component entries (from a dense R, "
    "a component-mixing κ² such as GeneralKappa2, a matrix σ², "
    "or an initial covariance), and "
    "diag_C=True keeps only C_aa, which would give a wrong result without "
    "an error.  Pass diag_C=False to System.expand and to "
    "System.propagators: the propagator tables then hold every C_ab, by "
    "quadrature or from a closed form that returns the full (N, N) C."
)

_DIAG_C_AT_POSITIONS_REFUSAL = (
    "{kernel} of the noise has off-diagonal component entries between the "
    "positions {x1} and {x2}, where {reader} can read C: {size:.1e} of its "
    "largest entry at {times} (an entry above {rtol:g} of the largest is "
    "read as mixing).  A C built from it has them there, and diag_C=True "
    "({flagged}) keeps only C_aa, which would give a wrong result without "
    "an error.  Pass diag_C=False to System.expand and to "
    "System.propagators, or to the model of a cache built by hand."
)

_COLLECT_TOPOLOGY_REFUSAL = (
    "collect_topology=False builds no diagrams above order 0, so those "
    "orders would evaluate to 0 without an error.  Keep collect_topology "
    "on, or call compute_moment at L0, which still gives the expression."
)


def _offdiagonal(mat: Any) -> bool:
    """Whether a square matrix has an off-diagonal entry larger than
    ``_OFFDIAG_RTOL`` times its largest entry.  ``False`` for a matrix that
    holds a NaN or an inf."""
    m = np.asarray(mat)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        return False
    scale = float(np.abs(m).max())
    off = float(np.abs(m - np.diag(np.diag(m))).max())
    return scale > 0.0 and off > _OFFDIAG_RTOL * scale


def _probe_offdiagonal(fn: Callable, arg_sets: Iterable[tuple]) -> bool | None:
    """``True`` if ``fn`` returns a matrix with an off-diagonal entry for
    any argument tuple, ``False`` if every tuple is read and none shows
    one, ``None`` if ``fn`` or the reading of what it returns raises at
    one or more tuples and none of the others shows one.

    Each tuple is read on its own.  A kernel of the angle between two
    positions may raise at a zero position and is then read at the
    position pairs with no zero.  A kernel written for vector positions
    may reject every scalar probe position.  That says nothing about its
    component structure, so the guards below read ``None`` as "cannot
    tell" and do not refuse.
    """
    raised = False
    for args in arg_sets:
        try:
            if _offdiagonal(fn(*args)):
                return True
        except Exception:  # noqa: BLE001 (a user callable; see the docstring)
            raised = True
    return None if raised else False


def _first_offdiagonal(fn: Callable, arg_sets: Iterable[tuple]) -> tuple | None:
    """``(args, size)`` of the first argument tuple at which ``fn`` returns
    a matrix with an off-diagonal entry, or ``None``; ``size`` is the
    largest off-diagonal entry over the largest entry.  Each tuple is read
    on its own, and one at which ``fn`` raises is left out, as in
    :func:`_probe_offdiagonal`."""
    for args in arg_sets:
        try:
            mat = np.asarray(fn(*args))
            if _offdiagonal(mat):
                off = float(np.abs(mat - np.diag(np.diag(mat))).max())
                return args, off / float(np.abs(mat).max())
        except Exception:  # noqa: BLE001 (a user callable)
            continue
    return None


def _variational_rates(value, n_components: int, name: str) -> np.ndarray:
    values = np.asarray(value)
    if values.ndim > 1 or values.size not in (1, n_components):
        raise ValueError(f"{name} must be a scalar or have one rate per component")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain finite real rates")
    values = np.broadcast_to(values, (n_components,)).astype(float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite real rates")
    return values


@dataclass(frozen=True)
class _ShiftedRates:
    gamma: np.ndarray | Callable
    omega: np.ndarray | Callable
    n_components: int

    def _shift(self, t):
        if callable(self.omega):
            return _variational_rates(self.omega(t), self.n_components, "omega")
        return self.omega

    def __call__(self, t):
        bare = self.gamma(t) if callable(self.gamma) else self.gamma
        return _variational_rates(bare, self.n_components, "gamma") + self._shift(t)

    def counterterm(self, _positions, times):
        shifts = np.stack([self._shift(t) for t in times[0]])
        return shifts[:, :, None] * np.eye(self.n_components)


_REAL_SCALARS = (bool, int, float)


def _is_real_position(x: Any) -> bool:
    """Whether ``x`` is a real number, a real array, or a list or tuple of
    such: a position NumPy turns into a float array with no code of the
    caller.  Exact types only: a subclass of ndarray, list or tuple, and an
    object with an array form of its own, are not."""
    kind = type(x)
    if kind in _REAL_SCALARS or isinstance(x, (np.bool_, np.integer, np.floating)):
        return True
    if kind is np.ndarray:
        return x.dtype.kind in "biuf"
    return kind in (list, tuple) and all(_is_real_position(v) for v in x)


def _real_positions(x1: Any, x2: Any) -> tuple | None:
    """The two positions as float arrays made for the reading, as the C
    tables hand a kernel a real position, or ``None`` when either is not a
    real position (:func:`_is_real_position`) or has no float array (an
    integer above the float range, a ragged list).

    A position of another kind (a label, a complex number, an object with
    an array form of its own) is not read.  Turning it into an array, or
    copying it, would run the caller's own conversion code, and handing it
    over as it is would let a kernel that writes into its argument change
    the positions of the call.
    """
    try:
        if not (_is_real_position(x1) and _is_real_position(x2)):
            return None
        return np.array(x1, dtype=float), np.array(x2, dtype=float)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _window_time_pairs(t_lo: float, t_hi: float) -> list[tuple[float, float]]:
    """Time pairs inside the window ``(t_lo, t_hi)`` for a reading of the
    noise by a call whose latest time is ``t_hi``.

    The end of the window twice and its start twice, then the offsets of
    ``_PROBE_TIME_PAIRS`` counted from the start of the window and back from
    its end, scaled to its length.  A window longer than the largest offset
    gets the unscaled offsets as well: the scaled lags grow with the window,
    and a cross term that is zero at equal times and confined to short lags
    would show at none of them.

    Every time is kept one rounding step inside the window.  C is an
    integral of the kernel over the window, so a kernel that changes at
    ``t_lo`` or at ``t_hi`` (one that mixes components from the latest time
    of the call on, or only before ``t_min``) adds nothing to C there, and
    a sum of offsets can round to a time past either end.
    """
    # math.nextafter, not NumPy's: next to 0 the step is a subnormal number,
    # which a caller's np.errstate(under="raise") turns into an error.
    first, last = math.nextafter(t_lo, t_hi), math.nextafter(t_hi, t_lo)
    if not (t_lo < t_hi and first <= last):
        return []
    span = t_hi - t_lo
    largest = max(max(pair) for pair in _PROBE_TIME_PAIRS)
    steps = [span / largest] + ([1.0] if span > largest else [])
    pairs = [(t_hi, t_hi), (t_lo, t_lo)]
    for step in steps:
        for a, b in _PROBE_TIME_PAIRS:
            pairs.append((t_lo + a * step, t_lo + b * step))
            pairs.append((t_hi - b * step, t_hi - a * step))
    return list(
        dict.fromkeys(
            (min(max(a, first), last), min(max(b, first), last)) for a, b in pairs
        )
    )


def _diag_c_refusal_at(hit: tuple, reader: str, flagged: str) -> str:
    """The refusal for a hit of :meth:`System._noise_offdiagonal_at`:
    ``reader`` names what reads C at the two positions and ``flagged`` what
    carries ``diag_C=True``."""
    kernel, x1, x2, times, size = hit

    def plain(x: Any) -> Any:
        # Only real positions are read (_real_positions), so x is a number,
        # an ndarray, or a list or tuple of them.
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        if type(x) in (list, tuple):
            return type(x)(plain(v) for v in x)
        return x

    return _DIAG_C_AT_POSITIONS_REFUSAL.format(
        kernel=kernel,
        x1=shown(plain(x1)),
        x2=shown(plain(x2)),
        reader=reader,
        size=size,
        times=(
            f"the times {shown(times[0])} and {shown(times[1])}"
            if len(times) == 2
            else f"the time {shown(times[0])}"
        ),
        rtol=_OFFDIAG_RTOL,
        flagged=flagged,
    )


_OBS_PATTERN = re.compile(
    r"""
    ^\s*
    (?P<name>[a-zA-Z]+?)                     # field name (e.g. 'phi'),
                                             #   non-greedy so 'phi_a'
                                             #   parses as name='phi'
                                             #   + comp='a'
    (?:_(?P<comp>[a-zA-Z][a-zA-Z0-9]*))?     # optional component index
    \(\s*(?P<spatial>[a-zA-Z0-9_]+)\s*\)     # (spatial_arg)
    \s*$
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class System:
    """High-level specification of a stochastic field-theory problem.

    Combines all the physics inputs the user needs to describe in a
    single immutable object.  Use :meth:`expand` and
    :meth:`propagators` to get to the computational layer.

    Args:
        field: :class:`FieldSpec`, the physical field (φ) spec; the
            response field (ψ) is derived automatically.
        linear: :class:`LinearOp` variant, defining R.  Required
            unless ``explicit_R`` is supplied.
        noise: :class:`GaussianNoise`; κ² (+ optional σ²) defines C
            together with R.  A :class:`MultiplicativeImpulse` σ² also
            adds local vertices (two ψ legs, and for the Stratonovich
            interpretation a source and a linear drift vertex); see
            :attr:`multiplicative_vertices`.
        vertices: list of :class:`LocalVertex`, the F^(n) local
            interactions.  May be empty (linear theory).
        nonlocal_vertices: list of :class:`NonLocalVertex`, κ^(m) for
            m ≥ 3 non-Gaussian driving contributions.  May be empty.
        grouped_vertices: ordered mixed interactions with shared spacetime
            points or shared times and optional fixed delays.
        t_min: lower time bound of the propagator integrals and of every
            diagram time integral;
            :meth:`~sft_wick.workflow.Expansion.evaluate` (and so
            ``sweep``) refuses a propagator cache built for another
            ``t_min``.
        explicit_R: escape hatch; if set, overrides ``linear``.  The
            structured alternative is the :class:`ExplicitR` LinearOp
            variant; both work, but ``ExplicitR`` is preferred for
            serialisation and YAML configs.
        initial_state: shorthand for fixed-time cumulants at ``t_min``.
            Its propagated covariance is added to the driven covariance,
            including when a closed form supplies the driven part.
    """

    field: FieldSpec
    linear: LinearOp
    noise: GaussianNoise
    vertices: tuple[LocalVertex, ...] = field(default_factory=tuple)
    nonlocal_vertices: tuple[NonLocalVertex, ...] = field(default_factory=tuple)
    t_min: float = 0.0
    explicit_R: Callable | None = None
    initial_state: InitialState | None = None
    km_vertices: tuple[KramersMoyalVertex, ...] = ()
    grouped_vertices: tuple[GroupedVertex, ...] = ()

    @classmethod
    def from_cumulants(
        cls, field: FieldSpec, linear: LinearOp, cumulants: Iterable[Cumulant],
        *, t_min: float = 0.0, **kwargs,
    ) -> System:
        """Build a system from one hierarchy of additive driving cumulants.

        Pass an iterable of :class:`~sft_wick.workflow.Cumulant` objects.
        The time support determines which integrations remain. The rank
        selects the mean, free covariance or interaction. Other System
        arguments, such as ``vertices``, can be passed as keywords.
        """
        from ._driving import compile_drive

        if {"noise", "initial_state", "nonlocal_vertices"} & kwargs.keys():
            raise ValueError("cumulants replaces noise, initial_state and nonlocal_vertices")
        noise, initial, vertices = compile_drive(cumulants, t_min)
        return cls(field, linear, noise, initial_state=initial, nonlocal_vertices=vertices,
                   t_min=t_min, **kwargs)

    def __post_init__(self):
        # Normalise list → tuple for hashability.
        if isinstance(self.vertices, list):
            object.__setattr__(self, "vertices", tuple(self.vertices))
        if isinstance(self.nonlocal_vertices, list):
            object.__setattr__(self, "nonlocal_vertices", tuple(self.nonlocal_vertices))
        if isinstance(self.km_vertices, list):
            object.__setattr__(self, "km_vertices", tuple(self.km_vertices))
        if any(not isinstance(vertex, KramersMoyalVertex) for vertex in self.km_vertices):
            raise TypeError("km_vertices must contain KramersMoyalVertex objects")
        if isinstance(self.grouped_vertices, list):
            object.__setattr__(self, "grouped_vertices", tuple(self.grouped_vertices))
        if any(not isinstance(v, GroupedVertex) for v in self.grouped_vertices):
            raise TypeError("grouped_vertices must contain GroupedVertex objects")
        if self.initial_state is not None:
            if not isinstance(self.initial_state, InitialState):
                raise TypeError("initial_state must be an InitialState")
            self.initial_state._check_components(self.n_components)
            if self._has_initial_mean and any("phi" in v.fields for v in self.grouped_vertices):
                raise ValueError("Grouped physical slots do not yet support a nonzero initial mean.")
        sigma2 = self.noise.sigma2
        if isinstance(sigma2, MultiplicativeImpulse):
            if sigma2.n_components != self.n_components:
                raise ValueError(
                    f"MultiplicativeImpulse has N = {sigma2.n_components} "
                    f"components but the field has {self.n_components}."
                )
            taken = {v.name for v in (*self.vertices, *self.nonlocal_vertices, *self.km_vertices, *self.grouped_vertices)}
            if self.initial_state is not None:
                taken.update(name for name, _ in self.initial_state._named_cumulants)
            clash = sorted(taken & {v.name for v in sigma2.vertices()})
            if clash:
                raise ValueError(
                    f"vertex name(s) {clash} are used both by the system's "
                    f"vertices and by the MultiplicativeImpulse; rename one "
                    f"(MultiplicativeImpulse(vertex_names=..., "
                    f"drift_names=...)).  Coupling values are keyed by name."
                )
        self._check_vertex_names()
        self._check_component_shapes()

    def _check_component_shapes(self) -> None:
        """Refuse a tensor that does not fit ``n_components``.

        A coupling of another shape was indexed without an error, dropping
        the entries outside its leading block, and a white-noise matrix or a
        rate list of another length ended in a matmul error.  Two spellings
        that give the right number stay: a 0-d coupling at ``N = 1``, and
        equal rates of any number, which lower to one scalar R.
        """
        n = self.n_components
        for v in (*self.vertices, *self.nonlocal_vertices, *self.km_vertices, *self.grouped_vertices):
            problem = v.shape_problem(n)
            if problem and not (n == 1 and not callable(v.coupling) and np.ndim(v.coupling) == 0):
                raise ValueError(f"vertex {shown(v.name)}: {problem}.")
        sigma2 = self.noise.sigma2
        if isinstance(sigma2, ConstantImpulse):
            shape = np.shape(sigma2.amplitude)
            if shape not in ((), (n, n)):
                raise ValueError(
                    f"ConstantImpulse amplitude has shape {shape}; with "
                    f"n_components = {n} a matrix amplitude must be {n} x {n}."
                )
        lin = self.linear
        if self.explicit_R is not None or not isinstance(lin, DiagonalA):
            return
        gamma = lin.gamma
        # An object of any other kind is not read here: its protocols are
        # the user's, and the rates are read when R is first evaluated.
        if not isinstance(gamma, (list, tuple, np.ndarray)):
            return
        count = gamma.size if isinstance(gamma, np.ndarray) else len(gamma)
        if count not in (1, n) and not lin.is_iso_R:
            raise ValueError(
                f"DiagonalA has {count} rates; with n_components = {n} give "
                f"{n}, or one for all."
            )

    def _check_vertex_names(self) -> None:
        """Refuse two vertices with one name, and vertex names for which
        two sets of vertices get one vertex-type label.

        Both checks run when the system is built, whatever orders are later
        expanded and whether or not a label is ever read; renaming one
        vertex clears the second.

        Coupling values are keyed by name, so a second vertex of the same
        name used to replace the first one's coupling for both.  The label
        of a diagram is its sorted vertex names, concatenated
        (:meth:`Expansion._vertex_type_label`), so with ``F``, ``K`` and
        ``FK`` the ``F K`` and ``FK`` channels were both ``"FK"``:
        ``by_vertex_type`` merged them and ``vertex_types`` selected both.
        """
        from .expansion import _ambiguous_vertex_type_label

        seen: dict[str, str] = {}
        for kind, names in (
            ("local", (v.name for v in self.vertices)),
            ("non-local", (v.name for v in self.nonlocal_vertices)),
            ("grouped", (v.name for v in self.grouped_vertices)),
            ("Kramers–Moyal", (v.name for v in self.km_vertices)),
            ("initial", (
                () if self.initial_state is None
                else (name for name, _ in self.initial_state._named_cumulants)
            )),
        ):
            for name in names:
                if name in seen:
                    raise ValueError(
                        f"vertex name {shown(name)} is used by two vertices (a "
                        f"{seen[name]} and a {kind} one).  Coupling values "
                        f"are keyed by name, so one coupling would replace "
                        f"the other for both vertices; rename one."
                    )
                seen[name] = kind
        names = list(seen) + [v.name for v in self.multiplicative_vertices]
        pair = _ambiguous_vertex_type_label(names)
        if pair is not None:
            first, second = ("{" + ", ".join(s) + "}" for s in pair)
            raise ValueError(
                f"the vertex names {sorted(names)} make the vertex-type "
                f"labels ambiguous: the diagrams with the vertices {first} "
                f"and those with {second} would both be labelled "
                f"{shown(''.join(pair[0]))}, so by_vertex_type would merge the two "
                f"channels and vertex_types would select both.  A label is "
                f"the sorted vertex names, concatenated; rename a vertex."
            )

    # --------------------------------------------------------------- #
    # Derived properties
    # --------------------------------------------------------------- #

    @property
    def n_components(self) -> int:
        return self.field.n_components

    @property
    def homogeneity(self) -> str:
        """Spatial symmetry of the noise used to choose a covariance table."""
        if getattr(self.noise.sigma2, "homogeneity", None) == "general":
            return "general"
        return self.noise.kappa2.homogeneity

    @property
    def iso_R(self) -> bool:
        return self._effective_linear.is_iso_R

    @property
    def multiplicative_vertices(self) -> tuple:
        """The local vertices a :class:`MultiplicativeImpulse` σ² lowers to
        (:class:`~sft_wick.workflow.specs.MultiplicativeVertex`), or ``()``."""
        sigma2 = self.noise.sigma2
        if isinstance(sigma2, MultiplicativeImpulse):
            return sigma2.vertices()
        return ()

    @cached_property
    def _effective_linear(self) -> LinearOp:
        """``linear``, with a callable-rate :class:`DiagonalA` grid extended
        down to ``t_min`` (at its own node spacing) when it starts above
        it, so that no R below the grid comes from spline extrapolation."""
        lin = self.linear
        if (
            isinstance(lin, DiagonalA)
            and callable(lin.gamma)
            and self.t_min < lin.t_min_cache
        ):
            spacing = (lin.t_max_cache - lin.t_min_cache) / max(lin.n_grid_cache - 1, 1)
            n_grid = int(np.ceil((lin.t_max_cache - self.t_min) / spacing)) + 1
            return replace(
                lin,
                t_min_cache=float(self.t_min),
                n_grid_cache=max(n_grid, lin.n_grid_cache),
            )
        return lin

    def _r_offdiagonal(self) -> bool | None:
        """Whether R(t, t') has off-diagonal component entries.

        ``False`` for a scalar R and for :class:`DiagonalA`; otherwise the
        R callable is probed at causal time pairs, each on its own (``None``
        if it raises at one or more and shows no off-diagonal entry at the
        others).
        """
        if self.iso_R:
            return False
        if self.explicit_R is None and isinstance(self.linear, DiagonalA):
            return False
        R = (
            self.explicit_R
            if self.explicit_R is not None
            else self.linear.build_R_callable()
        )
        t0 = float(self.t_min)
        return _probe_offdiagonal(
            R, [(t0 + a, t0 + b) for a, b in _PROBE_TIME_PAIRS if a > b]
        )

    def _kappa2_offdiagonal(self) -> bool | None:
        kappa2 = self.noise.kappa2
        if isinstance(kappa2, (SeparableTranslation, SeparableRotation)):
            return False  # κ_t κ_x · I_N by construction
        fn = kappa2.build_callable(self.n_components)
        t0 = float(self.t_min)
        return _probe_offdiagonal(
            fn,
            [
                (x1, t0 + a, x2, t0 + b)
                for x1, x2 in _PROBE_POSITION_PAIRS
                for a, b in _PROBE_TIME_PAIRS
            ],
        )

    def _sigma2_offdiagonal(self) -> bool | None:
        sigma2 = self.noise.sigma2
        if sigma2 is None:
            return False
        if isinstance(sigma2, (ConstantImpulse, MultiplicativeImpulse)):
            return _offdiagonal(np.asarray(sigma2.amplitude, dtype=float))
        fn = sigma2.build_callable(self.n_components)
        t0 = float(self.t_min)
        return _probe_offdiagonal(
            fn,
            [
                (x1, t0 + a, x2)
                for x1, x2 in _PROBE_POSITION_PAIRS
                for a, _ in _PROBE_TIME_PAIRS
            ],
        )

    def _c_offdiagonal(self) -> bool | None:
        """Whether C has off-diagonal entries:
        ``True`` if R, κ², σ² or the initial covariance has one,
        ``None`` if a probe could not tell
        and none of the others found one."""
        if self.initial_state is not None and self.initial_state.covariance is not None:
            covariance = self.initial_state.covariance
            if np.any(covariance != np.diag(np.diag(covariance))):
                return True
            if np.any(covariance) and not self.iso_R and (
                self.explicit_R is not None or type(self.linear) is not DiagonalA
            ):
                # A matrix callback may mix components outside the probe times.
                return True
        parts = (
            self._r_offdiagonal(),
            self._kappa2_offdiagonal(),
            self._sigma2_offdiagonal(),
        )
        if any(p is True for p in parts):
            return True
        return None if None in parts else False

    def _position_kernels(self, model: Any = None) -> list[tuple[str, Callable, bool]]:
        """``(name, callable, takes two times)`` of the noise kernels whose
        component structure can depend on the positions: a κ² that is not
        separable and a callable σ².  The other kinds are settled by
        :meth:`_c_offdiagonal`, and one component has no off-diagonal
        entry.

        With ``model``, the :class:`~sft_wick.evaluate.PropagatorModel` of
        a cache, the callables are that model's and the kinds are still
        this system's: beside a system with a separable κ², the κ² of a
        model is not read.  A cache from :meth:`propagators` holds this
        system's callables; a spectral cache takes its C from a spectrum
        and holds a κ² that is a multiple of the identity.
        """
        n = self.n_components
        if n < 2:
            return []
        kernels = []
        kappa2, sigma2 = self.noise.kappa2, self.noise.sigma2
        if not isinstance(kappa2, (SeparableTranslation, SeparableRotation)):
            fn = (
                kappa2.build_callable(n)
                if model is None
                else getattr(model, "kappa2", None)
            )
            kernels.append(("κ²", fn, True))
        if sigma2 is not None and not isinstance(
            sigma2, (ConstantImpulse, MultiplicativeImpulse)
        ):
            fn = (
                sigma2.build_callable(n)
                if model is None
                else getattr(model, "sigma2", None)
            )
            kernels.append(("σ²", fn, False))
        return [kernel for kernel in kernels if callable(kernel[1])]

    def _noise_offdiagonal_at(
        self, position_pairs: Iterable[tuple], t_hi: float, model: Any = None
    ) -> tuple | None:
        """``(kernel name, x1, x2, times, size)`` of the first of
        ``position_pairs`` at which κ² or σ² returns a matrix with an
        off-diagonal component entry at one of the time pairs read, or
        ``None``.  ``times`` are the time arguments of that reading and
        ``size`` is the entry over the largest entry of the matrix.

        :meth:`_c_offdiagonal` reads the kernels at scalar positions and at
        offsets from ``t_min`` that do not depend on the call.  A call knows
        its positions and its latest time ``t_hi``, and this reads the
        kernels there: at each position pair and each of
        :func:`_window_time_pairs`, with NumPy's floating-point warnings
        off.  A pair is read when both positions are real
        (:func:`_real_positions`), and each call is handed float arrays of
        its own.  A pair with a position of another kind is not read, and
        a point at which a kernel raises is left out.  ``model`` selects
        the kernels of a cache (:meth:`_position_kernels`).
        """
        t_lo = float(self.t_min)
        kernels = self._position_kernels(model)
        if not kernels or not float(t_hi) > t_lo:
            return None  # nothing to read, or no C at or below t_min
        times = _window_time_pairs(t_lo, float(t_hi))
        one_time = [(t,) for t in dict.fromkeys(a for a, _ in times)]
        with np.errstate(all="ignore"):
            # One pass over the pairs, which a sweep hands as a generator.
            for x1, x2 in position_pairs:
                handed = _real_positions(x1, x2)
                if handed is None:
                    continue
                a1, a2 = handed
                for name, fn, two_times in kernels:
                    hit = _first_offdiagonal(
                        fn,
                        (
                            (a1.copy(), m[0], a2.copy()) + tuple(m[1:])
                            for m in (times if two_times else one_time)
                        ),
                    )
                    if hit is not None:
                        args, size = hit
                        return name, x1, x2, (args[1], *args[3:]), size
        return None

    # --------------------------------------------------------------- #
    # Lowering to raw API objects
    # --------------------------------------------------------------- #

    def _require_gamma_grid(self, t_max: float) -> None:
        """Refuse a ``t_max`` past the cumulative-rate spline behind R."""
        lin = self._effective_linear
        if (
            self.explicit_R is None
            and isinstance(lin, DiagonalA)
            and callable(lin.gamma)
            and t_max
            > lin.t_max_cache + _table_slack(lin.t_min_cache, lin.t_max_cache)
        ):
            raise ValueError(
                f"t_max={t_max} exceeds DiagonalA.t_max_cache="
                f"{lin.t_max_cache}: the cumulative-rate spline behind R "
                f"would be extrapolated.  Raise t_max_cache (and "
                f"n_grid_cache with it)."
            )

    def _require_buildable(self, t_max: float, diag_C: bool) -> None:
        """Refuse a table :meth:`Propagators.build` cannot make faithfully:
        a ``t_max`` past the spline behind R, or a diagonal C on a system
        whose C has off-diagonal entries."""
        self._require_gamma_grid(t_max)
        if diag_C and self._c_offdiagonal():
            raise ValueError(_DIAG_C_REFUSAL)

    def _r_callable(self) -> Callable:
        return (
            self.explicit_R
            if self.explicit_R is not None
            else self._effective_linear.build_R_callable()
        )

    @property
    def _observable_components(self) -> int:
        if isinstance(self.linear, _EmbeddedR):
            return self.linear.compiled.physical_components
        return self.n_components

    def _initial_response(self, r_time: Callable) -> _InitialResponse:
        return _InitialResponse(r_time, self.t_min, self.iso_R, self.n_components)

    @property
    def _has_initial_mean(self) -> bool:
        initial = self.initial_state
        return (
            initial is not None and initial.mean is not None and bool(np.any(initial.mean))
        )

    def _mean_layout(self):
        shapes = [(v.name, 1, v.n_legs) for v in self.vertices]
        shapes.extend((v.name, v.n_psi, v.n_legs) for v in self.km_vertices)
        shapes.extend(
            (v.name, v.n_psi, np.ndim(v.coupling)) for v in self.multiplicative_vertices
        )
        taken = {name for name, _, _ in shapes}
        taken.update(v.name for v in (*self.nonlocal_vertices, *self.grouped_vertices))
        taken.update(name for name, _ in self.initial_state._named_cumulants)
        return translated_vertex_names(shapes, taken)

    def _mean_vertex_aliases(self):
        if not self._has_initial_mean:
            return None
        mean, vertices = self._mean_layout()
        return {mean: None, **{vertex.name: vertex.original for vertex in vertices}}

    def _check_initial_mean_method(self, method) -> None:
        if method == "exact" and self._has_initial_mean:
            raise ValueError("method='exact' does not support a nonzero initial mean")

    @property
    def _all_nonlocal_vertices(self) -> tuple[NonLocalVertex, ...]:
        initial = self.initial_state
        if initial is None or not initial.cumulants:
            return self.nonlocal_vertices
        response = self._initial_response(self._r_callable())
        return (*self.nonlocal_vertices, *initial._vertices(response))

    def build_propagator_model(self, diag_C: bool = True) -> PropagatorModel:
        """Lower the spec to a :class:`PropagatorModel`.

        Args:
            diag_C: when ``True`` (default), the numerical C propagator is
                represented as a diagonal vector ``(n, N)``. When ``False``,
                the full ``(n, N, N)`` matrix is preserved, required for
                observables that probe cross-component C entries
                (e.g. lensing kappa-gamma cross-correlation) and for any
                system whose C has off-diagonal entries.  Every C table
                and lookup built on the model then carries all ``N²``
                entries.
        """
        R_time = self._r_callable()
        kappa2 = self.noise.kappa2.build_callable(self.n_components)
        sigma2 = (
            None
            if self.noise.sigma2 is None
            else self.noise.sigma2.build_callable(self.n_components)
        )
        initial = self.initial_state
        c_initial = (
            _InitialCovariance(self._initial_response(R_time), initial.covariance)
            if initial is not None and initial.covariance is not None
            else None
        )
        return PropagatorModel(
            R_time=R_time,
            kappa2=kappa2,
            n_components=self.n_components,
            iso_R=self.iso_R,
            diag_C=diag_C,
            t_min=self.t_min,
            sigma2=sigma2,
            c_initial=c_initial,
        )

    def build_fields(self) -> tuple[Field, Field]:
        """Return ``(phi, psi)`` :class:`Field` objects."""
        phi = Field(self.field.name, "physical", n_components=self.n_components)
        psi = Field(
            self.field.response_name, "response", n_components=self.n_components
        )
        return phi, psi

    def build_action(self) -> Action:
        """Lower vertices to a raw :class:`Action`."""
        phi, psi = self.build_fields()
        raw_vertices: list[Vertex] = []

        for lv in self.vertices:
            # Convention: first axis = ψ, rest = φ.  ``n_legs`` reads a
            # tensor's rank, or the declared ``rank`` of a callable.
            fields = [psi] + [phi] * (lv.n_legs - 1)
            raw_vertices.append(Vertex(fields=fields, coupling=lv.name, local=True))

        for nv in self._all_nonlocal_vertices:
            raw_vertices.append(
                Vertex(
                    fields=[psi] * nv.order,
                    coupling=nv.name,
                    local=False,
                    equal_time=nv.equal_time,
                    already_R_contracted=nv.already_R_contracted,
                    leg_symmetry=nv.leg_symmetry,
                )
            )

        # Multiplicative white noise: axes of the coupling are ψ legs first,
        # then φ legs (two ψ legs for D(φ), one for the Stratonovich drift).
        for mv in self.multiplicative_vertices:
            rank = np.asarray(mv.coupling).ndim
            fields = [psi] * mv.n_psi + [phi] * (rank - mv.n_psi)
            raw_vertices.append(Vertex(fields=fields, coupling=mv.name, local=True))

        raw_vertices.extend(vertex.build_vertex(phi, psi)
                            for vertex in (*self.km_vertices, *self.grouped_vertices))
        if self._has_initial_mean:
            _, translated = self._mean_layout()
            raw_vertices.extend(
                Vertex(fields=v.fields(phi, psi), coupling=v.name, local=True)
                for v in translated
            )
        return Action(vertices=raw_vertices)

    def build_coupling_values(self) -> dict[str, Any]:
        """Dict passed to ``DiagramTerm.evaluate_coupling`` /
        ``build_integrand``.

        The MSR prefactors are applied here:

        - **Local** ``F^(n)``: multiplied by ``-i`` (``F_MSR = -i F``).
        - **Non-local** ``κ^(m)``: multiplied by ``-(i^m) / m!``
          (``K_MSR = -(i^m)/m! κ^(m)``).
        - **Multiplicative white noise** (:class:`MultiplicativeImpulse`):
          the two-ψ vertices of ``D(φ)`` by ``-i²/2! = 1/2``, the
          Stratonovich drift vertices by ``-i``.

        Users pass the **bare** physical tensors when constructing
        :class:`LocalVertex` / :class:`NonLocalVertex`; this method
        is the single point of truth for the MSR convention.  For a
        callable coupling, local or non-local, the returned dict value
        is a wrapped callable that applies the factor at evaluation
        time.
        """
        cv: dict[str, Any] = {}
        for lv in self.vertices:
            cv[lv.name] = lv.msr_coupling
        for nv in self._all_nonlocal_vertices:
            cv[nv.name] = nv.msr_coupling
        for mv in self.multiplicative_vertices:
            cv[mv.name] = mv.msr_coupling
        for v in (*self.km_vertices, *self.grouped_vertices):
            cv[v.name] = v.build_msr_coupling(self.n_components)
        if self._has_initial_mean:
            mean, translated = self._mean_layout()
            propagated = _PropagatedMean(
                self._initial_response(self._r_callable()), self.initial_state.mean
            )
            cv[mean] = _ObservableMean(propagated)
            cv.update({
                v.name: _TranslatedCoupling(v, cv[v.original], propagated)
                for v in translated
            })
        return cv

    # --------------------------------------------------------------- #
    # Public operations
    # --------------------------------------------------------------- #

    def describe(self) -> dict:
        """Return a JSON-ready physical model and its MSR conventions.

        The drift entries carry their physical sign. User callbacks remain
        opaque and make the description partial without being evaluated.
        """
        from ._describe import describe_system

        return describe_system(self)

    def to_latex(self) -> str:
        """Render the model's drift and stochastic conventions as aligned LaTeX."""
        from ._describe import system_latex

        return system_latex(self.describe())

    def sensitivity(self, observable, params, *, orders, propagators, positions, t_final, **options):
        """Integrate a single MSR insertion per named direction. See :mod:`sft_wick.sensitivity`."""
        from sft_wick.sensitivity import sensitivity

        return sensitivity(self, observable, params, orders=orders, propagators=propagators,
                           positions=positions, t_final=t_final, **options)

    def with_variational_shift(self, omega, *, vertex_name: str = "W_opt") -> System:
        r"""Reorganise a diagonal drift without changing the physical SDE.

        For a drift `-\gamma(t)\phi + F(\phi,t)`, the new bare rate is
        `\gamma(t)+\Omega(t)` and the added rank-two local vertex is
        `+\operatorname{diag}(\Omega(t))\phi`. They cancel at full strength.
        Each original interaction and the compensating vertex counts as one
        perturbation order in the shifted expansion.

        ``omega`` accepts a real scalar, one rate per component, or a callable
        that returns either at a time. Callable rates use the parent
        :class:`DiagonalA` spline resolution and upper time bound, with the grid
        starting at this system's ``t_min``.
        """
        linear = self._effective_linear
        if not isinstance(linear, DiagonalA) or self.explicit_R is not None:
            raise ValueError("a variational shift requires a DiagonalA response")
        if any(vertex.already_R_contracted for vertex in self.nonlocal_vertices):
            raise ValueError("use bare nonlocal cumulants when shifting the response")
        n_components = self.n_components
        bare = linear.gamma if callable(linear.gamma) else linear._float_rates()
        if not callable(bare) and linear.is_iso_R:
            bare = bare[:1]
        shift = omega if callable(omega) else _variational_rates(omega, n_components, "omega")
        shifted_rates = _ShiftedRates(bare, shift, n_components)
        if callable(shift):
            counterterm = LocalVertex(
                vertex_name, shifted_rates.counterterm, rank=2, coupling_vectorized=True,
            )
        else:
            counterterm = LocalVertex(vertex_name, np.diag(shift))
        if callable(shift) or callable(bare):
            linear = replace(linear, gamma=shifted_rates, t_min_cache=self.t_min)
        else:
            linear = replace(linear, gamma=bare + shift)
        return replace(self, linear=linear, vertices=(*self.vertices, counterterm))

    def expand(
        self,
        observable: Iterable,
        orders: int | Iterable[int],
        *,
        response_phase: bool = True,
        collect_topology: bool = True,
        iso_R: bool | None = None,
        diag_R: bool = True,
        diag_C: bool = True,
        iso_C: bool = False,
        cache_path: Any = None,
        progress: Any = None,
        target: str = "moment",
        certify: bool = False,
        routing: str = "enumerate",
        max_noise_power: int | None = None,
    ) -> "Expansion":
        """Run the perturbative expansion and return an
        :class:`Expansion` object.

        Args:
            observable: a list or tuple of either ``FieldOperator``
                objects or strings like ``"phi_a(x)"``.  Strings are parsed
                as ``field_compIndex(spatialArg)``.  Operators come from
                :meth:`build_fields` and carry letter component labels, as
                the strings do; the component tuple of
                :meth:`Expansion.evaluate` gives their components in this
                order.  A set or a frozenset raises, since its order
                follows ``PYTHONHASHSEED``; a dict's keys view keeps the
                dict's insertion order and is accepted (also through an
                ``OrderedDict``, a dict subclass or a ``MappingProxyType``).
                The keys view of any other mapping, a ``ChainMap``
                included, is refused, since the package cannot check its
                order; pass ``list(mapping.keys())``.
            orders: the perturbative orders to compute, as one integer or
                a list of them.  A boolean, a string, a float, a non-integer
                entry and an empty list raise.
            response_phase, collect_topology, iso_R, diag_R, diag_C, iso_C: forwarded to :func:`~sft_wick.perturbation.compute_moment`.  When ``iso_R`` is ``None`` the value is inferred from ``self.linear``.
            cache_path: directory (or file) for on-disk caching.
                Runs with the same action templates, observable, orders and
                expansion conventions share an entry across numeric parameters.
                ``None`` disables caching (prints a one-shot
                reminder).
            progress: progress-bar setting for the per-order expansion
                (``True`` / ``False`` / callable / ``None`` = inherit);
                see :mod:`sft_wick.progress`.
            target: ``'moment'`` (default), ``'connected'``, ``'self_energy'``, or
                ``'skeleton'``. The latter two select two-point insertions with
                both external R legs attached. Each observable
                occurrence is one source insertion. Connected diagrams give
                formal joint cumulants for the normalized causal Itô MSR
                system; see :func:`~sft_wick.perturbation.compute_moment` for
                normalization and source-correlator boundaries.
            max_noise_power: With ``target='connected'``, keep terms whose
                :attr:`~sft_wick.perturbation.DiagramTerm.noise_power` is at most
                this non-negative integer. ``None`` selects the full result.
                The cap acts on the completed symbolic expansion, including
                cached expansions. A certificate describes the full expansion
                before selection.
            routing: ``'enumerate'`` (default) or ``'multiplicity'``.
                The latter averages interchangeable local legs, takes one
                weighted term per typed topology class, and uses a separate
                expansion cache key.
            certify: ``True`` compares, for every vertex sequence of every
                order, the number of operator pairings the diagrams stand
                for with a counter that shares no code with the engine,
                and raises :class:`~sft_wick.CertificateError` on a
                difference (:func:`~sft_wick.perturbation.compute_moment`).
                Sequences of at most 14 operators with numeric terms also
                compare values on synthetic coupling and propagator arrays.
                The record is :attr:`Expansion.certificate`.  A certified
                call does not read ``cache_path``; it computes and writes
                its result under the same key.  A later uncertified call
                that reads that entry returns its certificate, which
                describes the run that wrote the entry, possibly of an
                older version of the package.

        Raises:
            ValueError: with ``diag_R=True`` and a non-scalar R
                (``iso_R`` false), when R has off-diagonal component
                entries (a dense drift, e.g. ``ExplicitR(iso_R=False)``);
                with ``diag_C=True``, when C has them (a dense R, a
                component-mixing κ² such as ``GeneralKappa2``, or a
                matrix σ²).  Callable kernels are probed at a few time
                and scalar position pairs, each on its own.  One that
                shows no off-diagonal entry at the pairs where it returns
                is not refused here, so a kernel that raises at every
                scalar position passes; :meth:`Expansion.evaluate` and
                :meth:`Expansion.sweep` read κ² and σ² again at the
                positions of the call.  Also raised when two external
                operators share a spatial label at an interacting order,
                for an empty ``orders``, for an empty or a set observable,
                and for a ``FieldOperator`` of another field or with a
                numeric literal component label, and for
                ``collect_topology=False`` at an order above 0.
            TypeError: when ``orders`` is missing, or is or holds
                something other than an integer, and when a flag such as
                ``certify`` is not a bool, 0 or 1.
            sft_wick.CertificateError: with ``certify=True``, when a check failed;
                no cache entry is written.
        """
        from sft_wick._canonical import _type_identity
        from sft_wick.perturbation import compute_moment, validate_routing
        from sft_wick.progress import progress as _progress_scope

        from .cache import load_or_compute
        from .expansion import Expansion, _is_integer, _order_selection

        flag = "System.expand"
        response_phase = _flag(response_phase, "response_phase", flag)
        collect_topology = _flag(collect_topology, "collect_topology", flag)
        diagonals = self._expansion_diagonals(
            diag_R, diag_C, iso_R, iso_C, flag
        )
        certify = _flag(certify, "certify", flag)
        validate_routing(routing)

        if max_noise_power is not None:
            if not _is_integer(max_noise_power):
                raise TypeError("max_noise_power must be a non-negative integer")
            if max_noise_power < 0:
                raise ValueError("max_noise_power must be a non-negative integer")
            if target != "connected":
                raise ValueError("max_noise_power requires target='connected'")

        # The rules of Expansion.evaluate: one integer is one order, and a
        # string, a float or a boolean raises ("02" used to give (0, 2)).
        selected = _order_selection(orders, "System.expand: orders", required=True)
        if selected is None:
            raise TypeError(
                "System.expand: orders is required: an integer order or a "
                "list of them, e.g. 2 or [0, 2]."
            )
        orders_list = list(selected)
        if cache_path is not None:
            cache_path = Path(cache_path)
        obs_ops, obs_repr, diagonals = self._prepare_expansion(
            observable, max(orders_list), target, collect_topology, diagonals
        )
        diag_R, diag_C, iso_R_val, iso_C = diagonals

        action = self.build_action()
        aliases = self._mean_vertex_aliases()
        mean_symbol = None if aliases is None else self._mean_layout()[0]
        # Keep action and observable order because the cached raw result
        # contains the engine's ordered terms and labelled DiagramInfos.
        spec_key = {
            "schema": _EXPANSION_KEY_SCHEMA,
            "vertices": tuple(_type_identity(vertex) for vertex in action.vertices),
            "observable": tuple(
                (
                    name, op.field.field_type.value, int(op.field.n_components),
                    component, position,
                )
                for op, (name, component, position) in zip(obs_ops, obs_repr, strict=True)
            ),
            "orders": tuple(orders_list),
            "flags": (
                response_phase,
                collect_topology,
                iso_R_val,
                diag_R,
                diag_C,
                iso_C,
            ),
            "target": target,
            "routing": routing,
            "initial_mean_symbol": mean_symbol,
        }

        max_order = max(orders_list)

        # An uncertified call passes no certify keyword, as before it existed.
        certify_kwargs = {"certify": True} if certify else {}
        routing_kwargs = {"routing": routing} if routing != "enumerate" else {}

        def _compute():
            expand = compute_moment
            mean_kwargs = {}
            if mean_symbol is not None:
                from ._mean_observables import expand_with_mean

                expand = expand_with_mean
                mean_kwargs["mean_symbol"] = mean_symbol
            result = expand(
                obs_ops,
                action,
                max_order,
                response_phase=response_phase,
                collect_topology=collect_topology,
                diag_R=diag_R,
                diag_C=diag_C,
                iso_R=iso_R_val,
                iso_C=iso_C,
                target=target,
                **certify_kwargs,
                **routing_kwargs,
                **mean_kwargs,
            )
            return {
                "dts_by_order": {o: result.diagram_terms(o) for o in orders_list},
                "raw_result": result,
            }

        with _progress_scope(progress):
            payload = load_or_compute(
                cache_path,
                spec_key,
                _compute,
                operation_name="expansion",
                refresh=certify,
            )

        dts_by_order = payload["dts_by_order"]
        raw_result = payload["raw_result"]
        if max_noise_power is not None:
            raw_result = _limit_noise_power(raw_result, max_noise_power)
            dts_by_order = {o: raw_result.diagram_terms(o) for o in orders_list}

        return Expansion(
            system=self,
            dts_by_order=dts_by_order,
            orders=tuple(orders_list),
            observable_repr=obs_repr,
            raw_result=raw_result,
            target=target,
            diag_C=diag_C,
            _vertex_aliases=aliases,
            _line_diagonals=diagonals,
        )

    @staticmethod
    def _expansion_diagonals(diag_R, diag_C, iso_R, iso_C, where):
        diag_R = _flag(diag_R, "diag_R", where)
        diag_C = _flag(diag_C, "diag_C", where)
        iso_C = _flag(iso_C, "iso_C", where)
        iso_R = None if iso_R is None else _flag(iso_R, "iso_R", where)
        return diag_R, diag_C, iso_R, iso_C

    def _prepare_expansion(self, observable, max_order, target, collect_topology, diagonals):
        from sft_wick._connected import validate_target

        if not collect_topology and max_order > 0:
            raise ValueError(_COLLECT_TOPOLOGY_REFUSAL)
        operators, description = _parse_observable(observable, self, max_order)
        validate_target(target, operators)
        # Inferring isotropy can sample a user-provided decay rate.
        diag_R, diag_C, iso_R, iso_C = diagonals
        if iso_R is None:
            iso_R = self.iso_R
        if diag_R and not iso_R and self._r_offdiagonal():
            raise ValueError(_DIAG_R_REFUSAL)
        if diag_C and self._c_offdiagonal():
            raise ValueError(_DIAG_C_REFUSAL)
        return operators, description, (diag_R, diag_C, iso_R, iso_C)

    def iter_diagrams(
        self,
        observable: Iterable,
        *,
        order: int,
        indices: Iterable[int] | None = None,
        response_phase: bool = True,
        collect_topology: bool = True,
        iso_R: bool | None = None,
        diag_R: bool = True,
        diag_C: bool = True,
        iso_C: bool = False,
        cache_path: Any = None,
        progress: Any = None,
        target: str = "moment",
        certify: bool = False,
        routing: str = "multiplicity",
    ) -> Generator[DiagramTerm, None, None]:
        """Read one order in the same order as ``expand(...).diagrams(order)``
        with the same routing and flags. Start a new iterator to replay.

        Optional ``indices`` selects zero-based positions in this order. A
        finite selection is read once, deduplicated and emitted in diagram
        order. Positions past the final diagram are skipped. The native
        stream scans the intervening topologies and constructs selected terms.

        By default each weighted term is constructed when requested. Closing
        the iterator discards the remaining work. Certification, an explicit
        cache path, enumerated routing, or an initial mean require the complete
        expansion before the first term can be read. Those calls use the
        cache, progress and certificate rules of :meth:`expand`. To access
        the certificate record or the raw symbolic result, use :meth:`expand`.
        """
        from ..ext.diagram_iteration import iter_diagrams

        return iter_diagrams(
            self, observable, order=order, indices=indices, response_phase=response_phase,
            collect_topology=collect_topology, iso_R=iso_R, diag_R=diag_R, diag_C=diag_C,
            iso_C=iso_C, cache_path=cache_path, progress=progress, target=target,
            certify=certify, routing=routing,
        )

    def iter_batches(
        self, observable: Iterable, *, order: int, batch_size: int = 256, **options: Any
    ) -> Generator[tuple[DiagramTerm, ...], None, None]:
        """Read :meth:`iter_diagrams` in tuples of at most ``batch_size`` terms.

        Options are those of :meth:`iter_diagrams`. The last tuple may be
        shorter. An empty order produces no batches. Release each batch after
        consuming it to bound the number of live diagram terms.
        """
        from ..ext.diagram_iteration import iter_batches

        return iter_batches(self, observable, order=order, batch_size=batch_size, **options)

    def propagators(
        self,
        t_max: float,
        n_grid_t: int = DEFAULT_N_GRID_T,
        *,
        homogeneity: str | None = None,
        r_max: float | None = None,
        n_grid_r: int | None = None,
        n_grid_cos: int | None = None,
        x_max: float | None = None,
        n_grid_x: int | None = None,
        n_jobs: int = 1,
        c_closed_form: Callable | str | None = "auto",
        cache_path: Any = None,
        interp_method: str = "linear",
        c_closed_form_only: bool | None = None,
        c_closed_form_vectorized: bool = False,
        c_method: str = "auto",
        c_n_gauss: int = DEFAULT_C_N_GAUSS,
        diag_C: bool = True,
        progress: Any = None,
        table_rtol: float | None = DEFAULT_TABLE_RTOL,
    ) -> "Propagators":
        """Build a :class:`Propagators` object with a precomputed
        spatial table matching ``self.homogeneity``.

        By default (all grid args ``None``) the cache enters **lazy
        mode** for the inferred homogeneity, recommended for moment
        calculations at a small fixed set of external positions.

        How C is obtained is decided in two steps, both ``'auto'`` by
        default: ``c_closed_form`` (built-in closed form when the kernel
        family has one: diagonal constant drift with a separable
        exponential-temporal noise, the demo1/demo2 family, so no
        quadrature at all), then ``c_method`` (Gauss-Legendre with a
        converged node count, for user callables too).  The result is
        reported in
        :attr:`Propagators.c_source`.

        Args:
            t_max: upper time bound.
            n_grid_t: number of time grid points.
            table_rtol: Measured variance-scaled table tolerance (default
                ``1e-6``). None allows unchecked interpolation. The
                setting has no effect on a direct closed form.
            homogeneity: override the inferred homogeneity
                (``'translation' | 'rotation' | 'general'``).
                ``'translation'`` keys C on ``|x1 − x2|`` and refuses noise
                that is not even in ``x1 − x2``.
            r_max, n_grid_r: translation full-grid parameters
                (both given ⇒ full 3-D spline; either ``None`` ⇒
                lazy).
            n_grid_cos: rotation full-grid parameter (given ⇒ full
                3-D spline over ``cos θ``).
            x_max, n_grid_x: general full-grid parameters
                (both given ⇒ full 4-D spline).
            n_jobs: parallel workers for grid build (``-1`` = all
                cores, via joblib).
            c_closed_form: ``'auto'`` (default: the built-in closed form
                when one applies), ``'ou_cse'`` (optimized exponential OU
                closed form), ``None`` (force quadrature), or a
                callable ``(n1, t1, n2, t2) -> (N, N)`` returning the
                full C matrix directly (a user closed form; wins over
                the built-in one).  See :meth:`Propagators.build`.
            cache_path: directory (or file) for on-disk caching of
                the constructed :class:`PropagatorCache`.
            interp_method: ``RegularGridInterpolator`` method for the
                full-grid C tables. ``'linear'`` (default) is monotone
                and safe for steep tails; ``'cubic'`` gives O(h⁴) on
                smooth grids. Forwarded to :class:`PropagatorCache`.
            c_closed_form_only: ``True`` selects direct lookup and
                ``False`` builds a table. The default ``None`` selects
                direct lookup when a built-in or explicitly vectorised
                user closed form is available and no complete spatial
                grid is requested. Forwarded to :meth:`Propagators.build`.
            c_closed_form_vectorized: c_fn accepts batched arrays and
                returns ``(n, N, N)`` on the direct path.
            c_method: Quadrature method for the inner C-propagator
                ``∫ R κ² R`` integral when no closed form applies.

                - ``'auto'`` (default): Gauss-Legendre with a node
                  count refined from ``c_n_gauss`` until the rule is
                  converged at the table's probe cells (falling back
                  to a graded rule if it never is, then to ``dblquad``
                  with a warning), for the package's own kernels and
                  user callables alike.  See
                  :meth:`Propagators.build` for what the check can miss.
                - ``'gauss_legendre'``: tensor-product GL with a
                  diagonal-aware sub-region split and exactly
                  ``c_n_gauss`` nodes.  18-100× faster than dblquad on
                  piecewise-analytic κ²; accuracy at fixed node count
                  degrades with ``(γ + 1/σ_t) t_max``.  Not the right
                  tool for non-smooth κ² (discontinuous, oscillatory
                  at high frequency, integrable singularities like
                  ``1/√t``).
                - ``'dblquad'``: adaptive Gauss-Kronrod, 10-250 ms / cell,
                  with no convergence check: a kernel far narrower than
                  the interval can come back wrong by any factor.

                - ``'panel_recursion'`` builds the time table as a whole for
                  native nonnegative diagonal damping, supported separable
                  temporal kernels and optional constant white noise. See
                  :meth:`Propagators.build` for its numerical scope.

                Ignored when a closed form is in use.  See
                :doc:`/user_guide/workflow` "Choosing an integrator"
                for the full decision matrix.
            c_n_gauss: Per-dim GL node count for
                ``c_method='gauss_legendre'`` and the starting count
                for ``'auto'`` (default 20). Cost ``c_n_gauss²`` per
                sub-region.
            diag_C: when ``True`` (default), the numerical C propagator is
                represented as a diagonal vector ``(n, N)``, and a C with
                off-diagonal entries is refused (see :meth:`expand`).
                When ``False``, the full ``(n, N, N)`` matrix is preserved
                so observables can read off-diagonal entries
                ``C[a, b]`` with ``a != b`` (e.g. the lensing
                κ-γ₊ cross-correlation).  The quadrature tables then hold
                every ``C_ab`` (build cost in :meth:`Propagators.build`),
                and a closed form must return the full matrix.  Required
                when C has off-diagonal entries (a dense R, a
                component-mixing κ², a matrix σ²); ``diag_C=True`` is
                refused for such a system.
            progress: ``True`` / ``False`` / a ``(desc, done, total)``
                callable / ``None`` (inherit: the ``SFT_WICK_PROGRESS``
                environment variable, else on only when stderr is a
                terminal).  Controls the table-build progress bar; see
                :mod:`sft_wick.progress`.  Never affects results.

        Raises:
            ValueError: when ``t_max`` exceeds ``t_max_cache`` of a
                :class:`DiagonalA` with a callable rate (the
                cumulative-rate spline behind R would be extrapolated);
                with ``diag_C=True``, when C has off-diagonal entries
                (see :meth:`expand`).
        """
        from sft_wick.progress import progress as _progress_scope

        from .propagators import Propagators

        where = "System.propagators"
        if c_closed_form_only is not None:
            c_closed_form_only = _flag(c_closed_form_only, "c_closed_form_only", where)
        c_closed_form_vectorized = _flag(
            c_closed_form_vectorized, "c_closed_form_vectorized", where
        )
        diag_C = _flag(diag_C, "diag_C", where)

        with _progress_scope(progress):
            return Propagators.build(
                self,
                t_max=t_max,
                n_grid_t=n_grid_t,
                homogeneity=homogeneity,
                r_max=r_max,
                n_grid_r=n_grid_r,
                n_grid_cos=n_grid_cos,
                x_max=x_max,
                n_grid_x=n_grid_x,
                n_jobs=n_jobs,
                c_closed_form=c_closed_form,
                cache_path=cache_path,
                interp_method=interp_method,
                c_closed_form_only=c_closed_form_only,
                c_closed_form_vectorized=c_closed_form_vectorized,
                c_method=c_method,
                c_n_gauss=c_n_gauss,
                diag_C=diag_C,
                table_rtol=table_rtol,
            )


# =========================================================================
# Helpers
# =========================================================================


def _parse_observable(observable, system: System, _max_order: int = 1):
    """Normalise ``observable`` into a tuple of FieldOperators.

    Accepts:

    - ``("phi_a(x)", "phi_b(y)")``: string form; each string is
      ``name_component(spatial)``.
    - an iterable of ``FieldOperator`` objects (advanced), built from the
      fields of :meth:`System.build_fields`, with component labels that are
      not numeric literals.

    A set is refused: its iteration order follows the string hashes, so
    ``PYTHONHASHSEED`` would decide which operator each entry of the
    component tuple of :meth:`Expansion.evaluate` belongs to.

    Returns ``(obs_ops, obs_repr)`` where ``obs_repr`` is a hashable
    tuple describing the observable for caching.  Its entries are
    ``(field_name, component_label, spatial_label)`` for both forms, so the
    two spellings of one observable share a cache entry.
    """
    if isinstance(observable, collections.abc.KeysView) and not isinstance(
        observable, type({}.keys())
    ):
        raise ValueError(
            f"System.expand: observable is the keys view of a mapping that "
            f"is not a dict, whose order the package cannot check, and the "
            f"order of the operators fixes which entry of the component "
            f"tuple belongs to which operator; give a list or a tuple, e.g. "
            f"list(mapping.keys()); got {shown(observable)}."
        )
    if isinstance(observable, collections.abc.Set) and not isinstance(
        observable, type({}.keys())
    ):
        raise ValueError(
            f"System.expand: observable is a set, which has no order, and "
            f"the order of the operators fixes which entry of the component "
            f"tuple belongs to which operator; give a list or a tuple, e.g. "
            f"['phi_a(x)', 'phi_b(y)']; got {shown(observable)}."
        )
    ops = list(observable)
    if not ops:
        raise ValueError(
            "System.expand: observable is empty.  The moment of the identity "
            "is 1 at order 0, which no diagram computes; name at least one "
            "operator, e.g. ['phi_a(x)']."
        )
    if all(isinstance(o, str) for o in ops):
        phi, _psi = system.build_fields()
        out = []
        repr_list = []
        for spec in ops:
            m = _OBS_PATTERN.match(spec)
            if m is None:
                raise ValueError(
                    f"Cannot parse observable '{spec}'.  Expected form "
                    f"'name_component(spatial)' like 'phi_a(x)'."
                )
            name = m.group("name")
            comp = m.group("comp")
            spatial = m.group("spatial")
            # The RESPONSE field is nameable too.  Without it the declarative
            # API cannot express R(t, t') at all: an observable needs a psi
            # leg, and only the physical field used to be accepted.
            if name == system.field.name:
                field = phi
            elif name == system.field.response_name:
                field = _psi
            else:
                raise ValueError(
                    f"Observable field '{name}' matches neither the system's "
                    f"physical field {shown(system.field.name)} nor its response "
                    f"field {shown(system.field.response_name)}."
                )
            if comp is None:
                if system._observable_components == 1 < system.n_components:
                    comp = "a"
                    out.append(field(comp, spatial))
                    repr_list.append((name, comp, spatial))
                    continue
                if system.n_components != 1:
                    raise ValueError(
                        f"Observable '{spec}' omits a component index "
                        f"but the system has n_components="
                        f"{system.n_components}.  Use e.g. "
                        f"'{name}_a({spatial})'."
                    )
                out.append(field(spatial))
                repr_list.append((name, None, spatial))
            else:
                out.append(field(comp, spatial))
                repr_list.append((name, comp, spatial))
        check_distinct_external_labels(out, _max_order)
        return tuple(out), tuple(repr_list)

    if all(isinstance(o, FieldOperator) for o in ops):
        for o in ops:
            _check_observable_operator(o, system)
        check_distinct_external_labels(ops, _max_order)
        # The string branch's repr: the component label itself, which
        # ``Expansion`` pins to the component tuple by name.
        repr_list = tuple((o.field.name, o.component_index, o.spatial_arg) for o in ops)
        return tuple(ops), repr_list

    raise TypeError(
        "observable must be either an iterable of 'name_comp(spatial)' "
        "strings or an iterable of FieldOperator objects; got mixed/"
        "unknown types."
    )


def _check_observable_operator(op: FieldOperator, system: System) -> None:
    """Refuse a ``FieldOperator`` observable that the string form could not
    spell: a field other than the system's ``phi`` or ``psi``, a missing
    component label on a multi-component field, or a label that is not a
    string or is a numeric literal.

    At L1 the component tuple of :meth:`Expansion.evaluate` chooses the
    components, through the label's name.  A literal label such as ``'1'``
    would also name a component (:func:`~sft_wick.indices.literal_component`),
    so the string form refuses it and so does this one.
    """
    phi, psi = system.build_fields()
    if op.field not in (phi, psi):
        raise ValueError(
            f"Observable operator {shown(op)} belongs to {shown(op.field)}, which is "
            f"neither field of this system ({shown(phi)}, {shown(psi)}); build the "
            f"operators from System.build_fields()."
        )
    label = op.component_index
    if label is None:
        if system.n_components != 1:
            raise ValueError(
                f"Observable operator {shown(op)} has no component label but the "
                f"system has n_components={system.n_components}."
            )
        return
    if not isinstance(label, str):
        raise ValueError(
            f"Observable operator {shown(op)}: the component label {shown(label)} is "
            f"not a string; use a letter label such as 'a'."
        )
    if literal_component(label) is not None:
        raise ValueError(
            f"Observable operator {shown(op)}: the component label {shown(label)} is a "
            f"numeric literal, which would fix the component.  At L1 the "
            f"component tuple of Expansion.evaluate chooses the components; "
            f"use a letter label such as 'a', as in the string form "
            f"'{op.field.name}_a({op.spatial_arg})'."
        )


# Preserve definitions before the lazy disk-cache identity helper is imported.
_NATIVE_CALLABLE_PROTOCOL = _capture_native_protocol(globals(), ("System",))
