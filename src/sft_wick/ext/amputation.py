"""The open time and component slots of a two-point self-energy diagram."""

from __future__ import annotations

from dataclasses import dataclass

from .._core.expressions import Propagator
from ..perturbation import DiagramTerm


@dataclass(frozen=True)
class KernelEnd:
    """A vertex leg with time t_anchor − lag and an open component index."""

    point: str
    anchor: str
    lag: float
    index: str | None


@dataclass(frozen=True)
class AmputatedTerm:
    """A kernel before summation over internal indices and integration.

    The response channel orders its ends as (response-field vertex leg,
    physical-field vertex leg), independently of the input observable order.
    The noise channel retains observable order. The source term supplies the
    full coupling weight including symmetry and MSR factors. Multiply that
    weight by `dyson_factor` when using R=(K+Σ_R)⁻¹ and C=R(D+Σ_C)Rᵀ.
    """

    source: DiagramTerm
    channel: str
    ends: tuple[KernelEnd, KernelEnd]
    propagators: tuple[Propagator, ...]
    integration_times: tuple[str, ...]
    summation_indices: tuple[tuple[str, int], ...]

    @property
    def dyson_factor(self):
        sign = -1 if self.channel == "R" else 1
        return sign * self.source.observable_phase_factor()

    @property
    def local(self) -> bool:
        """True if both vertex legs share a physical time coordinate."""
        a, b = self.ends
        return a.anchor == b.anchor and a.lag == b.lag


def amputate(term: DiagramTerm, observable_repr: tuple) -> AmputatedTerm:
    """Cut both external R occurrences of a previously classified kernel."""
    points = {point: index for _, index, point in observable_repr}
    if len(observable_repr) != 2 or len(points) != 2:
        raise ValueError("amputation requires two distinct external point labels")

    spatial = term.analyze_spatial()
    aliases = dict(spatial.equal_time_aliases)
    lags = {point: (root, delay) for point, root, delay in spatial.time_lags}
    absorbed = set(spatial.r_absorbed_pairs)
    inner = []
    ends = {}
    for line in term.propagators:
        left, right = line.spatial_left, line.spatial_right
        if left not in points and right not in points:
            inner.append(line)
            continue
        if line.kind != "R" or (left in points and right in points):
            raise ValueError("both external legs must reach a vertex through R")
        if (left, right) in absorbed:
            raise ValueError("amputation needs the bare vertex kernel for an "
                             "external R already absorbed into a coupling")
        if left in points:
            external, point, component = left, right, line.index_right
        else:
            external, point, component = right, left, line.index_left
        if external in ends:
            raise ValueError("each external occurrence must have exactly one R")
        time = aliases.get(point, point)
        root, lag = lags.get(time, (time, 0.0))
        # An isotropic external R has already substituted the external
        # component letter into the coupling and erased its own indices.
        end = KernelEnd(point, root, lag, component or points[external])
        ends[external] = (left in points, end)

    if ends.keys() != points.keys():
        raise ValueError("missing external R in two-point kernel")
    ordered = [ends[point] for point in points]
    if not any(is_phi for is_phi, _ in ordered):
        raise ValueError("a self-energy needs at least one external physical field")
    channel = "C" if all(is_phi for is_phi, _ in ordered) else "R"
    if not ordered[0][0]:
        ordered.reverse()
    a, b = (end for _, end in ordered)
    if a.index is not None and a.index == b.index and len(set(points.values())) == 1:
        raise ValueError(
            "external component labels have collapsed onto the same kernel index; "
            "expand with distinct component labels to retain both open indices"
        )
    return AmputatedTerm(
        term, channel, (a, b), tuple(inner),
        tuple(t for t in spatial.time_integration_vars if t not in (a.anchor, b.anchor)),
        tuple(item for item in term.summation_indices if item[0] not in (a.index, b.index)),
    )
