"""Propagator contraction rules for MSR field theory.

Defines how pairs of field operators contract:
  <phi_i(x) phi_j(x')>_{S_0} = C_{ij}(x, x')
  <phi_i(x) psi_j(x')>_{S_0} = R_{ij}(x, x')
  <psi_i(x) psi_j(x')>_{S_0} = 0
"""

from __future__ import annotations

from typing import Iterable, Optional

from .expressions import Propagator
from .fields import FieldOperator, FieldType


# (physical label, response label)
REdge = tuple[str, str]


def r_vanishes(edges: Iterable[REdge]) -> bool:
    r"""Whether a product of R propagators vanishes.

    The one vanishing rule of the Wick engines, for operators and for
    labels alike: the edges close a directed cycle.  A cycle
    :math:`R(a_1,a_2)R(a_2,a_3)\dots R(a_n,a_1)` would need
    :math:`t_1>t_2>\dots>t_n>t_1`, which no causal time ordering satisfies.
    Its shortest form is one equal-point edge, the Itô rule
    :math:`\Theta(0)=0` that gives :math:`R(x,x)=0`.  The rule depends on the
    labels only, and adding edges never undoes it.

    Args:
        edges: ``(phi_label, psi_label)`` pairs.
    """
    adj: dict[str, list[str]] = {}
    incoming: dict[str, int] = {}
    for sl, sr in edges:
        adj.setdefault(sl, []).append(sr)
        incoming[sr] = incoming.get(sr, 0) + 1
    if adj.keys().isdisjoint(incoming):
        return False
    # Remove the points no remaining edge enters; a cycle never empties.
    free = [node for node in adj if node not in incoming]
    while free:
        for nb in adj.get(free.pop(), ()):
            incoming[nb] -= 1
            if not incoming[nb]:
                del incoming[nb]
                free.append(nb)
    return bool(incoming)


def propagator(kind: str, left: FieldOperator, right: FieldOperator) -> Propagator:
    """The propagator of ``kind`` from ``left`` to ``right``.

    The caller has chosen the order: an R is stored with its φ on the left.
    """
    return Propagator(
        kind=kind,
        index_left=left.component_index,
        index_right=right.component_index,
        spatial_left=left.spatial_arg,
        spatial_right=right.spatial_arg,
    )


def contract_pair(
    op1: FieldOperator,
    op2: FieldOperator,
) -> Optional[Propagator]:
    r"""Contract two field operators and return the propagator, or None if it vanishes.

    Convention for R: physical field index/position is always on the left.
    R_{ij}(x, x') = <phi_i(x) psi_j(x')>_{S_0}

    Args:
        op1: First field operator.
        op2: Second field operator.

    Returns:
        A :class:`~sft_wick.expressions.Propagator`, or ``None`` if the
        contraction vanishes: two :math:`\psi` operators, or an R that
        :func:`~sft_wick.wick.r_vanishes` drops, which for one edge is the
        Itô rule :math:`R(x,x)=0`.
    """
    t1, t2 = op1.field_type, op2.field_type

    if t1 == FieldType.RESPONSE and t2 == FieldType.RESPONSE:
        return None

    if t1 == FieldType.PHYSICAL and t2 == FieldType.PHYSICAL:
        return propagator("C", op1, op2)

    # Canonical order puts phi first
    phi_op, psi_op = (op1, op2) if t1 == FieldType.PHYSICAL else (op2, op1)
    if r_vanishes([(phi_op.spatial_arg, psi_op.spatial_arg)]):
        return None
    return propagator("R", phi_op, psi_op)
