"""Occurrence-incidence API for the connected Wick target."""

from ._core._connected import (
    ConnectedIncidence as ConnectedIncidence,
    TARGETS as TARGETS,
    SELF_ENERGY_TARGETS as SELF_ENERGY_TARGETS,
    connected_sequence_possible as connected_sequence_possible,
    validate_target as validate_target,
)

def kernel_incidence_for(target):
    """Resolve the optional two-point classifier at the public package boundary."""
    if target in SELF_ENERGY_TARGETS:
        from .ext.kernel_targets import KernelIncidence
        return KernelIncidence.for_target
    return None
