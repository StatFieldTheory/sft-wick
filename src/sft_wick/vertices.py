"""Compatibility import for :mod:`sft_wick._core.vertices`."""

import sys
from typing import TYPE_CHECKING

from ._core import vertices as _implementation

if TYPE_CHECKING:
    from ._core.vertices import (
        Field as Field,
        FieldOperator as FieldOperator,
        Fraction as Fraction,
        IndexContext as IndexContext,
        Integral as Integral,
        Iterable as Iterable,
        LEG_SYMMETRIES as LEG_SYMMETRIES,
        Real as Real,
        Sequence as Sequence,
        Symbol as Symbol,
        Vertex as Vertex,
        VertexInstance as VertexInstance,
        all_operators as all_operators,
        dataclass as dataclass,
        equal_time_aliases as equal_time_aliases,
        flatten_group_lags as flatten_group_lags,
        isfinite as isfinite,
        normalize_leg_groups as normalize_leg_groups,
        require_bool as require_bool,
        validate_leg_symmetry as validate_leg_symmetry,
    )

sys.modules[__name__] = _implementation
