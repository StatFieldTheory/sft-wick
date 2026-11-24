"""Compatibility import for :mod:`sft_wick._core.propagators`."""

import sys
from typing import TYPE_CHECKING

from ._core import propagators as _implementation

if TYPE_CHECKING:
    from ._core.propagators import (
        FieldOperator as FieldOperator,
        FieldType as FieldType,
        Iterable as Iterable,
        Optional as Optional,
        Propagator as Propagator,
        REdge as REdge,
        contract_pair as contract_pair,
        propagator as propagator,
        r_vanishes as r_vanishes,
    )

sys.modules[__name__] = _implementation
