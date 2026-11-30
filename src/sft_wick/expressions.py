"""Compatibility import for :mod:`sft_wick._core.expressions`."""

import sys
from typing import TYPE_CHECKING

from ._core import expressions as _implementation

if TYPE_CHECKING:
    from ._core.expressions import (
        ABC as ABC,
        DiracDelta as DiracDelta,
        Expr as Expr,
        Fraction as Fraction,
        I as I,
        ImaginaryUnit as ImaginaryUnit,
        IntegralOver as IntegralOver,
        Iterable as Iterable,
        KroneckerDelta as KroneckerDelta,
        MINUS_ONE as MINUS_ONE,
        ONE as ONE,
        Product as Product,
        Propagator as Propagator,
        QUARTER_TURNS as QUARTER_TURNS,
        Rational as Rational,
        Sequence as Sequence,
        Sum as Sum,
        SumOverIndex as SumOverIndex,
        Symbol as Symbol,
        TimeDelta as TimeDelta,
        ZERO as ZERO,
        _NATIVE_NUMERIC_EXPRESSION_CLASSES as _NATIVE_NUMERIC_EXPRESSION_CLASSES,
        _count_r_deep as _count_r_deep,
        _flatten_product as _flatten_product,
        _flatten_sum as _flatten_sum,
        _latex_index as _latex_index,
        abstractmethod as abstractmethod,
        apply_response_phase as apply_response_phase,
        canonical_edge as canonical_edge,
        count_r as count_r,
        dataclass as dataclass,
        gcd as gcd,
        i_power as i_power,
        latex_integral as latex_integral,
        latex_sum as latex_sum,
    )

sys.modules[__name__] = _implementation
