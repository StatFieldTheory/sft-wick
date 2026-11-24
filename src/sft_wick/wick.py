"""Compatibility import for :mod:`sft_wick._core.wick`."""

import sys
from typing import TYPE_CHECKING

from ._core import wick as _implementation

if TYPE_CHECKING:
    from ._core.wick import (
        Callable as Callable,
        Counter as Counter,
        Expr as Expr,
        FieldOperator as FieldOperator,
        FieldType as FieldType,
        Iterable as Iterable,
        Iterator as Iterator,
        Optional as Optional,
        Pairing as Pairing,
        Product as Product,
        Propagator as Propagator,
        REdge as REdge,
        Sequence as Sequence,
        SpatialSignature as SpatialSignature,
        Sum as Sum,
        ZERO as ZERO,
        _EXHAUSTED as _EXHAUSTED,
        _distinct_orders as _distinct_orders,
        _enumerate_c_pairings as _enumerate_c_pairings,
        _fill as _fill,
        _indices_at as _indices_at,
        _label_key as _label_key,
        _lift_r as _lift_r,
        _operators_at as _operators_at,
        _orderings as _orderings,
        _product_of as _product_of,
        _r_classes_with_leftovers as _r_classes_with_leftovers,
        _representative as _representative,
        _walk as _walk,
        canonical_edge as canonical_edge,
        chain as chain,
        contract_pair as contract_pair,
        contracted_pairings as contracted_pairings,
        evaluate_pairing as evaluate_pairing,
        generate_all_pairings as generate_all_pairings,
        generate_valid_pairings as generate_valid_pairings,
        groupby as groupby,
        itemgetter as itemgetter,
        permutations as permutations,
        propagator as propagator,
        r_class_pairings as r_class_pairings,
        r_classes as r_classes,
        r_vanishes as r_vanishes,
        wick_contract as wick_contract,
        wick_contract_spatial as wick_contract_spatial,
    )

sys.modules[__name__] = _implementation
