"""Exact OU integration on the native propagator cache."""

from ._core.ou import (
    _close_predecessors as _close_predecessors,
    _common_upper_monomials as _common_upper_monomials,
    _component_pairs as _component_pairs,
    _covariance_basis as _covariance_basis,
    _decay_difference as _decay_difference,
    _decimal_exp as _decimal_exp,
    _expand_time_monomials as _expand_time_monomials,
    _fold_exp_monomials as _fold_exp_monomials,
    _integrated_exp as _integrated_exp,
    _pair_terms as _pair_terms,
    _stationary_covariance as _stationary_covariance,
    _sum_time_regions as _sum_time_regions,
    _temporal_integral as _temporal_integral,
    _time_components as _time_components,
    _time_factors as _time_factors,
    _time_order as _time_order,
    _time_regions as _time_regions,
    require_exact_covariance as require_exact_covariance,
)
from ._core.ou import integrate_exact as _integrate_exact


def integrate_exact(
    integrand, final, cache, t_min, direction, positions, integrate_over, external_times
):
    """Admit the native cache type for exact diagram integration."""
    from .evaluate import PropagatorCache

    return _integrate_exact(
        integrand, final, cache, t_min, direction, positions, integrate_over,
        external_times, native_cache_type=PropagatorCache,
    )
