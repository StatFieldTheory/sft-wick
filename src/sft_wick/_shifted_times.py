"""Compatibility imports for the canonical implementation in _core.shifted_times."""

from ._core.shifted_times import (
    ShiftedBounds as ShiftedBounds,
    ShiftedDomain as ShiftedDomain,
    _active_faces as _active_faces,
    _check_clock_intervals as _check_clock_intervals,
    _check_clock_projections as _check_clock_projections,
    _clock_precision_error as _clock_precision_error,
    _clock_spacing as _clock_spacing,
    _closure as _closure,
    _domain_precision_error as _domain_precision_error,
    _positive_volume as _positive_volume,
    _require_interior_sample as _require_interior_sample,
    _time_fraction as _time_fraction,
    delayed_times as delayed_times,
    normalize_lags as normalize_lags,
    shifted_values as shifted_values,
)
