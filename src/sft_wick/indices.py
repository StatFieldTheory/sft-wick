"""Compatibility import for :mod:`sft_wick._core.indices`."""

import sys
from typing import TYPE_CHECKING

from ._core import indices as _implementation

if TYPE_CHECKING:
    from ._core.indices import (
        GENERATED_PREFIXES as GENERATED_PREFIXES,
        IndexContext as IndexContext,
        Iterable as Iterable,
        LITERAL_COMPONENT_BASE as LITERAL_COMPONENT_BASE,
        fresh_names as fresh_names,
        is_generated_name as is_generated_name,
        is_literal_component as is_literal_component,
        literal_component as literal_component,
        observable_labels as observable_labels,
        pinned_component as pinned_component,
    )

sys.modules[__name__] = _implementation
