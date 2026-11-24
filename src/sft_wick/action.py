"""Compatibility import for :mod:`sft_wick._core.action`."""

import sys
from typing import TYPE_CHECKING

from ._core import action as _implementation

if TYPE_CHECKING:
    from ._core.action import (
        Action as Action,
        Iterator as Iterator,
        Vertex as Vertex,
        combinations_with_replacement as combinations_with_replacement,
        factorial as factorial,
    )

sys.modules[__name__] = _implementation
