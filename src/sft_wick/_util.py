"""Compatibility import for :mod:`sft_wick._core._util`."""

import sys
from typing import TYPE_CHECKING

from ._core import _util as _implementation

if TYPE_CHECKING:
    from ._core._util import (
        double_factorial as double_factorial,
        np as np,
        prod as prod,
        require_bool as require_bool,
    )

sys.modules[__name__] = _implementation
