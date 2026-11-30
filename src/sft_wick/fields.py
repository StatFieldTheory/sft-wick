"""Compatibility import for :mod:`sft_wick._core.fields`."""

import sys
from typing import TYPE_CHECKING

from ._core import fields as _implementation

if TYPE_CHECKING:
    from ._core.fields import (
        Enum as Enum,
        Field as Field,
        FieldOperator as FieldOperator,
        FieldType as FieldType,
        Optional as Optional,
        _uid_counter as _uid_counter,
        dataclass as dataclass,
        itertools as itertools,
        reset_uid_counter as reset_uid_counter,
    )

sys.modules[__name__] = _implementation
