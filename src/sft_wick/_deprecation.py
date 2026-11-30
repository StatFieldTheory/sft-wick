"""Release-policy helpers used at a deprecated API's original entry point."""

import sys
from typing import NoReturn

if sys.version_info >= (3, 13):
    from warnings import deprecated as deprecated_api
else:
    from typing_extensions import deprecated as deprecated_api

__all__ = ["deprecated_api", "removed_api"]


def removed_api(name: str, *, replacement: str, removed_in: str, ledger_row: str) -> NoReturn:
    """Keep an importable tombstone whose error directs callers to the replacement."""
    raise ValueError(f"{name} was removed in {removed_in}. Use {replacement}. Ledger row {ledger_row}.")
