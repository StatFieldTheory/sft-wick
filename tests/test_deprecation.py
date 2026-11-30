"""Runtime and metadata contracts for a numerical API's deprecation window."""

import pytest

from sft_wick._deprecation import deprecated_api, removed_api


def test_deprecation_names_replacement_and_retains_call_behavior():
    @deprecated_api("Use new() instead. Deprecated in 1.0, removal in 1.1. Ledger row demo/zero.")
    def old(x: int) -> int:
        return x + 1

    assert old.__deprecated__ == "Use new() instead. Deprecated in 1.0, removal in 1.1. Ledger row demo/zero."
    with pytest.warns(DeprecationWarning, match="new.*1.0.*1.1.*demo/zero"):
        assert old(2) == 3
    with pytest.raises(ValueError, match="old.*1.1.*new.*demo/zero"):
        removed_api("old", replacement="new", removed_in="1.1", ledger_row="demo/zero")
