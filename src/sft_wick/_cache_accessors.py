"""Function identities that let the integrators omit defensive copies."""

from threading import Lock

# Each provider owns its class's entries across reloads. Readers see one
# complete snapshot, even when another provider is being imported.
_providers: dict[str, tuple[dict, dict]] = {}
_methods: tuple[dict, dict] = ({}, {})
_lock = Lock()


def _package_batch_methods() -> dict:
    """Batch accessors and the methods whose arrays they return."""
    return _methods[0]


def _package_c_lookups() -> dict:
    """Scalar C accessors and the methods to which they pass positions."""
    return _methods[1]


def register_accessors(provider: str, *, batch: dict, lookups: dict) -> None:
    """Replace this provider's methods after it has defined its class."""
    global _methods
    with _lock:
        _providers[provider] = batch, lookups
        batches, scalars = {}, {}
        for batch_methods, scalar_methods in _providers.values():
            batches.update(batch_methods)
            scalars.update(scalar_methods)
        _methods = batches, scalars
