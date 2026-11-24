"""Forward writes to numerical controls that moved from legacy import paths."""

from types import ModuleType


def forward_writes(module: ModuleType, aliases):
    """Keep existing writable module attributes connected to their implementations."""

    class _LegacyBindings(ModuleType):
        def __setattr__(self, name, value):
            for target in aliases.get(name, ()):
                setattr(target, name, value)
            super().__setattr__(name, value)

        def __delattr__(self, name):
            for target in aliases.get(name, ()):
                delattr(target, name)
            super().__delattr__(name)

    module.__class__ = _LegacyBindings
