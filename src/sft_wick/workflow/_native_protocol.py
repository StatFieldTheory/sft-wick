"""Compatibility imports for the canonical implementation in _core.native_protocol."""

from .._core.native_protocol import (
    _FunctionWitness as _FunctionWitness,
    _MISSING as _MISSING,
    _NativeProtocol as _NativeProtocol,
    _closure_contents as _closure_contents,
    _member_functions as _member_functions,
    _plain_dict as _plain_dict,
    capture_native_protocol as capture_native_protocol,
)


def native_protocol_unchanged(witness: _NativeProtocol | None) -> bool:
    """Reject changed public native callables without evaluating their payloads."""
    if type(witness) is not _NativeProtocol or not _plain_dict(witness.namespace):
        return False
    if any(
        witness.namespace.get(name, _MISSING) is not original
        for name, original in witness.bindings
    ):
        return False
    for cls, name, original in witness.members:
        current = vars(cls)
        if any(type(key) is not str for key in current):
            return False
        if current.get(name, _MISSING) is not original:
            return False
    for descriptor, function, attrname in witness.descriptors:
        state = object.__getattribute__(descriptor, "__dict__")
        if not _plain_dict(state):
            return False
        if (
            state.get("func", _MISSING) is not function
            or state.get("attrname", _MISSING) is not attrname
        ):
            return False
    for function, code, defaults, kwdefaults, attributes, closure in witness.functions:
        if function.__code__ is not code or function.__defaults__ is not defaults:
            return False
        current_attributes = object.__getattribute__(function, "__dict__")
        if (
            not _plain_dict(current_attributes)
            or len(current_attributes) != len(attributes)
            or any(
                current_attributes.get(name, _MISSING) is not original
                for name, original in attributes
            )
        ):
            return False
        current_keywords = function.__kwdefaults__
        if kwdefaults is None:
            if current_keywords is not None:
                return False
        elif (
            not _plain_dict(current_keywords)
            or len(current_keywords) != len(kwdefaults)
            or any(
                current_keywords.get(name, _MISSING) is not original
                for name, original in kwdefaults
            )
        ):
            return False
        current_closure = _closure_contents(function)
        if closure is None:
            if current_closure is not None:
                return False
        elif (
            current_closure is None
            or len(current_closure) != len(closure)
            or any(
                value is not original
                for value, original in zip(current_closure, closure)
            )
        ):
            return False
    return True
