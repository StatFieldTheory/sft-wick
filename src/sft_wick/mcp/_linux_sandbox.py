"""Deny direct sockets in a Linux module worker using system libseccomp."""

from __future__ import annotations

import ctypes
import errno

_ALLOW = 0x7FFF0000  # SCMP_ACT_ALLOW
_DENY = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO(EPERM)
_NO_NEW_PRIVS = 3  # SCMP_FLTATR_CTL_NNP
_THREAD_SYNC = 4  # SCMP_FLTATR_CTL_TSYNC
_NETWORK_CALLS = (
    b"socket", b"socketpair", b"connect", b"bind", b"listen", b"accept", b"accept4",
    b"io_uring_setup",
)


def load_library():
    """Load the Linux backend, failing before any hook is imported."""
    try:
        return ctypes.CDLL("libseccomp.so.2")
    except OSError as error:
        raise ValueError("Linux Python module hooks require system libseccomp.so.2") from error


def deny_network():
    """Install a filter inherited by every thread and future child process."""
    lib = load_library()
    ptr, word, integer = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
    lib.seccomp_init.argtypes, lib.seccomp_init.restype = [word], ptr
    lib.seccomp_release.argtypes, lib.seccomp_release.restype = [ptr], None
    lib.seccomp_attr_set.argtypes, lib.seccomp_attr_set.restype = [ptr, integer, word], integer
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = integer
    lib.seccomp_rule_add_array.argtypes = [ptr, word, integer, ctypes.c_uint, ptr]
    lib.seccomp_rule_add_array.restype = integer
    lib.seccomp_load.argtypes, lib.seccomp_load.restype = [ptr], integer

    context = lib.seccomp_init(_ALLOW)
    if not context:
        raise RuntimeError("cannot initialize Linux module sandbox")
    try:
        for attribute in (_NO_NEW_PRIVS, _THREAD_SYNC):
            if lib.seccomp_attr_set(context, attribute, 1) != 0:
                raise RuntimeError("cannot configure Linux module sandbox")
        for name in _NETWORK_CALLS:
            number = lib.seccomp_syscall_resolve_name(name)
            if number == -1 or lib.seccomp_rule_add_array(context, _DENY, number, 0, None) != 0:
                raise RuntimeError(f"cannot deny {name.decode('ascii')} in Linux module sandbox")
        if lib.seccomp_load(context) != 0:
            raise RuntimeError("cannot install Linux module sandbox")
    finally:
        lib.seccomp_release(context)
