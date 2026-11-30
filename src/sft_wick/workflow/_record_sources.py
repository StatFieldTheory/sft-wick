"""Content identities for the Python files declared by a recorded workflow."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from types import FunctionType


def _source_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\0" in name or "\\" in name:
        raise ValueError("run record source names must be relative Python paths")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or PureWindowsPath(name).drive
        or ".." in path.parts
        or path.suffix != ".py"
    ):
        raise ValueError(f"run record source must be a relative Python path: {name}")
    return path.as_posix()


def _source_bytes(root: Path, name: str) -> bytes:
    try:
        path = root / name
        if path.resolve(strict=True) != path:
            raise ValueError(f"run record source must not use a symbolic link: {name}")
        if not path.is_file():
            raise ValueError(f"run record source must be a regular file: {name}")
        return path.read_bytes()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read run record source: {name}") from exc


def source_manifest(root: Path, names: Iterable[str]) -> dict[str, str]:
    """Return the SHA-256 of each declared Python file, keyed by relative path."""
    root = root.resolve()
    paths = sorted({_source_name(name) for name in names})
    return {name: sha256(_source_bytes(root, name)).hexdigest() for name in paths}


def validate_source_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("run record source manifest must be a nonempty mapping")
    for name, digest in manifest.items():
        if (
            _source_name(name) != name
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid run record source manifest entry")


def snapshot_sources(manifest: dict, root: Path, target: Path) -> None:
    """Check every declared source, then copy the checked bytes into a private tree."""
    validate_source_manifest(manifest)
    root = root.resolve()
    checked = {}
    for name, digest in manifest.items():
        data = _source_bytes(root, name)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"run record source SHA-256 mismatch: {name}")
        checked[name] = data
    target = target.resolve()
    for name, data in checked.items():
        path = (target / name).resolve()
        if not path.is_relative_to(target):
            raise ValueError(f"run record source snapshot escapes its root: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def portable_resolved(value, root: Path, manifest: dict):
    """Serialize resolved values and identify Python callbacks by their declared source."""
    import numpy as np

    root = root.resolve()
    paths = {root / _source_name(name): name for name in manifest}
    files = {str(path): name for path, name in paths.items()}
    for path, name in paths.items():
        physical = path.resolve()
        if not physical.is_relative_to(root):
            raise ValueError(f"run record source escapes its root: {name}")
        files.setdefault(str(physical), name)

    def convert(item):
        if isinstance(item, str):
            return files.get(item, str(item))
        if item is None or type(item) in (bool, int, float):
            return item
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("resolved run record keys must be strings")
            return {key: convert(member) for key, member in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(member) for member in item]
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, np.generic):
            native = item.item()
            if not isinstance(native, np.generic):
                return convert(native)
        if isinstance(item, Path):
            known = files.get(str(item))
            if known is not None:
                return known
            raise ValueError(
                "resolved run record path is absent from its source manifest"
            )
        if isinstance(item, FunctionType):
            name = files.get(item.__code__.co_filename)
            if name is None:
                raise ValueError(
                    "resolved run record callback is absent from its source manifest"
                )
            return {
                "source": name,
                "qualname": item.__qualname__,
                "sha256": manifest[name],
            }
        raise ValueError(
            f"unsupported resolved run record value type: {type(item).__name__}"
        )

    return convert(value)
