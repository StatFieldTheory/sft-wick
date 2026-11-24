"""Static imports and package lookups used by the repository's layer checks."""

import ast
from collections import defaultdict
from importlib.util import resolve_name


def _sites(node, owners=(), deferred=False, parent=None):
    """A definition's decorators, bases and defaults run in the enclosing scope."""
    yield node, owners, ".".join(owners) if deferred else "", parent
    definition = isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    for key, value in ast.iter_fields(node):
        in_body = definition and key == "body"
        child_owners = (*owners, node.name) if in_body else owners
        lazy = deferred or (in_body and not isinstance(node, ast.ClassDef))
        for child in value if isinstance(value, list) else (value,):
            if isinstance(child, ast.AST):
                yield from _sites(child, child_owners, lazy, node)


def _members(node, owners, bindings, class_scopes):
    """Resolve all possible imports of the root name in its lexical scope."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ()
    suffix = "".join("." + attr for attr in reversed(parts))
    for depth in range(len(owners), -1, -1):
        scope = owners[:depth]
        # Methods and nested classes do not close over an enclosing class.
        # The class body itself can read names assigned earlier in that body.
        if scope != owners and scope in class_scopes:
            continue
        roots = bindings.get((scope, node.id))
        if roots:
            return tuple(root + suffix for root in roots)
    return (node.id + suffix,)


def _arg(call, position, name):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _string(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


_LOADERS = {"__import__", "builtins.__import__", "importlib.__import__", "importlib.import_module"}
_FILE_LOADERS = {"importlib.util.spec_from_file_location", "runpy.run_path"}
_RESOURCE_LOADERS = {"importlib.resources.files", "importlib_resources.files"}
_OPAQUE = "sft_wick.*"


def _loaded_names(call, function, package, module):
    name = _string(_arg(call, 0, "name"))
    if name is None:
        yield _OPAQUE
        return
    if function == "importlib.import_module":
        if name.startswith("."):
            arg = _arg(call, 1, "package")
            anchor = _string(arg)
            if isinstance(arg, ast.Name):
                anchor = {"__package__": package, "__name__": module}.get(arg.id)
            if not anchor:
                yield _OPAQUE
                return
            name = resolve_name(name, anchor)
    else:
        level = _arg(call, 4, "level")
        if level is not None:
            if not isinstance(level, ast.Constant) or type(level.value) is not int:
                yield _OPAQUE
                return
            name = resolve_name("." * level.value + name, package)
        members = _arg(call, 3, "fromlist")
        if name.startswith("sft_wick.") and (
            members is None or isinstance(members, (ast.Tuple, ast.List)) and not members.elts
        ):
            # Built-in __import__ returns the root unless fromlist is nonempty.
            yield "sft_wick"
        if members is not None:
            if not isinstance(members, (ast.Tuple, ast.List)):
                yield _OPAQUE
            else:
                for item in members.elts:
                    yield f"{name}.{_string(item) or '*'}"
    yield name


def _lookup_use(target, node, parent):
    yield target
    if target == "sft_wick":
        if isinstance(parent, ast.Attribute) and parent.value is node:
            yield f"{target}.{parent.attr}"
        else:
            yield _OPAQUE


def import_uses(tree, package, module):
    """Yield (enclosing function, target). An empty scope denotes eager execution.

    This is a source import contract. A package facade or import function used
    as an opaque value must be replaced with a named import. File-backed user
    plugins are returned as distinct operations for their host to authorize.
    """
    sites = list(_sites(tree))
    class_scopes = {(*owners, node.name) for node, owners, _, _ in sites
                    if isinstance(node, ast.ClassDef)}
    bindings = defaultdict(set)
    for node, owners, _, _ in sites:
        if isinstance(node, ast.Import):
            for entry in node.names:
                root = entry.name.partition(".")[0]
                bindings[owners, entry.asname or root].add(entry.name if entry.asname else root)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for entry in node.names:
                bindings[owners, entry.asname or entry.name].add(f"{base}.{entry.name}")

    for node, owners, scope, parent in sites:
        if isinstance(node, ast.Import):
            for entry in node.names:
                yield scope, entry.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for entry in node.names:
                yield scope, f"{base}.{entry.name}"
        elif isinstance(node, (ast.Name, ast.Attribute)):
            for name in _members(node, owners, bindings, class_scopes):
                if name in _LOADERS | _FILE_LOADERS | _RESOURCE_LOADERS and not (
                    isinstance(parent, ast.Call) and parent.func is node
                ):
                    yield scope, _OPAQUE
                if isinstance(node, ast.Attribute) and name.startswith("sft_wick."):
                    yield scope, name
                if name == "sft_wick" and not (
                    isinstance(parent, ast.Attribute) and parent.value is node
                    or isinstance(parent, ast.Call) and set(_members(parent.func, owners, bindings, class_scopes)) & {"getattr", "builtins.getattr"}
                ):
                    # The installed-version worker passes the package to its
                    # metadata reader; this is its sole package-valued argument.
                    metadata = (module == "sft_wick.workflow._version_worker" and scope == "_run"
                                and isinstance(parent, ast.Call)
                                and "_version" in _members(parent.func, owners, bindings, class_scopes)
                                and parent.args and parent.args[0] is node)
                    if not metadata:
                        yield scope, _OPAQUE
        elif isinstance(node, ast.Call):
            for func in _members(node.func, owners, bindings, class_scopes):
                if func in _LOADERS:
                    for target in _loaded_names(node, func, package, module):
                        for name in _lookup_use(target, node, parent):
                            yield scope, name
                elif func in _FILE_LOADERS:
                    yield scope, "file loader " + func
                elif func in _RESOURCE_LOADERS:
                    # A string anchor imports its package even for a data-only read.
                    anchor = _arg(node, 0, "anchor") or _arg(node, 0, "package")
                    if anchor is not None:
                        target = _string(anchor)
                        if target is None:
                            target = {"__package__": package, "__name__": module}.get(
                                getattr(anchor, "id", None), _OPAQUE
                            )
                        yield scope, target
                elif func in {"sys.modules.get", "sys.modules.pop", "sys.modules.setdefault"}:
                    target = _string(_arg(node, 0, "key")) or "dynamic module lookup"
                    for name in _lookup_use(target, node, parent):
                        yield scope, name
                elif func in {"getattr", "builtins.getattr"} and node.args:
                    sources = _members(node.args[0], owners, bindings, class_scopes)
                    member = _string(_arg(node, 1, "name"))
                    if "sft_wick" in sources:
                        yield scope, "sft_wick." + (member or "*")
                    if "sys.modules" in sources:
                        yield scope, _OPAQUE
                    for source in sources:
                        if source in {"importlib", "importlib.util", "importlib.resources",
                                      "importlib_resources", "builtins", "runpy"} and (
                            member is None or f"{source}.{member}" in _LOADERS | _FILE_LOADERS | _RESOURCE_LOADERS
                        ):
                            yield scope, _OPAQUE
        elif isinstance(node, ast.Subscript) and "sys.modules" in _members(node.value, owners, bindings, class_scopes):
            if (isinstance(node.ctx, ast.Store) and isinstance(node.slice, ast.Name)
                    and node.slice.id == "__name__"):
                # Compatibility modules install their already-imported implementation
                # under their own name. The imported module is checked separately.
                continue
            target = (module if isinstance(node.slice, ast.Name) and node.slice.id == "__name__"
                      else _string(node.slice) or "dynamic module lookup")
            for name in _lookup_use(target, node, parent):
                yield scope, name
