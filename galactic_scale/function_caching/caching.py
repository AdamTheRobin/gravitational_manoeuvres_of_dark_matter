"""
Decorator that caches a function call to a pickle file: stores the function's
name, source code, call parameters and output. Independent of pickle_nested_write.py.
"""

import builtins
import functools
import hashlib
import inspect
import os
import pickle
import types

# Anchored to galactic_scale/ (function_caching/ -> galactic_scale/), not to the current
# working directory, so every entry point reads and writes the same cache file.
DEFAULT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "shared_cache.pkl",
)


# Only code living under this directory is fingerprinted (not numpy, stdlib, ...).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SIMPLE_TYPES = (int, float, complex, str, bytes, bool, type(None))


def _is_project_file(path) -> bool:
    return bool(path) and os.path.abspath(path).startswith(PROJECT_ROOT + os.sep)


def _is_simple(value) -> bool:
    if isinstance(value, _SIMPLE_TYPES):
        return True
    return isinstance(value, (tuple, list)) and len(value) < 100 and all(_is_simple(v) for v in value)


def _code_names(code) -> set:
    """All global/attribute names used by a code object, including nested lambdas/comprehensions."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _code_names(const)
    return names


def _collect_dependencies(function, parts: dict, seen: set) -> None:
    """
    Collect source of `function` and, transitively, of every project function it references
    (via globals, module attributes, closures, dicts of functions), plus simple global constants.
    Results go to `parts` as {label: text}.
    """
    function = inspect.unwrap(function)
    if id(function) in seen:
        return
    seen.add(id(function))
    if not _is_project_file(inspect.getsourcefile(function)):
        return
    try:
        parts[f"{function.__module__}.{function.__qualname__}"] = inspect.getsource(function)
    except (OSError, TypeError):
        return
    if not isinstance(function, types.FunctionType):
        return

    names = _code_names(function.__code__)
    scope = dict(function.__globals__)
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        try:
            scope[name] = cell.cell_contents
        except ValueError:
            pass
    for default in (function.__defaults__ or ()):
        _collect_value("<default>", default, names, parts, seen)
    for name in names:
        if name in scope and not hasattr(builtins, name):
            _collect_value(f"{function.__module__}:{name}", scope[name], names, parts, seen)


def _collect_value(label, value, names, parts, seen) -> None:
    if isinstance(value, (types.FunctionType, types.MethodType, type)):
        _collect_dependencies(value, parts, seen)
    elif _is_simple(value):
        parts[label] = repr(value)
    elif isinstance(value, types.ModuleType):
        if id(value) in seen or not _is_project_file(getattr(value, "__file__", None)):
            return
        seen.add(id(value))
        for attribute in names:
            if hasattr(value, attribute):
                _collect_value(f"{value.__name__}.{attribute}", getattr(value, attribute), names, parts, seen)
    elif isinstance(value, dict) and len(value) < 100:
        if id(value) in seen:
            return
        seen.add(id(value))
        for key, item in value.items():
            _collect_value(f"{label}[{key!r}]", item, names, parts, seen)


def compute_fingerprint(function) -> str:
    """Hash of the function's source and of everything project-local it calls."""
    parts = {}
    _collect_dependencies(function, parts, set())
    digest = hashlib.sha256()
    for label in sorted(parts):
        digest.update(label.encode())
        digest.update(parts[label].encode())
    return digest.hexdigest()


def _load(file_path: str) -> dict:
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "rb") as file_handle:
        cache_data = pickle.load(file_handle)
    if not isinstance(cache_data, dict):
        raise TypeError(f"File {file_path} does not contain a dict.")
    return cache_data


def _save(file_path: str, cache_data: dict) -> None:
    with open(file_path, "wb") as file_handle:
        pickle.dump(cache_data, file_handle)


def cache_function(file_path: str = DEFAULT_FILE, name: str = None, enabled=True):
    """
    `enabled`: bool, or a zero-argument callable evaluated on every call (e.g.
    `lambda: evaluation_mode.CACHE["evolve_stellars"]`). When falsy the decorator is bypassed:
    the function is called directly and the cache file is neither read nor written.

    "Source code" below means the function's own source AND the source of every project function
    it calls (transitively), plus the values of simple global constants it uses.

    Behavior when the decorated function is called:
      - same source code + same parameters -> returns the stored output, function is not called
      - same source code + new parameters   -> function is called, output stored as a new run
      - source code changed                 -> all existing runs are discarded and it starts fresh
                                                (with keep_older=True, they are archived instead)

    Call-time switches (intercepted by the decorator, never passed to the function):
      - keep_older=True:    on a source-code change, archive old runs into history instead of discarding
      - repeat_output=True: call the function again even if an output already exists for these
                             parameters; the new output is appended alongside the old ones
      - was_repeated=True:  do not call the function (if a run already exists); return the list of
                             all stored outputs for the current source code + given parameters
    """
    def decorator(function):
        function_name = name or function.__qualname__
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapper(*args, keep_older=False, repeat_output=False, was_repeated=False, **kwargs):
            if not (enabled() if callable(enabled) else enabled):
                return function(*args, **kwargs)

            source_code = inspect.getsource(function)
            fingerprint = compute_fingerprint(function)
            bound_arguments = signature.bind(*args, **kwargs)
            bound_arguments.apply_defaults()
            parameters = dict(bound_arguments.arguments)

            cache_data = _load(file_path)
            function_record = cache_data.get(function_name)

            if function_record is None or function_record.get("fingerprint") != fingerprint:
                history = []
                if function_record is not None and keep_older:
                    history = function_record.get("history", [])
                    history.append({
                        "source_code": function_record["source_code"],
                        "runs": function_record["runs"],
                    })
                function_record = {"source_code": source_code, "fingerprint": fingerprint,
                                   "runs": [], "history": history}
                cache_data[function_name] = function_record

            matching_run = next(
                (run for run in function_record["runs"] if run["parameters"] == parameters),
                None,
            )

            if matching_run is None:
                matching_run = {"parameters": parameters, "outputs": [function(*args, **kwargs)]}
                function_record["runs"].append(matching_run)
                _save(file_path, cache_data)
            elif repeat_output:
                matching_run["outputs"].append(function(*args, **kwargs))
                _save(file_path, cache_data)

            return matching_run["outputs"] if was_repeated else matching_run["outputs"][-1]

        return wrapper

    return decorator
