"""
Decorator that caches a function call to a pickle file: stores the function's
name, source code, call parameters and output. Independent of pickle_nested_write.py.
"""

import functools
import inspect
import os
import pickle

# Anchored to galactic_scale/ (function_caching/ -> galactic_scale/), not to the current
# working directory, so every entry point reads and writes the same cache file.
DEFAULT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "shared_cache.pkl",
)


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


def cache_function(file_path: str = DEFAULT_FILE, name: str = None):
    """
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
            source_code = inspect.getsource(function)
            bound_arguments = signature.bind(*args, **kwargs)
            bound_arguments.apply_defaults()
            parameters = dict(bound_arguments.arguments)

            cache_data = _load(file_path)
            function_record = cache_data.get(function_name)

            if function_record is None or function_record["source_code"] != source_code:
                history = []
                if function_record is not None and keep_older:
                    history = function_record.get("history", [])
                    history.append({
                        "source_code": function_record["source_code"],
                        "runs": function_record["runs"],
                    })
                function_record = {"source_code": source_code, "runs": [], "history": history}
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
