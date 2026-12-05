"""
Sanity checks over a directory tree of simulation results, before anything
gets loaded/merged by newDataLoader.py.

Expected layout (one folder per star type, e.g. as produced by fluxOfSystem.py):
    <root>/<starType>/outputs/parameters_GFV<v>.json
    <root>/<starType>/histograms/histogram_GFV<v>.txt

Checked:
    1. "stellarType" (mass, radius, name) is identical across every velocity
       bin within the same star-type folder.
    2. "frameVelocity" is identical across the whole tree (all stars, all bins).
    3. "v_step" is identical across the whole tree.
    4. "distributionVelocity" inside each parameters_GFV<v>.json matches the
       <v> encoded in its own filename.
    5. Histogram bin edges (lower_edge/upper_edge) are identical across every
       histogram_GFV<v>.txt in the whole tree.
    6. Every star folder has the same number of velocity-bin files.
"""

import os
import re
import json
import pandas as pd

GFV_PATTERN = re.compile(r"GFV(-?\d+)")


def _extract_gfv(filename):
    match = GFV_PATTERN.search(filename)
    return int(match.group(1)) if match else None


def _find_files(root, parent_dirname, prefix, suffix):
    files = []
    for dirpath, _, filenames in os.walk(root):
        if os.path.basename(dirpath) != parent_dirname:
            continue
        for name in filenames:
            if name.startswith(prefix) and name.endswith(suffix):
                files.append(os.path.join(dirpath, name))
    return files


def _star_type_of(path):
    # <root>/<starType>/outputs|histograms/<file>
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def check_data_integrity(root):
    """
    Returns {"ok": bool, "errors": [str, ...], "warnings": [str, ...],
             "edges": [0, 20, 40, 60, ...] or None,
             "v_step": value or None,
             "frameVelocity": value or None,
             "files_per_star": int or {star: count, ...},
             "n_edge_pairs": int or {path: count, ...}}.

    "edges", "v_step" and "frameVelocity" are only filled in when ok is True
    -- they are the single tree-wide value the checks above confirmed
    everyone agrees on.
    "files_per_star" is the number of velocity-bin *files* per star: a single shared
    count when ok, or the per-star breakdown when not, so you can see which
    star is off. "n_edge_pairs" is the number of (lower_edge, upper_edge)
    pairs each histogram file has -- i.e. len(edges) - 1 -- same collapsing
    behaviour: a single count when ok, a per-file breakdown when not.
    Only validates -- does not load or merge any data.
    """
    errors = []
    warnings = []

    param_files = _find_files(root, "outputs", "parameters_GFV", ".json")
    hist_files = _find_files(root, "histograms", "histogram_GFV", ".txt")

    if not param_files:
        errors.append(f"No parameters_GFV*.json files found under '{root}'.")
    if not hist_files:
        errors.append(f"No histogram_GFV*.txt files found under '{root}'.")
    if errors:
        return {
            "ok": False, "errors": errors, "warnings": warnings,
            "edges": None, "v_step": None, "frameVelocity": None,
            "files_per_star": {}, "n_edge_pairs": {},
        }

    by_star = {}
    for path in param_files:
        gfv = _extract_gfv(os.path.basename(path))
        if gfv is None:
            warnings.append(f"Could not parse GFV from filename: '{path}'")
            continue
        with open(path, "r", encoding="utf-8") as file_handle:
            params = json.load(file_handle)
        by_star.setdefault(_star_type_of(path), []).append((gfv, path, params))

    # 6. every star has the same number of velocity-bin files
    files_per_star = {star: len(entries) for star, entries in by_star.items()}
    distinct_counts = set(files_per_star.values())
    if len(distinct_counts) > 1:
        errors.append(f"Star folders don't all have the same number of files: {files_per_star}")

    # 1. stellarType consistent within each star folder
    for star, entries in by_star.items():
        _, reference_path, reference_params = entries[0]
        reference_stellar_type = reference_params.get("stellarType")
        for gfv, path, params in entries[1:]:
            stellar_type = params.get("stellarType")
            if stellar_type != reference_stellar_type:
                errors.append(
                    f"[{star}] stellarType mismatch: '{path}' has {stellar_type}, "
                    f"expected {reference_stellar_type} (from '{reference_path}')"
                )

    # 4. distributionVelocity matches the GFV in its own filename
    for star, entries in by_star.items():
        for gfv, path, params in entries:
            distribution_velocity = params.get("distributionVelocity")
            if distribution_velocity is None:
                warnings.append(f"[{star}] '{path}' is missing 'distributionVelocity'")
                continue
            if int(round(float(distribution_velocity))) != gfv:
                errors.append(
                    f"[{star}] filename says GFV{gfv} but distributionVelocity="
                    f"{distribution_velocity} in '{path}'"
                )

    # 2 & 3. frameVelocity and v_step identical across the whole tree
    reference_values_by_key = {}
    for key in ("frameVelocity", "v_step"):
        reference_value = None
        reference_path = None
        for star, entries in by_star.items():
            for gfv, path, params in entries:
                if key not in params:
                    warnings.append(f"[{star}] '{path}' is missing '{key}'")
                    continue
                value = params[key]
                if reference_value is None:
                    reference_value, reference_path = value, path
                elif value != reference_value:
                    errors.append(
                        f"{key} mismatch: '{path}' has {value}, "
                        f"expected {reference_value} (from '{reference_path}')"
                    )
        reference_values_by_key[key] = reference_value

    # 5. histogram bin edges identical across every histogram file
    reference_edges = None
    reference_hist_path = None
    pairs_per_file = {}
    for path in hist_files:
        df = pd.read_csv(path, sep="\t")
        if not {"lower_edge", "upper_edge"}.issubset(df.columns):
            errors.append(f"'{path}' is missing lower_edge/upper_edge columns")
            continue
        edges = tuple(zip(df["lower_edge"].tolist(), df["upper_edge"].tolist()))
        pairs_per_file[path] = len(edges)
        if reference_edges is None:
            reference_edges, reference_hist_path = edges, path
        elif edges != reference_edges:
            errors.append(
                f"Histogram bin-edge mismatch: '{path}' does not match "
                f"'{reference_hist_path}'"
            )

    ok = len(errors) == 0
    if ok:
        # [(0,20), (20,40), (40,60)] -> [0, 20, 40, 60]  (no repeated boundary values)
        edges = [pair[0] for pair in reference_edges] + [reference_edges[-1][1]]
    else:
        edges = None

    return {
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "edges": edges,
        "v_step": reference_values_by_key.get("v_step") if ok else None,
        "frameVelocity": reference_values_by_key.get("frameVelocity") if ok else None,
        "files_per_star": next(iter(distinct_counts)) if ok else files_per_star,
        "n_edge_pairs": len(reference_edges) if ok else pairs_per_file,
    }


if __name__ == "__main__":


    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from evaluation_mode import path_to_data

    result = check_data_integrity(path_to_data)

    if result["warnings"]:
        print(f"{len(result['warnings'])} warning(s):")
        for warning in result["warnings"]:
            print("  ⚠", warning)

    if result["ok"]:
        print("All checks passed.")
        print("edges:", result["edges"])
        print("v_step:", result["v_step"])
        print("frameVelocity:", result["frameVelocity"])
        print("files_per_star:", result["files_per_star"])
        print("n_edge_pairs:", result["n_edge_pairs"])
    else:
        print(f"{len(result['errors'])} error(s):")
        for error in result["errors"]:
            print("  ✗", error)
