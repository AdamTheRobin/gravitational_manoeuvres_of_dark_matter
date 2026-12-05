"""Small helpers shared by the test scripts (no external test framework needed)."""
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_results = {"passed": 0, "failed": 0}


def use_package(name):
    """Put one solver folder (step, kepler, kepler_dask, galactic_scale) and Tools/ on sys.path."""
    for path in (os.path.join(REPO_ROOT, 'Tools'), REPO_ROOT, os.path.join(REPO_ROOT, name)):
        if path not in sys.path:
            sys.path.insert(0, path)


def temp_dir(prefix):
    return tempfile.mkdtemp(prefix=f"gm_test_{prefix}_")


def check(name, condition, detail=""):
    """Record one check; never raises, so that all checks of a script are reported."""
    if condition:
        _results["passed"] += 1
        print(f"  PASS  {name}")
    else:
        _results["failed"] += 1
        print(f"  FAIL  {name}  {detail}")


def finish():
    """Print the summary and exit with a non-zero code if any check failed."""
    print(f"  -> {_results['passed']} passed, {_results['failed']} failed")
    sys.exit(1 if _results["failed"] else 0)
