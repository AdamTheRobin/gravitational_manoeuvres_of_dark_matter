"""Run all tests, each in its own Python process.

    python tests/run_tests.py            # everything (a few minutes)
    python tests/run_tests.py --quick    # skip the Dask cluster run and the Yoshida simulation

Every check prints PASS or FAIL; the script exits with code 1 if anything failed.
Nothing is written into the repository: all outputs go to temporary directories.
"""
import os
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

TESTS = [
    ("Tools: sampling of the incoming flux", ["test_tools.py"]),
    ("Ksolver (kepler_dask)", ["test_solver.py", "kepler_dask"]),
    ("Ksolver (kepler)", ["test_solver.py", "kepler"]),
    ("step: Yoshida integrator", ["test_step.py"]),
    ("kepler: single-process runs", ["test_kepler.py"]),
    ("kepler_dask: chunks and Dask run", ["test_kepler_dask.py"]),
    ("galactic_scale: evaluation and export", ["test_galactic.py"]),
]


def main():
    quick = "--quick" in sys.argv
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if quick:
        env["GM_SKIP_DASK"] = "1"
    failed = []
    for title, cmd in TESTS:
        if quick and cmd[0] == "test_step.py":
            print(f"\n=== {title}: skipped (--quick)")
            continue
        print(f"\n=== {title}", flush=True)
        start = time.time()
        res = subprocess.run([sys.executable] + cmd, cwd=HERE, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        # show the check lines; hide progress bars and solver chatter
        lines = res.stdout.replace("\r", "\n").splitlines()
        shown = [l for l in lines if l.startswith(("  PASS", "  FAIL", "  SKIP", "  ...", "  ->", "        note", "  ("))]
        print("\n".join(shown))
        if res.returncode != 0:
            failed.append(title)
            if not any(l.startswith("  FAIL") for l in shown):   # crashed: show the traceback
                print(res.stdout[-2000:])
                print(res.stderr[-4000:])
        print(f"  ({time.time() - start:.0f} s)")

    print("\n" + "=" * 60)
    if failed:
        print("FAILED: " + "; ".join(failed))
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
