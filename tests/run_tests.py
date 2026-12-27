#!/usr/bin/env python3
"""Run every test in this directory, with or without pytest installed.

    python tests/run_tests.py            # all of them
    python tests/run_tests.py prompts    # only test_prompts.py

pytest finds and runs these files too (`pytest tests/`); this runner exists so that a fresh clone can be
checked with nothing but the runtime dependencies.
"""
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def main(argv):
    want = argv[1:]
    files = sorted(HERE.glob("test_*.py"))
    if want:
        files = [f for f in files if any(w in f.stem for w in want)]
    if not files:
        print(f"no test files match {want}")
        return 1
    failed, passed, skipped = [], 0, []
    for f in files:
        mod = __import__(f.stem)
        names = [n for n in dir(mod) if n.startswith("test_")]
        print(f"\n{f.name}  ({len(names)} tests)")
        for n in names:
            try:
                getattr(mod, n)()
                print(f"  ok    {n}")
                passed += 1
            except Exception as e:                                  # noqa: BLE001
                # by name, not by class: run as a script this module is imported twice (once as
                # __main__, once as run_tests), so the two _Skip classes are not the same object
                if e.__class__.__name__ in ("Skipped", "_Skip"):
                    print(f"  skip  {n}: {e}")
                    skipped.append(f"{f.stem}.{n}")
                    continue
                print(f"  FAIL  {n}: {e.__class__.__name__}: {e}")
                traceback.print_exc()
                failed.append(f"{f.stem}.{n}")
    print(f"\n{passed} passed, {len(failed)} failed, {len(skipped)} skipped")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


class _Skip(Exception):
    """Raise this from a test that cannot run here (a missing optional dependency, no GPU)."""


def skip(reason):
    """Skip the current test. Uses pytest's own mechanism when running under pytest."""
    try:
        import pytest
        pytest.skip(reason, allow_module_level=False)
    except ImportError:
        raise _Skip(reason) from None


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
