"""Run every test script in this directory with the current interpreter.

    python tests/run_all.py

A test whose prerequisites are missing is reported as SKIP instead of failing,
so a fresh clone and CI stay green. `test_backend_hooks.py` only needs torch,
which ComfyUI ships and CI installs as the CPU build.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def needs_torch() -> str | None:
    if importlib.util.find_spec("torch") is None:
        return "torch is not importable"
    return None


NEEDS = {
    "test_backend_hooks.py": needs_torch,
    "test_runtime_fixes.py": needs_torch,
}


def main() -> int:
    failed = []
    for path in sorted(HERE.glob("test_*.py")):
        reason = NEEDS.get(path.name, lambda: None)()
        if reason:
            print(f"[SKIP] {path.name}: {reason}")
            continue
        print(f"[RUN ] {path.name}")
        if subprocess.run([sys.executable, str(path)]).returncode != 0:
            failed.append(path.name)
    if failed:
        print("\nFAILED: " + ", ".join(failed))
        return 1
    print("\nall test scripts passed or skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
