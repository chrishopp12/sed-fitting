"""
mint_linear_golden.py

Mint the Bit-Level Golden for `fit_spectrum`
---------------------------------------------------------

Prints the `GOLDEN` table for `tests/test_linear_identity.py`, built by that
module's own case functions so the minted numbers and the tested numbers come
from one definition.

Usage:
    python tools/mint_linear_golden.py

Re-mint only when the numeric stack moves, or when a change to the engine has
been justified. Paste the printed table over `GOLDEN` and update
`GOLDEN_STACK`.

Requirements:
    numpy, scipy, pytest (through the test module)
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]


def _load_case_module():
    path = ROOT / "tests" / "test_linear_identity.py"
    spec = importlib.util.spec_from_file_location("linear_identity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    case = _load_case_module()
    print("GOLDEN = {")
    for name in sorted(case.GOLDEN):
        with tempfile.TemporaryDirectory() as directory:
            fit = case.run_case(name, Path(directory))
        print(f'    "{name}": {{')
        for field, value in case.measure(fit).items():
            print(f'        "{field}": {value!r},')
        print("    },")
    print("}")
    print(f'\nGOLDEN_STACK = {{"numpy": "{np.__version__}", '
          f'"scipy": "{scipy.__version__}"}}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
