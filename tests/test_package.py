import subprocess
import sys

import fa

_CHECK_NO_TORCH = """
import importlib, pkgutil, sys
import fa
for module in pkgutil.walk_packages(fa.__path__, prefix="fa."):
    importlib.import_module(module.name)
leaked = sorted({"torch", "sentence_transformers"} & set(sys.modules))
assert not leaked, f"runtime package imports {leaked}"
"""


def test_version() -> None:
    assert fa.__version__ == "0.1.0"


def test_runtime_package_does_not_import_torch() -> None:
    """src/fa must be importable without torch (the Docker image has none).

    Runs in a fresh interpreter so that other tests importing torch cannot hide a leak.
    """
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_NO_TORCH], capture_output=True, text=True, encoding="utf-8"
    )
    assert result.returncode == 0, result.stderr
