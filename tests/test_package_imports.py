"""Every public module must be importable without side effects.

The per-module tests only covered ``llm_bench.client``. A package-wide check
catches a probe, print or file write added to the top level of any module,
including ``__main__`` and the monitoring subpackage.
"""

import subprocess
import sys


# Import every module the package ships, in a fresh interpreter, with
# socket.connect patched out so a stray request fails loudly.
CHECK = """
import importlib
import pkgutil
from unittest.mock import patch

import llm_bench

names = sorted(
    info.name
    for info in pkgutil.walk_packages(
        llm_bench.__path__,
        prefix="llm_bench.",
    )
)

with patch("socket.socket.connect") as connect:
    importlib.import_module("llm_bench")
    for name in names:
        importlib.import_module(name)
    connect.assert_not_called()
"""


def test_package_imports_quietly(tmp_path):

    process = subprocess.run(
        [sys.executable, "-B", "-c", CHECK],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert process.returncode == 0, process.stderr

    # No banner, no warning, no traceback
    assert process.stdout == ""

    assert process.stderr == ""

    # Importing must not create files in the working directory
    assert list(tmp_path.iterdir()) == []


def test_module_list_is_not_empty(tmp_path):
    """Guard against the walk silently finding nothing."""

    listing = """
import pkgutil

import llm_bench

print(",".join(sorted(
    info.name
    for info in pkgutil.walk_packages(
        llm_bench.__path__,
        prefix="llm_bench.",
    )
)))
"""

    process = subprocess.run(
        [sys.executable, "-B", "-c", listing],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert process.returncode == 0, process.stderr

    names = process.stdout.strip().split(",")

    # The modules this project is built from
    assert "llm_bench.client" in names

    assert "llm_bench.matrix" in names

    assert "llm_bench.startup" in names

    assert "llm_bench.monitoring.nvidia" in names
