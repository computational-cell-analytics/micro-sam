"""Import checks for the dependency-light inference installation."""

import re
import sys
import textwrap
import subprocess
from pathlib import Path
from configparser import ConfigParser


OPTIONAL_DEPENDENCIES = (
    "bioimageio-core", "h5py", "imagecodecs", "imageio", "joblib", "kornia", "magicgui", "matplotlib", "napari",
    "natsort", "networkx", "pandas", "pyqt6", "python-elf", "scikit-learn", "superqt", "torch-em", "trackastra",
    "xarray",
)

HEADLESS_MODULES = (
    "micro_sam._cli",
    "micro_sam.precompute_state",
    "micro_sam.util",
    "micro_sam.v1.util",
    "micro_sam.v1.prompt_based_segmentation",
    "micro_sam.v2.util",
    "micro_sam.v2.prompt_based_segmentation",
)

UNAVAILABLE_PACKAGES = (
    "bioimageio", "elf", "h5py", "imageio", "kornia", "magicgui", "napari", "natsort", "networkx", "pandas", "PyQt5",
    "PyQt6", "PySide6", "qtpy", "sklearn", "superqt", "torch_em", "trackastra", "xarray",
)


def _requirement_names(requirements):
    names = set()
    for line in requirements.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\s<>=!~;\[@]", line, maxsplit=1)[0]
        names.add(re.sub(r"[-_.]+", "-", name).lower())
    return names


def test_application_dependencies_are_optional():
    """The base installation leaves out the dependencies of the annotation tools, training and tracking."""
    config = ConfigParser()
    config.read(Path(__file__).parents[1] / "setup.cfg")
    base = _requirement_names(config["options"]["install_requires"])
    extra = _requirement_names(config["options.extras_require"]["all"])

    # Used by the CLI, including 'micro_sam info'.
    assert {"click", "psutil", "rich"} <= base
    assert not base & set(OPTIONAL_DEPENDENCIES)
    assert set(OPTIONAL_DEPENDENCIES) <= extra


def test_inference_imports_without_optional_packages():
    """The CLI and the prompt-based inference modules import when the optional packages are absent."""
    script = textwrap.dedent(
        f"""
        import builtins
        import importlib

        unavailable = {UNAVAILABLE_PACKAGES!r}
        original_import = builtins.__import__

        def headless_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and any(name == package or name.startswith(package + ".") for package in unavailable):
                raise ModuleNotFoundError(name)
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = headless_import
        for module in {HEADLESS_MODULES!r}:
            importlib.import_module(module)
        """
    )
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
