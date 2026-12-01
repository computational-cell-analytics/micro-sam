"""Import checks for the installation without the napari annotation tools."""

import re
import sys
import textwrap
import subprocess
from pathlib import Path
from configparser import ConfigParser


GUI_DEPENDENCIES = ("magicgui", "napari", "pyqt6", "superqt")

GUI_PACKAGES = ("magicgui", "napari", "PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "superqt", "vispy")


def _requirement_names(requirements):
    names = set()
    for line in requirements.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\s<>=!~;\[@]", line, maxsplit=1)[0]
        names.add(re.sub(r"[-_.]+", "-", name).lower())
    return names


def test_gui_dependencies_are_optional():
    """The base installation leaves out only the dependencies of the napari annotation tools."""
    config = ConfigParser()
    config.read(Path(__file__).parents[1] / "setup.cfg")
    base = _requirement_names(config["options"]["install_requires"])
    extra = _requirement_names(config["options.extras_require"]["all"])

    assert {"click", "psutil", "python-elf", "rich", "sam2", "torch-em", "trackastra"} <= base
    assert not base & extra
    assert extra == set(GUI_DEPENDENCIES)


def test_modules_import_without_gui_packages():
    """Every module outside of the annotation tools imports when the GUI packages are absent."""
    script = textwrap.dedent(
        f"""
        import pkgutil
        import builtins
        import importlib

        unavailable = {GUI_PACKAGES!r}
        original_import = builtins.__import__

        def headless_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and any(name == package or name.startswith(package + ".") for package in unavailable):
                raise ModuleNotFoundError(name)
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = headless_import
        import micro_sam
        modules = [m.name for m in pkgutil.walk_packages(micro_sam.__path__, "micro_sam.")]
        for module in sorted(m for m in modules if ".sam_annotator" not in m):
            importlib.import_module(module)
        """
    )
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
