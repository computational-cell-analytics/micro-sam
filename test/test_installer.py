import os
import re
import sys
import tomllib
import importlib.util

import yaml
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_manifest():
    with open(os.path.join(ROOT, "deployment", "pixi.toml"), "rb") as f:
        return tomllib.load(f)


def test_installer_dependencies_match_environment():
    with open(os.path.join(ROOT, "environment.yaml")) as f:
        environment = yaml.safe_load(f)["dependencies"]
    expected = {}
    for spec in environment:
        if isinstance(spec, str):
            name, _, version = spec.partition(" ")
            expected[name] = version or "*"

    dependencies = _load_manifest()["dependencies"]
    dependencies.pop("python")
    assert dependencies == expected


def test_installer_lock_covers_all_platforms():
    with open(os.path.join(ROOT, "deployment", "pixi.lock"), encoding="utf-8") as f:
        lock = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    features = _load_manifest()["feature"]
    for environment, feature in (("default", "cpu"), ("gpu", "gpu")):
        packages = lock["environments"][environment]["packages"]
        assert set(packages) == set(features[feature]["platforms"])
        for platform, urls in packages.items():
            torch = [url["conda"] for url in urls if re.search(r"/pytorch-\d", url["conda"])]
            assert len(torch) == 1 and (("cuda" in torch[0]) == (feature == "gpu")), platform


@pytest.mark.skipif(
    not os.path.exists(os.path.join(sys.prefix, "lib", "libxcb.so.1")), reason="Needs the libxcb of conda."
)
def test_launcher_detects_an_unreachable_display(monkeypatch):
    spec = importlib.util.spec_from_file_location("launcher", os.path.join(ROOT, "deployment", "usam2_launcher.py"))
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    assert not launcher.has_display()
    monkeypatch.setenv("DISPLAY", ":54321")
    assert not launcher.has_display()
