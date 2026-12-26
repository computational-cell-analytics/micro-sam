"""Build the uSAM2 installers.

The installers are small. They contain micro_sam from this checkout and download all other packages in the versions
of 'pixi.lock'. The Windows installer has to be built on Windows and the macOS installer on macOS.
"""
import os
import sys
import shutil
import zipfile
import tarfile
import argparse
import tempfile
import subprocess
from glob import glob

import yaml

INSTALLER_ROOT = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_ROOT = os.path.dirname(INSTALLER_ROOT)
LOGO_ROOT = os.path.join(REPOSITORY_ROOT, "doc", "logo", "v2")
CSC_PATH = r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

PIXI_URL = "https://github.com/prefix-dev/pixi/releases/download/v0.87.0"
PIXI_FILES = {
    "win-64": (
        "pixi-x86_64-pc-windows-msvc.zip", "1228849939ff63824c5747942f3b18afa6d8daca3803eab22e34f7e9a0587420"
    ),
    "linux-64": (
        "pixi-x86_64-unknown-linux-musl.tar.gz", "8b101f60fcd7a3792e5788f92477f9e5d77ab7aa57f30ab25e244fbf7bac6aa7"
    ),
    "linux-aarch64": (
        "pixi-aarch64-unknown-linux-musl.tar.gz", "d30d089b12d00802d01cb5c87a5a74b2259feee045b4fef75956249910c08f34"
    ),
    "osx-64": (
        "pixi-x86_64-apple-darwin.tar.gz", "e1c337222f6f89d53a49ac68c06588c399e83480369689393cf5209f857b1672"
    ),
    "osx-arm64": (
        "pixi-aarch64-apple-darwin.tar.gz", "7883851c1e442d13745b3a1c83c18a760869e55519e6e85177c359faf48d29f1"
    ),
}

# Qt needs the OpenGL libraries, and the installer needs the other packages.
DEB_CONTROL = """Package: usam2-installer
Version: {version}
Architecture: all
Maintainer: Anwai Archit <https://github.com/computational-cell-analytics/micro-sam>
Depends: bash, ca-certificates, curl, procps, libegl1, libgl1, libopengl0
Section: science
Priority: optional
Homepage: https://github.com/computational-cell-analytics/micro-sam
Description: Installer for uSAM2, Segment Anything for Microscopy
 Open 'Install uSAM2' in the applications to download and install uSAM2.
"""


def build_wheel(output_folder):
    """Build the micro_sam wheel from a copy of the sources, so that old files in 'build' do not end up in it."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("setup.cfg", "pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
            shutil.copy(os.path.join(REPOSITORY_ROOT, name), tmp)
        shutil.copytree(
            os.path.join(REPOSITORY_ROOT, "micro_sam"), os.path.join(tmp, "micro_sam"),
            ignore=shutil.ignore_patterns("__pycache__")
        )
        subprocess.check_call([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", output_folder, tmp])
    return os.path.basename(glob(os.path.join(output_folder, "micro_sam-*.whl"))[0])


def write_settings(folder, wheel):
    """Write the settings that the installers read: the files to download and the size of all packages."""
    settings = {"version": wheel.split("-")[1], "wheel": wheel}
    for platform, (name, sha256) in PIXI_FILES.items():
        settings[f"pixi_url_{platform}"] = f"{PIXI_URL}/{name}"
        settings[f"pixi_sha256_{platform}"] = sha256
    with open(os.path.join(folder, "settings.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{key}={value}\n" for key, value in settings.items())

    with open(os.path.join(INSTALLER_ROOT, "pixi.lock"), encoding="utf-8") as f:
        lock = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    sizes = {package["conda"]: package["size"] for package in lock["packages"]}
    with open(os.path.join(folder, "packages.txt"), "w", encoding="utf-8", newline="\n") as f:
        for environment, content in lock["environments"].items():
            for name, packages in content["packages"].items():
                platform = name.rsplit("-", 1)[0]
                for url in (package["conda"] for package in packages):
                    package = url.rsplit("/", 1)[1].removesuffix(".conda").removesuffix(".tar.bz2")
                    f.write(f"{environment}_{platform} {package} {sizes[url]}\n")


def create_square_logo(output_path):
    """Pad the logo to a square, which the icon of the macOS app needs."""
    from PIL import Image

    logo = Image.open(os.path.join(LOGO_ROOT, "logo.png")).convert("RGBA")
    size = max(logo.size)
    square = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    square.paste(logo, ((size - logo.width) // 2, (size - logo.height) // 2))
    square.save(output_path)


def create_payload(folder):
    """Collect all files that the installers contain and return the version of micro_sam."""
    wheel = build_wheel(folder)
    for name in ("pixi.toml", "pixi.lock", "usam2_launcher.py", "usam2_splash.py", "hippo.json"):
        shutil.copy(os.path.join(INSTALLER_ROOT, name), folder)
    for name in ("logo.ico", "logo.png"):
        shutil.copy(os.path.join(LOGO_ROOT, name), folder)
    create_square_logo(os.path.join(folder, "logo_square.png"))
    write_settings(folder, wheel)
    return wheel.split("-")[1]


def build_windows(payload, output_folder):
    """Compile the Windows installer, with the payload as embedded resource."""
    output_path = os.path.join(output_folder, "uSAM2-Windows.exe")
    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "payload.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as f:
            for name in sorted(os.listdir(payload)):
                if name != "logo_square.png":
                    f.write(os.path.join(payload, name), name)
        references = ["System.IO.Compression.dll", "System.IO.Compression.FileSystem.dll"]
        subprocess.check_call([
            CSC_PATH, "/nologo", "/optimize", "/codepage:65001", "/target:winexe", "/platform:x64",
            f"/out:{output_path}",
            f"/win32icon:{os.path.join(payload, 'logo.ico')}", f"/resource:{archive},payload.zip",
            f"/resource:{os.path.join(payload, 'logo.png')},logo.png",
            *[f"/reference:{reference}" for reference in references],
            os.path.join(INSTALLER_ROOT, "windows", "Setup.cs"),
        ])
    return output_path


def build_unix(payload, output_path):
    """Write the installer script with the payload appended."""
    with open(os.path.join(INSTALLER_ROOT, "unix", "install.sh"), "rb") as f:
        script = f.read().replace(b"\r\n", b"\n")
    with open(output_path, "wb") as f:
        f.write(script)
        with tarfile.open(fileobj=f, mode="w:gz") as archive:
            for name in sorted(os.listdir(payload)):
                if name != "logo.ico":
                    archive.add(os.path.join(payload, name), name)
    os.chmod(output_path, 0o755)
    return output_path


def build_deb(installer, version, output_folder):
    """Build a package for Ubuntu and Debian, so that users do not have to type a command.

    It adds the entry 'Install μSAM2' to the applications, which runs the installer script in a terminal.
    """
    output_path = os.path.join(output_folder, "uSAM2-Ubuntu.deb")
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "root")
        for folder in ("DEBIAN", "usr/share/usam2", "usr/share/applications"):
            os.makedirs(os.path.join(root, folder))
        shutil.copy(installer, os.path.join(root, "usr/share/usam2"))
        shutil.copy(os.path.join(LOGO_ROOT, "logo.png"), os.path.join(root, "usr/share/usam2"))
        shutil.copy(
            os.path.join(INSTALLER_ROOT, "unix", "install-usam2.desktop"), os.path.join(root, "usr/share/applications")
        )
        with open(os.path.join(root, "DEBIAN", "control"), "w", encoding="utf-8") as f:
            f.write(DEB_CONTROL.format(version=version))
        subprocess.check_call(["dpkg-deb", "--build", "--root-owner-group", root, output_path])
    return output_path


def build_macos(payload, output_folder):
    """Build a disk image with the installer, since a downloaded script is not executable."""
    output_path = os.path.join(output_folder, "uSAM2-macOS.dmg")
    with tempfile.TemporaryDirectory() as tmp:
        build_unix(payload, os.path.join(tmp, "Install μSAM2.command"))
        subprocess.check_call([
            "hdiutil", "create", "-quiet", "-ov", "-volname", "uSAM2", "-srcfolder", tmp, "-format", "UDZO", output_path
        ])
    return output_path


def main():
    default_system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["windows", "linux", "macos"], default=default_system)
    parser.add_argument("-o", "--output", default=os.path.join(REPOSITORY_ROOT, "dist"), help="The output folder.")
    args = parser.parse_args()

    output_folder = os.path.abspath(args.output)
    os.makedirs(output_folder, exist_ok=True)
    with tempfile.TemporaryDirectory() as payload:
        version = create_payload(payload)
        if args.system == "windows":
            output_path = build_windows(payload, output_folder)
        elif args.system == "linux":
            output_path = build_unix(payload, os.path.join(output_folder, "uSAM2-Linux.sh"))
            if shutil.which("dpkg-deb"):
                build_deb(output_path, version, output_folder)
        else:
            output_path = build_macos(payload, output_folder)
    print(f"{output_path}: {os.path.getsize(output_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
