"""Start the μSAM2 annotation tool. The desktop icon that the installer creates runs this script."""
import os
import sys
import argparse
import subprocess
import threading
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "uSAM2.log")
LOGO_PATH = os.path.join(ROOT, "logo.png")
# The number of modules that are loaded once the annotator is imported. The splash screen shows the progress with it.
NUM_MODULES = 5900


def prepare_environment():
    """Set the variables that the activation of a conda environment would set."""
    prefix = sys.prefix
    os.environ["CONDA_PREFIX"] = prefix
    # The packages in the user's own python folders can break the installation.
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    if sys.platform == "win32":
        folders = ["", r"Library\mingw-w64\bin", r"Library\usr\bin", r"Library\bin", "Scripts", "bin"]
    else:
        folders = ["bin"]
    paths = [os.path.join(prefix, folder) if folder else prefix for folder in folders]
    os.environ["PATH"] = os.pathsep.join(paths + [os.environ.get("PATH", "")])


def redirect_output():
    """Write all output to the log file. There is no console, and without one 'print' and 'tqdm' fail."""
    log = open(LOG_PATH, "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = sys.stderr = log


class Splash:
    """The splash screen, which runs in its own process and shows the progress of the start."""
    def __init__(self):
        self.step, self.progress = "Starting", 0
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", os.path.join(ROOT, "usam2_splash.py")],
            stdin=subprocess.PIPE, stdout=sys.stdout, stderr=sys.stderr, text=True, encoding="utf-8"
        )
        threading.Thread(target=self.watch_imports, daemon=True).start()

    def send(self):
        """Send the current state. The start goes on without the splash screen if it was closed or failed."""
        progress = max(self.progress, 0.8 * min(len(sys.modules) / NUM_MODULES, 1))
        with self.lock:
            try:
                self.process.stdin.write(f"{progress:.3f} {self.step}\n")
                self.process.stdin.flush()
            except (OSError, ValueError):
                self.closed.set()

    def watch_imports(self):
        """Update the progress while python loads the packages."""
        while not self.closed.wait(0.1):
            self.send()

    def show_step(self, step, progress=0):
        """Show the next step."""
        self.step, self.progress = step, progress
        self.send()

    def close(self):
        """Close the splash screen."""
        self.closed.set()
        with self.lock:
            try:
                self.process.stdin.close()
            except OSError:
                pass


def create_app():
    """Create the Qt application."""
    # On Wayland with an NVIDIA GPU, napari selects X11, which only works before the application is created.
    import napari  # noqa
    from qtpy import QtGui, QtWidgets

    if sys.platform == "win32":
        import ctypes
        # Without an own ID, the taskbar shows the icon of python.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("uSAM2")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["μSAM2"])
    app.setApplicationName("μSAM2")
    # Linux desktops show the logo of the desktop file with this name.
    app.setDesktopFileName("uSAM2")
    app.setWindowIcon(QtGui.QIcon(LOGO_PATH))
    return app


def create_viewer(show=True, splash=None):
    """Open napari with the segmentation annotator.

    Args:
        show: Whether to show the window.
        splash: The splash screen, which shows the current step.

    Returns:
        The napari viewer.
    """
    def show_step(*args):
        if splash is not None:
            splash.show_step(*args)

    show_step("Loading PyTorch")
    import torch  # noqa

    show_step("Loading μSAM2")
    import napari
    from qtpy import QtGui, QtWidgets
    from napari._qt import qt_main_window

    from micro_sam.sam_annotator import Annotator
    from micro_sam.sam_annotator._titles import get_dock_title

    show_step("Opening napari", 0.88)
    # napari sets its own logo for the whole app, which also changes the icon in the Dock and the taskbar.
    qt_main_window._svg_path_to_icon = lambda path: QtGui.QIcon(LOGO_PATH)
    viewer = napari.Viewer(title="μSAM2", show=show)
    if show:
        # The default window has no space for the image. The size applies once the user restores the window.
        window = viewer.window._qt_window
        window.resize(window.screen().availableSize() * 0.75)
        window.showMaximized()
    # A maximized window shrinks if the annotator is added before the window is open.
    QtWidgets.QApplication.processEvents()
    show_step("Opening the annotator", 0.97)
    annotator = Annotator(viewer)
    viewer.window.add_dock_widget(annotator, name=get_dock_title("segmentation"))
    # Qt limits the default width of a scroll area, which cuts off the settings.
    annotator.setMinimumWidth(annotator.widget().sizeHint().width() + annotator.verticalScrollBar().sizeHint().width())
    return viewer


def has_display():
    """Check that Linux can open a window. In a remote session, 'DISPLAY' can be set although there is no display."""
    if os.environ.get("WAYLAND_DISPLAY"):
        return True
    if not os.environ.get("DISPLAY"):
        return False
    import ctypes

    xcb = ctypes.CDLL(os.path.join(sys.prefix, "lib", "libxcb.so.1"))
    xcb.xcb_connect.argtypes, xcb.xcb_connect.restype = [ctypes.c_char_p, ctypes.c_void_p], ctypes.c_void_p
    xcb.xcb_connection_has_error.argtypes = xcb.xcb_disconnect.argtypes = [ctypes.c_void_p]
    connection = xcb.xcb_connect(None, None)
    connected = xcb.xcb_connection_has_error(connection) == 0
    xcb.xcb_disconnect(connection)
    return connected


def check_installation():
    """Open the annotator without showing it and print the device. This also makes the first start faster."""
    import torch

    from micro_sam.util import get_device

    if sys.platform == "linux" and not has_display():
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    create_viewer(show=False)
    # The installer shows only the last line.
    message = f"μSAM2 works. PyTorch {torch.__version__} uses the device '{get_device()}'."
    if torch.version.cuda is not None and not torch.cuda.is_available():
        message += " It cannot use the NVIDIA GPU. Please update the NVIDIA driver and restart the computer."
    print(message, flush=True)
    # Qt can crash when python destroys the hidden window.
    os._exit(0)


def show_error():
    """Show the current exception in a dialog."""
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["μSAM2"])  # noqa
    message = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, "μSAM2", "μSAM2 could not start.")
    message.setInformativeText(f"The details are in the file {LOG_PATH}. Please attach it if you report the problem.")
    message.setDetailedText(traceback.format_exc())
    message.exec()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the installation without opening a window.")
    args = parser.parse_args()

    prepare_environment()
    if args.check:
        check_installation()

    redirect_output()
    splash = Splash()
    try:
        app = create_app()  # noqa
        viewer = create_viewer(splash=splash)  # noqa

        import napari
        from qtpy import QtCore
        # Close the splash screen once the window is drawn.
        QtCore.QTimer.singleShot(0, splash.close)
        napari.run()
    except Exception:
        splash.close()
        traceback.print_exc()
        show_error()
        sys.exit(1)


if __name__ == "__main__":
    main()
