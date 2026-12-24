"""Start the μSAM2 annotation tool. The desktop icon that the installer creates runs this script."""
import os
import sys
import argparse
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "uSAM2.log")
LOGO_PATH = os.path.join(ROOT, "logo.png")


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


def create_app():
    """Create the Qt application and show the splash screen.

    Returns:
        The application and the splash screen.
    """
    from qtpy import QtCore, QtGui, QtWidgets

    if sys.platform == "win32":
        import ctypes
        # Without an own ID, the taskbar shows the icon of python.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("uSAM2")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["μSAM2"])
    app.setApplicationName("μSAM2")
    app.setWindowIcon(QtGui.QIcon(LOGO_PATH))

    canvas = QtGui.QPixmap(420, 330)
    canvas.fill(QtGui.QColor("white"))
    logo = QtGui.QPixmap(LOGO_PATH).scaled(
        360, 240, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
    )
    painter = QtGui.QPainter(canvas)
    painter.drawPixmap((canvas.width() - logo.width()) // 2, 25, logo)
    painter.end()

    splash = QtWidgets.QSplashScreen(canvas)
    splash.show()
    alignment = int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom)
    splash.showMessage("Starting ...\n", alignment, QtGui.QColor("black"))
    app.processEvents()
    return app, splash


def create_viewer(show=True):
    """Open napari with the segmentation annotator.

    Args:
        show: Whether to show the window.

    Returns:
        The napari viewer.
    """
    import napari
    from qtpy import QtGui

    from micro_sam.sam_annotator import Annotator
    from micro_sam.sam_annotator._titles import get_dock_title

    viewer = napari.Viewer(title="μSAM2", show=show)
    viewer.window._qt_window.setWindowIcon(QtGui.QIcon(LOGO_PATH))
    viewer.window.add_dock_widget(Annotator(viewer), name=get_dock_title("segmentation"))
    return viewer


def check_installation():
    """Open the annotator without showing it and print the device. This also makes the first start faster."""
    import torch

    from micro_sam.util import get_device

    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    create_viewer(show=False)
    print(f"μSAM2 works. PyTorch {torch.__version__} uses the device '{get_device()}'.", flush=True)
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
    try:
        app, splash = create_app()
        viewer = create_viewer()
        splash.finish(viewer.window._qt_window)

        import napari
        napari.run()
    except Exception:
        traceback.print_exc()
        show_error()
        sys.exit(1)


if __name__ == "__main__":
    main()
