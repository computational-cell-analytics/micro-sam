"""Shared navigation harness for the batch annotator.

Hosts any per-task annotator (segmentation, tracking, classification) and drives
the navigation, the skip-already-done check and per-item loading/saving
through a small task-adapter interface (`BatchAnnotatorTask`). The harness is
task-agnostic; everything task-specific lives in the concrete adapter.
"""

import os
import re
from typing import Any, Tuple
from dataclasses import dataclass

import numpy as np
import imageio.v3 as imageio

import napari
from napari.utils.notifications import show_info, show_warning

from magicgui.widgets import Container, PushButton, Label

from qtpy import QtWidgets
from qtpy.QtCore import QEvent, QEventLoop, QObject, Qt, QTimer

from . import _widgets as widgets
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from .util import _add_image_layer
from ._titles import get_dock_title
from .._io import get_input_name
from ..util import _progress_bar, handle_pbar, load_image_data, prepare_annotation_image, read_cached_tiling


@dataclass(frozen=True)
class BatchLayer:
    """A napari image layer as an entry of a batch.

    The name is fixed, so the names of the result files do not change if the user renames the layer.
    """
    name: str
    data: Any
    scale: Tuple[float, ...]

    @classmethod
    def from_layer(cls, layer):
        """Create the batch entry for an image layer. The name of the entry is a valid file name."""
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", layer.name)
        return cls(name=name, data=layer.data[0] if layer.multiscale else layer.data, scale=tuple(layer.scale))


def get_entry_name(entry):
    """Return the layer name or the file name without extension. The names of the result files contain it."""
    if isinstance(entry, BatchLayer):
        return entry.name
    return get_input_name(entry)


def load_batch_image(entry, ndim=None, key=None):
    """Load one batch image and prepare it in the same way as the annotator does.

    Singleton axes are squeezed and a channel axis is mapped to a trailing RGB axis, with
    `micro_sam.util.prepare_annotation_image`, so all batch tools treat an image in the same way.

    Args:
        entry: The image as an array, the path to its file, or a `BatchLayer`.
        ndim: The spatial dimensionality (2 or 3), or None to derive it from the image.
        key: The key for loading the image from a file, see `micro_sam.util.load_image_data`.

    Returns:
        The prepared image and its spatial dimensionality.
    """
    if isinstance(entry, BatchLayer):
        image = np.asarray(entry.data)  # This also loads lazy data, such as a dask array.
    else:
        image = entry if isinstance(entry, np.ndarray) else load_image_data(entry, key=key)
    image, ndim, _ = prepare_annotation_image(image, ndim=ndim)
    return image, ndim


def write_label_image(path, labels):
    """Save a label image as a tif file with one page per slice or frame.

    Without the explicit photometric tag, tifffile stores a stack with three or four slices as one RGB image.

    Args:
        path: The path of the tif file.
        labels: The label image.
    """
    imageio.imwrite(path, labels, compression="zlib", photometric="minisblack")


def _hide_embedding_widget(annotator):
    """Hide the docked annotator's embedding section during a batch session.

    The launcher's advanced settings are the single source of truth for the model / tiling / device /
    embedding-path / ndim, and the harness computes embeddings itself in 'start'/'advance', so the
    annotator's embedding panel (and its 'Compute Embeddings' button) is redundant here. The widget
    object is kept alive (just hidden) because '_sync_embedding_widget' and the classifier spec read
    from it. Standalone (non-batch) annotators never call this, so their panel stays visible.
    """
    ew = getattr(annotator, "_embedding_widget", None)
    if ew is None:
        return
    # Each annotator wraps its widgets in a QGroupBox. Hide that wrapper so the whole section (frame
    # included) disappears rather than leaving an empty box.
    frame = ew
    while frame is not None and not isinstance(frame, QtWidgets.QGroupBox):
        frame = frame.parentWidget()
    (frame or ew).hide()


def _embed_navigation(viewer, annotator, nav_container):
    """Add the navigation controls as a 'Batch Navigation' section inside the docked annotator.

    Falls back to a standalone dock widget if the annotator has no embeddable inner layout.
    """
    inner = getattr(annotator, "_annotator_widget", None)
    if inner is None or inner.layout() is None:
        viewer.window.add_dock_widget(nav_container, name=get_dock_title("batch_navigation"))
        return
    group = QtWidgets.QGroupBox("Batch Navigation")
    group_layout = QtWidgets.QVBoxLayout()
    # Add a top margin so the group title is not cramped against the navigation buttons.
    group_layout.setContentsMargins(8, 14, 8, 8)
    group_layout.addWidget(nav_container.native)
    group.setLayout(group_layout)
    group.setProperty("micro_sam_keep_margins", True)
    # Pin to the top of the annotator panel so it stays visible (the task annotators are tall and
    # the navigation would otherwise sit below the fold at the bottom of the scroll area).
    inner.layout().insertWidget(0, group)


class _CloseFilter(QObject):
    """Call `callback` when the watched window receives a close event, before napari tears it down."""

    def __init__(self, callback, parent):
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Close:
            self._callback()
        return False


def _maximize_dock_vertically(annotator):
    """Expand the docked annotator to fill the available vertical space when it opens.

    napari sizes a freshly docked widget to its (small) size hint, leaving it shrunk; this makes the
    annotator claim the full window height instead. Best-effort and guarded, so it is a no-op in
    headless / test runs where the main window is not shown.
    """
    size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
    annotator.setSizePolicy(size_policy.Preferred, size_policy.Expanding)

    # Walk up to the QDockWidget that hosts the annotator.
    dock = annotator
    while dock is not None and not isinstance(dock, QtWidgets.QDockWidget):
        dock = dock.parentWidget()
    if dock is None:
        return

    # Resolve the main window through public Qt APIs.
    main_window = dock.parentWidget()
    while main_window is not None and not isinstance(main_window, QtWidgets.QMainWindow):
        main_window = main_window.parentWidget()
    if main_window is None:
        return

    def _resize():
        try:
            main_window.resizeDocks([dock], [main_window.height()], Qt.Vertical)
        except RuntimeError:
            pass

    # Defer until the window is shown, otherwise the initial dock layout overrides the resize.
    QTimer.singleShot(0, _resize)


class BatchAnnotatorTask:
    """Adapter encoding the task-specific parts of a batch annotation session.

    The harness owns navigation, the skip-already-done check and the end-of-batch dialog.
    The adapter owns precomputing the model and embeddings, loading an item into the viewer,
    deciding whether there is content worth saving, and saving the per-item result. Concrete
    tasks: segmentation, tracking, object/pixel classification.
    """

    #: Folder where per-item results are written. Set by the harness before the session starts.
    output_folder = None

    #: Whether the batch inputs are arrays (True) or file paths and layers (False). The harness sets this.
    have_inputs_as_arrays = False

    #: Whether the task supports going back to the previous item.
    supports_previous = False

    #: The spatial dimensionality (2 or 3) that every item is loaded with.
    ndim = None

    #: The napari layer that shows the image of the current item.
    image_layer = None

    def _add_image_layer(self, viewer, image):
        """Add the image layer of the batch. The viewer can already contain other image layers."""
        self.image_layer = _add_image_layer(viewer, image, rgb=image.ndim > self.ndim)

    def _set_image_scale(self, entry):
        """Set the scale of the current image. Only an image layer has a scale other than one."""
        ndim = self.image_layer.ndim
        scale = entry.scale if isinstance(entry, BatchLayer) else (1.0,) * ndim
        if len(scale) != ndim:  # The batch image does not have the singleton axes of the layer.
            scale = tuple(value for value, size in zip(scale, entry.data.shape) if size > 1)
        if len(scale) != ndim:
            scale = (1.0,) * ndim
        self.image_layer.scale = scale
        AnnotatorState().image_scale = scale

    def result_filename(self, entry, index: int) -> str:
        """Return the filename (relative to `output_folder`) of this item's saved result.

        Used to skip items that are already done. `entry` is the raw batch entry
        (an array or a file path), `index` its position in the batch.
        """
        raise NotImplementedError

    def precompute(self, images):
        """Prepare the shared model and per-item embeddings.

        Returns a list with one embedding path (or None) per image, aligned to `images`.
        """
        raise NotImplementedError

    def start(self, viewer, entry, image, embedding_path, index: int):
        """Initialize the predictor/state for the first item, dock the annotator and return it."""
        raise NotImplementedError

    def prepare(self, image, embedding_path, pbar_init=None, pbar_update=None):
        """Compute the embeddings of a subsequent item.

        This function runs in the thread of a background job. Thus it must not use Qt widgets or napari layers.

        Args:
            image: The image of the item.
            embedding_path: The embedding path of the item, or None.
            pbar_init: The optional function that starts a stage of the progress bar.
            pbar_update: The optional function that advances the progress bar.

        Returns:
            The result that `advance` gets.
        """
        raise NotImplementedError

    def advance(self, viewer, annotator, entry, image, index: int, prepared):
        """Load a subsequent item into the existing viewer and annotator, after `prepare` computed its embeddings."""
        raise NotImplementedError

    def has_unsaved_content(self, viewer) -> bool:
        """Whether the user produced anything worth saving for the current item."""
        raise NotImplementedError

    def save_item(self, viewer, entry, index: int) -> None:
        """Persist the current item's result into `output_folder`."""
        raise NotImplementedError

    def on_leave_item(self, viewer, entry, index: int) -> None:
        """Hook called when navigating away from an item (e.g. classifier feature/RF accumulation)."""

    def on_close(self, viewer, entry, index: int) -> None:
        """Hook called when the viewer is closed while showing an item."""

    #: Message shown when the user advances without producing anything for the current item.
    empty_item_message = "Nothing is annotated yet. Do you wish to continue to the next image?"

    def nav_extra_widgets(self):
        """Extra magicgui widgets to place next to the Next button in the Batch Navigation container.

        Task-specific (e.g. the classifiers' 'Forward Classifier State' checkbox); none by default.
        """
        return []


def _close_check(viewer):
    """Create a function that stops the computation in the main thread after the user closed napari.

    Args:
        viewer: The napari viewer, or None.

    Returns:
        The function. It raises `JobCancelled` if the window was open before and is closed now.
    """
    # A plugin widget gets a PublicOnlyProxy viewer, which warns on each private attribute access.
    window = None if viewer is None else getattr(viewer, "__wrapped__", viewer).window._qt_window
    if window is None or not window.isVisible():
        return lambda: None

    def check():
        try:
            is_open = window.isVisible()
        except RuntimeError:  # Qt already deleted the window.
            is_open = False
        if not is_open:
            raise widgets.JobCancelled()

    return check


def _precompute_embeddings(task, embedding_paths, indices, load_pixels, precompute_all, viewer=None):
    """Compute the embeddings of several items before the annotation starts.

    The function skips an item without an embedding path, because the tool cannot keep its embeddings.
    It continues after an error, unless the error is in the first item, which the tool opens next.

    Args:
        task: The task adapter. Its `prepare` computes the embeddings of one item.
        embedding_paths: The embedding path of each item of the batch, or None.
        indices: The indices of the items.
        load_pixels: The function that loads the image of an item from its index.
        precompute_all: Whether to compute the embeddings. None computes them if there is an embedding path.
        viewer: The napari viewer, if it is already open. The computation stops if the user closes it.

    Returns:
        The error messages of the items that failed, by the index of the item.

    Raises:
        JobCancelled: If the user closed napari.
    """
    failed = {}
    has_path = [isinstance(path, (str, os.PathLike)) for path in embedding_paths]
    if precompute_all is None:
        precompute_all = any(has_path)
    elif precompute_all and not any(has_path):
        raise ValueError("'precompute_all' needs an embedding path, where the tool saves the embeddings.")
    if not precompute_all:
        return failed

    first = indices[0]
    indices = [index for index in indices if has_path[index]]
    message = f"Computing the embeddings of {len(indices)} images. This can take a while."
    print(message)
    # The computation blocks the main thread. Show the progress, but do not react to the user.
    app = QtWidgets.QApplication.instance()
    repaint = getattr(QEventLoop, "ProcessEventsFlag", QEventLoop).ExcludeUserInputEvents
    if app is not None:
        show_info(message)
    check_closed = _close_check(viewer)
    for index in _progress_bar(indices, desc="Precompute embeddings"):
        if app is not None:
            app.processEvents(repaint)
        check_closed()
        _, pbar_init, pbar_update, pbar_close = handle_pbar(True, None, None)

        def init(total, description):
            pbar_init(total, description)
            check_closed()

        def update(n=1):
            pbar_update(n)
            check_closed()

        try:
            task.prepare(load_pixels(index), embedding_paths[index], init, update)
        except widgets.JobCancelled:
            raise
        except Exception as error:
            check_closed()
            if index == first:
                raise
            failed[index] = str(error)
        finally:
            pbar_close()
    check_closed()
    return failed


def run_batch(
    images,
    output_folder,
    task: BatchAnnotatorTask,
    *,
    have_inputs_as_arrays: bool,
    viewer=None,
    return_viewer: bool = False,
    skip_done: bool = True,
    precompute_all=None,
    key=None,
):
    """Drive a batch annotation session for any task.

    Args:
        images: The batch entries (in-memory arrays, file paths or `BatchLayer` objects).
        output_folder: The folder where per-item results are saved.
        task: The task adapter that encodes the task-specific behavior.
        have_inputs_as_arrays: Whether `images` holds arrays (True) or file paths and layers (False).
        viewer: An optional pre-initialized napari viewer.
        return_viewer: Whether to return the viewer instead of starting the napari event loop.
        skip_done: Whether to skip items whose result already exists in `output_folder`.
        precompute_all: Whether to compute the embeddings of all items before the annotation starts.
            Otherwise the tool computes the embeddings of an item when it loads the item. This needs
            embedding paths. By default the embeddings are computed at the start if there are embedding paths.
        key: The key for loading the images from files, see `micro_sam.util.load_image_data`.

    Returns:
        The napari viewer, only if `return_viewer=True`.
    """
    end_msg = "You annotated the last image. Do you want to close napari?"
    os.makedirs(output_folder, exist_ok=True)
    task.output_folder = output_folder
    task.have_inputs_as_arrays = have_inputs_as_arrays
    n_images = len(images)

    # Items visited in this session are never skipped, so the user can go back and forth between them.
    visited = set()

    def _is_done(index):
        if index in visited:
            return False
        path = os.path.join(output_folder, task.result_filename(images[index], index))
        return os.path.exists(path)

    def _load_pixels(index):
        return load_batch_image(images[index], ndim=task.ndim, key=key)[0]

    def _item_title(index):
        name = f"Image {index + 1}/{n_images}"
        if not have_inputs_as_arrays:
            entry = images[index]
            name += f": {entry.name if isinstance(entry, BatchLayer) else os.path.basename(entry)}"
        return name

    # Prepare the shared model and per-item embeddings (task-specific).
    embedding_paths = task.precompute(images)

    # Find the first item to annotate, optionally skipping items that are already done.
    current_index = 0
    if skip_done:
        while current_index < n_images and _is_done(current_index):
            current_index += 1
        if current_index == n_images:
            # The batch launcher reports this in a dialog and stays open so its settings can be
            # changed. Keep the terminal message for direct Python / CLI use, where no viewer was
            # supplied to display that feedback.
            if viewer is None:
                print("All images have already been annotated and 'skip_done' is set. Nothing to do.")
            return
        if current_index != 0:
            print("The first image to annotate is image number", current_index)

    pending = [index for index in range(current_index, n_images) if not (skip_done and _is_done(index))]
    failed = _precompute_embeddings(task, embedding_paths, pending, _load_pixels, precompute_all, viewer)

    if viewer is None:
        viewer = napari.Viewer()

    # The first image is prepared in the main thread, so tell the user when this can take a while.
    message = f"Loading {_item_title(current_index)}."
    if read_cached_tiling(embedding_paths[current_index]) is None:
        message += " Computing the embeddings can take a while for large images."
    print(message)
    show_info(message)
    QtWidgets.QApplication.processEvents()

    visited.add(current_index)
    image = _load_pixels(current_index)
    annotator = task.start(viewer, images[current_index], image, embedding_paths[current_index], current_index)

    # The launcher owns the model / embedding settings in a batch session, so hide the annotator's
    # (now redundant) embedding section to avoid duplicating those controls.
    _hide_embedding_widget(annotator)

    # Open the annotator maximized vertically instead of shrunk to its size hint.
    _maximize_dock_vertically(annotator)

    # The messages of the first image would cover an earlier warning.
    if failed:
        errors = "\n".join(f"{_item_title(index)}: {error}" for index, error in failed.items())
        message = f"The tool could not compute the embeddings of these images:\n{errors}"
        print(message)
        show_warning(message)

    def _go_to(index):
        print(f"Loading {_item_title(index)}")
        _, pbar_signals = widgets._create_pbar_for_threadworker(f"Load image {index + 1}/{n_images}")

        # Load the image and compute its embeddings in a background job, so that the viewer stays responsive.
        def load():
            try:
                image = _load_pixels(index)
                pbar_init, pbar_update = widgets._progress_init(pbar_signals), widgets._progress_update(pbar_signals)
                return image, task.prepare(image, embedding_paths[index], pbar_init, pbar_update)
            finally:
                pbar_signals.pbar_stop.emit()

        def show(result):
            nonlocal current_index
            current_index = index
            visited.add(index)
            image, prepared = result
            previous_scale = AnnotatorState().image_scale
            task.advance(viewer, annotator, images[index], image, index, prepared)
            # With another scale, the image can be outside of the current view.
            if AnnotatorState().image_scale != previous_scale:
                viewer.reset_view()
            item_label.value = _item_title(index)
            if prev_button is not None:
                prev_button.enabled = index > 0

        return widgets._start_job(annotator, load, show, viewer=viewer)

    def _save_current():
        task.on_leave_item(viewer, images[current_index], current_index)
        task.save_item(viewer, images[current_index], current_index)

    def _do_next(*args):
        if widgets._job_running():
            return
        # Prompt before advancing if nothing was produced for this item.
        if not task.has_unsaved_content(viewer):
            if widgets._generate_message("info", task.empty_item_message):
                return

        _save_current()

        # Find the next item, skipping already-done ones if requested.
        index = current_index + 1
        if skip_done:
            while index < n_images and _is_done(index):
                index += 1
        if index >= n_images:
            if not widgets._generate_message("info", end_msg):
                QTimer.singleShot(0, viewer.close)
            return
        return _go_to(index)

    def _do_previous(*args):
        if widgets._job_running() or current_index == 0:
            return
        # Do not save an empty result. Otherwise 'skip_done' skips this item in the next session.
        path = os.path.join(output_folder, task.result_filename(images[current_index], current_index))
        if task.has_unsaved_content(viewer) or os.path.exists(path):
            _save_current()
        else:
            task.on_leave_item(viewer, images[current_index], current_index)
        return _go_to(current_index - 1)

    # Embed the navigation controls in the docked annotator, so they travel with the batch
    # annotator instead of as a separate floating dock widget. The action is also tracked in the
    # shared state, so it can be triggered programmatically (e.g. in tests) just like the annotator's
    # own widgets.
    state = AnnotatorState()
    next_button = PushButton(text="Next Image [N]")
    next_button.native.setToolTip(get_tooltip("batch_annotator", "next_image"))
    next_button.clicked.connect(lambda: _do_next())
    state.widgets["batch_next"] = _do_next

    nav_buttons = [next_button]
    prev_button = None
    if task.supports_previous:
        prev_button = PushButton(text="Previous Image [Shift + N]", enabled=current_index > 0)
        prev_button.native.setToolTip(get_tooltip("batch_annotator", "previous_image"))
        prev_button.clicked.connect(lambda: _do_previous())
        state.widgets["batch_previous"] = _do_previous
        nav_buttons.insert(0, prev_button)
    # Task-specific controls placed next to Next (e.g. the classifiers' 'Keep Classifier').
    nav_buttons.extend(task.nav_extra_widgets())

    # Show the name of the current image above the navigation buttons.
    item_label = Label(value=_item_title(current_index))
    buttons = Container(layout="horizontal", widgets=nav_buttons, labels=False)
    buttons.native.layout().setContentsMargins(0, 0, 0, 0)
    nav_container = Container(widgets=[item_label, buttons], labels=False)
    nav_container.native.layout().setContentsMargins(0, 0, 0, 0)
    _embed_navigation(viewer, annotator, nav_container)

    def _on_close():
        task.on_close(viewer, images[current_index], current_index)

    # The docked annotator's top-level widget is the napari main window. As the filter's parent it
    # keeps the filter alive. 'on_close' can run more than once, e.g. if the user cancels the closing.
    main_window = annotator.window()
    main_window.installEventFilter(_CloseFilter(_on_close, parent=main_window))

    @viewer.bind_key("n", overwrite=True)
    def _next_image(viewer):
        _do_next()

    if task.supports_previous:
        @viewer.bind_key("Shift-N", overwrite=True)
        def _previous_image(viewer):
            _do_previous()

    if return_viewer:
        return viewer
    napari.run()
