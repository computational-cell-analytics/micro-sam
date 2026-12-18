"""Implements the widgets used in the annotation plugins."""

import gc
import os
import math
import json
import hashlib
import threading
import traceback
import contextlib
from pathlib import Path
from typing import Optional
import multiprocessing as mp
from importlib.util import find_spec

import z5py
import numpy as np
from scipy.ndimage import find_objects

import napari
from napari.utils import progress
from napari.utils.notifications import show_info, show_warning

from qtpy import QtWidgets
from qtpy.QtGui import QStandardItem, QStandardItemModel
from qtpy.QtCore import QEvent, QObject, QTimer, Signal, Qt

from magicgui import magic_factory
from magicgui.widgets import ComboBox, Container, create_widget

from superqt.utils import create_worker
from superqt import QCollapsible, QLabeledRangeSlider

import elf.parallel

from bioimage_cpp.utils import segmentation_overlap

from .. import util
from . import util as vutil
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from ..upsampling import UPSAMPLING_METHODS
from ..visualization import compute_feature_pca
from ..v1.multi_dimensional_segmentation import (
    export_tracking_result_to_ctc,
    export_tracking_result_to_geff,
    export_tracking_result_to_trackmate_xml,
    get_napari_track_data,
    track_across_frames,
    _require_trackastra,
)

#
# Convenience functionality for creating QT UI and manipulating the napari viewer.
#


def _select_layer(viewer, layer_name):
    viewer.layers.selection.select_only(viewer.layers[layer_name])


# Display names for parameters whose attribute name does not read well as a label.
LABEL_NAMES = {
    "n_iter": "Iterations",
    "dt": "Step Size",
    "n_threads": "Threads",
    "multimasking": "Multimask Output",
}

# Words that title case keeps in lower case (except as the first word) or in upper case.
MINOR_LABEL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "per", "the", "to", "with"}
UPPER_LABEL_WORDS = {"id", "xy"}

# Margins of the bordered section boxes. All layouts inside a section have no margins.
GROUP_MARGINS = (8, 8, 8, 8)

# Texts of the browse buttons from QFileDialog helpers and magicgui's FileEdit.
PATH_BUTTON_TEXTS = {
    "select directory": True,
    "choose directory": True,
    "select file": False,
    "choose file": False,
    "select files": False,
    "choose files": False,
}


def _title_case(text):
    """Return a label in title case without a trailing colon.

    Short connecting words stay lower case, except as the first word. Words that already contain
    capitals (for example 'AnyUp' or 'SAM') keep their case.
    """
    words = text.replace("_", " ").strip().rstrip(":").strip().split(" ")
    for i, word in enumerate(words):
        if word.lower() in UPPER_LABEL_WORDS:
            words[i] = word.upper()
        elif i > 0 and word.lower() in MINOR_LABEL_WORDS:
            words[i] = word.lower()
        elif word.islower():
            words[i] = word[:1].upper() + word[1:]
    return " ".join(words)


def _label_text(name, title=None):
    """Return the row label for a parameter, from its title or its attribute name."""
    if title is None:
        title = LABEL_NAMES.get(name, name.replace("_", " "))
    return _title_case(title)


def _make_icon_button(button, directory):
    """Turn a browse button into a small folder or file icon button."""
    style = button.style()
    icon = QtWidgets.QStyle.SP_DirOpenIcon if directory else QtWidgets.QStyle.SP_FileIcon
    button.setText("")
    button.setIcon(style.standardIcon(icon))
    if not button.toolTip():
        button.setToolTip("Select a folder" if directory else "Select a file")
    button.setProperty("micro_sam_icon_button", True)
    button.setFixedWidth(28)


def _match_line_edit_height(button):
    """Give an icon button the height of the text field next to it, so path rows match other rows."""
    parent = button.parentWidget()
    if parent is None or parent.layout() is None:
        return
    for layout in _iter_layouts(parent.layout()):
        if layout.indexOf(button) < 0:
            continue
        for i in range(layout.count()):
            field = layout.itemAt(i).widget()
            if isinstance(field, QtWidgets.QLineEdit):
                button.setFixedHeight(field.sizeHint().height())
                return


def _iter_layouts(layout):
    yield layout
    for i in range(layout.count()):
        child = layout.itemAt(i).layout()
        if child is not None:
            yield from _iter_layouts(child)


def _label_rows(root):
    """Yield (label, layout) for every row that is a label followed by one or more fields."""
    for widget in [root, *root.findChildren(QtWidgets.QWidget)]:
        if widget.layout() is None:
            continue
        for layout in _iter_layouts(widget.layout()):
            if not isinstance(layout, QtWidgets.QHBoxLayout) or layout.count() < 2:
                continue
            label = layout.itemAt(0).widget()
            if not isinstance(label, QtWidgets.QLabel) or label.maximumWidth() < 1000:
                continue
            fields = [layout.itemAt(i).widget() for i in range(1, layout.count())]
            if any(f is not None and not isinstance(f, QtWidgets.QLabel) for f in fields):
                yield label, layout


def _polish_panel(root):
    """Give a dock panel one compact label | field grid.

    Group boxes keep a small margin and all layouts inside them have none. Every row that starts with
    a label gets the same label column width, so the fields of all sections start at the same x and
    stretch to the right edge. Browse buttons become icon buttons. The function can be called again
    after a section is rebuilt. Widgets with the property 'micro_sam_keep_margins' keep their margins.
    """
    for widget in [root, *root.findChildren(QtWidgets.QWidget)]:
        layout = widget.layout()
        if layout is None:
            continue
        if widget.property("micro_sam_keep_margins"):
            pass
        elif isinstance(widget, QtWidgets.QGroupBox):
            layout.setContentsMargins(*GROUP_MARGINS)
        elif widget is root:
            layout.setContentsMargins(4, 4, 4, 4)
        else:
            layout.setContentsMargins(0, 0, 0, 0)
        # A fixed row spacing. The style default depends on the widget types.
        for sub_layout in _iter_layouts(layout):
            if isinstance(sub_layout, QtWidgets.QVBoxLayout):
                sub_layout.setSpacing(12 if widget is root else 8)

    # Dropdowns elide long entries instead of widening the panel.
    for combo in root.findChildren(QtWidgets.QComboBox):
        combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(min(combo.minimumContentsLength() or 8, 8))

    rows = list(_label_rows(root))
    if rows:
        width = max(label.sizeHint().width() for label, _ in rows)
        size_policy = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)
        for label, layout in rows:
            label.setText(_title_case(label.text()))
            label.setMinimumWidth(width)
            label.setSizePolicy(size_policy.Fixed, size_policy.Preferred)
            layout.setSpacing(8)
            layout.setStretch(0, 0)
            # The first field takes the rest of the row. Buttons after it keep their size.
            for i in range(1, layout.count()):
                layout.setStretch(i, 1 if i == 1 else 0)

    for button in root.findChildren(QtWidgets.QPushButton):
        directory = PATH_BUTTON_TEXTS.get(button.text().strip().lower())
        if directory is not None:
            _make_icon_button(button, directory)
        if button.property("micro_sam_icon_button"):
            _match_line_edit_height(button)

    # A closed collapsible takes only the height of its header. The top margin of the content
    # separates the header from the first row once it is open.
    for collapsible in root.findChildren(QCollapsible):
        collapsible.layout().setSpacing(0)
        collapsible.content().layout().setContentsMargins(0, 6, 0, 0)


class _PanelPolisher(QObject):
    """Polish a panel again when it is shown, once napari's stylesheet sets the final fonts."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show:
            _polish_panel(obj)
        return False


def _make_panel(root):
    """Mark a widget as a dock panel and give it the compact grid layout of `_polish_panel`."""
    if not root.property("micro_sam_panel"):
        root.setProperty("micro_sam_panel", True)
        root.installEventFilter(_PanelPolisher(root))
    _polish_panel(root)


def _repolish(widget):
    """Polish the dock panel that contains a rebuilt widget."""
    panel = widget
    while panel is not None and not panel.property("micro_sam_panel"):
        panel = panel.parentWidget()
    if panel is not None:
        _polish_panel(panel)


# Create a collapsible around the widget
def _make_collapsible(widget, title, tooltip=None):
    parent_widget = QtWidgets.QWidget()
    parent_widget.setLayout(QtWidgets.QVBoxLayout())
    parent_widget.layout().setContentsMargins(0, 0, 0, 0)
    collapsible = QCollapsible(title, parent_widget)
    if tooltip:
        collapsible.setToolTip(tooltip)
        # Also set it on the header toggle button, since that is what the user hovers (Qt does not
        # fall back to the parent's tooltip for child widgets).
        toggle_btn = getattr(collapsible, "_toggle_btn", None)
        if toggle_btn is not None:
            toggle_btn.setToolTip(tooltip)
    collapsible.addWidget(widget)
    parent_widget.layout().addWidget(collapsible)
    return parent_widget


class CheckableComboBox(QtWidgets.QComboBox):
    """A dropdown with a checkbox per item, to select several items at once.

    Args:
        items: The item names.
        labels: Optional display text per item. By default the item names are shown.
        noun: The name of the items in the summary of the selection.
        get_items: Optional function that returns the current item names. The dropdown calls it when it
            opens, so the items can change. With this function, the items are not checked at the start.
        parent: The parent widget.
    """
    selection_changed = Signal()

    def __init__(self, items, labels=None, noun="features", get_items=None, parent=None):
        super().__init__(parent)
        self._noun = noun
        self._get_items = get_items
        self._model = QStandardItemModel(self)
        self._set_items(items, labels, checked=items if get_items is None else ())
        self.setModel(self._model)
        self.view().pressed.connect(self._toggle)
        self._keep_open = False
        # The closed box only shows a short summary, so the long item names must not widen the panel.
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(12)
        self.view().setMinimumWidth(self.view().sizeHintForColumn(0) + 40)

    def _set_items(self, items, labels=None, checked=()):
        self._items = list(items)
        self._labels = self._items if labels is None else list(labels)
        self._model.clear()
        for name, label in zip(self._items, self._labels):
            item = QStandardItem(label)
            # The click handler toggles the state, so the item itself is not user-checkable.
            item.setFlags(Qt.ItemIsEnabled)
            item.setData(Qt.Checked if name in checked else Qt.Unchecked, Qt.CheckStateRole)
            self._model.appendRow(item)

    def update_items(self):
        """Get the current items, and keep the checked items that still exist."""
        if self._get_items is not None:
            self._set_items(self._get_items(), checked=self.selected())

    def showPopup(self):
        self.update_items()
        super().showPopup()

    def _toggle(self, index):
        item = self._model.itemFromIndex(index)
        checked = item.data(Qt.CheckStateRole) == Qt.Checked
        item.setData(Qt.Unchecked if checked else Qt.Checked, Qt.CheckStateRole)
        self._keep_open = True
        self.update()
        self.selection_changed.emit()

    def hidePopup(self):
        # Keep the popup open while the user toggles items.
        if self._keep_open:
            self._keep_open = False
            return
        super().hidePopup()

    def selected(self):
        """Return the names of the checked items."""
        return [
            name for row, name in enumerate(self._items)
            if self._model.item(row).data(Qt.CheckStateRole) == Qt.Checked
        ]

    def set_selected(self, names):
        """Check exactly the items in `names`."""
        for row, name in enumerate(self._items):
            self._model.item(row).setData(Qt.Checked if name in names else Qt.Unchecked, Qt.CheckStateRole)
        self.update()
        self.selection_changed.emit()

    def summary(self):
        """Return the text that summarizes the selection. It names one or two selected items."""
        selected = self.selected()
        if len(selected) == 0:
            return f"no {self._noun}"
        if len(selected) <= 2:
            return ", ".join(label for name, label in zip(self._items, self._labels) if name in selected)
        if len(selected) == len(self._items):
            return f"all {self._noun}"
        return f"{len(selected)} of {len(self._items)} {self._noun}"

    def paintEvent(self, event):
        # Show a summary of the selection instead of the current item.
        text = self.summary()
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = text
        painter.drawComplexControl(QtWidgets.QStyle.CC_ComboBox, option)
        painter.drawControl(QtWidgets.QStyle.CE_ComboBoxLabel, option)


# Base class for a widget with convenience functionality for adding parameters.
class _WidgetBase(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLayout(QtWidgets.QVBoxLayout())

    def _add_boolean_param(self, name, value, title=None, tooltip=None):
        checkbox = QtWidgets.QCheckBox(_label_text(name, title))
        checkbox.setChecked(value)
        checkbox.stateChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            checkbox.setToolTip(tooltip)
        return checkbox

    def _add_string_param(
        self,
        name,
        value,
        title=None,
        placeholder=None,
        layout=None,
        tooltip=None,
    ):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(_label_text(name, title))
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QtWidgets.QLineEdit()
        param.setText("" if value is None else str(value))
        if placeholder is not None:
            param.setPlaceholderText(placeholder)
        param.textChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _add_float_param(
        self,
        name,
        value,
        title=None,
        min_val=0.0,
        max_val=1.0,
        decimals=2,
        step=0.01,
        layout=None,
        tooltip=None,
    ):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(_label_text(name, title))
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QtWidgets.QDoubleSpinBox()
        param.setRange(min_val, max_val)
        param.setDecimals(decimals)
        param.setValue(value)
        param.setSingleStep(step)
        param.valueChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _add_int_param(
        self,
        name,
        value,
        min_val,
        max_val,
        title=None,
        step=1,
        layout=None,
        tooltip=None,
    ):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(_label_text(name, title))
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QtWidgets.QSpinBox()
        param.setRange(min_val, max_val)
        param.setValue(value)
        param.setSingleStep(step)
        param.valueChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _make_int_field(self, name, value, min_val, max_val, step=1, title=None, tooltip=None):
        # A single labeled int spinbox wrapped in its own widget, so it can be placed inside a row
        # next to other fields and shown / hidden independently (e.g. the z fields, which only apply
        # to 3d data). Returns the spinbox and the wrapping widget.
        field = QtWidgets.QWidget()
        field_layout = QtWidgets.QVBoxLayout()
        field_layout.setContentsMargins(0, 0, 0, 0)
        param, _ = self._add_int_param(
            name, value, min_val=min_val, max_val=max_val, step=step,
            layout=field_layout, title=title, tooltip=tooltip,
        )
        field.setLayout(field_layout)
        return param, field

    def _add_choice_param(
        self,
        name,
        value,
        options,
        title=None,
        layout=None,
        update=None,
        tooltip=None,
    ):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(_label_text(name, title))
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)

        # Create the dropdown menu via QComboBox, set the available values.
        dropdown = QtWidgets.QComboBox()
        dropdown.addItems(options)
        if update is None:
            # Read the label off the live dropdown rather than the list captured here: the items are
            # swapped later (the model sizes depend on the family), which makes that list stale.
            def bind_selection(index, box=dropdown, attribute=name):
                if index >= 0:
                    setattr(self, attribute, box.itemText(index))

            dropdown.currentIndexChanged.connect(bind_selection)
        else:
            dropdown.currentIndexChanged.connect(update)

        # Set the correct value for the value.
        dropdown.setCurrentIndex(dropdown.findText(value))

        if tooltip:
            dropdown.setToolTip(tooltip)

        layout.addWidget(dropdown)
        return dropdown, layout

    def _add_shape_param(
        self, names, values, min_val, max_val, step=1, title=None, tooltip=None
    ):
        layout = QtWidgets.QHBoxLayout()

        x_layout = QtWidgets.QVBoxLayout()
        x_param, _ = self._add_int_param(
            names[0],
            values[0],
            min_val=min_val,
            max_val=max_val,
            layout=x_layout,
            step=step,
            title=title[0] if title is not None else title,
            tooltip=tooltip,
        )
        layout.addLayout(x_layout)

        y_layout = QtWidgets.QVBoxLayout()
        y_param, _ = self._add_int_param(
            names[1],
            values[1],
            min_val=min_val,
            max_val=max_val,
            layout=y_layout,
            step=step,
            title=title[1] if title is not None else title,
            tooltip=tooltip,
        )
        layout.addLayout(y_layout)

        return x_param, y_param, layout

    def _add_path_param(
        self,
        name,
        value,
        select_type,
        title=None,
        placeholder=None,
        tooltip=None,
    ):
        assert select_type in ("directory", "file", "both")

        layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(_label_text(name, title))
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)

        path_textbox = QtWidgets.QLineEdit()
        path_textbox.setText("" if value is None else str(value))
        if placeholder is not None:
            path_textbox.setPlaceholderText(placeholder)

        # An empty path means that no optional path was selected. Keep this as ``None`` in the
        # widget state instead of an empty (or whitespace-only) string: downstream model loading
        # distinguishes ``None`` (use the registered model) from a custom checkpoint path.
        path_textbox.textChanged.connect(lambda val: setattr(self, name, val if val.strip() else None))
        if tooltip:
            path_textbox.setToolTip(tooltip)

        layout.addWidget(path_textbox)

        def add_path_button(select_type, tooltip=None):
            path_button = QtWidgets.QPushButton()
            _make_icon_button(path_button, directory=select_type == "directory")

            # Call appropriate function based on select_type.
            path_button.clicked.connect(lambda: getattr(self, f"_get_{select_type}_path")(name, path_textbox))
            if tooltip:
                path_button.setToolTip(tooltip)
            layout.addWidget(path_button)

        if select_type == "both":
            add_path_button("file")
            add_path_button("directory")

        else:
            add_path_button(select_type)

        return path_textbox, layout

    def _get_directory_path(self, name, textbox, tooltip=None):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Directory", "", QtWidgets.QFileDialog.ShowDirsOnly
        )
        if tooltip:
            directory.setToolTip(tooltip)
        if directory and Path(directory).is_dir():
            textbox.setText(str(directory))
        else:
            # Handle the case where the selected path is not a directory
            print("Invalid directory selected. Please try again.")

    def _get_file_path(self, name, textbox, tooltip=None):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select File", "", "All Files (*)")
        if tooltip:
            file_path.setToolTip(tooltip)
        if file_path and Path(file_path).is_file():
            textbox.setText(str(file_path))
        else:
            # Handle the case where the selected path is not a file
            print("Invalid file selected. Please try again.")

    def _get_model_size_options(self):
        # The available model sizes depend on the selected family: the base SAM2 family supports all
        # sizes, while finetuned families can be available only for specific sizes (e.g. 'Microscopy'
        # is an 'hvit_t' model). We store the UI labels mapped to the corresponding model names.
        sizes = self.model_family_config[self.model_family]["sizes"]
        self.model_size_options = [self._model_size_map[k] for k in sizes]
        self.model_size_mapping = {self._model_size_map[k]: f"hvit_{k}" for k in sizes}

        # We ensure an assorted order of model sizes ('tiny' to 'large').
        self.model_size_options.sort(key=lambda x: ["tiny", "small", "base", "large"].index(x))

    def _update_model_type(self):
        # Sync the selected family. Both the available sizes and the model-type suffix depend on it.
        self.model_family = self.model_family_dropdown.currentText() or self.model_family

        # Get currently selected model size (before clearing dropdown)
        current_selection = self.model_size_dropdown.currentText()
        self._get_model_size_options()  # Update model size options dynamically

        # NOTE: We need to prevent recursive updates for this step temporarily.
        self.model_size_dropdown.blockSignals(True)

        # Let's clear and recreate the dropdown.
        self.model_size_dropdown.clear()
        self.model_size_dropdown.addItems(self.model_size_options)

        # We restore the previous selection, if still valid.
        if current_selection in self.model_size_options:
            self.model_size = current_selection
        else:
            if (
                self.model_size_options
            ):  # Default to the first available model size
                self.model_size = self.model_size_options[0]

        # Let's map the selection to the correct model type (eg. "tiny" -> "hvit_t").
        size_key = next((k for k, v in self._model_size_map.items() if v == self.model_size), "t")
        # Append the family suffix (e.g. 'tiny' + 'Microscopy' -> 'hvit_t_cells'; base -> 'hvit_t').
        suffix = self.model_family_config[self.model_family]["suffix"]
        self.model_type = f"hvit_{size_key}{suffix}"

        self.model_size_dropdown.setCurrentText(
            self.model_size
        )  # Apply the selected text to the dropdown

        # We force a refresh for UI here.
        self.model_size_dropdown.update()

        # NOTE: And finally, we should re-enable signals again.
        self.model_size_dropdown.blockSignals(False)

        # The batch size depends on the backend and its VRAM cost, so it follows the model selection.
        if getattr(self, "_batch_size_widget", None) is not None:
            self._refresh_batch_size()

    def _create_model_section(
        self,
        default_model: Optional[str] = None,
        create_layout: bool = True,
    ):
        # The widget encodes its default as the synthetic 'vit_<size><suffix>' selector string. For
        # SAM2 model ids ('hvit_...') this is just the id without the leading 'h', so we derive it
        # from the single-source 'DEFAULT_MODEL' (e.g. 'hvit_t_cells' -> 'vit_t_cells' -> Microscopy/tiny).
        if default_model is None:
            from ..v2.util import DEFAULT_MODEL
            default_model = DEFAULT_MODEL[1:]

        # Create a list of supported dropdown values and correspond them to suffixes (used to parse
        # the synthetic default-model string). Additional SAM2 families can be added here in future.
        self.supported_dropdown_maps = {
            "Natural Images": "_sam2",
            "Microscopy": "_cells",
            "Mitochondria (EM)": "_em_mito",
            "Nuclei (EM)": "_em_nuclei",
        }

        # Per-family backend config: the model-type suffix appended after 'hvit_{size}' and the
        # available model sizes. The base SAM2 family supports all sizes. Finetuned families (e.g.
        # 'Microscopy', the joint SAM2 + UniSAM2 'hvit_*_cells' models) can exist only for some sizes.
        self.model_family_config = {
            "Natural Images": {"suffix": "", "sizes": ["t", "s", "b", "l"]},
            "Microscopy": {"suffix": "_cells", "sizes": ["t", "s", "b", "l"]},
            "Mitochondria (EM)": {"suffix": "_em_mito", "sizes": ["s"]},
            "Nuclei (EM)": {"suffix": "_em_nuclei", "sizes": ["s"]},
        }

        # NOTE: The available SAM2 model sizes are 'tiny', 'small', 'base' and 'large'.
        self._model_size_map = {
            "t": "tiny",
            "s": "small",
            "b": "base",
            "l": "large",
        }

        self._default_model_choice = default_model
        # Let's set the literally default model choice depending on 'micro-sam'.
        self.model_family = {
            v: k for k, v in self.supported_dropdown_maps.items()
        }[self._default_model_choice[5:]]

        kwargs = {}
        if create_layout:
            layout = QtWidgets.QHBoxLayout()
            kwargs["layout"] = layout

        # NOTE: We stick to the base variant for each model family.
        # i.e. 'Natural Images (SAM)', 'Light Microscopy', 'Electron Microscopy', 'Medical_Imaging', 'Histopathology'.
        self.model_family_dropdown, layout = self._add_choice_param(
            "model_family",
            self.model_family,
            list(self.supported_dropdown_maps.keys()),
            title="Model",
            tooltip=get_tooltip("embedding", "model_family"),
            **kwargs,
        )
        self.model_family_dropdown.currentTextChanged.connect(self._update_model_type)
        return layout

    def _create_model_size_section(self):

        # Create UI for the model size.
        # This combines with the chosen 'self.model_family' and depends on 'self._default_model_choice'.
        self.model_size = self._model_size_map[self._default_model_choice[4]]

        # Now, we get the available sizes per model family.
        self._get_model_size_options()

        # Resolve the type for the shown default now. The dropdowns only sync it on a change, and
        # '_validate_model_type_and_custom_weights' not until the run button, so it would be unset.
        self.model_type = self._resolve_model_type()

        self.model_size_dropdown, layout = self._add_choice_param(
            "model_size",
            self.model_size,
            self.model_size_options,
            title="Model Size",
            tooltip=get_tooltip("embedding", "model_size"),
        )
        self.model_size_dropdown.currentTextChanged.connect(self._update_model_type)
        return layout

    def _family_for_sam2_model(self, model_type):
        """The family of a SAM2 model name by its suffix, e.g. 'hvit_s_em_mito' -> 'Mitochondria (EM)'."""
        for family, config in self.model_family_config.items():
            if config["suffix"] and model_type.endswith(config["suffix"]):
                return family
        return "Natural Images"

    def _resolve_model_type(self):
        """The model type for the selected family and size, e.g. 'tiny' + 'Microscopy' -> 'hvit_t_cells'."""
        suffix = self.model_family_config.get(self.model_family, {}).get("suffix", "")
        return f"hvit_{self.model_size[0]}{suffix}"

    def _validate_model_type_and_custom_weights(self):
        self.model_type = self._resolve_model_type()

        # For 'custom_weights', we remove the displayed text on top of the drop-down menu.
        if self.custom_weights:
            # NOTE: We prevent recursive updates for this step temporarily.
            self.model_family_dropdown.blockSignals(True)
            self.model_family_dropdown.setCurrentIndex(
                -1
            )  # This removes the displayed text.
            self.model_family_dropdown.update()
            # NOTE: And re-enable signals again.
            self.model_family_dropdown.blockSignals(False)

    def _validate_model_support(self):
        # The segmentation and tracking annotators support only SAM2. The classification widget overrides this.
        if not self.model_type.startswith("hvit_"):
            tool = "tracking" if getattr(self, "is_timeseries", False) else "segmentation"
            return _generate_message(
                "error",
                f"The {tool} annotator does not support the model '{self.model_type}'. "
                "Use a (µ)SAM2 model ('hvit_*').",
            )
        return False

    def _validate_vfm_requirements(self):
        # For gated VFM models (DINOv3 via 'transformers', UNI / UNI2-h via 'timm') check that the backend
        # package is importable and HuggingFace access is set up, surfacing a clear message if not. DINOv2
        # ('torch_hub') is ungated and auto-downloads, so it is not checked. A no-op for SAM models.
        import importlib
        from ..models.vfm import is_vfm_model, VFM_MODELS

        if not is_vfm_model(self.model_type):
            return False

        backend = VFM_MODELS[self.model_type]["backend"]
        if backend == "torch_hub":  # DINOv2: ungated, weights auto-download.
            return False

        package = "transformers" if backend == "hf" else "timm"
        try:
            importlib.import_module(package)
        except ImportError:
            return _generate_message(
                "error",
                f"The model '{self.model_type}' requires the '{package}' package, which is not installed. "
                f"Install it (e.g. 'pip install {package}') and try again."
            )

        # These weights are gated on HuggingFace. Warn (but allow continuing, e.g. if already cached).
        try:
            from huggingface_hub import get_token
            has_token = get_token() is not None
        except Exception:
            has_token = False
        if not has_token:
            return _generate_message(
                "info",
                f"'{self.model_type}' is a gated model on Hugging Face. Request access on its Hugging Face "
                "page and authenticate via 'huggingface-cli login' or the 'HF_TOKEN' environment variable. "
                "If the weights are already downloaded you can continue. Otherwise the download will fail."
            )
        return False


# Custom signals for managing progress updates.
class PBarSignals(QObject):
    pbar_total = Signal(int)
    pbar_update = Signal(int)
    pbar_description = Signal(str)
    pbar_stop = Signal()
    pbar_reset = Signal()


class InfoDialog(QtWidgets.QDialog):
    def __init__(self, title, message, buttons=("OK", "Cancel")):
        super().__init__()
        self.setWindowTitle(title)
        # Label of the button the user clicked (None if the dialog was closed without a button).
        self.clicked_label = None
        # The first button accepts the dialog. The rest reject it.
        self._accept_label = buttons[0]

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(QtWidgets.QLabel(message))

        # The buttons sit side by side. The first is the default, so Enter triggers it.
        button_box = QtWidgets.QHBoxLayout()
        for i, label in enumerate(buttons):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda checked=False, lbl=label: self.button_clicked(lbl))
            if i == 0:
                button.setDefault(True)
                button.setFocus()
            button_box.addWidget(button)

        layout.addLayout(button_box)
        self.setLayout(layout)

    def button_clicked(self, label):
        self.clicked_label = label
        if label == self._accept_label:
            self.accept()
        else:
            self.reject()


# Set up the progress bar. We handle this via custom signals that are passed as callbacks to the
# function that does the actual work. We need callbacks for initializing the progress bar,
# updating it and for stopping the progress bar.
def _create_pbar_for_threadworker(initial_description=None, total=1):
    """Create a napari progress bar that a background job updates through signals.

    Call this function in the main thread. The job can emit the signals from its own thread.
    Qt then updates the bar in the main thread.

    The bar always has a total of at least 1. napari animates a bar without total. Each frame of the
    animation repaints the window in the main thread, which holds the GIL and slows down the job.

    Args:
        initial_description: The description to show until the job sets its own.
        total: The total to show until the job sets its own.

    Returns:
        The progress bar and its signals.
    """
    pbar = progress(desc=initial_description, total=max(total, 1))
    pbar_signals = PBarSignals()
    pbar_signals.pbar_total.connect(lambda total: setattr(pbar, "total", max(total, 1)))
    pbar_signals.pbar_update.connect(lambda update: pbar.update(update))
    pbar_signals.pbar_description.connect(lambda description: pbar.set_description(description))
    pbar_signals.pbar_stop.connect(lambda: pbar.close())
    pbar_signals.pbar_reset.connect(lambda: pbar.reset())
    return pbar, pbar_signals


class _DownloadProgress:
    """A progress bar for pooch that shows the download of a file in a napari progress bar.

    The bar counts megabytes.

    Args:
        name: The name of the downloaded file.
        pbar_signals: The signals of the napari progress bar.
    """

    def __init__(self, name, pbar_signals):
        self._signals = pbar_signals
        self._bytes, self._megabytes = 0, 0
        pbar_signals.pbar_reset.emit()
        pbar_signals.pbar_description.emit(f"Download '{name}'")

    @property
    def total(self):
        return None

    @total.setter
    def total(self, total):
        # pooch passes 0 when the server does not send the size. The bar then keeps its total.
        if total > 0:
            self._signals.pbar_total.emit(math.ceil(total / 1e6))

    def update(self, n):
        _check_cancelled()
        self._bytes += n
        megabytes = int(self._bytes / 1e6)
        if megabytes > self._megabytes:
            self._signals.pbar_update.emit(megabytes - self._megabytes)
            self._megabytes = megabytes

    def reset(self):
        self._bytes, self._megabytes = 0, 0
        self._signals.pbar_reset.emit()

    def close(self):
        pass


def _download_model(model_type):
    """Prepare the download of the model files that are not in the cache.

    Call this function in the main thread, because it creates the progress bar. Call the returned
    function in the thread of the job.

    Args:
        model_type: The model name.

    Returns:
        A function that downloads the missing files, or None if there is nothing to download.
    """
    from micro_sam.v2.util import FINETUNED_MODELS, URLS, _get_registry_checkpoint, registry_files

    if model_type not in FINETUNED_MODELS and model_type not in URLS:
        return None
    if all(os.path.exists(util.get_model_cache_directory() / name) for name in registry_files(model_type)):
        return None

    _, pbar_signals = _create_pbar_for_threadworker(f"Download '{model_type}'")

    def download():
        try:
            _get_registry_checkpoint(model_type, lambda name: _DownloadProgress(name, pbar_signals))
        finally:
            pbar_signals.pbar_stop.emit()

    return download


# The annotator shows this message when the user starts a run while a job runs.
JOB_RUNNING_MESSAGE = "A computation runs. Wait until it finishes."

# When the user closes napari or the annotator, this event stops the running job at its next progress update.
CANCEL_JOB = threading.Event()


class JobCancelled(Exception):
    """The error that stops a background job after the user closed napari or the annotator."""


def _check_cancelled():
    """Stop the background job if the user closed napari or the annotator.

    Call this function from the job, between the units of its work.

    Raises:
        JobCancelled: If the user closed napari or the annotator.
    """
    if CANCEL_JOB.is_set():
        raise JobCancelled()


@contextlib.contextmanager
def _report_plane_encoding(embeddings, pbar_signals, description):
    """Show in the progress bar the timepoint whose planes the encoder computes on demand.

    It also stops the job if the user closed napari, because the encoding of a timepoint takes long.

    Args:
        embeddings: The embeddings. Only the on-demand embeddings of a 3d timeseries report the encoding.
        pbar_signals: The signals of the napari progress bar.
        description: The description of the job.
    """
    if not hasattr(embeddings, "on_compute"):
        yield
        return

    def on_compute(planes):
        _check_cancelled()
        pbar_signals.pbar_description.emit(f"{description}: encode timepoint {planes[0] // embeddings.group_size}")

    embeddings.on_compute = on_compute
    try:
        yield
    finally:
        embeddings.on_compute = None


def _progress_init(pbar_signals):
    """Create the callback that starts a stage of a job, which also stops the job if the user closed napari.

    Args:
        pbar_signals: The signals of the napari progress bar.

    Returns:
        The function that resets the progress bar with the total and the description of a stage.
    """
    def init(total, description):
        _check_cancelled()
        pbar_signals.pbar_reset.emit()
        pbar_signals.pbar_total.emit(total)
        pbar_signals.pbar_description.emit(description)
    return init


def _progress_update(pbar_signals):
    """Create the progress callback of a job, which also stops the job if the user closed napari.

    Args:
        pbar_signals: The signals of the napari progress bar.

    Returns:
        The function that advances the progress bar by a number of steps.
    """
    def update(n=1):
        _check_cancelled()
        pbar_signals.pbar_update.emit(n)
    return update


def _progress_extend(pbar_signals, total):
    """Create the callback of a job that adds steps to the total of the progress bar.

    Args:
        pbar_signals: The signals of the napari progress bar.
        total: The total of the progress bar before the first call.

    Returns:
        The function that adds a number of steps to the total.
    """
    def extend(n):
        nonlocal total
        total += n
        pbar_signals.pbar_total.emit(total)
    return extend


def _job_running():
    """Check if a background job runs.

    If a job runs, the function tells the user to wait.

    Returns:
        Whether a job runs.
    """
    if AnnotatorState().job is None:
        return False
    show_info(JOB_RUNNING_MESSAGE)
    return True


def _run_after_job(callback):
    """Call a function in the main thread when the running background job finishes.

    The job calls the function also after an error or a cancel. `on_done` of the job runs first.
    It can start a new job, so the function must check again whether a job runs.

    Args:
        callback: The function, without arguments.

    Returns:
        Whether a job runs. If no job runs, the function does not call `callback`.
    """
    job = AnnotatorState().job
    if job is None:
        return False
    job.finished.connect(callback)
    return True


def _dock_panel(widget):
    """Find the panel in the dock widget that holds the widget.

    Args:
        widget: The widget.

    Returns:
        The panel, or the widget itself if no dock widget holds it.
    """
    panel = widget
    while panel.parentWidget() is not None:
        if isinstance(panel.parentWidget(), QtWidgets.QDockWidget):
            return panel
        panel = panel.parentWidget()
    return widget


def _job_buttons(panel):
    """Find the buttons that a job disables: the enabled push buttons of the panel.

    The headers of the collapsible sections stay enabled, so that the user can open the settings.

    Args:
        panel: The panel, from `_dock_panel`.

    Returns:
        The buttons.
    """
    buttons = panel.findChildren(QtWidgets.QPushButton)
    if isinstance(panel, QtWidgets.QPushButton):
        buttons.append(panel)
    return [button for button in buttons if button.isEnabled() and not isinstance(button.parentWidget(), QCollapsible)]


def _start_job(widget, work, on_done=None, viewer=None):
    """Run a long computation in a background thread, so that the GUI stays responsive.

    Only one job runs at a time. Call `_job_running` before you call this function. The function
    disables the buttons of the panel until the job finishes, so that they cannot start a second job.
    The settings stay enabled. Thus read the settings before the job starts, not in `work`. If the job
    raises an error, the worker raises it again in the main thread. If the user closes napari or the
    panel, the job stops at its next progress update.

    The worker comes from superqt. napari keeps each of its own workers in the task list of the window,
    and with it all the data of the job, until the window closes.

    Args:
        widget: The widget that starts the job.
        work: The computation. It runs in the background thread. Thus it must not use Qt widgets, napari
            layers or the settings of the widgets.
        on_done: The function that gets the result of the computation in the main thread. The worker
            calls it only if the computation succeeds. It can start a new job.
        viewer: The napari viewer. Its activity dock shows the progress while the job runs.

    Returns:
        The worker that runs the job.
    """
    state = AnnotatorState()
    panel = _dock_panel(widget)
    buttons = _job_buttons(panel)
    for button in buttons:
        button.setEnabled(False)
    restore_activity_dock = (lambda: None) if viewer is None else _show_activity_dock(viewer)

    def errored(error):
        if not isinstance(error, JobCancelled):
            raise error

    def warned(warning):
        # The worker drops the warnings of the job if no slot gets them. Ignore those of other packages.
        message, _, filename = warning[:3]
        if Path(util.__file__).parent in Path(filename).parents:
            show_warning(str(message))

    CANCEL_JOB.clear()
    app = QtWidgets.QApplication.instance()
    app.aboutToQuit.connect(CANCEL_JOB.set)
    panel.destroyed.connect(CANCEL_JOB.set)
    worker = create_worker(work, _connect={"errored": errored, "warned": warned}, _start_thread=False)
    released = []

    def release():
        if released:
            return
        released.append(True)
        state.job = None
        app.aboutToQuit.disconnect(CANCEL_JOB.set)
        # The user can close the window while the job runs.
        try:
            panel.destroyed.disconnect(CANCEL_JOB.set)
            restore_activity_dock()
            for button in buttons:
                button.setEnabled(True)
        except RuntimeError:
            pass

    def returned(result):
        # Release the buttons first, so that 'on_done' can start the next job.
        release()
        if on_done is not None:
            on_done(result)

    worker.returned.connect(returned)
    worker.finished.connect(release)
    state.job = worker
    worker.start()
    return worker


def _show_activity_dock(viewer):
    """Open the napari activity dock, which shows the progress bars, during a run.

    This function uses private napari API. If that API is missing, the function does nothing.

    Args:
        viewer: The napari viewer or its PublicOnlyProxy.

    Returns:
        A function that closes the dock again if the dock was closed before.
    """
    # A plugin widget gets a PublicOnlyProxy viewer, which warns on each private attribute access.
    viewer = getattr(viewer, "__wrapped__", viewer)
    try:
        window = viewer.window._qt_window
        if not window._activity_dialog.isHidden():
            return lambda: None
        window.statusBar()._toggle_activity_dock(True)
    except AttributeError:
        return lambda: None
    return lambda: window.statusBar()._toggle_activity_dock(False)


def _reset_tracking_state(viewer):
    """Reset the tracking state.

    This helper function is needed by the widgets clear_track and by commit_track.
    """
    state = AnnotatorState()

    # Reset the lineage and track id.
    state.current_track_id = 1
    state.lineage = {1: []}

    # Reset the layer properties.
    viewer.layers["point_prompts"].property_choices["track_id"] = ["1"]
    viewer.layers["prompts"].property_choices["track_id"] = ["1"]

    # Reset the track_state menu and the choices in the track_id menu (prompt, track_state, track_id).
    state.annotator._tracking_widget[1].value = "track"
    state.annotator._tracking_widget[2].value = "1"
    state.annotator._tracking_widget[2].choices = ["1"]


#
# Widgets implemented with magicgui.
#


@magic_factory(call_button="Clear Annotations [Shift + C]")
def clear(viewer: "napari.viewer.Viewer") -> None:
    """Widget for clearing the current annotations.

    Args:
        viewer: The napari viewer.
    """
    vutil.clear_annotations(viewer)

    # Perform garbage collection.
    gc.collect()


@magic_factory(call_button="Clear Annotations [Shift + C]")
def clear_volume(
    viewer: "napari.viewer.Viewer", all_slices: bool = True
) -> None:
    """Widget for clearing the current annotations in 3D.

    Args:
        viewer: The napari viewer.
        all_slices: Choose whether to clear the annotations for all or only the current slice.
    """
    state = AnnotatorState()

    if all_slices:
        vutil.clear_annotations(viewer)
    else:
        i = vutil.current_slice(viewer, viewer.layers["current_object"])
        vutil.clear_annotations_slice(viewer, i=i)

    # If this is a SAM2 promptable segmentation workflow,
    # reset the prompts after the user clicks 'clear annotations'.
    if state.interactive_segmenter is not None:
        state.interactive_segmenter.reset_predictor()

    # Perform garbage collection.
    gc.collect()


@magic_factory(call_button="Clear Annotations [Shift + C]")
def clear_track(
    viewer: "napari.viewer.Viewer", all_frames: bool = True
) -> None:
    """Widget for clearing all tracking annotations and state.

    Args:
        viewer: The napari viewer.
        all_frames: Choose whether to clear the annotations for all or only the current frame.
    """
    if all_frames:
        vutil.clear_annotations(viewer)
        _reset_tracking_state(viewer)
    else:
        i = vutil.current_slice(viewer, viewer.layers["current_object"])
        vutil.clear_annotations_slice(viewer, i=i)

    # Perform garbage collection.
    gc.collect()


def _mask_matched_objects(seg, prev_seg, preservation_threshold):
    prev_ids = np.unique(prev_seg)
    ovlp = segmentation_overlap(prev_seg, seg)

    mask_ids, prev_mask_ids = [], []
    for prev_id in prev_ids:
        ovlp_table = ovlp.overlaps_for_label_a(prev_id)
        seg_ids, overlaps = ovlp_table["label"], ovlp_table["count"]
        if seg_ids[0] != 0 and overlaps[0] >= preservation_threshold:
            mask_ids.append(seg_ids[0])
            prev_mask_ids.append(prev_id)

    preserve_mask = np.logical_or(np.isin(seg, mask_ids), np.isin(prev_seg, prev_mask_ids))
    return preserve_mask


def _commit_impl(viewer, layer, preserve_mode, preservation_threshold):
    state = AnnotatorState()

    # Check whether all layers exist as expected or create new ones automatically.
    state.annotator._require_layers(layer_choices=[layer, "committed_objects"])

    # Cast the dtype of the segmentation we work with correctly.
    # Otherwise we run into type conversion errors later.
    dtype = viewer.layers["committed_objects"].data.dtype
    seg = viewer.layers[layer].data.astype(dtype)
    shape = seg.shape

    # We parallelize these operations because they take quite long for large volumes.

    # Compute the max id in the commited objects.
    # id_offset = int(viewer.layers["committed_objects"].data.max())
    full_shape = viewer.layers["committed_objects"].data.shape
    id_offset = int(
        elf.parallel.max(
            viewer.layers["committed_objects"].data,
            block_shape=util.get_block_shape(full_shape),
        )
    )

    # Compute the mask for the current object.
    # mask = seg != 0
    mask = np.zeros(seg.shape, dtype="bool")
    mask = elf.parallel.apply_operation(seg, 0, np.not_equal, out=mask, block_shape=util.get_block_shape(shape))
    if preserve_mode != "none":
        prev_seg = viewer.layers["committed_objects"].data
        # The mode 'pixels' corresponds to a naive implementation where only committed pixels are preserved.
        preserve_mask = prev_seg != 0
        # If the preserve mask is empty we don't need to do anything else here, because we don't have prev objects.
        if preserve_mask.sum() != 0:
            # In the mode 'objects' we preserve committed objects instead, by comparing the overlaps
            # of already committed and newly committed objects.
            if preserve_mode == "objects":
                preserve_mask = _mask_matched_objects(seg, prev_seg, preservation_threshold)
            mask[preserve_mask] = 0

    # Write the current object to committed objects.
    seg[mask] += id_offset
    viewer.layers["committed_objects"].data[mask] = seg[mask]
    viewer.layers["committed_objects"].refresh()

    # If this is a SAM2 promptable segmentation workflow, reset the prompts after the user clicks commit.
    if state.interactive_segmenter is not None:
        state.interactive_segmenter.reset_predictor()

    return id_offset, seg, mask


def _get_auto_segmentation_options(state, object_ids):
    # The parameters of a run depend on the mode, so the widget reports them.
    widget = state.widgets["autosegment"]

    segmentation_options = {
        "object_ids": [int(object_id) for object_id in object_ids]
    }
    segmentation_options.update(widget.commit_settings())

    return segmentation_options


def _get_promptable_segmentation_options(state, object_ids):
    segmentation_options = {
        "object_ids": [int(object_id) for object_id in object_ids]
    }
    return segmentation_options, False


def _commit_to_file(path, viewer, layer, seg, mask, extra_attrs=None):
    # NOTE: zarr-python is quite inefficient and writes empty blocks.
    # So we have to use z5py here.

    # Deal with issues z5py has with empty folders and require the json.
    if os.path.exists(path):
        required_json = os.path.join(path, ".zgroup")
        if not os.path.exists(required_json):
            with open(required_json, "w") as f:
                json.dump({"zarr_format": 2}, f)

    f = z5py.ZarrFile(path, "a")
    state = AnnotatorState()

    def _save_signature(f, data_signature):
        embeds = state.widgets["embeddings"]
        tile_shape, halo = _process_tiling_inputs(embeds.tile_x, embeds.tile_y, embeds.halo_x, embeds.halo_y)
        signature = util._get_embedding_signature(
            input_=None,  # We don't need this because we pass the data signature.
            predictor=state.predictor,
            tile_shape=tile_shape,
            halo=halo,
            data_signature=data_signature,
        )
        for key, val in signature.items():
            f.attrs[key] = val

    # If the data signature is saved in the file already,
    # then we check if saved data signature and data signature of our image agree.
    # If not, this file was used for committing objects from another file.
    if "data_signature" in f.attrs:
        saved_signature = f.attrs["data_signature"]
        current_signature = state.data_signature
        if saved_signature != current_signature:  # Signatures disagree.
            msg = f"The commit_path {path} was already used for saving annotations for different image data:\n"
            msg += f"The data signatures are different: {saved_signature} != {current_signature}.\n"
            msg += "Press 'Ok' to remove the data already stored in that file and continue annotation.\n"
            msg += "Otherwise please select a different file path."
            skip_clear = _generate_message("info", msg)
            if skip_clear:
                return
            else:
                f = z5py.ZarrFile(path, "w")
                _save_signature(f, current_signature)
    # Otherwise (data signature not saved yet), write the current signature.
    else:
        _save_signature(f, state.data_signature)

    # Write the segmentation.
    full_shape = viewer.layers["committed_objects"].data.shape
    block_shape = util.get_block_shape(full_shape)
    ds = f.require_dataset(
        "committed_objects",
        shape=full_shape,
        chunks=block_shape,
        compression="gzip",
        dtype=seg.dtype,
    )
    ds.n_threads = mp.cpu_count()
    data = ds[:]
    data[mask] = seg[mask]
    ds[:] = data

    # Write additional information to attrs.
    if extra_attrs is not None:
        f.attrs.update(extra_attrs)

    # Get the commit history and the objects that are being commited.
    commit_history = f.attrs.get("commit_history", [])
    object_ids = np.unique(seg[mask])

    # We committed an automatic segmentation.
    if layer == "auto_segmentation":
        # Save the settings of the segmentation widget.
        segmentation_options = _get_auto_segmentation_options(state, object_ids)
        commit_history.append({"auto_segmentation": segmentation_options})

        # Write the commit history.
        f.attrs["commit_history"] = commit_history

        # If we run commit from the automatic segmentation we don't have
        # any prompts and so don't need to commit anything else.
        return

    segmentation_options, is_tracking = _get_promptable_segmentation_options(state, object_ids)
    commit_history.append({"current_object": segmentation_options})

    def write_prompts(
        object_id, prompts, point_prompts, point_labels, track_state=None
    ):
        g = f.create_group(f"prompts/{object_id}")
        if prompts is not None and len(prompts) > 0:
            data = np.array(prompts)
            g.create_dataset("prompts", data=data, shape=data.shape, chunks=data.shape)
        if point_prompts is not None and len(point_prompts) > 0:
            g.create_dataset("point_prompts", data=point_prompts, shape=data.shape, chunks=point_prompts.shape)
            ds = g.create_dataset("point_labels", data=point_labels, shape=data.shape, chunks=point_labels.shape)
            if track_state is not None:
                ds.attrs["track_state"] = track_state.tolist()

    # Get the prompts from the layers.
    prompts = viewer.layers["prompts"].data
    point_layer = viewer.layers["point_prompts"]
    point_prompts = point_layer.data
    point_labels = point_layer.properties["label"]
    if len(point_prompts) > 0:
        point_labels = np.array([1 if label == "positive" else 0 for label in point_labels])
        assert len(point_prompts) == len(
            point_labels
        ), f"Number of point prompts and labels disagree: {len(point_prompts)} != {len(point_labels)}"

    # Commit the prompts for all the objects in the commit.
    if len(object_ids) == 1:  # We only have a single object.
        write_prompts(object_ids[0], prompts, point_prompts, point_labels)

    elif (
        is_tracking
    ):  # We have multiple objects from tracking a lineage with divisions.
        track_ids_points = np.array(point_layer.properties["track_id"])
        track_ids_prompts = np.array(viewer.layers["prompts"].properties["track_id"])

        unique_track_ids = np.unique(track_ids_points)
        assert len(unique_track_ids) == len(object_ids)
        track_state = np.array(point_layer.properties["state"])
        for track_id, object_id in zip(unique_track_ids, object_ids):
            this_prompts = (
                None
                if len(prompts) == 0
                else prompts[track_ids_prompts == track_id]
            )
            point_mask = track_ids_points == track_id
            this_points, this_labels, this_track_state = (
                point_prompts[point_mask],
                point_labels[point_mask],
                track_state[point_mask],
            )
            write_prompts(object_id, this_prompts, this_points, this_labels, track_state=this_track_state)

    else:  # We have multiple objects, which are the result from batched interactive segmentation.
        # Note: we can't match exact object ids to their prompts, for batched segmentation.
        # We first write the objects from box prompts, then from point prompts.
        n_prompts, n_points = len(prompts), len(point_prompts)
        assert n_prompts + n_points == len(
            object_ids
        ), f"Number of prompts and objects disagree: {n_prompts} + {n_points} != {len(object_ids)}"
        for i, object_id in enumerate(object_ids):
            if i < n_prompts:
                this_prompts, this_points, this_labels = (
                    prompts[i : i + 1],  # noqa
                    None,
                    None,
                )
            else:
                j = i - n_prompts
                this_prompts, this_points, this_labels = (
                    None,
                    point_prompts[j : j + 1],  # noqa
                    point_labels[j : j + 1],  # noqa
                )
            write_prompts(object_id, this_prompts, this_points, this_labels)

    # Write the commit history.
    f.attrs["commit_history"] = commit_history


def _call_button_tooltip(widget_type, name):
    # Returns a magic_factory 'widget_init' that sets the call button's tooltip (magicgui call buttons
    # cannot be given a tooltip via the decorator directly).
    def _init(widget):
        widget.call_button.tooltip = get_tooltip(widget_type, name)
    return _init


@magic_factory(
    call_button="Commit [C]",
    widget_init=_call_button_tooltip("commit", "commit_button"),
    layer={
        "choices": ["current_object", "auto_segmentation"],
        "tooltip": get_tooltip("commit", "layer"),
    },
    preserve_mode={
        "choices": ["objects", "pixels", "none"],
        "tooltip": get_tooltip("commit", "preserve_mode"),
    },
    commit_path={"mode": "d", "tooltip": get_tooltip("commit", "commit_path")},
)
def commit(
    viewer: "napari.viewer.Viewer",
    layer: str = "current_object",
    preserve_mode: str = "pixels",
    preservation_threshold: float = 0.75,
    commit_path: Optional[Path] = None,
) -> None:
    """Widget for committing the segmented objects from automatic or interactive segmentation.

    Args:
        viewer: The napari viewer.
        layer: Select the layer to commit. Can be either 'current_object' to commit interacitve segmentation results.
            Or 'auto_segmentation' to commit automatic segmentation results.
            The annotator selects the layer of the last segmentation. The user can change it.
        preserve_mode: The mode for preserving already committed objects, in order to prevent over-writing
            them by a new commit. Supports the modes 'objects', which preserves on the object level,
            'pixels', which preserves on the pixel-level and is the default, or 'none', which does not
            preserve commited objects.
        preservation_threshold: The overlap threshold for preserving objects. This is only used if
            preservation_mode is set to 'objects'.
        commit_path: Select a file path where the committed results and prompts will be saved.
            This feature is not implemented yet and will be supported in a future release.
    """
    # Saving committed results to file is not supported yet.
    if commit_path is not None:
        raise NotImplementedError(
            "Saving committed results to 'commit_path' is not supported yet and will be added in a future release."
        )

    # In the mask refinement mode, the corrected objects also go back to their label layers.
    interactive = (AnnotatorState().widgets or {}).get("interactive")
    if layer == "current_object" and getattr(interactive, "mask_refinement", False):
        interactive.write_masks_back()

    # Commit the segmentation layer.
    _commit_impl(viewer, layer, preserve_mode, preservation_threshold)

    if layer == "current_object":
        vutil.clear_annotations(viewer)
    else:
        viewer.layers["auto_segmentation"].data = np.zeros(
            viewer.layers["auto_segmentation"].data.shape, dtype="uint32"
        )
        viewer.layers["auto_segmentation"].refresh()
        _select_layer(viewer, "committed_objects")

    # Perform garbage collection
    gc.collect()


@magic_factory(
    call_button="Commit [C]",
    widget_init=_call_button_tooltip("commit", "commit_button"),
    layer={
        "choices": ["current_object", "auto_segmentation"],
        "tooltip": get_tooltip("commit", "layer"),
    },
    preserve_mode={
        "choices": ["objects", "pixels", "none"],
        "tooltip": get_tooltip("commit", "preserve_mode"),
    },
    commit_path={"mode": "d", "tooltip": get_tooltip("commit", "commit_path")},
)
def commit_track(
    viewer: "napari.viewer.Viewer",
    layer: str = "current_object",
    preserve_mode: str = "pixels",
    preservation_threshold: float = 0.75,
    commit_path: Optional[Path] = None,
) -> None:
    """Widget for committing the objects from interactive tracking.

    Args:
        viewer: The napari viewer.
        layer: Select the layer to commit. Can be either 'current_object' to commit interacitve segmentation results.
            Or 'auto_segmentation' to commit automatic segmentation results.
            The annotator selects the layer of the last segmentation. The user can change it.
        preserve_mode: The mode for preserving already committed objects, in order to prevent over-writing
            them by a new commit. Supports the modes 'objects', which preserves on the object level,
            'pixels', which preserves on the pixel-level and is the default, or 'none', which does not
            preserve commited objects.
        preservation_threshold: The overlap threshold for preserving objects. This is only used if
            preservation_mode is set to 'objects'.
        commit_path: Select a file path where the committed results and prompts will be saved.
            This feature is still experimental.
    """
    # Commit the segmentation layer.
    id_offset, seg, mask = _commit_impl(viewer, layer, preserve_mode, preservation_threshold)

    # Update the lineages: the ones of the automatic tracking, or the single one of the interactive tracking.
    state = AnnotatorState()
    if layer == "auto_segmentation":
        if state.auto_lineages is None:
            # A segmentation without tracking: every object is a track of its own, without divisions.
            lineage = {int(object_id): [] for object_id in np.unique(seg[mask]) if object_id != 0}
            if lineage:
                state.committed_lineages.append(lineage)
        else:
            state.committed_lineages.extend(
                {parent + id_offset: [child + id_offset for child in children] for parent, children in lineage.items()}
                for lineage in state.auto_lineages
            )
    else:
        state.committed_lineages.append({
            parent + id_offset: [child + id_offset for child in children]
            for parent, children in state.lineage.items()
        })

    if commit_path is not None:
        _commit_to_file(
            commit_path,
            viewer,
            layer,
            seg,
            mask,
            extra_attrs={"committed_lineages": state.committed_lineages},
        )

    if layer == "current_object":
        vutil.clear_annotations(viewer)
    else:
        # Clear the committed result, so that it is not committed a second time.
        state.auto_lineages = None
        viewer.layers["auto_segmentation"].data = np.zeros(
            viewer.layers["auto_segmentation"].data.shape, dtype="uint32"
        )
        viewer.layers["auto_segmentation"].refresh()

    _update_tracks_layer(viewer)

    # Reset the interactive tracking state, which an automatic result does not use.
    if layer == "current_object":
        _reset_tracking_state(viewer)

    # Perform garbage collection.
    gc.collect()


def _update_tracks_layer(viewer):
    """Create, update or remove the tracks layer, so that it matches the committed lineages."""
    layer_name = "tracks"
    lineages = AnnotatorState().committed_lineages
    if not lineages:
        if layer_name in viewer.layers:
            viewer.layers.remove(layer_name)
        return
    segmentation = viewer.layers["committed_objects"].data
    track_data, parent_graph = get_napari_track_data(segmentation, lineages)
    if layer_name in viewer.layers:
        layer = viewer.layers[layer_name]
        layer.data = track_data
        layer.graph = parent_graph
    else:
        viewer.add_tracks(track_data, name=layer_name, graph=parent_graph)


@magic_factory(
    call_button="Export",
    widget_init=_call_button_tooltip("annotator_tracking", "export_button"),
    export_format={"choices": ["CTC", "GEFF", "TrackMate XML"]},
    export_folder={"mode": "d"},  # choose a directory
)
def export_track(
    viewer: "napari.viewer.Viewer",
    export_format: str = "CTC",
    export_folder: Path = Path.cwd(),
) -> None:
    """Widget for exporting the committed tracking result.

    Args:
        viewer: The napari viewer.
        export_format: The tracking export format. Supports 'CTC', 'GEFF' and 'TrackMate XML'.
        export_folder: The folder where the export is written. By default the current working directory is used.
    """
    if "committed_objects" not in viewer.layers or viewer.layers["committed_objects"].data.max() == 0:
        _generate_message("error", "There are no committed tracking results to export yet.")
        return

    segmentation = viewer.layers["committed_objects"].data
    lineages = AnnotatorState().committed_lineages
    if export_format == "CTC":
        export_tracking_result_to_ctc(segmentation, lineages, export_folder)
        show_info(f"Exported the tracking result to CTC format in '{export_folder}'.")
    elif export_format == "GEFF":
        export_path = export_tracking_result_to_geff(segmentation, lineages, export_folder)
        show_info(f"Exported the tracking result to GEFF format in '{export_path}'.")
    elif export_format == "TrackMate XML":
        export_path = export_tracking_result_to_trackmate_xml(segmentation, lineages, export_folder)
        show_info(f"Exported the tracking result to TrackMate XML format in '{export_path}'.")
    else:
        _generate_message("error", f"Unsupported tracking export format: {export_format}.")


def create_prompt_menu(
    points_layer, labels, menu_name="prompt", label_name="label", linked_layers=None, viewer=None,
):
    """Create a menu that keeps point and optional shape prompt labels synchronized."""
    prompt_layers = [points_layer] + ([] if linked_layers is None else list(linked_layers))
    label_menu = ComboBox(label=menu_name, choices=labels, tooltip=get_tooltip("prompt_menu", "labels"))
    label_widget = Container(widgets=[label_menu])

    def update_label_menu(event):
        new_label = str(event.source.current_properties[label_name][0])
        if new_label != label_menu.value:
            label_menu.value = new_label

    for layer in prompt_layers:
        layer.events.current_properties.connect(update_label_menu)

    def label_changed(new_label):
        for layer in prompt_layers:
            if label_name == "label":
                # Only the layer in use relabels its selected scribbles, see 'relabels_selection'.
                vutil.set_prompt_label(layer, new_label, relabel_selected=vutil.relabels_selection(layer, viewer))
            else:
                current_properties = layer.current_properties
                current_properties[label_name] = np.array([new_label])
                layer.current_properties = current_properties
                layer.refresh_colors()

    label_menu.changed.connect(label_changed)

    return label_widget


@magic_factory(
    call_button="Update Settings",
    cache_directory={"mode": "d"},  # choose a directory
    widget_init=lambda widget: _make_panel(widget.native),
)
def settings_widget(
    cache_directory: Optional[Path] = util.get_cache_directory(),
) -> None:
    """Widget to update global micro_sam settings.

    Args:
        cache_directory: Select the path for the micro_sam cache directory. `$HOME/.cache/micro_sam`.
    """
    os.environ["MICROSAM_CACHEDIR"] = str(cache_directory)
    print(f"micro-sam cache directory set to: {cache_directory}")


def _generate_message(message_type: str, message: str) -> bool:
    """
    Displays a message dialog based on the provided message type.

    Args:
        message_type: The type of message to display. Valid options are:
            - "error": Displays a critical error message with an "Ok" button.
            - "info": Displays an informational message in a separate dialog box.
                 The user can dismiss it by either clicking "Ok" or closing the dialog.
        message: The message content to be displayed in the dialog.

    Returns:
        A flag indicating whether the user aborted the operation based on the
        message type. This flag is only set for "info" messages where the user
        can choose to cancel (rejected).

    Raises:
        ValueError: If an invalid message type is provided.
    """
    # Set button text and behavior based on message type
    if message_type == "error":
        QtWidgets.QMessageBox.critical(None, "Error", message, QtWidgets.QMessageBox.Ok)
        abort = True
        return abort
    elif message_type == "info":
        info_dialog = InfoDialog(title="Validation Message", message=message)
        result = info_dialog.exec_()
        if result == QtWidgets.QDialog.Rejected:  # Check for cancel
            abort = True  # Set flag directly in calling function
            return abort
    else:
        raise ValueError(f"Invalid message type {message_type}")


def _ask_load_or_recompute(message: str) -> str:
    """Ask the user whether to load existing embeddings or recompute them.

    Returns 'load', 'recompute' or 'cancel'.
    """
    dialog = InfoDialog(title="Existing embeddings found", message=message, buttons=("Load", "Recompute", "Cancel"))
    dialog.exec_()
    return {"Load": "load", "Recompute": "recompute"}.get(dialog.clicked_label, "cancel")


def _validate_embeddings(viewer: "napari.viewer.Viewer"):
    state = AnnotatorState()
    if state.image_embeddings is None:
        msg = "Image embeddings are not yet computed. Press 'Compute Embeddings' to compute them for your image."
        return _generate_message("error", msg)
    else:
        return False

    # This code is for checking the data signature of the current image layer and the data signature
    # of the embeddings. However, the code has some disadvantages, for example assuming the position of the
    # image layer and also having to compute the data signature every time.
    # That's why we are not using this for now, but may want to revisit this in the future. See:
    # https://github.com/computational-cell-analytics/micro-sam/issues/504

    # embeddings_save_path = state.embedding_path
    # embedding_data_signature = None
    # image = None
    # if isinstance(viewer.layers[0], napari.layers.Image):  # Assuming the image layer is at index 0
    #     image = viewer.layers[0]
    # else:
    #     # Handle the case where the first layer isn't an Image layer
    #     raise ValueError("Expected an Image layer in viewer.layers")
    # img_signature = util._compute_data_signature(image.data)
    # if embeddings_save_path is not None:
    #     # Check for existing embeddings
    #     if os.listdir(embeddings_save_path):
    #         try:
    #             with zarr.open(embeddings_save_path, "a") as f:
    #                 # If data_signature exists, compare and return validation message
    #                 if "data_signature" in f.attrs:
    #                     embedding_data_signature = f.attrs["data_signature"]
    #         except RuntimeError as e:
    #             val_results = {
    #                 "message_type": "error",
    #                 "message": f"Failed to load image embeddings: {e}"
    #             }
    #     else:
    #         val_results = {"message_type": "info", "message": "No existing embeddings found at the specified path."}
    # else:  # load from state object
    #     embedding_data_signature = state.data_signature
    # # compare image data signature with embedding data signature
    # if img_signature != embedding_data_signature:
    #     val_results = {
    #         "message_type": "error",
    #         "message": f"The embeddings don't match with the image: {img_signature} {embedding_data_signature}"
    #     }
    # else:
    #     val_results = None
    # if val_results:
    #     return _generate_message(val_results["message_type"], val_results["message"])
    # else:
    #     return False


def _validation_window_for_missing_layer(layer_choice):
    if layer_choice == "committed_objects":
        msg = "The 'committed_objects' layer to commit masks is missing. Please try to commit again."
    else:
        msg = f"The '{layer_choice}' layer to commit is missing. Please re-annotate and try again."

    return _generate_message(message_type="error", message=msg)


def _remove_prompts_outside_image(viewer: "napari.viewer.Viewer") -> None:
    """Remove the prompts outside of the image and tell the user about it."""
    n_removed = vutil.remove_prompts_outside_image(viewer)
    if n_removed > 0:
        show_info(f"The annotator removed {n_removed} prompt(s) outside of the image.")


def _validate_layers(
    viewer: "napari.viewer.Viewer", automatic_segmentation: bool = False
) -> bool:
    # Check whether all layers exist as expected or create new ones automatically.
    state = AnnotatorState()
    state.annotator._require_layers()

    if not automatic_segmentation:
        _remove_prompts_outside_image(viewer)
        # Check prompts layer.
        if (
            len(viewer.layers["prompts"].data) == 0
            and len(viewer.layers["point_prompts"].data) == 0
        ):
            msg = "No prompts were given. Please provide prompts to run interactive segmentation."
            return _generate_message("error", msg)
        else:
            return False


def _embeddings_are_tiled(state):
    """Whether the current embeddings are tiled (tiled embeddings have a top-level 'input_size' of None)."""
    return state.image_embeddings is not None and state.image_embeddings.get("input_size") is None


def _bound_z_range_by_stops(prompted_slices, stop_slices, n_slices, z_range=None):
    """Bound the propagation range by the stop annotations (a lone negative point) of a volume.

    A stop below all prompted slices ends the object below, a stop above all prompted slices ends it
    above. The stop slice itself stays empty. A stop between prompted slices does not bound the range.

    Args:
        prompted_slices: The slices carrying a segmentation prompt.
        stop_slices: The slices carrying a stop annotation.
        n_slices: The number of slices in the volume.
        z_range: The inclusive (z_min, z_max) range selected by the user, or None for the full volume.

    Returns:
        The inclusive (z_min, z_max) propagation range, or None for the full volume.
        The stop slices between the prompted slices.
    """
    if not stop_slices or not prompted_slices:
        return z_range, []

    z_first, z_last = min(prompted_slices), max(prompted_slices)
    lower = [z for z in stop_slices if z < z_first]
    upper = [z for z in stop_slices if z > z_last]
    between = sorted(z for z in stop_slices if z_first <= z <= z_last)
    if not lower and not upper:
        return z_range, between

    z_min, z_max = (0, n_slices - 1) if z_range is None else z_range
    if lower:
        z_min = max(z_min, max(lower) + 1)
    if upper:
        z_max = min(z_max, min(upper) - 1)
    return (z_min, z_max), between


def _mask_to_box(mask):
    """Return the (y0, x0, y1, x1) box of a mask. An empty mask has a box that is never the nearest one."""
    ys, xs = np.nonzero(mask)
    return np.array([ys.min(), xs.min(), ys.max(), xs.max()]) if len(ys) else np.full(4, np.inf)


def _get_segmenter_view_shape(segmenter, shape):
    """Return the in-plane shape that the model of a volume segmenter sees at once."""
    from micro_sam.v2.prompt_based_segmentation import _get_view_shape
    return _get_view_shape(shape, getattr(segmenter, "tile_shape", None), getattr(segmenter, "halo", None))


def _plan_volume_prompts(merged_prompts, shape_prompts, is_batched, view_shape):
    """Plan every prompt push of a volume segmentation round, in the order they must be pushed.

    Shapes come first: SAM2 requires a box before any point on the same object and frame, so pushing
    the shapes ahead of the points lets a shape and its correction points combine regardless of the
    order they were drawn in.

    In batched mode each box, mask and positive point is an object of its own, drawing ids from one
    shared counter, and a negative point corrects the objects near to it on its slice. In standard
    mode every prompt feeds the single object the segmenter defaults to.

    Args:
        merged_prompts: Per-slice '(points, labels)', including the points a scribble expands into.
        shape_prompts: Per-slice '(boxes, masks)', with the rectangles separated from the filled shapes.
        is_batched: Whether each positive prompt defines an object of its own.
        view_shape: The in-plane shape that the model sees at once, see `assign_negative_points`.

    Returns:
        The pushes as '(kind, frame_id, object_ids, payload)' tuples. The payload is '(points, labels)'
        for a point push and the list of shapes otherwise; 'object_ids' is None in standard mode.
    """
    from micro_sam.v2.prompt_based_segmentation import assign_negative_points

    if not is_batched:
        plan = [
            (kind, frame_id, None, shapes)
            for frame_id, frame_shapes in shape_prompts.items()
            for kind, shapes in zip(("box", "mask"), frame_shapes) if shapes
        ]
        return plan + [("point", frame_id, None, prompts) for frame_id, prompts in merged_prompts.items()]

    # The negative points of each object, per slice: the positive points first, then the boxes and the masks.
    frame_positives, frame_negatives = {}, {}
    for frame_id in {**shape_prompts, **merged_prompts}:
        points, labels = merged_prompts.get(frame_id, (np.zeros((0, 2)), np.zeros(0, dtype=int)))
        boxes, masks = shape_prompts.get(frame_id, ([], []))
        frame_positives[frame_id] = points[labels == 1]
        frame_negatives[frame_id] = assign_negative_points(
            points[labels != 1], frame_positives[frame_id],
            list(boxes) + [_mask_to_box(mask) for mask in masks], view_shape,
        )

    plan = []
    object_id = 0
    for frame_id, (boxes, masks) in shape_prompts.items():
        shape_negatives = iter(frame_negatives[frame_id][len(frame_positives[frame_id]):])
        for kind, shapes in (("box", boxes), ("mask", masks)):
            if not shapes:
                continue
            ids = list(range(object_id + 1, object_id + 1 + len(shapes)))
            object_id += len(shapes)
            plan.append((kind, frame_id, ids, shapes))
            for obj_id, negatives in zip(ids, shape_negatives):
                if len(negatives):
                    labels = np.zeros(len(negatives), dtype=int)
                    plan.append(("point", frame_id, [obj_id] * len(negatives), (negatives, labels)))

    for frame_id in merged_prompts:
        for positive, negatives in zip(frame_positives[frame_id], frame_negatives[frame_id]):
            object_id += 1
            points = np.concatenate([positive[None], negatives])
            labels = np.array([1] + [0] * len(negatives))
            plan.append(("point", frame_id, [object_id] * len(points), (points, labels)))

    return plan


def _volume_prompt_signatures(plan):
    """Hashable descriptors of every planned push, used to detect prompts changed since the last run.

    The object id is part of the signature. 'sync_prompt_state' keeps the persistent SAM2 state when
    the new prompt set is a superset of the previous one, and the routing is what makes that safe:
    adding a box renumbers the objects of every prompt behind it, so without the id an unchanged point
    would be replayed into a different object and corrupt the state it is deduplicated against.
    """
    signatures = set()
    for kind, frame_id, object_ids, payload in plan:
        if kind == "point":
            points, labels = payload
            ids = [1] * len(points) if object_ids is None else object_ids
            for (y, x), label, obj_id in zip(points, labels, ids):
                signatures.add(("point", obj_id, frame_id, round(float(y)), round(float(x)), int(label)))
            continue
        ids = [1] * len(payload) if object_ids is None else object_ids
        for shape, obj_id in zip(payload, ids):
            if kind == "box":
                signatures.add(("box", obj_id, frame_id) + tuple(np.round(np.asarray(shape)).astype(int).tolist()))
            else:
                digest = hashlib.sha1(np.ascontiguousarray(shape).tobytes()).hexdigest()
                signatures.add(("mask", obj_id, frame_id, digest))
    return signatures


def _push_volume_prompts(segmenter, plan):
    """Push a planned prompt round; the segmenter skips the prompts already in its persistent state."""
    for kind, frame_id, object_ids, payload in plan:
        if kind == "point":
            points, labels = payload
            segmenter.add_point_prompts(frame_ids=frame_id, points=points, point_labels=labels, object_id=object_ids)
        elif kind == "box":
            segmenter.add_box_prompts(frame_ids=frame_id, boxes=payload, object_id=object_ids)
        else:
            segmenter.add_mask_prompts(frame_ids=frame_id, masks=payload, object_id=object_ids)


def _segment_object_2d(viewer, batched=False):
    """Segment object(s) in 2d for the current prompts.

    This is the shared implementation used by the `segment` widget and the
    `InteractiveSegmentationWidget`.

    Args:
        viewer: The napari viewer.
        batched: Choose if you want to segment multiple objects with point prompts.
    """
    if _validate_embeddings(viewer):
        return None
    if _validate_layers(viewer):
        return None

    shape = viewer.layers["current_object"].data.shape

    # Get the current box, point and open-stroke prompts. Scribbles are encoded through SAM's
    # existing sparse point prompt embeddings, so the predictor interface remains unchanged.
    # 2d has no stop annotation, so a lone negative point stays a normal prompt.
    prompts = vutil.collect_frame_prompts(
        viewer.layers["point_prompts"], viewer.layers["prompts"], shape, with_stop_annotation=False,
    )
    points, labels, boxes, masks = prompts.points, prompts.labels, prompts.boxes, prompts.masks

    have_scribbles = prompts.have_scribbles
    if have_scribbles and not len(boxes) and not np.any(labels == 1):
        msg = "A negative scribble needs a positive point, positive scribble, box or mask prompt."
        return _generate_message("error", msg)

    state = AnnotatorState()
    predictor = state.predictor
    image_embeddings = state.image_embeddings
    if have_scribbles and batched:
        show_info(
            "Batched segmentation is not supported with scribble prompts. "
            "It runs single-object segmentation instead."
        )
        batched = False

    # When the embeddings are tiled (top-level 'input_size' is None), route the prompts to the
    # matching tile and stitch. Otherwise the predictor already holds the single image embedding.
    if image_embeddings is not None and image_embeddings.get("input_size") is None:
        from micro_sam.v2.prompt_based_segmentation import tiled_promptable_segmentation_2d
        seg = tiled_promptable_segmentation_2d(
            predictor=predictor, image_embeddings=image_embeddings,
            points=points, labels=labels, boxes=boxes, masks=masks, batched=batched,
            devices=state.inference_devices,
        )
    else:
        from micro_sam.v2.prompt_based_segmentation import promptable_segmentation_2d
        seg = promptable_segmentation_2d(
            predictor=predictor,
            points=points,
            labels=labels,
            boxes=boxes,
            masks=masks,
            batched=batched,
        )

    # no prompts were given or prompts were invalid, skip segmentation
    if seg is None:
        print("You either haven't provided any prompts or invalid prompts. The segmentation will be skipped.")
        return

    viewer.layers["current_object"].data = seg
    viewer.layers["current_object"].refresh()


@magic_factory(call_button="Segment Object [S]")
def segment(viewer: "napari.viewer.Viewer", batched: bool = False) -> None:
    """Segment object(s) for the current prompts.

    Args:
        viewer: The napari viewer.
        batched: Choose if you want to segment multiple objects with point prompts.
    """
    _segment_object_2d(viewer, batched=batched)


#
# Functionality and widget to compute the image embeddings.
#


def _process_tiling_inputs(tile_shape_x, tile_shape_y, halo_x, halo_y):
    tile_shape = (tile_shape_x, tile_shape_y)
    halo = (halo_x, halo_y)
    # check if tile_shape/halo are not set: (0, 0)
    if all(item in (0, None) for item in tile_shape):
        tile_shape = None
    # check if at least 1 param is given
    elif tile_shape[0] == 0 or tile_shape[1] == 0:
        max_val = max(tile_shape[0], tile_shape[1])
        if max_val < 256:  # at least tile shape >256
            max_val = 256
        tile_shape = (max_val, max_val)
    # if both inputs given, check if smaller than 256
    elif tile_shape[0] != 0 and tile_shape[1] != 0:
        if tile_shape[0] < 256:
            tile_shape = (256, tile_shape[1])  # Create a new tuple
        if tile_shape[1] < 256:
            tile_shape = (
                tile_shape[0],
                256,
            )  # Create a new tuple with modified value
    if all(item in (0, None) for item in halo):
        if tile_shape is not None:
            halo = (0, 0)
        else:
            halo = None
    # check if at least 1 param is given
    elif halo[0] != 0 or halo[1] != 0:
        max_val = max(halo[0], halo[1])
        # don't apply halo if there is no tiling
        if tile_shape is None:
            halo = None
        else:
            halo = (max_val, max_val)
    return tile_shape, halo


class EmbeddingWidget(_WidgetBase):
    # Emitted only after a successful computation.
    embeddings_computed = Signal()

    # Whether to show the CPU info popup for expensive (many-tile / 3D) computations.
    warn_on_cpu = True

    # A tiled 2D image only gets slow on the CPU once it has many tiles. Warn from this many on.
    cpu_warn_tiles = 64

    # Whether to offer the 'cache automatic segmentation state' option (segmentation / tracking only,
    # not the classification tools which have no automatic segmentation).
    supports_state_caching = True

    def __init__(self, parent=None, ndim_choice=False, is_timeseries=False):
        super().__init__(parent=parent)
        # Whether to expose the 'image dimensions' (ndim) override dropdown. Only the segmentation
        # annotator wires it into image normalization, so it is off by default (hidden for tracking
        # and the classifiers, which do not use it).
        self.ndim_choice = ndim_choice
        # The tracking annotator operates on a (T, H, W) timeseries, not a 3D volume. Relabel the
        # embedding progress accordingly (the underlying compute path is the same as for 3D).
        self.is_timeseries = is_timeseries

        # Section 1: the image and model rows.
        section1_layout = QtWidgets.QVBoxLayout()
        section1_layout.addLayout(self._create_image_section())
        # Default to the single-source 'DEFAULT_MODEL' (the 'Microscopy' / 'hvit_t_cells' model);
        # '_create_model_section' derives the synthetic selector string from it when no value is given.
        section1_layout.addLayout(
            self._create_model_section()
        )  # Creates the model family widget section.
        self.layout().addLayout(section1_layout)

        # Section 2: Settings (collapsible).
        self.layout().addWidget(self._create_settings_widget())

        # Enable sensible default tiling when a large image is selected.
        self.image_selection.changed.connect(self._set_default_tiling)
        self._set_default_tiling()

        # Section 3: The button to trigger the embedding computation.
        self.run_button = QtWidgets.QPushButton("Compute Embeddings")
        self.run_button.clicked.connect(self.__call__)
        self.run_button.setToolTip(get_tooltip("embedding", "run_button"))
        self.layout().addWidget(self.run_button)

    def _create_feature_pca_section(self):
        layout = QtWidgets.QHBoxLayout()
        self.feature_pca_button = QtWidgets.QPushButton("Show Features")
        self.feature_pca_button.setToolTip(get_tooltip("embedding", "feature_pca"))
        self.feature_pca_button.clicked.connect(self._show_feature_pca)
        self.feature_pca_upsampling = QtWidgets.QComboBox()
        for method, name in UPSAMPLING_METHODS.items():
            self.feature_pca_upsampling.addItem(name, method)
        self.feature_pca_upsampling.setToolTip(get_tooltip("embedding", "feature_pca_upsampling"))
        layout.addWidget(self.feature_pca_button, stretch=1)
        layout.addWidget(self.feature_pca_upsampling)
        return layout

    def _show_feature_pca(self):
        viewer = napari.current_viewer()
        if _validate_embeddings(viewer):
            return
        state = AnnotatorState()
        try:
            upsampler = state.get_upsampler(self.feature_pca_upsampling.currentData())
        except ImportError as e:
            return _generate_message("error", str(e))
        image_layer = viewer.layers[state.get_image_name(viewer)]
        image = None if upsampler is None else image_layer.data
        pca = compute_feature_pca(state.image_embeddings, state.image_shape, image=image, upsampler=upsampler)
        vutil.show_feature_pca(viewer, pca, image_layer, state.image_shape)

    def _create_image_section(self):
        image_section = QtWidgets.QHBoxLayout()
        layer_label = "Timeseries Layer" if self.is_timeseries else "Image Layer"
        self.image_layer_label = QtWidgets.QLabel(layer_label)
        # self.image_layer_label.setToolTip(get_tooltip("embedding", "image")) #  this adds tooltip to label
        image_section.addWidget(self.image_layer_label)

        # Setting a napari layer in QT, see:
        # https://github.com/pyapp-kit/magicgui/blob/main/docs/examples/napari/napari_combine_qt.py
        self.image_selection = create_widget(annotation=napari.layers.Image)
        self.image_selection.native.setToolTip(get_tooltip("embedding", "image"))
        image_section.addWidget(self.image_selection.native)

        return image_section

    def select_image_layer(self, viewer, image_layer):
        """Select this layer. The user can change the selection to any other image layer of the viewer."""
        # By default, the widget offers the layers of the current viewer until it is docked.
        self.image_selection.choices = lambda widget: [
            layer for layer in viewer.layers if isinstance(layer, napari.layers.Image)
        ]
        self.image_selection.value = image_layer

    def fix_image_layer(self, image_layer):
        """Offer only this layer in the image selection, also after the layers of the viewer change."""
        self.image_selection.choices = lambda widget: [image_layer]

    def _update_model(self, state, model_type, custom_weights):
        """Show the model of the computed embeddings in the widgets.

        Args:
            state: The annotator state.
            model_type: The model type that the embeddings were computed with.
            custom_weights: The path to the custom weights that the embeddings were computed with, or None.
        """
        _model_type = state.predictor.model_type if custom_weights else model_type

        # Show the settings of the computed embeddings. The embedding file, or a change of the user during
        # the job, can make them differ from the widget.
        vutil._sync_embedding_widget(
            self,
            model_type=_model_type,
            save_path=self.embeddings_save_path,
            checkpoint_path=custom_weights,
            device=self.device,
            # Only forward tiling params when tiling is actually enabled. Otherwise '_sync_embedding_widget'
            # would force the tiling dropdown to "yes" using the (always-nonzero) default tile values.
            tile_shape=[self.tile_x, self.tile_y] if self.tiling == "yes" else None,
            halo=[self.halo_x, self.halo_y] if self.tiling == "yes" else None,
        )

        # Provide a detailed message for the model family and model size per chosen combination.
        msg = "Computed embeddings for "
        if custom_weights:  # Whether the user provided a filepath to custom finetuned model weights.
            msg += f"the model located at '{os.path.abspath(custom_weights)}' "
            # The size letter follows the backbone prefix: 'hvit_b...' for SAM2, 'vit_b...' for SAM1.
            size_key = _model_type[len("hvit_") if _model_type.startswith("hvit_") else len("vit_"):][:1]
            msg += f"of size '{self._model_size_map.get(size_key, self.model_size)}'."
        else:
            msg += f"the '{self.model_family}' model of size '{self.model_size}'."
        show_info(msg)

        # Set the default settings for this model in the autosegment widget if it is part of
        # the currently used plugin.
        if "autosegment" in state.widgets:
            with_decoder = state.decoder is not None
            vutil._sync_autosegment_widget(
                state.widgets["autosegment"],
                _model_type,
                custom_weights,
                update_decoder=with_decoder,
            )
            # Record the location of the cached decoder predictions. The widget reads and writes the cache.
            if with_decoder:
                state.autoseg_state = vutil._autoseg_state_descriptor(state.embedding_path, "ais")
            else:
                state.autoseg_state = None

        # Now that the embeddings exist, refresh the 'Batched' control on the segment/track widgets.
        for widget in state.widgets.values():
            update_batched = getattr(widget, "_update_batched_visibility", None)
            if callable(update_batched):
                update_batched()
            # The cached volume segmentation comes from the previous embeddings.
            segment_widget = getattr(widget, "_segment_widget", None)
            if segment_widget is not None:
                segment_widget.reset_last_volume_run()

    def _create_settings_widget(self):
        setting_values = QtWidgets.QWidget()
        setting_values.setToolTip(get_tooltip("embedding", "settings"))
        setting_values.setLayout(QtWidgets.QVBoxLayout())

        # Optional image dimensionality override. 'auto' detects 2d or 3d (including channels) from the
        # selected image. '2d' and '3d' force the interpretation, e.g. to read a channels-first
        # (C, H, W) array as a 2d multi-channel image.
        if self.ndim_choice:
            self.image_ndim_mode = "auto"
            self.image_ndim_dropdown, ndim_layout = self._add_choice_param(
                "image_ndim_mode", self.image_ndim_mode, ["auto", "2d", "3d"], title="Image Dimensions",
                tooltip=get_tooltip("embedding", "image_ndim"),
            )
            # Forcing '2d' on a volume removes the slices the batch would span.
            self.image_ndim_dropdown.currentIndexChanged.connect(self._refresh_batch_size)
            setting_values.layout().addLayout(ndim_layout)

        # Create UI for tiling. A dropdown toggles whether the tool uses tiling. When you enable it,
        # the tile shape and halo fields appear with sensible defaults.
        self.tiling = "no"
        self.tiling_dropdown, tiling_layout = self._add_choice_param(
            "tiling",
            self.tiling,
            ["no", "yes"],
            title="Tiling",
            update=self._update_tiling_visibility,
            tooltip=get_tooltip("embedding", "tiling"),
        )
        setting_values.layout().addLayout(tiling_layout)

        # Container holding the tile shape and halo fields (hidden unless tiling is 'yes').
        self._tiling_widget = QtWidgets.QWidget()
        self._tiling_widget.setLayout(QtWidgets.QVBoxLayout())
        self._tiling_widget.layout().setContentsMargins(0, 0, 0, 0)

        # In-plane (xy) tile shape and halo, used when tiling is enabled. The defaults come from the
        # central v2 tiling values. The z block / halo are not set here: they only affect 3d automatic
        # segmentation (not the embeddings, which are tiled in-plane only), so they live in the
        # automatic segmentation settings instead.
        from micro_sam.v2.util import DEFAULT_TILE_SHAPE, DEFAULT_HALO
        self.tile_x, self.tile_y = DEFAULT_TILE_SHAPE
        self.tile_x_param, self.tile_y_param, tile_layout = self._add_shape_param(
            ("tile_x", "tile_y"),
            (self.tile_x, self.tile_y),
            min_val=0,
            max_val=2048,
            step=16,
            tooltip=get_tooltip("embedding", "tiling"),
        )
        self._tiling_widget.layout().addLayout(tile_layout)

        self.halo_x, self.halo_y = DEFAULT_HALO
        self.halo_x_param, self.halo_y_param, halo_layout = self._add_shape_param(
            ("halo_x", "halo_y"),
            (self.halo_x, self.halo_y),
            min_val=0,
            max_val=512,
            title=("overlap_x", "overlap_y"),
            tooltip=get_tooltip("embedding", "halo"),
        )
        self._tiling_widget.layout().addLayout(halo_layout)

        self._tiling_widget.setVisible(False)
        setting_values.layout().addWidget(self._tiling_widget)

        # Add the model size widget section.
        model_size_layout = self._create_model_size_section()
        setting_values.layout().addLayout(model_size_layout)

        # Create UI for the device.
        self.device = "auto"
        device_options = ["auto"] + util._available_devices()

        self.device_dropdown, device_layout = self._add_choice_param(
            "device",
            self.device,
            device_options,
            tooltip=get_tooltip("embedding", "device"),
        )
        setting_values.layout().addLayout(device_layout)

        # The batch size follows the model and the device until the user edits it, after which their
        # value is kept. Until then it only previews what the backend will pick per device, see
        # '_effective_batch_size'. Batching only helps on a GPU, so the control is hidden whenever the
        # effective device is the CPU. Both visibility and value track the device dropdown, so they
        # also update when the user switches devices or when 'auto' resolves to the CPU.
        self.batch_size = 1
        self._batch_size_is_auto = True
        self.batch_size_param, batch_size_layout = self._add_int_param(
            "batch_size", self.batch_size, min_val=1, max_val=64,
            title="batch size",
            tooltip=get_tooltip("embedding", "batch_size"),
        )
        self.batch_size_param.valueChanged.connect(self._on_batch_size_edited)
        self._batch_size_widget = QtWidgets.QWidget()
        self._batch_size_widget.setLayout(batch_size_layout)
        setting_values.layout().addWidget(self._batch_size_widget)
        self.device_dropdown.currentIndexChanged.connect(self._refresh_batch_size)
        self._refresh_batch_size()

        # Create UI for the save path.
        self.embeddings_save_path = None
        self.embeddings_save_path_param, save_layout = self._add_path_param(
            "embeddings_save_path",
            self.embeddings_save_path,
            "directory",
            title="Embeddings Save Path",
            tooltip=get_tooltip("embedding", "embeddings_save_path"),
        )
        setting_values.layout().addLayout(save_layout)

        # Create UI for the custom weights.
        self.custom_weights = None
        self.custom_weights_param, weights_layout = self._add_path_param(
            "custom_weights",
            self.custom_weights,
            "file",
            title="Custom Weights Path",
            tooltip=get_tooltip("embedding", "custom_weights"),
        )
        setting_values.layout().addLayout(weights_layout)

        # Opt-in disk caching of the automatic-segmentation state (off by default). When on, the state
        # is precomputed to disk (next to the embeddings) while the embeddings are computed and reused
        # across runs / sessions. The automatic segmentation widget reads this flag from here. Not
        # offered by the classification tools (no automatic segmentation).
        self.cache_state = False
        if self.supports_state_caching:
            self.cache_state_checkbox = self._add_boolean_param(
                "cache_state", self.cache_state, title="cache automatic segmentation state",
                tooltip=get_tooltip("embedding", "cache_state"),
            )
            setting_values.layout().addWidget(self.cache_state_checkbox)

        # Hook for subclasses to add extra model controls at the end of the settings (no-op by default).
        self._add_extra_model_settings(setting_values.layout())

        # The button to show the first principal components of the embeddings, available in every tool.
        setting_values.layout().addLayout(self._create_feature_pca_section())

        settings = _make_collapsible(
            setting_values, title="Embedding Settings", tooltip=get_tooltip("embedding", "settings"),
        )
        return settings

    def _add_extra_model_settings(self, layout):
        """Hook to add extra model controls to the embedding settings. It does nothing by default.
        The classification embedding widget uses it to add the optional advanced-model selector."""
        pass

    def _apply_loaded_model_selection(self, model_name):
        """Reflect a loaded model in the model family and size dropdowns. It does nothing by default:
        the post-compute '_sync_embedding_widget' already syncs the SAM2-only widget, whose family
        names match. Subclasses with custom family handling (classification) override this."""
        pass

    def _selected_image_shape(self):
        # Spatial shape of the currently selected image layer (any channel axis removed), or None if
        # no image is selected.
        image = self.image_selection.get_value()
        if image is None:
            return None
        return image.data.shape[:-1] if image.rgb else image.data.shape

    def _selected_image_ndim(self):
        # Spatial dimensionality of the currently selected image layer (2 or 3), or None if no image.
        shape = self._selected_image_shape()
        return None if shape is None else len(shape)

    def _ndim_override(self):
        # The user-selected image dimensionality override: None for 'auto', else 2 or 3. Read the
        # dropdown directly so the value is correct regardless of signal ordering.
        dropdown = getattr(self, "image_ndim_dropdown", None)
        mode = dropdown.currentText() if dropdown is not None else "auto"
        return {"auto": None, "2d": 2, "3d": 3}.get(mode)

    def _update_tiling_visibility(self, index=None):
        # Show the in-plane tile shape and halo fields only when tiling is enabled.
        self.tiling = self.tiling_dropdown.currentText()
        self._tiling_widget.setVisible(self.tiling == "yes")
        # Tiling decides whether a 2d image has anything to batch over. This also runs on image
        # selection, via '_set_default_tiling'.
        if getattr(self, "_batch_size_widget", None) is not None:
            self._refresh_batch_size()

    def _batch_size_has_effect(self):
        # Batching does not help on the CPU (so 'auto' resolving to the CPU counts as no effect), and
        # the VFM encoders offered by the classifiers compute their embeddings unbatched.
        from micro_sam.models.vfm import is_vfm_model

        device = self.device
        if device == "auto":
            device = util._get_default_device()
        if util.device_type(device) == "cpu" or is_vfm_model(getattr(self, "model_type", None)):
            return False

        # A 2d image without tiling is a single encoder call, so there is nothing to batch. Tiles and
        # z slices are what the batch spans. An unknown dimensionality (no image yet) keeps the field.
        ndim = self._ndim_override() or self._selected_image_ndim()
        return not (ndim == 2 and self.tiling != "yes")

    def _batch_size_is_tabulated(self):
        # Whether the VRAM table covers the selected model. It is calibrated for the SAM2 encoders;
        # SAM1 and the VFM encoders keep a batch of one.
        from micro_sam.v2.util import SUPPORTED_MODELS

        model_type = getattr(self, "model_type", None)
        return bool(model_type) and str(model_type)[:6] in SUPPORTED_MODELS

    def _effective_batch_size(self):
        """The batch size handed to the backend, or None for it to choose one per device.

        The displayed value is only a preview (see `_recommended_batch_size`), so while the user has
        not edited it the SAM2 backend picks its own value per device, once the weights are placed
        there. A value the user typed, or one where batching has no effect, is forwarded verbatim.
        """
        if not self._batch_size_has_effect():
            return 1
        if self._batch_size_is_auto and self._batch_size_is_tabulated():
            return None
        return self.batch_size

    def _encoder_job_count(self):
        # The number of encoder calls the selected image needs (tiles, z slices, or both), or None
        # while no image is selected. Mirrors how the backend splits the input, so the preview is
        # never larger than the work.
        from bioimage_cpp.utils import Blocking

        shape = self._selected_image_shape()
        if shape is None:
            return None

        ndim = self._ndim_override() or len(shape)
        # The encoder processes a 3d timeseries, (T, Z, Y, X), plane by plane.
        n_slices = {3: shape[0], 4: shape[0] * shape[1]}.get(ndim, 1)
        if self.tiling != "yes":
            return n_slices

        tile_shape, _ = _process_tiling_inputs(self.tile_x, self.tile_y, self.halo_x, self.halo_y)
        if tile_shape is None:
            return n_slices
        in_plane = shape[-2:] if ndim >= 3 else shape[:2]
        return Blocking([0, 0], list(in_plane), list(tile_shape)).number_of_blocks * n_slices

    def _recommended_batch_size(self):
        """The batch size the VRAM table suggests here, or one if the model is not tabulated.

        This previews what the backend will pick rather than deciding it: it is read before the model
        is loaded, and for 'auto' from the default device only, whereas the backend reads every device
        it runs on after placing the weights there. It is capped by the total work; the backend also
        caps it by the share of that work each device receives.
        """
        from micro_sam.v2.util import recommend_batch_size

        if not self._batch_size_is_tabulated():
            return 1

        device = self.device
        if device == "auto":
            device = util._get_default_device()
        return recommend_batch_size(self.model_type, device, n_jobs=self._encoder_job_count())

    def _on_batch_size_edited(self, value):
        # A value the user typed is theirs to keep, so stop tracking the model and device.
        self._batch_size_is_auto = False

    def _refresh_batch_size(self, index=None):
        # Show the field only where it has an effect, and keep its value in step with the model and
        # the device unless the user has set it themselves.
        self._batch_size_widget.setVisible(self._batch_size_has_effect())
        if not self._batch_size_is_auto:
            return

        recommended = self._recommended_batch_size()
        self.batch_size_param.blockSignals(True)
        self.batch_size_param.setValue(recommended)
        self.batch_size_param.blockSignals(False)
        self.batch_size = recommended

    def _apply_default_tiling_for_shape(self, shape):
        # Enable tiling by default for large in-plane images, using the central v2 tiling defaults.
        # 'shape' is the spatial image shape (channel axis already removed). Shared by the layer-based
        # auto-tiling and the batch launcher (which judges from the first file in the folder).
        from micro_sam.v2.util import needs_default_tiling, DEFAULT_TILE_SHAPE, DEFAULT_HALO

        if shape is not None and needs_default_tiling(shape):
            self.tile_x, self.tile_y = DEFAULT_TILE_SHAPE
            self.halo_x, self.halo_y = DEFAULT_HALO
            self.tile_x_param.setValue(self.tile_x)
            self.tile_y_param.setValue(self.tile_y)
            self.halo_x_param.setValue(self.halo_x)
            self.halo_y_param.setValue(self.halo_y)
            self.tiling_dropdown.setCurrentText("yes")

        # Refresh which tiling fields are visible now that the image (and its dimensionality) changed.
        self._update_tiling_visibility()

    def _set_default_tiling(self, *args):
        shape = self._selected_image_shape()
        if shape is not None:
            self._apply_default_tiling_for_shape(shape)

    def _reset_inputs_to_defaults(self):
        """Reset the user inputs to their fresh-open defaults.

        Called when the selected image changes, so a new image starts exactly as a freshly opened
        tool would: the default model family/size, no custom weights, default tiling parameters and
        no embeddings save path. The auto-tiling rule for the new image is re-applied at the end via
        '_set_default_tiling' (which also refreshes field visibility), matching a fresh open.
        """
        # Clear custom weights first, then restore the default model family + size. (Setting custom
        # weights blanks the family dropdown, so clearing it before re-selecting keeps them in sync.)
        self.custom_weights_param.setText("")
        default_family = {v: k for k, v in self.supported_dropdown_maps.items()}[self._default_model_choice[5:]]
        default_size = self._model_size_map[self._default_model_choice[4]]
        self.model_family_dropdown.setCurrentText(default_family)
        self.model_size_dropdown.setCurrentText(default_size)

        # Reset the in-plane tiling parameters to their creation defaults and the save path. Then
        # '_set_default_tiling' decides the on or off state (auto-enabled for large images, as on a fresh open).
        from micro_sam.v2.util import DEFAULT_TILE_SHAPE, DEFAULT_HALO
        self.tile_x_param.setValue(DEFAULT_TILE_SHAPE[0])
        self.tile_y_param.setValue(DEFAULT_TILE_SHAPE[1])
        self.halo_x_param.setValue(DEFAULT_HALO[0])
        self.halo_y_param.setValue(DEFAULT_HALO[1])
        self.tiling_dropdown.setCurrentText("no")
        self._batch_size_is_auto = True
        self._refresh_batch_size()
        self.embeddings_save_path_param.setText("")

        # Reset the image-dimensionality override back to 'auto' so a new image is re-detected.
        # Block the signal so this does not re-trigger the annotator's normalization mid-reset.
        if getattr(self, "ndim_choice", False):
            self.image_ndim_dropdown.blockSignals(True)
            self.image_ndim_dropdown.setCurrentText("auto")
            self.image_ndim_mode = "auto"
            self.image_ndim_dropdown.blockSignals(False)

        self._set_default_tiling()

    def _validate_inputs(self):
        """Validates the inputs for the annotation process and returns a dictionary
        containing information for message generation, or False if no messages are needed.

        This function performs the following checks:

        - If an `embeddings_save_path` is provided:
            - Validates the image data signature by comparing it with the signature
            of the image data in the viewer's selection.
            - Checks for existing embeddings at the specified path.
                - If existing embeddings are found, it attempts to load parameters
                like tile shape, halo, and model type from the Zarr attributes.
                - An informational message is generated based on the loaded parameters.
                - If loading existing embeddings fails, an error message is generated.
                - If no existing embeddings are found, an informational message is generated.
        - If no `embeddings_save_path` is provided, the function returns None.

        Returns:
            bool: True if the computation should be aborted, otherwise False.
        """

        # Check if we have an existing input image to compute the embeddings.
        image = self.image_selection.get_value()
        if image is None:
            return _generate_message("error", "No image has been selected.")

        # Check if we have an existing embedding path.
        # If yes we check the data signature of these embeddings against the selected image
        # and we ask the user if they want to load these embeddings.
        if (
            self.embeddings_save_path and os.path.isdir(self.embeddings_save_path)
            and os.listdir(self.embeddings_save_path)
        ):
            try:
                f = util._open_embeddings(self.embeddings_save_path, mode="a")

                # A run that was cancelled before the first result leaves an empty store.
                if len(f) == 0 and len(f.attrs) == 0:
                    return False

                # Validate that the embeddings are complete.
                # Note: 'input_size' is the last value set in the attrs of f,
                # so we can use it as a proxy to check if the embeddings are fully computed
                if "input_size" not in f.attrs:
                    msg = (
                        f"The embeddings at {self.embeddings_save_path} are incomplete. "
                        "Specify a different path or remove them."
                    )
                    return _generate_message("error", msg)

                # Validate image data signature.
                if "data_signature" in f.attrs:
                    image = self.image_selection.get_value()
                    img_signature = util._compute_data_signature(image.data)
                    if img_signature != f.attrs["data_signature"]:
                        msg = f"The embeddings don't match with the image: {img_signature} {f.attrs['data_signature']}"
                        return _generate_message("error", msg)

                # The model the saved embeddings were computed with.
                saved_model = f.attrs.get("model_name") or f.attrs.get("model_type")
                if saved_model is None:
                    return _generate_message(
                        "error", f"The embeddings at '{self.embeddings_save_path}' do not record a model."
                    )

                # Ask the user whether to load the saved embeddings or recompute them. The message
                # reflects what changed vs the saved embeddings: a model swap, custom weights (whose
                # identity we cannot verify here, so always flag them), or an exact match.
                if self.custom_weights:
                    message = (
                        f"Saved embeddings use '{saved_model}'; custom weights are now selected. "
                        "Load the saved embeddings or recompute?"
                    )
                elif saved_model != self.model_type:
                    message = (
                        f"Saved embeddings use '{saved_model}', but '{self.model_type}' is selected. "
                        "Load the saved embeddings or recompute?"
                    )
                else:
                    message = f"Embeddings for '{saved_model}' already exist. Load or recompute?"
                choice = _ask_load_or_recompute(message)

                if choice == "cancel":
                    return True

                if choice == "recompute":
                    # Recompute with the user's current selection: clear the saved file so the backend
                    # recomputes from scratch (works for any model and even when the model is unchanged).
                    # Tiling and model stay as the user set them in the widget.
                    util._open_embeddings(self.embeddings_save_path, mode="w")
                    return False

                # 'load': adopt the saved model and tiling, then load the existing embeddings. Clear any
                # custom weights so the predictor matches the loaded embeddings ('saved_model'), not a
                # mismatched custom checkpoint.
                self.custom_weights = None
                self.custom_weights_param.setText("")
                self.model_type = saved_model
                if self._validate_model_support():
                    return True
                # Reflect the loaded model in the model family / size dropdowns.
                self._apply_loaded_model_selection(saved_model)
                if "tile_shape" in f.attrs and f.attrs["tile_shape"] is not None:
                    self.tile_x, self.tile_y = f.attrs["tile_shape"]
                    self.halo_x, self.halo_y = f.attrs["halo"]
                    # Reflect the loaded tiling parameters in the UI.
                    self.tile_x_param.setValue(self.tile_x)
                    self.tile_y_param.setValue(self.tile_y)
                    self.halo_x_param.setValue(self.halo_x)
                    self.halo_y_param.setValue(self.halo_y)
                    self.tiling_dropdown.setCurrentText("yes")
                else:
                    self.tiling_dropdown.setCurrentText("no")
                return False

            except RuntimeError as e:
                val_results = {
                    "message_type": "error",
                    "message": f"Failed to load image embeddings: {e}",
                }
                return _generate_message(val_results["message_type"], val_results["message"])

        # Otherwise we either don't have an embedding path or it is empty. We can proceed in both cases.
        return False

    def _validate_existing_embeddings(self, state):
        # When an embeddings save path is set, '_validate_inputs' already offered load-vs-recompute,
        # so don't prompt again here. This only handles the in-memory case (no save path).
        if self.embeddings_save_path:
            return False
        if state.image_embeddings is None:
            return False
        return _generate_message(
            "info", "Embeddings have already been precomputed. Press OK to recompute the embeddings."
        )

    @staticmethod
    def _clear_autosegment_cache(state):
        """Discard predictions derived from the embeddings that were just replaced."""
        widget = state.widgets.get("autosegment")
        if widget is not None:
            widget._release_segmenter()
            widget._drop_decoder_state()

    def _n_tiles(self, tile_shape, shape):
        """The number of tiles the embedding computation is split into (1 without tiling)."""
        if tile_shape is None:
            return 1
        from bioimage_cpp.utils import Blocking
        return Blocking([0, 0], list(shape[:2]), list(tile_shape)).number_of_blocks

    def _maybe_warn_cpu(self, ndim, tile_shape, shape):
        """Show a one-time-per-session info popup for CPU computations.

        The popup appears for expensive CPU computations (many tiles or 3D), and always when the computer
        has an NVIDIA GPU that PyTorch cannot use.
        """
        state = AnnotatorState()
        if state.cpu_info_shown or not self.warn_on_cpu:
            return
        if str(util.get_device(self.device)) != "cpu":
            return
        gpu_warning = util.get_gpu_setup_warning()
        if gpu_warning is not None:
            state.cpu_info_shown = True
            QtWidgets.QMessageBox.warning(self, "GPU not used", gpu_warning, QtWidgets.QMessageBox.Ok)
            return
        # 3D runs the encoder per slice. 2D is a single pass per tile, which only adds up for many tiles.
        if ndim < 3 and self._n_tiles(tile_shape, shape) < self.cpu_warn_tiles:
            return
        state.cpu_info_shown = True
        data_kind = "timeseries" if self.is_timeseries else "3D"  # A timeseries uses the 3D compute path.
        QtWidgets.QMessageBox.information(
            self, "Running on CPU",
            f"micro_sam runs on the CPU, so computations can be slow for tiled or {data_kind} data. "
            "Using a GPU is recommended.",
            QtWidgets.QMessageBox.Ok,
        )

    def __call__(self, skip_validate=False):
        if _job_running():
            return None
        self._validate_model_type_and_custom_weights()
        if self._validate_model_support():
            return

        # For gated advanced (DINO / UNI) models, check the backend package + HuggingFace access.
        if self._validate_vfm_requirements():
            return

        # Validate user inputs.
        if not skip_validate and self._validate_inputs():
            return

        # Get the image.
        image = self.image_selection.get_value()

        if len(self._selected_image_shape()) == 4:
            if not self.is_timeseries:
                return _generate_message("error", "Only the tracking annotator supports a 3d timeseries.")
            if self.tiling == "yes":
                return _generate_message("error", "A 3d timeseries does not support tiling. Turn the tiling off.")

        # Update the image embeddings:
        state = AnnotatorState()
        if self._validate_existing_embeddings(state):
            return

        # The annotator decides whether to keep the annotations, see '_on_embeddings_computed'.
        state.reset_state(keep_annotations=True)

        # Get image dimensions.
        state.image_shape = self._selected_image_shape()
        ndim = len(state.image_shape)
        state.ndim = ndim

        # The image is set only now, after the validation, so a cancel keeps the state of the current image.
        state.image_scale = tuple(image.scale)
        state.image_name = image.name

        # Process tile_shape and halo, set other data. Tiling is only applied when enabled.
        if self.tiling == "yes":
            tile_shape, halo = _process_tiling_inputs(self.tile_x, self.tile_y, self.halo_x, self.halo_y)
            # Reflect the values actually used (after normalization) back in the UI so they are retained.
            if tile_shape is not None:
                self.tile_x, self.tile_y = tile_shape
                self.tile_x_param.setValue(self.tile_x)
                self.tile_y_param.setValue(self.tile_y)
            if halo is not None:
                self.halo_x, self.halo_y = halo
                self.halo_x_param.setValue(self.halo_x)
                self.halo_y_param.setValue(self.halo_y)
        else:
            tile_shape, halo = None, None
        save_path = (
            None
            if self.embeddings_save_path == ""
            else self.embeddings_save_path
        )
        image_data = image.data

        # Warn CPU users once per session that processing can be slow.
        self._maybe_warn_cpu(ndim, tile_shape, state.image_shape)

        # Eager caching of the automatic-segmentation state: if the 'cache automatic segmentation state'
        # option (in these embedding settings) is on, precompute the state to disk while computing the
        # embeddings. It persists wherever the embeddings live on disk - the given save path, or the
        # ephemeral zarr the eager setup creates for SAM2 volumes / tiled images (removed on reset).
        # Plain in-memory 2d has no disk location, so it needs a save path to persist.
        is_sam2 = self.model_type.startswith("hvit")
        embeddings_on_disk = save_path is not None or (is_sam2 and (ndim >= 3 or tile_shape is not None))
        precompute_autoseg_state = self.cache_state and embeddings_on_disk
        if self.cache_state and not embeddings_on_disk:
            show_info("Set an embeddings save path to cache the automatic segmentation state.")

        # The first use of a model downloads it. The download has its own progress bar.
        download = None if self.custom_weights else _download_model(self.model_type)

        # Model and decoder preparation happens before the backend knows the tile / slice count, so
        # the bar starts with a total of 1 until the backend sets the count.
        pbar, pbar_signals = _create_pbar_for_threadworker("Computing image embeddings")

        def pbar_init(total, description):
            _check_cancelled()
            if self.is_timeseries:  # A timeseries goes through the 3D compute path; relabel it.
                description = description.replace("3D", "Timeseries")
            # Reset the counter to 0 so each phase starts fresh: the embeddings, then (when caching
            # is on) the automatic-segmentation state precompute reuse the same bar, and without a
            # reset the second phase inherits the first's completed count and sits stuck at full.
            pbar_signals.pbar_reset.emit()
            pbar_signals.pbar_total.emit(total)
            pbar_signals.pbar_description.emit(description)

        model_type, device, custom_weights = self.model_type, self.device, self.custom_weights
        batch_size = self._effective_batch_size()

        def compute_image_embedding():
            try:
                if download is not None:
                    download()
                state.initialize_predictor(
                    image_data,
                    model_type=model_type,
                    save_path=save_path,
                    ndim=ndim,
                    device=device,
                    checkpoint_path=custom_weights,
                    tile_shape=tile_shape,
                    halo=halo,
                    batch_size=batch_size,
                    prefer_decoder=True,
                    precompute_autoseg_state=precompute_autoseg_state,
                    pbar_init=pbar_init,
                    pbar_update=_progress_update(pbar_signals),
                )
            finally:
                pbar_signals.pbar_stop.emit()

        def finish():
            self._clear_autosegment_cache(state)
            self._update_model(state, model_type, custom_weights)
            self.embeddings_computed.emit()

        return _start_job(self, compute_image_embedding, lambda _: finish(), viewer=napari.current_viewer())


class ClassificationEmbeddingWidget(EmbeddingWidget):
    """Embedding widget for the classification tools (pixel and object classification).

    The model selection mirrors the segmentation/tracking `EmbeddingWidget` exactly: the same single
    'Model:' dropdown with the SAM2 'Natural Images' and 'Microscopy' families (same names and config).
    Since classification operates directly on the image-encoder embeddings, it can additionally use
    models beyond SAM2. An opt-in 'Advanced Models' checkbox in the embedding settings swaps that one
    dropdown to the advanced families instead of adding a second dropdown. The advanced tier holds both
    the SAM1 families and the VFM (DINO / UNI) families (`_advanced_family_suffixes` and `_dino_families`).
    """

    # The classification tools have no automatic segmentation, so the state-caching option is hidden.
    supports_state_caching = False

    size_order = ["tiny", "small", "base", "large", "huge", "giant"]

    # The classifiers only run the image encoder and a lightweight classifier on top, so they stay
    # fast on the CPU and don't need the info popup.
    warn_on_cpu = False

    # Advanced SAM1 families: UI label -> model-name suffix on the SAM1 'vit_' prefix, resolved in
    # '_get_model_size_options'.
    _advanced_family_suffixes = {
        "Natural Images (SAM1)": "",
        "Light Microscopy (µSAM)": "_lm",
        "Electron Microscopy (µSAM)": "_em_organelles",
        "Medical Imaging (MedicoSAM)": "_medical_imaging",
        "Histopathology (PathoSAM)": "_histopathology",
    }
    _advanced_size_map = {"t": "tiny", "b": "base", "l": "large", "h": "huge"}
    # Vision Foundation Model families beyond SAM: UI label -> the registry model_types in that family
    # (ordered by size). Sizes/names come from 'micro_sam.models.vfm.VFM_MODELS'/'VFM_SIZE_LABELS', not the
    # SAM1 naming scheme. DINOv2/v3 are natural-image (LVD-1689M) models. UNI/UNI2-h are histopathology.
    _dino_families = {
        "Natural Images (DINOv2)": ("vit_s_dinov2", "vit_b_dinov2", "vit_l_dinov2", "vit_g_dinov2"),
        "Natural Images (DINOv3)": ("vit_s_dinov3", "vit_b_dinov3", "vit_l_dinov3"),
        "Histopathology (UNI)": ("vit_uni", "vit_univ2"),
        "Natural Images (SAM3)": ("vit_sam3",),
    }
    # Older saved classifiers stored the primary SAM2 families under '(SAM2)' labels. Map them to the
    # current names so loading such a classifier still restores the right family.
    _primary_family_aliases = {"Natural Images (SAM2)": "Natural Images", "Microscopy (SAM2)": "Microscopy"}

    def _all_advanced_families(self):
        # The advanced tier combines the SAM1 families and the VFM (DINO / UNI) families.
        return list(self._advanced_family_suffixes) + list(self._dino_families)

    def _is_dino_active(self):
        return getattr(self, "model_family", None) in self._dino_families

    def _advanced_active(self):
        # The single 'Model:' dropdown holds either the primary or the advanced families, so the
        # current family's membership is the source of truth (robust to the dropdown being blanked).
        return getattr(self, "model_family", None) in self._all_advanced_families()

    def _add_extra_model_settings(self, layout):
        # 'Advanced Models' swaps the single 'Model:' dropdown above between the primary (SAM2) and the
        # advanced (SAM1) families - one dropdown only, to avoid confusion. Added last in the settings.
        self._primary_families = list(self.supported_dropdown_maps.keys())
        # The default primary family ('Microscopy'), restored when advanced is switched back off.
        self._default_primary_family = self.model_family
        self.advanced = False
        self.advanced_checkbox = self._add_boolean_param(
            "advanced", self.advanced, title="Advanced Models",
            tooltip=get_tooltip("embedding", "advanced_model"),
        )
        self.advanced_checkbox.stateChanged.connect(self._on_advanced_toggled)
        layout.addWidget(self.advanced_checkbox)

        # The inherited dropdowns auto-bind their attribute by indexing the option list captured at
        # creation. We swap those lists (the families, and the per-family sizes), which makes the
        # captured index stale (wrong value, or out of range). Drop that auto-bind and let
        # '_update_model_type' (wired to 'currentTextChanged') sync the attribute from the text.
        for dropdown in (self.model_family_dropdown, self.model_size_dropdown):
            try:
                dropdown.currentIndexChanged.disconnect()
            except TypeError:
                pass

    def _set_family_choices(self, families, select=None):
        # Replace the 'Model:' dropdown items, select 'select' (default first), then resolve the model.
        if select not in families:
            select = families[0]
        self.model_family_dropdown.blockSignals(True)
        self.model_family_dropdown.clear()
        self.model_family_dropdown.addItems(families)
        self.model_family_dropdown.setCurrentText(select)
        self.model_family_dropdown.blockSignals(False)
        self.model_family = select
        self._update_model_type()

    def _on_advanced_toggled(self, state):
        advanced = self.advanced_checkbox.isChecked()
        if advanced:
            self._set_family_choices(self._all_advanced_families())
        else:  # Back to the SAM2 families, defaulting to 'Microscopy' rather than the first entry.
            self._set_family_choices(self._primary_families, select=self._default_primary_family)
        # Reflect the active tier in the 'Model:' dropdown tooltip.
        self.model_family_dropdown.setToolTip(
            get_tooltip("embedding", "model_family_advanced" if advanced else "model_family")
        )

    def _reset_inputs_to_defaults(self):
        # Turning off advanced mode restores the primary families. The base reset then selects the default.
        if getattr(self, "advanced_checkbox", None) is not None and self.advanced_checkbox.isChecked():
            self.advanced_checkbox.setChecked(False)
        super()._reset_inputs_to_defaults()

    def set_model_family_size(self, family, size):
        """Restore a saved (family, size): swap the dropdown to the matching tier, then select it."""
        family = self._primary_family_aliases.get(family, family)
        self.advanced_checkbox.setChecked(family in self._all_advanced_families())
        self.model_family_dropdown.setCurrentText(family)
        if size:
            self.model_size_dropdown.setCurrentText(size)

    def _validate_model_support(self):
        # The vit-tiny backbone needs MobileSAM. Warn (instead of crashing later) if it is selected
        # without MobileSAM installed. The model stays selectable - we just block this compute.
        from ..util import VIT_T_SUPPORT
        if not VIT_T_SUPPORT and (self.model_type or "").startswith("vit_t"):
            return _generate_message(
                "error",
                f"'{self.model_type}' (vit-tiny) requires MobileSAM. Install MobileSAM or pick another size.",
            )
        return False

    def _family_and_size_for_model(self, model_name):
        """Map a stored model name to its (family label, size label) for this widget's dropdowns."""
        full_size_map = {"t": "tiny", "s": "small", "b": "base", "l": "large", "h": "huge"}
        for family, models in self._dino_families.items():  # VFM families (DINO / UNI).
            if model_name in models:
                from ..models.vfm import VFM_SIZE_LABELS
                return family, VFM_SIZE_LABELS.get(model_name)
        if model_name.startswith("hvit_"):  # SAM2 (primary families).
            size = full_size_map.get(model_name[5])
            family = self._family_for_sam2_model(model_name)
        else:  # SAM1 (advanced families): 'vit_<size><suffix>'.
            size = full_size_map.get(model_name[4])
            suffix = model_name[5:]
            family = {v: k for k, v in self._advanced_family_suffixes.items()}.get(suffix, "Natural Images (SAM1)")
        return family, size

    def _apply_loaded_model_selection(self, model_name):
        # Set the family (primary or advanced) and size dropdowns to match the loaded embeddings.
        family, size = self._family_and_size_for_model(model_name)
        self.set_model_family_size(family, size)

    def _get_model_size_options(self):
        # Primary (SAM2) sizes come from the inherited logic. Advanced families resolve to SAM1/DINO names.
        if not self._advanced_active():
            return super()._get_model_size_options()
        if self._is_dino_active():
            from ..models.vfm import VFM_SIZE_LABELS
            models = self._dino_families[self.model_family]
            self.model_size_mapping = {VFM_SIZE_LABELS[m]: m for m in models}
            self.model_size_options = sorted(self.model_size_mapping.keys(), key=self.size_order.index)
            return
        from ..v1.util import get_model_names
        suffix = self._advanced_family_suffixes[self.model_family]
        available = {m for m in get_model_names() if not m.endswith("decoder")}
        self.model_size_mapping = {}
        for key, label in self._advanced_size_map.items():
            name = f"vit_{key}{suffix}"
            if name in available:
                self.model_size_mapping[label] = name
        self.model_size_options = sorted(self.model_size_mapping.keys(), key=self.size_order.index)

    def _update_model_type(self):
        # Sync the family from the dropdown first: the inherited auto-bind closure captures the original
        # (primary) option list, so after the dropdown is swapped to the advanced families it can set a
        # stale value. Re-reading the current text here is authoritative and decides the branch below.
        self.model_family = self.model_family_dropdown.currentText() or self.model_family
        # Primary mode defers to the inherited SAM2 logic. Advanced mode rebuilds the size dropdown for
        # the current SAM1 family and resolves its model name.
        if not self._advanced_active():
            return super()._update_model_type()
        current_selection = self.model_size_dropdown.currentText()
        self._get_model_size_options()

        self.model_size_dropdown.blockSignals(True)
        self.model_size_dropdown.clear()
        self.model_size_dropdown.addItems(self.model_size_options)
        if current_selection in self.model_size_options:
            self.model_size = current_selection
        elif self.model_size_options:
            self.model_size = self.model_size_options[0]
        self.model_type = self.model_size_mapping.get(self.model_size)
        self.model_size_dropdown.setCurrentText(self.model_size)
        self.model_size_dropdown.update()
        self.model_size_dropdown.blockSignals(False)
        # This branch does not go through the inherited update, so refresh the batch size here too:
        # the advanced families include the VFM encoders, which do not support batching.
        if getattr(self, "_batch_size_widget", None) is not None:
            self._refresh_batch_size()

    def _validate_model_type_and_custom_weights(self):
        # DINO families always resolve from the registry. DINOv3 weights load from HuggingFace using the
        # user's own HF access (huggingface-cli login / HF_TOKEN), not the custom-weights field.
        if self._is_dino_active():
            self._get_model_size_options()
            self.model_type = self.model_size_mapping.get(self.model_size, self.model_type)
            return
        # Advanced SAM1 mode (without custom weights): resolve the SAM1 model name from family + size.
        if self._advanced_active() and not self.custom_weights:
            self._get_model_size_options()
            self.model_type = self.model_size_mapping.get(self.model_size, self.model_type)
            return
        # Primary mode, or custom weights: the inherited logic resolves the type and blanks the dropdown.
        super()._validate_model_type_and_custom_weights()


#
# Functionality and widget for nd segmentation.
#


def _division_frame_for_track(point_layer, shape_layer, track_id):
    """Frame at which 'track_id' is annotated to divide, or None.

    A division is a point or a shape of this track with the 'division' track-state. The frame of the
    earliest division is the last frame of the mother track.
    """
    frames = []
    for layer in (point_layer, shape_layer):
        props = layer.properties
        if not len(layer.data) or "state" not in props or "track_id" not in props:
            continue
        frames.extend(
            int(np.round(np.atleast_2d(data)[0, 0]))
            for data, state, this_track_id in zip(layer.data, props["state"], props["track_id"])
            if state == "division" and str(this_track_id) == str(track_id)
        )
    return min(frames, default=None)


def _mother_division_frame(point_layer, shape_layer, lineage, track_id):
    """Division frame of 'track_id's mother, or None if it is not a daughter of a dividing track.

    A daughter does not exist before its mother divides, so its mask must start the frame after.
    """
    for mother, daughters in lineage.items():
        if track_id in daughters:
            return _division_frame_for_track(point_layer, shape_layer, mother)
    return None


def _update_lineage(viewer, mother=None):
    """Record a division for 'mother' by seeding two daughter track ids and refreshing the menus.

    Args:
        viewer: The napari viewer.
        mother: The track id that divides. Defaults to the current track id.
    """
    state = AnnotatorState()
    tracking_widget = state.annotator._tracking_widget

    if mother is None:
        mother = state.current_track_id
    # Only seed daughters once per division: skip unknown tracks or tracks that already divided.
    if mother not in state.lineage or len(state.lineage[mother]) > 0:
        return

    daughter1 = max(state.lineage.keys()) + 1
    daughter2 = daughter1 + 1
    state.lineage[mother] = [daughter1, daughter2]
    state.lineage[daughter1] = []
    state.lineage[daughter2] = []

    # Update the choices in the track_id menu so that it contains the new track ids.
    # (index 2: prompt, track_state, track_id).
    track_ids = list(map(str, state.lineage.keys()))
    tracking_widget[2].choices = track_ids

    viewer.layers["point_prompts"].property_choices["track_id"] = list(track_ids)
    viewer.layers["prompts"].property_choices["track_id"] = list(track_ids)


def _end_track_at_division(viewer, layer, track_id, division_frame):
    """Erase a segmented track after its division and seed its daughters.

    Args:
        viewer: The napari viewer.
        layer: The label layer with the tracks.
        track_id: The id of the track that divides.
        division_frame: The last frame of the track.
    """
    after = layer.data[division_frame + 1:]
    after[after == track_id] = 0
    layer.refresh()

    if AnnotatorState().lineage.get(track_id):  # The track already has daughters.
        show_info(
            f"Track {track_id} ends at its division in frame {division_frame}. Select a daughter track to continue, "
            "or turn off 'Apply to All Frames' to correct an earlier frame."
        )
    _update_lineage(viewer, mother=track_id)


def _tracking_range(prompted_frames, stop_frames, have_positive_cue, n_frames, division_frame):
    """Get the frames to propagate a track through.

    The tracking only goes forward, so the track starts at its first prompted frame. The track ends at the
    frame before the first stop annotation that lies after all prompted frames. A division also ends it.

    Args:
        prompted_frames: The frames with a prompt of the track.
        stop_frames: The frames with a stop annotation of the track.
        have_positive_cue: Whether the track has a positive prompt.
        n_frames: The number of frames.
        division_frame: The frame of the division of the track, or None if it does not divide.

    Returns:
        The inclusive frame range, or None if there is nothing to propagate.
    """
    if not prompted_frames:
        print("The track has no prompts. The annotator skips the tracking.")
        return None
    if not have_positive_cue:
        show_info(
            "Negative prompts alone cannot track an object. "
            "Add a positive point, positive scribble or box prompt."
        )
        return None

    stop_range, _ = _bound_z_range_by_stops(prompted_frames, stop_frames, n_frames)
    first = min(prompted_frames)
    last = n_frames - 1 if stop_range is None else stop_range[1]
    if division_frame is not None:  # The division frame is the last frame of the mother.
        last = min(last, division_frame)
    # The division can lie before the first prompted frame.
    return None if last < first else (first, last)


def _finish_tracking(viewer, track_id, division_frame, frames=None, get_mask=None):
    """Write the result of a tracking run to the label layer and update the lineage.

    Args:
        viewer: The napari viewer.
        track_id: The id of the track.
        division_frame: The frame of the division of the track, or None if it does not divide.
        frames: The frames in which the tracking found the object. None if the tracking did not run.
        get_mask: The function that returns the boolean mask of the object in a frame.
    """
    # A division seeds two daughter tracks, so the user can continue from the division.
    if division_frame is not None:
        _update_lineage(viewer, mother=track_id)
    if frames is None:
        return
    if len(frames) == 0:
        show_info("The tracking found no object. The annotator keeps the old track.")
        return

    layer = viewer.layers["current_object"]
    # A daughter does not exist before its mother divides, so it starts on the frame after the division.
    mother_division = _mother_division_frame(
        viewer.layers["point_prompts"], viewer.layers["prompts"], AnnotatorState().lineage, track_id,
    )
    layer.data[layer.data == track_id] = 0
    for t in frames:
        if mother_division is None or t > mother_division:
            layer.data[t][get_mask(t)] = track_id
    layer.refresh()


def _track_propagation(state, track_id, division_frame, point_layer, box_layer):
    """Collect the prompts of a track and the frames to propagate it through.

    A frame whose only prompt for this track is a single negative point is a 'stop' annotation.
    See `_tracking_range` for the frames.

    Args:
        state: The annotator state.
        track_id: The id of the track.
        division_frame: The frame of the track's division, or None if it does not divide.
        point_layer: The point prompt layer.
        box_layer: The shape prompt layer.

    Returns:
        The point prompts as (frame, points, labels), the box prompts as (frame, box) and the
        frame range, or None if there is nothing to propagate.
    """
    shape = state.image_shape

    # Collect the point and scribble prompts for this track, one frame at a time, recording the
    # prompted frames and the stop annotations. A scribble expands into several point prompts
    # on its frame, in the same (y, x) order as the point prompts.
    point_prompts, prompted_frames, stop_frames = [], [], []
    z_points = (
        np.unique(np.round(point_layer.data[:, 0]).astype(int))
        if len(point_layer.data) else np.zeros(0, dtype=int)
    )
    z_scribbles = vutil.get_scribble_slices(box_layer, track_id=track_id)
    have_positive_cue = False
    for t in sorted({int(t) for t in z_points} | {int(t) for t in z_scribbles}):
        # Exclude division markers: they signal a lineage event and bound propagation
        # (see below), but must not be fed to SAM2 as conditioning prompts - doing so
        # adds a second conditioning frame that corrupts the mother track's propagation.
        prompts = vutil.collect_frame_prompts(
            point_layer, box_layer, shape[1:], i=t, track_id=track_id,
            exclude_states=("division",),
        )
        if prompts.is_stop:  # Single negative point: a stop annotation for this track.
            stop_frames.append(t)
            continue
        if len(prompts.points) == 0:  # This track has no point prompts on this frame.
            continue
        have_positive_cue = have_positive_cue or bool(np.any(prompts.labels == 1))
        point_prompts.append((t, prompts.points, prompts.labels))
        prompted_frames.append(t)

    # Collect the box prompts for this track.
    box_prompts = []
    z_boxes = (
        np.unique(np.concatenate([box[:1, 0] for box in box_layer.data]).round().astype(int))
        if box_layer.data else np.zeros(0, dtype=int)
    )
    for t in z_boxes:
        boxes, _ = vutil.shape_layer_to_prompts(
            box_layer, shape=shape[1:], i=int(t), track_id=track_id, exclude_states=("division",),
        )
        box_prompts.extend((int(t), box) for box in boxes)
        if boxes:
            have_positive_cue = True
            prompted_frames.append(int(t))

    frame_range = _tracking_range(prompted_frames, stop_frames, have_positive_cue, shape[0], division_frame)
    if frame_range is None:
        return None
    return point_prompts, box_prompts, frame_range


class UnifiedSegmentWidget(_WidgetBase):
    """Unified widget for 3D segmentation (per-slice and volumetric).
    """

    def __init__(self, viewer, tracking=False, parent=None):
        """Initialize the unified segmentation widget.

        Args:
            viewer: The napari viewer.
            tracking: Whether this is used for tracking (vs volumetric).
            parent: Parent Qt widget.
        """
        super().__init__(parent=parent)
        self._viewer = viewer
        self.tracking = tracking

        # Initialize volume mode state
        self.apply_to_volume = False

        # The key and result of the last volume propagation, so a re-press without changes reuses it.
        self._last_volume_run = None

        # Create the widget UI
        self._create_widget()

    def _create_widget(self):
        """Create the widget UI elements."""
        # 1. Add volume mode checkbox
        volume_title = (
            "Apply to All Frames" if self.tracking else "Apply to Volume"
        )
        self.volume_checkbox = self._add_boolean_param(
            "apply_to_volume",
            self.apply_to_volume,
            title=volume_title,
            tooltip=get_tooltip("unified_segment", "apply_to_volume"),
        )
        self.volume_checkbox.stateChanged.connect(self._on_volume_mode_changed)
        self.layout().addWidget(self.volume_checkbox)

        # 2. Add the batched checkbox. It stays hidden until the embeddings exist.
        self.batched = False
        self.batched_checkbox = self._add_boolean_param(
            "batched",
            self.batched,
            title="Batched",
            tooltip=get_tooltip("unified_segment", "batched"),
        )
        self.batched_checkbox.setVisible(False)  # Initially hidden
        self.layout().addWidget(self.batched_checkbox)

        # 3. Store the settings for volume propagation. The InteractiveSegmentationWidget shows the controls.
        # 'early_stop_patience': the number of empty slices after which propagation stops (0 disables it).
        # 'z_range': the inclusive (z_min, z_max) range for propagation, or None for the full volume.
        self.early_stop_patience = 2
        self.z_range = None

        # 4. Add run button
        self.run_button = QtWidgets.QPushButton(self._get_button_text())
        self.run_button.setToolTip(get_tooltip("unified_segment", "segment_button"))
        self.run_button.clicked.connect(self.__call__)
        self.layout().addWidget(self.run_button)

        # 5. Set the visibility of the batched checkbox.
        self._update_batched_visibility()

    def _on_volume_mode_changed(self, state):
        """Handle volume mode checkbox state change.

        Args:
            state: Qt checkbox state (0=unchecked, 2=checked).
        """
        # Update button text
        self.run_button.setText(self._get_button_text())

        # Update batched checkbox visibility
        self._update_batched_visibility()

    def _update_batched_visibility(self):
        """Show the batched checkbox only for computed embeddings."""
        state = AnnotatorState()
        should_show = state.image_embeddings is not None
        if not should_show and getattr(self, "batched", False):
            self.batched_checkbox.setChecked(False)
        self.batched_checkbox.setVisible(should_show)

    def _get_button_text(self):
        """Get dynamic button text based on current mode."""
        if self.tracking:
            return (
                "Segment All Frames [S]"
                if self.apply_to_volume
                else "Segment Frame [S]"
            )
        else:
            return (
                "Segment Volume [S]"
                if self.apply_to_volume
                else "Segment Slice [S]"
            )

    def __call__(self, viewer=None):
        """Execute segmentation based on current mode.

        Args:
            viewer: Optional napari viewer (for keybinding compatibility).
        """
        if _job_running():
            return None

        # Validation
        if _validate_embeddings(self._viewer):
            return None
        if _validate_layers(self._viewer):
            return None

        # Route to appropriate implementation. The propagation runs as a background job.
        if self.apply_to_volume:
            if self.tracking:
                return self._run_tracking()
            else:
                return self._run_volumetric_segmentation()
        else:
            if self.tracking:
                return self._run_frame_segmentation()
            else:
                return self._run_slice_segmentation()

    def reset_last_volume_run(self):
        """Forget the last volume propagation, so the next run propagates again."""
        self._last_volume_run = None

    def _run_slice_segmentation(self):
        """Execute per-slice segmentation.
        """
        shape = self._viewer.layers["current_object"].data.shape[1:]

        z = vutil.current_slice(self._viewer, self._viewer.layers["point_prompts"])

        prompt_layer = self._viewer.layers["prompts"]
        prompts = vutil.collect_frame_prompts(self._viewer.layers["point_prompts"], prompt_layer, shape, i=z)
        # this is a stop prompt, we do nothing
        if prompts.is_stop:
            return

        points, labels, boxes, masks = prompts.points, prompts.labels, prompts.boxes, prompts.masks
        have_scribbles = prompts.have_scribbles
        if have_scribbles and not boxes and not np.any(labels == 1):
            return _generate_message(
                "error",
                "A negative scribble needs a positive point, positive scribble, box or mask prompt.",
            )

        state = AnnotatorState()
        batched = bool(self.batched)
        if have_scribbles and batched:
            show_info(
                "Batched segmentation is not supported with scribble prompts. "
                "It runs single-object segmentation instead."
            )
            batched = False

        boxes = [box[[1, 0, 3, 2]] for box in boxes]
        if batched:
            seg = self._segment_slice_batched(z, points, labels, boxes, masks, shape)
        else:
            seg = state.interactive_segmenter.segment_slice(
                frame_idx=z,
                points=points[:, ::-1].copy(),
                labels=labels,
                boxes=boxes,
                masks=masks,
            )

        # No prompts were given or prompts were invalid, skip segmentation.
        if seg is None:
            print("You either haven't provided any prompts or invalid prompts. The segmentation will be skipped.")
            return

        self._viewer.layers["current_object"].data[z] = seg
        self._viewer.layers["current_object"].refresh()

    def _segment_slice_batched(self, z, points, labels, boxes, masks, shape):
        """Batched multi-object segmentation for a single slice with SAM2.

        Mirrors the 2d batched convention: one object per positive point and one object per box. A
        negative point corrects the objects near to it. A box from a polygon/ellipse (its entry in
        `masks` is not None) also carries its soft mask cue. The boxes are expected in the reordered
        layout used by `segment_slice`.
        """
        from micro_sam.v2.prompt_based_segmentation import assign_negative_points

        state = AnnotatorState()
        positive_points = points[labels == 1]
        negatives = assign_negative_points(
            points[labels != 1], positive_points, [box[[1, 0, 3, 2]] for box in boxes],
            _get_segmenter_view_shape(state.interactive_segmenter, shape),
        )

        seg = np.zeros(tuple(shape), dtype="uint32")
        for object_id, object_negatives in enumerate(negatives, start=1):
            object_points, object_labels = object_negatives, np.zeros(len(object_negatives), dtype=int)
            box_id = object_id - 1 - len(positive_points)
            kwargs = {}
            if box_id < 0:
                object_points = np.concatenate([positive_points[object_id - 1][None], object_points])
                object_labels = np.concatenate([[1], object_labels])
            else:
                kwargs = {"boxes": [boxes[box_id]], "masks": [masks[box_id]]}
            mask = state.interactive_segmenter.segment_slice(
                frame_idx=z, points=object_points[:, ::-1].copy(), labels=object_labels,
                object_id=object_id, **kwargs,
            )
            if mask is not None:
                seg[mask > 0] = object_id

        return seg

    def _segment_track_on_frame(self, state, t, track_id, shape):
        """Segment a single track's object on frame 't'. Returns the binary mask or None."""
        prompt_layer = self._viewer.layers["prompts"]
        prompts = vutil.collect_frame_prompts(
            self._viewer.layers["point_prompts"], prompt_layer, shape, i=t, track_id=track_id,
        )
        # A single negative point is a stop prompt: nothing to segment for this track here.
        if prompts.is_stop:
            return None

        points, labels, boxes, masks = prompts.points, prompts.labels, prompts.boxes, prompts.masks
        if prompts.have_scribbles and not boxes and not np.any(labels == 1):
            show_info(
                "A negative scribble alone cannot segment an object. "
                "Add a positive point, positive scribble, box or mask prompt."
            )
            return None

        # The tracking annotator is SAM2-only: segment the frame via the video predictor.
        # Points are reordered to (x, y) and boxes to (x0, y0, x1, y1), matching the per-slice path.
        sam2_boxes = [box[[1, 0, 3, 2]] for box in boxes]
        seg = state.interactive_segmenter.segment_slice(
            frame_idx=t,
            points=points[:, ::-1].copy() if len(points) else points,
            labels=labels,
            boxes=sam2_boxes,
            masks=masks,
        )
        return None if seg is None else (seg.squeeze() == 1)

    def _run_frame_segmentation(self):
        """Execute per-frame segmentation for the current track (tracking mode)."""
        state = AnnotatorState()
        t = vutil.current_slice(self._viewer, self._viewer.layers["current_object"])
        track_id = state.current_track_id

        division_frame = _division_frame_for_track(
            self._viewer.layers["point_prompts"], self._viewer.layers["prompts"], track_id
        )
        if division_frame is not None and t > division_frame:
            show_info(
                f"Track {track_id} ends at its division in frame {division_frame}. "
                f"Select another track to segment frame {t}."
            )
            return

        if len(state.image_shape) == 4:
            return self._run_timepoint_segmentation()
        shape = state.image_shape[1:]
        new_mask = self._segment_track_on_frame(state, t, track_id, shape)
        if new_mask is None:
            print("You either haven't provided any prompts or invalid prompts. The segmentation will be skipped.")
            return

        # Clear the old segmentation for this track id, then set the new one.
        layer = self._viewer.layers["current_object"]
        layer.data[t][layer.data[t] == track_id] = 0
        layer.data[t][new_mask] = track_id
        layer.refresh()

    def _run_volumetric_segmentation(self):
        """Execute volumetric segmentation.

        This function collects the prompts in the main thread. A background job propagates them
        through the volume.

        Returns:
            The worker of the job, or None if there is nothing to propagate.
        """
        state = AnnotatorState()
        shape = state.image_shape

        # Prepare the prompts
        point_prompts = self._viewer.layers["point_prompts"]
        box_prompts = self._viewer.layers["prompts"]
        z_values_points = np.round(point_prompts.data[:, 0])
        z_values_scribbles = vutil.get_scribble_slices(box_prompts)
        have_scribbles = len(z_values_scribbles) > 0
        z_values_boxes = np.round(
            np.asarray([
                shape[0, 0]
                for shape, shape_type in zip(box_prompts.data, box_prompts.shape_type)
                if shape_type not in vutil.SCRIBBLE_SHAPE_TYPES
            ])
        ).astype("int")

        # Whether the user decide to provide batched prompts for multi-object segmentation.
        is_batched = bool(self.batched)
        if have_scribbles and is_batched:
            show_info(
                "Batched segmentation is not supported with scribble prompts. "
                "It runs single-object segmentation instead."
            )
            is_batched = False

        # Collect every prompt first: a slice's negative points must be known when the boxes
        # and masks on that slice are assigned their object ids, and the complete set is
        # needed to detect prompts that changed since the last run.
        shape_yx = state.image_shape[-2:]
        point_slices = np.unique(np.concatenate([z_values_points, z_values_scribbles])).astype("int")
        merged_prompts, shape_prompts, stop_slices = {}, {}, []
        for curr_z in np.unique(np.concatenate([point_slices, z_values_boxes])).astype("int"):
            prompts = vutil.collect_frame_prompts(point_prompts, box_prompts, shape_yx, i=curr_z)
            # A slice whose only prompt is a single negative point is a 'stop' annotation.
            if prompts.is_stop:
                stop_slices.append(int(curr_z))
            elif len(prompts.points):
                merged_prompts[int(curr_z)] = (prompts.points, prompts.labels)
            rect_boxes, poly_masks = prompts.split_shapes()
            if rect_boxes or poly_masks:
                shape_prompts[int(curr_z)] = (rect_boxes, poly_masks)

        have_positive_points = any(np.any(labels == 1) for _, labels in merged_prompts.values())
        have_shape_cue = len(shape_prompts) > 0
        if have_scribbles and not have_positive_points and not have_shape_cue:
            _generate_message(
                "error",
                "A negative scribble needs a positive point, positive scribble, box or mask prompt.",
            )
            return None
        if is_batched and not have_positive_points and not have_shape_cue:
            # A batched object needs a positive cue; a negative point only corrects one.
            _generate_message("error", "Batched segmentation needs a positive point, box or mask prompt.")
            return None

        prompted_slices = set(merged_prompts) | set(shape_prompts)
        z_range, inner_stops = _bound_z_range_by_stops(prompted_slices, stop_slices, shape[0], self.z_range)
        if inner_stops and is_batched:
            show_info(
                f"Batched mode ignores the single negative point in slice(s) {inner_stops}. "
                "Turn off 'Batched' to use the point as a correction."
            )
        elif inner_stops:  # The object cannot end between two prompted slices, so the point is a correction.
            for curr_z in inner_stops:
                prompts = vutil.collect_frame_prompts(
                    point_prompts, box_prompts, shape_yx, i=curr_z, with_stop_annotation=False
                )
                merged_prompts[curr_z] = (prompts.points, prompts.labels)

        # Plan the whole round before touching the state: the object each prompt is routed to
        # depends on the prompt set as a whole, and the sync below needs that routing.
        view_shape = _get_segmenter_view_shape(state.interactive_segmenter, shape_yx)
        plan = _plan_volume_prompts(merged_prompts, shape_prompts, is_batched, view_shape)
        signatures = _volume_prompt_signatures(plan)

        # A patience of 0 disables early stopping (propagate through the whole volume).
        early_stop_patience = self.early_stop_patience if self.early_stop_patience > 0 else None

        # Propagating the same prompts again costs a full pass and drifts from the first result.
        run_key = (id(state.interactive_segmenter), is_batched, frozenset(signatures), z_range, early_stop_patience)
        layer = self._viewer.layers["current_object"]
        if self._last_volume_run is not None and self._last_volume_run[0] == run_key:
            layer.data = self._last_volume_run[1].copy()
            layer.refresh()
            return None

        pbar, pbar_signals = _create_pbar_for_threadworker("Segment object")
        segmenter = state.interactive_segmenter

        def propagate():
            try:
                # Rebuild the persistent state when a prompt was deleted, moved, relabelled or routed
                # to a different object since the last run. A round that only adds prompts and leaves
                # the existing routing intact keeps the state, so only the new prompts are pushed.
                segmenter.sync_prompt_state(signatures)
                _push_volume_prompts(segmenter, plan)

                # Propagate the prompts throughout the volume and combine the propagated segmentations.
                # Tiled segmenters count one step per slice in each tile activated above. They extend the total
                # for the objects that they continue in further tiles.
                total = segmenter.get_progress_total(z_range)
                pbar_signals.pbar_total.emit(total)
                pbar_signals.pbar_description.emit("Propagate in volume")
                return segmenter.predict(
                    update_progress=_progress_update(pbar_signals),
                    early_stop_patience=early_stop_patience, z_range=z_range,
                    extend_progress=_progress_extend(pbar_signals, total),
                )
            finally:
                pbar_signals.pbar_stop.emit()

        def finish(seg):
            self._last_volume_run = (run_key, seg.copy())
            layer.data = seg
            layer.refresh()

        return _start_job(self, propagate, finish, viewer=self._viewer)

    def _collect_prompts_3d(self, state, track_id, timepoint=None):
        """Collect the prompts of a track in a 3d timeseries, (T, Z, Y, X).

        A prompt lies on one plane (t, z). A lone negative point that is the only prompt of the track
        on a timepoint is a stop annotation. On a timepoint with other prompts it is a correction.

        Args:
            state: The annotator state.
            track_id: The track.
            timepoint: The timepoint whose prompts the function collects. None collects all prompts.

        Returns:
            The prompts per prompted plane as a list of (t, z, prompts), the prompted timepoints,
            the stop timepoints and whether a positive prompt exists.
        """
        point_layer = self._viewer.layers["point_prompts"]
        shape_layer = self._viewer.layers["prompts"]

        per_timepoint = {}
        for t, z in vutil.prompted_planes(point_layer, shape_layer):
            if timepoint is not None and t != timepoint:
                continue
            # Division markers are lineage events, not prompts.
            prompts = vutil.collect_frame_prompts(
                point_layer, shape_layer, state.image_shape[2:], i=(t, z), track_id=track_id,
                exclude_states=("division",), with_stop_annotation=False,
            )
            if len(prompts.points) or prompts.boxes:
                per_timepoint.setdefault(t, []).append((z, prompts))

        plan, prompted, stops, have_positive_cue = [], [], [], False
        for t, planes in sorted(per_timepoint.items()):
            n_points = sum(len(prompts.points) for _, prompts in planes)
            is_positive = any(prompts.boxes or np.any(prompts.labels == 1) for _, prompts in planes)
            if not is_positive and n_points == 1:
                stops.append(t)
                continue
            plan.extend((t, z, prompts) for z, prompts in planes)
            prompted.append(t)
            have_positive_cue = have_positive_cue or is_positive
        return plan, prompted, stops, have_positive_cue

    @staticmethod
    def _push_prompts_3d(segmenter, plan):
        """Replace the prompts of the tracker with the collected prompts."""
        segmenter.clear_prompts()
        for t, z, prompts in plan:
            if prompts.boxes:
                segmenter.add_box_prompts(t, z, prompts.boxes)
            if len(prompts.points):
                segmenter.add_point_prompts(t, z, prompts.points, prompts.labels)

    def _run_timepoint_segmentation(self):
        """Segment the current track in the volume of the current timepoint of a 3d timeseries."""
        state = AnnotatorState()
        layer = self._viewer.layers["current_object"]
        t = vutil.current_slice(self._viewer, layer)
        track_id = state.current_track_id

        plan, prompted, _, have_positive_cue = self._collect_prompts_3d(state, track_id, timepoint=t)
        if not prompted or not have_positive_cue:
            print("The track has no valid prompts on this timepoint. The annotator skips the segmentation.")
            return None

        description = f"Segment object {track_id}"
        pbar, pbar_signals = _create_pbar_for_threadworker(description)
        segmenter, embeddings = state.interactive_segmenter, state.image_embeddings

        def segment():
            try:
                with _report_plane_encoding(embeddings, pbar_signals, description):
                    self._push_prompts_3d(segmenter, plan)
                    return segmenter.segment_timepoint(t)
            finally:
                pbar_signals.pbar_stop.emit()

        def finish(mask):
            if not mask.any():
                show_info("The segmentation found no object on this timepoint. The annotator keeps the old mask.")
                return
            layer.data[t][layer.data[t] == track_id] = 0
            layer.data[t][mask] = track_id
            layer.refresh()

        return _start_job(self, segment, finish, viewer=self._viewer)

    def _run_tracking_3d(self):
        """Track the current track through a 3d timeseries, (T, Z, Y, X).

        The rules are those of `_run_tracking`:
        - The track goes forward in time from its first prompted timepoint.
        - A stop annotation or a division bounds the track.
        - A division seeds two daughter tracks.
        """
        state = AnnotatorState()
        track_id = state.current_track_id
        point_layer = self._viewer.layers["point_prompts"]
        shape_layer = self._viewer.layers["prompts"]
        layer = self._viewer.layers["current_object"]

        # A division of a segmented track only erases the track after the division timepoint.
        division_frame = _division_frame_for_track(point_layer, shape_layer, track_id)
        if division_frame is not None and np.any(layer.data[:division_frame + 1] == track_id):
            _end_track_at_division(self._viewer, layer, track_id, division_frame)
            return None

        plan, prompted, stops, have_positive_cue = self._collect_prompts_3d(state, track_id)
        t_range = _tracking_range(prompted, stops, have_positive_cue, state.image_shape[0], division_frame)
        if t_range is None:
            return _finish_tracking(self._viewer, track_id, division_frame)

        from micro_sam.v2.prompt_based_tracking import pack_mask, unpack_mask

        description = f"Track object {track_id}"
        pbar, pbar_signals = _create_pbar_for_threadworker(description)
        segmenter, embeddings = state.interactive_segmenter, state.image_embeddings
        progress_update = _progress_update(pbar_signals)
        volume_shape = state.image_shape[1:]

        def propagate():
            try:
                with _report_plane_encoding(embeddings, pbar_signals, description):
                    self._push_prompts_3d(segmenter, plan)
                    pbar_signals.pbar_total.emit(segmenter.get_progress_total(t_range))
                    packed_track = {}
                    for t, mask in segmenter.propagate(t_range=t_range):
                        if mask.any():
                            packed_track[t] = pack_mask(mask)
                        pbar_signals.pbar_description.emit(description)
                        progress_update(1)
                    return packed_track
            finally:
                pbar_signals.pbar_stop.emit()

        def finish(packed_track):
            _finish_tracking(
                self._viewer, track_id, division_frame, sorted(packed_track),
                lambda t: unpack_mask(packed_track[t], volume_shape),
            )

        return _start_job(self, propagate, finish, viewer=self._viewer)

    def _run_tracking(self):
        """Execute interactive tracking by propagating the current track's prompts across frames.

        Design boundary: SAM2 only does per-object mask propagation across frames. It has no concept
        of a division / lineage event and never signals one. Everything division-related here is
        mechanistic orchestration on top of the model (reading the user's 'division' annotation,
        bounding propagation, seeding daughters, recording lineage edges) - none of it is a SAM2
        capability. Genuine automatic division detection lives in the automatic-tracking path via
        trackastra, which predicts lineages from per-frame segmentations; it is not SAM2.
        """
        state = AnnotatorState()
        if len(state.image_shape) == 4:
            return self._run_tracking_3d()
        point_layer = self._viewer.layers["point_prompts"]
        box_layer = self._viewer.layers["prompts"]
        layer = self._viewer.layers["current_object"]
        # Propagate the current track. Its propagated mask is labelled with its track id.
        track_id = state.current_track_id
        division_frame = _division_frame_for_track(point_layer, box_layer, track_id)

        # A division is a cleanup, not a (re)segmentation: when the mother is already segmented, its
        # frames up to and including the division are correct (tracking is forward-only), so we just
        # erase it AFTER the division frame and seed the daughters - no SAM2 re-run. Only when the
        # mother is not segmented yet do we fall back to a bounded propagation so it still gets
        # created up to the division frame.
        if division_frame is not None and np.any(layer.data[:division_frame + 1] == track_id):
            _end_track_at_division(self._viewer, layer, track_id, division_frame)
            return None

        propagation = _track_propagation(state, track_id, division_frame, point_layer, box_layer)
        if propagation is None:
            return _finish_tracking(self._viewer, track_id, division_frame)
        point_prompts, box_prompts, z_range = propagation

        def finish(seg):
            masks = seg == 1
            frames = np.flatnonzero(masks.any(axis=(1, 2))).tolist()
            _finish_tracking(self._viewer, track_id, division_frame, frames, masks.__getitem__)

        pbar, pbar_signals = _create_pbar_for_threadworker(f"Track object {track_id}")
        segmenter = state.interactive_segmenter

        def propagate():
            try:
                # Reset so a re-run does not accumulate prompts from a previous propagation.
                segmenter.reset_predictor()
                for t, points, labels in point_prompts:
                    segmenter.add_point_prompts(frame_ids=t, points=points, point_labels=labels)
                for t, box in box_prompts:
                    segmenter.add_box_prompts(frame_ids=t, boxes=[box])
                total = segmenter.get_progress_total(z_range)
                pbar_signals.pbar_total.emit(total)
                return segmenter.predict(
                    update_progress=_progress_update(pbar_signals), early_stop_patience=None, z_range=z_range,
                    extend_progress=_progress_extend(pbar_signals, total),
                )
            finally:
                pbar_signals.pbar_stop.emit()

        return _start_job(self, propagate, finish, viewer=self._viewer)


#
# The widgets for interactive segmentation and tracking.
#


def _object_boxes(masks, object_id=None):
    """Return the box (y0, x0, y1, x1) of each object in each slice, keyed by (object_id, z). z is None for 2d."""
    boxes = {}
    for this_id, bb in enumerate(find_objects(masks), start=1):
        if bb is None or (object_id is not None and this_id != object_id):
            continue
        for z in (range(bb[0].start, bb[0].stop) if masks.ndim == 3 else [None]):
            plane = masks if z is None else masks[z]
            ys, xs = np.nonzero(plane[bb[-2:]] == this_id)
            if len(ys) > 0:
                y0, x0 = bb[-2].start, bb[-1].start
                boxes[(this_id, z)] = np.array([y0 + ys.min(), x0 + xs.min(), y0 + ys.max() + 1, x0 + xs.max() + 1])
    return boxes


def _nearest_object(boxes, keys, point):
    """Return the object whose box contains the point, the smallest box first, or else the nearest box."""
    def distance(key):
        y0, x0, y1, x1 = boxes[key]
        dy, dx = max(y0 - point[0], 0, point[0] - y1), max(x0 - point[1], 0, point[1] - x1)
        return np.hypot(dy, dx), (y1 - y0) * (x1 - x0)
    return min(keys, key=distance)


def _assign_prompts(boxes, prompts):
    """Assign each point to the nearest object, see `_nearest_object`, and each box via its center.

    Args:
        boxes: The object boxes, from `_object_boxes`.
        prompts: The points (y, x), labels and boxes (y0, x0, y1, x1) of each slice, keyed by z. z is None for 2d.

    Returns:
        The points, labels and boxes of each object, keyed like the object boxes.
    """
    assigned = {}
    for z, (points, labels, user_boxes) in prompts.items():
        keys = [key for key in boxes if key[1] == z]
        if not keys:
            continue
        for point, label in zip(points, labels):
            object_prompts = assigned.setdefault(_nearest_object(boxes, keys, point), ([], [], []))
            object_prompts[0].append(point)
            object_prompts[1].append(label)
        for box in user_boxes:
            center = (np.asarray(box[:2]) + np.asarray(box[2:])) / 2
            assigned.setdefault(_nearest_object(boxes, keys, center), ([], [], []))[2].append(box)
    return {
        key: (np.array(points).reshape(-1, 2), np.array(labels, dtype=int), user_boxes)
        for key, (points, labels, user_boxes) in assigned.items()
    }


def _prompt_signature(prompts):
    """Return a value that changes when the prompts change."""
    return tuple(
        (z, np.asarray(points).tobytes(), np.asarray(labels).tobytes(), tuple(np.asarray(b).tobytes() for b in boxes))
        for z, (points, labels, boxes) in sorted(prompts.items(), key=lambda item: -1 if item[0] is None else item[0])
    )


def _refine_masks(masks, prompts, object_id=None, seg=None, pbar_init=None, pbar_update=None):
    """Refine the objects of a segmentation with SAM2, with their mask, their box and the prompts.

    The function refines each object on its own, and the object keeps its id. It refines a 3d object
    in each slice that contains it. SAM2 reduces each mask prompt to 256 x 256 pixels, so it can lose
    fine structures.

    Args:
        masks: The segmentation.
        prompts: The points (y, x), labels and boxes (y0, x0, y1, x1) of each slice, keyed by z. z is None
            for 2d. Each point corrects the object it lies in, or the nearest one. A box replaces the box of an object.
        object_id: Refine only this object, with all prompts.
        seg: The segmentation to write the result to. Only the refined objects change in it.
        pbar_init: Optional function that is called with the number of masks to refine.
        pbar_update: Optional function that is called after each refined mask.

    Returns:
        The refined segmentation.
    """
    from micro_sam.v2.prompt_based_segmentation import promptable_segmentation_2d, tiled_promptable_segmentation_2d

    state = AnnotatorState()
    seg = np.zeros_like(masks) if seg is None else seg.copy()
    boxes = _object_boxes(masks, object_id)
    if pbar_init is not None:
        pbar_init(len(boxes))
    if object_id is None:
        object_prompts = _assign_prompts(boxes, prompts)
    else:
        seg[seg == object_id] = 0
        object_prompts = {(object_id, z): object_prompt for z, object_prompt in prompts.items()}

    for (this_id, z), box in boxes.items():
        plane, out = (masks, seg) if z is None else (masks[z], seg[z])
        points, labels, user_boxes = object_prompts.get((this_id, z), (np.zeros((0, 2)), np.zeros(0, dtype=int), []))
        if len(user_boxes) > 0:
            box = np.asarray(user_boxes[-1])
        # The box must contain the positive points, so that they can grow the object.
        positive = points[labels == 1]
        if len(positive) > 0:
            lower, upper = np.minimum(box[:2], positive.min(axis=0)), np.maximum(box[2:], positive.max(axis=0) + 1)
            box = np.concatenate([lower, upper])
        if z is not None:
            pred = state.interactive_segmenter.segment_slice(
                frame_idx=z, points=points[:, ::-1].copy(), labels=labels, boxes=[box[[1, 0, 3, 2]]],
                masks=[plane == this_id],
            )
        elif _embeddings_are_tiled(state):
            pred = tiled_promptable_segmentation_2d(
                state.predictor, state.image_embeddings, points=points, labels=labels, boxes=[box],
                masks=[plane == this_id], devices=state.inference_devices,
            )
        else:
            pred = promptable_segmentation_2d(
                state.predictor, points=points, labels=labels, boxes=[box], masks=[plane == this_id]
            )
        # An object does not overwrite an object with a lower id.
        if pred is not None:
            out[(np.asarray(pred).squeeze() > 0) & (out == 0)] = this_id
        if pbar_update is not None:
            pbar_update(1)
    return seg


class InteractiveSegmentationWidget(_WidgetBase):
    """Interactive segmentation widget combining the prompt menu, segmentation and clearing.

    This widget adapts to the data dimensionality and works with both SAM and SAM2 models.
    For 3d data it exposes a single 'Apply to Volume' checkbox that governs both segmentation and
    clearing (current slice vs. the whole volume / all slices), plus a batched toggle (SAM2 volume
    mode) for multi-object segmentation.

    Args:
        viewer: The napari viewer.
        ndim: The number of spatial dimensions of the data (2 or 3).
        prompt_widget: The point prompt label menu created by `create_prompt_menu`.
        parent: The parent Qt widget.
    """

    segment_requested = Signal()

    def __init__(self, viewer, ndim, prompt_widget, parent=None):
        super().__init__(parent=parent)
        self._viewer = viewer
        self._ndim = ndim
        self._prompt_widget = prompt_widget
        self.batched = False
        self.apply_to_volume = False
        self._segment_widget = None
        self._propagation_settings = None
        # The object id, the prompts and the old mask of the last refinement of one object.
        self._last_id_run = None
        self._create_widget()

    def _create_widget(self):
        # Prompt label menu.
        self.layout().addWidget(self._prompt_widget.native)

        self.clear_button = QtWidgets.QPushButton("Clear Annotations [Shift + C]")
        self.clear_button.setToolTip(get_tooltip("unified_segment", "clear_button"))
        self.clear_button.clicked.connect(lambda: self.clear())

        self.segment_button = QtWidgets.QPushButton("Segment Object [S]")
        self.segment_button.setToolTip(get_tooltip("unified_segment", "segment_button"))
        self.segment_button.clicked.connect(lambda: self.segment())

        # The 'Mask Refinement' checkbox goes to the far right of the checkbox row, its controls below the buttons.
        mask_input_widget = self._create_mask_input_widget()

        # Segmentation controls.
        if self._ndim == 2:
            # 2d: a 'batched' toggle above the side-by-side segment and clear buttons.
            self.batched_checkbox = self._add_boolean_param(
                "batched",
                self.batched,
                title="Batched",
                tooltip=get_tooltip("unified_segment", "batched"),
            )
            checkbox_row = QtWidgets.QHBoxLayout()
            checkbox_row.addWidget(self.batched_checkbox)
            checkbox_row.addStretch()
            checkbox_row.addWidget(self.mask_refinement_checkbox)
            self.layout().addLayout(checkbox_row)
        else:
            # 3d: use the volumetric segmentation widget purely as the segmentation engine.
            # It does not show its own controls. The interactive widget owns the 'Apply to Volume'
            # and 'Batched' checkboxes and drives the engine's attributes. The 'Apply to Volume'
            # checkbox governs both segmentation (slice vs. volume) and clearing (current slice
            # vs. all slices). It is kept hidden but parented so it does not float as a window.
            self._segment_widget = UnifiedSegmentWidget(self._viewer, tracking=False)
            self._segment_widget.setVisible(False)
            self.layout().addWidget(self._segment_widget)

            # Batched multi-object segmentation. Works for both a single slice and the whole
            # volume, so it is always available.
            self.batched_checkbox = self._add_boolean_param(
                "batched",
                self.batched,
                title="Batched",
                tooltip=get_tooltip("unified_segment", "batched"),
            )
            self.batched_checkbox.stateChanged.connect(self._on_batched_changed)

            self.apply_to_volume_checkbox = self._add_boolean_param(
                "apply_to_volume",
                self.apply_to_volume,
                title="Apply to Volume",
                tooltip=get_tooltip("unified_segment", "apply_to_volume"),
            )
            self.apply_to_volume_checkbox.stateChanged.connect(self._on_apply_to_volume_changed)

            # Place the checkboxes side by side: 'Batched' on the left, the others pushed to the right.
            checkbox_row = QtWidgets.QHBoxLayout()
            checkbox_row.addWidget(self.batched_checkbox)
            checkbox_row.addStretch()
            checkbox_row.addWidget(self.apply_to_volume_checkbox)
            checkbox_row.addWidget(self.mask_refinement_checkbox)
            self.layout().addLayout(checkbox_row)

            # SAM2 volume-mode propagation controls (early stopping + z-range). Hidden until the
            # user enables 'Apply to Volume' with a SAM2 model. The controls drive the engine.
            self._propagation_settings = self._create_propagation_settings()
            self._propagation_settings.setVisible(False)
            self.layout().addWidget(self._propagation_settings)

        # Place the segment and clear buttons side by side.
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(self.segment_button)
        button_row.addWidget(self.clear_button)
        self.layout().addLayout(button_row)

        self.layout().addWidget(mask_input_widget)

        # Scribbles describe corrections for one object and cannot be assigned unambiguously to
        # separate objects in batched mode. Keep the control in sync as scribbles are added or
        # removed from the shared prompt layer.
        self._viewer.layers["prompts"].events.data.connect(self._update_batched_visibility)

        self._update_batched_visibility()

    def _update_batched_visibility(self, event=None):
        """Disable batched segmentation while one or more scribble prompts are present."""
        prompt_layer = self._viewer.layers["prompts"]
        have_scribbles = any(shape_type in vutil.SCRIBBLE_SHAPE_TYPES for shape_type in prompt_layer.shape_type)
        if have_scribbles and self.batched_checkbox.isChecked():
            self.batched_checkbox.setChecked(False)

        self.batched_checkbox.setEnabled(not have_scribbles)
        tooltip_key = "batched_scribble_disabled" if have_scribbles else "batched"
        self.batched_checkbox.setToolTip(get_tooltip("unified_segment", tooltip_key))

    def _create_mask_input_widget(self):
        """Build the 'Mask Refinement' checkbox and the controls that it shows."""
        container = QtWidgets.QWidget()
        container.setLayout(QtWidgets.QVBoxLayout())

        # The layers are read when the dropdown opens, so no layer events need to be connected.
        self.mask_layers = CheckableComboBox([], noun="layers", get_items=self._mask_layer_names)
        self.mask_layers.setToolTip(get_tooltip("mask_inputs", "layers"))
        layer_row = QtWidgets.QHBoxLayout()
        layer_label = QtWidgets.QLabel("Mask Layer")
        layer_label.setToolTip(get_tooltip("mask_inputs", "layers"))
        layer_row.addWidget(layer_label)
        layer_row.addWidget(self.mask_layers)
        container.layout().addLayout(layer_row)

        # The value 0 shows as 'auto'.
        self.mask_object_id_param, layout = self._add_int_param(
            "mask_object_id", 0, min_val=0, max_val=2**31 - 1, title="Object",
            tooltip=get_tooltip("mask_inputs", "object_id"),
        )
        self.mask_object_id_param.setSpecialValueText("auto")
        # The color of the object in the label layer.
        self.mask_object_color = QtWidgets.QLabel()
        self.mask_object_color.setFixedSize(20, 20)
        layout.addWidget(self.mask_object_color)
        self.mask_object_id_param.valueChanged.connect(self._update_mask_object_color)
        self.mask_layers.selection_changed.connect(self._update_mask_object_color)
        self._update_mask_object_color()
        self.mask_pick_button = QtWidgets.QPushButton("Pick")
        self.mask_pick_button.setCheckable(True)
        self.mask_pick_button.setToolTip(get_tooltip("mask_inputs", "pick"))
        self.mask_pick_button.toggled.connect(self._on_mask_pick_toggled)
        layout.addWidget(self.mask_pick_button)
        container.layout().addLayout(layout)

        self.keep_masks_button = QtWidgets.QPushButton("Keep Masks")
        self.keep_masks_button.setToolTip(get_tooltip("mask_inputs", "keep_masks_button"))
        self.keep_masks_button.clicked.connect(lambda: self.keep_masks())
        container.layout().addWidget(self.keep_masks_button)

        # The controls show only in the mask refinement mode.
        container.setVisible(False)
        self.mask_refinement = False
        self.mask_refinement_checkbox = self._add_boolean_param(
            "mask_refinement", self.mask_refinement, title="Mask Refinement",
            tooltip=get_tooltip("mask_inputs", "settings"),
        )
        # The text goes left of the box, because the checkbox is at the right edge.
        self.mask_refinement_checkbox.setLayoutDirection(Qt.RightToLeft)
        self.mask_refinement_checkbox.stateChanged.connect(lambda state: container.setVisible(bool(state)))
        # NOTE: The mask refinement is deactivated in the annotator for now. CP and AA will discuss its UX
        # and bring it back, if needed. The backend stays.
        self.mask_refinement_checkbox.setVisible(False)
        return container

    def _on_mask_pick_toggled(self, checked):
        """Start or stop the pick mode, in which a click on an object of the label layer selects its id."""
        if checked:
            self.mask_layers.update_items()
            name = (self.mask_layers.selected() + ["current_object"])[0]
            layer = self._viewer.layers[name]
            # The label layer must be active to get the click, and must not paint with it.
            self._pick_state = (layer, layer.mode, self._viewer.layers.selection.active)
            self._viewer.layers.selection.active = layer
            layer.mode = "pan_zoom"
            layer.mouse_drag_callbacks.append(self._pick_mask_object)
        elif getattr(self, "_pick_state", None) is not None:
            layer, mode, active = self._pick_state
            self._pick_state = None
            if self._pick_mask_object in layer.mouse_drag_callbacks:
                layer.mouse_drag_callbacks.remove(self._pick_mask_object)
            layer.mode = mode
            if active in self._viewer.layers:
                self._viewer.layers.selection.active = active

    def _pick_mask_object(self, layer, event):
        """Select the id of the object under the click, and stop the pick mode."""
        value = layer.get_value(
            event.position, view_direction=event.view_direction, dims_displayed=event.dims_displayed, world=True
        )
        if value is not None:
            self.mask_object_id_param.setValue(int(value))
        # Stop the pick mode after this callback, because it changes the list of callbacks.
        QTimer.singleShot(0, lambda: self.mask_pick_button.setChecked(False))

    def _update_mask_object_color(self, *args):
        """Show the color of the selected object, as the first selected label layer or the current object shows it."""
        object_id = self.mask_object_id_param.value()
        names = [name for name in self.mask_layers.selected() if name in self._viewer.layers] + ["current_object"]
        color = None if object_id == 0 else self._viewer.layers[names[0]].get_color(object_id)
        if color is None:
            self.mask_object_color.setStyleSheet("border: 1px solid gray;")
        else:
            red, green, blue = (np.asarray(color[:3]) * 255).astype(int)
            self.mask_object_color.setStyleSheet(f"background-color: rgb({red}, {green}, {blue});")

    def _mask_layer_names(self):
        internal_layers = ("current_object",)
        return [
            layer.name for layer in self._viewer.layers
            if isinstance(layer, napari.layers.Labels) and layer.name not in internal_layers
        ]

    def _get_mask_inputs(self):
        """Merge the selected layers of the mask inputs. If this is not possible, show an error and return None."""
        if _validate_embeddings(self._viewer):
            return None
        layers = [self._viewer.layers[name] for name in self.mask_layers.selected()]
        if not layers:
            _generate_message("error", "Select a label layer for the mask refinement first.")
            return None
        try:
            return vutil.merge_label_layers(layers, self._viewer.layers["current_object"].data.shape)
        except ValueError as e:
            _generate_message("error", str(e))
            return None

    def write_masks_back(self):
        """Write the objects of the current object back to the selected label layers that contain them.

        An object replaces its old mask in the layer. It does not overwrite the other objects of the layer.
        """
        seg = self._viewer.layers["current_object"].data
        self.mask_layers.update_items()
        for name in self.mask_layers.selected():
            layer = self._viewer.layers[name]
            if layer.data.shape != seg.shape:
                continue
            object_ids = np.intersect1d(np.unique(seg), np.unique(layer.data))
            object_ids = object_ids[object_ids != 0]
            if len(object_ids) == 0:
                continue
            data = np.asarray(layer.data).copy()
            data[np.isin(data, object_ids)] = 0
            refined = np.isin(seg, object_ids) & (data == 0)
            data[refined] = seg[refined]
            layer.data = data
            # These objects are committed now, so the commit must not add them a second time.
            if name == "committed_objects":
                current_object = self._viewer.layers["current_object"]
                current_object.data = np.where(np.isin(current_object.data, object_ids), 0, current_object.data)

    def keep_masks(self):
        """Copy the selected mask inputs to the current object, without refining them.

        With an object id, it copies only this object. The other objects of the current object do not change.
        """
        self.mask_layers.update_items()
        masks = self._get_mask_inputs()
        if masks is None:
            return
        object_id = self.mask_object_id_param.value()
        if object_id != 0 and not np.any(masks == object_id):
            msg = f"The object {object_id} is not in the selected label layers. Select one of their ids, or 'auto'."
            return _generate_message("error", msg)
        if object_id != 0:
            seg = self._viewer.layers["current_object"].data.copy()
            seg[seg == object_id] = 0
            seg[masks == object_id] = object_id
            masks = seg
        self._last_id_run = None
        self.segment_requested.emit()
        self._viewer.layers["current_object"].data = masks

    def _get_mask_prompts(self):
        """Return the points (y, x), labels and boxes (y0, x0, y1, x1) of the prompts in each slice, keyed by z."""
        point_layer, shape_layer = self._viewer.layers["point_prompts"], self._viewer.layers["prompts"]
        if self._ndim == 2:
            slices = [None]
        else:
            z_values = np.concatenate([np.round(point_layer.data[:, 0]), [shape[0, 0] for shape in shape_layer.data]])
            slices = [int(z) for z in np.unique(z_values)]
        shape = self._viewer.layers["current_object"].data.shape[-2:]
        prompts = {}
        for z in slices:
            frame = vutil.collect_frame_prompts(point_layer, shape_layer, shape, i=z, with_stop_annotation=False)
            if len(frame.points) > 0 or len(frame.boxes) > 0:
                prompts[z] = (frame.points.reshape(-1, 2), frame.labels, frame.boxes)
        return prompts

    def _segment_masks(self):
        """Refine the objects of the selected mask inputs and show them in the current object."""
        masks = self._get_mask_inputs()
        if masks is None:
            return
        object_id = self.mask_object_id_param.value() or None
        if object_id is not None and not np.any(masks == object_id):
            msg = f"The object {object_id} is not in the selected label layers. Select one of their ids, or 'auto'."
            return _generate_message("error", msg)

        # With an object id, the other objects of the current result do not change.
        _remove_prompts_outside_image(self._viewer)
        prompts = self._get_mask_prompts()
        current, signature = None, _prompt_signature(prompts)
        if object_id is not None:
            current = self._viewer.layers["current_object"].data.copy()
            # The same prompts with a new id: the last run used the wrong id, so restore its object first.
            last_run = self._last_id_run
            if last_run is not None and last_run[0] != object_id and last_run[1] == signature:
                previous_id, _, previous_mask = last_run
                current[current == previous_id] = 0
                current[previous_mask & (current == 0)] = previous_id
            self._last_id_run = (object_id, signature, current == object_id)
        else:
            self._last_id_run = None

        pbar, pbar_signals = _create_pbar_for_threadworker("Refine masks")

        def refine():
            try:
                return _refine_masks(
                    masks, prompts, object_id, current, pbar_signals.pbar_total.emit, _progress_update(pbar_signals)
                )
            finally:
                pbar_signals.pbar_stop.emit()

        def finish(seg):
            self._viewer.layers["current_object"].data = seg

        return _start_job(self, refine, finish, viewer=self._viewer)

    def _create_propagation_settings(self):
        """Build the SAM2 volume-mode propagation controls (early stopping + z-range slider).

        The controls live on the visible interactive widget and write their values into the hidden
        'UnifiedSegmentWidget' engine, which reads 'early_stop_patience' and 'z_range' at run time.
        """
        container = QtWidgets.QWidget()
        container.setLayout(QtWidgets.QVBoxLayout())

        # Stop after this many consecutive empty slices (0 disables early stopping).
        self.early_stop_patience = 2
        self.early_stop_patience_param, layout = self._add_int_param(
            "early_stop_patience", self.early_stop_patience, min_val=0, max_val=100,
            title="Stop after empty slices", tooltip=get_tooltip("segmentnd", "early_stop_patience"),
        )
        self.early_stop_patience_param.valueChanged.connect(self._sync_propagation_settings)
        container.layout().addLayout(layout)

        # Full-volume propagation (default) vs. a restricted z-range.
        self.use_full_z_range = True
        self.full_z_range_checkbox = self._add_boolean_param(
            "use_full_z_range", self.use_full_z_range,
            title="Propagate through all slices",
            tooltip=get_tooltip("segmentnd", "use_full_z_range"),
        )
        container.layout().addWidget(self.full_z_range_checkbox)

        # The labeled range slider collapses to zero height when sharing a row with a text label,
        # so it gets its own full-width row with the caption above it and a minimum height.
        z_range_label = QtWidgets.QLabel("Propagation Z-Range")
        z_range_label.setToolTip(get_tooltip("segmentnd", "z_range"))
        container.layout().addWidget(z_range_label)
        self.z_range_slider = QLabeledRangeSlider(Qt.Orientation.Horizontal)
        self.z_range_slider.setRange(0, 1)
        self.z_range_slider.setValue((0, 1))
        self.z_range_slider.setToolTip(get_tooltip("segmentnd", "z_range"))
        self.z_range_slider.setEnabled(not self.use_full_z_range)
        self.z_range_slider.setMinimumHeight(40)
        self.z_range_slider.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        container.layout().addWidget(self.z_range_slider)

        self.full_z_range_checkbox.stateChanged.connect(self._on_full_z_range_changed)
        self.z_range_slider.valueChanged.connect(self._sync_propagation_settings)

        return _make_collapsible(
            container, title="Volume Propagation Settings", tooltip=get_tooltip("segmentnd", "settings"),
        )

    def _on_full_z_range_changed(self, state):
        """Enable/disable the z-range slider and push the change to the engine."""
        self.use_full_z_range = bool(state)
        self.z_range_slider.setEnabled(not self.use_full_z_range)
        self._sync_propagation_settings()

    def _update_z_range_slider(self):
        """Match the z-range slider extent to the depth of the loaded volume."""
        state = AnnotatorState()
        if state.image_shape is None:
            return
        z_max = int(state.image_shape[0]) - 1
        if z_max < 0:
            return
        lo, hi = self.z_range_slider.value()
        self.z_range_slider.setRange(0, z_max)
        if not self.use_full_z_range and hi <= z_max and lo < hi:
            self.z_range_slider.setValue((lo, hi))
        else:
            self.z_range_slider.setValue((0, z_max))

    def _sync_propagation_settings(self, *args):
        """Write the propagation controls into the hidden segmentation engine."""
        if self._segment_widget is None:
            return
        self._segment_widget.early_stop_patience = int(self.early_stop_patience_param.value())
        if bool(self.use_full_z_range):
            self._segment_widget.z_range = None
        else:
            self._segment_widget.z_range = tuple(int(v) for v in self.z_range_slider.value())

    def _on_apply_to_volume_changed(self, state):
        """Sync the shared volume mode to the segmentation engine."""
        self.apply_to_volume = bool(state)
        self._segment_widget.apply_to_volume = self.apply_to_volume

        # Show the propagation controls only in volume mode with a loaded model. Then fit the slider to the volume.
        if self._propagation_settings is not None:
            show = self.apply_to_volume and AnnotatorState().predictor is not None
            self._propagation_settings.setVisible(show)
            if show:
                self._update_z_range_slider()
                self._sync_propagation_settings()

    def _on_batched_changed(self, state):
        """Sync the batched mode to the segmentation engine."""
        self.batched = bool(state)
        self._segment_widget.batched = self.batched

    def segment(self, viewer=None):
        """Run interactive segmentation for the current prompts, or refine the selected mask inputs.

        Returns:
            The worker of the background job, or None if the segmentation does not run as a job.
        """
        if _job_running():
            return None
        self.segment_requested.emit()
        if self.mask_refinement:
            self.mask_layers.update_items()
            return self._segment_masks()
        elif self._ndim == 2:
            _segment_object_2d(self._viewer, batched=bool(self.batched))
        else:
            self._sync_propagation_settings()
            return self._segment_widget(self._viewer)

    def clear(self, viewer=None):
        """Clear the current annotations."""
        if _job_running():
            return
        if self._segment_widget is not None:
            self._segment_widget.reset_last_volume_run()

        if self._ndim == 2 or self.apply_to_volume:
            vutil.clear_annotations(self._viewer)
        else:
            i = vutil.current_slice(self._viewer, self._viewer.layers["current_object"])
            vutil.clear_annotations_slice(self._viewer, i=i)

        # If this is a SAM2 promptable segmentation workflow,
        # reset the prompts after the user clears the annotations.
        state = AnnotatorState()
        if state.interactive_segmenter is not None:
            state.interactive_segmenter.reset_predictor()

        gc.collect()


class InteractiveTrackingWidget(_WidgetBase):
    """Merged interactive widget for the tracking annotator.

    Combines the prompt label menu, the track id / track state menus and the segment / clear
    controls into a single container, mirroring the segmentation annotator's
    'InteractiveSegmentationWidget'. The 'Apply to All Frames' checkbox governs both segmentation
    (current frame vs. propagating across the whole video) and clearing (current frame vs. all
    frames). A hidden 'UnifiedSegmentWidget' is used purely as the segmentation engine.

    Args:
        viewer: The napari viewer.
        tracking_widget: The combined prompt label / track id / track state menu created by
            'create_tracking_menu'.
        parent: The parent Qt widget.
    """

    segment_requested = Signal()

    def __init__(self, viewer, tracking_widget, parent=None):
        super().__init__(parent=parent)
        self._viewer = viewer
        self._tracking_widget = tracking_widget
        self.apply_to_volume = False
        self._segment_widget = None
        self._create_widget()

    def _create_widget(self):
        # The combined prompt label / track id / track state menus (one container so the three
        # dropdowns share an aligned label column).
        self.layout().addWidget(self._tracking_widget.native)

        # Hidden segmentation engine: owns the per-frame and propagation logic, driven via its
        # 'apply_to_volume' attribute. Its own controls are not shown.
        self._segment_widget = UnifiedSegmentWidget(self._viewer, tracking=True)
        self._segment_widget.setVisible(False)
        self.layout().addWidget(self._segment_widget)

        # 'Apply to All Frames' toggles between segmenting the current frame and propagating the track.
        self.apply_to_volume_checkbox = self._add_boolean_param(
            "apply_to_volume", self.apply_to_volume, title="Apply to All Frames",
            tooltip=get_tooltip("unified_segment", "apply_to_volume"),
        )
        self.apply_to_volume_checkbox.stateChanged.connect(self._on_apply_to_volume_changed)
        self.layout().addWidget(self.apply_to_volume_checkbox)

        # 'Segment Object' / 'Clear Annotations' side by side.
        self.segment_button = QtWidgets.QPushButton("Segment Object [S]")
        self.segment_button.setToolTip(get_tooltip("unified_segment", "segment_button"))
        self.segment_button.clicked.connect(lambda: self.segment())
        self.clear_button = QtWidgets.QPushButton("Clear Annotations [Shift + C]")
        self.clear_button.setToolTip(get_tooltip("unified_segment", "clear_button"))
        self.clear_button.clicked.connect(lambda: self.clear())
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(self.segment_button)
        button_row.addWidget(self.clear_button)
        self.layout().addLayout(button_row)

    def _on_apply_to_volume_changed(self, state):
        self.apply_to_volume = bool(state)
        self._segment_widget.apply_to_volume = self.apply_to_volume

    def segment(self, viewer=None):
        """Run interactive tracking segmentation for the current prompts.

        Returns:
            The worker of the background job, or None if the segmentation does not run as a job.
        """
        if _job_running():
            return None
        # Napari keeps the last prompt selected, so the menus would still change it.
        for name in ("point_prompts", "prompts"):
            self._viewer.layers[name].selected_data = set()
        self.segment_requested.emit()
        return self._segment_widget(self._viewer)

    def clear(self, viewer=None):
        """Clear the annotations: the current frame, or all frames in 'Apply to All Frames' mode."""
        if _job_running():
            return

        if self.apply_to_volume:
            vutil.clear_annotations(self._viewer)
            _reset_tracking_state(self._viewer)
        else:
            i = vutil.current_slice(self._viewer, self._viewer.layers["current_object"])
            vutil.clear_annotations_slice(self._viewer, i=i)

        state = AnnotatorState()
        if state.interactive_segmenter is not None:
            state.interactive_segmenter.reset_predictor()
        gc.collect()


#
# The functionality and widgets for automatic segmentation.
#


# Every automatic segmentation mode runs off the UniSAM2 decoder predictions, so a model without a
# decoder has no automatic segmentation at all.
NO_DECODER_MESSAGE = (
    "Automatic segmentation requires a UniSAM2 model with a decoder. Load one via the model dropdown "
    "or the 'custom weights' path in the embedding widget. A model trained for interactive segmentation "
    "only has no decoder."
)

# APG prompts the SAM2 video predictor with every candidate, which needs an accelerator to finish in
# a reasonable time. This applies to a whole volume and to tracking (which prompts per frame); plain
# 2d APG on an image or a single slice has no such restriction and runs on the CPU like the other
# modes. This is an annotator-level restriction only - 'micro_sam.v2.automatic_prompt_generation' and
# the CLI still run wherever they are pointed.
APG_ACCELERATORS = ("cuda", "mps")


def _apg_runs_on_this_device(state):
    """Whether APG's video-predictor path can run on the device the model is loaded on.

    Args:
        state: The annotator state, holding the loaded decoder.

    Returns:
        Whether the device is one APG's volume / tracking path supports.
    """
    return util.device_type(next(state.decoder.parameters()).device) in APG_ACCELERATORS


def _apg_error(state, volumetric, is_tracking=False):
    """Why APG cannot run in the annotator for this data, if it cannot.

    The device rule is per data kind, not per run: volumetric data and a timeseries go through the
    video predictor, so APG is unavailable for the whole widget on the CPU - a single slice or frame
    of them included. A plain 2d image prompts the image predictor and runs anywhere. Tiled embeddings
    are no restriction, because `TiledAutomaticPromptGenerator` segments a tiled volume block by block.

    Args:
        state: The annotator state, holding the loaded decoder.
        volumetric: Whether the widget's data is volumetric (a volume or a timeseries).
        is_tracking: Whether this is the automatic tracking widget.

    Returns:
        The error message, or None if the APG run is supported.
    """
    if (volumetric or is_tracking) and not _apg_runs_on_this_device(state):
        data_kind = "tracking" if is_tracking else "volumetric data"
        return (
            f"APG is not available for {data_kind} on the CPU, since it prompts the video predictor "
            "for every candidate. Use the 'sparse' or 'dense' mode instead."
        )
    return None


class AutoSegmentWidget(_WidgetBase):
    """Automatic segmentation widget for SAM2 with the APG, sparse and dense modes.

    Subclasses set `_is_tracking = True` to hide the z-tiling controls (tracking segments per frame
    in 2d, so z-tiling does not apply).

    All modes need a UniSAM2 decoder. Automatic prompt generation (APG) derives point prompts from
    the decoder predictions and applies them to the interactive branch; it is the default on CUDA
    and MPS. The sparse mode (AIS) is the CPU default. Sparse and dense modes post-process the
    decoder predictions directly. Without a decoder there is no automatic segmentation: the run
    button is disabled until a model that has one is loaded.

    Disk-backed caching of the state is opted into via the 'cache automatic segmentation state'
    checkbox in the embedding settings (read here through the embedding widget); when off, the state
    is kept in memory only.

    Args:
        viewer: The napari viewer.
        with_decoder: Whether the loaded model has a UniSAM2 decoder for automatic segmentation.
        volumetric: Whether the data is volumetric (3d).
        parent: The parent Qt widget.
    """

    segmentation_finished = Signal()

    _is_tracking = False
    MODES = ("apg", "sparse", "dense")
    # The (section, name) of the run button's tooltip; the tracking subclass has its own.
    _RUN_TOOLTIP = ("autosegment", "run_button")

    def __init__(self, viewer, with_decoder, volumetric, parent=None):
        super().__init__(parent)
        self._viewer = viewer
        self.with_decoder = with_decoder
        self.volumetric = volumetric
        # Every mode needs a decoder. APG additionally needs an accelerator for volumetric data and
        # for tracking, so it is dropped from the list there - see '_available_modes'.
        self.mode = self._default_mode()
        self.settings = None
        # z block / halo for 3d decoder inference: the volume is decoded in z chunks to bound memory.
        # These only matter for volumetric decoder modes. Set 'tile_z' >= the slice count for no z-tiling.
        from micro_sam.v2.util import DEFAULT_TILE_Z, DEFAULT_HALO_Z
        self.tile_z, self.halo_z = DEFAULT_TILE_Z, DEFAULT_HALO_Z
        # Cache of the (initialized) segmentation generator so changing post-processing parameters
        # only re-runs 'generate', not the expensive UniSAM2 inference. Keyed by the inputs.
        self._segmenter = None
        self._segmenter_key = None
        # The decoder prediction the generator is built from. It does not depend on the mode, so it
        # outlives the generator and is shared by 'sparse', 'dense' and 'apg'.
        self._decoder_state = None
        self._decoder_state_key = None
        self._decoder_state_save_path = None
        # The APG proposals, so that changing only the merge parameters skips the prompting.
        self._proposals = None
        self._proposals_key = None
        self._create_widget()

    def _apg_is_available(self):
        # A plain 2d image prompts the image predictor and runs anywhere. Volumetric data and a
        # timeseries go through the video predictor, which needs an accelerator. Before the model is
        # loaded ('Compute Embeddings') the device is not known yet, so APG is offered and the sync
        # afterwards ('_reset_segmentation_mode') settles it.
        if not (self.volumetric or self._is_tracking):
            return True
        state = AnnotatorState()
        return state.decoder is None or _apg_runs_on_this_device(state)

    def _available_modes(self):
        """The modes offered for this widget's data on the loaded device.

        Returns:
            The mode names, in dropdown order. The first is the default.
        """
        from micro_sam._model_settings import DEFAULT_POSTPROCESSING
        from micro_sam.v2.util import DEFAULT_MODEL, parameter_family

        # Only a model with dense defaults segments neurites, e.g. not the EM organelle models.
        model_type = getattr(self, "model_type", None) or DEFAULT_MODEL
        has_dense = "dense" in DEFAULT_POSTPROCESSING.get(parameter_family(model_type), {}).get(model_type[:6], {})
        modes = self.MODES if has_dense else tuple(mode for mode in self.MODES if mode != "dense")
        if not self._apg_is_available():
            return tuple(mode for mode in modes if mode != "apg")

        # Tiled APG can take hours on CPU. Prefer the direct decoder post-processing there,
        # while retaining APG as an explicit choice for 2d images. Before model loading, use
        # the available hardware; afterwards the decoder's device is authoritative, including
        # when the user explicitly chose CPU on a machine with an accelerator.
        state = AnnotatorState()
        device = util.get_device() if state.decoder is None else next(state.decoder.parameters()).device
        if util.device_type(device) not in APG_ACCELERATORS:
            return ("sparse", *(mode for mode in modes if mode != "sparse"))
        return modes

    def _default_mode(self):
        return self._available_modes()[0]

    def _mode_choices(self):
        return tuple(self.mode_dropdown.itemText(i) for i in range(self.mode_dropdown.count()))

    def _create_widget(self):
        # The mode dropdown, then the 'Apply to volume' switch (3d only) in its own row.
        self.mode_dropdown, mode_layout = self._add_choice_param(
            "mode",
            self.mode,
            list(self._available_modes()),
            title="Mode",
            update=self._on_mode_changed,
            tooltip=get_tooltip("autosegment", "mode"),
        )
        self.layout().addLayout(mode_layout)

        if self.volumetric:
            self.apply_to_volume = False
            self.apply_to_volume_checkbox = self._add_boolean_param(
                "apply_to_volume",
                self.apply_to_volume,
                title="Apply to Volume",
                tooltip=get_tooltip("autosegment", "apply_to_volume"),
            )
            # The handler reads 'apply_to_volume', so it must run after the checkbox updates it.
            self.apply_to_volume_checkbox.stateChanged.connect(self._on_apply_to_volume_changed)
            self.layout().addWidget(self.apply_to_volume_checkbox)

        # Advanced post-processing settings, shown inline and refreshed on mode change.
        self.settings = self._make_settings_widget()
        self.layout().addWidget(self.settings)

        # Run button. It is only active with a decoder, since every mode needs one.
        self.run_button = QtWidgets.QPushButton("Automatic Segmentation")
        self.run_button.clicked.connect(self.__call__)
        self.layout().addWidget(self.run_button)
        self._update_run_button()

    def _update_run_button(self):
        # Without a decoder none of the modes can run, so the button is disabled and says why.
        self.run_button.setEnabled(self.with_decoder)
        self.run_button.setToolTip(get_tooltip(*self._RUN_TOOLTIP) if self.with_decoder else NO_DECODER_MESSAGE)

    def _reset_segmentation_mode(self, with_decoder, model_type=None):
        # If neither the decoder availability, the offered modes nor the model changed there is nothing
        # to rebuild. The device can change the offered modes (volumes/tracking) or their order
        # (the CPU default is sparse, even for 2d), triggering a reset to the new default. The model
        # selects the default parameters, see 'default_postprocessing' and 'default_prompt_generation'.
        modes = self._available_modes()
        model_changed = model_type is not None and model_type != getattr(self, "model_type", None)
        if with_decoder == self.with_decoder and modes == self._mode_choices() and not model_changed:
            return
        if model_type is not None:
            self.model_type = model_type
            modes = self._available_modes()
        self.with_decoder = with_decoder
        self._update_run_button()

        # Rebuild the list and go back to the default mode for the newly loaded model.
        self.mode_dropdown.blockSignals(True)
        self.mode_dropdown.clear()
        self.mode_dropdown.addItems(list(modes))
        self.mode_dropdown.setCurrentText(self._default_mode())
        self.mode_dropdown.blockSignals(False)

        # Drop the cached segmenter and the decoder prediction, since the loaded model (and so its
        # predictions) changed, and refresh the settings panel to match the new default mode.
        self._release_segmenter()
        self._drop_decoder_state()
        self._on_mode_changed()

    def _on_mode_changed(self, index=None):
        self.mode = self.mode_dropdown.currentText()
        new_settings = self._make_settings_widget()
        self.layout().replaceWidget(self.settings, new_settings)
        self.settings.deleteLater()
        self.settings = new_settings
        _repolish(self)

    def _make_settings_widget(self):
        # All hyperparameters (except mode and apply-to-volume) live in one collapsible
        # 'Advanced Settings' panel. The z block / halo (3d decoder modes) sit at the very top.
        advanced = QtWidgets.QWidget()
        advanced.setLayout(QtWidgets.QVBoxLayout())
        advanced.layout().setContentsMargins(0, 0, 0, 0)
        self._add_z_tiling_params(advanced)
        if self.mode == "apg":
            self._apg_settings(advanced)
        elif self.mode == "dense":
            self._dense_settings(advanced)
        else:
            self._sparse_settings(advanced)

        settings = QtWidgets.QWidget()
        settings.setLayout(QtWidgets.QVBoxLayout())
        settings.layout().setContentsMargins(0, 0, 0, 0)
        advanced_tooltip = get_tooltip("autosegment", "advanced_settings")
        settings.layout().addWidget(_make_collapsible(advanced, title="Advanced Settings", tooltip=advanced_tooltip))
        return settings

    def _add_density_threshold(self, settings):
        self.density_threshold_param, layout = self._add_float_param(
            "density_threshold", self.density_threshold, min_val=0.0, max_val=100.0, step=1.0,
            tooltip=get_tooltip("autosegment", "density_threshold"),
        )
        settings.layout().addLayout(layout)

    def _add_z_tiling_params(self, settings):
        # 3d decoder inference decodes the volume in z blocks (with a halo for context) to bound
        # memory. 'tile_z' and 'halo_z' sit at the top of the settings. Only for volumetric
        # segmentation. 2d and tracking (which segments each frame in 2d) do not use them.
        if not self.volumetric or self._is_tracking:
            return
        self.tile_z_param, tile_row = self._add_int_param(
            "tile_z", self.tile_z, min_val=1, max_val=512, title="Tile Z",
            tooltip=get_tooltip("autosegment", "tile_z"),
        )
        settings.layout().addLayout(tile_row)
        self.halo_z_param, halo_row = self._add_int_param(
            "halo_z", self.halo_z, min_val=0, max_val=128, title="Overlap Z",
            tooltip=get_tooltip("autosegment", "halo_z"),
        )
        settings.layout().addLayout(halo_row)

    def _add_flow_integration_params(self, settings, n_iter, dt=0.5, sigma=1.0):
        self.n_iter = n_iter
        self.n_iter_param, layout = self._add_int_param(
            "n_iter", self.n_iter, min_val=1, max_val=1000, tooltip=get_tooltip("autosegment", "n_iter"),
        )
        settings.layout().addLayout(layout)

        self.dt = dt
        self.dt_param, layout = self._add_float_param(
            "dt", self.dt, min_val=0.0, max_val=5.0, step=0.1, tooltip=get_tooltip("autosegment", "dt"),
        )
        settings.layout().addLayout(layout)

        self.sigma = sigma
        self.sigma_param, layout = self._add_float_param(
            "sigma", self.sigma, min_val=0.0, max_val=10.0, step=0.1, tooltip=get_tooltip("autosegment", "sigma"),
        )
        settings.layout().addLayout(layout)

        # Default to 8 threads for the post-processing flow/multicut backends (a sensible default that
        # does not oversubscribe. The user can raise it up to the spinbox maximum).
        self.n_threads = min(8, mp.cpu_count())
        self.n_threads_param, layout = self._add_int_param(
            "n_threads", self.n_threads, min_val=1, max_val=64, tooltip=get_tooltip("autosegment", "n_threads"),
        )
        settings.layout().addLayout(layout)

    def _sparse_settings(self, settings):
        # Flow-based instance segmentation parameters (LM data).
        from micro_sam.v2.postprocessing import default_postprocessing
        from micro_sam.v2.util import DEFAULT_MODEL
        defaults = default_postprocessing(
            getattr(self, "model_type", None) or DEFAULT_MODEL, "sparse", is_volume=self._run_ndim() == 3,
        )

        self.foreground_threshold = defaults["foreground_threshold"]
        self.foreground_threshold_param, layout = self._add_float_param(
            "foreground_threshold", self.foreground_threshold, min_val=0.0, max_val=1.0, step=0.05,
            tooltip=get_tooltip("autosegment", "foreground_threshold"),
        )
        settings.layout().addLayout(layout)

        self.density_threshold = defaults["density_threshold"]
        self._add_density_threshold(settings)

        self.min_object_size = defaults["min_size"]
        self.min_object_size_param, layout = self._add_int_param(
            "min_object_size", self.min_object_size, min_val=0, max_val=int(1e4),
            tooltip=get_tooltip("autosegment", "min_object_size"),
        )
        settings.layout().addLayout(layout)

        self._add_flow_integration_params(
            settings,
            n_iter=defaults["n_iter"],
            dt=defaults["dt"],
            sigma=defaults["sigma"],
        )

    def _dense_settings(self, settings):
        # Multicut-based instance segmentation parameters (EM data, 2d and 3d).
        from micro_sam.v2.postprocessing import default_postprocessing
        from micro_sam.v2.util import DEFAULT_MODEL
        defaults = default_postprocessing(getattr(self, "model_type", None) or DEFAULT_MODEL, "dense")

        self.beta = defaults["beta"]
        self.beta_param, layout = self._add_float_param(
            "beta", self.beta, min_val=0.0, max_val=1.0, step=0.05,
            tooltip=get_tooltip("autosegment", "beta"),
        )
        settings.layout().addLayout(layout)

        self.density_threshold = defaults["density_threshold"]
        self._add_density_threshold(settings)

        self._add_flow_integration_params(
            settings,
            n_iter=defaults["n_iter"],
            dt=defaults["dt"],
            sigma=defaults["sigma"],
        )

    # The APG parameters with other defaults for a volume, as (widget attribute, key of the defaults).
    _APG_DIMENSION_PARAMS = (
        ("candidate_threshold", "candidate_threshold"), ("min_candidate_size", "min_candidate_size"),
        ("score_threshold", "score_threshold"), ("max_overlap", "max_overlap"),
        ("min_object_size", "min_size"), ("sigma", "sigma"), ("foreground_threshold", "foreground_threshold"),
    )

    def _apg_default_values(self, is_volume):
        """The defaults of the APG parameters that depend on the dimensionality of the run.

        Args:
            is_volume: Whether the run segments a whole volume rather than an image or a slice.

        Returns:
            The default values, keyed by the widget attribute.
        """
        from micro_sam.v2.util import DEFAULT_MODEL
        from micro_sam.v2.automatic_prompt_generation import default_prompt_generation
        model_type = getattr(self, "model_type", None) or DEFAULT_MODEL
        defaults = default_prompt_generation(model_type, is_volume=is_volume)
        values = {attribute: defaults[key] for attribute, key in self._APG_DIMENSION_PARAMS}
        if is_volume:  # A volume has a (low, high) pair of candidate thresholds.
            values["candidate_threshold"], values["candidate_threshold_high"] = defaults["candidate_threshold"]
        values["refine_with_box_prompts"] = defaults["refinement"] == "boxes"
        return values

    def _on_apply_to_volume_changed(self, state=None):
        # Show the parameters of the next run. A slice run and a volume run keep their own values.
        if self.mode != "apg" or len(self._apg_values) < 2:
            return
        is_volume = self._run_ndim() == 3
        previous = self._apg_values[not is_volume]
        for attribute in previous:
            previous[attribute] = getattr(self, attribute)
        for attribute, value in self._apg_values[is_volume].items():
            if attribute == "refine_with_box_prompts":
                self.refine_with_box_prompts_checkbox.setChecked(bool(value))  # also updates the attribute
            else:
                getattr(self, f"{attribute}_param").setValue(value)  # also updates the attribute
        self.candidate_threshold_high_row.setVisible(is_volume)

    def _apg_settings(self, settings):
        from micro_sam.v2.automatic_prompt_generation import (
            DEFAULT_PROMPT_GENERATION, DEFAULT_REFINEMENT, default_prompt_generation,
        )
        from micro_sam.v2.util import DEFAULT_MODEL
        model_type = getattr(self, "model_type", None) or DEFAULT_MODEL
        defaults = default_prompt_generation(model_type, is_volume=False)

        # The parameters of a slice run (False) and of a volume run (True).
        self._apg_values = {False: self._apg_default_values(is_volume=False)}
        if self.volumetric and not self._is_tracking:
            self._apg_values[True] = self._apg_default_values(is_volume=True)
        is_volume = self._run_ndim() == 3
        values = self._apg_values[is_volume]

        self.candidate_threshold = values["candidate_threshold"]
        self.candidate_threshold_param, layout = self._add_float_param(
            "candidate_threshold", self.candidate_threshold, min_val=0.0, max_val=100.0, step=0.1,
            tooltip=get_tooltip("autosegment", "candidate_threshold"),
        )
        settings.layout().addLayout(layout)

        if self.volumetric and not self._is_tracking:
            # Only a volume run uses the second threshold.
            self.candidate_threshold_high = self._apg_values[True]["candidate_threshold_high"]
            self.candidate_threshold_high_param, layout = self._add_float_param(
                "candidate_threshold_high", self.candidate_threshold_high, min_val=0.0, max_val=100.0, step=0.1,
                tooltip=get_tooltip("autosegment", "candidate_threshold_high"),
            )
            layout.setContentsMargins(0, 0, 0, 0)
            self.candidate_threshold_high_row = QtWidgets.QWidget()
            self.candidate_threshold_high_row.setLayout(layout)
            self.candidate_threshold_high_row.setVisible(is_volume)
            settings.layout().addWidget(self.candidate_threshold_high_row)

        self.foreground_threshold = values["foreground_threshold"]
        self.foreground_threshold_param, layout = self._add_float_param(
            "foreground_threshold", self.foreground_threshold, min_val=0.0, max_val=1.0, step=0.05,
            tooltip=get_tooltip("autosegment", "foreground_threshold"),
        )
        settings.layout().addLayout(layout)

        self.min_candidate_size = values["min_candidate_size"]
        self.min_candidate_size_param, layout = self._add_int_param(
            "min_candidate_size", self.min_candidate_size, min_val=0, max_val=int(1e4),
            tooltip=get_tooltip("autosegment", "min_candidate_size"),
        )
        settings.layout().addLayout(layout)

        self.score_threshold = values["score_threshold"]
        self.score_threshold_param, layout = self._add_float_param(
            "score_threshold", self.score_threshold, min_val=0.0, max_val=1.0, step=0.05,
            tooltip=get_tooltip("autosegment", "score_threshold"),
        )
        settings.layout().addLayout(layout)

        self.max_overlap = values["max_overlap"]
        self.max_overlap_param, layout = self._add_float_param(
            "max_overlap", self.max_overlap, min_val=0.0, max_val=1.0, step=0.05,
            tooltip=get_tooltip("autosegment", "max_overlap"),
        )
        settings.layout().addLayout(layout)

        self.min_object_size = values["min_object_size"]
        self.min_object_size_param, layout = self._add_int_param(
            "min_object_size", self.min_object_size, min_val=0, max_val=int(1e4),
            tooltip=get_tooltip("autosegment", "min_object_size"),
        )
        settings.layout().addLayout(layout)

        self.multimasking = DEFAULT_PROMPT_GENERATION["multimasking"]
        self.multimasking_checkbox = self._add_boolean_param(
            "multimasking", self.multimasking, tooltip=get_tooltip("autosegment", "multimasking"),
        )
        settings.layout().addWidget(self.multimasking_checkbox)

        self.refine_with_box_prompts = values["refine_with_box_prompts"]
        self.refine_with_box_prompts_checkbox = self._add_boolean_param(
            "refine_with_box_prompts", self.refine_with_box_prompts,
            tooltip=get_tooltip("autosegment", "refine_with_box_prompts"),
        )
        settings.layout().addWidget(self.refine_with_box_prompts_checkbox)

        self.box_extension = DEFAULT_REFINEMENT["box_extension"]
        self.box_extension_param, layout = self._add_int_param(
            "box_extension", self.box_extension, min_val=0, max_val=100,
            tooltip=get_tooltip("autosegment", "box_extension"),
        )
        settings.layout().addLayout(layout)

        self.prompt_batch_size = DEFAULT_PROMPT_GENERATION["batch_size"]
        self.prompt_batch_size_param, layout = self._add_int_param(
            "prompt_batch_size", self.prompt_batch_size, min_val=1, max_val=1024,
            tooltip=get_tooltip("autosegment", "prompt_batch_size"),
        )
        settings.layout().addLayout(layout)

        if self.volumetric and not self._is_tracking:
            self.n_objects_per_pass = DEFAULT_PROMPT_GENERATION["n_objects_per_pass"]
            self.n_objects_per_pass_param, layout = self._add_int_param(
                "n_objects_per_pass", self.n_objects_per_pass, min_val=1, max_val=1024,
                tooltip=get_tooltip("autosegment", "n_objects_per_pass"),
            )
            settings.layout().addLayout(layout)

            self.early_stop_patience = DEFAULT_PROMPT_GENERATION["early_stop_patience"]
            self.early_stop_patience_param, layout = self._add_int_param(
                "early_stop_patience", self.early_stop_patience, min_val=0, max_val=1024,
                tooltip=get_tooltip("autosegment", "early_stop_patience"),
            )
            settings.layout().addLayout(layout)

        self._add_flow_integration_params(
            settings, n_iter=defaults["n_iter"], dt=DEFAULT_PROMPT_GENERATION["dt"], sigma=values["sigma"],
        )

    def _postproc_kwargs(self):
        if self.mode == "dense":
            return dict(
                beta=self.beta, density_threshold=self.density_threshold, n_iter=self.n_iter,
                dt=self.dt, sigma=self.sigma, n_threads=self.n_threads,
            )
        return dict(
            foreground_threshold=self.foreground_threshold, density_threshold=self.density_threshold,
            min_size=self.min_object_size, n_iter=self.n_iter, dt=self.dt, sigma=self.sigma,
            n_threads=self.n_threads,
        )

    def _apg_kwargs(self, ndim):
        candidate_threshold = self.candidate_threshold
        if ndim == 3:
            candidate_threshold = (candidate_threshold, self.candidate_threshold_high)
        refinement = "boxes" if self.refine_with_box_prompts else None
        refinement_kwargs = {"box_extension": self.box_extension} if refinement is not None else None

        kwargs = dict(
            candidate_threshold=candidate_threshold, foreground_threshold=self.foreground_threshold,
            min_candidate_size=self.min_candidate_size, score_threshold=self.score_threshold,
            max_overlap=self.max_overlap, min_size=self.min_object_size,
            refinement=refinement, refinement_kwargs=refinement_kwargs,
            multimasking=bool(self.multimasking), batch_size=self.prompt_batch_size,
            n_iter=self.n_iter, dt=self.dt, sigma=self.sigma, n_threads=self.n_threads,
        )
        if ndim == 3:
            kwargs["n_objects_per_pass"] = self.n_objects_per_pass
            kwargs["early_stop_patience"] = self.early_stop_patience or None
        return kwargs

    def _apg_propose_kwargs(self):
        # The prompting stage: everything that decides which candidates are prompted, and how.
        return dict(
            candidate_threshold=self.candidate_threshold, foreground_threshold=self.foreground_threshold,
            n_iter=self.n_iter, dt=self.dt, sigma=self.sigma, min_candidate_size=self.min_candidate_size,
            multimasking=bool(self.multimasking), batch_size=self.prompt_batch_size, n_threads=self.n_threads,
        )

    def _apg_select_kwargs(self):
        # The merge stage: post-processing of the proposals, cheap next to the prompting.
        refinement = "boxes" if self.refine_with_box_prompts else None
        refinement_kwargs = {"box_extension": self.box_extension} if refinement is not None else None
        return dict(
            score_threshold=self.score_threshold, max_overlap=self.max_overlap, min_size=self.min_object_size,
            refinement=refinement, refinement_kwargs=refinement_kwargs,
            batch_size=self.prompt_batch_size,
        )

    def _run_ndim(self):
        # The dimensionality of the next run: 3 only for a volume segmented as a whole. Tracking
        # segments each frame in 2d, so it stays 2 there even with 'Track Timeseries' on.
        if self.volumetric and not self._is_tracking and getattr(self, "apply_to_volume", False):
            return 3
        return 2

    def commit_settings(self):
        """The parameters of the current automatic segmentation, for the commit history.

        Returns:
            A json-serializable dict with the mode and the parameters that mode runs with.
        """
        settings = {"mode": self.mode}
        if self.mode == "apg":
            settings.update(self._apg_kwargs(self._run_ndim()))
        else:
            settings.update(self._postproc_kwargs())

        if self.volumetric:
            settings["apply_to_volume"] = bool(getattr(self, "apply_to_volume", False))
        # The z block / halo exist only while the z-tiling controls are shown, see '_add_z_tiling_params'.
        if hasattr(self, "tile_z_param"):
            settings["tile_z"], settings["halo_z"] = self.tile_z, self.halo_z

        return settings

    def _z_tiling(self, n_slices):
        # The z block / halo for 3d decoder inference. 'tile_z' >= the slice count means no z-tiling
        # (the whole volume is decoded in one z block).
        z_block = self.tile_z if 0 < self.tile_z < n_slices else n_slices
        z_halo = self.halo_z if z_block < n_slices else 0
        return z_block, z_halo

    def _run_settings(self, ndim, n_slices=None):
        """Read the settings of a run in the main thread, so that the user can change them while the job runs.

        Args:
            ndim: The dimensionality of the run.
            n_slices: The number of slices of a 3d run.

        Returns:
            The settings that `_run_unisam2` and `_run_apg` read.
        """
        settings = {
            "mode": self.mode, "save_path": self._state_save_path(AnnotatorState()),
            "z_tiling": self._z_tiling(n_slices) if ndim == 3 else (None, None),
        }
        if self.mode == "apg":
            settings.update(
                apg=self._apg_kwargs(ndim), apg_propose=self._apg_propose_kwargs(), apg_select=self._apg_select_kwargs()
            )
        else:
            settings["postproc"] = self._postproc_kwargs()
        return settings

    def _state_save_path(self, state):
        # The state cache is opted into via the embedding settings' 'cache automatic segmentation state'
        # checkbox. When on, it persists next to the embeddings, else in-memory only ('_segmenter' cache).
        embed_widget = state.widgets.get("embeddings")
        return state.embedding_path if getattr(embed_widget, "cache_state", False) else None

    def _release_segmenter(self):
        # Dropping the reference is not enough: the volumetric prompt generator holds a SAM2 video
        # inference state and an ephemeral embedding store, which only 'clear_state' releases.
        if self._segmenter is not None:
            self._segmenter.clear_state()
        self._segmenter = None
        self._segmenter_key = None
        self._proposals = None
        self._proposals_key = None

    def _decoder_key(self, state, ndim, z, is_tiled, z_block, z_halo):
        # What the decoder prediction depends on. The mode is deliberately absent: the same
        # prediction feeds the 'sparse' and 'dense' post-processing and the 'apg' prompt generation.
        return (state.data_signature, ndim, z, is_tiled, z_block, z_halo)

    def _cached_decoder_state(self, key):
        return self._decoder_state if self._decoder_state_key == key else None

    def _store_decoder_state(self, key, decoder_state, save_path=None):
        self._decoder_state = dict(decoder_state)
        self._decoder_state_key = key
        self._decoder_state_save_path = save_path

    def _persist_decoder_state(self, decoder_state, save_path, state_index, model_type):
        if save_path is None or getattr(self, "_decoder_state_save_path", None) == save_path:
            return
        from micro_sam.precompute_state import save_ais_state
        save_ais_state(decoder_state, save_path, state_index=state_index, model_type=model_type)
        self._decoder_state_save_path = save_path

    def _drop_decoder_state(self):
        # Only for a new input or a new model: the prediction is derived from both.
        self._decoder_state = None
        self._decoder_state_key = None
        self._decoder_state_save_path = None

    def _run_unisam2(self, state, run_raw, ndim, z, settings, pbar_init=None, pbar_update=None):
        from micro_sam.precompute_state import cache_autoseg_state

        device = next(state.decoder.parameters()).device
        model_type = getattr(state.predictor, "model_type", None)
        save_path = settings["save_path"]

        # All decoder auto-seg cases reuse the precomputed embeddings and run the decoder on them (no
        # encoder re-run). The in-plane tiling is taken from the embeddings (tiled embeddings have a
        # top-level 'input_size' of None), so only the z entry of 'tile_shape'/'halo' below matters -
        # the y, x entries are filler, ignored by the decoder-from-embeddings path. This covers 2d
        # and 3d, tiled and untiled.
        tile_shape, halo = None, None
        z_block, z_halo = None, None
        if not self.volumetric or ndim == 3:
            # Plain 2d image, or the whole 3d volume: the precomputed embeddings match directly.
            image_embeddings = state.image_embeddings
            is_tiled = image_embeddings["input_size"] is None
            if ndim == 3:  # the decoder pass is z-chunked using the auto-seg z block / halo controls.
                z_block, z_halo = settings["z_tiling"]
                tile_shape = (z_block, run_raw.shape[1], run_raw.shape[2])
                halo = (z_halo, 0, 0)
        else:
            # A single slice of a 3d volume: reuse that slice's features (no re-encode). For untiled
            # embeddings, build the slice's 2d embedding. For tiled embeddings, pass the tiled 3d
            # embeddings + slice index 'z' and let the segmenter reconstruct each tile's slice.
            emb3d = state.image_embeddings
            if emb3d is not None and emb3d.get("input_size") is not None:
                image_embeddings = {
                    "features": np.asarray(emb3d["features"][z:z + 1]),
                    "input_size": emb3d["input_size"], "original_size": emb3d["original_size"],
                }
                is_tiled = False
            else:
                image_embeddings, is_tiled = emb3d, True

        # The in-memory cache avoids re-running the model when only the post-processing parameters
        # change. 'cache_autoseg_state' additionally persists the decoder predictions in the
        # embedding Zarr so a later run or session reuses them. The whole volume is
        # cached under one key ('state'); a single segmented slice under 'state-{z}'.
        cache_key = (
            state.data_signature, "unisam2", ndim, z, tile_shape, halo, z_block, z_halo,
            image_embeddings is not None, save_path,
        )
        decoder_key = self._decoder_key(state, ndim, z, is_tiled, z_block, z_halo)
        if self._segmenter is None or self._segmenter_key != cache_key:
            self._release_segmenter()
            decoder_state = self._cached_decoder_state(decoder_key)
            if decoder_state is None:
                self._segmenter = cache_autoseg_state(
                    "ais", state.decoder, run_raw, image_embeddings, save_path, ndim=ndim,
                    model_type=model_type,
                    i=z, state_index=(None if ndim == 3 else z), is_tiled=is_tiled,
                    tile_shape=tile_shape, halo=halo, device=device, devices=state.inference_devices,
                    pbar_init=pbar_init, pbar_update=pbar_update, verbose=False,
                )
                decoder_state = self._segmenter.get_state()
                self._store_decoder_state(decoder_key, decoder_state, save_path=save_path)
            else:
                from micro_sam.v2.instance_segmentation import get_unisam2_segmentation_generator
                self._segmenter = get_unisam2_segmentation_generator(
                    state.decoder, is_tiled=is_tiled, device=device, inference_device=state.inference_devices,
                )
                self._segmenter.set_state(decoder_state)
            self._persist_decoder_state(
                decoder_state, save_path, state_index=(None if ndim == 3 else z), model_type=model_type,
            )
            self._segmenter_key = cache_key

        postproc_kwargs = dict(settings["postproc"])
        if settings["mode"] == "dense":  # Only the multicut of 'dense' mode accepts progress callbacks.
            postproc_kwargs.update(pbar_init=pbar_init, pbar_update=pbar_update)
        return self._segmenter.generate(mode=settings["mode"], **postproc_kwargs)

    def _run_apg(self, state, run_raw, ndim, z, settings, pbar_init=None, pbar_update=None):
        from micro_sam.precompute_state import cache_autoseg_state
        from micro_sam.v2.instance_segmentation import get_instance_segmentation_generator

        model = getattr(state.predictor, "model", state.predictor)
        model_type = getattr(state.predictor, "model_type", None)
        device = next(state.decoder.parameters()).device
        save_path = settings["save_path"]
        image_embeddings = state.image_embeddings
        is_tiled = image_embeddings is not None and image_embeddings.get("input_size") is None
        decoder_embeddings = image_embeddings
        if z is not None and not is_tiled:
            decoder_embeddings = {
                "features": np.asarray(image_embeddings["features"][z:z + 1]),
                "input_size": image_embeddings["input_size"],
                "original_size": image_embeddings["original_size"],
            }

        tile_shape, halo = None, None
        if is_tiled:
            attrs = image_embeddings["features"].attrs
            tile_shape = tuple(int(value) for value in attrs["tile_shape"])
            halo = tuple(int(value) for value in attrs["halo"])

        z_block, z_halo = None, None
        decoder_tile_shape, decoder_halo = tile_shape, halo
        if ndim == 3:
            z_block, z_halo = settings["z_tiling"]
            # The decoder's z chunk goes in front; y, x are the in-plane tiling above, or filler
            # (ignored by the decoder-from-embeddings path) when there is none.
            decoder_tile_shape = (z_block, *(tile_shape or run_raw.shape[1:3]))
            decoder_halo = (z_halo, *(halo or (0, 0)))

        cache_key = (
            state.data_signature, "apg", ndim, z, tile_shape, halo, z_block, z_halo,
            image_embeddings is not None, save_path,
        )
        if self._segmenter is None or self._segmenter_key != cache_key:
            self._release_segmenter()
            self._segmenter = get_instance_segmentation_generator(
                model=model, decoder=state.decoder, is_tiled=is_tiled, segmentation_mode="apg",
                device=device, inference_device=state.inference_devices, ndim=ndim,
            )
            if is_tiled:
                # The blocks use the tiling of the embeddings, so each block reads its tile.
                self._segmenter.initialize(
                    run_raw, ndim=ndim, tile_shape=decoder_tile_shape, halo=decoder_halo, verbose=False,
                    image_embeddings=image_embeddings, i=z,
                )
            else:
                decoder_key = self._decoder_key(state, ndim, z, is_tiled, z_block, z_halo)
                decoder_state = self._cached_decoder_state(decoder_key)
                if decoder_state is None:
                    decoder_segmenter = cache_autoseg_state(
                        "ais", state.decoder, run_raw, decoder_embeddings, save_path, ndim=ndim,
                        model_type=model_type, i=z, state_index=(None if ndim == 3 else z),
                        is_tiled=False, tile_shape=decoder_tile_shape, halo=decoder_halo, device=device,
                        devices=state.inference_devices,
                        pbar_init=pbar_init, pbar_update=pbar_update, verbose=False,
                    )
                    decoder_state = decoder_segmenter.get_state()
                    self._store_decoder_state(decoder_key, decoder_state, save_path=save_path)
                self._persist_decoder_state(
                    decoder_state, save_path, state_index=(None if ndim == 3 else z), model_type=model_type,
                )
                apg_state = dict(decoder_state)
                apg_state["image_embeddings"] = image_embeddings
                if z is not None:
                    apg_state["i"] = z
                if ndim == 3:
                    apg_state["volume"] = run_raw
                self._segmenter.set_state(apg_state)
            self._segmenter_key = cache_key

        if is_tiled:
            return self._segmenter.generate(**settings["apg"], pbar_init=pbar_init, pbar_update=pbar_update)

        if ndim == 3:  # One pass: the volumetric stages are not separable the way the 2d ones are.
            return self._segmenter.generate(**settings["apg"], pbar_init=pbar_init, pbar_update=pbar_update)

        # 'propose' does the prompting and 'select' only merges, so re-running with a different
        # score / overlap / size replays the merge instead of prompting the model again.
        propose_kwargs = settings["apg_propose"]
        proposals_key = (cache_key, tuple(sorted(propose_kwargs.items())))
        if self._proposals is None or self._proposals_key != proposals_key:
            self._proposals = self._segmenter.propose(**propose_kwargs, pbar_init=pbar_init, pbar_update=pbar_update)
            self._proposals_key = proposals_key
        if pbar_init is not None:
            pbar_init(1, "APG: merging masks")
        segmentation = self._segmenter.select(self._proposals, **settings["apg_select"])
        if pbar_update is not None:
            pbar_update(1)
        return segmentation

    def __call__(self):
        if _job_running():
            return None
        state = AnnotatorState()
        if not self.with_decoder or state.decoder is None:
            return _generate_message("error", NO_DECODER_MESSAGE)
        if _validate_layers(self._viewer, automatic_segmentation=True):
            return
        # Every mode reuses the precomputed image embeddings, so they must exist and match
        # the current image. If embeddings were reset (e.g. after an image change) this prompts the
        # user to recompute them instead of segmenting with stale embeddings.
        if _validate_embeddings(self._viewer):
            return

        # Get the raw image and determine the run dimensionality.
        image_name = state.get_image_name(self._viewer)
        raw = np.asarray(self._viewer.layers[image_name].data)

        apply_to_volume = self.volumetric and getattr(self, "apply_to_volume", False)
        z = None
        if apply_to_volume:
            run_raw, ndim = raw, 3
        elif self.volumetric:  # segment only the current slice
            z = vutil.current_slice(self._viewer, self._viewer.layers[image_name])
            run_raw, ndim = raw[z], 2
        else:
            run_raw, ndim = raw, 2

        if self.mode == "apg":
            apg_error = _apg_error(state, self.volumetric, is_tracking=self._is_tracking)
            if apg_error is not None:
                return _generate_message("error", apg_error)

        # Show the progress in the napari activity dock. Each stage resets the count and the total.
        pbar, pbar_signals = _create_pbar_for_threadworker(f"Running automatic segmentation ({self.mode})")

        pbar_init, pbar_update = _progress_init(pbar_signals), _progress_update(pbar_signals)
        settings = self._run_settings(ndim, run_raw.shape[0] if ndim == 3 else None)
        run = self._run_apg if settings["mode"] == "apg" else self._run_unisam2

        def segment():
            try:
                return run(state, run_raw, ndim, z, settings, pbar_init=pbar_init, pbar_update=pbar_update)
            finally:
                pbar_signals.pbar_stop.emit()

        return _start_job(self, segment, lambda seg: self._show_segmentation(seg, z), viewer=self._viewer)

    def _show_segmentation(self, seg, z):
        layer = self._viewer.layers["auto_segmentation"]
        if z is None:
            layer.data = seg
        else:
            if self._is_tracking:
                # Each id is one track, so the ids must not repeat in other frames.
                layer.data[z] = 0
                seg[seg != 0] += int(layer.data.max())
            layer.data[z] = seg
        layer.refresh()
        _select_layer(self._viewer, "auto_segmentation")
        self.segmentation_finished.emit()


class AutoTrackWidget(AutoSegmentWidget):
    _is_tracking = True
    _RUN_TOOLTIP = ("autotrack", "run_button")

    def _create_widget(self):
        # The mode dropdown, then the 'Track timeseries' switch in its own row.
        self.mode_dropdown, mode_layout = self._add_choice_param(
            "mode",
            self.mode,
            list(self._available_modes()),
            title="Mode",
            update=self._on_mode_changed,
            tooltip=get_tooltip("autosegment", "mode"),
        )
        self.layout().addLayout(mode_layout)

        self.apply_to_volume = False
        self.apply_to_volume_checkbox = self._add_boolean_param(
            "apply_to_volume",
            self.apply_to_volume,
            title="Track Timeseries",
            tooltip=get_tooltip("autotrack", "run_tracking"),
        )
        self.all_frames = False
        self.all_frames_checkbox = self._add_boolean_param(
            "all_frames", self.all_frames, title="All Frames", tooltip=get_tooltip("autotrack", "all_frames"),
        )
        # Tracking always segments all frames, so 'All Frames' only applies without it.
        self.apply_to_volume_checkbox.stateChanged.connect(lambda state: self.all_frames_checkbox.setEnabled(not state))
        checkbox_row = QtWidgets.QHBoxLayout()
        checkbox_row.addWidget(self.apply_to_volume_checkbox)
        checkbox_row.addWidget(self.all_frames_checkbox)
        self.layout().addLayout(checkbox_row)

        self.settings = self._make_settings_widget()
        self.layout().addWidget(self.settings)

        # The run button is only active with a decoder, since every mode needs one.
        self.run_button = QtWidgets.QPushButton("Automatic Tracking")
        self.run_button.clicked.connect(self.__call__)
        self.layout().addWidget(self.run_button)
        self._update_run_button()

    def _empty_tracking_warning(self):
        return _generate_message(
            "error",
            "The automatic tracking result does not contain any objects. "
            "Try adjusting the automatic tracking settings.",
        )

    def _run_frame_segmentation(self, state, frame, frame_id, settings, pbar_init=None, pbar_update=None):
        # Forward the progress callbacks so a frame advances the overall bar per tile (tiled) or by
        # one step (untiled). The caller passes a no-op 'pbar_init' so a frame cannot reset the total.
        run = self._run_apg if settings["mode"] == "apg" else self._run_unisam2
        return run(state, frame, 2, frame_id, settings, pbar_init=pbar_init, pbar_update=pbar_update)

    def _n_inplane_tiles(self, state, raw):
        # In-plane tiles per frame for the current run (1 if not tiled). The auto-tracking bar
        # advances per tile, so its total is this times the number of frames.
        from bioimage_cpp.utils import Blocking

        # The modes reuse the precomputed embeddings; tiled ones have no top-level input_size.
        emb = state.image_embeddings
        tile_shape = None
        if emb is not None and emb.get("input_size") is None:
            tile_shape = tuple(int(s) for s in emb["features"].attrs["tile_shape"])
        if tile_shape is None:
            return 1
        return Blocking([0, 0], list(raw.shape[1:3]), list(tile_shape)).number_of_blocks

    def commit_settings(self):
        """The parameters of the current automatic tracking, for the commit history.

        Returns:
            A json-serializable dict with the mode and the parameters that mode runs with.
        """
        settings = super().commit_settings()
        settings["all_frames"] = bool(self.all_frames)
        return settings

    def _segment_timeseries(self, state, raw, track):
        """Segment each frame in a background job. Then track the objects if 'track' is True.

        Args:
            state: The annotator state.
            raw: The timeseries.
            track: Whether to track the objects across the frames.

        Returns:
            The worker of the job.
        """
        segmentation = np.zeros_like(self._viewer.layers["auto_segmentation"].data)
        n_tiles = self._n_inplane_tiles(state, raw)
        settings = self._run_settings(ndim=2)
        mode = settings["mode"]
        pbar, pbar_signals = _create_pbar_for_threadworker(f"Automatic segmentation ({mode})")

        def tracking_pbar_init(total, description):
            _check_cancelled()
            pbar_signals.pbar_total.emit(total)
            pbar_signals.pbar_description.emit(description)

        def segment_and_track():
            # Decoder modes share a total over all frames. APG has candidate-dependent stages,
            # so reset for each stage and keep the frame number in its description.
            def frame_pbar_init(total, description):
                # APG reports several stages per frame, whose totals depend on its candidates.
                if mode == "apg":
                    pbar_signals.pbar_reset.emit()
                    tracking_pbar_init(total, f"Frame {frame_id + 1}/{len(raw)} - {description}")

            try:
                # Decoder modes advance per tile (or once per untiled frame). APG replaces this
                # initial total as soon as its first stage starts.
                pbar_signals.pbar_total.emit(n_tiles * len(raw))
                offset = 0
                for frame_id, frame in enumerate(raw):
                    pbar_signals.pbar_description.emit(
                        f"Automatic segmentation ({mode}): frame {frame_id + 1}/{len(raw)}"
                    )
                    seg = self._run_frame_segmentation(
                        state, frame, frame_id, settings, pbar_init=frame_pbar_init,
                        pbar_update=_progress_update(pbar_signals),
                    )
                    seg_max = int(seg.max())
                    if seg_max != 0:
                        seg[seg != 0] += offset
                        offset += seg_max
                        segmentation[frame_id] = seg

                # Without tracking, each object is a track of its own.
                if offset == 0 or not track:
                    return segmentation, None
                pbar_signals.pbar_reset.emit()
                return track_across_frames(
                    raw, segmentation, verbose=True, pbar_init=tracking_pbar_init,
                    pbar_update=_progress_update(pbar_signals),
                )
            finally:
                pbar_signals.pbar_stop.emit()

        def finish(result):
            segmentation, lineages = result
            self._viewer.layers["auto_segmentation"].data = segmentation
            self._viewer.layers["auto_segmentation"].refresh()
            if segmentation.max() == 0:
                return self._empty_tracking_warning()
            state.auto_lineages = lineages
            _select_layer(self._viewer, "auto_segmentation")
            self.segmentation_finished.emit()

        return _start_job(self, segment_and_track, finish, viewer=self._viewer)

    def __call__(self):
        if _job_running():
            return None
        state = AnnotatorState()
        if state.image_shape is not None and len(state.image_shape) == 4:
            return _generate_message("error", "Automatic tracking is not available for a 3d timeseries.")
        if not self.with_decoder or state.decoder is None:
            return _generate_message("error", NO_DECODER_MESSAGE)
        # Tracking prompts the video predictor per frame, so APG needs an accelerator here for a
        # single frame just as much as for the whole timeseries. Checked before the single-frame
        # delegation below so both paths are covered.
        if self.mode == "apg":
            apg_error = _apg_error(state, self.volumetric, is_tracking=True)
            if apg_error is not None:
                return _generate_message("error", apg_error)

        track = self.volumetric and self.apply_to_volume
        if not (track or (self.volumetric and self.all_frames)):
            return super().__call__()
        # The segmentation of all frames can take minutes, so check for trackastra first.
        if track:
            try:
                _require_trackastra()
            except RuntimeError as e:
                # The traceback only helps when trackastra is installed but one of its dependencies is broken.
                if find_spec("trackastra") is not None:
                    traceback.print_exc()
                return _generate_message("error", str(e))
        if _validate_layers(self._viewer, automatic_segmentation=True):
            return None
        if track and state.committed_lineages:
            return _generate_message(
                "error",
                "Automatic tracking can only run before the first commit. "
                "Restart the annotator to start a new tracking result.",
            )

        image_name = state.get_image_name(self._viewer)
        raw = np.asarray(self._viewer.layers[image_name].data)
        if raw.ndim != 3:
            return _generate_message("error", "Automatic tracking expects a 2d timeseries.")
        return self._segment_timeseries(state, raw, track)
