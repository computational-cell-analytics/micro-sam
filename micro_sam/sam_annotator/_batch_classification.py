"""Shared batch-annotation task for the object and pixel classifiers.

Both classifiers share the per-item batch flow: (re)initialize the predictor, build the classifier
widget, store the per-item annotations and labeled features when leaving an item, restore them when
going back to it or in a later session, and save the prediction plus the trained classifier. Subclasses
bind the concrete classifier widget class, the cached state-attribute names and any extra per-item
layers (the object classifier adds a segmentation layer).
"""

import os
from contextlib import nullcontext

import numpy as np
import imageio.v3 as imageio
from joblib import dump, load

from magicgui.widgets import CheckBox
from napari.utils.notifications import show_warning

from ._titles import PLUGIN_NAME
from ._state import AnnotatorState
from ._tooltips import get_tooltip
from .util import _sync_embedding_widget, _sync_tiling_widget
from ..v2.util import ImageEmbeddings, resolve_default_tiling
from ._batch import BatchAnnotatorTask, get_entry_name, load_batch_image, write_label_image


class ClassificationBatchTask(BatchAnnotatorTask):
    """Batch task base for the classifiers. Subclasses bind the concrete widget and state attributes."""

    # Bound by subclasses.
    classifier_class = None  # ObjectClassifier | PixelClassifier
    dock_name = PLUGIN_NAME
    features_attr = None  # "object_features" | "pixel_features"
    aux_attr = None  # "seg_ids" | "pixel_grid_shape"
    rf_attr = None  # "object_rf" | "pixel_rf"
    supports_previous = True

    def __init__(
        self, *, ndim, model_type, embedding_paths=None, tile_shape=None, halo=None,
        checkpoint_path=None, device=None, batch_size=1, image_key=None,
    ):
        self.ndim = ndim
        self.image_key = image_key
        self.model_type = model_type
        self.embedding_paths = embedding_paths
        self.tile_shape = tile_shape
        self.halo = halo
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.batch_size = batch_size

    def _set_layers(self, viewer, index):
        """Hook: add or update task-specific layers (e.g. the segmentation layer) for this item."""

    def _select_layers(self, annotator):
        """Select the layers of the batch in the annotator."""
        annotator._embedding_widget.fix_image_layer(self.image_layer)

    def _compute_legacy_samples(self, index, image, annotations, embeddings, upsampler, classical_features):
        raise NotImplementedError

    def _item_key(self, entry, index):
        # The key of the item in the batch training data and in its file names. It stays the same across sessions.
        if self.have_inputs_as_arrays:
            return f"{index:05}"
        return get_entry_name(entry)

    def _item_filename(self, entry, index, suffix):
        key = self._item_key(entry, index)
        return f"{suffix}_{key}.tif" if self.have_inputs_as_arrays else f"{key}_{suffix}.tif"

    def _training_data_path(self):
        return os.path.join(self.output_folder, "training_data.joblib")

    def _save_training_data(self):
        path = self._training_data_path()
        # Replace the cache only after the new copy is complete.
        dump(AnnotatorState().batch_training_data, path + ".tmp")
        os.replace(path + ".tmp", path)

    def result_filename(self, entry, index):
        return self._item_filename(entry, index, "prediction")

    def precompute(self, images):
        # Load the training data of earlier sessions. Clear the cached features and the classifier.
        state = AnnotatorState()
        path = self._training_data_path()
        state.batch_training_data = load(path) if os.path.exists(path) else {}
        # Older caches also stored a channel count for morphology-only features.
        for item, (features, labels, settings) in state.batch_training_data.items():
            classical_features = settings.get("classical_features")
            uses_channels = self.classifier_class._classical_features_use_channels(classical_features)
            if settings.get("n_channels") is not None and not uses_channels:
                state.batch_training_data[item] = (features, labels, {**settings, "n_channels": None})
        state.batch_item = None
        state.batch_use_other_images = True
        self.annotations = {}
        setattr(state, self.features_attr, None)
        setattr(state, self.aux_attr, None)
        setattr(state, self.rf_attr, None)
        self.images = images
        self.embedding_paths = [None] * len(images) if self.embedding_paths is None else list(self.embedding_paths)
        return self.embedding_paths

    def _init_predictor(self, image, embedding_path, reuse, pbar_init=None, pbar_update=None):
        state = AnnotatorState()
        # Reuse the already-loaded model on subsequent items so it is not re-downloaded/rebuilt.
        kwargs = {"predictor": state.predictor} if (reuse and state.predictor is not None) else {}
        # The image is prepared by 'load_batch_image', so a channel axis is always the last one.
        state.image_shape = image.shape[:self.ndim]
        state.ndim = self.ndim
        # Resolve the tiling per image, since the shapes can differ across the batch.
        tile_shape, halo = resolve_default_tiling(state.image_shape, self.tile_shape, self.halo, embedding_path)
        state.initialize_predictor(
            image, model_type=self.model_type, save_path=embedding_path, halo=halo,
            tile_shape=tile_shape, precompute_autoseg_state=False, ndim=self.ndim,
            checkpoint_path=self.checkpoint_path, device=self.device, batch_size=self.batch_size,
            use_cli=True, pbar_init=pbar_init, pbar_update=pbar_update, **kwargs,
        )
        return tile_shape, halo

    def prepare(self, image, embedding_path, pbar_init=None, pbar_update=None):
        return self._init_predictor(image, embedding_path, True, pbar_init, pbar_update)

    def _load_annotations(self, entry, index):
        annotations = self.annotations.get(index)
        path = os.path.join(self.output_folder, self._item_filename(entry, index, "annotations"))
        if annotations is None and os.path.exists(path):
            annotations = imageio.imread(path)
        return annotations

    def _restore_annotations(self, viewer, entry, index):
        annotations = self._load_annotations(entry, index)
        layer = viewer.layers["annotations"]
        if annotations is None or annotations.shape != layer.data.shape:
            return False
        layer.data = annotations.copy()
        return bool(annotations.any())

    def _recover_legacy_item(self, annotator, index, entry):
        annotations = self._load_annotations(entry, index)
        if annotations is None or not annotations.any():
            return None
        image, _ = load_batch_image(entry, ndim=self.ndim, key=self.image_key)
        if annotations.shape != image.shape[:self.ndim]:
            return None

        state = AnnotatorState()
        settings = annotator._feature_settings(image)
        upsampler = state.get_upsampler(settings["upsampling"])
        path = self.embedding_paths[index]
        tile_shape, halo = resolve_default_tiling(annotations.shape, self.tile_shape, self.halo, path)
        embeddings = state.compute_image_embeddings(
            image, self.model_type, self.ndim, path, tile_shape, halo, self.batch_size, verbose=False,
        )
        resource = nullcontext() if embeddings is path or not isinstance(embeddings, ImageEmbeddings) else embeddings
        with resource:
            samples = self._compute_legacy_samples(
                index, image, annotations, embeddings, upsampler, settings["classical_features"],
            )
        if samples is None:
            return None
        features, labels = samples
        valid = labels != 0
        return (features[valid], labels[valid], settings) if valid.any() else None

    def _recover_legacy_training_data(self, annotator):
        state = AnnotatorState()
        # Older entries either lack checkpoint information or recorded it from the widget.
        legacy = {
            key for key, (_, _, settings) in state.batch_training_data.items()
            if "model_weights" not in settings and key != state.batch_item
        }
        if not legacy:
            return

        recovered = {}
        failures = {}
        for index, entry in enumerate(self.images):
            key = self._item_key(entry, index)
            if key not in legacy:
                continue
            try:
                samples = self._recover_legacy_item(annotator, index, entry)
            except (OSError, ValueError, RuntimeError) as exc:
                failures[key] = str(exc)
                continue
            if samples is not None:
                recovered[key] = samples

        if recovered:
            state.batch_training_data.update(recovered)
            self._save_training_data()
        if legacy - recovered.keys():
            details = "\n".join(
                f"{key} ({failures.get(key, 'missing image, annotations or segmentation, or no usable labels')})"
                for key in sorted(legacy - recovered.keys())
            )
            show_warning(f"Could not rebuild training data from an earlier batch session.\n{details}")

    def start(self, viewer, entry, image, embedding_path, index):
        AnnotatorState().batch_item = self._item_key(entry, index)
        tile_shape, halo = self._init_predictor(image, embedding_path, reuse=False)
        self._add_image_layer(viewer, image)
        self._set_image_scale(entry)
        self._set_layers(viewer, index)

        annotator = self.classifier_class(viewer)
        self._select_layers(annotator)
        annotator._update_image()

        state = AnnotatorState()
        viewer.window.add_dock_widget(annotator, name=self.dock_name)
        _sync_embedding_widget(
            widget=state.widgets["embeddings"],
            model_type=self.model_type if self.checkpoint_path is None else state.predictor.model_type,
            save_path=embedding_path, checkpoint_path=self.checkpoint_path,
            device=self.device, tile_shape=tile_shape, halo=halo,
        )
        self._recover_legacy_training_data(annotator)
        # Train on the restored annotations and on the training data of earlier sessions. Then predict.
        has_annotations = self._restore_annotations(viewer, entry, index)
        if self._has_targets(annotator) and (has_annotations or self._has_other_training_data(annotator)):
            annotator._run_train_and_predict(background=False)
        return annotator

    def nav_extra_widgets(self):
        # A checkbox next to the navigation buttons (classification tasks only), on by default, to train
        # the classifier on the annotations of all images. Tracked in the state so it is reachable in tests.
        forward_state = CheckBox(value=True, text="Keep Classifier")
        forward_state.native.setToolTip(get_tooltip("classification", "forward_classifier_state"))
        forward_state.changed.connect(self._set_forward_state)
        AnnotatorState().widgets["batch_forward_state"] = forward_state
        return [forward_state]

    def _set_forward_state(self, value):
        state = AnnotatorState()
        annotator = state.annotator
        rf_settings = annotator._rf_settings or {}
        used_other_images = rf_settings.get("use_other_images") and bool(annotator._other_training_data()[0])
        state.batch_use_other_images = bool(value)
        # Without 'Keep Classifier' the image is independent, as after 'advance'. Drop a classifier
        # that used the other images, and its prediction, so neither is saved for this image.
        if not value and used_other_images:
            annotator._set_rf(None)
            prediction = annotator._viewer.layers["prediction"]
            prediction.data = np.zeros_like(prediction.data)
        annotator._update_train_button()

    def advance(self, viewer, annotator, entry, image, index, prepared):
        tile_shape, halo = prepared
        state = AnnotatorState()
        state.batch_item = self._item_key(entry, index)
        self.image_layer.rgb = image.ndim > self.ndim
        self.image_layer.data = image
        self._set_image_scale(entry)
        self._set_layers(viewer, index)
        self._select_layers(annotator)
        _sync_tiling_widget(AnnotatorState().widgets["embeddings"], tile_shape, halo)
        annotator._update_image()
        # Drop the cached features/aux of the previous image.
        annotator._invalidate_features()
        if not state.batch_use_other_images:
            # Independent per image: drop the classifier of the other images. Their training data is kept,
            # but the classifier does not use it.
            annotator._set_rf(None)

        # Retrain a fresh random forest on the annotations of this image (if revisited) and, when the
        # classifier is carried forward, of all other images. Then predict right away.
        has_annotations = self._restore_annotations(viewer, entry, index)
        if has_annotations:
            annotator._set_predict_only(False)
        if self._has_targets(annotator) and (has_annotations or self._has_other_training_data(annotator)):
            annotator._run_train_and_predict()

    def _has_targets(self, annotator):
        """Whether the current item contains anything to classify."""
        return True

    def _has_other_training_data(self, annotator):
        usable, skipped = annotator._other_training_data()
        annotator._warn_about_skipped_training_data(skipped)
        return bool(usable)

    def has_unsaved_content(self, viewer):
        # Classification always has a prediction to save, so it never prompts on advance.
        return True

    def on_leave_item(self, viewer, entry, index):
        state = AnnotatorState()
        annotator = state.annotator
        annotations = viewer.layers["annotations"].data
        self.annotations[index] = annotations.copy()
        path = os.path.join(self.output_folder, self._item_filename(entry, index, "annotations"))
        write_label_image(path, annotations)

        # Retrain if the annotations changed since the last run, so the saved classifier and prediction
        # include all annotations.
        has_data = annotations.any() or self._has_other_training_data(annotator)
        if has_data and self._has_targets(annotator) and annotator.is_prediction_stale():
            # This function saves the result right after, so the training runs in the main thread.
            annotator._run_train_and_predict(background=False)
        elif annotator.has_partial_prediction():
            # After a preview of single slices, the other slices lack the prediction of the current classifier.
            annotator._run_predict(background=False)

        # Replace the entry of this image in the training data, and save the training data for a later session.
        # This is also done without 'Keep Classifier', which only selects the training data that is used.
        annotator.store_batch_training_data(self._item_key(entry, index))
        self._save_training_data()

    def on_close(self, viewer, entry, index):
        # Save the annotations and the classifier, but not the prediction, so the item is not marked as
        # done and a resumed session starts on it with its annotations restored. A programmatic
        # 'viewer.close()' removes the layers before closing the window, so there is nothing to save then.
        if "annotations" not in viewer.layers:
            return
        self.on_leave_item(viewer, entry, index)
        self._save_rf()

    def save_item(self, viewer, entry, index):
        save_path = os.path.join(self.output_folder, self.result_filename(entry, index))
        write_label_image(save_path, viewer.layers["prediction"].data)
        self._save_rf()

    def _save_rf(self):
        state = AnnotatorState()
        rf = getattr(state, self.rf_attr)
        if rf is not None:
            dump(
                {"rf": rf, "model_spec": state.annotator._classifier_spec(rf)},
                os.path.join(self.output_folder, "rf.joblib"),
            )
