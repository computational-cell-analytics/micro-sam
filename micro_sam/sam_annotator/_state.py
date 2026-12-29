"""Implements a singleton class for the state of the annotation tools.
The singleton is implemented following the metaclass design described here:
https://itnext.io/deciding-the-best-singleton-approach-in-python-65c61e90cdc4
"""

import os
import inspect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from napari.layers import Image
from qtpy.QtWidgets import QWidget

import torch.nn as nn

from segment_anything import SamPredictor

import micro_sam
import micro_sam.util as util
from micro_sam.util import _get_sam_model


# The tracking state belongs to the annotations, not to the embeddings.
ANNOTATION_ATTRIBUTES = ("current_track_id", "lineage", "committed_lineages", "auto_lineages")


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


@dataclass
class AnnotatorState(metaclass=Singleton):

    # predictor, image_embeddings and image_shape:
    # This needs to be initialized for the interactive segmentation fucntionality.
    image_embeddings: Optional[util.ImageEmbeddings] = None
    predictor: Optional[SamPredictor] = None
    image_shape: Optional[Tuple[int, int]] = None
    image_scale: Optional[Tuple[float, ...]] = None
    ndim: Optional[int] = None
    image_name: Optional[str] = None
    embedding_path: Optional[str] = None
    # Path to an ephemeral on-disk embedding cache created when no save path is given (SAM2 volumes /
    # tiled images), so embeddings stream from disk instead of filling RAM. Removed on reset / exit.
    embedding_tmpdir: Optional[str] = None
    # Path to an ephemeral Zarr for the decoder predictions, see `decoder_prediction_path`. Removed on reset / exit.
    prediction_tmpdir: Optional[str] = None
    data_signature: Optional[str] = None
    # The un-resolved device request, forwarded to every batched backend so inference stays on the
    # selected device. None means 'auto', i.e. fan out over all visible GPUs.
    inference_devices: Optional[Union[str, List[str]]] = None
    # Whether the tool showed the one-time CPU info popup this session (not reset on recompute).
    cpu_info_shown: Optional[bool] = None

    # decoder: for direct prediction of instance segmentation
    decoder: Optional[nn.Module] = None

    # current_track_id, lineage, committed_lineages:
    # State for the tracking annotator to keep track of lineage information.
    current_track_id: Optional[int] = None
    lineage: Optional[Dict] = None
    committed_lineages: Optional[List[Dict]] = None
    # The lineages of the automatic tracking result, kept apart from the interactive 'lineage'.
    auto_lineages: Optional[List[Dict]] = None

    # Dict to keep track of all widgets, so that we can update their states.
    widgets: Dict[str, QWidget] = field(default_factory=dict)

    # annotator_class
    annotator: Optional["micro_sam.sam_annotator._annotator._AnnotatorBase"] = None

    # The worker of the computation that runs in the background. Only one runs at a time.
    job: Optional[Any] = None

    # Extra options for object classification.
    object_features: Optional[np.ndarray] = None
    seg_ids: Optional[np.ndarray] = None
    # TODO use RF class
    object_rf: Optional[Any] = None
    # TODO use proper class
    segmentation_selection: Optional[Any] = None
    # For the batch classifiers: per-item training data {item name: (features, labels, feature_settings)}
    # and the name of the item currently shown.
    batch_training_data: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]] = None
    batch_item: Optional[str] = None
    # Whether the batch classifiers train on the training data of the other images ('Keep Classifier').
    batch_use_other_images: bool = True

    # Extra options for pixel classification.
    pixel_features: Optional[np.ndarray] = None
    pixel_grid_shape: Optional[Tuple[int, ...]] = None
    # TODO use RF class
    pixel_rf: Optional[Any] = None

    # Cached upsamplers by method, shared by the classification tools.
    upsamplers: Optional[Dict[str, Any]] = None

    # Interactive segmentation class for 'micro-sam2'.
    interactive_segmenter: Optional[Any] = None  # TODO: Create a base class and add it here.
    is_sam2: Optional[bool] = None  # Whether this is a SAM1 or SAM2 model.
    is_vfm: Optional[bool] = None  # Whether this is a VFM (DINO / UNI) encoder (classification tools only).

    def compute_image_embeddings(
        self, image, model_type, ndim, save_path, tile_shape, halo, batch_size,
        pbar_init=None, pbar_update=None, verbose=True,
    ):
        """Use the loaded predictor without replacing the active image embeddings."""
        if isinstance(save_path, dict) and "features" in save_path:
            return save_path

        compute = util.get_embedding_function(model_type)
        device_kwargs = {}
        if "devices" in inspect.signature(compute).parameters:
            device_kwargs["devices"] = self.inference_devices
        if self.is_sam2 and ndim == 3 and tile_shape is not None:
            tile_shape = (image.shape[0], *tile_shape)
            halo = None if halo is None else (0, *halo)

        return compute(
            predictor=self.predictor, input_=image, save_path=save_path, ndim=ndim, tile_shape=tile_shape,
            halo=halo, batch_size=batch_size, verbose=verbose,
            lazy_loading=self.is_sam2 and (ndim >= 3 or tile_shape is not None),
            pbar_init=pbar_init, pbar_update=pbar_update, **device_kwargs,
        )

    def initialize_predictor(
        self,
        image_data,
        model_type,
        ndim,
        save_path=None,
        device=None,
        predictor=None,
        decoder=None,
        checkpoint_path=None,
        decoder_path=None,
        tile_shape=None,
        halo=None,
        batch_size=None,  # None lets the SAM2 backend choose it per device from the free VRAM.
        precompute_autoseg_state=False,
        prefer_decoder=True,
        pbar_init=None,
        pbar_update=None,
        use_cli=False,
        slice_wise_autoseg=False,
    ):
        # 4 is a 3d timeseries, (T, Z, Y, X). The encoder embeds its planes like the slices of one volume.
        assert ndim in (2, 3, 4)

        # GUI path inputs are optional. Treat empty and whitespace-only strings like ``None`` so a
        # cleared custom-weights field cannot override a registered model with an invalid path.
        # Keep this normalization at the backend boundary as well as in the widget, since this
        # method is also called directly by the Python API.
        if isinstance(checkpoint_path, str) and not checkpoint_path.strip():
            checkpoint_path = None
        if isinstance(decoder_path, str) and not decoder_path.strip():
            decoder_path = None
        if isinstance(save_path, os.PathLike):
            save_path = os.fspath(save_path)

        from micro_sam.models.vfm import is_vfm_model
        self.is_sam2 = model_type.startswith("hvit")
        self.is_vfm = is_vfm_model(model_type)
        if ndim == 4 and not self.is_sam2:
            raise ValueError(f"A 3d timeseries needs a SAM2 model, but the model is '{model_type}'.")
        if ndim == 4 and tile_shape is not None:
            raise ValueError("A 3d timeseries does not support tiling. Do not pass a tile shape.")

        # Initialize the model if necessary.
        if predictor is None:
            self.predictor, _ = _get_sam_model(model_type, min(ndim, 3), device, checkpoint_path, decoder_path, use_cli)
            self.decoder = None

        else:
            self.predictor = predictor
            self.decoder = decoder

        # For SAM2, load the segmentation decoder so the automatic segmentation widget can run in decoder
        # mode. This mirrors the v1 decoder-from-checkpoint behavior. The decoder comes from 'decoder_path',
        # from 'checkpoint_path' (a joint checkpoint, or a model file with its '<name>_decoder' file next to it),
        # or for a finetuned model from the download console (e.g. 'hvit_t_cells') from the model registry.
        if self.is_sam2 and prefer_decoder and self.decoder is None:
            from micro_sam.v2.instance_segmentation import NoDecoderError, get_decoder
            from micro_sam.v2.util import FINETUNED_MODELS, has_registered_decoder

            decoder_source = decoder_path if decoder_path is not None else checkpoint_path

            # The 2d image predictor holds the SAM2 model under '.model', the 3d video predictor is one.
            sam2_model = getattr(self.predictor, "model", self.predictor)

            if decoder_source is not None or (model_type in FINETUNED_MODELS and has_registered_decoder(model_type)):
                try:
                    # Resolve 'auto'/None to a concrete device so the model is loaded and placed on
                    # the same device as the predictor (torch.load does not accept 'auto').
                    self.decoder = get_decoder(
                        sam2_model.model_type, checkpoint=decoder_source, device=util.get_device(device),
                    )
                except NoDecoderError as e:
                    # Trained for interactive segmentation only: there is no automatic segmentation, and the
                    # decoder of a registered model is not used instead, as it does not match the finetuned encoder.
                    print(e)
                    self.decoder = None
                except Exception as e:
                    print(f"Could not load a segmentation decoder from '{decoder_source}': {e}")
                    self.decoder = None

        # The inference devices follow the un-resolved request, not the resolved model placement:
        # None / 'auto' fans out over every visible GPU, an explicit device stays pinned to it.
        inference_devices = None if device in (None, "auto") else device
        self.inference_devices = inference_devices

        # Compute the image embeddings.
        if isinstance(save_path, dict) and "features" in save_path:  # i.e. embeddings are precomputed
            self.image_embeddings = save_path
            self.embedding_path = None  # setting this to 'None' as we do not have embeddings cached.
            # The SAM2 image predictor reads the embeddings from its own state. Tiled embeddings are set per tile.
            if self.is_sam2 and ndim == 2 and save_path.get("input_size") is not None:
                from micro_sam.v2.util import set_precomputed
                set_precomputed(self.predictor, save_path)

        else:  # Otherwise, compute the image embeddings.
            # When no save path is given for a SAM2 volume or a tiled image, cache the embeddings to
            # an ephemeral on-disk zarr instead of holding the whole volume in RAM. All slices at once
            # cost about 200 MB per slice and run out of memory on large volumes. The disk cache lets
            # the consumers stream slices or tiles one at a time. It is removed on 'reset_state' and at
            # process exit. Small non-tiled 2d stays in memory (a single image is cheap), unless its
            # decoder predictions are computed too: these are stored with the embeddings.
            #
            # The decoder predictions for the automatic segmentation come from the encoder pass of the embeddings.
            # Embeddings that are stored at the save path are only loaded. The encoder does not run again for
            # their predictions here: the automatic segmentation computes them on its first run.
            #
            # None for 'precompute_autoseg_state' selects the rule of the annotation tools: the predictions are
            # computed for an image. A slice and the full volume use different predictions, so the automatic
            # segmentation computes the predictions of a volume or a time series when it needs them.
            if precompute_autoseg_state is None:
                precompute_autoseg_state = ndim == 2
            with_predictions = precompute_autoseg_state and self.decoder is not None and ndim < 4
            needs_disk_cache = self.is_sam2 and (ndim >= 3 or tile_shape is not None or with_predictions)
            # The temporary decoder predictions belong to the embeddings that are replaced now.
            self._cleanup_tmpdir("prediction_tmpdir")
            if needs_disk_cache and not isinstance(save_path, str):
                self._cleanup_tmpdir("embedding_tmpdir")
                save_path = util.make_temp_embedding_path()
                self.embedding_tmpdir = save_path

            if with_predictions and save_path is None:
                raise RuntimeError("Require a save path to precompute the automatic segmentation state")

            if ndim == 4:
                # The encoder computes the planes that a track needs when the tracker reads them.
                from micro_sam.v2.prompt_based_tracking import FlatPlanes, OnDemandEmbeddings
                self.image_embeddings = OnDemandEmbeddings(
                    self.predictor, FlatPlanes(image_data), save_path=save_path,
                    group_size=image_data.shape[1], batch_size=batch_size,
                    pbar_init=pbar_init, pbar_update=pbar_update,
                )
            elif with_predictions:
                from micro_sam.precompute_state import get_decoder_predictions
                _, self.image_embeddings = get_decoder_predictions(
                    self.predictor, self.decoder, image_data, ndim, save_path,
                    # A time series gets one prediction per frame, as the tracking tool reads them.
                    state_index=range(image_data.shape[0]) if slice_wise_autoseg and ndim == 3 else None,
                    tile_shape=tile_shape, halo=halo, with_embeddings=True, decode_cached=False,
                    lazy_loading=ndim == 3 or tile_shape is not None, batch_size=batch_size,
                    devices=inference_devices, pbar_init=pbar_init, pbar_update=pbar_update,
                )
            else:
                self.image_embeddings = self.compute_image_embeddings(
                    image_data, model_type, ndim, save_path, tile_shape, halo, batch_size,
                    pbar_init=pbar_init, pbar_update=pbar_update,
                )
            self.embedding_path = save_path

        # Let's prepare the interactive segmentation class. When the embeddings are tiled (their
        # top-level 'input_size' is None, per-tile sizes live in the tile attrs) we use the tiled
        # variant, which routes prompts to the matching tile-column and stitches the results.
        if ndim == 4:
            from micro_sam.v2.prompt_based_tracking import PromptableTracking3D
            self.interactive_segmenter = PromptableTracking3D(
                predictor=self.predictor, timeseries=image_data,
                embeddings=self.image_embeddings, device=device,
            )

        elif self.is_sam2 and ndim == 3:
            is_tiled = self.image_embeddings.get("input_size") is None
            if is_tiled:
                from micro_sam.v2.prompt_based_segmentation import TiledPromptableSegmentation3D
                self.interactive_segmenter = TiledPromptableSegmentation3D(
                    predictor=self.predictor, volume=image_data,
                    volume_embeddings=self.image_embeddings, devices=inference_devices,
                )
            else:
                from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D
                self.interactive_segmenter = PromptableSegmentation3D(
                    predictor=self.predictor, volume=image_data,
                    volume_embeddings=self.image_embeddings, device=device,
                )

        # If we have an embedding path the data signature has already been computed,
        # and we can read it from there.
        if save_path is not None and isinstance(save_path, str):
            f = util._open_embeddings(save_path, mode="r")
            self.data_signature = f.attrs["data_signature"]

        # Otherwise we compute it here.
        else:
            self.data_signature = util._compute_data_signature(image_data)

    _PREPARED_STATE_ATTRS = (
        "image_embeddings", "predictor", "decoder", "image_shape", "ndim",
        "embedding_path", "inference_devices", "data_signature",
        "interactive_segmenter", "is_sam2", "is_vfm",
        "embedding_tmpdir", "prediction_tmpdir",
    )

    @classmethod
    def prepare_state(cls, image_shape=None, set_ndim=False, **init_kwargs):
        """Run `initialize_predictor` on a separate instance, so that the active state does not change.

        Use this function in the thread of a background job. If it fails, it removes its temporary embeddings.
        Pass the returned instance to `apply_prepared_state` in the main thread.
        """
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        predictor = init_kwargs.get("predictor")
        if isinstance(predictor, SAM2ImagePredictor):
            # Share the model weights, but keep the next image's features off the active predictor.
            from micro_sam.v2.prompt_based_segmentation import _clone_image_predictor
            init_kwargs["predictor"] = _clone_image_predictor(predictor, predictor.model)

        staged = object.__new__(cls)
        staged.embedding_tmpdir = None
        staged.prediction_tmpdir = None
        staged.interactive_segmenter = None
        staged.image_shape = image_shape
        if set_ndim:
            staged.ndim = init_kwargs.get("ndim")
        try:
            staged.initialize_predictor(**init_kwargs)
        except BaseException:
            staged._cleanup_embedding_tmpdir()
            raise
        return staged

    def apply_prepared_state(self, staged):
        """Replace the predictor and the embeddings with the ones from `prepare_state`. Call it in the main thread."""
        if getattr(staged, "embedding_tmpdir", None) != self.embedding_tmpdir:
            self._cleanup_tmpdir("embedding_tmpdir")
        if getattr(staged, "prediction_tmpdir", None) != self.prediction_tmpdir:
            self._cleanup_tmpdir("prediction_tmpdir")
        for attr in self._PREPARED_STATE_ATTRS:
            if hasattr(staged, attr):
                setattr(self, attr, getattr(staged, attr))

    def embedding_tiling(self) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
        """Get the in-plane tile shape and halo of the image embeddings. Both are None without tiling."""
        embeddings = self.image_embeddings
        # Tiled embeddings store the sizes per tile, so they have no input size of their own.
        if embeddings is None or embeddings.get("input_size") is not None:
            return None, None
        attrs = embeddings["features"].attrs
        return tuple(int(value) for value in attrs["tile_shape"]), tuple(int(value) for value in attrs["halo"])

    def decoder_prediction_path(self, cache: bool, on_disk: bool) -> Optional[str]:
        """Select the Zarr for the decoder predictions of the automatic segmentation.

        Args:
            cache: Whether the predictions are kept with embeddings in a Zarr that the user selected.
            on_disk: Whether the predictions must be on disk. This is the case for a volume, a time series
                and a tiled image. The prediction of an image without tiling can stay in memory.

        Returns:
            The path of the embedding Zarr, if it is temporary or if 'cache' is set. Otherwise the path of a
            temporary Zarr for the predictions, or None if the predictions stay in memory.
        """
        path = self.embedding_path if isinstance(self.embedding_path, str) else None
        if path is not None and (cache or path == self.embedding_tmpdir):
            return path
        if not on_disk:
            return None
        if self.prediction_tmpdir is None:
            self.prediction_tmpdir = util.make_temp_embedding_path()
        return self.prediction_tmpdir

    # Get the name of the image layer used to compute the embeddings.
    # If the 'image_name' attribute exists we can just use it.
    # Otherwise, we use the first image layer in the viewer.
    # Note that this case might happen if we load pre-computed embeddings.
    def get_upsampler(self, method):
        """Get the upsampler for an upsampling method, created once and then cached."""
        from ..upsampling import get_upsampler
        if self.upsamplers is None:
            self.upsamplers = {}
        if method not in self.upsamplers:
            self.upsamplers[method] = get_upsampler(method, device=getattr(self.predictor, "device", None))
        return self.upsamplers[method]

    def get_image_name(self, viewer=None):
        if self.image_name is not None:
            return self.image_name
        if viewer is None:
            raise RuntimeError("Did not find the 'image_name' attribute and the viewer was not passed.")
        image_name = None
        for layer in viewer.layers:
            if isinstance(layer, Image):
                image_name = layer.name
                break
        if image_name is None:
            raise RuntimeError("Did not find the 'image_name' attribute and the viewer did not contain an image layer.")
        return image_name

    def initialized_for_interactive_segmentation(self):
        have_image_embeddings = self.image_embeddings is not None
        have_predictor = self.predictor is not None
        have_image_shape = self.image_shape is not None
        init_sum = sum((have_image_embeddings, have_predictor, have_image_shape))
        if init_sum == 3:
            return True
        elif init_sum == 0:
            return False
        else:
            miss_vars = [
                name for name, have_name in zip(
                    ["image_embeddings", "predictor", "image_shape"],
                    [have_image_embeddings, have_predictor, have_image_shape]
                )
                if not have_name
            ]
            miss_vars = ", ".join(miss_vars)
            raise RuntimeError(
                f"Invalid state: the variables {miss_vars} have to be initialized for interactive segmentation."
            )

    def initialized_for_tracking(self):
        have_current_track_id = self.current_track_id is not None
        have_lineage = self.lineage is not None
        have_committed_lineages = self.committed_lineages is not None
        have_tracking_widget = "tracking" in self.widgets
        init_sum = sum((have_current_track_id, have_lineage, have_committed_lineages, have_tracking_widget))
        if init_sum == 4:
            return True
        elif init_sum == 0:
            return False
        else:
            miss_vars = [
                name for name, have_name in zip(
                    ["current_track_id", "lineage", "committed_lineages", "widgets['tracking']"],
                    [have_current_track_id, have_lineage, have_committed_lineages, have_tracking_widget]
                )
                if not have_name
            ]
            miss_vars = ", ".join(miss_vars)
            raise RuntimeError(f"Invalid state: the variables {miss_vars} have to be initialized for tracking.")

    def _cleanup_tmpdir(self, name):
        if getattr(self, name) is not None:
            import shutil
            shutil.rmtree(getattr(self, name), ignore_errors=True)
            setattr(self, name, None)

    def _cleanup_embedding_tmpdir(self):
        """Remove the ephemeral on-disk caches for the embeddings and the decoder predictions of this image."""
        self._cleanup_tmpdir("embedding_tmpdir")
        self._cleanup_tmpdir("prediction_tmpdir")

    def reset_state(self, keep_annotations: bool = False):
        """Reset state, clear all attributes.

        Args:
            keep_annotations: Whether to keep the tracking state (track ids and lineages).
        """
        kept = {name: getattr(self, name) for name in ANNOTATION_ATTRIBUTES} if keep_annotations else {}
        self._cleanup_embedding_tmpdir()
        self.image_embeddings = None
        self.predictor = None
        self.image_shape = None
        self.image_scale = None
        self.ndim = None
        self.image_name = None
        self.embedding_path = None
        self.inference_devices = None
        self.decoder = None
        self.current_track_id = None
        self.lineage = None
        self.auto_lineages = None
        self.committed_lineages = None
        self.data_signature = None
        self.interactive_segmenter = None
        self.is_sam2 = None
        self.is_vfm = None
        self.upsamplers = None
        self.batch_training_data = None
        self.batch_item = None
        self.batch_use_other_images = True
        self.object_features = None
        self.seg_ids = None
        self.pixel_features = None
        self.pixel_grid_shape = None
        # The widgets stay for the viewer session. The annotator decides whether the classifiers stay.
        for name, value in kept.items():
            setattr(self, name, value)
