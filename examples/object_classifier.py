import os
from pathlib import Path

import numpy as np
from tqdm import tqdm
import imageio.v3 as imageio
from skimage.data import cells3d

import napari

from torch_em.data.datasets.histopathology.lynsec import get_lynsec_paths

from micro_sam import object_classification as core_clf
from micro_sam.util import get_cache_directory
from micro_sam.sam_annotator import object_classifier as clf
from micro_sam.v2.util import get_sam2_image_predictor, get_sam2_model, precompute_image_embeddings
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
from micro_sam.sample_data import fetch_livecell_example_data, fetch_wholeslide_example_data, fetch_3d_example_data


DATA_CACHE = os.path.join(get_cache_directory(), "sample_data")
EMBEDDING_CACHE = os.path.join(get_cache_directory(), "embeddings")
SEGMENTATION_CACHE = os.path.join(get_cache_directory(), "segmentations")
RESULT_CACHE = os.path.join(get_cache_directory(), "object_classification")
os.makedirs(EMBEDDING_CACHE, exist_ok=True)
os.makedirs(SEGMENTATION_CACHE, exist_ok=True)


def get_segmentation(image, name, model_type, ndim=2, tile_shape=None, halo=None):
    """Segment the image automatically (AIS). The segmentation is cached and reused in the next run."""
    segmentation_path = os.path.join(SEGMENTATION_CACHE, f"{name}-{model_type}.tif")
    if os.path.exists(segmentation_path):
        return imageio.imread(segmentation_path)

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type, segmentation_mode="ais", is_tiled=tile_shape is not None, ndim=ndim,
    )
    return automatic_instance_segmentation(
        predictor, segmenter, input_path=image, output_path=segmentation_path, ndim=ndim,
        tile_shape=tile_shape, halo=halo,
    )


def get_livecell_data():
    model_type = "hvit_t_cells"
    image = imageio.imread(fetch_livecell_example_data(DATA_CACHE))
    segmentation = get_segmentation(image, "livecell", model_type)
    embedding_path = os.path.join(EMBEDDING_CACHE, f"embeddings-livecell-{model_type}.zarr")
    return image, segmentation, {"model_type": model_type, "embedding_path": embedding_path}


def get_wholeslide_data():
    model_type = "hvit_t_cells"
    tiling = {"tile_shape": (1024, 1024), "halo": (256, 256)}
    image = imageio.imread(fetch_wholeslide_example_data(DATA_CACHE))
    segmentation = get_segmentation(image, "whole-slide", model_type, **tiling)
    embedding_path = os.path.join(EMBEDDING_CACHE, f"whole-slide-embeddings-{model_type}.zarr")
    return image, segmentation, {"model_type": model_type, "embedding_path": embedding_path, **tiling}


def get_lucchi_data():
    model_type = "hvit_s_em_mito"
    raw = imageio.imread(fetch_3d_example_data(DATA_CACHE))
    segmentation = get_segmentation(raw, "lucchi", model_type, ndim=3)
    embedding_path = os.path.join(EMBEDDING_CACHE, f"embeddings-lucchi-{model_type}.zarr")
    return raw, segmentation, {"model_type": model_type, "embedding_path": embedding_path}


def get_3d_tiled_data():
    model_type = "hvit_t_cells"
    data = cells3d()[30:34, 1]
    # The segmentation of a volume needs a (z, y, x) tile shape and halo, the annotator needs (y, x).
    segmentation = get_segmentation(
        data, "cells3d-tiled", model_type, ndim=3, tile_shape=(4, 128, 128), halo=(0, 32, 32)
    )
    embedding_path = os.path.join(EMBEDDING_CACHE, f"embeddings-cells3d-tiled-{model_type}.zarr")
    return data, segmentation, {
        "model_type": model_type, "embedding_path": embedding_path, "tile_shape": (128, 128), "halo": (32, 32),
    }


def livecell_annotator():
    image, segmentation, kwargs = get_livecell_data()
    clf.object_classifier(image, segmentation, **kwargs)


def wholeslide_annotator():
    image, segmentation, kwargs = get_wholeslide_data()
    clf.object_classifier(image, segmentation, **kwargs)


def lucchi_annotator():
    raw, segmentation, kwargs = get_lucchi_data()
    clf.object_classifier(raw, segmentation, **kwargs)


def tiled_3d_annotator():
    data, segmentation, kwargs = get_3d_tiled_data()
    clf.object_classifier(data, segmentation, **kwargs)


def dino_annotator():
    image, segmentation, _ = get_livecell_data()

    # DINOv2 encoder weights download automatically via torch.hub. DINOv3 ('vit_*_dinov3') weights are
    # license-gated; supply your HuggingFace access via 'huggingface-cli login' or the 'HF_TOKEN' variable.
    clf.object_classifier(image, segmentation, model_type="vit_b_dinov2")


def sam3_annotator():
    image, segmentation, _ = get_livecell_data()

    # The SAM3 image encoder is gated on HuggingFace (facebook/sam3): accept the license there and
    # authenticate via 'huggingface-cli login' or the 'HF_TOKEN' variable; the checkpoint then downloads.
    embedding_path = os.path.join(EMBEDDING_CACHE, "embeddings-livecell-vit_sam3.zarr")
    clf.object_classifier(image, segmentation, embedding_path=embedding_path, model_type="vit_sam3")


def simulate_annotations(segmentation, n_objects=10):
    """Mark the smallest objects as class 1 and the largest objects as class 2, instead of manual annotations."""
    object_ids, sizes = np.unique(segmentation[segmentation != 0], return_counts=True)
    object_ids = object_ids[np.argsort(sizes)]
    n_objects = min(n_objects, len(object_ids) // 2)
    annotations = np.zeros_like(segmentation)
    annotations[np.isin(segmentation, object_ids[:n_objects])] = 1
    annotations[np.isin(segmentation, object_ids[-n_objects:])] = 2
    return annotations


def annotator_devel():
    # image, segmentation, kwargs = get_livecell_data()
    # image, segmentation, kwargs = get_wholeslide_data()
    # image, segmentation, kwargs = get_lucchi_data()
    image, segmentation, kwargs = get_3d_tiled_data()
    annotations = simulate_annotations(segmentation)

    ndim = segmentation.ndim
    tile_shape, halo = kwargs.get("tile_shape"), kwargs.get("halo")
    if ndim == 3 and tile_shape is not None:
        tile_shape, halo = (len(image), *tile_shape), (0, *halo)

    # 1. Get the micro-sam2 model.
    predictor = get_sam2_model(kwargs["model_type"])
    if ndim == 2:
        predictor = get_sam2_image_predictor(predictor)
    # 2. Precompute the image embeddings.
    image_embeddings = precompute_image_embeddings(
        predictor, image, save_path=kwargs["embedding_path"], ndim=ndim, tile_shape=tile_shape, halo=halo
    )
    # 3. Get the segmentation ids and the extracted features for the segmentations.
    seg_ids, features = core_clf.compute_object_features(image_embeddings, segmentation)
    # 4. Points to the objects we would like to select for training RF.
    labels = clf._accumulate_labels(segmentation, annotations, seg_ids)
    # 5. Train the RF model.
    rf = clf._train_rf(features, labels, n_estimators=200, max_depth=10)
    # 6. Run the trained RF prediction on new images.
    object_prediction = rf.predict(features)
    # 7. Map the predictions back to the instance segmentation.
    prediction = core_clf.project_prediction_to_segmentation(segmentation, object_prediction, seg_ids)

    v = napari.Viewer()
    v.add_image(image)
    v.add_labels(annotations)
    v.add_labels(prediction)
    napari.run()


def segment_histopathology_images(image_slice, model_type):
    """Download the LyNSeC data and segment the selected images. The segmentations are cached."""
    image_paths, _ = get_lynsec_paths(path=os.path.join(DATA_CACHE, "lynsec"), choice="ihc", download=True)
    predictor, segmenter = get_predictor_and_segmenter(model_type=model_type)

    names, images, segmentations = [], [], []
    for image_path in tqdm(image_paths[image_slice], desc="Segment images"):
        name = f"lynsec-{Path(image_path).stem}-{model_type}"
        image = imageio.imread(image_path)
        segmentation = automatic_instance_segmentation(
            predictor, segmenter, input_path=image, output_path=os.path.join(SEGMENTATION_CACHE, f"{name}.tif"),
            ndim=2, verbose=False,
        )
        names.append(name)
        images.append(image)
        segmentations.append(segmentation)

    return names, images, segmentations, predictor


def histopathology_annotator():
    model_type = "hvit_t_cells"
    names, images, segmentations, _ = segment_histopathology_images(slice(0, 10), model_type)
    embedding_paths = [os.path.join(EMBEDDING_CACHE, f"embeddings-{name}.zarr") for name in names]

    clf.batch_object_classifier(
        images, segmentations, output_folder=os.path.join(RESULT_CACHE, "lynsec"),
        embedding_paths=embedding_paths, model_type=model_type, ndim=2,
    )


def batch_prediction():
    """Apply the classifier that was trained with 'histopathology_annotator' to two other images."""
    rf_path = os.path.join(RESULT_CACHE, "lynsec", "rf.joblib")
    if not os.path.exists(rf_path):
        print(f"Train a classifier with 'histopathology_annotator' first, '{rf_path}' does not exist.")
        return

    model_type = "hvit_t_cells"
    _, images, segmentations, predictor = segment_histopathology_images(slice(10, 12), model_type)
    predictions = core_clf.run_prediction_with_object_classifier(
        images, segmentations, predictor, rf_path, ndim=2, model_type=model_type,
    )

    for im, seg, pred in zip(images, segmentations, predictions):
        v = napari.Viewer()
        v.add_image(im)
        v.add_labels(seg)
        v.add_labels(pred)
        napari.run()


def main():
    # dino_annotator()
    # sam3_annotator()
    # livecell_annotator()
    # wholeslide_annotator()
    # lucchi_annotator()
    # tiled_3d_annotator()
    histopathology_annotator()
    # batch_prediction()

    # annotator_devel()


if __name__ == "__main__":
    main()
