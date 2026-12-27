"""The user interface of the micro-sam2 demo for the segmentation of volumes on Hugging Face Spaces."""

import os
import shutil
import tempfile

# ZeroGPU needs this import before torch.
import spaces

import numpy as np
import gradio as gr
import imageio.v3 as imageio

import segmentation as seg


INCLUDE, EXCLUDE, DELETE = "Include in object", "Exclude from object", "Delete object"

DESCRIPTION = """
# Segment Anything for Microscopy 2: segmentation in 3D

Segment cells, nuclei and mitochondria in volumes with the `micro-sam2` models.
[Code](https://github.com/computational-cell-analytics/micro-sam) |
[Documentation](https://computational-cell-analytics.github.io/micro-sam/) |
[Preprint](https://doi.org/10.64898/2026.11.12.766082) |
[Models](https://huggingface.co/computational-cell-analytics/micro-sam)

- **Automatic**: press *Segment all objects*.
- **Interactive**: click on an object in a slice, press *Segment object in 3D*, then *Save object*.
"""


def get_duration(volume, model_type, embedding_path=None, *args):
    """Get the GPU time to reserve in seconds. A short time saves quota and waiting time."""
    is_encoded = embedding_path is not None and os.path.exists(embedding_path)
    return 15 if is_encoded else 20 + len(volume) // 2


def get_propagation_duration(volume, *args):
    return 20 + len(volume) // 2


@spaces.GPU(duration=get_duration)
def run_automatic(volume, model_type):
    return seg.segment_automatic(volume, model_type)


@spaces.GPU(duration=get_duration)
def run_slice(volume, model_type, embedding_path, z, prompts):
    return seg.segment_slice(volume, model_type, embedding_path, z, prompts)


@spaces.GPU(duration=get_propagation_duration)
def run_object(volume, model_type, embedding_path, prompts):
    return seg.segment_object(volume, model_type, embedding_path, prompts)


def delete_state(state):
    if state is not None:
        shutil.rmtree(state["folder"], ignore_errors=True)


def get_embedding_path(state, model_type):
    return os.path.join(state["folder"], f"{model_type}.zarr")


def render(state, z):
    if state is None:
        return None
    # The slider can still have the position of a previous volume.
    z = min(int(z), len(state["volume"]) - 1)
    return seg.render_slice(state["display"], z, state["segmentation"], state["object_mask"], state["prompts"])


def clear_object(state, z):
    if state is not None:
        state["object_mask"], state["prompts"] = None, []
    return state, render(state, z)


def set_volume(state, volume):
    delete_state(state)
    state = {
        "volume": volume, "display": seg.to_display(volume), "folder": tempfile.mkdtemp(prefix="micro_sam_demo_"),
        "segmentation": np.zeros(volume.shape, dtype="uint32"), "object_mask": None, "prompts": [],
    }
    z = len(volume) // 2
    return state, gr.Slider(maximum=len(volume) - 1, value=z), render(state, z), None


def on_example(state, name):
    volume, model_type = seg.load_example(name)
    model = next(label for label, value in seg.MODELS.items() if value == model_type)
    return *set_volume(state, volume), model


def on_upload(state, path):
    try:
        volume, full_shape = seg.load_volume(path)
    except Exception as e:
        raise gr.Error(f"Could not load the volume: {e}")
    if volume.shape != full_shape:
        gr.Info(f"The demo uses the central {volume.shape} voxels of your volume with the shape {full_shape}.")
    return set_volume(state, volume)


def on_automatic(state, model, z):
    if state is None:
        raise gr.Error("Load a volume first.")
    state["segmentation"] = run_automatic(state["volume"], seg.MODELS[model])
    gr.Info(f"Found {len(np.unique(state['segmentation'])) - 1} objects.")
    return clear_object(state, z)


def on_click(state, model, z, mode, event: gr.SelectData):
    z, (x, y) = int(z), event.index
    if mode == DELETE:
        object_id = state["segmentation"][z, y, x]
        if object_id > 0:
            state["segmentation"][state["segmentation"] == object_id] = 0
        return state, render(state, z)

    prompts = state["prompts"] + [(z, y, x, int(mode == INCLUDE))]
    model_type = seg.MODELS[model]
    mask = run_slice(state["volume"], model_type, get_embedding_path(state, model_type), z, prompts)
    state["prompts"] = prompts
    if mask is None:
        gr.Info("This slice has only 'Exclude' clicks. Press 'Segment object in 3D' to apply them.")
    else:
        if state["object_mask"] is None:
            state["object_mask"] = np.zeros(state["volume"].shape, dtype=bool)
        state["object_mask"][z] = mask
    return state, render(state, z)


def on_propagate(state, model, z):
    if state is None or not any(prompt[-1] == 1 for prompt in state["prompts"]):
        raise gr.Error("Click on an object first.")
    model_type = seg.MODELS[model]
    state["object_mask"] = run_object(
        state["volume"], model_type, get_embedding_path(state, model_type), state["prompts"]
    )
    return state, render(state, z)


def on_save(state, z):
    if state is None or state["object_mask"] is None:
        raise gr.Error("Segment an object first.")
    # Saved objects are not overwritten.
    is_new = state["object_mask"] & (state["segmentation"] == 0)
    state["segmentation"][is_new] = state["segmentation"].max() + 1
    return clear_object(state, z)


def on_export(state):
    if state is None or not state["segmentation"].any():
        raise gr.Error("There is no segmentation yet.")
    path = os.path.join(state["folder"], "segmentation.tif")
    imageio.imwrite(path, state["segmentation"], compression="zlib")
    return path


def build_demo():
    default_example = list(seg.EXAMPLES)[0]

    with gr.Blocks(title="micro-sam") as demo:
        state = gr.State(delete_callback=delete_state)
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                example = gr.Radio(list(seg.EXAMPLES), value=default_example, label="Example volume")
                upload = gr.File(
                    label=f"Or upload a tif volume (up to {seg.MAX_SHAPE}, one channel)", file_types=[".tif", ".tiff"],
                    height=120,
                )
                model = gr.Dropdown(list(seg.MODELS), value=list(seg.MODELS)[0], label="Model")
                automatic = gr.Button("Segment all objects", variant="primary")

                mode = gr.Radio([INCLUDE, EXCLUDE, DELETE], value=INCLUDE, label="Click on the image to")
                propagate = gr.Button("Segment object in 3D", variant="primary")
                with gr.Row():
                    save = gr.Button("Save object")
                    clear = gr.Button("Clear clicks")

                export = gr.Button("Export segmentation")
                result = gr.File(label="Segmentation (tif)", interactive=False, height=80)

            with gr.Column(scale=2):
                image = gr.Image(label="Slice", type="numpy", interactive=False, buttons=["fullscreen"], height=680)
                z = gr.Slider(0, 1, value=0, step=1, label="Slice")

        volume_outputs = [state, z, image, result]
        demo.load(on_example, [state, example], [*volume_outputs, model])
        example.input(on_example, [state, example], [*volume_outputs, model])
        upload.upload(on_upload, [state, upload], volume_outputs)

        z.input(render, [state, z], image, show_progress="hidden", trigger_mode="always_last")
        automatic.click(on_automatic, [state, model, z], [state, image])
        image.select(on_click, [state, model, z, mode], [state, image])
        propagate.click(on_propagate, [state, model, z], [state, image])
        save.click(on_save, [state, z], [state, image])
        clear.click(clear_object, [state, z], [state, image])
        export.click(on_export, state, result)

    return demo


def preload():
    """Load all models and examples at the start. ZeroGPU needs the models on the GPU before the first call."""
    for model_type in seg.MODELS.values():
        seg.load_model(model_type)
    for name in seg.EXAMPLES:
        seg.load_example(name)


def main():
    if "SPACE_ID" in os.environ:
        preload()
    build_demo().queue(max_size=20).launch()


if __name__ == "__main__":
    main()
