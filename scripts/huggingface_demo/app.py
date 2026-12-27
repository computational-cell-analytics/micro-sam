"""The user interface of the micro-sam2 demo on Hugging Face Spaces."""

import os
import json
import shutil
import tempfile
import functools

# ZeroGPU needs this import before torch.
import spaces

import numpy as np
import gradio as gr
import imageio.v3 as imageio

import segmentation as seg
from style import CSS, THEME


SEGMENTATION, TRACKING, CLASSIFICATION = "Segmentation", "Tracking", "Classification"
INTERACTIVE, AUTOMATIC, PIXELS, OBJECTS = "Interactive", "Automatic", "Pixels", "Objects"
TOOLS = {
    SEGMENTATION: [INTERACTIVE, AUTOMATIC], TRACKING: [INTERACTIVE, AUTOMATIC], CLASSIFICATION: [PIXELS, OBJECTS]
}

INCLUDE, EXCLUDE, BOX = "Click: Include", "Click: Exclude", "Box: Two Corners"
SCRIBBLE_INCLUDE, SCRIBBLE_EXCLUDE, DELETE = "Scribble: Include", "Scribble: Exclude", "Delete Object"
CLASSES = {f"Class {i}": i for i in range(1, len(seg.CLASS_COLORS) + 1)}

# The color of the brush for each choice.
PROMPT_BRUSHES = {SCRIBBLE_INCLUDE: seg.PROMPT_COLORS[1], SCRIBBLE_EXCLUDE: seg.PROMPT_COLORS[0]}
CLASS_BRUSHES = {name: seg.CLASS_COLORS[class_id - 1] for name, class_id in CLASSES.items()}

LOGO_URL = "https://raw.githubusercontent.com/computational-cell-analytics/micro-sam/main/doc/logo/v2/logo_and_text.png"

DESCRIPTION = """
# Segment Anything for Microscopy 2

Segment, track and classify your microscopy data in the browser.<br>
[Code](https://github.com/computational-cell-analytics/micro-sam)
[Documentation](https://computational-cell-analytics.github.io/micro-sam/)
[Preprint](https://doi.org/10.64898/2026.11.12.766082)
[Models](https://huggingface.co/computational-cell-analytics/micro-sam)
"""

HINTS = {
    (SEGMENTATION, INTERACTIVE): "Mark an object with clicks, a box or scribbles. Then press *Segment Object in 3D* "
    "and *Save Object*.",
    (SEGMENTATION, AUTOMATIC): "Press *Segment All Objects*. Go to *Interactive* to correct the result.",
    (TRACKING, INTERACTIVE): "Mark an object in the first frame where it is visible, with clicks, a box or scribbles. "
    "Then press *Track Object* and *Save Object*.",
    (TRACKING, AUTOMATIC): "Press *Track All Objects*. Each track has its own color, also the daughters of a division.",
    (CLASSIFICATION, PIXELS): "Draw scribbles for at least two classes, in one or more slices. "
    "Then press *Train and Classify*.",
    (CLASSIFICATION, OBJECTS): "Press *Segment All Objects*. Then choose a class and click on objects, for at least "
    "two classes, and press *Train and Classify*. Click on an object again to remove its class.",
}


def get_duration(volume, *args):
    """Get the GPU time to reserve in seconds. A short time saves quota and waiting time."""
    return 20 + len(volume) // 2


def get_tracking_duration(timeseries, *args):
    return 40 + len(timeseries)


def get_cached_duration(volume, model_type, embedding_path, *args):
    return 15 if os.path.exists(embedding_path) else get_duration(volume)


@spaces.GPU(duration=get_duration)
def run_automatic(volume, model_type, embedding_path):
    return seg.segment_automatic(volume, model_type, embedding_path)


@spaces.GPU(duration=get_tracking_duration)
def run_tracking(timeseries, model_type):
    return seg.track_automatic(timeseries, model_type)


@spaces.GPU(duration=get_cached_duration)
def run_slice(volume, model_type, embedding_path, z, prompts, boxes):
    return seg.segment_slice(volume, model_type, embedding_path, z, prompts, boxes)


@spaces.GPU(duration=get_duration)
def run_object(volume, model_type, embedding_path, prompts, boxes, is_tracking):
    return seg.segment_object(volume, model_type, embedding_path, prompts, boxes, is_tracking)


@spaces.GPU(duration=get_cached_duration)
def run_pixel_features(volume, model_type, embedding_path, feature_path):
    return seg.get_pixel_features(volume, model_type, embedding_path, feature_path)


@spaces.GPU(duration=get_cached_duration)
def run_object_features(volume, model_type, embedding_path, segmentation):
    return seg.get_object_features(volume, model_type, embedding_path, segmentation)


def needs_data(function):
    """Tell the user what to do if the data is gone, for example after a restart of the demo."""
    @functools.wraps(function)
    def wrapper(state, *args):
        if state is None:
            raise gr.Error("The demo was restarted, so your data is gone. Reload the page to start again.")
        return function(state, *args)
    return wrapper


def delete_state(state):
    if state is not None:
        shutil.rmtree(state["folder"], ignore_errors=True)


def get_embedding_path(state, model_type):
    return os.path.join(state["folder"], f"{model_type}.zarr")


def render(state, z):
    if state is None:
        return None
    # The slider can still have the position of a previous volume.
    z, subtool = min(int(z), len(state["volume"]) - 1), state["view"][1]
    if subtool == PIXELS:
        return seg.render_pixel_classes(state["display"], z, state["pixel_prediction"], state["annotations"])
    if subtool == OBJECTS:
        return seg.render_object_classes(
            state["display"], z, state["segmentation"], state["object_prediction"], state["object_classes"]
        )
    corner = state["corner"]
    box = (*corner[1:], *corner[1:]) if corner is not None and corner[0] == z else state["boxes"].get(z)
    return seg.render_slice(state["display"], z, state["segmentation"], state["object_mask"], state["prompts"], box)


def set_segmentation(state, segmentation, lineages=None):
    """Set a new segmentation. The classes of the previous objects are not valid for it."""
    state.update(
        segmentation=segmentation, lineages=lineages, object_classes={}, object_features={}, object_prediction=None
    )


def clear_object(state, z):
    if state is not None:
        state.update(object_mask=None, prompts=[], boxes={}, corner=None)
    return state, render(state, z)


def set_volume(state, volume, view):
    delete_state(state)
    state = {
        "view": view, "volume": volume, "display": seg.to_display(volume), "canvas_z": len(volume) // 2,
        "folder": tempfile.mkdtemp(prefix="micro_sam_demo_"), "annotations": np.zeros(volume.shape, dtype="uint8"),
        "pixel_prediction": None, "grid_shapes": {},
    }
    set_segmentation(state, np.zeros(volume.shape, dtype="uint32"))
    # An object is tracked forward in time, so the timeseries starts at the first frame.
    z = 0 if view[0] == TRACKING else len(volume) // 2
    _, image = clear_object(state, z)
    return state, gr.Slider(maximum=len(volume) - 1, value=z), image, gr.File(value=None, visible=False)


def on_tool(tool):
    """Show the choices for the tool. The workspace opens after the second choice."""
    return gr.Radio(choices=TOOLS[tool], value=None, visible=True), gr.Column(visible=False)


def on_subtool(state, tool, subtool, z, canvas):
    """Open the workspace. It keeps the data, unless the user changes between volumes and timeseries."""
    add_annotations(state, canvas)
    view, examples = (tool, subtool), seg.TIMESERIES if tool == TRACKING else seg.VOLUMES
    if state is None or (state["view"][0] == TRACKING) != (tool == TRACKING):
        name = list(examples)[0]
        data = on_example(state, name, tool, subtool)
        example = gr.Radio(choices=list(examples), value=name)
    else:
        state["view"] = view
        data = state, gr.skip(), render(state, z), gr.File(value=None, visible=False), gr.skip()
        example = gr.skip()
    return *data, example


def get_brush(brushes, name):
    """Get the brush with the color for the choice. The canvas offers no other color."""
    color = "#%02x%02x%02x" % brushes.get(name, list(brushes.values())[0])
    return gr.Brush(default_size=5, default_color=color, colors=[color], color_mode="fixed")


def get_layout(tool, subtool, mode, class_name):
    is_tracking, is_pixels, is_objects = tool == TRACKING, subtool == PIXELS, subtool == OBJECTS
    is_interactive, is_classification = subtool == INTERACTIVE, tool == CLASSIFICATION
    has_canvas = is_pixels or (is_interactive and mode in PROMPT_BRUSHES)
    has_automatic = subtool == AUTOMATIC or is_objects
    return (
        gr.Column(visible=True),
        HINTS[(tool, subtool)],
        gr.UploadButton(label="Upload Your Timeseries" if is_tracking else "Upload Your Volume"),
        gr.Button("Track All Objects" if is_tracking else "Segment All Objects", visible=has_automatic),
        gr.Column(visible=is_interactive),
        gr.Button("Track Object" if is_tracking else "Segment Object in 3D"),
        gr.Column(visible=is_classification),
        gr.Radio(label="Draw Scribbles For" if is_pixels else "Click on an Object to Set"),
        gr.Slider(label="Frame" if is_tracking else "Slice"),
        gr.Column(visible=not has_canvas),
        gr.Column(visible=has_canvas),
        gr.ImageEditor(
            brush=get_brush(CLASS_BRUSHES, class_name) if is_pixels else get_brush(PROMPT_BRUSHES, mode),
        ),
    )


def on_mode(mode):
    """Show the canvas for scribbles and the image for the other prompts. The scribbles stay on the canvas."""
    if mode not in PROMPT_BRUSHES:
        return gr.Column(visible=True), gr.Column(visible=False), gr.skip()
    return gr.Column(visible=False), gr.Column(visible=True), gr.ImageEditor(brush=get_brush(PROMPT_BRUSHES, mode))


def on_class(subtool, class_name):
    return gr.ImageEditor(brush=get_brush(CLASS_BRUSHES, class_name)) if subtool == PIXELS else gr.skip()


def on_example(state, name, tool, subtool):
    volume, model_type = seg.load_example(name)
    model = next(label for label, value in seg.MODELS.items() if value == model_type)
    return *set_volume(state, volume, (tool, subtool)), model


def on_upload(state, path, tool, subtool):
    try:
        volume, full_shape = seg.load_volume(path)
    except Exception as e:
        raise gr.Error(f"Could not load the data: {e}")
    if volume.shape != full_shape:
        gr.Info(f"The demo uses the central part {volume.shape} of your data with the shape {full_shape}.")
    return set_volume(state, volume, (tool, subtool))


@needs_data
def on_automatic(state, model, z):
    model_type = seg.MODELS[model]
    if state["view"][0] == TRACKING:
        set_segmentation(state, *run_tracking(state["volume"], model_type))
    else:
        set_segmentation(state, run_automatic(state["volume"], model_type, get_embedding_path(state, model_type)))
    name = "tracks" if state["view"][0] == TRACKING else "objects"
    gr.Info(f"Found {len(np.unique(state['segmentation'])) - 1} {name}.")
    return clear_object(state, z)


@needs_data
def on_click(state, model, z, mode, class_name, event: gr.SelectData):
    z, (x, y), subtool = int(z), event.index, state["view"][1]
    object_id = int(state["segmentation"][z, y, x])
    if subtool == OBJECTS:
        annotate_object(state, object_id, CLASSES[class_name])
    elif subtool == INTERACTIVE and mode == DELETE:
        if object_id > 0:
            segmentation = np.where(state["segmentation"] == object_id, 0, state["segmentation"])
            set_segmentation(state, segmentation)
    elif subtool == INTERACTIVE and mode == BOX:
        add_corner(state, model, z, y, x)
    elif subtool == INTERACTIVE:
        add_prompts(state, model, z, [(z, y, x, int(mode == INCLUDE))])
    return state, render(state, z)


def annotate_object(state, object_id, class_id):
    """Set the class of the object. The same class again removes the annotation."""
    if object_id == 0:
        gr.Info("Click on an object. Press 'Segment All Objects' first if there are none.")
    elif state["object_classes"].get(object_id) == class_id:
        del state["object_classes"][object_id]
    else:
        state["object_classes"][object_id] = class_id


def add_corner(state, model, z, y, x):
    """Set the first corner of a box, or segment the object in the box if this is the second corner."""
    corner = state["corner"]
    if corner is None or corner[0] != z:
        state["corner"] = (z, y, x)
        return
    state["corner"] = None
    (y0, y1), (x0, x1) = sorted((corner[1], y)), sorted((corner[2], x))
    if y0 == y1 or x0 == x1:
        raise gr.Error("The box is empty. Click on two opposite corners.")
    add_prompts(state, model, z, box=(y0, x0, y1, x1))


def add_prompts(state, model, z, new_prompts=(), box=None):
    """Add prompts to the current object and segment it in the slice. A slice has one box, so a new one replaces it."""
    prompts, boxes = [*state["prompts"], *new_prompts], dict(state["boxes"])
    if box is not None:
        boxes[z] = box
    model_type = seg.MODELS[model]
    mask = run_slice(state["volume"], model_type, get_embedding_path(state, model_type), z, prompts, boxes)
    state.update(prompts=prompts, boxes=boxes, corner=None)
    if mask is None:
        gr.Info("There are only negative prompts here. They apply when you segment or track the full object.")
        return
    if state["object_mask"] is None:
        state["object_mask"] = np.zeros(state["volume"].shape, dtype=bool)
    state["object_mask"][z] = mask


def show_canvas(state, z):
    """Show the slice on an empty canvas. The state keeps the slice, so that the scribbles belong to it."""
    if state is None:
        return state, None
    state["canvas_z"] = min(int(z), len(state["volume"]) - 1)
    return state, {"background": render(state, z), "layers": [], "composite": None}


def on_slice(state, z, canvas):
    """Keep the scribbles of the previous slice and show the new slice."""
    add_annotations(state, canvas)
    return show_canvas(state, z)


def add_annotations(state, canvas):
    """Add the scribbles on the canvas to the annotated pixels, if the user classifies pixels."""
    if state is None or canvas is None or state["view"][1] != PIXELS:
        return
    new = seg.scribbles_to_classes(canvas["layers"], state["volume"].shape[1:])
    annotations = state["annotations"][state["canvas_z"]]
    annotations[new > 0] = new[new > 0]


@needs_data
def on_stroke(state, canvas, n_strokes):
    """Get the prompts from a new stroke. A new number of strokes starts the segmentation, see `on_scribble`."""
    if state["view"][1] == INTERACTIVE:
        prompts = seg.scribbles_to_prompts(canvas["layers"], state["canvas_z"], state["volume"].shape[1:])
        # The canvas can still have a stroke that is already a prompt.
        state["new_prompts"] = [prompt for prompt in prompts if prompt not in state["prompts"]]
        n_strokes += len(state["new_prompts"]) > 0
    return state, n_strokes


@needs_data
def on_scribble(state, model):
    z, prompts = state["canvas_z"], state.pop("new_prompts", [])
    if prompts:
        add_prompts(state, model, z, prompts)
    return state, render(state, z)


@needs_data
def on_propagate(state, model, z):
    if not state["boxes"] and not any(prompt[-1] == 1 for prompt in state["prompts"]):
        raise gr.Error("Mark an object first, with a click, a box or a scribble.")
    model_type = seg.MODELS[model]
    state["object_mask"] = run_object(
        state["volume"], model_type, get_embedding_path(state, model_type), state["prompts"], state["boxes"],
        state["view"][0] == TRACKING
    )
    return state, render(state, z)


@needs_data
def on_save(state, z):
    if state["object_mask"] is None:
        raise gr.Error("Segment an object first.")
    # Saved objects are not overwritten.
    segmentation = state["segmentation"].copy()
    segmentation[state["object_mask"] & (segmentation == 0)] = segmentation.max() + 1
    set_segmentation(state, segmentation, state["lineages"])
    return clear_object(state, z)


@needs_data
def on_train(state, model, canvas, z):
    model_type = seg.MODELS[model]
    args = state["volume"], model_type, get_embedding_path(state, model_type)

    if state["view"][1] == PIXELS:
        add_annotations(state, canvas)
        if not has_two_classes(state["annotations"][state["annotations"] > 0]):
            return state, render(state, z)
        feature_path = os.path.join(state["folder"], f"{model_type}.npy")
        if model_type not in state["grid_shapes"]:
            state["grid_shapes"][model_type] = run_pixel_features(*args, feature_path)
        state["pixel_prediction"] = seg.classify_pixels(
            feature_path, state["grid_shapes"][model_type], state["annotations"]
        )
    else:
        if not has_two_classes(list(state["object_classes"].values())):
            return state, render(state, z)
        if model_type not in state["object_features"]:
            state["object_features"][model_type] = run_object_features(*args, state["segmentation"])
        state["object_prediction"] = seg.classify_objects(
            state["segmentation"], *state["object_features"][model_type], state["object_classes"]
        )
    return state, render(state, z)


def has_two_classes(annotations):
    is_valid = len(np.unique(annotations)) > 1
    if not is_valid:
        gr.Warning("Annotate at least two classes first.")
    return is_valid


@needs_data
def clear_annotations(state, z):
    if state["view"][1] == PIXELS:
        state["annotations"][:] = 0
        state["pixel_prediction"] = None
    else:
        state.update(object_classes={}, object_prediction=None)
    return state, render(state, z)


@needs_data
def on_export(state):
    tool, subtool = state["view"]
    name = {PIXELS: "pixel_prediction", OBJECTS: "object_prediction"}.get(subtool, "segmentation")
    result = state[name]
    if result is None or not result.any():
        raise gr.Error("There is no result yet.")
    paths = [os.path.join(state["folder"], "tracks.tif" if tool == TRACKING else f"{name}.tif")]
    imageio.imwrite(paths[0], result, compression="zlib")
    if tool == TRACKING and state["lineages"]:
        paths.append(os.path.join(state["folder"], "lineages.json"))
        lineages = [{int(k): [int(i) for i in v] for k, v in lineage.items()} for lineage in state["lineages"]]
        with open(paths[1], "w") as f:
            json.dump(lineages, f)
    return gr.File(value=paths, visible=True)


def build_demo():
    with gr.Blocks(title="Segment Anything for Microscopy 2") as demo:
        state, n_strokes = gr.State(delete_callback=delete_state), gr.State(0)
        with gr.Row(elem_id="header"):
            with gr.Column(scale=4):
                gr.Markdown(DESCRIPTION)
            with gr.Column(scale=1, min_width=200):
                gr.HTML(f'<img src="{LOGO_URL}" alt="micro-sam2 logo">', elem_id="logo")

        tool = gr.Radio(list(TOOLS), value=None, show_label=False, elem_id="tools")
        subtool = gr.Radio([], value=None, show_label=False, visible=False, elem_id="subtools")

        with gr.Column(visible=False) as workspace:
            hint = gr.Markdown(elem_id="hint")
            with gr.Row():
                with gr.Column(scale=1, min_width=300, elem_id="sidebar"):
                    example = gr.Radio(list(seg.VOLUMES), label="Example Data", elem_id="examples")
                    upload = gr.UploadButton("Upload Your Volume", file_types=[".tif", ".tiff"], size="md")
                    gr.Markdown(
                        f"A tif file with one channel, up to {' x '.join(map(str, seg.MAX_SHAPE))}.", elem_id="caption"
                    )
                    model = gr.Dropdown(list(seg.MODELS), value=list(seg.MODELS)[0], label="Model")
                    automatic = gr.Button("Segment All Objects", variant="primary")

                    with gr.Column() as prompt_group:
                        mode = gr.Radio(
                            [INCLUDE, EXCLUDE, SCRIBBLE_INCLUDE, SCRIBBLE_EXCLUDE, BOX, DELETE], value=INCLUDE,
                            label="Prompt", elem_id="prompts"
                        )
                        propagate = gr.Button("Segment Object in 3D", variant="primary")
                        with gr.Row():
                            save = gr.Button("Save Object")
                            clear = gr.Button("Clear Prompts")

                    with gr.Column() as class_group:
                        class_name = gr.Radio(list(CLASSES), value=list(CLASSES)[0], label="Class", elem_id="classes")
                        train = gr.Button("Train and Classify", variant="primary")
                        reset = gr.Button("Clear Annotations")

                    export = gr.Button("Export Result")
                    result = gr.File(show_label=False, interactive=False, visible=False)

                with gr.Column(scale=2):
                    # Gradio checks the value against this maximum if the demo was restarted.
                    z = gr.Slider(0, seg.MAX_SHAPE[0] - 1, value=0, step=1, label="Slice")
                    with gr.Column() as image_view:
                        image = gr.Image(
                            show_label=False, type="numpy", interactive=False, buttons=["fullscreen"], height=700,
                            elem_id="image"
                        )
                    with gr.Column() as canvas_view:
                        canvas = gr.ImageEditor(
                            show_label=False, type="numpy", interactive=True, sources=[], transforms=[], layers=False,
                            buttons=["fullscreen"], height=700, elem_id="canvas"
                        )

        layout = [
            workspace, hint, upload, automatic, prompt_group, propagate, class_group, class_name, z, image_view,
            canvas_view, canvas
        ]
        view, volume_outputs = [tool, subtool], [state, z, image, result]
        # Only one of them is visible, so both show the progress.
        views = [image, canvas]
        tool.input(on_tool, tool, [subtool, workspace], show_progress="hidden")
        opened = subtool.input(on_subtool, [state, *view, z, canvas], [*volume_outputs, model, example])
        opened.success(get_layout, [*view, mode, class_name], layout, show_progress="hidden").success(
            show_canvas, [state, z], [state, canvas], show_progress="hidden"
        )
        mode.input(on_mode, mode, [image_view, canvas_view, canvas], show_progress="hidden")
        class_name.input(on_class, [subtool, class_name], canvas, show_progress="hidden")
        events = [
            example.input(on_example, [state, example, *view], [*volume_outputs, model]),
            upload.upload(on_upload, [state, upload, *view], volume_outputs),
            automatic.click(on_automatic, [state, model, z], [state, image]),
            propagate.click(on_propagate, [state, model, z], [state, image], show_progress_on=views),
            save.click(on_save, [state, z], [state, image], show_progress_on=views),
            clear.click(clear_object, [state, z], [state, image], show_progress_on=views),
            train.click(on_train, [state, model, canvas, z], [state, image], show_progress_on=views),
            reset.click(clear_annotations, [state, z], [state, image], show_progress_on=views),
            image.select(on_click, [state, model, z, mode, class_name], [state, image]),
            # The default mode shows the progress forever if the user draws two strokes quickly.
            n_strokes.change(
                on_scribble, [state, model], [state, image], show_progress_on=views, trigger_mode="multiple"
            ),
        ]
        for event in [event.success for event in events]:
            event(show_canvas, [state, z], [state, canvas], show_progress="hidden")

        canvas.input(on_stroke, [state, canvas, n_strokes], [state, n_strokes], show_progress="hidden")
        z.release(on_slice, [state, z, canvas], [state, canvas], show_progress="hidden")
        z.input(render, [state, z], image, show_progress="hidden", trigger_mode="always_last")
        export.click(on_export, state, result)

    return demo


def preload():
    """Load all models and examples at the start. ZeroGPU needs the models on the GPU before the first call."""
    for model_type in seg.MODELS.values():
        seg.load_model(model_type)
    for name in seg.EXAMPLES:
        seg.load_example(name)
    seg.download_tracking_model()


def main():
    if "SPACE_ID" in os.environ:
        preload()
    build_demo().queue(max_size=20).launch(theme=THEME, css=CSS)


if __name__ == "__main__":
    main()
