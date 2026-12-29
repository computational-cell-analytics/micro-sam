"""The user interface of the micro-sam2 web app."""

import os
import re
import json
import shutil
import tempfile
import threading
import functools

# ZeroGPU needs this import before torch.
import spaces

import numpy as np
import gradio as gr
import imageio.v3 as imageio

import segmentation as seg
from style import CSS, PREVIEW_FOLDER, THEME


SEGMENTATION, TRACKING, CLASSIFICATION = "Segmentation", "Tracking", "Classification"
INTERACTIVE, AUTOMATIC, PIXELS, OBJECTS = "Interactive", "Automatic", "Pixels", "Objects"
TOOLS = {
    SEGMENTATION: [INTERACTIVE, AUTOMATIC], TRACKING: [INTERACTIVE, AUTOMATIC], CLASSIFICATION: [PIXELS, OBJECTS]
}

POSITIVE, NEGATIVE, BOX = "Point: Positive", "Point: Negative", "Box"
SCRIBBLE_POSITIVE, SCRIBBLE_NEGATIVE = "Scribble: Positive", "Scribble: Negative"
CLASSES = {f"Class {i}": i for i in range(1, len(seg.CLASS_COLORS) + 1)}

# The labels of the prompts for the scribbles.
PROMPTS = [POSITIVE, NEGATIVE, SCRIBBLE_POSITIVE, SCRIBBLE_NEGATIVE, BOX]
SCRIBBLE_LABELS = {SCRIBBLE_POSITIVE: 1, SCRIBBLE_NEGATIVE: 0}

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
    (SEGMENTATION, INTERACTIVE): "Mark an object with points, a box or scribbles. "
    "For a volume, press *Segment Object in 3D*. Then press *Save Object*.<br>"
    "To mark many objects at once, select *Batched*. Each point or box is then one object.",
    (SEGMENTATION, AUTOMATIC): "Press *Segment All Objects*.",
    (TRACKING, INTERACTIVE): "Mark an object in the first frame where it is visible, with points, a box or scribbles. "
    "Then press *Track Object* to follow it through all frames, and *Save Track*.<br>"
    "If the object divides, press *Track Object*, go to the last frame before the division and press *Mark Division*.",
    (TRACKING, AUTOMATIC): "Press *Track All Objects*. Each track has its own color, also the daughters of a division.",
    (CLASSIFICATION, PIXELS): "Draw scribbles for at least two classes, in one or more slices. "
    "Then press *Train and Classify*.",
    (CLASSIFICATION, OBJECTS): "Click on objects or draw over them, for at least two classes. Then press "
    "*Train and Classify*. Click on an object again to remove its class.<br>"
    "The examples are already segmented. For your own data, also upload its instance segmentation with the same shape.",
}

NOTEBOOK = "computational-cell-analytics/micro-sam/blob/main/notebooks/web_app.ipynb"
LIMIT_MESSAGE = f"""
<b>Your free GPU time is used up.</b><br>
Try again {{}}, or log in to Hugging Face for more time. You can also continue for free on
<a href="https://colab.research.google.com/github/{NOTEBOOK}" target="_blank">Colab</a> or
<a href="https://www.kaggle.com/kernels/welcome?src=https://github.com/{NOTEBOOK}" target="_blank">Kaggle</a>, or
<a href="https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#installation" target="_blank">install
μSAM</a> on your computer.
"""

# The data that the user can upload for each tool.
SIZE = f"{seg.MAX_SHAPE[1]} x {seg.MAX_SHAPE[2]} pixels"
CAPTIONS = {
    SEGMENTATION: "A tif file with the axes (Y, X) or (Z, Y, X) and one channel. "
    f"Up to {seg.MAX_SHAPE[0]} slices of {SIZE}.",
    TRACKING: f"A tif file with the axes (Time, Y, X) and one channel. Up to {seg.MAX_SHAPE[0]} frames of {SIZE}.",
    CLASSIFICATION: "A tif file with the axes (Y, X) or (Z, Y, X) and one channel. "
    f"Up to {seg.MAX_SHAPE[0]} slices of {SIZE}.",
}


# Each mode has its own values for these entries of the state.
RESULT_KEYS = (
    "segmentation", "lineage", "daughters", "object_classes", "object_features", "object_prediction", "objects",
    "prompts", "boxes", "is_propagated", "is_batched", "slice_masks"
)


def get_duration(volume, *args):
    """Get the GPU time to reserve in seconds. A short time saves quota and waiting time."""
    return 20 + len(volume) // 2


def get_tracking_duration(timeseries, *args):
    return 40 + len(timeseries)


def get_embedding_duration(volume, *args):
    return 10 + len(volume) // 4


def get_object_duration(volume, model_type, embedding_path, objects, *args):
    return min(120, 10 + len(volume) * len(objects) // 2)


def stop_with_warning(message, **kwargs):
    """Stop the current step and show a warning instead of an error."""
    gr.Warning(message, **kwargs)
    raise gr.Error(visible=False, print_exception=False)


def get_waiting_time(message):
    """Get the time until the user can use ZeroGPU again. It only gives a time if the GPU time is used up."""
    match = re.search(r"Try again in (?:(\d+) days?, )?(\d+):(\d+)", message)
    if match is None:
        return "tomorrow"
    days, hours, minutes = [int(value or 0) for value in match.groups()]
    hours, minutes = divmod(60 * (24 * days + hours) + minutes + 1, 60)
    return f"in {hours} h {minutes} min" if hours else f"in {minutes} min"


def use_gpu(duration):
    """Run a function with ZeroGPU. This tells users how to continue if they have no free GPU time anymore."""
    def decorator(function):
        gpu_function = spaces.GPU(duration=duration)(function)

        @functools.wraps(function)
        def wrapper(*args):
            try:
                return gpu_function(*args)
            except Exception as error:
                message = str(error)
                if "You have exceeded your" not in message and "has reached its GPU limit" not in message:
                    raise
            # The message stays until the user closes it.
            stop_with_warning(LIMIT_MESSAGE.format(get_waiting_time(message)), duration=None)
        return wrapper
    return decorator


@use_gpu(duration=get_duration)
def run_automatic(volume, model_type, embedding_path):
    return seg.segment_automatic(volume, model_type, embedding_path)


@use_gpu(duration=get_tracking_duration)
def run_tracking(timeseries, model_type):
    return seg.track_automatic(timeseries, model_type)


@use_gpu(duration=get_embedding_duration)
def run_embeddings(volume, model_type, embedding_path):
    return seg.compute_embeddings(volume, model_type, embedding_path)


@use_gpu(duration=get_object_duration)
def run_objects(volume, model_type, embedding_path, objects, is_tracking):
    return seg.segment_objects(volume, model_type, embedding_path, objects, is_tracking)


def needs_data(function):
    """Run the steps of a user one after the other, so that each step uses the result of the previous one.

    This also tells the user what to do if the data is gone, for example after a restart of the demo.
    """
    @functools.wraps(function)
    def wrapper(state, *args):
        if state is None:
            raise gr.Error("The demo was restarted, so your data is gone. Reload the page to start again.")
        with state["lock"]:
            return function(state, *args)
    return wrapper


def delete_state(state):
    if state is not None:
        shutil.rmtree(state["folder"], ignore_errors=True)


def get_embedding_path(state, model_type):
    return os.path.join(state["folder"], f"{model_type}.zarr")


def prepare(state, model_type):
    """Compute the embeddings once per data and model. The number of GPU calls per day is limited on ZeroGPU."""
    path = get_embedding_path(state, model_type)
    if model_type not in state["prepared"]:
        run_embeddings(state["volume"], model_type, path)
        state["prepared"].add(model_type)
    return state["volume"], model_type, path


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
    boxes = [box for box_z, box in state["boxes"] if box_z == z]
    return seg.render_slice(state["display"], z, state["segmentation"], state["objects"], state["prompts"], boxes)


def set_segmentation(state, segmentation, lineage=None):
    """Set a new segmentation. The classes of the previous objects are not valid for it.

    The lineage maps each track to its daughters. Without a lineage, no object has daughters.
    """
    if lineage is None:
        lineage = {int(object_id): [] for object_id in np.unique(segmentation) if object_id > 0}
        # The mother and the first frame before each daughter that the user has to track next.
        state["daughters"] = []
    state.update(
        segmentation=segmentation, lineage=lineage, object_classes={}, object_features={}, object_prediction=None
    )


def reset_prompts(state):
    state.update(objects=None, prompts=[], boxes=[], is_propagated=False, slice_masks={})


def clear_object(state, z):
    if state is not None:
        reset_prompts(state)
    return state, render(state, z)


def reset_result(state):
    set_segmentation(state, np.zeros(state["volume"].shape, dtype="uint32"))
    reset_prompts(state)
    state["is_batched"] = False


def switch_view(state, view):
    """Keep the result of the current mode and show the result of the new one.

    New objects from the segmentation tool are also used for the object classification.
    """
    previous, results, segmentation = state["view"], state["results"], state["segmentation"]
    results[previous[1]] = {key: state[key] for key in RESULT_KEYS}
    is_new = previous[0] == SEGMENTATION and segmentation.any() and segmentation is not state["classified"]
    state["view"] = view
    reset_result(state)
    if view[0] == CLASSIFICATION and is_new:
        set_segmentation(state, segmentation)
        state["classified"] = segmentation
        results[OBJECTS] = {key: state[key] for key in RESULT_KEYS}
        reset_result(state)
    state.update(results.get(view[1], {}))
    add_example_segmentation(state)


def add_example_segmentation(state):
    """Add the segmentation of the example, so that the user can directly classify the objects."""
    if state["view"][1] == OBJECTS and state["example"] is not None and not state["segmentation"].any():
        set_segmentation(state, seg.load_example_segmentation(state["example"]))


def set_volume(state, volume, view, example=None, full_shape=None):
    delete_state(state)
    state = {
        "view": view, "example": example, "volume": volume, "full_shape": full_shape or volume.shape,
        "display": seg.to_display(volume),
        "folder": tempfile.mkdtemp(prefix="micro_sam_demo_"), "annotations": np.zeros(volume.shape, dtype="uint8"),
        "strokes": [], "pixel_prediction": None, "grid_shapes": {}, "prepared": set(), "lock": threading.Lock(),
        "results": {}, "classified": None,
    }
    reset_result(state)
    add_example_segmentation(state)
    # An object is tracked forward in time, so the timeseries starts at the first frame.
    z = 0 if view[0] == TRACKING else len(volume) // 2
    _, image = clear_object(state, z)
    # An image has only one slice, so it needs no slider.
    slider = gr.Slider(maximum=max(1, len(volume) - 1), value=z, visible=len(volume) > 1)
    return state, slider, image, gr.File(value=None, visible=False)


def on_tool(tool):
    """Show the choices for the tool. The workspace opens after the second choice."""
    return gr.Radio(choices=TOOLS[tool], value=None, visible=True), gr.Column(visible=False)


def get_examples(tool):
    """Get the names of the examples for the tool, as pairs of the label and the value."""
    if tool == TRACKING:
        return [(name, name) for name in seg.TIMESERIES]
    return [(f"2D: {name}", name) for name in seg.IMAGES] + [(f"3D: {name}", name) for name in seg.VOLUMES]


def on_subtool(state, tool, subtool, z):
    """Open the workspace. It keeps the data if the tool supports it. Otherwise it loads the first example."""
    examples = get_examples(tool)
    if state is None or (state["view"][0] == TRACKING) != (tool == TRACKING):
        name = examples[0][1]
        return *on_example(state, name, tool, subtool), gr.Radio(choices=examples, value=name)
    # A step of the previous mode finishes first, so that its result does not end up in the new mode.
    with state["lock"]:
        switch_view(state, (tool, subtool))
    data = state, gr.skip(), render(state, z), gr.File(value=None, visible=False), gr.skip()
    return *data, gr.Radio(choices=examples, value=state["example"])


def get_brush(subtool, mode, class_name):
    """Get the element that tells 'scribble.js' how to draw. Without a color, a click is a click."""
    color, target, shape = None, "", "line"
    if subtool in (PIXELS, OBJECTS):
        color = seg.CLASS_COLORS[CLASSES[class_name] - 1]
        target = "class-stroke" if subtool == PIXELS else "object-stroke"
    elif subtool == INTERACTIVE and mode in SCRIBBLE_LABELS:
        color, target = seg.PROMPT_COLORS[SCRIBBLE_LABELS[mode]], "prompt-stroke"
    elif subtool == INTERACTIVE and mode == BOX:
        color, target, shape = seg.PROMPT_COLORS[1], "prompt-stroke", "box"
    color = "" if color is None else f"rgb{color}"
    return f'<div data-color="{color}" data-target="{target}" data-shape="{shape}"></div>'


def get_delete_layout(is_deleting, tool, subtool, mode, class_name):
    """Update the button to delete objects. The next click deletes an object, so there is no brush."""
    name = "Track" if tool == TRACKING else "Object"
    button = gr.Button(f"Click on the {name} to Delete" if is_deleting else f"Delete {name}")
    return button, "" if is_deleting else get_brush(subtool, mode, class_name)


def get_mode(is_batched, mode):
    """Get a valid prompt. A scribble has many points, so it is not available in the batched mode."""
    return POSITIVE if is_batched and mode in SCRIBBLE_LABELS else mode


def get_batched_layout(is_batched, mode, is_tracking=False):
    """Update the prompts and the buttons for the batched mode."""
    choices = [name for name in PROMPTS if not is_batched or name not in SCRIBBLE_LABELS]
    name = "Track" if is_tracking else "Objects" if is_batched else "Object"
    return (
        gr.Radio(choices=choices, value=mode),
        gr.Button("Track Object" if is_tracking else f"Segment {name} in 3D"),
        gr.Button(f"Save {name}"),
    )


def on_batched(state, z, is_batched, mode):
    """Change the mode for the next prompts. The prompts of the previous mode have another meaning, so they go away."""
    if state["prompts"] or state["boxes"]:
        gr.Info("The prompts were cleared. The saved objects are still there.")
    state["is_batched"], mode = is_batched, get_mode(is_batched, mode)
    layout = get_batched_layout(is_batched, mode)
    return *clear_object(state, z), *layout, get_brush(INTERACTIVE, mode, None), False


def get_layout(tool, subtool, is_batched, mode, class_name):
    is_tracking, is_pixels, is_objects = tool == TRACKING, subtool == PIXELS, subtool == OBJECTS
    is_batched = is_batched and tool == SEGMENTATION
    mode = get_mode(is_batched, mode)
    data_name = "Timeseries" if is_tracking else "Image or Volume"
    return (
        gr.Column(visible=True),
        HINTS[(tool, subtool)],
        CAPTIONS[tool],
        gr.UploadButton(label=f"Upload Your {data_name}"),
        gr.Button("Track All Objects" if is_tracking else "Segment All Objects", visible=subtool == AUTOMATIC),
        gr.UploadButton(visible=is_objects),
        gr.Column(visible=subtool == INTERACTIVE),
        gr.Checkbox(visible=tool == SEGMENTATION),
        *get_batched_layout(is_batched, mode, is_tracking),
        gr.Button(visible=is_tracking),
        gr.Button("Delete Track" if is_tracking else "Delete Object"),
        False,
        gr.Column(visible=tool == CLASSIFICATION),
        gr.Radio(label="Draw Scribbles For" if is_pixels else "Mark Objects As"),
        gr.Button(visible=is_pixels),
        gr.Slider(label="Frame" if is_tracking else "Slice"),
        get_brush(subtool, mode, class_name),
    )


def on_add_class(n_classes):
    """Add a class and select it."""
    n_classes = min(n_classes + 1, len(CLASSES))
    names = list(CLASSES)[:n_classes]
    return n_classes, gr.Radio(choices=names, value=names[-1]), gr.Button(interactive=n_classes < len(CLASSES))


def on_example(state, name, tool, subtool):
    volume, model_type = seg.load_example(name)
    model = next(label for label, value in seg.MODELS.items() if value == model_type)
    return *set_volume(state, volume, (tool, subtool), name), model


def on_upload(state, path, tool, subtool):
    try:
        volume, full_shape = seg.load_volume(path, allow_image=tool != TRACKING)
    except Exception as e:
        raise gr.Error(f"Could not load the data: {e}")
    if volume.shape != full_shape:
        gr.Info(f"The demo uses the central part {volume.shape} of your data with the shape {full_shape}.")
    return *set_volume(state, volume, (tool, subtool), full_shape=full_shape), None


@needs_data
def on_upload_segmentation(state, path, z):
    try:
        segmentation = seg.load_segmentation(path, state["full_shape"])
    except Exception as e:
        raise gr.Error(f"Could not load the segmentation: {e}")
    set_segmentation(state, segmentation)
    gr.Info(f"Loaded {segmentation.max()} objects.")
    return clear_object(state, z)


@needs_data
def on_automatic(state, model, z):
    model_type = seg.MODELS[model]
    if state["view"][0] == TRACKING:
        tracks, lineages = run_tracking(state["volume"], model_type)
        lineage = {int(k): [int(i) for i in v] for lineage in lineages for k, v in lineage.items()}
        state["daughters"] = []
        set_segmentation(state, tracks, lineage)
    else:
        set_segmentation(state, run_automatic(state["volume"], model_type, get_embedding_path(state, model_type)))
        if len(state["volume"]) > 1:
            state["prepared"].add(model_type)
    name = "tracks" if state["view"][0] == TRACKING else "objects"
    gr.Info(f"Found {len(np.unique(state['segmentation'])) - 1} {name}.")
    return clear_object(state, z)


@needs_data
def on_click(state, model, z, mode, is_batched, is_deleting, click):
    z, (x, y), (tool, subtool) = int(z), json.loads(click)["points"][0], state["view"]
    state["is_batched"] = is_batched and tool == SEGMENTATION
    object_id = int(state["segmentation"][z, y, x])
    if subtool == INTERACTIVE and is_deleting:
        if object_id == 0:
            gr.Info("There is no saved object here.")
            return state, render(state, z), True
        delete_object(state, object_id)
    elif subtool == INTERACTIVE and mode in (POSITIVE, NEGATIVE):
        add_prompts(state, model, z, [(z, y, x, int(mode == POSITIVE))])
    return state, render(state, z), False


@needs_data
def on_object_stroke(state, z, class_name, stroke):
    """Set the class of all objects under the stroke. A click on an object with the same class removes the class."""
    z, points, class_id, classes = int(z), json.loads(stroke)["points"], CLASSES[class_name], state["object_classes"]
    object_ids = seg.get_stroke_objects(state["segmentation"][z], points)
    if not object_ids:
        gr.Info("There is no object here. Upload your segmentation first if there are no objects at all.")
    # The mouse can move a little during a click.
    is_click = np.ptp(points, axis=0).max() <= 3
    if is_click and len(object_ids) == 1 and classes.get(object_ids[0]) == class_id:
        del classes[object_ids[0]]
    else:
        classes.update(dict.fromkeys(object_ids, class_id))
    return state, render(state, z)


def get_objects(state, prompts, boxes):
    """Get the prompts and the boxes of each object."""
    if state["is_batched"]:
        return seg.split_objects(prompts, boxes, state["volume"].shape[1:])
    return [(prompts, dict(boxes))]


def segment_slice(state, model_type, z, objects):
    """Segment the objects in one slice. Only the objects with new prompts are computed. Returns the labels or None."""
    args, labels = prepare(state, model_type), None
    previous, state["slice_masks"] = state["slice_masks"], {}
    for object_id, (prompts, boxes) in enumerate(objects, 1):
        key = (model_type, z, tuple(prompts), tuple(boxes.items()))
        mask = previous[key] if key in previous else seg.segment_slice(*args, z, prompts, boxes)
        state["slice_masks"][key] = mask
        if mask is not None:
            labels = np.zeros(mask.shape, dtype="uint32") if labels is None else labels
            labels[mask] = object_id
    return labels


def has_object(state, z=None):
    """Check if there is a positive prompt or a box, in one slice or in all of them."""
    slices = {prompt[0] for prompt in state["prompts"] if prompt[-1] == 1} | {box[0] for box in state["boxes"]}
    return bool(slices) if z is None else z in slices


def add_prompts(state, model, z, new_prompts=(), box=None):
    """Add prompts and segment the current objects in the slice.

    An object has one box per slice, so a new box replaces it. In the batched mode, a new box is a new object.
    """
    # A negative prompt corrects an object. In the batched mode, this is an object in the same slice.
    is_negative = box is None and all(prompt[-1] == 0 for prompt in new_prompts)
    if is_negative and not has_object(state, z if state["is_batched"] else None):
        stop_with_warning("Start with a positive point, a positive scribble or a box.")
    prompts, boxes = [*state["prompts"], *new_prompts], list(state["boxes"])
    if box is not None:
        boxes = [*(boxes if state["is_batched"] else [other for other in boxes if other[0] != z]), (z, box)]
    labels = segment_slice(state, seg.MODELS[model], z, get_objects(state, prompts, boxes))
    state.update(prompts=prompts, boxes=boxes, is_propagated=False)
    if labels is None:
        gr.Info("There are only negative prompts here. They apply when you segment or track the full object.")
        return
    if state["objects"] is None:
        state["objects"] = np.zeros(state["volume"].shape, dtype="uint32")
        if state["view"][0] == TRACKING:
            gr.Info("This is a preview of one frame. Press 'Track Object' to follow the object through all frames.")
        elif len(state["volume"]) > 1:
            name = "Objects" if state["is_batched"] else "Object"
            gr.Info(f"This is a preview of one slice. Press 'Segment {name} in 3D' for all slices.")
    state["objects"][z] = labels


@needs_data
def on_prompt_stroke(state, model, z, mode, is_batched, stroke):
    """Add a box or the points of a scribble."""
    z, points = int(z), json.loads(stroke)["points"]
    state["is_batched"] = is_batched and state["view"][0] == SEGMENTATION
    if mode == BOX:
        (x0, y0), (x1, y1) = np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()
        # The mouse can move a little during a click.
        if min(y1 - y0, x1 - x0) < 3:
            gr.Info("Drag the mouse over the object to draw a box.")
        else:
            add_prompts(state, model, z, box=(y0, x0, y1, x1))
        return state, render(state, z)
    add_prompts(state, model, z, seg.stroke_to_prompts(points, z, state["volume"].shape[1:], SCRIBBLE_LABELS[mode]))
    return state, render(state, z)


@needs_data
def on_class_stroke(state, z, class_name, stroke):
    z, points, class_id = int(z), json.loads(stroke)["points"], CLASSES[class_name]
    state["strokes"].append((z, points, class_id))
    seg.annotate_stroke(state["annotations"][z], points, class_id)
    return state, render(state, z)


@needs_data
def on_undo(state, z):
    """Remove the last scribble for the pixel classification and go to its slice."""
    if not state["strokes"]:
        raise gr.Error("There are no scribbles.")
    z, _, _ = state["strokes"].pop()
    state["annotations"][z] = 0
    for stroke_z, points, class_id in state["strokes"]:
        if stroke_z == z:
            seg.annotate_stroke(state["annotations"][z], points, class_id)
    return state, render(state, z), z


def check_prompts(state):
    if not has_object(state):
        raise gr.Error("Mark an object first, with a point, a box or a scribble.")


@needs_data
def on_propagate(state, model, z):
    """Follow the current objects through all slices or frames, starting from their prompts."""
    check_prompts(state)
    model_type = seg.MODELS[model]
    state["objects"] = run_objects(
        state["volume"], model_type, get_embedding_path(state, model_type),
        get_objects(state, state["prompts"], state["boxes"]), state["view"][0] == TRACKING
    )
    state["is_propagated"] = True
    return state, render(state, z)


def save_object(state, last_frame=None):
    """Save the current objects. If a daughter is expected, the object becomes this daughter. Returns the last id."""
    check_prompts(state)
    # The mask of an image is already complete.
    if len(state["volume"]) > 1 and not state["is_propagated"]:
        name = "Segment Objects in 3D" if state["is_batched"] else "Segment Object in 3D"
        raise gr.Error(f"Press '{'Track Object' if state['view'][0] == TRACKING else name}' first.")
    objects, daughters = state["objects"].copy(), state["daughters"]
    if daughters:
        # A daughter starts in the frame after the division.
        objects[:daughters[-1][1] + 1] = 0
    if last_frame is not None:
        if not objects[last_frame].any():
            raise gr.Error("The object is not visible in this frame. Go to the last frame before it divides.")
        objects[last_frame + 1:] = 0
    # Saved objects are not overwritten.
    segmentation = state["segmentation"].copy()
    objects[segmentation > 0] = 0
    if not objects.any():
        raise gr.Error("There is nothing to save. Other objects cover this one, or a daughter ends too early.")
    lineage = dict(state["lineage"])
    for label in np.unique(objects[objects > 0]):
        object_id = int(segmentation.max()) + 1
        segmentation[objects == label] = object_id
        lineage[object_id] = []
    if daughters:
        mother = daughters.pop()[0]
        lineage[mother] = [*lineage[mother], object_id]
    set_segmentation(state, segmentation, lineage)
    return object_id


def show_next_object(state, z):
    """Remove the prompts of the saved object. If a daughter is expected, then go to its first frame."""
    z = state["daughters"][-1][1] + 1 if state["daughters"] else int(z)
    return *clear_object(state, z), z


@needs_data
def on_save(state, z):
    save_object(state)
    return show_next_object(state, z)


@needs_data
def on_divide(state, z):
    """End the current track in this frame and expect its two daughters."""
    z = int(z)
    if z == len(state["volume"]) - 1:
        raise gr.Error("This is the last frame. Go to the last frame before the object divides.")
    mother = save_object(state, last_frame=z)
    state["daughters"] += [(mother, z)] * 2
    return show_next_object(state, z)


@needs_data
def on_skip(state, z):
    """Do not expect the next daughter anymore."""
    if state["daughters"]:
        state["daughters"].pop()
    return show_next_object(state, z)


def delete_object(state, object_id):
    """Delete a saved object and its links to the mother and the daughters."""
    segmentation = np.where(state["segmentation"] == object_id, 0, state["segmentation"])
    lineage = {
        track_id: [daughter for daughter in daughters if daughter != object_id]
        for track_id, daughters in state["lineage"].items() if track_id != object_id
    }
    state["daughters"] = [daughter for daughter in state["daughters"] if daughter[0] != object_id]
    set_segmentation(state, segmentation, lineage)


def get_status(state):
    """Tell the user which daughter to track next, and show the button for the full object if there are more slices."""
    propagate = gr.Button(visible=state is None or len(state["volume"]) > 1)
    if state is None or not state["daughters"]:
        return gr.Markdown(visible=False), gr.Button(visible=False), propagate
    mother, frame = state["daughters"][-1]
    number = len(state["lineage"][mother]) + 1
    text = f"Track {mother} divides after frame {frame}. Now mark **daughter {number}**, "
    text += "press *Track Object* and then *Save Track*."
    return gr.Markdown(text, visible=True), gr.Button(visible=True), propagate


def get_lineages(lineage):
    """Get one dictionary per lineage. It maps each track to its daughters, as in `automatic_tracking`."""
    all_daughters = {daughter for daughters in lineage.values() for daughter in daughters}
    lineages = []
    for root in lineage:
        if root in all_daughters:
            continue
        tracks, this_lineage = [root], {}
        while tracks:
            track_id = tracks.pop(0)
            this_lineage[track_id] = lineage[track_id]
            tracks.extend(lineage[track_id])
        lineages.append(this_lineage)
    return lineages


@needs_data
def on_train(state, model, z):
    model_type = seg.MODELS[model]
    if state["view"][1] == PIXELS:
        if not has_two_classes(state["annotations"][state["annotations"] > 0]):
            return state, render(state, z)
        feature_path = os.path.join(state["folder"], f"{model_type}.npy")
        if model_type not in state["grid_shapes"]:
            state["grid_shapes"][model_type] = seg.get_pixel_features(
                *prepare(state, model_type), feature_path
            )
        state["pixel_prediction"] = seg.classify_pixels(
            feature_path, state["grid_shapes"][model_type], state["annotations"]
        )
    else:
        if not has_two_classes(list(state["object_classes"].values())):
            return state, render(state, z)
        if model_type not in state["object_features"]:
            state["object_features"][model_type] = seg.get_object_features(
                *prepare(state, model_type), state["segmentation"]
            )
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
        state.update(strokes=[], pixel_prediction=None)
    else:
        state.update(object_classes={}, object_prediction=None)
    return state, render(state, z)


@needs_data
def on_export(state):
    tool, subtool = state["view"]
    name = {PIXELS: "pixel_prediction", OBJECTS: "object_prediction"}.get(subtool, "segmentation")
    result = state[name]
    if result is None or not result.any():
        raise gr.Error("There is no result yet." + (" Save an object first." if subtool == INTERACTIVE else ""))
    result = result[0] if len(result) == 1 else result
    paths = [os.path.join(state["folder"], "tracks.tif" if tool == TRACKING else f"{name}.tif")]
    # Otherwise three or four slices are stored as one RGB image.
    imageio.imwrite(paths[0], result, compression="zlib", photometric="minisblack", planarconfig=None)
    if tool == TRACKING:
        paths.append(os.path.join(state["folder"], "lineages.json"))
        with open(paths[1], "w") as f:
            json.dump(get_lineages(state["lineage"]), f)
    return gr.File(value=paths, visible=True)


def build_demo():
    with gr.Blocks(title="Segment Anything for Microscopy 2") as demo:
        state, n_classes, is_deleting = gr.State(delete_callback=delete_state), gr.State(3), gr.State(False)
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
                    upload_segmentation = gr.UploadButton(
                        "Upload Your Segmentation", file_types=[".tif", ".tiff"], size="md", visible=False
                    )
                    caption = gr.Markdown(elem_id="caption")
                    model = gr.Dropdown(list(seg.MODELS), value=list(seg.MODELS)[0], label="Model")
                    automatic = gr.Button("Segment All Objects", variant="primary")

                    with gr.Column() as prompt_group:
                        batched = gr.Checkbox(label="Batched: Each Point or Box Is One Object", elem_id="batched")
                        mode = gr.Radio(
                            PROMPTS, value=POSITIVE, label="Prompt", elem_id="prompts"
                        )
                        status = gr.Markdown(visible=False, elem_id="status")
                        propagate = gr.Button("Segment Object in 3D", variant="primary")
                        divide = gr.Button("Mark Division", visible=False)
                        skip = gr.Button("Skip This Daughter", visible=False)
                        with gr.Row():
                            save = gr.Button("Save Object")
                            clear = gr.Button("Clear Prompts")
                        delete = gr.Button("Delete Object")

                    with gr.Column() as class_group:
                        class_name = gr.Radio(
                            list(CLASSES)[:n_classes.value], value=list(CLASSES)[0], label="Class", elem_id="classes"
                        )
                        add_class = gr.Button("Add Class", size="sm")
                        train = gr.Button("Train and Classify", variant="primary")
                        with gr.Row():
                            undo = gr.Button("Undo Scribble")
                            reset = gr.Button("Clear Annotations")

                    export = gr.Button("Export Result")
                    result = gr.File(show_label=False, interactive=False, visible=False)

                with gr.Column(scale=2):
                    # Gradio checks the value against this maximum if the demo was restarted.
                    z = gr.Slider(0, seg.MAX_SHAPE[0] - 1, value=0, step=1, label="Slice")
                    image = gr.Image(
                        show_label=False, type="numpy", interactive=False, buttons=["fullscreen"], height=700,
                        elem_id="image"
                    )
                    # 'scribble.js' draws on the image and writes the clicks and strokes to these text boxes.
                    brush = gr.HTML(elem_id="brush", elem_classes="internal")
                    click = gr.Textbox(elem_id="click", elem_classes="internal")
                    prompt_stroke = gr.Textbox(elem_id="prompt-stroke", elem_classes="internal")
                    class_stroke = gr.Textbox(elem_id="class-stroke", elem_classes="internal")
                    object_stroke = gr.Textbox(elem_id="object-stroke", elem_classes="internal")

        layout = [
            workspace, hint, caption, upload, automatic, upload_segmentation, prompt_group, batched, mode, propagate,
            save, divide, delete, is_deleting, class_group, class_name, undo, z, brush
        ]
        view, result_outputs = [tool, subtool], [state, image]
        volume_outputs, brush_inputs = [state, z, image, result], [subtool, mode, class_name]

        tool.input(on_tool, tool, [subtool, workspace], show_progress="hidden")
        opened = subtool.input(on_subtool, [state, *view, z], [*volume_outputs, model, example])
        opened.success(get_layout, [*view, batched, mode, class_name], layout, show_progress="hidden")
        selected = example.input(on_example, [state, example, *view], [*volume_outputs, model])
        uploaded = upload.upload(on_upload, [state, upload, *view], [*volume_outputs, example])
        upload_segmentation.upload(on_upload_segmentation, [state, upload_segmentation, z], result_outputs)
        z.input(render, [state, z], image, show_progress="hidden", trigger_mode="always_last")

        gr.on([mode.input, class_name.input], get_brush, brush_inputs, brush, show_progress="hidden")
        add_class.click(on_add_class, n_classes, [n_classes, class_name, add_class], show_progress="hidden").success(
            get_brush, brush_inputs, brush, show_progress="hidden"
        )
        clicked = click.change(
            on_click, [state, model, z, mode, batched, is_deleting, click], [*result_outputs, is_deleting],
            trigger_mode="once"
        )
        batched.input(
            on_batched, [state, z, batched, mode], [*result_outputs, mode, propagate, save, brush, is_deleting],
            show_progress="hidden"
        )
        delete.click(lambda value: not value, is_deleting, is_deleting, show_progress="hidden")
        mode.input(lambda: False, None, is_deleting, show_progress="hidden")
        is_deleting.change(
            get_delete_layout, [is_deleting, tool, *brush_inputs], [delete, brush], show_progress="hidden"
        )
        # The user can draw several strokes quickly, so none of them is skipped.
        prompt_stroke.change(
            on_prompt_stroke, [state, model, z, mode, batched, prompt_stroke], result_outputs,
            trigger_mode="multiple"
        ).failure(None, js="() => window.clearStroke()")
        class_stroke.change(
            on_class_stroke, [state, z, class_name, class_stroke], result_outputs, trigger_mode="multiple",
            show_progress="hidden"
        )
        object_stroke.change(
            on_object_stroke, [state, z, class_name, object_stroke], result_outputs, trigger_mode="multiple",
            show_progress="hidden"
        )
        undo.click(on_undo, [state, z], [*result_outputs, z], show_progress="hidden")

        segmented = automatic.click(on_automatic, [state, model, z], result_outputs)
        propagate.click(on_propagate, [state, model, z], result_outputs)
        saved = save.click(on_save, [state, z], [*result_outputs, z])
        divided = divide.click(on_divide, [state, z], [*result_outputs, z])
        skipped = skip.click(on_skip, [state, z], [*result_outputs, z], show_progress="hidden")
        for event in (opened, selected, uploaded, clicked, segmented, saved, divided, skipped):
            event.success(get_status, state, [status, skip, propagate], show_progress="hidden")
        clear.click(clear_object, [state, z], result_outputs)
        train.click(on_train, [state, model, z], result_outputs)
        reset.click(clear_annotations, [state, z], result_outputs)
        export.click(on_export, state, result)

    return demo


def preload():
    """Load all models and examples at the start. ZeroGPU needs the models on the GPU before the first call."""
    for model_type in seg.MODELS.values():
        seg.load_model(model_type)
        seg.load_cpu_predictor(model_type)
    for name in seg.EXAMPLES:
        seg.load_example(name)
        if name not in seg.TIMESERIES:
            seg.load_example_segmentation(name)
    seg.download_tracking_model()


def main():
    if "SPACE_ID" in os.environ:
        preload()
    head = ""
    for name in ("scribble.js", "hippo.js"):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)) as f:
            head += f"<script>{f.read()}</script>"
    build_demo().queue(max_size=20).launch(
        theme=THEME, css=CSS, head=head, allowed_paths=[PREVIEW_FOLDER]
    )


if __name__ == "__main__":
    main()
