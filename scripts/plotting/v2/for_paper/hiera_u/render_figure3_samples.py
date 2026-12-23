"""Render the Hiera-U predictions of the automatic qualitative plot of Figure 3 ('predict_figure3_samples.py').

The objects are rendered as 'render_methods.py' of the render folder renders the objects of the other methods of a
volume (same camera, scale and crop), to '<render folder>/methods/<dataset>_<sample>_microsam2_hiera_u.png' (and
.svg). For the volumes in ADDED, which 'render_methods.py' does not know, it also renders the volume, the reference
and the baseline. For the volumes in STANDING it renders the objects of the reference and of all methods as seen in
the block of the volume ('render_figure3_volumes.py': upright, from the same corner), with the camera of the reference
for all of them, to '<...>_<method>_standing.png'. Run it headless on a GPU node:

    python render_figure3_samples.py [<dataset>_<sample> ...]
"""

import sys

import numpy as np
import tifffile

EXPERIMENTS = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments"
RENDERS = f"{EXPERIMENTS}/qualitative_3d/render_tryouts"
PREDICTIONS = f"{EXPERIMENTS}/qualitative_3d/out_hiera_u"
NAME = "microsam2_hiera_u"
# The volumes that 'render_methods.py' does not render: their baseline and their z/xy voxel ratio. They are EM neurite
# volumes, rendered like the ones of 'render_methods.py' (standing objects, the float gap of the EM volumes).
ADDED = {"hemibrain_0": ("segneuron", 1.0)}
EM_FLOAT_GAP = 0.45
# The light microscopy volumes whose objects are seen as their block in the studio (user, 2026-12-19), with their
# baselines. 'render_methods.py' renders them from above; the EM volumes stand in its renders already.
STANDING = {
    "plantseg_ovules_107": ["cellposesam"], "embedseg_organoid_0": ["cellposesam"],
    "embedseg_mouse_skull_1": ["cellposesam"],
}


def main():
    names = sys.argv[1:]
    # 'render_methods.py' reads its folder from the first argument.
    sys.argv = [sys.argv[0], RENDERS]
    sys.path.insert(0, RENDERS)
    import render_methods as methods
    import render_planes3d as planes
    from render_planes3d import render_combined
    from select_tracing import z_scale_of

    for name in names or list(methods.METHODS) + list(ADDED):
        dataset, sample = name.rsplit("_", 1)
        raw = tifffile.imread(f"{methods.OUT}/{dataset}/image_{sample}.tif")
        reference = tifffile.imread(f"{methods.OUT}/{dataset}/labels_{sample}.tif").astype(np.int64)
        window = methods.crop_of(reference) if name in methods.CROPPED else np.s_[:]
        raw, reference = raw[window], reference[window]
        is_standing = name in methods.STANDING_OBJECTS or name in ADDED
        standing = dict(stand=True, corner=methods.CORNER) if is_standing else {}
        z_scale = ADDED[name][1] if name in ADDED else z_scale_of(dataset, reference)
        gap = EM_FLOAT_GAP if name in ADDED else methods.FLOAT_GAPS.get(dataset, methods.FLOAT_GAP)
        kwargs = dict(volume=(raw, reference), float_gap=gap)
        predictions = {NAME: f"{PREDICTIONS}/{dataset}/{NAME}_{sample}.tif"}
        if name in ADDED:
            baseline = ADDED[name][0]
            predictions[baseline] = f"{methods.OUT}/{dataset}/{baseline}_{sample}.tif"
            render_combined(name, z_scale, out=f"{RENDERS}/methods/{name}_volume.png", stand=True, objects=False,
                            corner=methods.CORNER, **kwargs)
            render_combined(name, z_scale, out=f"{RENDERS}/methods/{name}_reference.png", image=False, **kwargs,
                            **standing)
        for method, path in predictions.items():
            prediction = tifffile.imread(path).astype(np.int64)[window]
            render_combined(name, z_scale, labels=prediction, out=f"{RENDERS}/methods/{name}_{method}.png",
                            image=False, **kwargs, **standing)
        if name in STANDING:
            # The camera of the upright view frames the objects that are drawn: the one of the reference is kept for
            # the methods, so that all renders of the volume share their view and scale.
            stand_upright, camera = planes.stand_upright, {}

            def stand(plotter, sides):
                stand_upright(plotter, sides)
                if camera:
                    plotter.camera.position, plotter.camera.focal_point = camera["position"], camera["focal_point"]
                    plotter.camera.parallel_scale = camera["parallel_scale"]
                    plotter.camera.reset_clipping_range()
                else:
                    camera.update(position=plotter.camera.position, focal_point=plotter.camera.focal_point,
                                  parallel_scale=plotter.camera.parallel_scale)

            planes.stand_upright = stand
            upright = dict(stand=True, corner=methods.CORNER, image=False, **kwargs)
            render_combined(name, z_scale, out=f"{RENDERS}/methods/{name}_reference_standing.png", **upright)
            for method in STANDING[name]:
                predictions[method] = f"{methods.OUT}/{dataset}/{method}_{sample}.tif"
            for method, path in predictions.items():
                prediction = tifffile.imread(path).astype(np.int64)[window]
                render_combined(name, z_scale, labels=prediction, **upright,
                                out=f"{RENDERS}/methods/{name}_{method}_standing.png")
            planes.stand_upright = stand_upright
        print("rendered", name, flush=True)


if __name__ == "__main__":
    main()
