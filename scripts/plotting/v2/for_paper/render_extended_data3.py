"""Make the table and the renders of the nuclei of the expanded Platynereis for Extended Data Figure 3.

The nuclei are the segmentation at half resolution ('nuclei_s1.ome.tif'), as in the drawing by Mostafa that the figure
follows. Each nucleus becomes a smooth mesh. A small renderer, which needs neither a GPU nor a display, draws them:
- the meshes are rasterized with a perspective camera, and the walls and the floor of the box are planes behind them.
- the light comes from many directions. For each of them, a depth map in the direction of the light tells which points
  are lit. Together they make the soft shadows and the dark gaps between the nuclei.

The cameras, the cuts and the light were fitted to the drawing, so that the renders show the same view. The colors of
the nuclei in panels a to d are in the table of the nuclei. They were read from the drawing, for the nuclei it shows.

Usage:

    python render_extended_data3.py  # all panels
    python render_extended_data3.py --panels b c --scale 1  # some panels, in the size of the drawing
"""

import os
import json
import argparse
from multiprocessing import get_context

import numba
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes

ROOT = os.path.dirname(os.path.abspath(__file__))
SEGMENTATION = (
    "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/expanded_platynereis_export/"
    "nuclei_s1.ome.tif"
)
RESULTS = os.path.join(ROOT, "hiera_u", "user_study", "platynereis-exm")
NUCLEI_CSV, LIGHTS_CSV = os.path.join(RESULTS, "nuclei.csv"), os.path.join(RESULTS, "lights.csv")
RENDERS = os.path.join(ROOT, "figures", "extendeddata3", "renders")
VIEWS_JSON = os.path.join(RENDERS, "views.json")

# The voxel size of the drawing in µm, after the division by the expansion factor of 10. The metadata of the data has
# 0.2509 x 0.2511 x 0.2511 µm. The volumes and distances of the drawing match the data only with this value.
VOXEL_SIZE = 0.2525
# The voxel size of the renders, for which the cameras were fitted, and the center of the specimen (z, y, x) in µm.
RENDER_VOXEL_SIZE = np.array([1.2547455288575367, 1.2556441203208422, 1.2556441203208422]) * 2 / 10
CENTER = np.array([113.9, 60.9, 154.1])
# The smoothing of the nuclei for the renders, in voxels.
SMOOTHING = 1.5

# The views in the pixels of the drawing. The camera: azimuth, elevation and roll in degrees, the center of the image,
# the pixels per µm at the target and 1000 / distance to the target. The cut: the range of the centers of the nuclei.
VIEWS = {
    "a": dict(size=(925, 1388), camera=(241.00, 20.55, 0.06905, 461.47, 694.40, 3.86, 1.533),
              target=(-0.221, 2.737, -10.12), cut={}),
    "b": dict(size=(490, 1391), camera=(209.06, 13.74, -0.06162, 232.43, 752.11, 4.792, 1.869),
              target=(0, 0, 0), cut=dict(depth=(-5.6, 5.42))),
    "c": dict(size=(533, 704), camera=(209.43, 9.193, 0.2615, 267.62, 353.73, 7.351, 3.823),
              target=(-1.956, 2.323, 99.13), cut=dict(depth=(-10.1, 9.9), up=(59.8, 999), lateral=(-999, 36.9))),
    "d": dict(size=(533, 614), camera=(210.48, 10.06, 0.08916, 268.34, 308.03, 8.448, 5.668),
              target=(11.6, -0.3308, -79.72), cut=dict(depth=(-12, 11.8), up=(-118.9, -48), lateral=(-25.5, 999))),
    "e": dict(size=(737, 1127), camera=(240.97, 20.59, 0.03987, 367.47, 563.34, 3.106, 1.539),
              target=(0.5259, 2.056, -12.32), cut={}),
}
# The box: the position of the back corner (lateral, depth), of the front corner, and of the top and the floor.
BOX = dict(back=(-63.43, 87.28), front=(60.81, -86.17), top=153.32, floor=-147.20)
FLOOR_THICKNESS = 3.0
LEFT_WALL, RIGHT_WALL, FLOOR = -1, -2, -3
# The two visible sides of the floor, with their gray values.
FLOOR_SIDES = {-4: 0.933, -5: 0.812}
# The section of panel b in panel a (lateral, depth, up), and the outlines of the blocks in the pixels of panel b.
SECTION = ((-54.6, 54.4), (-5.6, 5.4), (-146.6, 146.4))
ANTERIOR = ((83, 37), (453, 46), (444, 454), (88, 479))
POSTERIOR = ((51, 1007), (320, 958), (317, 1232), (56, 1296))
# How much of the main light, of the light from all around and of the constant light the nuclei and the walls get. The
# walls take on some of the colors of the nuclei, so they have one row per color channel.
NUCLEUS_LIGHT = (1.388, 2.040, 0.192)
WALL_LIGHT = {
    "a": ((1.001, 0.975, 0.152), (1.018, 1.028, 0.123), (0.997, 1.018, 0.136)),
    "e": ((1.035, 1.040, 0.089), (1.007, 0.969, 0.133), (0.943, 0.839, 0.220)),
}
# The gloss of the nuclei: the direction of the main light, the strength and the exponent of the highlight.
MAIN_LIGHT, GLOSS, GLOSS_EXPONENT = (0.604, 0.131, 0.786), 0.046, 12
# The smoothing of the light on the walls, in pixels of the drawing.
WALL_SMOOTHING = 3.0
SUPERSAMPLING = 2
# The depth maps of the lights: the half width in µm, the pixels per µm and the tolerance in µm.
LIGHT_RADIUS, LIGHT_SCALE, LIGHT_BIAS = 206, 3.6, 0.35


def render_path(name):
    return os.path.join(RENDERS, f"{name}.png")


def load_nuclei():
    """The table of the nuclei: volume, position, distance from the first nucleus along the body axis, and color."""
    return pd.read_csv(NUCLEI_CSV)


# The color scale of the nuclear volume, from the smallest to the largest. It is linear in the diameter of the nuclei
# and goes from the 2nd to the 98th percentile of the volumes.
VOLUME_SCALE = np.array([
    [220, 232, 244], [212, 226, 241], [205, 221, 238], [197, 216, 236], [189, 211, 233], [180, 205, 231],
    [172, 200, 229], [163, 194, 225], [154, 187, 221], [145, 180, 217], [136, 173, 213], [125, 166, 209],
    [112, 158, 205], [103, 151, 200], [97, 144, 195], [91, 137, 190], [84, 130, 185], [75, 121, 178], [66, 113, 172],
    [58, 105, 166], [54, 99, 160], [50, 93, 154], [45, 86, 146], [40, 80, 139], [34, 72, 131], [27, 63, 122],
]) / 255


def volume_limits():
    return np.percentile(load_nuclei()["volume_um3"], [2, 98])


def scale_colors(values):
    """The colors of the scale for values between 0 and 1."""
    stops = np.linspace(0, 1, len(VOLUME_SCALE))
    return np.stack([np.interp(values, stops, channel) for channel in VOLUME_SCALE.T], axis=-1)


def volume_colors(volumes):
    low, high = np.cbrt(volume_limits())
    return scale_colors((np.cbrt(volumes) - low) / (high - low))


def measure_nuclei(labels):
    """Measure the volume and the center of each nucleus."""
    index = np.flatnonzero(labels)
    ids = labels.ravel()[index]
    counts = np.bincount(ids)
    centers = [np.bincount(ids, axis)[1:] / counts[1:] for axis in np.unravel_index(index, labels.shape)]
    nuclei = pd.DataFrame({"label_id": np.arange(1, len(counts)), "n_voxels": counts[1:]})
    nuclei["volume_um3"] = nuclei["n_voxels"] * VOXEL_SIZE ** 3
    for name, center in zip("zyx", centers):
        nuclei[f"{name}_um"] = center * VOXEL_SIZE
    nuclei["distance_um"] = nuclei["x_um"] - nuclei["x_um"].min()
    return nuclei


def make_meshes(labels):
    """Make a smooth mesh of each nucleus: vertices (lateral, depth, up), faces, normals and nucleus of each face."""
    vertices, faces, normals, face_ids, n_vertices = [], [], [], [], 0
    for label_id, box in enumerate(ndimage.find_objects(labels), start=1):
        mask = np.pad(labels[box] == label_id, 4).astype("float32")
        smooth = ndimage.gaussian_filter(mask, SMOOTHING)
        # This level keeps the volume of the nucleus.
        level = np.partition(smooth.ravel(), -int(mask.sum()))[-int(mask.sum())]
        points, triangles, _, _ = marching_cubes(smooth, np.clip(level, 0.05 * smooth.max(), 0.95 * smooth.max()))
        # The normals come from a smoother nucleus, so that the shading does not show the voxels.
        field = ndimage.gaussian_filter(mask, 1.4 * SMOOTHING)
        normal = -np.stack([ndimage.map_coordinates(g, points.T, order=1) for g in np.gradient(field)], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        points = (points - 4 + [axis.start for axis in box]) * RENDER_VOXEL_SIZE - CENTER
        vertices.append(points)
        normals.append(normal)
        faces.append(triangles + n_vertices)
        face_ids.append(np.full(len(triangles), label_id))
        n_vertices += len(points)

    def turn(points):
        # The anterior end, at the lowest x, is up.
        points = np.concatenate(points)
        return np.stack([points[:, 1], points[:, 0], -points[:, 2]], axis=1).astype("float32")

    faces, face_ids = np.concatenate(faces).astype("int32"), np.concatenate(face_ids).astype("int32")
    return turn(vertices), faces, turn(normals), face_ids


@numba.njit(fastmath=True, cache=True)
def rasterize(x, y, depth, faces, height, width):
    """Rasterize the faces. Returns the depth (larger is closer) and the index of the visible face of each pixel."""
    buffer = np.full((height, width), -1e9, np.float32)
    index = np.full((height, width), -1, np.int32)
    for k in range(len(faces)):
        a, b, c = faces[k, 0], faces[k, 1], faces[k, 2]
        xa, ya, xb, yb, xc, yc = x[a], y[a], x[b], y[b], x[c], y[c]
        x0, x1 = max(int(np.ceil(min(xa, xb, xc) - 0.5)), 0), min(int(np.floor(max(xa, xb, xc) - 0.5)), width - 1)
        y0, y1 = max(int(np.ceil(min(ya, yb, yc) - 0.5)), 0), min(int(np.floor(max(ya, yb, yc) - 0.5)), height - 1)
        if x1 < x0 or y1 < y0:
            continue
        area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        if area == 0:
            continue
        for j in range(y0, y1 + 1):
            for i in range(x0, x1 + 1):
                px, py = i + 0.5, j + 0.5
                u = ((xb - px) * (yc - py) - (xc - px) * (yb - py)) / area
                v = ((xc - px) * (ya - py) - (xa - px) * (yc - py)) / area
                w = 1 - u - v
                if u < -1e-5 or v < -1e-5 or w < -1e-5:
                    continue
                z = u * depth[a] + v * depth[b] + w * depth[c]
                if z > buffer[j, i]:
                    buffer[j, i] = z
                    index[j, i] = k
    return buffer, index


def camera_axes(camera):
    """The directions of the camera: right, up and towards the viewer."""
    azimuth, elevation, roll = np.deg2rad(camera[:3])
    right = np.array([np.cos(azimuth), np.sin(azimuth), 0])
    back = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    view = back * np.cos(elevation) + np.array([0, 0, np.sin(elevation)])
    up = np.array([0, 0, np.cos(elevation)]) - back * np.sin(elevation)
    return right * np.cos(roll) - up * np.sin(roll), right * np.sin(roll) + up * np.cos(roll), view


def project(points, name, scale=1):
    """Project points to the pixels of a view. Returns x, y and the depth."""
    camera, target = VIEWS[name]["camera"], np.array(VIEWS[name]["target"])
    right, up, view = camera_axes(camera)
    points = points - target
    depth = points @ view
    zoom = scale * camera[5] / (1 - depth * camera[6] / 1000)
    return scale * camera[3] + points @ right * zoom, scale * camera[4] - points @ up * zoom, depth


def cut_nuclei(name, centers):
    """Which nuclei a view shows. 'centers' holds the lateral, depth and up position of each label id."""
    shown = np.ones(len(centers), dtype=bool)
    for axis, position in zip(("lateral", "depth", "up"), centers.T):
        low, high = VIEWS[name]["cut"].get(axis, (-np.inf, np.inf))
        shown &= (position > low) & (position < high)
    return shown


def nucleus_centers(nuclei):
    """The centers in the coordinates of the meshes, with an entry for the background."""
    points = nuclei[["z_um", "y_um", "x_um"]].to_numpy() / VOXEL_SIZE * RENDER_VOXEL_SIZE - CENTER
    return np.concatenate([[[0, 0, 0]], np.stack([points[:, 1], points[:, 0], -points[:, 2]], axis=1)])


def trace(mesh, name, scale):
    """The surface in each pixel of a view: the id (nucleus, wall, floor or 0), the position and the normal."""
    vertices, faces, normals, face_ids = mesh
    width, height = (size * scale for size in VIEWS[name]["size"])
    x, y, depth = (values.astype("float32") for values in project(vertices, name, scale))
    _, index = rasterize(x, y, depth, faces, height, width)
    hit = index >= 0
    ids = np.zeros((height, width), dtype="int32")
    ids[hit] = face_ids[index[hit]]
    position, normal = np.zeros((height, width, 3), "float32"), np.zeros((height, width, 3), "float32")
    corners = faces[index[hit]]
    j, i = np.nonzero(hit)
    dx, dy = x[corners] - (i[:, None] + 0.5), y[corners] - (j[:, None] + 0.5)
    weights = np.stack([dx[:, (k + 1) % 3] * dy[:, (k + 2) % 3] - dx[:, (k + 2) % 3] * dy[:, (k + 1) % 3]
                        for k in range(3)], axis=1)
    weights = np.clip(weights / weights.sum(axis=1, keepdims=True), 0, 1).astype("float32")
    position[hit] = np.einsum("nk,nkc->nc", weights, vertices[corners])
    normal[hit] = np.einsum("nk,nkc->nc", weights, normals[corners])
    normal[hit] /= np.maximum(np.linalg.norm(normal[hit], axis=1, keepdims=True), 1e-6)
    if not VIEWS[name]["cut"]:
        trace_box(ids, position, normal, name, scale)
    return ids, position, normal


def trace_box(ids, position, normal, name, scale):
    """Add the walls and the floor to the empty pixels."""
    camera, target = VIEWS[name]["camera"], np.array(VIEWS[name]["target"])
    right, up, view = camera_axes(camera)
    origin = target + view * 1000 / camera[6]
    empty = np.nonzero(ids == 0)
    tangent = camera[6] / (1000 * camera[5] * scale)
    rays = (-view + ((empty[1] + 0.5 - scale * camera[3]) * tangent)[:, None] * right
            + ((scale * camera[4] - empty[0] - 0.5) * tangent)[:, None] * up)
    low = np.array([BOX["back"][0], BOX["front"][1], BOX["floor"]])
    high = np.array([BOX["front"][0], BOX["back"][1], BOX["top"]])
    side_low, side_high = low - [0, 0, FLOOR_THICKNESS], np.array([high[0], high[1], BOX["floor"]])
    # Each plane: the axis of its normal, its position, the direction of the normal and its limits.
    planes = {
        LEFT_WALL: (1, high[1], -1, low, high), RIGHT_WALL: (0, low[0], 1, low, high), FLOOR: (2, low[2], 1, low, high),
        -4: (0, high[0], 1, side_low, side_high), -5: (1, low[1], -1, side_low, side_high),
    }
    for part, (axis, level, direction, start, stop) in planes.items():
        distance = (level - origin[axis]) / rays[:, axis]
        points = origin + distance[:, None] * rays
        others = [k for k in range(3) if k != axis]
        inside = np.all((points[:, others] >= start[others]) & (points[:, others] <= stop[others]), axis=1)
        inside &= distance > 0
        pixels = tuple(axis_pixels[inside] for axis_pixels in empty)
        ids[pixels], position[pixels] = part, points[inside]
        normal[pixels] = direction * np.eye(3)[axis]


def light_frame(direction):
    first = np.cross([1.0, 0, 0] if abs(direction[2]) > 0.9 else [0, 0, 1.0], direction)
    first /= np.linalg.norm(first)
    return first, np.cross(direction, first)


def light_map(mesh, direction):
    """The depth map of the nuclei as seen from a light."""
    vertices, faces = mesh[:2]
    size = int(2 * LIGHT_RADIUS * LIGHT_SCALE)
    x, y = (((vertices @ axis + LIGHT_RADIUS) * LIGHT_SCALE).astype("float32") for axis in light_frame(direction))
    return rasterize(x, y, (vertices @ direction).astype("float32"), faces, size, size)[0]


@numba.njit(fastmath=True, cache=True)
def _add_light(out, depth_map, position, normal, direction, first, second, weight, radius, scale, bias):
    size = depth_map.shape[0]
    for n in range(len(out)):
        cosine = normal[n, 0] * direction[0] + normal[n, 1] * direction[1] + normal[n, 2] * direction[2]
        if cosine <= 0:
            continue
        px, py, pz = position[n, 0], position[n, 1], position[n, 2]
        u = (px * first[0] + py * first[1] + pz * first[2] + radius) * scale - 0.5
        v = (px * second[0] + py * second[1] + pz * second[2] + radius) * scale - 0.5
        depth = px * direction[0] + py * direction[1] + pz * direction[2] + bias
        i, j = min(max(int(u), 0), size - 2), min(max(int(v), 0), size - 2)
        fu, fv = min(max(u - i, 0.0), 1.0), min(max(v - j, 0.0), 1.0)
        lit = ((depth_map[j, i] <= depth) * (1 - fu) * (1 - fv) + (depth_map[j, i + 1] <= depth) * fu * (1 - fv)
               + (depth_map[j + 1, i] <= depth) * (1 - fu) * fv + (depth_map[j + 1, i + 1] <= depth) * fu * fv)
        out[n] += weight * lit * cosine


def add_light(out, depth_map, position, normal, direction, weight=1.0):
    """Add the light from one direction to the irradiance 'out' of the positions."""
    first, second = light_frame(direction)
    _add_light(out, depth_map, position, normal, np.asarray(direction, "float64"), first, second, float(weight),
               float(LIGHT_RADIUS), float(LIGHT_SCALE), LIGHT_BIAS)


def to_linear(values):
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def to_srgb(values):
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)


def light_surfaces(meshes, lights, surfaces, workers):
    """The irradiance of the points of each surface, from the main light and from all around."""
    global _light_views
    directions = lights[["x", "y", "z"]].to_numpy()

    def _light_views(chunk):
        views = {name: np.zeros((2, len(position)), "float32") for name, (position, _) in surfaces.items()}
        for k in chunk:
            depth_map = light_map(meshes, directions[k])
            for name, (position, normal) in surfaces.items():
                out = views[name][0 if lights["key"].iloc[k] else 1]
                add_light(out, depth_map, position, normal, directions[k], lights["weight"].iloc[k])
        return views

    chunks = [np.arange(len(lights))[k::workers] for k in range(workers)]
    if workers == 1:
        return _light_views(chunks[0])
    # The first call compiles the functions for all workers.
    light_map(meshes, directions[0])
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(_run_light_views, chunks, chunksize=1)
    return {name: sum(result[name] for result in results) for name in surfaces}


def _run_light_views(chunk):
    return _light_views(chunk)


def smooth_on_part(mask, key, dome, scale):
    """Smooth the light within a wall, without the pixels of the other parts."""
    sigma = WALL_SMOOTHING * scale * SUPERSAMPLING
    weight = ndimage.gaussian_filter(mask.astype("float32"), sigma)[mask]
    smooth = []
    for values in (key, dome):
        image = np.zeros(mask.shape, "float32")
        image[mask] = values
        smooth.append(ndimage.gaussian_filter(image, sigma)[mask] / weight)
    return smooth


def render(meshes, lights, nuclei, names, scale, workers=1):
    """Render views of the same nuclei, which share the depth maps of the lights."""
    surfaces = {}
    for name in names:
        ids, position, normal = trace(meshes, name, SUPERSAMPLING * scale)
        used = (ids != 0) & ~np.isin(ids, list(FLOOR_SIDES))
        surfaces[name] = (ids, used, position[used], normal[used])
    light = light_surfaces(meshes, lights, {name: surface[2:] for name, surface in surfaces.items()}, workers)
    for name, (ids, used, _, normal) in surfaces.items():
        key, dome = light[name]
        # Panel e shows the volume, and the other panels show the colors of the drawing.
        colors = nuclei[["red", "green", "blue"]].to_numpy() / 255
        if name == "e":
            colors = volume_colors(nuclei["volume_um3"])
        albedo = np.concatenate([[[1, 1, 1]], to_linear(colors)]).astype("float32")
        part = ids[used]
        image = np.ones((*ids.shape, 3), "float32")
        shade = NUCLEUS_LIGHT[0] * key + NUCLEUS_LIGHT[1] * dome + NUCLEUS_LIGHT[2]
        halfway = np.array(MAIN_LIGHT) + camera_axes(VIEWS[name]["camera"])[2]
        cosine = np.clip(normal @ (halfway / np.linalg.norm(halfway)), 0, 1)
        colored = albedo[np.maximum(part, 0)] * shade[:, None] + (GLOSS * cosine ** GLOSS_EXPONENT * key)[:, None]
        for wall in (LEFT_WALL, RIGHT_WALL, FLOOR):
            on_wall = part == wall
            if on_wall.any():
                light_on_wall = smooth_on_part(ids == wall, key[on_wall], dome[on_wall], scale)
                colored[on_wall] = np.stack(
                    [row[0] * light_on_wall[0] + row[1] * light_on_wall[1] + row[2] for row in WALL_LIGHT[name]], axis=1
                )
        image[used] = np.clip(colored, 0, 1)
        for side, gray in FLOOR_SIDES.items():
            image[ids == side] = to_linear(np.array(gray))
        height, width = np.array(ids.shape) // SUPERSAMPLING
        image = image.reshape(height, SUPERSAMPLING, width, SUPERSAMPLING, 3).mean(axis=(1, 3))
        os.makedirs(RENDERS, exist_ok=True)
        Image.fromarray(np.round(to_srgb(image) * 255).astype("uint8")).save(render_path(name))
        print(f"Saved the render of panel {name}: {width} x {height} pixels.", flush=True)


def save_views():
    """Save what the figure needs to draw on the renders: their scale, and the outlines of the cuts."""
    views = {}
    for name, view in VIEWS.items():
        # The scale refers to the voxel size of the drawing, like the volumes and distances.
        views[name] = {"um": view["camera"][5] / view["size"][0] * RENDER_VOXEL_SIZE[1] / VOXEL_SIZE}
    corners = np.array([(x, y, z) for x in SECTION[0] for y in SECTION[1] for z in SECTION[2]])
    x, y, _ = project(corners, "a")
    points = np.stack([x, y], axis=1) / VIEWS["a"]["size"]
    section = points[ConvexHull(points).vertices]
    right = section[np.argsort(-section[:, 0])[:3]]
    views["a"].update(section=section.tolist(), to_b=[right[right[:, 1].argmin()].tolist(),
                                                      right[right[:, 1].argmax()].tolist()])
    for name, target, outline in (("anterior", "to_c", ANTERIOR), ("posterior", "to_d", POSTERIOR)):
        points = (np.array(outline) / VIEWS["b"]["size"]).tolist()
        views["b"].update({name: points, target: points[1:3]})
    with open(VIEWS_JSON, "w") as f:
        json.dump(views, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panels", nargs="+", choices=list(VIEWS), default=list(VIEWS), help="Render these panels.")
    parser.add_argument("--scale", type=int, default=2, help="The size of the renders relative to the drawing.")
    parser.add_argument("--workers", type=int, default=1, help="The number of processes for the light.")
    args = parser.parse_args()
    labels = tifffile.imread(SEGMENTATION)
    measured, nuclei = measure_nuclei(labels), load_nuclei()
    if not np.allclose(measured["volume_um3"], nuclei["volume_um3"]):
        raise RuntimeError(f"The table '{NUCLEI_CSV}' does not match the segmentation.")
    lights = pd.read_csv(LIGHTS_CSV)
    vertices, faces, normals, face_ids = make_meshes(labels)
    save_views()
    whole = [name for name in args.panels if not VIEWS[name]["cut"]]
    if whole:
        render((vertices, faces, normals, face_ids), lights, nuclei, whole, args.scale, args.workers)
    for name in args.panels:
        if VIEWS[name]["cut"]:
            shown = cut_nuclei(name, nucleus_centers(nuclei))[face_ids]
            used, part = np.unique(faces[shown], return_inverse=True)
            mesh = (vertices[used], part.reshape(-1, 3).astype("int32"), normals[used], face_ids[shown])
            render(mesh, lights, nuclei, [name], args.scale, args.workers)


if __name__ == "__main__":
    main()
