"""Build our own circuits from the parts of Rowan Park.

Usage: python tools/build_circuits.py <realistic_race_track_rowan_park.glb> <output folder> [key ...]

A circuit is a list of corners (x, z, radius, height) in CIRCUITS. The road,
kerbs, lines, barriers and land are generated; buildings, trees, props and
textures come from Rowan Park by RCC Design (CC BY 4.0). Every circuit starts
along +x at z = 0 with the pits on the right. Needs numpy, scipy, shapely,
triangle, Pillow, networkx and meshoptimizer.
"""
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import shapely
import triangle
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from build_rowan_park import LOOK, RIDE, TrackWriter, asphalt, bleed, boards, cells, merge, shrink, source_image
from circuits import CIRCUITS
from glb_car import Source, fit_budget, weld

STEP = 4.0
PIT_LANE_Z, PIT_BOX_Z, GARAGE_Z = 12.0, 15.8, 19.0
GARAGES = 80.0
KIT = {}


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# --- the author's parts ---

def load_kit(path):
    source = Source(path)
    kinds = [m["name"] for m in source.doc["materials"]]
    for p in source.parts():
        name = p["names"][-1].replace("_" + kinds[p["material"]] + "_0", "").replace("_JCB_0", "")
        KIT.setdefault(name, []).append({"kind": kinds[p["material"]], "vertices": p["vertices"], "faces": p["faces"]})
    budgets = [("SEATS_", 1700), ("PADDOCK_20", 6500), ("STARTLIGHTS", 1500), ("CAR_H", 3000), ("JCB", 2000), ("AMBULANCE", 3000),
               ("TRUCK_", 1500), ("MOTORHOME_", 700), ("BANNER_LARGE", 1200), ("CLUBHOUSE", 1500)]
    for name, parts in KIT.items():
        for prefix, budget in budgets:
            if name.startswith(prefix):
                KIT[name] = [dict(p, kind=o["kind"]) for p, o in zip(fit_budget(parts, budget, limit=0.3), parts)]
    return source


def stands():
    """The grandstands that stand square; their rows look towards +z."""
    return variants("SEATS_")[3:]


def one_sided(name):
    """A tree without its flat crown disc. Each card has a copy for its other side, so it is drawn one-sided."""
    out = []
    for p in centred([name]):
        corners = p["vertices"][p["faces"]][:, :, :3]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        keep = np.abs(normal[:, 1]) < 0.5 * np.linalg.norm(normal, axis=1)
        used, order = np.unique(p["faces"][keep], return_inverse=True)
        v = p["vertices"][used].copy()
        # Light falls on the crown as on a round body, so that single cards do not show.
        middle = np.array([0, v[:, 1].max() * 0.35, 0])
        round_ = (v[:, :3] - middle) / np.maximum(np.ptp(v[:, :3], axis=0), 0.1) + [0, 0.75, 0]
        v[:, 3:6] = round_ / np.maximum(np.linalg.norm(round_, axis=1, keepdims=True), 1e-6)
        out.append({"kind": p["kind"], "vertices": v, "faces": order.reshape(-1, 3)})
    return out


def leafy(image):
    """Give the black shade inside the crowns the colour of the leaves around it."""
    pixels = np.asarray(image, float).copy()
    light = pixels[..., :3].max(-1)
    leaf = ((light > 45) & (pixels[..., 3] > 128)).astype(float)
    near, share = 0, 0
    for size, weight in ((9, 1.0), (45, 0.03)):
        share = share + weight * gaussian_filter(leaf, size)
        near = near + weight * np.stack([gaussian_filter(pixels[..., i] * leaf, size) for i in range(3)], -1)
    near = near / (share + 1e-6)[..., None]
    pixels[..., :3] += np.clip(1 - light / 50, 0, 1)[..., None] * near * 0.45
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)), image.mode)


def variants(prefix):
    return sorted(k for k in KIT if k.startswith(prefix))


def centred(names):
    """Kit parts as one group standing on y = 0, centred in x and z."""
    parts = [p for n in names for p in KIT[n]]
    points = np.vstack([p["vertices"][:, :3] for p in parts])
    low, high = points.min(0), points.max(0)
    shift = [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]
    out = []
    for p in parts:
        vertices = p["vertices"].copy()
        vertices[:, :3] -= shift
        out.append({"kind": p["kind"], "vertices": vertices, "faces": p["faces"]})
    return out


def levelled(name):
    """A long straight part with the original slope and drift taken out."""
    points = np.vstack([p["vertices"] for p in KIT[name]])
    centre = (points[:, 0].min() + points[:, 0].max()) / 2
    x = points[:, 0] - centre
    slot = np.digitize(x, np.linspace(x.min(), x.max(), 14))
    used = np.unique(slot)
    middle = [x[slot == i].mean() for i in used]
    base = np.polyfit(middle, [points[slot == i, 1].min() for i in used], 2)
    side = np.polyfit(middle, [np.median(points[slot == i, 2]) for i in used], 3)
    out = []
    for p in KIT[name]:
        vertices = p["vertices"].copy()
        vertices[:, 0] -= centre
        vertices[:, 1] -= np.polyval(base, vertices[:, 0])
        vertices[:, 2] -= np.polyval(side, vertices[:, 0])
        out.append({"kind": p["kind"], "vertices": vertices, "faces": p["faces"]})
    return out


# --- the lap ---

def lap(corners, smooth):
    """Straights joined by arcs, then eased a little: points, headings and heights every STEP metres."""
    corners = np.array(corners, float)
    n, path, heights = len(corners), [], []
    for i in range(n):
        before, here, after = corners[i - 1], corners[i], corners[(i + 1) % n]
        a, b = here[:2] - before[:2], after[:2] - here[:2]
        a, b = a / np.hypot(*a), b / np.hypot(*b)
        turn = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
        reach = here[2] * np.tan(abs(turn) / 2)
        centre = here[:2] - a * reach + np.sign(turn) * here[2] * np.array([-a[1], a[0]])
        spoke = here[:2] - a * reach - centre
        for t in np.linspace(0, turn, max(3, int(abs(turn) * here[2] / 2))):
            path.append(centre + [spoke[0] * np.cos(t) - spoke[1] * np.sin(t), spoke[0] * np.sin(t) + spoke[1] * np.cos(t)])
            heights.append(here[3])
    path, heights = np.array(path), np.array(heights)

    def even(points, values, step):
        closed = np.vstack([points, points[:1]])
        travelled = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
        at = np.linspace(0, travelled[-1], round(travelled[-1] / step), endpoint=False)
        return np.c_[np.interp(at, travelled, closed[:, 0]), np.interp(at, travelled, closed[:, 1])], np.interp(at, travelled, np.r_[values, values[0]])

    path, heights = even(path, heights, 1.0)
    path = gaussian_filter1d(path, smooth, axis=0, mode="wrap")
    heights = gaussian_filter1d(heights, 45, mode="wrap")
    # The pit straight is exactly straight and level.
    flat = (np.abs(path[:, 1]) < 1.5) & (np.abs(path[:, 0]) < 330)
    path[flat, 1] = 0
    weight = smoothstep(330, 480, np.abs(path[:, 0])) + (np.abs(path[:, 1]) > 60)
    level = heights[np.argmin(np.hypot(*path.T))]
    heights = gaussian_filter1d(level + (heights - level) * np.clip(weight, 0, 1), 20, mode="wrap")
    path, heights = even(path, heights, STEP)
    start = np.argmin(np.hypot(path[:, 0] - 150, path[:, 1]))
    path, heights = np.roll(path, -start, 0), np.roll(heights, -start)
    ahead = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    ahead /= np.hypot(*ahead.T)[:, None]
    heading = np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))
    bend = gaussian_filter1d(np.angle(np.exp(1j * (np.roll(heading, -1) - np.roll(heading, 1)))) / (2 * STEP), 1.5, mode="wrap")
    return path, ahead, heights - level, bend


class Land:
    """Height of the ground anywhere: the road next to it, hills away from it."""

    def __init__(self, points, heights, spec):
        self.tree, self.points, self.heights = cKDTree(points), points, heights
        self.spec = spec
        rng = np.random.default_rng(spec["seed"])
        noise = gaussian_filter(rng.standard_normal((256, 256)), 6, mode="wrap") + 0.35 * gaussian_filter(rng.standard_normal((256, 256)), 2, mode="wrap") * 0.5
        self.noise = noise / np.abs(noise).max()
        self.centre = (points.min(0) + points.max(0)) / 2
        self.radius = np.hypot(*(points - self.centre).T).max() + spec["margin"]

    def wave(self, xz, size):
        at = np.mod(np.asarray(xz) / size * 256, 256)
        low = np.floor(at).astype(int)
        f = at - low
        g = lambda i, j: self.noise[(low[:, 0] + i) % 256, (low[:, 1] + j) % 256]
        return (g(0, 0) * (1 - f[:, 0]) + g(1, 0) * f[:, 0]) * (1 - f[:, 1]) + (g(0, 1) * (1 - f[:, 0]) + g(1, 1) * f[:, 0]) * f[:, 1]

    def height(self, xz):
        xz = np.atleast_2d(np.asarray(xz, float))
        out = np.empty(len(xz))
        for i in range(0, len(xz), 4000):
            p = xz[i:i + 4000]
            square = ((p[:, None] - self.points[None]) ** 2).sum(2)
            nearest = square.min(1)
            near = np.sqrt(nearest)
            spread = (1.5 + 0.35 * near) ** 2
            weight = np.exp(-(square - nearest[:, None]) / (2 * spread[:, None]))
            road = (weight * self.heights).sum(1) / weight.sum(1)
            away = smoothstep(14, 130, near)
            hills = self.wave(p, 1500) * self.spec["hills"] + self.wave(p + 311, 420) * self.spec["hills"] * 0.25
            reach = np.hypot(*(p - self.centre).T)
            back = smoothstep(self.radius - 60, self.radius + self.spec["peak_run"], reach) * self.spec["peaks"] * (
                0.62 + 0.7 * self.wave(p + 97, 2600) + 0.35 * self.wave(p + 40, 800))
            if "mesa" in self.spec:
                back = np.minimum(back, self.spec["mesa"] * (0.8 + 0.5 * self.wave(p + 200, 3400).round(1)))
            if "coast" in self.spec:
                # Outside the lap the land falls to the sea.
                low, high, drop = self.spec["coast"]
                outside = ~shapely.contains(self.inside, shapely.points(p))
                back = back - outside * smoothstep(low, high, near) * (road + away * hills + drop)
            out[i:i + 4000] = road + away * hills + back
        return out


# --- pieces of mesh ---

def sheet(rows, uv, normals=None):
    """A grid of points (along, across, 3) as one part."""
    n, m = rows.shape[:2]
    index = np.arange(n * m).reshape(n, m)
    a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
    faces = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    if normals is None:
        normals = np.zeros((n * m, 3))
        p = rows.reshape(-1, 3)
        face = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        for k in range(3):
            np.add.at(normals, faces[:, k], face)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return {"vertices": np.hstack([rows.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2)]), "faces": faces}


def upright(part):
    """Turn the faces so that ground looks up."""
    p, f = part["vertices"], part["faces"]
    face = np.cross(p[f[:, 1], :3] - p[f[:, 0], :3], p[f[:, 2], :3] - p[f[:, 0], :3])
    f[face[:, 1] < 0] = f[face[:, 1] < 0][:, ::-1]
    p[p[:, 4] < 0, 3:6] *= -1
    return part


def runs(mask):
    """Cyclic runs of True as index arrays."""
    if mask.all():
        return [np.arange(len(mask) + 1) % len(mask)]
    first = np.flatnonzero(~mask)[0]
    order = np.roll(np.arange(len(mask)), -first)
    edges = np.flatnonzero(np.diff(np.r_[0, mask[order].astype(int), 0]))
    return [order[a:b] for a, b in zip(edges[::2], edges[1::2])]


def lines_of(geometry):
    return [g for g in getattr(geometry, "geoms", [geometry]) if not g.is_empty]


class Circuit:
    CELL = 1.0          # how much larger the drawn pieces are than usual

    def __init__(self, key, spec):
        self.key, self.spec = key, spec
        self.rng = np.random.default_rng(spec["seed"])
        self.half = spec["width"] / 2
        self.path, self.ahead, self.heights, self.bend = lap(spec["corners"], spec.get("smooth", 9))
        self.right = np.c_[-self.ahead[:, 1], self.ahead[:, 0]]
        self.visual, self.solid = {}, {}
        self.shape_ground()
        points = np.vstack([self.path] + [self.path + self.right * o for o in (-self.half, self.half)] + [self.lane])
        heights = np.r_[self.heights, self.heights, self.heights, np.zeros(len(self.lane))]
        self.land = Land(points, heights, spec)
        self.land.inside = Polygon(self.path)

    def add(self, kind, part):
        self.visual.setdefault(kind, []).append({"vertices": part["vertices"], "faces": part["faces"]})

    def add_solid(self, tag, part):
        self.solid.setdefault(tag, []).append({"vertices": part["vertices"][:, :3], "faces": part["faces"]})

    def offset(self, index, distance, lift=0.0):
        p = self.path[index] + self.right[index] * np.reshape(distance, (-1, 1))
        return np.c_[p[:, 0], self.heights[index] + lift, p[:, 1]]

    # What lies where, seen from above.
    def shape_ground(self):
        half, n = self.half, len(self.path)
        left, right = self.path - self.right * half, self.path + self.right * half
        a, b = Polygon(left), Polygon(right)
        self.road = (a if a.area > b.area else b).difference(b if a.area > b.area else a)
        assert self.road.is_valid and len(self.road.interiors) == 1, "the road crosses itself"
        ends = [(-290, half - 2), (-262, half + 0.5), (-232, 9.5), (-200, PIT_LANE_Z)]
        lane = LineString(ends + [(-x, z) for x, z in ends[::-1]]).segmentize(4)
        lane = np.array(lane.coords)
        self.lane = np.c_[lane[:, 0], gaussian_filter1d(lane[:, 1], 3, mode="nearest")]
        garages = box(-GARAGES, GARAGE_Z, GARAGES, GARAGE_Z + 11.5)
        self.garages = garages
        apron = box(-GARAGES - 8, PIT_LANE_Z, GARAGES + 8, GARAGE_Z + 8)
        self.pit = LineString(self.lane).buffer(2.3, cap_style="flat").union(apron).difference(self.road)
        self.pit = max(lines_of(self.pit), key=lambda g: g.area)
        self.paddock = box(-GARAGES - 60, GARAGE_Z + 11.5, GARAGES + 60, GARAGE_Z + 60).difference(self.road.buffer(25))
        # Gravel behind the corners that follow a fast approach.
        beds, self.kerbs = [], {-1: np.zeros(n, bool), 1: np.zeros(n, bool)}
        for turn in (-1, 1):
            for run in runs(self.bend * turn > 1 / self.spec.get("kerb_radius", 260)):
                if len(run) < 4:
                    continue
                pad = lambda before, after: np.arange(run[0] - before, run[0] + len(run) + after) % n
                self.kerbs[turn][pad(1, 1)] = True
                self.kerbs[-turn][pad(5, -len(run) // 2)] = True
                self.kerbs[-turn][pad(-(len(run) * 2) // 3, 9)] = True
                if np.abs(self.bend[run]).max() > 1 / self.spec["gravel_radius"]:
                    bed = pad(2, 7)
                    middle = LineString(self.path[bed])
                    side = LineString(self.path[bed] - turn * self.right[bed] * (half + 4.5 + self.spec["gravel"] / 2))
                    beds.append(side.buffer(self.spec["gravel"] / 2, cap_style="round").difference(middle.buffer(half + 4.5)))
        clear = unary_union([self.pit.buffer(5), self.paddock, garages.buffer(4), box(-340, -40, 340, 70)])
        self.gravel = unary_union(beds).difference(self.road.buffer(4.4)).difference(clear).buffer(-1).buffer(1) if beds else Polygon()
        self.gravel = unary_union([g for g in lines_of(self.gravel) if g.area > 150])
        free = self.road.buffer(self.spec["verge"], join_style="round").union(self.gravel.buffer(2.5)).union(self.pit.buffer(4))
        front = box(-330, -half - 7.5, 330, 0)
        free = free.difference(box(-330, -200, 330, -half - 7.5)).union(front)
        free = free.difference(box(-GARAGES, GARAGE_Z, GARAGES, 200)).buffer(3).buffer(-6).buffer(3)
        self.free = max(lines_of(free), key=lambda g: g.area).union(self.pit)
        self.free = Polygon(self.free.exterior, [r for r in self.free.interiors if Polygon(r).area > 1500]).simplify(0.05)

    def build_road(self):
        n = len(self.path)
        index = np.arange(n + 1) % n
        across = np.linspace(-self.half, self.half, 10)
        rows = np.stack([self.offset(index, np.full(n + 1, o)) for o in across], 1)
        along = np.arange(n + 1) * STEP
        repeat = round(along[-1] / 32) / along[-1]
        uv = np.stack(np.broadcast_arrays((along * repeat)[:, None], np.linspace(0.51, 0.99, 10)[None]), -1)
        part = upright(sheet(rows, uv))
        self.add("ASPHALT", part)
        self.add_solid("asphalt_road", part)
        for side in (-1, 1):
            line = np.stack([self.offset(index, np.full(n + 1, side * o), 0.022) for o in (self.half - 0.32, self.half - 0.14)], 1)
            uv = np.stack(np.broadcast_arrays((along / 12)[:, None], np.array([0.192, 0.254])[None]), -1)
            self.add("WHITELINE_MARKINGS", upright(sheet(line, uv)))
            for run in runs(self.kerbs[side]):
                if len(run) < 3:
                    continue
                ease = np.minimum(1, np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 2)
                profile = [(-0.05, 0.004), (0.25, 0.045), (0.95, 0.06), (1.35, -0.03)]
                rows = np.stack([self.offset(run, np.full(len(run), side * (self.half + o)), up * ease + (0.004 if up > 0 else 0)) for o, up in profile], 1)
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP * 0.11)[:, None], np.array([0.004, 0.02, 0.042, 0.058])[None]), -1)
                part = upright(sheet(rows, uv))
                self.add("KERB", part)
                self.add_solid("curb_kerbs", part)
        # Pit lane edges, and a box in front of every garage.
        lane = LineString(self.lane)
        for shift in (-2.1, 2.1):
            edge = np.array(lane.offset_curve(shift).coords)
            edge = edge[(np.abs(edge[:, 0]) < 238) & ~((shift > 0) & (np.abs(edge[:, 0]) < GARAGES + 8))]
            for piece in np.split(edge, np.flatnonzero(np.diff(edge[:, 0]) > 20) + 1):
                rows = np.stack([np.c_[piece[:, 0], np.full(len(piece), 0.022), piece[:, 1] + o] for o in (-0.07, 0.07)], 1)
                uv = np.stack(np.broadcast_arrays((piece[:, 0] / 12)[:, None], np.array([0.192, 0.254])[None]), -1)
                self.add("WHITELINE_MARKINGS", upright(sheet(rows, uv)))
        quad = lambda x0, x1, z0, z1, uv: self.add("WHITELINE_MARKINGS", upright(sheet(
            np.array([[[x0, 0.024, z0], [x0, 0.024, z1]], [[x1, 0.024, z0], [x1, 0.024, z1]]]), np.array(uv, float))))
        for i in range(self.spec["grid"]):
            x, z = 144 - 8 * i, (2.6 if i % 2 == 0 else -2.6)
            quad(x + 0.35, x - 0.35, z - 1.3, z + 1.3, [[[0.292, 0.99], [0.78, 0.99]], [[0.292, 0.549], [0.78, 0.549]]])
        quad(148.2, 148.8, -self.half + 0.3, self.half - 0.3, [[[0, 0.2], [self.half / 6, 0.2]], [[0, 0.246], [self.half / 6, 0.246]]])
        for x in self.boxes():
            quad(x - 4.6, x - 4.45, PIT_BOX_Z - 1.6, PIT_BOX_Z + 2.4, [[[0, 0.2], [0.4, 0.2]], [[0, 0.246], [0.4, 0.246]]])

    def boxes(self):
        return np.arange(-GARAGES + 8, GARAGES - 6, 12.0)

    def build_land(self):
        outline = Point(self.land.centre).buffer(self.land.radius, quad_segs=24)
        shapes = {"road": self.road, "pit": self.pit, "paddock": self.paddock, "gravel": self.gravel}
        rims = [outline.boundary, self.road.boundary, self.pit.boundary, self.paddock.boundary.segmentize(20), self.gravel.simplify(0.3).boundary]
        near = self.road.buffer(self.spec["verge"] + 22).simplify(1)
        rims.append(near.boundary.segmentize(16))
        web = unary_union([shapely.set_precision(r, 0.01) for r in rims if not r.is_empty])
        vertices, segments, seen = [], [], {}
        for piece in lines_of(web):
            ids = [seen.setdefault((round(x, 2), round(z, 2)), len(seen)) for x, z in piece.coords]
            segments += [(a, b) for a, b in zip(ids, ids[1:]) if a != b]
        vertices = np.array(list(seen))
        rims_tree = cKDTree(vertices)
        extra = []
        for size, low, high in ((9, 0, 45), (22, 45, 170), (55, 170, 1e9)):
            r = self.land.radius
            grid = np.stack(np.meshgrid(np.arange(-r, r, size), np.arange(-r, r, size)), -1).reshape(-1, 2)
            grid = grid + self.rng.uniform(-0.22, 0.22, grid.shape) * size
            grid = grid[np.hypot(*grid.T) < r - size * 0.5] + self.land.centre
            distance = self.land.tree.query(grid)[0]
            grid = grid[(distance >= low) & (distance < high)]
            extra.append(grid[rims_tree.query(grid)[0] > size * 0.35])
        vertices = np.vstack([vertices] + extra)
        mesh = triangle.triangulate({"vertices": vertices, "segments": np.array(segments)}, "p")
        flat, faces = mesh["vertices"], mesh["triangles"]
        height = self.land.height(flat)
        for shape in (self.pit, self.paddock):
            height[shapely.distance(shape, shapely.points(flat)) < 0.3] = 0
        edge = shapely.distance(self.road.boundary, shapely.points(flat)) < 0.05
        at = self.land.tree.query(flat[edge])[1] % len(self.path)
        height[edge] = self.heights[at]
        step = 1.0
        slope = [(self.land.height(flat + d) - self.land.height(flat - d)) / (2 * step) for d in ([step, 0], [0, step])]
        normal = np.c_[-slope[0], np.ones(len(flat)), -slope[1]]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        middle = shapely.points(flat[faces].mean(1))
        inside = {k: shapely.contains(s, middle) if not s.is_empty else np.zeros(len(faces), bool) for k, s in shapes.items()}
        close = shapely.contains(near, middle)
        gravel = inside["gravel"] & ~inside["pit"]
        paved = inside["pit"] | inside["paddock"]
        ground = ~inside["road"] & ~gravel & ~paved
        for kind, tag, keep, scale in (("GRAVEL", "grass_gravel", gravel, 0.3), ("ASPHALT_PLAIN", None, paved, 0.33),
                                       (self.spec["ground"][0], "grass_land", ground & close, 0.42), (self.spec["ground"][1], "grass_land", ground & ~close, 0.21)):
            if not keep.any():
                continue
            part = {"vertices": np.c_[flat[:, 0], height, flat[:, 1], normal, flat * scale], "faces": faces[keep].copy()}
            used, order = np.unique(part["faces"], return_inverse=True)
            part = upright({"vertices": part["vertices"][used], "faces": order.reshape(-1, 3)})
            self.add(kind, part)
            if tag:
                self.add_solid(tag, part)
        for tag, keep in (("asphalt_pit", inside["pit"]), ("runoff_paddock", inside["paddock"])):
            self.add_solid(tag, upright({"vertices": np.c_[flat[:, 0], height, flat[:, 1], normal], "faces": faces[keep].copy()}))

    def build_horizon(self):
        """A coarse ring beyond the land: hills, mountains or the sea."""
        reach = np.r_[0, np.geomspace(60, self.spec["far"], 13)] + self.land.radius * np.cos(np.pi / 96)
        turn = np.linspace(0, 2 * np.pi, 121)
        flat = self.land.centre + np.stack([np.cos(turn)[:, None] * reach, np.sin(turn)[:, None] * reach], -1)
        height = self.land.height(flat.reshape(-1, 2)).reshape(flat.shape[:2])
        height[:, 0] -= 0.5
        rows = np.stack([flat[..., 0], height, flat[..., 1]], -1)
        top = self.spec["peaks"] * 1.25 + 1
        uv = np.stack([np.broadcast_to(turn[:, None] / (2 * np.pi) * 14, height.shape), 1 - np.clip(height / top, 0.01, 0.99)], -1)
        self.add("OUTER_LAND", upright(sheet(rows, uv)))
        if "sea" in self.spec:
            level, size = self.spec["sea"], self.land.radius + self.spec["far"]
            c = self.land.centre
            rows = np.array([[[c[0] + x, level, c[1] + z] for z in (-size, size)] for x in (-size, size)])
            self.add("SEA", upright(sheet(rows, np.array([[[0, 0], [0, 90]], [[90, 0], [90, 90]]], float))))

    def rail(self, points, inward, ground, pieces):
        """Three-rail steel barrier with a post at every point, facing inward."""
        front_shape = [(0.22, 0.0), (0.36, 0.07), (0.5, 0.0), (0.54, 0.0), (0.68, 0.07), (0.82, 0.0), (0.86, 0.0), (1.0, 0.07), (1.14, 0.0)]
        v = 0.48 * (1 - (np.array([y for y, _ in front_shape]) - 0.22) / 0.92)
        for i in pieces:
            pair, face = [i, i + 1], inward[[i, i + 1]]
            front = np.stack([np.c_[points[pair, 0] + face[:, 0] * d, ground[pair] + y, points[pair, 1] + face[:, 1] * d] for y, d in front_shape], 1)
            normal = np.stack([np.c_[face[:, 0], np.full(2, 0.35 * (1 if k % 4 in (1, 2) else -0.5)), face[:, 1]] for k in range(len(v))], 1)
            self.add("ARMCO", sheet(front, np.stack(np.broadcast_arrays(np.array([[0.0], [0.78]]), v[None]), -1), normal / np.linalg.norm(normal, axis=2, keepdims=True)))
            post = points[i] - inward[i] * 0.12
            side = np.array([-inward[i, 1], inward[i, 0]]) * 0.07
            rows = np.array([[[*(post - side), 0], [*(post - side), 1]], [[*(post + side), 0], [*(post + side), 1]]])
            rows = np.stack([rows[..., 0], ground[i] - 0.4 + rows[..., 2] * 1.6, rows[..., 1]], -1)
            self.add("ARMCO", sheet(rows, np.array([[[0.83, 0.95], [0.83, 0.35]], [[0.89, 0.95], [0.89, 0.35]]])))

    def build_barriers(self):
        rings = [self.free.exterior] + list(self.free.interiors)
        beds = self.gravel.buffer(4) if not self.gravel.is_empty else Polygon()
        for ring in rings:
            if not ring.is_ccw:
                ring = ring.reverse()
            count = round(ring.length / 4)
            points = np.array([ring.interpolate(i / count, normalized=True).coords[0] for i in range(count + 1)])
            inward = np.roll(points[:-1], -1, 0) - np.roll(points[:-1], 1, 0)
            inward = np.c_[-inward[:, 1], inward[:, 0]] / np.hypot(*inward.T)[:, None]
            inward = np.vstack([inward, inward[:1]])
            test = shapely.contains(self.free, shapely.points(points[0] + inward[0] * 0.5))
            inward = inward if test else -inward
            ground = self.land.height(points)
            ground[(np.abs(points[:, 0]) < 235) & (points[:, 1] > 0) & (points[:, 1] < 40)] = 0
            rows = np.stack([np.c_[points[:, 0], ground + y, points[:, 1]] for y in (-0.8, 3.2)], 1)
            self.add_solid("barrier_walls", sheet(rows, np.zeros(rows.shape[:2] + (2,))))
            middle = (points[1:] + points[:-1]) / 2
            hidden = shapely.distance(self.garages, shapely.points(middle)) < 1.2
            tyres = shapely.contains(beds, shapely.points(middle + inward[:-1] * 1.0))
            self.rail(points, inward, ground, np.flatnonzero(~hidden))
            for run in runs(tyres & ~hidden) if (tyres & ~hidden).any() else []:
                if len(run) < 3:
                    continue
                run = np.r_[run, run[-1] + 1] if run[-1] + 1 <= count else run
                profile = [(0.0, 1.35, 0.99), (0.98, 1.35, 0.45), (1.0, 0.45, 0.05)]
                rows = np.stack([np.c_[points[run, 0] + inward[run, 0] * d, ground[run] + y - 0.05, points[run, 1] + inward[run, 1] * d] for y, d, _ in profile], 1)
                for i in range(len(run) - 1):
                    self.add("TYRE_BARRIER", sheet(rows[[i, i + 1], :2], np.array([[[0.27, 0.99], [0.27, 0.45]], [[0.99, 0.99], [0.99, 0.45]]])))
                    self.add("TYRE_BARRIER", sheet(rows[[i, i + 1], 1:], np.array([[[0.3, 0.05], [0.3, 0.2]], [[0.9, 0.05], [0.9, 0.2]]])))
                self.add_solid("barrier_tyres", sheet(rows[:, :2], np.zeros((len(run), 2, 2))))

    def put(self, group, x, z, yaw=0.0, y=None, scale=1.0, look=None):
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        y = self.land.height([[x, z]])[0] if y is None else y
        for p in group:
            vertices = p["vertices"].copy()
            vertices[:, :3] = vertices[:, :3] * scale @ turn.T + [x, y, z]
            vertices[:, 3:6] = vertices[:, 3:6] @ turn.T
            self.add(look or LOOK[p["kind"]][0], {"vertices": vertices, "faces": p["faces"]})

    def build_pits(self):
        # The author's pit building faces the lane with its -z side, as here.
        garages = centred(["PADDOCK_20_SLOTS001", "PADDOCK_TOWER001", "PODIUM001"])
        self.put(garages, 0, GARAGE_Z + 5.8, y=0)
        wall = levelled("WALL_SAFETY_00")
        length = max(np.ptp(p["vertices"][:, 0]) for p in wall)
        self.put(wall, 0, (self.half + PIT_LANE_Z - 2.3) / 2 + 0.2, y=0)
        z = (self.half + PIT_LANE_Z - 2.3) / 2 + 0.2
        for side in (-0.25, 0.25):
            rows = np.array([[[x, y, z + side] for y in (-0.5, 3)] for x in np.arange(-length / 2, length / 2 + 0.1, 19.5)])
            self.add_solid("barrier_pit", sheet(rows, np.zeros(rows.shape[:2] + (2,))))
        steps = np.arange(-length / 2, length / 2, 4.0)
        for side in (-1, 1):
            points = np.c_[steps, np.full(len(steps), z + side * 0.2)]
            self.rail(points, np.tile([0.0, float(side)], (len(steps), 1)), np.zeros(len(steps)), range(len(steps) - 1))
        gantry = centred([k for k in KIT if k.startswith(("STARTLIGHTS", "Semaphore"))])
        arm = centred(["BANNER_BASE_EXTENSION004"])
        for i in range(-2, 3):
            self.put(arm, 162, i * 5.7, y=5.6)
        self.put(gantry, 162, 0, y=4.3)
        for z in (-self.half - 5.5, 14.8):
            self.put(centred(["BANNER_BASE003"]), 162, z, y=-0.3)
        for i in range(self.spec["stands"]):
            self.put(centred([stands()[i % 6]]), 130 - 29.2 * i, -self.half - 13.5, y=0)
        self.put(centred(["START_TOWER001"]), 151, -self.half - 10.5, y=0)
        cars, big = variants("CAR_"), variants("TRUCK_") + variants("MOTORHOME_")
        for x in np.arange(-GARAGES - 50, GARAGES + 50, 6.5):
            if self.rng.random() < 0.55:
                self.put(centred([cars[self.rng.integers(len(cars))]]), x, GARAGE_Z + 52, self.rng.uniform(-0.05, 0.05), y=0)
            if self.rng.random() < 0.4:
                self.put(centred([big[self.rng.integers(len(big))]]), x, GARAGE_Z + 32, self.rng.uniform(-0.04, 0.04), y=0)
        for x in np.arange(-GARAGES - 40, GARAGES + 41, 40):
            self.put(centred(["FLOODLIGHT001"]), x, GARAGE_Z + 59, y=0)
        self.put(centred(variants("AMBULANCE")[:1]), GARAGES + 14, GARAGE_Z + 2, 0.4)

    def build_props(self):
        """Marshal posts, boards and screens outside the barrier, near the corners."""
        ring = self.free.buffer(4)
        taken = [self.garages, self.paddock.buffer(5), self.road.buffer(self.half)]
        towers, slabs = variants("MARSHALL_TOWER"), variants("BANNER_LARGE_BASE")
        middle = lambda name: np.vstack([p["vertices"][:, :3] for p in KIT[name]]).mean(0)
        slabs = [[s, min(variants("SPONSOR_4X3"), key=lambda b: np.linalg.norm(middle(b) - middle(s)))] for s in slabs]
        self.spots = []
        n = len(self.path)

        def outside(i, side, extra):
            for d in np.arange(self.half + 4, 60, 1.0):
                spot = self.path[i] + self.right[i] * side * d
                if not ring.contains(Point(spot)):
                    spot = spot + self.right[i] * side * extra
                    clear = all(g.distance(Point(spot)) > 3 for g in taken) and ring.distance(Point(spot)) > extra - 0.5
                    return spot if clear and all(np.hypot(*(spot - o)) > 14 for o, _ in self.spots) else None
            return None

        corners = [r[len(r) // 2] for r in runs(np.abs(self.bend) > 1 / 260) if len(r) > 5]
        for k, i in enumerate(corners):
            side = -np.sign(self.bend[i])
            facing = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
            spot = outside(i, side, 3.0)
            if spot is not None:
                self.put(centred([towers[k % len(towers)]]), *spot, facing)
                self.spots.append((spot, 7))
            if k % 2 == 0:
                spot = outside((i + 9) % n, side, 7.0)
                if spot is not None:
                    self.put(centred([stands()[k % 6]]), *spot, facing + (np.pi if side > 0 else 0))
                    self.spots.append((spot, 20))
            j = (i - 14) % n
            spot = outside(j, side, 1.5)
            if spot is not None and slabs:
                look = np.arctan2(self.ahead[j, 1], -self.ahead[j, 0])
                self.put(centred(slabs[k % len(slabs)]), *spot, look)
                self.spots.append((spot, 6))
        # Houses and tents a little further back.
        homes = variants("HOUSE_B") + variants("HOUSE_A0") + variants("BUILDING_MECHANIC")
        for k in range(self.spec.get("houses", 0)):
            i = self.rng.integers(n)
            side = self.rng.choice([-1, 1])
            spot = outside(i, side, 16 + self.rng.uniform(0, 25))
            if spot is not None and all(np.hypot(*(spot - o)) > 34 for o, _ in self.spots) and not box(-170, -45, 190, 90).contains(Point(spot)):
                self.put(centred([homes[self.rng.integers(len(homes))]]), *spot, self.rng.uniform(0, 6.28), y=self.land.height([spot])[0] - 0.4)
                self.spots.append((spot, 17))

    def build_trees(self):
        wood = self.spec["trees"]
        if not wood["count"]:
            return
        r = self.land.radius - 15
        keep_off = self.free.union(self.paddock).union(self.garages).buffer(wood.get("gap", 6))
        stands = box(-150, -self.half - 22, 175, 0)
        spots, grid = [], {}
        pool = self.rng.uniform(-r, r, (wood["count"] * 40, 2))
        pool = pool[np.hypot(*pool.T) < r] + self.land.centre
        far = self.land.tree.query(pool)[0]
        # Most trees stand where the driver sees them.
        chance = np.clip(1.25 - far / 260, 0.12, 1) * (self.land.wave(pool + 700, 520) > wood["open"])
        pool = pool[self.rng.random(len(pool)) < chance]
        where = shapely.points(pool)
        pool = pool[~shapely.contains(keep_off, where) & ~shapely.contains(stands, where)]
        if "sea" in self.spec:
            pool = pool[self.land.height(pool) > self.spec["sea"] + 1.5]
        for p in pool:
            cell = tuple((p // wood["space"]).astype(int))
            if cell in grid or any(np.hypot(*(p - o)) < s for o, s in getattr(self, "spots", [])):
                continue
            grid[cell] = True
            spots.append(p)
            if len(spots) >= wood["count"]:
                break
        names = {k: variants(k) for k in wood["mix"]}
        shapes = {name: one_sided(name) for group in names.values() for name in group}
        kinds = self.rng.choice(list(wood["mix"]), len(spots), p=np.array(list(wood["mix"].values())) / sum(wood["mix"].values()))
        heights = self.land.height(spots) - 0.15
        for p, kind, y in zip(spots, kinds, heights):
            name = names[kind][self.rng.integers(len(names[kind]))]
            self.put(shapes[name], *p, self.rng.uniform(0, 6.28), y, self.rng.uniform(0.75, 1.2) * wood.get("size", 1.0))
        print(f"  {len(spots)} trees")

    # --- output ---
    own = {}

    def extra(self, writer):
        """More nodes from a subclass; returns their triangle count."""
        return 0

    def facts(self):
        """Fields of track.json that a subclass changes."""
        return {}

    glow = {}
    even = ()          # see-through pictures that already have their colour everywhere

    def light(self, name, image):
        """A picture of what shines at night and how much of it, or None."""
        return None

    def finish(self, name, image):
        return image

    def line(self):
        return np.c_[self.path[:, 0], self.heights, self.path[:, 1]]

    def package(self, source, output):
        kinds = {LOOK[m["name"]][0]: (i, m["name"]) for i, m in enumerate(source.doc["materials"]) if m["name"] in LOOK}
        writer, total = TrackWriter(), 0
        paint = self.spec.get("paint", {})
        for name, parts in self.visual.items():
            alpha, rough, longest, cell = None, 1.0, 1024, 250
            if name in self.own:
                image, alpha, rough, cell = self.own[name]
            elif name in ("ASPHALT", "KERB"):
                index = kinds["ASPHALT"][0]
                image = source_image(source, index).convert("RGB")
                image = asphalt(image) if name == "ASPHALT" else image
            elif name in self.spec["images"]:
                image = self.spec["images"][name]()
                cell = 6000
            else:
                index, original = kinds[name]
                _, longest, _, cell, alpha, rough = LOOK[original]
                image = source_image(source, index)
                image = boards(image, self.spec["name"]) if name == "SPONSOR_BOARDS" else image
                image = leafy(image.resize((2048, 512))) if name == "TREES" else image
            image = shrink(image, longest) if name in self.even else bleed(shrink(image.convert("RGBA"), longest)) if alpha else shrink(image.convert("RGB"), longest)
            label = self.spec.get("labels", {}).get(name, name)
            if name in paint:
                image = paint[name](image)
            image = self.finish(name, image)
            if name.startswith("TREES_"):          # fewer shades pack to half the size and nobody sees it in leaves
                shades = np.asarray(image).copy()
                shades[..., :3] = shades[..., :3] & 0xF0 | 8
                shades[..., 3] = np.where(shades[..., 3] > 230, 255, shades[..., 3] & 0xE0)
                image = Image.fromarray(shades)
            material = {"name": label, "doubleSided": not name.startswith(("TREES", "SCRIM")), "pbrMetallicRoughness": {
                "baseColorTexture": writer.texture(image, 86), "metallicFactor": 0.0, "roughnessFactor": 0.2 if name == "SEA" else rough}}
            if alpha:
                material["alphaMode"] = alpha
                if alpha == "MASK":
                    material["alphaCutoff"] = 0.4
            if name in self.glow:
                material.update(emissiveTexture=dict(material["pbrMetallicRoughness"]["baseColorTexture"]), emissiveFactor=[self.glow[name]] * 3)
            lit = self.light(name, image)
            if lit:
                material.update(emissiveTexture=writer.texture(lit[0], 80), emissiveFactor=[lit[1]] * 3)
            writer.doc["materials"].append(material)
            whole = merge(parts)
            heavy = len(whole["faces"]) > 20000          # small pieces save triangles, big ones save draw calls
            for key, piece in cells(whole, min(cell * (min(self.CELL, 0.9) if heavy else self.CELL), 6000)):
                writer.mesh(f"{label}_{key}", piece, len(writer.doc["materials"]) - 1)
                total += len(piece["faces"])
        total += self.extra(writer)
        solid = TrackWriter()
        for tag, parts in self.solid.items():
            part = merge(parts)
            part["vertices"] = np.hstack([part["vertices"], np.zeros((len(part["vertices"]), 5))])
            solid.mesh("COL_" + tag, weld(part))
        line = self.line()
        closed = np.vstack([line, line[:1]])
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        lane = struct.pack("<iiii", 7, len(line), 0, 0)
        for i, p in enumerate(line):
            lane += struct.pack("<ffffi", *p, at[i], i)
        pit_line = self.lane[(np.abs(self.lane[:, 0]) < 236)]
        pit_line = pit_line[::max(1, len(pit_line) // 80)]
        info = {
            "schema": 1, "name": self.spec["name"], "author": "RCC Design (parts)", "source": "Sketchfab", "source_format": "glb", "source_rights": "CC BY 4.0",
            "spawn": [144.0, RIDE, 2.6], "forward": [1.0, 0.0, 0.0], "length_m": round(float(at[-1]), 1),
            "pit": {"line": [[round(float(x), 2), RIDE, round(float(z), 2)] for x, z in pit_line],
                    "box": [round(float(pit_line[len(pit_line) // 2][0]), 2), RIDE, round(float(pit_line[len(pit_line) // 2][1]), 2)],
                    "half_width": 3.5, "boxes": [[float(x), RIDE, PIT_BOX_Z] for x in self.boxes()]},
            "mobile_profile": "static-1024-hd-v1", "texture_max_px": 1024, "visual_triangles": total,
        }
        info.update(self.facts())
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.writestr("track.json", json.dumps(info, indent=1))
            z.writestr("visual.glb", writer.data())
            z.writestr("physics.glb", solid.data())
            z.writestr("fast_lane.ai", lane)
        print(f"  {self.spec['name']}: lap {at[-1]:.0f} m, climb {np.ptp(self.heights):.0f} m, {total} triangles, {len(writer.doc['meshes'])} meshes, {output.stat().st_size / 1e6:.1f} MB")

    def plan(self, path):
        """The layout seen from above, for checking."""
        size = 1100
        low = self.path.min(0) - 80
        scale = size / (np.ptp(self.path, axis=0).max() + 160)
        image = Image.new("RGB", (size, size), "#3b5a33")
        draw = ImageDraw.Draw(image)

        def fill(shape, colour):
            for g in lines_of(shape):
                draw.polygon([tuple((np.array(c) - low) * scale) for c in g.exterior.coords], fill=colour)
                for hole in g.interiors:
                    draw.polygon([tuple((np.array(c) - low) * scale) for c in hole.coords], fill="#3b5a33")
        fill(self.free, "#6c9a4f")
        for hole in self.free.interiors:
            draw.polygon([tuple((np.array(c) - low) * scale) for c in hole.coords], fill="#3b5a33")
        for shape, colour in ((self.gravel, "#d8b777"), (self.paddock, "#777777"), (self.garages, "#aa4444")):
            fill(shape, colour)
        for i in range(len(self.path)):
            a, b = self.path[i], self.path[(i + 1) % len(self.path)]
            draw.line([tuple((a - low) * scale), tuple((b - low) * scale)], fill="#222222", width=max(3, int(self.half * 2 * scale)))
        draw.line([tuple((p - low) * scale) for p in self.lane], fill="#5577ff", width=3)
        image.save(path)


def main():
    source = load_kit(Path(sys.argv[1]))
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for key in sys.argv[3:] or CIRCUITS:
        print(key)
        circuit = Circuit(key, CIRCUITS[key])
        circuit.plan(output / (key + ".png"))
        circuit.build_road()
        circuit.build_land()
        circuit.build_horizon()
        circuit.build_barriers()
        circuit.build_pits()
        circuit.build_props()
        circuit.build_trees()
        circuit.package(source, output / (key + ".zip"))


if __name__ == "__main__":
    main()
