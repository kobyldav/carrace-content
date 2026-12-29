"""Build circuits that follow real ones: layout, heights, buildings and woods from open maps.

Usage: python tools/build_real_circuits.py <realistic_race_track_rowan_park.glb> <output folder> [key ...]

The map of each circuit is maps/<key>.json.gz (made by pack_map.py): OpenStreetMap
and Overture Maps data (ODbL) with heights from Terrain Tiles. What a map does not
show (widths, run-off, stands, banner slots) is in real_circuits.py, by distance
along the lap in metres. Trees, props and ground textures come from Rowan Park by
RCC Design (CC BY 4.0); everything else is drawn by scenery.py.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import triangle
from PIL import Image
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, map_coordinates
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

import detail as dt
import scenery as sc
import props
import trackside as ts
import venue as vn
from build_circuits import KIT, LOOK, STEP, Circuit, centred, leafy, levelled, lines_of, load_kit, one_sided, runs, sheet, smoothstep, upright, variants
from build_rowan_park import RIDE, merge
from glb_car import coarse
from build_rowan_park import source_image
from measured import KERBS, PAINT, Measured, Residual
from real_circuits import REAL

MAPS = Path(__file__).resolve().parent.parent / "maps"
SHAPES = {"8:1": (1024, 128), "4:1": (1024, 256), "1:1": (512, 512)}
ROADS = {"motorway": 11, "trunk": 10, "primary": 8, "secondary": 7, "tertiary": 6.5, "residential": 5.5, "unclassified": 5.5, "service": 5, "unknown": 5, "living_street": 5, "track": 3.2}


def whole(shape):
    return unary_union([g for g in lines_of(shape) if g.geom_type == "Polygon"])


class RealLand:
    """Height of the ground: the map away from the road, the road's own height beside it."""

    def __init__(self, circuit, ground, far):
        self.c, self.ground, self.far = circuit, ground, far
        self.zero, self.exact = 0.0, None
        self.centre, self.radius = np.array(circuit.spec.get("middle", (0, 0)), float), circuit.spec["radius"]

    def raster(self, grid, p):
        at = (p - grid["low"]) / grid["step"]
        return map_coordinates(grid["heights"], at.T, order=1, mode="nearest")

    def natural(self, p):
        inner = smoothstep(self.radius + 150, self.radius - 50, np.hypot(*(p - self.centre).T))
        out = (self.raster(self.ground, p) * inner + self.raster(self.far, p) * (1 - inner)) - self.c.base
        if self.exact:          # measured heights beside the lap correct the coarse map
            change, share = self.exact(p)
            out = out + change * share
        return out

    @property
    def retained(self):
        if not hasattr(self, "held"):
            c, self.held = self.c, []
            rows = c.measured.data.get("retaining", []) if c.measured else []
            for n in c.spec.get("retain_ground", ()):
                r = np.array(rows[n], float)
                base = c.heights[c.tree.query(c.measured.place([0], [0]))[1][0]]
                q, foot, crest = r[:, :2], r[:, 2] + base, r[:, 3] + base
                k = len(q) // 2
                level = np.flatnonzero(np.abs(c.heights - foot[k]) < 5)          # the road at the foot, not one that passes above
                to = c.path[level[np.hypot(*(c.path[level] - q[k]).T).argmin()]] - q[k]
                d = q[min(k + 1, len(q) - 1)] - q[k - 1]
                self.held.append((LineString(q), (np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))], q, foot), crest, np.sign(d[0] * to[1] - d[1] * to[0])))
        return self.held

    @property
    def hillsides(self):
        if not hasattr(self, "legs"):
            c, self.legs = self.c, []
            for m0, m1, m2, m3 in c.spec.get("hillsides", []):
                parts = [c.span(m0, m1), c.span(m2, m3)]
                self.legs.append(([(cKDTree(c.path[k]), c.heights[k]) for k in parts], LineString(np.vstack([c.path[k] for k in parts])).convex_hull, c.half))
        return self.legs

    def dunes(self, p):
        """Low wind-blown ridges with a sharp crest, 0 to 1."""
        x, z = p[:, 0], p[:, 1]
        bend = 26 * np.sin(x / 210 + 1.3) + 17 * np.sin(z / 145)
        ridge = 1 - np.abs(np.sin((z + 0.35 * x + bend) / 62))
        patch = smoothstep(-0.35, 0.8, np.sin(x / 170 + 0.6) * np.cos(z / 230 - 0.4) + 0.4 * np.sin((x - z) / 95))
        return ridge ** 1.6 * patch + 0.12 * np.sin(x / 31) * np.sin(z / 27)

    def height(self, xz):
        c = self.c
        p = np.atleast_2d(np.asarray(xz, float))
        distance, index = c.near_tree.query(p, k=8)
        weight = 1 / (distance + 0.3) ** 2
        road = (weight * c.near_heights[index]).sum(1) / weight.sum(1)
        for sides, hull, half in self.hillsides:          # one even slope from the lower to the higher leg of a hairpin
            (far_a, a), (far_b, b) = (tree.query(p) for tree, _ in sides)
            share = np.clip((far_a - half - 3) / np.maximum(far_a + far_b - 2 * half - 6, 1), 0, 1)
            count = shapely.contains(hull, shapely.points(p)) * smoothstep(95, 70, far_a + far_b) * smoothstep(half + 1.5, half + 5, distance[:, 0])
            road = road + (sides[0][1][a] * (1 - share) + sides[1][1][b] * share - road) * count
        away = smoothstep(c.spec.get("bank", (13, 60))[0], c.spec.get("bank", (13, 60))[1], distance[:, 0])
        out = road * (1 - away) + self.natural(p) * away
        if dunes := c.spec.get("dunes"):
            out = out + self.dunes(p) * dunes * smoothstep(28, 105, distance[:, 0]) * smoothstep(self.radius, self.radius - 180, np.hypot(*(p - self.centre).T))
        flat = smoothstep(2 if c.own_level() else 35, 0, shapely.distance(c.level_zone, shapely.points(p)))
        flat = np.where(flat < 1, flat * smoothstep(3, 16, distance[:, 0]), flat)          # beside a road that passes close by, the road decides
        out = out * (1 - flat) + (c.level + (p[:, 0] * c.grade if c.own_level() else c.rise(p[:, 0], p[:, 1]))) * flat
        if c.own_level() and hasattr(c, "wall_z"):          # between the road and the pit wall the road's height, the step is hidden in the wall
            x0, x1 = c.wall_ends
            along = np.clip(np.minimum(p[:, 0] - x0 + 6, x1 + 6 - p[:, 0]) / 6, 0, 1) * (p[:, 1] * c.side > 5)
            out = out + (c.road_y(p[:, 0], c.side * c.half) - out) * along * smoothstep(c.wall_z + 0.75, c.wall_z + 0.3, p[:, 1] * c.side)
        for wall, foot, crest, front in self.retained:          # level ground up to the foot of a stone wall, and behind it as high as its crest
            here = shapely.points(p)
            far = shapely.distance(wall, here)
            near = np.flatnonzero(far < 34)
            if not len(near):
                continue
            at = shapely.line_locate_point(wall, here[near])
            k = np.clip(np.searchsorted(foot[0], at) - 1, 0, len(foot[0]) - 2)
            a, b = foot[1][k], foot[1][k + 1]
            side = ((b - a)[:, 0] * (p[near] - a)[:, 1] - (b - a)[:, 1] * (p[near] - a)[:, 0]) * front
            beside = (at > 0.5) & (at < wall.length - 0.5)
            low, high = np.interp(at, foot[0], foot[2]), np.interp(at, foot[0], crest)
            clear = smoothstep(0.5, 4, distance[near, 0] - c.half)
            before = np.minimum(out[near], np.maximum(low, road[near] * (1 - clear) + low * clear) + 0.12 * np.maximum(far[near] - 12, 0))
            behind = np.maximum(out[near], high - 0.15 - 0.6 * far[near])
            out[near] = np.where(beside & (side > 0), before, np.where(beside & (far[near] < 14), behind, out[near]))
        for pond, level in c.ponds:
            wet = shapely.distance(pond, shapely.points(p))
            out = np.where(wet < 12, np.minimum(out, level - 1.2 + 1.4 * smoothstep(0, 12, wet)) * smoothstep(12, 6, wet) + out * (1 - smoothstep(12, 6, wet)), out)
        if c.deck.any():
            under = shapely.contains(c.bridge.buffer(-0.4), shapely.points(p))
            out = np.where(under, np.minimum(out, c.heights[c.deck].min() - 1.7), out)
        return out


def sideways(part, aside):
    """Every point [x, z] in nested lists, moved to the left."""
    if isinstance(part, list):
        if len(part) == 2 and all(isinstance(v, (int, float)) for v in part):
            return [part[0], part[1] - aside]
        return [sideways(p, aside) for p in part]
    return part


class RealCircuit(ts.Trackside, dt.Details, Circuit):
    CELL = 1.7          # few triangles, so fewer and larger pieces

    def __init__(self, key, spec):
        self.key, self.spec = key, dict({"images": {}, "sea": None}, **spec)
        self.rng = np.random.default_rng(spec.get("seed", 1))
        self.map = json.loads(gzip.decompress((MAPS / f"{key}.json.gz").read_bytes()))
        for name in {"ground", "far", "peaks"} & set(self.map):
            self.map[name]["heights"] = np.array(self.map[name]["heights"])
        if aside := self.spec.get("aside"):          # the middle of the main straight lies this far to the right of the line on the map
            for name, part in self.map.items():
                if name in ("ground", "far"):
                    part["low"][1] -= aside
                else:
                    self.map[name] = sideways(part, aside)
        self.half = spec["width"] / 2
        self.visual, self.solid, self.slots, self.own = {}, {}, {}, self.materials()
        self.find_lap()
        self.own["LED_SCREEN"] = (vn.video(self.path, spec["name"]), None, 0.5, 400)
        self.shape_ground()

    # --- the lap ---
    def find_lap(self):
        raw = np.array(self.map["lap"])
        if spec_shift := self.spec.get("lap_fix"):
            raw = spec_shift(raw)
        raw = raw[np.r_[True, np.hypot(*np.diff(raw, axis=0).T) > 0.5]]
        if np.hypot(*(raw[0] - raw[-1])) > 0.5:
            raw = np.vstack([raw, raw[:1]])

        def even(points, step):
            closed = np.vstack([points, points[:1]])
            at = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
            to = np.linspace(0, at[-1], round(at[-1] / step), endpoint=False)
            return np.c_[np.interp(to, at, closed[:, 0]), np.interp(to, at, closed[:, 1])]
        path = even(raw[:-1], 1.0)
        # Round off the corners of the map's polyline without cutting the bends short.
        size = self.spec.get("smooth", 7)
        soft = gaussian_filter1d(path, size, axis=0, mode="wrap")
        path = soft + gaussian_filter1d(path - soft, size, axis=0, mode="wrap")
        path = self.fair(path)
        # A map draws a hairpin with few points; keep its bend above the tightest real radius, or its inside is a sharp corner.
        drawn = path.copy()
        for _ in range(400):
            path = even(path, 1.0)          # smoothing draws the points together
            way = np.roll(path, -4, 0) - np.roll(path, 4, 0)
            turn = np.arctan2(way[:, 1], way[:, 0])
            bend = np.abs(np.angle(np.exp(1j * (np.roll(turn, -4) - np.roll(turn, 4))))) / 8
            sharp = gaussian_filter1d((bend > 1 / self.spec.get("tightest", 17)).astype(float), 9, mode="wrap")
            if sharp.max() < 0.01:
                break
            path += (gaussian_filter1d(path, 5, axis=0, mode="wrap") - path) * np.clip(sharp * 2, 0, 1)[:, None]
        print(f"  hairpins opened by up to {cKDTree(path).query(drawn)[0].max():.1f} m")
        a, b = self.spec["pit_straight"]
        reach = self.spec.get("pit_ease", 90)
        ease = smoothstep(a - reach, a, path[:, 0]) * smoothstep(b + min(reach, 90), b, path[:, 0]) * (np.abs(path[:, 1]) < 12)
        path[:, 1] *= 1 - ease
        path = even(path, STEP)
        first = np.argmin(np.hypot(path[:, 0] - self.spec["start"] + 6, path[:, 1]))
        self.path = np.roll(path, -first, 0)
        file = MAPS / f"{self.key}.measured.json"
        self.measured = Measured(file, self.path, STEP) if file.exists() else None
        if self.measured and (aside := self.spec.get("aside")):
            for name in ("areas", "lines", "stands", "posts", "woods", "trees", "pitwalls"):
                if name in self.measured.data:
                    part = self.measured.data[name]
                    self.measured.data[name] = {**part, "shapes": sideways(part["shapes"], aside)} if name == "woods" else [[kind, x, z - aside, *rest] for kind, x, z, *rest in part] if name == "trees" else sideways(part, aside)
            for spot in self.measured.data.get("terrain", []) + self.measured.data.get("lane", []) + self.measured.data.get("lane_at", []):
                spot[1] -= aside
        wide = self.true_edges() if self.measured and "edges" in self.measured else None
        n = len(self.path)
        ahead = np.roll(self.path, -1, 0) - np.roll(self.path, 1, 0)
        self.ahead = ahead / np.hypot(*ahead.T)[:, None]
        self.right = np.c_[-self.ahead[:, 1], self.ahead[:, 0]]
        heading = np.unwrap(np.arctan2(self.ahead[:, 1], self.ahead[:, 0]))
        self.bend = gaussian_filter1d(np.angle(np.exp(1j * (np.roll(heading, -1) - np.roll(heading, 1)))) / (2 * STEP), 1.5, mode="wrap")
        self.base = 0.0
        self.land = RealLand(self, self.map["ground"], self.map["far"])
        raw = self.land.raster(self.map["ground"], self.path)
        soft = gaussian_filter1d(raw, self.spec.get("height_smooth", 11), mode="wrap")
        if self.measured and "heights" in self.measured:
            exact = self.measured.along("heights", self.measured.lap(self.path))[:, 0]
            self.land.zero = np.median(raw - exact)
            soft = gaussian_filter1d(exact, self.spec.get("height_fine", 1.5), mode="wrap") + self.land.zero
        zone = (np.abs(self.path[:, 1]) < 3) & (self.path[:, 0] > a) & (self.path[:, 0] < b)
        self.grade, self.level = np.polyfit(self.path[zone, 0], soft[zone], 1)
        ease = smoothstep(a - 110, a, self.path[:, 0]) * smoothstep(b + 110, b, self.path[:, 0]) * (np.abs(self.path[:, 1]) < 60)
        ease = gaussian_filter1d(ease, 3, mode="wrap")
        ease[zone] = 1
        if self.own_level():          # the pits lie at their own height, the main straight keeps its real shape
            self.level = soft[np.hypot(*self.path.T).argmin()]
        else:
            if self.spec.get("true_straight"):          # the straight at the pits rises and falls as measured, all beside it follows
                ease[:] = 0
            soft = soft * (1 - ease) + (self.level + self.grade * self.path[:, 0]) * ease
        self.base = self.level
        self.level = 0.0
        self.heights = soft - self.base
        if self.own_level():
            garage, spots = self.spec["garages"], self.measured.rows("lane")
            near = (np.abs(spots[:, 0] - garage["middle"]) < garage["bays"] * garage["bay"] / 2) & (np.abs(spots[:, 1]) < 45)
            self.grade, self.level = np.polyfit(spots[near, 0], spots[near, 2] + self.land.zero - self.base, 1)
            print(f"  the pits lie {self.level:.2f} m from the main straight, slope {self.grade:.4f}")
        for m0, m1, change in self.spec.get("height_fix", []):
            at = np.arange(n) * STEP
            self.heights += change * smoothstep(m0, (m0 + m1) / 2, at) * smoothstep(m1, (m0 + m1) / 2, at)
        self.length = n * STEP
        # The road is wider in some places. All that lies beside it is measured in this vector, so it moves along.
        at = np.arange(n) * STEP
        self.unit = self.right
        if wide is None:
            wide = self.listed_widths(at)
        self.wide = wide
        self.right = self.unit * wide[:, None]
        self.tilt = self.banking()
        self.profile = None
        if self.spec.get("true_straight"):
            near = np.flatnonzero((np.abs(self.path[:, 1]) < 9) & (self.path[:, 0] > a - 130) & (self.path[:, 0] < b + 130) & (np.abs(self.ahead[:, 0]) > 0.9))
            near = near[np.argsort(self.path[near, 0])]
            self.profile = self.path[near, 0], self.heights[near], self.tilt[near] * np.sign(self.unit[near, 1])
        self.deck = np.zeros(n, bool)
        if cross := self.spec.get("crossing"):
            self.find_crossing(cross)

    def true_edges(self):
        """Put the road between the measured white lines; returns its width as a share of the usual one."""
        n = len(self.path)
        left, right = self.measured.along("edges", np.arange(n) * STEP).T
        middle, wide = (left + right) / 2, (right - left) / 2 / self.half
        a, b = self.spec["pit_straight"]          # the main straight stays where the pits expect it
        level = smoothstep(a - 60, a, self.path[:, 0]) * smoothstep(b + 60, b, self.path[:, 0]) * (np.abs(self.path[:, 1]) < 12)
        if self.own_level():          # the pits have their own place there, so the straight may bend a little as it really does
            level = np.zeros(n)
        moved = self.path + self.measured.unit * (middle * (1 - level))[:, None]
        closed = np.vstack([moved, moved[:1]])
        at = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
        to = np.linspace(0, at[-1], round(at[-1] / STEP), endpoint=False)
        self.path = np.c_[np.interp(to, at, closed[:, 0]), np.interp(to, at, closed[:, 1])]
        self.path = gaussian_filter1d(self.path, 1.0, axis=0, mode="wrap")
        return np.interp(to, at, np.r_[wide, wide[0]])

    def rise(self, x, z=None):
        """Height of the straight at the pits: at the edge on their side, or as far across as z says."""
        if self.profile is None:
            return x * self.grade
        along, high, lean = self.profile
        z = self.side * self.half if z is None else np.clip(z, -self.half, self.half)
        return np.interp(x, along, high) + np.interp(x, along, lean) * z

    def listed_widths(self, at):
        wide = np.ones(len(at))
        for m0, m1, factor in self.spec.get("widths", []):
            wide = np.where((at >= m0) & (at <= m1), factor, wide)
        level = smoothstep(30, 90, self.apart_from_pits())
        if cross := self.spec.get("crossing"):
            for k in ("over", "under"):
                level = level * smoothstep(60, 120, np.abs((at - cross[k] + self.length / 2) % self.length - self.length / 2))
        return 1 + (gaussian_filter1d(wide, 9, mode="wrap") - 1) * level

    @staticmethod
    def fair(path, stiff=3e6, slack=2.0):
        """Bends as a road is really laid: the curvature grows and falls evenly instead of jumping at the map's corner points."""
        n = len(path)
        third = sparse.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n, n), format="lil")
        for i in range(3):
            for j, v in enumerate((-1, 3, -3, 1)):
                third[n - 1 - i, (n - 1 - i + j) % n] = v
        third = sparse.csc_matrix(third)
        solve = splu(sparse.csc_matrix(sparse.eye(n) + stiff * third.T @ third)).solve
        fair = np.c_[solve(path[:, 0]), solve(path[:, 1])]
        rest = (path - fair) * 0.6
        fair += np.c_[solve(rest[:, 0]), solve(rest[:, 1])]
        off = path - fair          # not farther from the map than the map is exact
        far = np.hypot(*off.T)
        print(f"  road laid out within {far.max():.1f} m of the map")
        back = gaussian_filter1d(np.clip(1 - slack / np.maximum(far, 1e-9), 0, 1), 12, mode="wrap")
        return fair + off * back[:, None]

    def banking(self):
        """Rise of the road per metre to the right: every bend leans a little to its inside, some much more."""
        n = len(self.path)
        at = np.arange(n) * STEP
        bend = gaussian_filter1d(self.bend, 6, mode="wrap")
        lean = np.clip(np.abs(bend) / (1 / 120), 0, 1) * self.spec.get("camber", 0.025)
        for m0, m1, slope in self.spec.get("banked", []):
            inside = (at >= m0) & (at <= m1)
            lean = np.where(inside, slope * np.clip(np.abs(bend) / (1 / 200), 0, 1), lean)
        exact = self.measured and "cross" in self.measured
        level = np.ones(n) if self.own_level() or self.spec.get("true_straight") else smoothstep(40, 120, self.apart_from_pits())
        if cross := self.spec.get("crossing"):          # the bridge stays level
            for k in ("over", "under"):
                level = level * smoothstep(40, 110, np.abs((at - cross[k] + n * STEP / 2) % (n * STEP) - n * STEP / 2))
        if exact:
            slope = self.measured.along("cross", self.measured.lap(self.path))[:, 0] / 100
            return gaussian_filter1d(slope * level, self.spec.get("camber_fine", 2), mode="wrap") * self.wide
        return gaussian_filter1d(-np.sign(bend) * lean * level, 7, mode="wrap")

    @property
    def start_line(self):
        """Where the line and the grid are painted; "start" alone says where the metres of the lap begin."""
        return self.spec.get("line", self.spec["start"])

    def own_level(self):
        """The heights of the pit lane were measured, so that it need not lie as high as the main straight."""
        return bool(self.measured and "lane" in self.measured)

    def pit_y(self, x):
        return self.level + np.asarray(x, float) * self.grade if self.own_level() else self.rise(np.asarray(x, float))

    def road_y(self, x, z=None):
        """Height of the main straight at x, z metres beside its middle."""
        if not self.own_level():
            return self.rise(np.asarray(x, float), z)
        if not hasattr(self, "straight_table"):
            on = np.flatnonzero((np.abs(self.path[:, 1]) < 4) & (np.abs(self.ahead[:, 1]) < 0.2))
            on = on[np.argsort(self.path[on, 0])]
            self.straight_table = self.path[on, 0], self.heights[on], self.tilt[on] * np.sign(self.right[on, 1]) / np.hypot(*self.right[on].T)
        a, high, lean = self.straight_table
        z = 0.0 if z is None else z
        return np.interp(x, a, high) + np.interp(x, a, lean) * z

    def apart_from_pits(self):
        """How far along the lap a point is from the level straight at the pits."""
        a, b = self.spec["pit_straight"]
        n = len(self.path)
        level = np.flatnonzero((np.abs(self.path[:, 1]) < 3) & (self.path[:, 0] > a) & (self.path[:, 0] < b))
        steps = np.abs(np.arange(n)[:, None] - level[None, ::4])
        return np.minimum(steps, n - steps).min(1) * STEP

    def out(self, index, distance):
        """Points beside the middle of the road. Up to half the usual width the distance follows the real width, beyond the edge it is in metres."""
        distance = np.asarray(distance, float)
        size = np.abs(distance)
        real = np.sign(distance) * (np.minimum(size, self.half) * self.wide[index] + np.maximum(size - self.half, 0))
        return self.path[index] + self.unit[index] * np.reshape(real, np.shape(real) + (1,))

    def offset(self, index, distance, lift=0.0):
        p = self.out(index, np.broadcast_to(np.reshape(distance, -1), np.shape(index)))
        rows = np.c_[p[:, 0], self.heights[index] + lift, p[:, 1]]
        rows[:, 1] += self.tilt[index] * np.clip(np.reshape(distance, -1), -self.half, self.half)
        return rows

    def find_crossing(self, cross):
        """Where the lap crosses itself: lift one road, lower the other, and cut the bridge out of the ground."""
        a, b = (self.span(cross[k] - 120, cross[k] + 120) for k in ("over", "under"))
        apart = np.hypot(*(self.path[a][:, None] - self.path[b][None]).transpose(2, 0, 1))
        i, j = np.unravel_index(apart.argmin(), apart.shape)
        i, j, n = a[i], b[j], len(self.path)
        missing = cross.get("clear", 7.2) - (self.heights[i] - self.heights[j])
        away = lambda k: np.abs((np.arange(n) - k + n // 2) % n - n // 2) * STEP
        for k, share in ((i, missing * 0.45), (j, -missing * 0.55)):
            self.heights += share * smoothstep(cross.get("ease", 170), 25, away(k))
        self.deck = away(i) <= cross["span"] / 2
        self.over = (i * STEP + cross["span"] / 2, i * STEP - cross["span"] / 2)

    def at(self, metre):
        return int(round(metre / STEP)) % len(self.path)

    def span(self, m0, m1):
        if m1 < m0:
            m1 += self.length
        return np.arange(round(m0 / STEP), round(m1 / STEP) + 1) % len(self.path)

    def strip(self, m0, m1, side, inner, outer):
        """The ground beside the road from m0 to m1. inner and outer may be arrays along it."""
        index = self.span(m0, m1)
        inner, outer = (self.out(index, side * np.broadcast_to(np.asarray(v, float), len(index))) for v in (inner, outer))
        pieces = []
        for i in range(len(index) - 1):
            quad = Polygon([inner[i], inner[i + 1], outer[i + 1], outer[i]])
            pieces.append(quad if quad.is_valid else quad.convex_hull)
        return unary_union(pieces)

    def zone(self, m0, m1, side, depth, gap=1.5, lead=0.35, tail=0.15):
        """Run-off that opens towards the outside of a bend and closes again."""
        t = np.linspace(0, 1, len(self.span(m0, m1)))
        shape = np.sqrt(np.clip(np.minimum(t / max(lead, 1e-3), (1 - t) / max(tail, 1e-3)), 0, 1))
        return self.strip(m0, m1, side, self.half + gap, self.half + gap + 1 + depth * shape)

    # --- the pit exit below the road ---
    TRENCH = 3.9

    def find_underpass(self, under):
        """Where the pit lane crosses the lap: how deep it runs, and which part of the cutting lies open."""
        line = LineString(self.lane)
        t = np.r_[0, np.cumsum(np.hypot(*np.diff(self.lane, axis=0).T))]
        a, b = under["near"]
        cross = line.intersection(LineString(self.path[self.span(a, b)]))
        middle = line.project(cross if cross.geom_type == "Point" else cross.geoms[0])
        steps = np.arange(middle - under["down"], middle + under["up"] + 0.1, 2.0)
        points = np.array([line.interpolate(v).coords[0] for v in steps])
        close = np.flatnonzero(shapely.distance(self.road, shapely.points(points)) < self.TRENCH + 2.6)
        close = close[np.abs(steps[close] - middle) < 40]
        first, last = steps[close[0]] - 2, max(steps[close[-1]] + 2, middle + under["cover"])
        dip = lambda v: under["depth"] * smoothstep(steps[0], first - 4, v) * smoothstep(steps[-1], last + 4, v)
        self.dip = dip(t)
        go = np.gradient(points, axis=0)
        go /= np.linalg.norm(go, axis=1, keepdims=True)
        self.cutting = {"points": points, "out": np.c_[-go[:, 1], go[:, 0]], "dip": dip(steps), "covered": (steps >= first) & (steps <= last), "along": steps}
        part = lambda run: Polygon(np.vstack([points[run] + self.cutting["out"][run] * self.TRENCH, (points[run] - self.cutting["out"][run] * self.TRENCH)[::-1]])).buffer(0)
        i, j = np.flatnonzero(self.cutting["covered"])[[0, -1]]
        self.dig = unary_union([part(np.arange(0, i + 1)), part(np.arange(j, len(steps)))])
        lid = part(np.arange(i, j + 1))
        self.pit = self.pit.difference(lid.buffer(0.02)).union(self.dig)
        print(f"  pit exit below the road at {middle:.0f} m of the lane, covered for {last - first:.0f} m, {self.dig.intersection(self.road).area:.1f} m2 of road cut")

    def build_underpass(self):
        c = self.cutting
        p, out, covered = c["points"], c["out"], c["covered"]
        half, high, n = self.TRENCH, 4.25, len(p)
        level = self.lane_height[cKDTree(self.lane).query(p)[1]]
        level = gaussian_filter1d(level, 1.5, mode="nearest")
        rim = {s: self.land.height(p + out * s * (half + 0.2)) for s in (-1, 1)}
        u = (c["along"] - c["along"][0])
        def skin(material, run, profile, v, scale=8.0, solid=None):
            rows = np.stack([np.c_[p[run, 0] + out[run, 0] * o, y[run] if np.ndim(y) else np.full(len(run), y), p[run, 1] + out[run, 1] * o] for o, y in profile], 1)
            sheet_ = sheet(rows, np.stack(np.broadcast_arrays((u[run] / scale)[:, None], np.array(v, float)[None]), -1))
            if material:
                self.add(material, sheet_)
            if solid:
                self.add_solid(solid, sheet_)
        whole_ = np.arange(n)
        floor = np.stack([np.c_[p[:, 0] + out[:, 0] * o, level, p[:, 1] + out[:, 1] * o] for o in (-half, half)], 1)
        floor = upright(sheet(floor, floor[:, :, [0, 2]] * 0.33))
        self.add("ASPHALT_PLAIN", floor)
        self.add_solid("asphalt_pit", floor)
        inside = np.flatnonzero(covered)
        for s in (-1, 1):
            skin("STAND_CONCRETE", inside, [(s * half, level - 0.2), (s * half, level + high)], [0, 1.2], 4)
            skin("WALL_PAINT", inside, [(s * (half - 0.02), level), (s * (half - 0.02), level + 1.0)], [1.0, 0.03])
            skin(None, inside, [(s * half, level - 0.4), (s * half, level + high)], [0, 1], solid="barrier_walls")
            skin("TUNNEL_LIGHT", inside, [(s * 2.5 - 0.16, level + high - 0.05), (s * 2.5 + 0.16, level + high - 0.05)], [0, 1], 4)
            for run in (np.arange(0, inside[0] + 1), np.arange(inside[-1], n)):          # open cutting: a wall with a parapet
                edge = rim[s]
                skin("STAND_CONCRETE", run, [(s * half, np.minimum(level, edge) - 0.2), (s * half, edge + 0.02)], [0, 1.2], 4)
                skin("WALL_PAINT", run, [(s * half, edge), (s * half, edge + 1.05), (s * (half + 0.35), edge + 1.05), (s * (half + 0.4), edge - 0.4)], [1.0, 0.03, 0.0, 0.7])
                skin(None, run, [(s * half, np.minimum(level, edge) - 0.4), (s * half, edge + 3.0)], [0, 1], solid="barrier_walls")
                for name, parts in vn.catch_fence(p[run] + out[run] * s * (half + 0.2), edge[run], out[run] * -s, 2.4, 1.0).items():
                    for part in parts:
                        self.add(name, part)
        skin("STAND_CONCRETE", inside, [(-half, level + high), (half, level + high)], [0, 2], 4)
        for i in inside[[0, -1]]:          # portals
            yaw = np.arctan2(-c["out"][i, 0], -c["out"][i, 1])
            deep, lid = level[i], self.land.height(p[i:i + 1])[0]
            self.drop({"WALL_PAINT": [sc.block([-0.3, high, -half - 0.4], [0.3, lid - deep + 1.05, half + 0.4])]}, *p[i], yaw, deep)
            ends = np.array([[[*(p[i] + out[i] * o)[:1], y, (p[i] + out[i] * o)[1]] for y in (deep + high, lid + 3.0)] for o in (-half, half)])
            self.add_solid("barrier_walls", sheet(ends, np.zeros((2, 2, 2))))

    # --- what lies where ---
    def shape_ground(self):
        spec, half, n = self.spec, self.half, len(self.path)
        lap = self.over if self.deck.any() else (0, self.length)      # the lap as far as it lies on the ground
        self.road = whole(self.strip(*lap, 1, -half, half)).buffer(0.01).buffer(-0.01)
        self.bridge = self.gap = self.tower = Polygon()
        if self.deck.any():
            a, b = self.over
            self.bridge = whole(self.strip(b, a, 1, -half - 1.2, half + 1.2))
            self.gap = unary_union([self.strip(m - 3, m + 3, 1, -half - 0.6, half + 0.6) for m in (a, b)])
        garage = spec["garages"]
        self.side = side = garage.get("side", 1)
        self.front = garage["front"]
        width = garage["bays"] * garage["bay"]
        self.pit_x = garage["middle"]
        self.garages = box(self.pit_x - width / 2, min(side * self.front, side * (self.front + garage["depth"])), self.pit_x + width / 2, max(side * self.front, side * (self.front + garage["depth"])))
        self.lane_z, self.box_z = garage["lane"], garage.get("box", self.front - 3.4)
        self.margin = min(8, garage.get("flat", 8)) if self.own_level() else 8          # how far the concrete goes on past the building, never off the level ground
        # The pit lane follows the map and runs straight past the garages.
        lane = np.array(self.measured.data["lane_at"] if self.measured and "lane_at" in self.measured.data else self.map["pit"], float)
        if fix := spec.get("pit_fix"):
            lane = fix(lane)
        lane = np.array(LineString(lane).segmentize(3).coords)
        far, close = (22, 2) if self.own_level() else (70, 20)          # a measured lane is already where it belongs
        near = smoothstep(self.pit_x - width / 2 - far, self.pit_x - width / 2 - close, lane[:, 0]) * smoothstep(self.pit_x + width / 2 + far, self.pit_x + width / 2 + close, lane[:, 0]) * (np.abs(lane[:, 1]) < 45)
        if spec.get("underpass"):          # beyond the first corner the lane bends back: leave that part as it is
            near[np.argmax(lane[:, 0] > self.pit_x + width / 2 + 45):] = 0
        lane[:, 1] = lane[:, 1] * (1 - near) + side * self.lane_z * near
        self.lane = gaussian_filter1d(lane, 3, axis=0, mode="nearest")
        apron = box(self.pit_x - width / 2 - self.margin, min(side * self.lane_z, side * (self.front + 8)), self.pit_x + width / 2 + self.margin, max(side * self.lane_z, side * (self.front + 8)))
        self.pit = whole(LineString(self.lane).buffer(3.4, cap_style="flat").union(apron).difference(self.road))
        self.dig = Polygon()
        self.dip = np.zeros(len(self.lane))
        if under := spec.get("underpass"):
            self.find_underpass(under)
        # Concrete in front of the garages, asphalt between the pit lane and the main straight.
        self.slabs = box(self.pit_x - width / 2 - self.margin, min(side * (self.box_z - 2.0), side * (self.front + 8)), self.pit_x + width / 2 + self.margin, max(side * (self.box_z - 2.0), side * (self.front + 8)))
        self.strip_ = box(self.pit_x - width / 2 - 14, min(side * half, side * self.lane_z), self.pit_x + width / 2 + 14, max(side * half, side * self.lane_z)).difference(self.road)
        self.pit = (max(lines_of(self.pit), key=lambda g: g.area) if self.dig.is_empty else self.pit).buffer(0)
        # Heights near the road and the pit lane.
        tree = cKDTree(self.path)
        spots = self.measured.rows("terrain") if self.measured and "terrain" in self.measured else np.zeros((0, 3))
        true_ground = lambda q: Residual(q[:, :2], q[:, 2] + self.land.zero - self.base - self.land.natural(q[:, :2]))
        if len(spots):
            self.land.exact = true_ground(spots)
        d, i = tree.query(self.lane)
        beside_road = self.heights[i] + self.tilt[i] * np.clip(((self.lane - self.path[i]) * self.right[i]).sum(1), -half, half)
        ground = self.land.natural(self.lane)
        if self.measured and "heights" in self.measured:          # the coarse map is off by as much here as under the road beside it
            ground = ground + gaussian_filter1d(self.heights - self.land.natural(self.path), 6, mode="wrap")[i] * smoothstep(120, 40, d)
        lane_height = beside_road * smoothstep(30, 12, d) + ground * (1 - smoothstep(30, 12, d))
        inside = (np.abs(self.lane[:, 0] - self.pit_x) < width / 2 + garage.get("level", 40)) & (np.abs(self.lane[:, 1]) < 45)
        self.lane_height = gaussian_filter1d(np.where(inside, self.pit_y(self.lane[:, 0]), lane_height), 6, mode="nearest")
        beside = smoothstep(half + 13, half + 7, d) * ~inside          # where the lane leaves or joins the road it has the road's height
        self.lane_height = beside_road * beside + self.lane_height * (1 - beside)
        if self.own_level():
            known = self.measured.rows("lane")
            real = known[cKDTree(known[:, :2]).query(self.lane)[1], 2] + self.land.zero - self.base
            real = np.where(inside, self.pit_y(self.lane[:, 0]), gaussian_filter1d(real, 2, mode="nearest"))
            free = smoothstep(half + 1.0, half + 5.0, d)
            self.lane_height = gaussian_filter1d(beside_road * (1 - free) + real * free, 2, mode="nearest")
        if spec.get("even_entry"):          # the way in falls and climbs with neither the lap nor the land beside it
            t = np.r_[0, np.cumsum(np.hypot(*np.diff(self.lane, axis=0).T))]
            i, j = np.argmax(d > half + 1.0), np.argmax(inside)
            self.lane_height[i:j] = np.interp(t[i:j], t[[i, j]], self.lane_height[[i, j]])
            self.lane_height[: j + 8] = np.where(d[: j + 8] < half + 0.5, self.lane_height[: j + 8], gaussian_filter1d(self.lane_height, 3, mode="nearest")[: j + 8])
        # Never steeper than a road: on the outside of a bend the nearest piece of the lap can drop within a few metres.
        apart, joined = np.maximum(np.hypot(*np.diff(self.lane, axis=0).T), 0.5), d < half + 0.5
        slope = lambda: np.abs(np.diff(self.lane_height) / apart)
        before = slope().max()
        for _ in range(600):
            steep = slope() > (0.16 if self.own_level() else 0.11)
            if not steep.any():
                break
            near = np.clip(gaussian_filter1d(np.r_[steep, False].astype(float) + np.r_[False, steep], 2) * 2, 0, 1) * ~(joined | inside)
            self.lane_height += near * (gaussian_filter1d(self.lane_height, 1.5, mode="nearest") - self.lane_height)
        print(f"  pit lane slope {before:.2f} -> {slope().max():.2f}")
        offsets = np.linspace(-half, half, 5)
        self.near_points = np.vstack([(self.path + self.right * o)[~self.deck] for o in offsets] + [self.lane])
        self.near_heights = np.r_[np.concatenate([(self.heights + self.tilt * o)[~self.deck] for o in offsets]), self.lane_height]
        if self.own_level():          # the lane is level from side to side, also where the road beside it lies lower
            way = np.gradient(self.lane, axis=0)
            out = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
            clear = d > half + 4.8
            for o in (-3.2, -1.6, 1.6, 3.2):
                self.near_points = np.vstack([self.near_points, (self.lane + out * o)[clear]])
                self.near_heights = np.r_[self.near_heights, self.lane_height[clear]]
        self.lane_height = self.lane_height - self.dip
        self.road_points = 5 * (~self.deck).sum()
        self.near_tree = cKDTree(self.near_points)
        if len(spots):          # next to the pit lane its own height counts
            self.land.exact = None
            self.land.exact = true_ground(spots[cKDTree(self.lane).query(spots[:, :2])[0] > 9])
        self.tree = tree
        edge = half * self.wide[tree.query([self.pit_x, 0])[1]]
        self.wall_z = edge + (self.lane_z - 3.2 - edge) * 0.5
        self.wall_ends = garage.get("wall", (self.pit_x - width / 2 - 14, self.pit_x + width / 2 + 14))
        a, b = spec["pit_straight"]
        reach = garage.get("yard", 60)
        flat = garage.get("flat", 25)          # the level ground goes on this far past the building
        self.level_zone = box(self.pit_x - width / 2 - flat, min(side * (self.lane_z - 3.4) if self.own_level() else -side * (half + 4), side * (self.front + reach)), self.pit_x + width / 2 + flat, max(side * (self.lane_z - 3.4) if self.own_level() else -side * (half + 4), side * (self.front + reach)))
        if self.measured:          # not across another part of the lap that passes close by at its own height
            passing = [p for p in self.path if abs(p[1]) > 14 and self.level_zone.distance(Point(p)) < 40]
            if passing:
                self.level_zone = max(lines_of(self.level_zone.difference(shapely.MultiPoint(passing).buffer(26))), key=lambda g: g.area)
        self.views = unary_union([unary_union([Point(*target).buffer(size), LineString(self.path[self.span(m0, m1)])]).convex_hull for m0, m1, target, size in spec.get("views", [])] or [Polygon()])          # open ground in front of a sight
        self.ponds = []
        surveyed = [Polygon(r[0], r[1:]).buffer(0) for r in self.measured.data["water"]] if self.measured and "water" in self.measured else []
        self.ponds += [(g, spec["sea"] - self.base) for s in surveyed for g in lines_of(s.difference(Polygon(self.measured.data["free"][0]).buffer(2.5) if "free" in self.measured else self.road.buffer(half + 6))) if g.area > 100]
        for kind, ring in self.map["water"]:
            shape = Polygon(ring[0]).buffer(0)
            if surveyed:
                shape = shape.difference(box(*unary_union(surveyed).buffer(12).bounds))
            if kind == "ocean" and spec["sea"] is not None:
                self.ponds += [(g, spec["sea"] - self.base) for g in lines_of(shape.difference(self.road.buffer(half + 6))) if g.area > 100 and g.geom_type == "Polygon"]
            if kind in ("water", "pond", "lake", "reservoir", "basin") and shape.area > 150 and self.road.distance(shape) > 6 and not any(shape.distance(Point(p)) < 5 for p in spec.get("dry_ponds", [])):
                self.ponds.append((shape, float(np.percentile(self.land.natural(np.array(shape.exterior.coords)), 20))))

        self.find_loops()
        self.add_groves()
        self.kerbs = {-1: np.zeros(n, bool), 1: np.zeros(n, bool)}
        self.kerb_wide = {s: np.full(n, 1.9) for s in (-1, 1)}
        self.kerb_kind = {s: np.full(n, "block", dtype=object) for s in (-1, 1)}
        listed = self.measured and "kerbs" in self.measured
        self.kerb_shape = {s: np.full((n, 4), np.nan) for s in (-1, 1)}
        for m0, m1, where, wide, kind, *shape in (self.measured.data["kerbs"] if listed else []):
            a, b = self.tree.query(self.measured.place([m0, m1], [0, 0]))[1]
            index = self.span(a * STEP, b * STEP)
            self.kerbs[where][index] = True
            self.kerb_wide[where][index] = wide
            self.kerb_kind[where][index] = kind
            if shape:
                self.kerb_shape[where][index] = shape[0]
        self.kerb_line = {s: np.zeros(n, bool) for s in (-1, 1)}
        for m0, m1, where in (self.measured.data.get("blue", []) if self.measured else []):          # a painted line between the white one and the kerb
            a, b = self.tree.query(self.measured.place([m0, m1], [0, 0]))[1]
            self.kerb_line[where][self.span(a * STEP, b * STEP)] = True
        for turn in (() if listed else (-1, 1)):
            for run in runs(self.bend * turn > 1 / spec.get("kerb_radius", 240)):
                if len(run) < 4:
                    continue
                pad = lambda before, after: np.arange(run[0] - before, run[0] + len(run) + after) % n
                self.kerbs[turn][pad(2, 2)] = True
                self.kerbs[-turn][pad(6, -len(run) // 2)] = True
                self.kerbs[-turn][pad(-(len(run) * 2) // 3, 10)] = True
        for m0, m1, where in spec.get("kerbs_extra", []):
            self.kerbs[where][self.span(m0, m1)] = True
        for i in range(n):
            if self.pit.distance(Point(self.out(i, side * (half + 0.8)))) < 0.6 and not spec.get("kerbs_by_pit"):
                self.kerbs[side][i] = False
        if self.deck.any():
            for s in (-1, 1):
                self.kerbs[s][self.span(self.over[1] - 12, self.over[0] + 12)] = False

        keep = self.road.union(self.pit.buffer(1.0)).union(self.garages.buffer(2))
        paint = [self.zone(*z[:4], **z[4]) for z in spec.get("paint", [])]
        tarmac = [self.zone(*z[:4], **z[4]) for z in spec.get("tarmac", [])] + [Polygon(p) for p in spec.get("tarmac_areas", [])]
        gravel = [self.zone(*z[:4], **z[4]) for z in spec.get("gravel", [])]
        self.paint = whole(unary_union(paint).difference(keep)) if paint else Polygon()
        self.tarmac = whole(unary_union(tarmac).difference(keep)) if tarmac else Polygon()
        self.banded = self.tarmac
        if wide := spec.get("hard_verge"):          # asphalt instead of grass along the whole lap
            lap_ = (0, self.length - 1)
            self.tarmac = whole(unary_union([self.tarmac] + [self.strip(*lap_, s, half - 0.5, half + wide) for s in (-1, 1)]).difference(keep))
        if spec.get("hard"):          # and in places, mostly between the main straight and its walls
            self.tarmac = whole(unary_union([self.tarmac] + [self.strip(m0, m1, where, half - 0.5, half + wide) for m0, m1, where, wide in spec["hard"]]).difference(keep))
        if self.loops:          # other branches of the circuit begin at the edge of the road
            self.tarmac = whole(self.tarmac.union(self.mouths(spec["verge"] + 1.0)).difference(keep))
        self.gravel = whole(unary_union(gravel).difference(self.road.buffer(2.2)).difference(self.pit.buffer(3)).difference(self.tarmac.buffer(0.3)).buffer(-1).buffer(1))

        if self.measured and ("zones" in self.measured or "areas" in self.measured):
            self.true_surfaces(keep)

        # The space inside the barriers.
        verge = {s: np.full(n, float(spec["verge"])) for s in (-1, 1)}
        for m0, m1, where, wide in spec.get("verges", []):
            verge[where][self.span(m0, m1)] = wide
        for s in (-1, 1):
            verge[s] = gaussian_filter1d(verge[s], 2, mode="wrap")
        free = unary_union([self.road] + [self.strip(*lap, s, half - 1, half + verge[s][self.span(*lap)]) for s in (-1, 1)])
        free = free.union(self.gravel.buffer(3)).union(self.tarmac.buffer(1.5)).union(self.pit.buffer(2.0))
        if self.measured and "barriers" in self.measured:
            free = unary_union([self.road.buffer(1.2), self.measured.inside(), self.pit.buffer(2.0)])
        wall = spec.get("pit_wall_side", half + 3.0)
        free = free.difference(self.garages.buffer(0.2)).buffer(2.5).buffer(-5).buffer(2.5)
        if self.measured and "lines" in self.measured:
            cuts = self.measured.cuts().buffer(0.05)
            if "free" in self.measured:          # walls that stand free inside, such as the one beside the way out of the pits
                cuts = unary_union([g.buffer(0.15) for g in lines_of(self.measured.cuts().difference(self.pit.buffer(0.6)).difference(self.road.buffer(1.3))) if g.length > 12])
            free = free.difference(cuts).union(self.road.buffer(1.2))
        self.free = max(lines_of(free), key=lambda g: g.area).union(self.pit).difference(self.garages)
        self.free = max(lines_of(self.free), key=lambda g: g.area)
        self.free = Polygon(self.free.exterior, [r for r in self.free.interiors if Polygon(r).area > 900 or "free" in (self.measured or {}) and Polygon(r).area < r.length * 0.3 and r.length > 24]).simplify(0.08)
        for _, line in (self.measured.data.get("pitwalls", []) if self.measured else []):          # rails between the pit lane and the road
            line = LineString(line).difference(unary_union([self.pit.buffer(0.35), self.road.buffer(0.7), self.free.exterior.buffer(1.6)]))
            for part in lines_of(line):
                if part.length > 12:
                    self.free = max(lines_of(self.free.difference(part.buffer(0.15))), key=lambda g: g.area)
        if self.measured and "barriers" in self.measured:
            seen = self.free.union(self.pit.buffer(14)) if self.spec.get("paved_lane") else self.free          # also the ground beside the pit lane
            self.gravel, self.banded, self.tarmac = whole(self.gravel.intersection(self.free)), whole(self.banded.intersection(self.free)), whole(self.tarmac.intersection(seen))
            self.coats = {k: whole(g.intersection(seen)) for k, g in self.coats.items()}

        # Outside the barriers: roads, car parks, buildings, stands.
        clear = self.free.buffer(1.2)
        self.outline = Point(self.land.centre).buffer(self.land.radius, quad_segs=24)
        paved, tracks = [], []
        for subtype, kind, line in self.map["roads"]:
            if subtype == "road" and kind in ROADS:
                (tracks if kind == "track" else paved).append(LineString(line).buffer(ROADS[kind] / 2, cap_style="flat", join_style="mitre"))
        yard = [Polygon(r[0]) for r in self.map["parking"]] + [Polygon(p) for p in spec.get("yards", [])]
        yard += [g for g in lines_of(self.measured.ground("yard").buffer(-1.2).buffer(1.2)) if g.area > 300] if self.measured else []
        self.parking = whole(unary_union([p.buffer(0) for p in yard]).difference(clear).difference(self.loop_area.buffer(6)).intersection(self.outline.buffer(-20))) if yard else Polygon()
        back = side * (self.front + garage["depth"])
        self.paddock = whole(box(self.pit_x - width / 2 - 25, min(back, back + side * reach), self.pit_x + width / 2 + 25, max(back, back + side * reach)).difference(clear))
        self.streets = whole(unary_union(paved).union(self.loop_area).union(self.parking).union(self.paddock).difference(clear).difference(self.bridge.buffer(3)).intersection(self.outline.buffer(-5)).simplify(0.25))
        self.dirt = whole(unary_union(tracks).difference(clear).difference(self.bridge.buffer(3)).difference(self.streets).intersection(self.outline.buffer(-5)).simplify(0.25)) if tracks else Polygon()
        self.streets = unary_union([g for g in lines_of(self.streets) if g.area > 30])
        self.dirt = unary_union([g for g in lines_of(self.dirt) if g.area > 30])
        self.lawn = Polygon()
        if self.measured and "lawns" in self.measured:
            self.lawn = whole(unary_union([Polygon(r[0], r[1:]).buffer(0) for r in self.measured.data["lawns"]]).difference(unary_union([clear, self.garages.buffer(2)])))
            self.streets, self.dirt = (whole(g.difference(self.lawn)) for g in (self.streets, self.dirt))
        self.find_stands(clear)
        # A service road behind the barriers, where nothing stands in its way.
        lane = self.free.buffer(self.SERVICE[1]).difference(self.free.buffer(self.SERVICE[0])).intersection(self.outline.buffer(-20))
        off = [self.garages.buffer(6), self.paddock.buffer(1), self.bridge.buffer(14), self.pit.buffer(6)] + [q["shape"].buffer(1.0) for q in self.stands] + [q.buffer(2) for q, _ in self.ponds]
        off += [Polygon(r[0]).buffer(1.5) for _, _, _, r in self.map["buildings"]]
        off += [self.strip(m0, m1, where, half, half + 90) for m0, m1, where, *_ in spec.get("banks", [])]
        off += [self.strip(m - 25, m + 25, where, half, half + 60) for m, where, *_ in spec.get("screens", [])]
        lane = whole(lane.difference(unary_union(off)).buffer(-0.8).buffer(0.8).simplify(0.2))
        self.service = unary_union([g for g in lines_of(lane) if g.area > 250])
        self.streets = unary_union([self.streets, self.service]).buffer(0)
        if spec.get("bare"):          # no road there in reality
            self.streets = whole(self.streets.difference(unary_union([Polygon(q) for q in spec["bare"]])))
        self.woods = self.cover(("forest", "wood"))
        if self.measured and "woods" in self.measured:
            plan = self.measured.data["woods"]
            seen = unary_union([Polygon(r[0], r[1:]).buffer(0) for r in plan["shapes"]]).difference(unary_union([p.buffer(4) for p, _ in self.ponds]))
            near = LineString(self.path).buffer(plan["reach"])
            self.woods = whole(self.woods.difference(near).union(seen).difference(unary_union(off + [self.free.buffer(6), self.streets])).buffer(-1).buffer(1).simplify(0.5))
        if alone := self.spec["trees"].get("alone"):          # every single tree this near the lap was measured
            self.planted = LineString(self.path).buffer(alone)
            self.woods = whole(self.woods.difference(self.planted))
        self.fields = self.cover(("farmland",))
        self.scrub = self.cover(("scrub",))

    coats = {}

    def true_surfaces(self, keep):
        """Gravel, asphalt and grass where they lie at the real circuit. What the plan leaves open is asphalt when the grass is drawn, else grass."""
        ground = self.measured.ground
        gravel, grass, tarmac = ground("gravel"), ground("grass"), unary_union([ground("asphalt"), ground("concrete")])
        lanes, coats = ground("paint"), {k: ground(k) for k in PAINT}
        painted = unary_union([lanes, *coats.values()])
        if not grass.is_empty and "barriers" in self.measured:
            rest = self.measured.inside().difference(unary_union([gravel.buffer(0.4), grass.buffer(0.8)]))
            tarmac = tarmac.union(rest.buffer(-0.9).buffer(0.95))
        tarmac = tarmac.union(painted)
        if self.loops:
            tarmac = tarmac.union(self.mouths(self.spec["verge"] + 1.0))
        self.gravel = whole(gravel.difference(painted).difference(self.road.buffer(0.6)).difference(self.pit.buffer(1.5)).buffer(-0.4).buffer(0.4))
        if self.spec.get("paved_lane"):          # asphalt right up to the pit lane, no strip of grass beside it
            keep = self.road.union(self.pit.buffer(0.05)).union(self.garages.buffer(2))
        self.tarmac = whole(tarmac.difference(keep).difference(self.gravel).buffer(-0.3).buffer(0.3).difference(keep))
        self.banded, self.paint = whole(lanes.difference(keep)), Polygon()
        self.coats = {k: whole(g.difference(keep)) for k, g in coats.items() if not g.is_empty}

    def cover(self, kinds):
        shapes = [Polygon(r[0], r[1:]).buffer(0) for c, r in self.map["land"] if c in kinds and len(r[0]) > 3]
        if not shapes:
            return Polygon()
        off = [self.free.buffer(5), self.bridge.buffer(8), self.streets, self.garages.buffer(8)] + [s["shape"].buffer(4) for s in self.stands]
        return whole(unary_union(shapes).intersection(self.outline).difference(unary_union(off)).simplify(1.0))

    def find_stands(self, clear):
        """Stands from the map: a rectangle each, turned towards the nearest part of the lap."""
        self.stands, listed = [], []
        exact = self.measured and "stands" in self.measured
        for corners, kind, high, *face in (self.measured.data["stands"] if exact else []):
            own = self.spec.get("stand_kinds", {}).get(kind)
            listed.append((Polygon(corners).buffer(0), {**own, **({"face": face[0]} if face else {})} if own else {"roof": {"open": False, "roof": True}.get(kind, kind)}))
        for i, (kind, high, floors, ring) in enumerate(self.map["buildings"]):
            if kind == "grandstand" and not exact:
                listed.append((Polygon(ring[0]).buffer(0), {}))
        for corners, extra in self.spec.get("stands", []):
            listed.append((Polygon(corners), extra))
        for m, where, length, deep, extra in self.spec.get("stands_at", []):        # by distance along the lap
            i = self.at(m)
            p, along, out = self.path[i] + self.right[i] * where * (self.half + 5), self.ahead[i] * length / 2, self.right[i] * where * deep
            listed.append((Polygon([p - along, p + along, p + along + out, p - along + out]), extra))
        for shape, extra in listed:
            centre = np.array(shape.centroid.coords[0])
            options = [o for (x, z), o in self.spec.get("stand_options", {}).items() if np.hypot(centre[0] - x, centre[1] - z) < 40]
            options = {"roof": False, **extra, **(options[0] if options else {})}
            if options.get("skip"):
                continue
            frame = np.array(shape.minimum_rotated_rectangle.exterior.coords)[:4]
            u, v = frame[1] - frame[0], frame[2] - frame[1]
            along, length, depth = (u, np.hypot(*u), np.hypot(*v)) if np.hypot(*u) > np.hypot(*v) else (v, np.hypot(*v), np.hypot(*u))
            length = options.get("length", length)
            depth = min(options.get("depth", shape.area / length + 1), 34) + options.get("upper", 0)
            along = along / length
            centre = frame.mean(0)
            look = np.array([-along[1], along[0]])
            target = self.path[self.tree.query(centre)[1]] if "face" not in options else np.array(options["face"])
            if look @ (target - centre) < 0:
                look = -look
            along = np.array([look[1], -look[0]])      # x of the stand, when z looks at the track
            wide = np.hypot(*u) if depth_of(frame, along) else np.hypot(*v)
            edge = centre + look * wide / 2
            # Keep the front clear of the barrier.
            for _ in range(60):
                rect = Polygon([edge + along * length / 2, edge - along * length / 2, edge - along * length / 2 - look * depth, edge + along * length / 2 - look * depth])
                if not rect.intersects(clear.buffer(1.0)):
                    break
                edge = edge - look
            else:
                print("  no room for a stand at", centre.round())
                continue
            if rect.buffer(3).intersects(self.road):          # pushed across to another part of the lap
                print("  a stand would reach the road at", centre.round())
                continue
            self.stands.append({"edge": edge, "along": along, "look": look, "length": length, "depth": depth, "roof": options["roof"], "shape": rect, "upper": options.get("upper", 0), "canopies": options.get("canopies"), "make": options.get("make"), "steps": options.get("steps")})

    # --- road ---
    def ribbon(self, index, low, high, lift, material, uv_u, uv_v, across=2, solid=None):
        o = np.linspace(low, high, across)
        rows = np.stack([self.offset(index, np.full(len(index), v), lift) for v in o], 1)
        uv = np.stack(np.broadcast_arrays(uv_u[:, None], np.linspace(*uv_v, across)[None]), -1)
        part = upright(sheet(rows, uv))
        self.add(material, part)
        if solid:
            self.add_solid(solid, part)

    def build_road(self):
        n, half = len(self.path), self.half
        index = np.arange(n + 1) % n
        along = np.arange(n + 1) * STEP
        repeat = round(along[-1] / 32) / along[-1]
        self.ribbon(index, -half, half, 0, "ASPHALT", along * repeat, (0.0, 1.0), 10, "asphalt_road")
        for side in (-1, 1):
            low, high = sorted((side * (half - 0.32), side * (half - 0.14)))
            self.ribbon(index, low, high, 0.022, "WHITELINE_MARKINGS", along / 12, (0.192, 0.254))
        self.build_bands()
        self.build_turf()
        self.build_marks()
        self.build_patches()
        self.build_sausages()
        self.build_names()
        self.build_wear()
        # Pit lane edges, grid, start line and boxes.
        side, y = self.side, lambda x, z: self.pit_y(x) if abs(z) > half + 1 and z * self.side > 0 else self.road_y(x, z)
        g = self.spec["garages"]
        width = g["bays"] * g["bay"]
        for shift in (-3.0, 3.0):
            edge = np.array(LineString(self.lane).offset_curve(shift).coords)
            at = cKDTree(self.lane).query(edge)[1]
            keep = ~shapely.contains(self.road.buffer(0.3), shapely.points(edge)) & ~((np.abs(edge[:, 0] - self.pit_x) < width / 2 + 8) & (np.abs(edge[:, 1]) > self.lane_z))
            for run in np.split(np.arange(len(edge)), np.flatnonzero(np.diff(keep.astype(int))) + 1):
                if len(run) > 2 and keep[run[0]]:
                    self.lane_lines = getattr(self, "lane_lines", []) + [(edge[run], self.lane_height[at[run]])]
        quad = lambda x0, x1, z0, z1, uv: self.add("WHITELINE_MARKINGS", upright(sheet(
            np.array([[[x0, y(x0, z0) + 0.024, z0], [x0, y(x0, z1) + 0.024, z1]], [[x1, y(x1, z0) + 0.024, z0], [x1, y(x1, z1) + 0.024, z1]]]), np.array(uv, float))))
        start, pole = self.start_line, self.spec.get("pole", 1)
        for i in range(self.spec["grid"]):
            x, z = start - 6 - 8 * i, (2.6 if i % 2 == 0 else -2.6) * pole
            quad(x + 0.35, x - 0.35, z - 1.3, z + 1.3, [[[0.292, 0.99], [0.78, 0.99]], [[0.292, 0.549], [0.78, 0.549]]])
        quad(start - 1.8, start - 1.2, -half + 0.3, half - 0.3, [[[0, 0.2], [half / 6, 0.2]], [[0, 0.246], [half / 6, 0.246]]])
        for x in self.boxes():          # a white frame round every stopping place, and the lane line in front of them
            z0, z1 = side * (self.box_z - 2.0), side * (self.box_z + 2.6)
            for e in (x - 3.6, x + 3.4):
                quad(e, e + 0.2, min(z0, z1), max(z0, z1), [[[0, 0.2], [0.4, 0.2]], [[0, 0.246], [0.4, 0.246]]])
            for z in (z1,):
                quad(x - 3.6, x + 3.6, z - 0.1, z + 0.1, [[[0, 0.2], [0, 0.246]], [[0.6, 0.2], [0.6, 0.246]]])
        z, x0, x1 = side * (self.box_z - 2.0), self.pit_x - width / 2 - self.margin, self.pit_x + width / 2 + self.margin
        for a in np.arange(x0, x1 - 1, 8):
            quad(a, min(a + 8, x1), z - 0.09, z + 0.09, [[[a / 12, 0.2], [a / 12, 0.246]], [[a / 12 + 0.66, 0.2], [a / 12 + 0.66, 0.246]]])

    def build_kerbs(self):
        """After the ground, so that none of it shows through."""
        half = self.half
        for side in (-1, 1):
            for run in runs(self.kerbs[side]):
                if len(run) < 3:
                    continue
                ease = np.minimum(1, np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 2)
                broad, kinds = self.kerb_wide[side][run] / 1.9, self.kerb_kind[side][run]
                low = np.where(kinds == "flat", 0.25, 1.0)
                profile = [(-0.05, 0.004), (0.25, 0.045), (1.3, 0.06), (1.85, -0.03)]
                rows = np.stack([self.offset(run, side * (half + (o * broad if o > 0 else o)), up * ease * low + (0.004 if up > 0 else 0)) for o, up in profile], 1)
                exact = self.kerb_shape[side][run]
                known = np.isfinite(exact[:, 0])
                if known.any():          # measured heights above the plane of the road, from its edge to the far side of the kerb
                    lean = side * self.tilt[run] / self.wide[run]
                    for k, share in enumerate((0.0, 0.35, 0.7, 1.0)):
                        d = -0.05 if k == 0 else share * self.kerb_wide[side][run]
                        real = self.offset(run, side * (half + d), 0)
                        real[:, 1] += np.maximum(d, 0) * lean + (0.004 if k == 0 else exact[:, k] * np.maximum(ease, 0.3))
                        rows[known, k] = real[known]
                if self.measured:          # beside a tilted road the ground can rise above the kerb
                    for k, up in ((1, 0.03), (2, 0.042), (3, 0.015)) if known.any() else ((1, 0.02), (2, 0.035), (3, -0.02)):
                        lay = [self.surface(q[:, [0, 2]]) for q in (rows[:, k], (rows[:, k] + rows[:, k - 1]) / 2, rows[:, k] * 0.75 + rows[:, k - 1] * 0.25)]
                        rows[:, k, 1] = np.maximum(rows[:, k, 1], np.maximum(self.land.height(rows[:, k][:, [0, 2]]), np.max(lay, 0)) + up * ease * low)
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP / 4)[:, None], np.array([0.0, 0.2, 0.7, 1.0])[None]), -1)
                part = upright(sheet(rows, uv))
                self.add_solid("curb_kerbs", part)
                for piece in pieces_of(self.kerb_line[side][run]):
                    if len(piece) > 1:
                        t = (0.02, 0.24)          # share of the first part of the kerb, which lies 0 to 35 % across
                        line = np.stack([rows[piece, 0] * (1 - q) + rows[piece, 1] * q + [0, 0.007, 0] for q in t], 1)
                        self.add("KERB_LINE", upright(sheet(line, uv[piece][:, :2])))
                for piece in pieces_of(kinds == "flat"):
                    self.kerb_piece("KERB_FLAT", rows, uv, piece)
                for kind, colours in KERBS.items():
                    for piece in pieces_of(kinds == kind):
                        self.kerb_piece(f"KERB_{kind.upper()}", rows, uv * [2 / len(colours), 1], piece)
                for piece in pieces_of(~np.isin(kinds, ("flat", *KERBS))):
                    self.kerb_piece("KERB_BLOCKS", rows, uv, piece)

    def kerb_piece(self, material, rows, uv, piece):
        """Part of a kerb in one colouring; it runs up to the next part."""
        piece = np.r_[piece, piece[-1] + 1] if piece[-1] + 1 < len(rows) else piece
        if len(piece) > 1:
            self.add(material, upright(sheet(rows[piece], uv[piece])))

    def build_bands(self):
        """Painted lanes on the asphalt run-off, along the edge of the road."""
        reach, covered, self.laid = 12.0, [], []
        for side in (-1, 1):
            wide = np.zeros(len(self.path))
            for i in range(len(self.path)):
                if self.banded.contains(Point(self.out(i, side * (self.half + 2.4)))):
                    d = np.arange(2.0, reach + 0.1, 0.5)
                    inside = shapely.contains(self.banded, shapely.points(self.out(np.full(len(d), i), side * (self.half + d))))
                    wide[i] = d[-1] if inside.all() else d[max(np.argmin(inside) - 1, 0)]
            wide = np.minimum(wide, gaussian_filter1d(wide, 2, mode="wrap") + 1.0)
            for run in runs(wide > 2.5):
                if len(run) < 5:
                    continue
                share = np.linspace(0, 1, 4)
                ease = np.clip(np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 4, 0.02, 1)          # the lanes run out to a point
                d = 1.85 + ((wide[run] - 1.85) * ease)[:, None] * share
                rows = np.stack([self.offset(run, side * (self.half + d[:, k]), 0) for k in range(4)], 1)
                rows[..., 1] = self.land.height(rows[..., [0, 2]].reshape(-1, 2)).reshape(rows.shape[:2]) + 0.03
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP / 6)[:, None], (d - 1.85) / reach), -1)
                self.laid.append(("RUNOFF_BANDS", rows, uv, 0.035, (3, 2)))
                inner, outer = rows[:, 0][:, [0, 2]], rows[:, -1][:, [0, 2]]
                covered += [Polygon([inner[i], inner[i + 1], outer[i + 1], outer[i]]).buffer(0.05) for i in range(len(run) - 1)]
        if covered and not self.paint.is_empty:          # no second paint below the lanes, it would show through on uneven ground
            left = self.paint.difference(unary_union(covered)).buffer(-0.6).buffer(0.6)
            self.paint = whole(unary_union([g for g in lines_of(left) if g.area > 25]).difference(self.road.buffer(3)))

    def lay_strips(self):
        """Lay paint, turf and worn edges on the finished ground, with enough corners to follow it on a slope."""
        for points, heights in getattr(self, "lane_lines", []):          # on the pit lane as it is built, in a tunnel at the height of the lane
            n = len(points)
            fine = np.linspace(0, n - 1, (n - 1) * 3 + 1)
            points = np.c_[np.interp(fine, np.arange(n), points[:, 0]), np.interp(fine, np.arange(n), points[:, 1])]
            heights = np.interp(fine, np.arange(n), heights)
            built = self.surface(points)
            self.line_on(points, np.where(np.abs(built - heights) < 0.5, np.maximum(built, heights - 0.02) + 0.006, heights))
        for material, rows, uv, lift, more in self.laid:
            for axis, times in enumerate(more):
                n = rows.shape[axis]
                at = np.linspace(0, n - 1, (n - 1) * times + 1)
                low = np.minimum(at.astype(int), n - 2)
                part = (at - low).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
                rows, uv = (np.take(a, low, axis) * (1 - part) + np.take(a, low + 1, axis) * part for a in (rows, uv))
            rows[..., 1] = self.surface(rows[..., [0, 2]].reshape(-1, 2)).reshape(rows.shape[:2]) + lift
            self.add(material, upright(sheet(rows, uv)))

    def build_patches(self):
        """Stretches of the road that were paved anew and show darker."""
        for m0, m1, left, right, strength in (self.measured.data.get("patches", []) if self.measured else []):
            a, b = self.tree.query(self.measured.place([m0, m1], [0, 0]))[1]
            run = self.span(a * STEP, b * STEP)
            inner = self.half - 0.35
            sides = [side * inner if d is None else float(np.clip(d, -inner, inner)) for side, d in ((-1, left), (1, right))]
            across = np.linspace(*sides, 4)
            rows = np.stack([self.offset(run, np.full(len(run), d), 0.008) for d in across], 1)
            uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, len(run))[:, None], (np.linspace(0.02, 0.98, 4) + strength)[None] / 4), -1)
            self.add("ASPHALT_PATCH", upright(sheet(rows, uv)))

    def build_wear(self):
        """The edge of the road is never clean: bare soil beside it, or sand that the wind blows onto the asphalt."""
        sand = "dunes" in self.spec
        if self.spec.get("look", {}).get("wear", True) is False:
            return
        hard = unary_union([self.tarmac, self.paint, self.gravel, self.pit.buffer(1), self.paddock])
        for side in (-1, 1):
            keep = ~self.kerbs[side] & ~self.deck
            for i in np.flatnonzero(keep):
                near, far = (Point(self.out(i, side * (self.half + d))) for d in (0.8, 3.0))
                keep[i] = (hard.contains(near) and self.pit.distance(far) > 2 and not self.paint.contains(near)) if sand else not (hard.contains(near) or hard.contains(far) or self.pit.distance(near) < 1.5)
                keep[i] &= self.free.contains(far)
            for run in runs(keep):
                if len(run) < 4:
                    continue
                d = (3.25, 1.7, 0.15) if sand else (0.02, 1.5, 3.0)
                rows = np.stack([self.offset(run, side * np.full(len(run), self.half + o), 0) for o in d], 1)
                rows[..., 1] = self.land.height(rows[..., [0, 2]].reshape(-1, 2)).reshape(rows.shape[:2]) + 0.011
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP / 24 + 0.37 * side)[:, None], np.array([0.01, 0.5, 0.99])[None]), -1)
                self.laid.append(("EDGE_WEAR", rows, uv, 0.012, (2, 1)))

    def mark(self, metres, across, kind, wide=0.15, lift=0.012):
        """One pair of tyre marks. across: distance to the right of the middle of the road, for each metre."""
        i = np.floor(metres / STEP).astype(int)
        t = (metres / STEP - i)[:, None]
        i, j = i % len(self.path), (i + 1) % len(self.path)
        p, r, h, lean = (a[i] * (1 - t) + a[j] * t for a in (self.path, self.right, self.heights[:, None], self.tilt[:, None]))
        for wheel in (-0.8, 0.8):
            rows = np.stack([p + r * (across + wheel + o)[:, None] for o in (-wide, wide)], 1)
            y = h + lean * ((across + wheel)[:, None] + np.array([-wide, wide]))
            off = np.abs(across + wheel) > self.half - 0.1
            if off.any():
                y[off] = self.land.height(rows[off].reshape(-1, 2)).reshape(-1, 2) + 0.03
            uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, len(metres))[:, None], np.array([kind * 0.25 + 0.01, kind * 0.25 + 0.24])[None]), -1)
            self.add("TYRE_MARKS", upright(sheet(np.stack([rows[..., 0], y + lift, rows[..., 1]], -1), uv)))

    def build_marks(self):
        """Tyre marks where cars brake, slide and start."""
        rng = np.random.default_rng(self.spec["seed"] + 500)
        line, room = self.racing_line(), self.half - 1.2
        bend = gaussian_filter1d(self.bend, 2, mode="wrap")
        lateral = lambda m: np.interp(m / STEP, np.arange(-len(line), 2 * len(line)), np.tile(line, 3))
        for turn in (-1, 1):
            for run in runs(bend * turn > 1 / 110):
                sharp = np.max(np.abs(bend[run]))
                if len(run) < 3 or self.deck[run].any():
                    continue
                entry = run[0] * STEP
                for _ in range(int(np.clip(sharp * 600, 6, 18))):          # locked wheels on the way in
                    long = rng.uniform(14, 62)
                    end = entry + rng.normal(-6, 16)
                    m = np.arange(end - long, end + 0.1, 3.0)
                    across = lateral(m) + rng.normal(0, 1.1) + rng.normal(0, 0.5) * np.linspace(0, 1, len(m))
                    self.mark(m, np.clip(across, -room, room), rng.integers(4), rng.uniform(0.11, 0.17))
                for _ in range(rng.integers(1, 4)):                        # and one or two that ran wide onto the asphalt
                    m0 = entry + rng.uniform(-20, len(run) * STEP * 0.4)
                    m = np.arange(m0, m0 + rng.uniform(26, 50), 2.0)
                    across = lateral(m) - turn * np.linspace(0, 1, len(m)) ** 1.7 * rng.uniform(10, 20)
                    i = (m / STEP).astype(int) % len(self.path)
                    where = self.path[i] + self.right[i] * across[:, None]
                    fine = shapely.contains(self.tarmac.union(self.road).buffer(-0.9), shapely.points(where)) | (np.abs(np.abs(across) - self.half) < 1.8)
                    stop = np.argmin(fine) if not fine.all() else len(fine)
                    if stop > 6 and abs(across[stop - 1]) > self.half + 2.5:
                        self.mark(m[:stop], across[:stop], rng.integers(4), 0.13)
        start, pole = self.start_line, self.spec.get("pole", 1)
        for i in range(self.spec["grid"]):                                 # black stripes in front of every starting place
            x, z = start - 8 - 8 * i, (2.6 if i % 2 == 0 else -2.6) * pole
            y = lambda q: float(self.road_y(q, z))
            for wheel in (-0.75, 0.75):
                rows = np.array([[[q, y(q) + 0.014, z + wheel + o] for o in (-0.16, 0.16)] for q in np.linspace(x, x + rng.uniform(9, 17), 5)])
                kind = rng.integers(4)
                uv = np.stack(np.broadcast_arrays(np.linspace(1, 0, 5)[:, None], np.array([kind * 0.25 + 0.01, kind * 0.25 + 0.24])[None]), -1)
                self.add("TYRE_MARKS", upright(sheet(rows, uv)))

    SERVICE = (5.6, 9.4)

    def build_turf(self):
        """Artificial grass behind the kerbs, where no asphalt follows them."""
        if "turf" in self.spec.get("look", {}) and not self.spec["look"]["turf"]:
            return
        if self.measured and "kerbs" in self.measured:          # the painted strips are listed with the kerbs
            return
        for side in (-1, 1):
            keep = self.kerbs[side].copy()
            for i in np.flatnonzero(keep):
                p = Point(self.out(i, side * (self.half + 3.0)))
                keep[i] = not (self.tarmac.contains(p) or self.pit.distance(p) < 1.5)
            for run in runs(keep):
                if len(run) < 5:
                    continue
                ease = np.minimum(1, np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 2)
                rows = np.stack([self.offset(run, side * (self.half + 1.8 + d * ease), 0) for d in (0.0, 1.6)], 1)
                rows[..., 1] = self.land.height(rows[..., [0, 2]].reshape(-1, 2)).reshape(rows.shape[:2]) + 0.035
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP / 4)[:, None], np.array([0.0, 0.4])[None]), -1)
                self.laid.append(("TURF", rows, uv, 0.03, (2, 1)))

    def line_on(self, points, heights, wide=0.07):
        way = np.gradient(points, axis=0)
        way = np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
        rows = np.stack([np.c_[points[:, 0] + way[:, 0] * o, heights + 0.022, points[:, 1] + way[:, 1] * o] for o in (-wide, wide)], 1)
        at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
        self.add("WHITELINE_MARKINGS", upright(sheet(rows, np.stack(np.broadcast_arrays((at / 12)[:, None], np.array([0.192, 0.254])[None]), -1))))

    def boxes(self):
        g = self.spec["garages"]
        count = min(g.get("boxes", 13), g["bays"] // 2)
        return self.pit_x - g["bays"] * g["bay"] / 2 + g["bay"] * (1 + 2 * np.arange(count)) + (g["bays"] // 2 - count) * g["bay"]

    def racing_line(self):
        """How far right of the middle the racing line runs: wide into a bend, to the inside at the apex and wide again.

        It is the line with the least curvature that keeps 1.9 m from the edges; the game refuses rivals on a line that comes closer.
        """
        if not hasattr(self, "_line"):
            n, room = len(self.path), self.half - self.spec.get("line_room", 1.9) / self.wide
            step = sparse.diags([np.ones(n - 1), [1.0]], [1, 1 - n], (n, n))
            second, first = step - 2 * sparse.eye(n) + step.T, step - sparse.eye(n)
            across = [sparse.diags(self.right[:, k]) for k in (0, 1)]
            short = 2e-4       # a little weight on length keeps straights straight
            offset = held = np.zeros(n)
            for _ in range(5):
                # Points lie closer together on the inside of a bend: weigh them so that real curvature counts.
                line = self.path + self.right * held[:, None]
                gap = np.hypot(*(np.roll(line, -1, 0) - np.roll(line, 1, 0)).T) / 2 / STEP
                weight = sparse.diags(np.clip(gap, 0.3, 3) ** -3)
                square = sum((second @ m).T @ weight @ (second @ m) + short * (first @ m).T @ (first @ m) for m in across)
                pull = -sum((second @ m).T @ weight @ (second @ self.path[:, k]) + short * (first @ m).T @ (first @ self.path[:, k]) for k, m in enumerate(across))
                stiff, price = 1e-3, np.zeros(n)
                solve = splu(sparse.csc_matrix(square + stiff * sparse.eye(n))).solve
                for _ in range(2500):
                    offset = solve(pull + stiff * (held - price))
                    held = np.clip(offset + price, -room, room)
                    price += offset - held
            self._line = np.clip(gaussian_filter1d(held, 1.5, mode="wrap"), -room, room)
        return self._line

    def line(self):
        p = self.path + self.right * self.racing_line()[:, None]
        return np.c_[p[:, 0], self.heights + self.tilt * self.racing_line(), p[:, 1]]

    # --- ground ---
    def build_land(self):
        shapes = {"lawn": self.lawn, "road": self.road, "slabs": self.slabs.intersection(self.pit), "pit": self.pit.difference(self.dig), "dig": self.dig, "inner": self.strip_.difference(self.pit), "paint": self.paint, **self.coats, "tarmac": self.tarmac, "gravel": self.gravel, "streets": self.streets, "dirt": self.dirt}
        shapes.update(cover := self.ground_cover())
        rims = [self.outline.boundary, self.road.boundary] + [s.boundary for k, s in shapes.items() if k != "road" and not s.is_empty]
        if self.own_level():          # corners along both faces of the pit wall
            rims += [box(self.wall_ends[0], min(self.side * t for t in (self.wall_z + 0.28, self.wall_z + 0.78)), self.wall_ends[1], max(self.side * t for t in (self.wall_z + 0.28, self.wall_z + 0.78))).segmentize(6).boundary]
        rims += [wall.buffer(0.3, cap_style="flat").boundary for wall, *_ in self.land.retained]
        rims += [s.simplify(4).segmentize(30).boundary for s in (self.fields, self.woods) if not s.is_empty] + [p.boundary for p, _ in self.ponds]
        web = shapely.union_all([shapely.set_precision(r, 0.02) for r in rims], grid_size=0.02)
        seen, segments = {}, []
        for piece in lines_of(web):
            if self.profile is not None and piece.distance(self.level_zone) < 10:          # the pits follow the road's rise, so long edges need points
                piece = piece.segmentize(8)
            ids = [seen.setdefault((round(x, 2), round(z, 2)), len(seen)) for x, z in piece.coords]
            segments += [(a, b) for a, b in zip(ids, ids[1:]) if a != b]
        vertices = np.array(list(seen))
        rims_tree = cKDTree(vertices)
        extra, r = [], self.land.radius
        for size, low, high in ((8, 0, 40), (18, 40, 150), (45, 150, 1e9)):
            grid = np.stack(np.meshgrid(np.arange(-r, r, size), np.arange(-r, r, size)), -1).reshape(-1, 2)
            grid = grid + self.rng.uniform(-0.22, 0.22, grid.shape) * size
            grid = grid[np.hypot(*grid.T) < r - size * 0.5] + self.land.centre
            distance = self.near_tree.query(grid)[0]
            grid = grid[(distance >= low) & (distance < high)]
            extra.append(grid[rims_tree.query(grid)[0] > size * 0.35])
        vertices = np.vstack([vertices] + extra)
        mesh = triangle.triangulate({"vertices": vertices, "segments": np.array(segments)}, "p")
        flat, faces = mesh["vertices"], mesh["triangles"]
        height = self.land.height(flat)
        edge = shapely.distance(self.road.boundary, shapely.points(flat)) < 0.06
        height[edge] = self.near_heights[: self.road_points][cKDTree(self.near_points[: self.road_points]).query(flat[edge])[1]]
        self.ground_mesh = np.c_[flat, height][faces]
        self.ground_tree = shapely.STRtree(shapely.polygons(flat[faces]))
        slope = [(self.land.height(flat + d) - self.land.height(flat - d)) / 4 for d in ([2.0, 0], [0, 2.0])]
        normal = np.c_[-slope[0], np.ones(len(flat)), -slope[1]]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        middle = shapely.points(flat[faces].mean(1))
        left = np.ones(len(faces), bool)
        if not self.dig.is_empty:          # the cutting has its own floor
            left &= ~shapely.contains(self.dig, middle)
            self.build_underpass()
        distance = self.near_tree.query(flat[faces].mean(1))[0]
        pond = unary_union([p for p, _ in self.ponds]) if self.ponds else Polygon()
        layers = [("road", None, None, 1)]
        layers += [("slabs", "PIT_CONCRETE", "asphalt_pit", 0.125), ("pit", "ASPHALT_PLAIN", "asphalt_pit", 0.33), ("inner", "RUNOFF", "asphalt_runoff", 0.2), ("paint", "PAINTED_RUNOFF", "asphalt_runoff", 0.125), *((k, f"COAT_{k.upper()}", "asphalt_runoff", 0.125) for k in self.coats), ("near concrete", "PAVED", "asphalt_runoff", 0.2), ("tarmac", "RUNOFF", "asphalt_runoff", 0.2), ("near asphalt", "RUNOFF", "asphalt_runoff", 0.2), ("gravel", "GRAVEL", "grass_gravel", 0.15),
                   ("lawn", "LAWN", "grass_land", 0.21), ("streets", "ASPHALT_PLAIN", "grass_streets", 0.33), ("dirt", "DIRT", "grass_land", 0.2)]
        layers += [(k, "PAVED" if k == "far concrete" else "ASPHALT_PLAIN" if k == "far asphalt" else f"COAT_{k[4:].upper()}", "grass_streets", 0.2) for k in cover if k.startswith("far ")]
        layers = [l for l in layers if l[0] in shapes or l[0] == "road"]
        shapes.update({"fields": self.fields, "woods": self.woods})
        layers += [("fields", "FIELD", "grass_land", 0.1), ("woods", "WOODLAND", "grass_land", 0.2)]
        if self.deck.any():          # where the bridge begins, its ground starts below the road: level with it, older versions of the game find grass on the road
            corner = shapely.contains(self.gap.buffer(0.5), shapely.points(flat))
            low = np.where(corner, np.minimum(height, self.heights[self.tree.query(flat)[1]] - 0.5), height)
            near = np.flatnonzero(corner[faces].any(1) & ~shapely.contains(self.road, middle))
            below = np.zeros(len(faces), bool)
            below[near] = shapely.area(shapely.intersection(shapely.polygons(flat[faces[near]]), self.bridge)) > 0.3
            corners = np.c_[flat[:, 0], low, flat[:, 1]][faces]
            tilt = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            steep = np.abs(tilt[:, 1]) < 0.96 * np.linalg.norm(tilt, axis=1)
            paved = left & shapely.contains(self.bridge.buffer(1.5), middle) & steep & ~shapely.contains(self.road.buffer(1), middle) | below
            left &= ~paved
            self.ground_part(flat, low, normal, faces[paved], "PIT_CONCRETE", "grass_land", 0.125)
        for name, material, tag, scale in layers:
            inside = left & (shapely.contains(shapes[name], middle) if not shapes[name].is_empty else False)
            left &= ~inside
            self.ground_part(flat, height, normal, faces[inside], material, tag, scale)
        reach = 26
        self.ground_part(flat, height, normal, faces[left & (distance < reach)], "GRASS_A", "grass_land", 0.21)
        self.ground_part(flat, height, normal, faces[left & (distance >= reach)], "GRASS_B", "grass_land", 0.105)
        for shape, level in self.ponds:
            self.flat_shape(shape, level - 0.35, "SEA", 0.03)
        self.build_canopy(flat, height, faces)

    def ground_cover(self):
        """Paving and sports fields measured round the circuit, also beyond the barriers."""
        rings = self.measured.data.get("cover", []) if self.measured else []
        off = unary_union([self.road, self.pit, self.strip_, self.gravel, *self.coats.values()] + [p for p, _ in self.ponds])
        out = {}
        for kind in dict.fromkeys(r[0] for r in rings):
            shape = unary_union([Polygon(r[1], r[2:]).buffer(0) for r in rings if r[0] == kind]).difference(off).intersection(self.outline.buffer(-5))
            if kind == "concrete":
                out["near concrete"] = whole(shape.intersection(self.free.buffer(0.3)))
                shape = shape.difference(self.free.buffer(0.3))
            else:
                if kind == "asphalt":
                    out["near asphalt"] = whole(shape.intersection(self.free.buffer(0.3)))
                shape = shape.difference(unary_union([self.free.buffer(0.3), self.streets]))
            out["far " + kind] = whole(shape.simplify(0.2))
        return {k: s for k, s in out.items() if not s.is_empty}

    def ground_part(self, flat, height, normal, faces, material, tag, scale):
        if not len(faces):
            return
        used, order = np.unique(faces, return_inverse=True)
        part = upright({"vertices": np.c_[flat[used, 0], height[used], flat[used, 1], normal[used], flat[used] * scale], "faces": order.reshape(-1, 3)})
        if material:
            self.add(material, part)
        if tag:
            self.add_solid(tag, part)

    def flat_shape(self, shape, level, material, scale):
        for g in lines_of(shape):
            tri = [t for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g))]
            p = np.array([np.array(t.exterior.coords)[:3] for t in tri]).reshape(-1, 2)
            self.add(material, upright({"vertices": np.c_[p[:, 0], np.full(len(p), level), p[:, 1], np.tile([0, 1.0, 0], (len(p), 1)), p * scale], "faces": np.arange(len(p)).reshape(-1, 3)}))

    def build_canopy(self, flat, height, faces):
        """The inside of a wood is one bumpy roof of leaves; single trees stand along its edge."""
        deep = whole(self.woods.buffer(-9))
        self.deep = unary_union([g for g in lines_of(deep) if g.area > 500])
        if self.deep.is_empty:
            return
        tall = self.spec["trees"].get("canopy", 13.0)
        shape = self.deep.simplify(2).segmentize(9)
        for g in lines_of(shape):
            rings = [np.array(r.coords)[:-1] for r in [g.exterior, *g.interiors]]
            points, segments = [], []
            for ring in rings:
                first = sum(map(len, points))
                points.append(ring)
                segments += [(first + i, first + (i + 1) % len(ring)) for i in range(len(ring))]
            holes = [Polygon(r).representative_point().coords[0] for r in rings[1:] if len(r) > 2]
            low, high = rings[0].min(0), rings[0].max(0)
            grid = np.stack(np.meshgrid(np.arange(low[0], high[0], 13), np.arange(low[1], high[1], 13)), -1).reshape(-1, 2)
            grid = grid + self.rng.uniform(-4, 4, grid.shape)
            grid = grid[shapely.contains(g.buffer(-5), shapely.points(grid))]
            data = {"vertices": np.vstack(points + [grid]), "segments": segments}
            if holes:
                data["holes"] = holes
            mesh = triangle.triangulate(data, "p")
            p, f = mesh["vertices"], mesh["triangles"]
            rim = shapely.distance(g.boundary, shapely.points(p)) < 0.5
            y = self.land.height(p) + tall + self.rng.uniform(-2.2, 2.2, len(p)) * ~rim - rim * 5.0
            part = upright({"vertices": np.c_[p[:, 0], y, p[:, 1], np.tile([0, 1.0, 0], (len(p), 1)), p / 48], "faces": f.copy()})
            v, f = part["vertices"], part["faces"]
            face = np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])
            total = np.zeros((len(v), 3))
            for k in range(3):
                np.add.at(total, f[:, k], face)
            v[:, 3:6] = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
            self.add("CANOPY", part)
            for ring in rings:
                closed = np.vstack([ring, ring[:1]])
                top = self.land.height(closed) + tall - 5.0
                at = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
                rows = np.stack([np.c_[closed[:, 0], top - d, closed[:, 1]] for d in (0, tall - 6.0)], 1)
                side = sheet(rows, np.stack(np.broadcast_arrays((at / 48)[:, None], np.array([0, 0.22])[None]), -1))
                side["vertices"][:, 3:6] = side["vertices"][:, 3:6] * 0.35 + [0, 0.9, 0]       # leaves catch light from above
                self.add("CANOPY", side)
                self.wood_edge(ring, g, tall)

    def wood_edge(self, ring, inside, tall):
        """Pictures of whole trees in front of the wall of a wood, so that it reads as trunks and crowns."""
        mix = self.spec["trees"]["mix"]
        pines = mix.get("TREE_PINE", 0) / max(sum(v for k, v in mix.items() if k in ("TREE_PINE", "TREE_OAK", "TREE_ROWAN")), 1e-6)
        line = LineString(np.vstack([ring, ring[:1]]))
        cards = {"TREES_SPRUCE": ([], []), "TREES_LEAF": ([], [])}
        for a in np.arange(0, line.length, 3.4):
            p, q = (np.array(line.interpolate(a + d).coords[0]) for d in (0, 1.0))
            if self.near_tree.query(p)[0] > 230:
                continue
            along = (q - p) / max(np.hypot(*(q - p)), 1e-6)
            out = np.array([along[1], -along[0]])
            if inside.contains(Point(p + out * 0.5)):
                out = -out
            p = p + out * self.rng.uniform(0.6, 4.0)
            turn = self.rng.uniform(-0.5, 0.5)
            face = out * np.cos(turn) + np.array([-out[1], out[0]]) * np.sin(turn)
            right = np.array([face[1], -face[0]])          # as seen from outside
            pine = self.rng.random() < pines
            y = self.surface([p])[0] - 0.4
            c = int(self.rng.integers(2))
            if pine:
                high = tall * self.rng.uniform(1.0, 1.55)
                wide, low, name, uv = high * 0.2, 0, "TREES_SPRUCE", (c * .25 + .002, c * .25 + .248, 1, 0)
            else:
                high = tall * self.rng.uniform(0.95, 1.2)
                wide, low, name, uv = high * 0.52, high * 0.04, "TREES_LEAF", (c * .5, c * .5 + .5, .5, 0)
            corners = [[*(p - right * wide), y + low], [*(p + right * wide), y + low], [*(p + right * wide), y + high], [*(p - right * wide), y + high]]
            corners = [[x, h, z] for x, z, h in corners]
            normal = np.cross(np.subtract(corners[1], corners[0]), np.subtract(corners[3], corners[0]))
            square = [[uv[0], uv[2]], [uv[1], uv[2]], [uv[1], uv[3]], [uv[0], uv[3]]]
            if normal[0] * face[0] + normal[2] * face[1] < 0:
                corners, square = corners[::-1], square[::-1]
            cards[name][0].append(corners)
            cards[name][1].append(square)
        for name, (corners, square) in cards.items():
            if corners:
                part = sc.quads(corners, square)
                part["vertices"][:, 3:6] = part["vertices"][:, 3:6] * 0.6 + [0, 0.7, 0]
                self.add(name, part)

    def build_horizon(self):
        """The real hills around, out to the edge of the coarse map."""
        spec = self.spec
        reach = np.r_[0, np.geomspace(70, spec.get("far", 8600) - self.land.radius, 22)] + self.land.radius * np.cos(np.pi / 96)
        turn = np.linspace(0, 2 * np.pi, 161)
        flat = self.land.centre + np.stack([np.cos(turn)[:, None] * reach, np.sin(turn)[:, None] * reach], -1)
        height = self.land.height(flat.reshape(-1, 2)).reshape(flat.shape[:2])
        lofty = spec.get("lofty", 1.0)          # hills beyond the woods drawn higher than they are
        height = height * (1 + (lofty - 1) * smoothstep(0, 1100, reach - reach[0]))
        height[:, 0] -= 0.6
        size = spec.get("far", 8600)
        uv = (flat - self.land.centre) / (2 * size) + 0.5
        near, shrink = self.nearer(flat)
        self.add("FAR_LAND", upright(sheet(np.stack([near[..., 0], height * shrink, near[..., 1]], -1), uv)))
        if "peaks" in self.map:          # the mountains beyond the coarse map, lower by the curve of the earth
            wide = -self.map["peaks"]["low"][0]
            away = np.geomspace(size * 0.93, wide * 0.97, 26)
            turn = np.linspace(0, 2 * np.pi, 361)
            flat = self.land.centre + np.stack([np.cos(turn)[:, None] * away, np.sin(turn)[:, None] * away], -1)
            height = self.land.raster(self.map["peaks"], flat.reshape(-1, 2)).reshape(flat.shape[:2]) - self.base - away ** 2 / 14.6e6
            height = height * lofty
            height[:, 0] -= 60
            near, shrink = self.nearer(flat)
            # the squeeze of the distance would put all these rings into one: keep a little room between them
            lift = np.linspace(0, 40, len(away)) / np.hypot(*(near - self.land.centre).transpose(2, 0, 1))
            near, shrink = self.land.centre + (near - self.land.centre) * (1 + lift)[..., None], shrink * (1 + lift)
            self.add("FAR_PEAKS", upright(sheet(np.stack([near[..., 0], height * shrink, near[..., 1]], -1), (flat - self.land.centre) / (2 * wide) + 0.5)))
        if spec["sea"] is not None:
            rows = np.array([[[self.land.centre[0] + x, spec["sea"] - 0.7 - self.base, self.land.centre[1] + z] for z in (-size, size)] for x in (-size, size)])
            if self.dig.is_empty:
                self.add("SEA", upright(sheet(rows, np.array([[[0, 0], [0, 160]], [[160, 0], [160, 160]]], float))))
            else:          # the cutting is deeper than the sea
                c, w = self.cutting, self.TRENCH + 1.5
                ditch = Polygon(np.vstack([c["points"] + c["out"] * w, (c["points"] - c["out"] * w)[::-1]])).buffer(0)
                self.flat_shape(Polygon(rows[[0, 0, 1, 1], [0, 1, 1, 0]][:, [0, 2]]).difference(ditch), float(rows[0, 0, 1]), "SEA", 160 / max(float(np.ptp(rows[:, :, 0])), 1.0))

    def far_picture(self, name="far"):
        """Colours of the distant land, by height and slope."""
        size, wide = self.spec.get("far", 8600) if name == "far" else -self.map[name]["low"][0], 1024
        axis = np.linspace(-size, size, wide)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2) + self.land.centre
        h = self.land.raster(self.map[name], grid).reshape(wide, wide)
        slope = np.hypot(*np.gradient(h, 2 * size / wide))
        look = self.spec["far_look"]
        noise = sc.grain((wide, wide), 31, 1.2, 5, 16)
        wood = smoothstep(*look["wood_slope"], slope + noise * look.get("patchy", 0.05))[..., None]
        colour = np.array(look["open"]) * (1 - wood) + np.array(look["wood"]) * wood
        fields = 1 + np.random.default_rng(3).uniform(-0.14, 0.14, (90, 90, 3)) * look.get("fields", 1.0)
        cell = (np.arange(wide) / wide * 90).astype(int)
        colour = colour * (1 + (fields[cell][:, cell] - 1) * (1 - wood))
        if "bare" in look:
            level, bare = look["bare"]
            colour = colour + (np.array(bare) - colour) * smoothstep(level - 120, level + 120, h + noise * 60)[..., None]
        if name == "peaks":          # snow on the tops, and the blue of the air
            colour = colour + (np.array((206, 212, 220)) - colour) * smoothstep(2020, 2350, h + noise * 160 - slope * 160)[..., None]
            r = np.hypot(*(grid - self.land.centre).T).reshape(wide, wide)
            colour = colour + (np.array(look.get("air", (112, 128, 146))) - colour) * (0.62 * smoothstep(6000, 26000, r))[..., None]
        return Image.fromarray(np.uint8(np.clip(colour * (1 + 0.07 * noise[..., None]), 0, 255)))

    # --- materials ---
    def materials(self):
        s = self.spec
        look = s.get("look", {})
        seats = look.get("seats", [(196, 200, 206), (150, 156, 166)])
        return {
            "STAND_CROWD": (vn.crowd(seats)(), "MASK", 0.95, 300), "STAND_CONCRETE": (sc.concrete((112, 111, 107))(), None, 0.95, 300),
            "STAND_ROOF": (sc.shade(Image.new("RGB", (128, 128), look.get("roof", (112, 115, 120))), 5, 0.02), None, 0.6, 400),
            "STAND_STEEL": (sc.cladding(look.get("steel", (120, 126, 134)))(), None, 0.6, 300),
            "GARAGE_INSIDE": (sc.garage_front()(), None, 0.8, 400), "GLASS_FRONT": (sc.glazing()(), None, 0.25, 400), "GARAGE_NUMBERS": (sc.numbers(32)(), None, 0.6, 400),
            "HOUSE_WALL": ((sc.modern_wall if s.get("pitched_below") == 0 else sc.house_wall)(look.get("house", (226, 220, 204)))(), None, 0.95, 500), "HOUSE_WALL_B": ((sc.modern_wall(look.get("house_b", (214, 190, 140)), 14, (60, 66, 72)) if s.get("pitched_below") == 0 else sc.house_wall(look.get("house_b", (214, 190, 140)), 14, (70, 84, 70)))(), None, 0.95, 500),
            "HALL_WALL": (sc.hall_wall(look.get("shed", (170, 172, 168)), look.get("band", (54, 84, 120)))(), None, 0.8, 600),
            "SHED_WALL": (sc.cladding(look.get("shed", (170, 172, 168)))(), None, 0.8, 500), "ROOF_TILE": (sc.tiles(look.get("tiles", (134, 74, 54)))(), None, 0.95, 500),
            "ROOF_FLAT": (sc.concrete((96, 96, 95), 19)(), None, 0.95, 500), "DEBRIS_FENCE": (sc.mesh_fence(), "BLEND", 0.8, 300),
            "CANOPY": (sc.canopy(look.get("canopy", (58, 70, 46)))(), None, 1.0, 400), "FAR_LAND": (None, None, 1.0, 6000), "FAR_PEAKS": (None, None, 1.0, 6000),
            "FIELD": (self.field_picture(look.get("field", (112, 104, 56))), None, 1.0, 500), "WOODLAND": (sc.shade(Image.new("RGB", (256, 256), look.get("floor", (58, 62, 38))), 23, 0.16, (1, 4, 14)), None, 1.0, 500),
            "DIRT": (sc.shade(Image.new("RGB", (256, 256), look.get("dirt", (96, 84, 64))), 24, 0.1, (1, 5)), None, 1.0, 400),
            "PAVED": (sc.shade(Image.new("RGB", (512, 512), look.get("paved", (136, 128, 116))), 27, 0.06, (0.7, 3, 40)), None, 0.95, 400), "RUNOFF": (sc.shade(Image.new("RGB", (512, 512), look.get("runoff", (50, 51, 54))), 25, 0.07, (0.7, 3, 40)), None, 0.95, 300),
            "PAINTED_RUNOFF": (self.painted(look.get("paint", ((120, 26, 24), (150, 150, 147)))), None, 0.9, 300),
            # Below a roughness of 0.99 the game keeps a material as it is: no water, rubber or dry line on the road.
            "ASPHALT": (vn.asphalt(look.get("asphalt", (95, 93, 90)))(), None, 1.0, 200),
            "TREES_SPRUCE": (sc.needles()(), "MASK", 1.0, 400),
            "TREES_LEAF": (sc.leaves()(), "MASK", 1.0, 400), **({"TREES_BLOSSOM": (sc.leaves(62, ((214, 160, 176), (226, 186, 196)))(), "MASK", 1.0, 600)} if s.get("blossom") else {}),
            "PALM_LEAF": (sc.palm_leaf(look.get("palm", (74, 92, 48))), "MASK", 1.0, 500), "GRID_SHELL": (sc.lattice(), "MASK", 0.5, 500), "PALM_TRUNK": (sc.palm_trunk(), None, 1.0, 500), "TENT": (sc.shade(Image.new("RGB", (128, 128), look.get("tent", (206, 204, 196))), 6, 0.03), None, 0.8, 500),
            "WHEEL_CABIN": (sc.shade(Image.new("RGB", (64, 64), look.get("cabin", (176, 40, 44))), 7, 0.03), None, 0.5, 500),
            **{name: (draw(), None, 1.0, 400) for name, draw in s.get("ground_images", {}).items()},
            "WALL_PAINT": (vn.wall(look.get("wall", (24, 38, 78)), wave=look.get("waves"), teeth=look.get("teeth"), second=look.get("wall_two")), None, 0.8, 300), "TECPRO": (vn.tecpro(*look.get("tecpro", ((206, 208, 212), (178, 28, 34)))), None, 0.8, 300),
            **({"WALL_ELSE": (vn.wall(look["wall_else"]), None, 0.8, 300)} if "wall_else" in look else {}),
            "GLASS_DARK": (vn.dark_glass(look.get("glass", (26, 52, 48))), None, 0.22, 400),
            "KERB_LINE": (sc.shade(Image.new("RGB", (64, 64), look.get("kerb_line", (34, 66, 168))), 73, 0.06, (1, 8)), None, 0.9, 120),
            "TYRE_STACK": (vn.tyre_wall(*look.get("tyres", ((178, 28, 34), (206, 206, 202)))), None, 0.9, 300),
            "CATCH_FENCE": (vn.mesh(), "BLEND", 0.8, 300), "DARK_STEEL": (sc.shade(Image.new("RGB", (64, 64), (44, 46, 50)), 8, 0.05), None, 0.7, 300), "TRUSS": (vn.lattice(), "MASK", 0.6, 400),
            "TEAM_KIT": (vn.kit_colours(), None, 0.4, 400), "PIT_CONCRETE": (vn.slabs(), None, 0.95, 400),
            "ASPHALT_PLAIN": (sc.shade(Image.new("RGB", (1024, 1024), look.get("streets", (86, 86, 86))), 31, 0.05, (0.7, 3, 40)), None, 1.0, 400),
            "EDGE_WEAR": (vn.edge_wear((114, 103, 84), reach=0.5, force=0.8) if "dunes" in s else vn.edge_wear(look.get("soil", (88, 80, 58)), force=0.6), "BLEND", 1.0, 200),
            "ASPHALT_PATCH": (vn.patches(), "BLEND", 1.0, 200),
            "TYRE_MARKS": (vn.tyre_marks(), "BLEND", 0.8, 160),
            "KERB_FLAT": (sc.shade(Image.new("RGB", (128, 128), look.get("kerb_flat", (52, 128, 104))), 64, 0.07, (0.8, 5)), None, 0.95, 250),
            **ts.images(),
            **{f"KERB_{k.upper()}": (vn.kerb(blocks=c), None, 0.9, 250) for k, c in KERBS.items()},
            **{f"COAT_{k.upper()}": (sc.shade(Image.new("RGB", (256, 256), look.get("coats", {}).get(k, c)), 65 + i, 0.07, (0.8, 4, 25)), None, 0.95, 300) for i, (k, c) in enumerate(PAINT.items())},
            "KERB_BLOCKS": (vn.kerb(*look.get("kerb", ((176, 22, 26), (214, 214, 210)))), None, 0.9, 250),
            "RUNOFF_BANDS": (vn.bands(look.get("bands", [(0, 1.6, (42, 70, 52)), (1.6, 1.8, (190, 190, 186)), (4.4, 7.4, (30, 38, 62)), (7.8, 8.6, (100, 32, 34))])), None, 0.95, 300),
            "STAND_BACK": (vn.facade(accent=look.get("accent", (30, 48, 92))), None, 0.7, 400), "STAND_FASCIA": (sc.shade(Image.new("RGB", (128, 128), look.get("fascia", (214, 216, 220))), 9, 0.02), None, 0.6, 400),
            "GLASS_CURTAIN": (vn.curtain(), None, 0.25, 400), "GARAGE_ROOM": (vn.garages(), None, 0.8, 400), "GARAGE_SIGN": (vn.headers(), None, 0.6, 400), "GARAGE_FLOOR": (sc.shade(Image.new("RGB", (128, 128), (150, 152, 156)), 10, 0.03), None, 0.5, 400),
            "LED_PANEL": (vn.panel(), None, 0.5, 400), "SIGNAL_GLASS": (Image.new("RGB", (16, 16), (26, 24, 26)), None, 0.3, 200), "DISTANCE_BOARD": (vn.digits(), None, 0.7, 400), "LAMP_FACE": (vn.lamp(), None, 0.5, 6000),
            "PEOPLE": (vn.people(look.get("shirts"))(), "MASK", 0.95, 400), "FLAGS": (vn.flags(look.get("flags", [(196, 40, 44), (230, 230, 226), (40, 70, 140), (226, 190, 60)]))(), None, 0.8, 500),
            "SCRIM": (vn.scrim("", look.get("scrim", ((22, 58, 110), (232, 232, 228), (196, 40, 44)))), None, 0.9, 500),
            "ROCK": (sc.shade(Image.new("RGB", (256, 256), look.get("rock", (128, 104, 74))), 71, 0.22, (1, 4, 18)), None, 1.0, 400),
            "PIT_PANEL": (vn.panels(look.get("panel", (62, 65, 70))), None, 0.45, 500), "BRASS": (Image.new("RGB", (16, 16), (186, 146, 58)), None, 0.4, 600),
            "PAGODA_RED": (sc.shade(Image.new("RGB", (64, 64), (168, 48, 34)), 73, 0.06), None, 0.8, 600),
            "TUNNEL_LIGHT": (Image.new("RGB", (16, 16), (250, 246, 232)), None, 0.6, 600),
            "PARK_ROOF": (sc.shade(Image.new("RGB", (256, 256), look.get("park", (176, 26, 30))), 72, 0.05, (1, 8, 40)), None, 0.4, 6000),
            "RAIL_BOARDS": (vn.rail_boards(s["name"], look.get("scrim", ((22, 58, 110), (232, 232, 228), (196, 40, 44)))), None, 0.8, 400),
            "SIGNS": (dt.signs(look.get("sign", (20, 34, 72))), None, 0.7, 500), "GROUND_NAME": (dt.ground_name(s["name"]), "BLEND", 0.95, 500),
            "CAR_PAINT": (vn.paints(), None, 0.35, 300),
            "SAUSAGE": (sc.shade(Image.new("RGB", (64, 64), (176, 138, 30)), 22, 0.05), None, 0.85, 250), "SIGNAL_ORANGE": (sc.shade(Image.new("RGB", (64, 64), (206, 92, 26)), 15, 0.04), None, 0.7, 500), "HOUSE_BOX": (sc.shade(Image.new("RGB", (64, 64), (206, 206, 202)), 16, 0.04), None, 0.8, 500), "AWNING": (vn.awning(), None, 0.9, 500),
            "BULL": (sc.shade(Image.new("RGB", (256, 256), look.get("bull", (122, 74, 44))), 18, 0.16, (1, 5, 24)), None, 0.7, 600), "COASTER": (sc.shade(Image.new("RGB", (32, 32), look.get("coaster", (190, 44, 48))), 19, 0.03), None, 0.5, 500),
            "DRS_BOARD": (vn.drs_picture(), None, 0.7, 500), "SKYLINE": (vn.towers_picture(), None, 0.9, 6000),
            "TURF": (sc.shade(Image.new("RGB", (128, 128), look.get("turf") or (40, 84, 54)), 17, 0.08, (0.7, 3)), None, 1.0, 300),
            "LAWN": (sc.shade(Image.new("RGB", (256, 256), look.get("lawn", (62, 78, 38))), 27, 0.16, (0.7, 3, 14)), None, 1.0, 400),
            "SEA": (sc.shade(Image.new("RGB", (512, 512), look.get("water", (26, 44, 50))), 26, 0.12, (2, 7)), None, 0.15, 6000),
        }

    even = ("EDGE_WEAR", "TYRE_MARKS", "ASPHALT_PATCH")
    glow = {"TUNNEL_LIGHT": 1.0, "LED_SCREEN": 0.85, "LAMP_FACE": 1.0, "GARAGE_ROOM": 0.35}
    # Windows that show light after dark: strength, size of a pane in the picture (x, y), share of lit panes.
    WINDOWS = {"GLASS_FRONT": (0.17, 128, 256, 0.7), "GLASS_CURTAIN": (0.15, 1024, 512, 1.0), "STAND_BACK": (0.14, 64, 128, 0.5), "HOUSE_WALL": (0.17, 64, 128, 0.4), "HOUSE_WALL_B": (0.17, 64, 128, 0.4), "HALL_WALL": (0.06, 1024, 512, 1.0), "SKYLINE": (0.4, 10, 12, 0.35)}

    def light(self, name, image):
        if name == "GRID_SHELL" and self.spec.get("shell_light"):
            y, x = np.mgrid[:image.height, :image.width] / image.height
            a, b = (np.array(c, float) for c in self.spec["shell_light"])
            mix = (0.5 + 0.5 * np.sin(2 * np.pi * (x + y)))[..., None]
            return Image.fromarray(np.uint8((a * mix + b * (1 - mix)) * (0.35 + 0.65 * (np.asarray(image.convert("L"), float) / 255 < 0.75))[..., None])), 0.24
        if name not in self.WINDOWS:
            return None
        force, wide, high, share = self.WINDOWS[name]
        pixels = np.asarray(image.convert("RGB"), float)
        if name == "SKYLINE":
            pane = pixels[..., 2] > pixels[..., 0] + 12
        else:
            pane = (pixels.max(-1) < 135) & (pixels[..., 2] >= pixels[..., 0])
        y, x = np.mgrid[:image.height, :image.width]
        rng = np.random.default_rng(12)
        rooms = rng.random((image.height // high + 1, image.width // wide + 1))
        tone = rng.uniform(0.45, 1.0, rooms.shape)[y // high, x // wide] * (rooms[y // high, x // wide] < share)
        warm = np.where((rooms[y // high, x // wide] * 97 % 1 < 0.7)[..., None], (255, 218, 168), (226, 234, 255))
        return Image.fromarray(np.uint8(warm * (tone * pane)[..., None])), force

    def finish(self, name, image):
        """The game brightens dark leaves and leaves grass as it is, so give both the tone they should have."""
        aim = self.spec.get("tones", {}).get(name) or {"TREES": (76, 92, 50), "TREES_CONIFER": (66, 86, 54), "TREES_LEAF": (90, 112, 58), "TREES_SPRUCE": (72, 94, 58), "TREES_BLOSSOM": (204, 154, 168), "GRASS_A": (74, 98, 46), "GRASS_B": (72, 96, 48), "GRAVEL": (108, 103, 93)}.get(name)
        if name in self.spec.get("ground_images", {}):
            aim = None
        if not aim:
            return image
        meadow = name in ("GRASS_A", "GRASS_B")
        if meadow or name == "GRAVEL":                   # a larger piece of ground, with room for dry and lush patches in it
            small = image.resize((512, 512), Image.LANCZOS)
            image = Image.new(image.mode, (1024, 1024))
            for k in range(4):
                image.paste(small, (k % 2 * 512, k // 2 * 512))
        pixels = np.asarray(image, float).copy()
        solid = pixels[..., 3] > 127 if pixels.shape[2] == 4 else np.ones(pixels.shape[:2], bool)
        mean = pixels[solid][:, :3].mean(0)
        contrast = 0.75 if name == "TREES_LEAF" else 0.95 if name.startswith("TREES") else 0.6
        pixels[..., :3] = np.array(aim) * (1 + contrast * (pixels[..., :3] / mean - 1))
        if meadow:
            patch = sc.grain(pixels.shape[:2], 41 if name == "GRASS_A" else 42, 5, 24, 90)
            patch = np.clip(patch / patch.std() * 0.5, -1, 1)[..., None]
            dry = self.spec.get("dry", 0.6)
            pixels[..., :3] *= np.where(patch > 0, 1 + patch * dry * np.array([0.52, 0.2, 0.3]), 1 + patch * np.array([0.24, 0.12, 0.2]))
        if name == "GRAVEL":         # raked furrows, darker where cars or feet have been
            size = pixels.shape[0]
            y, x = np.mgrid[:size, :size] / size * 2 * np.pi
            rake = np.sin(24 * y + 1.6 * np.sin(x) + 0.5 * np.sin(3 * x + 1)) * np.clip(1 + 0.35 * sc.grain((size, size), 44, 40), 0.2, 1.8)
            patch = np.clip(sc.grain((size, size), 43, 18, 80), -2, 2)
            pixels[..., :3] *= (1 + 0.065 * rake + 0.055 * patch)[..., None]
        return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)), image.mode)

    def field_picture(self, colour):
        x = np.arange(512)
        row = 1 + 0.1 * np.sin(x / 512 * 2 * np.pi * 14)
        return sc.shade(Image.fromarray(np.uint8(np.clip(np.array(colour)[None, None] * row[None, :, None] * np.ones((512, 1, 1)), 0, 255))), 27, 0.07, (1, 6, 60))

    def painted(self, colours):
        y, x = np.mgrid[:256, :256]
        pick = ((x + y) // 64) % 2
        return sc.shade(Image.fromarray(np.uint8(np.where(pick[..., None] == 0, colours[0], colours[1]))), 28, 0.05)

    # --- barriers ---
    def build_barriers(self):
        beds = whole(self.gravel.union(self.banded)).buffer(4)
        stands = unary_union([s["shape"].buffer(16) for s in self.stands]) if self.stands else Polygon()
        self.edges = []
        for ring in [self.free.exterior] + list(self.free.interiors):
            count = max(8, round(ring.length / 4))
            points = np.array([ring.interpolate(i / count, normalized=True).coords[0] for i in range(count + 1)])
            inward = np.roll(points[:-1], -1, 0) - np.roll(points[:-1], 1, 0)
            inward = np.c_[-inward[:, 1], inward[:, 0]] / np.maximum(np.hypot(*inward.T), 1e-6)[:, None]
            inward = np.vstack([inward, inward[:1]])
            test = shapely.contains(self.free, shapely.points(points + inward * 0.12)).mean() > shapely.contains(self.free, shapely.points(points - inward * 0.12)).mean()          # a rail between two roads is a slit 0.3 m wide
            inward = inward if test else -inward
            ground = self.land.height(points)
            # Between two roads of different height the built ground can lie above the land it follows and would bury the barrier.
            built = np.maximum(self.surface(points), self.surface(points + inward * 0.3))
            if (buried := built - ground > 0.12).any():
                at = self.tree.query(points[buried])[1] * STEP
                print("  barriers lifted out of the ground:", int(buried.sum()), "of", len(ground), "up to", round(float((built - ground).max()), 2), "m near", sorted({int(m // 50 * 50) for m in at})[:24])
                ground = np.where(buried, built, ground)
                near = np.convolve(buried, np.ones(13), "same") > 0          # one even line, not a step at every post
                ground = np.where(near, np.maximum(ground, gaussian_filter1d(maximum_filter1d(ground, 7, mode="wrap"), 3, mode="wrap")), ground)
            rows = np.stack([np.c_[points[:, 0], ground + y, points[:, 1]] for y in (-0.8, 3.2)], 1)
            middle = (points[1:] + points[:-1]) / 2
            open_ = shapely.distance(self.gap, shapely.linestrings(np.stack([points[:-1], points[1:]], 1))) < 0.1 if self.deck.any() else np.zeros(count, bool)
            for run in np.split(np.arange(count), np.flatnonzero(np.diff(open_.astype(int))) + 1):
                if not open_[run[0]]:
                    self.add_solid("barrier_walls", sheet(rows[np.r_[run, run[-1] + 1]], np.zeros((len(run) + 1, 2, 2))))
            hidden = (shapely.distance(self.garages, shapely.points(middle)) < 1.6) | open_
            _, near = self.tree.query(middle)
            metre, side = near * STEP, np.sign(((middle - self.path[near]) * self.right[near]).sum(1))
            foam = shapely.contains(beds, shapely.points(middle + inward[:-1] * 1.0)) & ~hidden
            real = self.measured.barrier(middle) if self.measured and "barriers" in self.measured else None
            if real is not None:
                foam = tidy(np.isin(real, ("tyres", "tecpro")), 2) & ~hidden
            rows = np.zeros(count, bool)
            for b in self.spec["banners"]:
                for a, z, where in self.stretches(b):
                    rows |= ((metre >= a) & (metre <= z) if a <= z else (metre >= a) | (metre <= z)) & (side == where)
            boards = rows.copy()
            watched = shapely.contains(stands, shapely.points(middle))
            close = np.hypot(*(middle - self.path[near]).T) < self.half + self.spec.get("wall_within", 7.5)
            wall = (watched | rows | close) & ~foam & ~hidden
            wall = tidy(wall, 4) & ~foam & ~hidden
            if real is not None:
                wall = (tidy(real == "wall", 3) & (not self.steel) | rows & (not self.spec.get("rows_on_rail"))) & ~foam & ~hidden
            self.rail(points, inward, ground, np.flatnonzero(~hidden & ~wall & ~foam))
            self.rail_boards(points, inward, ground, ~hidden & ~wall & ~foam & (np.hypot(*(middle - self.path[near]).T) < self.half + self.spec.get("rail_boards", 17)))
            self.rail_boards(points, inward, ground, wall & ~boards, 0.06, (0.3, 1.04), self.spec.get("wall_boards", 9))
            thick = np.clip(shapely.distance(self.road, shapely.points(points)) - 0.75, 0.3, 1.1)          # thinner where the road passes close by
            self.edges.append({"points": points, "inward": inward, "ground": ground, "metre": metre, "side": side, "front": np.where(foam, thick[:-1], np.where(wall, 0.0, 0.12)), "used": hidden})
            strips = lambda run: np.r_[run, run[-1] + 1]
            thin = shapely.contains(self.free, shapely.points(points - inward * 0.6))          # a wall seen from both sides: each face keeps to its own half
            away = thin[:-1] & (((self.path[near] - middle) * inward[:-1]).sum(1) < 0)          # the side that the road does not see
            for run in pieces_of(foam):
                run = strips(run)
                at = np.arange(len(run)) * 4 / 6
                rows = np.stack([np.c_[points[run, 0] + inward[run, 0] * d, ground[run] + y, points[run, 1] + inward[run, 1] * d] for y, d in ((-0.1, thick[run]), (1.2, thick[run]), (1.2, -0.1))], 1)
                stack = "TYRE_STACK" if real is not None and (real[run[:-1]] == "tyres").mean() > 0.5 else "TECPRO"
                self.add(stack, sheet(rows[:, :2], np.stack(np.broadcast_arrays(at[:, None], np.array([1.0, 0.0])[None]), -1)))
                self.add(stack, sheet(rows[:, 1:], np.stack(np.broadcast_arrays(at[:, None], np.array([0.12, 0.2])[None]), -1)))
                self.add_solid("barrier_tyres", sheet(rows[:, :2], np.zeros((len(run), 2, 2))))
            for run in pieces_of(wall):
                run = strips(run)
                at = np.arange(len(run)) * 4 / 8
                rows = np.stack([np.c_[points[run, 0] + inward[run, 0] * d, ground[run] + y, points[run, 1] + inward[run, 1] * d] for y, d in ((-0.3, 0.0), (0.0, 0.0), (1.1, -0.04), (1.1, np.where(thin[run], -0.1, -0.4)), (-0.3, np.where(thin[run], -0.1, -0.45)))], 1)
                coat = np.stack(np.broadcast_arrays(at[:, None], np.array([1.0, 1.0, 0.03, 0.0, 0.7])[None]), -1)
                if main := self.spec.get("wall_main"):          # the walls beside the main straight have their own colour
                    where = metre[run[:-1]]
                    here = (where >= main[0]) | (where <= main[1]) if main[0] > main[1] else (where >= main[0]) & (where <= main[1])
                    for mask, name in ((here, "WALL_PAINT"), (~here, "WALL_ELSE")):
                        for piece in pieces_of(mask):
                            piece = np.r_[piece, piece[-1] + 1]
                            self.add(name, sheet(rows[piece], coat[piece]))
                else:
                    self.add("WALL_PAINT", sheet(rows, coat))
            fenced = tidy(((wall | self.steel) & (watched | boards | self.spec.get("fence_walls", False))) | (foam & watched) | (foam & self.spec.get("fence_foam", True)), 3) & ~hidden
            for m0, m1, where in self.spec.get("fences", []):
                fenced |= (metre >= m0) & (metre <= m1) & (side == where) & ~hidden
            # The outside of every bend has a fence, a little longer than the bend itself.
            turn = np.sign(self.bend) * (np.abs(self.bend) > 1 / 330)
            outer = np.stack([gaussian_filter1d((turn == w).astype(float), 8, mode="wrap") > 0.12 for w in (-1, 1)])
            fenced |= np.where(side > 0, outer[0][near], outer[1][near]) & (np.hypot(*(middle - self.path[near]).T) < self.half + 40) & ~hidden
            fenced = tidy(fenced, 5) & ~hidden & ~away
            for run in pieces_of(fenced):
                run = strips(run)
                for name, parts in vn.catch_fence(points[run] - inward[run] * 0.22, ground[run], inward[run], straight=self.steel or self.spec.get("fence_straight", False)).items():
                    for part in parts:
                        self.add("STAND_STEEL" if name == "DARK_STEEL" and self.spec.get("fence_light") else name, part)

    def stretches(self, b):
        """Where the boards of a slot stand: (from, to, side), one or several."""
        parts = b.get("parts") or [(b["from"], b["to"], b["side"])] if b["kind"] == "row" else []
        return [(a % self.length, z % self.length, side) for a, z, side in parts]

    def rail_boards(self, points, inward, ground, where, out=0.11, high=(0.22, 1.14), rest=15):
        """Printed boards in front of the guardrail, in stretches, wherever it stands near the road."""
        rest = self.spec.get("rail_rest", rest)
        for run in pieces_of(where):
            at = 2 + int(self.rng.integers(0, 6))
            while at + 6 < len(run):
                long_ = int(self.rng.integers(6, 23))
                part = run[at:min(at + long_, len(run) - 2)]
                at += long_ + int(self.rng.integers(4, rest))
                if len(part) < 5:
                    continue
                share = self.spec.get("board_share", 1.0)          # some circuits leave most of their guardrails bare
                if share < 1 and self.rng.random() > share:
                    continue
                part = np.r_[part, part[-1] + 1]
                forward = points[part[1]] - points[part[0]]
                way = np.sign(forward[0] * inward[part[0], 1] - forward[1] * inward[part[0], 0]) or 1
                row = int(self.rng.choice(4, p=[0.34, 0.26, 0.16, 0.24]))
                if row == 2 and share < 1 and abs(self.bend[self.tree.query(points[part[len(part) // 2]])[1]]) < 1 / 400:          # arrows only where the road turns
                    row = 0
                u = np.arange(len(part)) * 0.5 * way
                shape = [np.c_[points[part, 0] + inward[part, 0] * out, ground[part] + y, points[part, 1] + inward[part, 1] * out] for y in high]
                v = np.array([row * 0.25 + 0.249, row * 0.25 + 0.001])
                self.add("RAIL_BOARDS", sheet(np.stack(shape, 1), np.stack(np.broadcast_arrays(u[:, None], v[None]), -1)))

    def build_bridge(self):
        """The road over the road: shoulders, side beams, underside, parapets and the walls it rests on."""
        if not self.deck.any():
            return
        half, (end, begin) = self.half, self.over
        index = self.span(begin, end)
        along = np.arange(len(index)) * STEP / 4
        rows = lambda index, profile: np.stack([self.offset(index, np.full(len(index), o), y) for o, y in profile], 1)
        uv = lambda along, across: np.stack(np.broadcast_arrays(along[:, None], np.array(across, float)[None]), -1)
        for side in (-1, 1):
            shoulder = rows(index, [(side * half, -0.005), (side * (half + 1.2), -0.005)])
            self.add("STAND_CONCRETE", upright(sheet(shoulder, uv(along, (0, 0.3)))))
            self.add_solid("asphalt_deck", upright(sheet(shoulder, uv(along, (0, 0.3)))))
            self.add("STAND_CONCRETE", sheet(rows(index, [(side * (half + 1.2), 0), (side * (half + 1.2), -1.3)]), uv(along, (0, 0.35))))
            far = self.span(begin - 14, end + 14)
            step = np.arange(len(far)) * STEP / 4
            self.add("STAND_CONCRETE", sheet(rows(far, [(side * (half + 0.8), -0.6), (side * (half + 0.8), 1.0), (side * (half + 1.15), 1.0), (side * (half + 1.15), -0.6)]), uv(step, (0, 0.4, 0.5, 0.9))))
            self.add_solid("barrier_walls", sheet(rows(far, [(side * (half + 0.8), -0.6), (side * (half + 0.8), 3.0)]), uv(step, (0, 1))))
            # Printed boards: arrows and the name on the inside, the name on the beam above the lower road.
            for run, out, low, high, row, look in ((far, half + 0.78, 0.14, 0.94, 2, -1), (index, half + 1.22, -1.22, -0.1, 0, 1)):
                facing = self.right[run[0]] * side * look
                way = np.sign(self.ahead[run[0], 0] * facing[1] - self.ahead[run[0], 1] * facing[0])
                self.add("RAIL_BOARDS", sheet(rows(run, [(side * out, low), (side * out, high)]), uv(way * np.arange(len(run)) * STEP / 8, (row * 0.25 + 0.249, row * 0.25 + 0.001))))
            line = self.offset(far, np.full(len(far), side * (half + 1.0)))
            self.fence(line[:, [0, 2]], line[:, 1], 1.0, 3.6)
        self.add("STAND_CONCRETE", sheet(rows(index, [(-half - 1.2, -1.3), (half + 1.2, -1.3)]), uv(along, (0, 3))))
        # The walls it rests on.
        for m in (begin + 3, end - 3):
            i = self.at(m)
            yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
            self.drop({"STAND_CONCRETE": [sc.block([-0.6, -9, -half - 1.2], [0.6, -1.25, half + 1.2])]}, *self.path[i], yaw, self.heights[i])

    def fence(self, points, ground, low=0.0, high=4.2):
        rows = np.stack([np.c_[points[:, 0], ground + y, points[:, 1]] for y in (low, high)], 1)
        self.add("DEBRIS_FENCE", sheet(rows, np.stack(np.broadcast_arrays(np.arange(len(points), dtype=float)[:, None], np.array([1.0, 0.0])[None]), -1)))

    # --- buildings ---
    def surface(self, points):
        """Height of the ground as it is built: between its corners it can lie lower or higher than the land it follows."""
        points = np.atleast_2d(np.asarray(points, float))
        height = self.land.height(points)
        if not hasattr(self, "ground_tree"):
            return height
        at, face = self.ground_tree.query(shapely.points(points), predicate="intersects")
        a, b, c = (self.ground_mesh[face, k] for k in range(3))
        p = points[at]
        det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        u = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / det
        v = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / det
        height[at] = u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2]
        return height

    def drop(self, parts, x, z, yaw=0.0, y=None, grade=0.0):
        """Parts by material at a place on the ground."""
        y = self.surface([[x, z]])[0] if y is None else y
        for name, pieces in parts.items():
            for p in pieces:
                self.add(name, sc.moved(p, x, y, z, yaw, grade))

    def signal(self, parts, lamps, x, z, yaw, y):
        """Lamp housings at a place; keeps where each lamp ends up for the game."""
        self.drop(parts, x, z, yaw, y)
        c, s = np.cos(yaw), np.sin(yaw)
        for group, places in lamps.items():
            for a, up, b, number in places:
                row = [x + a * c + b * s, y + up, z - a * s + b * c, s, 0.0, c]
                self.lamps[group].append([round(float(v), 3) for v in row] + ([number] if group in ("red", "pit_exit") else []))

    def build_pits(self):
        g, side = self.spec["garages"], self.side
        width, y = g["bays"] * g["bay"], self.pit_y
        building, self.pit_top = vn.pit_building(g["bays"], g["bay"], g["depth"], g["floors"], g.get("roof_reach", 6.5), g.get("style", "wing"), g.get("lean", 1.3), g.get("fins", True))
        if self.profile is None:
            self.drop(building, self.pit_x, side * self.front, 0 if side > 0 else np.pi, y(self.pit_x), self.grade * side)
        else:          # every bay at the height of the lane in front of it
            for name, pieces in building.items():
                for p in pieces:
                    p = sc.moved(p, self.pit_x, 0.0, side * self.front, 0 if side > 0 else np.pi)
                    p["vertices"][:, 1] += y(p["vertices"][:, 0])
                    self.add(name, p)
        # Pit wall between the lane and the road, with a fence.
        z, ends = side * self.wall_z, self.wall_ends
        edge = self.half * self.wide[self.tree.query([self.pit_x, 0])[1]]
        x = np.arange(ends[0], ends[1] + 0.1, 4.0)
        gap = np.array([self.road.distance(Point(v, z)) for v in x])          # it ends where the road bends towards it
        good = np.flatnonzero(gap > min(0.6 * np.median(gap), 1.2))
        x = x[good[0]: good[-1] + 1]
        top, deep = y(x), -0.5 + 0 * x
        if self.own_level():          # the wall holds the higher side
            row = np.flatnonzero(np.abs(self.lane[:, 1]) < self.front)
            row = row[np.argsort(self.lane[row, 0])]
            beside = np.interp(x, self.lane[row, 0], self.lane_height[row]), self.road_y(x, z)
            top, deep = np.maximum(*beside), -0.5 - np.abs(beside[0] - beside[1])
        wall = np.array([[[a, h + (b if b > 0 else e), z + c] for b, c in ((-0.5, 0.25), (1.05, 0.25), (1.05, -0.25), (-0.5, -0.25))] for a, h, e in zip(x, top, deep)])
        uv = np.stack(np.broadcast_arrays((x / 8)[:, None], np.array([1.0, 0.03, 0.0, 0.7])[None]), -1)
        self.add("WALL_PAINT", sheet(wall, uv))
        self.pit_wall = (x[0], x[-1], z - side * 0.28)
        if g.get("tower", 1):
            tower = g.get("tower", 1)
            spots = [(self.pit_x + t * (width / 2 + 10), side * (self.front + back)) for t in (tower, -tower) for back in range(8, 30, 3)]
            spot = next((p for p in spots if not self.free.buffer(1).intersects(box(p[0] - 8.5, p[1] - 8.5, p[0] + 8.5, p[1] + 8.5))), None)
            if spot:
                self.drop(vn.control_tower(g["floors"] + 4), *spot, 0, y(spot[0]))
                self.tower = box(spot[0] - 9, spot[1] - 9, spot[0] + 9, spot[1] + 9)
            else:
                print("  no room for the control tower")
        solid = np.array([[[a, h + (b if b > 0 else e), z + c] for b, c in ((-0.5, 0.25), (3.0, 0.25), (3.0, -0.25), (-0.5, -0.25))] for a, h, e in zip(x, top, deep)])
        self.add_solid("barrier_pit", sheet(solid, np.zeros(solid.shape[:2] + (2,))))
        for name, parts in vn.catch_fence(np.c_[x, np.full(len(x), z)], top, np.tile([0.0, -float(side)], (len(x), 1)), 3.3, 1.05, self.steel).items():
            for part in parts:
                self.add(name, part)
        for k, a in enumerate(np.linspace(self.pit_x - width / 2 + 12, self.pit_x + width / 2 - 12, 10)):
            self.drop(vn.perch(k), a, z + side * 0.55, 0 if side > 0 else np.pi, y(a))
        # Start gantry.
        start, y = self.start_line + 12, lambda x, z=0.0: float(self.road_y(x, z))
        lights, lamps = vn.start_lights()
        self.lamps = {"red": [], "green": [], "yellow": [], "pit_exit": []}
        if not any(b.get("start") for b in self.spec["banners"]):          # else the measured one is built with the banners
            above, aside = 4.75, 0.0
            if over := self.spec.get("start_over"):          # what really stands there: parts, foot of the lamps, metres to the right
                make, above, aside, ahead = over
                start = self.start_line + ahead
                self.drop(make(), start, 0, 0, y(start, 0))
            else:
                self.drop(self.portal(2 * edge + 5, 6.4, 1.6, 1.4), start, 0, 0, y(start, 0))
                self.name_beam(edge + 2.5, 6.5, 1.4, 0.77, (start, 0, 0, y(start, 0)))
            self.signal(lights, lamps, start - (0.35 if over else 1.05), aside, -np.pi / 2, y(start, 0) + above)
        # Light at the end of the pit lane, on the far side from the road.
        i = np.argmin(np.abs(self.lane[:, 0] - (self.pit_x + width / 2 + 22)) + (np.sign(self.lane[:, 1]) != side) * 1e6)
        go = self.lane[min(i + 3, len(self.lane) - 1)] - self.lane[max(i - 3, 0)]
        go = go / np.hypot(*go) * (1 if go[0] > 0 else -1)
        out = np.array([-go[1], go[0]]) * side
        spot = self.lane[i] + out * 4.4
        parts, lamps = vn.exit_light()
        self.signal(parts, {"pit_exit": lamps}, *spot, np.arctan2(*-go), self.lane_height[i] + self.dip[i])
        # Paddock: transporters behind the garages, the teams' guest houses facing them, then cars.
        cars, back, turn = self.small_cars(), self.front + g["depth"], 0 if side > 0 else np.pi
        teams = [(5, 11), (0, 8), (8, 1), (1, 9), (9, 11), (10, 5), (11, 4), (6, 0), (5, 8), (3, 1)]
        for row, gap, chance in ((11, 4.2, 0.85), (33, 13.5, 0.95), (46, 3.1, 0.8)):
            if row > g.get("yard", 60) - 7 or (row == 33 and not g.get("guests", True)):
                continue
            for a in np.arange(self.pit_x - width / 2 - 15, self.pit_x + width / 2 + 15, gap):
                spot = (a, side * (back + row))
                if self.rng.random() > chance or not self.paddock.contains(Point(spot).buffer(3)):
                    continue
                team = teams[int(np.clip((a - self.pit_x + width / 2) / width * 10, 0, 9))]
                if row == 11:
                    self.drop(vn.transporter(*team), *spot, turn + self.rng.uniform(-0.02, 0.02), y(a))
                elif row == 33:
                    self.drop(vn.hospitality(*team), *spot, turn + np.pi, y(a))
                else:
                    self.drop(cars[self.rng.integers(len(cars))], *spot, turn, y(a))
        for a in np.arange(self.pit_x - width / 2, self.pit_x + width / 2 + 1, 45):
            self.drop(vn.mast(12, 3), a, side * (back + 36), 0, y(a))

    def far_landmark(self, parts, x, z, yaw=0.0):
        """Something big beyond the edge, pulled closer like the hills."""
        spot, shrink = self.nearer([[x, z]])
        y = self.land.height([[x, z]])[0] * shrink[0]
        for pieces in parts.values():
            for q in pieces:
                q["vertices"][:, :3] *= shrink[0]
        self.drop(parts, *spot[0], yaw, y)

    def small_cars(self, plain=False):
        if not hasattr(self, "_cars"):
            self._cars = {far: [vn.small_car(kind, k, far) for kind, some in (("saloon", range(8)), ("suv", (0, 1, 2, 3, 5)), ("van", (0, 3))) for k in some] for far in (False, True)}
        return self._cars[plain]

    def build_stands(self):
        for s in self.stands:
            if s["make"]:          # a stand drawn for this place, bay by bay
                yaw = np.arctan2(*s["look"])
                spots = [(parts, s["edge"] + s["along"] * x) for parts, x in s["make"](s["length"])]
                grounds = self.land.height(np.array([p for _, p in spots]) - s["look"] * 3)
                for (parts, p), here in zip(spots, grounds):
                    self.drop(parts, *p, yaw, here if s["steps"] else np.median(grounds))
                continue
            ends = np.array([s["edge"] - s["along"] * s["length"] / 2, s["edge"] + s["along"] * s["length"] / 2])
            pieces = max(1, round(s["length"] / 60))
            for k in range(pieces):
                a, b = (ends[0] + (ends[1] - ends[0]) * t for t in (k / pieces, (k + 1) / pieces))
                ha, hb = self.land.height(np.array([a, b]) )
                ground = max(ha, hb, *self.land.height(np.array([a, b]) - s["look"] * 6)) if abs(ha - hb) < 0.6 else None
                yaw = np.arctan2(s["look"][0], s["look"][1])
                length = np.hypot(*(b - a))
                grade = (hb - ha) / length if ground is None else 0.0
                lower = s["depth"] - s["upper"]
                reach = self.spec.get("lounge", (0, 0)) if s["roof"] is True and abs(a[1] + b[1]) < 160 else (0, 0)
                hall = reach[0] < (a[0] + b[0]) / 2 < reach[1]
                parts, place = vn.stand(length - 0.4, lower, s["roof"] is True and not s["upper"] and not hall and self.spec.get("roofs", True)), (*((a + b) / 2), yaw, (ha + hb) / 2 if ground is None else ground, grade)
                self.drop(parts, *place)
                if hall:
                    self.drop(vn.lounge(length, lower, 2.1 + (lower - 3.0) / 0.85 * 0.46 + 3.0), *place)
                if s["upper"]:       # a second tier behind and above the first
                    behind = (a + b) / 2 - s["look"] * (lower - 2.0)
                    self.drop(vn.stand(length - 0.4, s["upper"] + 2.0, s["roof"] is True, first=2.1 + (lower - 3.0) / 0.85 * 0.46 + 3.6), *behind, *place[2:])
                if s["canopies"]:    # membrane roofs in a row, one every `gap` metres
                    radius, high, gap = s["canopies"]
                    for at in np.arange(gap / 2, length, gap):
                        spot = a + (b - a) * at / length - s["look"] * lower * 0.55
                        self.drop(vn.lotus(radius, high), *spot, self.rng.uniform(0, 0.3), place[3])
                if s["roof"] == "tents":
                    self.drop(sc.tents(length, s["depth"], 6.5 + s["depth"] * 0.45), *place)

    def build_houses(self):
        off = unary_union([self.free.buffer(2.5), self.tower, self.bridge.buffer(4), self.garages.buffer(3)] + [s["shape"].buffer(2) for s in self.stands])
        count = 0
        self.built = self.spec["estate"](self) if "estate" in self.spec else []
        cleared = box(*self.spec["cleared"]) if "cleared" in self.spec else Polygon()          # here every house is one of our own
        for kind, high, floors, ring in self.map["buildings"]:
            shape = Polygon(ring[0]).buffer(0)
            if cleared.intersects(shape):
                continue
            if kind in ("grandstand", "roof") or shape.area < 14 or shape.geom_type != "Polygon" or shape.intersects(off):
                continue
            if any(shape.contains(Point(p)) or shape.distance(Point(p)) < 3 for p in self.spec.get("remove", [])):
                continue
            middle = np.array(shape.centroid.coords[0])
            if np.hypot(*(middle - self.land.centre)) > self.land.radius - 30:
                continue
            simple = shape.simplify(0.6)
            box4 = shape.minimum_rotated_rectangle
            pitched = shape.area < self.spec.get("pitched_below", 420) and shape.area / max(box4.area, 1) > 0.72
            hall = any(box(*b).contains(Point(middle)) for b in self.spec.get("halls", []))          # no homes in the paddock
            pitched = pitched and not hall
            small = hall or kind in ("garage", "shed", "hut", "outbuilding", "allotment_house") or shape.area < 45
            high = high or floors * 3.1 or self.spec.get("heights", {}).get(kind) or (2.6 if small else 5.8 if shape.area < 420 else 7.5 if shape.area < 1500 else 9.0)
            ring = np.array((box4 if pitched else simple).exterior.coords)
            if len(ring) < 4 or pitched and len(ring) != 5:
                continue
            if pavilion := self.spec.get("pavilions"):          # small halls with a hipped roof, as in a garden
                low, top = pavilion
                if low < shape.area < top and middle[1] * self.side > 70:
                    edge = np.array(box4.exterior.coords)
                    a, b = edge[1] - edge[0], edge[2] - edge[1]
                    self.drop(sc.pavilion(np.hypot(*a) / 2, np.hypot(*b) / 2, high), *middle, np.arctan2(-a[1], a[0]), float(self.land.height(ring).max()))
                    self.built.append(shape.buffer(5))
                    count += 1
                    continue
            walls, roof = sc.house(ring, float(self.land.height(ring).min()), high, "pitched" if pitched else "flat")
            style = "SHED_WALL" if small or shape.area > 700 or kind in ("hangar", "industrial", "cowshed", "stable", "farm") else ("HOUSE_WALL", "HOUSE_WALL_B")[count % 3 == 0]
            glass = [h for p, h in self.spec.get("glass", {}).items() if shape.contains(Point(p))]
            if glass:
                high, pitched, style = glass[0], False, "GLASS_FRONT"
                walls, roof = sc.house(np.array(simple.exterior.coords), float(self.land.height(ring).min()), high, "flat", 4.0)
            if style == "SHED_WALL" and shape.area > 260:          # halls: one picture over the whole height
                style = "HALL_WALL"
                for w in walls:
                    v = w["vertices"]
                    v[:, 6] = v[:, 6] * 6 / 24 + count % 4 / 4
                    v[:, 7] = np.clip((v[:, 7] * 3.0) / high, 0, 1.0)
            elif style.startswith("HOUSE_WALL") and not pitched and count % 5 == 1:
                style = "GLASS_FRONT"
            for w in walls:
                self.add(style, w)
            if roof is None:
                top = float(self.land.height(ring).min()) + high
                self.flat_shape(simple, top, "ROOF_FLAT", 0.25)
                for _ in range(min(6, int(shape.area / 250))):          # machines on the roof
                    x0, z0, x1, z1 = shape.bounds
                    p = self.rng.uniform((x0, z0), (x1, z1))
                    if shape.buffer(-2.5).contains(Point(p)):
                        self.drop({"STAND_FASCIA": [sc.block([-1.4, 0, -0.9], [1.4, 1.3, 0.9])]}, *p, self.rng.choice([0, np.pi / 2]) + np.arctan2(*(ring[1] - ring[0])), top)
            else:
                self.add("ROOF_TILE", roof)
            self.built.append(shape.buffer(5))
            count += 1
        print(f"  {count} buildings, {len(self.stands)} stands")

    # --- small things ---
    def build_sights(self):
        """Single buildings that belong to the place: what, metre, side, metres behind the barrier, turn, clear radius."""
        self.houses = len(self.built)
        for make, metre, side, back, turn, wide in self.spec.get("sights", []):
            for more, along in sorted(((m, a) for m in range(0, 60, 6) for a in range(-80, 81, 16)), key=lambda q: q[0] + abs(q[1]) * 0.4):          # the nearest place where nothing is in the way
                p, _ = self.edge_of_track(metre + along, side)
                if p is None:
                    continue
                p = p + self.unit[self.at(metre + along)] * side * (back + more)
                spot = Point(p).buffer(wide)
                if not (self.streets.intersects(spot) or not self.outline.contains(spot) or any(q.intersects(spot) for q, _ in self.ponds) or self.free.intersects(spot) or any(b.intersects(spot) for b in self.built) or any(s["shape"].intersects(spot) for s in self.stands)):
                    break
            else:
                print("  no room for a sight at", metre)
                continue
            look = self.path[self.at(metre)] - p
            y = self.land.height(p + np.array([[-wide, 0], [wide, 0], [0, -wide], [0, wide], [0, 0]]) * 0.6)
            self.drop(make(), *p, np.arctan2(*look) + turn, y.max() - 0.3 if np.ptp(y) < 2 else y.mean())
            self.built.append(spot)
            print("  sight at", metre + along, "moved back", more)
        for m0, m1, side, yard in self.spec.get("old_pits", []):
            self.build_old_pits(m0, m1, side, yard)

    def build_old_pits(self, m0, m1, side, yard, long=24.0, back=5.0):
        """A row of old garages along the road, stepped down the hill like the road; up to `yard` it stands on the paved yard."""
        places = np.arange(m0 + long / 2, m1, long)
        for k, m in enumerate(places):
            i = self.at(m)
            p, d = self.edge_of_track(m, side)
            if p is None:
                continue
            out = self.right[i] * side
            p = self.path[i] + out * (max(self.edge_of_track(m + t, side)[1] or 0 for t in (-12, 0, 12)) + back)
            along = self.ahead[i]
            corners = [p + along * x + out * z for x, z in ((-long / 2, 0), (long / 2, 0), (long / 2, 10), (-long / 2, 10))]
            shape = Polygon(corners)
            if m > yard and self.streets.intersects(shape.buffer(-0.5)) or self.free.intersects(shape) or any(b.intersects(shape.buffer(-1)) for b in self.built[:self.houses]) or any(s["shape"].intersects(shape) for s in self.stands):
                print("  no room for old garages at", m)
                continue
            y = self.land.height(np.array([p + along * x for x in (-long / 2, 0, long / 2)]))
            self.drop(vn.old_pits(long, stairs=k == len(places) - 1), *p, np.arctan2(*out), y.max() + 0.1)
            self.built.append(shape.buffer(1.5))

    def edge_of_track(self, metre, side):
        """Where the barrier is, straight out from a point of the lap."""
        i = self.at(metre)
        for d in np.arange(self.half + 1, 140, 0.25):
            p = self.out(i, side * d)
            if not self.free.contains(Point(p)):
                return p, d
        return None, None

    def build_props(self):
        """Marshal towers, distance boards, floodlights and parked cars."""
        taken = unary_union([s["shape"].buffer(3) for s in self.stands] + [self.garages.buffer(3), self.tower] + [b.buffer(-4) for b in self.built])
        self.spots = []
        posts = self.measured.rows("posts") if self.measured and "posts" in self.measured else []
        for p in posts:          # where the real ones stand, behind the barrier
            i = self.tree.query(p)[1]
            side = np.sign((p - self.path[i]) @ self.unit[i])
            while self.free.distance(Point(p)) < 1.9 and self.road.distance(Point(p)) < 90:
                p = p + self.unit[i] * side * 0.5
            if taken.contains(Point(p)) or self.streets.contains(Point(p)):
                continue
            self.drop(vn.marshal_post("HOUSE_BOX" if self.steel else "SIGNAL_ORANGE"), *p, np.arctan2(*(-self.unit[i] * side)))
            self.spots.append((p, 6))
        if self.measured and "props" in self.measured:
            props.place(self)
        for m in self.spec.get("gantries", []):
            i = self.at(m)
            left, right = (min(self.edge_of_track(m, s)[1] or 9, 24) + 0.6 for s in (-1, 1))
            place = (*(self.path[i] + self.unit[i] * (right - left) / 2), np.arctan2(-self.ahead[i, 1], self.ahead[i, 0]), self.heights[i])
            self.drop(self.portal(left + right, 6.4, 1.3, 1.1), *place)
            self.name_beam((left + right) / 2, 6.5, 1.1, 0.62, place)
        for k, m in enumerate([] if len(posts) else self.spec.get("marshals", np.arange(120, self.length - 100, 230))):
            i = self.at(m)
            side = -np.sign(self.bend[i]) if abs(self.bend[i]) > 1 / 600 else (-1 if k % 2 else 1)
            p, d = self.edge_of_track(m, side)
            if p is None:
                continue
            p = p + self.unit[i] * side * 2.6
            if taken.contains(Point(p)) or self.free.distance(Point(p)) < 1.8:
                continue
            self.drop(vn.marshal_post("HOUSE_BOX" if self.steel else "SIGNAL_ORANGE"), *p, np.arctan2(*(-self.right[i] * side)))
            self.spots.append((p, 6))
            # Beside every second post a tractor or an ambulance waits.
            if k % 2 == 0:
                for shift in (9, -9, 13, -13):
                    q, e = self.edge_of_track(m + shift, side)
                    q = None if q is None else q + self.unit[self.at(m + shift)] * side * 4.6
                    if q is not None and not taken.contains(Point(q)) and self.free.distance(Point(q)) > 2.6 and not any(pond.contains(Point(q)) for pond, _ in self.ponds):
                        parts = vn.recovery_tractor(10) if k % 4 == 0 else vn.rescue_van(11, 8)
                        self.drop(parts, *q, np.arctan2(*(self.ahead[self.at(m + shift)] * np.sign(shift))))
                        self.spots.append((q, 5))
                        break
        self.build_lights(taken)
        self.build_life(taken)
        self.build_signs()
        self.signals = []
        count = round(self.length / 260)
        for m in self.spec.get("panels", np.arange(count) * self.length / count + 20):
            m, known = m if isinstance(m, tuple) else (m, 0)
            i = self.at(m)
            side = known or -np.sign(self.bend[self.at(m + 60)]) or 1
            sides = [(self.edge_of_track(m, s)[1] or 99, s) for s in (side, -side)]
            d, side = sides[0] if sides[0][0] < (60 if known else 24) else min(sides)
            if d > 60:
                continue
            p = self.out(i, side * d)
            look = -self.ahead[i] - self.right[i] * side * 0.25
            look /= np.hypot(*look)
            y = self.land.height([p])[0]
            self.drop(vn.flag_panel(), *p, np.arctan2(*look), y)
            at = p + look * 0.1
            self.signals.append([round(float(v), 3) for v in (m, at[0], y + 3.1, at[1], look[0], 0.0, look[1])])
        self.build_drs()
        for m, side in self.spec.get("brake_boards", []):
            for k, back in enumerate((50, 100, 150)):
                i = self.at(m - back)
                d = min(self.edge_of_track(m - back, side)[1] or 99, self.half + 5.5)
                p = self.out(i, side * (d - 0.1))
                look = np.arctan2(-self.ahead[i, 0], -self.ahead[i, 1])
                front = [[[-0.36, 1.25, 0], [0.36, 1.25, 0], [0.36, 3.75, 0], [-0.36, 3.75, 0]]]
                self.drop({"DISTANCE_BOARD": [sc.quads(front, [[[k / 4, 1], [k / 4 + 0.25, 1], [k / 4 + 0.25, 0], [k / 4, 0]]])],
                           "DARK_STEEL": [sc.block([-0.38, 1.22, -0.14], [0.38, 3.78, -0.02], bottom=True), sc.block([-0.05, -0.3, -0.12], [0.05, 1.25, -0.04])]}, *p, look)
        for m, side, *more in self.spec.get("screens", []):
            wide, away = (*more, 11.0, 7.0)[:2] if len(more) < 2 else more[:2]
            for shift in (0, -12, 12, -24, 24, -36, 36, -50, 50):          # clear of the road, also where another part of the lap runs behind the bend
                p, d = self.edge_of_track(m + shift, side)
                p = None if p is None else p + self.unit[self.at(m + shift)] * side * away
                if p is not None and self.road.distance(Point(p)) > wide / 2 + 4:
                    break
            else:
                print(f"  no room for the screen at {m}")
                continue
            if shift:
                print(f"  screen at {m} moved by {shift}")
            m += shift
            if taken.distance(Point(p)) < wide / 2:
                print(f"  screen at {m} stands in a building")
            back = more[2] if len(more) > 2 else 60
            look = self.path[self.at(m - back)] - p
            self.drop(vn.screen(wide), *p, np.arctan2(*look))
            self.spots.append((p, wide))
            self.spots += [(p + look / np.hypot(*look) * t, 6.5) for t in (9, 18, 27, 36)]          # nothing grows in front of it
        cars = self.small_cars()
        spots = []
        for g in lines_of(self.parking):
            if g.area < 120:
                continue
            frame = np.array(g.minimum_rotated_rectangle.exterior.coords)
            u, v = frame[1] - frame[0], frame[3] - frame[0]
            if np.hypot(*u) < np.hypot(*v):
                u, v = v, u
            lu, lv = np.hypot(*u), np.hypot(*v)
            u, v = u / lu, v / lv
            corner = frame[0]
            for b in (r + o for r in np.arange(3, lv - 2, 16.5) for o in (0, 5.2) if r + o < lv - 2):
                for a in np.arange(3, lu - 2, 2.9):
                    p = corner + u * a + v * b
                    if self.rng.random() < self.spec.get("parked", 0.5) and g.contains(Point(p).buffer(2.4)):
                        spots.append((self.near_tree.query(p)[0], *p, np.arctan2(v[0], v[1])))
        spots.sort()
        for away, x, z, yaw in spots[: self.spec.get("cars", 220)]:
            cars = self.small_cars(away > 55)
            self.drop(cars[self.rng.integers(len(cars))], x, z, yaw + (np.pi if self.rng.random() < 0.5 else 0))
        print(f"  {min(len(spots), self.spec.get('cars', 220))} parked cars")

    def behind(self, metre, side, back, clear=2.0):
        """A place `back` metres behind the barrier, or None when something stands there."""
        p, d = self.edge_of_track(metre, side)
        if p is None:
            return None
        p = p + self.unit[self.at(metre)] * side * back
        spot = Point(p)
        if self.deck.any() and self.bridge.distance(spot) < clear + 4:
            return None
        if self.free.distance(spot) < min(back, clear) * 0.8 or self.taken.distance(spot) < clear or self.streets_wide.contains(spot) or any(q.contains(spot) for q, _ in self.ponds) or any(np.hypot(*(p - o)) < clear for o, _ in self.spots) or back > 5 and self.views.contains(spot):
            return None
        return p

    def build_life(self, taken):
        """What a race weekend adds: cameras, crowds on the banks, flags, tents and stalls."""
        self.taken = taken
        self.streets_wide = unary_union([LineString(line).buffer(3.5) for subtype, kind, line in self.map["roads"] if subtype == "road" and kind in ROADS and kind != "track"])
        spec, count = self.spec, 0
        # Television cameras outside the bends.
        bends = [run for run in runs(np.abs(self.bend) > 1 / 160) if len(run) > 6]
        for run in bends:
            i = run[len(run) // 2]
            side = -np.sign(self.bend[i])
            p = self.behind(i * STEP, side, 3.2, 2.5)
            if p is None:
                p = self.behind(i * STEP + 25, side, 3.2, 2.5)
            if p is not None:
                look = self.path[(i - 15) % len(self.path)] - p
                self.drop(vn.camera_tower(self.rng.choice([5.5, 7.5])), *p, np.arctan2(*look))
                self.spots.append((p, 5))
        # Spectators standing on the banks.
        for m0, m1, side, back, rows in spec.get("banks", []):
            for row in range(rows):
                points, start = [], self.rng.random()
                for m in np.arange(m0, m1 + 1, 8):
                    p, d = self.edge_of_track(m, side)
                    q = None if p is None else p + self.unit[self.at(m)] * side * (back + row * 1.7 + 0.5 * np.sin(m / 11 + row))
                    if q is None or taken.contains(Point(q)) or self.free.distance(Point(q)) < 1.5 or self.rng.random() < 0.12:
                        points.append(None)
                    else:
                        points.append(q)
                run = []
                for q in points + [None]:
                    if q is not None and (not run or np.hypot(*(q - run[-1])) < 16):
                        run.append(q)
                        continue
                    if len(run) > 1:
                        line = np.array(run)
                        part = vn.row_of_people(line, self.land.height(line), self.rng.integers(4), start)
                        middle = self.path[self.tree.query(line.mean(0))[1]] - line.mean(0)
                        normal = np.array([line[-1, 1] - line[0, 1], line[0, 0] - line[-1, 0]])
                        self.add("PEOPLE", part)
                        count += 16
                    run = [q] if q is not None else []
        # Flags on poles, tents and stalls behind the stands.
        for s in self.stands:
            back = s["edge"] - s["look"] * (s["depth"] + 9)
            yaw = np.arctan2(*-s["look"])
            for k, a in enumerate(np.arange(-s["length"] / 2 + 5, s["length"] / 2 - 4, 9.0)):
                p = back + s["along"] * a - s["look"] * (k % 2) * 5
                if taken.contains(Point(p).buffer(3)) or self.free.distance(Point(p)) < 6 or self.streets_wide.contains(Point(p)):
                    continue
                self.drop(vn.marquee() if k % 3 == 0 else vn.stall(k=int(self.rng.integers(4))), *p, yaw)
                self.spots.append((p, 6))
            for k, a in enumerate(np.arange(-s["length"] / 2, s["length"] / 2 + 1, 12.0)):
                p = s["edge"] + s["along"] * a - s["look"] * (s["depth"] + 3.5)
                if not self.free.buffer(1).contains(Point(p)):
                    self.drop(vn.flag_pole(k, 9.0), *p, 0.6)
        for m0, m1, side, back in spec.get("flag_rows", []):
            for k, m in enumerate(np.arange(m0, m1, 12)):
                p = self.behind(m, side, back, 1.2)
                if p is not None:
                    self.drop(vn.flag_pole(k), *p, 0.6)
        for m0, m1, side, back in spec.get("villages", []):       # rows of tents behind the barrier
            for k, m in enumerate(np.arange(m0, m1, 7.0)):
                p = self.behind(m, side, back + (k % 3 == 1) * 2.0, 4.0)
                if p is not None:
                    self.drop(vn.marquee() if k % 2 else vn.stall(k=k), *p, np.arctan2(*(-self.right[self.at(m)] * side)))
                    self.spots.append((p, 5))
        for m, side in spec.get("drs", []):
            p, d = self.edge_of_track(m, side)
            i = self.at(m)
            p = self.out(i, side * (min(d or 99, self.half + 5) - 0.4))
            self.drop(vn.drs_board(), *p, np.arctan2(*-self.ahead[i]))
        for m0, m1, side in self.spec.get("blossom", []):          # rows of cherry trees
            for m in np.arange(m0, m1, 8.5):
                p = self.behind(m, side, 9.5 + self.rng.uniform(-0.6, 0.6), 3.0)
                if p is not None:
                    self.drop(self.broadleaf("TREE_SAKURA", True), *p, self.rng.uniform(0, 6.28), self.surface([p])[0] - 0.15)
                    self.spots.append((p, 4))
        self.build_photographers()
        self.build_hills()
        self.build_belts()
        self.build_camps()
        # A skyline far away: (bearing from, to, distance, how many, tallest).
        for a0, a1, away, many, tall in spec.get("skyline", []):
            for a in self.rng.uniform(a0, a1, many):
                r = away * self.rng.uniform(0.85, 1.25)
                spot = self.land.centre + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * r
                high = tall * self.rng.uniform(0.35, 1.0) ** 1.5
                (x, z), shrink = self.nearer(spot)
                part = vn.tower_block(self.rng.uniform(22, 48) * shrink, self.rng.uniform(20, 40) * shrink, high * shrink, self.rng.integers(4))
                self.add("SKYLINE", sc.moved(part, x, self.land.height([spot])[0] * shrink, z, self.rng.uniform(0, 1.5)))

    def build_camps(self):
        """Camp sites of the spectators on open meadows beside the lap: tents, caravans and their cars."""
        want = self.spec.get("camps", 0)
        if not want:
            return
        shut = unary_union([self.taken, self.free.buffer(9), self.streets_wide, self.woods.buffer(3), self.parking] + [b for b in self.built] + [q.buffer(6) for q, _ in self.ponds])
        shapely.prepare(shut)
        found = []
        for m in np.arange(0, self.length, 40):
            i = self.at(m)
            for side in (-1, 1):
                p, _ = self.edge_of_track(m, side)
                if p is None:
                    continue
                across, back = np.meshgrid(np.arange(-33, 34, 6.2), np.arange(13, 56, 6.8))
                spots = p + self.ahead[i] * across.ravel()[:, None] + self.unit[i] * side * back.ravel()[:, None]
                spots = spots + self.rng.uniform(-1.4, 1.4, spots.shape)
                spots = spots[~shapely.intersects(shut, shapely.buffer(shapely.points(spots), 2.6)) & (np.abs(self.near_tree.query(spots)[0]) > self.half + 14)]
                if len(spots) >= 24:          # a site on rising ground shows above the barrier
                    rise = np.mean(self.land.height(spots)) - self.heights[i]
                    found.append((len(spots) * np.clip(0.3 + rise / 5, 0.05, 1.6), m, side, spots))
        chosen = []
        for many, m, side, spots in sorted(found, key=lambda q: -q[0]):
            if len(chosen) == want:
                break
            if any(min(abs(m - o), self.length - abs(m - o)) < self.length / want * 0.45 for o in chosen):
                continue
            chosen.append(m)
            busy = [o for o, _ in self.spots]
            busy = cKDTree(np.array(busy)) if busy else None
            for p in spots[self.rng.random(len(spots)) < 0.8]:
                if busy is not None and busy.query(p)[0] < 3.5:
                    continue
                kind, yaw = self.rng.random(), self.rng.choice([0, np.pi / 2, np.pi]) + np.arctan2(*self.ahead[self.at(m)]) + self.rng.normal(0, 0.25)
                colour = int(self.rng.choice(vn.TENT_COLOURS))
                if kind < 0.6:
                    size = self.rng.uniform(0.85, 1.35)
                    self.drop(vn.tent(colour, 1.5 * size, 1.35 * size, 1.9 * size), *p, yaw)
                elif kind < 0.78:
                    self.drop(vn.caravan(colour), *p, yaw)
                elif kind < 0.94:
                    self.drop(vn.small_car(self.rng.choice(["saloon", "suv", "van"]), int(self.rng.integers(0, 8)), True), *p, yaw)
                else:
                    self.drop(vn.flag_pole(int(self.rng.integers(4)), 6.0), *p, 0.6)
                self.spots.append((p, 3))
        print("  camps at", [int(m) for m in chosen])

    def nearer(self, spots):
        """Pull far land closer and shrink it to match: phones draw no further than about 1.8 km."""
        away = np.asarray(spots, float) - self.land.centre
        r = np.hypot(away[..., 0], away[..., 1])
        edge, depth = self.land.radius * np.cos(np.pi / 96), 620.0
        out = np.where(r > edge, edge + depth * (1 - np.exp(-(r - edge) / depth)), r)
        shrink = out / np.maximum(r, 1e-6)
        return self.land.centre + away * shrink[..., None], shrink

    def build_belts(self):
        """Fill the land behind the barriers: stretches of trees, printed fences, cabins and grassy mounds in turn."""
        plan = self.spec.get("belts")
        if not plan:
            return
        kinds, shares = zip(*plan.items())
        count, tried = {}, (0, 0)
        palms = [sc.palm(self.rng, self.rng.uniform(6.5, 10.5), 1.0) for _ in range(6)]
        for side in (-1, 1):
            m = 0.0
            while m < self.length - 40:
                span = self.rng.uniform(60, 150)
                kind = self.rng.choice(kinds, p=np.array(shares) / sum(shares))
                stops = np.arange(m, min(m + span, self.length - 10), 8.0)
                m += span + 6
                count[kind] = count.get(kind, 0) + 1
                if kind == "none":
                    continue
                if kind == "PALM" or kind.startswith("TREE_"):
                    gap = {"PALM": 11, "TREE_BUSH": 4}.get(kind, 8)
                    for x in np.arange(stops[0], stops[-1], gap):
                        for back in (self.spec.get("palms_back", (12.5,)) if kind == "PALM" else (12.5,) if kind == "TREE_BUSH" else self.spec.get("rows_back", (12.5, 19.0))):
                            p = self.behind(x + self.rng.uniform(-2, 2), side, back + self.rng.uniform(-1.2, 1.2), 2.2)
                            tried = np.array(tried) + (1, p is not None)
                            if p is None or (not self.woods.is_empty and self.woods.contains(Point(p))):
                                continue
                            if kind == "PALM":
                                self.drop(palms[self.rng.integers(6)], *p, self.rng.uniform(0, 6.28))
                            else:
                                y = self.surface([p])[0] - 0.15
                                self.drop(self.broadleaf(kind, True), *p, self.rng.uniform(0, 6.28), y)
                            self.spots.append((p, 3))
                elif kind == "cabins":
                    for k, x in enumerate(np.arange(stops[0], min(stops[-1], stops[0] + 70), 7.5)):
                        p = self.behind(x, side, 12.5, 4.0)
                        if p is not None:
                            self.drop(vn.cabin(int(self.rng.integers(6))), *p, np.arctan2(*(-self.right[self.at(x)] * side)))
                            self.spots.append((p, 5))
                elif kind in ("scrim", "mound"):
                    line = []
                    reach = (4.4,) if kind == "scrim" else (11.0, 18.0, 26.0)
                    for x in list(stops) + [None]:
                        p = [None if x is None else self.behind(x, side, b, 1.0 if kind == "scrim" else 2.5) for b in reach]
                        if line and p[0] is not None:          # past a corner the next post can stand on the other side of the road
                            step = LineString([line[-1][0], p[0]])
                            if step.length > 18 or step.distance(self.road) < (3 if kind == "scrim" else 6):
                                p = [None]
                        if all(q is not None for q in p):
                            line.append((p[0], self.right[self.at(x)] * side))
                            continue
                        if len(line) > (2 if kind == "scrim" else 4):
                            at, out = (np.array(v) for v in zip(*line))
                            along = np.r_[0, np.cumsum(np.hypot(*np.diff(at, axis=0).T))]
                            if kind == "scrim":
                                y = self.land.height(at)
                                rows = np.stack([np.c_[at[:, 0], y + h, at[:, 1]] for h in (0.1, 2.3)], 1)
                                for turn in (1, -1):
                                    part = sheet(rows, np.stack(np.broadcast_arrays((along / -16)[:, None], np.array([1.0, 0.0])[None]), -1))
                                    if turn < 0:
                                        part = {"vertices": part["vertices"] * ([1, 1, 1, -1, -1, -1, -1, 1]), "faces": part["faces"][:, ::-1].copy()}
                                    self.add("SCRIM", part)
                            else:
                                ease = np.minimum(1, np.minimum(np.arange(len(at)), np.arange(len(at))[::-1]) / 2.5)
                                high = self.rng.uniform(*self.spec.get("mounds", (2.6, 4.2)))
                                ease = ease * (1 + 0.16 * np.sin(np.arange(len(at)) * 1.9) + 0.1 * np.sin(np.arange(len(at)) * 0.8 + high))
                                ds, hs = np.linspace(0, 16, 7), high * np.sin(np.linspace(0, np.pi, 7)) ** 1.3
                                rows = []
                                for d, h in zip(ds, hs):
                                    q = at + out * d
                                    rows.append(np.c_[q[:, 0], self.land.height(q) - 0.25 + h * ease, q[:, 1]])
                                rows = np.stack(rows, 1)
                                part = upright(sheet(rows, rows[..., [0, 2]] * 0.21))
                                self.add("GRASS_A" , part)
                                for a, *_ in line:
                                    self.spots.append((a + out[0] * 8, 9))
                        line = []
        print("  belts", {str(k): v for k, v in count.items()}, "trees tried and set", *tried)

    def build_masts(self, masts, taken):
        """Tall poles where the measurement has them, each turned to the nearest piece of road."""
        import oasis
        for x, z, high in masts:
            p = np.array([x, z], float)
            near = self.path[self.tree.query(p)[1]]
            spot = Point(p)
            if self.free.buffer(0.6).contains(spot) or self.road.distance(spot) < 6 or self.pit.distance(spot) < 2 or self.garages.buffer(1).contains(spot) or taken.contains(spot) or any(s["shape"].buffer(2).contains(spot) for s in self.stands):
                continue
            yaw, y = np.arctan2(*(near - p)), self.surface([p])[0]
            if high < 18:          # street lamps
                self.drop(vn.lamp_post(high - 1.0, 2.0, self.steel), x, z, yaw, y)
                self.heads.append(sc.moved(vn.lamp_head(), x + np.sin(yaw) * 2.3, y + high - 1.8, z + np.cos(yaw) * 2.3, yaw))
                self.spots.append((p, 3))
                continue
            parts = oasis.tall_mast(high)
            lamps = [sc.moved(q, x, y, z, yaw) for q in parts.pop("LAMP_FACE")]
            self.drop(parts, x, z, yaw, y)
            start = np.cumsum([0] + [len(q["vertices"]) for q in lamps])
            self.heads.append({**lamps[0], "vertices": np.vstack([q["vertices"] for q in lamps]), "faces": np.vstack([q["faces"] + k for q, k in zip(lamps, start)])})
            self.spots.append((p, 3))
        self.add("LAMP_FACE", self.heads.pop())
        print(f"  {len(self.heads)} floodlight masts of {len(masts)}")

    def build_lights(self, taken):
        """Floodlights: masts round the lap, and one long girder above the wall opposite the pits."""
        self.heads = []
        if masts := self.measured and self.measured.data.get("masts"):
            return self.build_masts(masts, taken)

        def head(p, yaw, y):
            self.heads.append(sc.moved(vn.lamp_head(), p[0], y, p[1], yaw))
        a, b = self.spec["pit_straight"]
        x0, x1 = max(a, self.pit_x - self.spec["garages"]["bays"] * self.spec["garages"]["bay"] / 2), b - 15
        s, y = -self.side, lambda x: float(self.road_y(x, 0.0 if self.own_level() else -self.side * self.half))
        run = np.arange(x0, x1 + 1, 24.0)
        z = [self.edge_of_track(self.tree.query([x, 0])[1] * STEP, 1 if self.right[self.tree.query([x, 0])[1], 1] * s > 0 else -1)[1] or 12 for x in run]
        z = s * (np.median(z) + 0.75)
        for k, x in enumerate(run):
            if "roof_lamps" in self.spec:          # on the edge of the roof
                off, high = self.spec["roof_lamps"]
                for q in (x + 6, x + 18):
                    self.drop({"DARK_STEEL": [vn.beam([0, high + 0.4, 0], [0, high + 0.4, -s * 1.6], 0.14)]}, q, s * off, 0, y(q))
                    head((q, s * (off - 1.6)), 0, y(q) + high)
                continue
            self.drop({"DARK_STEEL": [sc.block([-0.22, -1, -0.22], [0.22, 11.2, 0.22])]}, x, z, 0, y(x))
            if k:
                self.drop({"TRUSS": [vn.truss([run[k - 1], y(run[k - 1]) + 11, z], [x, y(x) + 11, z], 1.0)]}, 0, 0, 0, 0)
                for t in (0.25, 0.75):
                    q = run[k - 1] + 24 * t
                    self.drop({"DARK_STEEL": [vn.beam([0, 10.6, 0], [0, 10.6, -s * 2.0], 0.14)]}, q, z, 0, y(q))
                    head((q, z - s * 2.0), 0, y(q) + 10.3)
        posts = []
        for m in np.arange(0, self.length, self.spec.get("lamp_gap", 46 if self.spec.get("lattice") else 58)):
            i = self.at(m)
            if x0 - 20 < self.path[i, 0] < x1 + 20 and abs(self.path[i, 1]) < 3:
                continue
            for side in ((1, -1) if self.bend[i] < 0 else (-1, 1)):
                p, d = self.edge_of_track(m, side)
                if p is not None and d < self.half + 26 and not self.views.contains(Point(p + self.right[i] * side * 1.4)) and not taken.contains(Point(p + self.right[i] * side * 1.4)) and self.free.distance(Point(p + self.right[i] * side * 1.4)) > 0.7:
                    break
            else:
                continue
            p = p + self.unit[i] * side * 1.4
            inner = -self.right[i] * side
            yaw, reach = np.arctan2(*inner), min(5.5, d - self.half + 1)
            y0 = self.surface([p])[0]
            if any(np.hypot(*(p - q)) < 16 for q in posts):
                continue
            posts.append(p)
            self.drop(vn.mast(13.0, reach) if self.spec.get("lattice") else vn.lamp_post(13.0, reach, self.steel), *p, yaw, y0)
            head(p + inner * (reach + 0.3), yaw, y0 + 12.2)
            self.spots.append((p, 4))
        self.add("LAMP_FACE", self.heads.pop())
        print(f"  {len(self.heads)} floodlights")

    # kind: lowest, highest, half width against height, boughs, bare share of the trunk
    BROAD = {"TREE_PINE": (13, 25, 0.19, 15, 0), "TREE_OAK": (9, 14, 0.42, 20, 0.12), "TREE_ROWAN": (7.5, 12, 0.31, 16, 0.1), "TREE_BUSH": (1.8, 4.2, 0.6, 6, 0.0), "TREE_SAKURA": (5.5, 8.0, 0.52, 18, 0.22)}

    def broadleaf(self, kind, near):
        """One of a few grown trees; the far ones are three pictures of a crown."""
        self.grown = getattr(self, "grown", {})
        if (kind, near) not in self.grown:
            low, high, wide, cards, bare = self.BROAD[kind]
            size = self.spec["trees"].get("size", 1.0)
            if kind == "TREE_PINE":
                self.grown[kind, near] = [sc.spruce(self.rng, self.rng.uniform(low, high) * size, wide * self.spec["trees"].get("full", 1.0) * self.rng.uniform(0.85, 1.2), cards if near else 0, self.spec["trees"].get("lit", 1.0)) for _ in range(14)]
                return self.grown[kind, near][0]
            self.grown[kind, near] = [sc.broadleaf(self.rng, self.rng.uniform(low, high) * size, wide * self.rng.uniform(0.9, 1.15), cards if near else 0, bare, kind != "TREE_BUSH") for _ in range(14)]
            if kind == "TREE_SAKURA":
                for tree in self.grown[kind, near]:
                    tree["TREES_BLOSSOM"] = tree.pop("TREES_LEAF")
        return self.grown[kind, near][self.rng.integers(14)]

    def build_trees(self):
        """Single trees along the edges of the woods, in the scrub and on their own."""
        wood = self.spec["trees"]
        off = unary_union([self.free.buffer(4), self.bridge.buffer(5), self.streets.buffer(1.5), self.dirt.buffer(0.5), self.garages.buffer(12)] + [s["shape"].buffer(3) for s in self.stands] + self.built + [p.buffer(2) for p, _ in self.ponds])
        off = off.union(unary_union([shapely.affinity.translate(s["shape"], *(s["look"] * t)).buffer(2) for s in self.stands for t in (9, 18, 27)]))
        off = off.union(self.views)
        if wood.get("clear"):
            off = off.union(unary_union([Polygon(p) for p in wood["clear"]]))
        palms = [sc.palm(self.rng, self.rng.uniform(6.5, 10.5), self.rng.uniform(0.9, 1.15)) for _ in range(10)] if "PALM" in wood["mix"] else []
        far_palms = [sc.palm(self.rng, self.rng.uniform(6.5, 10.5), 1.0, 9, 2) for _ in range(8)] if palms else []
        r = self.land.radius - 12
        pool = self.rng.uniform(-r, r, (260000, 2))
        pool = pool[np.hypot(*pool.T) < r] + self.land.centre
        where = shapely.points(pool)
        edge = whole(self.woods.difference(self.deep.buffer(-3))) if not self.woods.is_empty else Polygon()
        far = self.near_tree.query(pool)[0]
        chance = np.where(shapely.contains(edge, where), 1.0, 0) if not edge.is_empty else np.zeros(len(pool))
        if not self.scrub.is_empty:
            chance = np.maximum(chance, 0.10 * shapely.contains(self.scrub, where))
        inside = shapely.contains(self.deep, where) if not self.deep.is_empty else np.zeros(len(pool), bool)
        chance = np.maximum(chance, wood.get("loose", 0.004) * ~inside)
        chance = chance * np.clip(1.3 - far / 700, 0.35, 1)
        pick = self.rng.random(len(pool)) < chance
        pool, far = pool[pick], far[pick]
        pool = pool[~shapely.contains(off, shapely.points(pool))]
        if self.planted.area:
            pool = pool[~shapely.contains(self.planted, shapely.points(pool))]
        spots, grid = [], set()
        for p in pool:
            cell = tuple((p // wood["space"]).astype(int))
            if cell in grid or any(np.hypot(*(p - o)) < s for o, s in self.spots):
                continue
            grid.add(cell)
            spots.append(p)
        distance = self.near_tree.query(spots)[0]
        spots = np.array(spots)[np.argsort(distance)[: wood["count"]]]
        near_off = unary_union([self.free.buffer(1.2), self.bridge.buffer(3), self.garages.buffer(2)] + [s["shape"].buffer(1.5) for s in self.stands] + [b.buffer(-4) for b in self.built] + [p for p, _ in self.ponds])
        known = self.known_trees(near_off) if self.measured and "trees" in self.measured else None
        if known is not None:          # drawn trees only fill what lies beyond the surveyed ones
            apart = cKDTree(known).query(spots)[0]
            spots = spots[(apart > 14) & (self.near_tree.query(spots)[0] > wood.get("known", 150))]
        spots = np.vstack([spots] + [np.array(wood["extra"], float)]) if wood.get("extra") else spots
        kinds = self.rng.choice(list(wood["mix"]), len(spots), p=np.array(list(wood["mix"].values())) / sum(wood["mix"].values()))
        rows = [np.array(row, float) for row in wood.get("rows", [])]
        rows = [p for a, b in rows for p in np.linspace(a, b, max(2, round(np.hypot(*(b - a)) / 11))) if not off.contains(Point(p)) or self.streets.contains(Point(p))]
        if rows:
            spots, kinds = np.vstack([spots, rows]), np.r_[kinds, [wood.get("row_kind", "PALM")] * len(rows)]
        for p, kind, y in zip(spots, kinds, self.surface(spots) - 0.15):
            if kind == "PALM":
                group = palms if self.near_tree.query(p)[0] < 58 else far_palms
                self.drop(group[self.rng.integers(len(group))], *p, self.rng.uniform(0, 6.28), y)
                continue
            self.drop(self.broadleaf(kind, self.near_tree.query(p)[0] < wood.get("detail", 56)), *p, self.rng.uniform(0, 6.28), y)
        print(f"  {len(spots)} trees")
        self.build_streets()
        self.build_rocks(off)

    planted = Polygon()          # around the lap, where nothing grows but the measured trees

    def known_trees(self, off):
        """Trees that were surveyed one by one, each in its own height."""
        rows = self.measured.data["trees"]
        spots = np.array([r[1:3] for r in rows], float)
        keep = ~shapely.contains(off, shapely.points(spots))
        rows, spots = [r for r, k in zip(rows, keep) if k], spots[keep]
        for (kind, _, _, high, wide), p, y in zip(rows, spots, self.surface(spots) - 0.15):
            near = self.near_tree.query(p)[0] < self.spec["trees"].get("detail", 56)
            if kind == "palm":
                self.palms = getattr(self, "palms", None) or [[sc.palm(self.rng, self.rng.uniform(6.5, 9.5), self.rng.uniform(0.9, 1.15), *some) for _ in range(10)] for some in ((), (9, 2))]
                tree = {m: [{"vertices": q["vertices"].copy(), "faces": q["faces"]} for q in parts] for m, parts in self.palms[0 if near else 1][self.rng.integers(10)].items()}
                top = max(q["vertices"][:, 1].max() for parts in tree.values() for q in parts)
                for parts in tree.values():
                    for q in parts:
                        q["vertices"][:, :3] *= high / top
                self.drop(tree, *p, self.rng.uniform(0, 6.28), y)
                continue
            name = {"spruce": "TREE_PINE", "bush": "TREE_BUSH"}.get(kind, "TREE_OAK" if wide > high * 0.75 else "TREE_ROWAN")
            tree = {}
            for material, parts in self.broadleaf(name, near).items():
                tree[material] = [{"vertices": q["vertices"].copy(), "faces": q["faces"]} for q in parts]
            top = max(q["vertices"][:, 1].max() for parts in tree.values() for q in parts)
            reach = max(np.percentile(np.hypot(q["vertices"][:, 0], q["vertices"][:, 2]), 97) for parts in tree.values() for q in parts) * high / top
            broad = np.clip(wide * self.spec["trees"].get("full", 1.0) / 2 / reach, 0.6, 1.5)          # as wide as it is there
            broad = max(min(broad, (self.road.distance(Point(p)) - 0.8) / reach), 0.3)          # no bough at the height of a car over the road
            for parts in tree.values():
                for q in parts:
                    q["vertices"][:, :3] *= np.array([broad, 1, broad]) * high / top
            self.drop(tree, *p, self.rng.uniform(0, 6.28), y)
        print(f"  {len(spots)} surveyed trees of {len(keep)}")
        return spots

    def build_rocks(self, off):
        """Groups of boulders on open ground beside the lap."""
        kinds = [sc.rock(self.rng, 1.0) for _ in range(9)]
        for m0, m1, side, deep in self.spec.get("rock_banks", []):          # stones laid against a slope behind the guardrail
            for m in np.arange(m0, m1, 1.5):
                p, _ = self.edge_of_track(m, side)
                for row in np.arange(1.6, deep, 1.5) if p is not None else ():
                    q = p + self.unit[self.at(m)] * side * (row + self.rng.uniform(-0.5, 0.5)) + self.rng.normal(0, 0.3, 2)
                    if self.rng.random() < 0.75 and self.free.distance(Point(q)) > 0.9:
                        shape = sc.moved(kinds[self.rng.integers(9)], 0, 0, 0, 0)
                        shape["vertices"][:, :3] *= self.rng.uniform(0.55, 1.05)
                        self.drop({"ROCK": [shape]}, *q, self.rng.uniform(0, 6.28))
        for m0, m1, side, near, away, gap in self.spec.get("bush_banks", []):
            for m in np.arange(m0, m1, gap):
                p, _ = self.edge_of_track(m + self.rng.uniform(-2, 2), side)
                q = None if p is None else p + self.unit[self.at(m)] * side * self.rng.uniform(near, away)
                if q is not None and not off.contains(Point(q)):
                    self.drop(self.broadleaf("TREE_BUSH", True), *q, self.rng.uniform(0, 6.28))
        for _ in range(self.spec.get("rocks", 0)):
            i, side = self.rng.integers(len(self.path)), self.rng.choice([-1, 1])
            middle = self.out(i, side * (self.half + 9 + self.rng.exponential(28)))
            for _ in range(self.rng.integers(2, 7)):
                p = middle + self.rng.normal(0, 3.2, 2)
                if off.contains(Point(p)) or self.near_tree.query(p)[0] < self.half + 7:
                    continue
                size = self.rng.uniform(0.3, 1.0) ** 2 * 1.9
                shape = sc.moved(kinds[self.rng.integers(9)], 0, 0, 0, 0)
                shape["vertices"][:, :3] *= size
                self.drop({"ROCK": [shape]}, *p, self.rng.uniform(0, 6.28))

    def moor(self, inside, gap=15.0, count=60):
        """Yachts along the quays within a rectangle."""
        done, pool = 0, [sc.yacht(l) for l in (13.0, 18.0, 25.0)]
        for shape, level in self.ponds:
            for ring in [shape.exterior, *shape.interiors]:
                for m in np.arange(0, ring.length, gap):
                    p, q = (np.array(ring.interpolate(k % ring.length).coords[0]) for k in (m, m + 1))
                    way = (q - p) / max(np.hypot(*(q - p)), 1e-6)
                    face = np.array([-way[1], way[0]])
                    face = face if shape.contains(Point(p + face)) else -face
                    k = self.rng.integers(3)
                    spot = p + face * (9 + 4 * k)
                    if done >= count or not box(*inside).contains(Point(p)) or not shape.contains(Point(spot).buffer(7)) or self.rng.random() < 0.2:
                        continue
                    self.drop(pool[k], *spot, np.arctan2(-face[1], face[0]), level - 0.35)
                    done += 1
        print(f"  {done} yachts")

    # --- banner slots ---
    @property
    def steel(self):
        """Guardrails, straight fence posts and closed gantries instead of painted walls."""
        return bool(self.spec.get("steel"))

    def portal(self, *size):
        return (vn.box_portal if self.steel else vn.portal)(*size)

    def name_beam(self, half, low, high, out, place):
        """The name along both faces of a closed gantry."""
        if self.steel:
            faces = [[[x, low, -t * half], [x, low, t * half], [x, low + high, t * half], [x, low + high, -t * half]] for x, t in ((-out, 1), (out, -1))]
            wide = max(1, round(half / 4 / high))          # whole names only
            self.drop({"RAIL_BOARDS": [sc.quads(faces, [[[0, 0.999], [wide, 0.999], [wide, 0.751], [0, 0.751]]] * 2)]}, *place)

    def slot(self, name, shape, place, boards):
        """boards: groups (one node each) of (corner bottom left, bottom right, top right, top left) seen from the track."""
        self.slots[name] = {"shape": shape, "place": place, "nodes": boards}

    def build_banners(self):
        for b in self.spec["banners"]:
            kind = b["kind"]
            if hasattr(self, "banner_" + kind):
                getattr(self, "banner_" + kind)(b)
            elif kind == "bridge":
                i = self.at(b["at"])
                yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
                left, right = (self.edge_of_track(b["at"], s)[1] for s in (-1, 1))
                left, right = (min(d or 9, 22) + 0.8 for d in (left, right))
                centre = self.path[i] + self.unit[i] * (right - left) / 2
                y = self.heights[i]
                self.drop(self.portal(left + right), *centre, yaw, y)
                wide = min(b.get("wide", 20.0), left + right)
                nodes = []
                shift = -(right - left) / 2      # banner stays over the road
                for x, turn in ((-1.16, 1), (1.16, -1)):
                    p = np.array([[x, 6.25, shift - turn * wide / 2], [x, 6.25, shift + turn * wide / 2], [x, 6.25 + wide / 8, shift + turn * wide / 2], [x, 6.25 + wide / 8, shift - turn * wide / 2]])
                    nodes.append(sc.moved(sc.quads([p], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), *[centre[0], y, centre[1]], yaw))
                self.slot(b["slot"], "8:1", b["place"], nodes)
            elif kind == "row":
                boards, tall = [], b.get("high", 1.0)
                for e, (a, z, where) in [(e, s) for s in self.stretches(b) for e in self.edges]:
                    fits = (e["metre"] >= a) & (e["metre"] <= z) if a <= z else (e["metre"] >= a) | (e["metre"] <= z)
                    fits = fits & (e["side"] == where)
                    last, reach = len(fits) - 1, 2 if tall > 1.4 else 1          # a tall board is twice as long
                    for i in np.flatnonzero(fits & ~e["used"]):
                        if e["used"][i] or reach > 1 and (i == last or not fits[i + 1] or e["used"][i + 1]):
                            continue
                        e["used"][i: i + reach] = True
                        ends = e["points"][[i, i + reach]] + e["inward"][[i, i + reach]] * (e["front"][i: i + reach].max() + 0.03 + 0.02 * (reach - 1))
                        face = e["inward"][i]
                        order = [0, 1] if (ends[1] - ends[0]) @ [face[1], -face[0]] > 0 else [1, 0]
                        (p, q), (g, h) = ends[order], e["ground"][[i, i + reach]][order]
                        front = [[p[0], g + 0.07, p[1]], [q[0], h + 0.07, q[1]], [q[0], h + 0.07 + tall, q[1]], [p[0], g + 0.07 + tall, p[1]]]
                        boards.append(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
                if not boards:
                    print("  no boards for", b["slot"])
                nodes = [merge(boards[i:i + 14]) for i in range(0, len(boards), 14)]
                if nodes:
                    self.slot(b["slot"], "4:1", b["place"], nodes)
                    self.slots[b["slot"]]["tone"] = b.get("tone")
            elif kind == "band":          # boards in a row along the pits: on the wall, or on an edge of the building
                a, z = b.get("from", self.pit_wall[0]), b.get("to", self.pit_wall[1])
                size, across = b.get("size", 1.0), b.get("z", self.pit_wall[2])
                count = max(1, int((z - a) / (size * 4 + b.get("gap", 0.0))))
                step, boards = (z - a) / count, []
                for k in range(count):
                    m, half = a + (k + 0.5) * step, size * 2
                    low = float(self.road_y(m)) + b.get("foot", 0.04)
                    front = [[m - half, low, across], [m + half, low, across], [m + half, low + size, across], [m - half, low + size, across]]
                    if self.side > 0:          # seen from the road, on the other side
                        front = [front[i] for i in (1, 0, 3, 2)]
                    boards.append(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
                self.slot(b["slot"], "4:1", b["place"], [merge(boards[i:i + 14]) for i in range(0, count, 14)])
                self.slots[b["slot"]]["tone"] = b.get("tone")
            elif kind == "tower":
                p = np.array(b["position"], float)
                i = self.tree.query(p)[1]
                target = self.path[i] if "face" not in b else np.array(b["face"], float)
                look = np.arctan2(*(target - p))
                while self.free.buffer(2).contains(Point(p)):
                    p = p + self.right[i] * np.sign((p - self.path[i]) @ self.right[i])
                size, foot = b.get("size", 6.0), b.get("foot", 7.0)
                y = self.land.height([p])[0]
                self.drop({"TRUSS": [vn.truss([x, -2, -1.0], [x, foot + size * 0.8, -1.0], 0.7) for x in (-size * 0.3, size * 0.3)], "DARK_STEEL": [sc.block([-size / 2 - 0.15, foot - 0.15, -0.6], [size / 2 + 0.15, foot + size + 0.15, -0.02], bottom=True)]}, *p, look, y)
                front = [[-size / 2, foot, 0.01], [size / 2, foot, 0.01], [size / 2, foot + size, 0.01], [-size / 2, foot + size, 0.01]]
                self.slot(b["slot"], "1:1", b["place"], [sc.moved(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), p[0], y, p[1], look)])

    def extra(self, writer):
        total, pictures = 0, {}
        for name, s in self.slots.items():
            look = (s["shape"], s.get("tone"))
            if look not in pictures:
                pictures[look] = writer.texture(sc.neutral_banner(*SHAPES[s["shape"]], tone=s.get("tone")), 90)
            writer.doc["materials"].append({"name": f"CarraceBanner_{name}", "doubleSided": False, "pbrMetallicRoughness": {
                "baseColorTexture": pictures[look], "metallicFactor": 0.0, "roughnessFactor": 0.7}})
            for i, part in enumerate(s["nodes"]):
                writer.mesh(f"CarraceBanner_{name}_{i}", part, len(writer.doc["materials"]) - 1)
                total += len(part["faces"])
        # One node for each floodlight: the game places its lamps by them.
        lamp = next(i for i, m in enumerate(writer.doc["materials"]) if m["name"] == "LAMP_FACE") if self.heads else None
        for i, part in enumerate(self.heads):
            writer.mesh(f"FLOODLIGHT_LED_{i}", part, lamp)
            total += len(part["faces"])
        return total

    def facts(self):
        lane = np.array(LineString(np.c_[self.lane]).segmentize(4).coords)
        keep = ~shapely.contains(self.road.buffer(-1.0), shapely.points(self.lane)) | (self.dip > 1)
        lane, high = self.lane[keep], self.lane_height[keep]
        if self.dig.is_empty and not self.own_level():
            step = max(1, len(lane) // 80)
            lane, high = lane[::step], high[::step]
        else:          # a longer lane with tight bends: close points where it turns or dips
            points, kept = np.c_[lane, high * 5], [0]
            while kept[-1] < len(points) - 1:
                i = kept[-1]
                for j in range(min(i + 6, len(points) - 1), i, -1):
                    way = points[j] - points[i]
                    share = (points[i:j + 1] - points[i]) @ way / (way @ way)
                    if j <= i + 1 or np.linalg.norm(points[i:j + 1] - points[i] - share[:, None] * way, axis=1).max() < 0.2:
                        break
                kept.append(j)
            far = [0]          # the game refuses points closer than 2 m
            for j in kept[1:]:
                if np.hypot(*(lane[j] - lane[far[-1]])) > 2.6:
                    far.append(j)
            kept = far
            lane, high = lane[kept], high[kept]
            print("  pit lane points", len(lane))
        spot = lambda x, y, z: [round(float(x), 2), round(float(y) + RIDE, 2), round(float(z), 2)]
        x = self.boxes()
        middle = np.argmin(np.abs(lane[:, 0] - self.pit_x) + (np.abs(lane[:, 1]) > 45) * 1e6)
        start = self.start_line - 6
        return {
            "key": self.key, "length_m": round(float(np.hypot(*(np.roll(self.path, -1, 0) - self.path).T).sum()), 1), "author": "Own work on open map data", "source": "OpenStreetMap, Overture Maps, Terrain Tiles; parts by RCC Design", "source_rights": "CC BY 4.0, map data ODbL",
            "spawn": spot(start, self.road_y(start, 2.6 * self.spec.get("pole", 1)), 2.6 * self.spec.get("pole", 1)),
            "pit": {"line": [spot(a, b, c) for (a, c), b in zip(lane, high)], "box": spot(lane[middle, 0], high[middle], lane[middle, 1]), "half_width": 3.5,
                    "boxes": [spot(a, self.pit_y(a), self.side * self.box_z) for a in x]},
            "signals": {**self.lamps, "panels": self.signals},
            "lighting": {"floodlit": True},
            "banners": [{"slot": k, "shape": s["shape"], "place": s["place"]} for k, s in self.slots.items()],
        }


def pieces_of(mask):
    """Runs of True in an open row."""
    cut = np.flatnonzero(np.diff(mask.astype(int))) + 1
    return [run for run in np.split(np.arange(len(mask)), cut) if len(run) and mask[run[0]]]


def tidy(mask, short):
    """Close gaps and drop pieces shorter than `short`."""
    mask = mask.copy()
    for value in (False, True):
        for run in pieces_of(mask == value):
            if len(run) < short and run[0] > 0 and run[-1] < len(mask) - 1:
                mask[run] = not value
    return mask


def depth_of(frame, along):
    """True when the rectangle's first side runs across `along`."""
    u = frame[1] - frame[0]
    return abs(u @ along) < 0.5 * np.hypot(*u)


def brake_picture():
    from PIL import ImageDraw, ImageFont
    image = Image.new("RGB", (512, 128), (244, 244, 240))
    pen = ImageDraw.Draw(image)
    for k, text in enumerate(("50", "100", "150", "200")):
        pen.text((k * 128 + 64, 64), text, fill=(20, 20, 22), font=ImageFont.load_default(58), anchor="mm")
        pen.rectangle([k * 128 + 2, 2, k * 128 + 125, 125], outline=(190, 30, 34), width=7)
    return image


def main():
    source = load_kit(Path(sys.argv[1]))
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for key in sys.argv[3:] or REAL:
        print(key)
        c = RealCircuit(key, REAL[key])
        kind = next(i for i, m in enumerate(source.doc["materials"]) if m["name"] in LOOK and LOOK[m["name"]][0] == "TREES")
        _, _, _, cell, alpha, rough = LOOK[source.doc["materials"][kind]["name"]]
        c.own["TREES_CONIFER"] = (leafy(source_image(source, kind).resize((2048, 512))), alpha, rough, cell)
        c.own.update(c.spec["own_images"]() if "own_images" in c.spec else {})
        c.own["BRAKE_BOARD"] = (brake_picture(), None, 0.8, 400)
        c.plan(output / (key + ".png"))
        for step in (c.build_road, c.build_land, c.build_kerbs, c.build_loops, c.lay_strips, c.build_horizon, c.build_barriers, c.build_bridge, c.build_pits, c.build_stands, c.build_houses, c.build_sights, c.build_props, c.build_trees, c.build_banners):
            step()
        for landmark in c.spec.get("landmarks", []):
            landmark(c)
        c.own["FAR_LAND"] = (c.far_picture(), None, 1.0, 6000)
        if "peaks" in c.map:
            c.own["FAR_PEAKS"] = (c.far_picture("peaks"), None, 1.0, 6000)
        c.package(source, output / (key + ".zip"))


if __name__ == "__main__":
    main()
