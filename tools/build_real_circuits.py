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
import triangle
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

import scenery as sc
from build_circuits import KIT, STEP, Circuit, centred, levelled, lines_of, load_kit, one_sided, runs, sheet, smoothstep, upright, variants
from build_rowan_park import RIDE, merge
from glb_car import coarse, fit_budget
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
        self.centre, self.radius = np.array(circuit.spec.get("middle", (0, 0)), float), circuit.spec["radius"]

    def raster(self, grid, p):
        at = (p - grid["low"]) / grid["step"]
        return map_coordinates(grid["heights"], at.T, order=1, mode="nearest")

    def natural(self, p):
        inner = smoothstep(self.radius + 150, self.radius - 50, np.hypot(*(p - self.centre).T))
        return (self.raster(self.ground, p) * inner + self.raster(self.far, p) * (1 - inner)) - self.c.base

    def height(self, xz):
        c = self.c
        p = np.atleast_2d(np.asarray(xz, float))
        distance, index = c.near_tree.query(p, k=8)
        weight = 1 / (distance + 0.3) ** 2
        road = (weight * c.near_heights[index]).sum(1) / weight.sum(1)
        away = smoothstep(c.spec.get("bank", (13, 60))[0], c.spec.get("bank", (13, 60))[1], distance[:, 0])
        out = road * (1 - away) + self.natural(p) * away
        flat = smoothstep(35, 0, shapely.distance(c.level_zone, shapely.points(p)))
        out = out * (1 - flat) + (c.level + p[:, 0] * c.grade) * flat
        for pond, level in c.ponds:
            wet = shapely.distance(pond, shapely.points(p))
            out = np.where(wet < 12, np.minimum(out, level - 1.2 + 1.4 * smoothstep(0, 12, wet)) * smoothstep(12, 6, wet) + out * (1 - smoothstep(12, 6, wet)), out)
        return out


class RealCircuit(Circuit):
    def __init__(self, key, spec):
        self.key, self.spec = key, dict({"images": {}, "sea": None}, **spec)
        self.rng = np.random.default_rng(spec.get("seed", 1))
        self.map = json.loads(gzip.decompress((MAPS / f"{key}.json.gz").read_bytes()))
        for name in ("ground", "far"):
            self.map[name]["heights"] = np.array(self.map[name]["heights"])
        self.half = spec["width"] / 2
        self.visual, self.solid, self.slots, self.own = {}, {}, {}, self.materials()
        self.find_lap()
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
        # A map draws a hairpin with few points; keep its bend above the tightest real radius.
        for _ in range(60):
            way = np.roll(path, -4, 0) - np.roll(path, 4, 0)
            turn = np.arctan2(way[:, 1], way[:, 0])
            bend = np.abs(np.angle(np.exp(1j * (np.roll(turn, -4) - np.roll(turn, 4))))) / 8
            sharp = gaussian_filter1d((bend > 1 / self.spec.get("tightest", 17)).astype(float), 8, mode="wrap")
            if sharp.max() < 0.01:
                break
            path += (gaussian_filter1d(path, 5, axis=0, mode="wrap") - path) * np.clip(sharp * 2, 0, 1)[:, None]
        a, b = self.spec["pit_straight"]
        ease = smoothstep(a - 90, a, path[:, 0]) * smoothstep(b + 90, b, path[:, 0]) * (np.abs(path[:, 1]) < 12)
        path[:, 1] *= 1 - ease
        path = even(path, STEP)
        first = np.argmin(np.hypot(path[:, 0] - self.spec["start"] + 6, path[:, 1]))
        self.path = np.roll(path, -first, 0)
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
        zone = (np.abs(self.path[:, 1]) < 3) & (self.path[:, 0] > a) & (self.path[:, 0] < b)
        self.grade, self.level = np.polyfit(self.path[zone, 0], soft[zone], 1)
        ease = smoothstep(a - 110, a, self.path[:, 0]) * smoothstep(b + 110, b, self.path[:, 0]) * (np.abs(self.path[:, 1]) < 60)
        ease = gaussian_filter1d(ease, 3, mode="wrap")
        ease[zone] = 1
        soft = soft * (1 - ease) + (self.level + self.grade * self.path[:, 0]) * ease
        self.base = self.level
        self.level = 0.0
        self.heights = soft - self.base
        for m0, m1, change in self.spec.get("height_fix", []):
            at = np.arange(n) * STEP
            self.heights += change * smoothstep(m0, (m0 + m1) / 2, at) * smoothstep(m1, (m0 + m1) / 2, at)
        self.length = n * STEP

    def at(self, metre):
        return int(round(metre / STEP)) % len(self.path)

    def span(self, m0, m1):
        if m1 < m0:
            m1 += self.length
        return np.arange(round(m0 / STEP), round(m1 / STEP) + 1) % len(self.path)

    def strip(self, m0, m1, side, inner, outer):
        """The ground beside the road from m0 to m1. inner and outer may be arrays along it."""
        index = self.span(m0, m1)
        p, r = self.path[index], self.right[index] * side
        inner, outer = (np.broadcast_to(np.asarray(v, float), len(index)) for v in (inner, outer))
        pieces = []
        for i in range(len(index) - 1):
            quad = Polygon([p[i] + r[i] * inner[i], p[i + 1] + r[i + 1] * inner[i + 1], p[i + 1] + r[i + 1] * outer[i + 1], p[i] + r[i] * outer[i]])
            pieces.append(quad if quad.is_valid else quad.convex_hull)
        return unary_union(pieces)

    def zone(self, m0, m1, side, depth, gap=1.5, lead=0.35, tail=0.15):
        """Run-off that opens towards the outside of a bend and closes again."""
        t = np.linspace(0, 1, len(self.span(m0, m1)))
        shape = np.sqrt(np.clip(np.minimum(t / max(lead, 1e-3), (1 - t) / max(tail, 1e-3)), 0, 1))
        return self.strip(m0, m1, side, self.half + gap, self.half + gap + 1 + depth * shape)

    # --- what lies where ---
    def shape_ground(self):
        spec, half, n = self.spec, self.half, len(self.path)
        self.road = whole(self.strip(0, self.length, 1, -half, half)).buffer(0.01).buffer(-0.01)
        garage = spec["garages"]
        self.side = side = garage.get("side", 1)
        self.front = garage["front"]
        width = garage["bays"] * garage["bay"]
        self.pit_x = garage["middle"]
        self.garages = box(self.pit_x - width / 2, min(side * self.front, side * (self.front + garage["depth"])), self.pit_x + width / 2, max(side * self.front, side * (self.front + garage["depth"])))
        self.lane_z, self.box_z = garage["lane"], self.front - 3.4
        # The pit lane follows the map and runs straight past the garages.
        lane = np.array(self.map["pit"])
        lane = np.array(LineString(lane).segmentize(3).coords)
        near = smoothstep(self.pit_x - width / 2 - 70, self.pit_x - width / 2 - 20, lane[:, 0]) * smoothstep(self.pit_x + width / 2 + 70, self.pit_x + width / 2 + 20, lane[:, 0]) * (np.abs(lane[:, 1]) < 45)
        lane[:, 1] = lane[:, 1] * (1 - near) + side * self.lane_z * near
        self.lane = gaussian_filter1d(lane, 3, axis=0, mode="nearest")
        apron = box(self.pit_x - width / 2 - 8, min(side * self.lane_z, side * (self.front + 8)), self.pit_x + width / 2 + 8, max(side * self.lane_z, side * (self.front + 8)))
        self.pit = whole(LineString(self.lane).buffer(3.4, cap_style="flat").union(apron).difference(self.road))
        self.pit = max(lines_of(self.pit), key=lambda g: g.area).buffer(0)
        # Heights near the road and the pit lane.
        tree = cKDTree(self.path)
        d, i = tree.query(self.lane)
        lane_height = self.heights[i] * smoothstep(30, 12, d) + (self.land.raster(self.map["ground"], self.lane) - self.base) * (1 - smoothstep(30, 12, d))
        inside = (np.abs(self.lane[:, 0] - self.pit_x) < width / 2 + 40) & (np.abs(self.lane[:, 1]) < 45)
        self.lane_height = gaussian_filter1d(np.where(inside, self.lane[:, 0] * self.grade, lane_height), 6, mode="nearest")
        offsets = np.linspace(-half, half, 5)
        self.near_points = np.vstack([self.path + self.right * o for o in offsets] + [self.lane])
        self.near_heights = np.r_[np.tile(self.heights, 5), self.lane_height]
        self.near_tree = cKDTree(self.near_points)
        self.tree = tree
        a, b = spec["pit_straight"]
        reach = garage.get("yard", 60)
        self.level_zone = box(self.pit_x - width / 2 - 25, min(-side * (half + 4), side * (self.front + reach)), self.pit_x + width / 2 + 25, max(-side * (half + 4), side * (self.front + reach)))
        self.ponds = []
        for kind, ring in self.map["water"]:
            shape = Polygon(ring[0]).buffer(0)
            if kind in ("water", "pond", "lake", "reservoir", "basin") and shape.area > 150 and self.road.distance(shape) > 6:
                self.ponds.append((shape, float(np.percentile(self.land.natural(np.array(shape.exterior.coords)), 20))))

        self.kerbs = {-1: np.zeros(n, bool), 1: np.zeros(n, bool)}
        for turn in (-1, 1):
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
            if self.pit.distance(Point(self.path[i] + self.right[i] * side * (half + 0.8))) < 0.6:
                self.kerbs[side][i] = False

        keep = self.road.union(self.pit.buffer(1.0)).union(self.garages.buffer(2))
        paint = [self.zone(*z[:4], **z[4]) for z in spec.get("paint", [])]
        tarmac = [self.zone(*z[:4], **z[4]) for z in spec["tarmac"]] + [Polygon(p) for p in spec.get("tarmac_areas", [])]
        gravel = [self.zone(*z[:4], **z[4]) for z in spec["gravel"]]
        self.paint = whole(unary_union(paint).difference(keep)) if paint else Polygon()
        self.tarmac = whole(unary_union(tarmac).difference(keep)) if tarmac else Polygon()
        self.gravel = whole(unary_union(gravel).difference(self.road.buffer(2.2)).difference(self.pit.buffer(3)).difference(self.tarmac.buffer(0.3)).buffer(-1).buffer(1))

        # The space inside the barriers.
        verge = {s: np.full(n, float(spec["verge"])) for s in (-1, 1)}
        for m0, m1, where, wide in spec.get("verges", []):
            verge[where][self.span(m0, m1)] = wide
        for s in (-1, 1):
            verge[s] = gaussian_filter1d(verge[s], 2, mode="wrap")
        whole_lap = np.arange(n + 1) % n
        free = unary_union([self.road] + [self.strip(0, self.length, s, half - 1, half + verge[s][whole_lap]) for s in (-1, 1)])
        free = free.union(self.gravel.buffer(3)).union(self.tarmac.buffer(1.5)).union(self.pit.buffer(2.0))
        wall = spec.get("pit_wall_side", half + 3.0)
        free = free.difference(self.garages.buffer(0.2)).buffer(2.5).buffer(-5).buffer(2.5)
        self.free = max(lines_of(free), key=lambda g: g.area).union(self.pit).difference(self.garages)
        self.free = max(lines_of(self.free), key=lambda g: g.area)
        self.free = Polygon(self.free.exterior, [r for r in self.free.interiors if Polygon(r).area > 900]).simplify(0.08)

        # Outside the barriers: roads, car parks, buildings, stands.
        clear = self.free.buffer(1.2)
        self.outline = Point(self.land.centre).buffer(self.land.radius, quad_segs=24)
        paved, tracks = [], []
        for subtype, kind, line in self.map["roads"]:
            if subtype == "road" and kind in ROADS:
                (tracks if kind == "track" else paved).append(LineString(line).buffer(ROADS[kind] / 2, cap_style="flat", join_style="mitre"))
        yard = [Polygon(r[0]) for r in self.map["parking"]] + [Polygon(p) for p in spec.get("yards", [])]
        self.parking = whole(unary_union([p.buffer(0) for p in yard]).difference(clear).intersection(self.outline.buffer(-20))) if yard else Polygon()
        back = side * (self.front + garage["depth"])
        self.paddock = whole(box(self.pit_x - width / 2 - 25, min(back, back + side * reach), self.pit_x + width / 2 + 25, max(back, back + side * reach)).difference(clear))
        self.streets = whole(unary_union(paved).union(self.parking).union(self.paddock).difference(clear).intersection(self.outline.buffer(-5)).simplify(0.25))
        self.dirt = whole(unary_union(tracks).difference(clear).difference(self.streets).intersection(self.outline.buffer(-5)).simplify(0.25)) if tracks else Polygon()
        self.streets = unary_union([g for g in lines_of(self.streets) if g.area > 30])
        self.dirt = unary_union([g for g in lines_of(self.dirt) if g.area > 30])
        self.find_stands(clear)
        self.woods = self.cover(("forest", "wood"))
        self.fields = self.cover(("farmland",))
        self.scrub = self.cover(("scrub",))

    def cover(self, kinds):
        shapes = [Polygon(r[0], r[1:]).buffer(0) for c, r in self.map["land"] if c in kinds and len(r[0]) > 3]
        if not shapes:
            return Polygon()
        off = [self.free.buffer(5), self.streets, self.garages.buffer(8)] + [s["shape"].buffer(4) for s in self.stands]
        return whole(unary_union(shapes).intersection(self.outline).difference(unary_union(off)).simplify(1.0))

    def find_stands(self, clear):
        """Stands from the map: a rectangle each, turned towards the nearest part of the lap."""
        self.stands, listed = [], []
        for i, (kind, high, floors, ring) in enumerate(self.map["buildings"]):
            if kind == "grandstand":
                listed.append((Polygon(ring[0]).buffer(0), {}))
        for corners, extra in self.spec.get("stands", []):
            listed.append((Polygon(corners), extra))
        for shape, extra in listed:
            centre = np.array(shape.centroid.coords[0])
            options = [o for (x, z), o in self.spec.get("stand_options", {}).items() if np.hypot(centre[0] - x, centre[1] - z) < 40]
            options = dict({"roof": False}, **extra, **(options[0] if options else {}))
            if options.get("skip"):
                continue
            frame = np.array(shape.minimum_rotated_rectangle.exterior.coords)[:4]
            u, v = frame[1] - frame[0], frame[2] - frame[1]
            along, length, depth = (u, np.hypot(*u), np.hypot(*v)) if np.hypot(*u) > np.hypot(*v) else (v, np.hypot(*v), np.hypot(*u))
            depth = min(options.get("depth", shape.area / length + 1), 34)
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
            self.stands.append({"edge": edge, "along": along, "look": look, "length": length, "depth": depth, "roof": options["roof"], "shape": rect})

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
            for run in runs(self.kerbs[side]):
                if len(run) < 3:
                    continue
                ease = np.minimum(1, np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 2)
                profile = [(-0.05, 0.004), (0.25, 0.045), (1.05, 0.06), (1.5, -0.03)]
                rows = np.stack([self.offset(run, np.full(len(run), side * (half + o)), up * ease + (0.004 if up > 0 else 0)) for o, up in profile], 1)
                uv = np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP * 0.11)[:, None], np.array([0.004, 0.02, 0.042, 0.058])[None]), -1)
                part = upright(sheet(rows, uv))
                self.add("KERB", part)
                self.add_solid("curb_kerbs", part)
        # Rubber on the racing line, darker where the cars brake and turn.
        offset = self.racing_line()
        rows = []
        for shift in (-1.9, -0.7, 0.7, 1.9):
            rows.append(self.offset(index, (offset + shift)[index], 0.012))
        uv = np.stack(np.broadcast_arrays((along / 40)[:, None], np.array([0.0, 0.33, 0.67, 1.0])[None]), -1)
        self.add("RUBBER", upright(sheet(np.stack(rows, 1), uv)))
        # Pit lane edges, grid, start line and boxes.
        side, y = self.side, lambda x: x * self.grade
        g = self.spec["garages"]
        width = g["bays"] * g["bay"]
        for shift in (-3.0, 3.0):
            edge = np.array(LineString(self.lane).offset_curve(shift).coords)
            at = cKDTree(self.lane).query(edge)[1]
            keep = ~shapely.contains(self.road.buffer(0.3), shapely.points(edge)) & ~((np.abs(edge[:, 0] - self.pit_x) < width / 2 + 8) & (np.abs(edge[:, 1]) > self.lane_z))
            for run in np.split(np.arange(len(edge)), np.flatnonzero(np.diff(keep.astype(int))) + 1):
                if len(run) > 2 and keep[run[0]]:
                    self.line_on(edge[run], self.lane_height[at[run]])
        quad = lambda x0, x1, z0, z1, uv: self.add("WHITELINE_MARKINGS", upright(sheet(
            np.array([[[x0, y(x0) + 0.024, z0], [x0, y(x0) + 0.024, z1]], [[x1, y(x1) + 0.024, z0], [x1, y(x1) + 0.024, z1]]]), np.array(uv, float))))
        start, pole = self.spec["start"], self.spec.get("pole", 1)
        for i in range(self.spec["grid"]):
            x, z = start - 6 - 8 * i, (2.6 if i % 2 == 0 else -2.6) * pole
            quad(x + 0.35, x - 0.35, z - 1.3, z + 1.3, [[[0.292, 0.99], [0.78, 0.99]], [[0.292, 0.549], [0.78, 0.549]]])
        quad(start - 1.8, start - 1.2, -half + 0.3, half - 0.3, [[[0, 0.2], [half / 6, 0.2]], [[0, 0.246], [half / 6, 0.246]]])
        for x in self.boxes():
            low, high = sorted((side * (self.box_z - 1.8), side * (self.box_z + 2.6)))
            quad(x - g["bay"] + 0.2, x - g["bay"] + 0.35, low, high, [[[0, 0.2], [0.4, 0.2]], [[0, 0.246], [0.4, 0.246]]])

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
        """Where the line of least bend lies beside the middle of the road. The game finds its own; this one is only for the rubber."""
        room = self.half - 1.7
        offset = np.zeros(len(self.path))
        for size in (16, 8, 4, 2, 1):
            for _ in range(500):
                p = self.path + self.right * offset[:, None]
                middle = (np.roll(p, size, 0) + np.roll(p, -size, 0)) / 2
                pull = ((middle - p) * self.right).sum(1)
                offset = np.clip(offset + 0.45 * pull, -room, room)
            offset = np.clip(gaussian_filter1d(offset, 2, mode="wrap"), -room, room)
        return offset

    # --- ground ---
    def build_land(self):
        shapes = {"road": self.road, "pit": self.pit, "paint": self.paint, "tarmac": self.tarmac, "gravel": self.gravel, "streets": self.streets, "dirt": self.dirt}
        rims = [self.outline.boundary, self.road.boundary] + [s.boundary for k, s in shapes.items() if k != "road" and not s.is_empty]
        rims += [s.simplify(4).segmentize(30).boundary for s in (self.fields, self.woods) if not s.is_empty] + [p.boundary for p, _ in self.ponds]
        web = unary_union([shapely.set_precision(r, 0.02) for r in rims])
        seen, segments = {}, []
        for piece in lines_of(web):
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
        height[edge] = self.near_heights[: 5 * len(self.path)][cKDTree(self.near_points[: 5 * len(self.path)]).query(flat[edge])[1]]
        slope = [(self.land.height(flat + d) - self.land.height(flat - d)) / 4 for d in ([2.0, 0], [0, 2.0])]
        normal = np.c_[-slope[0], np.ones(len(flat)), -slope[1]]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        middle = shapely.points(flat[faces].mean(1))
        left = np.ones(len(faces), bool)
        distance = self.near_tree.query(flat[faces].mean(1))[0]
        pond = unary_union([p for p, _ in self.ponds]) if self.ponds else Polygon()
        layers = [("road", None, None, 1)]
        layers += [("pit", "ASPHALT_PLAIN", "asphalt_pit", 0.33), ("paint", "PAINTED_RUNOFF", "asphalt_runoff", 0.125), ("tarmac", "RUNOFF", "asphalt_runoff", 0.2), ("gravel", "GRAVEL", "grass_gravel", 0.3),
                   ("streets", "ASPHALT_PLAIN", "asphalt_streets", 0.33), ("dirt", "DIRT", "grass_land", 0.2)]
        shapes.update({"fields": self.fields, "woods": self.woods})
        layers += [("fields", "FIELD", "grass_land", 0.1), ("woods", "WOODLAND", "grass_land", 0.2)]
        for name, material, tag, scale in layers:
            inside = left & (shapely.contains(shapes[name], middle) if not shapes[name].is_empty else False)
            left &= ~inside
            self.ground_part(flat, height, normal, faces[inside], material, tag, scale)
        reach = 26
        self.ground_part(flat, height, normal, faces[left & (distance < reach)], "GRASS_A", "grass_land", 0.42)
        self.ground_part(flat, height, normal, faces[left & (distance >= reach)], "GRASS_B", "grass_land", 0.21)
        for shape, level in self.ponds:
            self.flat_shape(shape, level - 0.35, "SEA", 0.03)
        self.build_canopy(flat, height, faces)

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
                self.add("CANOPY", sheet(rows, np.stack(np.broadcast_arrays((at / 48)[:, None], np.array([0, 0.22])[None]), -1)))

    def build_horizon(self):
        """The real hills around, out to the edge of the coarse map."""
        spec = self.spec
        reach = np.r_[0, np.geomspace(70, spec.get("far", 8600) - self.land.radius, 22)] + self.land.radius * np.cos(np.pi / 96)
        turn = np.linspace(0, 2 * np.pi, 161)
        flat = self.land.centre + np.stack([np.cos(turn)[:, None] * reach, np.sin(turn)[:, None] * reach], -1)
        height = self.land.height(flat.reshape(-1, 2)).reshape(flat.shape[:2])
        height[:, 0] -= 0.6
        size = spec.get("far", 8600)
        uv = (flat - self.land.centre) / (2 * size) + 0.5
        self.add("FAR_LAND", upright(sheet(np.stack([flat[..., 0], height, flat[..., 1]], -1), uv)))
        if spec["sea"] is not None:
            rows = np.array([[[self.land.centre[0] + x, spec["sea"] - self.base, self.land.centre[1] + z] for z in (-size, size)] for x in (-size, size)])
            self.add("SEA", upright(sheet(rows, np.array([[[0, 0], [0, 160]], [[160, 0], [160, 160]]], float))))

    def far_picture(self):
        """Colours of the distant land, by height and slope."""
        size, wide = self.spec.get("far", 8600), 1024
        axis = np.linspace(-size, size, wide)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2) + self.land.centre
        h = self.land.raster(self.map["far"], grid).reshape(wide, wide)
        slope = np.hypot(*np.gradient(h, 2 * size / wide))
        look = self.spec["far_look"]
        noise = sc.grain((wide, wide), 31, 1.2, 5, 16)
        wood = smoothstep(*look["wood_slope"], slope + noise * look.get("patchy", 0.05))[..., None]
        colour = np.array(look["open"]) * (1 - wood) + np.array(look["wood"]) * wood
        fields = np.random.default_rng(3).uniform(0.86, 1.14, (90, 90, 3))
        cell = (np.arange(wide) / wide * 90).astype(int)
        colour = colour * (1 + (fields[cell][:, cell] - 1) * (1 - wood))
        if "bare" in look:
            level, bare = look["bare"]
            colour = colour + (np.array(bare) - colour) * smoothstep(level - 120, level + 120, h + noise * 60)[..., None]
        return Image.fromarray(np.uint8(np.clip(colour * (1 + 0.07 * noise[..., None]), 0, 255)))

    # --- materials ---
    def materials(self):
        s = self.spec
        look = s.get("look", {})
        seats = look.get("seats", [(196, 200, 206), (150, 156, 166)])
        return {
            "STAND_CROWD": (sc.crowd(seats)(), "MASK", 0.95, 300), "STAND_CONCRETE": (sc.concrete((112, 111, 107))(), None, 0.95, 300),
            "STAND_ROOF": (sc.shade(Image.new("RGB", (128, 128), look.get("roof", (232, 234, 236))), 5, 0.02), None, 0.6, 400),
            "STAND_STEEL": (sc.cladding(look.get("steel", (120, 126, 134)))(), None, 0.6, 300),
            "GARAGE_INSIDE": (sc.garage_front()(), None, 0.8, 400), "GLASS_FRONT": (sc.glazing()(), None, 0.25, 400), "GARAGE_NUMBERS": (sc.numbers(32)(), None, 0.6, 400),
            "HOUSE_WALL": (sc.house_wall(look.get("house", (226, 220, 204)))(), None, 0.95, 500), "HOUSE_WALL_B": (sc.house_wall(look.get("house_b", (214, 190, 140)), 14, (70, 84, 70))(), None, 0.95, 500),
            "SHED_WALL": (sc.cladding(look.get("shed", (170, 172, 168)))(), None, 0.8, 500), "ROOF_TILE": (sc.tiles(look.get("tiles", (134, 74, 54)))(), None, 0.95, 500),
            "ROOF_FLAT": (sc.concrete((96, 96, 95), 19)(), None, 0.95, 500), "DEBRIS_FENCE": (sc.mesh_fence(), "BLEND", 0.8, 300),
            "CANOPY": (sc.canopy(look.get("canopy", (44, 66, 36)))(), None, 1.0, 400), "FAR_LAND": (None, None, 1.0, 6000),
            "FIELD": (self.field_picture(look.get("field", (112, 104, 56))), None, 1.0, 500), "WOODLAND": (sc.shade(Image.new("RGB", (256, 256), look.get("floor", (58, 62, 38))), 23, 0.16, (1, 4, 14)), None, 1.0, 500),
            "DIRT": (sc.shade(Image.new("RGB", (256, 256), look.get("dirt", (96, 84, 64))), 24, 0.1, (1, 5)), None, 1.0, 400),
            "RUNOFF": (sc.shade(Image.new("RGB", (512, 512), look.get("runoff", (76, 77, 80))), 25, 0.07, (0.7, 3, 40)), None, 0.95, 300),
            "PAINTED_RUNOFF": (self.painted(look.get("paint", ((120, 26, 24), (150, 150, 147)))), None, 0.9, 300),
            "ASPHALT": (sc.asphalt(look.get("asphalt", (62, 63, 65)))(), None, 0.95, 200),
            "RUBBER": (self.rubber(), "BLEND", 0.9, 250), "SEA": (sc.shade(Image.new("RGB", (512, 512), look.get("water", (44, 78, 88))), 26, 0.12, (2, 7)), None, 0.15, 6000),
        }

    def field_picture(self, colour):
        x = np.arange(512)
        row = 1 + 0.1 * np.sin(x / 512 * 2 * np.pi * 14)
        return sc.shade(Image.fromarray(np.uint8(np.clip(np.array(colour)[None, None] * row[None, :, None] * np.ones((512, 1, 1)), 0, 255))), 27, 0.07, (1, 6, 60))

    def painted(self, colours):
        y, x = np.mgrid[:256, :256]
        pick = ((x + y) // 64) % 2
        return sc.shade(Image.fromarray(np.uint8(np.where(pick[..., None] == 0, colours[0], colours[1]))), 28, 0.05)

    def rubber(self):
        y, x = np.mgrid[:128, :512] / np.array([128, 512])[:, None, None]
        band = np.clip(np.sin(np.pi * y), 0, 1) ** 1.4
        streak = 0.75 + 0.25 * sc.grain((128, 512), 33, 1.5).clip(-2, 2) / 2
        image = np.zeros((128, 512, 4), np.uint8)
        image[..., :3] = 22, 22, 24
        image[..., 3] = np.clip(band * streak * self.spec.get("rubber", 120), 0, 255)
        return Image.fromarray(image)

    # --- barriers ---
    def build_barriers(self):
        beds = whole(self.gravel.union(self.tarmac)).buffer(4)
        stands = unary_union([s["shape"].buffer(16) for s in self.stands]) if self.stands else Polygon()
        self.fences = []
        for ring in [self.free.exterior] + list(self.free.interiors):
            count = max(8, round(ring.length / 4))
            points = np.array([ring.interpolate(i / count, normalized=True).coords[0] for i in range(count + 1)])
            inward = np.roll(points[:-1], -1, 0) - np.roll(points[:-1], 1, 0)
            inward = np.c_[-inward[:, 1], inward[:, 0]] / np.maximum(np.hypot(*inward.T), 1e-6)[:, None]
            inward = np.vstack([inward, inward[:1]])
            test = shapely.contains(self.free, shapely.points(points + inward * 0.5)).mean() > 0.5
            inward = inward if test else -inward
            ground = self.land.height(points)
            rows = np.stack([np.c_[points[:, 0], ground + y, points[:, 1]] for y in (-0.8, 3.2)], 1)
            self.add_solid("barrier_walls", sheet(rows, np.zeros(rows.shape[:2] + (2,))))
            middle = (points[1:] + points[:-1]) / 2
            hidden = shapely.distance(self.garages, shapely.points(middle)) < 1.6
            self.rail(points, inward, ground, np.flatnonzero(~hidden))
            tyres = shapely.contains(beds, shapely.points(middle + inward[:-1] * 1.0)) & ~hidden
            for run in runs(tyres) if tyres.any() else []:
                if len(run) < 3:
                    continue
                run = np.r_[run, run[-1] + 1] if run[-1] + 1 <= count else run
                profile = [(0.0, 1.35, 0.99), (0.98, 1.35, 0.45), (1.0, 0.45, 0.05)]
                rows = np.stack([np.c_[points[run, 0] + inward[run, 0] * d, ground[run] + y - 0.05, points[run, 1] + inward[run, 1] * d] for y, d, _ in profile], 1)
                for i in range(len(run) - 1):
                    self.add("TYRE_BARRIER", sheet(rows[[i, i + 1], :2], np.array([[[0.27, 0.99], [0.27, 0.45]], [[0.99, 0.99], [0.99, 0.45]]])))
                    self.add("TYRE_BARRIER", sheet(rows[[i, i + 1], 1:], np.array([[[0.3, 0.05], [0.3, 0.2]], [[0.9, 0.05], [0.9, 0.2]]])))
                self.add_solid("barrier_tyres", sheet(rows[:, :2], np.zeros((len(run), 2, 2))))
            fenced = (shapely.contains(stands, shapely.points(middle)) | tyres) & ~hidden
            for run in runs(fenced) if fenced.any() else []:
                if len(run) < 3:
                    continue
                run = np.r_[run, run[-1] + 1] if run[-1] + 1 <= count else run
                self.fence(points[run] - inward[run] * 0.85, ground[run])

    def fence(self, points, ground, low=0.0, high=4.2):
        rows = np.stack([np.c_[points[:, 0], ground + y, points[:, 1]] for y in (low, high)], 1)
        self.add("DEBRIS_FENCE", sheet(rows, np.stack(np.broadcast_arrays(np.arange(len(points), dtype=float)[:, None], np.array([1.0, 0.0])[None]), -1)))

    # --- buildings ---
    def drop(self, parts, x, z, yaw=0.0, y=None, grade=0.0):
        """Parts by material at a place on the ground."""
        y = self.land.height([[x, z]])[0] if y is None else y
        for name, pieces in parts.items():
            for p in pieces:
                self.add(name, sc.moved(p, x, y, z, yaw, grade))

    def build_pits(self):
        g, side = self.spec["garages"], self.side
        width, y = g["bays"] * g["bay"], lambda x: x * self.grade
        building, self.pit_top = sc.pit_building(g["bays"], g["bay"], g["depth"], g["floors"], g.get("roof_reach", 5.0))
        self.drop(building, self.pit_x, side * self.front, 0 if side > 0 else np.pi, y(self.pit_x), self.grade * side)
        # Pit wall between the lane and the road, with a fence.
        z = side * (self.half + (self.lane_z - 3.2 - self.half) * 0.5)
        x = np.arange(self.pit_x - width / 2 - 14, self.pit_x + width / 2 + 14.1, 4.0)
        wall = np.array([[[a, y(a) + b, z + c] for b, c in ((-0.5, 0.25), (1.05, 0.25), (1.05, -0.25), (-0.5, -0.25))] for a in x])
        uv = np.stack(np.broadcast_arrays((x / 4)[:, None], np.array([0, 0.4, 0.55, 0.95])[None]), -1)
        self.add("STAND_CONCRETE", sheet(wall, uv))
        solid = np.array([[[a, y(a) + b, z + c] for b, c in ((-0.5, 0.25), (3.0, 0.25), (3.0, -0.25), (-0.5, -0.25))] for a in x])
        self.add_solid("barrier_pit", sheet(solid, np.zeros(solid.shape[:2] + (2,))))
        self.fence(np.c_[x, np.full(len(x), z)], y(x), 1.05, 3.4)
        for a in self.boxes():
            self.drop({"STAND_STEEL": [sc.block([-2.2, 2.5, -0.9], [2.2, 2.62, 1.0], bottom=True), sc.block([-2.1, 0, 0.2], [-2.0, 2.5, 0.3]), sc.block([2.0, 0, 0.2], [2.1, 2.5, 0.3])],
                       "STAND_CONCRETE": [sc.block([-1.8, 0, 0.0], [1.8, 1.0, 0.5])]}, a, z + side * 0.9, 0 if side > 0 else np.pi, y(a))
        # Start gantry.
        start = self.spec["start"] + 12
        lights = centred([k for k in KIT if k.startswith(("STARTLIGHTS", "Semaphore"))])
        span = 2 * self.half + 5
        self.drop(sc.gantry(span, 6.4, 1.6, 1.4), start, 0, 0, y(start))
        self.put(lights, start - 1.0, 0, y=y(start) + 5.0)
        # Paddock: lorries, campers and cars in rows.
        cars, big = self.small_cars(), variants("TRUCK_") + variants("MOTORHOME_")
        back = self.front + g["depth"]
        for row, group, gap, chance in ((14, big, 5.2, 0.75), (27, big, 5.2, 0.7), (44, cars, 3.1, 0.75)):
            if row > g.get("yard", 60) - 6:
                continue
            for a in np.arange(self.pit_x - width / 2 - 15, self.pit_x + width / 2 + 15, gap):
                spot = (a, side * (back + row))
                if self.rng.random() < chance and self.paddock.contains(Point(spot).buffer(3)):
                    part = group[self.rng.integers(len(group))]
                    self.put(part if isinstance(part, list) else centred([part]), *spot, self.rng.uniform(-0.05, 0.05), y=y(a))
        for a in np.arange(self.pit_x - width / 2, self.pit_x + width / 2 + 1, 45):
            self.put(centred(["FLOODLIGHT001"]), a, side * (back + 36), y=y(a))

    def small_cars(self):
        if not hasattr(self, "_cars"):
            self._cars = []
            for name in variants("CAR_H") + variants("CAR_A") + variants("CAR_D"):
                parts = centred([name])
                turned = np.ptp(np.vstack([p["vertices"][:, :3] for p in parts]), 0)
                if turned[0] < 2.6:
                    self._cars.append([dict(p, kind=o["kind"]) for p, o in zip(fit_budget(parts, 260, limit=0.6), parts)])
        return self._cars

    def build_stands(self):
        for s in self.stands:
            ends = np.array([s["edge"] - s["along"] * s["length"] / 2, s["edge"] + s["along"] * s["length"] / 2])
            pieces = max(1, round(s["length"] / 60))
            for k in range(pieces):
                a, b = (ends[0] + (ends[1] - ends[0]) * t for t in (k / pieces, (k + 1) / pieces))
                ha, hb = self.land.height(np.array([a, b]) )
                ground = max(ha, hb, *self.land.height(np.array([a, b]) - s["look"] * 6)) if abs(ha - hb) < 0.6 else None
                yaw = np.arctan2(s["look"][0], s["look"][1])
                length = np.hypot(*(b - a))
                grade = (hb - ha) / length if ground is None else 0.0
                self.drop(sc.stand(length - 0.4, s["depth"], s["roof"]), *((a + b) / 2), yaw, (ha + hb) / 2 if ground is None else ground, grade)

    def build_houses(self):
        off = unary_union([self.free.buffer(2.5), self.garages.buffer(3)] + [s["shape"].buffer(2) for s in self.stands])
        count = 0
        self.built = []
        for kind, high, floors, ring in self.map["buildings"]:
            shape = Polygon(ring[0]).buffer(0)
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
            small = kind in ("garage", "shed", "hut", "outbuilding", "allotment_house") or shape.area < 45
            high = high or floors * 3.1 or self.spec.get("heights", {}).get(kind) or (2.6 if small else 5.8 if shape.area < 420 else 7.5 if shape.area < 1500 else 9.0)
            ring = np.array((box4 if pitched else simple).exterior.coords)
            if len(ring) < 4 or pitched and len(ring) != 5:
                continue
            walls, roof = sc.house(ring, float(self.land.height(ring).min()), high, "pitched" if pitched else "flat")
            style = "SHED_WALL" if small or shape.area > 700 or kind in ("hangar", "industrial", "cowshed", "stable", "farm") else ("HOUSE_WALL", "HOUSE_WALL_B")[count % 3 == 0]
            for w in walls:
                self.add(style, w)
            if roof is None:
                self.flat_shape(simple, float(self.land.height(ring).min()) + high, "ROOF_FLAT", 0.25)
            else:
                self.add("ROOF_TILE", roof)
            self.built.append(shape.buffer(5))
            count += 1
        print(f"  {count} buildings, {len(self.stands)} stands")

    # --- small things ---
    def edge_of_track(self, metre, side):
        """Where the barrier is, straight out from a point of the lap."""
        i = self.at(metre)
        for d in np.arange(self.half + 1, 140, 0.25):
            p = self.path[i] + self.right[i] * side * d
            if not self.free.contains(Point(p)):
                return p, d
        return None, None

    def build_props(self):
        """Marshal towers, distance boards, floodlights and parked cars."""
        towers = variants("MARSHALL_TOWER")
        taken = unary_union([s["shape"].buffer(3) for s in self.stands] + [self.garages.buffer(3)] + [b.buffer(-4) for b in self.built])
        self.spots = []
        for k, m in enumerate(self.spec.get("marshals", np.arange(120, self.length - 100, 230))):
            i = self.at(m)
            side = -np.sign(self.bend[i]) if abs(self.bend[i]) > 1 / 600 else (-1 if k % 2 else 1)
            p, d = self.edge_of_track(m, side)
            if p is None:
                continue
            p = p + self.right[i] * side * 2.6
            if taken.contains(Point(p)) or self.free.distance(Point(p)) < 1.8:
                continue
            self.put(centred([towers[k % len(towers)]]), *p, np.arctan2(-self.ahead[i, 1], self.ahead[i, 0]))
            self.spots.append((p, 6))
        for m, side in self.spec.get("brake_boards", []):
            for k, back in enumerate((100, 200, 300) if False else (50, 100, 150)):
                i = self.at(m - back)
                p = self.path[i] + self.right[i] * side * (self.half + 3.4)
                look = np.arctan2(-self.ahead[i, 0], -self.ahead[i, 1])
                self.drop({"BRAKE_BOARD": [sc.quads([[[-0.55, 0.5, 0], [0.55, 0.5, 0], [0.55, 1.6, 0], [-0.55, 1.6, 0]]], [[[k / 4, 1], [k / 4 + 0.25, 1], [k / 4 + 0.25, 0], [k / 4, 0]]])],
                           "STAND_STEEL": [sc.block([-0.04, 0, -0.08], [0.04, 0.6, -0.02])]}, *p, look)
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
            for b in np.arange(4, lv - 2, 9.0):
                for a in np.arange(3, lu - 2, 2.9):
                    p = corner + u * a + v * b
                    if self.rng.random() < self.spec.get("parked", 0.5) and g.contains(Point(p).buffer(2.4)):
                        spots.append((self.near_tree.query(p)[0], *p, np.arctan2(v[0], v[1])))
        spots.sort()
        for _, x, z, yaw in spots[: self.spec.get("cars", 220)]:
            self.put(cars[self.rng.integers(len(cars))], x, z, yaw + (np.pi if self.rng.random() < 0.5 else 0))
        print(f"  {min(len(spots), self.spec.get('cars', 220))} parked cars")

    def build_trees(self):
        """Single trees along the edges of the woods, in the scrub and on their own."""
        wood = self.spec["trees"]
        off = unary_union([self.free.buffer(4), self.streets.buffer(1.5), self.dirt.buffer(0.5), self.garages.buffer(12)] + [s["shape"].buffer(3) for s in self.stands] + self.built + [p.buffer(2) for p, _ in self.ponds])
        if wood.get("clear"):
            off = off.union(unary_union([Polygon(p) for p in wood["clear"]]))
        names = {k: [one_sided(name) for name in variants(k)[:12]] for k in wood["mix"]}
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
        spots, grid = [], set()
        for p in pool:
            cell = tuple((p // wood["space"]).astype(int))
            if cell in grid or any(np.hypot(*(p - o)) < s for o, s in self.spots):
                continue
            grid.add(cell)
            spots.append(p)
        distance = self.near_tree.query(spots)[0]
        spots = np.array(spots)[np.argsort(distance)[: wood["count"]]]
        spots = np.vstack([spots] + [np.array(wood["extra"], float)]) if wood.get("extra") else spots
        kinds = self.rng.choice(list(wood["mix"]), len(spots), p=np.array(list(wood["mix"].values())) / sum(wood["mix"].values()))
        for p, kind, y in zip(spots, kinds, self.land.height(spots) - 0.15):
            self.put(names[kind][self.rng.integers(len(names[kind]))], *p, self.rng.uniform(0, 6.28), y, self.rng.uniform(0.75, 1.2) * wood.get("size", 1.0))
        print(f"  {len(spots)} trees")

    # --- banner slots ---
    def slot(self, name, shape, place, boards):
        """boards: groups (one node each) of (corner bottom left, bottom right, top right, top left) seen from the track."""
        self.slots[name] = {"shape": shape, "place": place, "nodes": boards}

    def build_banners(self):
        for b in self.spec["banners"]:
            kind = b["kind"]
            if kind == "bridge":
                i = self.at(b["at"])
                yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
                left, right = (self.edge_of_track(b["at"], s)[1] for s in (-1, 1))
                left, right = min(left, 22) + 0.8, min(right, 22) + 0.8
                centre = self.path[i] + self.right[i] * (right - left) / 2
                y = self.heights[i]
                self.drop(sc.gantry(left + right), *centre, yaw, y)
                wide = min(b.get("wide", 20.0), left + right)
                nodes = []
                shift = -(right - left) / 2      # banner stays over the road
                for x, turn in ((-1.16, 1), (1.16, -1)):
                    p = np.array([[x, 6.25, shift - turn * wide / 2], [x, 6.25, shift + turn * wide / 2], [x, 6.25 + wide / 8, shift + turn * wide / 2], [x, 6.25 + wide / 8, shift - turn * wide / 2]])
                    nodes.append(sc.moved(sc.quads([p], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), *[centre[0], y, centre[1]], yaw))
                self.slot(b["slot"], "8:1", b["place"], nodes)
            elif kind == "row":
                boards = []
                wide, high = 6.0, 1.5
                for m in np.arange(b["from"], b["to"], 2 * STEP):
                    p, d = self.edge_of_track(m, b["side"])
                    i = self.at(m)
                    if p is None:
                        continue
                    p = p + self.right[i] * b["side"] * 0.4
                    ring = min([self.free.exterior, *self.free.interiors], key=lambda r: r.distance(Point(p)))
                    s = ring.project(Point(p))
                    q0, q1 = (np.array(ring.interpolate((s + o) % ring.length).coords[0]) for o in (-3, 3))
                    along = (q1 - q0) / max(np.hypot(*(q1 - q0)), 1e-6)
                    face = np.array([-along[1], along[0]])
                    if face @ (self.path[i] - p) < 0:
                        face = -face
                    # Left to right as the driver sees it.
                    read = np.array([face[1], -face[0]])
                    base = self.land.height([p])[0] + 1.2
                    a, c = p - read * wide / 2, p + read * wide / 2
                    corner = lambda q, y: [q[0], y, q[1]]
                    front = np.array([corner(a, base), corner(c, base), corner(c, base + high), corner(a, base + high)])
                    boards.append(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
                    rear = front - [face[0] * 0.05, 0, face[1] * 0.05]
                    self.add("STAND_STEEL", sc.quads([rear[::-1]], [[[0, 0], [1.5, 0], [1.5, .4], [0, .4]]]))
                    for q in (a + read * 0.6, c - read * 0.6):
                        self.drop({"STAND_STEEL": [sc.block([-0.05, -0.3, -0.05], [0.05, 1.3 + high * 0.6, 0.05])]}, *(q - face * 0.12), y=base - 1.2)
                nodes = [merge(boards[i:i + 14]) for i in range(0, len(boards), 14)]
                if nodes:
                    self.slot(b["slot"], "4:1", b["place"], nodes)
            elif kind == "tower":
                p = np.array(b["position"], float)
                i = self.tree.query(p)[1]
                target = self.path[i] if "face" not in b else np.array(b["face"], float)
                look = np.arctan2(*(target - p))
                while self.free.buffer(2).contains(Point(p)):
                    p = p + self.right[i] * np.sign((p - self.path[i]) @ self.right[i])
                size, foot = b.get("size", 6.0), b.get("foot", 7.0)
                y = self.land.height([p])[0]
                self.drop({"STAND_STEEL": [sc.block([-0.35, -2, -0.9], [0.35, foot + 1, -0.3]), sc.block([-size / 2 - 0.15, foot - 0.15, -0.5], [size / 2 + 0.15, foot + size + 0.15, -0.02], bottom=True)]}, *p, look, y)
                front = [[-size / 2, foot, 0.01], [size / 2, foot, 0.01], [size / 2, foot + size, 0.01], [-size / 2, foot + size, 0.01]]
                self.slot(b["slot"], "1:1", b["place"], [sc.moved(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), p[0], y, p[1], look)])

    def extra(self, writer):
        total, pictures = 0, {}
        for name, s in self.slots.items():
            if s["shape"] not in pictures:
                pictures[s["shape"]] = writer.texture(sc.neutral_banner(*SHAPES[s["shape"]]), 90)
            writer.doc["materials"].append({"name": f"CarraceBanner_{name}", "doubleSided": False, "pbrMetallicRoughness": {
                "baseColorTexture": pictures[s["shape"]], "metallicFactor": 0.0, "roughnessFactor": 0.7}})
            for i, part in enumerate(s["nodes"]):
                writer.mesh(f"CarraceBanner_{name}_{i}", part, len(writer.doc["materials"]) - 1)
                total += len(part["faces"])
        return total

    def facts(self):
        lane = np.array(LineString(np.c_[self.lane]).segmentize(4).coords)
        keep = ~shapely.contains(self.road.buffer(-1.0), shapely.points(self.lane))
        lane, high = self.lane[keep], self.lane_height[keep]
        step = max(1, len(lane) // 80)
        lane, high = lane[::step], high[::step]
        spot = lambda x, y, z: [round(float(x), 2), round(float(y) + RIDE, 2), round(float(z), 2)]
        x = self.boxes()
        middle = np.argmin(np.abs(lane[:, 0] - self.pit_x) + (np.abs(lane[:, 1]) > 45) * 1e6)
        start = self.spec["start"] - 6
        return {
            "key": self.key, "length_m": round(float(np.hypot(*(np.roll(self.path, -1, 0) - self.path).T).sum()), 1), "author": "Own work on open map data", "source": "OpenStreetMap, Overture Maps, Terrain Tiles; parts by RCC Design", "source_rights": "CC BY 4.0, map data ODbL",
            "spawn": spot(start, start * self.grade, 2.6 * self.spec.get("pole", 1)),
            "pit": {"line": [spot(a, b, c) for (a, c), b in zip(lane, high)], "box": spot(lane[middle, 0], high[middle], lane[middle, 1]), "half_width": 3.5,
                    "boxes": [spot(a, a * self.grade, self.side * self.box_z) for a in x]},
            "banners": [{"slot": k, "shape": s["shape"], "place": s["place"]} for k, s in self.slots.items()],
        }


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
        c.own["BRAKE_BOARD"] = (brake_picture(), None, 0.8, 400)
        c.plan(output / (key + ".png"))
        for step in (c.build_road, c.build_land, c.build_horizon, c.build_barriers, c.build_pits, c.build_stands, c.build_houses, c.build_props, c.build_trees, c.build_banners):
            step()
        for landmark in c.spec.get("landmarks", []):
            landmark(c)
        c.own["FAR_LAND"] = (c.far_picture(), None, 1.0, 6000)
        c.package(source, output / (key + ".zip"))


if __name__ == "__main__":
    main()
