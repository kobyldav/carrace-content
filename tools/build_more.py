"""Build the second group of real circuits (more_circuits.py) with the builder of the first.

Usage: python tools/build_more.py <realistic_race_track_rowan_park.glb> <output folder> [key ...]
"""
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

import build_real_circuits as base
import overhead as over
import places as pl
import scenery as sc
import roadside as ts
import venue as vn
from build_circuits import lines_of, sheet, smoothstep, upright
from more_circuits import MORE


class SameLevel:
    """Nearest points of the road; where two roads run beside each other at different heights, only those of the nearer one."""

    def __init__(self, tree, heights, step=1.2):
        self.tree, self.heights, self.step = tree, heights, step

    def query(self, p, k=1, **more):
        distance, index = self.tree.query(p, k=k, **more)
        if k > 1:
            other = np.abs(self.heights[index] - self.heights[index[:, :1]]) > self.step
            index = np.where(other, index[:, :1], index)
            distance = np.where(other, 1e3, distance)
        return distance, index


class MoreCircuit(base.RealCircuit):
    def find_lap(self):
        super().find_lap()
        self.pick_buildings()
        if window := self.spec.get("pit_window"):
            self.map["pit"] = self.shorter_lane(*window)
        if self.spec.get("above_sea"):
            self.lay_heights(self.spec["above_sea"])
        self.wear()

    def lay_heights(self, start):
        """The measured heights, with metre 0 of the lap this high above the sea."""
        n = len(self.path)
        road = base.gaussian_filter1d(self.measured.along("heights", self.measured.metres(self.path)[0])[:, 0], 2, mode="wrap") + start
        self.base = float(road[np.hypot(*self.path.T).argmin()])
        self.land.zero, self.grade, self.level = start, self.spec.get("pit_grade", 0.0), 0.0
        self.heights = road - self.base
        level = (np.abs(self.path[:, 1]) < 3) & (self.path[:, 0] > self.spec["pit_straight"][0]) & (self.path[:, 0] < self.spec["pit_straight"][1])
        far = np.minimum(np.abs(np.arange(n)[:, None] - np.flatnonzero(level)), n - np.abs(np.arange(n)[:, None] - np.flatnonzero(level))).min(1) * base.STEP
        even = self.path[:, 0] * self.grade          # one slope at the pits, and into it without a step
        if not self.own_level():
            self.heights = even + (self.heights - even) * smoothstep(0, 70, far)
        print(f"  road between {road.min():.1f} and {road.max():.1f} m above the sea, steepest {np.abs(np.diff(self.heights)).max() / base.STEP:.2f}")

    def shorter_lane(self, start, end, reach=48.0):
        """The game takes a pit lane of at most 1200 m: leave the road later and come back sooner than on the map."""
        lane = np.array(base.LineString(self.map["pit"]).segmentize(4).coords)
        lap = self.length
        near = base.cKDTree(self.path).query(lane)[1] * base.STEP
        since = (near - start) % lap
        # by position in the lane: in between another part of the lap can be the nearest
        first, last = np.argmax(since < 80), len(lane) - 1 - np.argmax((((end - near) % lap) < 80)[::-1])
        lane = lane[first:last + 1]
        side = self.spec["garages"].get("side", 1)
        out = lambda m: self.path[self.at(m)] + self.right[self.at(m)] * side * (self.half - 2.0)
        # past the ends the lane runs along the edge of the road
        lane = np.vstack([[out(start - d) for d in (reach, reach - 12)], lane, [out(end + d) for d in np.arange(22, reach + 1, 13)]])
        print(f"  pit lane from {start - reach:.0f} to {end + reach:.0f} m")
        return lane.tolist()

    def pick_buildings(self):
        """All buildings close to the lap, only the larger ones farther away, and plain boxes there."""
        near, small, kept = self.spec.get("town", (260, 70)), 0, []
        tree = base.cKDTree(self.path)
        for kind, high, floors, ring in self.map["buildings"]:
            p = np.array(ring[0])
            away = tree.query(p.mean(0))[0]
            if away > near[0]:
                shape = Polygon(p)
                if shape.area < near[1] or not shape.is_valid:
                    small += 1
                    continue
                if kind != "grandstand":
                    box = shape.minimum_rotated_rectangle
                    ring = [[list(c) for c in (box if shape.area > 0.6 * box.area else shape.simplify(2.0)).exterior.coords]]
            kept.append([kind, high, floors, ring])
        if known := self.measured and self.measured.data.get("houses"):          # the houses round the circuit were measured
            taken = unary_union([Polygon(r).buffer(3) for _, _, r in known] + [Polygon(r[1]).buffer(3) for _, _, levels in self.measured.data.get("bowls", []) for r in levels] + [Polygon(r).buffer(20) for _, r, _ in self.measured.data.get("halls", [])])
            kept = [b for b in kept if tree.query(np.array(b[3][0]).mean(0))[0] > 330 and not Polygon(b[3][0]).buffer(0).intersects(taken)]
        self.map["buildings"] = kept
        if small:
            print(f"  {small} small buildings far away left out")

    def materials(self):
        out = super().materials()
        if kind := self.spec.get("nation"):
            image, *rest = out["FLAGS"]
            out["FLAGS"] = (pl.nation_flags(kind, self.spec["look"]["flags"]), *rest)
        for name, draw in (("OLD_BANKING", pl.old_concrete), ("GRAND_WALL", pl.grand_wall), ("COPPER", sc.cladding((98, 142, 124))), ("TANK", lambda: sc.shade(Image.new("RGB", (32, 32), (36, 92, 160)), 4, 0.04)), ("SHOP_FRONT", pl.shop_front)):
            out[name] = (draw(), None, 0.9, 500)
        out["RUSTY_RAIL"] = (sc.shade(Image.new("RGB", (128, 64), (118, 84, 62)), 6, 0.2, (1, 6)), None, 0.9, 500)
        out["TOWN_DECK"] = (sc.concrete((120, 114, 104), 21)(), None, 0.95, 500)
        out["STONE_WALL"], out["PAVING"] = (pl.stone_wall(), None, 0.95, 400), (pl.paving(), None, 0.95, 400)
        out["POOL"] = (sc.shade(Image.new("RGB", (128, 128), (44, 150, 176)), 5, 0.06), None, 0.2, 500)
        for name, colour in self.spec.get("paints", {}).items():
            out[name] = (sc.cladding(colour)(), None, 0.8, 500)
        ts.materials(out)
        out["RAILING"] = (pl.railing(), "MASK", 0.7, 300)
        out["TOWN_ROOF"] = (sc.cladding((150, 142, 134))(), None, 0.8, 500)
        for name, draw in self.town_walls().items():
            out[name] = (draw(), None, 0.95, 400)
        return out

    WINDOWS = {**base.RealCircuit.WINDOWS, **{f"TOWN_{k}": (0.2, 192, 192, 0.4) for k in range(6)}, "GRAND_WALL": (0.3, 384, 400, 1.0), "SHOP_FRONT": (0.35, 128, 256, 0.8)}

    def town_walls(self):
        style = self.spec.get("town_style")
        if style == "riviera":
            return {"TOWN_0": pl.riviera_wall((226, 212, 184), 1), "TOWN_1": pl.riviera_wall((226, 172, 148), 2, (104, 112, 96)), "TOWN_2": pl.riviera_wall((238, 230, 212), 3, (92, 112, 120)),
                    "TOWN_3": pl.riviera_wall((226, 222, 212), 4, modern=True), "TOWN_4": pl.riviera_wall((224, 200, 176), 5, modern=True), "TOWN_5": pl.riviera_wall((224, 200, 160), 6, (120, 74, 54))}
        if style == "brick":
            return {"TOWN_0": pl.brick_wall(1), "TOWN_1": pl.brick_wall(2, (158, 88, 62), 0.6), "TOWN_2": pl.brick_wall(3, (176, 100, 66), 0.2), "TOWN_3": pl.riviera_wall((222, 218, 208), 4, modern=True), "TOWN_4": pl.riviera_wall((206, 190, 170), 5, modern=True), "TOWN_5": pl.brick_wall(6, (166, 96, 70), 0.9)}
        return {}

    # --- what is built before the land ---
    def shape_ground(self):
        self.tunnel = self.old_track = Polygon()
        super().shape_ground()
        if self.spec.get("terraces"):
            self.near_tree = SameLevel(self.near_tree, self.near_heights)
            self.part_roads()
        if self.spec["sea"] is not None:          # a quay between the barrier and the water, or the shore eats into the road
            self.ponds = [(g, level) for shape, level in self.ponds for g in lines_of(shape.difference(self.free.buffer(self.spec.get("quay", 12.5)))) if g.geom_type == "Polygon" and g.area > 100]
        if part := self.spec.get("oval"):
            self.plan_oval(part)
        if part := self.spec.get("tunnel"):
            self.plan_tunnel(*part)
        clear = [self.old_track.buffer(5), self.tunnel.buffer(2)] + [Point(p).buffer(r) for p, r in self.spec.get("clearings", [])]
        self.clearing = unary_union(clear)
        self.parks = self.cover(("park", "grass", "garden", "scrub", "forest", "wood", "meadow", "golf_course"))
        shapely.prepare(self.parks)
        for name in ("woods", "fields", "scrub"):
            setattr(self, name, getattr(self, name).difference(self.clearing))
        if not self.old_track.is_empty:
            self.streets = self.streets.difference(self.old_track.buffer(1.5))
            self.dirt = self.dirt.difference(self.old_track.buffer(1.5))

    def part_roads(self):
        """A barrier on either side where one road runs above another."""
        n, reach = len(self.path), 36.0
        apart = np.hypot(*(self.path[:, None] - self.path[None]).transpose(2, 0, 1))
        steps = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
        apart[np.minimum(steps, n - steps) < 12] = 1e9
        other = apart.argmin(1)
        above = (apart.min(1) < reach) & (np.abs(self.heights - self.heights[other]) > 1.2)
        middle = (self.path + self.path[other]) / 2
        cuts = [LineString(middle[run]).buffer(0.45) for run in base.pieces_of(above) if len(run) > 2]
        if not cuts:
            return
        cut = unary_union(cuts).difference(self.road.buffer(0.8)).difference(self.pit.buffer(0.5))
        self.free = max(lines_of(self.free.difference(cut)), key=lambda g: g.area)
        # The wall itself is a narrow strip of its own: level ground up to its foot, then straight up.
        self.dirt = unary_union([g for g in lines_of(self.dirt.union(cut)) if g.area > 1]).buffer(0)
        self.streets = self.streets.difference(cut)
        print(f"  roads at different heights parted along {sum(len(r) for r in base.pieces_of(above)) * base.STEP:.0f} m")

    def lay_strips(self):
        """Turf ends at the barrier; where the road runs along a wall it would climb it."""
        if self.spec.get("terraces"):
            room = self.free.buffer(-0.35)
            shapely.prepare(room)
            for n, (material, rows, uv, lift, more) in enumerate(self.laid):
                if material not in ("TURF", "EDGE_WEAR"):
                    continue
                near = np.hypot(*(rows[:, [0, -1]][..., [0, 2]] - self.path[self.tree.query(rows[:, [0, -1]][..., [0, 2]])[1]]).transpose(2, 0, 1)).argmin(1)
                foot = rows[np.arange(len(rows)), np.where(near == 0, 0, rows.shape[1] - 1)][:, None]
                rows = rows.copy()
                for _ in range(12):
                    out = ~shapely.contains(room, shapely.points(rows[..., [0, 2]]))
                    rows = np.where(out[..., None], foot + (rows - foot) * 0.8, rows)
                self.laid[n] = (material, rows, uv, lift, more)
        super().lay_strips()

    # --- the old banked oval beside the lap ---
    def plan_oval(self, chains):
        ways = {w[0]: np.array(w[1]) for w in self.map["other"]}
        self.ovals = []
        for chain in chains:
            line = LineString(np.vstack([ways[k] if k > 0 else ways[-k][::-1] for k in chain])).simplify(0.4)
            n = int(line.length // 6)
            p = np.array([line.interpolate(i * 6.0).coords[0] for i in range(n)])
            p = base.gaussian_filter1d(p, 3, axis=0, mode="nearest")
            d = self.tree.query(p)[0]
            go = np.gradient(p, axis=0)
            go /= np.hypot(*go.T)[:, None]
            turn = np.r_[0, go[:-1, 0] * go[1:, 1] - go[:-1, 1] * go[1:, 0]] / 6
            bend = turn.sum()
            curved = smoothstep(1 / 900, 1 / 420, np.abs(base.gaussian_filter1d(turn, 9, mode="nearest")))
            out = np.c_[go[:, 1], -go[:, 0]] * np.sign(bend)          # away from the middle of the bend
            crossing = shapely.intersects(self.free.buffer(6.0), shapely.linestrings(np.stack([p - out * 6, p + out * 7], 1)))
            near = d < 17
            # The ends lie beside the main straight: only what is well clear of the road is built.
            good = np.flatnonzero(~crossing)
            first, last = 0, n - 1
            while crossing[first] or near[first]:
                first += 1
            while crossing[last] or near[last]:
                last -= 1
            keep = np.arange(first, last + 1)
            p, out, crossing = p[keep], out[keep], crossing[keep]
            at = np.arange(len(p)) * 6.0
            over = at[crossing]
            away = np.abs(at[:, None] - over[None]).min(1) if len(over) else np.full(len(p), 1e3)
            ends = np.minimum(at, at[-1] - at)
            self.ovals.append({"p": p, "out": out, "at": at, "bridge": crossing, "away": away, "rise": 5.6 * smoothstep(0, 90, ends) * curved[keep]})
            print(f"  old oval {at[-1]:.0f} m, {crossing.sum() * 6} m of it over the lap")
        rims = [Polygon(np.vstack([o["p"] - o["out"] * 5.5, (o["p"] + o["out"] * 6.5)[::-1]])).buffer(0) for o in self.ovals]
        self.old_track = unary_union(rims)

    def build_oval(self):
        for o in self.ovals:
            p, out, at = o["p"], o["out"], o["at"]
            land = self.land.height(p)
            road = np.where(o["bridge"], self.heights[self.tree.query(p)[1]], -1e3)
            deck = 0
            if o["bridge"].any():          # every crossing has its own height
                own = np.flatnonzero(o["bridge"])
                groups = np.split(own, np.flatnonzero(np.diff(own) > 1) + 1)
                tops = np.array([road[g].max() + 6.3 for g in groups])
                deck = tops[np.array([[min(abs(k - g[0]), abs(k - g[-1])) for g in groups] for k in range(len(p))]).argmin(1)]
            low = np.maximum(self.land.height(p - out * 5), land)
            low = base.gaussian_filter1d(low, 3, mode="nearest") + 0.25
            if o["bridge"].any():
                share = smoothstep(120, 6, o["away"])
                low = np.maximum(low, low * (1 - share) + deck * share)
            t = np.linspace(0, 1, 6)
            # inner edge almost flat, steeper and steeper towards the top
            across, up = -5.0 + 10.4 * t, t ** 1.7
            rise = o["rise"] * (1 - 0.35 * smoothstep(60, 6, o["away"]))
            rows = np.stack([np.c_[p[:, 0] + out[:, 0] * a, low + rise * u, p[:, 1] + out[:, 1] * a] for a, u in zip(across, up)], 1)
            self.add("OLD_BANKING", upright(sheet(rows, np.stack(np.broadcast_arrays((at / 9)[:, None], (t * 1.4)[None]), -1))))
            foot_in, foot_out = (self.land.height(p + out * a) - 1.0 for a in (-5.0, 6.0))
            top = low + rise
            ground = ~o["bridge"]
            for run in base.pieces_of(np.ones(len(p), bool)):
                wall = lambda a, y0, y1, b=None: np.stack([np.c_[p[:, 0] + out[:, 0] * a, y0, p[:, 1] + out[:, 1] * a], np.c_[p[:, 0] + out[:, 0] * (a if b is None else b), y1, p[:, 1] + out[:, 1] * (a if b is None else b)]], 1)
                shade = np.stack(np.broadcast_arrays((at / 6)[:, None], np.array([0, 1.2])[None]), -1)
                self.add("STAND_CONCRETE", sheet(wall(5.4, top + 0.12, top - 0.5, 5.9), shade))
                for piece in base.pieces_of(ground):
                    piece = np.r_[piece, min(piece[-1] + 1, len(p) - 1)]
                    self.add("STAND_CONCRETE", sheet(wall(5.75, foot_out, top)[piece], shade[piece]))
                    self.add("STAND_CONCRETE", sheet(wall(-5.0, foot_in, low)[piece], shade[piece]))
                for piece in base.pieces_of(~ground):          # slab over the road
                    piece = np.r_[piece[0] - 1, piece, piece[-1] + 1, piece[-1] + 2].clip(0, len(p) - 1)
                    beam = np.stack([np.c_[p[:, 0] + out[:, 0] * a, y, p[:, 1] + out[:, 1] * a] for a, y in ((-5.0, low), (-5.1, low - 0.9), (5.75, low - 0.9), (5.75, top))], 1)
                    self.add("STAND_CONCRETE", sheet(beam[piece], np.stack(np.broadcast_arrays((at / 6)[:, None], np.array([0, 0.3, 2.5, 3.6])[None]), -1)[piece]))
            if o["bridge"].any():          # the name on both sides of the bridge
                piece = np.flatnonzero(o["bridge"])
                piece = np.r_[piece, piece[-1] + 1]
                for part in np.split(piece, np.flatnonzero(np.diff(piece) > 1) + 1):
                    away, near = self.tree.query(p[part])
                    k = int(away.argmin())
                    lean = np.degrees(np.arctan2(*np.roll(p[part[-1]] - p[part[0]], 1)) - np.arctan2(*np.roll(self.ahead[near[k]], 1)))
                    print(f"  old road crosses at {near[k] * base.STEP:.0f} m, {lean % 180:.0f} degrees to the lap, from {low[part].min() - self.heights[near[k]]:.1f} to {top[part].max() - self.heights[near[k]]:.1f} m above it")
                for a, look in ((-5.16, -1), (5.8, 1)):
                    facing = out[piece[0]] * look
                    go = p[piece[1]] - p[piece[0]]
                    way = np.sign(go[0] * facing[1] - go[1] * facing[0])
                    y = low[piece] - 0.05 if look < 0 else top[piece]
                    rows = np.stack([np.c_[p[piece, 0] + out[piece, 0] * a, y - q, p[piece, 1] + out[piece, 1] * a] for q in (0.85, 0.0)], 1)
                    board = sheet(rows, np.stack(np.broadcast_arrays((way * np.arange(len(piece)) * 0.75)[:, None], np.array([0.249, 0.001])[None]), -1))
                    if board["vertices"][0, [3, 5]] @ facing < 0:
                        board["faces"] = board["faces"][:, ::-1].copy()
                        board["vertices"][:, 3:6] *= -1
                    self.add("RAIL_BOARDS", board)
            for k in range(0, len(p), 1):          # ribs behind the wall and the rusty rail on the rim
                q = p[k] + out[k] * 5.6
                if ground[k] and rise[k] > 1.5:
                    a, b = p[k] + out[k] * 5.8, p[k] + out[k] * 7.4
                    self.add("STAND_CONCRETE", vn.beam([a[0], top[k] - 0.4, a[1]], [b[0], foot_out[k], b[1]], 0.5))
                self.add("DARK_STEEL", vn.beam([q[0], top[k], q[1]], [q[0], top[k] + 0.95, q[1]], 0.14))
            rim = np.stack([np.c_[p[:, 0] + out[:, 0] * a, top + y, p[:, 1] + out[:, 1] * a] for a, y in ((5.5, 0.45), (5.42, 0.6), (5.5, 0.85))], 1)
            self.add("RUSTY_RAIL", sheet(rim, np.stack(np.broadcast_arrays((at / 6)[:, None], np.array([1.0, 0.5, 0.0])[None]), -1)))

    # --- a road tunnel ---
    def plan_tunnel(self, begin, end):
        m0, m1 = (self.tree.query(p)[1] * base.STEP for p in (begin, end))
        self.tube = (m0, m1)
        self.tunnel = base.whole(self.strip(m0, m1, 1, -self.half - 3.4, self.half + 3.4))
        print(f"  tunnel from {m0:.0f} to {m1:.0f} m")

    def build_tunnel(self, high=5.3, thick=1.3):
        index = self.span(*self.tube)
        at = np.arange(len(index)) * base.STEP
        level = self.heights[index]
        half = {s: np.array([(self.edge_of_track(i * base.STEP, s)[1] or self.half + 2) for i in index]) for s in (-1, 1)}
        half = {s: base.gaussian_filter1d(h, 3, mode="nearest") + 0.35 for s, h in half.items()}
        scale = np.hypot(*self.right[index].T)
        spot = lambda s, d, y: np.c_[self.path[index, 0] + self.right[index, 0] * s * (half[s] + d), level + y, self.path[index, 1] + self.right[index, 1] * s * (half[s] + d)]
        def skin(name, profile, v, scale=6.0, run=slice(None)):
            for way in (1, -1):          # seen from both sides
                rows = np.stack([spot(*q) for q in profile[::way]], 1)
                self.add(name, sheet(rows[run], np.stack(np.broadcast_arrays((at / scale)[:, None], np.array(v[::way], float)[None]), -1)[run]))
        inland, sea = self.spec["tunnel_sides"]
        # inland: light panels below, bare concrete above; towards the sea: a parapet and pillars with daylight between them
        skin("STAND_CONCRETE", [(inland, 0, -0.5), (inland, 0, high)], [0, 1.4])
        skin("STAND_FASCIA", [(inland, -0.05, 1.2), (inland, -0.05, 3.4)], [0, 1])
        skin("WALL_PAINT", [(sea, 0, -0.5), (sea, 0, 1.15), (sea, 0.4, 1.15), (sea, 0.4, -6)], [1, .03, 0, .7])
        skin("STAND_CONCRETE", [(sea, 0, high), (sea, 0, high - 0.7), (sea, 0.7, high - 0.7), (sea, 0.7, high + thick), (sea, -1, high + thick)], [0, .2, .4, .9, 1.2])
        skin("STAND_CONCRETE", [(-1, 0, high), (1, 0, high)], [0, 3])
        skin("TOWN_DECK", [(-1, 0.7, high + thick), (1, 1.5, high + thick)], [0, 2])
        skin("STAND_CONCRETE", [(inland, 1.5, high + thick), (inland, 1.5, -2)], [0, 2])
        for s in (-1, 1):
            skin("TUNNEL_LIGHT", [(s, -1.5, high - 0.16), (s, -2.0, high - 0.16)], [0, 1])
            skin("DARK_STEEL", [(s, -1.3, high - 0.02), (s, -1.3, high - 0.2), (s, -1.45, high - 0.12)], [0, .5, 1])
        for k in range(0, len(index), max(1, round(6 / base.STEP))):
            q, yaw = spot(sea, 0.35, 0)[k], np.arctan2(-self.ahead[index[k], 1], self.ahead[index[k], 0])
            self.add("STAND_CONCRETE", sc.moved(sc.block([-0.35, 1.0, -0.35], [0.35, high - 0.6, 0.35]), *q, yaw))
            if k % 3 == 0:          # beams under the roof
                a, b = spot(-1, 0, high - 0.12)[k], spot(1, 0, high - 0.12)[k]
                self.add("STAND_CONCRETE", vn.beam(a, b, 0.5))
        for k, face in ((0, -1), (-1, 1)):          # portals
            i = index[k]
            yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
            wide = {s: half[s][k] * scale[k] for s in (-1, 1)}
            self.add("STAND_FASCIA", sc.moved(sc.block([-0.4, high - 0.1, -wide[-1] - 1.4], [0.4, high + thick + 1.0, wide[1] + 1.4], bottom=True), self.path[i, 0], level[k], self.path[i, 1], yaw))
            for s in (-1, 1):
                a, b = sorted((s * (wide[s] + 0.05), s * (wide[s] + 1.4)))
                self.add("STAND_FASCIA", sc.moved(sc.block([-0.4, -2, a], [0.4, high, b]), self.path[i, 0], level[k], self.path[i, 1], yaw))
        self.deck_top = lambda p: self.heights[self.tree.query(p)[1]] + high + thick

    # --- ground ---
    def ground_part(self, flat, height, normal, faces, material, tag, scale):
        """Steep ground of a town stands behind stone walls, and between its houses it is paved."""
        if len(faces) and material in ("GRASS_A", "GRASS_B", "ASPHALT_PLAIN", "PIT_CONCRETE", "DIRT") and tag != "asphalt_pit" and self.spec.get("stone", 0):
            corners = np.c_[flat[:, 0], height, flat[:, 1]][faces]
            up = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
            steep = np.abs(up[:, 1]) < self.spec["stone"]
            if steep.any():
                p, n = corners[steep], up[steep] * np.sign(up[steep][:, 1:2])
                along = np.where((np.abs(n[:, 0]) > np.abs(n[:, 2]))[:, None], p[:, :, 2], p[:, :, 0]) / 4
                part = upright({"vertices": np.concatenate([p, np.repeat(n[:, None], 3, 1), along[..., None], -p[:, :, 1:2] / 4], 2).reshape(-1, 8), "faces": np.arange(len(p) * 3).reshape(-1, 3)})
                self.add("STONE_WALL", part)
                self.add_solid(tag, part)
                faces = faces[~steep]
            if self.spec["town_style"] == "riviera" and material.startswith("GRASS") and len(faces):
                sloping = np.abs(up[:, 1][~steep]) < 0.94          # terraced gardens
                planted = self.parks
                if self.measured and "woods" in self.measured:          # the picture shows what is green: a slope without trees is built over
                    planted, sloping = unary_union([self.parks, self.woods.buffer(6)]), np.zeros(len(faces), bool)
                green = shapely.contains(planted, shapely.points(flat[faces].mean(1))) | sloping & ~shapely.contains(self.tunnel.buffer(8), shapely.points(flat[faces].mean(1)))
                super().ground_part(flat, height, normal, faces[~green], "PAVING", tag, 0.25)
                faces = faces[green]
        super().ground_part(flat, height, normal, faces, material, tag, scale)

    def moor(self, inside, gap=15.0, count=60):
        """Yachts side by side with their sterns to the quays, none across another."""
        sizes = (13.0, 18.0, 25.0)
        done, pool, taken = 0, [sc.yacht(l) for l in sizes], []
        for shape, level in self.ponds:
            for ring in [shape.exterior, *shape.interiors]:
                row, m = self.rng.integers(3), 0.0
                while m < ring.length and done < count:
                    if self.rng.random() < 0.12:
                        row = self.rng.integers(3)
                    k = max(0, min(2, row + self.rng.integers(-1, 2) * (self.rng.random() < 0.3)))
                    long, wide = sizes[k], sizes[k] * 0.27
                    p, q = (np.array(ring.interpolate(a % ring.length).coords[0]) for a in (m, m + 1))
                    way = (q - p) / max(np.hypot(*(q - p)), 1e-6)
                    face = np.array([-way[1], way[0]])
                    face = face if shape.contains(Point(p + face)) else -face
                    near, far = p + face * 1.5, p + face * (long + 3.0)
                    hull = base.LineString([near, far]).buffer(wide / 2 + 0.5, cap_style="flat")
                    if box(*inside).contains(Point(p)) and shape.contains(hull) and not any(hull.intersects(t) for t in taken):
                        self.drop(pool[k], *((near + far) / 2), np.arctan2(-face[1], face[0]), level - 0.35)
                        taken.append(hull)
                        done += 1
                        m += wide + 1.2
                    else:
                        m += gap / 4
        print(f"  {done} yachts")

    # --- buildings ---
    def build_pits(self):
        """Without a yard behind the garages there is no place for its lamps."""
        lamp = vn.mast
        if self.spec["garages"].get("yard", 60) < 40:
            vn.mast = lambda *size: {}
        try:
            super().build_pits()
        finally:
            vn.mast = lamp

    def build_lights(self, taken):
        """These circuits race by daylight and have no floodlights round the lap."""
        if not self.spec.get("daylight"):
            return super().build_lights(taken)
        self.heads = []

    def facts(self):
        out = super().facts()
        if self.spec.get("daylight"):
            del out["lighting"]
        return out

    def build_turf(self):
        """Strips of green carpet behind the kerbs, only where nobody measured what lies there."""
        if not (self.measured and "zones" in self.measured):
            super().build_turf()

    def wear(self):
        """No road is even: long shallow waves, a few millimetres high, and a crossfall that is never quite the same."""
        size = self.spec.get("uneven")
        if not size:
            return
        dice, n = np.random.default_rng(self.spec["seed"] + 7), len(self.path)

        def waves(short, long):
            raw = dice.normal(size=n)
            out = base.gaussian_filter1d(raw, short, mode="wrap") - base.gaussian_filter1d(raw, long, mode="wrap")
            return out / out.std()
        away = base.smoothstep(20, 90, self.apart_from_pits())
        self.heights = self.heights + waves(0.8, 4) * size * away
        self.tilt = self.tilt + waves(2, 12) * 0.0035 * self.wide * away

    def build_structures(self):
        """Single things over and beside the road at their real places: what, metre, metres to the right, turn, on the road's level."""
        for make, metre, off, turn, level in self.spec.get("structures", []):
            p = self.measured.place([metre], [off])[0]
            i = self.tree.query(self.measured.place([metre], [0])[0])[1]
            yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
            self.drop(make(), *p, yaw + turn, self.heights[i] if level else float(self.land.height([p])[0]))

    def build_banners(self):
        """A banner bridge with "shell" hangs its pictures on a bridge that is built already, `shell` metres from its middle."""
        self.build_structures()
        ts.build_marks(self)
        if self.spec.get("end_blocks"):
            ts.end_blocks(self)
        if self.spec.get("grid_yellow"):
            ts.grid_lines(self)
        plain = self.spec["banners"]
        portal = vn.portal
        for b in plain:
            if b["kind"] == "hung":
                over.hung(self, b)
            if b["kind"] == "span":
                over.span(self, b)
                continue
            if b["kind"] in ts.BUILD:
                ts.BUILD[b["kind"]](self, b)
                continue
            if "shell" in b:
                b = {**b, "at": self.tree.query(self.measured.place([b["at"]], [0])[0])[1] * base.STEP}
            self.spec["banners"] = [b]
            vn.portal = (lambda *size: {}) if "shell" in b else portal
            super().build_banners()
            if "shell" in b:
                ahead = self.ahead[self.at(b["at"])]
                for node, way in zip(self.slots[b["slot"]]["nodes"], (-1, 1)):
                    node["vertices"][:, [0, 2]] += ahead * way * (b["shell"] - 1.16)
        self.spec["banners"], vn.portal = plain, portal

    def find_stands(self, clear):
        """As before, but a stand that found no room is left out instead of standing on another part of the lap."""
        super().find_stands(clear)
        kept = []
        for s in self.stands:
            if s["shape"].intersects(clear) or s["shape"].intersects(self.garages) or any(s["shape"].buffer(-1).intersects(q["shape"]) for q in kept):
                print("  no room for a stand at", s["edge"].round())
            else:
                kept.append(s)
        self.stands = kept

    def build_houses(self):
        if not self.old_track.is_empty:
            self.build_oval()
        if not self.tunnel.is_empty:
            self.build_tunnel()
        kept = [b for b in self.map["buildings"] if not Polygon(b[3][0]).buffer(0).intersects(self.clearing.difference(self.tunnel.buffer(2.5)))]
        self.map["buildings"] = kept
        if self.spec.get("town_style"):
            self.build_town()
        else:
            super().build_houses()
        if not self.old_track.is_empty:
            self.built.append(self.old_track.buffer(4))
        if not self.tunnel.is_empty:
            self.built.append(self.tunnel.buffer(5))
        for landmark in self.spec.get("early", []):
            landmark(self)

    def build_town(self):
        """Every house of a dense town as a cut-out of its street front: storeys, shops, balconies, roof terraces."""
        spec, brick = self.spec, self.spec["town_style"] == "brick"
        open_ = self.free.difference(self.tunnel.buffer(0.5)).buffer(2.4)
        off = unary_union([open_, self.garages.buffer(3), self.tower] + [s["shape"].buffer(1.5) for s in self.stands] + [q for q, _ in self.ponds])
        shapely.prepare(off)
        self.built, count = [], 0
        for kind, high, floors, ring in self.map["buildings"]:
            shape = Polygon(ring[0]).buffer(0)
            if kind in ("grandstand", "roof") or shape.area < 20 or shape.geom_type != "Polygon":
                continue
            middle = np.array(shape.centroid.coords[0])
            if np.hypot(*(middle - self.land.centre)) > self.land.radius - 30 or any(shape.distance(Point(p)) < 3 for p in spec.get("remove", [])):
                continue
            dice = np.random.default_rng(int(abs(middle[0]) * 97 + abs(middle[1]) * 31))
            storey = 3.0
            if not high:
                high = floors * storey if floors else dice.choice([12, 15, 18, 21, 24, 30, 36]) if not brick and shape.area > 150 else dice.choice([6, 9, 12]) if not brick else dice.choice([3, 6, 6, 9]) if shape.area < 260 else dice.choice([6, 7.5, 9])
            high = max(3, round(high / storey)) * storey if not brick else max(1, round(high / storey)) * storey + 0.4
            pieces = [(shape, None)]
            if shape.intersects(off):
                pieces = [(g, None) for g in lines_of(shape.difference(off)) if g.geom_type == "Polygon" and g.area > 40]
            if not self.tunnel.is_empty and shape.intersects(self.tunnel):
                pieces = [(g, None) for q, _ in pieces for g in lines_of(q.difference(self.tunnel.buffer(1.0))) if g.geom_type == "Polygon" and g.area > 40]
                pieces += [(g, "deck") for g in lines_of(shape.intersection(self.tunnel.buffer(1.0))) if g.geom_type == "Polygon" and g.area > 40]
            for piece, where in pieces:
                self.town_house(piece.simplify(0.5), high, dice, brick, storey, shape, where == "deck")
                self.built.append(piece.buffer(5))
                count += 1
        if spec.get("infill"):
            count += self.fill_streets(off, brick, *spec["infill"])
        print(f"  {count} houses of the town, {len(self.stands)} stands")

    def fill_streets(self, off, brick, near, far, gap):
        """Houses along the streets where the map has none."""
        taken = shapely.STRtree([b for b in self.built])
        placed, count = [], 0
        wide_streets = self.streets.buffer(1.0)
        shapely.prepare(wide_streets)
        for subtype, kind, line in self.map["roads"]:
            if subtype != "road" or kind not in ("residential", "tertiary", "unclassified", "secondary", "living_street"):
                continue
            way = LineString(line)
            for m in np.arange(6, way.length - 6, gap):
                p, q = (np.array(way.interpolate(k).coords[0]) for k in (m, m + 1))
                along = (q - p) / max(np.hypot(*(q - p)), 1e-6)
                for s in (-1, 1):
                    dice = np.random.default_rng(int(abs(p[0]) * 97 + abs(p[1]) * 31 + s + 1))
                    deep = dice.uniform(8, 12)
                    out = np.array([-along[1], along[0]]) * s
                    middle = p + out * (base.ROADS[kind] / 2 + 2.2 + deep / 2)
                    d = self.tree.query(middle)[0]
                    if not near < d < far or np.hypot(*(middle - self.land.centre)) > self.land.radius - 40:
                        continue
                    w = gap / 2 - 0.3
                    shape = Polygon([middle + along * a * w + out * b * deep / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    if shape.intersects(off) or shape.intersects(wide_streets) or self.parks.intersects(shape) or len(taken.query(shape.buffer(-3), predicate="intersects")) or any(np.hypot(*(middle - o)) < gap * 0.95 for o in placed[-400:]):
                        continue
                    self.town_house(shape, float(dice.choice([3.4, 6.4, 6.4, 9.4])), dice, brick, 3.0, shape, False)
                    placed.append(middle)
                    self.built.append(shape.buffer(4))
                    count += 1
        print(f"  {count} houses filled in along the streets")
        return count

    def town_house(self, shape, high, dice, brick, storey, whole, deck):
        ring = np.array(shape.exterior.coords)[:-1]
        if len(ring) < 3:
            return
        area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        if area > 0:
            ring = ring[::-1]
        a, b = ring, np.roll(ring, -1, 0)
        size = np.hypot(*(b - a).T)
        full = np.array(whole.exterior.coords)
        land = self.land.height(full)
        ground = float(np.percentile(land, 60)) if land.max() - land.min() > 2 else float(land.min())
        top = ground + high
        ga = self.surface(a)
        if deck:
            ga = self.deck_top(a)
            top = max(top, float(ga.max()) + 9)
        gb = np.roll(ga, -1)
        away = self.tree.query((a + b) / 2)[0]
        grand = (high > 32 or shape.area > 1500) if not brick else high > 14
        if brick and shape.area > 200 and shape.area < 1000 and not whole.touches(shape) and self.tree.query(ring[0])[0] > 160 and dice.random() < 0.14:
            high = float(dice.choice([27, 33, 39, 48, 60]))
            top, grand = ground + high, True
        look = f"TOWN_{int(dice.integers(3, 5)) if grand and (brick or dice.random() < 0.6) or not brick and dice.random() < 0.2 else int(dice.choice([0, 1, 2, 5]))}"
        if brick and shape.area > 900 and high < 20:
            look = "SHED_WALL"
        lift = lambda p, h: np.c_[p[:, 0], np.broadcast_to(h, len(p)), p[:, 1]]
        low = np.minimum(ga, gb) - (0.6 if not deck else 0.2)
        wall = np.stack([lift(a, low), lift(b, low), lift(b, top), lift(a, top)], 1)
        tile = 12.0 if not brick else 12.0
        wide, tall = np.maximum(1, np.round(size / 3)) * 3 / tile, (top - low) / (4 * storey)
        self.add(look, sc.quads(wall, np.stack([np.c_[0 * wide, tall], np.c_[wide, tall], np.c_[wide, 0 * tall], np.c_[0 * wide, 0 * tall]], 1)))
        out = np.c_[-(b - a)[:, 1], (b - a)[:, 0]] / np.maximum(size, 1e-6)[:, None]
        centre = (a + b) / 2 + out * 0.4
        out[shapely.contains(shape, shapely.points(centre))] *= -1
        # shops along level streets
        for i in np.flatnonzero((size > 5) & (np.abs(ga - gb) < 1.6) & (away < (110 if not brick else 60))):
            if deck or brick and dice.random() < 0.55:
                continue
            o = out[i] * 0.07
            y0, y1 = min(ga[i], gb[i]) - 0.1, max(ga[i], gb[i]) + 3.9
            u = max(1, round(size[i] / 4)) / 6
            s = int(dice.integers(6)) / 6
            self.add("SHOP_FRONT", sc.quads([[[a[i, 0] + o[0], y0, a[i, 1] + o[1]], [b[i, 0] + o[0], y0, b[i, 1] + o[1]], [b[i, 0] + o[0], y1, b[i, 1] + o[1]], [a[i, 0] + o[0], y1, a[i, 1] + o[1]]]], [[[s, 1], [s + u, 1], [s + u, 0], [s, 0]]]))
        # balconies of the fronts above the road
        if not brick:
            for i in np.flatnonzero((size > 7) & (away < 48)):
                along = (b[i] - a[i]) / size[i]
                to_road = self.path[self.tree.query(centre[i])[1]] - centre[i]
                if to_road @ out[i] < 0.3 * np.hypot(*to_road):
                    continue
                wide_ = size[i] - 2.4
                for y in np.arange(top - storey, max(ga[i], gb[i]) + 5, -storey):
                    if dice.random() < 0.18:
                        continue
                    p, q = a[i] + along * 1.2, a[i] + along * (1.2 + wide_)
                    r = [p, q, q + out[i] * 1.3, p + out[i] * 1.3]
                    at = lambda k, h: [r[k][0], y + h, r[k][1]]
                    self.add("STAND_FASCIA", upright(sc.quads([[at(0, .02), at(1, .02), at(2, .02), at(3, .02)]], [[[0, 0], [1, 0], [1, 1], [0, 1]]])))
                    self.add("STAND_FASCIA", sc.quads([[at(3, -.2), at(2, -.2), at(2, .03), at(3, .03)], [at(1, -.2), at(0, -.2), at(3, -.2), at(2, -.2)]], [[[0, 1], [1, 1], [1, 0], [0, 0]]] * 2))
                    n = wide_ / 2
                    self.add("RAILING", sc.quads([[at(3, 0), at(2, 0), at(2, 1.05), at(3, 1.05)], [at(2, 0), at(1, 0), at(1, 1.05), at(2, 1.05)], [at(0, 0), at(3, 0), at(3, 1.05), at(0, 1.05)]], [[[0, 1], [n, 1], [n, 0], [0, 0]]] + [[[0, 1], [.65, 1], [.65, 0], [0, 0]]] * 2))
        # roof
        box4 = shape.minimum_rotated_rectangle
        frame = np.array(box4.exterior.coords)
        u, v = frame[1] - frame[0], frame[2] - frame[1]
        spot, yaw = np.array(box4.centroid.coords[0]), np.arctan2(-u[1], u[0])
        square = shape.area > 0.86 * box4.area
        if square and not deck and (dice.random() < (0.45 if not brick else 0.5)) and not grand:
            roof = sc.hip_roof(np.hypot(*u) / 2 + 0.5, np.hypot(*v) / 2 + 0.5, top - 0.05, top + min(np.hypot(*u), np.hypot(*v)) * (0.2 if not brick else 0.12), top=0.0)
            self.add("ROOF_TILE" if not brick or dice.random() < 0.55 else "TOWN_ROOF", sc.moved(roof, spot[0], 0, spot[1], yaw))
            return
        self.flat_shape(shape, top - (0.5 if not brick else 0.02), "ROOF_FLAT", 0.25)
        if not brick:
            inner = shape.buffer(-3.2, join_style="mitre")
            for g in lines_of(inner):
                if g.geom_type == "Polygon" and g.area > 60 and dice.random() < 0.7:          # set back storey on the terrace
                    g = g.simplify(0.8)
                    walls, _ = sc.house(np.array(g.exterior.coords), top - 0.5, 3.4, "flat")
                    for w in walls:
                        w["vertices"][:, 6] *= 0.5
                        w["vertices"][:, 7] *= 0.25
                        self.add("TOWN_3", w)
                    self.flat_shape(g, top + 2.9, "ROOF_FLAT", 0.25)
        if brick and dice.random() < 0.6 or not brick and dice.random() < 0.3:
            for _ in range(int(dice.integers(1, 3))):
                x0, z0, x1, z1 = shape.bounds
                p = dice.uniform((x0, z0), (x1, z1))
                if shape.buffer(-1.2).contains(Point(p)):
                    self.drop(pl.roof_tank() if brick else {"STAND_FASCIA": [sc.block([-1.2, 0, -.8], [1.2, 1.3, .8])]}, *p, 0, top if brick else top - 0.4)


if __name__ == "__main__":
    base.REAL, base.RealCircuit = MORE, MoreCircuit
    base.main()
