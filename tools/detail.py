"""The second layer of a real circuit: its other branches, signs, painted names, hills full of people and streets with trees."""

import numpy as np
import shapely
import shapely.affinity
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

import scenery as sc
import venue as vn
from build_circuits import STEP, lines_of, runs, sheet, upright

SIGN_COLUMNS, SIGN_ROWS = 16, 4
MORE_SIGNS = {"80": 20, "PIT": 21, "SC1": 22, "SC2": 23}


def signs(ground=(20, 34, 72), ink=(240, 240, 236)):
    """Numbers of the turns, a few signs for the pits, and the yellow numbers of the marshal posts."""
    cell = 128
    image = Image.new("RGB", (SIGN_COLUMNS * cell, SIGN_ROWS * cell), (30, 30, 32))
    pen = ImageDraw.Draw(image)

    def write(k, text, back, fore, edge=None, size=76):
        x, y = k % SIGN_COLUMNS * cell, k // SIGN_COLUMNS * cell
        pen.rectangle([x, y, x + cell - 1, y + cell - 1], fill=back)
        if edge:
            pen.rectangle([x + 4, y + 4, x + cell - 5, y + cell - 5], outline=edge, width=7)
        pen.text((x + cell / 2, y + cell / 2 + 2), text, fill=fore, font=ImageFont.load_default(size), anchor="mm")
    for k in range(20):
        write(k, str(k + 1), ground, ink, ink)
    pen.rectangle([20 % SIGN_COLUMNS * cell, cell, 21 % SIGN_COLUMNS * cell - 1, 2 * cell - 1], fill=(240, 240, 236))
    x = 20 % SIGN_COLUMNS * cell
    pen.ellipse([x + 5, cell + 5, x + 122, cell + 122], fill=(196, 26, 32))
    pen.ellipse([x + 21, cell + 21, x + 106, cell + 106], fill=(244, 244, 240))
    pen.text((x + 64, cell + 66), "80", fill=(18, 18, 20), font=ImageFont.load_default(56), anchor="mm")
    write(21, "PIT", (24, 84, 48), (240, 240, 236), (240, 240, 236), 54)
    write(22, "SC1", (240, 240, 236), (18, 18, 20), None, 54)
    write(23, "SC2", (240, 240, 236), (18, 18, 20), None, 54)
    for k in range(32):
        write(32 + k, str(k + 1), (226, 190, 40), (22, 22, 24), None, 78)
    return image


def sign(k, wide=1.1, low=1.5, post=True):
    """One cell of the picture as a board that looks towards +z."""
    u0, v0 = k % SIGN_COLUMNS / SIGN_COLUMNS, k // SIGN_COLUMNS / SIGN_ROWS
    u1, v1 = u0 + 1 / SIGN_COLUMNS, v0 + 1 / SIGN_ROWS
    e, h = 0.002, wide / 2
    out = {"SIGNS": [sc.quads([[[-h, low, 0], [h, low, 0], [h, low + wide, 0], [-h, low + wide, 0]]], [[[u0 + e, v1 - e], [u1 - e, v1 - e], [u1 - e, v0 + e], [u0 + e, v0 + e]]])],
           "DARK_STEEL": [sc.block([-h - 0.02, low - 0.02, -0.07], [h + 0.02, low + wide + 0.02, -0.012], bottom=True)]}
    if post:
        out["DARK_STEEL"].append(sc.block([-0.05, -0.4, -0.12], [0.05, low + 0.1, -0.05]))
    return out


def ground_name(title, ink=(226, 226, 220)):
    """The name of the circuit as it is painted on the ground."""
    image = Image.new("RGBA", (1024, 192), (*ink, 0))
    pen = ImageDraw.Draw(image)
    size = 160
    while pen.textlength(title.upper(), font=ImageFont.load_default(size)) > 980:
        size -= 4
    pen.text((512, 100), title.upper(), fill=(*ink, 225), font=ImageFont.load_default(size), anchor="mm", stroke_width=4, stroke_fill=(*ink, 225))
    pixels = np.asarray(image, float).copy()
    pixels[..., 3] *= np.clip(0.9 + 0.12 * sc.grain((192, 1024), 91, 1.5, 9), 0.4, 1)          # worn by tyres and weather
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)), "RGBA")


def street_lamp(high=8.0):
    return {"DARK_STEEL": [sc.block([-0.07, -0.4, -0.07], [0.07, high, 0.07]), sc.block([-0.05, high - 0.12, 0], [0.05, high, 1.9], bottom=True), sc.block([-0.16, high - 0.2, 1.5], [0.16, high - 0.06, 2.3], bottom=True)]}


class Details:
    """Added to a circuit from the map; everything here stands on what that has built."""

    LOOP = 5.0          # half the width of a branch
    KART = 3.6

    # --- the other branches of the circuit ---
    def find_loops(self):
        """Roads of the circuit that the grand prix lap leaves out: short cuts, longer layouts, kart tracks."""
        self.loops = []
        karts = set(self.spec.get("karts", ()))
        for number, points in self.map.get("other", []):
            if number in self.spec.get("loops_off", ()) or len(points) < 2:
                continue
            line = LineString(points)
            if line.length < 40:
                continue
            even = np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, max(3, round(line.length / 3)))])
            soft = gaussian_filter1d(even, 2.2, axis=0, mode="nearest")
            soft[[0, -1]] = even[[0, -1]]
            self.loops.append((soft, self.KART if number in karts else self.LOOP))
        shapes = [LineString(p).buffer(w, cap_style="flat") for p, w in self.loops]
        self.loop_area = unary_union(shapes).buffer(0.4).buffer(-0.4) if shapes else Polygon()

    def mouths(self, reach):
        """Where a branch leaves the lap: asphalt from the edge of the road to the barrier."""
        return self.loop_area.intersection(self.road.buffer(reach)) if self.loops else Polygon()

    def build_loops(self):
        if not self.loops:
            return
        outside = self.loop_area.difference(self.free.buffer(1.0))
        solid = unary_union([self.free.buffer(1.0), self.garages, self.paddock] + [s["shape"] for s in self.stands])
        shapely.prepare(solid)
        for points, wide in self.loops:
            way = np.gradient(points, axis=0)
            way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
            right = np.c_[-way[:, 1], way[:, 0]]
            heading = np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
            bend = gaussian_filter1d(np.gradient(heading), 1.5) / 3
            at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
            others = unary_union([LineString(p).buffer(w - 0.6, cap_style="flat") for p, w in self.loops if p is not points] or [Polygon()])
            for side in (-1, 1):
                edge = points + right * side * (wide - 0.35)
                keep = ~shapely.intersects(solid, shapely.points(edge)) & ~shapely.contains(others, shapely.points(edge))
                for run in _open_runs(keep):
                    if len(run) < 3:
                        continue
                    rows = np.stack([np.c_[p[:, 0], np.zeros(len(run)), p[:, 1]] for p in (edge[run] - right[run] * side * o for o in (0.09, -0.09))], 1)
                    self.laid.append(("WHITELINE_MARKINGS", rows, np.stack(np.broadcast_arrays((at[run] / 12)[:, None], np.array([0.192, 0.254])[None]), -1), 0.03, (2, 1)))
                kerb = keep & ((bend * side > 1 / 90) | (gaussian_filter1d((bend * -side > 1 / 90).astype(float), 2) > 0.35))
                for run in _open_runs(kerb):
                    if len(run) < 4:
                        continue
                    rows = np.stack([np.c_[p[:, 0], np.zeros(len(run)), p[:, 1]] for p in (points[run] + right[run] * side * o for o in (wide - 0.1, wide + 1.1))], 1)
                    self.laid.append(("KERB_BLOCKS", rows, np.stack(np.broadcast_arrays((at[run] / 4)[:, None], np.array([0.0, 0.9])[None]), -1), 0.045, (2, 1)))
        # A plain guardrail along both sides, with gaps where a street crosses.
        shut = unary_union([self.free.buffer(6.5), self.paddock, self.garages.buffer(4), self.parking] + [s["shape"].buffer(2) for s in self.stands] + [LineString(line).buffer(5) for kind, name, line in self.map["roads"] if kind == "road" and name not in ("footway", "path", "steps", "cycleway")])
        shapely.prepare(shut)
        posts = 0
        for g in lines_of(self.loop_area.buffer(5.5).buffer(-1).simplify(0.2)):
            for ring in [g.exterior, *g.interiors]:
                n = max(6, round(ring.length / 6))
                p = np.array([ring.interpolate(k / n, normalized=True).coords[0] for k in range(n + 1)])
                y = self.surface(p)
                keep = ~shapely.intersects(shut, shapely.points(p))
                for run in _open_runs(keep):
                    if len(run) < 3:
                        continue
                    rows = np.stack([np.c_[p[run, 0], y[run] + h, p[run, 1]] for h in (0.25, 1.1)], 1)
                    self.add("ARMCO", sheet(rows, np.stack(np.broadcast_arrays((np.arange(len(run)) * 0.39)[:, None], np.array([0.47, 0.01])[None]), -1)))
                    posts += len(run)
        print(f"  {len(self.loops)} other branches, {sum(LineString(p).length for p, _ in self.loops):.0f} m, {outside.area:.0f} m2 beyond the barriers, {posts} posts")

    # --- signs ---
    def beside(self, metre, side, back=0.35):
        p, d = self.edge_of_track(metre, side)
        return (None, None) if p is None or d > 70 else (p + self.right[self.at(metre)] * side * back, d)

    def build_signs(self):
        """Numbers of the turns and marshal posts, and the boards of the pit lane."""
        turns = self.spec.get("turns", [])
        for k, metre in enumerate(turns[:20]):
            i = self.at(metre)
            turn = np.sign(self.bend[i]) or 1
            for m, side in ((metre - 28, -turn), (metre - 45, -turn), (metre - 12, -turn), (metre - 28, turn)):          # the outside, where a driver looks when braking
                p, d = self.beside(m, side)
                if p is not None and d < 45:
                    look = self.path[self.at(m - 55)] - p
                    self.drop(sign(k, 1.5 if d > 18 else 1.2, 1.45), *p, np.arctan2(*look))
                    break
        n = min(32, round(self.length / 190))
        for k in range(n):
            m = (k + 0.4) * self.length / n
            i = self.at(m)
            side = -(np.sign(self.bend[i]) if abs(self.bend[i]) > 1 / 700 else (1 if k % 2 else -1))
            p, d = self.beside(m, side, 0.2)
            if p is None or d > 40:
                p, d = self.beside(m, -side, 0.2)
            if p is not None:
                self.drop(sign(32 + k, 0.55, 1.25), *p, np.arctan2(*(self.path[self.at(m - 18)] - p)))
        # The pit lane: where it leaves the lap, its speed limit, and where it joins again.
        lane, away = self.lane, self.tree.query(self.lane)[0]
        width = self.spec["garages"]["bays"] * self.spec["garages"]["bay"]
        out = np.flatnonzero(away > self.half + 3.2)
        if len(out):
            for i, k in ((out[0], MORE_SIGNS["PIT"]), (int(np.argmin(np.abs(lane[:, 0] - (self.pit_x - width / 2 - 16)) + 1e3 * (np.abs(lane[:, 1]) > 45))), MORE_SIGNS["80"]), (out[0] - 14, MORE_SIGNS["SC1"]), (out[-1] + 4, MORE_SIGNS["SC2"])):
                i = int(np.clip(i, 1, len(lane) - 2))
                way = lane[i + 1] - lane[i - 1]
                way = way / np.hypot(*way)
                across = np.array([-way[1], way[0]])
                for side in (np.sign(across @ (lane[i] - self.path[self.tree.query(lane[i])[1]])) or 1, 0):
                    if not side:
                        break
                    for d in np.arange(3.4, 22, 0.4):
                        p = lane[i] + across * side * d
                        if not self.free.contains(Point(p)):
                            self.drop(sign(k, 1.1, 1.4), *(p + across * side * 0.3), np.arctan2(*-way))
                            break

    # --- the ground ---
    def build_names(self):
        """The name of the circuit on the run-off of the big corners, or on the grass where there is none."""
        want, done = self.spec.get("names", 5), []
        ground = self.free.difference(unary_union([self.road.buffer(0.3), self.pit.buffer(1.5), self.gravel.buffer(0.3)]))
        hard = self.tarmac.buffer(-0.4)
        grass = ground.difference(self.tarmac.buffer(0.4)).buffer(-0.3)
        places = []
        for run in runs(np.abs(self.bend) > 1 / 130):
            i = run[len(run) // 2]
            for shift in (-20, 0, 20, 40):
                places.append((float(np.abs(self.bend[run]).max()), i * STEP + shift, -np.sign(self.bend[i]), hard, ((13.0, 32, 10.0), (12.0, 27, 7.5), (9.5, 22, 6.0), (12.8, 18, 4.5))))
        for m in np.arange(60, self.length, 130):
            for side in (-1, 1):
                places.append((0.001 - 1e-6 * abs((m * 7) % 900), m, side, grass, ((2.6, 24, 5.2), (2.4, 18, 3.8), (2.4, 13, 2.7))))
        for _, metre, side, inside, sizes in sorted(places, key=lambda q: -q[0]):
            if len(done) >= want:
                break
            if any(abs((metre - o + self.length / 2) % self.length - self.length / 2) < 320 for o in done):
                continue
            for gap, long, deep in sizes:
                index = self.span(metre - long / 2, metre + long / 2)
                if self.kerbs[side][index].any() and inside is grass:
                    continue
                if self.deck[index].any() or len(index) < 4:
                    continue
                near, far = (self.path[index] + self.right[index] / np.hypot(*self.right[index].T)[:, None] * side * (self.half * np.hypot(*self.right[index].T)[:, None] + d) for d in (gap, gap + deep))
                shape = Polygon(np.vstack([near, far[::-1]])).buffer(0)
                if not inside.contains(shape):
                    continue
                rows = np.stack([np.c_[p[:, 0], np.zeros(len(index)), p[:, 1]] for p in (near, far)], 1)
                u = np.linspace(0, 1, len(index))
                u = u[::-1] if side > 0 else u          # read from the road
                self.laid.append(("GROUND_NAME", rows, np.stack(np.broadcast_arrays(u[:, None], np.array([1.0, 0.0])[None]), -1), 0.028 if inside is hard else 0.05, (2, 3)))
                self.taken_ground = getattr(self, "taken_ground", []) + [shape.buffer(1.0)]
                done.append(metre)
                break
        print("  names on the ground at", [int(m) for m in done])

    def build_sausages(self):
        """Low orange humps behind the inside kerb of slow corners."""
        for m0, m1, side, away, wide in (self.measured.data.get("humps", []) if self.measured else []):          # long yellow ones where they were measured
            metres, _ = self.measured.metres(self.path)
            for run in runs((metres >= m0) & (metres <= m1)):
                if len(run) < 3:
                    continue
                ease = np.minimum(1, np.minimum(np.arange(len(run)), np.arange(len(run))[::-1]) / 1.5)
                rows = np.stack([self.offset(run, side * (self.half + away + wide * d), h * ease - 0.02) for d, h in ((0, 0), (0.15, 0.09), (0.5, 0.13), (0.85, 0.09), (1, 0))], 1)
                part = upright(sheet(rows, np.stack(np.broadcast_arrays((np.arange(len(run)) * STEP / 2)[:, None], np.linspace(0, 1, 5)[None]), -1)))
                self.add("SAUSAGE", part)
                self.add_solid("curb_kerbs", part)
        if self.measured and "kerbs" in self.measured and not self.spec.get("humps"):          # only where the real circuit has them
            return
        for run in runs(np.abs(self.bend) > 1 / 48):
            i = run[len(run) // 2]
            side = int(np.sign(self.bend[i]))
            index = np.arange(i - 1, i + 2) % len(self.path)
            if not self.kerbs[side][index].all() or self.deck[index].any():
                continue
            places = self.spec.get("humps")
            if isinstance(places, list) and not any(m0 <= i * STEP <= m1 for m0, m1 in places):
                continue
            back = float(self.kerb_wide[side][index].min()) - 1.95 if isinstance(places, list) else 0.0          # right behind a narrow kerb
            rows = np.stack([self.offset(index, side * np.full(3, self.half + d + back), h) for d, h in ((1.95, -0.02), (2.05, 0.05), (2.3, 0.075), (2.55, 0.05), (2.65, -0.02))], 1)
            self.add("SIGNAL_ORANGE", upright(sheet(rows, np.zeros((*rows.shape[:2], 2)) + 0.4)))

    # --- people ---
    def build_hills(self):
        """Grass banks full of spectators outside the bends that have no stand."""
        want = self.spec.get("hills", 0)
        if not want:
            return
        stands = unary_union([s["shape"] for s in self.stands]) if self.stands else Polygon()
        found = []
        for run in runs(np.abs(self.bend) > 1 / 260):
            if len(run) < 8:
                continue
            i = run[len(run) // 2]
            for side, worth in ((-np.sign(self.bend[i]), 1.0), (np.sign(self.bend[i]), 0.6)):
                found += [(worth * (1 - abs(shift) / 300), i * STEP + shift, side) for shift in (-60, -30, 0, 30, 60)]
        for m in np.arange(0, self.length, 90):
            found += [(0.2, m, side) for side in (-1, 1)]
        chosen, deep = [], 17.0
        for _, metre, side in sorted(found, key=lambda q: -q[0]):
            if len(chosen) == want:
                break
            if any(abs((metre - o + self.length / 2) % self.length - self.length / 2) < 210 for o, _ in chosen):
                continue
            stops, line = np.arange(metre - 44, metre + 45, 8.0), []
            for x in stops:
                near, far = self.behind(x, side, 11.0, 2.0), self.behind(x, side, 11.0 + deep, 2.0)
                if near is None or far is None or stands.distance(Point(near)) < 26 or self.near_tree.query(far)[0] < 14 or abs(self.land.height([far])[0] - self.land.height([near])[0]) > 5:
                    line = [] if len(line) < 7 else line
                    if len(line) >= 7:
                        break
                    continue
                line.append((near, self.right[self.at(x)] * side / np.hypot(*self.right[self.at(x)])))
            if len(line) < 7:
                continue
            at, out = (np.array(v) for v in zip(*line))
            at = gaussian_filter1d(at, 1.0, axis=0, mode="nearest")
            if LineString(at).distance(self.road) < 7:
                continue
            ease = np.minimum(1, np.minimum(np.arange(len(at)), np.arange(len(at))[::-1]) / 2)
            high = self.rng.uniform(3.4, 4.6)
            rise = lambda d: high * np.interp(d, (0, 2.5, 11.5, 13.5, deep), (0, 0.18, 1.0, 1.0, 0))
            rows = np.stack([np.c_[(at + out * d)[:, 0], self.land.height(at + out * d) - 0.25 + rise(d) * ease, (at + out * d)[:, 1]] for d in (0, 2.5, 5.5, 8.5, 11.5, 13.5, deep)], 1)
            self.add("GRASS_A", upright(sheet(rows, rows[..., [0, 2]] * 0.21)))
            for k, d in enumerate((3.2, 4.8, 6.4, 8.0, 9.6, 11.4)):
                inner = slice(1, -1)
                q = (at + out * d)[inner]
                y = self.land.height(q) - 0.25 + rise(d) * ease[inner]
                self.add("PEOPLE", vn.row_of_people(q, y, int(self.rng.integers(4)), self.rng.random()))
            for t in range(0, len(at), 2):
                self.spots += [(at[t] + out[t] * d, 8) for d in (4, 12)]
            chosen.append((metre, side))
        print("  hills with people at", [int(m) for m, _ in chosen])

    def build_photographers(self):
        """Two or three people with cameras behind the barrier at every bend."""
        for run in runs(np.abs(self.bend) > 1 / 150):
            if len(run) < 6:
                continue
            for i, side in ((run[0], -np.sign(self.bend[run[0]])), (run[-1], np.sign(self.bend[run[-1]]))):
                p = self.behind(i * STEP, side, 1.5, 0.8)
                if p is None:
                    continue
                along = self.ahead[i] * self.rng.uniform(0.8, 1.7)
                points = np.array([p - along, p + along])
                self.add("PEOPLE", vn.row_of_people(points, self.surface(points), int(self.rng.integers(4)), self.rng.random()))
                self.spots.append((p, 2.5))

    # --- the town around ---
    def add_groves(self):
        """Small woods where the map knows of none."""
        want = self.spec.get("groves")
        if not want:
            return
        rng = np.random.default_rng(self.spec["seed"] + 900)
        count, low, high = want
        shut = unary_union([LineString(self.path).buffer(self.half + 26), LineString(self.map["pit"]).buffer(120)] + [Polygon(b[3][0]).buffer(7) for b in self.map["buildings"]] + [Polygon(r[0]).buffer(4) for r in self.map["parking"]] + [Polygon(w[1][0]).buffer(6) for w in self.map["water"] if len(w[1][0]) > 3]
                          + [LineString(line).buffer(6) for kind, name, line in self.map["roads"] if kind == "road" and name in ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service")] + [self.loop_area.buffer(7)])
        centre, radius, made = self.land.centre, self.land.radius - 60, 0
        for _ in range(count * 30):
            if made == count:
                break
            p = rng.uniform(-radius, radius, 2)
            if np.hypot(*p) > radius:
                continue
            p = p + centre
            turn = np.linspace(0, 2 * np.pi, 15)[:-1]
            size = rng.uniform(low, high) * (1 + 0.22 * np.sin(turn * 2 + rng.uniform(0, 6)) + rng.uniform(-0.12, 0.12, 14))
            for g in lines_of(Polygon(p + np.c_[np.cos(turn), np.sin(turn)] * size[:, None]).difference(shut)):
                if g.area > low * low * 1.4:
                    self.map["land"].append(["wood", [np.array(g.exterior.simplify(1.5).coords).tolist()]])
                    made += 1
        print(f"  {made} groves")

    def build_streets(self):
        """Trees and lamps along the streets near the lap."""
        plan = self.spec.get("avenues")
        if not plan:
            return
        kind, gap, most = plan["kind"], plan.get("gap", 15), plan.get("count", 500)
        off = unary_union([self.planted, self.free.buffer(7), self.streets, self.dirt, self.garages.buffer(10), self.paddock] + [s["shape"].buffer(3) for s in self.stands] + self.built + [p.buffer(2) for p, _ in self.ponds] + [self.views] + [shapely.affinity.translate(s["shape"], *(s["look"] * t)).buffer(2) for s in self.stands for t in (9, 18, 27, 36, 45)] + ([self.woods] if not self.woods.is_empty else []))
        shapely.prepare(off)
        busy = cKDTree(np.array([o for o, _ in self.spots])) if self.spots else None
        spots, lamps = [], []
        for subtype, name, line in self.map["roads"]:
            half = {"motorway": 7, "trunk": 6.5, "primary": 5.5, "secondary": 5, "tertiary": 4.6, "unclassified": 4, "residential": 4, "service": 3.7}.get(name)
            if subtype != "road" or not half:
                continue
            road = LineString(line)
            for side in (-1, 1):
                for d in np.arange(gap * (0.5 if side > 0 else 1.0), road.length, gap):
                    a, b = (np.array(road.interpolate(d + t).coords[0]) for t in (-0.5, 0.5))
                    way = b - a
                    if np.hypot(*way) < 0.3:
                        continue
                    out = np.array([-way[1], way[0]]) / np.hypot(*way) * side
                    p = (a + b) / 2 + out * (half + 1.6)
                    if off.contains(Point(p)) or busy is not None and busy.query(p)[0] < 4.5:
                        continue
                    (lamps if side > 0 and round(d / gap) % 3 == 0 and name != "service" else spots).append((self.near_tree.query(p)[0], *p, np.arctan2(*-out)))
        kept, grid = [], set()
        for away, x, z, yaw in sorted(spots):
            cell = (int(x // 7), int(z // 7))
            if cell in grid:
                continue
            grid.add(cell)
            kept.append((away, x, z))
            if len(kept) == most:
                break
        palms = [sc.palm(self.rng, self.rng.uniform(6.5, 10.0), 1.0, 9, 2) for _ in range(6)] if kind == "PALM" else None
        if kept:
            for (away, x, z), y in zip(kept, self.surface(np.array([k[1:] for k in kept])) - 0.15):
                self.drop(palms[self.rng.integers(6)] if palms else self.broadleaf(kind, away < 40), x, z, self.rng.uniform(0, 6.28), y)
        for away, x, z, yaw in sorted(lamps)[: most // 4]:
            self.drop(street_lamp(), x, z, yaw)
        print(f"  {len(kept)} street trees, {min(len(lamps), most // 4)} street lamps")


def _open_runs(mask):
    cut = np.flatnonzero(np.diff(mask.astype(int))) + 1
    return [run for run in np.split(np.arange(len(mask)), cut) if len(run) and mask[run[0]]]
