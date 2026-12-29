"""What stands and lies beside a modern circuit: bridges over the road, foam blocks, distance boards, signs of the DRS zones, pictures painted on the ground.

Local frame of everything that spans the road: x along the lap, y up, z across it to the right, zero at the middle of the road.
"""
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import scenery as sc
import venue as vn
from build_circuits import sheet, upright
from build_rowan_park import merge

NUMBERS = ("200", "150", "100", "50", "DRS", "DETECTION")
FULL = [[0, 1], [1, 1], [1, 0], [0, 0]]


def fit(wide, high):
    """The shape, number and height of boards that fill a panel best."""
    best = max(((n * a * min(high, wide / (n * a)) ** 2 + (0.02 * wide * high if a == 8 else 0), a, n) for a in (8, 4) for n in range(1, 9)))
    return f"{best[1]}:1", best[2], min(high, wide / (best[1] * best[2]))


def faces():
    """Distance boards and signs, one below the other: black on white, the two signs green."""
    image = Image.new("RGB", (512, 1536), (238, 239, 236))
    pen = ImageDraw.Draw(image)
    for k, text in enumerate(NUMBERS):
        y, sign = k * 256, k > 3
        paint = (12, 116, 60) if sign else (16, 17, 20)
        pen.rectangle([8, y + 8, 503, y + 247], outline=paint, width=10)
        if text == "DETECTION":
            pen.text((256, y + 92), "DRS", fill=paint, font=vn.font(120), anchor="mm")
            pen.text((256, y + 192), text, fill=paint, font=vn.font(64), anchor="mm")
        else:
            pen.text((256, y + 128), text, fill=paint, font=vn.font(210), anchor="mm")
    return image


def cladding():
    """White metal panels with fine seams."""
    image = Image.new("RGB", (256, 256), (216, 218, 220))
    pen = ImageDraw.Draw(image)
    for v in (0, 128):
        pen.line([v, 0, v, 255], fill=(150, 154, 160), width=2)
        pen.line([0, v, 255, v], fill=(150, 154, 160), width=2)
    return image


def images():
    return {"MARKER_FACE": (faces(), None, 0.8, 300), "FOAM": (sc.shade(Image.new("RGB", (64, 64), (226, 227, 224)), 41, 0.03), None, 0.9, 200),
            "CLADDING": (cladding(), None, 0.5, 900)}


def rim(pairs, half, name, out):
    """A shape between two rows of points (z, y), given thickness along x."""
    pairs = np.array(pairs, float)
    for x in (-half, half):
        cells = [[[x, q[1], q[0]] for q in (a[1], b[1], b[0], a[0])] for a, b in zip(pairs, pairs[1:])]
        for c, (a, b) in zip(cells, zip(pairs, pairs[1:])):
            out.setdefault(name, []).append(faced([c], [[[q[0] / 4, -q[1] / 4] for q in (a[1], b[1], b[0], a[0])]], [np.sign(x), 0, 0]))
    middle = pairs.mean(1)
    for row in (0, 1):
        line = pairs[:, row]
        for a, b, m in zip(line, line[1:], (middle[1:] + middle[:-1]) / 2):
            away = (a + b) / 2 - m
            cells = [[[-half, a[1], a[0]], [half, a[1], a[0]], [half, b[1], b[0]], [-half, b[1], b[0]]]]
            long = np.hypot(*(b - a))
            out[name].append(faced(cells, [[[0, 0], [half / 2, 0], [half / 2, long / 4], [0, long / 4]]], [0, away[1], away[0]]))
    ends = [pairs[0]] + [pairs[-1]]
    for k, (a, b) in enumerate(ends):
        toward = middle[0] - middle[1] if k == 0 else middle[-1] - middle[-2]
        out[name].append(faced([[[-half, a[1], a[0]], [half, a[1], a[0]], [half, b[1], b[0]], [-half, b[1], b[0]]]], [[[0, 0], [1, 0], [1, 1], [0, 1]]], [0, toward[1], toward[0]]))


def faced(cells, uv, way):
    """Quads turned so that they are seen from the side `way` points to."""
    cells, uv, way = np.asarray(cells, float), np.asarray(uv, float), np.asarray(way, float)
    normal = np.cross(cells[:, 1] - cells[:, 0], cells[:, 3] - cells[:, 0])
    back = normal @ way < 0
    cells[back], uv[back] = cells[back][:, ::-1], uv[back][:, ::-1]
    return sc.quads(cells, uv)


def panel(left, right, low, high, legs, feet):
    """A row of boards on a steel frame, on one or two lattice legs."""
    out = {"STAND_FASCIA": [sc.block([-0.55, low - 0.06, left], [0.55, high + 0.06, right], bottom=True)], "STAND_STEEL": [], "TRUSS": [], "STAND_CONCRETE": []}
    for x in (-0.62, 0.62):
        for y in (low - 0.1, high + 0.1):
            out["STAND_STEEL"].append(sc.block([x - 0.06, y - 0.06, left - 0.1], [x + 0.06, y + 0.06, right + 0.1], bottom=True))
    for z, foot, stands in zip((left - 0.55, right + 0.55), feet, legs):
        if not stands:
            continue
        for x in (-0.5, 0.5):
            out["TRUSS"].append(vn.truss([x, foot - 0.8, z], [x, high + 0.1, z], 0.8))
        for y in np.linspace(foot + 0.4, high, 6):
            out["STAND_STEEL"].append(sc.block([-0.6, y - 0.05, z - 0.05], [0.6, y + 0.05, z + 0.05], bottom=True))
        out["STAND_CONCRETE"].append(sc.block([-1.3, foot - 1.5, z - 0.8], [1.3, foot + 0.35, z + 0.8]))
    return out


def shell(left, right, low, high, legs, feet, deep, leg=3.8):
    """A clad beam with rounded shoulders on one or two broad legs."""
    top, out = high + 0.45, {}
    low = low - 0.35
    def shoulder(edge, s, foot):          # from the beam down to the ground; s: +1 on the right
        return [((edge - s * 6.2, top), (edge - s * 6.2, low)), ((edge - s * 2.4, top), (edge - s * (leg + 1.2), low - 0.25)), ((edge - s * 1.1, top - 0.35), (edge - s * (leg + 0.5), low - 0.8)),
                ((edge - s * 0.3, top - 1.1), (edge - s * (leg + 0.15), low - 1.6)), ((edge, top - 2.2), (edge - s * leg, low - 2.6)), ((edge, foot - 1.0), (edge - s * leg * 0.94, foot - 1.0))]
    tip = lambda edge, s: [((edge - s * 1.4, top), (edge - s * 1.4, low)), ((edge - s * 0.3, top), (edge - s * 0.8, low + 0.15)), ((edge, top - 0.3), (edge, low + 0.8))]
    pairs = (shoulder(left, -1, feet[0]) if legs[0] else tip(left, -1))[::-1] + (shoulder(right, 1, feet[1]) if legs[1] else tip(right, 1))
    rim(pairs, deep / 2, "CLADDING", out)
    return out


def deck(left, right, low, high, feet, deep):
    """A footbridge: a clad beam that carries the boards, higher towards its ends, dark glass above and a solid house at each end."""
    z = np.linspace(left, right, 15)
    crown = high + 0.35 + 1.1 * np.abs((z - (left + right) / 2) / ((right - left) / 2)) ** 3
    out = {}
    rim([((a, c), (a, low)) for a, c in zip(z, crown)], deep / 2, "CLADDING", out)
    for x in (-deep / 2 + 0.25, deep / 2 - 0.25):
        cells = [[[x, c, a], [x, d, b], [x, high + 2.5, b], [x, high + 2.5, a]] for a, b, c, d in zip(z, z[1:], crown, crown[1:])]
        for c in cells:
            out.setdefault("GLASS_CURTAIN", []).append(faced([c], [[[p[2] / 6, -p[1] / 6] for p in c]], [np.sign(x), 0, 0]))
        out.setdefault("WHITE_STEEL", []).append(vn.beam([x, high + 2.5, left], [x, high + 2.5, right], 0.16, sides=4))
    for edge, s, foot in ((left, 1, feet[0]), (right, -1, feet[1])):
        a, b = sorted((edge, edge + s * 4.2))
        out["CLADDING"].append(sc.block([-deep / 2 + 0.1, foot - 1.0, a], [deep / 2 - 0.1, low + 0.2, b]))
    return out


def bow(left, right, low, high, feet, inner):
    """White tubes: a straight panel under a bow, on splayed lattice towers."""
    a, b = inner
    out = {"WHITE_STEEL": [], "CLADDING": [sc.block([-0.35, low, a], [0.35, high, b], bottom=True)]}
    add = lambda p, q, w, n=5: out["WHITE_STEEL"].append(vn.beam(p, q, w, sides=n))
    z = np.linspace(a, b, 13)
    crown = high + 0.25 + 1.0 * (1 - ((z - (a + b) / 2) / ((b - a) / 2)) ** 2)
    for x in (-1.25, 1.25):
        for i in range(12):
            add([x, crown[i], z[i]], [x, crown[i + 1], z[i + 1]], 0.2)
            add([x, low - 0.75, z[i]], [x, low - 0.75, z[i + 1]], 0.14)
            add([x, low - 0.75, z[i]] if i % 2 else [x, low + 0.05, z[i]], [x, low + 0.05, z[i + 1]] if i % 2 else [x, low - 0.75, z[i + 1]], 0.08, 3)
            add([x, high, z[i]], [x, crown[i], z[i]], 0.08, 3)
    for i in range(0, 13, 2):
        add([-1.25, low - 0.75, z[i]], [1.25, low - 0.75, z[i]], 0.1, 3)
        add([-1.25, crown[i], z[i]], [1.25, crown[i], z[i]], 0.1, 3)
    for s, edge, end, foot in ((-1, a, left, feet[0]), (1, b, right, feet[1])):
        for x in (-1.25, 1.25):
            stout = x * 1.7
            inner_ = np.array([[x, high + 0.2, edge], [stout, foot - 0.8, edge + (end - edge) * 0.42]])
            outer = np.array([[x, high - 0.5, edge + (end - edge) * 0.72], [stout, foot - 0.8, end]])
            add(*inner_, 0.2)
            add(*outer, 0.2)
            add([x, low - 0.75, edge], inner_[0] + (inner_[1] - inner_[0]) * 0.32, 0.14)
            add(inner_[0], outer[0], 0.16)
            for k in range(5):
                p, q = (inner_[0] + (inner_[1] - inner_[0]) * t for t in (k / 5, (k + 1) / 5))
                r, t_ = (outer[0] + (outer[1] - outer[0]) * t for t in (k / 5, (k + 1) / 5))
                add(p, t_, 0.09, 3)
                add(r, p, 0.09, 3)
        for t in (0.25, 0.6):
            for row in ((edge, edge + (end - edge) * 0.42), (edge + (end - edge) * 0.72, end)):
                y, w = high + (foot - high) * t, 1.25 * (1 + 0.7 * t)
                add([-w, y, row[0] + (row[1] - row[0]) * t], [w, y, row[0] + (row[1] - row[0]) * t], 0.09, 3)
    return out


class Trackside:
    """The part of a circuit that sells and signs."""

    def spot(self, metre, across):
        """A point beside the lap at an exact metre."""
        at = np.asarray(metre, float) / 4.0
        n, i = len(self.path), np.floor(at).astype(int)
        t = (at - i)[..., None]
        middle = self.path[i % n] * (1 - t) + self.path[(i + 1) % n] * t
        way = self.unit[i % n] * (1 - t) + self.unit[(i + 1) % n] * t
        return middle + way / np.linalg.norm(way, axis=-1, keepdims=True) * np.asarray(across, float)[..., None]

    def rim_at(self, i, side):
        """From the middle of the road to its white line."""
        return self.half * float(self.wide[i])

    def banner_gantry(self, b):
        i, (left, right) = self.at(b["at"]), b["ends"]
        y, (low, high) = float(self.heights[i]), b["panel"]
        if low < 4.75:          # nothing hangs lower above the road
            low, high = 4.75, high + 4.75 - low
        yaw, legs = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0]), b.get("legs", (1, 1))
        place = (*self.path[i], yaw, y)
        style, deep = b.get("style", "panel"), b.get("deep", 1.1)
        feet = [float(self.surface([self.path[i] + self.unit[i] * z])[0]) - y for z in (left, right)]
        for z, stands in zip((left, right), legs):
            if stands and self.road.distance(Point(self.path[i] + self.unit[i] * z)) < 1.0:
                print("  a leg on the road at", b["at"], z)
        a, c = b.get("board", (left, right))
        if style == "shell":
            self.drop(shell(left, right, low, high, legs, feet, deep), *place)
            out = deep / 2 + 0.03
        elif style == "deck":
            self.drop(deck(left, right, low, high, feet, deep), *place)
            out = deep / 2 + 0.05
        elif style == "bow":
            self.drop(bow(left, right, low, high, feet, (a, c)), *place)
            out = 0.38
        else:
            self.drop(panel(a, c, low, high, legs, feet), *place)
            out = 0.58
        if style == "shell":          # a dark band behind the boards
            self.drop({"DARK_STEEL": [sc.block([-out + 0.005, low, a], [out - 0.005, high, c], bottom=True)]}, *place)
            out += 0.02
        shape, count, size = fit(c - a - 0.1, high - low - 0.08)
        wide, middle, nodes = size * int(shape[0]), (low + high) / 2, []
        for x, turn in ((-out, 1), (out, -1)):
            cells = []
            for k in range(count):
                z = (a + c) / 2 + (k - (count - 1) / 2) * wide
                cells.append([[x, middle - size / 2, z - turn * wide / 2], [x, middle - size / 2, z + turn * wide / 2], [x, middle + size / 2, z + turn * wide / 2], [x, middle + size / 2, z - turn * wide / 2]])
            nodes.append(sc.moved(sc.quads(cells, [FULL] * count), place[0], y, place[1], yaw))
        self.slot(b["slot"], b.get("shape", shape), b["place"], nodes)
        if b.get("start"):
            lights, lamps = vn.start_lights()
            shift = b.get("lights", 0.0)
            hang = low - (2.25 if style == "bow" else 1.85)
            p = self.path[i] + self.unit[i] * shift - self.ahead[i] / np.hypot(*self.ahead[i]) * 0.9
            self.lamps = {"red": [], "green": [], "yellow": [], "pit_exit": []} if not hasattr(self, "lamps") else self.lamps
            self.signal(lights, lamps, *p, yaw - np.pi / 2, y + hang)
            self.drop({"DARK_STEEL": [sc.block([-0.98, hang + 1.42, shift + t - 0.05], [-0.86, low + 0.1, shift + t + 0.05]) for t in (-1.6, 1.6)] + [sc.block([-1.0, hang + 1.42, shift - 1.9], [-0.84, hang + 1.52, shift + 1.9], bottom=True)]}, *place)

    def banner_sign(self, b):
        """Small arms beside the road that hold one board above the barrier. places: (metre, near end, far end, foot of the board)."""
        nodes = []
        for m, near, far, low in b["places"]:
            i = self.at(m)
            s, y = np.sign(far), float(self.heights[i])
            if abs(near) < self.rim_at(i, s) + 0.5:          # not above the road itself
                far, near = far + s * (self.rim_at(i, s) + 0.5) - near, s * (self.rim_at(i, s) + 0.5)
            yaw = np.arctan2(-self.ahead[i, 1], self.ahead[i, 0])
            while self.free.contains(Point(self.path[i] + self.unit[i] * (far - s * 0.5))) and abs(far) < 30:          # the leg stands behind the barrier
                near, far = near + s * 0.5, far + s * 0.5
            foot = float(self.surface([self.path[i] + self.unit[i] * far])[0]) - y
            low = max(low, foot + 2.2)
            place, out = (*self.path[i], yaw, y), {}
            pairs = [((near, low + 1.25), (near, low - 0.1)), ((far - s * 1.2, low + 1.25), (far - s * 1.2, low - 0.1)), ((far - s * 0.3, low + 1.1), (far - s * 0.95, low - 0.35)), ((far, low + 0.7), (far - s * 0.9, low - 0.8)), ((far, foot - 0.8), (far - s * 0.9, foot - 0.8))]
            rim(pairs, 0.4, "CLADDING", out)
            self.drop(out, *place)
            a, c = sorted((near + s * 0.1, far - s * 0.95))
            size = min(1.12, (c - a) / 4)
            for x, turn in ((-0.42, 1), (0.42, -1)):
                z, w = (a + c) / 2, size * 2
                nodes.append(sc.moved(sc.quads([[[x, low + 0.03, z - turn * w], [x, low + 0.03, z + turn * w], [x, low + 0.03 + size, z + turn * w], [x, low + 0.03 + size, z - turn * w]]], [FULL]), place[0], y, place[1], yaw))
        self.slot(b["slot"], "4:1", b["place"], [merge(nodes)])

    def in_sight(self, metre, across):
        """No barrier between the road and this place."""
        return self.free.covers(LineString([self.path[self.at(metre)], self.spot(metre, across)]))

    def banner_blocks(self, b):
        """Light foam blocks with a picture that face the cars. places: (metre, distance from the middle of the road)."""
        nodes, free, taken = [], self.free.buffer(-0.3), list(getattr(self, "taken_ground", []))
        for m, d in b["places"]:
            s, spot = np.sign(d), None
            for by, more in sorted(((by, more) for by in range(-60, 61, 6) for more in (0, 1.5, 3, 5, 8)), key=lambda t: abs(t[0]) + 6 * t[1]):          # the nearest free place
                i = self.at(m + by)
                p = self.spot(m + by, s * (max(abs(d), self.rim_at(i, s) + 4.3) + more))
                if (self.free.covers(LineString([self.path[i], p])) and all(free.contains(Point(p + self.unit[i] * t)) for t in (-2.2, 2.2)) and self.pit.distance(Point(p)) > 2.6
                        and not any(q.distance(Point(p)) < 2.5 for q in taken)):
                    spot = p
                    break
            if spot is None:
                print("  no room for a foam block at", m, round(float(d), 1))
                continue
            taken.append(Point(p).buffer(6))
            look = np.arctan2(*(-self.ahead[i] - self.unit[i] * s * 0.12 * np.hypot(*self.ahead[i])))
            y = float(np.min(self.surface([p + self.unit[i] * t for t in (-2, 0, 2)])))
            self.drop({"FOAM": [sc.block([-2.2, -0.2, -0.55], [2.2, 1.2, 0.0])]}, *p, look, y)
            nodes.append(sc.moved(sc.quads([[[-2.16, 0.07, 0.012], [2.16, 0.07, 0.012], [2.16, 1.15, 0.012], [-2.16, 1.15, 0.012]]], [FULL]), p[0], y, p[1], look))
        if nodes:
            self.slot(b["slot"], "4:1", b["place"], [merge(nodes)])

    def foam_sign(self, metre, across, number, nodes=None, wide=1.5):
        """A foam board on the ground: the number above, a small picture below."""
        i, s = self.at(metre), np.sign(across)
        across = s * max(abs(across), self.rim_at(i, s) + 0.45 + wide / 2)
        p = self.spot(metre, across)
        look, y = np.arctan2(*-self.ahead[i]), float(self.surface([p])[0])
        w, part = wide / 2, 0.0 if nodes is None else wide / 4
        k = NUMBERS.index(str(number))
        v = [(k + 0.995) / 6, (k + 0.005) / 6]
        high = part + wide / 2 + 0.06
        self.drop({"FOAM": [sc.block([-w, -0.25, -0.28], [w, high + 0.1, 0.0])],
                   "MARKER_FACE": [sc.quads([[[-w + 0.02, high + 0.08 - wide / 2, 0.012], [w - 0.02, high + 0.08 - wide / 2, 0.012], [w - 0.02, high + 0.08, 0.012], [-w + 0.02, high + 0.08, 0.012]]], [[[0, v[0]], [1, v[0]], [1, v[1]], [0, v[1]]]])]}, *p, look, y)
        if nodes is not None:
            nodes.append(sc.moved(sc.quads([[[-w + 0.04, 0.09, 0.012], [w - 0.04, 0.09, 0.012], [w - 0.04, 0.07 + part, 0.012], [-w + 0.04, 0.07 + part, 0.012]]], [FULL]), p[0], y, p[1], look))

    def banner_markers(self, b):
        """Distance boards before the corners, each with a picture below the number. places: (metre, number, distances)."""
        nodes = []
        for m, number, across, *wide in b["places"]:
            for d in across:
                self.foam_sign(m, d, number, nodes, *wide)
        self.slot(b["slot"], "4:1", b["place"], [merge(nodes)])

    def build_drs(self):
        """The zones for the movable wing: a sign on both sides and a thin line over the road."""
        zones = self.spec.get("drs_zones", {})
        for name, word in (("start", "DRS"), ("detection", "DETECTION")):
            for m in zones.get(name, []):
                i = self.at(m)
                for s in (-1, 1):
                    self.foam_sign(m, s * (self.rim_at(i, s) + 1.6), word)
                d = np.linspace(-self.half + 0.25, self.half - 0.25, 9)
                rows = self.offset(np.full(9, i), d, 0.024)
                way = np.r_[self.ahead[i][0], 0, self.ahead[i][1]] / np.hypot(*self.ahead[i]) * 0.1
                cells = np.stack([rows - way, rows + way], 1)
                self.add("WHITELINE_MARKINGS", upright(sheet(cells, np.stack(np.broadcast_arrays((d / 6)[:, None], np.array([0.2, 0.246])[None]), -1))))

    def banner_ground(self, b):
        """A picture painted on the ground, read from the road. patch: (metre, near edge, far edge, length), or range + side: the biggest place there."""
        hard = unary_union([self.tarmac, *self.coats.values()]) if getattr(self, "coats", None) else self.tarmac
        ground = self.free.buffer(-0.5).difference(unary_union([self.road.buffer(0.6), self.pit.buffer(1.0), self.gravel.buffer(0.3), *getattr(self, "taken_ground", [])]))
        def shape_of(m, near, far, long):
            t = np.linspace(-long / 2, long / 2, 9)
            return Polygon(np.vstack([self.spot(m + t, np.full(9, near)), self.spot(m + t, np.full(9, far))[::-1]])).buffer(0)
        if "patch" in b:
            m, near, far, long = b["patch"]
            shape, count, size = fit(long, abs(far - near))
            middle, s = (near + far) / 2, np.sign(near + far)
            near, far, long = middle - s * size / 2, middle + s * size / 2, size * int(shape[0])
        else:
            (m0, m1), s, inside, found = b["range"], b["side"], ground.intersection(hard.buffer(0.3)), None
            ahead = b.get("look") == "car"          # read from the cars that come towards it: across the ground, and drawn out along it
            for long, shape in ((24, 2.4), (20, 2.4), (16, 2.4), (12, 2.4)) if ahead else ((44, 4), (36, 4), (28, 4), (44, 8), (22, 4), (32, 8), (16, 4), (22, 8), (12, 4)):
                for gap in np.arange(2.3, 24, 0.8):
                    for m in np.arange(m0, m1 + 1, 6.0):
                        rim_ = self.rim_at(self.at(m), s) + gap
                        near, far = s * rim_, s * (rim_ + long / shape)
                        if inside.contains(shape_of(m, near, far, long)) and self.in_sight(m, near):
                            found = (m, near, far, long, "4:1" if ahead else f"{shape}:1")
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                print("  no paved ground for", b["slot"])
                return
            m, near, far, long, shape = found
        outline = shape_of(m, near, far, long)
        self.taken_ground = getattr(self, "taken_ground", []) + [outline.buffer(0.5)]
        print("  ground", b["slot"], round(float(m)), f"{long:.0f} x {abs(far - near):.1f}", "free", round(outline.intersection(ground).area / outline.area, 2), "paved", round(outline.intersection(hard).area / outline.area, 2))
        t, d = np.linspace(0, 1, max(4, int(long / 1.3))), np.linspace(near, far, max(3, int(abs(far - near) / 1.3) + 1))
        p = self.spot((m - long / 2 + t * long)[:, None] + 0 * d[None], 0 * t[:, None] + d[None])
        flat = p.reshape(-1, 2)
        high = self.surface(flat).reshape(p.shape[:2]) + 0.045
        rows = np.concatenate([p[..., :1], high[..., None], p[..., 1:]], -1)
        u = 1 - t if s > 0 else t
        uv = np.stack(np.broadcast_arrays(u[:, None], np.linspace(1, 0, len(d))[None]), -1)
        if b.get("look") == "car":
            across = np.linspace(0, 1, len(d))
            uv = np.stack(np.broadcast_arrays((across if s > 0 else 1 - across)[None], 1 - t[:, None]), -1)
        self.slot(b["slot"], shape, b["place"], [upright(sheet(rows, uv))])
