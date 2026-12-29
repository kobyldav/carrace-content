"""What was measured on the real circuit: maps/<key>.measured.json.

Metres count along the lap as the map draws it (RealCircuit.drawn), distances
are metres from its middle, and sides are -1 for left and 1 for right.

edges     [[m, left, right], ...]                       the white lines, left negative
heights   [[m, y], ...]                                 along the middle of the road
cross     [[m, percent], ...]                           above zero when the right side is higher
terrain   [[x, z, y], ...]                              heights of the ground beside the road, same zero as heights
lane      [[x, z, y], ...]                              the pit lane, same zero as heights; then the main straight keeps its real shape and the pits get their own level
kerbs     [[m0, m1, side, width, kind], ...]            block or redwhite in the colours of the circuit, one of KERBS, flat for a painted strip;
                                                        a sixth entry gives its heights above the plane of the road at 0, 35, 70 and 100 % of its width
humps     [[m0, m1, side, distance, width], ...]        long yellow sausages behind the kerbs, distance from the white line
zones     [[kind, side, [[m, near, far], ...]], ...]    gravel, asphalt, grass, concrete, paint (lanes), green, teal, red, white, sky, blue, mint, coral, amber, turf, sand,
                                                        yard (paved ground behind the barriers)
areas     [[kind, [[x, z], ...], hole, ...], ...]       the same kinds as whole outlines
barriers  [[side, kind, [[m, distance], ...]], ...]     armco, wall, tyres, tecpro
lines     [[kind, [[x, z], ...]], ...]                  barriers as outlines, where metres and distances fold over
props     [[kind, x, z, degrees, length, width, height], ...]    cranes, camera towers, tents, lorries, see props.py
trees     [[kind, x, z, height, width], ...]    leaf, spruce, palm or bush
masts     [[x, z, height], ...]                         tall floodlight poles, in place of lamps at even distances
lawns     [[ring, hole, ...], ...]                      watered grass behind the barriers
stands    [[[[x, z], ...], kind, height], ...]          open, roof or tents
free      [ring, hole, ...]                             the ground between the barriers as one outline, in place of barriers and lines
fence     [[kind, [[x, z], ...]], ...]                  points along the barriers, with free
patches   [[m0, m1, left, right, strength], ...]        newer asphalt on the road, 0 weak to 3 strong; left and right as in edges, null for the whole width
posts     [[x, z], ...]                                 marshal posts
water     [[ring, hole, ...], ...]                      a harbour, in place of the water of the map there
piers     [ring, ...]   boats [[x, z, degrees, length], ...]
woods     {"reach": metres, "shapes": [rings, ...]}     tree cover within reach of the lap, in place of the woods on the map
"""
import json

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

PAINT = {"white": (176, 176, 172), "leaf": (34, 124, 64), "green": (34, 112, 88), "teal": (20, 96, 90), "red": (150, 44, 46),
         "sky": (64, 112, 158), "blue": (58, 88, 132), "mint": (58, 150, 136), "coral": (178, 78, 70), "amber": (186, 150, 78), "turf": (38, 60, 34), "sand": (184, 173, 143), "navy": (32, 42, 74), "rust": (122, 74, 62), "plum": (92, 26, 54), "orange": (176, 80, 56), "ink": (30, 30, 32)}          # painted asphalt; where two overlap, the first is seen


KERBS = {"tricolour": ((206, 206, 202), (28, 108, 62), (206, 206, 202), (176, 22, 26)), "blackwhite": ((36, 36, 38), (206, 206, 202)), "brazil": ((206, 162, 34), (200, 200, 196), (28, 118, 66)), "greenyellow": ((28, 108, 62), (214, 186, 52))}


class Measured:
    def __init__(self, file, path, step):
        self.data = json.loads(file.read_text())
        self.path, self.step, self.length = path, step, len(path) * step
        way = np.roll(path, -1, 0) - np.roll(path, 1, 0)
        way /= np.hypot(*way.T)[:, None]
        self.unit = np.c_[-way[:, 1], way[:, 0]]
        self.tree = cKDTree(path)

    def __contains__(self, name):
        if name == "barriers":          # as tables, as outlines or as the open ground itself
            return any(self.data.get(n) for n in ("barriers", "lines", "free"))
        return bool(self.data.get(name))

    def rows(self, name):
        return np.array(self.data[name], float)

    def along(self, name, metres):
        """The columns of a closed table at these metres."""
        table = self.rows(name)
        table = table[np.argsort(table[:, 0])]
        return np.stack([np.interp(metres, table[:, 0], table[:, k], period=self.length) for k in range(1, table.shape[1])], 1)

    def place(self, metres, distance):
        """Points beside the lap as the map draws it."""
        at = np.asarray(metres, float) / self.step
        low = np.floor(at).astype(int)
        part, n = (at - low)[:, None], len(self.path)
        point, unit = (a[low % n] * (1 - part) + a[(low + 1) % n] * part for a in (self.path, self.unit))
        return point + unit * np.reshape(distance, (-1, 1))

    def metres(self, points):
        """Where along that lap the points lie, and on which side."""
        near = self.tree.query(points)[1]
        off = points - self.path[near]
        along = (off * np.c_[self.unit[near][:, 1], -self.unit[near][:, 0]]).sum(1)
        return (near * self.step + along) % self.length, np.where((off * self.unit[near]).sum(1) < 0, -1, 1)

    def lap(self, path):
        """Metres of a whole lap's points in order. Where the lap crosses itself, the nearest point may be on the other road."""
        n, count = len(self.path), len(path)
        guess = np.round(np.arange(count) * n / count).astype(int)
        reach = np.arange(-15, 16)
        index = (guess[:, None] + reach) % n
        near = index[np.arange(count), np.hypot(*(self.path[index] - path[:, None]).transpose(2, 0, 1)).argmin(1)]
        off = path - self.path[near]
        along = (off * np.c_[self.unit[near][:, 1], -self.unit[near][:, 0]]).sum(1)
        return (near * self.step + along) % self.length

    def run(self, side, rows, near=None, step=2.0):
        """The ground between two lines beside the lap; rows are [m, near, far]."""
        rows = np.array(rows, float)
        m = np.unique(np.r_[rows[:, 0], np.arange(rows[0, 0], rows[-1, 0], step)])
        a, b = (self.place(m, side * np.abs(np.interp(m, rows[:, 0], rows[:, k]))) for k in (1, 2))
        quads = [Polygon([a[i], a[i + 1], b[i + 1], b[i]]) for i in range(len(m) - 1)]
        return unary_union([q if q.is_valid else q.convex_hull for q in quads if q.area > 0])

    def ground(self, kind):
        shapes = [Polygon(ring, holes).buffer(0) for k, ring, *holes in self.data.get("areas", []) if k == kind]
        shapes += [self.run(side, rows) for k, side, rows in self.data.get("zones", []) if k == kind]
        return unary_union(shapes) if shapes else Polygon()

    def before(self, line):
        """The ground between a barrier drawn as an outline and the nearest part of the road."""
        line = LineString(line)
        spots = np.array([line.interpolate(d).coords[0] for d in np.arange(0, line.length + 1, 2.0)] + [line.coords[-1]])
        road = self.path[self.tree.query(spots)[1]]
        quads = [Polygon([spots[i], spots[i + 1], road[i + 1], road[i]]) for i in range(len(spots) - 1)]
        return unary_union([q if q.is_valid else q.convex_hull for q in quads if q.area > 0])

    def joints(self, reach=60.0):
        """Straight lines over the openings between the end of one barrier and the start of the nearest other one on the same side of the road."""
        ends = []
        for i, (side, _, rows) in enumerate(self.data["barriers"]):
            rows = np.array(rows, float)
            ends += [(i, p) for p in self.place(rows[[0, -1], 0], rows[[0, -1], 1])]
        ends += [(len(ends) + k, np.array(p, float)) for k, (_, line) in enumerate(self.data.get("lines", [])) for p in (line[0], line[-1])]
        road = LineString(np.vstack([self.path, self.path[:1]]))
        out = []
        for i, (own, p) in enumerate(ends):
            away = sorted((np.hypot(*(p - q)), j) for j, (other, q) in enumerate(ends) if other != own)
            for size, j in away[:3]:
                step = LineString([p, ends[j][1]])
                if size < reach and not step.intersects(road):
                    if size > 0.3:
                        out.append([p.tolist(), ends[j][1].tolist()])
                    break
        return out

    def inside(self, verge=11.0):
        """All ground between the barriers."""
        if "free" in self:
            ring, *holes = self.data["free"]
            return Polygon(ring, holes).buffer(0)
        shape = [self.run(side, [[m, 0, d] for m, d in rows]) for side, _, rows in self.data["barriers"]]
        for where in (-1, 1):          # nothing measured: a usual verge that eases into its neighbours
            tables = sorted((t for side, _, t in self.data["barriers"] if side == where), key=lambda t: t[0][0])
            for a, b in zip(tables, tables[1:] + tables[:1]):
                (m0, d0), (m1, d1) = a[-1], b[0]
                m1 = m1 + (self.length if m1 < m0 - self.length / 2 else 0)
                if m1 - m0 > 1:
                    ease = min(25.0, (m1 - m0) / 3)
                    shape.append(self.run(where, [[m0, 0, abs(d0)], [m0 + ease, 0, min(abs(d0), verge)], [m1 - ease, 0, min(abs(d1), verge)], [m1, 0, abs(d1)]]))
        shape += [self.before(line) for line in [line for _, line in self.data.get("lines", [])] + self.joints()]
        shape += [self.ground(kind).buffer(1.0) for kind in ("gravel", "asphalt", "concrete", *PAINT)]
        return unary_union(shape)

    def cuts(self):
        """The barriers drawn as outlines: nothing beyond them belongs to the ground beside the road."""
        walls = unary_union([LineString(p) for _, p in self.data.get("lines", [])])
        return walls.intersection(self.inside().buffer(-1.8)) if "free" in self else walls          # of the open ground's own rim nothing is left over

    def barrier(self, points):
        """The kind of barrier at each point."""
        if "fence" in self:
            kinds, spots = zip(*[(kind, np.array(p, float)) for kind, p in self.data["fence"] if len(p)])
            far = np.stack([cKDTree(p).query(points)[0] for p in spots])
            return np.where(far.min(0) < 7, np.array(kinds, dtype=object)[far.argmin(0)], self.data.get("else", "armco"))
        m, side = self.metres(points)
        kinds = np.full(len(points), self.data.get("else", "armco"), dtype=object)
        for where, kind, rows in self.data["barriers"]:
            a, b = rows[0][0], rows[-1][0]
            kinds[(side == where) & ((m >= a) & (m < b) | (m + self.length >= a) & (m + self.length < b))] = kind
        for kind, line in self.data.get("lines", []):
            kinds[shapely.distance(LineString(line), shapely.points(points)) < 2.5] = kind
        return kinds


class Residual:
    """Even surface through scattered heights and how much it counts at each point: it fades out away from them."""

    def __init__(self, points, values, reach=70.0):
        self.tree, self.values, self.reach = cKDTree(points), values, reach

    def __call__(self, at):
        distance, near = self.tree.query(at, k=8)
        weight = 1 / (distance + 1.5) ** 2
        share = np.clip((self.reach - distance[:, 0]) / (self.reach * 0.6), 0, 1)
        return (weight * self.values[near]).sum(1) / weight.sum(1), share * share * (3 - 2 * share)
