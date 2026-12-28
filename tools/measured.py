"""What was measured on the real circuit: maps/<key>.measured.json.

Metres count along the lap as the map draws it (RealCircuit.drawn), distances
are metres from its middle, and sides are -1 for left and 1 for right.

edges     [[m, left, right], ...]                       the white lines, left negative
heights   [[m, y], ...]                                 along the middle of the road
cross     [[m, percent], ...]                           above zero when the right side is higher
terrain   [[x, z, y], ...]                              heights of the ground beside the road, same zero as heights
kerbs     [[m0, m1, side, width, kind], ...]            block or redwhite in the colours of the circuit, one of KERBS, flat for a painted strip
zones     [[kind, side, [[m, near, far], ...]], ...]    gravel, asphalt, grass, concrete, paint (lanes), green, teal, red, white,
                                                        yard (paved ground behind the barriers)
areas     [[kind, [[x, z], ...]], ...]                  the same kinds as whole outlines
barriers  [[side, kind, [[m, distance], ...]], ...]     armco, wall, tyres, tecpro
lines     [[kind, [[x, z], ...]], ...]                  barriers as outlines, where metres and distances fold over
stands    [[[[x, z], ...], kind, height], ...]          open or roof
patches   [[m0, m1, left, right, strength], ...]        newer asphalt on the road, 0 weak to 3 strong; left and right as in edges, null for the whole width
posts     [[x, z], ...]                                 marshal posts
"""
import json

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

PAINT = {"green": (34, 112, 88), "teal": (30, 120, 124), "red": (150, 44, 46), "white": (176, 176, 172)}          # painted asphalt


KERBS = {"tricolour": ((206, 206, 202), (28, 108, 62), (206, 206, 202), (176, 22, 26)), "blackwhite": ((36, 36, 38), (206, 206, 202)), "greenyellow": ((28, 108, 62), (214, 186, 52))}


class Measured:
    def __init__(self, file, path, step):
        self.data = json.loads(file.read_text())
        self.path, self.step, self.length = path, step, len(path) * step
        way = np.roll(path, -1, 0) - np.roll(path, 1, 0)
        way /= np.hypot(*way.T)[:, None]
        self.unit = np.c_[-way[:, 1], way[:, 0]]
        self.tree = cKDTree(path)

    def __contains__(self, name):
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

    def run(self, side, rows, near=None, step=2.0):
        """The ground between two lines beside the lap; rows are [m, near, far]."""
        rows = np.array(rows, float)
        m = np.unique(np.r_[rows[:, 0], np.arange(rows[0, 0], rows[-1, 0], step)])
        a, b = (self.place(m, side * np.abs(np.interp(m, rows[:, 0], rows[:, k]))) for k in (1, 2))
        quads = [Polygon([a[i], a[i + 1], b[i + 1], b[i]]) for i in range(len(m) - 1)]
        return unary_union([q if q.is_valid else q.convex_hull for q in quads if q.area > 0])

    def ground(self, kind):
        shapes = [Polygon(ring).buffer(0) for k, ring in self.data.get("areas", []) if k == kind]
        shapes += [self.run(side, rows) for k, side, rows in self.data.get("zones", []) if k == kind]
        return unary_union(shapes) if shapes else Polygon()

    def inside(self):
        """All ground between the barriers."""
        shape = unary_union([self.run(side, [[m, 0, d] for m, d in rows]) for side, _, rows in self.data["barriers"]])
        cuts = [LineString(p).buffer(0.05) for _, p in self.data.get("lines", [])]
        return shape.difference(unary_union(cuts)) if cuts else shape

    def barrier(self, points):
        """The kind of barrier at each point."""
        m, side = self.metres(points)
        kinds = np.full(len(points), "armco", dtype=object)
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
