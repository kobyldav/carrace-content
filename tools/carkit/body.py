"""Bodywork tools: skin from fields, panels cut out of it, gaps, inlets, lamps."""
import numpy as np

from .field import evaluate, mesh, outline, spline
from .part import border, join, mirrored, part, rim, select, shifted, split

SIDE, TOP, FRONT = (2, 1), (0, 2), (0, 1)


class Skin:
    """Right half of the bodywork as a set of named parts that are cut further and further."""

    def __init__(self, field, low, high, cell, material="BODYPAINT"):
        v, f = mesh(field, low, high, cell)
        self.field, self.cell = field, cell
        self.parts = {"paint": part(v, f, material, normal=_normals(field, v))}
        self.done = []

    def take(self, name, source, shape, axes, where=None, material=None, grow=0.0):
        """Cut the region inside a flat shape, seen along the third axis, out of `source`."""
        p = self.parts[source]
        v = p["vertices"]
        value = shape(v[:, axes[0]], v[:, axes[1]]) - grow
        return self.take_value(name, source, value, where, material)

    def take_value(self, name, source, value, where=None, material=None):
        p = self.parts[source]
        if where is not None:
            v = p["vertices"]
            # Keep away from places that only lie behind the shape.
            value = limited(value, where(v[:, :3], v[:, 3:6]))
        inside, outside = split(p, value)
        self.parts[source] = outside
        inside["material"] = inside["label"] = material or inside["material"]
        if name in self.parts:
            inside = join([self.parts[name], {**inside, "edge": inside["edge"]}])
            inside["edge"] = np.zeros(len(inside["vertices"]), bool)
        self.parts[name] = inside
        return inside

    def gap(self, source, shape, axes, width=0.004, depth=0.008, where=None, material="GAP"):
        """A joint between panels along an outline (or an open line)."""
        for name in [source] if isinstance(source, str) else source:
            p = self.parts[name]
            v = p["vertices"]
            d = shape(v[:, axes[0]], v[:, axes[1]])
            # Two cuts, one per side: exact however coarse the mesh is. The ends and the places left out are cut from the strip alone.
            inner, rest = split(p, d - width / 2)
            if not len(inner["faces"]):
                continue
            v = inner["vertices"]
            strip, other = split(inner, -shape(v[:, axes[0]], v[:, axes[1]]) - width / 2)
            pieces = [rest, other]
            v = strip["vertices"]
            keep = np.full(len(v), -.02)
            if hasattr(shape, "beyond"):
                keep = shape.beyond(v[:, axes[0]], v[:, axes[1]])
            if where is not None:
                keep = limited(keep, where(v[:, :3], v[:, 3:6]))
            strip, back = split(strip, keep)
            if not len(strip["faces"]):
                continue
            pieces.append(back)
            rest = sewn({**join(pieces), "edge": np.concatenate([q["edge"] for q in pieces])})
            wall = rim(rest, depth, material)
            self.parts[name] = rest
            self.done.append(shifted(strip, -depth, material))
            if wall is not None:
                self.done.append(wall)

    def sink(self, name, depth, material=None, wall=None, keep=True):
        """Push a cut-out region inwards, with walls."""
        p = self.parts.pop(name)
        w = rim({**p, "vertices": p["vertices"]}, depth, wall or p["material"])
        if w is not None:
            w["faces"] = w["faces"][:, ::-1]
            w["vertices"][:, 3:6] *= -1
            self.done.append(w)
        if keep:
            self.done.append(shifted(p, -depth, material))
        return p

    def drop(self, name):
        return self.parts.pop(name)

    def finish(self, mirror=True):
        if "paint" in self.parts and len(self.parts["paint"]["faces"]):
            # Nobody paints the underside.
            under, paint = split(self.parts["paint"], self.parts["paint"]["vertices"][:, 4] + .72)
            under["material"] = under["label"] = "TRIM"
            self.parts["paint"], self.parts["under"] = paint, under
        out = [p for p in list(self.parts.values()) + self.done if len(p["faces"])]
        return out + [mirrored(p) for p in out] if mirror else out


def sewn(p):
    """Pieces that meet along a cut share its corners again, so no wall grows where nothing was taken away."""
    _, first, index = np.unique(p["vertices"], axis=0, return_index=True, return_inverse=True)
    index = index.reshape(-1)
    return {**p, "vertices": p["vertices"][first], "faces": index[p["faces"]], "edge": np.bincount(index, p["edge"]) > 0}


def limited(value, allowed):
    """Keep a cut to a place: a mask, or a distance (negative inside) that gives a clean edge."""
    if allowed.dtype == bool:
        return np.where(allowed, value, np.maximum(value, 0.02))
    return np.maximum(value, allowed)


def glazing_front(back, low, steep=-.2):
    return lambda v, n: np.maximum.reduce([v[:, 2] - back, low - v[:, 1], (n[:, 2] - steep) * .12])


def glazing_side(x=.35, steep=.25):
    return lambda v, n: np.maximum(x - v[:, 0], (steep - n[:, 0]) * .12)


def _normals(field, v):
    from .field import gradient
    # A wide step evens out the small facets of the loft tables.
    return gradient(field, v, 0.005)


def right_side(x=0.3, steep=0.25):
    return lambda v, n: (v[:, 0] > x) & (n[:, 0] > steep)


def from_above(y=0.3, steep=0.3):
    return lambda v, n: (v[:, 1] > y) & (n[:, 1] > steep)


def from_front(steep=0.15):
    return lambda v, n: n[:, 2] < -steep


def from_behind(steep=0.15):
    return lambda v, n: n[:, 2] > steep


def onto(field, points, axis, start, span=1.0, steps=26):
    """Slide points along an axis (sign included, 0..2) until they touch the surface."""
    p = np.asarray(points, float).copy()
    k, sign = abs(axis) - 1, np.sign(axis)
    p[:, k] = start
    low, high = np.zeros(len(p)), np.full(len(p), float(span))
    grid = np.linspace(0, span, 60)
    found = np.zeros(len(p), bool)
    for a, b in zip(grid[:-1], grid[1:]):
        q = p.copy()
        q[:, k] = start + sign * b
        hit = (evaluate(field, q) < 0) & ~found
        low[hit], high[hit] = a, b
        found |= hit
    for _ in range(steps):
        mid = (low + high) / 2
        q = p.copy()
        q[:, k] = start + sign * mid
        inside = evaluate(field, q) < 0
        high = np.where(inside, mid, high)
        low = np.where(inside, low, mid)
    p[:, k] = start + sign * high
    return p, found


__all__ = ["limited", "glazing_front", "glazing_side", "FRONT", "SIDE", "TOP", "Skin", "border", "from_above", "from_behind", "from_front", "onto", "outline", "right_side", "select", "spline"]
