"""Bodywork as fields: negative inside, positive outside, in metres.

A field is any function f(p) for points p (n, 3). Axes: x right, y up from the
road, z backwards; the middle of the wheelbase is z = 0. Bodies are symmetric,
so fields see |x| when built with `mirror`.
"""
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

POOL = ThreadPoolExecutor(4)


def spline(points, soft=True):
    """Curve through (a, value) pairs, constant beyond its ends."""
    points = np.asarray(points, float)
    points = points[np.argsort(points[:, 0], kind="stable")]
    a, v = points[:, 0], points[:, 1:]
    kind = (lambda a, v: Akima1DInterpolator(a, v, method="makima")) if soft and len(a) > 2 else (lambda a, v: PchipInterpolator(a, v) if len(a) > 1 else None)
    fit = kind(a, v)
    grid = np.linspace(a[0], a[-1], 1600)
    table = fit(grid)
    if v.shape[1] == 1:
        table = table[:, 0]
        return lambda t: np.interp(t, grid, table)
    return lambda t: np.stack([np.interp(t, grid, table[:, i]) for i in range(v.shape[1])], -1)


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def union(*fields, k=0.0):
    def f(p):
        out = fields[0](p)
        for g in fields[1:]:
            out = smin(out, g(p), k)
        return out
    return f


def common(*fields, k=0.0):
    def f(p):
        out = fields[0](p)
        for g in fields[1:]:
            out = smax(out, g(p), k)
        return out
    return f


def cut(field, *tools, k=0.0):
    def f(p):
        out = field(p)
        for g in tools:
            out = smax(out, -g(p), k)
        return out
    return f


def offset(field, by):
    return lambda p: field(p) - by


def mirror(field):
    def f(p):
        q = p.copy()
        q[:, 0] = np.abs(q[:, 0])
        return field(q)
    return f


def moved(field, at=(0, 0, 0), turn=None):
    at = np.asarray(at, float)
    return (lambda p: field(p - at)) if turn is None else (lambda p: field((p - at) @ turn))


def rotation(x=0.0, y=0.0, z=0.0):
    """Turn in degrees, about x first, then y, then z."""
    a, b, c = np.radians([x, y, z])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def box(size, r=0.0):
    half = np.asarray(size, float) / 2 - r

    def f(p):
        q = np.abs(p) - half
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
    return f


def ellipsoid(radii):
    radii = np.asarray(radii, float)

    def f(p):
        k0 = np.linalg.norm(p / radii, axis=1)
        k1 = np.linalg.norm(p / radii ** 2, axis=1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    return f


def capsule(a, b, ra, rb=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rb = ra if rb is None else rb
    d = b - a

    def f(p):
        t = np.clip((p - a) @ d / (d @ d), 0, 1)
        return np.linalg.norm(p - a - t[:, None] * d, axis=1) - (ra + (rb - ra) * t)
    return f


def cylinder(centre, radius, half, axis=0, r=0.0):
    centre = np.asarray(centre, float)
    others = [i for i in range(3) if i != axis]

    def f(p):
        q = p - centre
        a = np.hypot(q[:, others[0]], q[:, others[1]]) - radius + r
        b = np.abs(q[:, axis]) - half + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    return f


@numba.njit(parallel=True, fastmath=True, cache=True)
def _outline(px, py, poly, open_end):
    """Signed distance to a closed polygon (or to an open line, negative on its right)."""
    out = np.empty(len(px))
    n = len(poly)
    for i in numba.prange(len(px)):
        x, y, best, inside, right = px[i], py[i], 1e18, False, False
        for j in range(n - 1 if open_end else n):
            ax, ay = poly[j, 0], poly[j, 1]
            bx, by = poly[(j + 1) % n, 0], poly[(j + 1) % n, 1]
            dx, dy = bx - ax, by - ay
            t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-18)
            t = min(1.0, max(0.0, t))
            ex, ey = x - ax - t * dx, y - ay - t * dy
            if ex * ex + ey * ey < best:
                best, right = ex * ex + ey * ey, dx * ey - dy * ex < 0
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                inside = not inside
        if open_end:
            inside = right
        out[i] = -np.sqrt(best) if inside else np.sqrt(best)
    return out


class _Line:
    """An open line: signed distance to it and its straight extensions, and how far beyond its ends a point lies."""

    def __init__(self, points):
        a, b = points[0] - points[1], points[-1] - points[-2]
        self.points = np.ascontiguousarray(np.vstack([points[0] + a / np.linalg.norm(a) * 5, points, points[-1] + b / np.linalg.norm(b) * 5]))
        self.ends = (points[0], a / np.linalg.norm(a)), (points[-1], b / np.linalg.norm(b))

    def __call__(self, a, b):
        return _outline(np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64), self.points, True)

    def beyond(self, a, b):
        out = np.full(len(a), -.02)
        for end, way in self.ends:
            u, v = a - end[0], b - end[1]
            along, off = u * way[0] + v * way[1], np.abs(v * way[0] - u * way[1])
            out = np.where(off < .03, np.maximum(out, np.clip(along, -.02, .02)), out)
        return out


def outline(points, r=0.0, soft=False, open_end=False, steps=12):
    """2D shape from corners: rounded by r, or a smooth curve through them."""
    points = np.asarray(points, float)
    if soft or (open_end and len(points) > 2):
        ring = points if open_end else np.vstack([points[-2:], points, points[:3]])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1) ** 0.5)]
        fit = Akima1DInterpolator(t, ring, method="makima")
        low, high = (0, len(ring) - 1) if open_end else (2, len(points) + 2)
        grid = np.concatenate([np.linspace(t[i], t[i + 1], steps, endpoint=False) for i in range(low, high)])
        if open_end:
            grid = np.r_[grid, t[-1]]
        points = fit(grid)
    elif r > 0:
        from shapely.geometry import Polygon
        # Inner and outer corners alike.
        points = np.asarray(Polygon(points).buffer(-r).buffer(2 * r).buffer(-r).exterior.coords)[:-1]
    if open_end:
        return _Line(points)
    points = np.ascontiguousarray(points)
    return lambda a, b: _outline(np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64), points, open_end)


def prism(shape, axes, low, high, r=0.0):
    """A 2D shape seen along the third axis, between low and high."""
    third = ({0, 1, 2} - set(axes)).pop()
    mid, half = (low + high) / 2, (high - low) / 2

    def f(p):
        a = shape(p[:, axes[0]], p[:, axes[1]]) + r
        b = np.abs(p[:, third] - mid) - half + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    return f


@numba.njit(parallel=True, fastmath=True, cache=True)
def _loft(p, z0, step, table):
    """Signed distance, in the plane of the section, to the section interpolated at each z."""
    n, m = table.shape[0], table.shape[1]
    out = np.empty(len(p))
    for i in numba.prange(len(p)):
        x, y = p[i, 0], p[i, 1]
        t = min(max((p[i, 2] - z0) / step, 0.0), n - 1.001)
        k = int(t)
        w = t - k
        a, b = table[k], table[k + 1]
        best, near, inside = 1e18, 1, False
        ax, ay = a[m - 1, 0] * (1 - w) + b[m - 1, 0] * w, a[m - 1, 1] * (1 - w) + b[m - 1, 1] * w
        for j in range(m):
            bx, by = a[j, 0] * (1 - w) + b[j, 0] * w, a[j, 1] * (1 - w) + b[j, 1] * w
            if 0 < j < m - 1:
                d = (x - bx) * (x - bx) + (y - by) * (y - by)
                if d < best:
                    best, near = d, j
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                inside = not inside
            ax, ay = bx, by
        # The points are dense: only the pieces beside the nearest one can be closer.
        for j in range(max(2, near - 1), min(m - 1, near + 3)):
            ax, ay = a[j - 1, 0] * (1 - w) + b[j - 1, 0] * w, a[j - 1, 1] * (1 - w) + b[j - 1, 1] * w
            bx, by = a[j, 0] * (1 - w) + b[j, 0] * w, a[j, 1] * (1 - w) + b[j, 1] * w
            dx, dy = bx - ax, by - ay
            s = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-18)
            s = min(1.0, max(0.0, s))
            ex, ey = x - ax - s * dx, y - ay - s * dy
            best = min(best, ex * ex + ey * ey)
        out[i] = -np.sqrt(best) if inside else np.sqrt(best)
    return out


def faired(rows, step, by):
    """Even out curves along the first axis: no waves shorter than about `by` metres."""
    from scipy.ndimage import gaussian_filter1d
    pad = int(np.ceil(4 * by / step))
    first = 2 * rows[:1] - rows[pad:0:-1]
    last = 2 * rows[-1:] - rows[-2:-pad - 2:-1]
    return gaussian_filter1d(np.concatenate([first, rows, last]), by / step, axis=0)[pad:-pad]


class Loft:
    """A long body from character lines.

    `lines` runs from the bottom centre round the flank to the top centre. Every
    line is a list of (z, x, y) and flows along the whole car. `tight` marks
    lines with a sharp edge (0 soft .. 1 hard); a list of (z, value) lets an edge
    fade in and out. `fair` evens the lines out along the car, in metres.
    """

    def __init__(self, lines, tight=None, per=18, step=0.004, bend=None, closed=True, fair=0.05):
        curves = [spline(line) for line in lines]
        low = min(min(q[0] for q in line) for line in lines)
        high = max(max(q[0] for q in line) for line in lines)
        z = np.arange(low, high + step, step)
        rows = np.stack([c(z) for c in curves], 1)                          # z, line, xy
        if fair:
            rows = faired(rows, step, fair)
        tight = [0] * len(lines) if tight is None else tight
        tight = np.stack([np.interp(z, *np.transpose(t)) if np.ndim(t) else np.full(len(z), float(t)) for t in tight], 1)
        self.table, self.z0, self.step, self.bend = _sections(rows, tight, per, closed), low, step, bend

    def __call__(self, p):
        if self.bend is not None:
            p = p.copy()
            p[:, 2] = self.bend(p)
        d = _loft(np.ascontiguousarray(p), self.z0, self.step, self.table)
        return np.maximum(d, np.maximum(self.z0 - p[:, 2], p[:, 2] - self.z0 - self.step * (len(self.table) - 1)))

    def at(self, z):
        """The section's points at one z."""
        t = np.clip((z - self.z0) / self.step, 0, len(self.table) - 1.001)
        k = int(t)
        return self.table[k] * (1 - t + k) + self.table[k + 1] * (t - k)


def _sections(rows, tight, per, closed):
    """Round the corner points of all sections: curves with even curvature, broken at the tight lines."""
    count, n = rows.shape[:2]
    # Mirror the ends so that the skin crosses the middle of the car at right angles.
    ring = np.concatenate([rows[:, 2:0:-1] * [-1, 1], rows, rows[:, -2:-4:-1] * [-1, 1]], 1)
    size = np.maximum(np.linalg.norm(np.diff(ring, axis=1), axis=2), 1e-4) ** .75          # between neighbours
    slope = np.diff(ring, axis=1) / size[..., None]
    # Tangents of a cubic spline with even curvature (solved for all sections at once).
    m = ring.shape[1]
    a, b = size[:, :-1], size[:, 1:]
    system = np.zeros((count, m, m))
    right = np.zeros((count, m, 2))
    k = np.arange(1, m - 1)
    system[:, k, k - 1], system[:, k, k], system[:, k, k + 1] = b, 2 * (a + b), a
    right[:, 1:-1] = 3 * (slope[:, :-1] * b[..., None] + slope[:, 1:] * a[..., None])
    system[:, 0, 0] = system[:, -1, -1] = 1
    right[:, 0], right[:, -1] = slope[:, 0], slope[:, -1]
    tangent = np.linalg.solve(system, right)[:, 2:-2]
    size, slope = size[:, 2:-2], slope[:, 2:-2]
    out = []
    u = np.linspace(0, 1, per, endpoint=False)[None, :, None]
    u2, u3 = u * u, u * u * u
    for j in range(n - 1):
        h, straight = size[:, j, None, None], slope[:, j][:, None]
        k0, k1 = tight[:, j, None, None], tight[:, j + 1, None, None]
        t0 = tangent[:, j][:, None] * (1 - k0) + straight * k0
        t1 = tangent[:, j + 1][:, None] * (1 - k1) + straight * k1
        p0, p1 = rows[:, j][:, None], rows[:, j + 1][:, None]
        out.append(p0 * (2 * u3 - 3 * u2 + 1) + t0 * h * (u3 - 2 * u2 + u) + p1 * (3 * u2 - 2 * u3) + t1 * h * (u3 - u2))
    out.append(rows[:, -1:])
    table = np.concatenate(out, 1)
    if closed:
        # Close along the middle, a little beyond it, so the middle itself is inside.
        first, last = table[:, :1] * [0, 1] - [0.4, 0], table[:, -1:] * [0, 1] - [0.4, 0]
        table = np.concatenate([first, table, last], 1)
    return np.ascontiguousarray(table)


def crest(line, axes, rise, below, above, allowed=None, fade=.12, sharp=.004):
    """How much a panel stands out along a sharp line drawn on it.

    The line is (a, b) points in the plane `axes`; the metal rises towards it over
    `below` on its right-hand side and falls away over `above` on its left-hand side
    (0 gives a step). It fades out over `fade` at the ends.
    """
    line = np.asarray(line, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    grid = np.linspace(0, t[-1], 240)
    path = np.ascontiguousarray(spline(np.column_stack([t, line]))(grid))
    if len(line) > 2:
        path = np.ascontiguousarray(faired(path, grid[1], min(.04, t[-1] / 10)))

    def f(p):
        a, b = np.ascontiguousarray(p[:, axes[0]]), np.ascontiguousarray(p[:, axes[1]])
        d, along = _beside(a, b, path)
        s = np.where(d < 0, -d / max(below, sharp), d / max(above, sharp))
        s = np.clip(1 - s, 0, 1)
        shape = s * s * (1.6 - .6 * s)
        end = np.clip(np.minimum(along, 1 - along) * t[-1] / fade, 0, 1)
        out = rise * shape * end * end * (3 - 2 * end)
        return out if allowed is None else out * allowed(p)
    return f


@numba.njit(parallel=True, fastmath=True, cache=True)
def _beside(a, b, line):
    """Signed distance to an open line (negative on its right) and the place along it, 0..1."""
    out, along = np.empty(len(a)), np.empty(len(a))
    n = len(line)
    for i in numba.prange(len(a)):
        best = 1e18
        for j in range(n - 1):
            dx, dy = line[j + 1, 0] - line[j, 0], line[j + 1, 1] - line[j, 1]
            t = ((a[i] - line[j, 0]) * dx + (b[i] - line[j, 1]) * dy) / (dx * dx + dy * dy + 1e-18)
            t = min(1.0, max(0.0, t))
            ex, ey = a[i] - line[j, 0] - t * dx, b[i] - line[j, 1] - t * dy
            d = ex * ex + ey * ey
            if d < best:
                best, along[i] = d, (j + t) / (n - 1)
                out[i] = 1.0 if dx * ey - dy * ex > 0 else -1.0
        out[i] *= np.sqrt(best)
    return out, along


def arch(z, y, radius, rise, spread, allowed=None, low=-9.0):
    """The metal swelling round a wheel opening: full at `radius`, gone `spread` further out."""
    def f(p):
        q = np.hypot(p[:, 2] - z, p[:, 1] - y)
        s = np.clip(1 - np.maximum(q - radius, 0) / spread, 0, 1)
        out = rise * s * s * (3 - 2 * s) * np.clip((p[:, 1] - low) / .1, 0, 1)
        return out if allowed is None else out * allowed(p)
    return f


def dressed(field, *marks):
    """A field with crests and arches standing out of it."""
    def f(p):
        d = field(p)
        for m in marks:
            d = d - m(p)
        return d
    return f


def height(surface, slope=0.0):
    """Everything below y = surface(x, z)."""
    scale = 1 / np.hypot(1, slope)
    return lambda p: (p[:, 1] - surface(p[:, 0], p[:, 2])) * scale


def face(surface, sign, slope=0.0):
    """Everything behind (sign -1: front face) or before (+1: tail) z = surface(x, y)."""
    scale = 1 / np.hypot(1, slope)
    return lambda p: sign * (p[:, 2] - surface(p[:, 0], p[:, 1])) * scale


def evaluate(field, p, chunk=200000):
    p = np.asarray(p, float)
    if len(p) <= chunk:
        return field(p)
    return np.concatenate(list(POOL.map(field, [p[i:i + chunk] for i in range(0, len(p), chunk)])))


def gradient(field, p, h=0.0004):
    """Unit outward direction of the field."""
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float)
    g = sum(evaluate(field, p + h * d)[:, None] * d for d in k)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def mesh(field, low, high, cell=0.006, lip=2.6, block=10, project=2):
    """Surface of a field as (vertices, faces), wound outwards."""
    from skimage.measure import marching_cubes
    low = np.asarray(low, float)
    count = np.maximum(1, np.ceil((np.asarray(high, float) - low) / (cell * block))).astype(int)
    # Only blocks near the surface are worked out in full.
    centre = np.stack(np.meshgrid(*[low[i] + (np.arange(count[i]) + 0.5) * cell * block for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    rough = evaluate(field, centre)
    near = np.abs(rough) < lip * cell * block * 0.8661
    size = count * block + 1
    data = np.empty(size, np.float32)
    data[:] = np.nan
    mask = np.zeros(size, bool)
    grid = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    corner = np.stack(np.unravel_index(np.flatnonzero(near), count), 1) * block
    where = (corner[:, None] + grid).reshape(-1, 3)
    flat = np.unique(np.ravel_multi_index(where.T, size))
    index = np.stack(np.unravel_index(flat, size), 1)
    data.reshape(-1)[flat] = evaluate(field, low + index * cell)
    mask.reshape(-1)[flat] = True
    data[~mask] = 1.0
    # Whole cells only: every corner of a cell must be known.
    cells = np.zeros(size, bool)
    for c in corner:
        cells[c[0] + 1:c[0] + block + 1, c[1] + 1:c[1] + block + 1, c[2] + 1:c[2] + block + 1] = True
    v, f, _, _ = marching_cubes(data, 0.0, mask=cells, gradient_direction="ascent")
    v = low + v * cell
    for _ in range(project):
        g = gradient(field, v)
        d = evaluate(field, v)
        slope = (evaluate(field, v + 0.0005 * g) - evaluate(field, v - 0.0005 * g)) / 0.001
        v = v - g * np.clip(d / np.maximum(slope, 0.3), -cell * 0.6, cell * 0.6)[:, None]
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = (flat * gradient(field, v[f].mean(1))).sum(1)
    if np.median(np.sign(out)) < 0:
        f = f[:, ::-1]
    return v, f


@numba.njit(parallel=True, fastmath=True, cache=True)
def _tube(p, line):
    out = np.empty(len(p))
    for i in numba.prange(len(p)):
        best = 1e9
        for j in range(len(line) - 1):
            dx, dy, dz = line[j + 1, 0] - line[j, 0], line[j + 1, 1] - line[j, 1], line[j + 1, 2] - line[j, 2]
            x, y, z = p[i, 0] - line[j, 0], p[i, 1] - line[j, 1], p[i, 2] - line[j, 2]
            t = min(1.0, max(0.0, (x * dx + y * dy + z * dz) / (dx * dx + dy * dy + dz * dz + 1e-18)))
            d = np.sqrt((x - t * dx) ** 2 + (y - t * dy) ** 2 + (z - t * dz) ** 2) - line[j, 3] * (1 - t) - line[j + 1, 3] * t
            best = min(best, d)
        out[i] = best
    return out


def tubes(points, steps=160, flat=None):
    """A smooth swelling along (x, y, z, radius); `flat` scales the axes, e.g. (1, 1.2, 1) for less height."""
    points = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1) ** 0.5)]
    line = spline(np.column_stack([t, points]))(np.linspace(0, t[-1], steps))
    scale = np.ones(3) if flat is None else np.asarray(flat, float)
    line = np.ascontiguousarray(line * np.r_[scale, 1])
    return lambda p: _tube(np.ascontiguousarray(p * scale), line)


def view(centre, facing, shape, up=(0, 1, 0)):
    """A flat shape seen along any direction: a value per point, negative inside the outline."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    a = np.cross(up, facing)
    a /= np.linalg.norm(a)
    b = np.cross(facing, a)
    centre = np.asarray(centre, float)
    return lambda p: shape((p[:, :3] - centre) @ a, (p[:, :3] - centre) @ b)


def oval(a, b, power=2.0, turn=0.0):
    """Ellipse or rounded box (power above 2)."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def f(u, v):
        x, y = np.abs(u * c + v * s) / a, np.abs(v * c - u * s) / b
        r = (x ** power + y ** power) ** (1 / power)
        return (r - 1) * min(a, b)
    return f
