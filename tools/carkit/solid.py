"""Simple solids as parts: turned, swept, extruded and flat pieces."""
import numpy as np

from .field import rotation, spline
from .part import part


def grid_faces(n, m, wrap_n=False, wrap_m=False):
    i, j = np.meshgrid(np.arange(n if wrap_n else n - 1), np.arange(m if wrap_m else m - 1), indexing="ij")
    a, b = i * m + j, ((i + 1) % n) * m + j
    c, d = ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
    return np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def sheet(rows, material, uv=None, sharp=35, **more):
    """Grid of points (n, m, 3) as a surface; edges bent by more than `sharp` degrees stay hard."""
    rows = np.asarray(rows, float)
    n, m = rows.shape[:2]
    if uv is None:
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=2).mean(1))]
        b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=1), axis=2).mean(0))]
        uv = np.stack(np.meshgrid(a, b, indexing="ij"), -1)
    return hard(part(rows.reshape(-1, 3), grid_faces(n, m), material, uv=np.asarray(uv, float).reshape(-1, 2), **more), sharp)


def hard(p, angle=35):
    """New normals: smooth below `angle` degrees between faces, hard above. UVs stay."""
    v, f = p["vertices"], p["faces"]
    pts, index = np.unique(np.round(v[:, :3], 6), axis=0, return_inverse=True)
    g = index.reshape(-1)[f]
    good = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])
    g, f = g[good], f[good]
    area = np.cross(pts[g[:, 1]] - pts[g[:, 0]], pts[g[:, 2]] - pts[g[:, 0]])
    flat = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-18)
    corner, owner = g.reshape(-1), np.repeat(np.arange(len(g)), 3)
    order = np.argsort(corner, kind="stable")
    count = np.bincount(corner, minlength=len(pts))
    start = np.r_[0, np.cumsum(count)][:-1]
    n = np.zeros((len(corner), 3))
    limit = np.cos(np.radians(angle))
    for k in range(count.max() if len(count) else 0):
        some = np.flatnonzero(count[corner] > k)
        other = owner[order[start[corner[some]] + k]]
        near = (flat[owner[some]] * flat[other]).sum(1) > limit
        n[some[near]] += area[other[near]]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    rows = np.hstack([v[f.reshape(-1), :3], n, v[f.reshape(-1), 6:8]])
    _, first, inverse = np.unique(np.round(rows, 4), axis=0, return_index=True, return_inverse=True)
    return {**p, "vertices": rows[first], "faces": inverse.reshape(-1, 3)}


def lathe(profile, material, steps=48, axis=0, sharp=35, uv_turns=1.0, **more):
    """Turn a profile of (along, radius) about an axis (0 x, 1 y, 2 z)."""
    profile = np.asarray(profile, float)
    t = np.linspace(0, 2 * np.pi, steps + 1)
    a = np.repeat(profile[None, :, 0], steps + 1, 0)
    r = profile[None, :, 1]
    rows = np.stack([a, r * np.cos(t)[:, None], r * np.sin(t)[:, None]], -1)
    rows = np.roll(rows, axis, axis=-1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    uv = np.stack(np.meshgrid(t / (2 * np.pi) * uv_turns, along / max(along[-1], 1e-9), indexing="ij"), -1)
    return sheet(rows, material, uv, sharp, **more)


def flipped(p):
    v = p["vertices"].copy()
    v[:, 3:6] *= -1
    return {**p, "vertices": v, "faces": p["faces"][:, ::-1]}


def outward(p):
    """Wind a closed solid so that its faces look out."""
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3] - v[:, :3].mean(0)
    return flipped(p) if np.einsum("ij,ij->i", c[:, 0], np.cross(c[:, 1], c[:, 2])).sum() < 0 else p


def frames(path):
    """Directions along a path with as little twist as possible."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    side = np.cross(t[0], [0, 1, 0] if abs(t[0][1]) < 0.9 else [1, 0, 0])
    side /= np.linalg.norm(side)
    sides = []
    for d in t:
        side = side - d * (side @ d)
        side /= np.linalg.norm(side)
        sides.append(side)
    sides = np.array(sides)
    return t, sides, np.cross(sides, t)


def smooth_path(points, steps=8):
    points = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1) ** 0.5)]
    fit = spline(np.column_stack([t, points]))
    return fit(np.linspace(0, t[-1], (len(points) - 1) * steps + 1))


def tube(points, radius, material, steps=10, smooth=True, bend=8, caps=False, closed=False, **more):
    """A round bar along a path."""
    path = smooth_path(points, bend) if smooth else np.asarray(points, float)
    if closed:
        path = np.vstack([path, path[:1]])
    _, a, b = frames(path)
    if closed:
        a[-1], b[-1] = a[0], b[0]
    u = np.linspace(0, 2 * np.pi, steps + 1)
    r = np.broadcast_to(np.asarray(radius, float), (len(path),))[:, None, None]
    rows = path[:, None] + r * (np.cos(u)[None, :, None] * a[:, None] + np.sin(u)[None, :, None] * b[:, None])
    if caps:
        rows = np.concatenate([np.repeat(path[:1, None], steps + 1, 1), rows, np.repeat(path[-1:, None], steps + 1, 1)])
    return outward(sheet(rows, material, sharp=50, **more))


def sweep(profile, path, material, up=None, sharp=35, closed=True, **more):
    """Move a 2D profile (side, up) along a path."""
    profile, path = np.asarray(profile, float), np.asarray(path, float)
    if closed:
        profile = np.vstack([profile, profile[:1]])
    t, a, b = frames(path)
    if up is not None:
        up = np.broadcast_to(np.asarray(up, float), path.shape)
        a = np.cross(t, up)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(a, t)
    rows = path[:, None] + profile[None, :, 0, None] * a[:, None] + profile[None, :, 1, None] * b[:, None]
    p = sheet(rows, material, sharp=sharp, **more)
    return outward(p) if closed else p


def shape_points(kind, *size, r=0.0, steps=6):
    """Corners of a flat shape, counter-clockwise."""
    from shapely.geometry import Polygon
    if kind == "circle":
        t = np.linspace(0, 2 * np.pi, steps, endpoint=False)
        return np.stack([np.cos(t), np.sin(t)], 1) * size[0]
    if kind == "box":
        w, h = size[0] / 2, size[1] / 2
        ring = Polygon([(-w, -h), (w, -h), (w, h), (-w, h)])
    else:
        ring = Polygon(size[0])
    if r > 0:
        ring = ring.buffer(-r).buffer(r, quad_segs=steps)
    out = np.asarray(ring.exterior.coords)[:-1]
    return out if ring.exterior.is_ccw else out[::-1]


def extrude(points, depth, material, bevel=0.0, holes=(), steps=2, back=True, sharp=30, uv_scale=1.0, **more):
    """A plate in the xy plane from z = -depth to 0 with a rounded front edge."""
    import mapbox_earcut as earcut
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    base = orient(Polygon(points, holes))
    levels = [(0.0, -depth)]
    if bevel > 0:
        angle = np.linspace(0, np.pi / 2, steps + 1)
        levels = [(0.0, -depth)] + [(bevel * (1 - np.cos(a)), -bevel * (1 - np.sin(a))) for a in angle]
    else:
        levels.append((0.0, 0.0))
    parts = []

    def ring_points(poly):
        return [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]

    def moved_in(ring, by):
        # Corners slide along their bisector, so every level keeps the same number of points.
        d = np.roll(ring, -1, 0) - ring
        n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        m = n + np.roll(n, 1, 0)
        m /= np.maximum((m * n).sum(1, keepdims=True), 0.35)
        return ring + m * by

    rings = ring_points(base)
    for ring in rings:
        rows = np.stack([np.column_stack([moved_in(ring, by), np.full(len(ring), z)]) for by, z in levels])
        rows = np.concatenate([rows, rows[:, :1]], 1)
        parts.append(sheet(rows.transpose(1, 0, 2)[:, :], material, sharp=sharp))
    top = [moved_in(r, levels[-1][0]) for r in rings]
    for z, flip, loops in ((0.0, False, top), (-depth, True, rings)):
        if flip and not back:
            continue
        flat = np.vstack(loops)
        tri = earcut.triangulate_float64(flat, np.cumsum([len(r) for r in loops]).astype(np.uint32)).reshape(-1, 3).astype(int)
        d = flat[tri]
        area = np.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]) if False else (d[:, 1, 0] - d[:, 0, 0]) * (d[:, 2, 1] - d[:, 0, 1]) - (d[:, 1, 1] - d[:, 0, 1]) * (d[:, 2, 0] - d[:, 0, 0])
        tri[(area < 0) != flip] = tri[(area < 0) != flip][:, ::-1]
        parts.append(part(np.column_stack([flat, np.full(len(flat), z)]), tri, material, uv=flat * uv_scale))
    # The side walls: make them look outwards.
    for i in range(len(rings)):
        p = parts[i]
        v, f = p["vertices"], p["faces"]
        a = v[f[:, 0], :3]
        n = np.cross(v[f[:, 1], :3] - a, v[f[:, 2], :3] - a)
        c = v[f][:, :, :2].mean(1)
        from shapely import contains_xy
        n2 = n[:, :2] / np.maximum(np.linalg.norm(n[:, :2], axis=1, keepdims=True), 1e-12)
        inside = contains_xy(base, c[:, 0] + n2[:, 0] * 1e-5, c[:, 1] + n2[:, 1] * 1e-5)
        weight = np.linalg.norm(n[:, :2], axis=1)
        if (weight * np.where(inside, 1, -1)).sum() > 0:
            parts[i] = flipped(p)
    from .part import join
    out = join(parts)
    return {**out, **more, "group": more.get("group", "Body")}


def block(size, material, r=0.004, steps=2, at=(0, 0, 0), turn=None, **more):
    """A box with rounded edges."""
    from .part import placed
    w, h, d = size
    r = min(r, w * 0.49, h * 0.49, d * 0.49)
    u = np.linspace(0, np.pi / 2, steps + 1)
    # A rounded box as a stack of rounded rectangles along z.
    levels = [(r * (1 - np.sin(a)), -d / 2 + r * (1 - np.cos(a))) for a in u] + [(r * (1 - np.cos(a)), d / 2 - r * (1 - np.sin(a))) for a in u]
    rows = []
    for inset, z in levels:
        ring = []
        for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for a in np.radians(np.linspace(start, start + 90, steps + 1)):
                ring.append((cx * (w / 2 - r) + (r - inset) * np.cos(a), cy * (h / 2 - r) + (r - inset) * np.sin(a), z))
        rows.append(ring + ring[:1])
    rows = np.array(rows)
    ends = [np.repeat(rows[i].mean(0)[None, None], rows.shape[1], 1) for i in (0, -1)]
    ends[0][..., 2], ends[1][..., 2] = -d / 2, d / 2
    ends[0][..., :2] = ends[1][..., :2] = 0
    p = outward(sheet(np.concatenate([ends[0], rows, ends[1]]), material, sharp=40, **more))
    v = p["vertices"]
    n = np.abs(v[:, 3:6]).argmax(1)
    v[:, 6:8] = np.where((n == 0)[:, None], v[:, [2, 1]], np.where((n == 1)[:, None], v[:, [0, 2]], v[:, [0, 1]]))
    return placed(p, at, turn)


def plate(centre, width, height, facing, material, up=(0, 1, 0), uv=((0, 0), (1, 1)), **more):
    """A flat picture looking along `facing`; uv is (left, top), (right, bottom)."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    right = np.cross(up, facing)
    right /= np.linalg.norm(right)
    up = np.cross(facing, right)
    c = np.asarray(centre, float)
    r, u = right * width / 2, up * height / 2
    (a, b), (c1, d) = uv
    return part([c - r - u, c + r - u, c + r + u, c - r + u], [[0, 1, 2], [0, 2, 3]], material, uv=[[a, d], [c1, d], [c1, b], [a, b]], normal=np.tile(facing, (4, 1)), **more)


def box_uv(p, scale=1.0):
    """Tiled UVs in metres from the main direction of each face."""
    v, f = p["vertices"], p["faces"]
    c = v[f].reshape(-1, 8).copy()
    flat = np.abs(np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])).argmax(1)
    way = np.repeat(flat, 3)
    c[:, 6:8] = np.where((way == 0)[:, None], c[:, [2, 1]], np.where((way == 1)[:, None], c[:, [0, 2]], c[:, [0, 1]])) * scale
    _, first, index = np.unique(np.round(c, 5), axis=0, return_index=True, return_inverse=True)
    return {**p, "vertices": c[first], "faces": index.reshape(-1, 3)}


__all__ = ["block", "box_uv", "extrude", "flipped", "frames", "grid_faces", "hard", "lathe", "outward", "plate", "rotation", "shape_points", "sheet", "smooth_path", "sweep", "tube"]
