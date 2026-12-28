"""Things bolted to bodywork: wings, splitters, mirrors, lamps, exhausts, slats."""
import numpy as np

from .body import onto
from .field import mesh, rotation, spline
from .part import part, placed
from .solid import block, extrude, flipped, hard, lathe, outward, plate, sheet, smooth_path, sweep, tube


def aerofoil(chord, thick=0.12, camber=0.05, n=12):
    """Wing section as (along, up), nose at 0; positive camber bulges down (downforce)."""
    t = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    y = 5 * thick * (0.2969 * np.sqrt(t) - 0.126 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
    c = -camber * 4 * t * (1 - t)
    top, low = np.column_stack([t, c + y]), np.column_stack([t, c - y])
    return np.vstack([top[::-1], low[1:-1]]) * chord


def wing(stations, material, thick=0.11, camber=0.06, ends=True, **more):
    """Wing from stations of (x, y, z of the nose, chord, angle in degrees)."""
    rows = []
    for x, y, z, chord, angle in stations:
        s = aerofoil(chord, thick, camber)
        a = np.radians(angle)
        rows.append(np.column_stack([np.full(len(s) + 1, x), *(lambda q: (y + q[:, 1] * np.cos(a) + q[:, 0] * np.sin(a), z + q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a)))(np.vstack([s, s[:1]]))]))
    rows = np.array(rows)
    if ends:
        rows = np.concatenate([np.repeat(rows[:1].mean(1, keepdims=True), rows.shape[1], 1), rows, np.repeat(rows[-1:].mean(1, keepdims=True), rows.shape[1], 1)])
    return outward(sheet(rows, material, sharp=40, **more))


def side_plate(points, x, thick, material, bevel=0.003, **more):
    """A plate drawn in side view (z, y), its outer face at x."""
    p = extrude([(-z, y) for z, y in points], thick, material, bevel, **more)
    v = p["vertices"]
    # xy of the drawing becomes -z, y; the front looks along +x.
    v[:, :3] = np.column_stack([x + v[:, 2], v[:, 1], -v[:, 0]])
    v[:, 3:6] = np.column_stack([v[:, 5], v[:, 4], -v[:, 3]])
    return p


def floor_plate(points, y, thick, material, bevel=0.003, **more):
    """A plate drawn from above (x, z), its top at y."""
    p = extrude([(x, -z) for x, z in points], thick, material, bevel, **more)
    v = p["vertices"]
    v[:, :3] = np.column_stack([v[:, 0], y + v[:, 2], -v[:, 1]])
    v[:, 3:6] = np.column_stack([v[:, 3], v[:, 5], -v[:, 4]])
    return p


def pipe(at, radius, length, material="EXHAUST", inner="BLACK", turn=None, squash=1.0, steps=28):
    """Tail pipe with a rolled edge and a dark inside; opens towards +z."""
    outer = lathe([(-length, radius * .94), (-0.012, radius), (-0.003, radius * 1.01), (0, radius * .98), (-0.004, radius * .93), (-0.02, radius * .91)], material, steps, axis=2)
    dark = lathe([(-0.02, radius * .91), (-.05, radius * .88), (-.05, 0)], inner, steps, axis=2)
    out = []
    for p, sign in ((outer, 1), (dark, -1)):
        v, f = p["vertices"], p["faces"]
        c = v[f][:, :, :3]
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        m = c.mean(1)
        first = np.hypot(m[:, 0], m[:, 1]) > 0
        if (n[first, :2] * m[first, :2]).sum() * sign < 0:
            p = flipped(p)
        p["vertices"][:, 0] *= squash
        out.append(placed(p, at, turn))
    return out


def mirror_unit(at, size, foot, shell="BODYPAINT", arm="TRIM_GLOSS", toe=8, sweep_back=0.35, field=None):
    """Door mirror, right side. `at` is the middle of the glass, size (w, h, depth); the foot point is on the door.
    Returns parts and the glass corners."""
    w, h, d = size
    from .field import common, ellipsoid, box
    rough = lambda p: np.maximum(ellipsoid((w * .56, h * .60, d * 1.05))(p), p[:, 2] - 0.0)
    boxy = box((w, h, d * 2.6), h * .32)
    f = common(rough, boxy, k=.03)
    v, fa = mesh(f, (-w * .62, -h * .65, -d * 1.2), (w * .62, h * .65, .01), .006)
    v[:, 2] += sweep_back * v[:, 0]
    turn = rotation(y=toe)
    parts = [placed(part(v, fa, shell), at, turn)]
    from .solid import shape_points
    ring = shape_points("box", w * .90, h * .84, r=h * .28, steps=4)
    glass_z = .0015
    face = extrude(ring, .003, "TRIM_GLOSS", back=False)
    ring2 = shape_points("box", w * .82, h * .74, r=h * .25, steps=4)
    glass = extrude(ring2, .0005, "MIRROR_GLASS", back=False)
    for p, dz in ((face, glass_z), (glass, glass_z + .0015)):
        q = {**p, "vertices": p["vertices"].copy()}
        q["vertices"][:, 2] += dz + sweep_back * q["vertices"][:, 0]
        parts.append(placed(q, at, turn))
    a = np.array(at) + turn @ np.array([-w * .30, -h * .38, -d * .35])
    foot = np.array(foot, float)
    mid = (a + foot) / 2 + [0, -h * .06, 0]
    path = smooth_path([a + [w * .1, h * .1, 0], a, mid, foot], 5)
    parts.append(sweep([(-.032, -.006), (-.020, -.011), (.020, -.011), (.034, 0), (.020, .010), (-.020, .010)], path, arm, up=(0, 1, 0), sharp=60))
    return parts


def handle(field, z, y, material="BODYPAINT", length=.18):
    """Pull handle on the right door."""
    zs = np.linspace(-length / 2, length / 2, 9)
    pts, _ = onto(field, np.column_stack([np.zeros(9), np.full(9, y), z + zs]), -1, 1.2, .9)
    stand = .022 * np.clip(1.15 - (np.abs(zs) / (length / 2)) ** 4 * 1.2, 0, 1)
    pts[:, 0] += stand
    grip = sweep([(-.011, -.006), (.011, -.006), (.013, 0), (.008, .007), (-.008, .007), (-.013, 0)], pts, material, up=(1, 0, 0), sharp=60)
    return [grip]


def slats(low, high, count, chord, material, angle=25, thick=.004, bow=0.0):
    """Row of cross bars between two (x0..x1) corners: low and high are (x, y, z)."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    out = []
    for t in np.linspace(0, 1, count):
        y, z = low[1] + (high[1] - low[1]) * t, low[2] + (high[2] - low[2]) * t
        xs = np.linspace(low[0], high[0], 6)
        path = np.column_stack([xs, y + 0 * xs, z + bow * (xs / max(abs(high[0]), 1e-6)) ** 2])
        a = np.radians(angle)
        c, s = np.cos(a) * chord / 2, np.sin(a) * chord / 2
        out.append(sweep([(-c, -s - thick / 2), (c, s - thick / 2), (c, s + thick / 2), (-c, -s + thick / 2)], path, material, up=(0, 1, 0)))
    return out


def lamp_unit(at, facing, radius, material="CHROME", lens="LIGHT_WHITE", up=(0, 1, 0)):
    """Projector: a dish, a ring and a lens."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    a = np.cross(up, facing)
    a /= np.linalg.norm(a)
    turn = np.stack([a, np.cross(facing, a), facing], 1)
    dish = lathe([(.012, radius * 1.15), (.014, radius * 1.05), (0, radius), (-.018, radius * .82)], material, 20, axis=2)
    ball = lathe([(-.018, radius * .82), (-.006, radius * .62), (.001, radius * .32), (.003, 0)], lens, 20, axis=2)
    fix = []
    for p in (dish, ball):
        v, f = p["vertices"], p["faces"]
        c = v[f][:, :, :3]
        if np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])[:, 2].sum() < 0:
            p = flipped(p)
        fix.append(placed(p, at, turn))
    return fix


def on_surface(field, points, way, before=.25, span=.6):
    """Slide points along `way` until they touch the skin."""
    from .field import evaluate
    way = np.asarray(way, float) / np.linalg.norm(way)
    points = np.asarray(points, float)
    low, high = np.full(len(points), -before), np.full(len(points), -before + span)
    grid = np.linspace(-before, -before + span, 80)
    found = np.zeros(len(points), bool)
    for a, b in zip(grid[:-1], grid[1:]):
        hit = (evaluate(field, points + way * b) < 0) & ~found
        low[hit], high[hit] = a, b
        found |= hit
    for _ in range(18):
        mid = (low + high) / 2
        inside = evaluate(field, points + way * mid[:, None]) < 0
        high, low = np.where(inside, mid, high), np.where(inside, low, mid)
    # Where nothing is hit (behind an edge) the neighbours decide.
    high[~found] = np.median(high[found]) if found.any() else 0
    return points + way * high[:, None]


def axes_of(way, up=(0, 1, 0)):
    """Right, up and out of a picture plane facing `way`."""
    way = np.asarray(way, float) / np.linalg.norm(way)
    a = np.cross(up, way)
    a /= np.linalg.norm(a)
    return a, np.cross(way, a), way


def lamp_bowl(field, centre, way, ring, levels, material="LAMP_DARK"):
    """A dark bowl behind a lamp glass. `ring` is the outline in the lamp plane; levels are (scale, depth below the skin)."""
    a, b, way = axes_of(way)
    ring = np.vstack([ring, ring[:1]])
    centre = np.asarray(centre, float)
    edge = on_surface(field, centre + ring[:, :1] * a + ring[:, 1:] * b, -way)
    depth = (edge - centre) @ way
    rows = []
    for scale, deep in levels:
        flat = np.median(depth)
        out = depth * scale + flat * (1 - scale)
        rows.append(centre + scale * (ring[:, :1] * a + ring[:, 1:] * b) + (out - deep)[:, None] * way)
    p = sheet(np.array(rows), material, sharp=60)
    v, f = p["vertices"], p["faces"]
    n = np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])
    return p if (n @ way).sum() > 0 else flipped(p)


def wiper(field, pivot, tip, material="TRIM"):
    """Arm and blade lying on the glass; points are (x, z) from above."""
    def on_glass(points, lift):
        q, _ = onto(field, np.column_stack([points[:, 0], np.zeros(len(points)), points[:, 1]]), -2, 1.5, .9)
        q[:, 1] += lift
        return q
    a, b = np.asarray(pivot, float), np.asarray(tip, float)
    t = np.linspace(0, 1, 7)[:, None]
    arm = tube(on_glass(a + (b - a) * t * .62, .022), .006, material, 6, bend=2)
    side = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
    c, d = a + (b - a) * .18 + side * .012, b + side * .012
    blade = sweep([(-.004, -.006), (.004, -.006), (.006, .006), (-.006, .006)], on_glass(c + (d - c) * t, .008), material, up=(0, 1, 0))
    return [arm, blade]


__all__ = ["aerofoil", "block", "extrude", "floor_plate", "handle", "hard", "lamp_unit", "lathe", "mirror_unit", "onto", "part", "pipe", "placed", "plate", "rotation", "sheet", "side_plate", "slats", "smooth_path", "spline", "sweep", "tube", "wing", "wiper"]
