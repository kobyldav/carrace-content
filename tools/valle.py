"""Buildings of the flat park in a high valley: the stadium the road runs through, a ballpark, a
copper dome, the long main stand, the pits with seats on their roof, bridges and guest houses.

Where they stand comes from maps/track-cobrizo.measured.json: outlines of houses, seat bowls as
outlines of equal height, roofs as coarse heights, boxes of the guest houses. All shapes are built here.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union

import scenery as sc
import venue as vn

block, quads, beam = sc.block, sc.quads, vn.beam


def polygons(shape):
    return [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and g.area > 0.5]


def both(corners, uv):
    corners, uv = np.asarray(corners, float).reshape(-1, 4, 3), np.asarray(uv, float).reshape(-1, 4, 2)
    return quads(np.concatenate([corners, corners[:, ::-1]]), np.concatenate([uv, uv[:, ::-1]]))


def ring_sides(shape, step=6.0):
    """Edges of an outline with their outward directions."""
    for g in polygons(shape):
        for part in [g.exterior, *g.interiors]:
            p = np.array(part.segmentize(step).coords)
            a, b = p[:-1], p[1:]
            size = np.hypot(*(b - a).T)
            a, b, size = a[size > 0.05], b[size > 0.05], size[size > 0.05]
            out = np.c_[(b - a)[:, 1], -(b - a)[:, 0]] / size[:, None]
            inside = shapely.contains(g, shapely.points((a + b) / 2 + out * 0.05))
            out[inside] *= -1
            yield a, b, size, out


def upright_walls(a, b, out, low, high, tile=8.0):
    """Walls seen from the side `out`."""
    cross = (b - a)[:, 0] * out[:, 1] - (b - a)[:, 1] * out[:, 0]
    a, b = np.where(cross[:, None] < 0, b, a), np.where(cross[:, None] < 0, a, b)
    a, b = b, a
    low, high = np.broadcast_to(low, len(a)), np.broadcast_to(high, len(a))
    size, tall = np.hypot(*(b - a).T) / tile, (high - low) / tile
    c = np.stack([np.c_[a[:, 0], low, a[:, 1]], np.c_[b[:, 0], low, b[:, 1]], np.c_[b[:, 0], high, b[:, 1]], np.c_[a[:, 0], high, a[:, 1]]], 1)
    uv = np.stack([np.c_[0 * size, tall], np.c_[size, tall], np.c_[size, 0 * size], np.c_[0 * size, 0 * size]], 1)
    return quads(c, uv)


# --- seat bowls ---
def bowl(c, name, step, levels, back="STAND_BACK"):
    """Terraces between outlines of equal height, with people on every step and walls behind."""
    shapes = {}
    for y, ring, *holes in levels:
        shapes.setdefault(y, []).append(Polygon(ring, holes).buffer(0))
    ys = sorted(shapes)
    shapes = [unary_union(shapes[y]) for y in ys]
    clear = c.free.buffer(0.4)
    shapes = [s.difference(clear) for s in shapes]
    foot = shapes[0]
    if foot.is_empty:
        return foot
    ground = float(np.percentile(c.land.height(np.array(foot.representative_point().coords)), 50))
    for g in polygons(foot):
        ground = min(ground, float(c.land.height(np.array(g.exterior.coords)).min()) + 0.4)
    for k, (y, shape) in enumerate(zip(ys, shapes)):
        top = ground + y
        above = shapes[k + 1] if k + 1 < len(shapes) else Polygon()
        c.flat_shape(shape.difference(above).buffer(0.02), top, "STAND_CONCRETE", 0.25)
        below = shapes[k - 1].buffer(-0.45) if k else Polygon()
        for a, b, size, out in ring_sides(shape, 7.0):
            middle = (a + b) / 2
            front = shapely.contains(below, shapely.points(middle)) if k else np.zeros(len(a), bool)
            if k == 0:          # the front of the lowest row looks at the field: it is far from the highest row
                front = shapely.distance(shapes[len(shapes) // 2], shapely.points(middle)) > 2.5
            if front.any():
                f = np.flatnonzero(front)
                c.add("STAND_FASCIA" if k == 0 else "STAND_CONCRETE", upright_walls(a[f], b[f], out[f], top - step if k else ground - 1, top, 4.0))
                p, q = a[f] - out[f] * 0.45, b[f] - out[f] * 0.45
                way = (q - p) / size[f][:, None]
                p, q = p + way * 0.35, q - way * 0.35
                part = upright_walls(p, q, out[f], top - 0.02, top + 1.05)
                v, u = (k * 7 % 4) / 4, (np.cumsum(size[f]) - size[f]) / 16 + k * 5 / 32
                uv = np.stack([np.c_[u, u * 0 + v + .248], np.c_[u + size[f] / 16, u * 0 + v + .248], np.c_[u + size[f] / 16, u * 0 + v + .004], np.c_[u, u * 0 + v + .004]], 1)
                part["vertices"][:, 6:8] = uv.reshape(-1, 2)
                c.add("STAND_CROWD", part)
            f = np.flatnonzero(~front)
            if len(f):
                c.add(back, upright_walls(a[f], b[f], out[f], top - step if k else ground - 1.5, top + (1.1 if k == len(shapes) - 1 else 0), 8.0))
    c.built.append(foot.buffer(3))
    return foot, shapes, ys, ground


def rear_line(shapes, foot):
    """The long outer edge behind the highest row, from one end to the other."""
    ring = max(polygons(foot), key=lambda g: g.area).exterior
    q = np.array([ring.interpolate(d).coords[0] for d in np.arange(0, ring.length, 2.0)])
    spots = shapely.points(q)
    rank = np.max([np.where(shapely.distance(s, spots) < 5.0, k, 0) for k, s in enumerate(shapes) if not s.is_empty], 0)
    high = rank >= 0.55 * rank.max()
    high = np.array([high[np.arange(k - 4, k + 5) % len(q)].mean() > 0.5 for k in range(len(q))])
    at = np.roll(np.arange(len(q)), -int(np.flatnonzero(~high)[0]) if not high.all() else 0)
    run = max((r for r in np.split(at, np.flatnonzero(np.diff(high[at].astype(int))) + 1) if high[r[0]]), key=len)
    line = LineString(q[run]).simplify(0.6)
    p = np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, max(8, int(line.length / 4)))])
    for _ in range(3):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    lean = lambda k, n: (lambda d: d / max(np.hypot(*d), 1e-6))(p[n] - p[k])
    while len(p) > 12 and lean(0, 2) @ lean(4, 7) < 0.86:          # the line stops before it turns the corner at either end
        p = p[1:]
    while len(p) > 12 and lean(-3, -1) @ lean(-8, -5) < 0.86:
        p = p[:-1]
    way = np.gradient(p, axis=0)
    way /= np.hypot(*way.T)[:, None]
    out = np.c_[way[:, 1], -way[:, 0]]
    if shapely.contains(foot, shapely.points(p + out * 3)).mean() > 0.5:
        out = -out
    return p, out


def sweep(c, material, p, out, profile, ground, tile=4.0):
    """A skin along a line: profile of (metres outwards, height)."""
    profile = np.array(profile, float)
    grid = np.stack([np.c_[p[:, 0] + out[:, 0] * o, np.full(len(p), ground + y), p[:, 1] + out[:, 1] * o] for o, y in profile], 1)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] / tile
    across = np.r_[0, np.cumsum(np.hypot(*np.diff(profile, axis=0).T))] / tile
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(len(profile) - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    q = np.stack([grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]], 1)
    uv = np.stack([np.c_[run[i], across[j]], np.c_[run[i + 1], across[j]], np.c_[run[i + 1], across[j + 1]], np.c_[run[i], across[j + 1]]], 1)
    c.add(material, both(q, uv))
    return grid


def stadium_roof(c, shapes, foot, ground):
    """An orange membrane that bulges over the back wall and reaches above the last rows, on steel ribs."""
    p, out = rear_line(shapes, foot)
    a = np.linspace(-0.55, 1.45, 11) * np.pi / 2
    curve = [(1.0 + 4.6 * np.cos(t), 22.5 + 7.6 * np.sin(t)) for t in a] + [(-5.0, 30.0), (-11.0, 28.6)]
    grid = sweep(c, "MEMBRANE", p, out, curve, ground)
    for i in range(0, len(p), 2):
        ribs = [beam(grid[i, j], grid[i, j + 1], 0.32) for j in range(0, len(curve) - 1)]
        foot_ = [p[i, 0] + out[i, 0] * 1.2, ground - 1, p[i, 1] + out[i, 1] * 1.2]
        ribs += [beam(foot_, grid[i, 0], 0.7), beam([foot_[0], ground + 20, foot_[2]], grid[i, 3], 0.3)]
        for r in ribs:
            c.add("STAND_STEEL", r)
    for j, wide in ((len(curve) - 1, 0.5), (0, 0.4)):
        for i in range(len(p) - 1):
            c.add("STAND_FASCIA", beam(grid[i, j], grid[i + 1, j], wide))
    # lamps under the edge
    for i in range(1, len(p) - 1, 3):
        q = grid[i, -1] * 0.8 + grid[i, -2] * 0.2
        c.add("DARK_STEEL", block(q - [0.7, 0.9, 0.7], q + [0.7, -0.3, 0.7], bottom=True))


def arcade(c, shapes, foot, ground):
    """Columns behind the stadium with two galleries between them, where people walk to their rows."""
    p, out = rear_line(shapes, foot)
    clear = c.free.buffer(1.0)
    good = ~shapely.intersects(clear, shapely.points(p + out * 5.2))
    for y, deep in ((5.2, 4.6), (11.6, 3.8), (17.6, 2.6)):
        for i in range(len(p) - 1):
            if good[i] and good[i + 1]:
                pair, side = p[i:i + 2], out[i:i + 2]
                sweep(c, "STAND_CONCRETE", pair, side, [(0, y), (deep, y), (deep, y - .55), (0, y - .55)], ground)
                sweep(c, "SCRIM" if y > 6 and i % 5 == 0 else "STAND_FASCIA", pair, side, [(deep, y + .2), (deep, y + (1.6 if i % 5 == 0 else .5))], ground, 6.0)
                a, b = (pair + side * deep)
                for h in (.85, 1.2):
                    c.add("STAND_STEEL", beam([a[0], ground + y + h, a[1]], [b[0], ground + y + h, b[1]], .07))
    for i in range(0, len(p), 2):
        if good[i]:
            q = p[i] + out[i] * 4.4
            c.add("STAND_CONCRETE", beam([q[0], ground - 2, q[1]], [q[0], ground + 21.8, q[1]], .95))
            c.built.append(Point(q).buffer(1.2))


def shed_roof(c, shapes, foot, ground, high, reach):
    """A light roof of sheet metal on posts behind the last row."""
    p, out = rear_line(shapes, foot)
    grid = sweep(c, "STAND_ROOF", p, out, [(1.2, high), (-reach * 0.5, high + 0.7), (-reach, high + 1.6)], ground)
    for i in range(0, len(p), 2):
        for a, b, w in ((grid[i, 0], grid[i, 1], 0.3), (grid[i, 1], grid[i, 2], 0.3), ([grid[i, 0, 0], ground - 1, grid[i, 0, 2]], grid[i, 0], 0.4), ([grid[i, 0, 0], ground + high - 5, grid[i, 0, 2]], grid[i, 1], 0.2)):
            c.add("STAND_STEEL", beam(np.array(a) - [0, 0.2, 0], np.array(b) - [0, 0.2, 0], w))


def star_roofs(c, cell, start, grid):
    """The white roofs of the ballpark, rising to points, as facets between measured heights."""
    f = np.array([[np.nan if v is None else v for v in r] for r in grid], float)
    ground = float(c.land.height(np.array([[start[0] + cell * f.shape[0] / 2, start[1] + cell * f.shape[1] / 2]]))[0])
    at = lambda i, j: [start[0] + (i + .5) * cell, ground + f[i, j], start[1] + (j + .5) * cell]
    cells = []
    for i in range(f.shape[0] - 1):
        for j in range(f.shape[1] - 1):
            four = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            good = [q for q in four if np.isfinite(f[q])]
            if len(good) >= 3:
                q = [at(*g) for g in good]
                cells.append(q if len(q) == 4 else q + [q[2]])
    cells = np.array(cells)
    c.add("STAR_ROOF", both(cells, cells[:, :, [0, 2]] / 8))
    for n in range(0, len(cells), 9):          # raking masts under the skin
        x, y, z = cells[n, 0]
        c.add("STAND_STEEL", beam([x, ground, z], [x, y, z], 0.5))


def dome(c, x, z, radius=74.0, high=47.5):
    """A palace of sports under a dome of copper pyramids, on a stepped base."""
    ground = float(c.land.height(np.array([[x, z]]))[0])
    turn = np.linspace(0, 2 * np.pi, 49)
    spot = lambda r, y, t: np.c_[x + np.cos(t) * r, np.full(len(t), ground + y), z + np.sin(t) * r]
    lines = [(118, -1), (118, 3.4), (103, 4.0), (100, 7.6), (radius + 5, 8.4), (radius + 5, 10.5)]
    for (r0, y0), (r1, y1) in zip(lines, lines[1:]):
        a, b = spot(r0, y0, turn), spot(r1, y1, turn)
        s = np.arange(48) * 2 * np.pi * r0 / 48 / 8
        w, h = 2 * np.pi * r0 / 48 / 8, max(0.2, np.hypot(r1 - r0, y1 - y0) / 8)
        q = np.stack([a[1:], a[:-1], b[:-1], b[1:]], 1)
        c.add("STAND_BACK" if r0 == r1 else "PAVING", quads(q, np.stack([np.c_[s, s * 0 + h], np.c_[s + w, s * 0 + h], np.c_[s + w, s * 0], np.c_[s, s * 0]], 1)))
    big = ((high - 10) ** 2 + radius ** 2) / 2 / (high - 10)
    ring = lambda k, n=8: (lambda r: (r, high - big + np.sqrt(big ** 2 - r ** 2)))(radius * np.sin(np.pi / 2 * (1 - k / n)) if k < n else 0.01)
    for k in range(8):
        (r0, y0), (r1, y1) = ring(k), ring(k + 1)
        n = 40 if k < 4 else 24
        t = np.linspace(0, 2 * np.pi, n + 1)
        a, b = spot(r0, y0, t), spot(r1, y1, t)
        mid = (a[1:] + a[:-1] + b[1:] + b[:-1]) / 4
        away = mid - [x, ground + high - big, z]
        tip = mid + away / np.linalg.norm(away, axis=1)[:, None] * min(2.6, np.pi * (r0 + r1) / n / 3.4)          # every panel is a flat pyramid
        for p, q, u in ((a[1:], a[:-1], 0), (a[:-1], b[:-1], .5), (b[:-1], b[1:], 1), (b[1:], a[1:], 1.5)):
            face = np.stack([p, q, tip, tip], 1)
            c.add("COPPER_SHELL", quads(face, np.tile([[u, 1], [u + .5, 1], [u + .25, 0], [u + .25, 0]], (n, 1, 1))))
    c.add("STAND_FASCIA", block([x - 5, ground + high - 0.5, z - 5], [x + 5, ground + high + 1.4, z + 5]))
    c.built.append(Point(x, z).buffer(122))


# --- drawn along x, looking towards +z ---
def terrace(out, x0, x1, z, y, rows, pitch, rise, seed=0):
    """Rows of seats from the front edge upwards."""
    long = x1 - x0
    for r in range(rows):
        h, d = y + r * rise, z - r * pitch
        out["STAND_CONCRETE"].append(quads([[[x0, h - rise, d], [x1, h - rise, d], [x1, h, d], [x0, h, d]], [[x0, h, d], [x1, h, d], [x1, h, d - pitch], [x0, h, d - pitch]]], [[[0, .1], [long / 4, .1], [long / 4, 0], [0, 0]], [[0, .25], [long / 4, .25], [long / 4, 0], [0, 0]]]))
        v, u = (r * 7 % 4) / 4, r * 5 / 32 + seed * .13
        for a in np.arange(x0 + 0.6, x1 - 2, 15.5):
            b = min(a + 14.3, x1 - 0.6)
            out["STAND_CROWD"].append(quads([[[a, h - .02, d - pitch * .4], [b, h - .02, d - pitch * .4], [b, h + 1.02, d - pitch * .6], [a, h + 1.02, d - pitch * .6]]], [[[a / 16 + u, v + .248], [b / 16 + u, v + .248], [b / 16 + u, v + .004], [a / 16 + u, v + .004]]]))


def glass(out, x0, x1, y0, y1, z, name="GLASS_CURTAIN", back=False):
    long = (x1 - x0) / 24
    q = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
    uv = [[0, .92], [long, .92], [long, .03], [0, .03]]
    out[name].append(quads([[q[1], q[0], q[3], q[2]] if back else q], [uv]))


def rail(out, x0, x1, y, z):
    for h in (0.5, 1.05):
        out["STAND_STEEL"].append(block([x0, y + h, z - .03], [x1, y + h + .06, z + .03], bottom=True))
    for x in np.arange(x0, x1 + .1, 3.0):
        out["STAND_STEEL"].append(block([x - .03, y, z - .03], [x + .03, y + 1.1, z + .03]))


def parts():
    return {k: [] for k in ("STAND_CONCRETE", "STAND_CROWD", "STAND_FASCIA", "STAND_STEEL", "STAND_ROOF", "STAND_BACK", "GLASS_CURTAIN", "DARK_STEEL", "TENT", "TRUSS", "PEOPLE", "SHED_WALL")}


def main_stand(long, roof=True, seed=0):
    """Two storeys of lounges, a walkway on girders in front, the seats on top and white sails on a row of masts. 21 m deep, front at z = 10.6."""
    out, a = parts(), long / 2
    out["STAND_CONCRETE"].append(block([-a, 3.3, -10], [a, 3.8, 10.4], bottom=True))
    out["STAND_FASCIA"].append(block([-a, 7.5, -10], [a, 8.1, 10.6], bottom=True))
    out["SHED_WALL"].append(block([-a, -1.5, -10.2], [a, 3.3, 4.4]))
    glass(out, -a, a, 3.8, 7.5, 4.6)
    out["STAND_BACK"].append(quads([[[a, -1.5, -10.4], [-a, -1.5, -10.4], [-a, 19.6, -10.4], [a, 19.6, -10.4]]], [[[0, 21 / 8], [long / 8, 21 / 8], [long / 8, 0], [0, 0]]]))
    for x, s in ((-a, 1), (a, -1)):
        side = np.array([[x, -1.5, -10.4], [x, -1.5, 4.4], [x, 8.0, 10.4], [x, 9.3, 10.4], [x, 19.6, -10.4]])
        q = [[side[0], side[1], side[2], side[4]], [side[4], side[2], side[3], side[3]]]
        out["STAND_BACK"].append(both(q, np.array(q)[:, :, [2, 1]] / 8))
    # the walkway: lattice girders on both edges
    for y in (3.6, 8.0):
        out["TRUSS"].append(vn.truss([-a, y + 0.55, 10.6], [a, y + 0.55, 10.6], 1.1))
    rail(out, -a, a, 3.8, 10.3)
    for x in np.arange(-a + 0.4, a, 6.5):
        out["DARK_STEEL"].append(block([x - .3, -1.5, 4.5], [x + .3, 7.5, 5.1]))
        out["STAND_FASCIA"].append(block([x - .22, -1.5, 9.7], [x + .22, 7.5, 10.15]))
        out["STAND_STEEL"].append(beam([x, 3.6, 10.2], [x, 7.6, 5.0], 0.14))
    for k, x in enumerate(np.arange(-a + 6, a - 4, 17.0)):
        spots = np.stack([x + np.arange(4) * 1.4, np.full(4, 9.4)], 1)
        out["PEOPLE"].append(vn.row_of_people(spots, np.full(4, 3.8), k % 4, k * .31))
    out["STAND_FASCIA"].append(block([-a, 8.1, 10.35], [a, 9.5, 10.6], bottom=True))
    rail(out, -a, a, 9.2, 10.3)
    terrace(out, -a, a, 9.6, 9.0, 21, 0.92, 0.47, seed)
    if not roof:
        return out
    bays = max(1, round(long / 6.5))
    w = long / bays
    for k in range(bays + 1):
        x = -a + k * w
        out["STAND_FASCIA"] += [beam([x, 8, -10.7], [x, 32.4, -10.9], 0.42, sides=6), beam([x, 23.6, -10.8], [x, 25.4, 10.6], 0.26)]
        out["STAND_STEEL"] += [beam([x, 32.2, -10.9], [x, 25.6, z], 0.08, sides=3) for z in (9.8, 2.5, -4.0)] + [beam([x, 17, -10.7], [x, 24.2, -4.5], 0.18)]
        if k == bays:
            break
        # a sail in every bay, its ridge half way
        lo = lambda z: 23.6 + (z + 10.8) / 21.4 * 1.8
        z = np.linspace(-10.8, 10.6, 5)
        up = np.array([1.2, 2.2, 2.5, 2.2, 1.0])
        q = []
        for i in range(4):
            q += [[[x, lo(z[i + 1]), z[i + 1]], [x + w / 2, lo(z[i + 1]) + up[i + 1], z[i + 1]], [x + w / 2, lo(z[i]) + up[i], z[i]], [x, lo(z[i]), z[i]]],
                  [[x + w / 2, lo(z[i + 1]) + up[i + 1], z[i + 1]], [x + w, lo(z[i + 1]), z[i + 1]], [x + w, lo(z[i]), z[i]], [x + w / 2, lo(z[i]) + up[i], z[i]]]]
        out["TENT"].append(both(q, np.tile([[0, 1], [1, 1], [.7, .4], [.3, .4]], (len(q), 1, 1))))
    out["STAND_STEEL"].append(beam([-a, 25.3, 10.6], [a, 25.3, 10.6], 0.2))
    return out


def balconies(out, half, bay, bays, depth):
    """The pit building: seats on two galleries above the garages, a high glass front behind them, a long red roof."""
    # drawn like the others in venue.pit_building: front at z = 0, looking towards -z, so everything is turned round
    mine = {k: [] for k in ("STAND_CONCRETE", "STAND_CROWD", "STAND_FASCIA", "STAND_STEEL", "STAND_ROOF", "STAND_BACK", "GLASS_CURTAIN", "DARK_STEEL", "ROOF_RED", "SIGNAL_YELLOW", "SHED_WALL")}
    a = half
    for y, z in ((3.9, 2.4), (8.4, -1.4)):          # height of the gallery, its front edge
        mine["STAND_FASCIA"].append(block([-a, y - .35, -14], [a, y + .15, z], bottom=True))
        mine["SIGNAL_YELLOW"].append(block([-a, y + .1, z - .2], [a, y + 1.05, z], bottom=True))
        rail(mine, -a, a, y + .7, z - .25)
        terrace(mine, -a, a, z - 1.0, y + .6, 4, .95, .5, y)
        for x in np.arange(-a, a + .1, bay * 2):
            mine["STAND_FASCIA"].append(block([x - .2, y - 4.6, z - .8], [x + .2, y - .3, z - .4]))
    glass(mine, -a, a, 5.6, 8.05, -2.4, "GLASS_CURTAIN")
    glass(mine, -a, a, 10.4, 13.6, -6.2, "GLASS_CURTAIN")
    mine["STAND_FASCIA"] += [block([-a, 13.6, -depth], [a, 14.9, -5.2], bottom=True)]
    for x in np.arange(-a, a + .1, bay * 4):
        mine["SHED_WALL"].append(block([x - 1.6, 8.4, -7.0], [x + 1.6, 13.7, -5.9]))
    for x, s in ((-a, 1), (a, -1)):
        q = [[x, -1, -depth], [x, -1, 0], [x, 13.7, -5.4], [x, 13.7, -depth]]
        mine["STAND_BACK"].append(both([q], [np.array(q)[:, [2, 1]] / 8]))
    mine["STAND_BACK"].append(quads([[[a, -1, -depth], [-a, -1, -depth], [-a, 13.7, -depth], [a, 13.7, -depth]]], [[[0, 1.8], [a / 4, 1.8], [a / 4, 0], [0, 0]]]))
    mine["ROOF_RED"].append(quads([[[-a, 14.95, -4.0], [a, 14.95, -4.0], [a, 14.95, -depth], [-a, 14.95, -depth]]], [[[0, depth / 4], [a / 2, depth / 4], [a / 2, 0], [0, 0]]]))
    rail(mine, -a, a, 14.9, -4.0)
    for x in np.arange(-a + 14, a - 20, 52.0):          # houses for machines and lifts on the roof
        mine["STAND_FASCIA"].append(block([x, 14.9, -depth + 3], [x + 24, 17.6, -depth + 14]))
        mine["DARK_STEEL"] += [block([x + 28 + k * 4, 14.9, -13], [x + 30.6 + k * 4, 16.3, -10.4]) for k in range(4)]
    for name, pieces in mine.items():
        out.setdefault(name, []).extend(sc.moved(p, 0, 0, 0, np.pi) for p in pieces)
    return out, 17.6


def lodge(long, deep, high, seed=0, open_=False):
    """Guest house of a race weekend: white frames, glass floors, balconies with people, a sail as roof. Front at z = deep / 2."""
    out, a, b = parts(), long / 2, deep / 2
    floors = max(1, round((high - 1.0) / 3.7))
    storey = (high - 0.9) / floors
    for f in range(floors):
        y = 0.5 + f * storey
        step = min(f * 1.6, deep * .3)
        out["STAND_FASCIA"].append(block([-a, y - .45, -b], [a, y, b - step * .4], bottom=True))
        glass(out, -a + .3, a - .3, y, y + storey - .45, b - 2.6 - step)
        rail(out, -a + .1, a - .1, y, b - .15 - step * .4)
        n = max(2, int(long / 14))
        for k, x in enumerate(np.linspace(-a + 3, a - 7, n)):
            spots = np.stack([x + np.arange(3) * 1.5, np.full(3, b - 1.1 - step * .4)], 1)
            out["PEOPLE"].append(vn.row_of_people(spots, np.full(3, y), (k + f + seed) % 4, k * .37))
    out["STAND_FASCIA"] += [block([-a - .4, high - .45, -b - .3], [a + .4, high, b + .5], bottom=True), block([-a, -1, -b], [a, high - .4, -b + .3])]
    for x in np.linspace(-a + .15, a - .15, max(2, round(long / 6)) + 1):
        out["STAND_FASCIA"].append(block([x - .13, -1.5, b - .25], [x + .13, high - .3, b + .02]))
    for x in (-a + .1, a - .1):
        out["STAND_BACK"].append(block([x - .1, -1, -b], [x + .1, high - .4, b - 3]))
    return out


def corner_stand(long, deep, high, seed=0):
    """Fourteen rows below a white roof that rises to the front on raking struts. Front at z = deep / 2."""
    out, a, b = parts(), long / 2, deep / 2
    rows = int((deep - 3.2) / .8)
    out["STAND_CONCRETE"].append(block([-a, 1.9, b - 1.9], [a, 2.5, b], bottom=True))
    out["SHED_WALL"].append(block([-a, -1.5, -b + .2], [a, 2.2, b - 1.6]))
    rail(out, -a, a, 2.5, b - .1)
    terrace(out, -a + .3, a - .3, b - 1.8, 3.0, rows, .8, .5, seed)
    top = 3.0 + rows * .5
    out["STAND_BACK"].append(both([[[a, -1.5, -b], [-a, -1.5, -b], [-a, high - 3.0, -b], [a, high - 3.0, -b]]], [[[0, 1.2], [long / 8, 1.2], [long / 8, 0], [0, 0]]]))
    w = long / 4
    for k in range(5):
        x = -a + k * w
        out["STAND_FASCIA"] += [beam([x, -1.5, -b + .3], [x, high - 2.6, -b + .3], .45), beam([x, high - 2.8, -b], [x, high - .2, b], .3), beam([x, top - .6, -b + .4], [x, high - 1.1, b - 4.5], .22)]
    for k in range(4):          # folded sheets
        x = -a + k * w
        y0, y1 = high - 2.4, high
        q = [[[x, y1, b + .3], [x + w / 2, y1 - .7, b + .3], [x + w / 2, y0 - .7, -b - .3], [x, y0, -b - .3]], [[x + w / 2, y1 - .7, b + .3], [x + w, y1, b + .3], [x + w, y0, -b - .3], [x + w / 2, y0 - .7, -b - .3]]]
        out["STAND_ROOF"].append(both(q, np.tile([[0, 2.5], [.8, 2.5], [.8, 0], [0, 0]], (2, 1, 1))))
    return out


def girder_bridge(long, wide=9.0, low=6.3, deep=2.6, ramp=38.0, piers=(-11.0, 11.5), colour="GIRDER_BLUE"):
    """A road over the track on deep blue girders between concrete hammerheads; runs along x and comes down on banks."""
    out = {k: [] for k in ("STAND_CONCRETE", "STAND_STEEL", "ASPHALT_PLAIN", colour)}
    a, w = long / 2, wide / 2
    top = low + deep
    for z in (-w + .9, -w * .33, w * .33, w - .9):
        out[colour].append(block([-a + ramp, low, z - .25], [a - ramp, top - .3, z + .25], bottom=True))
    out["STAND_CONCRETE"].append(block([-a + ramp, top - .35, -w], [a - ramp, top, w], bottom=True))
    for s in (-1, 1):
        for x0, x1, y0, y1 in ((-a, -a + ramp, 0, top), (-a + ramp, a - ramp, top, top), (a - ramp, a, top, 0)):
            z = s * w
            q = [[x0, y0 - .3, z], [x1, y1 - .3, z], [x1, y1 + .95, z], [x0, y0 + .95, z]]
            out["STAND_CONCRETE"].append(both([q], [[[0, .3], [(x1 - x0) / 4, .3], [(x1 - x0) / 4, 0], [0, 0]]]))
            if y0 != y1:
                q = [[x0, -2, z], [x1, -2, z], [x1, y1, z], [x0, y0, z]]
                out["STAND_CONCRETE"].append(both([q], [np.array(q)[:, :2] / 4]))
            for h in (1.4, 1.9):
                out["STAND_STEEL"].append(beam([x0, y0 + h, z], [x1, y1 + h, z], .07))
            for t in np.linspace(0, 1, max(2, int((x1 - x0) / 3))):
                x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                out["STAND_STEEL"].append(beam([x, y + .9, z], [x, y + 1.9, z], .06))
    for x0, x1, y0, y1 in ((-a, -a + ramp, .05, top + .03), (-a + ramp, a - ramp, top + .03, top + .03), (a - ramp, a, top + .03, .05)):
        out["ASPHALT_PLAIN"].append(quads([[[x0, y0, w - .2], [x1, y1, w - .2], [x1, y1, -w + .2], [x0, y0, -w + .2]]], [[[0, 1], [(x1 - x0) / 8, 1], [(x1 - x0) / 8, 0], [0, 0]]]))
    for x in (-a + ramp, a - ramp):
        out["STAND_CONCRETE"].append(block([x - .6, -3, -w], [x + .6, top - .3, w]))
    for x in piers:
        out["STAND_CONCRETE"] += [block([x - .8, low - 1.3, -w + .2], [x + .8, low, w - .2], bottom=True), block([x - .7, -3, -1.7], [x + .7, low - 1.2, 1.7])]
    return out


def ramp_bridge(left, right, clear=6.0, wide=3.6, ramp=36.0):
    """A footbridge with closed sides whose long ramps run along the road."""
    out = {k: [] for k in ("STAND_CONCRETE", "STAND_FASCIA", "STAND_STEEL", "SIGNAL_YELLOW")}
    x = wide / 2
    out["STAND_CONCRETE"].append(block([-x, clear - .5, -left - wide], [x, clear, right + wide], bottom=True))
    for s in (-1, 1):
        out["STAND_FASCIA"].append(block([s * x - .08, clear - .5, -left], [s * x + .08, clear + 1.5, right], bottom=True))
        for z in np.arange(-left, right + .1, 3.0):
            out["STAND_STEEL"].append(beam([s * x, clear + 1.5, z], [s * x, clear + 3.0, z], .07))
        out["STAND_STEEL"].append(beam([s * x, clear + 3.0, -left], [s * x, clear + 3.0, right], .08))
    for z, way in ((-left - wide / 2, 1), (right + wide / 2, -1)):
        a, b = way * x, way * (x + ramp)
        for s in (-1, 1):
            q = z + s * wide / 2
            out["STAND_FASCIA"] += [beam([a, clear - .3, q], [b, -.2, q], .4)]
            out["STAND_STEEL"] += [beam([a, clear + h, q], [b, h, q], .07) for h in (.55, 1.1)]
            for t in np.linspace(0, .85, 6):
                p = a + (b - a) * t
                out["STAND_STEEL"] += [beam([p, clear * (1 - t), q], [p, clear * (1 - t) + 1.1, q], .06), beam([p, -2, q], [p, clear * (1 - t) - .3, q], .26)]
        c = [[a, clear, z - x], [b, 0, z - x], [b, 0, z + x], [a, clear, z + x]]
        out["SIGNAL_YELLOW"].append(both([c], [[[0, 0], [9, 0], [9, 1], [0, 1]]]))
    return out


def truss_walk(left, right, clear=8.0, wide=9.0, high=4.6, feet=()):
    """A broad walkway inside a white lattice tube with a flat roof, across the road along z."""
    out = {k: [] for k in ("STAND_FASCIA", "TRUSS", "STAND_STEEL", "STAND_CONCRETE", "STAND_ROOF", "DARK_STEEL")}
    x = wide / 2
    out["STAND_CONCRETE"].append(block([-x, clear - .4, -left], [x, clear, right], bottom=True))
    zs = np.linspace(-left, right, max(3, round((left + right) / 5)) + 1)
    for s in (-1, 1):
        for y in (clear - .2, clear + high):
            out["STAND_FASCIA"].append(beam([s * x, y, -left], [s * x, y, right], .42))
        for k, z in enumerate(zs):
            out["STAND_FASCIA"].append(beam([s * x, clear, z], [s * x, clear + high, z], .26))
            if k:
                p, q = (clear, clear + high) if k % 2 else (clear + high, clear)
                out["STAND_FASCIA"].append(beam([s * x, p, zs[k - 1]], [s * x, q, z], .2))
        for h in (.55, 1.1):
            out["STAND_STEEL"].append(beam([s * (x - .3), clear + h, -left], [s * (x - .3), clear + h, right], .07))
    for z in zs:
        out["STAND_FASCIA"].append(beam([-x, clear + high, z], [x, clear + high, z], .2))
    for z in feet:
        for s in (-1, 1):
            out["STAND_FASCIA"] += [beam([s * x, -3, z - 1.6], [s * x, clear - .3, z], .5), beam([s * x, -3, z + 1.6], [s * x, clear - .3, z], .5)]
    return out


def velodrome(c, corners, high=16.0):
    """An oval hall: a ring of leaning concrete walls and an open banked track inside."""
    p = np.array(corners, float)
    m, u, v = p.mean(0), (p[1] - p[0]) / 2, (p[2] - p[1]) / 2
    ground = float(c.land.height(m[None])[0])
    t = np.linspace(0, 2 * np.pi, 41)
    ring = lambda r, y: np.c_[(m + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v))[:, 0], np.full(41, ground + y), (m + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v))[:, 1]]
    for (r0, y0), (r1, y1), name in (((.92, -1), (1.0, high * .7), "STAND_BACK"), ((1.0, high * .7), (.97, high), "STAND_CONCRETE"), ((.97, high), (.74, 6.0), "STAND_CONCRETE"), ((.74, 6.0), (.62, 1.0), "PAVING")):
        a, b = ring(r0, y0), ring(r1, y1)
        s = np.arange(40) / 1.0
        c.add(name, both(np.stack([a[1:], a[:-1], b[:-1], b[1:]], 1), np.stack([np.c_[s, s * 0 + 1.4], np.c_[s + 1, s * 0 + 1.4], np.c_[s + 1, s * 0], np.c_[s, s * 0]], 1)))
    for k in range(0, 40, 2):
        a, b = ring(1.05, -1)[k], ring(1.0, high)[k]
        c.add("STAND_CONCRETE", beam(a, b, .9))
    c.built.append(Polygon(p).buffer(4))


# --- the houses round about ---
LOOKS = {"cnar": ("TOWN_3", "TOWN_4", "HALL_WALL"), "conade": ("TOWN_4", "GLASS_FRONT"), "warehouse": ("HALL_WALL",), "back_offic": ("GLASS_FRONT", "TOWN_3"), "back_corpo": ("GLASS_FRONT", "TOWN_4"), "back_color": ("TOWN_0", "TOWN_1", "TOWN_5"), "back_oldco": ("TOWN_4", "TOWN_2")}


def houses(c):
    off = unary_union([c.free.buffer(1.5), c.garages.buffer(2), c.pit.buffer(2)] + [s["shape"].buffer(1) for s in c.stands])
    count = 0
    for k, (kind, high, ring) in enumerate(c.measured.data.get("houses", [])):
        shape = Polygon(ring).buffer(0)
        middle = np.array(shape.representative_point().coords[0])
        if np.hypot(*(middle - c.land.centre)) > c.land.radius - 40:
            continue
        shape = shape.difference(off)
        for g in polygons(shape):
            if g.area < 12:
                continue
            g = Polygon(g.exterior).simplify(.4)
            y = float(np.percentile(c.land.height(np.array(g.exterior.coords)), 30))
            looks = next((v for n, v in LOOKS.items() if kind.startswith(n)), ("TOWN_3", "HALL_WALL"))
            look = looks[(k * 7 + int(abs(middle[0]))) % len(looks)]
            walls, _ = sc.house(np.array(g.exterior.coords), y, high, "flat", 4.0 if look == "GLASS_FRONT" else 3.0)
            for w in walls:
                v = w["vertices"]
                if look == "HALL_WALL":
                    v[:, 6] = v[:, 6] * 6 / 24 + k % 4 / 4
                    v[:, 7] = np.clip(v[:, 7] * 3.0 / high, 0, 1.0)
                elif look.startswith("TOWN"):
                    v[:, 6], v[:, 7] = v[:, 6] / 2, v[:, 7] / 4
                c.add(look, w)
            c.flat_shape(g, y + high, "ROOF_FLAT", .25)
            c.add("STAND_FASCIA", upright_walls(*(lambda s: (s[0], s[1], s[3], y + high - .1, y + high + .55))(next(ring_sides(g, 500))), 4.0))
            c.add("STAND_FASCIA", upright_walls(*(lambda s: (s[0], s[1], -s[3], y + high - .1, y + high + .55))(next(ring_sides(g, 500))), 4.0))
            c.built.append(g.buffer(3))
            count += 1
    print(f"  {count} measured houses")


def along(corners):
    p = np.array(corners, float)
    e = p[1] - p[0], p[2] - p[1]
    u, w = sorted(e, key=lambda v: -np.hypot(*v))
    return p[:4].mean(0), u / np.hypot(*u), np.hypot(*u), np.hypot(*w)


def set_down(c, make, corners, high, k):
    """Something drawn along x into a measured box, its front towards the road."""
    m, u, long, deep = along(corners)
    road = c.path[c.tree.query(m)[1]]
    look = np.array([-u[1], u[0]])
    look = look if look @ (road - m) > 0 else -look
    shape = Polygon(corners)
    for _ in range(12):
        if not shape.buffer(.3).intersects(c.free):
            break
        shape, m = shapely.affinity.translate(shape, *(-look)), m - look
    y = float(np.median(c.land.height(np.array(shape.exterior.coords))))
    c.drop(make(long, deep, high, k), *m, np.arctan2(*look), y)
    c.built.append(shape.buffer(2))


def build(c):
    """Everything of this place that is not a stand from the common list."""
    import shapely.affinity          # noqa: F401
    d = c.measured.data
    for name, step, levels in d.get("bowls", []):
        made = bowl(c, name, step, levels, "PAVED" if name == "stadium" else "STAND_BACK")
        if name == "stadium":
            arcade(c, made[1], made[0], made[3])
            stadium_roof(c, made[1], made[0], made[3])
        elif name == "stand4":
            shed_roof(c, made[1], made[0], made[3], 19.4, 13.0)
    for name, cell, start, grid in d.get("shells", []):
        star_roofs(c, cell, start, grid)
    for k, (name, corners, high) in enumerate(d.get("lodges", [])):
        if name.startswith("Large"):
            continue
        set_down(c, corner_stand if name == "Corner" else lodge, corners, high, k)
    for name, corners, high in d.get("halls", []):
        if name == "dome":
            dome(c, *np.array(corners).mean(0))
        elif name == "velodrome":
            velodrome(c, corners, high)
        elif name.startswith("main"):
            set_down(c, lambda long, deep, high, k: main_stand(long, True, k), corners, high, len(name))
    walks(c)
    houses(c)


def screen_wall(wide, low, high, foot=0.0):
    """A video wall on scaffolding."""
    out = {"LED_SCREEN": [], "TRUSS": [], "DARK_STEEL": []}
    a = wide / 2
    out["DARK_STEEL"].append(block([-a, low, -.35], [a, high, .1], bottom=True))
    out["LED_SCREEN"].append(quads([[[-a + .2, low + .2, .13], [a - .2, low + .2, .13], [a - .2, high - .2, .13], [-a + .2, high - .2, .13]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    for z in (-2.2, -.6):
        for x in np.linspace(-a, a, max(2, round(wide / 5) + 1)):
            out["TRUSS"].append(vn.truss([x, -1 + foot, z], [x, high + .5, z], .6))
        out["TRUSS"].append(vn.truss([-a, high + .4, z], [a, high + .4, z], .6))
    return {k: v for k, v in out.items() if v}


def walks(c):
    """Walkways high above the road: feet only where nobody drives."""
    for x0, z0, x1, z1, clear, high, wide in c.measured.data.get("walks", []):
        a, b = np.array([x0, z0]), np.array([x1, z1])
        m, long = (a + b) / 2, np.hypot(*(b - a))
        way = (b - a) / long
        feet = [t for t in np.arange(-long / 2 + 3, long / 2 - 2, 13.0) if not c.free.buffer(1.5).intersects(Point(m + way * t).buffer(wide / 2)) and not c.pit.buffer(4).contains(Point(m + way * t))]
        y = float(np.median(c.land.height(np.array([a, m, b]))))
        c.drop(truss_walk(long / 2, long / 2, clear, wide, high, feet), *m, np.arctan2(*way), y)
        for t in feet:
            c.built.append(Point(m + way * t).buffer(wide / 2 + 1))
