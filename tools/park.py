"""Buildings of Parco Verdano that only stand there: the long steel stands of the main straight and the sound walls."""
import numpy as np
from shapely.geometry import LineString

import valle as vl
import venue as vn
from scenery import block, quads

beam = vn.beam


def deck(out, x0, x1, z0, z1, y0, y1, thick=0.3):
    """A flat roof from the front edge (z0, y0) back to (z1, y1): ribs below, sheet above."""
    a = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z1], [x0, y1, z1]]
    b = [[x, y - thick, z] for x, y, z in a]
    long, deep = (x1 - x0) / 8, abs(z1 - z0) / 8
    uv = [[0, 0], [long, 0], [long, deep], [0, deep]]
    out["STAND_ROOF"].append(quads([a, b[::-1]], [uv, uv[::-1]]))
    for x, s in ((x0, -1), (x1, 1)):
        side = [[x, y0 - thick, z0], [x, y1 - thick, z1], [x, y1, z1], [x, y0, z0]]
        out["STAND_FASCIA"].append(quads([side[::s]], [np.full((4, 2), 0.3)]))


def stairs(out, x, z, y, rows, pitch, rise, wide=1.1):
    """A painted flight between two blocks of seats."""
    for r in range(rows):
        h, d = y + r * rise + 0.03, z - r * pitch
        out["STAIR_YELLOW"].append(quads([[[x - wide / 2, h, d + 0.02], [x + wide / 2, h, d + 0.02], [x + wide / 2, h, d - pitch], [x - wide / 2, h, d - pitch]], [[x - wide / 2, h - rise, d + 0.03], [x + wide / 2, h - rise, d + 0.03], [x + wide / 2, h, d + 0.03], [x - wide / 2, h, d + 0.03]]], np.full((2, 4, 2), 0.3)))


def section(wide, low, high, top, roof, roof_back, seed, ends=(False, False), base=0.0):
    """One bay: a low block of `low` rows, a wall, a high block of `high` rows under a flat roof on columns."""
    out = {k: [] for k in ("STAND_CROWD", "STAND_CONCRETE", "STAND_ROOF", "STAND_STEEL", "DARK_STEEL", "STAND_BACK", "TRUSS", "STAND_FASCIA", "STAIR_YELLOW", "PEOPLE")}
    a = wide / 2
    y, z = base + 1.1, -0.3
    out["STAND_FASCIA"].append(block([-a, -1.2, -0.3], [a, y + 0.2, -0.12]))
    if low:
        vl.terrace(out, -a, a, z, y, low, 0.86, 0.34, seed)
        stairs(out, 0, z, y, low, 0.86, 0.34)
    front = z - low * 0.86 - 0.9
    up = max(top, y + low * 0.34 + 1.2)
    out["STAND_CONCRETE"].append(block([-a, y - 1.6, front - 0.2], [a, y + low * 0.34, front + 0.95], bottom=True))
    out["STAND_FASCIA"].append(block([-a, y + low * 0.34 - 0.1, front - 0.25], [a, up + 0.15, front - 0.1]))
    vl.rail(out, -a, a, up, front - 0.15)
    vl.rail(out, -a, a, y - 0.3, -0.15)
    start = front - 1.2
    out["STAND_CONCRETE"].append(block([-a, up - 0.4, start - 0.1], [a, up, front - 0.1], bottom=True))
    vl.terrace(out, -a, a, start, up + 0.3, high, 0.82, 0.48, seed + 1)
    stairs(out, -a + 0.7, start, up + 0.3, high, 0.82, 0.48)
    back, crest = start - high * 0.82, up + 0.3 + high * 0.48
    # Behind: a wall with windows, a gallery on top, stair towers under it.
    rear = [[a, 0.0, back - 0.5], [-a, 0.0, back - 0.5], [-a, crest + 1.2, back - 0.5], [a, crest + 1.2, back - 0.5]]
    v = (crest + 1.2) / 8
    out["STAND_BACK"].append(quads([rear], [[[0, v], [wide / 8, v], [wide / 8, 0], [0, 0]]]))
    out["STAND_FASCIA"].append(quads([rear[::-1]], [[[0, 0], [1, 0], [1, 1], [0, 1]]]))
    for x, s, is_end in ((-a, -1, ends[0]), (a, 1, ends[1])):
        if is_end:          # the open side: slanted plate under the seats
            side = [[x, -1, front], [x, up, front], [x, crest, back], [x, -1, back - 0.5]]
            out["STAND_FASCIA"].append(quads([side[::s], side[::-s]], [np.full((4, 2), 0.3)] * 2))
            for t in (0.0, 0.5, 1.0):
                out["STAND_STEEL"].append(beam([x + s * 0.12, up + 0.3 + (crest - up) * t, start + (back - start) * t], [x + s * 0.12, up + 1.4 + (crest - up) * t, start + (back - start) * t], 0.07, sides=4))
            out["STAND_STEEL"].append(beam([x + s * 0.12, up + 1.4, start], [x + s * 0.12, crest + 1.1, back], 0.08, sides=4))
    # The roof: columns in front and behind, a deep lattice along the front edge, one girder each bay.
    f, b = front + 0.55, back - 0.6
    y0, y1 = roof, roof_back
    deck(out, -a, a, front + 1.3, back - 1.4, y0, y1)
    out["STAND_FASCIA"].append(block([-a, y0 - 0.75, front + 1.3], [a, y0 + 0.12, front + 1.42], bottom=True))
    for x in (-a, 0.0) + ((a,) if ends[1] else ()):
        out["STAND_STEEL"] += [beam([x, -1, f], [x, y0 - 0.3, f], 0.24, sides=6), beam([x, crest - 2, b], [x, y1 - 0.2, b], 0.2, sides=6)]
        out["TRUSS"].append(vn.truss([x, y0 - 1.0, f], [x, y1 - 0.75, b], 0.9))
        out["STAND_STEEL"].append(beam([x, crest + 0.6, b], [x, y0 - 0.9 + (y1 - y0) * 0.55, (f + b) / 2], 0.12, sides=4))
    for t in (0.0, 0.5, 1.0):
        q = f + (b - f) * t
        out["TRUSS"].append(vn.truss([-a, y0 + (y1 - y0) * t - 0.85, q], [a, y0 + (y1 - y0) * t - 0.85, q], 0.8))
    if seed % 2 == 0:
        out["DARK_STEEL"].append(block([-0.6, y0 - 2.5, f - 0.5], [0.6, y0 - 1.75, f - 0.35], bottom=True))
    return {k: v for k, v in out.items() if v}


def bays(length, wide, make):
    n = max(1, round(length / wide))
    step = length / n
    return [(make(step, k, (k == 0, k == n - 1)), (k + 0.5) * step - length / 2) for k in range(n)]


def long_stand(length):
    """The stand opposite the pits: five rows at the bottom, fourteen above, a white roof 17 m high."""
    return bays(length, 15.0, lambda wide, k, ends: section(wide, 5, 14, 4.1, 16.9, 15.9, k, ends))


def low_stand(length):
    """The stand beside the last part of the straight: no low block, a roof 13 m high."""
    return bays(length, 15.0, lambda wide, k, ends: section(wide, 0, 11, 2.5, 13.4, 12.4, k + 1, ends))


def exit_stand(length):
    """A low building at the way out of the pits with seats on its roof under bare steel frames."""
    out = {k: [] for k in ("STAND_CROWD", "STAND_CONCRETE", "STAND_STEEL", "STAND_FASCIA", "DARK_STEEL", "TRUSS", "STAIR_YELLOW")}
    a = length / 2
    out["STAND_FASCIA"].append(block([-a, -1.0, -11.5], [a, 3.0, 0.0]))
    for x in np.arange(-a + 2.5, a - 2, 5.0):
        out["DARK_STEEL"].append(block([x - 1.7, 1.2, -0.02], [x + 1.7, 2.3, 0.05]))
    vl.terrace(out, -a, a, -0.8, 3.4, 7, 0.95, 0.4)
    for x in np.arange(-a + 11, a, 11.0):
        stairs(out, x, -0.8, 3.4, 7, 0.95, 0.4)
    vl.rail(out, -a, a, 3.0, -0.2)
    vl.rail(out, -a, a, 6.0, -7.8)
    n = max(2, round(length / 9))
    for k, x in enumerate(np.linspace(-a, a, n + 1)):
        out["STAND_STEEL"] += [beam([x, -1, 0.6], [x, 7.2, 0.6], 0.2, sides=6), beam([x, -1, -11.9], [x, 8.6, -11.9], 0.2, sides=6)]
        out["TRUSS"].append(vn.truss([x, 7.2, 0.6], [x, 8.6, -11.9], 0.7))
        if k < n:
            for y, z in ((7.2, 0.6), (8.0, -5.8), (8.6, -11.9)):
                out["STAND_STEEL"].append(beam([x, y, z], [x + length / n, y, z], 0.14, sides=4))
    return out


def small_stand(length):
    """The covered stands behind the back straight: one block of eight rows, a roof 10 m high."""
    return bays(length, 11.0, lambda wide, k, ends: section(wide, 0, 8, 2.2, 10.2, 9.4, k + 1, ends))


def build(c):
    """Sound walls: brown boards between steel posts, as they were measured."""
    count = 0
    for line in c.measured.data.get("panels", []):
        p = np.array(line, float)
        if len(p) < 2:
            continue
        way = LineString(p[:, :2])
        high = float(np.median(p[:, 2]))
        at = np.linspace(0, way.length, max(2, round(way.length / 5)) + 1)
        q = np.array([way.interpolate(d).coords[0] for d in at])
        y = c.land.height(q)
        faces, uv, posts = [], [], []
        for k in range(len(q) - 1):
            a, b = q[k], q[k + 1]
            box = [[a[0], y[k] - 0.6, a[1]], [b[0], y[k + 1] - 0.6, b[1]], [b[0], y[k + 1] + high, b[1]], [a[0], y[k] + high, a[1]]]
            t = [[at[k] / 3, high / 3], [at[k + 1] / 3, high / 3], [at[k + 1] / 3, 0], [at[k] / 3, 0]]
            d = (b - a) / max(np.hypot(*(b - a)), 1e-6) * 0.05          # two faces in one plane would flicker
            faces += [[[x - d[1], h, z + d[0]] for x, h, z in box], [[x + d[1], h, z - d[0]] for x, h, z in box][::-1]]
            uv += [t, t[::-1]]
        for a, h in zip(q, y):
            posts.append(block([a[0] - 0.12, h - 0.6, a[1] - 0.12], [a[0] + 0.12, h + high + 0.12, a[1] + 0.12]))
        c.add("SOUND_WALL", quads(faces, uv))
        for part in posts:
            c.add("DARK_STEEL", part)
        c.built.append(way.buffer(2.0))
        count += way.length
    print(f"  {count:.0f} m of sound walls")


def retaining(c):
    """Walls of cut stone that hold a slope: [x, z, foot, crest], heights above the first metre of the lap."""
    fronts = dict(zip(c.spec.get("retain_ground", ()), [w[3] for w in c.land.retained]))
    for n, row in enumerate(c.measured.data.get("retaining", [])):
        r = np.array(row, float)
        q, road = r[:, :2], c.heights[c.tree.query(c.measured.place([0], [0]))[1][0]]
        if n in fronts:          # just in front of the step in the ground
            d = np.gradient(q, axis=0)
            q = q + np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-6)[:, None] * fronts[n] * 0.36
        foot, crest = np.minimum(road + r[:, 2], c.land.height(q)) - 0.8, road + r[:, 3]
        at = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        faces, uv, caps = [], [], []
        for k in range(len(q) - 1):
            a, b = q[k], q[k + 1]
            box = [[a[0], foot[k], a[1]], [b[0], foot[k + 1], b[1]], [b[0], crest[k + 1], b[1]], [a[0], crest[k], a[1]]]
            t = [[at[k] / 4, -foot[k] / 4], [at[k + 1] / 4, -foot[k + 1] / 4], [at[k + 1] / 4, -crest[k + 1] / 4], [at[k] / 4, -crest[k] / 4]]
            d = (b - a) / max(np.hypot(*(b - a)), 1e-6) * 0.06          # the two faces stand a little apart, or they flicker
            back = [[x + d[1], y, z - d[0]] for x, y, z in box]
            box = [[x - d[1], y, z + d[0]] for x, y, z in box]
            faces += [box, back[::-1]]
            uv += [t, t[::-1]]
            caps.append(beam([a[0], crest[k], a[1]], [b[0], crest[k + 1], b[1]], 0.45, sides=4))
        c.add("STONE_WALL", quads(faces, uv))
        for part in caps:
            c.add("STAND_CONCRETE", part)
        c.built.append(LineString(q).buffer(1.5))
