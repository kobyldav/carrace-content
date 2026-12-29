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


def arc(cx, cz, radius, y, a0, a1, n):
    return np.array([[cx + radius * np.sin(t), y, cz + radius * np.cos(t)] for t in np.linspace(a0, a1, n + 1)])


def shell(low, high, u=0.3):
    """The wall between two lines of the same number of points, seen from outside."""
    q = np.stack([low[:-1], low[1:], high[1:], high[:-1]], 1)
    k = np.arange(len(q)) * u
    return quads(q, np.stack([np.stack([k, k * 0 + 0.92], 1), np.stack([k + u, k * 0 + 0.92], 1), np.stack([k + u, k * 0 + 0.03], 1), np.stack([k, k * 0 + 0.03], 1)], 1))


def honour_stand(length):
    """The old main stand at the start line, 80 m with the offices beside it. x along the lap, z = 0 at the lowest step of the podium.
    Open seats over glass lodges, a white crest with a row of windows, the round cabin on top and the podium with two flights of stairs."""
    out = {k: [] for k in ("STAND_CROWD", "STAND_CONCRETE", "STAND_ROOF", "STAND_STEEL", "DARK_STEEL", "STAND_FASCIA", "STAIR_YELLOW", "GLASS_DARK", "TENT", "BOARD_NAVY", "PEOPLE", "TRUSS")}
    a, b, mid = -26.2, 40.0, 6.65
    full = lambda n: np.full((n, 4, 2), 0.3)
    both = lambda name, q: out[name].append(quads([q, q[::-1]], full(2)))
    # seats: two blocks of fourteen rows with the way down to the podium between them
    first, floor, rows, pitch, rise = -8.6, 5.5, 14, 0.66, 0.43
    for k, (x0, x1) in enumerate(((a, mid - 3.4), (mid + 3.4, b))):
        ways = (x0 + 0.7, (x0 + x1) / 2 + (-1.8, -3.4)[k], x1 - 0.7)
        for j in range(2):
            vl.terrace(out, ways[j] - 0.7 * (j == 0), ways[j + 1] + 0.7 * (j == 1), first, floor + rise, rows, pitch, rise, k * 2 + j + 3)
        for x in ways:
            stairs(out, x, first + 0.02, floor + rise, rows, pitch, rise, 1.4)
        out["STAIR_YELLOW"].append(block([x0, floor - 0.32, -7.62], [x1, floor + 0.02, -7.5], bottom=True))
        vl.rail(out, x0, x1, floor, -7.6)
    out["STAND_CONCRETE"].append(block([a, floor - 0.35, -9.0], [b, floor, -7.6], bottom=True))
    crest, back = floor + rise * rows, first - rows * pitch
    # the way down: a recess with a door, steps on both sides
    out["STAND_FASCIA"].append(block([mid - 3.4, floor - 0.3, -15.8], [mid + 3.4, 6.7, -9.0]))
    out["STAND_FASCIA"].append(block([mid - 3.4, 6.7, back], [mid + 3.4, crest + 0.2, -15.4]))
    out["DARK_STEEL"].append(block([mid - 0.7, 6.7, -15.45], [mid + 0.7, 8.9, -15.32]))
    for s in (-1, 1):
        for r in range(5):
            lo, hi = sorted((mid + s * 2.0, mid + s * 3.3))
            out["STAIR_YELLOW"].append(block([lo, 6.7, -11.6 - r * 0.7], [hi, 6.7 + (r + 1) * 0.43, -10.9 - r * 0.7]))
    # the crest: white wall, a row of windows, a flat roof that reaches over the last rows
    out["STAND_FASCIA"].append(block([a, crest, back - 0.35], [b, 12.95, back - 0.1]))
    out["STAND_FASCIA"].append(block([a, 14.35, back - 0.35], [b, 15.0, back - 0.1]))
    vl.glass(out, a, b, 12.95, 14.35, back - 0.2, "GLASS_DARK")
    for x in np.arange(a, b + 0.1, 1.65):
        out["STAND_FASCIA"].append(block([x - 0.09, 12.9, back - 0.2], [x + 0.09, 14.4, back - 0.08]))
    out["STAND_ROOF"].append(quads([[[a, 15.4, -10.4], [b, 15.4, -10.4], [b, 15.05, -22.4], [a, 15.05, -22.4]], [[a, 14.7, back], [b, 14.7, back], [b, 15.1, -10.4], [a, 15.1, -10.4]]], [[[0, 0], [8, 0], [8, 1.5], [0, 1.5]]] * 2))
    out["STAND_FASCIA"].append(block([a - 0.1, 15.05, -10.45], [b + 0.1, 15.5, -10.3], bottom=True))
    out["STAIR_YELLOW"].append(block([a - 0.1, 14.93, -10.44], [b + 0.1, 15.05, -10.31], bottom=True))
    vl.rail(out, a, b, 15.45, -10.5)
    # the building behind and below the seats
    rear = [[b, -1, -22.4], [a, -1, -22.4], [a, 15.05, -22.4], [b, 15.05, -22.4]]
    out["STAND_FASCIA"].append(quads([rear], full(1)))
    for h in (1.2, 4.6, 8.0, 11.4):
        vl.glass(out, a + 2, b - 2, h, h + 1.9, -22.46, "GLASS_DARK", True)
    for x, s in ((a, -1), (b, 1)):
        side = [[x, -1, -9.4], [x, floor, -8.6], [x, crest, back], [x, 15.05, back], [x, 15.05, -22.4], [x, -1, -22.4]]
        q = [[side[0], side[1], side[2], side[5]], [side[2], side[3], side[4], side[5]]]
        out["STAND_FASCIA"].append(quads([*q, *[k[::-1] for k in q]], full(4)))
        out["STAND_STEEL"].append(beam([x + s * 0.1, floor + 1.2, -8.6], [x + s * 0.1, crest + 1.1, back], 0.08))
        for t in np.linspace(0, 1, 8):
            y, z = floor + (crest - floor) * t, first + (back - first) * t
            out["STAND_STEEL"].append(beam([x + s * 0.1, y, z], [x + s * 0.1, y + 1.15, z], 0.06))
    out["DARK_STEEL"].append(block([a + 0.3, -1, -9.6], [b - 0.3, 5.0, -9.4]))
    # left: a glazed lounge under a sloping white roof with one cut corner; right: a white awning on posts
    lounge = [(-34.5, -9.4), (-32.0, -4.4), (-26.4, -2.0), (-1.7, -2.0), (-1.7, -9.4)]
    for (x0, z0), (x1, z1) in zip(lounge, lounge[1:]):
        n = max(1, round(np.hypot(x1 - x0, z1 - z0) / 1.55))
        u = n * 1.55 / 24
        out["GLASS_DARK"].append(quads([[[x0, 0.35, z0], [x1, 0.35, z1], [x1, 2.75, z1], [x0, 2.75, z0]]], [[[0, .92], [u, .92], [u, .03], [0, .03]]]))
        out["STAND_FASCIA"].append(quads([[[x0, -1, z0], [x1, -1, z1], [x1, 0.38, z1], [x0, 0.38, z0]]], full(1)))
        for t in np.linspace(0, 1, n + 1):
            x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            out["STAND_FASCIA"].append(block([x - 0.05, 0.3, z - 0.05], [x + 0.05, 2.8, z + 0.05]))
    slope = lambda x, z: [x, 2.8 + (-1.7 - z) * 0.31, z]
    both("TENT", [slope(-34.8, -9.5), slope(-32.3, -4.1), slope(-26.5, -1.7), slope(-26.5, -9.5)])
    both("TENT", [slope(-26.5, -1.7), slope(-1.6, -1.7), slope(-1.6, -9.5), slope(-26.5, -9.5)])
    for x0, x1 in ((-20.7, -14.7), (-8.7, -1.8)):
        both("TENT", [[x0, 2.25, -0.2], [x1, 2.25, -0.2], [x1, 2.8, -1.7], [x0, 2.8, -1.7]])
    x0, x1 = 16.3, b
    both("TENT", [[x0, 3.25, -1.8], [x1, 3.25, -1.8], [x1, 5.0, -8.8], [x0, 5.0, -8.8]])
    out["TENT"].append(block([x0, 2.8, -1.86], [x1, 3.3, -1.78], bottom=True))
    for x in np.arange(x0 + 0.6, x1, 4.15):
        out["STAND_FASCIA"] += [block([x - 0.16, -1, z - 0.16], [x + 0.16, y, z + 0.16]) for z, y in ((-2.7, 3.3), (-6.8, 4.4))]
    # the podium: round steps, a blue floor, glass behind, a white ring around it and a flight of stairs on each side
    half = np.pi / 2
    for k in range(5):
        r, y = 4.9 - k * 0.36, 0.18 * (k + 1)
        out["STAND_FASCIA"].append(shell(arc(mid, -5.2, r, y - 0.18 - (k == 0), -half, half, 20), arc(mid, -5.2, r, y, -half, half, 20)))
        out["STAND_CONCRETE"].append(shell(arc(mid, -5.2, r, y, -half, half, 20), arc(mid, -5.2, r - 0.37, y, -half, half, 20)))
    out["BOARD_NAVY"].append(shell(arc(mid, -5.2, 3.2, 0.92, -half, half, 20), arc(mid, -5.2, 0.02, 0.92, -half, half, 20)))
    out["BOARD_NAVY"].append(quads([[[mid - 3.2, 0.92, -5.2], [mid + 3.2, 0.92, -5.2], [mid + 3.2, 0.92, -9.3], [mid - 3.2, 0.92, -9.3]]], full(1)))
    vl.glass(out, mid - 3.4, mid + 3.4, 0.92, 5.0, -9.2, "GLASS_DARK")
    for k, (x, high) in enumerate(((-1.7, 0.45), (0, 0.75), (1.7, 0.3))):
        out["STAND_FASCIA"].append(block([mid + x - 0.8, 0.92, -7.4], [mid + x + 0.8, 0.92 + high, -6.4]))
    ring = [(mid - 2.9, 0.3), (mid - 6.3, 3.0), (mid - 3.4, 5.3), (mid + 3.4, 5.3), (mid + 6.3, 3.0), (mid + 2.9, 0.3)]
    for (p, y0), (q, y1) in zip(ring, ring[1:]):
        out["STAND_FASCIA"].append(beam([p, y0, -5.4], [q, y1, -5.4], 0.42))
        out["STAND_FASCIA"].append(beam([p, y0, -7.0], [q, y1, -7.0], 0.3))
        for h in (0.6, 1.1):
            out["STAND_STEEL"].append(beam([p, y0 + h, -5.3], [q, y1 + h, -5.3], 0.06))
        for t in np.linspace(0, 1, 6):
            x, y = p + (q - p) * t, y0 + (y1 - y0) * t
            out["STAND_STEEL"].append(beam([x, y, -5.3], [x, y + 1.1, -5.3], 0.05))
            if abs(y1 - y0) > 1 and t < 1:
                out["STAND_CONCRETE"].append(block([min(x, x + (q - p) / 5), y + (y1 - y0) / 10 - 0.05, -7.0], [max(x, x + (q - p) / 5), y + (y1 - y0) / 10 + 0.05, -5.5], bottom=True))
    out["STAND_FASCIA"].append(block([mid - 3.5, 5.15, -9.2], [mid + 3.5, 5.45, -5.3], bottom=True))
    for s in (-1, 1):
        lo, hi = sorted((mid + s * 6.2, mid + s * 8.4))
        out["STAND_CONCRETE"].append(block([lo, 2.95, -7.4], [hi, 3.15, -5.0], bottom=True))
        vl.rail(out, lo, hi, 3.15, -5.0)
        out["STAND_FASCIA"].append(block([mid + s * 8.0 - 0.15, -1, -6.3], [mid + s * 8.0 + 0.15, 3.0, -6.0]))
    # the curved neck and the round cabin on the roof
    neck = np.array([[-16.6, 11.6], [-17.0, 13.0], [-15.6, 14.4], [-13.4, 15.0], [-10.0, 15.2]])
    for (z0, y0), (z1, y1) in zip(neck, neck[1:]):
        both("STAND_FASCIA", [[mid - 3.4, y0, z0], [mid + 3.4, y0, z0], [mid + 3.4, y1, z1], [mid - 3.4, y1, z1]])
    out["STAND_FASCIA"].append(shell(arc(mid, -12.0, 3.55, 15.1, -np.pi, np.pi, 28), arc(mid, -12.0, 3.55, 15.7, -np.pi, np.pi, 28)))
    out["GLASS_DARK"].append(shell(arc(mid, -12.0, 3.4, 15.7, -np.pi, np.pi, 28), arc(mid, -12.0, 3.4, 17.5, -np.pi, np.pi, 28), 1 / 28))
    for t in np.linspace(-np.pi, np.pi, 28, endpoint=False):
        x, z = mid + 3.45 * np.sin(t), -12.0 + 3.45 * np.cos(t)
        out["STAND_FASCIA"].append(beam([x, 15.6, z], [x, 17.6, z], 0.1))
    out["STAND_FASCIA"].append(shell(arc(mid, -12.0, 3.7, 17.5, -np.pi, np.pi, 28), arc(mid, -12.0, 3.7, 17.9, -np.pi, np.pi, 28)))
    out["STAND_ROOF"].append(shell(arc(mid, -12.0, 3.7, 17.9, -np.pi, np.pi, 28), arc(mid, -12.0, 0.02, 17.95, -np.pi, np.pi, 28)))
    # lattice masts on the roof
    for x, z in ((-16.6, -12.0), (-7.6, -21.6), (11.0, -21.4), (19.2, -20.2), (31.4, -12.6)):
        out["TRUSS"].append(vn.truss([x, 15.2, z], [x, 26.4, z], 0.5))
        for s in (-1, 1):
            out["STAND_STEEL"].append(beam([x + s * 1.6, 15.2, z - 0.8], [x, 19.0, z], 0.08))
            out["STAND_FASCIA"].append(block([x + s * 0.35 - 0.14, 23.6, z - 0.1], [x + s * 0.35 + 0.14, 25.8, z + 0.1], bottom=True))
    # the offices beside it: two floors on tall posts, joined by a stair tower
    x0, x1, z0, z1 = -39.0, a, -22.7, -18.4
    out["STAND_FASCIA"].append(block([x0, 9.6, z0], [x1, 15.1, z1], bottom=True))
    for h in (10.6, 13.0):
        vl.glass(out, x0 + 0.4, x1 - 0.4, h, h + 1.2, z1 + 0.04, "GLASS_DARK")
        for x in np.arange(x0 + 0.4, x1, 2.1):
            out["STAND_FASCIA"].append(block([x - 0.12, h - 0.05, z1], [x + 0.12, h + 1.25, z1 + 0.09]))
    for x in (x0 - 0.2, -34.3, -32.0, -29.7):
        out["STAND_CONCRETE"] += [block([x - 0.2, -1, z - 0.2], [x + 0.2, 9.6, z + 0.2]) for z in (z0 + 0.4, z1 - 0.4)]
    for x in (-35.4, -34.0, -30.7, -27.4):
        out["DARK_STEEL"].append(block([x - 0.5, 15.1, -20.5], [x + 0.5, 15.7, -19.8]))
    for k in range(3):
        y = k * 3.0
        out["STAND_CONCRETE"].append(block([-29.4, y + 2.7, -18.2], [a, y + 2.9, -15.4], bottom=True))
        vl.rail(out, -29.4, a, y + 2.9, -15.4)
        out["STAND_STEEL"].append(beam([-29.4, y, -15.6], [a, y + 2.8, -15.6], 0.2))
    return [({k: v for k, v in out.items() if v}, 0.0)]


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
        c.add("BOARD_GREEN" if n in c.spec.get("retain_green", ()) else "STONE_WALL", quads(faces, uv))
        for part in caps:
            c.add("STAND_CONCRETE", part)
        c.built.append(LineString(q).buffer(1.5))
