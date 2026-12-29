"""What stands over the road: slim gantries, cantilevers, footbridges with a picture across the
whole road, and the start lights on an arm. All run along z across the road (+z to the right), on
the road's level; low and high are heights above it. The shapes are drawn here; only positions and
sizes are measured."""
import numpy as np

import scenery as sc
import venue as vn

block, beam, truss = sc.block, vn.beam, vn.truss


def gantry(left, right, low, high, paint="DARK_STEEL", legs=("left", "right"), thick=0.5, lamps=False, frame="TRUSS"):
    """A flat box across the road on one or two lattice legs."""
    x = thick / 2
    out = {k: [] for k in {paint, frame, "STAND_CONCRETE", "STAND_STEEL", "DARK_STEEL", "LAMP_FACE"}}
    out[paint].append(block([-x, low, -left], [x, high, right], bottom=True))
    for y in (low, high):
        for s in (-x, x):
            out["STAND_STEEL"].append(beam([s, y, -left], [s, y, right], 0.1))
    for name, z in (("left", -left), ("right", right)):
        if name in legs:
            out[frame].append(truss([0, -1.5, z], [0, high + 0.15, z], 0.62))
            out["STAND_CONCRETE"].append(block([-0.75, -2, z - 0.75], [0.75, 0.35, z + 0.75]))
            if len(legs) == 1:          # one leg: a stay from its foot
                out["STAND_STEEL"].append(beam([0, low * 0.55, z], [0, low, z + (2.6 if name == "left" else -2.6)], 0.18))
        if lamps:
            q = z + (1.3 if name == "left" else -1.3)
            out["DARK_STEEL"].append(block([-x - 0.3, low + 0.25, q - 0.75], [-x, low + 1.35, q + 0.75], bottom=True))
    return {k: v for k, v in out.items() if v}


def lattice_gantry(left, right, low, high):
    """An open lattice box on four posts."""
    out = {"TRUSS": [truss([0, (low + high) / 2, -left], [0, (low + high) / 2, right], high - low)], "STAND_STEEL": [], "STAND_CONCRETE": []}
    x = (high - low) / 2
    for z in (-left, right):
        for s in (-x, x):
            out["STAND_STEEL"].append(beam([s, -2, z], [s, high, z], 0.24))
        out["STAND_STEEL"].append(beam([-x, low * 0.6, z], [x, low, z], 0.12))
        out["STAND_CONCRETE"].append(block([-x - 0.4, -2, z - (0.8 if z < 0 else 0.15)], [x + 0.4, 0.3, z + (0.15 if z < 0 else 0.8)]))
    return out


def board_bridge(left, right, low, high, board, paint, wide=3.4, wings=None, piers=(), mesh=True):
    """A white footbridge whose sides carry one painted face from board[0] to board[1].
    wings: height of the closed stair towers at both ends, None for a deck that simply runs on."""
    x, (a, b) = wide / 2, board
    out = {k: [] for k in ("STAND_FASCIA", "STAND_CONCRETE", "STAND_STEEL", "TRUSS", "FENCE_MESH", paint)}
    out["STAND_CONCRETE"].append(block([-x, low - 0.12, -left], [x, low + 0.25, right], bottom=True))
    for z in np.arange(-left + 1.5, right, 3.0):          # ribs below the deck
        out["STAND_FASCIA"].append(block([-x, low - 0.42, z - 0.12], [x, low - 0.1, z + 0.12], bottom=True))
    for s in (-1, 1):
        lo, hi = sorted((s * x, s * (x + 0.16)))
        out[paint].append(block([lo, low - 0.05, a], [hi, high, b], bottom=True))
        out["STAND_FASCIA"].append(block([lo, low - 0.05, -left], [hi, low + 1.25, a], bottom=True))
        out["STAND_FASCIA"].append(block([lo, low - 0.05, b], [hi, low + 1.25, right], bottom=True))
        for z0, z1 in ((-left, a), (b, right)):
            out["STAND_STEEL"].append(beam([s * x, high, z0], [s * x, high, z1], 0.09))
            for z in np.linspace(z0, z1, max(2, round((z1 - z0) / 2.6))):
                out["STAND_STEEL"].append(beam([s * x, low + 1.2, z], [s * x, high, z], 0.08))
        for z in piers:
            out["STAND_FASCIA"].append(beam([s * (x - 0.35), -2, z], [s * (x - 0.35), low, z], 0.5))
        if wings:          # the stairs climb in a closed panel beside the road
            for z, way in ((-left, -1), (right, 1)):
                out["STAND_FASCIA"] += [beam([s * x, -2, z], [s * x, wings, z], 0.3), beam([s * x, -2, z + way * 5.5], [s * x, wings * 0.35, z + way * 5.5], 0.3)]
                p = [[s * (x + 0.08), 0.1, z], [s * (x + 0.08), 0.1, z + way * 5.5], [s * (x + 0.08), wings * 0.35, z + way * 5.5], [s * (x + 0.08), wings, z]]
                out["STAND_FASCIA"] += [sc.quads([p, p[::-1]], [[[0, 1], [1.4, 1], [1.4, 0.4], [0, 0]], [[0, 0], [1.4, 0.4], [1.4, 1], [0, 1]]])]
    return {k: v for k, v in out.items() if v}


def arched_bridge(left, right, low, rise, panel=2.6, wide=4.2, pillars=(), paint="PANEL_BEIGE", stairs=1):
    """A covered bridge closed with concrete panels, gently arched, on round pillars; blue stairs at one end."""
    out = {k: [] for k in (paint, "STAND_CONCRETE", "STAND_BLUE", "STAND_STEEL")}
    x = wide / 2
    deck = lambda z: low + rise * (1 - ((right - z) / (left + right)) ** 2.6)          # climbs from the left and runs level over the road
    zs = np.linspace(-left, right, round((left + right) / 2.4) + 1)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        y0, y1, z1 = deck(z0), deck(z1), z1 - 0.05
        for s in (-1, 1):
            p = [[s * x, y0, z0], [s * x, y1, z1], [s * x, y1 + panel, z1], [s * x, y0 + panel, z0]]
            out[paint].append(sc.quads([p if s < 0 else p[::-1]], [[[0, 1], [.6, 1], [.6, 0], [0, 0]]]))
        for y, flip in ((0.0, False), (panel, True)):
            p = [[-x, y0 + y, z0], [x, y0 + y, z0], [x, y1 + y, z1], [-x, y1 + y, z1]]
            out["STAND_CONCRETE"].append(sc.quads([p[::-1] if flip else p], [[[0, 0], [1, 0], [1, .6], [0, .6]]]))
    for s in (-1, 1):
        out["STAND_CONCRETE"] += [beam([s * (x - .1), deck(a) - 0.1, a], [s * (x - .1), deck(b) - 0.1, b], 0.5) for a, b in zip(zs[:-1:3], [*zs[3::3], zs[-1]][:len(zs[:-1:3])])]
    for z in pillars:
        out["STAND_CONCRETE"] += [beam([0, -3, z], [0, deck(z) - 0.6, z], 1.0, sides=10), block([-x, deck(z) - 0.9, z - 0.5], [x, deck(z) - 0.2, z + 0.5], bottom=True)]
    z = right if stairs > 0 else -left
    top = deck(z)
    for k in range(int(top / 0.36)):          # two flights along the road
        run = k * 0.42 if k * 0.36 < top / 2 else top / 0.36 * 0.21
        a, side = (x + run, 1.0) if k * 0.36 < top / 2 else (x + top / 0.36 * 0.21 - (k - top / 0.72) * 0.42, 2.6)
        out["STAND_BLUE"].append(block([a, top - k * 0.36 - 0.1, z + stairs * side - 0.75], [a + 0.46, top - k * 0.36, z + stairs * side + 0.75], bottom=True))
    turn = x + top / 0.36 * 0.21
    for side in (0.25, 1.8, 3.4):
        for h in (0.1, 1.0):
            a, b = ((x, top), (turn, top / 2)) if side < 2 else ((turn, top / 2), (x, 0))
            out["STAND_BLUE"].append(beam([a[0], a[1] + h, z + stairs * side], [b[0], b[1] + h, z + stairs * side], 0.12))
        for a in (x + 0.3, turn):
            out["STAND_BLUE"].append(beam([a, -2, z + stairs * side], [a, top if a < turn else top / 2, z + stairs * side], 0.16))
    return out


def light_arm(mast, at, clear, paint="MAST_GREEN"):
    """A round mast beside the road (mast metres to the left) with an arm that carries the start lights, `at` metres right of the middle."""
    reach = at + 2.6
    return {paint: [beam([0, -2, -mast], [0, clear + 2.2, -mast], 0.42, sides=10), beam([0, clear + 0.95, -mast], [0, clear + 0.95, reach], 0.24, sides=8), beam([0, clear + 2.0, -mast], [0, clear + 1.0, -mast + 5.0], 0.12, sides=6)],
            "STAND_CONCRETE": [block([-0.8, -2, -mast - 0.8], [0.8, 0.3, -mast + 0.8])],
            "DARK_STEEL": [block([-0.18, clear - 0.12, at - 1.95], [0.16, clear + 1.55, at + 1.95], bottom=True)]}


def span(c, b):
    """A sold picture hung across the road: as many copies side by side as fill the face best, on both sides."""
    m = c.measured
    p, i = m.place([b["at"]], [0])[0], c.tree.query(m.place([b["at"]], [0])[0])[1]
    yaw, level = np.arctan2(-c.ahead[i, 1], c.ahead[i, 0]), float(c.heights[i])
    if b.get("start"):          # on the gantry with the start lights
        x = c.start_line + c.spec["start_over"][3]
        p, yaw, level = (x, 0.0), 0.0, float(c.road_y(x, 0.0))
    (a, z), (low, high), reach = b["across"], b["high"], b["reach"]
    shape = {"8:1": 8, "4:1": 4, "1:1": 1}[b.get("shape", "8:1")]
    wide, tall = z - a, high - low
    fits = lambda n: (min(tall, wide / n / shape)) ** 2 * n
    n = max(range(1, 7), key=fits)
    h = min(tall, wide / n / shape)
    w, y = h * shape, (low + high - h) / 2
    gap, nodes = (wide - n * w) / n, []
    for x, turn in ((-reach, 1), (reach, -1))[:1 if b.get("front") else 2]:
        cells = []
        for k in range(n):
            q = a + (k + 0.5) * (w + gap)
            cells.append([[x, y, q - turn * w / 2], [x, y, q + turn * w / 2], [x, y + h, q + turn * w / 2], [x, y + h, q - turn * w / 2]])
        nodes.append(sc.moved(sc.quads(cells, [[[0, 1], [1, 1], [1, 0], [0, 0]]] * n), p[0], level, p[1], yaw))
    c.slot(b["slot"], b.get("shape", "8:1"), b["place"], nodes)
    c.slots[b["slot"]]["tone"] = b.get("tone")


def hung(c, b):
    """Sold pictures on the faces of an oblique bridge: (left end, right end as the driver sees them, low, high), each on a painted board."""
    nodes, shape = [], 4
    for (x0, z0), (x1, z1), low, high in b["faces"]:
        wide, tall = np.hypot(x1 - x0, z1 - z0), high - low
        n = max(1, round(wide / tall / shape))
        h = min(tall, wide / n / shape)
        way = np.array([x1 - x0, z1 - z0]) / wide
        out = np.array([-way[1], way[0]])
        at = lambda t, y, d: [x0 + way[0] * t + out[0] * d, y, z0 + way[1] * t + out[1] * d]
        front = [at(0, low, 0), at(wide, low, 0), at(wide, high, 0), at(0, high, 0)]
        c.add(b["board"], sc.quads([front, front[::-1]], np.full((2, 4, 2), 0.3)))
        y, step = (low + high - h) / 2, wide / n
        cells = [[at(t - h * shape / 2, y, 0.06), at(t + h * shape / 2, y, 0.06), at(t + h * shape / 2, y + h, 0.06), at(t - h * shape / 2, y + h, 0.06)] for t in (np.arange(n) + 0.5) * step]
        nodes.append(sc.quads(cells, [[[0, 1], [1, 1], [1, 0], [0, 0]]] * n))
    c.slot(b["slot"], "4:1", b["place"], nodes)
    c.slots[b["slot"]]["tone"] = b.get("tone")
