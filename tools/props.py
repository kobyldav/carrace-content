"""What stands around a circuit on a race weekend: cranes, camera towers, aerials, tents, lorries.

The places come from "props" in maps/<key>.measured.json: [kind, x, z, direction
in degrees, length, width, height]. Everything is drawn here or in venue.py;
fronts look towards +z and lengths lie along x.
"""
import numpy as np
from shapely.geometry import Point, Polygon

import venue as vn
from scenery import block, moved, quads

beam = vn.beam


def crane(high=27.0):
    """A mobile crane on its legs with the telescope up, ready to lift a car over the barrier."""
    out = {"SIGNAL_ORANGE": [block([-6.2, 0.9, -1.3], [5.4, 1.7, 1.3], bottom=True), block([5.4, 0.8, -1.25], [7.4, 2.9, 1.25], bottom=True), block([-3.4, 1.7, -1.2], [1.2, 3.3, 1.2])],
           "DARK_STEEL": [block([5.9, 1.9, -1.28], [7.44, 2.7, 1.28]), block([-0.6, 1.75, 1.2], [1.1, 3.3, 2.0]), block([-4.6, 1.7, -1.1], [-3.4, 3.1, 1.1])]}
    for x in (-5.0, -3.6, 1.8, 3.2, 6.2):
        for z in (-1.15, 1.15):
            out["DARK_STEEL"].append(beam([x, 0.55, z - 0.2], [x, 0.55, z + 0.2], 1.05, sides=8))
    for x in (-5.6, 4.6):
        for s in (-1, 1):
            out["SIGNAL_ORANGE"] += [beam([x, 0.95, s * 1.2], [x, 0.95, s * 3.2], 0.3), beam([x, -0.2, s * 3.2], [x, 1.0, s * 3.2], 0.24)]
            out["DARK_STEEL"].append(block([x - 0.4, -0.3, s * 3.2 - 0.4], [x + 0.4, 0.12, s * 3.2 + 0.4]))
    a, b = np.array([-2.6, 3.1, 0]), np.array([4.8, high, 0])
    for k, size in enumerate((0.95, 0.76, 0.58)):
        out["SIGNAL_ORANGE"].append(beam(a + (b - a) * k / 3, a + (b - a) * (k + 1.05) / 3, size))
    out["DARK_STEEL"] += [beam([0.4, 2.8, 0], a + (b - a) * 0.27, 0.34), beam(b, b - [0, high * 0.45, 0], 0.05, sides=3), block([b[0] - 0.25, high * 0.55 - 0.6, -0.25], [b[0] + 0.25, high * 0.55, 0.25], bottom=True)]
    return out


def boom(high=5.5):
    """A television camera on a long arm beside the road."""
    return {"DARK_STEEL": [block([-0.7, -0.3, -0.7], [0.7, 0.3, 0.7]), beam([0, 0.2, 0], [0, 1.7, 0], 0.22), beam([-2.0, 1.1, 0], [4.4, high - 0.4, 0], 0.17), block([-2.6, 0.8, -0.3], [-1.8, 1.5, 0.3], bottom=True),
                           block([4.2, high - 1.1, -0.2], [4.7, high - 0.4, 0.2], bottom=True), block([4.6, high - 0.95, -0.1], [5.1, high - 0.65, 0.1], bottom=True), beam([-2.0, 1.2, 0], [0, 2.7, 0], 0.04, sides=3), beam([0, 2.7, 0], [4.4, high - 0.3, 0], 0.04, sides=3), beam([0, 1.6, 0], [0, 2.7, 0], 0.08, sides=4)]}


def antenna(high=15.0):
    """A lorry with a cabin of machines and an aerial mast with dishes."""
    out = {"STAND_FASCIA": [block([-4.6, 0.95, -1.25], [2.6, 3.7, 1.25], bottom=True), block([2.9, 0.6, -1.2], [4.9, 2.9, 1.2], bottom=True)], "DARK_STEEL": [block([-4.6, 0.6, -1.0], [4.4, 0.95, 1.0], bottom=True), block([3.6, 1.7, -1.23], [4.94, 2.6, 1.23])], "STAND_STEEL": []}
    for x in (-3.6, -2.4, 3.9):
        for z in (-1.05, 1.05):
            out["DARK_STEEL"].append(beam([x, 0.5, z - 0.18], [x, 0.5, z + 0.18], 0.95, sides=8))
    for k, size in enumerate((0.3, 0.22, 0.15)):
        out["STAND_STEEL"].append(beam([-3.9, 3.6 + (high - 3.6) * k / 3, 0], [-3.9, 3.6 + (high - 3.6) * (k + 1) / 3, 0], size))
    for x in (-1, 1):
        out["STAND_STEEL"].append(beam([-3.9, high * 0.7, 0], [-3.9 + x * 2.6, 0, x * 2.4], 0.04, sides=3))
    for y, s in ((high - 0.5, 1), (high - 1.7, -1)):
        a = np.linspace(0, 2 * np.pi, 9)
        ring = np.stack([-3.9 + 0.6 * np.cos(a), y + 0.6 * np.sin(a), np.full(9, s * 0.42)], 1)
        out["STAND_FASCIA"].append(quads([q for k in range(8) for q in ([[-3.9, y, s * 0.16], ring[k], ring[k + 1], [-3.9, y, s * 0.16]], [[-3.9, y, s * 0.16], ring[k + 1], ring[k], [-3.9, y, s * 0.16]])], np.full((16, 4, 2), 0.3)))
    return out


def flatbed(k=0):
    """A recovery lorry with an open bed; every second one carries a covered car."""
    paint = "SIGNAL_ORANGE" if k % 3 else "COAT_WHITE"
    out = {paint: [block([-3.9, 0.85, -1.15], [1.7, 1.1, 1.15], bottom=True), block([1.9, 0.55, -1.1], [3.8, 2.5, 1.1], bottom=True)], "DARK_STEEL": [block([-3.7, 0.5, -0.5], [3.4, 0.85, 0.5], bottom=True), block([2.7, 1.5, -1.13], [3.84, 2.25, 1.13]), block([1.6, 1.1, -1.1], [1.75, 2.1, 1.1])]}
    for x in (-2.6, 2.9):
        for z in (-0.95, 0.95):
            out["DARK_STEEL"].append(beam([x, 0.45, z - 0.17], [x, 0.45, z + 0.17], 0.88, sides=8))
    if k % 2:
        q = np.array([[-3.3, 1.1], [-3.2, 1.65], [-2.0, 1.75], [-1.5, 2.15], [-0.6, 2.1], [0.4, 1.6], [1.2, 1.45], [1.3, 1.1]])
        out["STAND_FASCIA"] = [quads([[[*a, 0.9], [*b, 0.9], [*b, -0.9], [*a, -0.9]][::-1] for a, b in zip(q, q[1:])], np.full((7, 4, 2), 0.2))]
        for z, s in ((0.9, 1), (-0.9, -1)):
            for a, b in zip(q[:-1], q[1:]):
                c = [[a[0], 1.1, z], [b[0], 1.1, z], [*b, z], [*a, z]]
                out["STAND_FASCIA"].append(quads([c[::s]], [np.full((4, 2), 0.2)]))
    return out


def pickup(k=0):
    """An open car of the marshals with a light bar."""
    paint = ("COAT_WHITE", "SIGNAL_ORANGE")[k % 2]
    out = {paint: [block([-2.6, 0.5, -0.92], [2.55, 1.05, 0.92], bottom=True), block([-0.35, 1.05, -0.86], [1.35, 1.78, 0.86])], "DARK_STEEL": [block([-0.4, 1.18, -0.88], [1.42, 1.62, 0.88]), block([-2.45, 1.0, -0.8], [-0.45, 1.07, 0.8])], "SIGNAL_ORANGE": [block([0.3, 1.78, -0.6], [0.55, 1.92, 0.6])]}
    for x in (-1.65, 1.7):
        for z in (-0.8, 0.8):
            out["DARK_STEEL"].append(beam([x, 0.38, z - 0.14], [x, 0.38, z + 0.14], 0.76, sides=8))
    return out


def loader(high=3.7):
    """A telescopic handler that lifts cars off the gravel; the arm looks to -x."""
    out = {"SIGNAL_ORANGE": [block([-1.9, 0.75, -0.75], [2.3, 1.5, 0.75], bottom=True), beam([2.0, 2.0, 0.35], [-3.4, max(high - 0.5, 1.6), 0.35], 0.38)],
           "DARK_STEEL": [block([-0.9, 1.5, -1.05], [0.7, 2.6, -0.1]), block([-3.8, max(high - 1.5, 0.6), -0.6], [-3.5, max(high - 0.4, 1.7), 1.2], bottom=True), beam([-3.7, max(high - 1.4, 0.7), 0.0], [-4.8, max(high - 1.4, 0.7), 0.0], 0.12), beam([-3.7, max(high - 1.4, 0.7), 0.7], [-4.8, max(high - 1.4, 0.7), 0.7], 0.12)]}
    for x in (-1.3, 1.6):
        for z in (-0.95, 0.95):
            out["DARK_STEEL"].append(beam([x, 0.6, z - 0.22], [x, 0.6, z + 0.22], 1.2, sides=8))
    return out


def umbrella():
    """A big sunshade above a table."""
    a = np.linspace(0, 2 * np.pi, 9)
    rim = np.stack([1.65 * np.cos(a), np.full(9, 2.15), 1.65 * np.sin(a)], 1)
    part = lambda keep: quads([q for k in range(8) if k % 2 == keep for q in ([rim[k + 1], rim[k], [0, 2.75, 0], [0, 2.75, 0]], [rim[k], rim[k + 1], [0, 2.75, 0], [0, 2.75, 0]])], np.full((8, 4, 2), 0.25))
    return {"COAT_RED": [part(0)], "COAT_WHITE": [part(1)], "DARK_STEEL": [beam([0, -0.2, 0], [0, 2.7, 0], 0.07, sides=4), block([-0.6, 0.7, -0.6], [0.6, 0.76, 0.6], bottom=True)]}


def speaker(high=7.7):
    """A slim pole with two loudspeakers."""
    return {"STAND_STEEL": [beam([0, -0.5, 0], [0, high, 0], 0.13, sides=5)], "DARK_STEEL": [block([s * 0.38 - 0.2, high - 1.0, -0.25], [s * 0.38 + 0.2, high - 0.2, 0.25], bottom=True) for s in (-1, 1)]}


def toilets(long=3.0):
    """Blue cabins in a row."""
    n = max(1, round(long / 1.4))
    out = {"COAT_BLUE": [], "STAND_FASCIA": []}
    for k in range(n):
        x = (k - (n - 1) / 2) * 1.4
        out["COAT_BLUE"].append(block([x - 0.58, -0.2, -0.6], [x + 0.58, 2.2, 0.6]))
        out["STAND_FASCIA"] += [block([x - 0.62, 2.2, -0.64], [x + 0.62, 2.42, 0.64], bottom=True), block([x - 0.4, 0.1, 0.6], [x + 0.4, 2.0, 0.63])]
    return out


def lift():
    """A scissor lift for the television people."""
    out = {"SIGNAL_ORANGE": [block([-1.3, 0.3, -0.7], [1.3, 1.0, 0.7], bottom=True), block([-1.3, 4.0, -0.7], [1.3, 4.15, 0.7], bottom=True)], "DARK_STEEL": []}
    for k in range(3):
        for z in (-0.6, 0.6):
            out["DARK_STEEL"] += [beam([-1.1, 1 + k, z], [1.1, 2 + k, z], 0.09), beam([1.1, 1 + k, z], [-1.1, 2 + k, z], 0.09)]
    for y in (4.6, 5.1):
        for z in (-0.68, 0.68):
            out["SIGNAL_ORANGE"].append(beam([-1.3, y, z], [1.3, y, z], 0.05, sides=3))
    return out


def pavilion(long=25.0, wide=14.0):
    """A white guest house of one floor with a terrace on its roof."""
    a, b = long / 2, wide / 2
    out = {"STAND_FASCIA": [block([-a, 3.3, -b], [a, 3.75, b], bottom=True), block([-a, -0.6, -b], [a, 0.2, b])], "GLASS_FRONT": [], "STAND_STEEL": [], "AWNING": [], "PEOPLE": []}
    for z, s in ((b - 1.0, 1), (-b + 1.0, -1)):
        out["GLASS_FRONT"].append(quads([[[-a + 1, 0.2, z], [a - 1, 0.2, z], [a - 1, 3.3, z], [-a + 1, 3.3, z]][::s]], [[[0, 1], [long / 6, 1], [long / 6, 0], [0, 0]][::s]]))
    for x, s in ((a - 1.0, -1), (-a + 1.0, 1)):
        out["GLASS_FRONT"].append(quads([[[x, 0.2, -b + 1], [x, 0.2, b - 1], [x, 3.3, b - 1], [x, 3.3, -b + 1]][::s]], [[[0, 1], [wide / 6, 1], [wide / 6, 0], [0, 0]][::s]]))
    for h in (0.5, 1.0):
        for z in (-b + 0.1, b - 0.1):
            out["STAND_STEEL"].append(block([-a, 3.75 + h, z - 0.03], [a, 3.8 + h, z + 0.03], bottom=True))
        for x in (-a + 0.1, a - 0.1):
            out["STAND_STEEL"].append(block([x - 0.03, 3.75 + h, -b], [x + 0.03, 3.8 + h, b], bottom=True))
    spots = np.stack([np.linspace(-a + 2, a - 2, 5), np.full(5, b - 1.2)], 1)
    out["PEOPLE"].append(vn.row_of_people(spots, np.full(5, 3.75), 1, 0.3))
    return vn.join({k: v for k, v in out.items() if v}, {k: [moved(p, x, 3.75, -1.0) for p in v] for x in (-a * 0.5, a * 0.5) for k, v in vn.marquee(5.5, 5.5, 2.4, 1.6).items()})


def tent_house(long, wide, high):
    """A long tent on posts with a ridge."""
    a, b = long / 2, wide / 2
    low, top = high * 0.6, high
    q = [[[-a, low, b], [a, low, b], [a, top, 0], [-a, top, 0]], [[a, low, -b], [-a, low, -b], [-a, top, 0], [a, top, 0]]]
    side = [[[-a, 0, -b], [-a, 0, b], [-a, low, b], [-a, low, -b]], [[a, 0, b], [a, 0, -b], [a, low, -b], [a, low, b]], [[a, 0, -b], [-a, 0, -b], [-a, low, -b], [a, low, -b]]]
    gable = [[[-a, low, -b], [-a, low, b], [-a, top, 0], [-a, top, 0]], [[a, low, b], [a, low, -b], [a, top, 0], [a, top, 0]]]
    faces = [f for c in q + side + gable for f in (c, c[::-1])]
    uv = np.tile([[0, 1], [1, 1], [0.7, 0.4], [0.3, 0.4]], (len(faces), 1, 1))
    return {"TENT": [quads(faces, uv)], "STAND_STEEL": [beam([x, -0.4, b], [x, low, b], 0.09, sides=4) for x in np.linspace(-a, a, max(2, round(long / 5) + 1))]}


def model(kind, k, long, wide, high):
    if kind == "crane":
        return crane(high - 1.5)
    if kind == "platform":
        return vn.camera_tower(high - 1.4)
    if kind == "marquee":
        return vn.join(vn.marquee(long, wide, 2.8, high - 2.8), {"STAND_FASCIA": [block([-long / 2 + 0.3, -0.3, -wide / 2 + 0.3], [long / 2 - 0.3, 0.12, wide / 2 - 0.3])]})
    if kind == "hospitality":
        return pavilion(long, wide)
    if kind == "tent":
        return tent_house(long, wide, high)
    if kind == "toilet":
        return toilets(long)
    if kind == "kiosk":
        return vn.stall(long, k)
    if kind == "lorry":          # these are drawn along z too
        return vn.transporter(*((0, 8), (5, 11), (8, 1), (9, 11))[k % 4])
    if kind == "suv":
        return vn.small_car("suv", (0, 1, 2, 3, 5)[k % 5])
    if kind == "firetruck":
        return vn.rescue_van(5, 3)
    if kind == "cabin":
        return vn.join(vn.cabin(k, long), {"STAND_STEEL": [block([x - 0.15, -0.6, -1.2], [x + 0.15, 0.1, 1.2]) for x in (-long * 0.35, long * 0.35)]})
    if kind == "container":
        return {("COAT_BLUE", "COAT_RED", "SIGNAL_ORANGE")[k % 3]: [block([-long / 2, 0, -1.25], [long / 2, 2.6, 1.25])]}
    if kind in ("ambulance", "van"):          # drawn along z: turned by the caller
        return vn.rescue_van(0, 5 if kind == "ambulance" else 3)
    if kind in ("pickup", "loader"):
        return pickup(k) if kind == "pickup" else loader(high)
    return {"boom": boom, "antenna": antenna, "umbrella": umbrella, "speaker": speaker, "lift": lift}.get(kind, lambda: flatbed(k))()


def place(c):
    """Set the measured things down, where neither the road, a barrier nor a building is in the way."""
    count = {}
    walls = [s["shape"].buffer(0.5) for s in c.stands] + [c.garages.buffer(1), c.road.buffer(3), c.pit.buffer(0.5)]
    rim = c.free.boundary
    for k, (kind, x, z, turn, long, wide, high) in enumerate(c.measured.data.get("props", [])):
        spot = Point(x, z)
        small = kind in ("speaker", "umbrella", "boom", "lift", "platform", "toilet")
        room = 0.6 if small else min(long, wide) / 2 + 0.3
        if c.free.contains(spot) and kind in ("van", "ambulance", "lorry", "suv", "firetruck", "container", "marquee", "tent") or any(w.distance(spot) < (room if not small else 0.2) for w in walls) or rim.distance(spot) < room or any(b.distance(spot) < room for b in c.built):
            continue
        near = c.path[c.tree.query([x, z])[1]] - [x, z]
        yaw = np.arctan2(*near) if kind in ("platform", "umbrella", "lift") else -np.radians(turn) + (np.pi / 2 if kind in ("van", "ambulance", "lorry", "suv", "firetruck") else 0)
        if kind == "boom" and np.cos(yaw) * near[0] - np.sin(yaw) * near[1] < 0:
            yaw += np.pi
        c.drop(model(kind, k, long, wide, high), x, z, yaw, float(c.surface([[x, z]])[0]))
        c.spots.append((np.array([x, z]), 1.5 if kind == "speaker" else max(long, wide) / 2 + 1))
        count[kind] = count.get(kind, 0) + 1
    print("  props", count)
