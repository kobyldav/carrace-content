"""Buildings of the marina circuit: stands of two tiers under peaked membranes, the hotel under its net of panels,
the lattice tower, houses along the quay, the yacht club. All drawn here; sizes follow the real place.

Stands lie along x and look towards +z with the front edge at z = 0, like venue.stand().
"""
import numpy as np
from PIL import Image, ImageDraw
import shapely
from shapely.geometry import Polygon, box

import oasis
import venue as vn
from alpine import add, face, seat_rows
from oasis import cloth
from scenery import block, quads, shade

BAY = 20.1


# --- pictures ---
def net(seed=111):
    """White panels in a net of diamonds, dark sky between them; a tile is 16 m."""
    size, n = 1024, 8
    y, x = np.mgrid[:size, :size] * n / size
    fx, fy = np.abs(x % 1 - 0.5), np.abs(y % 1 - 0.5)
    rng = np.random.default_rng(seed)
    tone = rng.uniform(0.93, 1.0, (n, n))[y.astype(int) % n, x.astype(int) % n]
    out = np.zeros((size, size, 3))
    out[...] = np.array((206, 210, 214)) * tone[..., None]
    seam = np.maximum(fx, fy) > 0.468
    out[seam] = (104, 112, 122)
    joint = (fx > 0.42) & (fy > 0.42)
    out[joint] = (74, 82, 92)
    return Image.fromarray(np.uint8(out))


def bands(seed=112):
    """The house below the net: floors of dark glass with white decks and glass rails; a tile is 8 m, two floors."""
    image = Image.new("RGB", (512, 512), (26, 34, 44))
    pen = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    for f in range(2):
        y = f * 256
        for x in range(0, 512, 64):
            c = rng.uniform(0.8, 1.35)
            pen.rectangle([x + 3, y + 56, x + 61, y + 200], fill=(int(24 * c), int(34 * c), int(46 * c)))
        pen.rectangle([0, y, 512, y + 54], fill=(196, 198, 200))
        pen.rectangle([0, y + 50, 512, y + 54], fill=(120, 124, 128))
        pen.rectangle([0, y + 200, 512, y + 255], fill=(104, 134, 142))
        for x in range(0, 512, 128):
            pen.line([x, y + 200, x, y + 255], fill=(190, 196, 200), width=3)
    return shade(image, seed, 0.03, (1, 30))


def triangles(seed=113):
    """White triangles on a dark shaft; a tile is 8 m."""
    image = Image.new("RGB", (512, 512), (36, 40, 46))
    pen = ImageDraw.Draw(image)
    for row in range(4):
        for k in range(-1, 5):
            x, y = k * 128 + (64 if row % 2 else 0), row * 128
            pen.polygon([(x + 10, y + 120), (x + 118, y + 120), (x + 64, y + 10)], fill=(206, 208, 210))
            pen.polygon([(x + 74, y + 8), (x + 182, y + 8), (x + 128, y + 116)], fill=(194, 197, 200))
    return shade(image, seed, 0.03, (1, 20))


def render(colour, seed, force=0.045):
    return shade(Image.new("RGB", (256, 256), colour), seed, force, (1, 6, 40))


def villa_wall(colour=(202, 184, 152), seed=114):
    """Two floors of a plastered house: doors and blue glass, a balcony; a tile is 8 m by 8 m."""
    image = render(colour, seed).resize((512, 512))
    pen = ImageDraw.Draw(image)
    glass, frame = (44, 66, 80), (226, 222, 212)
    for x, y, w, h in ((40, 40, 70, 130), (170, 40, 110, 130), (350, 40, 60, 130), (440, 60, 40, 80), (30, 300, 120, 190), (200, 300, 70, 190), (320, 300, 140, 190)):
        pen.rectangle([x - 5, y - 5, x + w + 5, y + h + 5], fill=frame)
        pen.rectangle([x, y, x + w, y + h], fill=glass)
        for k in range(1, max(2, w // 40)):
            pen.line([x + k * w // max(2, w // 40), y, x + k * w // max(2, w // 40), y + h], fill=frame, width=4)
    pen.rectangle([0, 252, 512, 262], fill=tuple(int(c * 0.72) for c in colour))
    return image


def images():
    own = {k: v for k, v in oasis.images().items() if k in ("WHITE_STEEL", "LAMP_RACK", "SCREEN_FACE")}
    return {**own, "MEMBRANE": (shade(Image.new("RGB", (256, 256), (210, 204, 188)), 93, 0.03, (1, 40)), None, 0.75, 2500), "MEMBRANE_UNDER": (shade(Image.new("RGB", (256, 256), (176, 148, 106)), 94, 0.05, (1, 40)), None, 0.9, 2500), "HOTEL_NET": (net(), None, 0.5, 6000), "HOTEL_FLOORS": (bands(), None, 0.4, 2500),
            "TOWER_NET": (triangles(), None, 0.6, 2500), "PLASTER": (render((190, 172, 142), 115), None, 0.95, 900), "PLASTER_WHITE": (render((198, 198, 194), 116, 0.014), None, 0.9, 1500),
            "VILLA": (villa_wall(), None, 0.9, 700), "SEATS_SAND": (seat_rows((190, 174, 142), 117), None, 0.8, 500), "SEATS_BLUE": (seat_rows((96, 150, 176), 118), None, 0.8, 500)}


# --- stands ---
def seating(out, half, first, z0, rows, turn, pitch=0.85, rise=0.45):
    """Rows of sand-coloured seats with people in some blocks, two stairs in a bay."""
    top, back = first + rows * rise, z0 - rows * pitch
    crowd = np.random.default_rng(turn * 13 + rows)
    edges = np.linspace(-half, half, 3)
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        name = "SEATS_BLUE" if (turn + k) % 5 == 0 else "SEATS_SAND"
        a, b = a + 0.5, b - 0.5
        w = (b - a) / 8
        add(out, name, quads([[[a, first, z0], [b, first, z0], [b, top, back], [a, top, back]]], [[[0, rows / 8], [w, rows / 8], [w, 0], [0, 0]]]))
        if crowd.random() < 0.85:
            cards, uv = [], []
            for r in range(rows):
                y, z, v, shift = first + r * rise, z0 - r * pitch, (r * 7 % 4) / 4, r * 5 / 32 + turn * 0.21
                cards.append([[a, y + 0.02, z - 0.32], [b, y + 0.02, z - 0.32], [b, y + 1.06, z - 0.5], [a, y + 1.06, z - 0.5]])
                uv.append([[a / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.004], [a / 16 + shift, v + 0.004]])
            add(out, "STAND_CROWD", quads(cards, uv))
    for x in edges:
        x0, x1 = max(-half, x - 0.5), min(half, x + 0.5)
        add(out, "STAND_CONCRETE", quads([[[x0, first + 0.02, z0], [x1, first + 0.02, z0], [x1, top + 0.02, back], [x0, top + 0.02, back]]], [[[0, rows / 4], [0.25, rows / 4], [0.25, 0], [0, 0]]]))
        add(out, "STAND_STEEL", vn.beam([x, first + 0.95, z0], [x, top + 0.95, back], 0.06, sides=3))
    return top, back


def glazed(out, half, y0, y1, z, wide=4.6):
    """A wall of lounges: dark glass between pale piers."""
    add(out, "GLASS_CURTAIN", quads([[[-half, y0, z], [half, y0, z], [half, y1, z], [-half, y1, z]]], [[[0, 1], [2 * half / 6, 1], [2 * half / 6, 0], [0, 0]]]))
    for x in np.arange(-half + wide / 2, half, wide):
        add(out, "PLASTER", block([x - 0.45, y0, z], [x + 0.45, y1, z + 0.5]))


def peaked(half, front, back, crest, front_y, back_y, high, foot, left=True, right=True):
    """One bay of the roof: a cloth drawn up to a point, its rim hollow between the masts, its back drawn down to the ground as a triangle."""
    x = np.linspace(-half, half, 11)
    s = np.array([0.0, 0.16, 0.32, 0.46, 0.56, 0.7, 0.86, 1.0])
    away = np.abs(x) / half
    hollow = 1.5 * np.sin(np.pi * np.abs(x) / half) * 0.6
    z = [back + (front - e - back) * s for e in hollow]
    rows = []
    for i, row in enumerate(z):
        line = np.where(row > crest, front_y + (high - front_y) * 0.42 * ((front - row) / (front - crest)) ** 1.2, back_y + (high - back_y) * 0.42 * ((row - back) / (crest - back)) ** 1.2)
        rows.append(line + (high - front_y) * 0.58 * np.exp(-np.hypot(x[i], row - crest) / 4.2) + 1.0 * (1 - away[i]) * np.exp(-np.abs(row - crest) / 9))
    out = cloth(x, z, np.array(rows))
    skin = out.pop("MEMBRANE")          # white cloth above, sand-coloured lining below
    out["MEMBRANE"], out["MEMBRANE_UNDER"] = [], []
    for p in skin:
        half_way = len(p["vertices"]) // 2          # the lower layer comes first
        low = p["faces"][:, 0] < half_way
        out["MEMBRANE_UNDER"].append({**p, "vertices": p["vertices"][:half_way], "faces": p["faces"][low]})
        out["MEMBRANE"].append({**p, "vertices": p["vertices"][half_way:], "faces": p["faces"][~low] - half_way})
    tip = back - 5.2
    for sign in (1, -1):
        c = np.array([[-half, back_y, back], [half, back_y, back], [0, foot, tip], [0, foot, tip]])
        c = c if sign < 0 else c[[1, 0, 2, 3]]
        out["MEMBRANE"].append(quads([c], [c[:, :2] / 8]))
    out["WHITE_STEEL"] = [vn.beam([-half, back_y, back], [0, foot, tip], 0.16, sides=3), vn.beam([half, back_y, back], [0, foot, tip], 0.16, sides=3)]
    return out


def stand_bay(wide, k, lift=0.0, gate=False, ends=(False, False), upper=True):
    """One bay of a big stand: seats, a floor of lounges, a second tier, lounges, the roof on its raking columns."""
    out, half = {}, wide / 2
    first = 3.4 + lift
    add(out, "STAND_CONCRETE", block([-half, -3, -1.0], [half, first - 0.4, -0.2]))
    add(out, "STAND_CONCRETE", block([-half, first - 0.7, -2.0], [half, first - 0.4, -0.2], bottom=True))
    for h in (0.2, 0.55, 0.9):
        add(out, "STAND_STEEL", block([-half, first - 0.4 + h, -0.3], [half, first - 0.35 + h, -0.24], bottom=True))
    a, za = seating(out, half, first, -1.9, 12, k)
    glazed(out, half, a, a + 3.2, za - 0.1)
    add(out, "PLASTER", block([-half, a + 3.1, -31.0], [half, a + 3.9, za + 2.6], bottom=True))
    b, zb = seating(out, half, a + 4.3, za + 1.6, 7 if upper else 4, k + 3)
    for h in (0.3, 0.65, 1.0):
        add(out, "STAND_STEEL", block([-half, a + 3.9 + h, za + 2.4], [half, a + 3.95 + h, za + 2.46], bottom=True))
    glazed(out, half, b, b + 3.4, zb - 0.1)
    add(out, "DARK_STEEL", block([-half, b + 3.4, zb - 1.0], [half, b + 5.2, zb - 0.3], bottom=True))
    top = b + 5.2
    # its back: plaster with dark gates below
    add(out, "PLASTER", block([-half, -3, -31.0], [half, top, -30.4]))
    face(out, "GARAGE_INSIDE", [[half * 0.42, -0.3, -31.05], [-half * 0.42, -0.3, -31.05], [-half * 0.42, 3.4, -31.05], [half * 0.42, 3.4, -31.05]], 6.0)
    for s, end in ((-1, ends[0]), (1, ends[1])):
        if end:
            for q in ([[0, -3, -0.4], [0, -3, -31], [0, a + 4, -31], [0, first - 0.4, -0.4]], [[0, first, -1.9], [0, first - 0.4, -31], [0, a + 1.0, -31], [0, a + 1.0, za]], [[0, a + 3.5, za + 2.6], [0, a + 3.5, -31], [0, top, -31], [0, top, zb]]):
                q = [[s * half, y, z] for _, y, z in q]
                face(out, "PLASTER", q, 6.0, both=True)
    front_y, back_y, high = top + 1.4, top + 2.6, top + 9.6 + (4.4 if gate else 0)
    roof = peaked(half, 1.0, -31.5, -16.5, front_y, back_y, high, 2.4 + lift * 0.4)
    steel = roof["WHITE_STEEL"]
    steel += [vn.beam([0, high - 0.4, -16.5], [0, high + (9 if gate else 2.2), -16.5], 0.26, sides=6), vn.beam([0, b + 5, zb - 1], [0, high - 0.6, -16.5], 0.5)]
    for x in (-half + 0.35, half - 0.35):          # raking arms that hold the front rim
        steel += [vn.beam([x, a + 4, za - 1], [x, front_y + 1.6, -9.5], 0.5), vn.beam([x, front_y + 1.6, -9.5], [x, front_y - 0.1, 0.8], 0.34), vn.beam([x, front_y + 1.6, -9.5], [x, back_y - 0.2, -31], 0.34)]
        steel += [vn.beam([x, front_y + 0.6, -5], [0, high - 3.2, -16.0], 0.2), vn.beam([x, b + 5, zb - 1], [0, high - 3.4, -16.5], 0.22)]
    steel.append(vn.beam([-half, front_y - 0.5, -0.6], [half, front_y - 0.5, -0.6], 0.2))
    for x in np.linspace(-3.2, 3.2, 6):          # lamps under the rim
        add(out, "LAMP_RACK", block([x - 0.45, front_y - 1.0, -0.9], [x + 0.45, front_y - 0.3, -0.45], bottom=True))
        add(out, "LAMP_FACE", quads([[[x - 0.4, front_y - 0.95, -0.42], [x + 0.4, front_y - 0.95, -0.42], [x + 0.4, front_y - 0.35, -0.42], [x - 0.4, front_y - 0.35, -0.42]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    return vn.join(out, roof)


def wedged(parts, reach):
    """A bay of a stand round a bend: narrow in front, wide at the back; reach is the distance from its front to the middle of the bend."""
    for pieces in parts.values():
        for p in pieces:
            p["vertices"][:, 0] *= np.maximum(1 - p["vertices"][:, 2] / reach, 0.2)
    return parts


def bend(lift, wide, reach):
    return lambda length: [(wedged(stand_bay(wide, 1, lift, ends=(False, False)), reach), 0.0)]


def grandstand(lift=0.0, bay=BAY, gates=(), upper=True, open_ends=(True, True)):
    def make(length):
        n = max(1, round(length / bay))
        wide = length / n
        return [(stand_bay(wide, k, lift, k in gates, (k == 0 and open_ends[0], k == n - 1 and open_ends[1]), upper), -length / 2 + (k + 0.5) * wide) for k in range(n)]
    return make


def low_stand(length, bay=15.2):
    """The stand by the hairpin: one tier under a flat row of small points."""
    n = max(1, round(length / bay))
    wide = length / n
    out = []
    for k in range(n):
        part, half = {}, wide / 2
        add(part, "STAND_CONCRETE", block([-half, -3, -1.0], [half, 3.6, -0.2]))
        top, back = seating(part, half, 4.0, -1.9, 21, k)
        add(part, "PLASTER", block([-half, -3, back - 0.7], [half, top + 3.2, back - 0.1]))
        for x, end in ((-half, k == 0), (half, k == n - 1)):
            if end:
                face(part, "PLASTER", [[x, -3, -0.4], [x, -3, back - 0.4], [x, top, back - 0.4], [x, 3.6, -0.4]], 6.0, both=True)
        roof = peaked(half, 1.0, back - 1.0, back / 2 - 1, top + 4.2, top + 4.6, top + 10.2, 2.4)
        for x in (-half + 0.3, half - 0.3):
            roof["WHITE_STEEL"] += [vn.beam([x, -1, back - 0.8], [x, top + 4.4, back - 0.8], 0.4), vn.beam([x, top + 1, back - 0.8], [x, top + 4.1, 0.6], 0.3)]
        roof["WHITE_STEEL"].append(vn.beam([0, top + 4, back / 2 - 1], [0, top + 12.5, back / 2 - 1], 0.24))
        out.append((vn.join(part, roof), -length / 2 + (k + 0.5) * wide))
    return out


# --- the hotel ---
# One ring of the net every 15 degrees: outline of the opening, of the widest line and of the lower rim, as shares of
# the half axes, with the heights of the last two. Read off the real shape, smoothed when built.
EAST = dict(centre=(69, 297), axes=(22, 71), top=(39.2, 39.6, 39.9, 40.6, 41.0, 41.4, 41.6, 41.7, 41.6, 41.6, 41.8, 42.1, 42.2, 42.3, 42.4, 42.4, 42.3, 42.2, 41.8, 41.2, 40.3, 39.6, 39.4, 39.2),
            hole=(.63, .64, .67, .72, .76, .82, .83, .78, .72, .66, .62, .59, .58, .59, .61, .65, .71, .77, .82, .80, .75, .69, .66, .64), out=(.97, .96, .97, 1.0, 1.01, 1.01, 1.0, 1.01, 1.05, 1.1, 1.12, 1.12, 1.12, 1.12, 1.12, 1.09, 1.06, 1.02, 1.0, 1.01, 1.01, 1.0, .99, .97),
            wide_y=(20, 24, 28, 30, 31, 30, 28, 27, 26, 22, 21, 24, 40, 29, 30, 28, 25, 23, 22, 20, 20, 20, 19, 17), low=(.89, .91, .94, .98, .99, .99, .97, .98, 1.0, 1.05, 1.08, 1.1, 1.11, 1.1, 1.07, 1.0, .96, .95, .95, .96, .96, .96, .92, .90),
            low_y=(10.4, 17.6, 23.8, 26.8, 27.6, 26.6, 24.3, 21.0, 15.8, 11.0, 9.6, 17.5, 39.0, 28.0, 25.2, 20.6, 16.1, 13.2, 11.3, 9.5, 7.7, 5.8, 4.7, 6.7))
WEST = dict(centre=(-60, 297), axes=(70, 22), top=(47.3,) * 24,
            hole=(.71, .72, .75, .76, .76, .74, .73, .73, .74, .74, .71, .68, .66, .66, .67, .67, .66, .64, .63, .64, .67, .71, .72, .71), out=(1.52, 1.47, 1.34, 1.18, 1.09, 1.05, 1.05, 1.06, 1.07, 1.07, 1.05, 1.02, 1.0, .99, 1.0, 1.01, 1.0, .98, .97, .98, 1.0, 1.06, 1.2, 1.44),
            wide_y=(40.2, 38, 33, 33, 34, 32.5, 31, 30, 28, 30.8, 33, 34, 36, 35, 32, 29, 27, 26, 28, 32, 34, 35.4, 34.6, 38), low=(1.50, 1.45, 1.32, 1.16, 1.06, 1.02, 1.0, 1.02, 1.04, 1.05, 1.04, 1.01, .99, .98, .98, .97, .95, .92, .91, .93, .97, 1.03, 1.18, 1.42),
            low_y=(39.6, 36.6, 31.2, 31.6, 31, 28, 22.2, 18.2, 19.8, 25.7, 30.7, 32.6, 34, 32.6, 29.5, 24.8, 18.9, 17.3, 21.5, 27.7, 30.8, 33, 33.3, 36.4))


def ring(shape, turns=72, parts=9):
    """The net round one oval: from the rim of the opening over the shoulder and in again to the lower rim."""
    from scipy.interpolate import CubicSpline
    a = np.arange(25) * np.pi / 12
    t = np.arange(turns + 1) * 2 * np.pi / turns
    at = {k: CubicSpline(a, [*v, v[0]], bc_type="periodic")(t) for k, v in shape.items() if k not in ("centre", "axes")}
    s = np.linspace(0, 1, parts)[None]
    p0, p3 = np.stack([at["hole"], at["top"]], -1), np.stack([at["low"], at["low_y"]], -1)
    p1 = np.stack([at["hole"] + (at["out"] - at["hole"]) * 0.85, at["top"] + 1.5], -1)
    p2 = np.stack([at["out"] * 1.09, at["wide_y"]], -1)
    curve = sum(c[..., None] * p[:, None] for c, p in zip(((1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s ** 2 * (1 - s), s ** 3), (p0, p1, p2, p3)))
    (cx, cz), (ax, az) = shape["centre"], shape["axes"]
    return np.stack([cx + np.cos(t)[:, None] * ax * curve[..., 0], curve[..., 1], cz + np.sin(t)[:, None] * az * curve[..., 0]], -1)


def slabs(centre, axes, low, high, turns=40, name="HOTEL_FLOORS"):
    """An oval house of floors, 4 m each."""
    t = np.arange(turns + 1) * 2 * np.pi / turns
    ax, az = axes
    rim = np.c_[centre[0] + ax * np.cos(t), centre[1] + az * np.sin(t)]
    long = np.r_[0, np.cumsum(np.hypot(*np.diff(rim, axis=0).T))]
    long *= round(long[-1] / 8) / long[-1]
    out = {}
    for i in range(turns):
        p, q = rim[i], rim[i + 1]
        c = [[q[0], low, q[1]], [p[0], low, p[1]], [p[0], high, p[1]], [q[0], high, q[1]]]
        add(out, name, quads([c], [[[long[i + 1], (high - low) / 8], [long[i], (high - low) / 8], [long[i], 0], [long[i + 1], 0]]]))
        m = np.array(centre)
        add(out, "PLASTER_WHITE", quads([[[m[0], high, m[1]], [q[0], high, q[1]], [p[0], high, p[1]], [p[0], high, p[1]]]], [np.array([m, q, p, p]) / 8]))
    for y in np.arange(low + 4, high + 0.1, 4.0):          # decks that stand out
        a, b = rim, np.c_[centre[0] + (ax + 1.7) * np.cos(t), centre[1] + (az + 1.7) * np.sin(t)]
        for i in range(turns):
            for c in ([[b[i + 1], y - 0.55], [b[i], y - 0.55], [b[i], y], [b[i + 1], y]], [[a[i], y], [a[i + 1], y], [b[i + 1], y], [b[i], y]], [[b[i], y - 0.55], [b[i + 1], y - 0.55], [a[i + 1], y - 0.55], [a[i], y - 0.55]]):
                add(out, "PLASTER_WHITE", quads([[[p[0], h, p[1]] for p, h in c]], [np.zeros((4, 2)) + 0.2]))
    return out


def prism(out, outline, low, high, wall, top="PLASTER_WHITE", tile=8.0):
    """A house or terrace over an outline."""
    import shapely
    from shapely.geometry import Polygon
    shape = Polygon(outline)
    shape = shapely.geometry.polygon.orient(shape, 1.0)
    p = np.array(shape.exterior.coords)
    for a, b in zip(p, p[1:]):
        w = np.hypot(*(b - a)) / tile
        add(out, wall, quads([[[b[0], low, b[1]], [a[0], low, a[1]], [a[0], high, a[1]], [b[0], high, b[1]]]], [[[0, (high - low) / tile], [w, (high - low) / tile], [w, 0], [0, 0]]]))
    for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(shape)):
        c = np.array(tri.exterior.coords)[:3]
        u, w = c[1] - c[0], c[2] - c[0]
        if u[0] * w[1] - u[1] * w[0] > 0:
            c = c[::-1]
        c = c[[0, 1, 2, 2]]
        add(out, top, quads([np.c_[c[:, 0], np.full(4, high), c[:, 1]]], [c / tile]))


def hotel():
    out = {}
    for shape in (EAST, WEST):
        rows = ring(shape)
        (cx, cz), (ax, az) = shape["centre"], shape["axes"]
        n, m = rows.shape[:2]
        u = np.r_[0, np.cumsum(np.hypot(*np.diff(np.c_[cx + ax * np.cos(np.linspace(0, 2 * np.pi, n)), cz + az * np.sin(np.linspace(0, 2 * np.pi, n))], axis=0).T))]
        u = u * round(u[-1] / 16) / u[-1]
        v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=1), axis=-1).mean(0))] / 16
        cells, uv = [], []
        for i in range(n - 1):
            for j in range(m - 1):
                c, t = [rows[i, j], rows[i + 1, j], rows[i + 1, j + 1], rows[i, j + 1]], [[u[i], v[j]], [u[i + 1], v[j]], [u[i + 1], v[j + 1]], [u[i], v[j + 1]]]
                cells += [c, c[::-1]]
                uv += [t, t[::-1]]
        skin = quads(cells, uv)
        # one smooth skin: every corner takes the mean direction of the cells around it
        key = np.unique(np.round(skin["vertices"][:, :3], 2), axis=0, return_inverse=True)[1].ravel()
        away = skin["vertices"][:, 3:6] * np.repeat(np.tile([1.0, -1.0], len(cells) // 2), 4)[:, None]
        mean = np.stack([np.bincount(key, away[:, q]) for q in range(3)], 1)
        mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
        centre = skin["vertices"][:, :3] - [cx, 24, cz]
        if (mean[key] * centre).sum() < 0:
            mean = -mean
        skin["vertices"][:, 3:6] = mean[key]
        inner = np.repeat(np.arange(len(cells)) % 2 == 1, 4) if (np.cross(rows[1, 0] - rows[0, 0], rows[0, 1] - rows[0, 0]) @ (rows[0, 1] - [cx, 24, cz])) > 0 else np.repeat(np.arange(len(cells)) % 2 == 0, 4)
        skin["vertices"][inner, :3] -= 0.35 * skin["vertices"][inner, 3:6]          # the net has two layers
        skin["vertices"][inner, 3:6] *= -1
        add(out, "HOTEL_NET", skin)
        for j in (0, m - 1):          # the tube along both rims
            for i in range(n - 1):
                add(out, "WHITE_STEEL", vn.beam(rows[i, j], rows[i + 1, j], 0.55, sides=5))
    out = vn.join(out, slabs((-60, 297), (62, 17.5), 14.0, 34.0), slabs((69, 297), (16.5, 66), 4.4, 36.4), slabs((-54, 297), (36, 11), 34.0, 42.0), slabs((69, 292), (9, 34), 36.4, 40.4))
    prism(out, [(56, 200), (66, 197), (78, 204), (87, 240), (91, 297), (87, 354), (78, 392), (66, 401), (56, 398), (54, 350), (53, 297), (54, 246)], -1.0, 4.4, "PLASTER_WHITE")
    prism(out, [(-195, 290), (-125, 290), (-100, 258), (-80, 258), (-55, 273), (-22, 270), (6, 285), (6, 322), (-15, 328), (-85, 328), (-125, 328)], -1.0, 14.0, "PLASTER_WHITE")
    # the terraces step down towards the gardens, with round corners
    west = Polygon([(-195, 290), (-124, 290), (-124, 328), (-150, 328), (-160, 352), (-195, 347)]).buffer(-7).buffer(7)
    prism(out, list(west.union(box(-150, 290, -124, 328)).exterior.coords)[:-1], -1.0, 9.0, "PLASTER_WHITE")
    prism(out, list(box(-168, 294, -124, 326).buffer(-4).buffer(4).exterior.coords)[:-1], 9.0, 11.6, "PLASTER_WHITE")
    for low in (9.0, 11.6):
        edge = west if low == 9 else box(-168, 294, -124, 326).buffer(-4).buffer(4)
        rim = np.array(edge.buffer(0.5).exterior.coords)
        for a, b in zip(rim, rim[1:]):
            add(out, "PLASTER", vn.beam([a[0], low - 0.3, a[1]], [b[0], low - 0.3, b[1]], 0.3, sides=4))
    for (a, b, z) in ((-190, -130, 289.9), (-14, 4, 0)):
        if z:
            face(out, "GLASS_CURTAIN", [[b, 1.0, z], [a, 1.0, z], [a, 8.0, z], [b, 8.0, z]], 6.0)
    face(out, "HOTEL_FLOORS", [[-150, 2.0, 328.1], [-16, 2.0, 328.1], [-16, 10.0, 328.1], [-150, 10.0, 328.1]], 8.0)
    # the bridge between the houses, two floors above the road
    prism(out, [(2, 288), (50, 288), (50, 306), (2, 306)], 9.7, 17.2, "HOTEL_FLOORS")
    face(out, "PLASTER_WHITE", [[2, 9.7, 306], [50, 9.7, 306], [50, 9.7, 288], [2, 9.7, 288]], 8.0, both=True)
    # legs of the net
    for x, z, tx, tz, y in ((92, 262, 88, 244, 14), (92, 262, 89, 282, 10), (92, 330, 89, 312, 17), (92, 330, 86, 346, 26), (47, 262, 48, 244, 11), (47, 332, 48, 346, 14), (-128, 281, -118, 284, 29), (-96, 276, -106, 277, 24), (-96, 276, -84, 275, 17), (-30, 276, -40, 275.5, 21), (-30, 276, -20, 278, 27), (-96, 320, -84, 319, 19), (-30, 319, -42, 319, 21)):
        add(out, "WHITE_STEEL", vn.beam([x, 0, z], [tx, y, tz], 0.7, sides=6))
    return out


# --- towers and houses ---
def turned(profile, names, turns=24, tile=8.0):
    """A body turned round the y axis: [(radius, height), ...], one material between two neighbours."""
    out = {}
    t = np.arange(turns + 1) * 2 * np.pi / turns
    for (r0, y0), (r1, y1), name in zip(profile, profile[1:], names):
        around = max(1, round(2 * np.pi * max(r0, r1) / tile))
        for i in range(turns):
            a, b = t[i], t[i + 1]
            c = [[r0 * np.sin(a), y0, r0 * np.cos(a)], [r0 * np.sin(b), y0, r0 * np.cos(b)], [r1 * np.sin(b), y1, r1 * np.cos(b)], [r1 * np.sin(a), y1, r1 * np.cos(a)]]
            tall = np.hypot(r1 - r0, y1 - y0) / tile
            add(out, name, quads([c], [[[i / turns * around, tall], [(i + 1) / turns * around, tall], [(i + 1) / turns * around, 0], [i / turns * around, 0]]]))
    return out


def lattice_tower():
    """The tower by the first corner: a waisted shaft of white triangles, dark floors above, a cloth hat."""
    out = turned([(9.6, -1), (8.2, 8), (7.4, 17), (7.8, 25), (9.6, 31), (12.2, 38), (12.6, 42), (12.4, 43)], ["TOWER_NET"] * 3 + ["TOWER_NET", "HOTEL_FLOORS", "HOTEL_FLOORS", "PLASTER_WHITE"], 28)
    x = np.arange(28) * 2 * np.pi / 28
    rim = np.stack([14.6 * np.sin(x), 43.5 + 0.9 * np.cos(x * 7), 14.6 * np.cos(x)], 1)
    mid = np.stack([5.0 * np.sin(x), np.full(28, 48.2), 5.0 * np.cos(x)], 1)
    cells = []
    for i in range(28):
        j = (i + 1) % 28
        for q in ([rim[i], rim[j], mid[j], mid[i]], [mid[i], mid[j], [0, 52.5, 0], [0, 52.5, 0]]):
            cells += [q, q[::-1]]
    add(out, "MEMBRANE", quads(cells, [[[0, .5], [.4, .5], [.4, 0], [0, 0]]] * len(cells)))
    add(out, "WHITE_STEEL", vn.beam([0, 50, 0], [0, 60, 0], 0.4, sides=5))
    return out


def yacht_club():
    """An egg of white panels on slanted legs with a slender tower."""
    out = {}
    u, v = np.linspace(0, 2 * np.pi, 25), np.linspace(-0.5, 0.5, 9) * np.pi
    p = lambda a, b: [27 * np.cos(b) * np.cos(a), 12.5 + 9.0 * np.sin(b), 19 * np.cos(b) * np.sin(a)]
    cells, uv = [], []
    for i in range(24):
        for j in range(8):
            cells.append([p(u[i + 1], v[j]), p(u[i], v[j]), p(u[i], v[j + 1]), p(u[i + 1], v[j + 1])])
            uv.append([[(i + 1) / 3, j / 3], [i / 3, j / 3], [i / 3, (j + 1) / 3], [(i + 1) / 3, (j + 1) / 3]])
    add(out, "HOTEL_NET", quads(cells, uv))
    out = vn.join(out, vn.shifted(turned([(13, -1), (12, 5.5)], ["GLASS_CURTAIN"], 20, 6.0), 0, 0, 0), vn.shifted(turned([(6.5, 0), (4.6, 24), (6.4, 32), (8.6, 40), (8.9, 41), (0.01, 41.4)], ["PLASTER_WHITE", "PLASTER_WHITE", "HOTEL_FLOORS", "PLASTER_WHITE", "PLASTER_WHITE"], 20), -26, 0, 0))
    for x, z in ((-16, 14), (16, 14), (-16, -14), (16, -14)):
        add(out, "WHITE_STEEL", vn.beam([x * 1.25, -1, z * 1.1], [x * 0.8, 8, z * 0.7], 0.7, sides=6))
    return out


def quay_house(wide=52.0, deep=17.0, k=0):
    """A row of plastered houses by the water with stepped roofs and pergolas. Front towards +z."""
    out = {}
    rng = np.random.default_rng(40 + k)
    n = max(2, round(wide / 13))
    w = wide / n
    for i in range(n):
        a, b = -wide / 2 + i * w, -wide / 2 + (i + 1) * w
        high, set_ = (8.0, 0.0) if i % 2 else (8.0, 1.8)
        half = deep / 2
        prism(out, [(a, -half + set_), (b, -half + set_), (b, half - set_), (a, half - set_)], -1.0, high, "VILLA", "PLASTER")
        add(out, "PLASTER", block([a, high - 0.05, half - set_ - 0.3], [b, high + 0.8, half - set_]))
        add(out, "PLASTER", block([a, high - 0.05, -half + set_], [b, high + 0.8, -half + set_ + 0.3]))
        if rng.random() < 0.6:
            prism(out, [(a + 1.5, -half + 4), (b - 4, -half + 4), (b - 4, half - 5), (a + 1.5, half - 5)], high, high + 3.0, "PLASTER", "PLASTER")
        for x in np.arange(a + 1, b - 0.5, 1.4):          # a pergola over the terrace
            add(out, "DARK_STEEL", block([x, high + 2.6, half - 4.6], [x + 0.16, high + 2.8, half - set_], bottom=True))
        for x in (a + 1, b - 1.1):
            add(out, "DARK_STEEL", block([x, high, half - set_ - 0.5], [x + 0.16, high + 2.7, half - set_ - 0.34]))
    return out


def hall(wide=60.0, deep=40.0, high=8.8):
    """A big plastered house with a parapet, dark strips of windows and machines on its roof."""
    out = {}
    a, b = wide / 2, deep / 2
    prism(out, [(-a, -b), (a, -b), (a, b), (-a, b)], -1.0, high, "PLASTER", "PLASTER")
    prism(out, [(-a * 0.6, -b * 0.6), (a * 0.2, -b * 0.6), (a * 0.2, b * 0.5), (-a * 0.6, b * 0.5)], high, high + 2.6, "PLASTER", "PLASTER_WHITE")
    for s in (-1, 1):
        for x in np.arange(-a + 3, a - 4, 7.0):
            q = [[x, 1.0, s * (b + 0.04)], [x + 4.4, 1.0, s * (b + 0.04)], [x + 4.4, 5.4, s * (b + 0.04)], [x, 5.4, s * (b + 0.04)]]
            face(out, "GLASS_CURTAIN", q if s > 0 else [q[1], q[0], q[3], q[2]], 6.0)
        for z in np.arange(-b + 3, b - 4, 7.0):
            q = [[s * (a + 0.04), 1.0, z + 4.4], [s * (a + 0.04), 1.0, z], [s * (a + 0.04), 5.4, z], [s * (a + 0.04), 5.4, z + 4.4]]
            face(out, "GLASS_CURTAIN", q if s > 0 else [q[1], q[0], q[3], q[2]], 6.0)
    for k in range(3):
        add(out, "STAND_FASCIA", block([a * 0.35 + k * 4, high, -b * 0.3], [a * 0.35 + k * 4 + 2.4, high + 1.7, -b * 0.3 + 3.4]))
    return out


def colonnade(long=125.0):
    """The low white hall by the drag strip: a flat roof on broad legs, glass behind."""
    out = {}
    a = long / 2
    add(out, "PLASTER_WHITE", block([-a, 5.4, -8], [a, 7.2, 10], bottom=True))
    face(out, "GLASS_CURTAIN", [[-a, 0, -3], [a, 0, -3], [a, 5.4, -3], [-a, 5.4, -3]], 6.0, both=True)
    for x in np.arange(-a + 2, a, 12.0):
        q = [[x, -1, 9], [x + 1.4, -1, 9], [x + 3.4, 5.4, 9], [x, 5.4, 9]]
        face(out, "PLASTER_WHITE", q, 8.0, both=True)
        add(out, "PLASTER_WHITE", block([x, -1, 8.2], [x + 1.4, 5.4, 9.0]))
    return out


def garden_roof(long=62.0, wide=17.0, high=7.1):
    """A half round hall of bright panels."""
    out = {}
    t = np.linspace(0, np.pi, 11)
    line = np.c_[-np.cos(t) * wide / 2, np.sin(t) ** 0.8 * high]
    for p, q in zip(line, line[1:]):
        face(out, "HOTEL_NET", [[-long / 2, p[1], p[0]], [-long / 2, q[1], q[0]], [long / 2, q[1], q[0]], [long / 2, p[1], p[0]]], 16.0, both=True)
    for x in (-long / 2, long / 2):
        for p, q in zip(line, line[1:]):
            face(out, "GLASS_CURTAIN", [[x, 0, p[0]], [x, 0, q[0]], [x, q[1], q[0]], [x, p[1], p[0]]], 6.0, both=True)
    return out


def big_yacht(length=48.0):
    """A motor yacht of four decks along x, the bow towards +x, floating on y = 0."""
    out = {}
    l, b = length / 2, length * 0.092
    u = np.linspace(-1, 1, 13)
    wide = b * np.where(u < 0.1, 1.0, np.clip(1 - ((u - 0.1) / 0.9) ** 2.2, 0, 1))
    sheer = min(length, 52) * (0.062 + 0.03 * np.clip(u + 0.2, 0, 1.2) ** 1.6)
    keel = wide * np.where(u > 0.75, 0.55, 0.86)
    for i in range(12):
        for s in (1, -1):
            q = [[u[i] * l, -0.6, s * keel[i]], [u[i + 1] * l * (0.96 if i == 11 else 1), -0.6, s * keel[i + 1]], [u[i + 1] * l, sheer[i + 1], s * wide[i + 1]], [u[i] * l, sheer[i], s * wide[i]]]
            face(out, "PLASTER_WHITE", q if s > 0 else q[::-1], 8.0, both=False)
        q = [[u[i] * l, sheer[i] - 0.3, wide[i]], [u[i + 1] * l, sheer[i + 1] - 0.3, wide[i + 1]], [u[i + 1] * l, sheer[i + 1] - 0.3, -wide[i + 1]], [u[i] * l, sheer[i] - 0.3, -wide[i]]]
        face(out, "PLASTER", q, 8.0)
    face(out, "PLASTER_WHITE", [[-l, -0.6, -b], [-l, -0.6, b], [-l, sheer[0], b], [-l, sheer[0], -b]], 8.0, both=True)
    # a blue line and portholes along the hull
    for s in (1, -1):
        for i in range(1, 11):
            a, c = (np.array([u[k] * l, sheer[k] * 0.80, s * (keel[k] + (wide[k] - keel[k]) * 0.85 + 0.05)]) for k in (i, i + 1))
            d, e = (np.array([u[k] * l, sheer[k] * 0.68, s * (keel[k] + (wide[k] - keel[k]) * 0.74 + 0.05)]) for k in (i, i + 1))
            face(out, "SEATS_BLUE", [d, e, c, a], 8.0, both=True)
    # decks: a long rounded house on every level, its sides leaning in, a slim band of dark glass that runs out to a point in front
    high = min(length * 0.05, 2.45)
    y = sheer[0] - 0.2
    levels = ((-0.70, 0.50, 0.80), (-0.60, 0.34, 0.74), (-0.46, 0.12, 0.60), (-0.36, -0.06, 0.44))[: 3]
    t = np.array([0, 0.25, 0.5, 0.68, 0.82, 0.92, 0.98, 1.0])
    for a, c, w in levels:
        half = w * b * np.sqrt(np.clip(1 - np.clip((t - 0.45) / 0.55, 0, 1) ** 2.4, 0, 1))
        def side(h, grow=0.0):          # the outline of the deck at a share h of its height
            x = a * l + 0.05 * length * h + (c * l - a * l) * t * (1 - 0.13 * h)
            return np.c_[x + grow * t, np.full(len(t), y + high * h), half * (1 - 0.10 * h) + grow * 0.4]
        for low, up, name in ((0.0, 0.46, "PLASTER_WHITE"), (0.46, 0.80, "DARK_STEEL"), (0.80, 1.0, "PLASTER_WHITE")):
            p, q = side(low), side(up)
            for s in (1, -1):
                k = np.array([1, 1, s])
                for i in range(len(t) - 1):
                    face(out, name, [p[i] * k, p[i + 1] * k, q[i + 1] * k, q[i] * k], 4.0, both=True)
            face(out, name, [p[0], p[0] * [1, 1, -1], q[0] * [1, 1, -1], q[0]], 4.0, both=True)
        r = side(1.0, 0.7)
        r[0, 0] -= length * 0.075          # the roof shades the deck behind
        rim = [(v[0], v[2]) for v in r] + [(v[0], -v[2]) for v in r[-2::-1]]
        prism(out, rim, y + high, y + high + 0.22, "PLASTER_WHITE")
        for m in range(len(t) - 1):
            face(out, "PLASTER_WHITE", [r[m], r[m + 1], r[m + 1] * [1, 1, -1], r[m] * [1, 1, -1]], 8.0, both=True)
        y += high + 0.22
    for z in (-1, 1):
        face(out, "PLASTER_WHITE", [[-0.24 * l, y, z * b * 0.36], [-0.17 * l, y, z * b * 0.36], [-0.27 * l, y + high * 0.8, z * b * 0.3], [-0.31 * l, y + high * 0.8, z * b * 0.3]], 8.0, both=True)
    add(out, "PLASTER_WHITE", block([-0.315 * l, y + high * 0.72, -b * 0.31], [-0.265 * l, y + high * 0.86, b * 0.31], bottom=True))
    add(out, "WHITE_STEEL", vn.beam([-0.29 * l, y + high * 0.9, 0], [-0.32 * l, y + high * 2.2, 0], 0.16, sides=4))
    return out


def rose_tower(wide, deep, high):
    """One of the slanted blocks by the water, far away."""
    a, b, s = wide / 2, deep / 2, high * 0.28
    c = np.array([[-a, 0, b], [a, 0, b], [a, 0, -b], [-a, 0, -b]])
    t = np.array([[-a + s, high, b], [a, high * 0.72, b], [a, high * 0.72, -b], [-a + s, high, -b]])
    out = {}
    for i in range(4):
        j = (i + 1) % 4
        face(out, "HOTEL_FLOORS", [c[i], c[j], t[j], t[i]], 8.0)
    face(out, "PLASTER_WHITE", t, 8.0, both=True)
    return out


# --- where everything stands ---
def estate(c):
    """Set the houses down and return the ground they take."""
    import shapely
    from shapely.geometry import LineString, Point, Polygon, box
    taken = []
    level = lambda x, z: float(c.land.height(np.array([[x, z]], float))[0])

    def put(parts, x, z, turn, size, y=None):
        yaw = np.radians(turn)
        w, d = size
        u, v = np.array([np.cos(yaw), -np.sin(yaw)]) * w / 2, np.array([np.sin(yaw), np.cos(yaw)]) * d / 2
        shape = Polygon([np.array([x, z]) + a * u + b * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        if shape.intersects(c.free) or any(shape.intersects(s["shape"]) for s in c.stands):
            print("  no room for a house at", x, z)
            return
        c.drop(parts, x, z, yaw, level(x, z) if y is None else y)
        taken.append(shape.buffer(5))
    # the hotel stands on both sides of the road and above it, at the height of the ground there
    base = level(-30, 330) - 0.2
    c.drop(hotel(), 0, 0, 0, base)
    taken.extend([box(-195, 258, 12, 352), Polygon(np.c_[69 + 26 * np.cos(np.linspace(0, 6.28, 24)), 299 + 106 * np.sin(np.linspace(0, 6.28, 24))])])
    put(lattice_tower(), 300, 1, 0, (20, 20))
    put(colonnade(), 302, 80, 90, (125, 20))
    put(colonnade(), 302, -78, 90, (125, 20))
    for k, (x, z, w, d) in enumerate(((-53, 82, 53, 16), (-2, 88, 57, 17), (58, 88, 61, 17), (113, 81, 52, 16), (156, 81, 31, 16))):
        put(quay_house(w, d, k), x, z, 0, (w, d))
    put(quay_house(56, 17, 7), -107, 86, 26, (56, 17))
    put(hall(58, 94, 8.6), 199, 109, 0, (58, 94))
    put(hall(50, 78, 12.4), -145, 166, 0, (50, 78))
    put(garden_roof(), -194, 183, 90, (62, 17))
    put(hall(38, 22, 7.8), -211, 49, 90, (38, 22))
    put(hall(38, 30, 6.8), 282, 552, 0, (38, 30))
    put(hall(80, 38, 9.4), 252, -552, 0, (80, 38))
    put(yacht_club(), 328, 407, 0, (56, 40))
    far = lambda parts, x, z, turn: c.drop(parts, x, z, np.radians(turn), level(x, z) - 0.5)
    for k in range(4):
        far(rose_tower(58, 40, 49), 545 + k * 72, 1330 + k * 72, -45)
        if k < 3:
            far(rose_tower(58, 40, 49), 560 + k * 120, 1560 + k * 110, 135)
    for x, z, w, d, h in ((-880, 230, 90, 40, 52), (-790, 300, 60, 60, 69), (-720, 390, 100, 40, 44), (-650, 470, 70, 40, 36), (-284, -553, 118, 40, 22)):
        part = {}
        prism(part, [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)], -2, h, "HOTEL_FLOORS")
        far(part, x, z, -54 if x < -600 else 59)
    # footbridges over the road
    for line, wide in (([(-425, 324), (-395, 309), (-355, 289), (-318, 268), (-298, 258)], 6.0),):          # the one by the hotel is built with the boards
        path = shapely.get_coordinates(LineString(line).segmentize(8))
        near = c.tree.query(path)[1]
        y = c.heights[near[np.argmin(np.hypot(*(c.path[near] - path).T))]] + 6.9
        out = {}
        way = np.gradient(path, axis=0)
        side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None] * wide / 2
        at = lambda i, s, h: [path[i, 0] + side[i, 0] * s, y + h, path[i, 1] + side[i, 1] * s]
        for i in range(len(path) - 1):
            for a, b in (((-1, -0.9), (1, -0.9)), ((1, 0), (-1, 0)), ((-1, 3.3), (1, 3.3)), ((-1, -0.9), (-1, 0.2)), ((1, -0.9), (1, 0.2)), ((-1, 2.9), (-1, 3.4)), ((1, 2.9), (1, 3.4))):
                face(out, "PLASTER_WHITE", [at(i, *a), at(i + 1, *a), at(i + 1, *b), at(i, *b)], 8.0, both=True)
            for s in (-1, 1):
                face(out, "GLASS_CURTAIN", [at(i, s, 0.2), at(i + 1, s, 0.2), at(i + 1, s, 2.9), at(i, s, 2.9)], 6.0, both=True)
                add(out, "WHITE_STEEL", vn.beam(at(i, s, 0), at(i, s, 3.2), 0.2))
        for i in (0, len(path) - 1):
            p = path[i]
            if not c.free.buffer(1.5).contains(Point(p)):
                g = level(*p) - y
                add(out, "PLASTER_WHITE", block([p[0] - 3.2, g - 1, p[1] - 3.2], [p[0] + 3.2, 3.6, p[1] + 3.2]))
                taken.append(Point(p).buffer(6))
        c.drop(out, 0, 0, 0, y)
    # the harbour: a rim of pale stone, jetties, yachts
    data = c.measured.data
    for shape, water in c.ponds:
        if not shape.intersects(box(-100, 100, 386, 570)):
            continue
        out = {}
        # the quay: ten metres of pale stone, level all round
        quay = shape.simplify(1.5).buffer(9.5, join_style=2).difference(shape.buffer(-0.2)).intersection(box(-104, 96, 340, 572)).difference(c.free.buffer(0.6)).buffer(-0.3).buffer(0.3)
        rows = np.array(c.land.height(np.concatenate([np.array(shape.buffer(d).segmentize(6).exterior.coords)[:-1] for d in (3, 6, 9)])))
        level = float(np.percentile(rows, 90)) + 0.15
        print("  quay", np.percentile(rows, [0, 10, 50, 90, 100]).round(2), "water", water)
        for loop in (shape.exterior, *shape.interiors):
            p = np.array(loop.coords)
            for a, b in zip(p, p[1:]):
                long = np.hypot(*(b - a))
                if long < 0.5 or not box(-104, 96, 340, 572).contains(Point((a + b) / 2)):
                    continue
                u = (b - a) / long
                n = np.array([-u[1], u[0]])
                if shape.contains(Point((a + b) / 2 + n * 0.5)):
                    n = -n          # away from the water
                v = [[a[0], water - 1.5, a[1]], [b[0], water - 1.5, b[1]], [b[0], level, b[1]], [a[0], level, a[1]]]
                face(out, "PLASTER_WHITE", v, 8.0, both=True)
        # where the land lies lower than the quay, a paved terrace behind it
        ring = shape.buffer(60).difference(shape.buffer(9)).intersection(box(-104, 96, 340, 572)).difference(c.free.buffer(2))
        gx, gz = (v.ravel() for v in np.meshgrid(np.arange(-101, 340, 6.0), np.arange(99, 572, 6.0)))
        low = ((c.land.height(np.c_[gx, gz]) < level - 0.2) | shapely.contains_xy(box(150, 160, 215, 225), gx, gz)) & shapely.contains_xy(ring, gx, gz)
        if low.any():
            terrace = shapely.union_all(shapely.box(gx[low] - 3.05, gz[low] - 3.05, gx[low] + 3.05, gz[low] + 3.05)).intersection(ring).buffer(-1).buffer(1)
            for p in getattr(terrace, "geoms", [terrace]):
                if p.area > 60:
                    part = {}
                    whole_piece = Polygon(p.exterior)
                    prism(part, list(whole_piece.simplify(0.5).exterior.coords)[:-1], level - 1.8, level - 0.04, "PLASTER", "PLASTER")
                    out = vn.join(out, part)
            print("  terrace", round(terrace.area))
        for p in getattr(quay, "geoms", [quay]):
            if p.area > 4:
                part = {}
                prism(part, list(p.exterior.coords)[:-1], level - 1.6, level, "PLASTER_WHITE", "PLASTER_WHITE")
                out = vn.join(out, part)
        for jetty in data.get("piers", []):
            r = Polygon(jetty).buffer(0)
            if shape.contains(r.centroid):
                part = {}
                prism(part, list(r.exterior.coords), water - 1.2, water + 0.75, "PLASTER_WHITE", "PLASTER_WHITE")
                out = vn.join(out, part)
        c.drop(out, 0, 0, 0, 0.0)
        for x, z, turn, long in data.get("boats", []):
            if shape.contains(Point(x, z)):
                c.drop(big_yacht(long), x, z, -np.radians(turn), water - 0.35)
    for x, z, turn, long in data.get("boats", []):
        if not any(q.contains(Point(x, z)) for q, _ in c.ponds):
            print("  a yacht on land at", x, z)
        elif not any(q.contains(Point(x, z)) and q.intersects(box(-100, 100, 386, 570)) for q, _ in c.ponds):
            c.drop(big_yacht(long), x, z, -np.radians(turn), next(w for q, w in c.ponds if q.contains(Point(x, z))) - 0.35)
    return taken
