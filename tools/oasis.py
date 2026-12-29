"""Buildings of the desert circuit: membrane roofs on wind towers, sandstone garages, the round tower,
villas in the paddock and tall floodlight masts. All drawn here; sizes follow the real place.

Stands lie along x and look towards +z with the front edge at z = 0, like venue.stand().
"""
import numpy as np
from PIL import Image, ImageDraw

import venue as vn
from scenery import block, quads, shade

SPAN = 45.4          # metres between two wind towers of the main stand


# --- pictures ---
def sandstone(colour=(196, 172, 128), seed=91):
    """Dressed blocks, 4 m by 4 m, eight courses."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 512), colour)
    pen = ImageDraw.Draw(image)
    for row in range(8):
        y, x = row * 64, -int(rng.integers(0, 90))
        while x < 512:
            wide = int(rng.integers(80, 150))
            k = rng.uniform(0.9, 1.07)
            pen.rectangle([x, y, x + wide, y + 63], fill=tuple(int(min(255, c * k)) for c in colour))
            pen.line([x, y, x, y + 63], fill=tuple(int(c * 0.72) for c in colour), width=3)
            x += wide
        pen.line([0, y, 511, y], fill=tuple(int(c * 0.7) for c in colour), width=3)
    return shade(image, seed, 0.05, (1, 5, 30))


def arcade(colour=(196, 172, 128), glass=(34, 44, 54), seed=92):
    """A wall of pointed arches with dark glass, one arch in 6 m, 8 m high."""
    stone = sandstone(colour, seed)
    pen = ImageDraw.Draw(stone)
    for k in range(2):
        a, b, m = 256 * k + 52, 256 * k + 204, 256 * k + 128
        t = np.linspace(0, 1, 14)
        left = [(a + (m - a) * u ** 1.7, 210 - 130 * np.sin(u * np.pi / 2)) for u in t]
        shape = [(a, 500), *left, *[(2 * m - x, y) for x, y in left[::-1]], (b, 500)]
        pen.polygon(shape, fill=tuple(int(c * 0.6) for c in colour))
        inner = [(m + (x - m) * 0.86, y + 10) for x, y in shape]
        pen.polygon(inner, fill=glass)
        for x in (m - 30, m + 30):
            pen.line([x, 130, x, 500], fill=(92, 88, 78), width=5)
        for y in (230, 330, 430):
            pen.line([a + 12, y, b - 12, y], fill=(92, 88, 78), width=5)
    return stone


def membrane_cloth(seed=93):
    """White cloth with seams every metre; a tile is 8 m."""
    image = Image.new("RGB", (512, 512), (204, 204, 200))
    pen = ImageDraw.Draw(image)
    for k in range(0, 512, 64):
        pen.line([k, 0, k, 511], fill=(180, 181, 180), width=3)
    return shade(image, seed, 0.025, (1, 40))


def louvres(colour=(24, 52, 150), seed=94):
    """The blue rims round the tower: slats one above the other."""
    image = Image.new("RGB", (256, 256), colour)
    pen = ImageDraw.Draw(image)
    for y in range(0, 256, 32):
        pen.rectangle([0, y, 255, y + 9], fill=tuple(int(c * 0.45) for c in colour))
        pen.rectangle([0, y + 10, 255, y + 14], fill=tuple(int(min(255, c * 1.35 + 14)) for c in colour))
    for x in range(0, 256, 64):
        pen.rectangle([x, 0, x + 5, 255], fill=(150, 156, 168))
    return shade(image, seed, 0.03, (1, 10))


def lamp_rack(seed=95):
    """The dark back of a floodlight rack."""
    return shade(Image.new("RGB", (64, 64), (88, 92, 98)), seed, 0.05)


# --- cloth ---
def cloth(x, z, high, tile=8.0, thick=0.14):
    """A membrane over the grid x by z, seen from both sides, with a rope along its rim."""
    high = np.asarray(high, float)
    cells, uv = [], []
    for off, up in ((0.0, False), (thick, True)):
        for i in range(len(x) - 1):
            for j in range(len(z[0]) - 1):
                c = [[x[i], high[i, j] + off, z[i][j]], [x[i], high[i, j + 1] + off, z[i][j + 1]], [x[i + 1], high[i + 1, j + 1] + off, z[i + 1][j + 1]], [x[i + 1], high[i + 1, j] + off, z[i + 1][j]]]
                t = [[p[0] / tile, p[2] / tile] for p in c]
                cells.append(c if up else [c[0], *c[:0:-1]])
                uv.append(t if up else [t[0], *t[:0:-1]])
    skin = quads(cells, uv)
    normal = skin["vertices"][:, 3:6]
    normal *= np.where(normal[:, 1:2] < 0, -1, 1)          # daylight shines through the cloth: its underside is as bright as its top
    rim = []
    last = len(z[0]) - 1
    for i in range(len(x) - 1):
        for j, flip in ((0, True), (last, False)):
            a, b = [x[i], high[i, j], z[i][j]], [x[i + 1], high[i + 1, j], z[i + 1][j]]
            q = [[a[0], a[1] - 0.12, a[2]], [b[0], b[1] - 0.12, b[2]], [b[0], b[1] + 0.3, b[2]], [a[0], a[1] + 0.3, a[2]]]
            rim.append(q[::-1] if flip else q)
    return {"MEMBRANE": [skin], "STAND_FASCIA": [quads(rim, [[[0, 0], [1, 0], [1, 0.1], [0, 0.1]]] * len(rim))]}


def spread(half, front, back, crest, crest_y, front_y, back_y, peaks, rise, reach=5.0, wave=1.1, step=4.0):
    """A long membrane: highest along `crest`, drawn up to a point under every wind tower, its rim curved between the ropes."""
    x = np.linspace(-half, half, max(2, round(2 * half / step)) + 1)
    s = np.array([0.0, 0.14, 0.3, 0.45, 0.56, 0.72, 0.87, 1.0])
    gap = np.abs(x[:, None] - np.asarray(peaks)[None]).min(1)
    edge = wave * np.cos(gap / SPAN * 4 * np.pi)
    ends = np.clip((half - np.abs(x)) / 9, 0, 1) ** 0.5
    z = [back + e + (front - e - back) * s for e in edge * 0.8]
    high = []
    for i, row in enumerate(z):
        bend = np.where(row > crest, (crest_y - front_y) * ((row - crest) / (front - crest)) ** 2, (crest_y - back_y) * ((crest - row) / (crest - back)) ** 2)
        point = rise * np.exp(-np.hypot(gap[i], row - crest) / reach)
        high.append(crest_y - bend + point - (1 - ends[i]) * 3.0)
    return cloth(x, z, np.array(high))


def wind_tower(foot, neck, top, wide=7.4, deep=3.2, ropes=()):
    """An open tower like the old houses of the region have on their roofs: four legs, floors, pointed arches."""
    out = {"WHITE_STEEL": []}
    add = lambda a, b, w: out["WHITE_STEEL"].append(vn.beam(a, b, w))
    for x in (-wide / 2, wide / 2):
        for z in (-deep / 2, deep / 2):
            add([x, foot, z], [x, top, z], 0.55)
    levels = np.linspace(neck + 1.5, top, 4)
    for k, y in enumerate(levels):
        for z in (-deep / 2, deep / 2):
            add([-wide / 2 - 0.4, y, z], [wide / 2 + 0.4, y, z], 0.34)
        for x in (-wide / 2, wide / 2):
            add([x, y, -deep / 2], [x, y, deep / 2], 0.3)
    for z in (-deep / 2, deep / 2):
        for x in (-wide / 6, wide / 6):
            add([x, levels[0], z], [x, levels[2], z], 0.2)
        for k in range(3):          # three pointed arches under the cap
            a, b = -wide / 2 + k * wide / 3, -wide / 2 + (k + 1) * wide / 3
            m, y0, y1 = (a + b) / 2, levels[2] + 0.4, levels[3] - 0.4
            add([a, y0, z], [m, y1, z], 0.24)
            add([m, y1, z], [b, y0, z], 0.24)
    for x in (-wide / 2, 0, wide / 2):
        add([x, top, 0], [x, top + (1.9 if x else 1.1), 0], 0.16)
    for a, b in ropes:
        out["WHITE_STEEL"].append(vn.beam(a, b, 0.09, sides=3))
    return out


# --- stands ---
def main_stand(length):
    """The stand opposite the pits: one deck of seats, suites behind it, a membrane on eight wind towers. A list of (parts, x)."""
    bays = round(length / SPAN)
    wide = length / bays
    out = []
    crest = -14.5
    for k in range(bays):
        half = wide / 2
        seats = vn.stand(wide - 0.2, 19.0, False, first=3.4, rise=0.425)
        seats.pop("STAND_BACK", None)
        parts = {k: list(v) for k, v in seats.items()}
        add = lambda name, *p: parts.setdefault(name, []).extend(p)
        # suites: two floors of glass between piers of stone, a terrace in front of the upper one
        a, b = -half + 4.4, half - 4.4
        add("SANDSTONE", block([-half, 3.0, -28.0], [a, 17.4, -18.6]), block([b, 3.0, -28.0], [half, 17.4, -18.6]), block([-half, 9.0, -28.0], [half, 12.4, -18.7]))
        add("STAND_FASCIA", block([a - 0.4, 12.4, -22.3], [b + 0.4, 12.75, -18.2], bottom=True), block([a - 0.4, 16.3, -22.6], [b + 0.4, 17.0, -17.6], bottom=True), block([a + 3, 19.9, -22.6], [b - 3, 20.3, -17.9], bottom=True))
        for y0, y1, x0, x1, z in ((12.75, 16.3, a, b, -18.7), (17.0, 19.9, a + 3, b - 3, -18.4)):
            add("GLASS_CURTAIN", quads([[[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]], [[[0, 1], [(x1 - x0) / 6, 1], [(x1 - x0) / 6, 0], [0, 0]]]))
            add("DARK_STEEL", block([x0, y0, z - 9], [x1, y1, z - 0.5]))
        for y in (17.5, 18.0):
            add("WHITE_STEEL", block([a, y, -17.75], [b, y + 0.05, -17.7], bottom=True))
        # the back: arches below, stone above
        add("SAND_ARCADE", quads([[[half, -1.0, -28.05], [-half, -1.0, -28.05], [-half, 9.0, -28.05], [half, 9.0, -28.05]]], [[[0, 1], [wide / 12, 1], [wide / 12, 0], [0, 0]]]))
        add("PARK_ROOF", block([-1.6, -1, -29.6], [1.6, 13.5, -28.0]))
        if k in (0, bays - 1):
            s = -1 if k == 0 else 1
            x = s * half
            end = [[x, -1, -28], [x, -1, -4], [x, 5, -4], [x, 12.4, -18.6], [x, 12.4, -28]]
            quad = [[end[0], end[1], end[2], end[3]], [end[0], end[3], end[4], end[4]]]
            quad = quad if s < 0 else [q[::-1] for q in quad]
            add("SANDSTONE", quads(quad, [[[p[2] / 4, p[1] / 4] for p in q] for q in quad]))
        roof = spread(half + (0.02 if 0 < k < bays - 1 else 0), 3.6, -34.5, crest, 24.3, 20.2, 18.4, [0.0], 4.6)
        ropes = [([sx * 3.7, 37.6, crest], [sx * 17, 23.2, crest + dz], ) for sx in (-1, 1) for dz in (-11, 9)]
        tower = wind_tower(27.2, 27.2, 38.4, ropes=())
        tower = vn.shifted(tower, 0, 0, crest)
        tower["WHITE_STEEL"] += [vn.beam(p, q, 0.09, sides=3) for p, q in ropes]
        # columns that carry it: behind the suites, and the struts that hold the front rim
        for x in (-half + 1.2, half - 1.2):
            tower["WHITE_STEEL"] += [vn.beam([x, -1, -28.6], [x, 21.0, -28.6], 0.7), vn.beam([x, 17.0, -20], [x, 20.6, 1.8], 0.32), vn.beam([x, 17.0, -20], [x, 22.6, -8], 0.24)]
        for x in (-3.7, 3.7):
            tower["WHITE_STEEL"].append(vn.beam([x, 9, crest - 7], [x, 27.4, crest], 0.5))
        out.append((vn.join(parts, roof, tower), -length / 2 + (k + 0.5) * wide))
    return out


def back_stand(length):
    """The stand over the garages of the drag strip: a stone and glass block with seats on top of it, five wind towers."""
    bays = round(length / 51.0)
    wide = length / bays
    out = []
    crest = -12.0
    for k in range(bays):
        half = wide / 2
        seats = vn.stand(wide - 0.2, 11.0, False, first=10.6, pitch=0.8, rise=0.64)
        for name in ("STAND_BACK",):
            seats.pop(name, None)
        parts = {name: list(v) for name, v in seats.items()}
        add = lambda name, *p: parts.setdefault(name, []).extend(p)
        add("STAND_CONCRETE", block([-half, -1.5, -17.5], [half, 5.2, -1.2]), block([-half, 9.4, -17.5], [half, 10.0, 0.2], bottom=True), block([-half, 5.2, -17.0], [half, 5.7, 0.4], bottom=True))
        add("GLASS_CURTAIN", quads([[[-half, 5.7, -1.0], [half, 5.7, -1.0], [half, 9.4, -0.4], [-half, 9.4, -0.4]]], [[[0, 1], [wide / 6, 1], [wide / 6, 0], [0, 0]]]))
        add("DARK_STEEL", block([-half, 5.7, -17.0], [half, 9.4, -1.6]))
        for x in np.arange(-half + 4, half - 3, 7.3):          # garage doors
            add("GARAGE_INSIDE", quads([[[x - 2.6, -0.1, -1.15], [x + 2.6, -0.1, -1.15], [x + 2.6, 3.9, -1.15], [x - 2.6, 3.9, -1.15]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
        # its back towards the paddock: two floors of stone galleries and red doorways
        add("SAND_ARCADE", quads([[[half, -0.8, -17.6], [-half, -0.8, -17.6], [-half, 8.4, -17.6], [half, 8.4, -17.6]]], [[[0, 1], [wide / 12, 1], [wide / 12, 0], [0, 0]]]))
        add("SANDSTONE", block([-half, 8.4, -17.9], [half, 11.0, -16.4]), block([-half, 3.6, -19.4], [half, 4.7, -17.6], bottom=True))
        add("PARK_ROOF", block([-half + 5, -0.8, -20.4], [-half + 8, 7.2, -17.6]))
        roof = spread(half, 0.4, -24.0, crest, 20.8, 17.9, 17.2, [0.0], 5.0, reach=5.5)
        tower = vn.shifted(wind_tower(24.5, 24.0, 35.0), 0, 0, crest)
        for x in (-half + 1.0, half - 1.0):
            tower["WHITE_STEEL"] += [vn.beam([x, 9.4, -16.0], [x, 20.0, -16.0], 0.6), vn.beam([x, 14.0, -16], [x, 18.4, -1.0], 0.28)]
        for sx in (-1, 1):
            tower["WHITE_STEEL"] += [vn.beam([sx * 3.7, 34, crest], [sx * 19, 19.6, crest + dz], 0.09, sides=3) for dz in (-9, 8)] + [vn.beam([sx * 3.7, 9, -16.8], [sx * 3.7, 25, crest], 0.5)]
        out.append((vn.join(parts, roof, tower), -length / 2 + (k + 0.5) * wide))
    return out


def frame_stand(length, first=3.3):
    """Seats on open scaffolding under a corrugated canopy that hangs from small pyramids of tubes."""
    bays = max(1, round(length / 36))
    wide = length / bays
    out = []
    for k in range(bays):
        half = wide / 2
        seats = vn.stand(wide - 0.6, 16.5, False, first=first, pitch=0.85, rise=0.32)
        for name in ("STAND_BACK", "STAND_CONCRETE"):
            if name == "STAND_BACK":
                seats.pop(name, None)
        parts = {name: list(v) for name, v in seats.items()}
        steel = parts.setdefault("WHITE_STEEL", [])
        z = np.linspace(1.5, -23.5, 9)
        x = np.linspace(-half + 0.2, half - 0.2, 2)
        y = 10.4 + 2.6 * np.sin((np.arange(9) + 0.6) / 9 * np.pi * 0.8)
        cells, uv = [], []
        for up, off in ((False, 0.0), (True, 0.1)):
            for j in range(8):
                c = [[x[0], y[j] + off, z[j]], [x[1], y[j] + off, z[j]], [x[1], y[j + 1] + off, z[j + 1]], [x[0], y[j + 1] + off, z[j + 1]]]
                t = [[p[0] / 4, p[2] / 4] for p in c]
                cells.append(c if up else [c[0], *c[:0:-1]])
                uv.append(t if up else [t[0], *t[:0:-1]])
        parts["CANVAS"] = [quads(cells, uv)]
        for a in np.arange(-half + 1.2, half, 11.4):
            steel += [vn.beam([a, -2, -23], [a, 10.6, -23], 0.3), vn.beam([a, -2, -17], [a, 12.2, -17], 0.3), vn.beam([a, 10.6, -23], [a, 9.9, 1.4], 0.24), vn.beam([a, 9.0, -17], [a, 12.7, -5], 0.16)]
            steel += [vn.beam([a, -2, -23], [a, 8, -17], 0.12, sides=3), vn.beam([a, 8, -23], [a, -2, -17], 0.12, sides=3)]
            top = [a + 2, 15.6, -13]
            steel += [vn.beam([a + 2 + dx, 12.6, -13 + dz], top, 0.12, sides=3) for dx, dz in ((-2, -3), (2, -3), (-2, 3), (2, 3))] + [vn.beam(top, [a + 2, 10.5, 1.0], 0.07, sides=3)]
        out.append((parts, -length / 2 + (k + 0.5) * wide))
    return out


# --- pits ---
def suites(out, half, bay, bays, depth):
    """The floor above the garages: a glazed lounge under a membrane, cut every seventh bay by a pier of stone."""
    y = 4.5
    for name in ("SANDSTONE", "SAND_ARCADE", "MEMBRANE", "SCREEN_FACE", "OASIS_GREEN", "WHITE_STEEL"):
        out.setdefault(name, [])
    out["STAND_FASCIA"].append(block([-half - 0.6, y - 0.1, -1.4], [half + 0.6, y + 0.35, depth + 0.6], bottom=True))
    out["OASIS_GREEN"].append(block([-half - 0.62, y + 0.35, -1.42], [half + 0.62, y + 1.15, -1.2], bottom=True))
    out["OASIS_GREEN"].append(block([-half, 3.6, -0.32], [half, 3.85, -0.2], bottom=True))
    piers = [k for k in range(bays) if k % 7 == 6] + [bays]
    first = 0
    for n, p in enumerate(piers):
        a, b = -half + first * bay, -half + p * bay
        if p > first:
            out["GLASS_CURTAIN"].append(quads([[[b, y + 0.35, 1.0], [a, y + 0.35, 1.0], [a, 8.7, 0.2], [b, 8.7, 0.2]]], [[[0, 1], [(b - a) / 6, 1], [(b - a) / 6, 0], [0, 0]]]))
            out["DARK_STEEL"].append(block([a, y + 0.35, 1.6], [b, 8.4, depth - 3.0]))
            out["GLASS_CURTAIN"].append(quads([[[a, y + 0.35, depth - 2.6], [b, y + 0.35, depth - 2.6], [b, 8.4, depth - 2.6], [a, 8.4, depth - 2.6]]], [[[0, 1], [(b - a) / 6, 1], [(b - a) / 6, 0], [0, 0]]]))
            for h in (0.85, 1.2):
                out["WHITE_STEEL"].append(block([a, y + 0.35 + h, depth + 0.3], [b, y + 0.4 + h, depth + 0.36], bottom=True))
            for x in np.arange(a, b + 0.1, bay):
                out["WHITE_STEEL"].append(vn.beam([x, y + 0.3, -1.1], [x, 8.9, -1.5], 0.2))
                out["WHITE_STEEL"].append(vn.beam([x, 6.4, 0.9], [x, 8.8, -1.5], 0.12, sides=3))
            # the cloth: low rims, a gentle back, two sharp points
            x = np.linspace(a - 0.8, b + 0.8, 15)
            z = np.linspace(-2.0, depth + 1.4, 9)
            points = [a + (b - a) * t for t in (0.25, 0.75)]
            away = np.stack([np.hypot(x[:, None] - q, z[None] - depth * 0.42) for q in points]).min(0)
            crown = np.sin((z - z[0]) / (z[-1] - z[0]) * np.pi)
            rows = 8.8 + 1.4 * crown[None] ** 0.7 + 4.2 * np.exp(-away / 2.6) + 0.22 * np.cos((x - a) / (b - a) * 8 * np.pi)[:, None] * (1 - crown[None])
            for name, some in cloth(x, [z] * len(x), rows).items():
                # the pits look towards -z, so the front rim is the first column
                out[name] += some
            for q in points:
                out["WHITE_STEEL"].append(vn.beam([q, 9.5, depth * 0.42], [q, 15.6, depth * 0.42], 0.22))
        if p < bays:
            c = -half + (p + 1) * bay
            out["SANDSTONE"] += [block([b + 0.15, y + 0.35, -0.9], [c - 0.15, 10.0, depth + 0.3]), block([b - 0.1, 9.6, -1.1], [c + 0.1, 10.15, depth + 0.5], bottom=True)]
            for m in range(3):          # cooling machines behind the parapet
                out["STAND_FASCIA"].append(block([b + 1.2, 10.1, 6 + m * 5.5], [c - 1.4, 11.7, 9.6 + m * 5.5]))
            if n % 2 == 0:
                out["DARK_STEEL"].append(block([b + 0.3, 10.4, -0.6], [c - 0.3, 14.6, -0.1], bottom=True))
                out["SCREEN_FACE"].append(quads([[[c - 0.6, 10.7, -0.64], [b + 0.6, 10.7, -0.64], [b + 0.6, 14.3, -0.64], [c - 0.6, 14.3, -0.64]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
        first = p + 1
    # the back of the garages: stone with arches and doors
    out["SAND_ARCADE"].append(quads([[[-half, -0.6, depth + 0.02], [half, -0.6, depth + 0.02], [half, y, depth + 0.02], [-half, y, depth + 0.02]]], [[[0, 1], [2 * half / 12, 1], [2 * half / 12, 0.36], [0, 0.36]]]))
    return out, 16.0


def race_control(wide=64.0, deep=28.0):
    """The stone house at the end of the pits: three floors with deep windows, a membrane on its roof. Front towards -z."""
    out = {k: [] for k in ("SANDSTONE", "SAND_ARCADE", "GLASS_CURTAIN", "WHITE_STEEL", "DARK_STEEL")}
    half = wide / 2
    # a long low wing, a main house and a corner tower
    out["SANDSTONE"] += [block([-half, -1, 0], [half, 10.2, deep]), block([-half + 4, 10.2, 2], [half - 14, 14.4, deep - 3]), block([half - 13, 10.2, 1], [half - 1, 17.2, 14])]
    for x in np.arange(-half + 3, half - 3, 4.6):
        for y in (1.2, 6.0):
            for z, s in ((-0.03, -1), (deep + 0.03, 1)):
                q = [[x + 2.6, y, z], [x, y, z], [x, y + 2.6, z], [x + 2.6, y + 2.6, z]]
                out["GLASS_CURTAIN"].append(quads([q if s < 0 else q[::-1]], [[[0, .9], [.4, .9], [.4, .1], [0, .1]]]))
    for x in (-half + 8, -half + 22):          # tall glazed bays
        out["DARK_STEEL"].append(block([x - 0.3, 3.8, -0.9], [x + 9.3, 13.2, 0.1], bottom=True))
        out["GLASS_CURTAIN"].append(quads([[[x + 9, 4.2, -0.95], [x, 4.2, -0.95], [x, 12.9, -0.95], [x + 9, 12.9, -0.95]]], [[[0, 2], [1.5, 2], [1.5, 0], [0, 0]]]))
    for x in np.arange(half - 11.5, half - 2.5, 3.0):
        for y in (11.6, 14.4):
            out["GLASS_CURTAIN"].append(quads([[[x + 1.4, y, 0.97], [x, y, 0.97], [x, y + 1.6, 0.97], [x + 1.4, y + 1.6, 0.97]]], [[[0, .9], [.25, .9], [.25, .1], [0, .1]]]))
    for x in np.arange(-half, half, 2.0):          # crenels
        out["SANDSTONE"].append(block([x + 0.3, 10.2, 0.0], [x + 1.3, 10.9, 0.5]))
    a, b = -half + 2, half - 15
    x, z = np.linspace(a, b, 15), np.linspace(0.5, deep - 1, 9)
    peaks = [a + (b - a) * t for t in (0.2, 0.5, 0.8)]
    away = np.stack([np.hypot(x[:, None] - q, z[None] - deep * 0.5) for q in peaks]).min(0)
    out = vn.join(out, cloth(x, [z] * len(x), 16.3 + 5.4 * np.exp(-away / 4.0) + 0.4 * np.cos((x - a) / (b - a) * 6 * np.pi)[:, None]))
    for q in peaks:
        out["WHITE_STEEL"].append(vn.beam([q, 14, deep * 0.5], [q, 24.6, deep * 0.5], 0.25))
    for p in x[::7]:
        out["WHITE_STEEL"] += [vn.beam([p, 14, r], [p, 16.4, r], 0.25) for r in (z[0] + 0.3, z[-1] - 0.3)]
    return out


def villa(wide=44.0, deep=19.0, high=4.4):
    """A guest house of the paddock: a low stone box round a shaded court. Centred, front towards -z."""
    x, z = wide / 2, deep / 2
    out = {"SANDSTONE": [block([-x, -1, -z], [-x + 13, high, z]), block([x - 13, -1, -z], [x, high, z]), block([-x + 13, -1, -z + 7], [x - 13, high - 0.4, z])],
           "GLASS_CURTAIN": [quads([[[x - 13, 0, -z + 6.95], [-x + 13, 0, -z + 6.95], [-x + 13, 3.2, -z + 6.95], [x - 13, 3.2, -z + 6.95]]], [[[0, 1], [3, 1], [3, 0], [0, 0]]])], "WHITE_STEEL": [], "STAND_CONCRETE": [block([-x - 1, -1, -z - 2], [x + 1, 0.12, z + 1])]}
    for q in (-x, x - 13):
        out["GLASS_CURTAIN"].append(quads([[[q + 10, 0.4, -z - 0.03], [q + 3, 0.4, -z - 0.03], [q + 3, 3.0, -z - 0.03], [q + 10, 3.0, -z - 0.03]]], [[[0, 1], [1.2, 1], [1.2, 0], [0, 0]]]))
    a = np.linspace(-x + 11.5, x - 11.5, 11)
    b = np.linspace(-z - 1.5, z - 3, 7)
    away = np.stack([np.hypot(a[:, None] - q, b[None] + 1.5) for q in (-4.6, 4.6)]).min(0)
    out = vn.join(out, cloth(a, [b] * len(a), high + 0.7 + 3.4 * np.exp(-away / 2.4) + 0.3 * np.cos(a / 5.2 * np.pi)[:, None]))
    for q in (-4.6, 4.6):
        out["WHITE_STEEL"].append(vn.beam([q, 0, -1.5], [q, high + 5.0, -1.5], 0.2))
    for q in (a[0] + 0.3, a[-1] - 0.3):
        out["WHITE_STEEL"].append(vn.beam([q, 0, b[0] + 0.3], [q, high + 0.8, b[0] + 0.3], 0.18))
    return out


# --- the tower ---
def round_house(turns=36):
    """The landmark: eight glass floors behind blue rims on a green drum, a crown of white cloth and the flag above."""
    out = {k: [] for k in ("GLASS_FRONT", "TOWER_RIM", "STAND_CONCRETE", "SANDSTONE", "OASIS_GREEN", "MEMBRANE", "WHITE_STEEL", "FLAGS", "DARK_STEEL", "STAND_FASCIA")}
    t = np.linspace(0, 2 * np.pi, turns + 1)[::-1]
    ring = lambda r, y: np.c_[np.cos(t) * r, np.full(len(t), y), np.sin(t) * r]

    def band(kind, a, b, tall=1.0, wide=0.5):
        out[kind].append(quads([[a[i], a[i + 1], b[i + 1], b[i]] for i in range(turns)], [[[i * wide, tall], [(i + 1) * wide, tall], [(i + 1) * wide, 0], [i * wide, 0]] for i in range(turns)]))
    band("SANDSTONE", ring(25.5, -4), ring(25.5, 1.5), 1.4, 1.1)
    band("STAND_CONCRETE", ring(25.5, 1.5), ring(16, 1.5), 2)
    band("GLASS_FRONT", ring(15.5, 1.5), ring(15.5, 7.6), 1)
    band("OASIS_GREEN", ring(22.5, 6.6), ring(16.5, 9.4), 1)
    band("DARK_STEEL", ring(16.0, 6.9), ring(22.5, 6.6), 1)
    floors, storey = 8, 4.1
    for f in range(floors):
        y = 9.4 + f * storey
        r = 17.6 + 0.24 * f          # it widens a little towards the top
        band("GLASS_FRONT", ring(r - 2.6, y), ring(r - 2.6, y + storey), 1)
        band("STAND_FASCIA", ring(r + 0.1, y + 0.1), ring(r - 2.7, y + 0.1), 0.5)
        band("DARK_STEEL", ring(r - 2.7, y - 0.12), ring(r + 0.1, y - 0.12), 0.5)
        band("TOWER_RIM", ring(r + 0.15, y - 0.55), ring(r + 0.75, y + 1.35), 1)
        band("TOWER_RIM", ring(r + 0.6, y + 1.35)[::-1], ring(r, y - 0.55)[::-1], 1)
        if f:
            for i in range(0, turns, 3):
                p = ring(r - 0.2, y)[i]
                out["WHITE_STEEL"].append(vn.beam(p - [0, storey, 0], p, 0.22, sides=3))
    top = 9.4 + floors * storey
    band("STAND_CONCRETE", ring(19.6, top), ring(0.1, top), 2)
    band("DARK_STEEL", ring(16.8, top - 0.1), ring(19.6, top), 0.5)
    band("GLASS_FRONT", ring(11, top), ring(11, top + 3.6), 1)
    band("STAND_CONCRETE", ring(11, top + 3.6), ring(0.1, top + 4.0), 2)
    # the crown: twelve sails, high at their masts, low between them
    sails, fine = 12, 72
    a = np.linspace(0, 2 * np.pi, fine + 1)
    near = np.abs((a * sails / (2 * np.pi)) % 1 - 0.5) * 2          # 1 at a mast, 0 half way
    rows = np.stack([np.c_[np.cos(a) * r, top + low + high * near ** p, np.sin(a) * r] for r, low, high, p in ((21.6, 1.2, 1.3, 2.0), (18.5, 2.0, 5.2, 3.0), (15.0, 2.6, 2.2, 2.0), (12.0, 3.0, 0.8, 1.5))], 1)
    cells = [[rows[i, j], rows[i, j + 1], rows[i + 1, j + 1], rows[i + 1, j]] for i in range(fine) for j in range(3)]
    flat = [[[0, 0], [0, .4], [.2, .4], [.2, 0]]]
    out["MEMBRANE"].append(quads(cells + [c[::-1] for c in cells], flat * (2 * len(cells))))
    for i in range(sails):
        w = 2 * np.pi * i / sails
        out["WHITE_STEEL"].append(vn.beam([np.cos(w) * 18.5, top, np.sin(w) * 18.5], [np.cos(w) * 18.7, top + 9.4, np.sin(w) * 18.7], 0.2, sides=3))
    out["WHITE_STEEL"].append(vn.beam([0, top + 3, 0], [0, top + 17, 0], 0.3))
    # its porch: two tents over the entrance
    for x, z, r in ((-20, 24, 7.5), (-11, 30, 6.5), (-28, 17, 6.0)):
        b = np.linspace(0, 2 * np.pi, 13)[::-1]
        rim = np.c_[x + np.cos(b) * r, 4.2 + 0.7 * np.cos(4 * b), z + np.sin(b) * r]
        mid = np.c_[x + np.cos(b) * r * 0.35, np.full(13, 6.6), z + np.sin(b) * r * 0.35]
        tip = np.tile([x, 11.5, z], (13, 1))
        c = [[p[i], p[i + 1], q[i + 1], q[i]] for p, q in ((rim, mid), (mid, tip)) for i in range(12)]
        out["MEMBRANE"].append(quads(c + [q[::-1] for q in c], flat * (2 * len(c))))
        out["WHITE_STEEL"].append(vn.beam([x, 0, z], [x, 11.6, z], 0.2))
    return out


def tall_mast(high=31.0):
    """A floodlight mast: a tapered pole and a rack of sixteen lamps that looks towards +z."""
    out = {"STAND_FASCIA": [vn.beam([0, -1, 0], [0, 2.2, 0], 0.95, sides=8), vn.beam([0, 2.2, 0], [0, high * 0.55, 0], 0.62, sides=8), vn.beam([0, high * 0.55, 0], [0, high + 2.6, 0], 0.42, sides=8)],
           "STAND_CONCRETE": [block([-0.9, -1, -0.9], [0.9, 0.3, 0.9])], "LAMP_RACK": [], "LAMP_FACE": []}
    for row in range(4):
        y = high + row * 1.05
        out["LAMP_RACK"].append(block([-2.5, y - 0.09, 0.3], [2.5, y + 0.05, 0.42], bottom=True))
        for x in (-2.1, -0.7, 0.7, 2.1):
            out["LAMP_RACK"].append(block([x - 0.42, y - 0.4, 0.42], [x + 0.42, y + 0.4, 0.8], bottom=True))
            out["LAMP_FACE"].append(quads([[[x - 0.36, y - 0.36, 0.83], [x + 0.36, y - 0.36, 0.83], [x + 0.36, y + 0.34, 0.83], [x - 0.36, y + 0.34, 0.83]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    return out


def dome(radius=30.0):
    """A white event dome with a smaller one before it."""
    out = {"MEMBRANE": [], "DARK_STEEL": [block([-2.5, -1, radius * 1.36], [2.5, 3.4, radius * 1.42], bottom=True)]}
    for x, z, r in ((0, 0, radius), (0, radius * 0.95, radius * 0.5)):
        a, b = np.linspace(0, 2 * np.pi, 25)[::-1], np.linspace(-0.06, np.pi / 2, 8)
        p = np.stack([np.stack([x + np.cos(a) * np.cos(e) * r, np.full(25, np.sin(e) * r), z + np.sin(a) * np.cos(e) * r], 1) for e in b])
        c = [[p[j, i], p[j, i + 1], p[j + 1, i + 1], p[j + 1, i]] for j in range(7) for i in range(24)]
        out["MEMBRANE"].append(quads(c, [[[i * r / 32, j * r / 16], [(i + 1) * r / 32, j * r / 16], [(i + 1) * r / 32, (j + 1) * r / 16], [i * r / 32, (j + 1) * r / 16]] for j in range(7) for i in range(24)]))
    return out


def theatre(radius=76.0, high=13.5, turns=32):
    """An open-air theatre: a colonnade round a bowl of seats, open towards its stage."""
    out = {k: [] for k in ("SAND_ARCADE", "SANDSTONE", "WHITE_STEEL", "STAND_CONCRETE", "DARK_STEEL", "STAND_FASCIA")}
    t = np.linspace(np.radians(-40), np.radians(220), turns + 1)[::-1]
    ring = lambda r, y: np.c_[np.cos(t) * r, np.full(len(t), y), np.sin(t) * r]
    step = radius * np.radians(260) / turns

    def band(kind, a, b, tall, wide):
        out[kind].append(quads([[a[i], a[i + 1], b[i + 1], b[i]] for i in range(turns)], [[[i * wide, tall], [(i + 1) * wide, tall], [(i + 1) * wide, 0], [i * wide, 0]] for i in range(turns)]))
    band("SAND_ARCADE", ring(radius - 5, -2), ring(radius - 5, 7.4), 1, step / 12)
    band("DARK_STEEL", ring(radius - 5, 7.4), ring(radius - 5, high - 1), 1, 1)
    band("STAND_FASCIA", ring(radius + 1, high), ring(radius - 16, high + 1.6), 1, 1)
    band("DARK_STEEL", ring(radius - 16, high + 1.0), ring(radius + 1, high - 0.6), 1, 1)
    band("SANDSTONE", ring(radius + 1, high - 0.6), ring(radius + 1, high), 0.2, step / 4)
    band("STAND_CONCRETE", ring(radius - 7, 8.0), ring(radius - 42, 0.2), 4, 1)
    band("DARK_STEEL", ring(radius - 16, high + 1.6)[::-1], ring(radius - 16, high + 1.0)[::-1], 1, 1)
    for p in ring(radius - 0.6, 0)[::2]:
        out["SANDSTONE"].append(block([p[0] - 0.55, -2, p[2] - 0.55], [p[0] + 0.55, high - 0.6, p[2] + 0.55]))
    out["SANDSTONE"].append(block([-26, -2, -radius + 14], [26, 11, -radius + 26]))
    return out


def solar_park(wide=304.0, deep=131.0, rows=12):
    """Rows of solar panels that shade a car park."""
    out = {"SOLAR": [], "WHITE_STEEL": []}
    gap = wide / rows
    for k in range(rows):
        x = -wide / 2 + (k + 0.5) * gap
        a, b = x - 5.2, x + 5.2
        top = [[a, 3.3, -deep / 2], [a, 3.3, deep / 2], [b, 4.7, deep / 2], [b, 4.7, -deep / 2]]
        out["SOLAR"].append(quads([top], [[[0, 0], [deep / 8, 0], [deep / 8, 1.3], [0, 1.3]]]))
        out["WHITE_STEEL"].append(quads([[[p[0], p[1] - 0.12, p[2]] for p in top[::-1]]], [[[0, 0], [1, 0], [1, 1], [0, 1]]]))
        for z in np.arange(-deep / 2 + 4, deep / 2, 15):
            out["WHITE_STEEL"].append(vn.beam([x, -0.5, z], [x, 3.9, z], 0.3, sides=3))
    return out


def panels_picture():
    image = Image.new("RGB", (256, 256), (20, 32, 74))
    pen = ImageDraw.Draw(image)
    for k in range(0, 256, 32):
        pen.line([k, 0, k, 255], fill=(54, 68, 108), width=1)
        pen.line([0, k, 255, k], fill=(54, 68, 108), width=1)
    for k in range(0, 256, 128):
        pen.line([k, 0, k, 255], fill=(150, 154, 160), width=4)
        pen.line([0, k, 255, k], fill=(150, 154, 160), width=4)
    return image


def arch_gantry(left=-17.8, right=17.8, low=5.3, high=9.9):
    """A white bow over the road on splayed lattice legs, with a row of lamps under it; the road runs along z."""
    out = {"WHITE_STEEL": [], "MEMBRANE": [], "DARK_STEEL": []}
    x = np.linspace(-13.6, 13.6, 17)
    top = high - 1.5 * (x / 13.6) ** 2
    under = low + 0.5 * (1 - (x / 13.6) ** 2)
    for z, flip in ((-1.5, False), (1.5, True)):
        c = [[[x[i], under[i], z], [x[i + 1], under[i + 1], z], [x[i + 1], top[i + 1], z], [x[i], top[i], z]] for i in range(16)]
        out["MEMBRANE"].append(quads(c + [q[::-1] for q in c], [[[0, 0], [.2, 0], [.2, .5], [0, .5]]] * 32))
    for line in (under, top):
        c = [[[x[i], line[i], -1.5], [x[i + 1], line[i + 1], -1.5], [x[i + 1], line[i + 1], 1.5], [x[i], line[i], 1.5]] for i in range(16)]
        out["MEMBRANE"].append(quads(c + [q[::-1] for q in c], [[[0, 0], [.2, 0], [.2, .3], [0, .3]]] * 32))
    for side, foot in ((-1, left), (1, right)):
        for z in (-1.5, 1.5):
            inner = [[side * 13.6, low, z], [foot - side * 1.6, -0.6, z]]
            outer = [[side * 16.4, high - 1.2, z], [foot, -0.6, z]]
            out["WHITE_STEEL"] += [vn.beam(*inner, 0.16, sides=5), vn.beam(*outer, 0.16, sides=5), vn.beam([side * 13.6, high - 1.5, z], outer[0], 0.14, sides=4)]
            at = lambda line, t: [line[0][k] + (line[1][k] - line[0][k]) * t for k in range(3)]
            for k in range(5):
                out["WHITE_STEEL"] += [vn.beam(at(inner, k / 5), at(outer, (k + 1) / 5), 0.08, sides=3), vn.beam(at(outer, k / 5), at(inner, k / 5), 0.08, sides=3)]
    out["DARK_STEEL"].append(block([-0.4, 4.5, -0.4], [2.6, 5.3, 0.1], bottom=True))
    return out


def score_tower(high=25.0):
    """The dark pillar at the pit exit that shows the order of the race."""
    face = lambda z, s: quads([[[-s * 1.35, 9.6, z], [s * 1.35, 9.6, z], [s * 1.35, high - 1.4, z], [-s * 1.35, high - 1.4, z]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]])
    return {"STAND_FASCIA": [block([-1.6, -1, -1.6], [1.6, 9.2, 1.6])], "DARK_STEEL": [block([-1.7, 9.2, -1.7], [1.7, high, 1.7], bottom=True)], "SCREEN_FACE": [face(1.74, 1), face(-1.74, -1)]}


def order_picture():
    """What the screens show: rows of a results list, no names of anyone."""
    from PIL import ImageFont
    image = Image.new("RGB", (128, 512), (10, 11, 14))
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(18)
    rng = np.random.default_rng(3)
    for k in range(20):
        y = 6 + k * 25
        pen.rectangle([6, y, 11, y + 18], fill=[(200, 50, 40), (40, 110, 200), (230, 160, 40), (60, 170, 120), (210, 210, 214)][rng.integers(5)])
        pen.text((18, y - 2), str(k + 1), font=font, fill=(236, 236, 232))
        pen.text((58, y - 2), f"+{k * 1.7 + rng.random():.1f}" if k else "LAP 1", font=font, fill=(150, 214, 160) if k else (240, 210, 90))
    return image


def images():
    """The materials these buildings need, as the builder keeps them: picture, blending, roughness, how far they are seen."""
    return {"SANDSTONE": (sandstone(), None, 0.95, 900), "SAND_ARCADE": (arcade(), None, 0.9, 700), "MEMBRANE": (membrane_cloth(), None, 0.75, 2500), "TOWER_RIM": (louvres(), None, 0.5, 2500),
            "OASIS_GREEN": (shade(Image.new("RGB", (64, 64), (22, 92, 62)), 96, 0.04), None, 0.7, 600), "CANVAS": (shade(Image.new("RGB", (128, 128), (188, 188, 180)), 97, 0.05, (1, 6)), None, 0.8, 900),
            "WHITE_STEEL": (shade(Image.new("RGB", (64, 64), (198, 200, 202)), 98, 0.04), None, 0.6, 1200),
            "SOLAR": (panels_picture(), None, 0.35, 900),
            "LAMP_RACK": (lamp_rack(), None, 0.6, 1500), "SCREEN_FACE": (order_picture(), None, 0.5, 600)}
