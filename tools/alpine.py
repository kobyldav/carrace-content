"""Buildings of the circuit in the hills: the main stand with its glass hall, terraced pits, stands of steel, the driving centre.

Drawn for this place. Every function returns parts by material, x along, and the
front at z = 0; the stands look towards +z, the houses towards -z.
"""
import numpy as np
from PIL import Image, ImageDraw

import venue as vn
from oasis import order_picture
from scenery import block, quads, shade

beam = vn.beam


# --- pictures ---
def hall_glass(seed=71):
    """Green grey panes in a fine grid; a few are open or lit."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 256))
    pen = ImageDraw.Draw(image)
    for i in range(8):
        for j in range(4):
            tone = rng.uniform(0.86, 1.12) * (1.18 - 0.1 * j)
            colour = np.array((58, 84, 86)) * tone + np.array((24, 18, 4)) * (rng.random() < 0.07)
            pen.rectangle([i * 64, j * 64, i * 64 + 63, j * 64 + 63], fill=tuple(int(c) for c in colour))
            pen.polygon([(i * 64 + 6, j * 64 + 60), (i * 64 + 26, j * 64 + 4), (i * 64 + 40, j * 64 + 4), (i * 64 + 20, j * 64 + 60)], fill=tuple(int(c * 1.12) for c in colour))
    for i in range(9):
        pen.line([(i * 64, 0), (i * 64, 256)], fill=(30, 36, 38), width=3)
    for j in range(5):
        pen.line([(0, j * 64), (512, j * 64)], fill=(34, 40, 42), width=3 if j % 2 else 5)
    return shade(image, seed, 0.02)


def ribbed_sheet(seed=72):
    """The light underside of a steel roof."""
    x = np.arange(256)
    wave = 214 + 38 * np.sin(x / 256 * 2 * np.pi * 16)
    image = Image.fromarray(np.uint8(np.repeat(np.stack([wave * 0.99, wave, wave * 1.02], -1)[None], 128, 0)))
    return shade(image, seed, 0.03)


def seat_rows(colour, seed):
    """Eight rows of empty seats, seen from the front."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 256), (112, 112, 110))
    pen = ImageDraw.Draw(image)
    for row in range(8):
        y = row * 32
        for k in range(32):
            c = np.array(colour) * rng.uniform(0.88, 1.1)
            pen.rounded_rectangle([k * 16 + 1, y + 5, k * 16 + 13, y + 20], 3, fill=tuple(int(v) for v in c))
            pen.rectangle([k * 16 + 1, y + 20, k * 16 + 13, y + 24], fill=tuple(int(v * 0.72) for v in c))
        pen.rectangle([0, y + 27, 512, y + 31], fill=(82, 82, 82))
    return shade(image, seed, 0.03)


def window_grid(seed=75):
    """White frames round dark glass: the light houses on the pit roof."""
    image = Image.new("RGB", (256, 128), (196, 198, 198))
    pen = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    for i in range(4):
        for j in range(2):
            c = np.array((40, 48, 54)) * rng.uniform(0.8, 1.3)
            pen.rectangle([i * 64 + 5, j * 60 + 8, i * 64 + 59, j * 60 + 60], fill=tuple(int(v) for v in c))
            pen.line([(i * 64 + 32, j * 60 + 8), (i * 64 + 32, j * 60 + 60)], fill=(176, 178, 178), width=2)
    return shade(image, seed, 0.02)


def balloon_cloth(a, b, c, seed):
    """Gores of a hot air balloon in three colours, with a belt."""
    image = Image.new("RGB", (512, 256))
    pen = ImageDraw.Draw(image)
    for k in range(16):
        pen.rectangle([k * 32, 0, k * 32 + 31, 255], fill=(a, b)[k % 2])
    for k in range(16):
        pen.polygon([(k * 32, 120), (k * 32 + 16, 92), (k * 32 + 32, 120), (k * 32 + 16, 148)], fill=c)
    pen.rectangle([0, 200, 512, 212], fill=c)
    return shade(image, seed, 0.02)


def images():
    plain = lambda colour, seed, noise=0.04: shade(Image.new("RGB", (64, 64), colour), seed, noise)
    return {"HALL_GLASS": (hall_glass(), None, 0.22, 1800), "ROOF_SHEET": (ribbed_sheet(), None, 0.7, 900), "ROOF_STEEL": (plain((74, 70, 68), 73), None, 0.7, 900),
            "SEATS_BLUE": (seat_rows((40, 56, 118), 74), None, 0.75, 1200), "SEATS_GREY": (seat_rows((142, 146, 150), 76), None, 0.8, 1200),
            "WHITE_SHELL": (plain((190, 192, 194), 77), None, 0.55, 2000), "WINDOW_GRID": (window_grid(), None, 0.45, 900), "WOOD_WALL": (vn.panels((150, 118, 70), 78), None, 0.85, 700),
            "SCREEN_FACE": (order_picture(), None, 0.5, 600),
            "BALLOON_A": (balloon_cloth((30, 46, 92), (196, 160, 46), (178, 40, 40), 79), None, 0.8, 3000), "BALLOON_B": (balloon_cloth((168, 36, 40), (196, 194, 186), (30, 46, 92), 80), None, 0.8, 3000)}


# --- helpers ---
def add(out, name, part):
    out.setdefault(name, []).append(part)


def face(out, name, corners, tile=4.0, both=False):
    """One flat face; the picture runs along its first edge and up its second."""
    q = np.array(corners, float)
    w, h = np.linalg.norm(q[1] - q[0]) / tile, np.linalg.norm(q[2] - q[1]) / tile
    uv = np.array([[0, h], [w, h], [w, 0], [0, 0]])
    add(out, name, quads([q, q[::-1]] if both else [q], [uv, uv[::-1]] if both else [uv]))


def shell(out, line, x0, x1, names, cut=None, tile=4.0):
    """A long body along x with this outline [(y, z), ...], one material per side; cut moves each corner of the ends outwards."""
    cut = cut or [0] * len(line)
    a = np.array([[x0 - c, y, z] for (y, z), c in zip(line, cut)])
    b = np.array([[x1 + c, y, z] for (y, z), c in zip(line, cut)])
    n = len(line)
    for k, name in enumerate(names):
        j = (k + 1) % n
        face(out, name, [a[k], b[k], b[j], a[j]], tile, both=True)
    return a, b


# --- the main stand ---
def seats(length, depth, first=2.1):
    return vn.stand(length, depth, False, first=first)


def roof_bay(out, wide, depth, low=12.4, high=15.8, rows=6):
    """A flat steel roof that rises towards the track, on raking piers of concrete behind the last row."""
    half, back, front = wide / 2, -depth - 3.4, 1.2
    y = lambda z: low + (high - low) * (z - back) / (front - back)
    face(out, "ROOF_SHEET", [[-half, y(back), back], [half, y(back), back], [half, y(front), front], [-half, y(front), front]], 4.0, both=True)
    face(out, "STAND_ROOF", [[-half, y(front) + 0.42, front], [half, y(front) + 0.42, front], [half, y(back) + 0.42, back], [-half, y(back) + 0.42, back]], 4.0, both=True)
    for z in (front, back):
        add(out, "WHITE_SHELL", block([-half, y(z) - 0.3, z - 0.09], [half, y(z) + 0.5, z + 0.09], bottom=True))
    for z in np.linspace(back + 1, front - 0.4, rows + 1):
        add(out, "ROOF_STEEL", block([-half, y(z) - 0.34, z - 0.1], [half, y(z) - 0.04, z + 0.1], bottom=True))
    for x in (0, half):
        add(out, "ROOF_STEEL", beam([x, y(back) - 0.4, back + 0.2], [x, y(front) - 0.25, front - 0.1], 0.42 if x == 0 else 0.2))
    foot, top, z0, z1 = -3.0, y(-depth + 3.2) - 0.3, -depth - 2.6, -depth + 3.2
    p = np.array([[foot, z0 - 0.7], [foot, z0 + 0.9], [top - 4.4, z0 + 0.9], [top, z1 + 0.8], [top, z1 - 0.8], [top - 4.4, z0 - 0.7]])
    for x, s in ((-0.45, -1), (0.45, 1)):
        for piece in ([0, 1, 2, 5], [5, 2, 3, 4]):
            q = np.array([[x, *p[i]] for i in piece])
            add(out, "STAND_CONCRETE", quads([q, q[::-1]], [q[:, [2, 1]] / 4, q[::-1][:, [2, 1]] / 4]))
    for i in range(6):
        j = (i + 1) % 6
        face(out, "STAND_CONCRETE", [[-0.45, *p[i]], [0.45, *p[i]], [0.45, *p[j]], [-0.45, *p[j]]], 4.0, both=True)
    add(out, "ROOF_STEEL", beam([0, y(back + 0.4) - 0.4, back + 0.4], [0, top - 4.0, z0], 0.24))
    add(out, "DARK_STEEL", block([-0.4, y(-3) - 1.3, -3.4], [0.4, y(-3) - 0.5, -2.8], bottom=True))          # loudspeaker
    for x in (-half / 2, half / 2):
        add(out, "WHITE_SHELL", block([x - 0.6, y(-7) - 0.5, -7.2], [x + 0.6, y(-7) - 0.38, -6.9], bottom=True))      # lamp


def glass_hall(long=97.0, depth=22.0):
    """The hall above the start: a long glass body on piers, its front leaning out over the roof and its ends cut like a bow."""
    out, half = {}, long / 2
    line = [(16.7, 0.4), (23.6, 3.4), (25.4, 1.4), (24.4, -27.5), (15.2, -27.0)]
    a, b = shell(out, line, -half, half, ["HALL_GLASS", "WHITE_SHELL", "WHITE_SHELL", "HALL_GLASS", "WHITE_SHELL"], [-7, 0, 0, -6, -12], 8.0)
    for e, s in ((a, -1), (b, 1)):
        q = e[[0, 1, 2, 3, 4]]
        for piece in ([0, 1, 2], [0, 2, 3], [0, 3, 4]):
            t = np.vstack([q[piece], q[piece[-1]]])
            add(out, "WHITE_SHELL", quads([t, t[::-1]], [t[:, [2, 1]] / 4, t[::-1][:, [2, 1]] / 4]))
        inset = q.mean(0) + (q - q.mean(0)) * 0.78 + [0.06 * s, 0, 0]
        for piece in ([0, 1, 2], [0, 2, 3], [0, 3, 4]):
            t = np.vstack([inset[piece], inset[piece[-1]]]) + [0.25 * s, 0, 0]
            add(out, "HALL_GLASS", quads([t, t[::-1]], [t[:, [2, 1]] / 8, t[::-1][:, [2, 1]] / 8]))
    f = np.array(line)
    for y, z in ((f[0]), (f[1])):          # the white edges round the long window
        add(out, "WHITE_SHELL", block([-half + (7 if y < 20 else 0), y - 0.45, z - 0.35], [half - (7 if y < 20 else 0), y + 0.35, z + 0.25], bottom=True))
    for x in np.arange(-half + 12, half - 8, 14.0):
        add(out, "WHITE_SHELL", beam([x, 8, -depth - 5], [x, 16.0, -depth + 3], 0.9))
        add(out, "WHITE_SHELL", beam([x, 8, -depth - 5], [x, 15.6, -depth - 5.2], 0.7))
    # two glass floors behind the seats that carry it
    w = half + 10
    shell(out, [(-2, -depth - 3.2), (12.0, -depth - 3.2), (12.0, -depth - 17), (-2, -depth - 17)], -w, w, ["HALL_GLASS", "STAND_ROOF", "HALL_GLASS", "DARK_STEEL"], None, 8.0)
    for x in (-w, w):
        face(out, "WINDOW_GRID", [[x, -2, -depth - 3.2], [x, -2, -depth - 17], [x, 12, -depth - 17], [x, 12, -depth - 3.2]], 8.0, both=True)
    for y in (3.6, 7.8, 11.8):
        add(out, "WHITE_SHELL", block([-w - 0.2, y, -depth - 17.3], [w + 0.2, y + 0.5, -depth - 2.9], bottom=True))
    return out


def main_stand(length, depth=22.0, bay=13.75, hall=None):
    """The long stand opposite the pits, bay by bay; the hall stands where hall says, as metres from its middle."""
    count = max(1, round(length / bay))
    wide, out = length / count, []
    for k in range(0, count, 3):
        n = min(3, count - k)
        out.append((seats(wide * n - 0.3, depth), -length / 2 + (k + n / 2) * wide))
    for k in range(count):
        part = {}
        roof_bay(part, wide, depth)
        out.append((part, -length / 2 + (k + 0.5) * wide))
    if hall is not None:
        out.append((glass_hall(depth=depth), hall))
    return out


# --- stands of steel tubes ---
def tier_stand(length, depth, bay=20.0):
    """Two tiers with an aisle between them, stairs up through openings in the upper one, blocks of blue and grey seats, tubes underneath."""
    count = max(1, round(length / bay))
    wide = length / count
    return [(tier_bay(wide - 0.25, depth, k, k == 0, k == count - 1), -length / 2 + (k + 0.5) * wide) for k in range(count)]


def tier_bay(wide, depth, turn, left, right, first=2.4, pitch=0.85, rise=0.5):
    out, half = {}, wide / 2
    rows = max(8, int((depth - 5.0) / pitch))
    low = int(rows * 0.42)
    door = 4.4 / 2          # half width of the opening in the upper tier
    level = lambda r: (first + r * rise + (0.9 if r >= low else 0), -1.6 - r * pitch - (2.0 if r >= low else 0))
    aisles = [-half, -half / 3, half / 3, half] if wide > 14 else [-half, half]
    crowd = np.random.default_rng(turn * 7 + int(depth))
    for tier, (r0, r1) in enumerate(((0, low), (low, rows))):
        y0, z0 = level(r0)
        y1, z1 = level(r1 - 1)
        y1, z1 = y1 + rise, z1 - pitch
        for k, (a, b) in enumerate(zip(aisles, aisles[1:])):
            gap = tier == 1 and turn % 2 == 0 and k == len(aisles) // 2 - 1
            for x0, x1, s0 in ([(a, -door, r0), (door, b, r0), (-door, door, r0 + 6)] if gap else [(a, b, r0)]):
                y, z = level(s0)
                if s0 >= r1 - 1:
                    continue
                blue = (turn // 2 + k + tier) % 3 != 0
                name = "SEATS_BLUE" if blue else "SEATS_GREY"
                n = r1 - s0
                w = (x1 - x0) / 8
                p, q = x0 + (0.5 if x0 == a else 0), x1 - (0.5 if x1 == b else 0)
                add(out, name, quads([[[p, y, z], [q, y, z], [q, y1, z1], [p, y1, z1]]], [[[0, n / 8], [w, n / 8], [w, 0], [0, 0]]]))
                if crowd.random() < 0.82:
                    cards, uv = [], []
                    for r in range(s0, r1):
                        y_, z_ = level(r)
                        v, shift = (r * 7 % 4) / 4, r * 5 / 32 + turn * 0.21
                        cards.append([[p, y_ + 0.02, z_ - 0.32], [q, y_ + 0.02, z_ - 0.32], [q, y_ + 1.06, z_ - 0.5], [p, y_ + 1.06, z_ - 0.5]])
                        uv.append([[p / 16 + shift, v + 0.248], [q / 16 + shift, v + 0.248], [q / 16 + shift, v + 0.004], [p / 16 + shift, v + 0.004]])
                    add(out, "STAND_CROWD", quads(cards, uv))
            for x in {a, b}:          # stairs
                x0, x1 = max(-half, x - 0.5), min(half, x + 0.5)
                add(out, "STAND_CONCRETE", quads([[[x0, y0 + 0.02, z0], [x1, y0 + 0.02, z0], [x1, y1 + 0.02, z1], [x0, y1 + 0.02, z1]]], [[[0, (r1 - r0) / 4], [0.25, (r1 - r0) / 4], [0.25, 0], [0, 0]]]))
                add(out, "STAND_STEEL", beam([x, y0 + 0.95, z0], [x, y1 + 0.95, z1], 0.06, sides=3))
            if gap:          # side walls and the dark passage
                y, z = level(r0 + 6)
                face(out, "DARK_STEEL", [[-door, y0 - 0.6, z - 0.4], [door, y0 - 0.6, z - 0.4], [door, y, z - 0.4], [-door, y, z - 0.4]], 4.0, both=True)
                for x in (-door, door):
                    face(out, "STAND_FASCIA", [[x, y0 - 0.6, z0 + 0.3], [x, y0 - 0.6, z], [x, y + 0.9, z], [x, y0 + 0.9, z0 + 0.3]], 4.0, both=True)
                add(out, "STAND_STEEL", block([-door, y + 0.9, z - 0.45], [door, y + 0.97, z - 0.37], bottom=True))
        # the edge below each tier: a panel and rails
        add(out, "STAND_FASCIA", block([-half, y0 - 1.2, z0 + 0.35], [half, y0 - 0.15, z0 + 0.45], bottom=True))
        for h in (0.25, 0.6, 0.95):
            add(out, "STAND_STEEL", block([-half, y0 + h - 0.15, z0 + 0.36], [half, y0 + h - 0.1, z0 + 0.44], bottom=True))
    ya, za = level(low - 1)
    yb, zb = level(low)
    add(out, "STAND_CONCRETE", block([-half, ya + rise - 0.15, zb + 0.2], [half, ya + rise, za - pitch + 0.1], bottom=True))
    top, back = level(rows - 1)
    top, back = top + rise, back - pitch
    # the last row: a low wall of cloth and rails
    add(out, "STAND_FASCIA", quads([[[-half, top - 0.6, back], [half, top - 0.6, back], [half, top + 1.3, back], [-half, top + 1.3, back]][::s] for s in (1, -1)], [[[0, .5], [wide / 8, .5], [wide / 8, 0], [0, 0]]] * 2))
    # tubes underneath: legs, rails and crosses
    legs = np.linspace(-1.8, back + 0.2, 5)
    under = lambda z: first - 0.8 + (top - first) * (-1.6 - z) / (-1.6 - back)
    for x in np.linspace(-half + 0.1, half - 0.1, 5):
        for z in legs:
            add(out, "STAND_STEEL", beam([x, -4, z], [x, under(z), z], 0.12, sides=4))
        add(out, "STAND_STEEL", beam([x, under(legs[0]), legs[0]], [x, under(legs[-1]), legs[-1]], 0.2, sides=4))
        for y in np.arange(2.2, under(legs[-1]), 2.4):
            z0 = legs[0] + (legs[-1] - legs[0]) * np.clip((y - under(legs[0])) / (under(legs[-1]) - under(legs[0])), 0, 1)
            add(out, "STAND_STEEL", beam([x, y, z0], [x, y, legs[-1]], 0.07, sides=3))
        add(out, "STAND_STEEL", beam([x, 0, legs[-2]], [x, under(legs[-1]) - 0.4, legs[-1]], 0.08, sides=3))
    cells = np.linspace(-half + 0.1, half - 0.1, 5)
    for x0, x1 in zip(cells, cells[1:]):
        for y in np.arange(0, under(legs[-1]) - 2.4, 4.8):
            add(out, "STAND_STEEL", beam([x0, y, legs[-1]], [x1, y + 2.4, legs[-1]], 0.07, sides=3))
        for y in np.arange(2.2, under(legs[-1]), 2.4):
            add(out, "STAND_STEEL", beam([x0, y, legs[-1]], [x1, y, legs[-1]], 0.07, sides=3))
    for x, edge in ((-half, left), (half, right)):
        if edge:          # the open ends get a printed sheet and a flag mast
            q = np.array([[x, first - 0.6, -1.4], [x, first + 0.9, -1.4], [x, top + 1.3, back], [x, top - 1.6, back]])
            for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
                add(out, "STAND_FASCIA", quads([q[order]], [np.c_[q[order][:, 2] / 8, q[order][:, 1] / 8]]))
    for x in np.arange(-half + 5, half, 10):
        add(out, "WHITE_SHELL", beam([x, top - 1, back - 0.1], [x, top + 7.5, back - 0.1], 0.12, sides=4))
    return out


# --- the pits ---
def terraces(out, half, bay, bays, depth, tower=44.0):
    """Two open decks above the garages with white and black houses on the roof; at one end the white house of the race control."""
    y, end = 4.5, half - tower
    for name in ("WHITE_SHELL", "WINDOW_GRID", "HALL_GLASS", "SEATS_BLUE", "SEATS_GREY", "ROOF_STEEL", "SCREEN_FACE"):
        out.setdefault(name, [])
    # the deck above the lane
    out["STAND_CONCRETE"].append(block([-half - 0.6, y - 0.1, -2.6], [end, y + 0.4, depth + 0.6], bottom=True))
    out["STAND_FASCIA"].append(block([-half - 0.6, y - 0.15, -2.75], [end, y + 1.45, -2.6], bottom=True))
    a, b, c = y + 0.4, y + 5.2, y + 5.9
    out["HALL_GLASS"].append(quads([[[end, a, 4.2], [-half, a, 4.2], [-half, b, 4.2], [end, b, 4.2]]], [[[0, .5], [(end + half) / 8, .5], [(end + half) / 8, 0], [0, 0]]]))
    face(out, "WINDOW_GRID", [[-half, a, depth], [end, a, depth], [end, b, depth], [-half, b, depth]], 8.0, both=True)
    face(out, "STAND_CONCRETE", [[-half, a, 4.2], [-half, a, depth], [-half, b, depth], [-half, b, 4.2]], 4.0, both=True)
    for r in range(4):          # guests in four rows on the deck
        for x0 in np.arange(-half + 1.5, end - 11, 14.0):
            z, h = -1.7 + r * 1.2, a + r * 0.42
            out["STAND_CONCRETE"].append(block([x0, a - 0.02, z - 0.5], [x0 + 12.4, h, z + 0.7]))
            v = r / 4
            out["STAND_CROWD"].append(quads([[[x0 + 12.2, h, z + 0.25], [x0 + 0.2, h, z + 0.25], [x0 + 0.2, h + 1.02, z + 0.4], [x0 + 12.2, h + 1.02, z + 0.4]]], [[[x0 / 16, v + .248], [x0 / 16 + .75, v + .248], [x0 / 16 + .75, v + .004], [x0 / 16, v + .004]]]))
    for x in np.arange(-half, end + 0.1, bay):
        out["STAND_CONCRETE"].append(block([x - 0.28, a, -2.2], [x + 0.28, b, -1.7]))
    # the roof deck with its long dark band
    out["DARK_STEEL"].append(block([-half - 0.8, b, -3.4], [end, c, depth + 1.4], bottom=True))
    out["STAND_FASCIA"].append(block([-half - 0.8, b + 0.05, -3.55], [end, b + 1.35, -3.4], bottom=True))
    for h in (0.95, 1.3):
        out["STAND_STEEL"].append(block([-half - 0.6, c + h, -3.3], [end, c + h + 0.05, -3.24], bottom=True))
        out["STAND_STEEL"].append(block([-half - 0.6, c + h, depth + 1.1], [end, c + h + 0.05, depth + 1.16], bottom=True))
    for x in np.arange(-half - 0.5, end, 3.5):
        out["STAND_STEEL"].append(block([x - 0.03, c, -3.3], [x + 0.03, c + 1.35, -3.24]))
    long, x, k = end + half, -half + 12, 0
    while x < end - 12:          # houses: three white ones, then a black one with the lift
        dark = k % 4 == 3
        w = 9.0 if dark else 19.0
        x1 = min(x + w, end - 2)
        high, z0, z1 = c + (5.0 if dark else 4.3), 4.0, depth - 1.0
        if dark:
            out["DARK_STEEL"].append(block([x, c, z0 - 1.0], [x1, high, z1 + 1.5]))
        else:
            for q in ([[x1, c, z0], [x, c, z0], [x, high, z0], [x1, high, z0]], [[x, c, z1], [x1, c, z1], [x1, high, z1], [x, high, z1]], [[x, c, z0], [x, c, z1], [x, high, z1], [x, high, z0]], [[x1, c, z1], [x1, c, z0], [x1, high, z0], [x1, high, z1]]):
                face(out, "WINDOW_GRID", q, 8.0, both=True)
            out["WHITE_SHELL"].append(block([x - 0.5, high, z0 - 1.8], [x1 + 0.5, high + 0.45, z1 + 0.5], bottom=True))
            for q in np.arange(x + 0.2, x1, (x1 - x - 0.4) / 4 - 1e-6):
                out["WHITE_SHELL"].append(block([q - 0.12, c, z0 - 1.6], [q + 0.12, high, z0 - 1.36]))
        x, k = x1 + 1.6, k + 1
    for x in np.arange(-half + 6, end, 11.0):          # flag masts along the edge of the roof
        for name, some in vn.shifted(vn.flag_pole(int(x / 11) % 8, 8.0), x, c, -2.9).items():
            out.setdefault(name, []).extend(some)
    # the rostrum above the middle of the lane
    m = (end - half) / 2 + 20
    out["WHITE_SHELL"] += [block([m - 9, a - 0.1, -5.6], [m + 9, a + 0.3, -2.4], bottom=True), block([m - 9, a + 0.3, -5.6], [m + 9, a + 1.2, -5.45], bottom=True)]
    out["DARK_STEEL"].append(block([m - 9, a + 0.3, -1.6], [m + 9, b - 0.3, -1.4]))
    # race control: a white prow on a dark foot, a second one turned back on top
    e = half + 0.8
    out["DARK_STEEL"].append(block([end, y - 0.1, -0.4], [half + 0.4, y + 0.6, depth + 1], bottom=True))
    for y0, x0, x1, z0, z1, lean, high in ((y + 0.6, end + 0.4, e, -2.2, depth + 1.0, 1.4, 4.4), (y + 5.6, end + 17, e - 1.2, 2.6, depth - 1.0, 1.0, 3.8)):
        out["WHITE_SHELL"].append(block([x0 - 0.3, y0 - 0.45, z0 - 0.4], [x1 + 0.3, y0 + 0.35, z1 + 0.4], bottom=True))
        g, t = y0 + 0.35, y0 + high
        f0, f1 = [[x1, g, z0], [x0, g, z0], [x0, t, z0 - lean], [x1, t, z0 - lean]], [[x1, g, z1], [x1, g, z0], [x1 + lean * 0.7, t, z0 - lean], [x1 + lean * 0.7, t, z1]]
        face(out, "WINDOW_GRID", f0, 9.0, both=True)
        face(out, "WINDOW_GRID", f1, 9.0, both=True)
        face(out, "WINDOW_GRID", [[x0, g, z1], [x1, g, z1], [x1 + lean * 0.7, t, z1], [x0, t, z1]], 9.0, both=True)
        face(out, "WHITE_SHELL", [[x0, g, z0], [x0, g, z1], [x0, t, z1], [x0, t, z0 - lean]], 4.0, both=True)
        out["WHITE_SHELL"].append(block([x0 - 0.4, t, z0 - lean - 0.8], [x1 + lean + 0.4, t + 0.7, z1 + 0.5], bottom=True))
        for x in np.linspace(x0, x1, 9):
            out["WHITE_SHELL"].append(beam([x, g, z0 - 0.08], [x, t, z0 - lean - 0.08], 0.3))
    out["DARK_STEEL"].append(block([end + 1.0, y + 5.8, -1.2], [end + 14.0, y + 9.6, -0.9], bottom=True))
    out["SCREEN_FACE"].append(quads([[[end + 13.6, y + 6.1, -1.24], [end + 1.4, y + 6.1, -1.24], [end + 1.4, y + 9.3, -1.24], [end + 13.6, y + 9.3, -1.24]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    # the side of the paddock: a dark foot with doors
    out["STAND_CONCRETE"].append(block([-half, 3.4, depth], [half, 3.9, depth + 1.6], bottom=True))
    for x in np.arange(-half + 4, half - 6, 2 * bay):
        out["DARK_STEEL"].append(block([x, -0.5, depth + 0.02], [x + 4.6, 3.0, depth + 0.1]))
        out["WHITE_SHELL"].append(block([x + 6, 0, depth + 0.02], [x + 7.2, 2.2, depth + 0.1]))
    return out, c + 5.2


# --- around the infield ---
def driving_centre(wide=44.0, deep=20.0):
    """The low house of the driving school: a wooden band under a flat roof, a glass corner, awnings and a row of cars' doors."""
    out, half = {}, wide / 2
    add(out, "STAND_CONCRETE", block([-half - 3, -2, -5], [half + 3, 0.12, deep + 3]))
    for y0, y1, x0, x1, z0, z1 in ((0, 4.4, -half, half, 0, deep), (4.9, 8.6, -half + 5, half - 12, 2, deep - 3)):
        for q in ([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]]):
            face(out, "HALL_GLASS" if q[0][2] == z0 else "WOOD_WALL", q, 8.0, both=True)
        add(out, "WHITE_SHELL", block([x0 - 1.4, y1, z0 - 2.6], [x1 + 1.4, y1 + 0.55, z1 + 1.0], bottom=True))
        for x in np.linspace(x0 + 0.4, x1 - 0.4, 7):
            add(out, "ROOF_STEEL", block([x - 0.1, y0, z0 - 2.2], [x + 0.1, y1, z0 - 2.0]))
    for x in np.arange(-half + 2, half - 3, 5.5):
        add(out, "DARK_STEEL", block([x, 0, deep + 0.02], [x + 3.6, 3.2, deep + 0.1]))
    return out


def filling_station():
    out = {"WHITE_SHELL": [block([-9, 4.4, -7], [9, 5.2, 7], bottom=True)], "ROOF_STEEL": [block([x - 0.2, -1, z - 0.2], [x + 0.2, 4.4, z + 0.2]) for x in (-6, 6) for z in (-3, 3)],
           "STAND_CONCRETE": [block([-7.5, -1, z - 0.7], [7.5, 0.2, z + 0.7]) for z in (-3, 3)], "DARK_STEEL": [block([x - 0.5, 0.2, z - 0.3], [x + 0.5, 1.9, z + 0.3]) for x in (-3, 0, 3) for z in (-3, 3)]}
    return out


def balloon(name, height, radius=9.5):
    """A hot air balloon at rest in the sky."""
    out = {}
    turns, t = 24, np.linspace(0, 1, 13)
    r = radius * np.where(t > 0.42, np.sqrt(np.clip(1 - ((t - 0.42) / 0.58) ** 2, 0, 1)), 0.13 + 0.87 * np.sin(np.minimum(t, 0.42) / 0.42 * np.pi / 2) ** 1.15)
    y = height + 5 + t * radius * 2.35
    a = np.linspace(0, 2 * np.pi, turns + 1)
    p = np.stack([np.cos(a)[:, None] * r, np.broadcast_to(y, (turns + 1, 13)), np.sin(a)[:, None] * r], -1)
    cells = [[p[k + 1, n], p[k, n], p[k, n + 1], p[k + 1, n + 1]] for k in range(turns) for n in range(12)]
    uv = [[[(k + 1) / turns, 1 - t[n]], [k / turns, 1 - t[n]], [k / turns, 1 - t[n + 1]], [(k + 1) / turns, 1 - t[n + 1]]] for k in range(turns) for n in range(12)]
    add(out, name, quads(cells, uv))
    add(out, "WOOD_WALL", block([-0.8, height, -0.8], [0.8, height + 1.2, 0.8], bottom=True))
    for x in (-0.7, 0.7):
        for z in (-0.7, 0.7):
            add(out, "ROOF_STEEL", beam([x, height + 1.2, z], [x * 1.7, height + 5.1, z * 1.7], 0.05, sides=3))
    return out
