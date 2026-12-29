"""Parts that only the second group of circuits needs. Same form as in venue.py: lists of parts by material."""
import numpy as np
from shapely.geometry import Point, Polygon, box
from PIL import Image, ImageDraw

import scenery as sc
import venue as vn


def nation_flags(kind, others):
    """The strip of eight waving flags, every second one the flag of the country."""
    strip = np.asarray(vn.flags(others)(), float)
    flag = Image.new("RGB", (512, 384), (24, 40, 104))
    pen = ImageDraw.Draw(flag)
    if kind == "union":
        for wide, colour in ((76, (238, 238, 236)), (26, (200, 24, 44))):
            pen.line([(0, 0), (512, 384)], fill=colour, width=wide)
            pen.line([(0, 384), (512, 0)], fill=colour, width=wide)
        for wide, colour in ((128, (238, 238, 236)), (76, (200, 24, 44))):
            pen.rectangle([256 - wide / 2, 0, 256 + wide / 2, 384], fill=colour)
            pen.rectangle([0, 192 - wide / 2, 512, 192 + wide / 2], fill=colour)
    elif kind == "lozenge":
        pen.rectangle([0, 0, 512, 384], fill=(20, 140, 66))
        pen.polygon([(36, 192), (256, 32), (476, 192), (256, 352)], fill=(250, 216, 30))
        pen.ellipse([160, 96, 352, 288], fill=(24, 44, 116))
        pen.arc([90, 180, 420, 480], 225, 310, fill=(240, 240, 240), width=18)
    elif kind == "eagle":          # green, white and red with a small brown device
        for k, colour in enumerate(((0, 104, 71), (240, 240, 236), (206, 17, 38))):
            pen.rectangle([k * 512 / 3, 0, (k + 1) * 512 / 3, 384], fill=colour)
        pen.arc([206, 142, 306, 246], 20, 160, fill=(70, 120, 60), width=12)
        pen.polygon([(222, 170), (256, 134), (292, 168), (272, 214), (240, 216)], fill=(122, 84, 50))
    small = np.asarray(flag.resize((128, 96), Image.LANCZOS), float)
    fold = 1 + 0.16 * np.sin(np.arange(1024) / 128 * 2 * np.pi * 1.5)
    for k in range(0, 8, 2):
        strip[:, k * 128:(k + 1) * 128] = small
    strip[:, :] = np.clip(strip, 0, 255)
    for k in range(0, 8, 2):
        strip[:, k * 128:(k + 1) * 128] *= fold[None, k * 128:(k + 1) * 128, None]
    return Image.fromarray(np.uint8(np.clip(strip, 0, 255)))


# --- walls of a town ---

def riviera_wall(colour, seed, shutters=(120, 96, 70), modern=False):
    """Four storeys of a rendered house on the coast, 12 x 12 m: tall windows with shutters, balconies, mouldings."""
    def draw():
        rng = np.random.default_rng(seed)
        size, floor, axis = 768, 192, 192
        image = Image.new("RGB", (size, size), colour)
        pen = ImageDraw.Draw(image)
        tone = lambda c, k: tuple(int(np.clip(v * k, 0, 255)) for v in c)
        for f in range(4):
            y = f * floor
            pen.rectangle([0, y, size, y + 9], fill=tone(colour, 1.13))
            pen.rectangle([0, y + 10, size, y + 13], fill=tone(colour, 0.7))
            for a in range(4):
                x = a * axis + axis // 2
                dark = rng.uniform(0.7, 1.25)
                if modern:
                    pen.rectangle([x - 88, y + 34, x + 88, y + 170], fill=tone((46, 60, 74), dark))
                    pen.line([(x, y + 34), (x, y + 170)], fill=tone(colour, 0.95), width=5)
                    pen.polygon([(x - 80, y + 168), (x - 30, y + 36), (x - 4, y + 36), (x - 54, y + 168)], fill=tone((70, 88, 104), dark))
                    if rng.random() < 0.4:
                        pen.rectangle([x - 88, y + 34, x + 88, y + 34 + int(rng.uniform(20, 70))], fill=tone((214, 206, 188), rng.uniform(0.85, 1.05)))
                    continue
                pen.rectangle([x - 38, y + 26, x + 38, y + 172], fill=tone(colour, 1.16))
                pen.rectangle([x - 44, y + 20, x + 44, y + 29], fill=tone(colour, 1.2))
                pen.rectangle([x - 44, y + 30, x + 44, y + 33], fill=tone(colour, 0.68))
                pen.rectangle([x - 27, y + 36, x + 27, y + 172], fill=tone((40, 50, 62), dark))
                pen.line([(x, y + 36), (x, y + 172)], fill=(222, 218, 208), width=4)
                pen.line([(x - 27, y + 78), (x + 27, y + 78)], fill=(222, 218, 208), width=4)
                if rng.random() < 0.8:
                    for s in (-1, 1):
                        x0, x1 = sorted((x + s * 29, x + s * 58))
                        pen.rectangle([x0, y + 36, x1, y + 172], fill=tone(shutters, rng.uniform(0.9, 1.08)))
                        for q in range(y + 42, y + 170, 8):
                            pen.line([(x0 + 3, q), (x1 - 3, q)], fill=tone(shutters, 0.72), width=2)
                else:
                    pen.rectangle([x - 27, y + 36, x + 27, y + 100], fill=tone(shutters, 1.0))
            # a balcony in front of the windows: slab and iron rail
            if not modern and f % 2 == 1:
                for k in range(0, size, 12):
                    pen.line([(k, y + 132), (k, y + 178)], fill=(48, 48, 52), width=3)
                pen.rectangle([0, y + 129, size, y + 133], fill=(48, 48, 52))
                pen.rectangle([0, y + 176, size, y + 186], fill=tone(colour, 1.18))
                pen.rectangle([0, y + 187, size, y + 191], fill=tone(colour, 0.55))
            if modern:
                pen.rectangle([0, y + 118, size, y + 176], fill=tone((196, 206, 210), 0.95))
                pen.rectangle([0, y + 116, size, y + 120], fill=(236, 236, 234))
                pen.rectangle([0, y + 176, size, y + 188], fill=tone(colour, 1.1))
        return sc.shade(image, seed, 0.05, (0.8, 8, 60))
    return draw


def shop_front(seed=9):
    """Ground floors, 24 x 4 m: arches, windows and awnings."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (1536, 256), (206, 196, 178))
    pen = ImageDraw.Draw(image)
    awnings = [(150, 40, 44), (34, 74, 60), (232, 226, 212), (40, 60, 104), (196, 156, 84), (120, 40, 50)]
    for k in range(12):
        x = k * 128
        warm = rng.uniform(0.55, 1.05)
        pen.rectangle([x + 12, 58, x + 116, 246], fill=(34, 40, 48))
        pen.rectangle([x + 20, 96, x + 60, 220], fill=tuple(int(c * warm) for c in (176, 150, 112)))
        pen.rectangle([x + 68, 96, x + 108, 246], fill=(52, 60, 70))
        pen.rectangle([x + 12, 220, x + 62, 246], fill=(70, 62, 54))
        colour = awnings[int(rng.integers(6))]
        if rng.random() < 0.75:
            pen.polygon([(x + 8, 50), (x + 120, 50), (x + 126, 108), (x + 2, 108)], fill=colour)
            for s in range(x + 8, x + 120, 26):
                pen.polygon([(s, 50), (s + 12, 50), (s + 13, 108), (s - 1, 108)], fill=tuple(min(255, int(c * 1.0 + 50)) for c in colour))
        pen.rectangle([x, 22, x + 128, 48], fill=(228, 220, 202))
    pen.rectangle([0, 0, 1536, 10], fill=(232, 224, 206))
    pen.rectangle([0, 10, 1536, 14], fill=(120, 112, 98))
    return sc.shade(image, seed, 0.03)


def stone_wall(seed=51, colour=(172, 162, 144)):
    """A retaining wall of cut stone, 4 x 4 m."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 512), (116, 108, 94))
    pen = ImageDraw.Draw(image)
    for row in range(10):
        y, x = row * 51, -int(rng.integers(0, 60))
        while x < 512:
            wide = int(rng.integers(50, 120))
            k = rng.uniform(0.82, 1.1)
            for shift in (0, 512):
                pen.rectangle([x + 2 + shift, y + 2, x + wide - 2 + shift, y + 49], fill=tuple(int(c * k) for c in colour))
            x += wide
    return sc.shade(image, seed, 0.1, (1, 5, 40))


def paving(seed=52, colour=(150, 142, 130)):
    """Pavement slabs, 4 x 4 m."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 512), (112, 106, 98))
    pen = ImageDraw.Draw(image)
    for y in range(0, 512, 64):
        for x in range(-32 * (y // 64 % 2), 512, 64):
            k = rng.uniform(0.93, 1.05)
            pen.rectangle([x + 1, y + 1, x + 62, y + 62], fill=tuple(int(c * k) for c in colour))
    return sc.shade(image, seed, 0.08, (1, 8, 60))


def grand_wall(colour=(226, 212, 180), seed=33):
    """The front of a palace of pleasure, 12 x 16 m: a high arched floor below, a row of windows and a cornice above."""
    image = Image.new("RGB", (768, 1024), colour)
    pen = ImageDraw.Draw(image)
    tone = lambda k: tuple(int(np.clip(v * k, 0, 255)) for v in colour)
    pen.rectangle([0, 0, 768, 30], fill=tone(1.14))
    pen.rectangle([0, 30, 768, 38], fill=tone(0.6))
    for k in range(0, 768, 32):
        pen.rectangle([k + 6, 40, k + 22, 58], fill=tone(1.12))
    pen.rectangle([0, 330, 768, 372], fill=tone(1.12))
    pen.rectangle([0, 372, 768, 380], fill=tone(0.6))
    for a in range(2):
        x = a * 384 + 192
        for s in (-1, 1):                     # twin columns
            for d in (158, 186):
                pen.rectangle([x + s * d - 9, 400, x + s * d + 9, 980], fill=tone(1.15))
                pen.rectangle([x + s * d + 5, 400, x + s * d + 9, 980], fill=tone(0.8))
        pen.pieslice([x - 118, 430, x + 118, 666], 180, 360, fill=(44, 52, 62))
        pen.rectangle([x - 118, 548, x + 118, 990], fill=(44, 52, 62))
        pen.arc([x - 130, 418, x + 130, 678], 180, 360, fill=tone(1.2), width=14)
        for v in (-60, 0, 60):
            pen.line([(x + v, 440 + abs(v)), (x + v, 990)], fill=(170, 144, 92), width=6)
        for y in (548, 700, 850):
            pen.line([(x - 118, y), (x + 118, y)], fill=(170, 144, 92), width=6)
        for w in (-100, 0, 100):
            pen.rectangle([x + w - 30, 110, x + w + 30, 300], fill=(44, 52, 62))
            pen.rectangle([x + w - 38, 96, x + w + 38, 110], fill=tone(1.18))
            pen.line([(x + w, 110), (x + w, 300)], fill=(206, 196, 170), width=5)
        pen.ellipse([x - 22, 384, x + 22, 428], fill=(176, 150, 92))
    pen.rectangle([0, 990, 768, 1024], fill=tone(0.72))
    return sc.shade(image, seed, 0.04)


def brick_wall(seed, colour=(170, 92, 62), render=0.35):
    """Self-built houses, 12 x 12 m: bare hollow bricks between concrete posts, some storeys rendered and painted."""
    def draw():
        rng = np.random.default_rng(seed)
        size = 768
        image = Image.new("RGB", (size, size), colour)
        pen = ImageDraw.Draw(image)
        paint = [(206, 194, 168), (150, 166, 170), (204, 176, 130), (184, 190, 174), (190, 150, 132), (214, 212, 204)][seed % 6]
        for y in range(0, size, 12):
            for x in range(-(y // 12 % 2) * 12, size, 24):
                k = rng.uniform(0.86, 1.14)
                pen.rectangle([x, y, x + 22, y + 10], fill=tuple(int(c * k) for c in colour))
        for f in range(4):
            y = f * 192
            for a in range(2):
                x = a * 384
                if rng.random() < render:
                    pen.rectangle([x, y, x + 383, y + 191], fill=paint if rng.random() < 0.8 else (176, 172, 164))
                for w in (96, 288):
                    if rng.random() < 0.85:
                        wide = int(rng.uniform(34, 56))
                        pen.rectangle([x + w - wide - 5, y + 55, x + w + wide + 5, y + 139], fill=(206, 204, 198))
                        pen.rectangle([x + w - wide, y + 60, x + w + wide, y + 134], fill=(44, 48, 56))
                        pen.line([(x + w, y + 60), (x + w, y + 134)], fill=(190, 190, 188), width=4)
            pen.rectangle([0, y, size, y + 14], fill=(150, 146, 138))
        for x in (0, 378, 760):
            pen.rectangle([x, 0, x + 12, size], fill=(150, 146, 138))
        return sc.shade(image, seed, 0.08, (0.8, 8, 60))
    return draw


def railing():
    """Iron rail of a balcony or terrace, with gaps."""
    image = Image.new("RGBA", (256, 128), (60, 60, 64, 0))
    pen = ImageDraw.Draw(image)
    for x in range(4, 256, 16):
        pen.rectangle([x, 0, x + 4, 127], fill=(58, 58, 62, 255))
    pen.rectangle([0, 0, 255, 12], fill=(58, 58, 62, 255))
    pen.rectangle([0, 112, 255, 122], fill=(58, 58, 62, 255))
    return image


def cupola(r, y, high, material="COPPER", sides=12):
    """A dome with a lantern on top, over the middle."""
    t = np.linspace(0, 2 * np.pi, sides + 1)
    rings = [(r, 0), (r * 1.04, high * 0.1), (r * 0.92, high * 0.34), (r * 0.66, high * 0.56), (r * 0.3, high * 0.7), (r * 0.22, high * 0.72), (r * 0.22, high * 0.86), (0.05, high)]
    p = np.array([[[q * np.cos(a), y + h, -q * np.sin(a)] for a in t] for q, h in rings])
    n = len(rings) - 1
    return {material: [sc.quads([[p[i, k], p[i, k + 1], p[i + 1, k + 1], p[i + 1, k]] for i in range(n) for k in range(sides)], [[[k / 3, 1], [k / 3 + .33, 1], [k / 3 + .33, 0], [k / 3, 0]] for i in range(n) for k in range(sides)])]}


def grand_block(half_x, half_z, high, y=0.0):
    """Walls in the grand style round a rectangle, and a copper mansard above them."""
    corners = [(-half_x, half_z), (half_x, half_z), (half_x, -half_z), (-half_x, -half_z)]
    walls, uvs = [], []
    for (a, b), (c, d) in zip(corners, corners[1:] + corners[:1]):
        long = max(1, round(np.hypot(c - a, d - b) / 12))
        walls.append([[a, y - 3, b], [c, y - 3, d], [c, y + high, d], [a, y + high, b]])
        uvs.append([[0, 1.0], [long, 1.0], [long, 0], [0, 0]])
    roof = sc.hip_roof(half_x + 0.5, half_z + 0.5, y + high, y + high + min(half_x, half_z) * 0.5, top=0.62)
    return {"GRAND_WALL": [sc.quads(walls, uvs)], "COPPER": [roof]}


def casino():
    """A palace of pleasure on a square: long front, two towers with cupolas and a glass canopy. The front looks at +z."""
    out = vn.join(grand_block(33, 15, 15.5), vn.shifted(grand_block(13, 6, 18.5), 0, 0, 14))
    for x in (-15.5, 15.5):
        out = vn.join(out, vn.shifted(grand_block(3.6, 3.6, 25), x, 0, 16), vn.shifted(cupola(4.0, 25.5, 11), x, 0, 16))
    out = vn.join(out, vn.shifted(cupola(8, 21, 12), 0, 0, 4))
    out = vn.join(out, {"STAND_ROOF": [sc.block([-9, 5.0, 19.5], [9, 5.3, 25.5], bottom=True)], "DARK_STEEL": [sc.block([x - .12, -1, 25], [x + .12, 5, 25.24]) for x in (-8.6, -3, 3, 8.6)], "STAND_CONCRETE": [sc.block([-24, -2, 14], [24, 0.35, 24.5])]})
    return out


def link_bridge(span, clear=6.6, wide=5.0, high=3.4):
    """A closed glass footbridge across the road, along z, from a hotel to the pits."""
    half, top = span / 2, clear + high
    glass = [[[s * wide / 2, clear + .5, -s * half * -1], [s * wide / 2, clear + .5, s * half * -1], [s * wide / 2, top - .3, s * half * -1], [s * wide / 2, top - .3, -s * half * -1]] for s in (-1, 1)]
    out = {"GLASS_CURTAIN": [sc.quads(glass, [[[0, 0.9], [span / 24, 0.9], [span / 24, 0.4], [0, 0.4]]] * 2)],
           "STAND_FASCIA": [sc.block([-wide / 2 - .15, clear - .35, -half], [wide / 2 + .15, clear + .5, half], bottom=True), sc.block([-wide / 2 - .3, top - .3, -half], [wide / 2 + .3, top + .15, half], bottom=True)],
           "STAND_STEEL": [], "STAND_CONCRETE": []}
    for z in np.arange(-half, half + 0.1, 5):
        for s in (-1, 1):
            out["STAND_STEEL"].append(sc.block([s * (wide / 2 + .03) - .1, clear + .4, z - .1], [s * (wide / 2 + .03) + .1, top - .2, z + .1]))
    for z in (-half + 1.2, half - 1.2):
        out["STAND_CONCRETE"].append(sc.block([-1.1, -3, z - .9], [1.1, clear - .3, z + .9]))
    return out


def water_tower(high=26.0):
    """A concrete water tower like a mushroom."""
    t = np.linspace(0, 2 * np.pi, 17)
    rings = [(2.6, -2), (2.0, high * 0.6), (3.2, high * 0.7), (8.5, high * 0.84), (8.8, high * 0.98), (7.6, high), (0.05, high + 1.2)]
    p = np.array([[[q * np.cos(a), h, -q * np.sin(a)] for a in t] for q, h in rings])
    return {"STAND_CONCRETE": [sc.quads([[p[i, k], p[i, k + 1], p[i + 1, k + 1], p[i + 1, k]] for i in range(6) for k in range(16)], [[[k / 4, 1], [k / 4 + .25, 1], [k / 4 + .25, 0], [k / 4, 0]] for i in range(6) for k in range(16)])]}


def roof_tank(r=0.75, high=1.3):
    """The blue water tank that stands on every second roof."""
    t = np.linspace(0, 2 * np.pi, 9)
    p = np.array([[[q * np.cos(a), h, -q * np.sin(a)] for a in t] for q, h in ((r * .85, 0), (r, high), (0.02, high + .3))])
    return {"TANK": [sc.quads([[p[i, k], p[i, k + 1], p[i + 1, k + 1], p[i + 1, k]] for i in range(2) for k in range(8)], np.tile([[0, 1], [1, 1], [1, 0], [0, 0]], (16, 1, 1)))]}


def hangar(half_x=22.0, half_z=26.0, high=11.0, n=12):
    """An old aircraft hangar with a round roof; the doors look at +z."""
    a = np.linspace(0, np.pi, n + 1)
    x, y = half_x * np.cos(a), 2.2 + (high - 2.2) * np.sin(a)
    skin = [[[x[i], y[i], half_z], [x[i], y[i], -half_z], [x[i + 1], y[i + 1], -half_z], [x[i + 1], y[i + 1], half_z]] for i in range(n)]
    out = {"SHED_WALL": [sc.quads(skin, [[[0, i / 2], [half_z / 2, i / 2], [half_z / 2, i / 2 + .5], [0, i / 2 + .5]] for i in range(n)]), sc.block([-half_x, -2, -half_z], [half_x, 2.25, half_z])], "DARK_STEEL": []}
    for s in (1, -1):
        fan = [[[x[i], y[i], s * (half_z - .4)], [x[i + 1], y[i + 1], s * (half_z - .4)], [x[i + 1], 2.2, s * (half_z - .4)], [x[i], 2.2, s * (half_z - .4)]][::s] for i in range(n)]
        out["SHED_WALL"].append(sc.quads(fan, [[[0, 0], [1, 0], [1, 1], [0, 1]]] * n))
        door = [[-half_x * .72, -1, s * (half_z + .06)], [half_x * .72, -1, s * (half_z + .06)], [half_x * .72, high * .66, s * (half_z + .06)], [-half_x * .72, high * .66, s * (half_z + .06)]]
        out["DARK_STEEL"].append(sc.quads([door[::s]], [[[0, 1], [4, 1], [4, 0], [0, 0]]]))
    return out


def old_concrete(seed=77):
    """Weathered slabs of the old banking: joints, repairs, moss and rust."""
    image = np.asarray(sc.shade(Image.new("RGB", (512, 512), (142, 138, 126)), seed, 0.16, (1, 7, 50)), float).copy()
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:512, :512]
    moss = np.clip(sc.grain((512, 512), seed + 1, 4, 30), 0, None)
    moss = np.clip(moss / max(moss.std(), 1e-6) * 0.35 - 0.1, 0, 0.75)[..., None]
    image = image * (1 - moss) + np.array((84, 92, 56)) * moss
    out = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
    pen = ImageDraw.Draw(out)
    for k in range(0, 512, 128):
        pen.line([(0, k), (512, k)], fill=(74, 72, 62), width=3)
    pen.line([(0, 0), (0, 512)], fill=(74, 72, 62), width=4)
    pen.line([(256, 0), (256, 512)], fill=(74, 72, 62), width=3)
    for _ in range(14):
        a, b = rng.uniform(0, 512, 2)
        path = [(a, b)]
        for _ in range(7):
            a, b = a + rng.uniform(-22, 22), b + rng.uniform(6, 34)
            path.append((a, b))
        pen.line(path, fill=(82, 80, 70), width=2)
    return out


def suite(k=0, long=42.0, deep=11.0):
    """A temporary guest pavilion for a race weekend: two glass floors on a steel frame, a roof terrace with sunshades. It looks at +z."""
    a, b = long / 2, deep / 2
    glass = lambda y0, y1, z, u: sc.quads([[[-a + .3, y0, z], [a - .3, y0, z], [a - .3, y1, z], [-a + .3, y1, z]]], [[[u, .92], [u + long / 24, .92], [u + long / 24, .4], [u, .4]]])
    out = {"GLASS_CURTAIN": [glass(1.1, 4.3, b - 1.6, .1), glass(4.9, 8.2, b - .4, .4)], "STAND_FASCIA": [], "STAND_STEEL": [], "AWNING": [], "PEOPLE": []}
    out["STAND_FASCIA"] += [sc.block([-a, .75, -b], [a, 1.1, b], bottom=True), sc.block([-a, 4.3, -b], [a, 4.9, b], bottom=True), sc.block([-a, 8.2, -b], [a, 8.8, b + .3], bottom=True), sc.block([-a, 1.1, -b], [a, 8.2, -b + .3])]
    out["STAND_FASCIA"] += [sc.block([x - .15, 1.1, -b], [x + .15, 8.2, b - .3]) for x in (-a + .15, a - .15)]
    for x in np.arange(-a + .3, a, 6.0):
        out["STAND_STEEL"] += [sc.block([x - .1, -2, b - .3], [x + .1, 8.2, b - .1]), sc.block([x - .1, -2, -b + .3], [x + .1, .8, -b + .5])]
    for y in (1.1, 8.8):
        out["STAND_STEEL"] += [sc.block([-a, y + h, b - .1], [a, y + h + .05, b - .04], bottom=True) for h in (.5, 1.05)]
        out["PEOPLE"].append(vn.row_of_people(np.array([[x, b - .6] for x in np.linspace(-a + 2, a - 2, 4)]), np.full(4, y), k % 4, k * .37))
    for n, x in enumerate(np.arange(-a + 3, a - 2, 4.4)):
        q, v = np.array([[x - 1.6, 11.0, 1.4], [x + 1.6, 11.0, 1.4], [x + 1.6, 11.5, -1.6], [x - 1.6, 11.5, -1.6]]), (k % 4) * .25
        uv = np.array([[0, v + .24], [.7, v + .24], [.7, v + .01], [0, v + .01]])
        out["AWNING"] += [sc.quads([q], [uv]), sc.quads([q[::-1]], [uv[::-1]])]
        out["STAND_STEEL"].append(vn.beam([x, 8.8, 0], [x, 11.2, 0], .09, sides=3))
    return out


def turbine(high=70.0, blade=34.0, turn=0.4):
    """A wind turbine; the rotor looks at +z."""
    t = np.linspace(0, 2 * np.pi, 9)
    p = np.array([[[r * np.cos(a), y, -r * np.sin(a)] for a in t] for r, y in ((2.0, -3), (1.1, high))])
    out = {"STAND_FASCIA": [sc.quads([[p[0, k], p[0, k + 1], p[1, k + 1], p[1, k]] for k in range(8)], [[[0, 1], [.1, 1], [.1, 0], [0, 0]]] * 8), sc.block([-1.5, high - .5, -5], [1.5, high + 2.4, 2.6], bottom=True)]}
    hub = np.array([0, high + 1.0, 3.2])
    for k in range(3):
        a = turn + k * 2 * np.pi / 3
        d, e = np.array([np.sin(a), np.cos(a), 0]), np.array([np.cos(a), -np.sin(a), 0])
        q = np.array([hub - e * 1.3, hub + e * 1.0, hub + d * blade + e * .2, hub + d * blade - e * .2])
        out["STAND_FASCIA"] += [sc.quads([f], [[[0, 1], [.1, 1], [.1, 0], [0, 0]]]) for f in (q, q[::-1])]
    return out


def gather(*groups):
    """Several (parts, x, z, turn) as one building."""
    out = {}
    for parts, x, z, turn in groups:
        for name, pieces in parts.items():
            out.setdefault(name, []).extend(sc.moved(p, x, 0, z, turn) for p in pieces)
    return out


def fan_village(k=0, wide=48.0):
    """A row of guest houses, tents and sales stalls behind the fence, with people and flags. It looks at +z."""
    dice, groups, x = np.random.default_rng(300 + k), [], -wide / 2
    while x < wide / 2 - 6:
        pick = dice.choice(3, p=(.4, .35, .25))
        if pick == 0:
            groups.append((vn.hospitality(int(dice.integers(0, 6)), int(dice.integers(6, 10))), x + 6, -2, 0))
            x += 13.5
        elif pick == 1:
            groups += [(vn.marquee(6, 6, 2.8, 2.6), x + 3 + 6.2 * i, -2, 0) for i in range(2)]
            x += 14
        else:
            groups += [(vn.stall(4.0, k + i), x + 2.5 + 4.6 * i, 0, 0) for i in range(2)]
            x += 10
    groups += [(vn.flag_pole((k + i) % 3, 9.5), f, 5.5, 0) for i, f in enumerate(np.linspace(-wide / 2, wide / 2, 5))]
    out = gather(*groups)
    out.setdefault("PEOPLE", []).append(vn.row_of_people(np.array([[f, 4.2] for f in np.linspace(-wide / 2, wide / 2, 5)]), np.zeros(5), k % 4, k * .3))
    return out


def cottages(k=0, count=5, church=False):
    """A lane of brick houses with chimneys, and the parish church behind it. It looks at +z."""
    dice, out, groups = np.random.default_rng(500 + k), {"HOUSE_BOX": [], "ROOF_TILE": [], "DARK_STEEL": []}, []
    for i in range(count):
        x, half, deep, high = (i - (count - 1) / 2) * 15.0, dice.uniform(4.6, 6.4), dice.uniform(3.8, 4.8), dice.choice([3.2, 5.6, 5.6])
        z = dice.uniform(-3, 3)
        walls, roof = sc.house([[x - half, z - deep], [x + half, z - deep], [x + half, z + deep], [x - half, z + deep]], 0, high, "pitched")
        out["HOUSE_BOX"] += walls
        out["ROOF_TILE"].append(roof)
        out["HOUSE_BOX"].append(sc.block([x + half - 1.6, high, z - .5], [x + half - .6, high + deep * .72 + 1.6, z + .5]))
    if church:
        groups.append((sc.church(False, 34), 0, -26, 0))
    for name, pieces in gather(*groups).items():
        out.setdefault(name, []).extend(pieces)
    return out


def crane(high=38.0, lean=16.0):
    """A mobile crane with its boom up, as they stand behind the barriers to lift stranded cars or a camera."""
    out = {"SIGNAL_ORANGE": [sc.block([-1.35, 1.0, -5.5], [1.35, 1.9, 5.5], bottom=True), sc.block([-1.3, 1.9, 3.4], [1.3, 3.3, 5.5]), sc.block([-1.2, 2.0, -3.2], [.2, 3.9, .6])], "DARK_STEEL": [], "TRUSS": []}
    for z in (-4.2, -2.6, 2.4, 4.0):
        for x in (-1.15, 1.15):
            out["DARK_STEEL"].append(vn.beam([x - .2, .65, z], [x + .2, .65, z], 1.25, sides=8))
    for z in (-5, 1.5):
        out["DARK_STEEL"].append(sc.block([-3.2, .5, z - .2], [3.2, .8, z + .2]))
        out["DARK_STEEL"] += [sc.block([x - .4, -.5, z - .4], [x + .4, .5, z + .4]) for x in (-3.1, 3.1)]
    foot, top = np.array([.7, 2.8, -2.0]), np.array([.7, high, lean - 2.0])
    middle = foot + (top - foot) * .45
    out["SIGNAL_ORANGE"].append(vn.beam(foot, middle, .95))
    out["TRUSS"].append(vn.truss(middle, top, .7))
    out["DARK_STEEL"] += [vn.beam(top, top - [0, 9.0, 0], .06, sides=3), sc.block(top - [.3, 9.9, .3], top - [-.3, 9.0, -.3])]
    return out


# --- what stands at one place only; each is given the circuit ---
def place(c, parts, x, z, face, clear, y=None):
    """A building at a point of the map, looking at another point; nothing else is built within `clear` metres."""
    if y is None:
        ring = np.array([x, z]) + clear * 0.7 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]])
        y = float(np.percentile(c.land.height(ring), 70))
    c.drop(parts, x, z, np.arctan2(face[0] - x, face[1] - z), y)
    c.built.append(Point(x, z).buffer(clear + 4))


def helene(c):
    place(c, casino(), 412, 675, (444, 645), 34)
    place(c, sc.church(False, 15.0), 372, 78, (336, 93), 9)
    c.moor((-170, 80, 300, 500), 8.0, 150)
    # the open air pool between the two bends of the harbour front
    basin, rim = Polygon([(98.5, 67.5), (49, 62), (50.9, 41.9), (101, 47)]), Polygon([(119.5, 72), (27, 64), (29.6, 39), (123.1, 43.3)])
    basin, rim = (g.difference(c.free.buffer(1.0)).difference(c.garages.buffer(2)) for g in (basin, rim))
    y = float(c.land.height(np.array(rim.segmentize(4).exterior.coords)).max())
    c.flat_shape(rim.difference(basin), y + 0.35, "STAND_CONCRETE", 0.25)
    c.flat_shape(basin, y + 0.15, "POOL", 0.1)
    edge = np.array(rim.segmentize(8).exterior.coords)
    c.add("STAND_CONCRETE", sc.quads([q for a, b in zip(edge, edge[1:]) for w in [[[a[0], y - 3, a[1]], [b[0], y - 3, b[1]], [b[0], y + 0.35, b[1]], [a[0], y + 0.35, a[1]]]] for q in (w, w[::-1])], [[[0, 1], [2, 1], [2, 0], [0, 0]]] * (2 * len(edge) - 2)))
    c.built.append(rim.buffer(4))


def aldermoor(c):
    span = 46.0
    i = c.tree.query([-41, 0])[1]
    c.drop(link_bridge(span), -41, 1.0, 0, c.heights[i])
    c.drop({"STAND_FASCIA": [sc.block([-6, -2, -8], [6, 13, 0])], "GLASS_CURTAIN": [sc.quads([[[-5.5, 0.4, 0.05], [5.5, 0.4, 0.05], [5.5, 12.4, 0.05], [-5.5, 12.4, 0.05]]], [[[0, 1], [0.5, 1], [0.5, 0], [0, 0]]])]}, -41, 1.0 - span / 2, 0, c.heights[i])


def lagoverde(c):
    for x, z in ((-560, -120), (330, -560)):
        place(c, water_tower(), x, z, (0, 0), 10)


# --- structures over and beside the road, along z across the road, as they stand at the real places ---
def _ring(radius, y, turns=20):
    t = np.linspace(0, 2 * np.pi, turns + 1)[::-1]
    return np.c_[np.cos(t) * radius, np.full(turns + 1, y), np.sin(t) * radius]


def _band(low, high, u=0.5, v=1.0):
    return sc.quads([[low[i], low[i + 1], high[i + 1], high[i]] for i in range(len(low) - 1)], [[[i * u, v], [i * u + u, v], [i * u + u, 0], [i * u, 0]] for i in range(len(low) - 1)])


def covered_footbridge(left, right, clear=6.0, wide=3.4, stairs=(1, 1), roof=True):
    """A steel footbridge with a barrel roof of corrugated sheet; the stairs run along the road at both ends."""
    out = {k: [] for k in ("STAND_STEEL", "STAND_ROOF", "TRUSS", "STAND_FASCIA", "STAND_CONCRETE", "DARK_STEEL")}
    x = wide / 2
    out["STAND_FASCIA"].append(sc.block([-x, clear - 0.35, -left], [x, clear, right], bottom=True))
    for s in (-1, 1):
        out["TRUSS"].append(vn.truss([s * x, clear + 0.55, -left], [s * x, clear + 0.55, right], 1.1))
        for z in np.arange(-left, right + 0.1, 3.0):
            out["STAND_STEEL"].append(vn.beam([s * x, clear, z], [s * x, clear + 2.5, z], 0.09))
    if roof:
        t = np.linspace(0, np.pi, 9)
        arc = np.c_[np.cos(t) * (x + 0.15), clear + 2.5 + np.sin(t) * 0.95]
        for up in (True, False):
            cells, uv = [], []
            for i in range(8):
                c = [[*arc[i], -left - 0.3], [*arc[i], right + 0.3], [*arc[i + 1], right + 0.3], [*arc[i + 1], -left - 0.3]]
                w = [[i / 4, 0], [i / 4, (left + right) / 4], [i / 4 + 0.25, (left + right) / 4], [i / 4 + 0.25, 0]]
                cells.append(c if up else c[::-1])
                uv.append(w if up else w[::-1])
            out["STAND_ROOF"].append(sc.quads(cells, uv))
    for z, way in ((-left, stairs[0]), (right, stairs[1])):
        for s in (-1, 1):
            out["STAND_STEEL"].append(vn.beam([s * x, -3, z], [s * x, clear, z], 0.36))
        if not way:
            continue
        inner, outer = (z - 2.4, z) if z < 0 else (z, z + 2.4)
        steps = 18
        for k in range(steps):
            a, y = way * (x + k * 0.62), clear - (k + 1) * clear / steps
            low, high = sorted((a, a + way * 0.66))
            out["DARK_STEEL"].append(sc.block([low, y - 0.12, inner], [high, y, outer], bottom=True))
        end = way * (x + steps * 0.62)
        for q in (inner, outer):
            out["STAND_STEEL"] += [vn.beam([way * x, clear + h, q], [end, h, q], 0.08) for h in (-0.1, 1.05)]
            out["STAND_STEEL"].append(vn.beam([end * 0.55, -3, q], [end * 0.55, clear * 0.5, q], 0.16))
    return out


def arm_gantry(reach, clear=7.0, foot=1.2, board=3.4):
    """A mast beside the road with an arm over it and a dark cassette at its end."""
    return {"TRUSS": [vn.truss([0, -2, 0], [0, clear + 1.6, 0], 0.9), vn.truss([0, clear + 1.0, -0.4], [0, clear + 1.0, reach], 0.8)],
            "DARK_STEEL": [sc.block([-0.35, clear - 0.1, reach - board], [0.35, clear + 2.0, reach + 0.4], bottom=True)],
            "STAND_CONCRETE": [sc.block([-foot, -2, -foot], [foot, 0.6, foot])]}


def round_podium(radius=5.0, floor=6.6, back=11.0):
    """The round terrace over the pit lane, on one column by the pit wall, with a walkway back to the building (+z)."""
    out = {"STAND_FASCIA": [_band(_ring(radius * 0.72, floor - 1.0, 28), _ring(radius, floor - 0.3, 28)), _band(_ring(radius, floor - 0.3, 28), _ring(radius, floor + 0.35, 28))],
           "STAND_CONCRETE": [_band(_ring(radius, floor + 0.3, 28), _ring(0.05, floor + 0.3, 28)), _band(_ring(0.05, floor - 1.0, 28), _ring(radius * 0.72, floor - 1.0, 28)), vn.beam([0, -2, -radius * 0.55], [0, floor - 0.9, -radius * 0.35], 0.9, sides=10)],
           "STAND_STEEL": [], "GLASS_CURTAIN": [_band(_ring(radius - 0.12, floor + 0.35, 28), _ring(radius - 0.12, floor + 1.35, 28), 0.1, 0.2)], "STAND_ROOF": [], "PEOPLE": []}
    out["STAND_CONCRETE"].append(sc.block([-1.3, floor - 0.4, radius - 0.6], [1.3, floor + 0.3, radius + back], bottom=True))
    for s in (-1.25, 1.25):
        out["STAND_STEEL"] += [vn.beam([s, floor + h, radius - 0.4], [s, floor + h, radius + back], 0.06) for h in (0.85, 1.35)]
        out["STAND_STEEL"].append(vn.beam([s, floor + 0.2, radius + 0.2], [s, floor + 5.2, radius + 0.2], 0.16))
    # the backdrop the winners stand in front of, and the three steps
    out["STAND_FASCIA"].append(sc.block([-3.4, floor + 1.1, radius * 0.55], [3.4, floor + 4.2, radius * 0.55 + 0.25], bottom=True))
    for k, (a, high) in enumerate(((-1.9, 0.55), (0, 0.85), (1.9, 0.4))):
        out["STAND_FASCIA"].append(sc.block([a - 0.9, floor + 0.3, radius * 0.1], [a + 0.9, floor + 0.3 + high, radius * 0.1 + 1.3]))
    return out


def drum_tower(radius=5.6, floors=4, storey=3.6):
    """A round stair tower: glass drum with white slabs and a flat cap with a skylight."""
    out = {"GLASS_CURTAIN": [], "STAND_FASCIA": [], "STAND_CONCRETE": [_band(_ring(radius, -2), _ring(radius, 0.8))], "DARK_STEEL": []}
    y = 0.8
    for _ in range(floors):
        out["GLASS_CURTAIN"].append(_band(_ring(radius - 0.35, y), _ring(radius - 0.35, y + storey), 0.09, 0.9))
        out["STAND_FASCIA"].append(_band(_ring(radius, y + storey - 0.7), _ring(radius, y + storey)))
        out["STAND_FASCIA"].append(_band(_ring(radius - 0.35, y + storey - 0.7), _ring(radius, y + storey - 0.7)))
        y += storey
    out["STAND_FASCIA"].append(_band(_ring(radius, y), _ring(1.5, y + 0.5)))
    out["DARK_STEEL"].append(_band(_ring(1.5, y + 0.5), _ring(0.05, y + 1.1)))
    return out


def lane_tower(radius=2.9, foot=5.2, high=16.2, stairs=11.0):
    """A slim tower beside the main straight: dark glass bent towards the road, a white slab behind it, two legs and a long stair down to the park. The road lies at +z."""
    t = np.linspace(np.pi, 0, 13)
    bow = lambda y, r=radius: np.c_[np.cos(t) * r, np.full(len(t), y), np.sin(t) * r * 1.15]
    out = {"GLASS_DARK": [], "DARK_STEEL": [_band(bow(foot), bow(foot + 1.9))], "STAND_FASCIA": [], "STAND_CONCRETE": [], "STAND_STEEL": []}
    for y in np.arange(foot + 1.9, high - 1.0, 1.8):
        out["GLASS_DARK"].append(_band(bow(y), bow(min(y + 1.8, high - 0.8)), 0.06, 0.45))
        out["STAND_STEEL"].append(_band(bow(y - 0.05, radius + 0.05), bow(y + 0.07, radius + 0.05)))
    out["STAND_FASCIA"] += [_band(bow(high - 0.8, radius + 0.12), bow(high, radius + 0.12)), sc.block([-radius - 0.15, foot - 0.4, -1.5], [radius + 0.15, high + 0.5, 0.0], bottom=True)]
    lid = bow(high, radius + 0.12)
    out["STAND_FASCIA"].append(sc.quads([[lid[i], lid[i + 1], [0, high, 0], [0, high, 0]] for i in range(len(lid) - 1)], np.zeros((len(lid) - 1, 4, 2)) + 0.3))
    under = bow(foot)
    out["STAND_FASCIA"].append(sc.quads([[under[i + 1], under[i], [0, foot, 0], [0, foot, 0]] for i in range(len(under) - 1)], np.zeros((len(under) - 1, 4, 2)) + 0.3))
    out["STAND_CONCRETE"] += [sc.block([s * 1.5 - 0.45, -3, -1.3], [s * 1.5 + 0.45, foot, 0.4]) for s in (-1, 1)]
    a, b = np.array([0, foot - 0.2, -1.4]), np.array([0, 0.0, -1.4 - stairs])
    for s in (-0.95, 0.95):
        out["STAND_CONCRETE"].append(vn.beam(a + [s, 0, 0], b + [s, 0, 0], 0.34))
        out["STAND_STEEL"].append(vn.beam(a + [s, 1.1, 0], b + [s, 1.1, 0], 0.06))
    for k in range(18):
        p = a + (b - a) * (k + 0.5) / 18
        out["STAND_CONCRETE"].append(sc.block([-0.95, p[1] - 0.12, p[2] - 0.3], [0.95, p[1], p[2] + 0.3], bottom=True))
    return out


def glass_hall(long, deep, high, bend=9.0):
    """The guests' hall beside the pits: dark glass in four storeys with white floors, one end rounded, under a dark roof that stands out to the road. The road lies at -z."""
    half, front, back = long / 2, -deep / 2, deep / 2
    t = np.linspace(0, np.pi / 2, 9)
    def rim(y, out=0.0):
        """Outline from the back on the rounded side, along the road, to the back on the far side."""
        r = bend + out
        curve = [[-half - out + r - r * np.cos(a), y, front - out + r - r * np.sin(a)] for a in t]
        along = [[x, y, front - out] for x in np.linspace(-half + bend, half + out, 13)[1:]]
        return np.array([[-half - out, y, back]] + curve + along + [[half + out, y, back]])
    out = {k: [] for k in ("GLASS_DARK", "STAND_FASCIA", "STAND_CONCRETE", "DARK_STEEL", "STAND_STEEL", "STAND_ROOF", "PEOPLE")}
    out["STAND_CONCRETE"].append(_band(rim(-2, -0.8), rim(0.9, -0.8)))
    levels = np.linspace(0.9, high - 2.2, 5)
    for k, (y0, y1) in enumerate(zip(levels[:-1], levels[1:])):
        o = 0.35 * k
        out["GLASS_DARK"].append(_band(rim(y0, o - 0.3), rim(y1 - 0.35, o - 0.3), 0.28, 0.9))
        out["STAND_FASCIA" if k < 3 else "DARK_STEEL"] += [_band(rim(y1 - 0.4, o + 0.05), rim(y1, o + 0.05)), _band(rim(y1 - 0.4, o - 0.35), rim(y1 - 0.4, o + 0.05)), _band(rim(y1, o + 0.05), rim(y1, o - 0.5))]
    # the open terrace below the roof
    y = levels[-1]
    out["STAND_STEEL"] += [_band(rim(y + h, 1.0), rim(y + h + 0.06, 1.0)) for h in (0.5, 1.05)]
    spots = np.array([[x, front - 0.5] for x in np.linspace(-half + bend + 2, half - 3, 26)])
    out["PEOPLE"].append(vn.row_of_people(spots, np.full(len(spots), y), 1, 0.4))
    out["STAND_CONCRETE"].append(sc.block([-half + 1, y, front + 4], [half - 1, high - 0.4, back - 1]))
    for x in np.arange(-half + bend, half + 1, 7.5):
        out["DARK_STEEL"].append(vn.beam([x, y, front + 0.6], [x, high + 1.0, front - 1.6], 0.22))
    a, b = high + 1.3, high - 0.6          # it falls towards the back
    lip, tail = front - 4.6, back + 0.6
    top = lambda d: [[-half - 0.6, a + d, lip], [-half - 0.6, b + d, tail], [half + 1.4, b + d, tail], [half + 1.4, a + d, lip]]
    u = [[0, 0], [0, deep / 4], [long / 4, deep / 4], [long / 4, 0]]
    out["STAND_ROOF"].append(sc.quads([top(0.5)], [u]))
    out["DARK_STEEL"].append(sc.quads([top(0.0)[::-1]], [u]))
    c, d = top(0.0), top(0.5)
    out["DARK_STEEL"].append(sc.quads([[c[(i + 1) % 4], c[i], d[i], d[(i + 1) % 4]] for i in range(4)], np.zeros((4, 4, 2)) + 0.3))
    # the back wall
    out["STAND_FASCIA"].append(sc.block([-half, -2, back - 0.4], [half, high - 0.6, back]))
    return {k: v for k, v in out.items() if v}


def underpass_walls(near, far, wide=9.0, high=1.1):
    """What is seen of a road under the track from the car: a concrete head wall with a railing, and the cutting's side walls."""
    s = np.sign(far)
    a, b = sorted((near, far))
    out = {"STAND_CONCRETE": [sc.block([-wide / 2 - 0.5, -3, min(near, near + s * 0.5)], [wide / 2 + 0.5, high, max(near, near + s * 0.5)])], "STAND_STEEL": []}
    for x in (-wide / 2, wide / 2):
        out["STAND_CONCRETE"].append(sc.block([x - 0.25, -3, a], [x + 0.25, high, b]))
        out["STAND_STEEL"] += [vn.beam([x, high + h, a], [x, high + h, b], 0.06) for h in (0.5, 1.0)]
    return out


def tent_roof(long, deep, low=4.0, peak=3.0, bay=8.5):
    """A row of white pyramid tents on posts."""
    out = {"TENT": [], "STAND_STEEL": []}
    nx, nz = max(1, round(long / bay)), max(1, round(deep / bay))
    dx, dz = long / nx, deep / nz
    for i in range(nx):
        for k in range(nz):
            x, z = -long / 2 + (i + 0.5) * dx, -deep / 2 + (k + 0.5) * dz
            c = [[x + p * dx / 2, low, z + q * dz / 2] for p, q in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
            top = [x, low + peak, z]
            for a, b in zip(c, c[1:] + c[:1]):
                out["TENT"].append(sc.quads([[a, b, top, top], [b, a, top, top]], [[[0, 1], [1, 1], [0.5, 0], [0.5, 0]]] * 2))
            out["STAND_STEEL"].append(vn.beam([c[0][0], -1, c[0][2]], [c[0][0], low, c[0][2]], 0.12))
    return out


def road_bridge(left, right, clear=5.6, wide=8.0, ramp=32.0):
    """A service road over the track: concrete deck and parapets on abutments, the road goes down on banks at both ends."""
    x, deep = wide / 2, 1.0
    out = {"STAND_CONCRETE": [sc.block([-x, clear, -left], [x, clear + deep, right], bottom=True)], "STAND_STEEL": [], "ASPHALT_PLAIN": []}
    top = clear + deep
    for s in (-1, 1):
        lo, hi = sorted((s * x, s * (x - 0.3)))
        out["STAND_CONCRETE"].append(sc.block([lo, top, -left - 2], [hi, top + 0.9, right + 2]))
        out["STAND_STEEL"] += [vn.beam([s * (x - 0.15), top + h, -left - 2], [s * (x - 0.15), top + h, right + 2], 0.07) for h in (1.35, 1.8)]
        out["STAND_STEEL"] += [vn.beam([s * (x - 0.15), top + 0.8, z], [s * (x - 0.15), top + 1.8, z], 0.06) for z in np.arange(-left - 2, right + 2.1, 2.5)]
    for z, w in ((-left, -1), (right, 1)):
        a, b = sorted((z, z + w * 2.0))
        out["STAND_CONCRETE"].append(sc.block([-x - 0.2, -3, a], [x + 0.2, top, b]))
        # the bank behind the abutment, sloping down to the ground
        n, e = z + w * 2.0, z + w * (2.0 + ramp)
        road = [[-x, top, n], [x, top, n], [x, 0.1, e], [-x, 0.1, e]]
        faces = [road, [[-x, -2, n], [-x, top, n], [-x, 0.1, e], [-x, -2, e]], [[x, top, n], [x, -2, n], [x, -2, e], [x, 0.1, e]]]
        if w > 0:
            faces = [f[::-1] for f in faces]
        uv = [[0, 0], [1, 0], [1, ramp / 8], [0, ramp / 8]]
        out["ASPHALT_PLAIN"].append(sc.quads(faces[:1], [uv]))
        out["STAND_CONCRETE"].append(sc.quads(faces[1:], [uv, uv]))
    return out


def office_block(long, deep, high, floors=5, tower=None):
    """Glass offices above a paddock: dark glass between white floors, a concrete core that stands above the roof, plant on top."""
    x, z = long / 2, deep / 2
    out = {k: [] for k in ("GLASS_DARK", "STAND_FASCIA", "STAND_CONCRETE", "DARK_STEEL", "STAND_STEEL")}
    ring = lambda y, o=0.0: np.array([[-x - o, y, z + o], [-x - o, y, -z - o], [x + o, y, -z - o], [x + o, y, z + o], [-x - o, y, z + o]])
    out["STAND_CONCRETE"].append(_band(ring(-3), ring(1.0)))
    step = (high - 1.0) / floors
    for k in range(floors):
        y = 1.0 + k * step
        for i in range(4):
            a, b = ring(y, -0.5)[[i, i + 1]], ring(y + step - 0.7, -0.5)[[i, i + 1]]
            n = np.hypot(*(a[1] - a[0])[[0, 2]]) / 14
            out["GLASS_DARK"].append(sc.quads([[a[0], a[1], b[1], b[0]]], [[[0, 0.9], [n, 0.9], [n, 0], [0, 0]]]))
        out["STAND_FASCIA"].append(sc.block([-x, y + step - 0.7, -z], [x, y + step, z], bottom=True))
        for px in np.linspace(-x + 0.4, x - 0.4, max(2, round(long / 6))):
            out["STAND_STEEL"] += [vn.beam([px, y, s * (z - 0.3)], [px, y + step, s * (z - 0.3)], 0.22) for s in (-1, 1)]
    if tower:
        out["STAND_CONCRETE"].append(sc.block([-x * 0.3, high, -z * 0.35], [x * 0.3, high + tower, z * 0.35]))
        out["DARK_STEEL"].append(sc.block([-x * 0.34, high + tower, -z * 0.4], [x * 0.34, high + tower + 0.5, z * 0.4]))
    for q in (-0.6, 0.62):
        out["DARK_STEEL"].append(sc.block([x * q - 2, high, -2], [x * q + 2, high + 1.8, 2]))
    return {k: v for k, v in out.items() if v}


def radio_mast(high=50.0, wide=2.4):
    """A lattice mast in red and white sections."""
    out = {"SIGNAL_ORANGE": [], "STAND_FASCIA": [], "STAND_CONCRETE": [sc.block([-wide, -3, -wide], [wide, 0.4, wide])]}
    n = max(4, round(high / 5))
    size = lambda y: wide / 2 * (1 - 0.72 * y / high)
    for k in range(n):
        a, b = high * k / n, high * (k + 1) / n
        part = out["SIGNAL_ORANGE" if k % 2 == 0 else "STAND_FASCIA"]
        low, top = [[[s * size(y), y, t * size(y)] for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for y in (a, b)]
        for i in range(4):
            part += [vn.beam(low[i], top[i], 0.16), vn.beam(low[i], top[(i + 1) % 4], 0.08), vn.beam(top[i], top[(i + 1) % 4], 0.08)]
    out["SIGNAL_ORANGE"].append(vn.beam([0, high, 0], [0, high * 1.12, 0], 0.1))
    return out
