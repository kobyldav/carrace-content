"""Parts of a present-day grand prix venue: walls, fences, stands, pit building, lights and screens.

Everything here is drawn and modelled for this project. A part is a dict of lists by material name.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from scipy.ndimage import gaussian_filter
from scenery import block, grain, quads, shade

font = ImageFont.load_default


def join(*parts):
    out = {}
    for part in parts:
        for name, pieces in part.items():
            out.setdefault(name, []).extend(pieces)
    return out


def shifted(part, x=0.0, y=0.0, z=0.0, flip=False):
    out = {}
    for name, pieces in part.items():
        out[name] = []
        for p in pieces:
            v = p["vertices"].copy()
            if flip:
                v[:, [0, 2, 3, 5]] *= -1
            v[:, :3] += [x, y, z]
            out[name].append({"vertices": v, "faces": p["faces"]})
    return out


def beam(a, b, size, tile=2.0, sides=4):
    """A square bar between two points."""
    a, b = np.array(a, float), np.array(b, float)
    way = (b - a) / np.linalg.norm(b - a)
    u = np.cross(way, [0, 1, 0]) if abs(way[1]) < 0.9 else np.array([1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(way, u)
    turn = np.pi / sides + np.arange(sides + 1) * 2 * np.pi / sides
    ring = (np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * v) * size / 2 / np.cos(np.pi / sides)
    long = np.linalg.norm(b - a) / tile
    return quads([[a + ring[i + 1], a + ring[i], b + ring[i], b + ring[i + 1]] for i in range(sides)], [[[0, 1], [0, 0], [long, 0], [long, 1]]] * sides)


def truss(a, b, size):
    """A square lattice girder: four sheets with holes."""
    return beam(a, b, size, size)


# --- pictures ---
def lattice(colour=(150, 154, 160)):
    """One panel of a truss: two chords, a post and a diagonal."""
    image = Image.new("RGBA", (256, 256), (*colour, 0))
    pen = ImageDraw.Draw(image)
    dark = tuple(int(c * 0.7) for c in colour)
    pen.line([0, 256, 256, 0], fill=(*dark, 255), width=17)
    pen.rectangle([0, 0, 13, 255], fill=(*dark, 255))
    pen.rectangle([0, 0, 255, 25], fill=(*colour, 255))
    pen.rectangle([0, 230, 255, 255], fill=(*colour, 255))
    return image


def mesh():
    """Catch fence: a fine dark mesh with tension cables. One tile is 1 m."""
    image = Image.new("RGBA", (256, 256), (62, 66, 70, 34))
    pen = ImageDraw.Draw(image)
    for k in range(0, 257, 21):
        pen.line([k, 0, k, 255], fill=(58, 62, 66, 165), width=2)
        pen.line([0, k, 255, k], fill=(58, 62, 66, 165), width=2)
    pen.line([0, 128, 255, 128], fill=(150, 154, 158, 255), width=5)
    return image


def wall(colour, line=(214, 216, 220), wave=None, teeth=None, second=None):
    """Painted concrete blocks, 4 m each, on fork-lift feet. The tile is 8 m by 1.1 m."""
    image = Image.new("RGB", (1024, 144), colour)
    pen = ImageDraw.Draw(image)
    pen.rectangle([0, 0, 1023, 7], fill=(188, 190, 192))
    pen.rectangle([0, 112, 1023, 117], fill=line)
    pen.rectangle([0, 118, 1023, 143], fill=tuple(int(c * 0.55) for c in colour))
    if second:        # every other block in a second colour
        pen.rectangle([512, 8, 1023, 111], fill=second)
    if wave:          # two waves run along the foot of the blocks
        x = np.arange(1024)
        for tone, high, low, shift in ((wave[0], 62, 24, 0.0), (wave[1], 84, 17, 2.1)):
            top = high + low * np.sin(2 * np.pi * x / 1024 + shift) + low * 0.35 * np.sin(4 * np.pi * x / 1024 + shift)
            pen.polygon([(0, 111), *zip(x.tolist(), top.tolist()), (1023, 111)], fill=tone)
    if teeth:          # a serrated edge between two colours
        for x in range(0, 1024, 64):
            pen.polygon([(x, 111), (x, 78), (x + 32, 34), (x + 64, 78), (x + 64, 111)], fill=teeth)
    for x in (0, 512):
        pen.rectangle([x, 0, x + 4, 143], fill=(26, 27, 30))
        for q in (110, 340):
            pen.rounded_rectangle([x + q, 122, x + q + 60, 143], 5, fill=(16, 16, 18))
    return shade(image, 61, 0.045, (1, 9, 40))


def tecpro(a=(206, 208, 212), b=(178, 28, 34)):
    """Foam barrier blocks, 1.5 m each, strapped together. The tile is 6 m by 1.2 m."""
    image = Image.new("RGB", (1024, 208), (20, 20, 22))
    pen = ImageDraw.Draw(image)
    for k in range(4):
        x, colour = k * 256, (a, a, b, a)[k]
        for i in range(120):          # round front
            tone = 0.55 + 0.45 * np.sin(np.pi * (i + 6) / 132)
            c = tuple(int(v * tone) for v in colour)
            pen.line([x + 6 + i, 4, x + 6 + i, 203], fill=c)
            pen.line([x + 130 + i, 4, x + 130 + i, 203], fill=c)
        for y in (56, 146):
            pen.rectangle([x, y, x + 255, y + 9], fill=(30, 30, 33))
        pen.rectangle([x + 120, 48, x + 136, 164], fill=(44, 45, 50))
    return shade(image, 62, 0.04, (1, 12))


def tyre_wall(a=(178, 28, 34), b=(206, 206, 202)):
    """Stacked tyres behind a painted belt, two colours in blocks of 3 m. The tile is 6 m by 1.2 m."""
    image = Image.new("RGB", (1024, 208), (18, 18, 19))
    pen = ImageDraw.Draw(image)
    for k in range(10):
        for row in range(5):
            x, y = k * 102.4, 4 + row * 41
            colour = np.array(a if x < 512 else b)
            for i in range(100):          # every tyre is round
                pen.line([x + i, y, x + i, y + 34], fill=tuple(int(v * (0.35 + 0.65 * np.sin(np.pi * (i + 5) / 110))) for v in colour))
            pen.line([x, y + 36, x + 102, y + 36], fill=(16, 16, 17), width=5)
    return shade(image, 61, 0.06, (1, 12))


def kerb(a=(176, 22, 26), b=(214, 214, 210), blocks=None):
    """Ridged kerb in two or more colours; u is 4 m along the road (2 blocks), v runs across it."""
    pixels = np.zeros((128, 512, 3))
    colours = blocks or (a, b)
    for k, colour in enumerate(colours):
        pixels[:, k * 512 // len(colours): (k + 1) * 512 // len(colours)] = colour
    x = np.arange(512)
    pixels *= (1 - 0.16 * (np.sin(x / 512 * 2 * np.pi * 16) < -0.35))[None, :, None]
    y = np.arange(128) / 127
    pixels *= (1 - 0.25 * np.exp(-((y - 0.12) / 0.16) ** 2))[:, None, None]      # rubber near the road
    return shade(Image.fromarray(np.uint8(pixels)), 63, 0.06, (0.8, 5))


def bands(colours, wide=12.0):
    """Painted lines beside the road. colours: (from, to, colour) in metres; the rest is asphalt."""
    pixels = np.zeros((512, 256, 3)) + (58, 59, 62)
    for a, b, colour in colours:
        pixels[int(a / wide * 512): int(b / wide * 512)] = colour
    image = shade(Image.fromarray(np.uint8(pixels)), 64, 0.06, (0.8, 4, 25))
    return image


def asphalt(colour, seed=17):
    """Fine dark racing asphalt with two paving seams. u is 32 m along the road, v runs across it."""
    def draw():
        rng = np.random.default_rng(seed)
        # A pixel is 31 mm along the road and 12 mm across it: grains of stone have to be wider in pixels across.
        noise = np.random.default_rng(seed)
        round_ = lambda along, across: (lambda n: n / n.std())(gaussian_filter(noise.standard_normal((1024, 1024)), (across, along), mode="wrap"))
        tone = 1 + 0.035 * round_(0.45, 1.2) + 0.018 * round_(3, 8) + 0.03 * round_(26, 60)
        streak = np.random.default_rng(seed + 2).normal(0, 1, 1024)          # wear along the lanes
        tone *= 1 + 0.008 * np.convolve(np.r_[streak, streak[:40]], np.ones(14) / 14 ** 0.5, "same")[:1024][:, None]
        for lane in (300, 724):          # wheel tracks, darker and smoother
            tone *= 1 - 0.05 * np.exp(-((np.arange(1024) - lane) / 70.0) ** 2)[:, None]
        for seam in (341, 682):
            tone[seam - 1:seam + 1] *= 0.86
        tone[:, 511:513] *= 0.93          # end of a day's paving
        for _ in range(5):          # sealed cracks
            x, y = rng.integers(40, 900), rng.integers(40, 980)
            for _ in range(rng.integers(30, 90)):
                tone[y:y + 2, x:x + 2] *= 0.9
                x, y = (x + 1) % 1022, int(np.clip(y + rng.integers(-1, 2), 1, 1021))
        x, y = rng.integers(100, 700), rng.integers(380, 600)          # one repaired patch
        tone[y:y + 70, x:x + 210] *= 0.93
        return Image.fromarray(np.uint8(np.clip(np.array(colour) * tone[..., None], 0, 255)))
    return draw


def crowd(seats, seed=5, filled=0.8):
    """Four rows of seats and people. Each row is 1 m high and repeats after 16 m."""
    def draw():
        rng = np.random.default_rng(seed)
        big = 2
        image = Image.new("RGBA", (2048 * big, 512 * big), (40, 42, 48, 0))
        pen = ImageDraw.Draw(image)
        box = lambda x, y, w, h: [x * big, y * big, (x + w) * big, (y + h) * big]
        tone = lambda c, k: (*(int(min(255, v * k)) for v in c), 255)
        shirts = [(214, 214, 210)] * 3 + [(168, 34, 38), (32, 52, 106), (190, 104, 44), (34, 35, 40), (34, 35, 40), (62, 66, 74), (92, 130, 160), (120, 124, 130), (52, 82, 62), (120, 124, 130), (36, 92, 100), (150, 60, 66)]
        skins = [(222, 176, 146), (222, 176, 146), (198, 148, 116), (140, 98, 74), (92, 64, 50)]
        hairs = [(48, 35, 26), (28, 26, 26), (112, 78, 44), (170, 134, 84), (150, 148, 146)]
        for row in range(4):
            top = row * 128
            for i in range(32):
                x = i * 64
                seat = seats[(i // 8 + row) % len(seats)]
                k = rng.uniform(0.9, 1.05)
                pen.rounded_rectangle(box(x + 7, top + 62, 50, 48), 10 * big, fill=tone(seat, k))
                pen.rectangle(box(x + 9, top + 102, 46, 25), fill=tone(seat, 0.62 * k))
                pen.rectangle(box(x + 26, top + 72, 12, 5), fill=tone(seat, 0.55))
                if rng.random() > filled:
                    continue
                shirt, skin, hair = shirts[rng.integers(len(shirts))], skins[rng.integers(5)], hairs[rng.integers(5)]
                up, lean = int(rng.integers(-9, 9)), int(rng.integers(-6, 7))
                c = x + 32 + lean
                pen.rounded_rectangle(box(c - 20, top + 44 + up, 40, 74), 13 * big, fill=tone(shirt, 0.92))
                pen.rounded_rectangle(box(c - 20, top + 50 + up, 11, 52), 5 * big, fill=tone(shirt, 0.7))
                pen.rounded_rectangle(box(c + 9, top + 50 + up, 11, 52), 5 * big, fill=tone(shirt, 0.76))
                pen.rounded_rectangle(box(c - 19, top + 101, 38, 26), 7 * big, fill=[(38, 46, 70, 255), (30, 30, 34, 255), (120, 108, 88, 255)][rng.integers(3)])
                pen.rectangle(box(c - 5, top + 36 + up, 10, 11), fill=tone(skin, 0.8))
                pen.ellipse(box(c - 11, top + 15 + up, 22, 27), fill=tone(skin, 1.0))
                pose = rng.random()
                if pose < 0.10:                   # arms up
                    for s in (-1, 1):
                        pen.line([(c + s * 16) * big, (top + 56 + up) * big, (c + s * 22) * big, (top + 14 + up) * big], fill=tone(skin, 0.95), width=7 * big)
                elif pose < 0.22:                 # holding a phone
                    pen.rectangle(box(c - 7, top + 32 + up, 14, 9), fill=(20, 21, 26, 255))
                    pen.line([(c - 16) * big, (top + 62 + up) * big, (c - 4) * big, (top + 40 + up) * big], fill=tone(skin, 0.9), width=6 * big)
                if rng.random() < 0.45:           # cap
                    cap = shirts[rng.integers(len(shirts))]
                    pen.pieslice(box(c - 13, top + 11 + up, 26, 26), 180, 360, fill=tone(cap, 0.95))
                    pen.rectangle(box(c - 14, top + 23 + up, 28, 4), fill=tone(cap, 0.65))
                else:
                    pen.pieslice(box(c - 12, top + 12 + up, 24, 24), 175, 365, fill=(*hair, 255))
        return image.resize((2048, 512), Image.LANCZOS)
    return draw


def facade(panel=(196, 199, 204), glass=(40, 54, 68), accent=(30, 48, 92)):
    """Back of a stand: panels, glazed stair halls and an accent band. The tile is 8 m square."""
    image = Image.new("RGB", (512, 512), panel)
    pen = ImageDraw.Draw(image)
    for y in (0, 256):
        pen.rectangle([0, y + 70, 511, y + 196], fill=glass)
        for x in range(0, 512, 64):
            pen.polygon([(x + 8, y + 196), (x + 40, y + 70), (x + 54, y + 70), (x + 22, y + 196)], fill=tuple(int(c * 1.5) for c in glass))
            pen.rectangle([x, y + 70, x + 4, y + 196], fill=(150, 154, 160))
        pen.rectangle([0, y + 196, 511, y + 204], fill=(120, 124, 130))
        pen.rectangle([0, y, 511, y + 4], fill=(150, 153, 158))
    for x in range(0, 512, 128):
        pen.rectangle([x, 0, x + 2, 511], fill=(154, 157, 162))
    pen.rectangle([0, 224, 511, 250], fill=accent)
    return shade(image, 65, 0.025, (1, 20))


def dark_glass(tone=(26, 52, 48), seed=68):
    """Dark tinted glass by day: narrow panes in thin bright frames, no two alike, with the sky in them. 6 m wide, one storey high."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (1024, 512))
    pen = ImageDraw.Draw(image)
    for k in range(4):
        for row in range(2):
            share = rng.uniform(0.75, 1.2)
            for y in range(256):
                t = 1.55 - 0.9 * (y + 256 * row) / 511
                pen.line([k * 256, row * 256 + y, k * 256 + 255, row * 256 + y], fill=tuple(int(min(v * t * share + 8 * t, 255)) for v in tone))
        pen.polygon([(k * 256 + 90, 0), (k * 256 + 150, 0), (k * 256 + 60, 511), (k * 256, 511)], fill=tuple(int(v) for v in np.array(image.getpixel((k * 256 + 200, 220))) * 1.25))
        pen.rectangle([k * 256, 0, k * 256 + 5, 511], fill=(150, 158, 158))
    for y in (0, 256):
        pen.rectangle([0, y, 1023, y + 7], fill=(150, 158, 158))
    return image


def curtain(seed=66):
    """Curtain wall seen by day: dark glass, bright mullions, lit rooms behind. 6 m wide, one storey high."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (1024, 512), (36, 48, 60))
    pen = ImageDraw.Draw(image)
    for y in range(512):
        k = y / 511
        pen.line([0, y, 1023, y], fill=tuple(int(a * (1 - k) + b * k) for a, b in zip((82, 104, 126), (26, 34, 42))))
    for x in range(20, 1000, 46):                 # ceiling lights and guests
        if rng.random() < 0.6:
            pen.rectangle([x, 60, x + 26, 66], fill=(238, 226, 196))
        if rng.random() < 0.5:
            h = int(rng.integers(150, 190))
            tone = tuple(int(v) for v in rng.integers(20, 62, 3))
            pen.rounded_rectangle([x, 440 - h + 44, x + 34, 440], 12, fill=tone)
            pen.ellipse([x + 7, 440 - h, x + 27, 440 - h + 30], fill=(92, 74, 64))
    image = image.filter(ImageFilter.GaussianBlur(3.0))
    pen = ImageDraw.Draw(image)
    for k in range(4):
        x = k * 256
        pen.polygon([(x + 60, 0), (x + 116, 0), (x + 40, 511), (x - 16, 511)], fill=tuple(int(v) for v in np.array(image.getpixel((x + 128, 200))) * 1.35))
        pen.rectangle([x, 0, x + 9, 511], fill=(206, 209, 213))
    pen.rectangle([0, 0, 1023, 16], fill=(206, 209, 213))
    pen.rectangle([0, 440, 1023, 511], fill=(206, 209, 213))
    pen.rectangle([0, 440, 1023, 446], fill=(120, 124, 130))
    return image


TEAMS = [(18, 34, 84), (170, 22, 30), (0, 128, 122), (222, 112, 20), (22, 92, 74), (196, 74, 140), (30, 86, 176), (92, 34, 128), (60, 62, 68), (24, 120, 60)]


def garages():
    """Inside of the garages: lit walls, equipment and screens, one column of the picture per colour. 7 m by 3.5 m each."""
    image = Image.new("RGB", (2048, 512), (30, 31, 34))
    pen = ImageDraw.Draw(image)
    for k in range(4):
        x, team = k * 512, ((44, 48, 56), (62, 64, 70), (36, 38, 44), (52, 58, 68))[k]
        pen.rectangle([x, 0, x + 511, 511], fill=(212, 214, 218))
        pen.rectangle([x, 0, x + 511, 78], fill=(26, 27, 30))
        for a in (60, 290):
            pen.rectangle([x + a, 28, x + a + 160, 42], fill=(255, 255, 250))
        pen.rectangle([x, 78, x + 511, 190], fill=team)
        pen.rectangle([x, 186, x + 511, 192], fill=(236, 238, 240))
        for a in range(28, 480, 94):              # telemetry
            pen.rectangle([x + a, 98, x + a + 74, 148], fill=(12, 14, 20))
            pts = [(x + a + 5 + i * 8, 124 + int(14 * np.sin(i * 1.3 + a))) for i in range(9)]
            pen.line(pts, fill=(90, 220, 150), width=3)
        for a in range(16, 500, 84):              # tool cabinets
            pen.rectangle([x + a, 292, x + a + 74, 452], fill=(48, 50, 56))
            for b in range(306, 440, 26):
                pen.rectangle([x + a + 6, b, x + a + 68, b + 16], fill=(74, 77, 84))
            pen.rectangle([x + a, 284, x + a + 74, 293], fill=team)
        for a in (190, 262, 334):                 # tyres on a rack
            pen.ellipse([x + a, 214, x + a + 62, 276], fill=(22, 22, 24))
            pen.ellipse([x + a + 17, 231, x + a + 45, 259], fill=(120, 122, 126), outline=(214, 180, 40), width=4)
        pen.rectangle([x, 452, x + 511, 511], fill=(104, 106, 110))
        pen.rectangle([x, 0, x + 12, 511], fill=(236, 238, 240))
        pen.rectangle([x + 499, 0, x + 511, 511], fill=(236, 238, 240))
    return image


def headers():
    """Lit signs over the garage doors: ten colours in two columns, with a number. 7 m by 0.875 m each."""
    image = Image.new("RGB", (1024, 640), (14, 15, 18))
    pen = ImageDraw.Draw(image)
    for k in range(10):
        x, y, team = k % 2 * 512, k // 2 * 128, TEAMS[k]
        pen.rectangle([x, y, x + 511, y + 127], fill=team)
        pen.rectangle([x, y, x + 511, y + 9], fill=(236, 238, 240))
        pen.polygon([(x + 340, y + 10), (x + 400, y + 10), (x + 350, y + 127), (x + 290, y + 127)], fill=tuple(min(255, int(v * 1.5) + 20) for v in team))
        pen.text((x + 40, y + 70), f"{k + 1:02d}", fill=(244, 245, 247), font=font(76), anchor="lm")
        pen.rectangle([x, y + 122, x + 511, y + 127], fill=(10, 10, 12))
    return image


def digits():
    """Distance boards: white on black, digits above each other as on a modern circuit, and an unlit light panel."""
    image = Image.new("RGB", (512, 512), (16, 17, 20))
    pen = ImageDraw.Draw(image)
    for k, text in enumerate(("50", "100", "150", "200")):
        x = k * 128
        pen.rectangle([x + 3, 3, x + 124, 508], fill=(236, 237, 234))
        size = 150 if len(text) == 3 else 190
        for i, c in enumerate(text):
            pen.text((x + 64, 512 * (i + 0.5) / len(text)), c, fill=(14, 14, 16), font=font(size), anchor="mm")
    return image


def panel():
    """A light panel that is switched off: a grid of dark diodes in a frame."""
    image = Image.new("RGB", (256, 208), (10, 11, 13))
    pen = ImageDraw.Draw(image)
    for y in range(14, 196, 8):
        for x in range(14, 244, 8):
            pen.rectangle([x, y, x + 3, y + 3], fill=(34, 36, 40))
    pen.rectangle([0, 0, 255, 207], outline=(54, 56, 60), width=9)
    return image


def video(path, name, start=0):
    """What the big screens show: the lap, a timing table and the name of the circuit."""
    image = Image.new("RGB", (1024, 576), (8, 12, 24))
    pen = ImageDraw.Draw(image)
    for y in range(576):
        pen.line([0, y, 1023, y], fill=(8 + y // 60, 14 + y // 30, 34 + y // 14))
    p = np.array(path, float)
    p = (p - p.min(0)) / np.ptp(p, axis=0).max()
    p = p * [430, 430] + [520, 90] + (1 - np.ptp(p, axis=0)) * 215
    line = [tuple(q) for q in np.vstack([p, p[:1]])]
    pen.line(line, fill=(20, 24, 40), width=22, joint="curve")
    pen.line(line, fill=(240, 242, 246), width=11, joint="curve")
    for k in range(10):
        q = p[(start + k * len(p) // 23) % len(p)]
        pen.ellipse([q[0] - 9, q[1] - 9, q[0] + 9, q[1] + 9], fill=TEAMS[k], outline=(255, 255, 255), width=2)
    pen.rectangle([0, 0, 1023, 62], fill=(196, 24, 32))
    pen.text((28, 32), name.upper(), fill=(255, 255, 255), font=font(40), anchor="lm")
    for k in range(10):
        y = 88 + k * 46
        pen.rectangle([28, y, 440, y + 38], fill=(24, 30, 48))
        pen.rectangle([28, y, 36, y + 38], fill=TEAMS[k])
        pen.text((52, y + 19), str(k + 1), fill=(255, 255, 255), font=font(26), anchor="lm")
        pen.text((110, y + 19), f"CAR {(k * 37 + 11) % 90 + 2}", fill=(224, 228, 236), font=font(26), anchor="lm")
        pen.text((426, y + 19), "LEADER" if k == 0 else f"+{k * 1.7 + (k * k) * 0.31:.3f}", fill=(150, 220, 170) if k else (255, 214, 64), font=font(24), anchor="rm")
    return image


def lamp():
    """The face of a floodlight: rows of diodes."""
    image = Image.new("RGB", (128, 64), (60, 62, 66))
    pen = ImageDraw.Draw(image)
    for y in range(6, 60, 14):
        for x in range(6, 124, 15):
            pen.rounded_rectangle([x, y, x + 11, y + 9], 3, fill=(252, 252, 246))
    return image


# --- fences and lights ---
def catch_fence(points, ground, face, high=4.3, foot=0.0, straight=False):
    """Mesh on steel posts that lean over the road at the top, or on straight galvanised ones. face: unit vectors towards the road, one per point."""
    n = len(points)
    profile = [(foot, 0.0), (high - 0.9, 0.0), (high, 0.55)]
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    rows = np.array([[[points[i, 0] + face[i, 0] * d, ground[i] + y, points[i, 1] + face[i, 1] * d] for y, d in profile] for i in range(n)])
    if straight:
        across = [[rows[i, 0], rows[i + 1, 0], rows[i + 1, 2] - [face[i + 1, 0] * 0.55, 0, face[i + 1, 1] * 0.55], rows[i, 2] - [face[i, 0] * 0.55, 0, face[i, 1] * 0.55]] for i in range(n - 1)]
        return {"CATCH_FENCE": [quads(across, [[[at[i], -foot], [at[i + 1], -foot], [at[i + 1], -high], [at[i], -high]] for i in range(n - 1)])],
                "STAND_STEEL": [beam(q[0], q[3] + [0, 0.12, 0], 0.11) for q in across]}
    sheets, uv = [], []
    for i in range(n - 1):
        for k, (low, top) in enumerate(((0, high - 0.9 - foot), (high - 0.9 - foot, high - foot))):
            sheets.append([rows[i, k], rows[i + 1, k], rows[i + 1, k + 1], rows[i, k + 1]])
            uv.append([[at[i], -low], [at[i + 1], -low], [at[i + 1], -top], [at[i], -top]])
    posts = []
    for i in range(n):
        posts.append(beam(rows[i, 0], rows[i, 1] + [0, 0.05, 0], 0.13))
        posts.append(beam(rows[i, 1], rows[i, 2], 0.11))
    return {"CATCH_FENCE": [quads(sheets, uv)], "DARK_STEEL": posts}


def mast(high=13.5, reach=4.0):
    """A lattice mast with an arm over the road, which lies towards +z."""
    arm = high - 0.6
    return {"TRUSS": [truss([0, -1, 0], [0, high, 0], 0.62), truss([0, arm, 0.3], [0, arm + 0.5, reach + 0.6], 0.45)],
            "DARK_STEEL": [block([-0.5, -1, -0.5], [0.5, 0.35, 0.5]), beam([0, high, 0], [0, arm + 0.75, reach * 0.8], 0.05)]}


def lamp_post(high=13.5, reach=4.0, steel=False):
    """A slender steel pole with a curved arm over the road, which lies towards +z."""
    line = [(0, -1, 0), (0, high * 0.55, 0), (0, high - 1.6, 0.25), (0, high - 0.6, 1.3), (0, high - 0.35, reach + 0.4)]
    return {"STAND_STEEL" if steel else "STAND_FASCIA": [beam(a, b, w, sides=6) for a, b, w in zip(line, line[1:], (0.24, 0.2, 0.14, 0.1) if steel else (0.36, 0.28, 0.2, 0.14))], "STAND_CONCRETE": [block([-0.4, -1, -0.4], [0.4, 0.3, 0.4])]}


def lamp_head(wide=2.2, deep=0.75):
    """The luminaire itself: three slim bars, so that its shadow on the road stays thin. The game looks for its name and lights the road from it at night."""
    parts = []
    for k in (-1, 0, 1):
        z0, z1 = k * deep * 0.42 - 0.09, k * deep * 0.42 + 0.09
        body = block([-wide / 2, 0.06, z0], [wide / 2, 0.2, z1])
        body["vertices"][:, 6:8] = 0.02
        v0, v1 = (k + 1) / 3, (k + 2) / 3
        parts += [body, quads([[[-wide / 2, 0.05, z0], [wide / 2, 0.05, z0], [wide / 2, 0.05, z1], [-wide / 2, 0.05, z1]]], [[[0, v1], [1, v1], [1, v0], [0, v0]]])]
    first = np.cumsum([0] + [len(q["vertices"]) for q in parts])
    return {"vertices": np.vstack([q["vertices"] for q in parts]), "faces": np.vstack([q["faces"] + n for q, n in zip(parts, first)])}


def tyre_marks():
    """Black marks left by locked and spinning tyres, four kinds side by side. u runs along the mark, v across the four."""
    rng = np.random.default_rng(77)
    alpha = np.zeros((128, 512))
    u, v = np.arange(512) / 511, (np.arange(32) - 15.5) / 16
    for k in range(4):
        edge = np.clip((1 - np.abs(v)) * 3.2, 0, 1) * (0.75 + 0.25 * np.abs(v))
        fade = np.clip(u / (0.25 + 0.1 * k), 0, 1) ** 1.4 * np.clip((1 - u) / (0.06 + 0.05 * k), 0, 1)
        along = gaussian_filter(rng.normal(0, 1, (1, 512)), (0, 7))[0]
        ribs = gaussian_filter(rng.normal(0, 1, (32, 512)), (0.7, 26))
        tone = 1 + 0.22 * along / along.std() + 0.2 * ribs / ribs.std()
        alpha[k * 32: k * 32 + 32] = np.clip(edge[:, None] * fade * tone, 0, 1.2) * (0.52, 0.42, 0.34, 0.27)[k]
    image = np.zeros((128, 512, 4), np.uint8)
    image[..., :3] = (17, 17, 18)
    image[..., 3] = np.uint8(np.clip(alpha, 0, 1) * 255)
    return Image.fromarray(image, "RGBA")


def patches():
    """Newer, darker asphalt laid into an old road, four strengths side by side. u runs once along the patch, with a sealed joint at each end."""
    rng = np.random.default_rng(83)
    alpha = np.zeros((256, 512))
    for k, strength in enumerate((0.10, 0.17, 0.25, 0.34)):
        grain = gaussian_filter(rng.normal(0, 1, (64, 512)), (2, 9))
        alpha[k * 64: k * 64 + 64] = strength * (1 + 0.16 * grain / grain.std())
    alpha[:, :2] = alpha[:, -2:] = 0.55
    image = np.zeros((256, 512, 4), np.uint8)
    image[..., :3] = (14, 14, 15)
    image[..., 3] = np.uint8(np.clip(alpha, 0, 1) * 255)
    return Image.fromarray(image, "RGBA")


def edge_wear(colour, seed=5, reach=0.55, force=0.8):
    """Dust and bare soil that creep in from one long edge (v = 0) in tufts and tongues. u runs along the edge for 24 m."""
    rng = np.random.default_rng(seed)
    noise = lambda *sigma: (lambda n: n / n.std())(gaussian_filter(rng.normal(0, 1, (128, 1024)), sigma, mode=("nearest", "wrap")))
    v = (np.arange(128) + 0.5)[:, None] / 128
    front = reach * (1 + 0.42 * noise(60, 46) + 0.24 * noise(40, 12))
    alpha = np.clip((front - v) / 0.28 + 0.24 * noise(1.2, 1.6) + 0.12 * noise(4, 5), 0, 1) * np.clip((1 - v) / 0.15, 0, 1)
    tone = np.array(colour, float) * (1 + 0.09 * noise(1, 1.2) + 0.06 * noise(9, 12))[..., None]
    return Image.fromarray(np.uint8(np.clip(np.dstack([tone, 255 * force * alpha]), 0, 255)), "RGBA")


def flag_panel():
    """Marshal light panel on a post, looking towards +z. Its glass is 0.82 m by 0.68 m at the middle (0, 3.1, 0.1)."""
    w, h, y = 0.50, 0.42, 3.1
    return {"DARK_STEEL": [block([-w, y - h, -0.12], [w, y + h, 0.09], bottom=True), block([-0.07, -0.5, -0.1], [0.07, y - h, 0.02]), block([-w - 0.03, y + h, -0.12], [w + 0.03, y + h + 0.05, 0.34], bottom=True)],
            "LED_PANEL": [quads([[[-w + 0.04, y - h + 0.04, 0.1], [w - 0.04, y - h + 0.04, 0.1], [w - 0.04, y + h - 0.04, 0.1], [-w + 0.04, y + h - 0.04, 0.1]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]])]}


LENS = 0.22


def lens(x, y, z):
    """Dark glass of a signal lamp, looking towards +z."""
    turn = np.linspace(0, 2 * np.pi, 13)[:12]
    ring = np.c_[x + np.cos(turn) * LENS / 2, y + np.sin(turn) * LENS / 2, np.full(12, z)]
    return quads([[ring[k], ring[k + 1], ring[10 - k], ring[(11 - k) % 12]] for k in range(5)], np.zeros((5, 4, 2)) + 0.5)


def start_lights(y=0.0):
    """Five columns of lamps, looking towards +z. Returns the parts and the lamps by group: (x, y, z, column from the left as a driver sees it)."""
    out, lamps = {"DARK_STEEL": [], "SIGNAL_GLASS": []}, {"red": [], "green": [], "yellow": []}
    for k in range(5):
        x = (k - 2) * 0.72
        out["DARK_STEEL"] += [block([x - 0.27, y, -0.16], [x + 0.27, y + 1.42, 0.0], bottom=True)]
        for row, group in ((0.22, "red"), (0.54, "red"), (0.88, "yellow"), (1.20, "green")):
            out["SIGNAL_GLASS"].append(lens(x, y + row, 0.01))
            out["DARK_STEEL"].append(block([x - 0.15, y + row + 0.125, 0.0], [x + 0.15, y + row + 0.14, 0.15], bottom=True))
            lamps[group].append((x, y + row, 0.0, k))
    return out, lamps


def exit_light():
    """Red over green on a post beside the pit exit, looking towards +z."""
    out = {"DARK_STEEL": [block([-0.05, -0.6, -0.12], [0.05, 1.7, -0.02]), block([-0.2, 1.7, -0.16], [0.2, 2.46, 0.0], bottom=True)], "SIGNAL_GLASS": [lens(0, 2.26, 0.01), lens(0, 1.92, 0.01)]}
    return out, [(0, 2.26, 0.0, 0), (0, 1.92, 0.0, 1)]


def screen(wide=11.0, foot=5.0):
    """A big screen on a lattice frame, looking towards +z."""
    high, w = wide * 9 / 16, wide / 2
    out = {"DARK_STEEL": [block([-w - 0.25, foot - 0.25, -0.8], [w + 0.25, foot + high + 0.25, -0.03], bottom=True)],
           "LED_SCREEN": [quads([[[-w, foot, 0], [w, foot, 0], [w, foot + high, 0], [-w, foot + high, 0]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]])], "TRUSS": []}
    for x in (-w * 0.72, w * 0.72):
        for z in (-1.3, -3.6):
            out["TRUSS"].append(truss([x, -1.5, z], [x, foot + high * (0.9 if z > -2 else 0.45), z], 0.6))
        out["TRUSS"].append(truss([x, foot * 0.5, -1.3], [x, foot * 0.5, -3.6], 0.5))
        out["TRUSS"].append(truss([x, foot + high * 0.85, -1.4], [x, foot + high * 0.4, -3.6], 0.5))
    out["TRUSS"].append(truss([-w * 0.72, foot - 0.8, -1.3], [w * 0.72, foot - 0.8, -1.3], 0.6))
    return out


def portal(span, clear=6.0, high=2.9, deep=2.1):
    """A bridge of trusses across the road along z; dark cassettes carry the pictures on both faces."""
    half, x = span / 2, deep / 2
    out = {"TRUSS": [], "DARK_STEEL": [block([-x - 0.05, clear + 0.1, -half + 0.6], [x + 0.05, clear + high - 0.1, half - 0.6], bottom=True)], "STAND_CONCRETE": []}
    for z in (-half, half):
        for s in (-x + 0.35, x - 0.35):
            out["TRUSS"].append(truss([s, -2, z], [s, clear + high, z], 0.7))
        out["STAND_CONCRETE"].append(block([-x - 0.4, -2.5, z - 0.7], [x + 0.4, 0.9, z + 0.7]))
    for s in (-x + 0.3, x - 0.3):
        for y in (clear - 0.15, clear + high + 0.15):
            out["TRUSS"].append(truss([s, y, -half - 0.3], [s, y, half + 0.3], 0.6))
    return out


def box_portal(span, clear=6.0, high=2.9, deep=2.1):
    """A closed box beam across the road along z on two steel frames; its faces carry the pictures."""
    half, x = span / 2, deep / 2
    out = {"STAND_FASCIA": [block([-x - 0.05, clear, -half], [x + 0.05, clear + high, half], bottom=True)], "STAND_STEEL": [], "TRUSS": [], "STAND_CONCRETE": []}
    for z in (-half + 0.3, half - 0.3):
        for s in (-x + 0.2, x - 0.2):
            out["STAND_STEEL"].append(block([s - 0.2, -2, z - 0.25], [s + 0.2, clear, z + 0.25]))
        out["TRUSS"].append(truss([0, -1, z], [0, clear, z], deep * 0.6))
        out["STAND_CONCRETE"].append(block([-x - 0.4, -2.5, z - 0.6], [x + 0.4, 0.4, z + 0.6]))
    return out


def lounge(length, depth, floor, high=7.0):
    """A long glass hall on struts above the middle of the main stand, its front leaning over the seats. Along x, towards +z."""
    half, back = length / 2, -depth - 3.0
    line = np.array([[floor, -5.5], [floor + 1.0, -2.6], [floor + high, 0.6], [floor + high + 1.6, -6.0], [floor + high + 0.4, back], [floor - 0.6, back]])          # outline: height, distance
    names = ["DARK_STEEL", "GLASS_CURTAIN", "STAND_ROOF", "STAND_ROOF", "STAND_BACK", "DARK_STEEL"]
    out = {k: [] for k in ("DARK_STEEL", "GLASS_CURTAIN", "STAND_ROOF", "STAND_BACK", "STAND_STEEL", "PIT_PANEL")}
    for k, name in enumerate(names):
        (y0, z0), (y1, z1) = line[k], line[(k + 1) % 6]
        tile = {"GLASS_CURTAIN": 6.0, "STAND_BACK": 8.0}.get(name, 4.0)
        w, v = length / tile, 1 if name == "GLASS_CURTAIN" else np.hypot(y1 - y0, z1 - z0) / tile
        out[name].append(quads([[[-half, y0, z0], [half, y0, z0], [half, y1, z1], [-half, y1, z1]]], [[[0, v], [w, v], [w, 0], [0, 0]]]))
    for x in (-half, half):
        p = np.array([[x, *q] for q in line])
        for piece in (p[[0, 1, 2, 3]], p[[0, 3, 4, 5]]):
            out["PIT_PANEL"].append(quads([piece, piece[::-1]], [piece[:, [2, 1]] / 6, piece[::-1][:, [2, 1]] / 6]))
    for x in np.linspace(-half + 3, half - 3, max(2, round(length / 14))):
        out["STAND_STEEL"] += [block([x - 0.35, -2, back + 1.0], [x + 0.35, floor, back + 1.7]), beam([x, floor * 0.55, back + 1.4], [x, floor, -9.0], 0.5),
                               beam([x, floor + 1.0, -2.5], [x, floor + high, 0.72], 0.16)]
    return out


# --- stands ---
def stand(length, depth, roof, first=2.1, pitch=0.85, rise=0.46):
    """A grandstand along x that looks towards +z, front edge at z = 0."""
    rows = max(4, int((depth - 3.0) / pitch))
    half = length / 2
    out = {k: [] for k in ("STAND_CROWD", "STAND_CONCRETE", "STAND_ROOF", "STAND_STEEL", "DARK_STEEL", "STAND_BACK", "TRUSS", "STAND_FASCIA")}
    aisles = np.linspace(-half, half, max(1, round(length / 15)) + 1)
    steps, people, su, pu = [], [], [], []
    z0 = -2.0
    for r in range(rows):
        y, z = first + r * rise, z0 - r * pitch
        steps += [[[-half, y - rise, z], [half, y - rise, z], [half, y, z], [-half, y, z]], [[-half, y, z], [half, y, z], [half, y, z - pitch], [-half, y, z - pitch]]]
        su += [[[0, 0.1], [length / 4, 0.1], [length / 4, 0], [0, 0]], [[0, 0.25], [length / 4, 0.25], [length / 4, 0], [0, 0]]]
        v, shift = (r * 7 % 4) / 4, r * 5 / 32
        for a, b in zip(aisles[:-1] + 0.6, aisles[1:] - 0.6):
            people.append([[a, y - 0.02, z - 0.32], [b, y - 0.02, z - 0.32], [b, y + 1.02, z - 0.5], [a, y + 1.02, z - 0.5]])
            pu.append([[a / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.004], [a / 16 + shift, v + 0.004]])
    top, back = first + rows * rise, z0 - rows * pitch
    out["STAND_CONCRETE"].append(quads(steps, su))
    out["STAND_CROWD"].append(quads(people, pu))
    rail = lambda y, z, x0=-half, x1=half: out["STAND_STEEL"].append(block([x0, y, z - 0.03], [x1, y + 0.05, z + 0.03], bottom=True))
    # Front: a skirt, a walkway with railings.
    out["STAND_FASCIA"].append(block([-half, first - 1.35, -0.2], [half, first - 0.25, -0.05], bottom=True))
    out["STAND_CONCRETE"].append(block([-half, first - rise - 0.25, z0 - 0.1], [half, first - rise, -0.1], bottom=True))
    out["DARK_STEEL"].append(quads([[[-half, -2, -1.4], [half, -2, -1.4], [half, first - 0.6, -1.4], [-half, first - 0.6, -1.4]]], [[[0, 1], [length / 2, 1], [length / 2, 0], [0, 0]]]))
    for y in (first - 0.05, first + 0.25, first + 0.55):
        rail(y, -0.15)
    for x in np.linspace(-half + 0.05, half - 0.05, max(2, round(length / 3)) + 1):
        out["STAND_STEEL"].append(block([x - 0.03, first - rise, -0.18], [x + 0.03, first + 0.6, -0.12]))
    for x in aisles:            # hand rails up the stairs
        for r in range(1, rows - 1, 4):
            y, z = first + r * rise, z0 - r * pitch
            e = min(r + 2.6, rows - 1)
            out["STAND_STEEL"].append(beam([x, y + 0.95, z - 0.2], [x, first + e * rise + 0.95, z0 - e * pitch - 0.2], 0.06, sides=3))
            out["STAND_STEEL"].append(beam([x, y, z - 0.2], [x, y + 0.95, z - 0.2], 0.05, sides=3))
    # Underneath: rakers on columns, open to the sides; behind: a facade with stair halls.
    for x in np.linspace(-half + 0.3, half - 0.3, max(2, round(length / 10)) + 1):
        low = np.array([[x, first - rise - 1.1, z0], [x, first - rise, z0], [x, top - rise, back], [x, top - rise - 1.4, back]])
        out["STAND_STEEL"].append(quads([low, low[::-1]], [np.c_[low[:, 2] / 4, low[:, 1] / 4], np.c_[low[::-1, 2] / 4, low[::-1, 1] / 4]]))
        for t in (0.12, 0.55, 0.97):
            z = z0 + (back - z0) * t
            out["STAND_CONCRETE"].append(block([x - 0.25, -3, z - 0.25], [x + 0.25, first + (top - first) * t - 1.0, z + 0.25]))
    wall_top = top + (3.4 if roof else 1.2)
    base = 3.2 if top > 7 else 0.0
    rear = [[half, base, back - 0.4], [-half, base, back - 0.4], [-half, wall_top, back - 0.4], [half, wall_top, back - 0.4]]
    v = (wall_top - base) / 8
    out["STAND_BACK"].append(quads([rear], [[[0, v], [length / 8, v], [length / 8, 0], [0, 0]]]))
    out["STAND_FASCIA"].append(quads([[[-half, top, back - 0.35], [half, top, back - 0.35], [half, wall_top, back - 0.35], [-half, wall_top, back - 0.35]]], [[[0, .5], [length / 8, .5], [length / 8, 0], [0, 0]]]))
    if base:
        out["DARK_STEEL"].append(quads([[[half, -3, back + 1.5], [-half, -3, back + 1.5], [-half, base, back + 1.5], [half, base, back + 1.5]]], [[[0, 1], [length / 2, 1], [length / 2, 0], [0, 0]]]))
        out["STAND_CONCRETE"].append(block([-half, base - 0.3, back - 2.4], [half, base, back + 1.5], bottom=True))
        for y in (base + 0.5, base + 1.0):
            rail(y, back - 2.35)
    for x, s in ((-half, 1), (half, -1)):        # side sheets, stepped like the seats
        side = np.array([[x, first - 0.4, z0 + 0.3], [x, first + 1.0, z0 + 0.3], [x, top + 1.1, back], [x, top - 1.6, back]])
        for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
            out["STAND_FASCIA"].append(quads([side[order]], [np.c_[side[order][:, 2] / 8, side[order][:, 1] / 8]]))
    if roof == "flat":          # a level white sheet on two rows of posts, open on all sides
        low, z0_, z1_ = top + 3.6, back - 1.2, min(-0.6, back + 24)
        e = half + 0.2
        out["STAND_ROOF"].append(block([-e, low, z0_], [e, low + 0.28, z1_], bottom=True))
        out["STAND_FASCIA"].append(block([-e, low - 0.35, z1_], [e, low + 0.45, z1_ + 0.14], bottom=True))
        for x in np.linspace(-half + 0.4, half - 0.4, max(1, round(length / 9)) + 1):
            for t in (0.03, 0.62):
                z = back + (z1_ - back) * t
                foot = top - (z - back) / pitch * rise
                out["DARK_STEEL"].append(block([x - 0.16, max(foot, first) - 0.6, z - 0.16], [x + 0.16, low, z + 0.16]))
            out["TRUSS"].append(truss([x, low - 0.45, z0_ + 0.2], [x, low - 0.45, z1_ - 0.2], 0.8))
        for t in (0.03, 0.35, 0.68, 0.98):
            z = back + (z1_ - back) * t
            out["TRUSS"].append(truss([-half, low - 0.4, z], [half, low - 0.4, z], 0.7))
    elif roof:
        # A thin curved wing hung from masts behind the last row.
        reach, low = min(depth * 0.98, 27), top + 5.0
        t = np.linspace(0, 1, 7)
        z, y = back - 1.8 + (reach + 1.8) * t, low + 2.4 * np.sin(t * np.pi * 0.62) + 0.2 * t
        e = half + 0.8
        for k in range(6):
            for off, up in ((0.0, False), (0.32, True)):
                q = np.array([[-e, y[k + 1] + off, z[k + 1]], [e, y[k + 1] + off, z[k + 1]], [e, y[k] + off, z[k]], [-e, y[k] + off, z[k]]])
                uv = np.array([[0, .4], [length / 4, .4], [length / 4, 0], [0, 0]])
                out["STAND_ROOF"].append(quads([q if up else q[::-1]], [uv if up else uv[::-1]]))
        out["STAND_FASCIA"].append(block([-e, y[-1] - 0.25, z[-1] - 0.1], [e, y[-1] + 0.6, z[-1] + 0.12], bottom=True))
        out["STAND_FASCIA"].append(block([-e, y[0] - 0.1, z[0] - 0.12], [e, y[0] + 0.5, z[0] + 0.1], bottom=True))
        for x in np.linspace(-half + 0.6, half - 0.6, max(1, round(length / 15)) + 1):
            tall = low + 7.5
            out["TRUSS"].append(truss([x, -2, back - 1.3], [x, low, back - 1.3], 0.8))
            out["STAND_STEEL"].append(beam([x, low - 0.2, back - 1.3], [x, tall, back - 1.9], 0.4))
            for k in (3, 6):
                out["STAND_STEEL"].append(beam([x, tall - 0.2, back - 1.9], [x, y[k] + 0.35, z[k] - 0.4], 0.09, sides=3))
            for k in range(6):
                out["STAND_STEEL"].append(beam([x, y[k] - 0.22, z[k]], [x, y[k + 1] - 0.22, z[k + 1]], 0.34))
            out["DARK_STEEL"].append(block([x - 0.35, y[5] - 1.15, z[5] - 0.25], [x + 0.35, y[5] - 0.45, z[5] + 0.25], bottom=True))      # loudspeaker
    return out


def ellipse_shell(length, wide, high, floor, bulge=0.12, turns=28, along=16):
    """A long building with an oval section that tapers at both ends; its axis is z. Returns skin quads by band: glass belt and light shell."""
    t = np.linspace(-1, 1, along + 1)
    size = (1 - np.abs(t) ** 3.2) ** 0.5 * (1 - bulge) + bulge
    a = np.linspace(0, 2 * np.pi, turns + 1)
    ring = np.stack([np.cos(a), np.sin(a)], -1)
    ring = np.sign(ring) * np.abs(ring) ** 0.8
    points = np.stack([np.outer(size, ring[:, 0]) * wide / 2, floor + high / 2 + np.outer(size ** 0.5, ring[:, 1]) * high / 2, np.repeat(t[:, None] * length / 2, turns + 1, 1)], -1)
    out = {"GLASS_CURTAIN": [], "STAND_FASCIA": [], "STAND_ROOF": []}
    for k in range(turns):
        name = "GLASS_CURTAIN" if abs(np.sin((a[k] + a[k + 1]) / 2)) < 0.55 else "STAND_ROOF" if np.sin((a[k] + a[k + 1]) / 2) > 0 else "STAND_FASCIA"
        for j in range(along):
            q = [points[j, k], points[j, k + 1], points[j + 1, k + 1], points[j + 1, k]]
            u0, u1 = points[j, k, 2] / 6, points[j + 1, k, 2] / 6
            v0, v1 = (k % 3) / 3, (k % 3 + 1) / 3
            out[name].append(quads([q], [[[u0, v0], [u0, v1], [u1, v1], [u1, v0]]]))
    return out, points


def wing_bridge(length=140.0, wide=30.0, floor=22.0, high=13.0, legs=()):
    """A long oval building across the road (axis z) with a lattice around it, carried by towers at z in `legs`."""
    out, points = ellipse_shell(length, wide, high, floor)
    out.update({"TRUSS": [], "STAND_CONCRETE": [], "STAND_STEEL": []})
    n = points.shape[1] - 1
    for k in range(0, n, 2):
        for j in range(0, points.shape[0] - 1, 2):
            m = min(j + 2, points.shape[0] - 1)
            grow = lambda p: p * [1.05, 1, 1] + [0, 0.0 if p[1] < floor + high / 2 else 0.35, 0]
            out["STAND_STEEL"].append(beam(grow(points[j, k]), grow(points[m, (k + 2) % n]), 0.28, sides=3))
            out["STAND_STEEL"].append(beam(grow(points[j, (k + 2) % n]), grow(points[m, k]), 0.28, sides=3))
    for z in legs:
        for x in (-wide * 0.27, wide * 0.27):
            out["STAND_CONCRETE"].append(block([x - 1.8, -3, z - 3.2], [x + 1.8, floor + 2.5, z + 3.2]))
        out["GLASS_CURTAIN"].append(block([-wide * 0.27 + 1.8, 0, z - 2.4], [wide * 0.27 - 1.8, floor + 2.5, z + 2.4]))
    return out


def wing_slab(length=140.0, wide=34.0, floor=22.0, high=11.0, legs=()):
    """A long building across the road (axis z) like the wing of an aeroplane: straight in plan, thin at both ends."""
    out = {"STAND_ROOF": [], "GLASS_CURTAIN": [], "STAND_CONCRETE": [], "STAND_STEEL": []}
    u = np.linspace(-1, 1, 15)
    thick = 0.18 + 0.82 * np.sqrt(np.clip(1 - np.abs(u) ** 3, 0, 1))
    top, low, z, w = floor + high * thick, np.full(len(u), floor), u * length / 2, wide / 2
    for k in range(len(u) - 1):
        a, b = k, k + 1
        plates = {"STAND_ROOF": [[(-w, top[a], z[a]), (-w, top[b], z[b]), (w, top[b], z[b]), (w, top[a], z[a])]],
                  "STAND_CONCRETE": [[(-w, low[a], z[a]), (w, low[a], z[a]), (w, low[b], z[b]), (-w, low[b], z[b])]],
                  "GLASS_CURTAIN": [[(side * w * 0.97, low[a], z[a]), (side * w * 0.97, low[b], z[b]), (side * w * 0.97, top[b], z[b]), (side * w * 0.97, top[a], z[a])][::side] for side in (-1, 1)]}
        for name, shapes in plates.items():
            for corners in shapes:
                uv = [[(p[2] + p[0]) / 12, (p[1] if name == "GLASS_CURTAIN" else p[0]) / 12] for p in corners]
                out[name] += [quads([corners], [uv]), quads([corners[::-1]], [uv[::-1]])]
        for side in (-1, 1):
            out["STAND_STEEL"].append(beam([side * w, low[a], z[a]], [side * w, top[b], z[b]], 0.35, sides=4))
            out["STAND_STEEL"].append(beam([side * w, top[a], z[a]], [side * w, top[b], z[b]], 0.5, sides=4))
            out["STAND_STEEL"].append(beam([side * w, low[a], z[a]], [side * w, low[b], z[b]], 0.5, sides=4))
    for at in legs:
        for x in (-wide * 0.27, wide * 0.27):
            out["STAND_CONCRETE"].append(block([x - 1.8, -3, at - 3.2], [x + 1.8, floor + 0.5, at + 3.2]))
    return out


def lotus(radius=14.0, high=17.0, turns=18):
    """A membrane roof like a leaf on a stalk: the edge is scalloped and higher than the middle."""
    out = {"TENT": [], "STAND_STEEL": []}
    a = np.linspace(0, 2 * np.pi, turns + 1)
    edge = 1 + 0.07 * np.cos(a * turns / 2)
    rings = []
    for share, up in ((0.06, -2.6), (0.35, -1.3), (0.7, -0.3), (1.0, 0.5)):
        r = radius * share * (edge if share > 0.6 else 1)
        rings.append(np.c_[np.cos(a) * r, high + up + 0.35 * np.cos(a * turns / 2) * (share > 0.6), np.sin(a) * r])
    for p, q in zip(rings, rings[1:]):
        for k in range(turns):
            top = [p[k], p[k + 1], q[k + 1], q[k]]
            for order in (top, top[::-1]):
                out["TENT"].append(quads([order], [[[v[0] / 8, v[2] / 8] for v in order]]))
    out["STAND_STEEL"].append(beam([0, -2, 0], [0, high + 2.5, 0], 0.7, sides=6))
    for k in range(0, turns, 3):
        out["STAND_STEEL"].append(beam([0, high * 0.55, 0], rings[2][k] - [0, 0.2, 0], 0.16, sides=3))
        out["STAND_STEEL"].append(beam([0, high + 2.4, 0], rings[3][k], 0.07, sides=3))
    return out


# --- life around the track ---
def people(shirts=None, seed=12):
    """Four rows of standing people; each row is 16 m long and 2 m high."""
    def draw():
        rng, big = np.random.default_rng(seed), 2
        image = Image.new("RGBA", (2048 * big, 1024 * big), (60, 62, 68, 0))
        pen = ImageDraw.Draw(image)
        tops = shirts or [(200, 200, 196), (166, 36, 40), (34, 54, 108), (194, 112, 50), (38, 40, 46), (70, 74, 82), (96, 134, 164), (60, 92, 70), (210, 180, 70)]
        skins = [(222, 176, 146), (206, 158, 126), (150, 106, 80), (96, 68, 54)]
        for row in range(4):
            x = 0.1
            while x < 15.7:
                scale, foot = rng.uniform(0.9, 1.06), (row + 1) * 2.0 - 0.02
                at = lambda a, b: ((x + a * scale) * 128 * big, (foot - b * scale) * 128 * big)
                top, legs, skin = tops[rng.integers(len(tops))], [(40, 44, 58), (30, 30, 34), (112, 100, 84), (70, 82, 104)][rng.integers(4)], skins[rng.integers(4)]
                w = rng.uniform(0.40, 0.48)
                pen.rectangle([*at(0.06, 0.85), *at(w / 2 - 0.02, 0)], fill=(*legs, 255))
                pen.rectangle([*at(w / 2 + 0.02, 0.85), *at(w - 0.06, 0)], fill=(*legs, 255))
                pen.rounded_rectangle([*at(0, 1.46), *at(w, 0.78)], 14, fill=(*top, 255))
                if rng.random() < 0.3:       # a raised arm
                    pen.line([at(w - 0.05, 1.36), at(w + 0.1, 1.85)], fill=(*skin, 255), width=18)
                pen.rectangle([*at(w * 0.8, 1.4), *at(w * 0.8 + 0.03, 0.82)], fill=(*(int(v * 0.7) for v in top), 255))
                pen.ellipse([*at(w / 2 - 0.11, 1.76), *at(w / 2 + 0.11, 1.47)], fill=(*skin, 255))
                hat = tops[rng.integers(len(tops))] if rng.random() < 0.5 else [(48, 34, 26), (24, 22, 22), (140, 104, 62)][rng.integers(3)]
                pen.pieslice([*at(w / 2 - 0.13, 1.80), *at(w / 2 + 0.13, 1.52)], 180, 360, fill=(*hat, 255))
                x += w + rng.choice([0.08, 0.15, 0.35, 1.1], p=[0.4, 0.3, 0.2, 0.1])
        return image.resize((2048, 1024), Image.LANCZOS)
    return draw


def row_of_people(points, ground, row=0, start=0.0):
    """Standing people along a line on the ground."""
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))] / 16 + start
    k = len(points) - 1
    corners = np.stack([np.c_[points[:-1, 0], ground[:-1] - 0.05, points[:-1, 1]], np.c_[points[1:, 0], ground[1:] - 0.05, points[1:, 1]],
                        np.c_[points[1:, 0], ground[1:] + 1.95, points[1:, 1]], np.c_[points[:-1, 0], ground[:-1] + 1.95, points[:-1, 1]]], 1)
    v = row % 4 / 4
    uv = np.stack([np.c_[at[:-1], np.full(k, v + 0.249)], np.c_[at[1:], np.full(k, v + 0.249)], np.c_[at[1:], np.full(k, v + 0.003)], np.c_[at[:-1], np.full(k, v + 0.003)]], 1)
    return quads(corners, uv)


def flags(colours, seed=14):
    """Eight waving flags in a strip."""
    def draw():
        image = Image.new("RGB", (1024, 96))
        pen = ImageDraw.Draw(image)
        for k in range(8):
            c = colours[k % len(colours)]
            kind, c = c if isinstance(c[0], str) else ("v", [c])        # "v" and "h" stripes, or a "dot" on a ground
            n = len(c) if kind != "dot" else 1
            for j in range(n):
                spot = [k * 128 + j * 128 / n, 0, k * 128 + (j + 1) * 128 / n, 96] if kind != "h" else [k * 128, j * 96 / n, k * 128 + 128, (j + 1) * 96 / n]
                pen.rectangle(spot, fill=tuple(c[j]))
            if kind == "dot":
                pen.ellipse([k * 128 + 36, 20, k * 128 + 92, 76], fill=tuple(c[1]))
        fold = 1 + 0.16 * np.sin(np.arange(1024) / 128 * 2 * np.pi * 1.5)
        return Image.fromarray(np.uint8(np.clip(np.asarray(image, float) * fold[None, :, None], 0, 255)))
    return draw


def flag_pole(k, high=8.5):
    """A pole with a flag that hangs in light wind along +x."""
    x = np.linspace(0.06, 2.3, 5)
    z = 0.16 * np.sin(x * 2.6)
    drop_ = 0.12 * x
    out = {"STAND_FASCIA": [beam([0, -0.4, 0], [0, high, 0], 0.11, sides=5)], "FLAGS": []}
    for a in range(4):
        q = np.array([[x[a], high - 1.7 - drop_[a], z[a]], [x[a + 1], high - 1.7 - drop_[a + 1], z[a + 1]], [x[a + 1], high - 0.15 - drop_[a + 1], z[a + 1]], [x[a], high - 0.15 - drop_[a], z[a]]])
        u = (k % 8 + np.array([a, a + 1]) / 4 * 0.98 + 0.01) / 8
        uv = np.array([[u[0], 0.98], [u[1], 0.98], [u[1], 0.02], [u[0], 0.02]])
        out["FLAGS"] += [quads([q], [uv]), quads([q[::-1]], [uv[::-1]])]
    return out


def marshal_post(screens="SIGNAL_ORANGE"):
    """A raised post behind the barrier, open towards +z: deck, roof, orange screens and a marshal or two."""
    w, d, y, top = 1.7, 1.1, 1.0, 3.5
    out = {"STAND_CONCRETE": [block([-w, -1.5, -d], [w, y - 0.1, d])], "DARK_STEEL": [], screens: [], "STAND_ROOF": [], "PEOPLE": []}
    for x in (-w + 0.08, w - 0.08):
        for z in (-d + 0.08, d - 0.08):
            out["DARK_STEEL"].append(block([x - 0.05, y - 0.1, z - 0.05], [x + 0.05, top, z + 0.05]))
    out["STAND_ROOF"].append(block([-w - 0.35, top, -d - 0.3], [w + 0.35, top + 0.14, d + 0.55], bottom=True))
    out[screens] += [block([-w - 0.36, top - 0.02, d + 0.5], [w + 0.36, top + 0.3, d + 0.58], bottom=True), block([-w, y - 0.1, d - 0.02], [w, y + 0.95, d + 0.05]),
                             block([-w - 0.02, y - 0.1, -d], [-w + 0.04, y + 0.95, d]), block([w - 0.04, y - 0.1, -d], [w + 0.02, y + 0.95, d])]
    out["DARK_STEEL"].append(quads([[[-w, y, -d], [w, y, -d], [w, top, -d], [-w, top, -d]]], [[[0, 1], [2, 1], [2, 0], [0, 0]]]))
    out["PEOPLE"].append(row_of_people(np.array([[-1.3, 0.35], [1.3, 0.35]]), np.array([y, y]), 1, 0.31))
    return out


def scrim(title, colours=((22, 58, 110), (232, 232, 228), (196, 40, 44)), seed=41):
    """Printed cloth on the outer fence: the name of the circuit on bands of its colours. The tile is 16 m by 2.2 m."""
    image = Image.new("RGB", (1024, 144), colours[0])
    pen = ImageDraw.Draw(image)
    for k in range(3 if title else 0):
        x = 700 + k * 90
        pen.polygon([(x, 144), (x + 60, 144), (x + 120, 0), (x + 60, 0)], fill=tuple(colours[1 + k % 2]))
    if not title:          # behind boards that carry the name: long bands only
        pen.polygon([(560, 144), (900, 144), (1010, 0), (670, 0)], fill=tuple(int(c * 0.82) for c in colours[0]))
        for x, w, c in ((300, 26, 1), (350, 60, 2)):
            pen.polygon([(x, 144), (x + w, 144), (x + w + 110, 0), (x + 110, 0)], fill=tuple(colours[c]))
    pen.text((340, 74), title.upper(), fill=tuple(colours[1]), font=ImageFont.load_default(74 if len(title) < 11 else 60), anchor="mm")
    fold = 1 + 0.07 * np.sin(np.arange(1024) / 1024 * 2 * np.pi * 8) + 0.03 * np.sin(np.arange(1024) / 1024 * 2 * np.pi * 37)
    image = Image.fromarray(np.uint8(np.clip(np.asarray(image, float) * fold[None, :, None], 0, 255)))
    pen = ImageDraw.Draw(image)
    for x in range(0, 1024, 128):
        pen.line([(x, 0), (x, 143)], fill=(70, 72, 76), width=4)
    return image


def rail_boards(title, colours):
    """Four kinds of printed boards for the guardrail, one below the other. Each is 8 m by 0.9 m and repeats sideways."""
    image = Image.new("RGB", (1024, 512), colours[0])
    pen = ImageDraw.Draw(image)
    dark, light, strong = sorted(map(tuple, colours), key=sum)[0], sorted(map(tuple, colours), key=sum)[2], tuple(colours[2])
    grounds = [(tuple(colours[0]), tuple(colours[1])), (light, dark), (strong, light) if sum(strong) < 420 else (dark, light), (dark, light)]
    for row, (ground, ink) in enumerate(grounds):
        y = row * 128
        pen.rectangle([0, y, 1023, y + 127], fill=ground)
        if row == 2:          # arrows
            for x in range(0, 1024, 128):
                pen.polygon([(x + 20, y + 14), (x + 62, y + 14), (x + 104, y + 64), (x + 62, y + 114), (x + 20, y + 114), (x + 62, y + 64)], fill=ink)
        else:
            word = title.upper() if row < 2 else "APEX VERITY"
            size = 84
            while pen.textlength(word, font=font(size)) > (760 if row == 1 else 860):
                size -= 4
            pen.text((430 if row == 1 else 512, y + 64), word, fill=ink, font=font(size), anchor="mm")
            if row == 1:
                for k in range(2):
                    x = 850 + k * 66
                    pen.polygon([(x, y + 128), (x + 38, y + 128), (x + 86, y), (x + 48, y)], fill=strong if k else dark)
        pen.rectangle([0, y, 1023, y + 4], fill=(120, 122, 126))
        pen.rectangle([0, y + 123, 1023, y + 127], fill=(60, 62, 66))
        pen.line([(1022, y), (1022, y + 127)], fill=(50, 52, 56), width=3)
    return shade(image, 63, 0.03, (1, 12))


def cabin(k=0, long=6.0):
    """A site cabin or container with a door and windows."""
    a = long / 2
    out = {("HOUSE_BOX", "SHED_WALL")[k % 2]: [block([-a, -0.6, -1.25], [a, 2.75, 1.25])], "DARK_STEEL": []}
    for x0, x1, y0, y1 in ((-a + 0.5, -a + 1.4, 0.1, 2.1), (-0.4, 0.8, 1.0, 2.0), (1.4, 2.4, 1.0, 2.0)):
        out["DARK_STEEL"].append(quads([[[x0, y0, 1.27], [x1, y0, 1.27], [x1, y1, 1.27], [x0, y1, 1.27]]], [[[0, 1], [.5, 1], [.5, 0], [0, 0]]]))
    return out


def camera_tower(high=7.5):
    """A scaffold for a television camera; the platform looks towards +z."""
    out = {"TRUSS": [truss([0, -1, 0], [0, high, 0], 2.0)], "DARK_STEEL": [block([-1.35, high, -1.35], [1.35, high + 0.12, 1.35], bottom=True)], "WALL_PAINT": [], "PEOPLE": []}
    for a, b in (((-1.3, 1.3), (1.3, 1.36)), ((-1.36, -1.3), (-1.3, 1.36)), ((1.3, -1.3), (1.36, 1.36))):
        out["DARK_STEEL"].append(block([a[0], high + 0.1, a[1]], [b[0], high + 1.1, b[1]]))
    out["DARK_STEEL"] += [block([-0.12, high + 0.1, 0.55], [0.12, high + 1.35, 0.75]), block([-0.2, high + 1.3, 0.2], [0.2, high + 1.65, 1.25], bottom=True)]
    out["PEOPLE"].append(row_of_people(np.array([[-0.35, -0.1], [0.35, -0.1]]), np.array([high + 0.1] * 2), 2, 0.12))
    return out


def marquee(wide=6.0, long=6.0, high=2.6, peak=2.2):
    """An event tent with a pointed roof on posts, one bay."""
    a, b = wide / 2, long / 2
    top = [0, high + peak, 0]
    corner = [[-a, high, b], [a, high, b], [a, high, -b], [-a, high, -b]]
    out = {"TENT": [], "STAND_STEEL": []}
    waist = [[c[0] * 0.42, high + peak * 0.36, c[2] * 0.42] for c in corner]
    tip = [[c[0] * 0.03, high + peak, c[2] * 0.03] for c in corner]
    for k in range(4):
        for low, up in ((corner, waist), (waist, tip)):
            q = np.array([low[k], low[(k + 1) % 4], up[(k + 1) % 4], up[k]])
            uv = np.array([[0, 1], [1, 1], [0.7, 0.4], [0.3, 0.4]])
            out["TENT"] += [quads([q], [uv]), quads([q[::-1]], [uv[::-1]])]
        c, e = np.array(corner[k]), np.array(corner[(k + 1) % 4])
        out["TENT"].append(quads([[c - [0, 0.35, 0], e - [0, 0.35, 0], e, c]], [[[0, .3], [1, .3], [1, 0], [0, 0]]]))
        out["STAND_STEEL"].append(block([c[0] - 0.05, -0.6, c[2] - 0.05], [c[0] + 0.05, high, c[2] + 0.05]))
    return out


def stall(wide=4.0, k=0):
    """A sales stall: counter, back wall and a striped awning towards +z."""
    a = wide / 2
    out = {"HOUSE_BOX": [block([-a, -0.5, -1.4], [a, 2.7, 0.0], bottom=True)], "AWNING": [], "STAND_FASCIA": [block([-a, 0.0, 0.0], [a, 1.0, 0.35])], "DARK_STEEL": []}
    out["DARK_STEEL"].append(quads([[[-a + 0.15, 1.05, 0.02], [a - 0.15, 1.05, 0.02], [a - 0.15, 2.3, 0.02], [-a + 0.15, 2.3, 0.02]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    v = k % 4 / 4
    q = np.array([[-a, 2.25, 1.6], [a, 2.25, 1.6], [a, 2.75, 0.0], [-a, 2.75, 0.0]])
    uv = np.array([[0, v + 0.24], [wide / 2, v + 0.24], [wide / 2, v + 0.01], [0, v + 0.01]])
    out["AWNING"] += [quads([q], [uv]), quads([q[::-1]], [uv[::-1]])]
    return out


def awning(colours=((176, 40, 44), (40, 88, 150), (52, 120, 72), (214, 150, 50))):
    image = Image.new("RGB", (256, 256))
    pen = ImageDraw.Draw(image)
    for k, c in enumerate(colours):
        for x in range(8):
            pen.rectangle([x * 32, k * 64, x * 32 + 31, k * 64 + 63], fill=c if x % 2 else (220, 218, 210))
    return image


def drs_board(k=0):
    """A white board with green letters beside the straight."""
    return {"DRS_BOARD": [quads([[[-0.9, 1.1, 0], [0.9, 1.1, 0], [0.9, 2.0, 0], [-0.9, 2.0, 0]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]])],
            "DARK_STEEL": [block([-0.94, 1.06, -0.1], [0.94, 2.04, -0.01], bottom=True), block([-0.6, -0.3, -0.08], [-0.52, 1.1, -0.02]), block([0.52, -0.3, -0.08], [0.6, 1.1, -0.02])]}


def drs_picture():
    image = Image.new("RGB", (256, 128), (236, 238, 234))
    pen = ImageDraw.Draw(image)
    pen.rectangle([5, 5, 250, 122], outline=(16, 120, 62), width=8)
    pen.text((128, 66), "DRS", fill=(16, 120, 62), font=ImageFont.load_default(80), anchor="mm")
    return image


def towers_picture(seed=33, lit=(150, 176, 196), walls=((150, 156, 164), (112, 124, 138), (178, 174, 166), (92, 108, 126))):
    """Four facades of distant towers, side by side."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (512, 512))
    pen = ImageDraw.Draw(image)
    for k, wall_ in enumerate(walls):
        pen.rectangle([k * 128, 0, k * 128 + 127, 511], fill=wall_)
        for y in range(4, 512, 12):
            for x in range(4, 124, [10, 124, 15, 8][k]):
                tone = rng.uniform(0.55, 1.0)
                pen.rectangle([k * 128 + x, y, k * 128 + min(x + [6, 120, 10, 5][k], 124), y + 7], fill=tuple(int(v * tone) for v in lit))
    return image


def tower_block(wide, deep, high, look=0):
    """A distant tower without detail; one storey of the picture is 3.5 m."""
    a, b = wide / 2, deep / 2
    u0, u1, v = look % 4 / 4 + 0.004, look % 4 / 4 + 0.246, high / 150
    corner = [[-a, b], [a, b], [a, -b], [-a, -b]]
    faces = [[[corner[k][0], -12, corner[k][1]], [corner[(k + 1) % 4][0], -12, corner[(k + 1) % 4][1]], [corner[(k + 1) % 4][0], high, corner[(k + 1) % 4][1]], [corner[k][0], high, corner[k][1]]] for k in range(4)]
    return quads(faces + [[[-a, high, b], [a, high, b], [a, high, -b], [-a, high, -b]]], [[[u0, v], [u1, v], [u1, 0], [u0, 0]]] * 4 + [[[u0, .01], [u0 + .01, .01], [u0 + .01, 0], [u0, 0]]])


def tube(points, radii, sides=10, flat=1.0, name="v"):
    """A closed skin round a line of points; flat < 1 squeezes it sideways (in z)."""
    p = np.asarray(points, float)
    r = np.asarray(radii, float)
    way = np.gradient(p, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(way, [0, 0, 1.0])
    bad = np.linalg.norm(side, axis=1) < 0.2
    side[bad] = np.cross(way[bad], [1.0, 0, 0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, way)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    rings = p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None] * flat)
    corners, uv = [], []
    for j in range(len(p) - 1):
        for k in range(sides):
            q = [rings[j, k], rings[j, k + 1], rings[j + 1, k + 1], rings[j + 1, k]]
            corners.append(q)
            uv.append([[k / 4, j / 2], [k / 4 + .25, j / 2], [k / 4 + .25, j / 2 + .5], [k / 4, j / 2 + .5]])
    part = quads(corners, uv)
    # Smooth shading: normals point away from the line.
    middle = np.repeat(np.stack([p[:-1], p[:-1], p[1:], p[1:]], 1), sides, 0).reshape(-1, 3)
    normal = part["vertices"][:, :3] - middle
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    facing = np.einsum("ij,ij->i", part["vertices"][:, 3:6], normal)
    if facing.mean() < 0:
        part["faces"] = part["faces"][:, ::-1].copy()
    part["vertices"][:, 3:6] = normal
    return part


def bull(size=1.0):
    """A charging bull of weathered steel, about 15 m long, rearing towards +x. Our own figure."""
    body = tube([(-6.6, 6.0, 0), (-6.1, 6.9, 0), (-4.6, 7.4, 0), (-2.4, 7.5, 0), (0, 8.2, 0), (2.2, 9.4, 0), (3.9, 10.6, 0), (5.2, 11.3, 0), (6.2, 11.4, 0)],
                [0.3, 1.5, 1.95, 1.85, 2.25, 2.75, 2.45, 1.7, 1.25], 14, 0.72)
    head = tube([(5.4, 11.9, 0), (6.6, 11.5, 0), (7.6, 10.5, 0), (8.4, 9.4, 0), (8.8, 8.9, 0)], [0.9, 1.25, 1.0, 0.72, 0.3], 12, 0.8)
    parts = [body, head]
    for z in (-1.05, 1.05):
        parts.append(tube([(-5.2, 7.0, z), (-5.9, 5.0, z), (-4.6, 3.2, z), (-6.0, 1.3, z), (-5.6, 0.2, z)], [1.35, 1.0, 0.55, 0.38, 0.5], 9))          # hind legs on the ground
        reach = 1.2 if z > 0 else 0.0
        parts.append(tube([(2.9, 9.2, z), (4.7 + reach, 7.6, z), (6.4 + reach, 7.2 + reach, z), (6.6 + reach, 5.4 + reach, z), (7.2 + reach, 5.0 + reach, z)], [1.2, 0.8, 0.5, 0.34, 0.42], 9))          # front legs in the air
        parts.append(tube([(6.3, 12.3, z * 0.7), (6.7, 12.9, z * 1.7), (7.6, 13.6, z * 2.0), (8.7, 14.3, z * 1.6)], [0.4, 0.32, 0.2, 0.04], 7))          # horns
        parts.append(tube([(5.9, 12.1, z * 0.8), (5.5, 12.3, z * 1.6), (5.2, 12.0, z * 2.1)], [0.25, 0.4, 0.05], 6))          # ears
    parts.append(tube([(-6.4, 7.6, 0), (-7.6, 9.0, 0.2), (-8.6, 9.2, 0.5), (-9.6, 10.4, 0.6), (-10.3, 10.2, 0.6)], [0.3, 0.2, 0.17, 0.3, 0.05], 7))
    for p in parts:
        p["vertices"][:, :3] *= size
    horns = [parts[4], parts[8]]
    parts = [p for k, p in enumerate(parts) if k not in (4, 8)]
    return {"BULL": parts, "BRASS": horns, "STAND_CONCRETE": [block([-8 * size, -3, -3 * size], [-3 * size, 0.4, 3 * size])]}


def coaster(points, gap=9.0, rail=0.55):
    """A roller coaster on steel legs along points (x, y, z)."""
    p = np.asarray(points, float)
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    from scipy.interpolate import CubicSpline
    curve = CubicSpline(at, p, bc_type="periodic" if np.allclose(p[0], p[-1]) else "natural")
    t = np.arange(0, at[-1], 3.5)
    q = curve(np.r_[t, at[-1]])
    out = {"COASTER": [], "STAND_FASCIA": []}
    way = np.gradient(q, axis=0)[:, [0, 2]]
    way = np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    for s in (-1, 1):
        line = q + np.c_[way[:, 0], np.zeros(len(q)), way[:, 1]] * s * rail
        for a, b in zip(line, line[1:]):
            out["COASTER"].append(beam(a, b, 0.2, sides=4))
    for k in range(0, len(q), 3):
        x, y, z = q[k]
        n = way[k]
        for s in (-1, 1):
            out["STAND_FASCIA"].append(beam([x + n[0] * s * (0.5 + y * 0.12), -1, z + n[1] * s * (0.5 + y * 0.12)], [x + n[0] * s * 0.3, y - 0.2, z + n[1] * s * 0.3], 0.26, sides=4))
        if y > 6:
            out["STAND_FASCIA"].append(beam([x - n[0] * (0.5 + y * 0.06), y / 2, z - n[1] * (0.5 + y * 0.06)], [x + n[0] * (0.5 + y * 0.06), y / 2, z + n[1] * (0.5 + y * 0.06)], 0.14, sides=3))
    return out


# --- vehicles: one shared picture of plain colours, sixteen cells wide ---
PAINTS = [(214, 216, 218), (30, 32, 36), (96, 100, 106), (150, 154, 160), (134, 24, 28), (28, 52, 98), (54, 74, 60), (170, 150, 116),
          (160, 32, 30), (18, 88, 96), (196, 92, 26), (232, 232, 230), (24, 28, 34), (16, 16, 17), (236, 236, 220), (150, 16, 18)]
TENT_COLOURS = [4, 5, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11]
GLASS_CELL, TYRE_CELL, LIGHT_CELL, TAIL_CELL = 12, 13, 14, 15


def paints():
    image = Image.new("RGB", (256, 32))
    pen = ImageDraw.Draw(image)
    for k, c in enumerate(PAINTS):
        pen.rectangle([k * 16, 0, k * 16 + 15, 31], fill=c)
        pen.rectangle([k * 16, 26, k * 16 + 15, 31], fill=tuple(int(v * 0.6) for v in c))
    return image


def patch(corners, cell, low=0.2, high=0.6):
    u = (cell + 0.3) / 16, (cell + 0.7) / 16
    return quads([corners], [[[u[0], high], [u[1], high], [u[1], low], [u[0], low]]])


def loft(stations, cell, caps=(None, None)):
    """A body from stations (z, low, high, half width at the bottom, half width at the top)."""
    out = []
    for (z0, a0, b0, w0, t0), (z1, a1, b1, w1, t1) in zip(stations, stations[1:]):
        out.append(patch([[w1, a1, z1], [w0, a0, z0], [t0, b0, z0], [t1, b1, z1]], cell, 0.3, 0.95))
        out.append(patch([[-w0, a0, z0], [-w1, a1, z1], [-t1, b1, z1], [-t0, b0, z0]], cell, 0.3, 0.95))
        out.append(patch([[-t1, b1, z1], [t1, b1, z1], [t0, b0, z0], [-t0, b0, z0]], cell, 0.1, 0.5))
    for (z, a, b, w, t), turn, one in ((stations[0], -1, caps[0]), (stations[-1], 1, caps[1])):
        out.append(patch([[-w * turn, a, z], [w * turn, a, z], [t * turn, b, z], [-t * turn, b, z]], cell if one is None else one))
    return out


def wheels(places, r=0.33):
    out = []
    a = np.linspace(0, 2 * np.pi, 7)[:-1] + 0.26
    for x, z in places:
        turn = np.sign(x)
        ring = np.stack([np.full(6, x), r + r * np.sin(a), z - turn * r * np.cos(a)], 1)
        out += [patch(ring[[0, 1, 2, 3]], TYRE_CELL), patch(ring[[0, 3, 4, 5]], TYRE_CELL)]
    return out


def small_car(kind, paint, plain=False):
    """A parked car of about 60 triangles, facing +z; a plain one for far away has no wheels and lamps."""
    long, high, cabin, nose = {"saloon": (2.25, 1.44, (-1.65, -0.95, 0.35, 1.1), 0.72), "suv": (2.3, 1.72, (-2.1, -1.8, 0.35, 1.05), 0.92), "van": (2.6, 2.05, (-2.5, -2.4, 1.3, 1.95), 1.0)}[kind]
    belt = high * 0.62
    parts = loft([(-long, 0.38, belt * 0.92, 0.80, 0.78), (-long + 0.12, 0.24, belt, 0.90, 0.86), (cabin[3], 0.22, belt, 0.90, 0.86), (long - 0.15, 0.26, nose, 0.88, 0.80), (long, 0.38, nose - 0.14, 0.80, 0.74)], paint)
    a, b, c, d = cabin
    w, t = 0.84, 0.66 if kind != "van" else 0.74
    base, roof = [[-w, belt, a], [w, belt, a], [w, belt, d], [-w, belt, d]], [[-t, high, b], [t, high, b], [t, high, c], [-t, high, c]]
    for k in range(4):
        n = (k + 1) % 4
        parts.append(patch([base[n], base[k], roof[k], roof[n]], paint if kind == "van" and k in (0, 1, 3) else GLASS_CELL))
    parts.append(patch([roof[3], roof[2], roof[1], roof[0]], paint, 0.05, 0.3))
    if plain:
        return {"CAR_PAINT": parts}
    parts += wheels([(x, z) for x in (-0.91, 0.91) for z in (-long * 0.62, long * 0.64)])
    y = belt * 0.78
    for x in (-0.6, 0.6):
        parts.append(patch([[x - .16, y - .07, long + .01], [x + .16, y - .07, long + .01], [x + .16, y + .05, long - .06], [x - .16, y + .05, long - .06]], LIGHT_CELL))
        parts.append(patch([[x + .16, y, -long - .01], [x - .16, y, -long - .01], [x - .16, y + .12, -long - .01], [x + .16, y + .12, -long - .01]], TAIL_CELL))
    return {"CAR_PAINT": parts}


def recovery_tractor(paint):
    """A telescopic handler that lifts stranded cars away, facing +z, about 150 triangles."""
    parts = loft([(-2.4, 0.62, 1.35, 0.95, 0.92), (-1.0, 0.55, 1.42, 1.0, 0.95), (1.5, 0.55, 1.2, 1.0, 0.95), (2.2, 0.65, 1.1, 0.95, 0.9)], paint)
    cab = [(-0.55, 1.2, 2.35, 0.42, 0.36), (0.75, 1.2, 2.3, 0.42, 0.34)]
    left = loft(cab, GLASS_CELL)
    for part in left:
        part["vertices"][:, 0] -= 0.5
    roof = loft([(-0.62, 2.33, 2.43, 0.44, 0.44), (0.72, 2.3, 2.4, 0.44, 0.44)], paint)
    for part in roof:
        part["vertices"][:, 0] -= 0.5
    boom = loft([(-2.2, 1.75, 2.1, 0.17, 0.17), (1.6, 1.95, 2.25, 0.15, 0.15), (4.3, 2.35, 2.58, 0.11, 0.11)], paint)
    boom += loft([(4.15, 1.2, 2.4, 0.5, 0.5), (4.3, 1.2, 2.4, 0.5, 0.5)], GLASS_CELL)
    for part in boom:
        part["vertices"][:, 0] += 0.35
    return {"CAR_PAINT": parts + left + roof + boom + wheels([(x, z) for x in (-1.12, 1.12) for z in (-1.55, 1.45)], 0.62)}


def rescue_van(paint, stripe):
    """An ambulance: a tall van with a coloured band and a light bar, facing +z."""
    parts = small_car("van", paint)["CAR_PAINT"]
    for x in (-0.915, 0.915):
        turn = np.sign(x)
        parts.append(patch([[x, 0.72, -2.3 * turn], [x, 0.72, 1.6 * turn], [x, 1.02, 1.6 * turn], [x, 1.02, -2.3 * turn]], stripe))
    parts += loft([(0.55, 2.05, 2.2, 0.6, 0.6), (0.85, 2.05, 2.2, 0.6, 0.6)], stripe)
    return {"CAR_PAINT": parts}


def tent(paint, wide=1.5, high=1.3, long=1.9):
    """A small camping tent with a rounded back."""
    ring = np.array([[-wide, -long * 0.6], [-wide * 0.7, -long], [wide * 0.7, -long], [wide, -long * 0.6], [wide, long * 0.7], [-wide, long * 0.7]])
    mid = ring * 0.72 + [0, 0.05]
    parts, n = [], len(ring)
    for k in range(n):
        a, b = ring[(k + 1) % n], ring[k]
        c, d = mid[k], mid[(k + 1) % n]
        front = k == 4
        parts.append(patch([[a[0], -0.1, a[1]], [b[0], -0.1, b[1]], [c[0], high * 0.68, c[1]], [d[0], high * 0.68, d[1]]], 1 if front else paint, 0.2, 0.7))
        parts.append(patch([[d[0], high * 0.68, d[1]], [c[0], high * 0.68, c[1]], [0, high, -0.2], [0, high, -0.2]], paint, 0.1, 0.3))
    return {"CAR_PAINT": parts}


def caravan(stripe):
    """A white caravan with a coloured stripe and an awning at its side."""
    parts = loft([(-2.7, 0.7, 2.35, 1.0, 0.95), (-2.4, 0.4, 2.6, 1.08, 1.02), (2.2, 0.4, 2.6, 1.08, 1.02), (2.75, 0.7, 2.0, 1.0, 0.9)], 0)
    for turn in (-1, 1):
        x = 1.085 * turn
        for z0, z1, y0, y1, cell in ((-2.3, 2.1, 0.75, 1.05, stripe), (-1.9, -0.7, 1.45, 2.05, GLASS_CELL), (0.4, 1.7, 1.45, 2.05, GLASS_CELL)):
            q = np.array([[x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0]])
            parts.append(patch(q if turn < 0 else q[::-1], cell))
    parts.append(patch([[1.08, 2.45, 2.0], [3.5, 2.05, 2.0], [3.5, 2.05, -2.0], [1.08, 2.45, -2.0]], stripe))
    parts += wheels([(-1.0, 0.0), (1.0, 0.0)])
    return {"CAR_PAINT": parts}


def transporter(paint, second):
    """A racing team's lorry, 13 m long, cab towards +z."""
    parts = loft([(-6.6, 0.95, 4.0, 1.25, 1.25), (3.4, 0.95, 4.0, 1.25, 1.25)], paint) + loft([(4.0, 0.5, 3.4, 1.22, 1.15), (5.9, 0.5, 3.3, 1.22, 1.12), (6.3, 0.5, 1.7, 1.2, 1.15)], second)
    for turn in (-1, 1):
        x = 1.26 * turn
        q = np.array([[x, 1.3, -6.3], [x, 1.3, 3.1], [x, 1.75, 3.1], [x, 1.75, -6.3]])
        parts.append(patch(q if turn < 0 else q[::-1], second))
        q = np.array([[x, 0.45, -5.5], [x, 0.45, 2.9], [x, 0.95, 2.9], [x, 0.95, -5.5]])
        parts.append(patch(q if turn < 0 else q[::-1], 1))
        q = np.array([[x * 0.97, 1.9, 4.3], [x * 0.97, 1.9, 5.7], [x * 0.94, 2.9, 5.4], [x * 0.94, 2.9, 4.3]])
        parts.append(patch(q if turn < 0 else q[::-1], GLASS_CELL))
    parts.append(patch([[-1.08, 1.85, 6.31], [1.08, 1.85, 6.31], [1.02, 3.0, 6.04], [-1.02, 3.0, 6.04]], GLASS_CELL))
    parts += wheels([(x, z) for x in (-1.27, 1.27) for z in (-5.2, -3.9, -2.6, 2.6, 5.2)], 0.48)
    return {"CAR_PAINT": parts}


def hospitality(paint, second, wide=11.0, deep=9.0):
    """A team's guest house in the paddock: two glass floors, a terrace with sunshades and a coloured frame. It looks towards +z."""
    a, b = wide / 2, deep / 2
    out = {"GLASS_CURTAIN": [], "CAR_PAINT": [], "AWNING": [], "STAND_STEEL": [], "PEOPLE": []}
    face = lambda y0, y1, z: quads([[[-a, y0, z], [a, y0, z], [a, y1, z], [-a, y1, z]]], [[[0, 1], [wide / 3, 1], [wide / 3, 0], [0, 0]]])
    out["GLASS_CURTAIN"] += [face(0.3, 3.1, b), face(3.6, 6.4, b - 0.6)]
    for y0, y1, cell in ((-0.5, 0.3, 2), (3.1, 3.6, paint), (6.4, 6.9, second)):
        out["CAR_PAINT"] += loft([(-b, y0, y1, a, a), (b + 0.15, y0, y1, a + 0.05, a + 0.05)], cell)
    out["CAR_PAINT"] += loft([(-b, 0.3, 6.4, a - 0.02, a - 0.02), (b - 0.7, 0.3, 6.4, a - 0.02, a - 0.02)], paint)
    for x in (-a + 0.35, a - 0.35):
        out["CAR_PAINT"] += [patch([[x - .35, 0, b + .2], [x + .35, 0, b + .2], [x + .35, 7.4, b + .2], [x - .35, 7.4, b + .2]], second)]
    for x in np.arange(-a + 2, a - 1, 3.2):
        q = np.array([[x - 1.3, 8.7, 1.3], [x + 1.3, 8.7, 1.3], [x + 1.3, 9.1, -1.3], [x - 1.3, 9.1, -1.3]])
        uv = np.array([[0, .24], [.6, .24], [.6, .01], [0, .01]])
        out["AWNING"] += [quads([q], [uv]), quads([q[::-1]], [uv[::-1]])]
        out["STAND_STEEL"].append(beam([x, 6.8, 0], [x, 8.9, 0], 0.07, sides=3))
    out["STAND_STEEL"] += [block([-a, 6.9 + h, b], [a, 6.95 + h, b + 0.06], bottom=True) for h in (0.5, 1.0)]
    out["PEOPLE"].append(row_of_people(np.array([[-a + 1, b - 0.8], [a - 1, b - 0.8]]), np.array([6.9, 6.9]), 3, 0.4))
    return out


# --- pits ---
KIT_CARBON, KIT_METAL, KIT_WHITE, KIT_TYRE, KIT_GOLD, KIT_GREY = 10, 11, 12, 13, 14, 15


def slabs(colour=(118, 117, 112)):
    """Concrete slabs of 4 m with joints and tyre marks, 8 m by 8 m."""
    rng = np.random.default_rng(12)
    pixels = np.ones((512, 512, 3)) * colour
    pixels *= np.repeat(np.repeat(rng.uniform(0.94, 1.05, (2, 2)), 256, 0), 256, 1)[..., None]
    pixels *= 1 + 0.045 * rng.normal(0, 1, (512, 512, 1)) + 0.05 * (lambda n: n / n.std())(gaussian_filter(rng.normal(0, 1, (512, 512)), 24, mode="wrap"))[..., None]
    for k in (0, 1, 256, 257):
        pixels[k] *= 0.62
        pixels[:, k] *= 0.62
    for _ in range(7):
        y, wide = rng.uniform(20, 490), rng.uniform(5, 9)
        pixels *= 1 - 0.2 * rng.uniform(0.5, 1) * np.exp(-((np.arange(512) - y) / wide) ** 4)[:, None, None]
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))


def kit_colours():
    """Flat colours of what stands in the garages: ten teams, then carbon, metal, white, tyre, gold and grey."""
    image = Image.new("RGB", (256, 32))
    pen = ImageDraw.Draw(image)
    for k, c in enumerate(TEAMS + [(22, 22, 25), (150, 153, 158), (226, 228, 230), (17, 17, 18), (206, 170, 44), (66, 68, 74)]):
        pen.rectangle([k * 16, 0, k * 16 + 15, 31], fill=c)
        pen.rectangle([k * 16, 26, k * 16 + 15, 31], fill=tuple(int(v * 0.7) for v in c))
    return image


def drum(x, y, z, r, wide, axis, cell, face, n=8):
    """A cylinder of n sides from its middle, along the x (0) or y (1) axis, with both ends."""
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1] + np.pi / n
    p = np.stack([np.cos(a) * r, np.sin(a) * r], 1)
    ring = lambda t: np.stack([np.full(n, x + t), y + p[:, 1], z + p[:, 0]], 1) if axis == 0 else np.stack([x + p[:, 0], np.full(n, y + t), z + p[:, 1]], 1)
    low, high = ring(-wide / 2), ring(wide / 2)
    out = [patch([low[(k + 1) % n], low[k], high[k], high[(k + 1) % n]], cell, 0.3, 0.7) for k in range(n)]
    for q in (low, high[::-1]):
        out += [patch(q[[0, k, k + 1, k + 2 if k + 2 < n else 0]], face, 0.3, 0.6) for k in range(1, n - 1, 2)]
    return out


def racing_car(team, second=KIT_WHITE):
    """A single-seater on its stands, nose towards -z, of some 250 triangles."""
    out = loft([(-2.75, 0.2, 0.3, 0.1, 0.08), (-1.6, 0.22, 0.52, 0.17, 0.14), (-0.65, 0.2, 0.68, 0.33, 0.26), (-0.2, 0.16, 0.7, 0.72, 0.5), (0.9, 0.16, 0.68, 0.7, 0.42), (2.35, 0.24, 0.5, 0.16, 0.1)], team)
    out += loft([(-0.05, 0.68, 1.04, 0.16, 0.1), (0.25, 0.66, 1.08, 0.17, 0.09), (2.1, 0.45, 0.66, 0.05, 0.04)], second)
    out.append(patch([[-0.2, 0.72, -0.1], [0.2, 0.72, -0.1], [0.2, 0.7, -0.72], [-0.2, 0.7, -0.72]], KIT_CARBON))
    out += loft([(-0.75, 0.1, 0.15, 0.76, 0.76), (2.3, 0.1, 0.15, 0.76, 0.6)], KIT_CARBON)
    out += loft([(-2.9, 0.16, 0.2, 0.95, 0.95), (-2.45, 0.2, 0.26, 0.95, 0.95)], team) + loft([(2.25, 0.95, 1.0, 0.5, 0.5), (2.6, 1.02, 1.08, 0.5, 0.5)], team)
    for x in (-0.52, 0.5):
        out += loft([(2.1, 0.45, 1.1, 0.012, 0.012), (2.68, 0.5, 1.12, 0.012, 0.012)], second)
        for part in out[-5:]:
            part["vertices"][:, 0] += x
    for x in (-0.82, 0.82):
        for z, wide in ((-1.75, 0.3), (1.75, 0.38)):
            out += drum(x, 0.46, z, 0.36, wide, 0, KIT_TYRE, KIT_GREY, 10)
            out += drum(x + 0.02 * np.sign(x), 0.46, z, 0.2, wide, 0, KIT_GREY, KIT_CARBON, 6)
    return out


def garage_kit(team, car):
    """What fills one bay of a garage: a racing car under lamps, or tyres, cabinets and a desk."""
    if car:
        out = racing_car(team)
        for part in out:
            part["vertices"][:, 2] += 4.6
        for x in (-1.9, 1.9):
            out += loft([(2.4, 2.75, 2.85, 0.08, 0.08), (7.2, 2.75, 2.85, 0.08, 0.08)], KIT_WHITE)
            for part in out[-5:]:
                part["vertices"][:, 0] += x
        return out
    out = []
    for x, z in ((-2.4, 1.2), (-2.4, 2.0), (-1.6, 1.2), (2.4, 7.0), (2.4, 6.2)):
        out += drum(x, 0.68, z, 0.35, 1.3, 1, KIT_TYRE if z < 1.5 else team, KIT_GREY)
    for x, z, long_, high, cell in ((0.3, 5.6, 1.5, 1.05, team), (0.3, 6.8, 1.5, 1.05, KIT_GREY), (2.5, 2.4, 1.0, 1.5, team), (-2.5, 5.0, 1.1, 0.95, KIT_METAL)):
        part = loft([(z, 0.06, high, 0.42, 0.42), (z + long_ * 0.6, 0.06, high, 0.42, 0.42)], cell)
        for q in part:
            q["vertices"][:, 0] += x
        out += part
    return out


def club_floors(out, half, bay, bays, depth, y, rear, ends):
    """Two dark floors above the garages: window boxes of odd shapes stand out of the metal front, a glass balustrade and roof houses above."""
    out["PIT_PANEL"] = []

    def pane(corners, tile=6.0):
        q = np.array(corners, float)
        out["PIT_PANEL"].append(quads([q], [np.c_[(q[:, 0] + q[:, 2]) / tile, -q[:, 1] / tile]]))
    out["DARK_STEEL"].append(block([-half - 0.6, y - 0.1, -2.6], [half + 0.6, y + 0.35, depth + 0.4], bottom=True))
    a, b = y + 0.35, y + 4.6
    pane([[half, a, -0.5], [-half, a, -0.5], [-half, b, -1.5], [half, b, -1.5]])
    ends(a, b, -0.5, depth, "PIT_PANEL", 6)
    rear(a, b, depth)
    wide = 2 * bay
    for k in range(bays // 2):
        m, w, lean = -half + (k + 0.5) * wide, wide * 0.36, (0.7, -0.5)[k % 2]
        near = [[m + w, a + 0.35, -2.0], [m - w, a + 0.35, -2.0], [m - w - lean, b - 0.35, -3.3], [m + w - lean, b - 0.35, -3.3]]
        u = k * 0.37
        out["GLASS_CURTAIN"].append(quads([near], [[[u, 1], [u + w / 3, 1], [u + w / 3, 0.1], [u, 0.1]]]))
        far = [[p[0], p[1], -0.4 - 0.23 * (p[1] - a)] for p in near]
        for i in range(4):
            j = (i + 1) % 4
            pane([near[j], near[i], far[i], far[j]])
    out["DARK_STEEL"].append(block([-half - 0.6, b, -3.4], [half + 0.6, b + 0.35, depth + 0.4], bottom=True))
    c = top = b + 0.35
    out["GLASS_CURTAIN"].append(quads([[[half, c, -3.2], [-half, c, -3.2], [-half, c + 1.15, -3.2], [half, c + 1.15, -3.2]]], [[[0, .62], [half / 3, .62], [half / 3, .3], [0, .3]]]))
    out["STAND_STEEL"].append(block([-half, c + 1.15, -3.24], [half, c + 1.2, -3.16], bottom=True))
    for k, (x0, x1, high, front) in enumerate(((-0.98, -0.62, 3.4, 3.0), (-0.6, -0.3, 2.7, 4.5), (-0.28, 0.1, 4.6, 2.0), (0.12, 0.42, 2.7, 4.5), (0.44, 0.97, 3.4, 3.0))):
        x0, x1, tall = x0 * half, x1 * half, c + high
        w = (x1 - x0) / 6
        out["GLASS_CURTAIN" if k % 2 == 0 else "PIT_PANEL"].append(quads([[[x1, c, front], [x0, c, front], [x0, tall, front - 0.8], [x1, tall, front - 0.8]]], [[[0, 1], [w, 1], [w, 0], [0, 0]]]))
        pane([[x0, c, front], [x0, c, depth - 1], [x0, tall, depth - 1], [x0, tall, front - 0.8]])
        pane([[x1, c, depth - 1], [x1, c, front], [x1, tall, front - 0.8], [x1, tall, depth - 1]])
        pane([[x0, c, depth - 1], [x1, c, depth - 1], [x1, tall, depth - 1], [x0, tall, depth - 1]])
        out["STAND_ROOF"].append(block([x0 - 0.6, tall, front - 2.6], [x1 + 0.6, tall + 0.4, depth - 0.6], bottom=True))
        top = max(top, tall)
    # The rostrum hangs over the pit lane in the middle.
    out["STAND_FASCIA"].append(block([-9, a - 0.1, -5.2], [9, a + 0.25, -1.5], bottom=True))
    for x in np.linspace(-8.9, 8.9, 10):
        out["STAND_STEEL"].append(block([x - 0.03, a + 0.25, -5.15], [x + 0.03, a + 1.3, -5.09]))
    out["STAND_STEEL"].append(block([-9, a + 1.3, -5.17], [9, a + 1.36, -5.07], bottom=True))
    for x in np.arange(-half + 6, half, 28):
        out["STAND_STEEL"].append(beam([x, c, depth * 0.7], [x, c + 9.5, depth * 0.7], 0.1, sides=4))
    return out, top + 0.4


def panels(colour=(62, 65, 70), seed=67):
    """Dark metal panels of uneven width. The tile is 6 m."""
    image = Image.new("RGB", (512, 512), colour)
    pen, rng = ImageDraw.Draw(image), np.random.default_rng(seed)
    for row in range(4):
        x = 0
        while x < 512:
            w, t = int(rng.integers(70, 190)), rng.uniform(0.86, 1.14)
            pen.rectangle([x, row * 128, x + w, row * 128 + 127], fill=tuple(int(c * t) for c in colour), outline=tuple(int(c * 0.55) for c in colour), width=2)
            x += w
    return shade(image, seed, 0.03, (2, 20))


def pit_building(bays, bay, depth, floors, roof_reach=6.5, style="wing", lean=1.3, fins=True):
    """Garages open towards -z with the front at z = 0; club lounges, a terrace and a curved wing above. Centred in x."""
    out = {k: [] for k in ("STAND_CONCRETE", "GARAGE_ROOM", "GARAGE_SIGN", "GLASS_CURTAIN", "STAND_ROOF", "STAND_STEEL", "STAND_FASCIA", "STAND_CROWD", "DARK_STEEL", "STAND_BACK", "GARAGE_FLOOR", "TEAM_KIT")}
    half, door = bays * bay / 2, 3.5
    group = max(1, round(bays / 10))
    for i in range(bays):
        a, b = -half + i * bay, -half + (i + 1) * bay
        team = min(9, i // group)
        out["STAND_FASCIA"].append(block([a - 0.22, -1, -0.2], [a + 0.22, 4.5, 0.5]))
        c = team % 4 / 4
        out["GARAGE_ROOM"].append(quads([[[b, 0, 9], [a, 0, 9], [a, door, 9], [b, door, 9]]], [[[c, 1], [c + .25, 1], [c + .25, 0], [c, 0]]]))
        for x, turn in ((a + 0.02, 1), (b - 0.02, -1)):
            if (i % group == 0 and turn == 1) or (i % group == group - 1 and turn == -1):
                side = np.array([[x, 0, 9], [x, 0, 0], [x, door, 0], [x, door, 9]])
                uv = np.array([[c, 1], [c + .25, 1], [c + .25, 0], [c, 0]])
                out["GARAGE_ROOM"].append(quads([side if turn == 1 else side[::-1]], [uv if turn == 1 else uv[::-1]]))
        for part in garage_kit(team, i % group in (1, 2) if group > 2 else i % group == 0):
            part["vertices"][:, 0] += (a + b) / 2
            out["TEAM_KIT"].append(part)
        out["GARAGE_FLOOR"].append(quads([[[a, 0.03, 0], [a, 0.03, 9], [b, 0.03, 9], [b, 0.03, 0]]], [[[0, 0], [0, 2], [2, 2], [2, 0]]]))
        out["DARK_STEEL"].append(quads([[[a, door, 9], [a, door, 0], [b, door, 0], [b, door, 9]]], [[[0, 0], [0, 2], [bay / 4, 2], [bay / 4, 0]]]))
        u, v = team % 2 / 2, team // 2 / 5
        out["GARAGE_SIGN"].append(quads([[[b, door, -0.24], [a, door, -0.24], [a, door + 0.875, -0.24], [b, door + 0.875, -0.24]]], [[[u, v + .2], [u + .5, v + .2], [u + .5, v], [u, v]]]))
    out["STAND_FASCIA"].append(block([half - 0.22, -1, -0.2], [half + 0.22, 4.5, 0.5]))
    out["DARK_STEEL"].append(block([-half, door, -0.22], [half, door + 0.9, 0.4], bottom=True))
    rear = lambda y0, y1, z: out["STAND_BACK"].append(quads([[[-half, y0, z], [half, y0, z], [half, y1, z], [-half, y1, z]]], [[[0, (y1 - y0) / 8], [half / 4, (y1 - y0) / 8], [half / 4, 0], [0, 0]]]))
    ends = lambda y0, y1, p, q, name, tile: out[name].append(quads([[[-half, y0, p], [-half, y0, q], [-half, y1, q], [-half, y1, p]], [[half, y0, q], [half, y0, p], [half, y1, p], [half, y1, q]]],
                                                                  [[[0, 1], [(q - p) / tile, 1], [(q - p) / tile, 0], [0, 0]]] * 2))
    ends(-1, 4.5, 0, depth, "STAND_BACK", 8)
    y = 4.5
    if style == "boxes":
        return club_floors(out, half, bay, bays, depth, y, rear, ends)
    if style == "terraces":
        import alpine
        return alpine.terraces(out, half, bay, bays, depth)
    if style == "balconies":
        import valle
        return valle.balconies(out, half, bay, bays, depth)
    if style == "suites":
        import oasis
        return oasis.suites(out, half, bay, bays, depth)
    for f in range(floors):
        # The slab sticks out as a white band; the glass above leans forward on the first floor and stands back on the terrace.
        reach = -2.2 if f == 0 else -0.6
        out["STAND_FASCIA"].append(block([-half - 0.6, y - 0.1, reach], [half + 0.6, y + 0.55, depth + 0.4], bottom=True))
        low, high = (-0.4, -0.4 - lean) if f == 0 else (3.2, 3.2)
        front = [[half, y + 0.55, low], [-half, y + 0.55, low], [-half, y + 4.0, high], [half, y + 4.0, high]]
        out["GLASS_CURTAIN"].append(quads([front], [[[0, 1], [half / 3, 1], [half / 3, 0], [0, 0]]]))
        ends(y + 0.55, y + 4.0, low, depth, "GLASS_CURTAIN", 6)
        rear(y + 0.55, y + 4.0, depth)
        if f == 0:
            for x in np.arange(-half, half + 0.1, bay if fins else 4 * bay):
                fin = np.array([[x, y + 0.55, -0.4], [x, y + 4.0, -0.4 - lean], [x, y + 4.0, -1.0 - lean], [x, y + 0.55, -1.6]])
                out["STAND_FASCIA"].append(quads([fin, fin[::-1]], [np.c_[fin[:, 2] / 8, fin[:, 1] / 8], np.c_[fin[::-1, 2] / 8, fin[::-1, 1] / 8]]))
        else:
            for h in (0.95, 1.25, 1.55):
                out["STAND_STEEL"].append(block([-half, y + h, reach + 0.1], [half, y + h + 0.05, reach + 0.16], bottom=True))
            for x in np.arange(-half, half + 0.1, 3.5):
                out["STAND_STEEL"].append(block([x - 0.03, y + 0.5, reach + 0.1], [x + 0.03, y + 1.6, reach + 0.16]))
            for k, z in enumerate((0.6, 1.7)):          # guests on the terrace
                for a in np.arange(-half + 4 + k * 5, half - 8, 17):
                    w, v = 9.0, k / 4
                    out["STAND_CROWD"].append(quads([[[a + w, y + 0.5, z], [a, y + 0.5, z], [a, y + 1.75, z], [a + w, y + 1.75, z]]], [[[0, v + 0.2], [w / 16, v + 0.2], [w / 16, v + 0.004], [0, v + 0.004]]]))
        y += 4.0
    # The roof: a surface over the whole length, in the style of the place.
    e = half + 1.6
    t = np.linspace(0, 1, 7)
    fine = {"wing": 2, "flat": 2, "wave": 2 * bays, "fold": bays + 1, "tents": max(3 * bays, round(2 * e / 13.65) * 6) + 1}[style]
    x, z = np.linspace(-e, e, fine), -roof_reach + (depth + roof_reach + 1.2) * t
    r = y + 0.3 + 1.9 * np.sin((1 - t) * np.pi * 0.55)
    top = np.tile(r, (len(x), 1))
    if style == "flat":
        r = y + 0.35 + 1.5 * (1 - t)
        top = np.tile(r, (len(x), 1))
    elif style == "wave":
        top = top + 1.5 * np.sin(x / 26)[:, None] * (1 - 0.6 * t)[None]
    elif style == "fold":
        top = top + 1.3 * np.where(np.arange(len(x)) % 2, 1.0, -0.2)[:, None] * (1 - 0.5 * t)[None]
    elif style == "tents":
        gap = 2 * e / round(2 * e / 13.65)
        away = np.hypot((x[:, None] + e) % gap - gap / 2, z[None] - depth * 0.35)
        r = np.full(7, y + 0.6)
        top = y + 0.6 + 6.8 * np.exp(-away / 4.0) + 0.5 * np.cos((x + e) / gap * 2 * np.pi)[:, None]
    skin = "TENT" if style == "tents" else "STAND_ROOF"
    thick = 0.12 if style == "tents" else 0.45
    out.setdefault(skin, [])
    for off, up in ((0.0, False), (thick, True)):
        a, b = top[:-1] + off, top[1:] + off
        cells, uv = [], []
        for k in range(len(x) - 1):
            for n in range(6):
                c = [[x[k], a[k, n], z[n]], [x[k], a[k, n + 1], z[n + 1]], [x[k + 1], b[k, n + 1], z[n + 1]], [x[k + 1], b[k, n], z[n]]]
                w = [[x[k] / 4, z[n] / 4], [x[k] / 4, z[n + 1] / 4], [x[k + 1] / 4, z[n + 1] / 4], [x[k + 1] / 4, z[n] / 4]]
                cells.append(c if up else c[::-1])
                uv.append(w if up else w[::-1])
        out[skin].append(quads(cells, uv))
    rim = lambda a, b, ya, yb: quads([[[a[0], ya - 0.12, a[1]], [b[0], yb - 0.12, b[1]], [b[0], yb + thick + 0.1, b[1]], [a[0], ya + thick + 0.1, a[1]]]], [np.zeros((4, 2)) + 0.3])
    for k in range(len(x) - 1):
        out["STAND_FASCIA"].append(rim((x[k + 1], z[0] - 0.05), (x[k], z[0] - 0.05), top[k + 1, 0], top[k, 0]))
    for n in range(6):
        out["STAND_FASCIA"].append(rim((-e, z[n]), (-e, z[n + 1]), top[0, n], top[0, n + 1]))
        out["STAND_FASCIA"].append(rim((e, z[n + 1]), (e, z[n]), top[-1, n + 1], top[-1, n]))
    for x in np.arange(-half + bay, half - 1, bay * 2):
        out["STAND_STEEL"].append(beam([x, y - 4.0 * (floors - 1) + 0.5, -0.4], [x, r[1] - 0.1, z[1]], 0.26))
    return out, y + 2.4


def old_pits(long=24.0, deep=9.0, stairs=False):
    """A piece of an old pit building: shuttered garages, a balcony with a rail and white boxes for the guests above. Front at z = 0, open towards -z."""
    half, bay, out = long / 2, long / 4, {k: [] for k in ("STAND_CONCRETE", "STAND_STEEL", "WHEEL_CABIN", "STAND_FASCIA", "GLASS_CURTAIN", "DARK_STEEL", "STAND_ROOF", "STAND_BACK")}
    out["STAND_CONCRETE"] += [block([-half, -3, 0.5], [half, 3.5, deep]), block([-half - 0.1, 3.5, -1.8], [half + 0.1, 3.85, deep + 0.2], bottom=True)]
    for i in range(5):
        x = -half + i * bay
        out["STAND_FASCIA"].append(block([x - 0.3, -3, -0.1], [x + 0.3, 3.5, 0.6]))
        out["DARK_STEEL"].append(block([x - 0.05, 3.85, -1.7], [x + 0.05, 4.95, -1.6]))
        out["STAND_FASCIA"].append(block([x - 0.16, 3.85, 1.2], [x + 0.16, 6.9, 1.6]))
    for i in range(4):
        x = -half + i * bay
        out["STAND_STEEL" if i % 4 else "WHEEL_CABIN"].append(block([x + 0.5, 0, 0.3], [x + bay - 0.5, 3.0, 0.52]))
    out["WHEEL_CABIN"].append(block([-half, 3.05, 0.2], [half, 3.45, 0.55]))
    out["DARK_STEEL"] += [beam([-half, 4.95, -1.65], [half, 4.95, -1.65], 0.07), beam([-half, 4.4, -1.65], [half, 4.4, -1.65], 0.04)]
    out["GLASS_CURTAIN"].append(quads([[[-half, 4.5, 1.45], [-half, 6.5, 1.45], [half, 6.5, 1.45], [half, 4.5, 1.45]]], [[[long / 24, .5], [long / 24, 0], [0, 0], [0, .5]]]))
    out["STAND_FASCIA"] += [block([-half, 3.85, 1.4], [half, 4.5, deep]), block([-half, 6.5, 1.4], [half, 6.95, deep]), block([-half, 4.5, 1.6], [half, 6.5, deep])]
    out["STAND_ROOF"].append(block([-half - 0.1, 6.95, -1.2], [half + 0.1, 7.25, deep + 0.4], bottom=True))
    if stairs:
        out["STAND_CONCRETE"] += [block([half + 0.2 + k * 0.6, -3, 2], [half + 0.8 + k * 0.6, 3.6 - k * 0.36, 3.6]) for k in range(10)]
    return {k: v for k, v in out.items() if v}


def pump_jack(nod=0.18):
    """An oil pump of the desert: a nodding beam on a steel frame, with its engine and a low fence."""
    lift, away = np.sin(nod), np.cos(nod)
    head, tail = np.array([0, 5.6 + 4.2 * lift, -4.2 * away]), np.array([0, 5.6 - 3.0 * lift, 3.0 * away])
    out = {"STAND_CONCRETE": [block([-1.6, -1, -2.2], [1.6, 0.35, 5.2])], "DARK_STEEL": [], "SIGNAL_ORANGE": [], "STAND_STEEL": []}
    for x in (-1.0, 1.0):
        out["SIGNAL_ORANGE"] += [beam([x, 0.3, -1.5], [x * 0.25, 5.5, 0], 0.26), beam([x, 0.3, 1.5], [x * 0.25, 5.5, 0], 0.26)]
        out["DARK_STEEL"].append(beam([x * 0.7, 1.5, 3.4], tail + [x * 0.4, 0, 0], 0.16))
    out["SIGNAL_ORANGE"].append(beam(head, tail, 0.5))
    curve = [head + [0, 1.1 * np.cos(t) - 0.4, -0.9 * np.sin(t) - 0.2] for t in np.linspace(0.1, 2.6, 5)]
    out["SIGNAL_ORANGE"] += [beam(p, q, 0.42) for p, q in zip(curve[:-1], curve[1:])]
    out["DARK_STEEL"] += [beam([0, head[1] - 0.9, head[2] - 0.9], [0, 0.3, head[2] - 0.9], 0.07), block([-0.35, -0.5, head[2] - 1.25], [0.35, 1.2, head[2] - 0.55]), block([-1.25, 0.35, 2.6], [-0.75, 2.5, 4.4]), block([0.75, 0.35, 2.6], [1.25, 2.5, 4.4])]
    out["STAND_STEEL"].append(block([-0.6, 0.35, 2.9], [0.6, 1.8, 5.0]))
    ring = [(-5, -8), (5, -8), (5, 8), (-5, 8), (-5, -8)]
    for (x0, z0), (x1, z1) in zip(ring[:-1], ring[1:]):
        out["DARK_STEEL"] += [beam([x0, h, z0], [x1, h, z1], 0.05) for h in (0.6, 1.2)] + [beam([x0, -0.5, z0], [x0, 1.3, z0], 0.09)]
    return out


def pipeline(long=60.0, pipes=2):
    """Pipes on low trestles."""
    out = {"STAND_STEEL": [], "DARK_STEEL": []}
    for k in range(pipes):
        out["STAND_STEEL"].append(beam([-long / 2, 1.1, k * 0.8], [long / 2, 1.1, k * 0.8], 0.42, sides=6))
    for x in np.arange(-long / 2 + 2, long / 2, 7.5):
        out["DARK_STEEL"] += [beam([x, -1.5, -0.35], [x, 1.0, -0.35], 0.16), beam([x, -1.5, pipes * 0.8 - 0.4], [x, 1.0, pipes * 0.8 - 0.4], 0.16), beam([x, 0.85, -0.5], [x, 0.85, pipes * 0.8 - 0.2], 0.14)]
    return out


def control_tower(floors=6, wide=13.0, deep=13.0):
    """Race control at the end of the pits: a glass shaft with white bands and a wider top floor."""
    out = {"GLASS_CURTAIN": [], "STAND_FASCIA": [], "STAND_ROOF": [], "TRUSS": [], "DARK_STEEL": []}
    for f in range(floors):
        grow = 1.5 if f == floors - 1 else 0.0
        a, b, y = wide / 2 + grow, deep / 2 + grow, f * 4.0
        c = 2.2
        ring = np.array([[-a + c, -b], [a - c, -b], [a, -b + c], [a, b - c], [a - c, b], [-a + c, b], [-a, b - c], [-a, -b + c]])
        for i in range(8):
            p, q = ring[i], ring[(i + 1) % 8]
            long = np.hypot(*(q - p)) / 6
            for name, y0, y1, out_by, uv in (("GLASS_CURTAIN", y + 0.6, y + 4.0, 0, [[long, 1], [0, 1], [0, 0], [long, 0]]), ("STAND_FASCIA", y - 0.1, y + 0.65, 0.25, [[long, .3], [0, .3], [0, .2], [long, .2]])):
                k = 1 + out_by / a
                out[name].append(quads([[[p[0] * k, y0, p[1] * k], [p[0] * k, y1, p[1] * k], [q[0] * k, y1, q[1] * k], [q[0] * k, y0, q[1] * k]]], [[uv[0], uv[3], uv[2], uv[1]]]))
    y = floors * 4.0
    out["STAND_ROOF"].append(block([-wide / 2 - 2, y, -deep / 2 - 2], [wide / 2 + 2, y + 0.6, deep / 2 + 2], bottom=True))
    out["TRUSS"].append(truss([0, y, 0], [0, y + 9, 0], 0.9))
    out["DARK_STEEL"].append(block([-1.4, y + 6, -0.5], [1.4, y + 7.2, 0.5], bottom=True))
    return out


def perch(colour):
    """A team's stand at the pit wall: a canopy, a row of screens and stools. The lane lies towards +z."""
    out = {"DARK_STEEL": [block([-3.0, 2.75, -0.5], [3.0, 2.95, 1.5], bottom=True), block([-2.9, 0, -0.3], [2.9, 1.05, 0.25])], "STAND_FASCIA": [block([-3.0, 2.95, -0.55], [3.0, 3.3, 1.55])], "GARAGE_SIGN": [], "LED_PANEL": []}
    for x in (-2.8, 2.8):
        out["DARK_STEEL"].append(block([x - 0.06, 0, -0.2], [x + 0.06, 2.8, -0.08]))
    out["LED_PANEL"].append(quads([[[-2.6, 1.55, 0.02], [2.6, 1.55, 0.02], [2.6, 2.35, -0.1], [-2.6, 2.35, -0.1]]], [[[0, 1], [6, 1], [6, 0], [0, 0]]]))
    u, v = colour % 2 / 2, colour // 2 / 5
    for z, turn in ((1.56, False), (-0.56, True)):
        q = np.array([[-3.0, 2.95, z], [3.0, 2.95, z], [3.0, 3.6, z], [-3.0, 3.6, z]])
        uv = np.array([[u, v + .2], [u + .5, v + .2], [u + .5, v], [u, v]])
        out["GARAGE_SIGN"].append(quads([q if not turn else q[[1, 0, 3, 2]]], [uv]))
    for x in (-2.1, -0.7, 0.7, 2.1):
        out["DARK_STEEL"].append(block([x - 0.22, 0, 0.85], [x + 0.22, 0.75, 1.25]))
    return out
