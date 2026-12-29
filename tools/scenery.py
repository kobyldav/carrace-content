"""Parts drawn for the real circuits: stands, buildings, bridges, fences and their textures."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def grain(size, seed, *scales):
    rng = np.random.default_rng(seed)
    noise = sum(gaussian_filter(rng.standard_normal(size), s, mode="wrap") * s for s in scales)
    return noise / noise.std()


def shade(image, seed, amount=0.05, scales=(0.8, 6, 30)):
    """Dirt, so that a flat colour does not look like plastic."""
    pixels = np.asarray(image, float).copy()
    pixels[..., :3] *= 1 + amount * grain(pixels.shape[:2], seed, *scales)[..., None]
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)), image.mode)


def crowd(seats, seed=5, filled=0.45):
    """Four rows of seats with people in some of them; the rows differ, each tiles sideways over 16 m."""
    def draw():
        rng = np.random.default_rng(seed)
        image = Image.new("RGBA", (1024, 256), (0, 0, 0, 0))
        pen = ImageDraw.Draw(image)
        for row in range(4):
            top = row * 64
            for i in range(32):
                x = i * 32
                seat = np.array(seats[(i // 8 + row) % len(seats)]) * rng.uniform(0.86, 1.05)
                pen.rounded_rectangle([x + 3, top + 30, x + 28, top + 63], 4, fill=(*seat.astype(int), 255))
                pen.line([x + 5, top + 47, x + 27, top + 47], fill=(*(seat * 0.6).astype(int), 255), width=3)
                if rng.random() < filled:
                    shirt = [(226, 226, 222), (190, 40, 40), (40, 60, 120), (235, 130, 40), (40, 40, 44), (120, 150, 175), (230, 200, 70), (70, 110, 70)][rng.integers(8)]
                    skin = [(226, 180, 150), (205, 155, 120), (150, 105, 78)][rng.integers(3)]
                    lift = int(rng.integers(-5, 4))
                    pen.rounded_rectangle([x + 5, top + 22 + lift, x + 26, top + 63], 6, fill=(*shirt, 255))
                    pen.line([x + 7, top + 30 + lift, x + 8, top + 60], fill=tuple(int(c * 0.75) for c in shirt) + (255,), width=4)
                    pen.ellipse([x + 9, top + 5 + lift, x + 22, top + 21 + lift], fill=(*skin, 255))
                    hair = [(50, 36, 26), (190, 30, 34), (24, 24, 26), (240, 240, 236), (120, 84, 46)][rng.integers(5)]
                    pen.pieslice([x + 8, top + 3 + lift, x + 23, top + 19 + lift], 180, 360, fill=(*hair, 255))
        return image
    return draw


def concrete(colour=(150, 148, 143), seed=9):
    return lambda: shade(Image.new("RGB", (256, 256), colour), seed, 0.06)


def asphalt(colour, seed=17):
    """Smooth racing asphalt: fine grain, paving seams along the road, faint patches. u runs along the road for 32 m, v across it."""
    def draw():
        fine = grain((1024, 1024), seed, 0.6)
        patch = grain((1024, 1024), seed + 1, 60)
        lanes = grain((1024, 1024), seed + 2, 9)
        lanes = gaussian_filter(lanes, (0, 60), mode="wrap")
        lanes /= lanes.std()
        tone = 1 + 0.085 * fine + 0.03 * patch + 0.035 * lanes
        for seam in (341, 682):
            tone[seam - 1:seam + 2] *= 0.82
        rng = np.random.default_rng(seed)
        for _ in range(3):
            x = rng.integers(0, 1000)
            tone[:, x:x + 3] *= 0.9
        return Image.fromarray(np.uint8(np.clip(np.array(colour) * tone[..., None], 0, 255)))
    return draw


def cladding(colour, seed=3):
    """Ribbed sheet metal; one tile is 4 m."""
    def draw():
        x = np.arange(256)
        rib = 1 - 0.16 * (x % 32 < 4) + 0.06 * (x % 32 == 5)
        pixels = np.array(colour)[None, None] * rib[None, :, None] * np.ones((256, 1, 1))
        return shade(Image.fromarray(np.uint8(np.clip(pixels, 0, 255))), seed, 0.03)
    return draw


def house_wall(colour, seed=4, shutters=(96, 66, 44)):
    """Two window bays by one storey, 6 x 3 m."""
    def draw():
        image = Image.new("RGB", (512, 256), colour)
        pen = ImageDraw.Draw(image)
        for x in (78, 334):
            pen.rectangle([x - 8, 58, x + 108, 178], fill=(236, 234, 228))
            pen.rectangle([x, 66, x + 100, 170], fill=(52, 62, 72))
            pen.polygon([(x, 170), (x + 60, 66), (x + 90, 66), (x + 30, 170)], fill=(84, 98, 110))
            pen.line([x + 50, 66, x + 50, 170], fill=(236, 234, 228), width=6)
            for s in (x - 46, x + 110):
                pen.rectangle([s, 58, s + 36, 178], fill=shutters)
                for y in range(64, 178, 8):
                    pen.line([s + 3, y, s + 33, y], fill=tuple(int(c * 0.7) for c in shutters))
            pen.rectangle([x - 10, 178, x + 110, 186], fill=(170, 166, 158))
        return shade(image, seed, 0.035)
    return draw


def modern_wall(colour, seed=4, glass=(44, 58, 70)):
    """Rendered wall with a ribbon of windows and a sun blade, 6 x 3 m."""
    def draw():
        rng = np.random.default_rng(seed)
        image = Image.new("RGB", (512, 256), colour)
        pen = ImageDraw.Draw(image)
        for i in range(4):
            tone = rng.uniform(0.75, 1.35)
            pen.rectangle([i * 128 + 3, 70, i * 128 + 124, 186], fill=tuple(int(c * tone) for c in glass))
            pen.polygon([(i * 128 + 3, 186), (i * 128 + 50, 70), (i * 128 + 84, 70), (i * 128 + 36, 186)], fill=tuple(int(c * tone * 1.25) for c in glass))
        pen.rectangle([0, 52, 511, 66], fill=tuple(min(255, int(c * 1.12)) for c in colour))
        pen.rectangle([0, 66, 511, 72], fill=tuple(int(c * 0.5) for c in colour))
        pen.rectangle([0, 188, 511, 194], fill=tuple(int(c * 0.75) for c in colour))
        for x in (0, 256):
            pen.rectangle([x, 60, x + 14, 192], fill=tuple(int(c * 0.9) for c in colour))
        return shade(image, seed, 0.03)
    return draw


def hall_wall(colour, band, seed=5):
    """The whole height of a hall, 24 m wide: plinth, ribbed panels, a coloured band, roof lights and two doors."""
    def draw():
        image = Image.new("RGB", (1024, 256), colour)
        pen = ImageDraw.Draw(image)
        for x in range(0, 1024, 16):
            pen.line([x, 0, x, 255], fill=tuple(int(c * 0.9) for c in colour), width=3)
        for x in range(0, 1024, 256):
            pen.line([x, 0, x, 255], fill=tuple(int(c * 0.7) for c in colour), width=5)
        pen.rectangle([0, 0, 1023, 26], fill=band)
        pen.rectangle([0, 226, 1023, 255], fill=(104, 104, 102))
        for i in range(8):
            pen.rectangle([i * 128 + 10, 48, i * 128 + 116, 84], fill=(48, 62, 74))
            pen.line([i * 128 + 63, 48, i * 128 + 63, 84], fill=colour, width=4)
        for x in (300, 520, 960):          # downpipes, a vent, lamps over the doors
            pen.rectangle([x, 26, x + 6, 226], fill=tuple(int(c * 0.62) for c in colour))
        for x in (330, 420):
            pen.rectangle([x, 150, x + 66, 196], fill=tuple(int(c * 0.55) for c in colour))
            for y in range(154, 196, 7):
                pen.line([x + 3, y, x + 63, y], fill=tuple(int(c * 0.8) for c in colour), width=3)
        pen.rectangle([0, 100, 1023, 106], fill=tuple(int(c * 0.8) for c in band))
        pen.rectangle([870, 160, 940, 222], fill=(58, 60, 64))
        for x in (170, 640, 818):
            pen.rectangle([x - 8, 114, x + 8, 121], fill=(236, 232, 214))
        for x, w, c in ((90, 170, (92, 98, 106)), (560, 170, band), (800, 44, (70, 76, 84))):
            pen.rectangle([x, 128, x + w, 250], fill=c)
            for y in range(134, 250, 12):
                pen.line([x, y, x + w, y], fill=tuple(int(v * 0.82) for v in c), width=2)
        return shade(image, seed, 0.04, (2, 30))
    return draw


def glazing(frame=(205, 208, 212), glass=(46, 62, 78), seed=6):
    """A glass front, one tile is 6 m wide and one storey of 3.5 m."""
    def draw():
        rng = np.random.default_rng(seed)
        image = Image.new("RGB", (512, 256), frame)
        pen = ImageDraw.Draw(image)
        for i in range(4):
            tone = rng.uniform(0.85, 1.25)
            pen.rectangle([i * 128 + 5, 34, i * 128 + 122, 226], fill=tuple(int(c * tone) for c in glass))
            pen.polygon([(i * 128 + 5, 226), (i * 128 + 60, 34), (i * 128 + 100, 34), (i * 128 + 40, 226)], fill=tuple(int(c * tone * 1.3) for c in glass))
            pen.line([i * 128 + 5, 170, i * 128 + 122, 170], fill=frame, width=4)
        return shade(image, seed, 0.02)
    return draw


def tiles(colour, seed=8):
    """Roof tiles, one repeat is 4 m."""
    def draw():
        y, x = np.mgrid[:256, :256]
        row = y // 16
        wave = 0.8 + 0.2 * np.cos((x + row % 2 * 8) / 16 * 2 * np.pi) - 0.28 * (y % 16 > 13)
        blotch = 1 + 0.1 * np.random.default_rng(seed).standard_normal((16, 16))[row, (x + row % 2 * 8) // 16 % 16]
        return shade(Image.fromarray(np.uint8(np.clip(np.array(colour) * (wave * blotch)[..., None], 0, 255))), seed, 0.04)
    return draw


def garage_front(seed=12):
    """Inside of a pit garage: back wall with tool cabinets, screens and lights; one bay."""
    def draw():
        image = Image.new("RGB", (512, 256), (206, 208, 210))
        pen = ImageDraw.Draw(image)
        for y in (20, 34):
            pen.rectangle([20, y, 490, y + 5], fill=(252, 252, 246))
        pen.rectangle([0, 60, 512, 66], fill=(60, 66, 78))
        for i in range(6):
            x = 18 + i * 82
            pen.rectangle([x, 158, x + 70, 244], fill=(62, 68, 80))
            for y in range(168, 240, 16):
                pen.line([x + 6, y, x + 64, y], fill=(120, 126, 136), width=2)
            if i % 2:
                pen.rectangle([x + 4, 92, x + 66, 136], fill=(24, 30, 38))
                pen.rectangle([x + 8, 96, x + 62, 132], fill=(50, 90, 130))
            else:
                for k in range(3):
                    pen.ellipse([x + 4 + k * 22, 112, x + 24 + k * 22, 134], fill=(28, 28, 30))
        pen.rectangle([0, 244, 512, 256], fill=(112, 114, 118))
        return shade(image, seed, 0.03)
    return draw


def numbers(count, colour=(30, 34, 42), ink=(240, 240, 240)):
    """Garage numbers side by side, 8 x 4."""
    def draw():
        image = Image.new("RGB", (1024, 256), colour)
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(46)
        for i in range(32):
            pen.text((i % 8 * 128 + 64, i // 8 * 64 + 32), str(i + 1), fill=ink, font=font, anchor="mm")
        return image
    return draw


def mesh_fence():
    """Debris fence: wire on posts every 4 m. Drawn blended, so it does not shimmer far away."""
    image = np.zeros((256, 256, 4), np.uint8)
    y, x = np.mgrid[:256, :256]
    image[..., :3] = 150, 154, 158
    image[..., 3] = 14
    image[((x + y) % 16 < 2) | ((x - y) % 16 < 2), 3] = 100
    image[y % 64 < 3, 3] = 150
    image[(x < 9), :] = 128, 132, 136, 255
    return Image.fromarray(image)


def canopy(colour=(46, 66, 36), seed=21):
    """A wood seen from above and from the side; one tile is 48 m."""
    def draw():
        a = grain((1024, 1024), seed, 13)
        b = grain((1024, 1024), seed + 1, 1.3, 4)
        c = grain((1024, 1024), seed + 2, 70)
        tone = np.clip(0.86 + 0.17 * a + 0.22 * b, 0.3, 1.9)
        pixels = np.array(colour)[None, None] * tone[..., None] * (1 + 0.1 * c[..., None] * [1.4, 0.6, 0.4])
        return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    return draw


def neutral_banner(wide, high, title="APEX VERITY", tone=None):
    """What a slot shows while nobody has bought it; tone: its own colour instead of white."""
    image = Image.new("RGB", (wide, high), tone or (238, 239, 241))
    pen = ImageDraw.Draw(image)
    band = high // 3 if wide > high else wide // 4
    for i in range(3):
        x = int(wide * 0.05) + i * band // 2
        pen.polygon([(x, high), (x + band // 4, high), (x + band // 4 + high // 3, 0), (x + high // 3, 0)], fill=[(24, 66, 120), (70, 120, 176), (160, 186, 212)][i] if not tone else tuple(int(c + (255 - c) * (0.75, 0.45, 0.2)[i]) for c in tone))
    font = ImageFont.load_default(int(min(high * 0.46, wide / 8.5)))
    pen.text((wide * (0.56 if wide > high else 0.5), high / 2), title, fill=(246, 246, 244) if tone else (28, 40, 58), font=font, anchor="mm")
    if not tone:
        pen.rectangle([0, 0, wide - 1, high - 1], outline=(180, 184, 190), width=max(2, high // 40))
    return image


# --- shapes ---

def quads(corners, uv):
    """Separate quads: corners (n, 4, 3) in order around each, uv (n, 4, 2)."""
    corners, uv = np.asarray(corners, float).reshape(-1, 4, 3), np.asarray(uv, float).reshape(-1, 4, 2)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    first = np.arange(len(corners))[:, None] * 4
    faces = np.concatenate([first + [0, 1, 2], first + [0, 2, 3]])
    return {"vertices": np.concatenate([corners, np.repeat(normal[:, None], 4, 1), uv], 2).reshape(-1, 8), "faces": faces}


def block(low, high, tile=4.0, bottom=False):
    """A box with textures measured in metres."""
    (a, b, c), (d, e, f) = low, high
    sides = [([a, b, f], [d, b, f], [d, e, f], [a, e, f], d - a, e - b), ([d, b, c], [a, b, c], [a, e, c], [d, e, c], d - a, e - b),
             ([a, b, c], [a, b, f], [a, e, f], [a, e, c], f - c, e - b), ([d, b, f], [d, b, c], [d, e, c], [d, e, f], f - c, e - b),
             ([a, e, f], [d, e, f], [d, e, c], [a, e, c], d - a, f - c)]
    if bottom:
        sides.append(([a, b, c], [d, b, c], [d, b, f], [a, b, f], d - a, f - c))
    return quads([s[:4] for s in sides], [[[0, s[5] / tile], [s[4] / tile, s[5] / tile], [s[4] / tile, 0], [0, 0]] for s in sides])


def stand(length, depth, roof, first=1.4, pitch=0.85, rise=0.42):
    """A grandstand along x that looks towards +z, front edge at z = 0. Returns parts by material."""
    rows = max(3, int((depth - 2.5) / pitch))
    out = {"STAND_CROWD": [], "STAND_CONCRETE": [], "STAND_ROOF": [], "STAND_STEEL": []}
    half = length / 2
    steps, people, su, pu = [], [], [], []
    aisles = np.linspace(-half, half, max(2, round(length / 24)) + 1)
    for r in range(rows):
        y, z = first + r * rise, -1.6 - r * pitch
        steps.append([[-half, y - rise, z], [half, y - rise, z], [half, y, z], [-half, y, z]])
        steps.append([[-half, y, z], [half, y, z], [half, y, z - pitch], [-half, y, z - pitch]])
        su += [[[0, 0.1], [length / 4, 0.1], [length / 4, 0], [0, 0]], [[0, 0.25], [length / 4, 0.25], [length / 4, 0], [0, 0]]]
        v = (r * 7 % 4) / 4
        shift = r * 0.37 % 1
        for a, b in zip(aisles[:-1] + 0.6, aisles[1:] - 0.6):
            people.append([[a, y, z - 0.35], [b, y, z - 0.35], [b, y + 1.0, z - 0.45], [a, y + 1.0, z - 0.45]])
            pu.append([[a / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.248], [b / 16 + shift, v + 0.004], [a / 16 + shift, v + 0.004]])
    top, back = first + rows * rise, -1.6 - rows * pitch
    out["STAND_CONCRETE"].append(quads(steps, su))
    out["STAND_CROWD"].append(quads(people, pu))
    out["STAND_CONCRETE"].append(block([-half, -3, -1.6], [half, first - rise, -1.2]))
    out["STAND_CONCRETE"].append(block([-half, first - 0.4, -0.45], [half, first + 0.75, -0.3]))
    out["STAND_CONCRETE"].append(quads([[[-half, first - 0.4, -0.3], [half, first - 0.4, -0.3], [half, first - 0.4, -1.6], [-half, first - 0.4, -1.6]]], [[[0, 1], [length / 4, 1], [length / 4, 0], [0, 0]]]))
    out["STAND_STEEL"].append(block([-half, -3, back - 0.3], [half, top + 1.1, back]))
    for x in (-half, half):
        side = np.array([[x, -3, -1.2], [x, first, -1.2], [x, top + 1.1, back], [x, -3, back]])
        for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
            out["STAND_STEEL"].append(quads([side[order]], [np.c_[side[order][:, 2] / 4, side[order][:, 1] / 4]]))
    if roof:
        low, reach = top + 5.2, min(depth * 0.95, 26)
        front = back + reach
        for y, flip in ((low, True), (low + 0.5, False)):
            sheet = np.array([[-half - 1, y + 1.2, front], [half + 1, y + 1.2, front], [half + 1, y, back - 1.5], [-half - 1, y, back - 1.5]])
            uv = np.array([[0, reach / 4], [length / 4, reach / 4], [length / 4, 0], [0, 0]])
            out["STAND_ROOF"].append(quads([sheet[::-1] if flip else sheet], [uv[::-1] if flip else uv]))
        out["STAND_ROOF"].append(quads([[[-half - 1, low + 1.2, front], [half + 1, low + 1.2, front], [half + 1, low + 1.7, front], [-half - 1, low + 1.7, front]]], [[[0, .2], [length / 4, .2], [length / 4, 0], [0, 0]]]))
        for x in np.linspace(-half + 0.5, half - 0.5, max(2, round(length / 12)) + 1):
            out["STAND_STEEL"].append(block([x - 0.2, -2, back - 1.0], [x + 0.2, low + 0.1, back - 0.6]))
            beam = np.array([[x, low - 0.9, back - 0.8], [x, low + 0.9, front - 1], [x, low + 1.15, front - 1], [x, low + 0.05, back - 0.8]])
            out["STAND_STEEL"].append(quads([beam, beam[::-1]], [np.c_[beam[:, 2] / 4, beam[:, 1] / 4], np.c_[beam[::-1, 2] / 4, beam[::-1, 1] / 4]]))
    return out


def pit_building(bays, bay, depth, floors, roof_reach=5.0):
    """Garages open towards -z with the front at z = 0, terraces and glass above. Centred in x."""
    out = {k: [] for k in ("STAND_CONCRETE", "GARAGE_INSIDE", "GLASS_FRONT", "STAND_ROOF", "STAND_STEEL", "GARAGE_NUMBERS")}
    half, door = bays * bay / 2, 3.5
    for i in range(bays):
        a = -half + i * bay
        b = a + bay
        out["STAND_CONCRETE"].append(block([a - 0.25, -1, -0.15], [a + 0.25, 4.3, 8], bottom=False))
        inside = [[[b, 0, 8], [a, 0, 8], [a, door, 8], [b, door, 8]]]
        out["GARAGE_INSIDE"].append(quads(inside, [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
        out["STAND_CONCRETE"].append(quads([[[a, 0.03, 0], [a, 0.03, 8], [b, 0.03, 8], [b, 0.03, 0]], [[a, door, 8], [a, door, 0], [b, door, 0], [b, door, 8]]],
                                           [[[0, 0], [0, 2], [bay / 4, 2], [bay / 4, 0]]] * 2))
        n = i % 32
        u, v = n % 8 / 8, n // 8 / 4
        mid = (a + b) / 2
        out["GARAGE_NUMBERS"].append(quads([[[mid + 0.8, door + 0.05, -0.17], [mid - 0.8, door + 0.05, -0.17], [mid - 0.8, door + 0.75, -0.17], [mid + 0.8, door + 0.75, -0.17]]],
                                           [[[u, v + 0.25], [u + 0.125, v + 0.25], [u + 0.125, v], [u, v]]]))
    out["STAND_CONCRETE"].append(block([half - 0.25, -1, -0.15], [half + 0.25, 4.3, 8]))
    out["STAND_ROOF"].append(block([-half, door, -0.12], [half, door + 0.8, 0.3], bottom=True))
    out["STAND_STEEL"].append(block([-half, -2, 8.02], [half, 4.3, depth]))
    y = 4.3
    for f in range(floors):
        back = 2.6 if f == 0 else 1.2
        out["STAND_CONCRETE"].append(block([-half, y - 0.05, -1.4 if f else -0.6], [half, y + 0.25, depth], bottom=True))
        front = [[half, y + 0.25, back], [-half, y + 0.25, back], [-half, y + 3.75, back], [half, y + 3.75, back]]
        rear = [[-half, y + 0.25, depth - 0.5], [half, y + 0.25, depth - 0.5], [half, y + 3.75, depth - 0.5], [-half, y + 3.75, depth - 0.5]]
        ends = [[[x, y + 0.25, p], [x, y + 0.25, q], [x, y + 3.75, q], [x, y + 3.75, p]] for x, p, q in ((-half, back, depth - 0.5), (half, depth - 0.5, back))]
        size = lambda w: [[0, 1], [w / 6, 1], [w / 6, 0], [0, 0]]
        out["GLASS_FRONT"].append(quads([front, rear, *ends], [size(2 * half), size(2 * half), size(depth), size(depth)]))
        rail = -1.35 if f else -0.55
        out["STAND_STEEL"].append(block([-half, y + 1.2, rail], [half, y + 1.28, rail + 0.06]))
        for x in np.arange(-half, half + 0.1, 3.0):
            out["STAND_STEEL"].append(block([x - 0.03, y + 0.2, rail], [x + 0.03, y + 1.2, rail + 0.06]))
        y += 3.8
    out["STAND_ROOF"].append(block([-half - 1.5, y, -roof_reach], [half + 1.5, y + 0.55, depth + 1.0], bottom=True))
    for x in np.arange(-half + bay, half - 1, bay * 2):
        out["STAND_STEEL"].append(block([x - 0.12, y - 3.8 * floors, -1.2], [x + 0.12, y, -0.96]))
    return out, y + 0.55


def gantry(span, clear=6.2, high=2.6, deep=2.2):
    """A bridge across the road along z, from -span/2 to span/2; both long faces are free for banners."""
    out = {"STAND_STEEL": [], "STAND_CONCRETE": []}
    half = span / 2
    out["STAND_STEEL"].append(block([-deep / 2, clear, -half - 1], [deep / 2, clear + high, half + 1], bottom=True))
    for z in (-half - 0.6, half + 0.6):
        for x in (-deep / 2 + 0.25, deep / 2 - 0.25):
            out["STAND_CONCRETE"].append(block([x - 0.25, -3, z - 0.35], [x + 0.25, clear, z + 0.35]))
    return out


def moved(part, x, y, z, yaw=0.0, grade=0.0):
    """Turn a part about y, move it, and shear it so that it follows a slope along its own x."""
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    v = part["vertices"].copy()
    v[:, 1] += v[:, 0] * grade
    v[:, :3] = v[:, :3] @ turn.T + [x, y, z]
    v[:, 3:6] = v[:, 3:6] @ turn.T
    return {"vertices": v, "faces": part["faces"]}


def house(ring, y, high, roof, storey=3.0):
    """Walls round a footprint and a flat or pitched roof. Returns (walls, roof) parts."""
    ring = np.asarray(ring, float)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    if area > 0:
        ring = ring[::-1]
    a, b = ring, np.roll(ring, -1, 0)
    size = np.hypot(*(b - a).T)
    low, top = y - 1.5, y + high
    lift = lambda p, h: np.c_[p[:, 0], np.full(len(p), h), p[:, 1]]
    wall = np.stack([lift(a, low), lift(b, low), lift(b, top), lift(a, top)], 1)
    wide = np.maximum(1, np.round(size / 6))
    tall = np.full(len(a), high / storey)
    uv = np.stack([np.c_[0 * wide, tall + 1.5 / storey], np.c_[wide, tall + 1.5 / storey], np.c_[wide, 0 * tall], np.c_[0 * wide, 0 * tall]], 1)
    walls = [quads(wall, uv)]
    if roof == "flat":
        return walls, None
    # Pitched: four corners a, b, c, d with the ridge along the longer side.
    if size[0] < size[1]:
        ring = np.roll(ring, -1, 0)
        size = np.roll(size, -1)
    a, b, c, d = ring
    along, across = (b - a) / size[0], (d - a) / size[1]
    peak = top + size[1] * 0.36
    at = lambda p, h: [p[0], h, p[1]]
    over, eave = 0.9, 0.9 * 0.72
    p, q = (a + d) / 2 - along * over, (b + c) / 2 + along * over
    a2, b2, c2, d2 = a - along * over - across * over, b + along * over - across * over, c + along * over + across * over, d - along * over + across * over
    slope = np.hypot(size[1] / 2 + over, peak - top + eave)
    u, v = (size[0] + 2 * over) / 4, slope / 4
    faces = [[at(a2, top - eave), at(b2, top - eave), at(q, peak), at(p, peak)], [at(c2, top - eave), at(d2, top - eave), at(p, peak), at(q, peak)]]
    faces += [f[::-1] for f in faces]
    uvs = [[[0, v], [u, v], [u, 0], [0, 0]]] * 2 + [[[0, 0], [u, 0], [u, v], [0, v]]] * 2
    m, n = (a + d) / 2, (b + c) / 2
    gable = [[at(d, top), at(a, top), at(m, peak - 0.1), at(m, peak - 0.1)], [at(b, top), at(c, top), at(n, peak - 0.1), at(n, peak - 0.1)]]
    walls.append(quads(gable, [[[0, 0.18], [0.12, 0.18], [0.06, 0], [0.06, 0]]] * 2))
    return walls, quads(faces, uvs)


def arch(reach=26.0, high=19.0, thick=1.1, turns=28):
    """A steel arch as a landmark: a square tube bent into a half ellipse along x."""
    out = []
    t = np.linspace(0, np.pi, turns + 1)
    middle = np.c_[-np.cos(t) * reach / 2, np.sin(t) * high]
    normal = np.c_[-np.cos(t) / (reach / 2), np.sin(t) / high]
    normal /= np.hypot(*normal.T)[:, None]
    slim = thick * (1.25 - 0.55 * np.sin(t))[:, None]
    outer, inner = middle + normal * slim, middle - normal * slim
    at = lambda p, z: np.array([p[0], p[1], z])
    for i in range(turns):
        a, b, c, d = outer[i], outer[i + 1], inner[i + 1], inner[i]
        w = thick
        for q in ([at(a, w), at(b, w), at(b, -w), at(a, -w)], [at(d, -w), at(c, -w), at(c, w), at(d, w)],
                  [at(d, w), at(c, w), at(b, w), at(a, w)], [at(a, -w), at(b, -w), at(c, -w), at(d, -w)]):
            out.append(quads([q], [[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]]))
    return out


def palm(rng, high=8.0, scale=1.0, leaves_=13, parts=3):
    """A date palm: a slightly bent trunk and a crown of hanging leaves."""
    out = {"PALM_TRUNK": [], "PALM_LEAF": []}
    lean, turn = rng.uniform(0.2, 0.9), rng.uniform(0, 2 * np.pi)
    t = np.linspace(0, 1, 4)
    middle = np.c_[np.cos(turn) * lean * t ** 2, t * high, np.sin(turn) * lean * t ** 2]
    round_ = np.linspace(0, 2 * np.pi, 6)[::-1]
    wide = np.interp(t, [0, 0.15, 1], [0.32, 0.22, 0.17])
    ring = middle[:, None] + np.stack([np.cos(round_)[None] * wide[:, None], np.zeros((4, 6)), np.sin(round_)[None] * wide[:, None]], -1)
    trunk = [[ring[i, k], ring[i, k + 1], ring[i + 1, k + 1], ring[i + 1, k]] for i in range(3) for k in range(5)]
    out["PALM_TRUNK"].append(quads(trunk, [[[k / 5, i + 1], [k / 5 + 0.2, i + 1], [k / 5 + 0.2, i], [k / 5, i]] for i in range(3) for k in range(5)]))
    top = middle[-1]
    leaves, uv = [], []
    for k in range(leaves_):
        way = k * 2.399 + rng.uniform(-0.2, 0.2)
        start = rng.uniform(0.15, 1.15)
        reach = rng.uniform(2.6, 3.3)
        s = np.linspace(0, 1, parts + 1)
        out_, up = reach * (s - 0.18 * s ** 2), reach * (np.sin(start) * s - 0.95 * s ** 2)
        d, side = np.array([np.cos(way), 0, np.sin(way)]), np.array([-np.sin(way), 0, np.cos(way)])
        spine = top + d * out_[:, None] + np.array([0, 1.0, 0]) * up[:, None]
        for i in range(parts):
            leaves.append([spine[i] - side * 0.62, spine[i] + side * 0.62, spine[i + 1] + side * 0.62, spine[i + 1] - side * 0.62])
            uv.append([[0, 1 - i / parts], [1, 1 - i / parts], [1, 1 - (i + 1) / parts], [0, 1 - (i + 1) / parts]])
    crown = quads(leaves, uv)
    crown["vertices"][:, 3:6] = [0, 1, 0]
    out["PALM_LEAF"].append(crown)
    for parts in out.values():
        for p in parts:
            p["vertices"][:, :3] *= scale
    return out


def palm_leaf(colour=(74, 92, 48), seed=41):
    """One feathered leaf, stem at the bottom."""
    image = Image.new("RGBA", (128, 256), (0, 0, 0, 0))
    pen, rng = ImageDraw.Draw(image), np.random.default_rng(seed)
    for y in range(250, 2, -4):
        t = y / 256
        reach = 60 * np.sin(np.pi * np.clip(1.08 - t, 0.02, 1)) ** 0.6
        for side in (-1, 1):
            tone = rng.uniform(0.75, 1.2)
            pen.line([64, y, 64 + side * reach, y - 26 + rng.uniform(-3, 3)], fill=tuple(int(c * tone) for c in colour) + (255,), width=3)
    pen.line([64, 255, 64, 4], fill=(120, 116, 70, 255), width=4)
    return image


def palm_trunk(seed=42):
    y = np.mgrid[:64, :64][0]
    tone = 0.8 + 0.25 * (y % 16 / 16)
    return shade(Image.fromarray(np.uint8(np.array([112, 92, 68])[None, None] * tone[..., None])), seed, 0.12)


def tents(length, depth, low, bay=30.0):
    """A row of peaked fabric roofs over a stand; same frame as stand()."""
    out = {"TENT": [], "STAND_STEEL": []}
    count = max(1, round(length / bay))
    wide = length / count
    for k in range(count):
        a, b = -length / 2 + k * wide, -length / 2 + (k + 1) * wide
        x = (a + b) / 2
        front, back = 1.0, -depth - 1.0
        peak = np.array([x, low + 7.5, (front + back) / 2])
        n = 6
        edge = [(a + (b - a) * i / n, front) for i in range(n)] + [(b, front + (back - front) * i / n) for i in range(n)]
        edge += [(b + (a - b) * i / n, back) for i in range(n)] + [(a, back + (front - back) * i / n) for i in range(n)]
        rim = np.array([[p, low - 0.9 * np.sin(np.pi * (i % n) / n) * -1.0, q] for i, (p, q) in enumerate(edge)])
        rings = [rim]
        for t, h in ((0.45, 0.16), (0.8, 0.5)):
            ring = rim + (peak - rim) * t
            ring[:, 1] = rim[:, 1] + (peak[1] - rim[:, 1]) * h
            rings.append(ring)
        rings.append(np.repeat(peak[None], len(rim), 0))
        shape, uv = [], []
        for i in range(len(rim)):
            j = (i + 1) % len(rim)
            for r in range(3):
                shape.append([rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i]])
                uv.append([[i / 6, r / 3], [i / 6 + 1 / 6, r / 3], [i / 6 + 1 / 6, r / 3 + 1 / 3], [i / 6, r / 3 + 1 / 3]])
        out["TENT"].append(quads(shape, uv))
        for px, pz in ((a, front), (a, back), (b, front), (b, back)):
            out["STAND_STEEL"].append(block([px - 0.15, -3, pz - 0.15], [px + 0.15, low, pz + 0.15]))
        out["STAND_STEEL"].append(block([x - 0.12, low + 1.5, peak[2] - 0.12], [x + 0.12, low + 8.6, peak[2] + 0.12]))
    return out


def round_tower(radius=11.0, floors=8, turns=20, storey=4.0, brim=5.0):
    """A round viewing tower: glass drums under wide fabric rims."""
    out = {"GLASS_FRONT": [], "STAND_ROOF": [], "STAND_CONCRETE": []}
    t = np.linspace(0, 2 * np.pi, turns + 1)[::-1]
    ring = lambda r, y: np.c_[np.cos(t) * r, np.full(len(t), y), np.sin(t) * r]
    def band(kind, a, b, tall):
        out[kind].append(quads([[a[i], a[i + 1], b[i + 1], b[i]] for i in range(turns)], [[[i / 2, tall], [i / 2 + 0.5, tall], [i / 2 + 0.5, 0], [i / 2, 0]] for i in range(turns)]))
    y = 0.0
    band("STAND_CONCRETE", ring(radius + 2, -3), ring(radius + 2, 5), 2)
    band("STAND_CONCRETE", ring(radius + 2, 5), ring(0.1, 5), 2)
    for f in range(floors):
        y = 5 + f * storey
        band("GLASS_FRONT", ring(radius, y), ring(radius, y + storey), 1)
        if f % 2 == 1 or f == floors - 1:
            edge = radius + brim * (1.25 if f == floors - 1 else 0.8)
            band("STAND_ROOF", ring(edge, y + storey - 0.9), ring(radius * 0.7, y + storey + 1.3), 2)
            band("STAND_ROOF", ring(radius, y + storey - 0.7), ring(edge, y + storey - 0.95), 1)
    band("STAND_ROOF", ring(radius * 0.7, y + storey + 1.3), ring(0.1, y + storey + 6), 2)
    return out


def big_wheel(radius=23.0, cabins=30):
    """A Ferris wheel in the x-y plane, standing on y = 0."""
    out = {"STAND_STEEL": [], "STAND_ROOF": [], "WHEEL_CABIN": []}
    axle = radius + 4.5
    t = np.linspace(0, 2 * np.pi, cabins + 1)
    at = lambda r, a, z: np.array([np.cos(a) * r, axle + np.sin(a) * r, z])
    flat = [[0, 0], [1, 0], [1, 0.2], [0, 0.2]]
    for z in (-1.3, 1.3):
        for r in (radius, radius * 0.86):
            shape = [[at(r - 0.2, t[i], z), at(r - 0.2, t[i + 1], z), at(r + 0.2, t[i + 1], z), at(r + 0.2, t[i], z)] for i in range(cabins)]
            out["STAND_ROOF"].append(quads(shape + [q[::-1] for q in shape], [flat] * (2 * cabins)))
        spokes = []
        for i in range(0, cabins, 2):
            side = np.array([-np.sin(t[i]), np.cos(t[i]), 0]) * 0.1
            a, b = at(0.4, t[i], z * 0.5), at(radius, t[i], z)
            spokes += [[a - side, b - side, b + side, a + side], [a + side, b + side, b - side, a - side]]
        out["STAND_ROOF"].append(quads(spokes, [flat] * len(spokes)))
        for x in (-radius * 0.5, radius * 0.5):
            foot, top = np.array([x, -2, z * 3.2]), np.array([0, axle, z * 1.3])
            for w in (np.array([0.45, 0, 0]), np.array([0, 0, 0.45])):
                leg = [foot - w, foot + w, top + w, top - w]
                out["STAND_STEEL"].append(quads([leg, leg[::-1]], [flat, flat]))
    for i in range(cabins):
        x, y, _ = at(radius, t[i], 0)
        out["WHEEL_CABIN"].append(block([x - 0.8, y - 2.0, -0.8], [x + 0.8, y - 0.2, 0.8], bottom=True))
    return out


def yacht(length=18.0):
    """A motor yacht along x, floating on y = 0."""
    out = {"STAND_ROOF": [], "GLASS_FRONT": []}
    wide, l = length * 0.13, length / 2
    deck = [[-l, wide], [l * 0.35, wide], [l, 0], [l * 0.35, -wide], [-l, -wide]]
    keel = [[-l, wide * 0.8], [l * 0.3, wide * 0.8], [l * 0.82, 0], [l * 0.3, -wide * 0.8], [-l, -wide * 0.8]]
    top = lambda p, y: [p[0], y, p[1]]
    high = [1.7, 1.8, 2.3, 1.8, 1.7]
    side = [[top(keel[i], -0.5), top(keel[(i + 1) % 5], -0.5), top(deck[(i + 1) % 5], high[(i + 1) % 5]), top(deck[i], high[i])] for i in range(5)]
    side += [[top(deck[0], 1.65), top(deck[1], 1.7), top(deck[3], 1.7), top(deck[4], 1.65)], [top(deck[1], 1.7), top(deck[2], 2.1), top(deck[2], 2.1), top(deck[3], 1.7)]]
    out["STAND_ROOF"].append(quads(side, [[[0, 1], [2, 1], [2, 0], [0, 0]]] * len(side)))
    out["GLASS_FRONT"].append(block([-l * 0.6, 1.7, -wide * 0.7], [l * 0.3, 3.6, wide * 0.7], 6.0))
    out["STAND_ROOF"].append(block([-l * 0.75, 3.6, -wide * 0.8], [l * 0.36, 3.85, wide * 0.8], bottom=True))
    if length > 16:
        out["GLASS_FRONT"].append(block([-l * 0.4, 3.85, -wide * 0.5], [l * 0.08, 5.3, wide * 0.5], 6.0))
        out["STAND_ROOF"].append(block([-l * 0.5, 5.3, -wide * 0.6], [l * 0.12, 5.5, wide * 0.6], bottom=True))
    return out


def lattice(seed=51):
    """Steel diamonds with glass in some of them, for a roof that lets the sky through."""
    image = np.zeros((256, 256, 4), np.uint8)
    y, x = np.mgrid[:256, :256]
    a, b = (x + y) % 256 // 64, (x - y) % 256 // 64
    pick = np.random.default_rng(seed).random((4, 4))
    glass = pick[a, b] > 0.35
    image[..., :3] = np.where(glass[..., None], (118, 148, 172), (210, 214, 218))
    image[..., 3] = np.where(glass, 255, 0)
    frame = ((x + y) % 64 < 7) | ((x - y) % 64 < 7)
    image[frame] = 224, 227, 230, 255
    return Image.fromarray(image)


def grid_shell(length, depth, high, low=9.0, wave=0.12):
    """A long curved shell over buildings, x along it."""
    n, m = 32, 12
    u, v = np.linspace(-1, 1, n + 1), np.linspace(-1, 1, m + 1)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x = uu * length / 2
    z = vv * depth / 2 * np.sqrt(1 - 0.75 * uu ** 2)
    y = low + (high - low) * (1 - np.abs(uu) ** 2.6) ** 0.5 * (1 - 0.92 * np.abs(vv) ** 2.4) * (1 + wave * np.sin(uu * 7))
    p = np.stack([x, y, z], -1)
    shape = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], 2).reshape(-1, 4, 3)
    uv = np.stack([uu * length / 32, vv * depth / 32], -1)
    uv = np.stack([uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], 2).reshape(-1, 4, 2)
    return {"GRID_SHELL": [quads(shape, uv)]}


def leaves(seed=61, hues=((74, 98, 50), (92, 108, 54))):
    """Leaf pictures for broadleaf trees: two whole crowns above, two single boughs below. The two columns differ in tone."""
    def draw():
        rng = np.random.default_rng(seed)
        size, big = 512, 2
        sheet_ = np.zeros((size * 2, size * 2, 4), np.uint8)
        for row in range(2):
            for column in range(2):
                hue = hues[column]
                image = Image.new("RGBA", (size * big, size * big), (*[int(c * 0.6) for c in hue], 0))
                pen = ImageDraw.Draw(image)
                if row == 0:          # a crown out of many boughs, lit from above
                    puffs = []
                    for _ in range(46):
                        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1) ** 0.6
                        puffs.append((0.5 + 0.36 * r * np.cos(a), 0.5 - 0.37 * r * np.sin(a), rng.uniform(0.07, 0.12)))
                    puffs.sort(key=lambda p: rng.uniform(0, 0.5) + p[1] * 0.2)
                    count, leaf = 210, 0.0085
                else:
                    puffs = [(0.5 + 0.27 * np.cos(a) * r, 0.5 + 0.27 * np.sin(a) * r, rng.uniform(0.11, 0.17)) for a, r in zip(rng.uniform(0, 2 * np.pi, 17), rng.uniform(0.1, 1, 17))]
                    count, leaf = 200, 0.021
                for k, (x, y, r) in enumerate(puffs):
                    depth = 0.62 + 0.38 * k / len(puffs)
                    for j in range(count):
                        a, d = rng.uniform(0, 2 * np.pi), r * rng.uniform(0, 1) ** 0.5
                        px, py = x + d * np.cos(a), y + d * np.sin(a)
                        light = depth * (0.92 - 0.5 * (py - y) / r) * (0.7 + 0.3 * j / count) * rng.uniform(0.8, 1.2)
                        if row == 0:
                            light *= 1.18 - 0.45 * py
                        turn, long_ = rng.uniform(0, np.pi), leaf * rng.uniform(0.7, 1.3)
                        u, v = np.array([np.cos(turn), np.sin(turn)]) * long_, np.array([-np.sin(turn), np.cos(turn)]) * long_ * 0.5
                        at = np.clip(np.array([px, py]), 0.03, 0.97)
                        pen.polygon([tuple((at + o) * size * big) for o in (u, v, -u, -v)], fill=(*[int(min(255, c * light)) for c in hue], 255))
                sheet_[row * size:(row + 1) * size, column * size:(column + 1) * size] = np.asarray(image.resize((size, size), Image.LANCZOS))
        return Image.fromarray(sheet_)
    return draw


def broadleaf(rng, high=11.0, wide=0.4, cards=17, low=0.2, trunk=True):
    """A tree of boughs around a round crown, with whole-crown pictures inside against gaps. cards = 0 is the far version."""
    out = {"TREES_LEAF": []}
    column = int(rng.integers(2))
    middle = np.array([0, high * (1 + low) / 2, 0])
    half = np.array([high * wide, high * (1 - low) / 2, high * wide])
    faces, uv, normals = [], [], []

    def card(centre, across, up, row, flip=False):
        corners = [centre - across - up, centre + across - up, centre + across + up, centre - across + up]
        u = [column * 0.5, column * 0.5 + 0.5]
        square = [[u[0], row * 0.5 + 0.5], [u[1], row * 0.5 + 0.5], [u[1], row * 0.5], [u[0], row * 0.5]]
        if flip:
            corners, square = corners[::-1], square[::-1]
        faces.append(corners)
        uv.append(square)
        for c in corners:
            n = (np.array(c) - middle) / half + [0, 0.3, 0]
            normals.append(n / max(np.linalg.norm(n), 1e-6))

    lobes = np.c_[rng.uniform(-0.3, 0.3, 4), [0.22, -0.1, -0.22, 0.05], rng.uniform(-0.3, 0.3, 4)]          # no crown is a ball
    start = rng.uniform(0, np.pi)
    size = 1.18 if cards == 0 else 0.9
    for k in range(3 if cards == 0 or high > 4 else 1):
        a = start + k * np.pi / 3
        across = np.array([np.cos(a), 0, np.sin(a)]) * half[0] * size
        for flip in (False, True):
            card(middle, across, np.array([0, half[1] * size, 0]), 0, flip)
    boughs = max(1, round(cards * 0.62))
    for k in range(boughs if cards else 0):          # each bough is a pair of crossed pictures: seen on edge, one alone is a streak
        y = 1 - 1.75 * (k + 0.5) / boughs
        a = k * 2.399963 + rng.uniform(-0.3, 0.3)
        out_ = np.array([np.sqrt(max(0, 1 - y * y)) * np.cos(a), y, np.sqrt(max(0, 1 - y * y)) * np.sin(a)])
        centre = middle + (out_ * rng.uniform(0.6, 0.82) + lobes[k % 4] * (cards > 8)) * half
        centre[1] = min(centre[1], middle[1] + half[1] * 0.58)          # no bough floats above the crown
        face = out_ * [1, 0, 1] + rng.normal(0, 0.22, 3) * [1, 0, 1]
        face = face / max(np.linalg.norm(face), 0.05) + [0, np.clip(out_[1] * 0.25 + rng.normal(0, 0.1), -0.3, 0.3), 0]          # upright: a bough seen on edge is a streak in the sky
        face /= np.linalg.norm(face)
        across = np.cross([0, 1, 0], face)
        across = across / np.linalg.norm(across) if np.linalg.norm(across) > 0.05 else np.array([1.0, 0, 0])
        up = np.cross(face, across)
        turn = rng.uniform(-0.6, 0.6)
        across, up = across * np.cos(turn) + up * np.sin(turn), up * np.cos(turn) - across * np.sin(turn)
        s = half[0] * rng.uniform(0.52, 0.7)
        card(centre, across * s, up * s, 1)
        card(centre, (face * 0.9 + across * 0.3) * s, up * s, 1)
    crown = quads(faces, uv)
    crown["vertices"][:, 3:6] = normals
    out["TREES_LEAF"].append(crown)
    if trunk:
        n = 5 if cards else 3
        round_ = np.linspace(0, 2 * np.pi, n + 1)[::-1]
        r = high * 0.018 + 0.06
        rings = [np.c_[np.cos(round_) * r * k, np.full(n + 1, h), np.sin(round_) * r * k] for k, h in ((1.35, -0.3), (0.7, high * 0.55))]
        out["PALM_TRUNK"] = [quads([[rings[0][k], rings[0][k + 1], rings[1][k + 1], rings[1][k]] for k in range(n)], [[[k / n, 3], [(k + 1) / n, 3], [(k + 1) / n, 0], [k / n, 0]] for k in range(n)])]
    return out


def rock(rng, size=1.0):
    """A boulder half sunk in the ground."""
    a, b = np.linspace(0, 2 * np.pi, 7)[:-1], np.array([1.0, 0.82, 0.42])
    rough = rng.uniform(0.78, 1.2, (3, 6))
    ring = np.stack([np.cos(a)[None] * b[:, None] * rough, np.array([-0.3, 0.34, 0.72])[:, None] * np.ones((1, 6)) * rng.uniform(0.85, 1.15, (3, 6)), np.sin(a)[None] * b[:, None] * rough], -1)
    ring *= np.array([1.0, rng.uniform(0.5, 0.95), rng.uniform(0.6, 1.0)]) * size
    top = ring[2].mean(0) + [0, 0.12 * size, 0]
    faces, uv = [], []
    for i in range(2):
        for k in range(6):
            j = (k + 1) % 6
            faces.append([ring[i, j], ring[i, k], ring[i + 1, k], ring[i + 1, j]])
            uv.append([[k / 3 + 0.33, i / 2 + 0.5], [k / 3, i / 2 + 0.5], [k / 3, i / 2], [k / 3 + 0.33, i / 2]])
    for k in range(0, 6, 2):
        faces.append([ring[2, (k + 2) % 6], ring[2, k + 1], ring[2, k], top])
        uv.append([[0.6, 0.1], [0.4, 0], [0.2, 0.1], [0.4, 0.4]])
    return quads(faces, uv)


def star_roof(radius=330.0, high=44.0, points=3, n=72, m=9):
    """A huge low roof with drawn-out tips, as over an indoor park."""
    a, r = np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 1, m + 1)
    reach = radius * (0.40 + 0.60 * ((1 + np.cos(points * a)) / 2) ** 2.6)
    dip = 1 - 0.30 * ((1 - np.cos(points * a)) / 2)
    x, z = r[:, None] * reach * np.cos(a), r[:, None] * reach * np.sin(a)
    y = 5 + (high - 5) * (1 - r[:, None] ** 1.7) * (1 - (1 - dip) * r[:, None])
    p = np.stack([x, y, z], -1)
    shape = np.stack([p[:-1, 1:], p[1:, 1:], p[1:, :-1], p[:-1, :-1]], 2).reshape(-1, 4, 3)
    uv = np.stack([np.broadcast_to(a / (2 * np.pi) * 24, y.shape), np.broadcast_to(r[:, None] * 6, y.shape)], -1)
    uv = np.stack([uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1], uv[:-1, :-1]], 2).reshape(-1, 4, 2)
    rim = p[-1] * [0.97, 1, 0.97]
    foot = rim * [1, 0, 1] - [0, 6, 0]
    side = np.stack([foot[1:], foot[:-1], rim[:-1], rim[1:]], 1)
    return {"PARK_ROOF": [quads(shape, uv)], "GLASS_FRONT": [quads(side, [[[k + 1, 1], [k, 1], [k, 0], [k + 1, 0]] for k in range(n)])]}


def hip_roof(half_x, half_z, low, high, top=0.0, tile=4.0):
    """Four sloping sides from the eaves to a ridge or a small flat top (share of the size)."""
    a = [[-half_x, low, half_z], [half_x, low, half_z], [half_x, low, -half_z], [-half_x, low, -half_z]]
    b = [[-half_x * top, high, half_z * top], [half_x * top, high, half_z * top], [half_x * top, high, -half_z * top], [-half_x * top, high, -half_z * top]]
    faces = [[a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]] for k in range(4)]
    faces.append([a[3], a[2], a[1], a[0]])          # the underside of the eaves
    long_ = [2 * half_x, 2 * half_z] * 2
    uv = [[[0, 1], [w / tile, 1], [w / tile * (0.5 + top / 2), 0], [w / tile * (0.5 - top / 2), 0]] for w in long_] + [[[0, 1], [1, 1], [1, 0], [0, 0]]]
    return quads(faces, uv)


def church(onion=False, high=30.0):
    """A village church: a nave with a steep roof and a tower with a spire or an onion dome. The nave runs along x."""
    wall = [block([-9, -2, -5], [11, 8, 5]), block([-15, -2, -3.2], [-8.6, high * 0.55, 3.2])]
    ridge = quads([[[-9, 7.8, 5.6], [11.4, 7.8, 5.6], [11.4, 14.5, 0], [-9, 14.5, 0]], [[11.4, 7.8, -5.6], [-9, 7.8, -5.6], [-9, 14.5, 0], [11.4, 14.5, 0]]], [[[0, 1], [5, 1], [5, 0], [0, 0]]] * 2)
    gable = quads([[[11, 8, 5], [11, 8, -5], [11, 14.4, 0], [11, 14.4, 0]]], [[[0, 1], [1, 1], [.5, 0], [.5, 0]]])
    out = {"HOUSE_BOX": wall + [gable], "ROOF_TILE": [ridge], "DARK_STEEL": []}
    base = high * 0.55
    middle = [-11.8, 0, 0]
    if onion:
        a = np.linspace(0, 2 * np.pi, 9)
        rings = [(3.6, base), (2.5, base + 1.4), (3.4, base + 3.2), (3.1, base + 5.0), (1.3, base + 7.0), (0.35, base + 8.8), (0.08, base + 12)]
        p = np.array([[[middle[0] + r * np.cos(t), y, -r * np.sin(t)] for t in a] for r, y in rings])
        out["ROOF_TILE"].append(quads([[p[i, k], p[i, k + 1], p[i + 1, k + 1], p[i + 1, k]] for i in range(6) for k in range(8)], [[[k / 4, 1], [k / 4 + .25, 1], [k / 4 + .25, 0], [k / 4, 0]] for i in range(6) for k in range(8)]))
    else:
        out["ROOF_TILE"].append(moved(hip_roof(3.7, 3.7, base, high), *middle))
    for side in (-1, 1):          # windows and the belfry
        for x in (-5.5, -0.5, 4.5, 8.5):
            z = side * 5.03
            q = [[x - .6, 2, z], [x + .6, 2, z], [x + .6, 6, z], [x - .6, 6, z]]
            out["DARK_STEEL"].append(quads([q if side > 0 else q[::-1]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
        z = side * 3.23
        q = [[-12.8, base - 4.5, z], [-10.8, base - 4.5, z], [-10.8, base - 1.2, z], [-12.8, base - 1.2, z]]
        out["DARK_STEEL"].append(quads([q if side > 0 else q[::-1]], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
    return out


def pagoda(floors=5, wide=9.0):
    """A wooden tower with wide tiled eaves on every floor."""
    out = {"PAGODA_RED": [], "ROOF_TILE": [], "HOUSE_BOX": [block([-wide * .75, -2, -wide * .75], [wide * .75, 0.7, wide * .75])], "DARK_STEEL": []}
    y = 0.7
    for k in range(floors):
        w = wide / 2 * (1 - 0.09 * k)
        out["HOUSE_BOX"].append(block([-w * .92, y, -w * .92], [w * .92, y + 3.2, w * .92]))
        for a in (-1, -0.33, 0.33, 1):
            for b in (-1, 1):
                out["PAGODA_RED"] += [block([a * w - .17, y, b * w - .17], [a * w + .17, y + 3.3, b * w + .17]), block([b * w - .17, y, a * w - .17], [b * w + .17, y + 3.3, a * w + .17])]
        out["PAGODA_RED"].append(block([-w - .5, y + 0.05, -w - .5], [w + .5, y + 0.3, w + .5]))
        out["ROOF_TILE"].append(hip_roof(w + 2.4, w + 2.4, y + 3.1, y + (4.9 if k < floors - 1 else 7.0), 0.55 if k < floors - 1 else 0.02, 2.5))
        y += 4.3
    out["DARK_STEEL"].append(block([-0.14, y + 2, -0.14], [0.14, y + 9, 0.14]))
    return out


def torii(high=8.0):
    """A red gate; one walks through it along z."""
    w = high * 0.5
    return {"PAGODA_RED": [block([s * w - .32, -1, -.32], [s * w + .32, high, .32]) for s in (-1, 1)] + [block([-w - 1.2, high * .76, -.22], [w + 1.2, high * .84, .22]), block([-w - 2.0, high - .1, -.45], [w + 2.0, high + .5, .45])],
            "DARK_STEEL": [block([-w - 2.4, high + .5, -.6], [w + 2.4, high + .8, .6])]}


def pavilion(half_x, half_z, high=5.5):
    """A guest house at the water: glass between white columns on a stone base, under a wide dark hipped roof."""
    out = {"STAND_CONCRETE": [block([-half_x - 1.2, -2.5, -half_z - 1.2], [half_x + 1.2, 0.35, half_z + 1.2])], "STAND_FASCIA": [], "GLASS_FRONT": [], "ROOF_TILE": []}
    x, z = half_x - 0.6, half_z - 0.6
    ring = np.array([[-x, -z], [-x, z], [x, z], [x, -z], [-x, -z]])
    for a, b in zip(ring, ring[1:]):
        long_ = np.hypot(*(b - a))
        out["GLASS_FRONT"].append(quads([[[a[0], 0.35, a[1]], [b[0], 0.35, b[1]], [b[0], high, b[1]], [a[0], high, a[1]]]], [[[0, 1], [long_ / 8, 1], [long_ / 8, 0], [0, 0]]]))
        for t in np.linspace(0, 1, max(2, round(long_ / 4.5)) + 1)[:-1]:
            p = (a + (b - a) * t) * 1.06
            out["STAND_FASCIA"].append(block([p[0] - 0.22, 0.3, p[1] - 0.22], [p[0] + 0.22, high + 0.1, p[1] + 0.22]))
    out["STAND_FASCIA"].append(block([-half_x - 0.9, high, -half_z - 0.9], [half_x + 0.9, high + 0.35, half_z + 0.9], bottom=True))
    out["ROOF_TILE"].append(hip_roof(half_x + 1.7, half_z + 1.7, high + 0.3, high + 3.6, 0.25))
    return out


def temple(long=22.0, deep=13.0):
    """A low hall with a big tiled roof and red columns."""
    a, b = long / 2, deep / 2
    out = {"HOUSE_BOX": [block([-a - 2, -2, -b - 2], [a + 2, 0.8, b + 2]), block([-a, .8, -b], [a, 5, b])], "PAGODA_RED": [], "ROOF_TILE": [hip_roof(a + 3.4, b + 3.4, 4.8, 11.5, 0.35, 2.5)]}
    for x in np.linspace(-a - 1.2, a + 1.2, 8):
        out["PAGODA_RED"] += [block([x - .22, .8, s * (b + 1.2) - .22], [x + .22, 5, s * (b + 1.2) + .22]) for s in (-1, 1)]
    return out


def needles(seed=81):
    """Pictures for spruces: two whole trees on the left half, two single branches on the right."""
    def draw():
        rng = np.random.default_rng(seed)
        out = np.zeros((1024, 1024, 4), np.uint8)
        hues = ((58, 84, 50), (70, 92, 52))
        big = 2

        def branch(pen, start, end, sag, hue, light, thick, long_):
            """Twigs with hanging needles along a bent line."""
            t = np.linspace(0, 1, max(6, int(np.hypot(*(end - start)) / (3 * big))))
            line = start + (end - start) * t[:, None] + np.array([0, 1.0]) * (sag * np.sin(np.pi * t))[:, None]
            for k, p in enumerate(line):
                for _ in range(thick):
                    q = p + rng.normal(0, 1.6 * big, 2)
                    d = np.array([(end - start)[0] / (abs((end - start)[0]) + 1e-6) * rng.uniform(0.0, 0.8), rng.uniform(0.3, 1.0)])
                    r = q + d / np.hypot(*d) * long_ * rng.uniform(0.5, 1.2) * (1.05 - 0.6 * t[k])
                    f = light * rng.uniform(0.75, 1.3)
                    pen.line([tuple(q), tuple(r)], fill=(*[int(min(255, c * f)) for c in hue], 255), width=big)

        for column, hue in enumerate(hues):          # whole trees, 256 x 1024
            w, h = 256 * big, 1024 * big
            image = Image.new("RGBA", (w, h), (*[int(c * 0.6) for c in hue], 0))
            pen = ImageDraw.Draw(image)
            pen.polygon([(w / 2 - 2, 20), (w / 2 + 2, 20), (w / 2 + 11, h), (w / 2 - 11, h)], fill=(62, 50, 38, 255))
            for y in np.linspace(h * 0.965, h * 0.012, 64):
                s = y / h
                reach = w * 0.47 * min(1, s * 1.15 + 0.03) ** 0.75
                for layer, light in ((0, 0.5), (1, 0.85), (2, 1.2)):
                    for turn in (-1, 1):
                        long_ = reach * rng.uniform(0.62, 1.0) * (1 - 0.28 * layer)
                        a = np.array([w / 2, y - 6 * big * layer * 0.4])
                        b = a + [turn * long_, long_ * rng.uniform(0.22, 0.42)]
                        b[1] = min(b[1], h - 8)
                        branch(pen, a, b, -long_ * 0.10, hue, light, 5, 13 * big * (0.35 + s))
            out[:, column * 256:(column + 1) * 256] = np.asarray(image.resize((256, 1024), Image.LANCZOS))
            size = 512 * big          # a branch from below: the stem starts at the middle of the lower edge
            image = Image.new("RGBA", (size, size), (*[int(c * 0.6) for c in hue], 0))
            pen = ImageDraw.Draw(image)
            for y in np.linspace(size * 0.04, size * 0.99, 44):
                s = y / size
                for turn in (-1, 1):
                    long_ = size * 0.47 * np.sin(np.pi * min(0.94, 0.12 + 0.72 * s)) * rng.uniform(0.75, 1.05)
                    a = np.array([size / 2, y])
                    b = a + [turn * long_, -long_ * rng.uniform(0.35, 0.6)]
                    b[1] = max(b[1], 6)
                    branch(pen, a, b, 0, hue, rng.uniform(0.75, 1.2), 7, 15 * big)
            out[column * 512:(column + 1) * 512, 512:] = np.asarray(image.resize((512, 512), Image.LANCZOS))
        return Image.fromarray(out)
    return draw


def spruce(rng, high=16.0, wide=0.19, branches=16, lit=1.0):
    """A spruce: pictures of the whole tree crossed at the trunk and, near the road, whorls of hanging branches. The less the boughs face the sky (lit), the darker the tree."""
    column = int(rng.integers(2))
    faces, uv, normals = [], [], []
    half = high * wide
    start = rng.uniform(0, np.pi)
    for k in range(3):
        a = start + k * np.pi / 3
        d = np.array([np.cos(a), 0, np.sin(a)]) * half * (1.06 if branches == 0 else 0.92)
        q = [-d + [0, -.2, 0], d + [0, -.2, 0], d + [0, high, 0], -d + [0, high, 0]]
        t = [[column * .25 + .002, 1], [column * .25 + .248, 1], [column * .25 + .248, 0], [column * .25 + .002, 0]]
        for flip in (1, -1):
            faces.append(q[::flip])
            uv.append(t[::flip])
            face = np.cross(d, [0, 1.0, 0]) * flip
            face /= np.linalg.norm(face)
            for c in q[::flip]:
                n = face * 0.35 + np.array([c[0], 0, c[2]]) / half * 0.75 + [0, 0.45 * lit, 0]
                normals.append(n / np.linalg.norm(n))
    for k in range(branches):
        s = (k + 0.6) / branches          # from the top down
        y = high * (0.93 - 0.80 * s)
        a = k * 2.399963 + rng.uniform(-0.3, 0.3)
        out_, side = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
        long_ = half * (0.25 + 0.95 * s) * rng.uniform(0.9, 1.12)
        drop = long_ * rng.uniform(0.35, 0.6)
        width = long_ * 0.62
        base, tip = np.array([0, y, 0]), out_ * long_ + [0, y - drop, 0]
        q = [base - side * width, base + side * width, tip + side * width, tip - side * width]
        v = 0.5 * int(rng.integers(2))
        t = [[.5, v + .5], [1, v + .5], [1, v], [.5, v]]
        for flip in (1, -1):
            faces.append(q[::flip])
            uv.append(t[::flip])
            for c in q[::flip]:
                n = out_ * 0.6 + [0, 0.8 * lit, 0]
                normals.append(n / np.linalg.norm(n))
    crown = quads(faces, uv)
    crown["vertices"][:, 3:6] = normals
    return {"TREES_SPRUCE": [crown]}
