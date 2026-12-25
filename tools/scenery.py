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
        a = grain((512, 512), seed, 7)
        b = grain((512, 512), seed + 1, 2.2)
        c = grain((512, 512), seed + 2, 40)
        tone = np.clip(0.82 + 0.26 * a + 0.12 * b, 0.25, 1.8)
        pixels = np.array(colour)[None, None] * tone[..., None] * (1 + 0.1 * c[..., None] * [1.4, 0.6, 0.4])
        return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    return draw


def neutral_banner(wide, high, title="APEX VERITY"):
    """What a slot shows while nobody has bought it."""
    image = Image.new("RGB", (wide, high), (238, 239, 241))
    pen = ImageDraw.Draw(image)
    band = high // 3 if wide > high else wide // 4
    for i in range(3):
        x = int(wide * 0.05) + i * band // 2
        pen.polygon([(x, high), (x + band // 4, high), (x + band // 4 + high // 3, 0), (x + high // 3, 0)], fill=[(24, 66, 120), (70, 120, 176), (160, 186, 212)][i])
    font = ImageFont.load_default(int(min(high * 0.46, wide / 8.5)))
    pen.text((wide * (0.56 if wide > high else 0.5), high / 2), title, fill=(28, 40, 58), font=font, anchor="mm")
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
