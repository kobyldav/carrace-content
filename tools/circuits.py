"""The circuits built by build_circuits.py: corners as x, z, radius and height in metres."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def slopes(bands, seed, rough=0.08):
    """A texture for distant hills. The bands run from the foot (v = 1) to the top (v = 0)."""
    def draw():
        rng = np.random.default_rng(seed)
        h, w = 512, 1024
        noise = sum(gaussian_filter(rng.standard_normal((h, w)), s, mode="wrap") * s * a for s, a in ((1.2, 0.8), (5, 1.2), (18, 1.6)))
        noise /= np.abs(noise).max()
        level = np.clip(1 - np.arange(h)[:, None] / h + noise * 0.16, 0, 1)
        stops = [b[0] for b in bands]
        colour = np.stack([np.interp(level, stops, [b[1][i] for b in bands]) for i in range(3)], -1)
        return Image.fromarray(np.uint8(np.clip(colour * (1 + noise[..., None] * rough * 4), 0, 255)))
    return draw


def tint(red, green, blue):
    """Multiply the colours of a texture."""
    def paint(image):
        pixels = np.asarray(image, float).copy()
        pixels[..., :3] = np.clip(pixels[..., :3] * [red, green, blue], 0, 255)
        return Image.fromarray(np.uint8(pixels), image.mode)
    return paint


def ripples(colour, seed):
    def draw():
        noise = gaussian_filter(np.random.default_rng(seed).standard_normal((512, 512)), (2, 7), mode="wrap")
        noise /= np.abs(noise).max()
        return Image.fromarray(np.uint8(np.clip(np.array(colour) * (1 + noise[..., None] * 0.35), 0, 255)))
    return draw


def ground(colour, seed):
    """Bare earth with small stones."""
    def draw():
        rng = np.random.default_rng(seed)
        noise = sum(gaussian_filter(rng.standard_normal((1024, 1024)), s, mode="wrap") * s * a for s, a in ((0.7, 0.9), (3, 0.6), (30, 0.7)))
        noise /= noise.std()
        stones = gaussian_filter(rng.standard_normal((1024, 1024)), 2.2, mode="wrap")
        stones = np.clip(stones / stones.std() - 2.1, 0, 0.5)[..., None]
        return Image.fromarray(np.uint8(np.clip(np.array(colour) * (1 + noise[..., None] * 0.09) * (1 + stones * 0.7), 0, 255)))
    return draw


def autumn(image):
    """Turn green leaves yellow, orange and red, a different shade for each kind of tree."""
    pixels = np.asarray(image, float).copy()
    width = pixels.shape[1]
    light = pixels[..., :3].mean(-1) / 255
    shades = [(0.0, (1.9, 1.05, 0.3)), (0.22, (2.1, 0.8, 0.22)), (0.6, (0.9, 1.0, 0.7)), (0.79, (2.0, 1.35, 0.35))]
    for i, (start, shade) in enumerate(shades):
        a, b = int(start * width), int((shades[i + 1][0] if i + 1 < len(shades) else 1) * width)
        green = (pixels[:, a:b, 1] >= pixels[:, a:b, 0] * 0.95)[..., None]
        pixels[:, a:b, :3] = np.where(green, np.clip(light[:, a:b, None] * 255 * np.array(shade), 0, 255), pixels[:, a:b, :3])
    return Image.fromarray(np.uint8(pixels), image.mode)


CIRCUITS = {
    "track-kestrel-ridge": {
        "name": "Kestrel Ridge", "seed": 11, "width": 12, "grid": 20, "stands": 6, "houses": 14,
        "corners": [(-460, 0, 90, 0), (480, 0, 50, 0), (380, 300, 90, 8), (700, 430, 80, 20), (640, 760, 60, 34), (330, 600, 60, 38),
                    (180, 820, 55, 33), (-120, 700, 120, 24), (-330, 860, 70, 18), (-620, 560, 120, 10), (-420, 330, 70, 5), (-690, 170, 60, 0)],
        "verge": 11, "gravel": 18, "gravel_radius": 105, "hills": 22, "margin": 330, "peaks": 520, "peak_run": 1500, "far": 2400,
        "ground": ("GRASS_A", "GRASS_B"),
        "trees": {"count": 4200, "space": 6.5, "open": -0.18, "mix": {"TREE_PINE": 7, "TREE_ROWAN": 1.2, "TREE_BUSH": 1}},
        "images": {"OUTER_LAND": slopes([(0, (52, 70, 38)), (0.25, (44, 62, 40)), (0.42, (92, 90, 84)), (0.62, (118, 116, 114)), (0.72, (226, 232, 240)), (1, (240, 244, 250))], 3)},
    },
    # A fast circuit on an island: long straights, few trees, dry grass and open water.
    "track-saltmarsh-bay": {
        "name": "Saltmarsh Bay", "seed": 23, "width": 13, "grid": 20, "stands": 6, "houses": 26,
        "corners": [(-560, 0, 130, 0), (620, 0, 65, 0), (640, 210, 70, 3), (900, 300, 110, 9), (860, 560, 60, 14), (560, 470, 160, 16),
                    (260, 640, 140, 11), (-20, 480, 55, 6), (-180, 690, 45, 9), (-640, 640, 200, 6), (-800, 300, 170, 2)],
        "verge": 12, "gravel": 22, "gravel_radius": 120, "hills": 5, "margin": 200, "peaks": -26, "peak_run": 420, "far": 5200, "sea": -5.0, "coast": (26, 95, 9.0),
        "ground": ("GRASS_A", "GRASS_B"),
        "trees": {"count": 1900, "space": 7, "open": 0.02, "size": 0.75, "mix": {"TREE_BUSH": 8, "TREE_RANDOM": 2, "TREE_ROWAN": 1}},
        "paint": {"GRASS_A": tint(1.15, 1.06, 0.9), "GRASS_B": tint(1.12, 1.12, 0.95), "TREES": tint(1.12, 1.06, 0.8)},
        "images": {"OUTER_LAND": slopes([(0, (150, 136, 96)), (1, (166, 150, 110))], 5), "SEA": ripples((38, 84, 104), 6)},
        "labels": {"SEA": "SEA_WATER"},
    },
    # A narrow, twisty circuit in red desert hills.
    "track-red-mesa": {
        "name": "Red Mesa", "seed": 37, "width": 11.5, "grid": 20, "stands": 5, "houses": 8,
        "corners": [(-420, 0, 70, 0), (430, 0, 45, 0), (470, 190, 40, 4), (290, 260, 55, 9), (400, 440, 50, 16), (640, 480, 60, 20), (600, 720, 65, 24),
                    (300, 660, 45, 20), (160, 840, 60, 14), (-60, 690, 45, 10), (0, 430, 55, 6), (-250, 340, 60, 5), (-330, 600, 60, 8), (-600, 520, 75, 5), (-560, 200, 90, 1)],
        "verge": 10, "gravel": 15, "gravel_radius": 80, "hills": 16, "margin": 300, "peaks": 420, "peak_run": 380, "mesa": 190, "far": 2600,
        "ground": ("GRASS_A", "GRASS_B"),
        "trees": {"count": 1500, "space": 8, "open": 0.0, "size": 0.7, "mix": {"TREE_BUSH": 10, "TREE_RANDOM": 0.6}},
        "paint": {"TREES": tint(1.05, 0.98, 0.62), "GRAVEL": tint(1.05, 0.86, 0.66)},
        "images": {"GRASS_A": ground((150, 92, 62), 7), "GRASS_B": ground((144, 84, 56), 8),
                   "OUTER_LAND": slopes([(0, (138, 80, 54)), (0.3, (122, 62, 42)), (0.36, (150, 92, 62)), (0.5, (124, 60, 40)), (0.56, (152, 96, 66)), (0.8, (112, 54, 38)), (1, (138, 84, 58))], 9, 0.05)},
        "labels": {"GRASS_A": "SAND_NEAR", "GRASS_B": "SAND_FAR"},
    },
    # A quick autumn forest circuit with long, sweeping corners.
    "track-amber-forest": {
        "name": "Amber Forest", "seed": 41, "width": 12, "grid": 20, "stands": 6, "houses": 10,
        "corners": [(-500, 0, 150, 0), (470, 0, 110, 0), (680, 260, 130, -6), (560, 560, 170, -12), (840, 820, 90, -4), (560, 1080, 120, 8), (180, 960, 200, 14),
                    (-60, 1180, 110, 20), (-420, 1060, 130, 16), (-300, 720, 160, 8), (-560, 480, 140, 4), (-740, 220, 110, 0)],
        "verge": 10, "gravel": 20, "gravel_radius": 150, "hills": 14, "margin": 280, "peaks": 90, "peak_run": 900, "far": 2200,
        "ground": ("GRASS_A", "GRASS_B"),
        "trees": {"count": 6200, "space": 7, "open": -0.6, "mix": {"TREE_ROWAN": 6, "TREE_OAK": 3, "TREE_PINE": 1.2, "TREE_RANDOM": 2}},
        "paint": {"TREES": autumn, "GRASS_B": tint(1.25, 0.94, 0.66), "GRASS_A": tint(1.12, 1.0, 0.8)},
        "images": {"OUTER_LAND": slopes([(0, (112, 76, 34)), (0.4, (134, 72, 28)), (0.7, (98, 78, 38)), (1, (88, 70, 40))], 12, 0.12)},
    },
    # Wide grassland speedway road course: long sweepers, two long straights.
    "track-longacre": {
        "name": "Longacre Raceway", "seed": 53, "width": 14, "grid": 20, "stands": 9, "houses": 22,
        "corners": [(-640, 0, 210, 0), (640, 0, 190, 0), (760, 420, 180, 0), (420, 560, 55, 1), (300, 400, 45, 2), (100, 420, 45, 2), (20, 600, 60, 1), (-260, 640, 90, 0), (-420, 430, 60, 0), (-800, 420, 160, 0)],
        "verge": 12, "gravel": 18, "gravel_radius": 95, "hills": 7, "margin": 300, "peaks": 45, "peak_run": 900, "far": 2600,
        "ground": ("GRASS_A", "GRASS_B"),
        "trees": {"count": 2600, "space": 8, "open": 0.1, "mix": {"TREE_OAK": 5, "TREE_RANDOM": 4, "TREE_BUSH": 2}},
        "paint": {"GRASS_B": tint(1.1, 1.08, 0.8)},
        "images": {"OUTER_LAND": slopes([(0, (92, 104, 50)), (0.5, (70, 88, 44)), (1, (58, 76, 42))], 15, 0.1)},
    },
}
