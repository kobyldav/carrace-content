"""Turn five detailed Sketchfab cars into car packages for the game.

Usage: python tools/build_road_cars.py <folder with the original .glb files> <output folder> [key ...]

All are CC BY 4.0 and carry the author, licence and source in their glTF
header, which is checked. Four of them are modelled after real cars: they
get our own names, and every maker's and sponsor's badge and lettering is
replaced with our own.
Needs numpy, scipy, Pillow, meshoptimizer and embreex.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from build_detailed_cars import CORNERS, middle, move, open_source, points, quad, rounded, save, solid, turn_around, turning, wheel_figures
from glb_car import Writer, coarse, drop_hidden, fit_budget, pieces, smooth, subset

COMMON = {
    "wheel_inertia": 1.9, "rest": 0.32, "droop": 0.12, "efficiency": 0.92, "curb_mu": 1.0, "load_sensitivity": 0.12,
    "drs_enabled": False, "steering_lock_deg": 33, "aero_model": "BODY",
}


def text_image(size, text, fill, back, height=0.6):
    """Lettering drawn twice as large and scaled down. A fourth value in `back` is its opacity."""
    image = Image.new("RGBA" if len(back) == 4 else "RGB", (size[0] * 2, size[1] * 2), back)
    font = ImageFont.load_default(size=int(size[1] * 2 * height))
    ImageDraw.Draw(image).text((size[0], size[1]), text, font=font, fill=fill, anchor="mm")
    return image.resize(size, Image.LANCZOS)


def kestra_badge():
    """Our own round badge: a dark ring, three slanted bars, a bird's wing."""
    n = 1024
    image = Image.new("RGB", (n, n), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    draw.ellipse([20, 20, n - 20, n - 20], fill=(205, 208, 212))
    draw.ellipse([50, 50, n - 50, n - 50], fill=(20, 22, 28))
    draw.ellipse([190, 190, n - 190, n - 190], fill=(232, 96, 30))
    draw.polygon([(270, 640), (520, 300), (610, 300), (500, 470), (770, 390), (560, 720), (470, 720), (560, 560)], fill=(245, 246, 248))
    font = ImageFont.load_default(size=100)
    for i, letter in enumerate("KESTRA"):
        angle = np.radians(-65 + 26 * i)
        tile = Image.new("L", (160, 160))
        ImageDraw.Draw(tile).text((80, 80), letter, font=font, fill=255, anchor="mm")
        tile = tile.rotate(-np.degrees(angle), Image.BICUBIC)
        x, y = n / 2 + 395 * np.sin(angle), n / 2 - 395 * np.cos(angle)
        image.paste((235, 236, 240), (int(x - 80), int(y - 80)), tile)
    return image.resize((256, 256), Image.LANCZOS)


def disc(centre, radius, facing, material, steps=32):
    """A flat round badge at `centre`, looking along `facing`."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    right = np.cross([0, 1, 0], facing)
    right /= np.linalg.norm(right)
    up = np.cross(facing, right)
    angle = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    ring = np.asarray(centre) + radius * (np.cos(angle)[:, None] * right + np.sin(angle)[:, None] * up)
    rows = np.hstack([ring, np.tile(facing, (steps, 1)), 0.5 + 0.5 * np.cos(angle)[:, None], 0.5 - 0.5 * np.sin(angle)[:, None]])
    return {"names": ["badge"], "label": "badge", "material": material, "vertices": rows, "faces": np.array([[0, i, i + 1] for i in range(1, steps - 1)])}


def panel(centre, width, height, facing, material):
    """A flat rectangle with a picture, looking along `facing`."""
    facing = np.asarray(facing, float) / np.linalg.norm(facing)
    right = np.cross([0, 1, 0], facing)
    right /= np.linalg.norm(right)
    up = np.cross(facing, right)
    c, r, u = np.asarray(centre), right * width / 2, up * height / 2
    return {**quad([c - r - u, c + r - u, c + r + u, c - r + u], material), "label": "panel"}


# The game takes 100 000 triangles.
BUDGET = 99500
WHEEL_SHARE = {"TIRE": 12000, "DISC": 4000}


class Car:
    """Sorts the parts into body, wheels and steering and writes the package."""

    def __init__(self, path, hub):
        self.source, credit = open_source(path)
        self.parts = self.source.parts()
        names = [m["name"] for m in self.source.doc["materials"]]
        for part in self.parts:
            part["kind"], part["label"], part["group"] = names[part["material"]], part["names"][-2], "Body"
        self.out, self.index, self.hub = Writer(credit), {}, hub
        self.nodes = []

    def material(self, name, colour=(1, 1, 1), metal=0.0, rough=0.5, alpha=None, glow=None, image=None, quality=88):
        new = {"name": name, "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [*colour, alpha or 1], "metallicFactor": metal, "roughnessFactor": rough}}
        if image is not None:
            new["pbrMetallicRoughness"]["baseColorTexture"] = self.out.texture(image, quality)
            if image.mode == "RGBA":
                new["alphaMode"] = "BLEND"
        if alpha:
            new["alphaMode"] = "BLEND"
        if glow:
            new["emissiveFactor"] = list(glow)
        self.index[name] = len(self.out.doc["materials"])
        self.out.doc["materials"].append(new)

    def drop(self, test):
        self.parts = [p for p in self.parts if not test(p)]

    def split_sides(self, test):
        """Parts that hold the left and the right wheel in one mesh."""
        out = []
        for part in self.parts:
            if test(part):
                right = part["vertices"][part["faces"], 0].mean(1) > 0
                out += [subset(part, m) for m in (~right, right) if m.any()]
            else:
                out.append(part)
        self.parts = out

    def settle(self, is_tyre, scale=1.0):
        """Scale, put the origin between the axles at hub height and measure the wheels."""
        for part in self.parts:
            part["vertices"][:, :3] *= scale
        tyres = {c: [] for c in CORNERS}
        self.is_tyre = is_tyre
        found = [p for p in self.parts if is_tyre(p)]
        centre = middle(found)
        for part in found:
            at = middle([part])
            part["group"] = ("L" if at[0] < centre[0] else "R") + ("F" if at[2] < centre[2] else "R")
            tyres[part["group"]].append(part)
        front, rear = middle(tyres["LF"] + tyres["RF"]), middle(tyres["LR"] + tyres["RR"])
        move(self.parts, [-(front[0] + rear[0]) / 2, -self.hub - (front[1] + rear[1]) / 2, -(front[2] + rear[2]) / 2])
        self.figures, self.hubs = wheel_figures(tyres)

    def on_wheels(self, test):
        for part in [p for p in self.parts if p["group"] == "Body" and test(p)]:
            at = middle([part])
            part["group"] = ("L" if at[0] < 0 else "R") + ("F" if at[2] < 0 else "R")

    def straighten(self):
        """Some originals stand with the front wheels turned: point them ahead and measure again."""
        for corner in ("LF", "RF"):
            group = [p for p in self.parts if p["group"] == corner]
            tyre = points([p for p in group if self.is_tyre(p)])
            hub = self.hubs[corner]
            axis = np.linalg.eigh(np.cov((tyre - tyre.mean(0)).T))[1][:, 0]
            axis *= np.sign(axis[0])
            angle = np.arctan2(axis[2], axis[0])
            c, s = np.cos(angle), np.sin(angle)
            turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            for part in group:
                part["vertices"][:, :3] = (part["vertices"][:, :3] - hub) @ turn.T + hub
                part["vertices"][:, 3:6] = part["vertices"][:, 3:6] @ turn.T
            print("  %s turned back by %.1f degrees" % (corner, np.degrees(angle)))
        self.figures, self.hubs = wheel_figures({c: [p for p in self.parts if p["group"] == c and self.is_tyre(p)] for c in CORNERS})

    def take(self, part, test):
        """Move the loose pieces that pass `test(low, high)` out of a part into a new one."""
        label, low, high = pieces(part)
        mask = np.array([test(a, b) for a, b in zip(low, high)])[label]
        taken = subset(part, mask) if mask.any() else None
        part.update(subset(part, ~mask))
        return taken

    def mirror(self, name, part):
        """The rear side of a mirror as its live glass, with a flat picture on it."""
        corners = part["vertices"][part["faces"], :3]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        steep = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-15)
        # Some originals have the faces wound the other way round.
        if not (steep > 0.75).any():
            steep = -steep
        glass = subset(part, steep > 0.75)
        v = glass["vertices"] = glass["vertices"].copy()
        low, high = v[:, :3].min(0), v[:, :3].max(0)
        v[:, 2] += 0.002
        v[:, 6] = (v[:, 0] - low[0]) / (high[0] - low[0])
        v[:, 7] = 1 - (v[:, 1] - low[1]) / (high[1] - low[1])
        glass["material"] = self.index["MIRROR_GLASS"]
        self.nodes.append(("CarraceMirrorGlass_" + name, [glass]))
        print("  mirror", name, low.round(3), high.round(3), len(glass["faces"]))

    def display(self, low, high):
        """A flat screen the game draws speed, gear and revs on; corners low left and high right."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        self.nodes.append(("CarraceWheelLCD", [quad([[x0, y0, z0], [x1, y0, z0], [x1, y1, z1], [x0, y1, z1]], self.index["DISPLAY"])]))

    def write(self, output, key, name, physics, looks, extra, steering, eye, scale=lambda p: 1.0, textured=(), angle=lambda p: 40):
        for part in self.parts:
            part["material"] = self.index[looks(part)]
            # A few originals have the faces wound against their normals, which turns the light upside down.
            corners = part["vertices"][part["faces"]]
            flat = np.cross(corners[:, 1, :3] - corners[:, 0, :3], corners[:, 2, :3] - corners[:, 0, :3])
            if len(flat) and (flat * corners[:, :, 3:6].mean(1)).sum() < 0:
                part["faces"] = part["faces"][:, ::-1]
        done = [p for p in self.parts if p.get("ready")]
        rest = [smooth(p, angle(p), p["kind"] in textured) if angle(p) else p for p in self.parts if len(p["faces"]) and not p.get("ready")]
        glassy = [self.index[n] for n in self.index if "GLASS" in n or "LENS" in n]
        rest = drop_hidden([p for p in rest if len(p["faces"])], lambda p: p["material"] in glassy, eye, turning)
        for part in extra:
            part.setdefault("group", "Body")
        fixed = sum(len(p["faces"]) for p in done + extra + [p for _, group in self.nodes for p in group])
        # Tread and brake discs turn too fast to be looked at. They get a fixed share, the paint gets the rest.
        small = done
        for look, share in WHEEL_SHARE.items():
            some = [p for p in rest if p["material"] == self.index.get(look) and p["group"] in CORNERS]
            if sum(len(p["faces"]) for p in some) > share:
                small = small + fit_budget(some, share)
                rest = [p for p in rest if not any(p is q for q in some)]
        fixed += sum(len(p["faces"]) for p in small) - sum(len(p["faces"]) for p in done)
        small = small + fit_budget(rest, BUDGET - fixed, scale, normal_weight=0.05)
        small += [p for p in extra if len(p["faces"])]
        out = self.out
        out.node("Body", [p for p in small if p["group"] == "Body"])
        pivot, tilt = steering
        out.node("CarraceImportedSteering", [p for p in small if p["group"] == "Steering"], pivot, tilt)
        out.marker("CarraceCameraEYES", np.array(eye))
        for c in CORNERS:
            out.node("CarraceWheel_WHEEL_" + c, [p for p in small if p["group"] == c], self.hubs[c])
        for node, parts in self.nodes:
            out.node(node, parts)
        print("  triangles", sum(len(p["faces"]) for p in small + [p for _, group in self.nodes for p in group]))
        save(output, key, name, {**self.figures, **COMMON, **physics}, out)


def tilt_of(cloud):
    """Angle of a steering wheel's plane about X."""
    axis = np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[2][2]
    axis *= np.sign(axis[2])
    return float(np.arctan2(-axis[1], axis[2]))


def round_wheel(pivot, tilt, radius, rim, metal, badge):
    """A plain round steering wheel of our own with three spokes."""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, 2 * np.pi, 11), indexing="ij")
    normal = np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a), 0 * a], -1) + 0.014 * normal
    rows = np.concatenate([ring, normal, np.zeros((*a.shape, 2))], -1).reshape(-1, 8)
    corner = (np.arange(40)[:, None] * 11 + np.arange(10)).reshape(-1)
    faces = np.vstack([np.stack([corner, corner + 11, corner + 12], 1), np.stack([corner, corner + 12, corner + 1], 1)])
    parts = [{"names": ["own"], "material": rim, "vertices": rows, "faces": faces}, solid(rounded(0.10, 0.08, 3), 0.03, rim, (0, 0, -0.012)), solid(rounded(0.05, 0.05, 2, 16), 0.24, rim, (0, 0, -0.14))]
    for angle in np.radians([0, 180, 270]):
        c, s = np.cos(angle), np.sin(angle)
        spoke = np.array([[0.04, -0.017], [radius, -0.012], [radius, 0.012], [0.04, 0.017]]) @ np.array([[c, s], [-s, c]])
        parts.append(solid(spoke, 0.006, metal, (0, 0, -0.008)))
    parts.append(disc((0, 0, 0.0045), 0.024, (0, 0, 1), badge))
    c, s = np.cos(tilt), np.sin(tilt)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    for part in parts:
        part["vertices"][:, :3] = part["vertices"][:, :3] @ turn.T + pivot
        part["vertices"][:, 3:6] = part["vertices"][:, 3:6] @ turn.T
        part.update(group="Steering", label="wheel")
    return parts


def norden_badge():
    """Our own shield-less badge: a gold compass needle on dark green."""
    n = 512
    image = Image.new("RGB", (n, n), (214, 178, 96))
    draw = ImageDraw.Draw(image)
    draw.ellipse([24, 24, n - 24, n - 24], fill=(10, 52, 34))
    draw.polygon([(256, 60), (306, 256), (256, 452), (206, 256)], fill=(214, 178, 96))
    draw.polygon([(256, 60), (306, 256), (206, 256)], fill=(244, 240, 226))
    return image.resize((128, 128), Image.LANCZOS)


def dial_image():
    """Two round gauges with a gap for the game's display between them."""
    w, h = 1400, 440
    image = Image.new("RGB", (w, h), (9, 9, 10))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=38)
    for x, count, step, unit, now in ((265, 7, 1, "x1000", 1), (w - 265, 6, 20, "PSI / C", 2)):
        y, r = h / 2, 195
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(70, 72, 74))
        draw.ellipse([x - r + 10, y - r + 10, x + r - 10, y + r - 10], fill=(14, 14, 15))
        for i in range(count * 5 + 1):
            angle = np.radians(135 + 270 * i / (count * 5))
            c, s = np.cos(angle), np.sin(angle)
            inner = 150 if i % 5 == 0 else 165
            draw.line([x + inner * c, y + inner * s, x + 178 * c, y + 178 * s], fill=(236, 232, 214), width=6 if i % 5 == 0 else 3)
            if i % 5 == 0:
                draw.text((x + 122 * c, y + 122 * s), str(i // 5 * step), font=font, fill=(236, 232, 214), anchor="mm")
        draw.text((x, y + 70), unit, font=ImageFont.load_default(size=26), fill=(214, 178, 96), anchor="mm")
        angle = np.radians(135 + 270 * now / count)
        draw.line([x, y, x + 140 * np.cos(angle), y + 140 * np.sin(angle)], fill=(230, 90, 30), width=9)
        draw.ellipse([x - 18, y - 18, x + 18, y + 18], fill=(40, 40, 42))
    return image.resize((700, 220), Image.LANCZOS)


def flat_spot(parts, outward=None):
    """Centre and outward direction of a badge."""
    cloud = points(parts)
    centre = (cloud.min(0) + cloud.max(0)) / 2
    normal = np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[2][2]
    return centre, normal * np.sign(normal @ (centre * [0, 0, 1] + [0, 0.05, 0]))


def lamp_and_glass(car):
    car.material("MIRROR_GLASS", (0.5, 0.55, 0.6), 1.0, 0.05)
    car.material("DISPLAY", (0.02, 0.02, 0.03), 0.0, 0.4)


# --- Modern coupe ---------------------------------------------------------

def build_coupe(folder, output):
    car = Car(folder / "bmw_m4csl.glb", 0.29)
    # Badges, lettering and the maker's stripes.
    for part in car.parts:
        v = part["vertices"]
        v[:, [0, 2]] = np.stack([v[:, 2], -v[:, 0]], 1)
        v[:, [3, 5]] = np.stack([v[:, 5], -v[:, 3]], 1)
    rims = ("Circle.070", "Circle.068", "Object442", "Line005")
    car.settle(lambda p: p["label"] in rims and p["kind"] == "Car_plastic_dark")
    spots = {name: flat_spot([p for p in car.parts if p["label"] == name]) for name in ("Logo Mesh.003", "Logo Mesh.002", "Plane.032")}
    car.drop(lambda p: p["label"].startswith(("Logo", "Plane.294", "Plane.027", "Plane.032", "Plane.059", "Object_1")))
    # Calipers do not turn: the rear ones stay on the car, the front ones would not follow the steering.
    calipers = {"Circle": ("Material_1112", "Material_2125696015", "Material_2125696013", "Material_2125696012"), "Front": ("Material_1112", "black.001", "black.002", "Material_2125659012")}
    held = lambda p: p["label"] in rims and p["kind"] in calipers["Circle" if p["label"].startswith("Circle") else "Front"]
    car.drop(lambda p: held(p) and not p["label"].startswith("Circle"))
    car.on_wheels(lambda p: p["label"] in rims and not held(p))
    interior = next(p for p in car.parts if p["label"] == "interior.001")
    # The rim is the largest upright ring in front of the driver.
    wheel = car.take(interior, lambda a, b: 0.10 < b[1] - a[1] < 0.34 and 0.2 < b[0] - a[0] < 0.34 and b[2] - a[2] < 0.13 and b[0] < -0.2 and b[2] < -0.1 and a[1] > 0.4 - 0.29)
    wheel["group"] = "Steering"
    car.parts.append(wheel)
    pivot = middle([wheel])
    tilt = tilt_of(wheel["vertices"][:, :3])
    print("  steering", pivot.round(3), "tilt %.1f" % np.degrees(tilt), len(wheel["faces"]))

    car.material("BODYPAINT", (0.05, 0.11, 0.24), 0.25, 0.25)
    car.material("CARBON", (0.012, 0.012, 0.014), 0.2, 0.3)
    car.material("TRIM", (0.012, 0.012, 0.013), 0.0, 0.6)
    car.material("INTERIOR", (0.10, 0.10, 0.11), 0.0, 0.85)
    car.material("LEATHER", (0.02, 0.02, 0.022), 0.0, 0.7)
    car.material("ACCENT", (0.80, 0.16, 0.02), 0.0, 0.35)
    car.material("CALIPER", (0.75, 0.15, 0.02), 0.0, 0.4)
    car.material("TIRE", (0.012, 0.012, 0.013), 0.0, 0.85)
    car.material("RIM", (0.05, 0.05, 0.055), 0.7, 0.35)
    car.material("DISC", (0.22, 0.22, 0.23), 0.9, 0.4)
    car.material("CHROME", (0.6, 0.62, 0.65), 0.9, 0.2)
    car.material("HEADLIGHT", (0.95, 0.96, 1.0), 0.0, 0.2, glow=(0.75, 0.78, 0.85))
    car.material("TAILLIGHT", (0.5, 0.01, 0.01), 0.0, 0.3, glow=(0.35, 0.01, 0.01))
    car.material("LAMP_RED", (0.18, 0.005, 0.005), 0.0, 0.3)
    car.material("GLASS", (0.02, 0.025, 0.03), 0.0, 0.05, alpha=0.28)
    car.material("BADGE", rough=0.35, image=kestra_badge())
    car.material("PLATE", rough=0.5, image=text_image((512, 112), "C4 SPORT", (20, 22, 26), (232, 233, 236), 0.62))
    car.material("SCRIPT", rough=0.4, image=text_image((512, 96), "KESTRA", (205, 208, 212, 255), (205, 208, 212, 0), 0.8))
    lamp_and_glass(car)
    wheel_look = {"Car_plastic_dark": "TIRE", "Material_2125659471": "RIM", "logo": "TRIM", "black222": "DISC", "Material_111": "DISC", "Iron_Clean_Distorted": "DISC", "material_34": "DISC",
                  "Material_1112": "CALIPER", "Material_2125696015": "TRIM", "Material_2125696013": "TRIM", "Material_2125696012": "TRIM"}
    look = {"Car_Paint": "BODYPAINT", "Car_plastic_dark": "CARBON", "Material_2125659471": "CARBON", "material": "LAMP_RED", "Red_Light": "TAILLIGHT", "Car_chrome": "ACCENT", "Material.007": "ACCENT",
            "Material.004": "ACCENT", "Material.005": "ACCENT", "Material.006": "ACCENT", "Glass.001": "GLASS", "glasss2222": "GLASS", "steel2": "CHROME", "Chrome1111": "CHROME", "lightt": "HEADLIGHT", "mirror": "CHROME"}

    def looks(part):
        if part["label"] in rims:
            return wheel_look[part["kind"]]
        if part["group"] == "Steering":
            return "LEATHER"
        if part["label"].startswith("interior"):
            return "INTERIOR"
        return look.get(part["kind"], "TRIM")

    mirror = next(p for p in car.parts if p["kind"] == "mirror")
    car.drop(lambda p: p is mirror)
    right = mirror["vertices"][mirror["faces"], 0].mean(1) > 0
    car.mirror("left", subset(mirror, ~right))
    car.mirror("right", subset(mirror, right))
    badge, script, plate = car.index["BADGE"], car.index["SCRIPT"], car.index["PLATE"]
    (front, up), (rear, back), (word, _) = spots.values()
    front_plate, rear_plate = (middle([p for p in car.parts if p["label"] == n]) for n in ("Circle.024", "Circle.040"))
    extra = [disc(front + up * 0.012, 0.036, up, badge), disc(rear + back * 0.012, 0.036, back, badge),
             panel(word + [-0.02, 0.045, 0.022], 0.17, 0.032, [0, 0.12, 1], script)]
    car.display((-0.512, 0.298, -0.449), (-0.302, 0.386, -0.462))
    print("  badges", [np.round(v, 3).tolist() for v in (front, up, rear, back, word, front_plate, rear_plate)])
    car.write(output, "car-kestra-c4", "Kestra C4 Sport", COUPE_PHYSICS, looks, extra, (pivot, tilt), pivot + [0, 0.17, 0.55],
              lambda p: 0.4 if p["kind"] == "Car_Paint" or p["group"] == "Steering" else 1.5,
              angle=lambda p: 180 if p["label"] in rims and wheel_look[p["kind"]] in WHEEL_SHARE else 40)


# Typical figures of a light sports coupe with 550 hp, not data of a real model.
COUPE_PHYSICS = {
    "mass": 1700, "cg": [0, -0.076, 0.02], "body_inertia": [2500, 2800, 680], "collision_size": [1.8, 0.6, 4.6], "floor_offset": 0.4,
    "spring": [62000, 62000, 68000, 68000], "damper": [5200, 5200, 5600, 5600], "arb": [17000, 11000],
    "gears": [4.1, 2.45, 1.73, 1.35, 1.1, 0.88], "final_drive": 3.3, "engine_inertia": 0.22, "idle_rpm": 1000, "redline_rpm": 7200,
    "rpm_points": [1000, 2000, 2800, 4500, 5900, 6500, 7200], "torque_points": [280, 480, 650, 650, 650, 590, 500],
    "clutch_capacity": 1000, "brake_total": 13500, "brake_front": 0.62, "asphalt_mu": 1.28, "front_lat_grip": 0.98, "rear_lat_grip": 1.07, "reference_load": 4200, "drive": "RWD",
    "aero_body_area": 0.78, "aero_drag": 1.0, "aero_front_area": 0.2, "aero_rear_area": 0.3, "aero_side_area": 1.8,
}


# --- Classic turbo --------------------------------------------------------

def build_turbo(folder, output):
    car = Car(folder / "free_1975_porsche_911_930_turbo.glb", 0.29)
    for i, part in enumerate(car.parts):
        part["number"] = i
    # Badges and stickers of the maker, the clear coat, the aerial, the drawn shadow and an air freshener.
    car.drop(lambda p: p["kind"] in ("coat", "930_stickers", "930_wunderbaum", "material_0") or p["number"] in (25, 32, 40, 64))
    turn_around(car.parts)
    wheels = ("930_rim", "930_tire")
    # The original is drawn larger than a real car of this kind (4.3 m long).
    car.settle(lambda p: p["kind"] == "930_tire", 0.82)
    car.on_wheels(lambda p: p["kind"] in wheels)
    car.straighten()
    plates = [middle([p for p in car.parts if p["number"] == n]) for n in (2, 43)]
    car.drop(lambda p: p["kind"] == "plate")
    cabin = next(p for p in car.parts if p["number"] == 28)
    # The original has only the upper half of a steering wheel.
    car.take(cabin, lambda a, b: a[0] > -0.5 and b[0] < 0 and a[1] > 0.1 and b[1] < 0.32 and a[2] > -0.35 and b[2] < -0.1)

    lights = car.source.image(12).convert("RGB")
    ImageDraw.Draw(lights).rectangle([0, int(lights.height * 0.88), lights.width, lights.height], fill=(60, 4, 4))
    car.material("BODYPAINT", (0.014, 0.10, 0.055), 0.1, 0.25)
    car.material("TRIM", (0.014, 0.014, 0.015), 0.0, 0.55)
    car.material("CABIN", (0.03, 0.022, 0.016), 0.0, 0.85)
    car.material("LEATHER", (0.018, 0.017, 0.017), 0.0, 0.7)
    car.material("RIM", (1, 1, 1), 0.6, 0.4, image=car.source.image(6).convert("RGB").resize((512, 512), Image.LANCZOS))
    car.material("TIRE", (0.012, 0.012, 0.013), 0.0, 0.85)
    car.material("CHROME", (0.62, 0.64, 0.66), 0.9, 0.22)
    car.material("LIGHTS", (1, 1, 1), 0.0, 0.2, image=lights.resize((1024, 1024), Image.LANCZOS))
    car.material("GLASS", (0.02, 0.03, 0.03), 0.0, 0.05, alpha=0.25)
    car.material("LENS", (0.72, 0.75, 0.78), 0.1, 0.08, alpha=0.8)
    car.material("PLATE", rough=0.5, image=text_image((512, 128), "NT 75", (22, 24, 28), (232, 233, 236), 0.7))
    car.material("SCRIPT", rough=0.35, image=text_image((1024, 128), "N O R D E N", (214, 178, 96, 255), (214, 178, 96, 0), 0.8))
    lamp_and_glass(car)
    look = {"paint": "BODYPAINT", "930_plastics": "TRIM", "930_rim": "RIM", "930_tire": "TIRE", "930_chromes": "CHROME", "930_lights": "LIGHTS", "glass": "GLASS", "930_lights_refraction": "LENS", "black": "TRIM"}
    mirror = next(p for p in car.parts if p["number"] == 61)
    side = mirror["vertices"][mirror["faces"], 0].mean(1) > 0
    car.mirror("left", subset(mirror, ~side))
    car.mirror("right", subset(mirror, side))
    front, rear = plates
    extra = [panel(front - [0, 0, 0.02], 0.40, 0.10, [0, 0, -1], car.index["PLATE"]), panel(rear + [0, 0, 0.015], 0.40, 0.10, [0, 0, 1], car.index["PLATE"])]
    car.material("BADGE", rough=0.35, image=norden_badge())
    car.material("DIALS", rough=0.5, image=dial_image())
    pivot, tilt = np.array([-0.28, 0.265, -0.15]), -0.4
    extra.append(disc((0, NOSE[0], NOSE[1]), 0.042, NOSE[2], car.index["BADGE"]))
    extra += round_wheel(pivot, tilt, 0.165, car.index["LEATHER"], car.index["CHROME"], car.index["BADGE"])
    dials = [solid(rounded(0.37, 0.125, 5), 0.10, car.index["TRIM"], (-0.28, 0.225, -0.50)), panel((-0.28, 0.225, -0.4485), 0.35, 0.11, (0, 0, 1), car.index["DIALS"])]
    extra += [{**part, "label": "dials"} for part in dials]
    car.display((-0.326, 0.184, -0.447), (-0.234, 0.268, -0.447))
    print("  plates", front.round(3), rear.round(3))
    car.write(output, "car-norden-turbo", "Norden Turbo 75", TURBO_PHYSICS, lambda p: {28: "CABIN", 69: "LENS"}.get(p["number"]) or look[p["kind"]], extra, (pivot, tilt), pivot + [0, 0.215, 0.50],
              lambda p: 0.5 if p["kind"] == "paint" else 1.0, ("930_rim", "930_lights"))


# The outline of the maker's crest on the front lid: height, position and direction of the badge that covers it.
NOSE = (-0.066, -1.675, (0, 0.9, -0.43))
# Typical figures of a 1970s turbocharged coupe with 260 hp, not data of a real model.
TURBO_PHYSICS = {
    "mass": 1200, "cg": [0, -0.053, 0.22], "body_inertia": [1500, 1700, 420], "collision_size": [1.7, 0.6, 4.2], "floor_offset": 0.4,
    "spring": [42000, 42000, 54000, 54000], "damper": [3600, 3600, 4400, 4400], "arb": [20000, 5000],
    "gears": [2.25, 1.3, 0.89, 0.66], "final_drive": 4.22, "engine_inertia": 0.18, "idle_rpm": 1000, "redline_rpm": 6700,
    "rpm_points": [1000, 2000, 3000, 4000, 5500, 6200, 6700], "torque_points": [150, 200, 290, 343, 330, 290, 230],
    "clutch_capacity": 600, "brake_total": 9000, "brake_front": 0.56, "asphalt_mu": 1.12, "front_lat_grip": 0.97, "rear_lat_grip": 1.15, "reference_load": 3000, "drive": "RWD",
    "aero_body_area": 0.72, "aero_drag": 1.0, "aero_front_area": 0.02, "aero_rear_area": 0.08, "aero_side_area": 1.6,
}


# --- Hypercar -------------------------------------------------------------

def build_hypercar(folder, output):
    car = Car(folder / "selva_hypercar.glb", 0.32)
    for i, part in enumerate(car.parts):
        part["number"] = i
    # The number plate is a piece of another model. Front calipers would not follow the steering.
    car.drop(lambda p: p["number"] in (54, 63, 64, 65, 24, 25, 26, 33, 34, 35))
    # The grilles are real honeycomb with 230 000 triangles; a rough copy is enough behind the openings.
    for part in car.parts:
        if part["number"] in (10, 11):
            part.update(coarse(part, 7000), ready=True)
    turn_around(car.parts)
    front, rear = range(27, 42), range(57, 63)
    car.split_sides(lambda p: p["number"] in rear)
    car.settle(lambda p: p["kind"] == "tyre.001")
    car.on_wheels(lambda p: p["number"] in front or p["number"] in rear)
    car.straighten()
    steering = [p for p in car.parts if p["number"] in range(46, 50)]
    for part in steering:
        part["group"] = "Steering"
    pivot = middle(steering)
    tilt = tilt_of(points([p for p in steering if p["kind"] == "leather"]))
    print("  steering", pivot.round(3), "tilt %.1f" % np.degrees(tilt))
    car.material("BODYPAINT", (0.20, 0.31, 0.015), 0.1, 0.25)
    car.material("CARBON", (0.014, 0.014, 0.016), 0.2, 0.42)
    car.material("BLACK", (0.006, 0.006, 0.007), 0.0, 0.4)
    car.material("CHROME", (0.6, 0.62, 0.65), 0.95, 0.12)
    car.material("RIM", (0.16, 0.16, 0.17), 0.85, 0.32)
    car.material("LEATHER", (0.10, 0.055, 0.03), 0.0, 0.75)
    car.material("GRIP", (0.02, 0.02, 0.022), 0.0, 0.8)
    car.material("DISC", (0.22, 0.22, 0.23), 0.9, 0.4)
    car.material("TIRE", (0.012, 0.012, 0.013), 0.0, 0.85)
    car.material("GLASS", (0.03, 0.035, 0.04), 0.0, 0.04, alpha=0.28)
    car.material("HEADLIGHT", (0.95, 0.96, 1.0), 0.0, 0.2, glow=(0.85, 0.88, 0.95))
    car.material("TAILLIGHT", (0.6, 0.01, 0.01), 0.0, 0.3, glow=(0.6, 0.01, 0.01))
    lamp_and_glass(car)
    car.material("GRILLE", (0.006, 0.006, 0.007), 0.0, 1.0)
    look = {"paint": "BODYPAINT", "plastic_black": "CARBON", "chrome": "CHROME", "black_black": "BLACK", "metal": "RIM", "black_gloss": "BLACK", "emission_white": "HEADLIGHT", "glass": "GLASS",
            "emission_red": "TAILLIGHT", "brake_disk": "DISC", "tyre.001": "TIRE", "leather": "LEATHER", "stich": "TAILLIGHT"}
    mirror = next(p for p in car.parts if p["number"] == 69)
    side = mirror["vertices"][mirror["faces"], 0].mean(1) > 0
    for name, mask in (("left", ~side), ("right", side)):
        car.mirror(name, subset(mirror, mask))
    car.display((-0.158, 0.045, -0.728), (-0.033, 0.118, -0.736))
    car.write(output, "car-selva", "Selva", HYPER_PHYSICS, lambda p: "GRIP" if p["number"] == 47 else "GRILLE" if p.get("ready") else look[p["kind"]], [], (pivot, tilt), pivot + [0, 0.13, 0.55],
              lambda p: 0.6 if p["kind"] == "paint" or p["group"] == "Steering" else 2.0 if p["number"] in (9, 30, 39, 61, 5, 32, 41, 62) else 1.0,
              angle=lambda p: 180 if p["kind"] == "tyre.001" else 0)


# Typical figures of a mid-engined hypercar with 1000 hp, not data of a real model.
HYPER_PHYSICS = {
    "mass": 1400, "cg": [0, -0.184, 0.14], "body_inertia": [2000, 2250, 600], "collision_size": [1.9, 0.5, 4.2], "floor_offset": 0.42,
    "spring": [85000, 85000, 95000, 95000], "damper": [6200, 6200, 6900, 6900], "arb": [21000, 14000],
    "gears": [3.1, 2.18, 1.65, 1.3, 1.06, 0.88, 0.75], "final_drive": 3.5, "engine_inertia": 0.2, "idle_rpm": 1100, "redline_rpm": 8500,
    "rpm_points": [1000, 2500, 4000, 5500, 7000, 7800, 8500], "torque_points": [380, 620, 850, 900, 880, 820, 700],
    "clutch_capacity": 1400, "brake_total": 14000, "brake_front": 0.58, "asphalt_mu": 1.48, "front_lat_grip": 0.99, "rear_lat_grip": 1.1, "reference_load": 3500, "drive": "RWD",
    "aero_body_area": 0.85, "aero_drag": 1.0, "aero_front_area": 0.7, "aero_rear_area": 1.05, "aero_side_area": 1.7,
}


# --- Sports car -----------------------------------------------------------

def stratton_badge():
    """Our own badge: a white S-shaped road on dark red with a steel rim."""
    n = 512
    image = Image.new("RGB", (n, n), (190, 194, 198))
    draw = ImageDraw.Draw(image)
    draw.ellipse([22, 22, n - 22, n - 22], fill=(96, 10, 16))
    draw.line([(350, 90), (190, 180), (320, 330), (160, 425)], fill=(244, 244, 246), width=64, joint="curve")
    return image.resize((128, 128), Image.LANCZOS)


def build_sports(folder, output):
    car = Car(folder / "chevrolet_corvette_c7.glb", 0.30)
    for i, part in enumerate(car.parts):
        part["number"] = i
    turn_around(car.parts)
    emblem = next(p for p in car.parts if p["number"] == 29)
    front = emblem["vertices"][:, 2] < 0
    spots = [emblem["vertices"][m, :3] * SPORTS_SCALE for m in (front, ~front)]
    # Emblems, the plate of the maker's club, and front calipers, which would not follow the steering.
    car.drop(lambda p: p["kind"] in ("CorvetteWingEmblem", "License_Plate", "Shadow") or p["number"] in (5, 23))
    before = car.parts[0]["vertices"][0, :3] * SPORTS_SCALE
    car.settle(lambda p: p["kind"] == "TireMaterial", SPORTS_SCALE)
    shift = car.parts[0]["vertices"][0, :3] - before
    car.on_wheels(lambda p: p["label"].startswith(("Rim", "Brake Disc")))
    # The maker's lettering at the back and the fish on the front wings are loose chrome pieces.
    chrome = next(p for p in car.parts if p["kind"] == "Chrome")
    car.take(chrome, lambda a, b: a[2] > 2.2 and a[1] > 0.02 and b[1] < 0.05 and b[0] - a[0] < 0.2 or min(abs(a[0]), abs(b[0])) > 0.8 and -0.9 < a[2] and b[2] < -0.4 and b[2] - a[2] < 0.25)
    cabin = next(p for p in car.parts if p["kind"] == "Interior")
    wheel = car.take(cabin, lambda a, b: -0.62 < a[0] and b[0] < -0.24 and a[1] > -0.03 and b[1] < 0.33 and a[2] > -0.46 and b[2] < -0.1)
    wheel["group"] = "Steering"
    car.parts.append(wheel)
    rim = wheel["vertices"][:, :3]
    pivot, tilt = middle([wheel]), tilt_of(rim[rim[:, 2] > -0.28])
    pivot[2] = -0.22
    print("  steering", pivot.round(3), "tilt %.1f" % np.degrees(tilt))

    car.material("BODYPAINT", (0.42, 0.012, 0.012), 0.15, 0.22)
    car.material("ROOF", (0.012, 0.012, 0.014), 0.2, 0.25)
    car.material("GLOSS", (0.010, 0.010, 0.011), 0.0, 0.2)
    car.material("TRIM", (0.014, 0.014, 0.015), 0.0, 0.6)
    car.material("CABIN", (0.035, 0.032, 0.032), 0.0, 0.85)
    car.material("LEATHER", (0.018, 0.017, 0.017), 0.0, 0.7)
    car.material("RIM", (0.20, 0.20, 0.21), 0.8, 0.32)
    car.material("DISC", (0.22, 0.22, 0.23), 0.9, 0.4)
    car.material("CALIPER", (0.75, 0.55, 0.02), 0.0, 0.4)
    car.material("TIRE", (0.012, 0.012, 0.013), 0.0, 0.85)
    car.material("CHROME", (0.6, 0.62, 0.65), 0.95, 0.15)
    car.material("REFLECTOR", (0.75, 0.77, 0.80), 0.6, 0.2)
    car.material("LENS", (0.75, 0.78, 0.82), 0.0, 0.05, alpha=0.18)
    car.material("RED_LENS", (0.55, 0.01, 0.01), 0.0, 0.1, alpha=0.8)
    car.material("AMBER_LENS", (0.75, 0.20, 0.01), 0.0, 0.1, alpha=0.6)
    car.material("GLASS", (0.02, 0.025, 0.03), 0.0, 0.05, alpha=0.3)
    car.material("BADGE", rough=0.35, image=stratton_badge())
    car.material("PLATE", rough=0.5, image=text_image((512, 256), "S7", (22, 24, 28), (232, 233, 236), 0.7))
    lamp_and_glass(car)
    look = {"Car_Paint": "BODYPAINT", "Car_Paint_2": "ROOF", "material": "RIM", "Lug_Nuts": "CHROME", "Brake_Disc": "DISC", "TireMaterial": "TIRE", "Brake_Caliper": "CALIPER", "Glossy_Plastic": "GLOSS", "Chrome": "CHROME",
            "Side_Mirrors": "CHROME", "Reflectors": "REFLECTOR", "Tail_Lights_White_Cover": "LENS", "Tail_Lights_Red_Cover": "RED_LENS", "Tail_Lights_Red_Cover_2": "RED_LENS", "Daylight_Cover": "LENS", "Spoiler_Light_Cover": "RED_LENS",
            "Main_Headlight_Lens": "LENS", "Blinker_Glass_Cover": "LENS", "Side_Reflectors_Cover": "AMBER_LENS", "Windows": "GLASS", "Headlight_Cover": "LENS", "Exhaust": "CHROME", "Interior": "CABIN"}
    mirror = next(p for p in car.parts if p["kind"] == "Side_Mirrors")
    side = mirror["vertices"][mirror["faces"], 0].mean(1) > 0
    car.drop(lambda p: p is mirror)
    car.mirror("left", subset(mirror, ~side))
    car.mirror("right", subset(mirror, side))
    extra = []
    for cloud, sign in zip(spots, (-1, 1)):
        cloud = cloud + shift
        centre, normal = (cloud.min(0) + cloud.max(0)) / 2, np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[2][2]
        normal *= np.sign(normal[2]) * sign
        print("  emblem", centre.round(3), normal.round(2))
        extra.append(disc(centre + normal * 0.012, 0.045, normal, car.index["BADGE"]))
    plate = middle([p for p in car.parts if p["kind"] == "LicensePlate_Frame"])
    extra.append(panel(plate + [0, 0, 0.018], 0.26, 0.125, [0, 0, 1], car.index["PLATE"]))
    print("  plate", plate.round(3))
    car.display((-0.495, 0.200, -0.425), (-0.359, 0.262, -0.435))
    car.write(output, "car-stratton-s7", "Stratton S7", SPORTS_PHYSICS, lambda p: "LEATHER" if p["group"] == "Steering" else look.get(p["kind"], "TRIM"), extra, (pivot, tilt), pivot + [0, 0.23, 0.52],
              lambda p: 0.5 if p["kind"] == "Car_Paint" else 1.5 if p["kind"] in ("Mesh", "Exhaust", "Wipers") else 1.0,
              angle=lambda p: 40 if p["kind"] in ("Reflectors", "Blinker_Glass_Cover") else 0)


# The original is drawn in units of half a centimetre: this gives a 4.5 m long car.
SPORTS_SCALE = 0.00503
# Typical figures of a front-engined sports car with 460 hp, not data of a real model.
SPORTS_PHYSICS = {
    "mass": 1550, "cg": [0, -0.159, 0.05], "body_inertia": [2150, 2400, 600], "collision_size": [1.8, 0.55, 4.4], "floor_offset": 0.4,
    "spring": [60000, 60000, 66000, 66000], "damper": [5000, 5000, 5400, 5400], "arb": [17000, 11000],
    "gears": [2.97, 2.07, 1.43, 1.0, 0.84, 0.70], "final_drive": 3.42, "engine_inertia": 0.22, "idle_rpm": 1000, "redline_rpm": 6600,
    "rpm_points": [1000, 2000, 3000, 4600, 5500, 6000, 6600], "torque_points": [400, 520, 570, 630, 600, 560, 480],
    "clutch_capacity": 950, "brake_total": 12800, "brake_front": 0.6, "asphalt_mu": 1.3, "front_lat_grip": 0.98, "rear_lat_grip": 1.07, "reference_load": 3850, "drive": "RWD",
    "aero_body_area": 0.72, "aero_drag": 1.0, "aero_front_area": 0.12, "aero_rear_area": 0.25, "aero_side_area": 1.7,
}


# --- Grand prix car of the late 1980s ---------------------------------------

# Where the original livery carries sponsors, in pixels of a 1600 pixel texture.
PALE = [
    [(520, 8), (930, 8), (878, 280), (553, 280)], [(512, 524), (570, 524), (587, 658), (530, 662)], [(862, 528), (914, 528), (902, 640), (872, 718), (820, 718), (836, 670), (850, 600)],
    [(65, 655), (395, 655), (395, 745), (225, 790), (65, 800)], [(445, 762), (538, 762), (538, 897), (445, 897)], [(1466, 192), (1580, 192), (1580, 422), (1466, 422)],
    [(58, 1460), (288, 1460), (288, 1572), (58, 1572)], [(1418, 1190), (1540, 1190), (1540, 1328), (1418, 1328)], [(1253, 822), (1410, 822), (1410, 1194), (1253, 1194)],
    [(1040, 315), (1090, 315), (1090, 372), (1040, 372)], [(1120, 333), (1136, 333), (1136, 352), (1120, 352)], [(1140, 268), (1168, 266), (1294, 462), (1200, 482), (1143, 538)],
    [(430, 1332), (702, 1330), (630, 1490), (580, 1468), (436, 1372)], [(40, 955), (92, 955), (92, 1003), (40, 1003)], [(18, 1060), (82, 1060), (82, 1150), (18, 1150)],
    [(331, 971), (358, 971), (358, 1002), (331, 1002)], [(914, 1118), (968, 1118), (968, 1168), (914, 1168)], [(926, 1220), (988, 1220), (988, 1306), (926, 1306)],
    [(652, 1128), (676, 1128), (676, 1162), (652, 1162)], [(698, 1040), (772, 1040), (772, 1060), (698, 1060)],
    [(0, 335), (28, 335), (28, 485), (0, 485)], [(36, 812), (54, 812), (54, 918), (36, 918)], [(0, 1375), (60, 1375), (60, 1530), (0, 1530)],
]
STRONG = [[(943, 1336), (1158, 1336), (1158, 1524), (943, 1524)], [(1224, 1336), (1412, 1336), (1412, 1524), (1224, 1524)]]
BLACK = [[(972, 868), (1038, 868), (1038, 1012), (972, 1012)]]


def grand_prix_paint(image):
    """The sponsors go, the rest gets colours of our own."""
    image = image.convert("RGB").resize((2048, 2048), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    for areas, colour in ((PALE, (226, 226, 226)), (STRONG, (226, 40, 12)), (BLACK, (12, 12, 12))):
        for area in areas:
            draw.polygon([(x * 1.28, y * 1.28) for x, y in area], fill=colour)
    pixel = np.asarray(image).astype(np.float32)
    strong = np.clip((pixel[..., 0] - pixel[..., 1]) / 186, 0, 1)[..., None]
    pale = np.clip(pixel[..., 1] / 226, 0, 1)[..., None] * (1 - strong)
    dark = np.clip(1 - strong - pale, 0, 1)
    return Image.fromarray(np.clip(strong * [238, 226, 196] + pale * [6, 92, 96] + dark * [14, 14, 15], 0, 255).astype(np.uint8))


def plain_tyres(image):
    """Paint the tyre maker's name out."""
    pixel = np.asarray(image.convert("RGB")).copy()
    y, x = np.mgrid[:4096, :4096]
    for cx, cy in ((2765, 470), (2455, 1690), (3310, 2175), (2450, 2700)):
        distance = np.hypot(x - cx, y - cy)
        pixel[(distance > 288) & (distance < 465)] = (17, 16, 15)
    return Image.fromarray(pixel).resize((1024, 1024), Image.LANCZOS)


def plain_cockpit(image):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle([3110, 1200, 3530, 1430], fill=(30, 30, 31))
    for box in ((3918, 685, 4010, 895), (3860, 3050, 3950, 3255)):
        draw.rectangle(box, fill=(60, 60, 61))
    draw.rectangle([2600, 3150, 2680, 3262], fill=image.getpixel((2560, 3240)))
    return image.resize((1024, 1024), Image.LANCZOS)


def build_grand_prix(folder, output):
    car = Car(folder / "mclaren_mp45__formula_1.glb", 0.243)
    for i, part in enumerate(car.parts):
        part["number"] = i
    turn_around(car.parts)
    wheels = lambda p: p["number"] in (4, 15)
    car.split_sides(wheels)
    # Joints between the wheels and the gearbox do not turn with the wheels.
    for part in [p for p in car.parts if wheels(p)]:
        joints = car.take(part, lambda a, b: min(abs(a[0]), abs(b[0])) < 0.95)
        if joints is not None:
            car.parts.append({**joints, "number": 2})
    car.settle(wheels, 0.604)
    steering = [p for p in car.parts if p["number"] == 13]
    for part in steering:
        part["group"] = "Steering"
    pivot, tilt = middle(steering), tilt_of(points(steering))
    print("  steering", pivot.round(3), "tilt %.1f" % np.degrees(tilt))
    source = car.source
    car.material("BODYPAINT", (1, 1, 1), 0.1, 0.25, image=grand_prix_paint(source.image(6)), quality=90)
    car.material("CHASSIS", (1, 1, 1), 0.3, 0.5, image=source.image(0).convert("RGB").resize((1024, 1024), Image.LANCZOS))
    car.material("WHEELS", (1, 1, 1), 0.2, 0.6, image=plain_tyres(source.image(3)))
    car.material("COCKPIT", (1, 1, 1), 0.2, 0.6, image=plain_cockpit(source.image(13)))
    car.material("GLASS", (0.02, 0.03, 0.03), 0.0, 0.05, alpha=0.3)
    car.material("TAILLIGHT", (0.5, 0.01, 0.01), 0.0, 0.3, glow=(0.5, 0.01, 0.01))
    lamp_and_glass(car)
    car.material("TITLE", rough=0.35, image=text_image((1024, 128), "MERIDIAN", (238, 226, 196, 255), (238, 226, 196, 0), 0.85))
    car.material("TITLE_DARK", rough=0.35, image=text_image((1024, 128), "MERIDIAN", (6, 70, 74, 255), (6, 70, 74, 0), 0.85))
    car.material("NUMBER", rough=0.35, image=text_image((256, 256), "7", (6, 70, 74, 255), (6, 70, 74, 0), 0.9))
    extra = []
    for side, name in ((-1, "left"), (1, "right")):
        car.nodes.append(("CarraceMirrorGlass_" + name, [quad([[side * 0.234 + x, y, -0.727] for x, y in ((-0.034, 0.049), (0.034, 0.049), (0.034, 0.079), (-0.034, 0.079))], car.index["MIRROR_GLASS"])]))
        extra.append(panel([side * 0.4995, 0.27, 1.85], 0.34, 0.0425, [side, 0, 0], car.index["TITLE_DARK"]))
        extra.append(panel([side * 0.4995, 0.13, 1.85], 0.17, 0.17, [side, 0, 0], car.index["NUMBER"]))
    car.display((-0.056, 0.027, -0.7045), (0.056, 0.078, -0.7175))
    look = {"body_mat": "BODYPAINT", "bottom_details_mat": "CHASSIS", "wheels_mat": "WHEELS", "interior_mat": "COCKPIT", "glass_details_mat": "GLASS"}
    car.write(output, "car-meridian-v10", "Meridian V10", GRAND_PRIX_PHYSICS, lambda p: "TAILLIGHT" if p["number"] == 9 else look[p["kind"]], extra, (pivot, tilt), pivot + [0, 0.19, 0.42],
              lambda p: 0.6 if p["kind"] == "body_mat" else 1.0, angle=lambda p: 0)


# Typical figures of a 1989 grand prix car with a 3.5 litre engine and 650 hp, not data of a real model.
GRAND_PRIX_PHYSICS = {
    "mass": 580, "cg": [0, -0.329, 0.16], "body_inertia": [780, 860, 130], "collision_size": [1.1, 0.45, 4.2], "floor_offset": 0.42,
    "wheel_inertia": 1.3, "spring": [105000, 105000, 110000, 110000], "damper": [5200, 5200, 5600, 5600], "arb": [16000, 9000],
    "gears": [2.7, 2.0, 1.6, 1.32, 1.13, 1.0], "final_drive": 4.55, "engine_inertia": 0.085, "idle_rpm": 3000, "redline_rpm": 13000,
    "rpm_points": [3000, 5000, 7000, 9000, 10500, 12000, 13000], "torque_points": [230, 290, 345, 385, 400, 385, 345],
    "clutch_capacity": 700, "brake_total": 8500, "brake_front": 0.58, "asphalt_mu": 1.65, "reference_load": 1900, "drive": "RWD",
    "aero_body_area": 1.05, "aero_drag": 1.0, "aero_front_area": 1.05, "aero_rear_area": 1.6, "aero_side_area": 0.8,
}


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    builders = {"car-kestra-c4": build_coupe, "car-norden-turbo": build_turbo, "car-selva": build_hypercar, "car-stratton-s7": build_sports, "car-meridian-v10": build_grand_prix}
    for key in sys.argv[3:] or builders:
        builders[key](source, output)


if __name__ == "__main__":
    main()
