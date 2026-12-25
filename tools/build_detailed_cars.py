"""Turn two detailed Sketchfab race cars into car packages for the game.

Usage: python tools/build_detailed_cars.py <folder with the downloaded .glb files> <output folder>

Both are CC BY 4.0 and carry the author, licence and source in their glTF
header, which this script checks. They have 0.6 and 2.2 million triangles; the
game takes 100 000, so every surface is simplified by the same small distance.
Needs numpy, scipy, Pillow, meshoptimizer and embreex.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glb_car import Source, Writer, coarse, drop_hidden, fit_budget, pieces, subset

FIXED_TIME = (2020, 1, 1, 0, 0, 0)
CORNERS = ("LF", "RF", "LR", "RR")


def open_source(path):
    source = Source(path)
    header = source.doc["asset"]["extras"]
    if not header["license"].startswith("CC-BY-4.0"):
        sys.exit("Unexpected licence: " + header["license"])
    return source, f'"{header["title"]}" by {header["author"]}, CC BY 4.0, {header["source"]}'


def turn_around(parts):
    """Half a turn about Y: the source faces +Z, the game -Z."""
    for part in parts:
        part["vertices"][:, [0, 2, 3, 5]] *= -1


def move(parts, shift):
    for part in parts:
        part["vertices"][:, :3] += shift


def points(parts):
    return np.vstack([p["vertices"][:, :3] for p in parts])


def turning(part):
    """Parts with the same answer keep their place to each other."""
    return part["group"] if part["group"] in ("Body", "Steering") else "Wheels"


def middle(parts):
    box = points(parts)
    return (box.min(0) + box.max(0)) / 2


def quad(corners, material):
    """A flat panel; corners go round it as seen from the front."""
    corners = np.asarray(corners, float)
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    normal /= np.linalg.norm(normal)
    uv = [[0, 1], [1, 1], [1, 0], [0, 0]]
    return {"names": ["panel"], "material": material, "vertices": np.hstack([corners, np.tile(normal, (4, 1)), uv]), "faces": np.array([[0, 1, 2], [0, 2, 3]])}


def wheel_figures(tyres):
    """Wheel dimensions for the game, measured on the tyres."""
    box = {n: (points(p).min(0), points(p).max(0)) for n, p in tyres.items()}
    size = {n: high - low for n, (low, high) in box.items()}
    hub = {n: (low + high) / 2 for n, (low, high) in box.items()}
    return {
        "radius": round(float(np.mean([s[1] for s in size.values()]) / 2), 4),
        "front_z": round(float(hub["LF"][2]), 4), "rear_z": round(float(hub["LR"][2]), 4),
        "front_half_track": round(float(abs(hub["LF"][0])), 4), "rear_half_track": round(float(abs(hub["LR"][0])), 4),
        "front_width": round(float(size["LF"][0]), 3), "rear_width": round(float(size["LR"][0]), 3),
    }, hub


def save(output, key, name, physics, writer):
    body = writer.data()
    manifest = {"schema": 1, "base": "cr-f1", "name": name, "physics": physics}
    with zipfile.ZipFile(output / (key + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo("car.json", FIXED_TIME), json.dumps(manifest, indent=1))
        z.writestr(zipfile.ZipInfo("body.glb", FIXED_TIME), body)
    print(key, "%.1f MB" % (len(body) / 1e6), {k: physics[k] for k in list(physics)[:7]})


# --- GT car ---------------------------------------------------------------

GT_FILE = "race_car_01.glb"
# Height of the wheel centres below the chassis origin once the car has settled.
GT_HUB = 0.285
# Typical figures of a GT3 class car, not data of a real model.
GT_PHYSICS = {
    "mass": 1350, "cg": [0, -0.199, 0.12], "front_lat_grip": 0.99, "rear_lat_grip": 1.1, "body_inertia": [1950, 2200, 620],
    "collision_size": [1.8, 0.55, 4.4], "floor_offset": 0.4,
    "wheel_inertia": 1.9, "rest": 0.32, "droop": 0.12,
    "spring": [90000, 90000, 98000, 98000], "damper": [6200, 6200, 6800, 6800], "arb": [22000, 14000],
    "gears": [2.9, 2.1, 1.65, 1.35, 1.13, 0.96], "final_drive": 3.9, "efficiency": 0.92,
    "engine_inertia": 0.2, "idle_rpm": 1300, "redline_rpm": 8500,
    "rpm_points": [1000, 2500, 4000, 5500, 6500, 7500, 8500],
    "torque_points": [260, 390, 500, 550, 545, 500, 430],
    "clutch_capacity": 900, "brake_total": 12500, "brake_front": 0.6,
    "asphalt_mu": 1.55, "curb_mu": 1.1, "load_sensitivity": 0.12, "reference_load": 3400,
    "drive": "RWD", "drs_enabled": False, "steering_lock_deg": 32,
    "aero_model": "BODY", "aero_body_area": 1.05, "aero_drag": 1.0,
    "aero_front_area": 1.1, "aero_rear_area": 1.6, "aero_side_area": 1.6,
}
# Areas with brand names, in pixels of the 2048 textures: tyre maker on the
# windscreen band and tyres, the race organiser above the start numbers.
GT_BRANDS = {
    "GLASS": [[(900, 1150), (1040, 1150), (1040, 1850), (900, 1850)]],
    "BODY": [[(657, 242), (779, 234), (782, 263), (657, 270)], [(1291, 831), (1320, 834), (1320, 950), (1291, 953)], [(1786, 1500), (1813, 1502), (1806, 1625), (1780, 1623)]],
    "TIRE": [[(260, 1610), (560, 1610), (560, 1800), (260, 1800)], [(1160, 1610), (1740, 1610), (1740, 1800), (1160, 1800)]],
}
# Longest side of the stored textures: colour, then the other maps.
GT_SIZES = {"GLASS": (1024, 512), "CHASSIS": (1024, 512), "BODY": (2048, 1024), "INTERIOR": (2048, 1024), "TIRE": (1024, 1024), "WHEEL": (1024, 1024)}


def gt_material(source, old, out):
    name = old["name"]
    colour_size, other_size = GT_SIZES[name]
    pbr, new = old["pbrMetallicRoughness"], {"name": name, "doubleSided": True, "pbrMetallicRoughness": {}}

    def texture(info, size, colour=False):
        image = source.image(info["index"])
        # The tyre maker is also embossed, so all tyre maps are cleaned.
        for area in GT_BRANDS.get(name, []) if colour or name == "TIRE" else []:
            ImageDraw.Draw(image).polygon(area, fill=image.getpixel(area[0]))
        return out.texture(image.resize((size, size), Image.LANCZOS), 88)

    new["pbrMetallicRoughness"]["baseColorTexture"] = texture(pbr["baseColorTexture"], colour_size, True)
    shared = texture(pbr["metallicRoughnessTexture"], other_size)
    new["pbrMetallicRoughness"]["metallicRoughnessTexture"] = shared
    if "occlusionTexture" in old:
        new["occlusionTexture"] = dict(shared)
    new["normalTexture"] = texture(old["normalTexture"], other_size)
    if "alphaMode" in old:
        new["alphaMode"] = old["alphaMode"]
    out.doc["materials"].append(new)


def build_gt(folder, output):
    source, credit = open_source(folder / GT_FILE)
    parts = source.parts()
    for part in parts:
        part["label"] = part["names"][-2].rsplit("_n3d", 1)[0]
    turn_around(parts)
    tyres = {c: [p for p in parts if p["label"] == "Tire_" + c] for c in CORNERS}
    front, rear = middle(tyres["LF"]), middle(tyres["LR"])
    move(parts, [0, -GT_HUB - front[1], -(front[2] + rear[2]) / 2])
    figures, hubs = wheel_figures(tyres)

    # The radio aerials are thinner than the simplification step.
    for part in [p for p in parts if p["label"] == "Chassis-PlasticBlack"]:
        label, low, high = pieces(part)
        part.update(subset(part, high[label][:, 1] < 0.58))

    # The steering wheel is spread over the interior meshes: take the loose
    # pieces around its coloured buttons.
    centre = middle([p for p in parts if "SteeringWheel" in p["label"] and "Gold" not in p["label"]])
    steering = []
    for part in [p for p in parts if p["label"].startswith("Interior")]:
        label, low, high = pieces(part)
        inside = ((low > centre - [0.17, 0.12, 0.10]) & (high < centre + [0.17, 0.13, 0.06])).all(1)
        mask = inside[label]
        if mask.any():
            steering.append(subset(part, mask))
            part.update(subset(part, ~mask))
    pivot = middle(steering)
    cloud = points([p for p in steering if "Alcantara" in p["label"]]) - pivot
    axis = np.linalg.svd(cloud[::7] - cloud[::7].mean(0), full_matrices=False)[2][2]
    axis *= np.sign(axis[2])
    tilt = float(np.arctan2(-axis[1], axis[2]))

    # Calipers must not spin. The rear ones stay on the car; the front ones
    # would not follow the steering, so they are left out.
    wheels = {c: tyres[c] + [p for p in parts if p["label"].startswith("Wheel_" + c) and "Caliper" not in p["label"]] for c in CORNERS}
    moving = {id(p) for group in wheels.values() for p in group}
    body = [p for p in parts if id(p) not in moving and "F_Caliper" not in p["label"] and len(p["faces"])]
    groups = [("Body", p) for p in body] + [("Steering", p) for p in steering] + [(c, p) for c in CORNERS for p in wheels[c]]
    for group, part in groups:
        part["group"] = group

    def scale(part):
        name = part["label"]
        if name.startswith("Body") or part["group"] == "Steering":
            return 0.5
        return 2.0 if name.startswith("Chassis") or "Headlight" in name or "HeadLight" in name else 1.0

    glassy = [i for i, m in enumerate(source.doc["materials"]) if m.get("alphaMode") in ("BLEND", "MASK")]
    shown = drop_hidden([p for _, p in groups], lambda p: p["material"] in glassy, pivot + [0.0, 0.25, 0.54], turning)
    small = fit_budget(shown, 99000, scale, normal_weight=0.05)
    out = Writer(credit)
    for old in source.doc["materials"]:
        gt_material(source, old, out)
    out.doc["materials"].append({"name": "MIRROR_GLASS", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.55, 0.6, 1], "metallicFactor": 1, "roughnessFactor": 0.05}})
    glass = len(out.doc["materials"]) - 1
    out.doc["materials"].append({"name": "DISPLAY", "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.03, 1], "metallicFactor": 0, "roughnessFactor": 0.4}})
    out.node("Body", [p for p in small if p["group"] == "Body"])
    out.node("CarraceImportedSteering", [p for p in small if p["group"] == "Steering"], pivot, tilt)
    out.marker("CarraceCameraEYES", pivot + [0.0, 0.25, 0.54])
    for c in CORNERS:
        out.node("CarraceWheel_WHEEL_" + c, [p for p in small if p["group"] == c], hubs[c])
    print("  steering", pivot.round(3), "tilt %.1f" % np.degrees(tilt))
    mirrors = [p for p in parts if p["label"] == "Body-Mirrors"]
    for side, name in ((-1, "left"), (1, "right")):
        cloud = points(mirrors)
        cloud = cloud[np.sign(cloud[:, 0]) == side]
        low, high = cloud.min(0), cloud.max(0)
        print("  mirror", name, low.round(3), high.round(3))
        inset = (high - low) * [0.12, 0.14, 0]
        a, b, z = low + inset, high - inset, high[2] + 0.002
        out.node("CarraceMirrorGlass_" + name, [quad([[a[0], a[1], z], [b[0], a[1], z], [b[0], b[1], z], [a[0], b[1], z]], glass)])
    # The dashboard has a hole where its screen belongs; the game draws one there.
    out.node("CarraceWheelLCD", [quad([[-0.431, 0.001, -0.418], [-0.285, 0.001, -0.418], [-0.285, 0.090, -0.447], [-0.431, 0.090, -0.447]], glass + 1)])
    save(output, "car-gt3-race-car-01", "GT3 Race Car 01", {**figures, **GT_PHYSICS}, out)


# --- Formula car ----------------------------------------------------------

FORMULA_FILE = "2026_formula_1_car.glb"
# The original is drawn too small: this gives real tyres of 0.72 m.
FORMULA_SCALE = 1.16
FORMULA_HUB = 0.243
FLAT = {  # name: colour, metallic, roughness
    "CARBON": ((0.012, 0.013, 0.015), 0.1, 0.38), "TIRE": ((0.011, 0.011, 0.012), 0.0, 0.85), "STEEL": ((0.32, 0.33, 0.35), 0.9, 0.35),
    "RED": ((0.6, 0.01, 0.01), 0.0, 0.3), "SEAT": ((0.02, 0.02, 0.024), 0.0, 0.9), "GRIP_RUBBER": ((0.015, 0.015, 0.016), 0.0, 0.95),
    "MIRROR_GLASS": ((0.5, 0.55, 0.6), 1.0, 0.05), "DISPLAY": ((0.02, 0.02, 0.03), 0.0, 0.4), "BUTTON_GREEN": ((0.02, 0.5, 0.08), 0.0, 0.4),
    "BUTTON_YELLOW": ((0.75, 0.5, 0.02), 0.0, 0.4), "BUTTON_BLUE": ((0.02, 0.15, 0.7), 0.0, 0.4),
}
SOURCE_MATERIAL = {0: "BODYPAINT", 2: "RED", 3: "STEEL", 5: "SEAT", 6: "RAINLIGHT", 7: "TIRE", 8: "CARBON", 10: "RAINLIGHT"}
# Panels that are carbon in the original and look better in the car's colours.
PAINTED = ("Body466", "Body467", "Body524")
DENSE = ("Body19", "Body260", "Body447")
# The paint is one picture seen from the side: it covers z -3..3 m, y -0.5..1 m.
SIDE = (-3.0, 6.0, -0.5, 1.5)


def side_paint():
    """Own colours: the upper half is the left side of the car, the lower half the right one."""
    big = 2
    width, half = 2048 * big, 512 * big
    picture = Image.new("RGB", (width, half * 2))

    def at(z, y):
        return ((z - SIDE[0]) / SIDE[1] * width, (1 - (y - SIDE[2]) / SIDE[3]) * half)

    for right in (0, 1):
        side = Image.new("RGB", (width, half), (12, 22, 58))
        draw = ImageDraw.Draw(side)
        slant = 0.55
        for start, end, colour in ((-3.2, -2.05, (240, 74, 28)), (-2.02, -1.94, (244, 246, 250)), (0.55, 1.05, (240, 74, 28)), (1.10, 1.18, (244, 246, 250)), (1.24, 3.4, (240, 74, 28))):
            draw.polygon([at(start - slant / 2, -0.5), at(end - slant / 2, -0.5), at(end + slant, 1.0), at(start + slant, 1.0)], fill=colour)
        font = ImageFont.load_default(size=int(0.22 / SIDE[3] * half))
        label = Image.new("L", (width // 8, half // 2))
        ImageDraw.Draw(label).text((label.width // 2, label.height // 2), "26", font=font, fill=255, anchor="mm")
        if right:
            label = label.transpose(Image.FLIP_LEFT_RIGHT)
        x, y = at(2.33, 0.30)
        side.paste((244, 246, 250), (int(x - label.width / 2), int(y - label.height / 2)), label)
        picture.paste(side, (0, half * right))
    return picture.resize((2048, 1024), Image.LANCZOS)


def paint_uv(part):
    """Look the colour up from the side, separately for the two sides of the car."""
    out = []
    right = part["vertices"][part["faces"], 0].mean(1) > 0
    for mask, offset in ((~right, 0.0), (right, 0.5)):
        if mask.any():
            half = subset(part, mask)
            half["vertices"] = half["vertices"].copy()
            v = np.clip(1 - (half["vertices"][:, 1] - SIDE[2]) / SIDE[3], 0.002, 0.998)
            half["vertices"][:, 6] = (half["vertices"][:, 2] - SIDE[0]) / SIDE[1]
            half["vertices"][:, 7] = offset + v / 2
            out.append(half)
    return out


def solid(outline, depth, material, centre=(0, 0, 0)):
    """An outline in the XY plane given thickness along Z."""
    outline = np.asarray(outline, float)
    n, corners, faces = len(outline), [], []
    for z, facing in ((depth / 2, 1), (-depth / 2, -1)):
        base = len(corners)
        corners += [[x, y, z, 0, 0, facing, 0, 0] for x, y in outline]
        fan = [[base, base + i, base + i + 1] for i in range(1, n - 1)]
        faces += fan if facing > 0 else [f[::-1] for f in fan]
    for i in range(n):
        a, b = outline[i], outline[(i + 1) % n]
        normal = np.array([b[1] - a[1], a[0] - b[0]])
        normal /= np.linalg.norm(normal)
        base = len(corners)
        corners += [[*a, depth / 2, *normal, 0, 0, 0], [*a, -depth / 2, *normal, 0, 0, 0], [*b, -depth / 2, *normal, 0, 0, 0], [*b, depth / 2, *normal, 0, 0, 0]]
        faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    corners = np.array(corners)
    corners[:, :3] += centre
    return {"names": ["own"], "material": material, "vertices": corners, "faces": np.array(faces)}


def rounded(width, height, power=4, steps=28):
    angle = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([np.sign(c) * abs(c) ** (2 / power) * width / 2, np.sign(s) * abs(s) ** (2 / power) * height / 2], 1)


def steering_wheel(index, pivot, tilt):
    """The original has none. A plain one of our own: plate, grips, buttons and a frame for the screen."""
    parts = [solid(rounded(0.20, 0.135), 0.022, index["CARBON"]), solid(rounded(0.128, 0.078, 8), 0.006, index["STEEL"], (0, 0.022, 0.012))]
    for side in (-1, 1):
        parts.append(solid(rounded(0.036, 0.15, 3), 0.036, index["GRIP_RUBBER"], (0.115 * side, 0.0, 0.004)))
        for row, name in enumerate(("BUTTON_GREEN" if side < 0 else "RED", "BUTTON_BLUE", "BUTTON_YELLOW")):
            parts.append(solid(rounded(0.013, 0.013, 2, 12), 0.008, index[name], (0.081 * side, 0.045 - 0.025 * row, 0.013)))
        parts.append(solid(rounded(0.022, 0.022, 2, 16), 0.012, index["STEEL"], (0.035 * side, -0.043, 0.014)))
    parts.append(solid(rounded(0.05, 0.05, 2, 16), 0.12, index["CARBON"], (0, 0, -0.07)))
    screen = quad([[-0.058, -0.012, 0.0162], [0.058, -0.012, 0.0162], [0.058, 0.056, 0.0162], [-0.058, 0.056, 0.0162]], index["DISPLAY"])
    c, s = np.cos(tilt), np.sin(tilt)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    for part in parts + [screen]:
        part["vertices"][:, :3] = part["vertices"][:, :3] @ turn.T + pivot
        part["vertices"][:, 3:6] = part["vertices"][:, 3:6] @ turn.T
    return parts, screen


def build_formula(folder, output):
    source, credit = open_source(folder / FORMULA_FILE)
    parts = source.parts()
    for part in parts:
        part["label"] = part["names"][-2]
        part["vertices"][:, :3] *= FORMULA_SCALE
    turn_around(parts)
    halves = []
    for part in parts:
        side = part["vertices"][part["faces"], 0].mean(1) > 0
        halves += [subset(part, mask) for mask in (~side, side) if mask.any()]
    tyres = {}
    for corner, label, right in (("LF", "Body433", 0), ("RF", "Body433", 1), ("LR", "Body391", 0), ("RR", "Body391", 1)):
        tyres[corner] = [p for p in halves if p["label"] == label and (p["vertices"][:, 0].mean() > 0) == right]
    front, rear = middle(tyres["LF"]), middle(tyres["LR"])
    move(halves, [0, -FORMULA_HUB - front[1], -(front[2] + rear[2]) / 2])
    figures, hubs = wheel_figures(tyres)

    # What turns with a wheel is round about its axle.
    for part in halves:
        part["group"] = "Body"
        low, high = part["vertices"][:, :3].min(0), part["vertices"][:, :3].max(0)
        size = (high - low)[1:]
        for corner in CORNERS:
            near = abs((low + high)[1:] / 2 - hubs[corner][1:]).max() < 0.02 and np.sign(low[0] + high[0]) == np.sign(hubs[corner][0])
            if near and size.min() > 0.05 and abs(size[0] - size[1]) < 0.03 and low[0] * high[0] > 0:
                part["group"] = corner
    print("  wheel parts", sorted({p["label"] for p in halves if p["group"] != "Body"}))

    out = Writer(credit)
    index = {}
    index["BODYPAINT"] = len(out.doc["materials"])
    out.doc["materials"].append({"name": "BODYPAINT", "pbrMetallicRoughness": {"baseColorTexture": out.texture(side_paint(), 92), "metallicFactor": 0.15, "roughnessFactor": 0.28}, "doubleSided": True})
    for name, (colour, metal, rough) in FLAT.items():
        index[name] = len(out.doc["materials"])
        out.doc["materials"].append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*colour, 1], "metallicFactor": metal, "roughnessFactor": rough}, "doubleSided": True})
    index["RAINLIGHT"] = len(out.doc["materials"])
    out.doc["materials"].append({"name": "RAINLIGHT", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.01, 0.01, 1], "metallicFactor": 0}, "emissiveFactor": [0.7, 0.01, 0.01]})

    for part in halves:
        name = SOURCE_MATERIAL.get(part["material"], "CARBON")
        if part["label"] in PAINTED:
            name = "BODYPAINT"
        if part["group"] != "Body" and part["label"] in ("Body391", "Body433"):
            name = "TIRE"
        part["material"] = index[name]
        part["vertices"][:, 6:] = 0

    def scale(part):
        return 0.45 if part["material"] == index["BODYPAINT"] else 1.0

    # Three palm-sized parts have 340 000 triangles that do not form a proper
    # surface. They would use up the budget, so they get a coarser method.
    dense = [coarse(p, 700) for p in halves if p["label"] in DENSE]
    shown = drop_hidden([p for p in halves if p["label"] not in DENSE], lambda p: False, np.array(FORMULA_EYE), turning)
    small = fit_budget(shown, 93000, scale, normal_weight=0.05) + dense
    body = []
    for part in [p for p in small if p["group"] == "Body"]:
        body += paint_uv(part) if part["material"] == index["BODYPAINT"] else [part]
    out.node("Body", body)
    pivot, tilt = np.array(FORMULA_WHEEL), np.radians(-20)
    wheel, screen = steering_wheel(index, pivot, tilt)
    out.node("CarraceImportedSteering", wheel, pivot, tilt)
    out.marker("CarraceCameraEYES", np.array(FORMULA_EYE))
    for c in CORNERS:
        out.node("CarraceWheel_WHEEL_" + c, [p for p in small if p["group"] == c], hubs[c])
    out.node("CarraceWheelLCD", [screen])
    for side, name in ((-1, "left"), (1, "right")):
        housing = points([p for p in halves if p["label"] == "Body186" and np.sign(p["vertices"][:, 0].mean()) == side])
        low, high = housing.min(0) + [0.02, 0.012, 0], housing.max(0) - [0.02, 0.012, 0]
        # The housing is swept back, so the glass follows its rear edge.
        a, b = (housing[abs(housing[:, 0] - x) < 0.03, 2].max() + 0.003 for x in (low[0], high[0]))
        out.node("CarraceMirrorGlass_" + name, [quad([[low[0], low[1], a], [high[0], low[1], b], [high[0], high[1], b], [low[0], high[1], a]], index["MIRROR_GLASS"])])
    save(output, "car-formula-26", "Formula 26", figures, out)


FORMULA_WHEEL = (0.0, 0.17, -0.42)
FORMULA_EYE = (0.0, 0.42, 0.08)


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    build_gt(source, output)
    build_formula(source, output)


if __name__ == "__main__":
    main()
