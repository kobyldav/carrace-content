"""Turn two Sketchfab race cars into car packages for the game.

Usage: python tools/build_sketchfab_cars.py <folder with the downloaded .glb files> <output folder>

Both are CC BY 4.0. The files carry the author, licence and source in their
glTF header, which this script checks. Copies with that header are in the
Objaverse data set (https://huggingface.co/datasets/allenai/objaverse).
Needs numpy and Pillow.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from glb_car import Source, Writer, subset

WHEELS = ("WHEEL_LF", "WHEEL_RF", "WHEEL_LR", "WHEEL_RR")
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def plain_tyres(image):
    """The tyre walls carry a tyre maker's name. Paint that strip one colour."""
    image = image.convert("RGB")
    ImageDraw.Draw(image).rectangle([362, 388, 822, 982], fill=image.getpixel((600, 400)))
    return image


CARS = {
    "car-gp-formula": {
        "file": "9e0e706bb5344830b34c560f8819d636.glb",
        "name": "GP Formula",
        "scale": 1.0,
        "hub": 0.243,
        # The sponsor names are separate stickers with a material of their own.
        "drop_material": "Decals",
        "wheels": ("AlloysBack_low", "AlloysFront_low", "AlloysBackCovers_low", "AlloysFrontCovers_low", "Back_Tire_Rubber_low", "Front_Tire_Rubber_low"),
        "tyres": ("Back_Tire_Rubber_low", "Front_Tire_Rubber_low"),
        "steering": ("SteeringWheel_low", "Buttons_low", "BottomPads_low", "TopPads_low", "SCREEN_low", "Padels_low", "Launchnob_low"),
        "steering_axis": None,
        "eye": (0.0, 0.17, 0.52),
        "opaque": ("F1_Base",),
        "images": {0: plain_tyres},
        # Everything not listed here is the game's own formula car.
        "physics": {},
    },
    "car-classic-racer": {
        "file": "9d1d8218772f402e8f928b0d516b5289.glb",
        "name": "Classic Racer",
        # The original has no real units. This gives a 4.2 m long car.
        "scale": 0.5,
        "hub": 0.265,
        "drop_material": None,
        "wheels": ("Wheel_Forward_Left", "Wheel_Back_Left", "Wheel_Forward_Right", "Wheel_Back_Right"),
        "tyres": ("Wheel_Forward_Left", "Wheel_Back_Left", "Wheel_Forward_Right", "Wheel_Back_Right"),
        "steering": ("SteeringWheel_1_low",),
        "steering_axis": 1,
        "eye": (0.0, 0.24, 0.55),
        "opaque": (),
        "images": {},
        # Typical figures of a 1930s sports racer, not data of a real model.
        "physics": {
            "mass": 980, "cg": [0, -0.08, 0.1], "body_inertia": [1250, 1400, 330],
            "collision_size": [1.05, 0.5, 4.0], "floor_offset": 0.4,
            "wheel_inertia": 1.8, "rest": 0.32, "droop": 0.12,
            "spring": [42000, 42000, 44000, 44000], "damper": [3300, 3300, 3400, 3400], "arb": [9000, 5000],
            "gears": [2.9, 1.9, 1.35, 1.0], "final_drive": 3.7, "efficiency": 0.9,
            "engine_inertia": 0.3, "idle_rpm": 900, "redline_rpm": 5600,
            "rpm_points": [800, 1800, 2800, 3800, 4800, 5600], "torque_points": [190, 260, 305, 310, 280, 230],
            "clutch_capacity": 500, "brake_total": 6200, "brake_front": 0.6,
            "asphalt_mu": 1.12, "curb_mu": 0.9, "reference_load": 2400,
            "drive": "RWD", "drs_enabled": False, "steering_lock_deg": 33,
            "aero_model": "BODY", "aero_body_area": 0.85, "aero_drag": 1.0,
            "aero_front_area": 0.0, "aero_rear_area": 0.0, "aero_side_area": 1.2,
        },
    },
}


def named(part, names):
    return any(n in names for n in part["names"])


def build(source, spec):
    src = Source(source / spec["file"])
    header = src.doc["asset"]["extras"]
    if not header["license"].startswith("CC-BY-4.0"):
        sys.exit("Unexpected licence: " + header["license"])
    materials = src.doc["materials"]
    parts = [p for p in src.parts() if materials[p["material"]]["name"] != spec["drop_material"]]
    for part in parts:
        part["vertices"][:, :3] *= spec["scale"]
        part["pose"] = part["pose"].copy()
        part["pose"][:3, 3] *= spec["scale"]

    corners = {name: [] for name in WHEELS}
    tyres = {name: [] for name in WHEELS}
    middle_z = np.mean([p["vertices"][:, 2].mean() for p in parts if named(p, spec["tyres"])])
    for part in (p for p in parts if named(p, spec["wheels"])):
        centre = part["vertices"][part["faces"], :3].mean(1)
        for name, side in zip(WHEELS, ((-1, -1), (1, -1), (-1, 1), (1, 1))):
            keep = (np.sign(centre[:, 0]) == side[0]) & (np.sign(centre[:, 2] - middle_z) == side[1])
            if keep.any():
                piece = subset(part, keep)
                corners[name].append(piece)
                if named(part, spec["tyres"]):
                    tyres[name].append(piece["vertices"][:, :3])
    boxes = {n: (np.vstack(t).min(0), np.vstack(t).max(0)) for n, t in tyres.items()}
    hubs = {n: (low + high) / 2 for n, (low, high) in boxes.items()}
    radius = float(np.mean([(high[1] - low[1]) / 2 for low, high in boxes.values()]))
    front, rear = hubs["WHEEL_LF"], hubs["WHEEL_LR"]
    shift = np.array([0, -spec["hub"] - front[1], -(front[2] + rear[2]) / 2])
    # Hubs of both sides get the same distance from the middle.
    for part in parts:
        part["vertices"][:, :3] += shift
    for pieces in corners.values():
        for piece in pieces:
            piece["vertices"][:, :3] += shift

    out = Writer(f'"{header["title"]}" by {header["author"]}, CC BY 4.0, {header["source"]}')
    images = {}

    def texture(info):
        index = info["index"]
        if index not in images:
            image = src.image(index)
            images[index] = out.texture(spec["images"][index](image) if index in spec["images"] else image)
        return dict(images[index])

    used = sorted({p["material"] for p in parts})
    for index in used:
        old = materials[index]
        pbr = {k: texture(v) if k.endswith("Texture") else v for k, v in old.get("pbrMetallicRoughness", {}).items()}
        new = {"name": old["name"], "pbrMetallicRoughness": pbr, "doubleSided": old.get("doubleSided", False)}
        for key in ("normalTexture", "occlusionTexture"):
            if key in old:
                new[key] = texture(old[key])
        if old.get("alphaMode") == "BLEND" and old["name"] not in spec["opaque"]:
            new["alphaMode"] = "BLEND"
        out.doc["materials"].append(new)
    for part in parts + [p for pieces in corners.values() for p in pieces]:
        part["material"] = used.index(part["material"])

    steering = [p for p in parts if named(p, spec["steering"])]
    out.node("Body", [p for p in parts if not named(p, spec["wheels"]) and not named(p, spec["steering"])])
    if spec["steering_axis"] is None:
        box = steering[0]["vertices"][:, :3]
        pivot, tilt = (box.min(0) + box.max(0)) / 2, 0.0
    else:
        pivot = steering[0]["pose"][:3, 3] + shift
        axis = steering[0]["pose"][:3, spec["steering_axis"]]
        axis = axis * np.sign(axis[2]) / np.linalg.norm(axis)
        tilt = float(np.arctan2(-axis[1], axis[2]))
    out.node("CarraceImportedSteering", steering, pivot, tilt)
    out.marker("CarraceCameraEYES", pivot + spec["eye"])
    for name, pieces in corners.items():
        out.node("CarraceWheel_" + name, pieces, hubs[name] + shift)
    physics = {
        "radius": round(radius, 4), "front_z": round(float(front[2] + shift[2]), 4), "rear_z": round(float(rear[2] + shift[2]), 4),
        "front_half_track": round(float(abs(front[0])), 4), "rear_half_track": round(float(abs(rear[0])), 4),
        "front_width": round(float(np.ptp([b[0] for b in boxes["WHEEL_LF"]])), 3), "rear_width": round(float(np.ptp([b[0] for b in boxes["WHEEL_LR"]])), 3),
        **spec["physics"],
    }
    print(spec["name"], "tilt", round(np.degrees(tilt), 1), "pivot", pivot.round(3), {k: physics[k] for k in list(physics)[:7]})
    return {"schema": 1, "base": "cr-f1", "name": spec["name"], "physics": physics}, out.data()


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for key, spec in CARS.items():
        manifest, body = build(source, spec)
        with zipfile.ZipFile(output / (key + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("car.json", FIXED_TIME), json.dumps(manifest, indent=1))
            z.writestr(zipfile.ZipInfo("body.glb", FIXED_TIME), body)
        print(key, len(body))


if __name__ == "__main__":
    main()
