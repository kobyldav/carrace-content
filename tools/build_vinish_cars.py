"""Turn the vinish.dev race cars into car packages for the game.

Usage: python tools/build_vinish_cars.py <folder with the original .glb files> <output folder>

The originals come from https://vinish.dev/free-3d-models/ (CC BY 4.0). They
face +Z and stand on Y=0; the game wants -Z forward, the origin between the
axles and named wheels. Geometry, colours and textures are not changed.
"""
import json
import struct
import sys
import zipfile
from pathlib import Path

WHEELS = {
    "Wheel_FL": "CarraceWheel_WHEEL_LF",
    "Wheel_FR": "CarraceWheel_WHEEL_RF",
    "Wheel_RL": "CarraceWheel_WHEEL_LR",
    "Wheel_RR": "CarraceWheel_WHEEL_RR",
}
# "hub" is the height of the wheel centres below the chassis origin once the
# car has settled on its springs, measured in the game.
CARS = {
    "car-formula-racer": {
        "file": "formula-racer.glb",
        "name": "Formula Racer",
        "hub": 0.243,
        # Everything not listed here is the game's own formula car.
        "physics": {},
    },
    "car-gt-race-car": {
        "file": "gt-race-car.glb",
        "name": "GT Race Car",
        "hub": 0.285,
        # Typical figures of a GT3 class car, not data of a real model.
        "physics": {
            "mass": 1360, "cg": [0, -0.08, 0.1], "body_inertia": [1950, 2200, 620],
            "collision_size": [1.75, 0.55, 4.5], "floor_offset": 0.4,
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
        },
    },
}
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def read_glb(path):
    data = path.read_bytes()
    if data[:4] != b"glTF":
        sys.exit(f"{path} is not a GLB file")
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length]), data[20 + length:]


def write_glb(doc, rest):
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sIIII", b"glTF", 2, 20 + len(text) + len(rest), len(text), 0x4E4F534A) + text + rest


def wheel_width(doc, node):
    parts = doc["meshes"][node["mesh"]]["primitives"]
    spans = [doc["accessors"][p["attributes"]["POSITION"]] for p in parts]
    return max(s["max"][0] for s in spans) - min(s["min"][0] for s in spans)


def build(source, spec):
    doc, rest = read_glb(source / spec["file"])
    nodes = {n["name"]: n for n in doc["nodes"]}
    front, rear = nodes["Wheel_FL"], nodes["Wheel_RL"]
    radius, middle = front["translation"][1], (front["translation"][2] + rear["translation"][2]) / 2
    half = (front["translation"][2] - rear["translation"][2]) / 2
    physics = {
        "radius": round(radius, 4), "front_z": -round(half, 4), "rear_z": round(half, 4),
        "front_half_track": front["translation"][0], "rear_half_track": rear["translation"][0],
        "front_width": round(wheel_width(doc, front), 3), "rear_width": round(wheel_width(doc, rear), 3),
        **spec["physics"],
    }
    if "Steering_Wheel" in nodes:
        nodes["Steering_Wheel"]["name"] = "CarraceImportedSteering"
    # The game spins a named pivot and expects the wheel itself below it.
    for old, new in WHEELS.items():
        wheel = nodes[old]
        mesh = {k: wheel.pop(k) for k in ("mesh", "rotation") if k in wheel}
        doc["nodes"].append({"name": old + "_Mesh", **mesh})
        wheel.update(name=new, children=[len(doc["nodes"]) - 1])
    # Half a turn about Y, then the origin between the axles.
    doc["nodes"].append({
        "name": "Car", "children": doc["scenes"][0]["nodes"],
        "rotation": [0, 1, 0, 0], "translation": [0, -radius - spec["hub"], middle],
    })
    doc["scenes"][0]["nodes"] = [len(doc["nodes"]) - 1]
    doc["scene"] = 0
    return {"schema": 1, "base": "cr-f1", "name": spec["name"], "physics": physics}, write_glb(doc, rest)


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for key, spec in CARS.items():
        manifest, body = build(source, spec)
        with zipfile.ZipFile(output / (key + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("car.json", FIXED_TIME), json.dumps(manifest, indent=1))
            z.writestr(zipfile.ZipInfo("body.glb", FIXED_TIME), body)
        print(key, manifest["physics"])


if __name__ == "__main__":
    main()
