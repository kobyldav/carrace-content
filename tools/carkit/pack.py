"""From parts to the package the game reads: car.json and body.glb."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from . import sponsors, textures
from .field import rotation
from .part import join, mirrored, placed, tidy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glb_car import Writer, fit_budget, simplify, weld  # noqa: E402

LICENCE = "kobyldav, CC BY 4.0"
# name: colour, metallic, roughness, then options: tex (key of the pictures), tile (metres per picture), alpha, glow
LOOK = {
    "BODYPAINT": ((.42, .44, .47), 0, .24), "BODYPAINT_SECOND": ((.02, .02, .022), 0, .25), "BODYPAINT_THIRD": ((.02, .02, .022), 0, .25), "GAP": ((.004, .004, .004), 0, .95),
    "GLASS_FRONT": ((.03, .04, .045), 0, .04, {"alpha": .14}), "GLASS_SIDE": ((.03, .04, .045), 0, .04, {"alpha": .22}), "GLASS_REAR": ((.02, .025, .03), 0, .05, {"alpha": .45}),
    "LENS_GLASS": ((.6, .65, .7), 0, .03, {"alpha": .16}), "TAILLIGHT": ((.55, .01, .01), 0, .18, {"glow": (.25, .004, .004)}), "BRAKE_LIGHT": ((.6, .01, .01), 0, .18), "LIGHT_WHITE": ((.88, .9, .95), .1, .12, {"glow": (.55, .58, .62)}), "LIGHT_AMBER": ((.9, .35, .02), 0, .2), "LAMP_DARK": ((.02, .02, .022), .3, .35),
    "PLAID": ((1, 1, 1), 0, .95, {"tex": "plaid", "tile": .30}), "LENS_WHITE": ((.60, .58, .58), 0, .15), "BLACK": ((.004, .004, .004), 0, .95), "LINER": ((.010, .010, .011), 0, .95), "TRIM": ((1, 1, 1), 0, .62, {"tex": "plastic", "tile": .06}), "TRIM_GLOSS": ((.010, .010, .011), 0, .10, {"both": True}), "CARBON_FIBER": ((1, 1, 1), .1, .22, {"tex": "carbon", "tile": .055}), "GRILLE_MESH": ((1, 1, 1), .2, .5, {"tex": "mesh", "tile": .055}),
    "RIM": ((.45, .30, .10), .85, .28), "LOCK": ((.5, .02, .02), .6, .3), "DISC_BRAKE": ((1, 1, 1), .75, .38, {"tex": "disc"}), "DISC_EDGE": ((.10, .10, .11), .6, .5), "DISC_BELL": ((.12, .12, .125), .8, .4), "CALIPER": ((.70, .48, .02), .1, .28),
    "CHROME": ((.62, .62, .64), 1, .12), "WOOD": ((.21, .075, .022), 0, .35), "STEEL": ((.45, .45, .47), 1, .34), "EXHAUST_STEEL": ((.42, .39, .36), 1, .22), "MIRROR_GLASS": ((.55, .6, .65), 1, .03),
    "TIRE_TREAD": ((1, 1, 1), 0, .9, {"tex": "tread"}), "TIRE_SIDEWALL": ((1, 1, 1), 0, .82, {"tex": "sidewall"}),
    "HEADLINER": ((1, 1, 1), 0, .97, {"tex": "suede", "tile": .10}), "DOOR_PANEL": ((1, 1, 1), 0, .66, {"tex": "leather", "tile": .12}), "DASH": ((1, 1, 1), 0, .66, {"tex": "leather", "tile": .12}), "CONSOLE": ((1, 1, 1), 0, .5, {"tex": "plastic", "tile": .06}), "LEATHER": ((1, 1, 1), 0, .52, {"tex": "leather", "tile": .12}), "LEATHER_SECOND": ((.30, .02, .02), 0, .5),
    "ALCANTARA": ((1.0, 1.0, 1.0), 0, .97, {"tex": "suede", "tile": .10}), "ALCANTARA_RIM": ((.9, .9, .9), 0, .97, {"tex": "suede", "tile": .08}), "CARPET": ((1, 1, 1), 0, 1, {"tex": "carpet", "tile": .10}),
    "STRIPE": ((.55, .02, .02), 0, .6), "STITCH": ((.42, .02, .02), 0, .8), "BELT": ((.42, .012, .015), 0, .75), "CAGE": ((.36, .02, .02), .2, .3), "SPOKE": ((.10, .10, .11), .8, .36), "PEDAL": ((.55, .55, .57), 1, .38), "RUBBER": ((.012, .012, .012), 0, .9),
    "CAGE_WHITE": ((.62, .63, .64), 0, .55), "SUEDE_DASH": ((1, 1, 1), 0, .97, {"tex": "suede", "tile": .10}), "RIM_SECOND": ((.02, .02, .022), .5, .3), "SEAT_ACCENT": ((.5, .3, .02), 0, .9), "WOOD": ((.10, .04, .015), 0, .3), "SATIN_TRIM": ((.35, .35, .37), .9, .3),
    "SWITCH": ((.022, .022, .024), 0, .45), "SWITCH_RED": ((.55, .02, .02), 0, .4), "SWITCH_BLUE": ((.02, .10, .5), 0, .4), "SWITCH_GREEN": ((.02, .35, .06), 0, .4), "SWITCH_YELLOW": ((.75, .52, .02), 0, .4), "KNOB": ((.03, .03, .032), .3, .4), "LABEL_WHITE": ((.85, .85, .85), 0, .6), "LED_OFF": ((.05, .05, .055), 0, .2),
    "GAUGE_FACE": ((1, 1, 1), 0, .5, {"tex": "gauge", "glow_tex": .55}), "GAUGE_SPEED": ((1, 1, 1), 0, .5, {"tex": "gauge_speed", "glow_tex": .55}), "GAUGE_SMALL": ((1, 1, 1), 0, .5, {"tex": "gauge_small", "glow_tex": .5}), "CLOCK_FACE": ((1, 1, 1), 0, .5, {"tex": "clock", "glow_tex": .25}), "NEEDLE_RED": ((.85, .05, .02), 0, .5, {"glow": (.6, .03, .01)}),
    "DISPLAY": ((.01, .012, .015), 0, .2), "SCREEN_MAP": ((1, 1, 1), 0, .2, {"tex": "screen_map", "glow_tex": .9}), "SCREEN_CAR": ((1, 1, 1), 0, .2, {"tex": "screen_car", "glow_tex": .9}), "SPEAKER": ((1, 1, 1), .4, .5, {"tex": "speaker"}), "BADGE_DECAL": ((1, 1, 1), .3, .3, {"tex": "badge", "cut": True, "glow_tex": .35}), "SCRIPT_DECAL": ((1, 1, 1), .2, .4, {"tex": "script", "cut": True}), "SPONSORS": ((1, 1, 1), 0, .4, {"tex": "sponsors", "cut": True}),
}
# Short names used while modelling; the finished names carry the words the game looks for.
RENAME = {"LENS": "LENS_GLASS", "MESH": "GRILLE_MESH", "DISC": "DISC_BRAKE", "EXHAUST": "EXHAUST_STEEL", "GAUGE": "GAUGE_FACE", "CLOCK": "CLOCK_FACE", "NEEDLE": "NEEDLE_RED", "BADGE": "BADGE_DECAL", "SCRIPT": "SCRIPT_DECAL"}
# How much coarser than the paint a part may become.
SCALE = {"HEADLINER": 1.6, "CAGE_WHITE": 2, "SUEDE_DASH": 2.5, "DOOR_PANEL": 3, "CARPET": 6, "LINER": 7, "BLACK": 5, "GAP": 5, "STEEL": 3, "RUBBER": 3, "BELT": 2.5, "ALCANTARA": 2, "LEATHER": 2, "DASH": 2.5, "CONSOLE": 2.5, "CAGE": 2.5, "GRILLE_MESH": 4, "DISC_BELL": 3, "DISC_EDGE": 2, "LOCK": 2, "CALIPER": 2.5, "TRIM": 2, "TIRE_TREAD": 1.3, "TIRE_SIDEWALL": 1.3, "SWITCH": 2.5, "CHROME": 2, "SPEAKER": 3, "STITCH": 3}


def pictures(car):
    """All textures: key -> (colour, normal or None)."""
    d = getattr(car, "PICTURES", {})
    out = {
        "carbon": textures.carbon(), "suede": textures.suede(), "leather": textures.leather(), "plastic": textures.plastic(), "carpet": textures.carpet(), "mesh": textures.grille(style=d.get("grille", "hex")),
        "tread": textures.tread(d.get("tread", "semi")), "sidewall": textures.sidewall(*d.get("tyre", ("VARGO", "275/35 R20"))), "disc": (textures.disc(ceramic=d.get("ceramic", False), holes=d.get("drilled", True)), None),
        "clock": (textures.clock(), None), "speaker": (textures.speaker(), None), "screen_map": (textures.screen_map(), None), "screen_car": (textures.screen_car(), None),
    }
    for key, value in d.items():
        if hasattr(value, "convert"):
            out[key] = (value, None)
    return out


def compression(p):
    front = p["mass"] * 9.81 * (p["rear_z"] - p["cg"][2]) / (p["rear_z"] - p["front_z"]) * .5
    rear = p["mass"] * 9.81 * .5 - front
    return front / p["spring"][0], rear / p["spring"][2]


def ride(p):
    """Height of the car's origin above the ground when it stands."""
    return p["radius"] + p["rest"] - sum(compression(p)) / 2


def set_cg(p, height):
    """Turn a real centre-of-mass height into the number the game wants."""
    front = np.clip((p["rear_z"] - p["cg"][2]) / (p["rear_z"] - p["front_z"]), 0, 1)
    a, b = compression(p)
    p["cg"][1] = round(float(height - p["rest"] - p["radius"] + b + (a - b) * front), 4)
    return p


def ready(p):
    name = RENAME.get(p["material"], p["material"])
    p = {**p, "material": name, "label": name}
    tile = (LOOK[name][3] if len(LOOK[name]) > 3 else {}).get("tile")
    v = p["vertices"].copy()
    if tile:
        if not np.ptp(v[:, 6:8]):
            from .solid import box_uv
            v = None
            p = box_uv(p)
            v = p["vertices"]
        v[:, 6:8] /= tile
    elif "tex" not in (LOOK[name][3] if len(LOOK[name]) > 3 else {}):
        v[:, 6:8] = 0
    return {**p, "vertices": v}


def readable(p):
    """Lettering on the mirrored tyres runs the right way again."""
    if p["material"] == "TIRE_SIDEWALL":
        p["vertices"][:, 6] *= -1
    return p


def model(car, cell=.006, log=print):
    """All groups of the car, in the modelling frame."""
    skin = car.bodywork(cell)
    field = skin.field
    half, whole = car.fittings(field)
    body = [ready(tidy(p) if len(p["faces"]) > 4000 else p) for p in skin.finish(mirror=False)]
    # Large panels become one piece with their other half, so that the middle is simplified as one surface.
    large = [p for p in body if len(p["faces"]) > 4000]
    body = [p for p in body if len(p["faces"]) <= 4000] + [ready(p) for p in half]
    body += [mirrored(p) for p in body] + [join([p, mirrored(p)]) for p in large] + [ready(p) for p in whole]
    wheels, still = car.wheels()
    body += [q for p in still for q in (ready(p), mirrored(ready(p)))]
    inside = car.cockpit(field)
    groups = {"Body": body + [ready(p) for p in inside["parts"]], "Steering": [ready(p) for p in inside["wheel"]]}
    for name, (parts, at) in wheels.items():
        groups[name] = [ready(p) for p in parts]
    return groups, wheels, inside


def write(car, path, cell=.006, budget=92000, test_slots=False, looks=None):
    groups, wheels, inside = model(car, cell)
    # Glass of the mirrors leaves the body: the game shows the view behind in it.
    side_glass = [p for p in groups["Body"] if p["material"] == "MIRROR_GLASS"]
    groups["Body"] = [p for p in groups["Body"] if p["material"] != "MIRROR_GLASS"]
    flat = [{**p, "home": g, "turning": g in ("LF", "LR")} for g, parts in groups.items() for p in parts]
    # The wheels are written twice, so they count double: simplify them on their own.
    wheel_parts = [p for p in flat if p["turning"]]
    rest = [p for p in flat if not p["turning"]]
    scale = lambda p: SCALE.get(p["material"], 1.0)
    share = getattr(car, "WHEEL_TRIANGLES", 11000)
    wheel_parts = fit_budget(wheel_parts, share, scale, normal_weight=.012)
    count = sum(len(p["faces"]) for p in wheel_parts) * 2
    slots = getattr(car, "SPONSORS", [])
    # Reflections show the smallest dent in the large painted panels, so shading counts most there.
    glossy = lambda p: .06 if p["material"].startswith("BODYPAINT") and len(p["faces"]) > 4000 else .02
    rest = fit_budget(rest, budget - count, scale, normal_weight=glossy)
    out, index = Writer(LICENCE), {}
    pics = pictures(car)
    made = {}
    look = {**LOOK, **getattr(car, "LOOK", {}), **(looks or {})}

    def material(name):
        if name in index:
            return index[name]
        colour, metal, rough, *more = look[name]
        # The game gives its clear varnish only to paint without metal in it.
        metal = 0 if name.startswith("BODYPAINT") else metal
        more = more[0] if more else {}
        doc = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*colour, more.get("alpha", 1)], "metallicFactor": metal, "roughnessFactor": rough}}
        if "tex" in more:
            key = more["tex"]
            if key not in made:
                colour_map, normal = pics[key]
                made[key] = (out.texture(colour_map), out.texture(normal) if normal is not None else None)
            doc["pbrMetallicRoughness"]["baseColorTexture"] = made[key][0]
            if made[key][1]:
                doc["normalTexture"] = made[key][1]
            if "glow_tex" in more:
                doc["emissiveTexture"], doc["emissiveFactor"] = made[key][0], [more["glow_tex"]] * 3
        if "glow" in more:
            doc["emissiveFactor"] = list(more["glow"])
        if more.get("alpha", 1) < 1:
            doc["alphaMode"], doc["doubleSided"] = "BLEND", True
        if more.get("both"):
            doc["doubleSided"] = True
        if more.get("cut"):
            doc["alphaMode"], doc["alphaCutoff"] = "MASK", .5
        index[name] = len(out.doc["materials"])
        out.doc["materials"].append(doc)
        return index[name]

    def ids(parts):
        return [{**p, "material": material(p["material"])} for p in parts]

    up = ride(car.PHYSICS)
    down = lambda parts: [placed(p, (0, -up, 0)) for p in parts]
    out.node("Body", ids(down([p for p in rest if p["home"] == "Body"])))
    at, tilt = np.array(car.WHEEL_AT) - [0, up, 0], -np.radians(car.WHEEL_TILT)
    turn = rotation(x=-car.WHEEL_TILT)
    steering = [placed(p, at, turn) for p in rest if p["home"] == "Steering"]
    out.node("CarraceImportedSteering", ids(steering), at, tilt)
    out.marker("CarraceCameraEYES", np.array(car.EYE) - [0, up, 0])
    for name, (_, hub) in wheels.items():
        own = [p for p in wheel_parts if p["home"] == name]
        for group, side in ((name, 1), (name.replace("L", "R", 1), -1)):
            parts = own if side == 1 else [readable(mirrored(p)) for p in own]
            spot = hub * [side, 1, 1] - [0, up, 0]
            out.node("CarraceWheel_WHEEL_" + group, ids([placed(p, spot) for p in parts]), spot)
    for p in side_glass + [ready(inside["mirror"])] * (inside.get("mirror") is not None):
        x = p["vertices"][:, 0].mean()
        out.node("CarraceMirrorGlass_" + ("center" if abs(x) < .3 else "left" if x < 0 else "right"), ids(down([p])))
    if inside.get("lcd"):
        lcd = ready(inside["lcd"])
        if inside.get("lcd_on_wheel"):
            out.node("CarraceWheelLCD", ids([placed(lcd, at, turn)]), at, tilt)
            nodes = out.doc["nodes"]
            nodes[0]["children"].remove(len(nodes) - 2)
            nodes[len(nodes) - 2].update(translation=[0, 0, 0], rotation=[0, 0, 0, 1])
            next(n for n in nodes if n["name"] == "CarraceImportedSteering")["children"].append(len(nodes) - 2)
        else:
            out.node("CarraceWheelLCD", ids(down([lcd])))
    dials = {"needles": [], "leds": [], "items": []}
    for i, n in enumerate(inside.get("needles", [])):
        spot = n["at"] - [0, up, 0]
        lean = np.arctan2(n["turn"][2, 1], n["turn"][2, 2])
        out.node("CarraceNeedle_%d" % i, ids([placed(ready(p), spot, n["turn"]) for p in n["parts"]]), spot, lean)
        dials["needles"].append({"id": i, "kind": n["kind"], "zero": n["zero"], "step": n["step"], "min": n["min"], "max": n["max"]})
    for i, n in enumerate(inside.get("leds", [])):
        out.node("CarraceLED_%d_0" % i, ids([placed(ready(p), at, turn) if n.get("on_wheel") else placed(ready(p), (0, -up, 0)) for p in n["parts"]]))
        dials["leds"].append({"id": i, "rpm": n["rpm"], "blink": n.get("blink", 0), "hz": n.get("hz", 0), "color": n["color"]})
    doc = {"schema": 1, "base": "cr-f1", "name": car.NAME, "key": car.KEY}
    # On the bodywork only, as it is after simplifying.
    ground = [p for p in rest if p["home"] == "Body" and p["material"] not in ("LINER", "GAP")]
    emblems = getattr(car, "EMBLEMS", [])
    if emblems:
        surface, marks = sponsors.Surface(ground), []
        for kind, centre, way, width, turned in emblems:
            picture = pics[look[kind][3]["tex"]][0]
            p = sponsors.place(surface, np.array(centre, float), np.array(way, float), width, turned, picture.width / picture.height, [0, 0, *picture.size], picture.size, grid=.03, name=kind)
            if p is not None:
                marks.append({**p, "material": kind})
        out.node("Emblems", ids(down(marks)))
    if slots:
        decals, places = sponsors.build(slots, ground)
        from PIL import Image
        blank = Image.new("RGBA", (4, 4), (255, 255, 255, 0))
        pics["sponsors"] = (sponsors.numbered(slots) if test_slots else blank, None)
        decals["home"] = "Body"
        decals = weld(decals)
        out.node("CarraceSponsors", ids(down([decals])))
        doc["sponsor_places"] = places
        print("  sponsor places: %d, %d triangles" % (len(slots), len(decals["faces"])))
    doc["engine_sound"] = car.SOUND
    doc["steering_ratio"] = car.RATIO
    doc["instruments"] = dials
    doc["physics"] = car.PHYSICS
    data = out.data()
    total = sum(out.doc["accessors"][q["indices"]]["count"] // 3 for m in out.doc["meshes"] for q in m["primitives"])
    v = np.vstack([p["vertices"][:, :3] for p in rest])
    print("  %d triangles, %.2f MB, size %s" % (total, len(data) / 1e6, np.round(np.ptp(v, axis=0), 2)))
    if total > 100000:
        raise SystemExit("over the triangle limit")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in (("car.json", json.dumps(doc, indent=1).encode()), ("body.glb", data)):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), content, zipfile.ZIP_DEFLATED)
    return path


def quick(parts, path, eye=None):
    """Unlabelled model with plain colours, to look at shapes."""
    out, index = Writer("test"), {}
    rows = []
    for p in parts:
        name = RENAME.get(p["material"], p["material"])
        if name not in index:
            colour, metal, rough, *more = LOOK[name]
            more = more[0] if more else {}
            if "tex" in more:
                colour = (.05, .05, .055)
            index[name] = len(out.doc["materials"])
            out.doc["materials"].append({"name": name, "doubleSided": True, **({"alphaMode": "BLEND"} if "alpha" in more else {}), "pbrMetallicRoughness": {"baseColorFactor": [*colour, more.get("alpha", 1)], "metallicFactor": metal, "roughnessFactor": rough}})
        rows.append({**p, "material": index[name]})
    out.node("Body", rows)
    if eye is not None:
        out.marker("CarraceCameraEYES", eye)
    Path(path).write_bytes(out.data())


def main():
    """python -m carkit.pack <car> <zip> [cell] [slots]"""
    import importlib
    import time
    start = time.time()
    car = importlib.import_module("carkit.cars." + sys.argv[1])
    write(car, sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else .006, test_slots="slots" in sys.argv)
    print("  %.0f s" % (time.time() - start))


if __name__ == "__main__":
    main()
