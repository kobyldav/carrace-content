"""Build the Rowan Park track package from the author's GLB.

Usage: python tools/build_rowan_park.py <realistic_race_track_rowan_park.glb> <output.zip>

The full 4.1 km layout is used. The author's hidden collider becomes the walls,
the road, kerb, grass and gravel meshes become the tagged driving surfaces, and
the lap line is read from the lengthwise edges of the road mesh. Needs numpy,
scipy, networkx, Pillow and meshoptimizer.
"""
import json
import struct
import sys
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter1d

from glb_car import Source, Writer, fit_budget, subset, weld

CREDIT = "Rowan Park by RCC Design, CC BY 4.0, https://sketchfab.com/3d-models/realistic-race-track-rowan-park-434c19500bb5463bb87a67d4986ecaa3 , changed"
RIDE = 0.62
STEP = 3.0
# Mean brightness of the driven asphalt; the source is as pale as concrete.
ASPHALT_TONE = 92
# source material: (new name, longest texture side, triangle budget, cell in metres, alpha, roughness)
# The names tell the game which surface it is looking at. Its asphalt shader
# (rain, rubber, grain) only takes over a material with roughness 1.
LOOK = {
    "ROWAN_PARK_OUTER_TERRAIN": ("OUTER_LAND", 1024, None, 4000, None, 1.0),
    "ROWAN_PARK_ROAD": ("ASPHALT", 1024, None, 200, None, 1.0),
    "RADIOTOWER": ("RADIO_TOWER", 128, None, 4000, None, 0.5),
    "ROWAN_PARK_GARAGES": ("GARAGES", 1024, 24000, 200, None, 0.9),
    "ROWAN_PARK_WHITE_LINES": ("WHITELINE_MARKINGS", 1024, None, 200, "BLEND", 0.8),
    "ROWAN_PARK_GRASS_A": ("GRASS_A", 1024, None, 200, None, 1.0),
    "ROWAN_PARK_GRASS_B": ("GRASS_B", 1024, None, 400, None, 1.0),
    "ROWAN_PARK_GRAVEL": ("GRAVEL", 1024, None, 200, None, 1.0),
    "ROWAN_PARK_EDGES": ("GRAVEL_EDGE_DECAL", 1024, None, 200, "BLEND", 1.0),
    "ROWAN_PARK_ASPHALT_PLAIN": ("ASPHALT_PLAIN", 1024, None, 400, None, 1.0),
    "ROWAN_PARK_CONCRETE": ("CONCRETE", 512, None, 400, None, 0.9),
    "CONCRETE_SLAB": ("CONCRETE_SLAB", 512, 2000, 400, None, 0.9),
    "ARMCO": ("ARMCO", 1024, 70000, 200, None, 0.5),
    "SAFETY_WALL": ("SAFETY_BARRIER", 1024, 16000, 200, "MASK", 0.95),
    "TYRE_WALL": ("TYRE_BARRIER", 1024, 60000, 200, None, 0.8),
    "TRACK_PROPS": ("TRACK_PROPS", 1024, 24000, 200, None, 0.85),
    "ROWAN_PARK_CLUBHOUSE": ("CLUBHOUSE", 1024, 14000, 300, None, 0.9),
    "ROWAN_PARK_HANGAR": ("HANGAR", 512, None, 400, None, 0.75),
    "SPONSORS": ("SPONSOR_BOARDS", 1024, None, 400, None, 0.8),
    "ROWAN_PARK_TREES": ("TREES", 1024, None, 200, "MASK", 1.0),
    "ROWAN_PARK_TREES_WALL": ("TREES_FAR", 1024, None, 4000, "MASK", 1.0),
    "AMBULANCE": ("AMBULANCE", 512, 4000, 400, None, 0.7),
    "material": ("LOADER", 512, 12000, 400, None, 0.8),
    "TRUCK": ("LORRY", 512, 6000, 400, None, 0.7),
    "MOTORHOME": ("CAMPER", 512, 6000, 400, None, 0.7),
    "CARS": ("PARKED_CARS", 1024, 30000, 400, None, 0.6),
}
# The game lays its own rubber, and the collider is not meant to be seen.
UNUSED = {"ROWAN_PARK_SKIDMARKS", "COLLIDER"}
# Centre of the pit lane as x, z. It leaves the road before the start straight.
PIT_LANE = [(-108, 3.5), (-103, 5.3), (-96.7, 6.5), (-88, 7.2), (-72, 7.4), (-38.7, 7.5), (3, 8.1), (35, 8.5), (70, 8.9),
            (130, 8.8), (170, 9.2), (228, 9.5), (253, 9.3), (262, 8.5), (270, 7.5)]
BOX_OFFSET = 3.8


def source_image(source, material):
    return source.image(source.doc["materials"][material]["pbrMetallicRoughness"]["baseColorTexture"]["index"])


def road_material(name):
    """The road atlas also holds the kerbs; each gets its own material."""
    return "KERB" if "CURBS" in name else "ASPHALT"


def bleed(image):
    """Colour the see-through texels like their neighbours, so edges get no dark rim."""
    rgba = np.asarray(image, float)
    alpha = rgba[..., 3:] / 255
    colour, weight = rgba[..., :3] * alpha, alpha.copy()
    out = rgba[..., :3].copy()
    empty = alpha[..., 0] < 0.5
    for radius in (2, 6, 20, 80):
        channels = [Image.fromarray(np.uint8(colour[..., i])).filter(ImageFilter.GaussianBlur(radius)) for i in range(3)]
        share = np.asarray(Image.fromarray(np.uint8(weight[..., 0] * 255)).filter(ImageFilter.GaussianBlur(radius)), float) / 255
        known = empty & (share > 0.03)
        out[known] = np.stack([np.asarray(c, float) for c in channels], -1)[known] / share[known][:, None]
        empty &= ~known
    out[empty] = (rgba[..., :3] * alpha).sum((0, 1)) / alpha.sum()
    return Image.fromarray(np.uint8(np.clip(np.dstack([out, rgba[..., 3]]), 0, 255)), "RGBA")


def asphalt(image):
    """The lower half of the road atlas, with the main surface toned down."""
    w, h = image.size
    pixels = np.asarray(image.crop((0, h // 2, w, h)), float)
    main = pixels[len(pixels) // 2:]
    main -= main.mean((0, 1)) - ASPHALT_TONE
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))


def shrink(image, longest):
    ratio = longest / max(image.size)
    return image.resize([max(4, round(s * ratio)) for s in image.size], Image.LANCZOS) if ratio < 1 else image


def boards(image, name="Rowan Park"):
    """Two boards imitate well-known liveries. They get the name of the circuit instead."""
    name = name.upper()
    image = image.convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
    w, h = image.size
    draw = ImageDraw.Draw(image)
    for (x0, y0, x1, y1), back, front, lines in [
        ((0.5, 0.3215, 1.0, 0.6415), "#17324d", "#ffffff", name.split()),
        ((0.0, 0.7945, 1.0, 0.8955), "#c8641e", "#ffffff", [name]),
    ]:
        draw.rectangle((x0 * w, y0 * h, x1 * w, y1 * h), fill=back)
        size = (y1 - y0) * h / len(lines) * (0.6 if len(lines) == 1 else 0.5)
        # Long names are set smaller, so they stay on the board.
        size *= min(1, 0.9 * (x1 - x0) * w / max(ImageFont.load_default(size).getlength(line) for line in lines))
        font = ImageFont.load_default(size)
        for i, line in enumerate(lines):
            draw.text(((x0 + x1) / 2 * w, (y0 + (y1 - y0) * (i + 0.5) / len(lines)) * h), line, font=font, fill=front, anchor="mm")
    return image.transpose(Image.FLIP_TOP_BOTTOM)


def cells(part, size):
    """Split by position, so the game can skip what is out of view."""
    centre = part["vertices"][part["faces"], :3].mean(1)
    key = np.floor(centre[:, [0, 2]] / size).astype(int)
    for cell in np.unique(key, axis=0):
        yield f"{cell[0]}_{cell[1]}", subset(part, (key == cell).all(1))


def merge(parts):
    offsets = np.cumsum([0] + [len(p["vertices"]) for p in parts])
    return {"vertices": np.vstack([p["vertices"] for p in parts]), "faces": np.vstack([p["faces"] + o for p, o in zip(parts, offsets)])}


class TrackWriter(Writer):
    def __init__(self):
        super().__init__(CREDIT)
        self.doc["nodes"][0]["name"] = "Track"

    def mesh(self, name, part, material=None):
        vertices = part["vertices"].astype(np.float32)
        position = vertices[:, :3].copy()
        attributes = {"POSITION": self.accessor(position, "VEC3", 34962, min=position.min(0).tolist(), max=position.max(0).tolist())}
        primitive = {"attributes": attributes, "indices": self.accessor(part["faces"].astype(np.uint32).reshape(-1), "SCALAR", 34963)}
        if material is not None:
            attributes["NORMAL"] = self.accessor(vertices[:, 3:6].copy(), "VEC3", 34962)
            attributes["TEXCOORD_0"] = self.accessor(vertices[:, 6:8].copy(), "VEC2", 34962)
            primitive["material"] = material
        self.doc["meshes"].append({"name": name, "primitives": [primitive]})
        self.doc["nodes"].append({"name": name, "mesh": len(self.doc["meshes"]) - 1})
        self.doc["nodes"][0]["children"].append(len(self.doc["nodes"]) - 1)


def lap_line(road):
    """The closed lap, midway between the two lengthwise edges next to the middle of the road."""
    vertices = road["vertices"]
    points, index = np.unique(vertices[:, :3].round(2), axis=0, return_inverse=True)
    index = index.reshape(-1)
    loops = []
    for low in (0.838, 0.869):
        inside = (vertices[:, 7] > low) & (vertices[:, 7] < low + 0.012)
        graph = nx.Graph()
        for face in road["faces"]:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                if inside[a] and inside[b] and index[a] != index[b]:
                    graph.add_edge(int(index[a]), int(index[b]))
        lap = max(nx.connected_components(graph), key=len)
        loops.append(points[[a for a, _ in nx.find_cycle(graph.subgraph(lap))]])
    left, right = loops
    near = np.linalg.norm(left[:, None, [0, 2]] - right[None, :, [0, 2]], axis=2).argmin(1)
    line = (left + right[near]) / 2
    start = np.argmin(np.hypot(line[:, 0] - 184, line[:, 2] - 1))
    line = np.roll(line, -start, axis=0)
    if line[5, 0] < line[0, 0]:
        line = np.roll(line[::-1], 1, axis=0)
    closed = np.vstack([line, line[:1]])
    travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    at = np.linspace(0, travelled[-1], int(travelled[-1] / STEP), endpoint=False)
    line = np.stack([np.interp(at, travelled, closed[:, i]) for i in range(3)], 1)
    line[:, [0, 2]] = gaussian_filter1d(line[:, [0, 2]], 1.0, axis=0, mode="wrap")
    return line, at, travelled[-1]


def ground(part, x, z):
    points = part["vertices"]
    return float(points[np.argmin(np.hypot(points[:, 0] - x, points[:, 2] - z)), 1])


def main():
    source = Source(Path(sys.argv[1]))
    parts = source.parts()
    kinds = [m["name"] for m in source.doc["materials"]]
    unknown = set(kinds) - set(LOOK) - UNUSED
    assert not unknown, unknown
    named = lambda *keys: merge([p for p in parts if p["names"][-1].startswith(keys)])

    writer, total = TrackWriter(), 0
    for index, kind in enumerate(kinds):
        if kind in UNUSED:
            continue
        name, longest, budget, cell, alpha, rough = LOOK[kind]
        group = [p for p in parts if p["material"] == index]
        image = source_image(source, index)
        if kind == "SPONSORS":
            image = boards(image)
        if alpha:
            image = bleed(shrink(image.convert("RGBA"), longest))
        else:
            image = shrink(image.convert("RGB"), longest)
        if budget:
            print(name)
            group = fit_budget(group, budget, limit=0.3)
        textures = {name: writer.texture(image, 88)}
        split = {name: group}
        if kind == "ROWAN_PARK_ROAD":
            split = {"ASPHALT": [], "KERB": []}
            textures = {"KERB": textures[name], "ASPHALT": writer.texture(shrink(asphalt(source_image(source, index)), longest), 88)}
            for p in group:
                split[road_material(p["names"][-1])].append(p)
            split["ASPHALT"] = [{**p, "vertices": p["vertices"] * [1, 1, 1, 1, 1, 1, 1, 2] - [0, 0, 0, 0, 0, 0, 0, 1]} for p in split["ASPHALT"]]
        for name, group in split.items():
            material = {"name": name, "doubleSided": True, "pbrMetallicRoughness": {
                "baseColorTexture": textures[name], "metallicFactor": 0.0, "roughnessFactor": rough}}
            if alpha:
                material["alphaMode"] = alpha
                if alpha == "MASK":
                    material["alphaCutoff"] = 0.4
            writer.doc["materials"].append(material)
            for key, piece in cells(weld(merge(group)), cell):
                writer.mesh(f"{name}_{key}", piece, len(writer.doc["materials"]) - 1)
                total += len(piece["faces"])

    road = named("TERRAIN_ROAD_MAIN")
    solid = TrackWriter()
    for tag, keys in {
        "asphalt_road": ("TERRAIN_ROAD_MAIN", "TERRAIN_PITLANE"), "curb_kerbs": ("TERRAIN_CURBS",),
        "runoff_paved": ("TERRAIN_CONCRETE", "sideroad", "TERRAIN_UNDERPASS"),
        # The game has no gravel tag for tracks; grass is the closest slow surface.
        "grass_land": ("TERRAIN_GRASS_A", "TERRAIN_GRASS_B"), "grass_gravel": ("TERRAIN_GRAVEL_ROWAN",), "barrier_walls": ("COLLIDER",),
    }.items():
        part = named(*keys)
        part["vertices"] = np.hstack([part["vertices"][:, :3], np.zeros((len(part["vertices"]), 5))])
        solid.mesh("COL_" + tag, weld(part))

    line, at, length = lap_line(road)
    lane = struct.pack("<iiii", 7, len(line), 0, 0)
    for i, p in enumerate(line):
        lane += struct.pack("<ffffi", *p, at[i], i)
    # The front grid slot is on the right side of the road, 5 m before the line.
    spawn = [184.0, round(ground(road, 184, 2.2) + RIDE, 3), 2.2]
    paved = named("TERRAIN_ROAD_MAIN", "TERRAIN_PITLANE")
    xs = np.arange(PIT_LANE[0][0], PIT_LANE[-1][0] + 0.1, 6.0)
    middle = lambda x: float(np.interp(x, *zip(*PIT_LANE)))
    place = lambda x, z: [round(float(x), 2), round(ground(paved, x, z) + RIDE, 2), round(z, 2)]
    boxes = [place(x, middle(x) + BOX_OFFSET) for x in np.arange(29.0, 175.0, 12.0)]
    pit = {"line": [place(x, middle(x)) for x in xs], "box": place(101.0, middle(101.0)), "half_width": 3.5, "boxes": boxes}
    info = {
        "schema": 1, "name": "Rowan Park", "author": "RCC Design", "source": "Sketchfab", "source_format": "glb",
        "source_rights": "CC BY 4.0", "spawn": spawn, "forward": [1.0, 0.0, 0.0], "length_m": round(length, 1), "pit": pit,
        "mobile_profile": "static-1024-hd-v1", "texture_max_px": 1024, "visual_triangles": total,
    }
    with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("track.json", json.dumps(info, indent=1))
        z.writestr("visual.glb", writer.data())
        z.writestr("physics.glb", solid.data())
        z.writestr("fast_lane.ai", lane)
    print(f"{total} triangles, {len(writer.doc['meshes'])} meshes, lap {length:.0f} m, spawn {spawn}, {Path(sys.argv[2]).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
