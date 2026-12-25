"""Put sponsor boards into a finished circuit package.

Usage: python tools/add_slots.py <package.zip> <circuit key> <output.zip>

Finds the barriers in physics.glb, then places bridges over the straights, rows of
boards outside the corners and towers behind them, where nothing else stands.
The material and node names are what the game looks for (see sponsors/README.md).
"""
import json
import struct
import sys
import zipfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import scenery as sc
from build_rowan_park import merge

SHAPES = {"8:1": (1024, 128), "4:1": (1024, 256), "1:1": (512, 512)}
ROW, HIGH = 6.0, 1.5
SOFT = ("GRASS", "GRAVEL", "ASPHALT", "WHITELINE", "KERB", "OUTER", "SEA", "RUBBER", "RUNOFF")


def split(data):
    size = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + size]), data[28 + size:]


def triangles(doc, blob, want):
    out = []
    for node in doc["nodes"]:
        if "mesh" not in node or not want(node["name"]):
            continue
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            a, b = (doc["accessors"][i] for i in (p["attributes"]["POSITION"], p["indices"]))
            va, vb = (doc["bufferViews"][x["bufferView"]] for x in (a, b))
            start, stride = va.get("byteOffset", 0) + a.get("byteOffset", 0), va.get("byteStride", 12)
            raw = np.frombuffer(blob, np.uint8, (a["count"] - 1) * stride + 12, start)
            xyz = np.lib.stride_tricks.as_strided(raw, (a["count"], 12), (stride, 1)).copy().view("<f4")
            kind = {5125: "<u4", 5123: "<u2"}[b["componentType"]]
            out.append(xyz[np.frombuffer(blob, kind, b["count"], vb.get("byteOffset", 0) + b.get("byteOffset", 0)).reshape(-1, 3)])
    return np.concatenate(out).astype(float)


class Track:
    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            self.files = {n: z.read(n) for n in z.namelist()}
        self.info = json.loads(self.files["track.json"])
        self.doc, self.blob = split(self.files["visual.glb"])
        solid = split(self.files["physics.glb"])
        lane = self.files["fast_lane.ai"]
        count = struct.unpack("<4i", lane[:16])[1]
        self.line = np.array([struct.unpack("<3f", lane[16 + 20 * i:28 + 20 * i]) for i in range(count)], float)
        flat = self.line[:, [0, 2]]
        self.step = np.hypot(*(np.roll(flat, -1, 0) - flat).T).mean()
        way = np.roll(flat, -2, 0) - np.roll(flat, 2, 0)
        self.ahead = way / np.hypot(*way.T)[:, None]
        self.right = np.c_[-self.ahead[:, 1], self.ahead[:, 0]]
        heading = np.unwrap(np.arctan2(self.ahead[:, 1], self.ahead[:, 0]))
        self.bend = gaussian_filter1d(np.angle(np.exp(1j * (np.roll(heading, -2) - np.roll(heading, 2)))) / (4 * self.step), 3, mode="wrap")
        walls = triangles(*solid, lambda n: n.startswith("COL_barrier") and "tyres" not in n)
        ends = np.concatenate([walls[:, [0, 1]], walls[:, [1, 2]], walls[:, [2, 0]]])
        ends = ends[np.hypot(*(ends[:, 0] - ends[:, 1])[:, [0, 2]].T) > 0.3]
        self.wall_a, self.wall_b, self.wall_y = ends[:, 0][:, [0, 2]], ends[:, 1][:, [0, 2]], ends[:, :, 1].mean(1)
        # Between city walls there is no ground behind the barrier.
        self.street = self.info.get("source_format") == "KN5"
        self.ground = triangles(*solid, lambda n: "barrier" not in n)
        self.ground_tree = cKDTree(self.ground.mean(1)[:, [0, 2]])
        things = triangles(self.doc, self.blob, lambda n: not n.startswith(SOFT + ("ARMCO", "TYRE", "1WALL", "3ROAD", "1KERB", "1XTRA", "1ROAD")))
        samples = np.concatenate([things.reshape(-1, 3), things.mean(1), (things[:, 0] + things[:, 1]) / 2, (things[:, 1] + things[:, 2]) / 2])
        self.things, self.things_tree = samples, cKDTree(samples[:, [0, 2]])

    def edge(self, i, side):
        """Distance from the middle of the road to the first barrier on one side."""
        p, d = self.line[i, [0, 2]], self.right[i] * side
        near = np.abs(self.wall_y - self.line[i, 1]) < 12
        a, b = self.wall_a[near] - p, self.wall_b[near] - p
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        s = b - a
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(a, s) / cross(d, s)
            u = cross(a, d) / cross(d, s)
        good = (u >= 0) & (u <= 1) & (t > 4)
        return t[good].min() if good.any() else None

    def height(self, x, z):
        near = self.ground[self.ground_tree.query([x, z], k=60)[1]]
        a, b, c = near[:, 0], near[:, 1], near[:, 2]
        area = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
        area[np.abs(area) < 1e-9] = 1e9
        u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / area
        v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / area
        good = (u > -1e-6) & (v > -1e-6) & (u + v < 1 + 1e-6)
        return float((u * a[:, 1] + v * b[:, 1] + (1 - u - v) * c[:, 1])[good].max()) if good.any() else None

    def clear(self, x, z, reach, low, high):
        found = self.things[self.things_tree.query_ball_point([x, z], reach)]
        return not ((found[:, 1] > low) & (found[:, 1] < high)).any()


def place(track):
    slots, frames = {}, []
    n = len(track.line)
    metres = lambda i: int(round(i * track.step / 10) * 10)
    index = lambda m: int(round(m / track.step))
    calm = np.array([np.abs(track.bend[np.arange(i - index(30), i + index(30)) % n]).max() for i in range(n)])

    # Bridges: on the straightest places, well apart, away from the start lights.
    spots = []
    for i in np.argsort(np.round(calm, 4), kind="stable"):
        apart = lambda j, m: min((i - j) % n, (j - i) % n) * track.step > m
        if calm[i] > 1 / 350 or len(spots) == 4 or not apart(0, 90) or not all(apart(j, n * track.step / 7) for j in spots):
            continue
        left, right = track.edge(i, -1), track.edge(i, 1)
        if left is None or right is None or max(left, right) > 21:
            continue
        left, right = left + 1.0, right + 1.0
        across = np.arange(-left - 1, right + 1.1, 2.0)
        points = track.line[i, [0, 2]] + track.right[i] * across[:, None]
        y = track.line[i, 1]
        if not all(track.clear(*p, 3.0, y + 5.5, y + 9.5) for p in points) or not all(track.clear(*p, 1.6, y + 0.3, y + 9) for p in points[[0, 1, -2, -1]]):
            continue
        spots.append(int(i))
        yaw = np.arctan2(-track.ahead[i, 1], track.ahead[i, 0])
        x, z = track.line[i, [0, 2]] + track.right[i] * (right - left) / 2
        for pieces in sc.gantry(left + right).values():
            frames.extend(sc.moved(p, x, y, z, yaw) for p in pieces)
        wide, shift, nodes = min(20.0, left + right), -(right - left) / 2, []
        for side, turn in ((-1.16, 1), (1.16, -1)):
            a, b = shift - turn * wide / 2, shift + turn * wide / 2
            face = [[side, 6.25, a], [side, 6.25, b], [side, 6.25 + wide / 8, b], [side, 6.25 + wide / 8, a]]
            nodes.append(sc.moved(sc.quads([face], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), x, y, z, yaw))
        slots[f"bridge_{len(spots)}"] = {"shape": "8:1", "place": f"Bridge {metres(i)} m after the start", "nodes": nodes}

    # Rows: outside each corner, then along the longest straights.
    corners = []
    sharp = np.abs(track.bend) > 1 / 260
    for i in np.flatnonzero(sharp & ~np.roll(sharp, 1)):
        length = next(k for k in range(1, n) if not sharp[(i + k) % n])
        turn = np.sign(track.bend[(i + np.arange(length)) % n].sum())
        corners.append((length * track.step, "corner", (i - index(20)) % n, length + index(50), -turn))
    straight = [(calm[(i + np.arange(index(160))) % n].max(), "straight", int(i), index(200), 1 if k % 2 else -1) for k, i in enumerate(range(index(60), n - index(220), index(130)))]
    runs = sorted(corners, reverse=True)[:9] + sorted(straight)[:12]
    used, boards = np.zeros((n, 2), bool), 0
    for _, kind, first, length, side in runs:
        if boards >= 9:
            break
        parts, backs = [], []
        for k in range(0, length, max(1, int(np.ceil(7.6 / track.step)))):
            i = (first + k) % n
            far = track.edge(i, side)
            if far is None or used[i, int(side > 0)]:
                continue
            p = track.line[i, [0, 2]] + track.right[i] * side * (far + 1.0)
            # Turn the board along the barrier itself.
            q = [track.edge((i + s) % n, side) for s in (-1, 1)]
            if None in q or abs(q[1] - q[0]) > 6:
                continue
            q0, q1 = (track.line[(i + s) % n, [0, 2]] + track.right[(i + s) % n] * side * d for s, d in zip((-1, 1), q))
            along = (q1 - q0) / max(np.hypot(*(q1 - q0)), 1e-6)
            face = np.array([-along[1], along[0]])
            face = face if face @ (track.line[i, [0, 2]] - p) > 0 else -face
            read = np.array([face[1], -face[0]])
            y = track.height(*p)
            y = track.line[i, 1] if y is None and track.street else y
            if y is None or abs(y - track.line[i, 1]) > 6 or not all(track.clear(*(p + read * o), 1.0, y + 1.0, y + 2.9) for o in (-2.4, 0, 2.4)):
                continue
            if parts and min(np.hypot(*(p - o)) for o in backs) < ROW + 0.6:
                continue
            backs.append(p)
            base, a, c = y + 1.2, p - read * ROW / 2, p + read * ROW / 2
            front = np.array([[a[0], base, a[1]], [c[0], base, c[1]], [c[0], base + HIGH, c[1]], [a[0], base + HIGH, a[1]]])
            parts.append(sc.quads([front], [[[0, 1], [1, 1], [1, 0], [0, 0]]]))
            frames.append(sc.quads([(front - [face[0] * 0.05, 0, face[1] * 0.05])[::-1]], [[[0, 0], [1.5, 0], [1.5, 0.4], [0, 0.4]]]))
            for foot in (a + read * 0.6 - face * 0.12, c - read * 0.6 - face * 0.12):
                frames.append(sc.moved(sc.block([-0.05, -0.4, -0.05], [0.05, 2.2, 0.05]), foot[0], y, foot[1]))
            for s in range(-2, 3):
                used[(i + s) % n, int(side > 0)] = True
        if len(parts) >= 5:
            boards += 1
            nodes = [merge(parts[i:i + 13]) for i in range(0, len(parts), 13)]
            word = "Boards outside the corner" if kind == "corner" else "Boards beside the road"
            slots[f"boards_{boards}"] = {"shape": "4:1", "place": f"{word} {metres(first)} m after the start", "nodes": nodes}

    # Towers behind the barrier of the tightest corners.
    towers = 0
    for i in sorted((c[2] + c[3] // 2 for c in corners), key=lambda i: -np.abs(track.bend[i % n])):
        if towers == 2:
            break
        i %= n
        side = -np.sign(track.bend[i]) or 1
        far = track.edge(i, side)
        if far is None:
            continue
        p = track.line[i, [0, 2]] + track.right[i] * side * (far + 7)
        y = track.height(*p)
        if y is None or not track.clear(*p, 4.5, y + 0.5, y + 14):
            continue
        towers += 1
        look = np.arctan2(*(track.line[(i - index(60)) % n, [0, 2]] - p))
        for piece in (sc.block([-0.35, -2, -0.9], [0.35, 8, -0.3]), sc.block([-3.15, 6.85, -0.5], [3.15, 13.15, -0.02], bottom=True)):
            frames.append(sc.moved(piece, p[0], y, p[1], look))
        face = [[-3, 7, 0.01], [3, 7, 0.01], [3, 13, 0.01], [-3, 13, 0.01]]
        slots[f"tower_{towers}"] = {"shape": "1:1", "place": f"Tower at the corner {metres(i)} m after the start", "nodes": [sc.moved(sc.quads([face], [[[0, 1], [1, 1], [1, 0], [0, 0]]]), p[0], y, p[1], look)]}
    return slots, merge(frames)


def write(track, key, slots, frame, output):
    """Append the boards to the scene; everything already in it stays byte for byte."""
    old = track.doc
    # Continue the old document: new buffer views start behind the old data.
    pieces = []

    def view(data, target=None):
        start = sum(map(len, pieces)) + len(blob)
        v = {"buffer": 0, "byteOffset": start, "byteLength": len(data)}
        if target:
            v["target"] = target
        old["bufferViews"].append(v)
        pieces.append(data + b"\0" * (-len(data) % 4))
        return len(old["bufferViews"]) - 1

    blob = track.blob[: old["buffers"][0]["byteLength"]]
    blob += b"\0" * (-len(blob) % 4)

    def rows(array, kind, target, **extra):
        old["accessors"].append({"bufferView": view(array.tobytes(), target), "componentType": 5125 if array.dtype == np.uint32 else 5126, "count": array.size if kind == "SCALAR" else len(array), "type": kind, **extra})
        return len(old["accessors"]) - 1

    def texture(image):
        from io import BytesIO
        data = BytesIO()
        image.save(data, "JPEG", quality=88)
        old["images"].append({"bufferView": view(data.getvalue()), "mimeType": "image/jpeg"})
        entry = {"source": len(old["images"]) - 1}
        if "samplers" in old:
            entry["sampler"] = 0
        old["textures"].append(entry)
        return {"index": len(old["textures"]) - 1}

    def add(name, part, material):
        v = part["vertices"].astype(np.float32)
        p = v[:, :3].copy()
        attributes = {"POSITION": rows(p, "VEC3", 34962, min=p.min(0).tolist(), max=p.max(0).tolist()), "NORMAL": rows(v[:, 3:6].copy(), "VEC3", 34962), "TEXCOORD_0": rows(v[:, 6:8].copy(), "VEC2", 34962)}
        old["meshes"].append({"name": name, "primitives": [{"attributes": attributes, "indices": rows(part["faces"].astype(np.uint32).reshape(-1), "SCALAR", 34963), "material": material}]})
        old["nodes"].append({"name": name, "mesh": len(old["meshes"]) - 1})
        # Our packages have one root; the game's own converter puts every mesh into the scene.
        (old["nodes"][0]["children"] if "children" in old["nodes"][0] else old["scenes"][0]["nodes"]).append(len(old["nodes"]) - 1)
        return len(part["faces"])

    def material(name, picture, both):
        old["materials"].append({"name": name, "doubleSided": both, "pbrMetallicRoughness": {"baseColorTexture": picture, "metallicFactor": 0.0, "roughnessFactor": 0.7}})
        return len(old["materials"]) - 1

    total = add("BOARD_FRAMES", frame, material("BOARD_FRAMES", texture(sc.cladding((112, 118, 126))()), True))
    pictures = {}
    for name, s in slots.items():
        if s["shape"] not in pictures:
            pictures[s["shape"]] = texture(sc.neutral_banner(*SHAPES[s["shape"]]))
        m = material(f"CarraceBanner_{name}", pictures[s["shape"]], False)
        for i, part in enumerate(s["nodes"]):
            total += add(f"CarraceBanner_{name}_{i}", part, m)
    blob += b"".join(pieces)
    old["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(old, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    track.files["visual.glb"] = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    track.info.update(key=key, banners=[{"slot": k, "shape": s["shape"], "place": s["place"]} for k, s in slots.items()])
    track.info["visual_triangles"] = track.info.get("visual_triangles", 0) + total
    track.files["track.json"] = json.dumps(track.info, indent=1).encode()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in track.files.items():
            z.writestr(name, data)
    return total


def main():
    track = Track(sys.argv[1])
    if track.info.get("banners"):
        sys.exit("This package already has boards")
    slots, frame = place(track)
    total = write(track, sys.argv[2], slots, frame, sys.argv[3])
    print(f"{sys.argv[2]}: {len(slots)} slots, {total} triangles added")
    for name, s in slots.items():
        print("  ", name, s["shape"], len(s["nodes"]), s["place"])


if __name__ == "__main__":
    main()
