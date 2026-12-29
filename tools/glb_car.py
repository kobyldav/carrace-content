"""Shared helpers: flatten a GLB and write it again as a car for the game."""
import ctypes
import io
import json
import struct

import numpy as np
from PIL import Image

TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class Source:
    def __init__(self, path):
        data = path.read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        self.doc = json.loads(data[20:20 + length])
        self.bin = memoryview(data)[28 + length:]

    def view(self, index):
        view = self.doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return self.bin[start:start + view["byteLength"]], view.get("byteStride")

    def accessor(self, index):
        a = self.doc["accessors"][index]
        kind, width = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]]
        data, stride = self.view(a["bufferView"])
        rows = np.ndarray((a["count"], width), kind, data, a.get("byteOffset", 0), (stride or kind.itemsize * width, kind.itemsize))
        rows = rows.astype(np.float32 if kind.kind == "f" else np.int64)
        if a.get("normalized"):
            rows = rows / np.iinfo(kind).max
        return rows

    def image(self, texture):
        image = self.doc["images"][self.doc["textures"][texture]["source"]]
        return Image.open(io.BytesIO(self.view(image["bufferView"])[0]))

    def parts(self):
        """Every primitive in scene space: name path, material, corners as [position, normal, uv]."""
        out = []

        def walk(index, pose, names):
            node = self.doc["nodes"][index]
            pose, names = pose @ local(node), names + [node.get("name", "")]
            for prim in self.doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
                attributes = prim["attributes"]
                position = self.accessor(attributes["POSITION"]) @ pose[:3, :3].T + pose[:3, 3]
                normal = self.accessor(attributes["NORMAL"]) @ np.linalg.inv(pose[:3, :3])
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                uv = self.accessor(attributes["TEXCOORD_0"]) if "TEXCOORD_0" in attributes else np.zeros((len(position), 2))
                faces = self.accessor(prim["indices"]).reshape(-1, 3)
                if np.linalg.det(pose[:3, :3]) < 0:
                    faces = faces[:, ::-1]
                out.append({"names": names, "material": prim["material"], "pose": pose,
                            "vertices": np.hstack([position, normal, uv]), "faces": faces})
            for child in node.get("children", []):
                walk(child, pose, names)

        for root in self.doc["scenes"][self.doc.get("scene", 0)]["nodes"]:
            walk(root, np.eye(4), [])
        return out


def local(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    pose = np.eye(4)
    pose[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]) * node.get("scale", [1, 1, 1])
    pose[:3, 3] = node.get("translation", [0, 0, 0])
    return pose


def subset(part, keep):
    """The part reduced to the faces selected by a boolean mask."""
    used, faces = np.unique(part["faces"][keep], return_inverse=True)
    return {**part, "vertices": part["vertices"][used], "faces": faces.reshape(-1, 3)}


class Writer:
    def __init__(self, copyright_line):
        self.bin = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "carrace-content", "copyright": copyright_line}, "scene": 0,
            "scenes": [{"nodes": [0]}], "nodes": [{"name": "Car", "children": []}], "meshes": [], "materials": [],
            "accessors": [], "bufferViews": [], "samplers": [{"wrapS": 10497, "wrapT": 10497}], "textures": [], "images": [],
        }

    def view(self, data, target=None):
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), **({"target": target} if target else {})})
        self.bin += data
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, rows, kind, target, **extra):
        self.doc["accessors"].append({"bufferView": self.view(rows.tobytes(), target), "componentType": 5126 if rows.dtype == np.float32 else 5125, "count": len(rows), "type": kind, **extra})
        return len(self.doc["accessors"]) - 1

    def texture(self, image, quality=90):
        out = io.BytesIO()
        if image.mode in ("RGBA", "LA") and np.asarray(image.getchannel("A")).min() < 250:
            image.save(out, "PNG", optimize=True)
            mime = "image/png"
        else:
            image.convert("RGB").save(out, "JPEG", quality=quality, subsampling=0)
            mime = "image/jpeg"
        self.doc["images"].append({"bufferView": self.view(out.getvalue()), "mimeType": mime})
        self.doc["textures"].append({"sampler": 0, "source": len(self.doc["images"]) - 1})
        return {"index": len(self.doc["textures"]) - 1}

    def marker(self, name, position):
        self.doc["nodes"].append({"name": name, "translation": [float(v) for v in position]})
        self.doc["nodes"][0]["children"].append(len(self.doc["nodes"]) - 1)

    def node(self, name, parts, origin=(0, 0, 0), tilt=0.0):
        """One mesh below a named pivot. Tilt turns the pivot about X (radians), the mesh stays where it was."""
        origin = np.asarray(origin, float)
        c, s = np.cos(tilt), np.sin(tilt)
        turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        primitives = []
        for material in sorted({p["material"] for p in parts}):
            group = [p for p in parts if p["material"] == material]
            offsets = np.cumsum([0] + [len(p["vertices"]) for p in group])
            vertices = np.vstack([p["vertices"] for p in group]).astype(np.float32)
            faces = np.vstack([p["faces"] + o for p, o in zip(group, offsets)]).astype(np.uint32)
            position = ((vertices[:, :3] - origin) @ turn).astype(np.float32)
            normal = (vertices[:, 3:6] @ turn).astype(np.float32)
            primitives.append({"material": material, "indices": self.accessor(faces.reshape(-1), "SCALAR", 34963), "attributes": {
                "POSITION": self.accessor(position, "VEC3", 34962, min=position.min(0).tolist(), max=position.max(0).tolist()),
                "NORMAL": self.accessor(normal, "VEC3", 34962), "TEXCOORD_0": self.accessor(vertices[:, 6:8], "VEC2", 34962)}})
        self.doc["meshes"].append({"name": name, "primitives": primitives})
        nodes = self.doc["nodes"]
        nodes.append({"name": name, "translation": origin.tolist(), "rotation": [float(np.sin(tilt / 2)), 0.0, 0.0, float(np.cos(tilt / 2))], "children": [len(nodes) + 1]})
        nodes[0]["children"].append(len(nodes) - 1)
        nodes.append({"name": name + "_Mesh", "mesh": len(self.doc["meshes"]) - 1})

    def data(self):
        self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        body = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        text = json.dumps(self.doc, separators=(",", ":"), ensure_ascii=False).encode()
        text += b" " * (-len(text) % 4)
        return struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(body), len(text), 0x4E4F534A) + text + struct.pack("<II", len(body), 0x004E4942) + body


def weld(part):
    """Merge corners that are the same point with the same normal and UV."""
    rows = np.round(part["vertices"], 5)
    _, first, index = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return {**part, "vertices": part["vertices"][first], "faces": index.reshape(-1)[part["faces"]]}


def smooth(part, angle=40, keep_uv=False):
    """New normals: soft up to `angle` degrees between faces, hard above. Joins faceted surfaces so they can be simplified."""
    points, index = np.unique(np.round(part["vertices"][:, :3], 5), axis=0, return_inverse=True)
    faces = index.reshape(-1)[part["faces"]]
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces, old = faces[good], part["faces"][good]
    area = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    flat = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-15)
    corners = faces.reshape(-1)
    owner = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(corners, kind="stable")
    count = np.bincount(corners, minlength=len(points))
    start = np.r_[0, np.cumsum(count)][:-1]
    normal = np.zeros((len(corners), 3))
    for shift in range(count.max() if len(count) else 0):
        some = np.flatnonzero(count[corners] > shift)
        other = owner[order[start[corners[some]] + shift]]
        near = (flat[owner[some]] * flat[other]).sum(1) > np.cos(np.radians(angle))
        normal[some[near]] += area[other[near]]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
    uv = part["vertices"][old.reshape(-1), 6:8] if keep_uv else np.zeros((len(corners), 2))
    return weld({**part, "vertices": np.hstack([points[corners], np.round(normal, 3), uv]), "faces": np.arange(len(corners)).reshape(-1, 3)})


def pieces(part, gap=1e-5):
    """Loose pieces of a part as (face mask, low corner, high corner)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    points, index = np.unique(np.round(part["vertices"][:, :3] / gap), axis=0, return_inverse=True)
    faces = index.reshape(-1)[part["faces"]]
    links = np.vstack([faces[:, :2], faces[:, 1:]])
    count, label = connected_components(coo_matrix((np.ones(len(links)), links.T), (len(points),) * 2), False)
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, label, points * gap)
    np.maximum.at(high, label, points * gap)
    return label[faces[:, 0]], low, high


def simplify(part, error, normal_weight=0.004, uv_weight=0.4):
    """Fewer triangles; the surface moves by about `error` metres at most."""
    import meshoptimizer.simplifier as meshopt
    # The Python package leaves this call undeclared, so floats would be refused.
    size, pointer = ctypes.c_size_t, ctypes.c_void_p
    meshopt.lib.meshopt_simplifyWithAttributes.argtypes = [
        pointer, pointer, size, pointer, size, size, pointer, size, pointer, size, pointer, size, ctypes.c_float, ctypes.c_uint, pointer]
    meshopt.lib.meshopt_simplifyWithAttributes.restype = size
    vertices = part["vertices"].astype(np.float32)
    indices = part["faces"].astype(np.uint32).reshape(-1)
    out = np.zeros_like(indices)
    weights = np.array([normal_weight] * 3 + [uv_weight] * 2, np.float32)
    # 4: the error is in metres, 8: drop loose pieces smaller than the error.
    count = meshopt.simplify_with_attributes(
        out, indices, np.ascontiguousarray(vertices[:, :3]), np.ascontiguousarray(vertices[:, 3:8]), weights,
        target_index_count=0, target_error=error, options=4 | 8)
    faces = out[:count].reshape(-1, 3)
    used, index = np.unique(faces, return_inverse=True)
    return {**part, "vertices": part["vertices"][used], "faces": index.reshape(-1, 3)}


def coarse(part, triangles):
    """For broken surfaces: an approximation with about this many triangles."""
    import meshoptimizer
    vertices = part["vertices"].astype(np.float32)
    indices = part["faces"].astype(np.uint32).reshape(-1)
    out = np.zeros_like(indices)
    count = meshoptimizer.simplify_sloppy(out, indices, np.ascontiguousarray(vertices[:, :3]), target_index_count=triangles * 3, target_error=1.0)
    used, index = np.unique(out[:count], return_inverse=True)
    return {**part, "vertices": part["vertices"][used], "faces": index.reshape(-1, 3)}


def fit_budget(parts, budget, scale=lambda part: 1.0, limit=0.03, normal_weight=0.004):
    """Simplify all parts with one error, the smallest that meets the triangle budget.

    A high `normal_weight` spends the triangles where the shading bends, which keeps glossy paint free of dents;
    it can be a function of the part.
    """
    weight = normal_weight if callable(normal_weight) else lambda part: normal_weight
    parts = [weld(p) for p in parts]
    low, high = 1e-5, limit
    best = [simplify(p, limit * scale(p), weight(p)) for p in parts]
    for _ in range(9):
        middle = (low * high) ** 0.5
        result = [simplify(p, middle * scale(p), weight(p)) for p in parts]
        if sum(len(p["faces"]) for p in result) > budget:
            low = middle
        else:
            high, best = middle, result
    print("  error %.2f mm, %d triangles" % (high * 1000, sum(len(p["faces"]) for p in best)))
    return [p for p in best if len(p["faces"])]


def seen(parts, clear, eye=None, rays=96, seed=1):
    """For each part a mask of the faces that can be seen from outside or from the driver's eye.

    `clear(part)` tells which parts light passes through. Needs embreex.
    """
    from embreex import rtcore_scene as rtcs
    from embreex.mesh_construction import TriangleMesh
    scene = rtcs.EmbreeScene()
    solid = [p for p in parts if not clear(p) and len(p["faces"])]
    if not solid:
        return [np.ones(len(p["faces"]), bool) for p in parts]
    TriangleMesh(scene, np.vstack([p["vertices"][p["faces"], :3] for p in solid]).astype(np.float32))
    rng = np.random.default_rng(seed)
    step = np.arange(rays) + 0.5
    high, turn = 1 - 2 * step / rays, np.pi * (1 + 5 ** 0.5) * step
    # Directions all around the car; from straight below nobody looks.
    around = np.stack([np.sqrt(1 - high ** 2) * np.cos(turn), high, np.sqrt(1 - high ** 2) * np.sin(turn)], 1)
    around = around[around[:, 1] > -0.35]
    out = []
    for part in parts:
        corners = part["vertices"][part["faces"], :3]
        flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-15)
        mask = np.zeros(len(corners), bool)

        def shoot(index, aim, far=None):
            weight = rng.dirichlet((1, 1, 1), len(index))
            start = (corners[index] * weight[:, :, None]).sum(1)
            ray = aim if far is None else far - start
            size = np.linalg.norm(ray, axis=1, keepdims=True)
            ray = ray / size
            side = np.sign((ray * flat[index]).sum(1, keepdims=True))
            start = start + flat[index] * side * 0.0004 + ray * 0.0004
            hit = scene.run(start.astype(np.float32), ray.astype(np.float32), query="DISTANCE")
            return hit > (size[:, 0] - 0.002 if far is not None else 1e6)

        for ray in around:
            index = np.flatnonzero(~mask)
            if len(index):
                mask[index] |= shoot(index, np.tile(ray, (len(index), 1)))
        for spot in [] if eye is None else np.asarray(eye) + rng.normal(0, 0.05, (24, 3)):
            index = np.flatnonzero(~mask)
            if len(index):
                mask[index] |= shoot(index, None, np.tile(spot, (len(index), 1)))
        # Neighbours stay too, so that no slits open at the edge of what is seen.
        near = np.zeros(len(part["vertices"]), bool)
        near[part["faces"][mask]] = True
        out.append(near[part["faces"]].any(1))
    return out


def drop_hidden(parts, clear, eye, turning):
    """Remove faces nobody can see. Parts for which `turning(part)` differs move against each other and hide nothing."""
    total, out = 0, []
    for key in sorted({turning(p) for p in parts}):
        group = [weld(p) for p in parts if turning(p) == key]
        for part, mask in zip(group, seen(group, clear, eye)):
            total += int((~mask).sum())
            if mask.any():
                out.append(subset(part, mask))
    print("  hidden triangles removed:", total)
    return out
