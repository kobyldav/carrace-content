"""Shared helpers: flatten a GLB and write it again as a car for the game."""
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
        self.bin = data[28 + length:]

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
