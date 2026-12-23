"""Build an importable ZIP of nothke's Hanoi track.

Usage: python tools/build_hanoi.py <clone of nothke/hanoi-track-ac> <output.zip>

The source model has no racing line and tags the wide run-off as road. This
script renames the run-off meshes and derives the centre line from the narrow
tarmac ribbon. The model keeps one placeholder texture on everything but the
tarmac, so the fence, kerbs, barriers and ground get textures drawn here. Only hanoi.kn5 is read: the satellite and tree images of the
source repository are not used.
"""
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, gaussian_filter1d
from skimage.draw import polygon
from skimage.morphology import skeletonize

CELL = 1.0
STEP = 3.0
# Driving direction of AC_START_0 on the start straight, as x and z.
FORWARD = (-0.61, -0.79)


class Reader:
    def __init__(self, data):
        self.data = data
        self.at = 0

    def take(self, size):
        self.at += size
        return self.data[self.at - size:self.at]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def byte(self):
        return self.take(1)[0]

    def text(self):
        return self.take(self.u32()).decode("utf-8", "replace")


def read_meshes(data):
    r = Reader(data)
    assert r.take(6) == b"sc6969"
    if r.u32() > 5:
        r.u32()
    for _ in range(r.u32()):
        r.u32()
        r.text()
        r.take(r.u32())
    materials = []
    for _ in range(r.u32()):
        materials.append(r.text())
        r.text()
        r.take(2)
        r.u32()
        for _ in range(r.u32()):
            r.text()
            r.take(40)
        for _ in range(r.u32()):
            r.text()
            r.u32()
            r.text()
    meshes = []

    def node(parent):
        kind = r.u32()
        name_at = r.at + 4
        name = r.text()
        children = r.u32()
        r.byte()
        pose = parent
        if kind == 1:
            pose = np.frombuffer(r.take(64), "<f4").reshape(4, 4) @ parent
        elif kind == 2:
            r.take(3)
            vertices = np.frombuffer(r.take(r.u32() * 44), "<f4").reshape(-1, 11)[:, :3]
            indices = np.frombuffer(r.take(r.u32() * 2), "<u2").reshape(-1, 3)
            material = r.u32()
            r.take(29)
            points = np.c_[vertices, np.ones(len(vertices))] @ pose
            meshes.append((name, name_at, materials[material], points[:, :3], indices))
        else:
            raise ValueError("Skinned meshes are not expected in this track")
        for _ in range(children):
            node(pose)

    node(np.eye(4))
    return meshes


def png(image):
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def noise(size, colour, spread, seed):
    rng = np.random.default_rng(seed)
    level = sum(np.asarray(Image.fromarray(rng.random((n, n)).astype("f4")).resize((size, size), 3)) for n in (8, 32, 128, size)) / 4
    return Image.fromarray(np.clip(np.array(colour) + (level[..., None] - 0.5) * spread, 0, 255).astype("u1"))


def textures():
    fence = Image.new("RGBA", (512, 512), (120, 124, 128, 0))
    draw = ImageDraw.Draw(fence)
    for i in range(-512, 1024, 16):
        draw.line((i, 0, i + 512, 512), fill=(150, 154, 158, 255), width=2)
        draw.line((i, 512, i + 512, 0), fill=(150, 154, 158, 255), width=2)
    # One panel spans 0 to 0.47 across and 0 to 0.81 up.
    for box in ((0, 0, 512, 6), (0, 408, 512, 416), (0, 0, 5, 512), (236, 0, 244, 512)):
        draw.rectangle(box, fill=(90, 94, 98, 255))
    kerb = Image.new("RGB", (256, 256), (225, 225, 222))
    for i in range(0, 256, 64):
        ImageDraw.Draw(kerb).rectangle((i, 0, i + 31, 256), fill=(190, 32, 30))
    return {
        "barrier_fence": (png(fence), True),
        "kerb": (png(kerb), False),
        "barrier_base": (png(noise(256, (176, 177, 174), 50, 1)), False),
        "substrate": (png(noise(512, (74, 92, 48), 60, 2)), False),
    }


def repaint(data):
    """Give the listed materials their own texture inside the KN5 file."""
    drawn = textures()
    r = Reader(data)
    r.take(6)
    if r.u32() > 5:
        r.u32()
    count_at = r.at
    count = r.u32()
    for _ in range(count):
        r.u32()
        r.text()
        r.take(r.u32())
    out = data[:count_at] + struct.pack("<I", count + len(drawn)) + data[count_at + 4:r.at]
    for name, (image, _) in drawn.items():
        file_name = (name + ".png").encode()
        out += struct.pack("<II", 1, len(file_name)) + file_name + struct.pack("<I", len(image)) + image
    out += r.take(4)
    for _ in range(struct.unpack("<I", out[-4:])[0]):
        begin = r.at
        name = r.text()
        r.text()
        flags_at = r.at
        r.take(6)
        for _ in range(r.u32()):
            key = r.text()
            if key == "ksAlphaRef":
                alpha_at = r.at
            r.take(40)
        slots_at = r.at
        slots = []
        for _ in range(r.u32()):
            slots.append((r.text(), r.u32(), r.text()))
        row = bytearray(data[begin:slots_at])
        if name in drawn:
            if drawn[name][1]:
                row[flags_at - begin + 1] = 1
                struct.pack_into("<f", row, alpha_at - begin, 0.5)
            slots = [(k, i, name + ".png" if k == "txDiffuse" else t) for k, i, t in slots]
        out += bytes(row) + struct.pack("<I", len(slots))
        for key, index, texture in slots:
            out += struct.pack("<I", len(key)) + key.encode() + struct.pack("<II", index, len(texture)) + texture.encode()
    return out + data[r.at:]


def centre_line(meshes, start):
    ribbon = [m for m in meshes if "ROAD_main" in m[0] and m[2] == "tarmac"]
    points = np.concatenate([m[3] for m in ribbon])
    low = points.min(0)[[0, 2]] - 20
    size = np.ceil((points.max(0)[[0, 2]] + 20 - low) / CELL).astype(int)
    mask = np.zeros(size, bool)
    for _, _, _, vertices, indices in ribbon:
        grid = (vertices[:, [0, 2]] - low) / CELL
        for a, b, c in indices:
            rows, cols = polygon(grid[[a, b, c], 0], grid[[a, b, c], 1], size)
            mask[rows, cols] = True
    skeleton = skeletonize(binary_closing(mask, iterations=2))
    cells = {tuple(c) for c in np.argwhere(skeleton)}
    around = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
    # Drop side spurs until only the closed loop is left.
    while True:
        ends = [c for c in cells if sum((c[0] + x, c[1] + y) in cells for x, y in around) < 2]
        if not ends:
            break
        cells.difference_update(ends)
    origin = min(cells, key=lambda c: np.hypot(*(np.array(c) * CELL + low - start[[0, 2]])))
    path, seen = [origin], {origin}
    while True:
        x, y = path[-1]
        near = [(x + i, y + j) for i, j in around if (x + i, y + j) in cells and (x + i, y + j) not in seen]
        if not near:
            break
        # Straight neighbours first keeps the walk on the loop at corners.
        near.sort(key=lambda c: abs(c[0] - x) + abs(c[1] - y))
        path.append(near[0])
        seen.add(near[0])
    assert np.hypot(*np.subtract(path[0], path[-1])) < 3, "centre line is not closed"
    line = gaussian_filter1d(np.array(path, float) * CELL + low + CELL / 2, 4.0, axis=0, mode="wrap")
    closed = np.vstack([line, line[:1]])
    travelled = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    count = int(travelled[-1] / STEP)
    at = np.linspace(0, travelled[-1], count, endpoint=False)
    line = np.c_[np.interp(at, travelled, closed[:, 0]), np.interp(at, travelled, closed[:, 1])]
    height = [points[np.argmin(np.hypot(points[:, 0] - p[0], points[:, 2] - p[1])), 1] for p in line]
    return np.c_[line[:, 0], height, line[:, 1]], at, travelled[-1]


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    data = bytearray(repaint((source / "hanoi/kn/hanoi.kn5").read_bytes()))
    meshes = read_meshes(bytes(data))
    start = next(m for m in meshes if m[0].startswith("AC_START_0"))[3].mean(0)
    renamed = 0
    for name, at, material, _, _ in meshes:
        if "ROAD_main" in name and material == "runoff":
            assert data[at:at + 5] == b"1ROAD"
            data[at:at + 5] = b"1XTRA"
            renamed += 1
    line, at, length = centre_line(meshes, start)
    if np.dot((line[3] - line[0])[[0, 2]], FORWARD) < 0:
        line = np.vstack([line[:1], line[:0:-1]])
    lane = struct.pack("<iiii", 7, len(line), 0, 0)
    for i, p in enumerate(line):
        lane += struct.pack("<ffffi", *p, at[i], i)
    ui = {"name": "Hanoi Street Circuit", "author": "nothke (Ivan Notaros)", "length": round(length)}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("hanoi/hanoi.kn5", bytes(data))
        z.writestr("hanoi/ai/fast_lane.ai", lane)
        z.writestr("hanoi/ui/ui_track.json", json.dumps(ui))
    print(f"{renamed} run-off meshes, {len(line)} points, {length:.0f} m, start {start.round(1)}")


if __name__ == "__main__":
    main()
