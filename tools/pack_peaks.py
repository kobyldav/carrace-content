"""Add the mountains on the skyline to maps/<key>.json.gz: python tools/pack_peaks.py <key>

Terrain Tiles heights (zoom 10) out to 27 km, as "peaks" beside "ground" and "far".
"""
import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from pack_map import Frame, heights
from real_circuits import REAL

SIZE, STEP, ZOOM = 27000, 200.0, 10


def main():
    key = sys.argv[1]
    frame = Frame(REAL[key])
    corners = frame.back(np.array([[x, z] for x in (-SIZE, SIZE) for z in (-SIZE, SIZE)], float) * 1.05)
    lat = np.radians(corners[:, 1])
    tx = ((corners[:, 0] + 180) / 360 * 2 ** ZOOM).astype(int)
    ty = ((1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * 2 ** ZOOM).astype(int)
    rows = []
    for y in range(ty.min(), ty.max() + 1):
        row = []
        for x in range(tx.min(), tx.max() + 1):
            url = f"https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{ZOOM}/{x}/{y}.png"
            p = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(url).read())).convert("RGB"), float)
            row.append(p[..., 0] * 256 + p[..., 1] + p[..., 2] / 256 - 32768)
        rows.append(np.hstack(row))
    axis = np.arange(-SIZE, SIZE + 1, STEP)
    high = heights((np.vstack(rows), tx.min(), ty.min()), frame, np.stack(np.meshgrid(axis, axis, indexing="ij"), -1), ZOOM, (0, 9000))
    file = Path(__file__).resolve().parent.parent / "maps" / f"{key}.json.gz"
    data = json.loads(gzip.decompress(file.read_bytes()))
    data["peaks"] = {"low": [-SIZE, -SIZE], "step": STEP, "heights": np.round(high).astype(int).tolist()}
    file.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), 9, mtime=0))
    print(key, high.min(), high.max(), file.stat().st_size)


if __name__ == "__main__":
    main()
