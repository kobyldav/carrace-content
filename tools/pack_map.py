"""Cut the map of one real circuit out of open data into maps/<key>.json.gz.

Usage: python tools/pack_map.py <folder with the downloaded pickles> <key>

The folder holds Overture Maps rows (roads, buildings, land, land use, water),
OpenStreetMap raceways and Terrain Tiles heights, collected per circuit. The
result is in metres: x along the main straight, z to the right of it, y up,
with the origin at the middle of the pit building.
"""
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from shapely.geometry import Point

from real_circuits import REAL


class Frame:
    def __init__(self, spec):
        self.lon, self.lat = spec["origin"]
        self.scale = np.array([111320 * np.cos(np.radians(self.lat)), 111200.0]) * spec.get("stretch", 1.0)          # the reference this circuit follows is drawn larger than the ground
        a, b = (self.flat(p) for p in spec["straight"])
        along = (b - a) / np.hypot(*(b - a))
        self.turn = np.array([along, [-along[1], along[0]]])
        self.shift = np.array(spec.get("shift", (0, 0)), float)

    def flat(self, lonlat):
        d = (np.asarray(lonlat, float)[..., :2] - [self.lon, self.lat]) * self.scale
        return d * [1, -1]

    def __call__(self, lonlat):
        return self.flat(lonlat) @ self.turn.T - self.shift

    def back(self, xz):
        d = (np.asarray(xz, float) + self.shift) @ self.turn * [1, -1]
        return d / self.scale + [self.lon, self.lat]


def heights(tiles, frame, grid, zoom, limits):
    raster, x0, y0 = tiles
    lonlat = frame.back(grid.reshape(-1, 2))
    lat = np.radians(lonlat[:, 1])
    px = ((lonlat[:, 0] + 180) / 360 * 2 ** zoom - x0) * 256 - 0.5
    py = ((1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * 2 ** zoom - y0) * 256 - 0.5
    clean = np.clip(raster, *limits).astype(np.float32)
    clean = gaussian_filter(median_filter(clean, 3), 1.0)
    return map_coordinates(clean, [py, px], order=1, mode="nearest").reshape(grid.shape[:-1])


def main():
    folder, key = Path(sys.argv[1]), sys.argv[2]
    spec = REAL[key]
    frame, code = Frame(spec), spec["code"]
    load = lambda name: pickle.load(open(folder / name, "rb"))[code]
    ways = {w[0]: w for w in load(spec.get("raceways", "circuits.pkl"))}
    chain = lambda ids: np.vstack([frame(ways[abs(i)][2])[::1 if i > 0 else -1][:-1] for i in ids] + [frame(ways[abs(ids[-1])][2])[-1 if ids[-1] > 0 else 0][None]])
    near, reach = spec.get("near", 1500), Point(*spec.get("middle", (0, 0)))
    disc = reach.buffer(near)

    def shape(geometry, simple=0.3):
        g = shapely.transform(shapely.force_2d(geometry), frame)
        return shapely.simplify(shapely.make_valid(g), simple).intersection(disc)

    def rings(row, simple=0.3):
        g = shape(row["geometry"], simple)
        return [[np.round(r.coords, 1).tolist() for r in [p.exterior, *p.interiors]] for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 6]

    def strings(row):
        g = shape(row["geometry"])
        return [np.round(p.coords, 1).tolist() for p in getattr(g, "geoms", [g]) if p.geom_type == "LineString" and p.length > 5]

    out = {"lap": np.round(chain(spec["lap"]), 2).tolist(), "pit": np.round(chain(spec["pit"]), 2).tolist()}
    out["other"] = [[i, np.round(frame(w[2]), 1).tolist()] for i, w in ways.items() if i not in map(abs, spec["lap"] + spec["pit"]) and disc.contains(Point(frame(w[2])[0]))]
    out["roads"] = [[r["subtype"], r["class"], s] for r in load("theme=transportation_type=segment.pkl") for s in strings(r)]
    out["buildings"] = [[r["class"] or "", r["height"] or 0, r["num_floors"] or 0, ring] for r in load("theme=buildings_type=building.pkl") if not r["is_underground"] for ring in rings(r, 0.2)]
    out["land"] = [[r["class"], ring] for name in ("land_use", "land") for r in load(f"theme=base_type={name}.pkl")
                   if r["class"] in ("forest", "wood", "scrub", "farmland", "meadow", "grass", "orchard", "sand", "beach", "residential", "industrial") for ring in rings(r, 1.0)]
    out["parking"] = [ring for r in load("theme=base_type=infrastructure.pkl") if r["class"] == "parking" for ring in rings(r)]
    out["water"] = [[r["class"], ring] for r in load("theme=base_type=water.pkl") for ring in rings(r, 1.0)]
    dem = pickle.load(open(folder / "dem.pkl", "rb"))
    limits = spec["height_limits"]
    for name, zoom, step, size in (("ground", 15, 10.0, near + 200), ("far", 12, 60.0, spec.get("far", 9000))):
        axis = np.arange(-size, size + 1, step)
        grid = np.stack(np.meshgrid(axis + reach.x, axis + reach.y, indexing="ij"), -1)
        high = heights(dem[(code, zoom)], frame, grid, zoom, limits)
        if name == "ground" and "blur" in spec:      # flat land: the height data is mostly noise
            low, blur = spec["blur"]
            high = np.maximum(gaussian_filter(np.maximum(high, low), blur), low)
        out[name] = {"low": [reach.x - size, reach.y - size], "step": step, "heights": np.round(high, 1 if step > 20 else 2).tolist()}
    target = Path(__file__).resolve().parent.parent / "maps" / f"{key}.json.gz"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9, mtime=0))
    print(target, target.stat().st_size, {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
