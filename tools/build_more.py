"""Build the second group of real circuits (more_circuits.py) with the builder of the first.

Usage: python tools/build_more.py <realistic_race_track_rowan_park.glb> <output folder> [key ...]
"""
import numpy as np
from shapely.geometry import Polygon

import build_real_circuits as base
import places as pl
from more_circuits import MORE


class MoreCircuit(base.RealCircuit):
    def find_lap(self):
        super().find_lap()
        self.pick_buildings()
        if window := self.spec.get("pit_window"):
            self.map["pit"] = self.shorter_lane(*window)

    def shorter_lane(self, start, end, reach=48.0):
        """The game takes a pit lane of at most 1200 m: leave the road later and come back sooner than on the map."""
        lane = np.array(base.LineString(self.map["pit"]).segmentize(4).coords)
        lap = self.length
        near = base.cKDTree(self.path).query(lane)[1] * base.STEP
        since = (near - start) % lap
        lane = lane[since <= (end - start) % lap]
        side = self.spec["garages"].get("side", 1)
        out = lambda m: self.path[self.at(m)] + self.right[self.at(m)] * side * (self.half - 2.0)
        # past the ends the lane runs along the edge of the road
        lane = np.vstack([[out(start - d) for d in (reach, reach - 12)], lane, [out(end + d) for d in (reach - 12, reach)]])
        print(f"  pit lane from {start - reach:.0f} to {end + reach:.0f} m")
        return lane.tolist()

    def pick_buildings(self):
        """All buildings close to the lap, only the larger ones farther away, and plain boxes there."""
        near, small, kept = self.spec.get("town", (260, 70)), 0, []
        tree = base.cKDTree(self.path)
        for kind, high, floors, ring in self.map["buildings"]:
            p = np.array(ring[0])
            away = tree.query(p.mean(0))[0]
            if away > near[0]:
                shape = Polygon(p)
                if shape.area < near[1] or not shape.is_valid:
                    small += 1
                    continue
                if kind != "grandstand":
                    box = shape.minimum_rotated_rectangle
                    ring = [[list(c) for c in (box if shape.area > 0.6 * box.area else shape.simplify(2.0)).exterior.coords]]
            kept.append([kind, high, floors, ring])
        self.map["buildings"] = kept
        if small:
            print(f"  {small} small buildings far away left out")

    def materials(self):
        out = super().materials()
        if kind := self.spec.get("nation"):
            image, *rest = out["FLAGS"]
            out["FLAGS"] = (pl.nation_flags(kind, self.spec["look"]["flags"]), *rest)
        return out


if __name__ == "__main__":
    base.REAL, base.RealCircuit = MORE, MoreCircuit
    base.main()
