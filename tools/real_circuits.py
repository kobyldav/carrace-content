"""What the maps do not say about each real circuit: names, widths, run-off, stands and slots."""

from scenery import arch

REAL = {
    "track-steinfeld": {
        "code": "rbr", "raceways": "rbr.pkl", "origin": (14.7647, 47.2197), "height_limits": (600, 2500),
        "shift": (-47, 24), "straight": ((14.7680, 47.22055), (14.7625, 47.21952)), "middle": (0, 400),
        "lap": [822592403, 822592404, 347958266, 822592398, 822592399, 822592400, 822592401, 822592402, 822592405, 822592406, 822592407, 822592408, 822592409, 822592410],
        "pit": [289111668],
        "name": "Steinfeld Ring", "seed": 41, "width": 12.6, "radius": 1230, "verge": 9, "start": 105, "grid": 20, "pit_straight": (-190, 190),
        "garages": {"front": 20.5, "depth": 20, "bays": 40, "bay": 7.0, "middle": -4, "lane": 13.4, "floors": 2, "boxes": 13, "yard": 75},
        "remove": [(-4, 38), (-100, 38), (90, 38), (120, 38)],
        "tarmac": [(150, 360, -1, 34, {}), (1050, 1250, -1, 34, {}), (2370, 2510, 1, 20, {}), (3440, 3690, -1, 44, {"lead": 0.5}), (3680, 3830, -1, 26, {})],
        "gravel": [(290, 380, -1, 26, {"gap": 14}), (930, 1070, 1, 13, {}), (1890, 2250, -1, 28, {}), (2490, 2730, 1, 24, {}), (2740, 2940, 1, 21, {}), (2925, 3150, -1, 23, {})],
        "paint": [(1080, 1230, -1, 5, {}), (3470, 3670, -1, 6, {}), (3690, 3810, -1, 5, {})],
        "verges": [(0, 180, -1, 4), (3830, 4300, -1, 4), (420, 760, -1, 6)],
        "stand_options": {(-25, -28): {"roof": True, "depth": 24}, (335, -18): {"depth": 14}, (450, 190): {"depth": 34}},
        "brake_boards": [(185, -1), (1075, -1), (1880, -1), (3470, -1)],
        "bank": (12, 55), "height_smooth": 9,
        "trees": {"count": 6500, "space": 4.3, "canopy": 15, "loose": 0.002, "size": 1.05, "mix": {"TREE_PINE": 8, "TREE_ROWAN": 1, "TREE_BUSH": 1.2}},
        "far": 8600, "far_look": {"wood": (34, 50, 29), "open": (76, 94, 46), "wood_slope": (0.10, 0.2), "bare": (1950, (104, 101, 92))},
        "look": {"seats": [(40, 62, 104), (168, 174, 184), (40, 62, 104)], "tiles": (128, 72, 52)},
        "landmarks": [lambda c: c.drop({"STAND_STEEL": arch(34, 22, 1.3)}, -400, 168, 0.5)],
        "banners": [
            {"slot": "bridge_1", "kind": "bridge", "at": 60, "place": "Bridge over the main straight"},
            {"slot": "bridge_2", "kind": "bridge", "at": 720, "place": "Bridge on the climb to turn 3"},
            {"slot": "bridge_3", "kind": "bridge", "at": 1560, "place": "Bridge on the back straight"},
            {"slot": "bridge_4", "kind": "bridge", "at": 3330, "place": "Bridge before the last two corners"},
            {"slot": "straight_1", "kind": "row", "from": 3960, "to": 4300, "side": -1, "place": "Boards along the main straight"},
            {"slot": "turn_1", "kind": "row", "from": 180, "to": 330, "side": -1, "place": "Boards outside turn 1"},
            {"slot": "climb_1", "kind": "row", "from": 420, "to": 640, "side": -1, "place": "Boards on the climb"},
            {"slot": "turn_3", "kind": "row", "from": 1080, "to": 1230, "side": -1, "place": "Boards outside turn 3"},
            {"slot": "turn_4", "kind": "row", "from": 1920, "to": 2140, "side": -1, "place": "Boards outside turn 4"},
            {"slot": "turn_6", "kind": "row", "from": 2430, "to": 2640, "side": 1, "place": "Boards outside turn 6"},
            {"slot": "turn_9", "kind": "row", "from": 3480, "to": 3660, "side": -1, "place": "Boards outside the second last corner"},
            {"slot": "turn_10", "kind": "row", "from": 3700, "to": 3800, "side": -1, "place": "Boards outside the last corner"},
            {"slot": "tower_1", "kind": "tower", "position": (262, -18), "face": (60, 0), "place": "Tower at the end of the main straight"},
            {"slot": "tower_2", "kind": "tower", "position": (620, 895), "face": (520, 700), "place": "Tower at turn 3"},
        ],
    },
}
