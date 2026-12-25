"""What the maps do not say about each real circuit: names, widths, run-off, stands and slots."""

import numpy as np

from circuits import ground
from scenery import arch, big_wheel, grid_shell, round_tower


def old_bus_stop(lap):
    """The road ran straight on to the pits here, with a lay-by chicane on its left."""
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(lap, axis=0).T))]
    line = np.array([(-430, -143), (-342, -101), (-255, -57), (-185, -18), (-145, -4), (-110, 0), (-60, 0)], float)
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    along = np.arange(0, far[-1], 3.0)
    path = np.c_[np.interp(along, far, line[:, 0]), np.interp(along, far, line[:, 1])]
    way = np.gradient(path, axis=0)
    way /= np.hypot(*way.T)[:, None]
    ease = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((along - a) / (b - a), 0, 1))
    aside = 27 * ease(84, 110) * (1 - ease(196, 226))
    path -= np.c_[-way[:, 1], way[:, 0]] * aside[:, None]
    rest = lap[(at > 290) & (at < 6790)]
    return np.vstack([path, rest])


def exit_beside_turn_1(lane):
    """The real exit dives under the road; here it runs outside the first corner and joins after it."""
    tail = [(215, 14.5), (238, 11), (252, -4), (257, -30), (254, -60), (248, -90), (240, -116), (233, -135)]
    return np.vstack([lane[(lane[:, 0] < 205) & (lane[:, 1] > -6) & (np.arange(len(lane)) < 40)], tail])


def old_pit_entry(lane):
    lead = [(-172, -10), (-155, -1), (-140, 6), (-120, 12), (-100, 14)]
    return np.vstack([lead, lane[(lane[:, 0] > -90) & (np.arange(len(lane)) > 5)]])


REAL = {
    "track-steinfeld": {
        "code": "rbr", "raceways": "rbr.pkl", "origin": (14.7647, 47.2197), "height_limits": (600, 2500),
        "shift": (-47, 24), "straight": ((14.7680, 47.22055), (14.7625, 47.21952)), "middle": (0, 400),
        "lap": [822592403, 822592404, 347958266, 822592398, 822592399, 822592400, 822592401, 822592402, 822592405, 822592406, 822592407, 822592408, 822592409, 822592410],
        "pit": [289111668],
        "name": "Steinfeld Ring", "seed": 41, "width": 12.6, "radius": 1230, "verge": 9, "start": 105, "grid": 20, "pit_straight": (-190, 190),
        "garages": {"front": 20.5, "depth": 20, "bays": 40, "bay": 7.0, "middle": -4, "lane": 13.4, "floors": 2, "boxes": 13, "yard": 75},
        "remove": [(-4, 38), (-100, 38), (90, 38), (120, 38), (165, 38), (-165, 38)],
        "tarmac": [(150, 360, -1, 34, {}), (1050, 1250, -1, 34, {}), (2370, 2510, 1, 20, {}), (3440, 3690, -1, 44, {"lead": 0.5}), (3680, 3830, -1, 26, {})],
        "gravel": [(290, 380, -1, 26, {"gap": 14}), (930, 1070, 1, 13, {}), (1890, 2250, -1, 28, {}), (2490, 2730, 1, 24, {}), (2740, 2940, 1, 21, {}), (2925, 3150, -1, 23, {})],
        "paint": [(1080, 1230, -1, 5, {}), (3470, 3670, -1, 6, {}), (3690, 3810, -1, 5, {})],
        "verges": [(0, 180, -1, 4), (3830, 4300, -1, 4), (420, 760, -1, 6)],
        "stand_options": {(-25, -28): {"roof": True, "depth": 24}, (335, -18): {"depth": 14}, (450, 190): {"depth": 34}},
        "brake_boards": [(185, -1), (1075, -1), (1880, -1), (3470, -1)],
        "screens": [(385, -1, 11, 7), (1290, -1, 11, 8), (2380, 1, 11, 8), (3560, -1, 11, 10)],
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
    "track-valbrume": {
        "code": "spa", "origin": (5.9685, 50.4375), "height_limits": (200, 800), "near": 1650,
        "shift": (738, 158.7), "straight": ((5.96722, 50.4418), (5.96381, 50.44558)), "middle": (-810, -400),
        "lap": [613486590, 126807099, 175178443, 175178448, 126807110, 126835639, 126835637, 126835638, 1430527230, 24449918, 126807113, 175195997, 126807111, 126807112, 1359025268, 126807106, 1359025267, 126807103, 126807101, 126807109, 126807116, 175371353, 175371365, 126807100, 176133746, 126807114, 176133745, 178964809, 126807105, 637268672],
        "pit": [323851541], "lap_fix": old_bus_stop, "pit_fix": old_pit_entry,
        "name": "Valbrume", "seed": 52, "width": 11.6, "radius": 1630, "verge": 7, "start": 60, "grid": 20, "pit_straight": (-100, 200), "pit_ease": 25, "tightest": 14, "smooth": 5,
        "garages": {"front": 21.5, "depth": 21, "bays": 40, "bay": 7.0, "middle": 12, "lane": 14.0, "floors": 2, "boxes": 13, "yard": 55},
        "remove": [],
        "tarmac": [(180, 330, -1, 13, {})],
        "gravel": [(1010, 1170, -1, 20, {"gap": 6}), (2190, 2300, -1, 16, {}), (2320, 2420, 1, 13, {}), (2450, 2580, -1, 18, {}), (2800, 3060, -1, 22, {}), (3090, 3220, 1, 18, {}),
                   (3570, 4010, 1, 30, {}), (4240, 4410, -1, 20, {}), (4450, 4580, 1, 18, {}), (4720, 4880, -1, 18, {}), (4920, 5110, -1, 18, {}), (5680, 5860, 1, 17, {}), (5960, 6120, 1, 22, {})],
        "paint": [],
        "verges": [(0, 170, -1, 4), (420, 900, -1, 5), (420, 900, 1, 5)],
        "stand_options": {},
        "brake_boards": [(190, -1), (2200, -1), (2810, -1), (4730, -1)],
        "bank": (11, 50), "height_smooth": 14,
        "trees": {"count": 7500, "space": 4.4, "canopy": 17, "loose": 0.0015, "size": 1.15, "mix": {"TREE_PINE": 7, "TREE_ROWAN": 2.4, "TREE_BUSH": 1.2}},
        "far": 8600, "far_look": {"wood": (36, 52, 30), "open": (72, 94, 44), "wood_slope": (0.05, 0.14)},
        "look": {"seats": [(150, 38, 40), (172, 176, 182), (204, 168, 60)], "tiles": (62, 64, 70)},
        "landmarks": [],
        "banners": [
            {"slot": "bridge_1", "kind": "bridge", "at": 45, "place": "Bridge over the main straight"},
            {"slot": "bridge_2", "kind": "bridge", "at": 760, "place": "Bridge on the run down the hill"},
            {"slot": "bridge_3", "kind": "bridge", "at": 1560, "place": "Bridge on the long straight"},
            {"slot": "bridge_4", "kind": "bridge", "at": 5420, "place": "Bridge on the flat out run home"},
            {"slot": "hairpin", "kind": "row", "from": 190, "to": 310, "side": -1, "place": "Boards outside turn 1"},
            {"slot": "downhill", "kind": "row", "from": 460, "to": 680, "side": -1, "place": "Boards on the run down the hill"},
            {"slot": "climb", "kind": "row", "from": 1030, "to": 1180, "side": -1, "place": "Boards on the steep climb"},
            {"slot": "long_straight", "kind": "row", "from": 1850, "to": 2070, "side": 1, "place": "Boards on the long straight"},
            {"slot": "turn_5", "kind": "row", "from": 2200, "to": 2290, "side": -1, "place": "Boards outside the first corner after the long straight"},
            {"slot": "turn_8", "kind": "row", "from": 2840, "to": 3030, "side": -1, "place": "Boards outside the downhill hairpin"},
            {"slot": "turn_10", "kind": "row", "from": 3680, "to": 3920, "side": 1, "place": "Boards outside the fast double left"},
            {"slot": "turn_14", "kind": "row", "from": 4960, "to": 5080, "side": -1, "place": "Boards outside the last right-hander of the valley"},
        ],
    },
    "track-rimal": {
        "code": "sakhir", "origin": (50.5105, 26.0325), "height_limits": (-20, 200), "near": 1500,
        "shift": (0, 0), "straight": ((50.5103183, 26.0284805), (50.5106222, 26.0354215)), "middle": (0, 380),
        "lap": [4818385, 881756729, 881756728], "pit": [187123422],
        "name": "Rimal Sands", "seed": 63, "width": 14.4, "radius": 1230, "verge": 9, "start": 30, "grid": 20, "pit_straight": (-420, 330), "pit_ease": 60, "tightest": 14,
        "garages": {"front": 27, "depth": 22, "bays": 44, "bay": 7.2, "middle": -42, "lane": 14.2, "floors": 2, "boxes": 13, "yard": 68, "side": 1, "roof_reach": 6.5},
        "remove": [(-245, 34), (-230, 34), (330, 82), (-240, 72), (-170, 82), (-120, 82), (-68, 82), (-17, 82), (35, 82), (88, 82)],
        "tarmac": [(405, 560, -1, 44, {"lead": 0.5}), (545, 650, 1, 16, {}), (625, 800, -1, 20, {}), (1180, 1420, -1, 46, {"lead": 0.4}), (1550, 1720, -1, 20, {}), (1715, 1870, 1, 18, {}), (1925, 2150, -1, 30, {"lead": 0.4}),
                   (2320, 2610, 1, 26, {}), (3160, 3350, 1, 28, {}), (3345, 3490, 1, 14, {}), (3510, 3730, -1, 22, {}), (3750, 4000, -1, 30, {}), (4570, 4860, -1, 40, {"lead": 0.45})],
        "gravel": [(430, 540, -1, 12, {"gap": 47}), (1220, 1400, -1, 12, {"gap": 49}), (1960, 2120, -1, 10, {"gap": 33}), (2380, 2590, 1, 12, {"gap": 29}), (3190, 3330, 1, 12, {"gap": 31}), (3540, 3700, -1, 12, {"gap": 25}), (3790, 3970, -1, 12, {"gap": 33}), (4620, 4830, -1, 12, {"gap": 43})],
        "paint": [(425, 540, -1, 12, {}), (1230, 1400, -1, 12, {}), (1960, 2130, -1, 9, {}), (2370, 2590, 1, 9, {}), (3190, 3330, 1, 9, {}), (4610, 4830, -1, 11, {})],
        "verges": [(0, 380, -1, 5), (4860, 5400, -1, 6)],
        "stand_options": {(-42, 33): {"skip": True}, (-55, -42): {"roof": "tents", "depth": 26}, (10, 125): {"roof": "tents", "depth": 24}, (390, -45): {"depth": 18}},
        "brake_boards": [(420, -1), (1225, -1), (1975, -1), (3165, 1), (4600, -1)],
        "bank": (14, 60), "height_smooth": 12, "cars": 420, "parked": 0.35, "pitched_below": 0,
        "ground_images": {"GRASS_A": ground((142, 122, 90), 7), "GRASS_B": ground((134, 113, 82), 8), "WOODLAND": ground((112, 104, 66), 9)},
        "labels": {"GRASS_A": "SAND_NEAR", "GRASS_B": "SAND_FAR"},
        "trees": {"count": 420, "space": 9, "canopy": 7, "loose": 0.0022, "size": 0.55, "mix": {"PALM": 3, "TREE_BUSH": 7},
                  "rows": [((-220, -68), (125, -68)), ((215, -240), (215, -70)), ((262, -240), (262, -70)), ((290, 60), (290, 140)), ((375, 50), (375, 140)), ((130, 110), (230, 110)), ((-560, 60), (-480, 130)), ((480, 330), (470, 520)), ((540, 60), (560, 330))]},
        "far": 8600, "far_look": {"wood": (112, 96, 70), "open": (136, 116, 84), "wood_slope": (0.03, 0.1)},
        "look": {"seats": [(204, 190, 160), (168, 44, 44), (204, 190, 160)], "tent": (196, 190, 176), "house": (206, 190, 160), "house_b": (190, 168, 132), "shed": (186, 178, 160), "roof": (226, 220, 206), "paint": ((44, 104, 148), (150, 190, 196)), "runoff": (84, 82, 79), "dirt": (120, 102, 76), "palm": (84, 98, 54)},
        "landmarks": [lambda c: c.drop(round_tower(), 330, 82)],
        "banners": [
            {"slot": "bridge_1", "kind": "bridge", "at": 250, "place": "Bridge over the main straight"},
            {"slot": "bridge_2", "kind": "bridge", "at": 960, "place": "Bridge on the second straight"},
            {"slot": "bridge_3", "kind": "bridge", "at": 2900, "place": "Bridge on the back straight"},
            {"slot": "bridge_4", "kind": "bridge", "at": 4300, "place": "Bridge before the last corners"},
            {"slot": "straight_1", "kind": "row", "from": 20, "to": 230, "side": -1, "place": "Boards along the main straight"},
            {"slot": "turn_1", "kind": "row", "from": 440, "to": 550, "side": -1, "place": "Boards outside turn 1"},
            {"slot": "turn_4", "kind": "row", "from": 1230, "to": 1410, "side": -1, "place": "Boards outside turn 4"},
            {"slot": "turn_8", "kind": "row", "from": 1970, "to": 2130, "side": -1, "place": "Boards outside the hairpin"},
            {"slot": "turn_10", "kind": "row", "from": 2400, "to": 2590, "side": 1, "place": "Boards outside turn 10"},
            {"slot": "turn_11", "kind": "row", "from": 3190, "to": 3340, "side": 1, "place": "Boards outside turn 11"},
            {"slot": "turn_13", "kind": "row", "from": 3800, "to": 3980, "side": -1, "place": "Boards outside turn 13"},
            {"slot": "turn_14", "kind": "row", "from": 4630, "to": 4840, "side": -1, "place": "Boards outside the last corner"},
            {"slot": "tower_1", "kind": "tower", "position": (505, -40), "face": (400, 0), "place": "Tower at the end of the main straight"},
            {"slot": "tower_2", "kind": "tower", "position": (-730, -20), "face": (-690, 80), "place": "Tower at the last corner"},
        ],
    },
    "track-tsubaki": {
        "code": "suzuka", "origin": (136.5395, 34.8430), "height_limits": (-5, 600), "near": 1450,
        "shift": (-53, -80), "straight": ((136.5386784, 34.8449488), (136.5429413, 34.8406874)), "middle": (-400, 480),
        "lap": [183391665, 183391643, 183391645, 183391644, 183391657, 183391636, 183391635, 183391628, 183391634, 183391629, 183391633, 183391631, 183391632, 183391630, 183391642,
                411295349, 183391641, 183391656, 183391664, 183391655, 183391662, 183391658, 183391646, 183391659, 183391651, 411295347, 183391649, 183391647, 411295351, 183391648,
                411295348, 175231434, 183391652, 183391660, 411289989, 183391637, 183391639, 183391638, 183391640, 183391661],
        "pit": [120917578], "crossing": {"over": 4714, "under": 2330, "span": 60},
        "name": "Tsubaki", "seed": 74, "width": 11.4, "radius": 1290, "verge": 8, "start": 35, "grid": 20, "pit_straight": (-190, 420), "tightest": 13, "smooth": 5,
        "garages": {"front": 22, "depth": 20, "bays": 46, "bay": 7.4, "middle": 0, "lane": 14.4, "floors": 2, "boxes": 13, "yard": 58},
        "remove": [(0, 34), (-120, 34), (120, 34), (-60, 34), (60, 34)],
        "tarmac": [(460, 640, -1, 14, {})],
        "gravel": [(500, 770, -1, 22, {"gap": 17}), (860, 980, 1, 15, {}), (990, 1100, -1, 16, {}), (1120, 1230, 1, 15, {}), (1290, 1450, -1, 19, {}), (1500, 1720, 1, 17, {}), (1730, 1880, 1, 13, {}),
                   (2030, 2150, -1, 20, {}), (2200, 2290, -1, 16, {}), (2660, 2790, 1, 15, {}), (2960, 3190, -1, 10, {}), (3470, 3880, 1, 26, {}), (4790, 4940, 1, 22, {}), (5130, 5230, -1, 14, {}), (5320, 5450, -1, 9, {})],
        "paint": [], "verges": [(0, 440, -1, 5), (5480, 5800, -1, 5)],
        "stands": [([(-190, -42), (30, -42), (30, -16), (-190, -16)], {"roof": True, "depth": 25}), ([(40, -36), (230, -36), (230, -16), (40, -16)], {}), ([(240, -34), (430, -34), (430, -16), (240, -16)], {})],
        "brake_boards": [(505, -1), (2040, -1), (2670, 1), (5140, -1)],
        "bank": (12, 55), "height_smooth": 24, "cars": 300,
        "trees": {"count": 6000, "space": 4.6, "canopy": 13, "loose": 0.002, "size": 1.0, "mix": {"TREE_PINE": 4, "TREE_OAK": 3, "TREE_ROWAN": 2, "TREE_BUSH": 2}},
        "far": 8600, "far_look": {"wood": (40, 58, 34), "open": (92, 100, 66), "wood_slope": (0.06, 0.16)},
        "look": {"seats": [(40, 78, 140), (196, 200, 206), (180, 44, 48)], "tiles": (78, 82, 92), "house": (214, 212, 206), "house_b": (190, 178, 158)},
        "landmarks": [lambda c: c.drop(big_wheel(), -262, -118, 0.35)],
        "banners": [
            {"slot": "bridge_1", "kind": "bridge", "at": 230, "place": "Bridge over the main straight"},
            {"slot": "bridge_2", "kind": "bridge", "at": 1930, "place": "Bridge before the double right"},
            {"slot": "bridge_3", "kind": "bridge", "at": 3300, "place": "Bridge before the long left"},
            {"slot": "bridge_4", "kind": "bridge", "at": 4250, "place": "Bridge on the back straight"},
            {"slot": "straight_1", "kind": "row", "from": 5660, "to": 5800, "side": -1, "place": "Boards along the main straight"},
            {"slot": "turn_1", "kind": "row", "from": 510, "to": 740, "side": -1, "place": "Boards outside turns 1 and 2"},
            {"slot": "turn_4", "kind": "row", "from": 1000, "to": 1090, "side": -1, "place": "Boards in the snake curves"},
            {"slot": "turn_6", "kind": "row", "from": 1310, "to": 1430, "side": -1, "place": "Boards outside the last snake curve"},
            {"slot": "turn_8", "kind": "row", "from": 2050, "to": 2140, "side": -1, "place": "Boards outside turn 8"},
            {"slot": "hairpin", "kind": "row", "from": 2690, "to": 2780, "side": 1, "place": "Boards outside the hairpin"},
            {"slot": "turn_13", "kind": "row", "from": 3520, "to": 3840, "side": 1, "place": "Boards outside the long left"},
            {"slot": "turn_15", "kind": "row", "from": 4790, "to": 4920, "side": 1, "place": "Boards outside the fast left after the crossing"},
            {"slot": "chicane", "kind": "row", "from": 5140, "to": 5220, "side": -1, "place": "Boards at the chicane"},
            {"slot": "tower_1", "kind": "tower", "position": (560, -20), "face": (430, 0), "place": "Tower at the end of the main straight"},
        ],
    },
    "track-lagoon": {
        "code": "yas", "origin": (54.6053, 24.4693), "height_limits": (-4, 60), "near": 1300, "blur": (2.2, 9), "sea": 0.6,
        "shift": (61, -71.2), "straight": ((54.6038851, 24.4697621), (54.6078325, 24.4702766)), "middle": (-91, -89),
        "lap": [1255169703, 1255169704, 168477013, 1469184731, 1469184732, 188337196], "pit": [176695254, 176695255, 176695253], "pit_fix": exit_beside_turn_1,
        "name": "Azure Marina", "seed": 85, "width": 13.4, "radius": 1130, "verge": 5, "start": 59, "grid": 20, "pit_straight": (-270, 180), "pit_ease": 30, "tightest": 13, "smooth": 5,
        "garages": {"front": 25.5, "depth": 24, "bays": 48, "bay": 7.4, "middle": 0, "lane": 14.5, "floors": 3, "boxes": 13, "yard": 0, "roof_reach": 8},
        "remove": [(0, 40)],
        "tarmac": [(150, 290, 1, 8, {"gap": 14}), (390, 520, 1, 15, {}), (560, 770, -1, 14, {}), (1150, 1350, 1, 34, {"lead": 0.45}), (2370, 2490, 1, 38, {"lead": 0.5}), (2480, 2590, -1, 20, {}), (3380, 3730, 1, 34, {"lead": 0.4}),
                   (3840, 3960, -1, 10, {}), (3990, 4090, -1, 10, {}), (4120, 4240, -1, 12, {}), (4250, 4350, 1, 8, {}), (4390, 4490, 1, 9, {}), (4650, 4800, -1, 12, {}), (4850, 5000, -1, 18, {})],
        "gravel": [],
        "paint": [(1170, 1340, 1, 9, {}), (2390, 2480, 1, 9, {}), (2490, 2580, -1, 7, {}), (3420, 3710, 1, 9, {}), (4860, 4990, -1, 6, {}), (400, 510, 1, 6, {})],
        "stand_options": {(-460, 72): {"skip": True}, (0, -30): {"roof": "tents", "depth": 24}},
        "stands": [([(-425, -68), (-403, -58), (-494, 112), (-516, 102)], {"roof": "tents", "depth": 24}), ([(-488, 142), (-474, 124), (-412, 178), (-426, 196)], {"roof": "tents", "depth": 24})],
        "brake_boards": [(1170, 1), (2380, 1), (3420, 1), (4130, -1)],
        "bank": (12, 60), "height_smooth": 24, "cars": 380, "parked": 0.4, "pitched_below": 0,
        "glass": {(-121, 301): 34, (69, 286): 34, (-191, 371): 26},
        "ground_images": {"GRASS_B": ground((138, 122, 94), 8), "WOODLAND": ground((96, 100, 62), 9)},
        "labels": {"GRASS_B": "SAND_FAR"},
        "trees": {"count": 900, "space": 8, "canopy": 7, "loose": 0.005, "size": 0.6, "mix": {"PALM": 5, "TREE_BUSH": 5},
                  "rows": [((-190, 65), (180, 65)), ((-190, -62), (190, -62)), ((-250, 215), (-60, 215)), ((-330, 20), (-330, 90)), ((-120, 560), (150, 640)), ((320, -160), (320, 160))]},
        "far": 8600, "far_look": {"wood": (92, 98, 64), "open": (136, 122, 92), "wood_slope": (0.02, 0.09)},
        "look": {"seats": [(60, 110, 160), (206, 210, 214), (60, 150, 180)], "tent": (224, 226, 228), "house": (216, 210, 198), "house_b": (196, 184, 160), "shed": (196, 198, 200), "roof": (228, 230, 233), "runoff": (50, 82, 116),
                 "paint": ((40, 74, 140), (120, 164, 196)), "dirt": (124, 112, 90), "palm": (76, 98, 52), "water": (28, 96, 116)},
        "landmarks": [lambda c: c.drop(grid_shell(300, 104, 47), -45, 288), lambda c: c.moor((-60, 40, 330, 640))],
        "banners": [
            {"slot": "bridge_1", "kind": "bridge", "at": 5210, "place": "Bridge at the start of the main straight"},
            {"slot": "bridge_2", "kind": "bridge", "at": 960, "place": "Bridge before the hairpin"},
            {"slot": "bridge_3", "kind": "bridge", "at": 1800, "place": "Bridge on the long straight"},
            {"slot": "bridge_4", "kind": "bridge", "at": 3000, "place": "Bridge on the second long straight"},
            {"slot": "straight_1", "kind": "row", "from": 5140, "to": 5290, "side": -1, "place": "Boards along the main straight"},
            {"slot": "turn_5", "kind": "row", "from": 1180, "to": 1330, "side": 1, "place": "Boards outside the hairpin"},
            {"slot": "long_straight", "kind": "row", "from": 1560, "to": 1740, "side": 1, "place": "Boards on the long straight"},
            {"slot": "turn_6", "kind": "row", "from": 2390, "to": 2480, "side": 1, "place": "Boards outside turn 6"},
            {"slot": "turn_9", "kind": "row", "from": 3420, "to": 3710, "side": 1, "place": "Boards outside the long left"},
            {"slot": "marina", "kind": "row", "from": 4000, "to": 4080, "side": -1, "place": "Boards at the marina"},
            {"slot": "hotel", "kind": "row", "from": 4400, "to": 4480, "side": 1, "place": "Boards behind the hotel"},
            {"slot": "last_corner", "kind": "row", "from": 4870, "to": 4990, "side": -1, "place": "Boards outside the last corner"},
            {"slot": "tower_1", "kind": "tower", "position": (275, 20), "face": (120, 0), "place": "Tower at turn 1"},
            {"slot": "tower_2", "kind": "tower", "position": (-500, 90), "face": (-420, 0), "place": "Tower at turn 6"},
        ],
    },
}
