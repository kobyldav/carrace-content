"""What the maps do not say about the second group of real circuits.

The keys mean the same as in real_circuits.py; build_more.py adds a few of its own.
"""
import numpy as np

import places as pl
import scenery as sc


def bridge(slot, at, place, **more):
    return {"slot": slot, "kind": "bridge", "at": at, "place": place, **more}


def row(slot, start, end, side, place):
    return {"slot": slot, "kind": "row", "from": start, "to": end, "side": side, "place": place}


def tower(slot, position, face, place):
    return {"slot": slot, "kind": "tower", "position": position, "face": face, "place": place}


def hairpin(raw):
    """The map draws the bend below the hotel with a handful of points; lay it out at its real size."""
    a = np.hypot(*(raw - [608, 790]).T).argmin()
    b = a + 5 + np.hypot(*(raw[a + 5:a + 120] - [588, 835]).T).argmin()
    turn = np.radians(np.arange(-90, 91, 15))
    bend = np.c_[518 - 13 * np.cos(turn), 811 + 13 * np.sin(turn)]
    way = np.vstack([[(608, 790), (596, 793), (580, 791), (560, 790), (540, 793)], bend, [(535, 822), (552, 815), (566, 810), (575, 809), (582, 812), (587, 819), (588, 829)]])
    return np.vstack([raw[:a], way, raw[b:]])


# Height of the road above the sea at points along the lap: the terrain map mixes the streets with the cliffs and roofs beside them.
HELENE_HEIGHTS = [((-100, 0), 5.5), ((150, 14), 5.5), ((250, 40), 6.5), ((336, 93), 8), ((325, 300), 19), ((320, 470), 30), ((334, 600), 39), ((435, 628), 44), ((500, 618), 43), ((560, 690), 38), ((618, 770), 30), ((575, 791), 26), ((505, 811), 19.5), ((575, 809), 15.5), ((588, 835), 13), ((586, 890), 8.5),
                  ((480, 863), 7.5), ((376, 793), 8), ((297, 660), 7), ((285, 620), 6), ((277, 421), 2.8), ((261, 377), 2.3), ((309, 137), 2.2), ((204, 69), 2.0), ((21, 74), 2.0), ((-100, 60), 2.0), ((-184, 69), 2.5), ((-120, 15), 4.2)]


MORE = {
    # Fast lap through the old park of a palace, with the ruins of a banked oval beside it.
    "track-verdano": {
        "turns": [662, 714, 1180, 1874, 1926, 2290, 2612, 3682, 3784, 3878, 5024], "hills": 4, "names": 5, "avenues": {"kind": "TREE_ROWAN", "gap": 16, "count": 200}, "loops_off": [19982933, 19983025, 34404638, 34404729, 34404730, 231256008, 231256009, 725687994, 725687995, 1313097098, 1313098145, 1313098146],
        "code": "monza", "origin": (9.2809913, 45.6178223), "straight": ((9.2807694, 45.616193), (9.2814093, 45.6206107)), "height_limits": (100, 1500), "near": 1600, "middle": (480, 480),
        "lap": [19842206, 179968242, 179968264, 179968220, 179968262, 179968245, 179968263, 179968229, 179968251, 179968230, 179968252, 179968228, 1443867792, 1443867793, 179968254, 179968226, 179968249, 179968239, 179968257, 179968234], "pit": [38168747],
        "name": "Parco Verdano", "seed": 141, "width": 12.0, "radius": 1350, "verge": 8, "start": 86, "grid": 20, "pit_straight": (-260, 190), "pit_ease": 60, "tightest": 18, "smooth": 5,
        "widths": [(560, 650, 1.12), (4830, 5230, 1.08), (3640, 3920, 0.95), (2216, 2380, 0.95)],
        "garages": {"style": "flat", "lean": 0.4, "fins": False, "front": 27.5, "depth": 24, "bays": 36, "bay": 6.55, "middle": -57, "lane": 19.5, "floors": 3, "boxes": 13, "yard": 58, "tower": 0},
        "remove": [(-55, 40), (115, 40), (-150, 40), (-20, 40), (30, 40), (90, 40)],
        "tones": {"TREES_LEAF": (72, 96, 48), "GRASS_A": (72, 98, 44), "GRASS_B": (74, 98, 46)}, "dry": 0.45,
        "tarmac": [(590, 760, -1, 30, {"lead": 0.6}), (1830, 1960, 1, 16, {"lead": 0.5}), (4800, 4960, -1, 22, {"lead": 0.5}), (3620, 3720, 1, 12, {})],
        "gravel": [(850, 1290, -1, 17, {}), (1850, 1990, 1, 14, {"gap": 18}), (2210, 2440, -1, 22, {}), (2560, 2740, -1, 24, {}), (3640, 3740, 1, 14, {"gap": 14}), (3730, 3870, -1, 17, {}), (3860, 3970, 1, 17, {}), (4860, 5290, -1, 26, {"gap": 6})],
        "paint": [(610, 740, -1, 5, {})],
        "hard": [(5480, 340, -1, 5), (5480, 340, 1, 4)],
        "verges": [(0, 420, -1, 5), (5400, 5780, -1, 5), (960, 1200, 1, 6)],
        "stand_options": {(-40, -32): {"roof": True, "depth": 24}, (120, -38): {"roof": True, "depth": 24}, (840, -40): {"depth": 26}, (-305, -30): {"depth": 18}},
        "stands_at": [(2470, -1, 90, 16, {}), (5130, -1, 120, 18, {})],
        "banks": [(1960, 2100, 1, 8, 3), (2660, 2780, -1, 8, 3), (3520, 3640, 1, 8, 3), (1280, 1420, 1, 8, 3)],
        "brake_boards": [(630, -1), (1845, 1), (2220, -1), (2575, -1), (3650, 1), (4830, -1)],
        "screens": [(700, 1, 13, 9), (1990, -1, 11, 8), (2420, 1, 11, 8), (3990, -1, 11, 8), (4980, 1, 13, 9), (5560, -1, 11, 26)],
        "flag_rows": [(60, 300, -1, 2.5), (5290, 5420, -1, 2.5), (3960, 4060, -1, 2.5)], "villages": [(1700, 1790, 1, 14), (4120, 4210, 1, 14)], "drs": [(5480, -1), (2960, 1), (3000, -1)],
        "belts": {"none": 1, "scrim": 3, "TREE_OAK": 8, "TREE_ROWAN": 4, "TREE_BUSH": 3, "cabins": 1}, "rows_back": (11.5, 18.0, 25.0), "camps": 3,
        "bank": (12, 55), "height_smooth": 26, "cars": 900, "parked": 0.6,
        "trees": {"detail": 60, "count": 7600, "space": 4.6, "canopy": 17, "loose": 0.003, "size": 1.35, "mix": {"TREE_OAK": 6, "TREE_ROWAN": 4, "TREE_BUSH": 1.6, "TREE_PINE": 0.4}, "row_kind": "TREE_OAK", "rows": [((-650, -118), (240, -118)), ((-640, 330), (400, 330)), ((150, 60), (150, 250))]},
        "far": 8600, "far_look": {"wood": (44, 62, 34), "open": (104, 108, 74), "wood_slope": (0.05, 0.16), "bare": (1500, (110, 106, 98))},
        "look": {"asphalt": (64, 64, 66), "wall": (222, 224, 222), "teeth": (30, 110, 62), "scrim": ((22, 104, 58), (240, 240, 236), (196, 34, 42)), "flags": [("v", [(24, 128, 70), (240, 240, 236), (204, 36, 46)]), (204, 36, 46), (24, 128, 70)], "seats": [(176, 40, 44), (200, 204, 206), (40, 108, 70)], "tiles": (150, 84, 58),
                 "house": (226, 206, 164), "house_b": (206, 160, 112), "steel": (54, 96, 74), "accent": (24, 100, 60), "bands": [(0, 1.6, (36, 104, 62)), (1.6, 1.8, (200, 200, 196)), (4.4, 7.4, (150, 30, 36)), (7.8, 8.6, (36, 104, 62))], "paint": ((150, 34, 36), (196, 196, 190)), "turf": (38, 96, 52), "canopy": (62, 78, 42)},
        "oval": [[231256009, 34404638, 19983025, 1313098146, 1313098145], [1313097098, 19982933, 725687995, 725687994, 34404729, 34404730, 231256008]], "sights": [(lambda: pl.suite(0), 640, 1, 16, 0, 17), (lambda: pl.suite(1), 1780, -1, 16, 0, 17), (lambda: pl.suite(2), 3560, -1, 16, 0, 17), (lambda: pl.suite(3), 4760, 1, 16, 0, 17), (lambda: pl.suite(0), 2160, -1, 16, 0, 17), (lambda: pl.suite(1), 3920, 1, 16, 0, 17), (lambda: sc.church(False, 26), 2620, -1, 90, 0.4, 14), (lambda: pl.crane(38), 560, -1, 11, 1.1, 6), (lambda: pl.crane(44), 1900, -1, 11, 1.1, 6), (lambda: pl.crane(38), 2480, 1, 11, 1.1, 6), (lambda: pl.crane(40), 3800, 1, 11, 2, 6), (lambda: pl.crane(46), 4980, 1, 11, 1.1, 6)],
        "landmarks": [],
        "structures": [(lambda: pl.covered_footbridge(16, 15), 4164, 0, 0, True), (lambda: pl.covered_footbridge(17, 15, roof=False), 4458, 0, 0, True), (lambda: pl.arm_gantry(11), 325, -14, 0, True), (lambda: pl.arm_gantry(13), 5518, -19, 0, True),
                       (pl.round_podium, 5554, 17, 0, True), (pl.drum_tower, 5525, 44, 0, False), (lambda: pl.tent_roof(70, 20), 142, 33, 0, False),
                       (lambda: pl.underpass_walls(-13, -45), 187, 0, 0, True), (lambda: pl.underpass_walls(16, 45), 187, 0, 0, True), (lambda: pl.underpass_walls(-10, -45, 20), 4146, 0, 0, True), (lambda: pl.underpass_walls(8, 38, 20), 4144, 0, 0, True),
                       (lambda: pl.underpass_walls(-10, -45, 18), 4446, 0, 0, True), (lambda: pl.underpass_walls(8, 40, 18), 4444, 0, 0, True), (lambda: pl.underpass_walls(-13, -45), 5537, 0, 0, True)],
        "banners": [bridge("bridge_1", 5500, "Bridge at the start of the main straight"), bridge("bridge_2", 1732, "Bridge on the run to the second chicane"), bridge("bridge_3", 4164, "Footbridge after the third chicane", shell=2.3), bridge("bridge_4", 4458, "Footbridge on the back straight", shell=2.3),
                    row("straight_1", 5440, 5700, -1, "Boards along the main straight"), row("turn_1", 610, 730, -1, "Boards outside the first chicane"), row("turn_3", 960, 1180, -1, "Boards outside the long right"), row("turn_4", 1850, 1950, 1, "Boards outside the second chicane"),
                    row("turn_6", 2260, 2400, -1, "Boards outside the first park corner"), row("turn_7", 2590, 2720, -1, "Boards outside the second park corner"), row("turn_9", 3750, 3860, -1, "Boards in the third chicane"), row("turn_11", 4870, 5190, -1, "Boards outside the last corner"),
                    tower("tower_1", (700, -20), (500, 0), "Tower at the first chicane"), tower("tower_2", (-700, 190), (-560, 260), "Tower at the last corner")],
    },
    # A former airfield on a windy plateau: wide run-off, long pit building, stands all around.
    "track-aldermoor": {
        "turns": [296, 494, 760, 914, 1108, 1832, 2050, 2410, 2952, 3482, 3578, 3738, 3884, 4046, 4920, 5376, 5460, 5600], "hills": 8, "names": 6, "avenues": {"kind": "TREE_ROWAN", "gap": 16, "count": 220},
        "code": "silver", "origin": (-1.0219112, 52.0695284), "straight": ((-1.0234882, 52.0682672), (-1.0206534, 52.0705469)), "height_limits": (60, 300), "near": 1500, "middle": (440, 90),
        "lap": [55224167, 169854842, 169800226, 169800223, 169800225, 169848882, 1588401720, 169800224, 169800222, 169618242, 169618240, 169618241, 169618245, 169609611, 169730588, 3571477, 169730585, 169730587, 169733768, 169730586, 430075118, 169733766, 169733769, 169733770, 169848880, 169848884, 169848881, 55224168], "pit": [227902927],
        "name": "Aldermoor", "nation": "union", "seed": 152, "width": 14.0, "radius": 1200, "verge": 9, "start": -20, "grid": 20, "pit_straight": (-215, 195), "pit_ease": 50, "tightest": 18, "smooth": 5, "pit_window": (5170, 470),
        "widths": [(720, 980, 1.05), (1760, 2160, 0.95), (3440, 4090, 0.96), (5340, 5660, 1.06)],
        "garages": {"style": "wing", "lean": 1.6, "front": 25.5, "depth": 28, "bays": 44, "bay": 8.0, "middle": -6, "lane": 16.0, "floors": 3, "boxes": 13, "yard": 60, "roof_reach": 9},
        "remove": [(0, 40), (-150, 40), (100, 40), (-41, 20), (-41, -5)],
        "tones": {"TREES_LEAF": (76, 100, 52), "GRASS_A": (78, 104, 48), "GRASS_B": (80, 104, 50)}, "dry": 0.6,
        "tarmac": [(245, 430, -1, 34, {"lead": 0.45}), (440, 620, 1, 18, {}), (690, 850, -1, 26, {"lead": 0.5}), (860, 1010, 1, 22, {}), (1070, 1250, 1, 24, {}), (1730, 1880, 1, 30, {"lead": 0.55}), (1990, 2230, -1, 14, {}), (2880, 3120, -1, 22, {}), (3540, 3690, -1, 12, {}), (4810, 5050, -1, 22, {"lead": 0.4}), (5440, 5720, -1, 26, {})],
        "gravel": [(270, 430, -1, 12, {"gap": 36}), (1750, 1880, 1, 12, {"gap": 32}), (2010, 2240, -1, 18, {"gap": 16}), (2350, 2580, -1, 18, {}), (2900, 3140, -1, 18, {"gap": 24}), (3560, 3700, -1, 16, {"gap": 14}), (3700, 3850, 1, 20, {}), (3860, 4030, -1, 20, {}), (4040, 4160, 1, 16, {}), (4830, 5080, -1, 20, {"gap": 24}), (5480, 5700, -1, 12, {"gap": 28})],
        "paint": [(270, 420, -1, 7, {}), (700, 840, -1, 7, {}), (4830, 5040, -1, 7, {}), (5450, 5700, -1, 7, {})],
        "hard": [(5680, 240, -1, 6), (5680, 240, 1, 4)],
        "verges": [(0, 240, -1, 6), (5690, 5880, -1, 6)],
        "stand_options": {(185, -40): {"depth": 26, "roof": True}, (-160, -42): {"depth": 26}, (520, -400): {"depth": 28}, (630, -505): {"depth": 26}, (790, -525): {"depth": 24}, (900, -515): {"depth": 24}, (755, 585): {"depth": 26}},
        "stands_at": [(5060, -1, 110, 20, {}), (4900, -1, 90, 20, {}), (5520, -1, 130, 22, {"roof": True}), (5640, -1, 70, 22, {"roof": True}), (4560, -1, 120, 16, {}), (1330, 1, 110, 16, {}), (3400, -1, 110, 18, {}), (4300, 1, 100, 16, {}), (600, -1, 90, 18, {}), (2080, -1, 130, 20, {}), (2520, -1, 110, 16, {}), (2980, -1, 120, 20, {}), (3620, -1, 120, 18, {}), (3780, 1, 90, 18, {}), (3960, -1, 110, 20, {}), (4420, 1, 100, 16, {}), (5250, 1, 100, 16, {})],
        "banks": [(1200, 1420, -1, 8, 4), (4180, 4420, -1, 9, 4), (3140, 3380, -1, 9, 4), (2600, 2760, -1, 8, 4), (5120, 5300, -1, 8, 4), (3330, 3460, 1, 8, 3), (4480, 4620, -1, 8, 4)],
        "brake_boards": [(725, -1), (1760, 1), (4825, -1), (5345, -1), (2890, -1)],
        "screens": [(420, 1, 13, 8), (830, 1, 13, 8), (1900, 1, 13, 8), (2190, 1, 11, 8), (3040, 1, 13, 8), (3870, -1, 11, 8), (5050, 1, 13, 8), (5700, -1, 11, 28)],
        "flag_rows": [(1260, 1500, -1, 2.5), (4260, 4500, 1, 2.5), (2560, 2760, 1, 2.5), (40, 220, -1, 2.5)], "villages": [(1300, 1390, 1, 14), (4440, 4540, 1, 14), (3170, 3260, 1, 14)], "drs": [(1180, 1), (4120, -1), (1200, -1)],
        "belts": {"none": 0.2, "scrim": 4, "TREE_OAK": 6, "TREE_ROWAN": 4, "TREE_BUSH": 3, "mound": 3, "cabins": 3}, "camps": 12, "fences": [(1100, 1720, -1), (1280, 1700, 1), (2420, 2860, -1), (4120, 4780, -1), (4160, 4700, 1), (5080, 5340, -1)],
        "bank": (13, 60), "height_smooth": 24, "cars": 1300, "parked": 0.6, "pitched_below": 260,
        "trees": {"detail": 60, "count": 4200, "space": 5.0, "canopy": 13, "loose": 0.008, "size": 1.0, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 3, "TREE_BUSH": 4}},
        "far": 8600, "far_look": {"wood": (44, 62, 34), "open": (96, 110, 58), "wood_slope": (0.05, 0.16)},
        "look": {"asphalt": (84, 84, 83), "wall": (24, 36, 74), "waves": ((190, 30, 44), (226, 228, 232)), "scrim": ((20, 34, 78), (240, 240, 238), (196, 30, 46)), "flags": [(230, 230, 228), (20, 40, 96), (200, 30, 46)], "seats": [(36, 60, 116), (190, 196, 204), (170, 38, 46)], "tiles": (116, 74, 56),
                 "house": (176, 116, 84), "house_b": (206, 196, 174), "bands": [(0, 1.8, (44, 92, 56)), (1.8, 2.0, (200, 200, 196)), (4.4, 7.6, (30, 50, 104)), (8.0, 9.0, (168, 36, 44))], "paint": ((34, 54, 108), (170, 176, 184)), "roof": (206, 210, 214)},
        "glass": {(-42, -50): 16.0}, "sights": [(lambda: pl.suite(0), 1230, -1, 16, 0, 17), (lambda: pl.suite(1), 1500, 1, 16, 0, 17), (lambda: pl.suite(2), 2520, 1, 16, 0, 17), (lambda: pl.suite(3), 2720, -1, 16, 0, 17), (lambda: pl.suite(0), 4200, -1, 16, 0, 17), (lambda: pl.suite(1), 4640, 1, 16, 0, 17), (lambda: pl.suite(2), 5300, -1, 16, 0, 17), (lambda: pl.suite(3), 450, 1, 16, 0, 17), (lambda: pl.suite(1), 1080, -1, 16, 0, 17), (lambda: pl.suite(2), 3300, 1, 16, 0, 17), (sc.big_wheel, 4980, 1, 60, 0, 24), (pl.hangar, 1350, -1, 60, 0.2, 30), (pl.hangar, 4350, -1, 46, -0.1, 30), (pl.hangar, 2620, -1, 40, 0, 30), (lambda: pl.crane(38), 850, 1, 11, 1.1, 6), (lambda: pl.crane(44), 1990, 1, 11, 1.1, 6), (lambda: pl.crane(38), 3000, 1, 11, 1.1, 6), (lambda: pl.crane(40), 3780, -1, 11, 2, 6), (lambda: pl.crane(46), 4860, 1, 11, 1.1, 6), (lambda: pl.crane(36), 5600, 1, 11, 2, 6), (lambda: pl.fan_village(0), 560, 1, 14, 0, 26), (lambda: pl.fan_village(1), 1000, -1, 14, 0, 26), (lambda: pl.fan_village(2), 1620, -1, 14, 0, 26), (lambda: pl.fan_village(3), 2300, 1, 14, 0, 26), (lambda: pl.fan_village(4), 2440, 1, 14, 0, 26), (lambda: pl.fan_village(5), 3020, 1, 14, 0, 26), (lambda: pl.fan_village(6), 3480, 1, 14, 0, 26), (lambda: pl.fan_village(7), 3930, 1, 14, 0, 26), (lambda: pl.fan_village(8), 4260, -1, 14, 0, 26), (lambda: pl.fan_village(9), 4700, -1, 14, 0, 26), (lambda: pl.fan_village(10), 5180, 1, 14, 0, 26), (lambda: pl.fan_village(11), 5420, 1, 14, 0, 26), (lambda: pl.cottages(0, 5, False), 900, -1, 60, 0.2, 36), (lambda: pl.cottages(1, 5, True), 1560, 1, 80, 0.2, 36), (lambda: pl.cottages(2, 5, False), 2560, 1, 70, 0.2, 36), (lambda: pl.cottages(3, 5, False), 3300, -1, 70, 0.2, 36), (lambda: pl.cottages(4, 5, True), 4060, 1, 60, 0.2, 36), (lambda: pl.cottages(5, 5, False), 4620, -1, 90, 0.2, 36), (lambda: pl.cottages(6, 5, True), 5250, -1, 80, 0.2, 36), (lambda: pl.turbine(70, 34, 0.0), 1240, -1, 330, 0.3, 8), (lambda: pl.turbine(76, 34, 0.5), 1420, -1, 420, 0.3, 8), (lambda: pl.turbine(82, 34, 1.0), 1620, -1, 350, 0.3, 8), (lambda: pl.turbine(70, 34, 1.5), 3350, 1, 330, 0.3, 8), (lambda: pl.turbine(76, 34, 2.0), 3560, 1, 420, 0.3, 8), (lambda: pl.turbine(82, 34, 2.5), 4300, 1, 380, 0.3, 8), (lambda: pl.turbine(70, 34, 3.0), 4540, 1, 300, 0.3, 8)],
        "landmarks": [], "early": [pl.aldermoor],
        "structures": [(lambda: pl.road_bridge(15, 13), 1474, 0, 0, True), (lambda: pl.road_bridge(15, 12), 4358, 0, 0, True)],
        "banners": [bridge("bridge_1", 5213, "Bridge at the pit entry"), bridge("bridge_2", 1474, "Road bridge on the second straight", shell=4.1), bridge("bridge_3", 2570, "Bridge on the old main straight"), bridge("bridge_4", 4358, "Road bridge on the long straight", shell=4.1),
                    row("straight_1", 20, 220, -1, "Boards along the main straight"), row("turn_1", 290, 420, -1, "Boards outside turn 1"), row("turn_3", 720, 840, -1, "Boards outside turn 3"), row("turn_6", 1770, 1880, 1, "Boards outside turn 6"),
                    row("turn_7", 2040, 2200, -1, "Boards outside the long right"), row("turn_9", 2920, 3120, -1, "Boards outside turn 9"), row("turn_11", 3570, 3680, -1, "Boards in the fast esses"), row("turn_15", 4840, 5060, -1, "Boards outside turn 15"), row("turn_18", 5480, 5680, -1, "Boards outside the last corner"),
                    tower("tower_1", (330, -60), (150, 0), "Tower at turn 1"), tower("tower_2", (560, 445), (640, 300), "Tower at the hairpin")],
    },
    # A bowl on the edge of a huge city: two lakes, steep ground, houses on every hill, run against the clock.
    "track-lagoverde": {
        "turns": [306, 412, 596, 1376, 1562, 2054, 2200, 2296, 2436, 2718, 2932, 3220, 3350, 3480, 3614], "hills": 5, "names": 5, "avenues": {"kind": "TREE_ROWAN", "gap": 15, "count": 320},
        "code": "interlagos", "origin": (-46.6997397, -23.7045716), "straight": ((-46.7001272, -23.703224), (-46.6993709, -23.7059045)), "height_limits": (680, 900), "near": 1150, "middle": (-250, -345), "blur": (735, 2.2),
        "lap": [138567241, 131439569, 189535473, 807691487, 138566995, 138567001, 138566996, 807691486, 138567000, 138566997, 138566994, 138567002, 190164735, 138566998, 138566993, 190164734, 138566999, 138567236, 189535472, 190164736, 138567242, 190164737, 138567239, 138567234, 190164733], "pit": [33779109],
        "name": "Lago Verde", "nation": "lozenge", "seed": 163, "width": 13.0, "radius": 900, "verge": 7, "start": -74, "grid": 20, "pit_straight": (-330, 165), "pit_ease": 40, "tightest": 18, "smooth": 5, "pit_window": (3960, 730),
        "widths": [(240, 460, 1.12), (2240, 2800, 0.95), (3170, 3280, 1.06)], "banked": [(470, 740, 0.05), (3540, 3700, 0.045), (1950, 2170, 0.04)],
        "garages": {"side": -1, "style": "flat", "lean": 0.8, "front": 22.5, "depth": 22, "bays": 40, "bay": 7.0, "middle": 14, "lane": 14.5, "floors": 2, "boxes": 13, "yard": 34, "roof_reach": 7},
        "remove": [(20, -50), (-100, -50), (100, -50), (150, -50), (-150, -45)],
        "tones": {"TREES_LEAF": (70, 96, 46), "GRASS_A": (84, 108, 48), "GRASS_B": (88, 108, 50)}, "dry": 0.8,
        "tarmac": [(240, 370, 1, 24, {"lead": 0.5}), (375, 480, -1, 12, {}), (560, 780, 1, 10, {}), (1310, 1470, 1, 24, {"lead": 0.45}), (3150, 3300, 1, 20, {"lead": 0.45}), (1940, 2110, -1, 14, {}), (2650, 2790, -1, 10, {})],
        "gravel": [(1340, 1480, 1, 12, {"gap": 26}), (1490, 1680, 1, 14, {}), (1960, 2210, -1, 14, {"gap": 16}), (2240, 2380, -1, 13, {}), (2370, 2540, 1, 13, {}), (2850, 3060, 1, 17, {})],
        "paint": [(260, 360, 1, 6, {}), (1330, 1450, 1, 6, {}), (3170, 3290, 1, 6, {})],
        "hard": [(4000, 250, 1, 4), (4000, 250, -1, 4)],
        "verges": [(0, 240, 1, 5), (3700, 4307, 1, 4)],
        "stand_options": {(-140, 20): {"roof": True, "depth": 20}, (-45, 22): {"depth": 20}, (80, 26): {"depth": 22, "roof": True}},
        "stands_at": [(330, 1, 110, 20, {}), (640, 1, 170, 20, {}), (790, 1, 90, 18, {}), (3800, 1, 150, 16, {}), (3640, 1, 110, 16, {}), (1400, 1, 90, 16, {}), (3230, 1, 80, 16, {}), (1580, 1, 110, 18, {}), (2060, -1, 110, 18, {}), (2300, -1, 90, 16, {}), (2720, -1, 90, 16, {}), (900, -1, 100, 16, {})],
        "banks": [(1560, 1700, 1, 8, 3), (3420, 3560, 1, 8, 4), (2880, 3020, 1, 8, 3)],
        "brake_boards": [(255, 1), (1330, 1), (1955, -1), (2675, -1), (3185, 1)],
        "screens": [(460, 1, 13, 8), (1480, 1, 11, 8), (2190, -1, 11, 8), (2540, 1, 11, 8), (3310, 1, 13, 8), (4100, 1, 11, 7)],
        "flag_rows": [(3700, 3960, 1, 2.0), (800, 1040, 1, 2.5), (40, 220, 1, 2.0)], "villages": [(1100, 1190, 1, 14)], "drs": [(3780, -1), (820, 1)],
        "belts": {"none": 0.4, "scrim": 4, "TREE_OAK": 4, "TREE_BUSH": 4, "PALM": 2.5, "mound": 1.5, "cabins": 1}, "rows_back": (12.0, 18.5), "palms_back": (12.5,), "camps": 0,
        "bank": (12, 48), "height_smooth": 17, "cars": 620, "parked": 0.6, "pitched_below": 130, "skyline": [(0, 360, 1450, 80, 80), (0, 360, 2100, 80, 120), (150, 330, 2900, 60, 190), (330, 510, 3200, 50, 160)],
        "trees": {"detail": 55, "count": 4600, "space": 4.8, "canopy": 12, "loose": 0.006, "size": 0.95, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 2, "TREE_BUSH": 4, "PALM": 0.8}},
        "far": 8600, "far_look": {"wood": (58, 78, 44), "open": (134, 122, 110), "wood_slope": (0.12, 0.24)},
        "look": {"asphalt": (62, 60, 60), "wall": (246, 206, 40), "waves": ((20, 122, 62), (24, 62, 140)), "scrim": ((20, 116, 60), (244, 216, 60), (26, 62, 142)), "flags": [(24, 128, 66), (240, 206, 50), (36, 72, 150)], "seats": [(230, 180, 40), (36, 116, 66), (40, 78, 150)], "tiles": (158, 92, 62),
                 "house": (214, 196, 168), "house_b": (190, 116, 82), "dirt": (134, 84, 56), "soil": (124, 82, 54), "bands": [(0, 1.8, (34, 110, 62)), (1.8, 2.0, (204, 204, 200)), (4.4, 7.4, (34, 72, 140)), (7.8, 8.6, (216, 176, 50))], "paint": ((34, 72, 140), (214, 180, 60)), "water": (44, 62, 52)},
        "town_style": "brick", "stone": 0.6, "town": (560, 34), "infill": (38, 640, 9.0), "sights": [(lambda: pl.suite(1), 520, -1, 16, 0, 17), (lambda: pl.suite(2), 900, 1, 16, 0, 17), (lambda: pl.suite(3), 1240, 1, 16, 0, 17), (lambda: pl.suite(0), 2560, -1, 16, 0, 17), (lambda: pl.suite(2), 3080, 1, 16, 0, 17), (lambda: pl.suite(1), 3500, -1, 16, 0, 17), (lambda: sc.church(False, 24), 1650, 1, 80, 0.4, 12), (lambda: pl.crane(38), 420, 1, 11, 1.1, 6), (lambda: pl.crane(44), 1500, 1, 11, 1.1, 6), (lambda: pl.crane(38), 2260, 1, 11, 1.1, 6), (lambda: pl.crane(40), 3260, -1, 11, 2, 6), (lambda: pl.fan_village(20), 440, -1, 14, 0, 26), (lambda: pl.fan_village(21), 1040, 1, 14, 0, 26), (lambda: pl.fan_village(22), 1260, -1, 14, 0, 26), (lambda: pl.fan_village(23), 1900, -1, 14, 0, 26), (lambda: pl.fan_village(24), 2420, -1, 14, 0, 26), (lambda: pl.fan_village(25), 2760, 1, 14, 0, 26), (lambda: pl.fan_village(26), 3380, -1, 14, 0, 26), (lambda: pl.fan_village(27), 3900, 1, 14, 0, 26)],
        "landmarks": [], "early": [pl.lagoverde],
        "structures": [(lambda: pl.covered_footbridge(24, 16, stairs=(1, -1)), 248, 0, 0, True)],
        "banners": [bridge("bridge_1", 248, "Footbridge over the main straight", shell=2.3), bridge("bridge_2", 950, "Bridge on the back straight"), bridge("bridge_3", 3775, "Bridge at the top of the climb"), bridge("bridge_4", 4215, "Bridge before the main straight"),
                    row("straight_1", 20, 200, 1, "Boards along the main straight"), row("turn_1", 260, 370, 1, "Boards outside turn 1"), row("turn_3", 580, 740, 1, "Boards outside turn 3"), row("turn_4", 1330, 1450, 1, "Boards outside turn 4"), row("turn_6", 1970, 2170, -1, "Boards outside turn 6"),
                    row("turn_8", 2260, 2360, -1, "Boards outside turn 8"), row("turn_10", 2670, 2780, -1, "Boards outside the slow right"), row("turn_12", 3180, 3290, 1, "Boards outside turn 12"), row("climb", 3700, 3900, 1, "Boards on the climb to the finish"),
                    tower("tower_1", (270, 20), (100, 0), "Tower at turn 1"), tower("tower_2", (-450, -730), (-300, -650), "Tower at turn 4")],
    },
    # Streets of a small town between a harbour and a cliff: rails everywhere, a tunnel, a hairpin below a hotel.
    "track-helene": {
        "turns": [292, 570, 804, 978, 1190, 1298, 1392, 1474, 1690, 2112, 2152, 2404, 2530, 2588, 2720, 2772, 2862, 2984, 3060], "hills": 0, "names": 2, "avenues": {"kind": "PALM", "gap": 13, "count": 160}, "loops_off": [850261588, 1470365906, 1081401613, 1081401614, 1081401615, 1081401616, 1081401617, 1470365907, 1148199871, 1388331347],
        "code": "monaco", "origin": (7.4216384, 43.7338186), "straight": ((7.4218748, 43.7332072), (7.4213902, 43.7344302)), "height_limits": (0, 1300), "near": 1150, "middle": (220, 450), "lap": [1], "pit": [2],
        "name": "Port Helene", "pit_window": (3016, 118), "seed": 174, "width": 9.8, "radius": 900, "verge": 1.5, "start": 70, "grid": 20, "pit_straight": (-66, 80), "pit_ease": 26, "tightest": 11, "smooth": 4, "height_smooth": 8, "lap_fix": hairpin, "sea": 0.3,
        "profile": HELENE_HEIGHTS, "town_style": "riviera", "even_entry": True, "town": (520, 120), "bank": (7, 30),
        "garages": {"style": "flat", "lean": 0.4, "fins": False, "front": 19.5, "depth": 13, "bays": 24, "bay": 5.2, "middle": 10, "lane": 13.4, "floors": 3, "boxes": 13, "yard": 3, "roof_reach": 3, "tower": 0},
        "tones": {"TREES_LEAF": (74, 96, 50)}, "dry": 0.8, "hard_verge": 1.5, "stone": 0.72, "terraces": True,
        "tarmac": [(262, 312, -1, 4, {}), (2095, 2190, 1, 8, {}), (1150, 1215, -1, 5, {})], "gravel": [], "wall_within": 0, "rail_boards": 30, "camps": 0,
        "stands_at": [(3190, -1, 80, 9, {}), (2230, -1, 60, 11, {}), (2330, -1, 90, 12, {}), (2580, -1, 70, 13, {}), (2700, -1, 70, 13, {}), (2860, -1, 60, 12, {}), (3060, -1, 50, 10, {})],
        "brake_boards": [(290, -1), (1165, -1), (2100, -1), (2440, 1)], "screens": [(330, -1, 8, 7), (2620, 1, 8, 7), (3020, -1, 8, 8)], "flag_rows": [(60, 230, -1, 1.5), (2220, 2380, -1, 1.5)],
        "tunnel": ((545, 887), (285, 615)), "tunnel_sides": (1, -1), "clearings": [((440, 679), 40), ((372, 78), 12)], "early": [pl.helene],
        "belts": {"none": 1}, "cars": 300, "parked": 0.7, "pitched_below": 0,
        "trees": {"detail": 45, "count": 1500, "space": 6.5, "canopy": 9, "loose": 0.012, "size": 0.75, "mix": {"TREE_OAK": 3, "TREE_ROWAN": 1.5, "TREE_BUSH": 5, "PALM": 2.5}},
        "far": 8600, "far_look": {"wood": (74, 86, 58), "open": (158, 146, 124), "wood_slope": (0.12, 0.3), "bare": (420, (150, 142, 130))},
        "look": {"asphalt": (80, 80, 81), "scrim": ((180, 32, 42), (240, 238, 232), (196, 164, 92)), "flags": [("h", [(206, 34, 48), (240, 238, 234)]), (206, 34, 48), (240, 238, 234)], "seats": [(40, 78, 130), (190, 40, 46), (206, 208, 210)], "tiles": (186, 104, 74), "house": (232, 210, 170), "house_b": (226, 178, 150), "water": (20, 74, 92), "asphalt": (92, 91, 90), "rock": (168, 158, 142)},
        "landmarks": [],
        "banners": [bridge("bridge_1", 150, "Bridge over the start straight"), bridge("bridge_2", 560, "Bridge on the climb"), bridge("bridge_3", 2290, "Bridge at the harbour"), bridge("bridge_4", 2560, "Bridge before the pool"),
                    row("straight_1", 20, 140, -1, "Boards along the start straight"), row("turn_1", 270, 330, -1, "Boards outside turn 1"), row("climb", 420, 640, 1, "Boards on the climb"), row("square", 880, 960, -1, "Boards on the square"), row("turn_5", 1150, 1220, -1, "Boards outside turn 5"),
                    row("hairpin", 1270, 1345, -1, "Boards outside the hairpin"), row("turn_8", 1440, 1505, -1, "Boards before the tunnel"), row("turn_10", 2090, 2190, -1, "Boards at the harbour chicane"), row("turn_12", 2380, 2450, 1, "Boards outside turn 12"), row("pool", 2640, 2740, -1, "Boards at the pool"), row("turn_18", 2990, 3060, -1, "Boards outside the slow right")],
    },
}
for spec in MORE.values():
    spec["raceways"] = "more.pkl"
