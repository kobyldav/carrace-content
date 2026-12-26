"""What the maps do not say about the second group of real circuits.

The keys mean the same as in real_circuits.py; build_more.py adds a few of its own.
"""


def bridge(slot, at, place):
    return {"slot": slot, "kind": "bridge", "at": at, "place": place}


def row(slot, start, end, side, place):
    return {"slot": slot, "kind": "row", "from": start, "to": end, "side": side, "place": place}


def tower(slot, position, face, place):
    return {"slot": slot, "kind": "tower", "position": position, "face": face, "place": place}


MORE = {
    # Fast lap through the old park of a palace, with the ruins of a banked oval beside it.
    "track-verdano": {
        "code": "monza", "origin": (9.2809913, 45.6178223), "straight": ((9.2807694, 45.616193), (9.2814093, 45.6206107)), "height_limits": (100, 1500), "near": 1600, "middle": (480, 480),
        "lap": [19842206, 179968242, 179968264, 179968220, 179968262, 179968245, 179968263, 179968229, 179968251, 179968230, 179968252, 179968228, 1443867792, 1443867793, 179968254, 179968226, 179968249, 179968239, 179968257, 179968234], "pit": [38168747],
        "name": "Parco Verdano", "seed": 141, "width": 12.0, "radius": 1350, "verge": 8, "start": 86, "grid": 20, "pit_straight": (-260, 190), "pit_ease": 60, "tightest": 18, "smooth": 5,
        "widths": [(560, 650, 1.12), (4830, 5230, 1.08), (3640, 3920, 0.95), (2216, 2380, 0.95)],
        "garages": {"style": "flat", "lean": 0.4, "fins": False, "front": 21.5, "depth": 20, "bays": 40, "bay": 6.6, "middle": -22, "lane": 14.0, "floors": 3, "boxes": 13, "yard": 58},
        "remove": [(-55, 40), (115, 40), (-150, 40), (-20, 40), (30, 40), (90, 40)],
        "tones": {"GRASS_A": (72, 98, 44), "GRASS_B": (74, 98, 46)}, "dry": 0.45,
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
        "look": {"wall": (222, 224, 222), "teeth": (30, 110, 62), "scrim": ((22, 104, 58), (240, 240, 236), (196, 34, 42)), "flags": [("v", [(24, 128, 70), (240, 240, 236), (204, 36, 46)]), (204, 36, 46), (24, 128, 70)], "seats": [(176, 40, 44), (200, 204, 206), (40, 108, 70)], "tiles": (150, 84, 58),
                 "house": (226, 206, 164), "house_b": (206, 160, 112), "steel": (54, 96, 74), "accent": (24, 100, 60), "bands": [(0, 1.6, (36, 104, 62)), (1.6, 1.8, (200, 200, 196)), (4.4, 7.4, (150, 30, 36)), (7.8, 8.6, (36, 104, 62))], "paint": ((150, 34, 36), (196, 196, 190)), "turf": (38, 96, 52), "canopy": (62, 78, 42)},
        "landmarks": [],
        "banners": [bridge("bridge_1", 300, "Bridge over the main straight"), bridge("bridge_2", 1560, "Bridge on the run to the second chicane"), bridge("bridge_3", 2900, "Bridge on the run to the third chicane"), bridge("bridge_4", 4240, "Bridge on the back straight"),
                    row("straight_1", 5440, 5700, -1, "Boards along the main straight"), row("turn_1", 610, 730, -1, "Boards outside the first chicane"), row("turn_3", 960, 1180, -1, "Boards outside the long right"), row("turn_4", 1850, 1950, 1, "Boards outside the second chicane"),
                    row("turn_6", 2260, 2400, -1, "Boards outside the first park corner"), row("turn_7", 2590, 2720, -1, "Boards outside the second park corner"), row("turn_9", 3750, 3860, -1, "Boards in the third chicane"), row("turn_11", 4870, 5190, -1, "Boards outside the last corner"),
                    tower("tower_1", (700, -20), (500, 0), "Tower at the first chicane"), tower("tower_2", (-700, 190), (-560, 260), "Tower at the last corner")],
    },
    # A former airfield on a windy plateau: wide run-off, long pit building, stands all around.
    "track-aldermoor": {
        "code": "silver", "origin": (-1.0219112, 52.0695284), "straight": ((-1.0234882, 52.0682672), (-1.0206534, 52.0705469)), "height_limits": (60, 300), "near": 1500, "middle": (440, 90),
        "lap": [55224167, 169854842, 169800226, 169800223, 169800225, 169848882, 1588401720, 169800224, 169800222, 169618242, 169618240, 169618241, 169618245, 169609611, 169730588, 3571477, 169730585, 169730587, 169733768, 169730586, 430075118, 169733766, 169733769, 169733770, 169848880, 169848884, 169848881, 55224168], "pit": [227902927],
        "name": "Aldermoor", "nation": "union", "seed": 152, "width": 14.0, "radius": 1200, "verge": 9, "start": -20, "grid": 20, "pit_straight": (-215, 195), "pit_ease": 50, "tightest": 18, "smooth": 5, "pit_window": (5170, 470),
        "widths": [(720, 980, 1.05), (1760, 2160, 0.95), (3440, 4090, 0.96), (5340, 5660, 1.06)],
        "garages": {"style": "wing", "lean": 1.6, "front": 25.5, "depth": 28, "bays": 44, "bay": 8.0, "middle": -6, "lane": 16.0, "floors": 3, "boxes": 13, "yard": 60, "roof_reach": 9},
        "remove": [(0, 40), (-150, 40), (100, 40), (-41, 20), (-41, -5)],
        "tones": {"GRASS_A": (78, 104, 48), "GRASS_B": (80, 104, 50)}, "dry": 0.6,
        "tarmac": [(245, 430, -1, 34, {"lead": 0.45}), (440, 620, 1, 18, {}), (690, 850, -1, 26, {"lead": 0.5}), (860, 1010, 1, 22, {}), (1070, 1250, 1, 24, {}), (1730, 1880, 1, 30, {"lead": 0.55}), (1990, 2230, -1, 14, {}), (2880, 3120, -1, 22, {}), (3540, 3690, -1, 12, {}), (4810, 5050, -1, 22, {"lead": 0.4}), (5440, 5720, -1, 26, {})],
        "gravel": [(270, 430, -1, 12, {"gap": 36}), (1750, 1880, 1, 12, {"gap": 32}), (2010, 2240, -1, 18, {"gap": 16}), (2350, 2580, -1, 18, {}), (2900, 3140, -1, 18, {"gap": 24}), (3560, 3700, -1, 16, {"gap": 14}), (3700, 3850, 1, 20, {}), (3860, 4030, -1, 20, {}), (4040, 4160, 1, 16, {}), (4830, 5080, -1, 20, {"gap": 24}), (5480, 5700, -1, 12, {"gap": 28})],
        "paint": [(270, 420, -1, 7, {}), (700, 840, -1, 7, {}), (4830, 5040, -1, 7, {}), (5450, 5700, -1, 7, {})],
        "hard": [(5680, 240, -1, 6), (5680, 240, 1, 4)],
        "verges": [(0, 240, -1, 6), (5690, 5880, -1, 6)],
        "stand_options": {(185, -40): {"depth": 26, "roof": True}, (-160, -42): {"depth": 26}, (520, -400): {"depth": 28}, (630, -505): {"depth": 26}, (790, -525): {"depth": 24}, (900, -515): {"depth": 24}, (755, 585): {"depth": 26}},
        "stands_at": [(5060, -1, 110, 20, {}), (4900, -1, 90, 20, {}), (5520, -1, 130, 22, {"roof": True}), (5640, -1, 70, 22, {"roof": True}), (4560, -1, 120, 16, {})],
        "banks": [(1200, 1420, -1, 8, 4), (4180, 4420, -1, 9, 4), (3140, 3380, -1, 9, 4), (2600, 2760, -1, 8, 4), (5120, 5300, -1, 8, 4)],
        "brake_boards": [(725, -1), (1760, 1), (4825, -1), (5345, -1), (2890, -1)],
        "screens": [(420, 1, 13, 8), (830, 1, 13, 8), (1900, 1, 13, 8), (2190, 1, 11, 8), (3040, 1, 13, 8), (3870, -1, 11, 8), (5050, 1, 13, 8), (5700, -1, 11, 28)],
        "flag_rows": [(1260, 1500, -1, 2.5), (4260, 4500, 1, 2.5), (2560, 2760, 1, 2.5), (40, 220, -1, 2.5)], "villages": [(1300, 1390, 1, 14), (4440, 4540, 1, 14), (3170, 3260, 1, 14)], "drs": [(1180, 1), (4120, -1), (1200, -1)],
        "belts": {"none": 3, "scrim": 4, "TREE_OAK": 2, "TREE_ROWAN": 2, "TREE_BUSH": 4, "mound": 4, "cabins": 2}, "camps": 9,
        "bank": (13, 60), "height_smooth": 24, "cars": 1300, "parked": 0.6, "pitched_below": 260,
        "trees": {"detail": 60, "count": 4200, "space": 5.0, "canopy": 13, "loose": 0.002, "size": 1.0, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 3, "TREE_BUSH": 4}},
        "far": 8600, "far_look": {"wood": (44, 62, 34), "open": (96, 110, 58), "wood_slope": (0.05, 0.16)},
        "look": {"wall": (24, 36, 74), "waves": ((190, 30, 44), (226, 228, 232)), "scrim": ((20, 34, 78), (240, 240, 238), (196, 30, 46)), "flags": [(230, 230, 228), (20, 40, 96), (200, 30, 46)], "seats": [(36, 60, 116), (190, 196, 204), (170, 38, 46)], "tiles": (116, 74, 56),
                 "house": (176, 116, 84), "house_b": (206, 196, 174), "bands": [(0, 1.8, (44, 92, 56)), (1.8, 2.0, (200, 200, 196)), (4.4, 7.6, (30, 50, 104)), (8.0, 9.0, (168, 36, 44))], "paint": ((34, 54, 108), (170, 176, 184)), "roof": (206, 210, 214)},
        "landmarks": [],
        "banners": [bridge("bridge_1", 5760, "Bridge at the start of the main straight"), bridge("bridge_2", 1440, "Bridge on the second straight"), bridge("bridge_3", 2660, "Bridge on the old main straight"), bridge("bridge_4", 4480, "Bridge on the long straight"),
                    row("straight_1", 20, 220, -1, "Boards along the main straight"), row("turn_1", 290, 420, -1, "Boards outside turn 1"), row("turn_3", 720, 840, -1, "Boards outside turn 3"), row("turn_6", 1770, 1880, 1, "Boards outside turn 6"),
                    row("turn_7", 2040, 2200, -1, "Boards outside the long right"), row("turn_9", 2920, 3120, -1, "Boards outside turn 9"), row("turn_11", 3570, 3680, -1, "Boards in the fast esses"), row("turn_15", 4840, 5060, -1, "Boards outside turn 15"), row("turn_18", 5480, 5680, -1, "Boards outside the last corner"),
                    tower("tower_1", (330, -60), (150, 0), "Tower at turn 1"), tower("tower_2", (560, 445), (640, 300), "Tower at the hairpin")],
    },
    # A bowl on the edge of a huge city: two lakes, steep ground, houses on every hill, run against the clock.
    "track-lagoverde": {
        "code": "interlagos", "origin": (-46.6997397, -23.7045716), "straight": ((-46.7001272, -23.703224), (-46.6993709, -23.7059045)), "height_limits": (680, 900), "near": 1150, "middle": (-250, -345), "blur": (735, 2.2),
        "lap": [138567241, 131439569, 189535473, 807691487, 138566995, 138567001, 138566996, 807691486, 138567000, 138566997, 138566994, 138567002, 190164735, 138566998, 138566993, 190164734, 138566999, 138567236, 189535472, 190164736, 138567242, 190164737, 138567239, 138567234, 190164733], "pit": [33779109],
        "name": "Lago Verde", "nation": "lozenge", "seed": 163, "width": 13.0, "radius": 900, "verge": 7, "start": -74, "grid": 20, "pit_straight": (-330, 165), "pit_ease": 40, "tightest": 18, "smooth": 5, "pit_window": (3960, 730),
        "widths": [(240, 460, 1.12), (2240, 2800, 0.95), (3170, 3280, 1.06)], "banked": [(470, 740, 0.05), (3540, 3700, 0.045), (1950, 2170, 0.04)],
        "garages": {"side": -1, "style": "flat", "lean": 0.8, "front": 22.5, "depth": 22, "bays": 40, "bay": 7.0, "middle": 14, "lane": 14.5, "floors": 2, "boxes": 13, "yard": 34, "roof_reach": 7},
        "remove": [(20, -50), (-100, -50), (100, -50), (150, -50), (-150, -45)],
        "tones": {"GRASS_A": (84, 108, 48), "GRASS_B": (88, 108, 50)}, "dry": 0.8,
        "tarmac": [(240, 370, 1, 24, {"lead": 0.5}), (375, 480, -1, 12, {}), (560, 780, 1, 10, {}), (1310, 1470, 1, 24, {"lead": 0.45}), (3150, 3300, 1, 20, {"lead": 0.45}), (1940, 2110, -1, 14, {}), (2650, 2790, -1, 10, {})],
        "gravel": [(1340, 1480, 1, 12, {"gap": 26}), (1490, 1680, 1, 14, {}), (1960, 2210, -1, 14, {"gap": 16}), (2240, 2380, -1, 13, {}), (2370, 2540, 1, 13, {}), (2850, 3060, 1, 17, {})],
        "paint": [(260, 360, 1, 6, {}), (1330, 1450, 1, 6, {}), (3170, 3290, 1, 6, {})],
        "hard": [(4000, 250, 1, 4), (4000, 250, -1, 4)],
        "verges": [(0, 240, 1, 5), (3700, 4307, 1, 4)],
        "stand_options": {(-140, 20): {"roof": True, "depth": 20}, (-45, 22): {"depth": 20}, (80, 26): {"depth": 22, "roof": True}},
        "stands_at": [(330, 1, 110, 20, {}), (640, 1, 170, 20, {}), (790, 1, 90, 18, {}), (3800, 1, 150, 16, {}), (3640, 1, 110, 16, {}), (1400, 1, 90, 16, {}), (3230, 1, 80, 16, {})],
        "banks": [(1560, 1700, 1, 8, 3), (3420, 3560, 1, 8, 4), (2880, 3020, 1, 8, 3)],
        "brake_boards": [(255, 1), (1330, 1), (1955, -1), (2675, -1), (3185, 1)],
        "screens": [(460, 1, 13, 8), (1480, 1, 11, 8), (2190, -1, 11, 8), (2540, 1, 11, 8), (3310, 1, 13, 8), (4100, 1, 11, 7)],
        "flag_rows": [(3700, 3960, 1, 2.0), (800, 1040, 1, 2.5), (40, 220, 1, 2.0)], "villages": [(1100, 1190, 1, 14)], "drs": [(3780, -1), (820, 1)],
        "belts": {"none": 1.5, "scrim": 4, "TREE_OAK": 4, "TREE_BUSH": 4, "PALM": 2.5, "mound": 1.5, "cabins": 1}, "rows_back": (12.0, 18.5), "palms_back": (12.5,), "camps": 0,
        "bank": (12, 48), "height_smooth": 17, "cars": 620, "parked": 0.6, "pitched_below": 130, "skyline": [(150, 330, 2600, 60, 150), (150, 330, 3600, 60, 210), (330, 510, 3200, 60, 150)],
        "trees": {"detail": 55, "count": 4600, "space": 4.8, "canopy": 12, "loose": 0.006, "size": 0.95, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 2, "TREE_BUSH": 4, "PALM": 0.8}},
        "far": 8600, "far_look": {"wood": (58, 78, 44), "open": (134, 122, 110), "wood_slope": (0.12, 0.24)},
        "look": {"wall": (246, 206, 40), "waves": ((20, 122, 62), (24, 62, 140)), "scrim": ((20, 116, 60), (244, 216, 60), (26, 62, 142)), "flags": [(24, 128, 66), (240, 206, 50), (36, 72, 150)], "seats": [(230, 180, 40), (36, 116, 66), (40, 78, 150)], "tiles": (158, 92, 62),
                 "house": (214, 196, 168), "house_b": (190, 116, 82), "dirt": (134, 84, 56), "soil": (124, 82, 54), "asphalt": (90, 88, 86), "bands": [(0, 1.8, (34, 110, 62)), (1.8, 2.0, (204, 204, 200)), (4.4, 7.4, (34, 72, 140)), (7.8, 8.6, (216, 176, 50))], "paint": ((34, 72, 140), (214, 180, 60)), "water": (44, 62, 52)},
        "landmarks": [],
        "banners": [bridge("bridge_1", 4140, "Bridge over the main straight"), bridge("bridge_2", 960, "Bridge on the back straight"), bridge("bridge_3", 1790, "Bridge on the run down to the lake"), bridge("bridge_4", 3440, "Bridge on the climb"),
                    row("straight_1", 20, 200, 1, "Boards along the main straight"), row("turn_1", 260, 370, 1, "Boards outside turn 1"), row("turn_3", 580, 740, 1, "Boards outside turn 3"), row("turn_4", 1330, 1450, 1, "Boards outside turn 4"), row("turn_6", 1970, 2170, -1, "Boards outside turn 6"),
                    row("turn_8", 2260, 2360, -1, "Boards outside turn 8"), row("turn_10", 2670, 2780, -1, "Boards outside the slow right"), row("turn_12", 3180, 3290, 1, "Boards outside turn 12"), row("climb", 3700, 3900, 1, "Boards on the climb to the finish"),
                    tower("tower_1", (270, 20), (100, 0), "Tower at turn 1"), tower("tower_2", (-450, -730), (-300, -650), "Tower at turn 4")],
    },
    "track-helene": {"code": "monaco", "origin": (7.4216384, 43.7338186), "straight": ((7.4218748, 43.7332072), (7.4213902, 43.7344302)), "height_limits": (0, 1300), "near": 1150, "middle": (220, 450), "lap": [1], "pit": [2]},
}
for spec in MORE.values():
    spec["raceways"] = "more.pkl"
