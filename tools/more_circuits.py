"""What the maps do not say about the second group of real circuits.
The keys mean the same as in real_circuits.py; build_more.py adds a few of its own.
"""
import numpy as np
import overhead as ov
import places as pl
import scenery as sc
import valle as vl
import park as pk
GREEN, NAVY, RED, YELLOW, BLACK, PURPLE, BLUE, MAROON, CRIMSON, SKY = (16, 92, 54), (22, 32, 84), (196, 30, 38), (222, 168, 20), (26, 26, 30), (30, 28, 88), (28, 74, 158), (104, 24, 60), (150, 26, 52), (30, 118, 160)
BOARDS = {"BOARD_GREEN": GREEN, "BOARD_NAVY": NAVY, "BOARD_RED": RED, "BOARD_YELLOW": YELLOW, "MAST_GREEN": (34, 82, 58), "PANEL_BEIGE": (206, 196, 172), "STAND_BLUE": (38, 84, 158), "GRID_YELLOW": (232, 190, 30), "FOAM_ORANGE": (232, 122, 30)}
def bridge(slot, at, place, **more):
    return {"slot": slot, "kind": "bridge", "at": at, "place": place, **more}
def row(slot, start, end, side, place, **more):
    return {"slot": slot, "kind": "row", "from": start, "to": end, "side": side, "place": place, **more}
def span(slot, at, across, high, reach, place, tone=None, **more):
    return {"slot": slot, "kind": "span", "at": at, "across": across, "high": high, "reach": reach, "place": place, "tone": tone, **more}
def rows(slot, place, tone, *parts):
    return {"slot": slot, "kind": "row", "parts": parts, "place": place, "tone": tone}
def paint(slot, place, tone, at=0, side=1, **more):
    return {"slot": slot, "kind": "painted", "at": at, "side": side, "place": place, "tone": tone, **more}
def foam(slot, place, tone, *spots):
    return {"slot": slot, "kind": "foam", "spots": spots, "place": place, "tone": tone}
def tower(slot, position, face, place):
    return {"slot": slot, "kind": "tower", "position": position, "face": face, "place": place}
def hairpin(raw):
    """The map draws the bends below the hotel with a handful of points; these follow the line in the middle of the real street."""
    street = [(619.8, 774.8), (619.9, 780.3), (618.0, 784.7), (614.5, 789.3), (609.5, 792.8), (603.2, 795.3), (596.4, 796.3), (589.7, 795.7), (582.6, 794.1), (575.5, 792.4), (569.0, 792.1), (562.9, 793.0), (553.1, 796.7), (542.6, 800.9), (531.8, 804.2), (522.6, 805.3), (516.5, 806.1),
              (510.9, 808.3), (507.6, 812.4), (507.4, 818.5), (510.1, 823.9), (514.9, 826.9), (520.6, 827.0), (525.4, 824.8), (531.8, 820.7), (538.4, 817.0), (547.6, 813.7), (558.1, 809.6), (566.6, 806.7), (572.9, 806.3), (579.3, 808.2), (583.7, 811.3), (586.1, 814.4), (588.2, 822.0)]
    a = np.hypot(*(raw - [619, 766]).T).argmin()
    b = a + 5 + np.hypot(*(raw[a + 5:a + 160] - [588, 835]).T).argmin()
    return np.vstack([raw[:a], street, raw[b:]])
MORE = {
    # Fast lap through the old park of a palace, with the ruins of a banked oval beside it.
    "track-verdano": {"fences": [(5290, 5751, -1), (0, 600, -1), (150, 600, 1)], "clearings": [((610, -14), 34), ((-403, -0), 26), ((-364, -13), 10)],
        "daylight": True, "paved_lane": True, "uneven": 0.004, "pit_grade": 0.0053, "aside": 2.1, "turns": [662, 714, 1180, 1874, 1926, 2290, 2612, 3682, 3784, 3878, 5024], "hills": 4, "names": 0, "avenues": {"kind": "TREE_ROWAN", "gap": 16, "count": 200}, "loops_off": [19982933, 19983025, 34404638, 34404729, 34404730, 231256008, 231256009, 725687994, 725687995, 1313097098, 1313098145, 1313098146],
        "code": "monza", "origin": (9.2809913, 45.6178223), "straight": ((9.2807694, 45.616193), (9.2814093, 45.6206107)), "height_limits": (100, 1500), "near": 1600, "middle": (480, 480),
        "lap": [19842206, 179968242, 179968264, 179968220, 179968262, 179968245, 179968263, 179968229, 179968251, 179968230, 179968252, 179968228, 1443867792, 1443867793, 179968254, 179968226, 179968249, 179968239, 179968257, 179968234], "pit": [38168747],
        "name": "Parco Verdano", "seed": 141, "width": 10.0, "radius": 1350, "verge": 8, "start": 86, "line": 128, "grid": 20, "pit_straight": (-300, 135), "pit_ease": 60, "tightest": 18, "smooth": 5,
        "garages": {"style": "flat", "lean": 0.4, "fins": False, "front": 27.5, "depth": 24, "bays": 36, "bay": 6.55, "middle": -57, "lane": 19.5, "wall": (-281, 162), "floors": 2, "boxes": 13, "yard": 58, "tower": 0},
        "remove": [(-55, 40), (115, 40), (-150, 40), (-20, 40), (30, 40), (90, 40)],
        "tones": {"TREES_LEAF": (66, 88, 46), "GRASS_A": (72, 88, 46), "GRASS_B": (78, 92, 50)}, "dry": 0.3, "humps": [(655, 730), (1870, 1935)], "board_share": 0.0,
        "stands": [([(-139.5, -25.0), (81.5, -23.6), (81.5, -42.6), (-139.5, -44.0)], {"make": pk.long_stand, "depth": 19}), ([(83.5, -25.2), (164.0, -24.6), (164.0, -47.1), (83.5, -47.7)], {"make": pk.honour_stand, "depth": 22.5})],
        "stand_options": {(12, -32): {"skip": True}, (216, -32): {"make": pk.long_stand, "depth": 19}, (-622, 290): {"make": pk.low_stand, "depth": 15}, (247, 238): {"make": pk.small_stand, "depth": 11}, (182, 241): {"make": pk.small_stand, "depth": 11}, (840, -40): {"depth": 26}, (-305, -30): {"make": pk.low_stand, "depth": 17}},
        "screens": [(700, 1, 13, 9), (1990, -1, 11, 8), (2420, 1, 11, 8), (3990, -1, 11, 8), (4980, 1, 13, 9), (5560, -1, 11, 26)],
        "flag_rows": [], "belts": {"none": 2, "scrim": 1, "TREE_OAK": 8, "TREE_ROWAN": 4, "TREE_BUSH": 3, "cabins": 1}, "rows_back": (11.5, 18.0, 25.0), "camps": 0, "rows_on_rail": True, "grid_yellow": True, "fence_straight": True, "start_over": (lambda: ov.light_arm(16.6, -1.2, 5.1), 5.1, -1.2, 42), "paints": {**BOARDS, "SOUND_WALL": (150, 116, 90), "STAIR_YELLOW": (226, 178, 40)}, "early": [pk.build],
        "bank": (12, 55), "height_smooth": 26, "cars": 900, "parked": 0.6,
        "trees": {"alone": 430, "known": 430, "full": 0.85, "detail": 60, "count": 5200, "space": 4.6, "canopy": 17, "loose": 0.001, "size": 1.35, "mix": {"TREE_OAK": 6, "TREE_ROWAN": 4, "TREE_BUSH": 1.6, "TREE_PINE": 0.4}},
        "far": 8600, "far_look": {"wood": (44, 62, 34), "open": (104, 108, 74), "wood_slope": (0.05, 0.16), "bare": (1500, (110, 106, 98))},
        "look": {"tyres": ((36, 124, 74), (28, 104, 62)), "asphalt": (64, 64, 66), "wall": (34, 116, 68), "wall_line": (28, 98, 58), "scrim": ((22, 104, 58), (240, 240, 236), (196, 34, 42)), "flags": [("v", [(24, 128, 70), (240, 240, 236), (204, 36, 46)]), (204, 36, 46), (24, 128, 70)], "seats": [(176, 40, 44), (200, 204, 206), (40, 108, 70)], "tiles": (150, 84, 58),
                 "house": (226, 206, 164), "house_b": (206, 160, 112), "steel": (198, 202, 202), "roof": (212, 215, 216), "accent": (24, 100, 60), "bands": [(0, 1.6, (36, 104, 62)), (1.6, 1.8, (200, 200, 196)), (4.4, 7.4, (150, 30, 36)), (7.8, 8.6, (36, 104, 62))], "paint": ((150, 34, 36), (196, 196, 190)), "turf": (38, 96, 52), "canopy": (62, 78, 42)},
        "oval": [[231256009, 34404638, 19983025, 1313098146, 1313098145], [1313097098, 19982933, 725687995, 725687994, 34404729, 34404730, 231256008]], "sights": [(lambda: pl.suite(0), 640, 1, 16, 0, 17), (lambda: pl.suite(1), 1780, -1, 16, 0, 17), (lambda: pl.suite(2), 3560, -1, 16, 0, 17), (lambda: pl.suite(3), 4760, 1, 16, 0, 17), (lambda: pl.suite(0), 2160, -1, 16, 0, 17), (lambda: pl.suite(1), 3920, 1, 16, 0, 17), (lambda: sc.church(False, 26), 2620, -1, 90, 0.4, 14)],
        "landmarks": [], "tarmac": [], "gravel": [], "halls": [(-800, 20, 420, 300)],
        "structures": [(lambda: ov.board_bridge(16.5, 14.5, 4.9, 7.6, (-10, 9), "BOARD_GREEN", 3.4, 7.4, (-11, 10)), 4164, 0, 0, True), (lambda: ov.board_bridge(14.5, 16.5, 4.9, 7.6, (-9, 10), "BOARD_NAVY", 3.4, 7.4, (-10, 11)), 4458, 0, 0, True),
                       (lambda: ov.lattice_gantry(12.8, 6.4, 7.0, 10.0), 1732, 0, 0, True), (lambda: ov.board_bridge(17.4, 44.8, 4.7, 7.0, (-9.6, 34.0), "BOARD_NAVY", 3.0, 6.4, (-11.5, 14.6, 34.5)), 5500, 0, 0, True), (pl.lane_tower, 327, -12.0, 0, True), (pl.lane_tower, 5523, -12.0, 0, True), (lambda: pl.glass_hall(118, 27, 19.5), 53, 38.5, 0, True),
                       (pl.round_podium, 5554, 17, 0, True), (lambda: pk.exit_stand(66), 140, 19, np.pi, False),
                       (lambda: pl.underpass_walls(-13, -45), 187, 0, 0, True), (lambda: pl.underpass_walls(16, 45), 187, 0, 0, True), (lambda: pl.underpass_walls(-10, -45, 20), 4146, 0, 0, True), (lambda: pl.underpass_walls(8, 38, 20), 4144, 0, 0, True),
                       (lambda: pl.underpass_walls(-10, -45, 18), 4446, 0, 0, True), (lambda: pl.underpass_walls(8, 40, 18), 4444, 0, 0, True), (lambda: pl.underpass_walls(-13, -45), 5537, 0, 0, True)],
        "banners": [span("bridge_1", 5500, (-9.4, 33.8), (4.75, 6.95), 1.68, "Bridge at the start of the main straight", NAVY), span("bridge_2", 1732, (-10.5, 4.1), (7.55, 9.4), 1.58, "Bridge on the run to the second chicane"), span("bridge_3", 4164, (-9.8, 8.8), (5.0, 7.5), 1.88, "Footbridge after the third chicane", GREEN), span("bridge_4", 4458, (-8.8, 9.8), (5.0, 7.5), 1.88, "Footbridge on the back straight", NAVY),
                    {"slot": "straight_1", "kind": "band", "place": "Boards along the main straight", "size": 0.98, "tone": NAVY}, row("turn_1", 610, 730, -1, "Boards outside the first chicane", tone=GREEN), row("turn_3", 960, 1180, -1, "Boards outside the long right", tone=GREEN), row("turn_4", 1850, 1950, 1, "Boards outside the second chicane", tone=NAVY),
                    row("turn_6", 2260, 2400, -1, "Boards outside the first park corner", tone=RED), row("turn_7", 2590, 2720, -1, "Boards outside the second park corner", tone=GREEN), row("turn_9", 3750, 3860, -1, "Boards in the third chicane", tone=RED), row("turn_11", 4870, 5190, -1, "Boards outside the last corner", tone=NAVY),
                    span("bridge_5", 3323, (-5.2, 4.0), (5.55, 7.6), 6.3, "Old road bridge in the park", NAVY, shape="4:1"),
                    paint("ground_1", "Painted run-off at the first chicane", GREEN, 640, -1), paint("ground_2", "Painted run-off at the second chicane", NAVY, 1850, 1), paint("ground_3", "Painted ground at the third chicane", RED, 3700, 1), paint("ground_4", "Painted run-off at the last corner", GREEN, 4850, -1),
                    foam("foam_1", "Foam blocks at the first two chicanes", RED, (640, 1, 5, 2), (690, -1, 5, 2), (1850, -1, 5, 2), (1905, 1, 5, 2)), foam("foam_2", "Foam blocks in the park and the last corner", NAVY, (2240, 1, 4.5, 1), (2590, 1, 4.5, 1), (3790, 1, 5, 2), (4880, 1, 5, 2)),
                    tower("tower_1", (700, -20), (500, 0), "Tower at the first chicane"), tower("tower_2", (-364, -13), (-456, 24), "Tower at the last corner")],
    },
    # A former airfield on a windy plateau: wide run-off, long pit building, stands all around.
    "track-aldermoor": {
        "daylight": True, "uneven": 0.008, "turns": [296, 494, 760, 914, 1108, 1832, 2050, 2410, 2952, 3482, 3578, 3738, 3884, 4046, 4920, 5376, 5460, 5600], "hills": 8, "names": 1, "avenues": {"kind": "TREE_ROWAN", "gap": 16, "count": 220},
        "code": "silver", "origin": (-1.0219112, 52.0695284), "straight": ((-1.0234882, 52.0682672), (-1.0206534, 52.0705469)), "height_limits": (60, 300), "near": 1500, "middle": (440, 90),
        "lap": [55224167, 169854842, 169800226, 169800223, 169800225, 169848882, 1588401720, 169800224, 169800222, 169618242, 169618240, 169618241, 169618245, 169609611, 169730588, 3571477, 169730585, 169730587, 169733768, 169730586, 430075118, 169733766, 169733769, 169733770, 169848880, 169848884, 169848881, 55224168], "pit": [227902927],
        "name": "Aldermoor", "nation": "union", "seed": 152, "width": 14.6, "radius": 1200, "verge": 9, "start": -20, "grid": 20, "pit_straight": (-215, 195), "pit_ease": 50, "tightest": 18, "smooth": 5, "pit_window": (5170, 470),
        "garages": {"style": "wing", "lean": 1.6, "front": 25.5, "depth": 28, "bays": 44, "bay": 8.0, "middle": -6, "lane": 16.0, "floors": 3, "boxes": 13, "yard": 60, "roof_reach": 9},
        "remove": [(0, 40), (-150, 40), (100, 40), (-41, 20), (-41, -5)],
        "tones": {"TREES_LEAF": (76, 100, 52), "GRASS_A": (86, 96, 52), "GRASS_B": (92, 98, 56)}, "dry": 0.6,
        "banks": [(1200, 1420, -1, 8, 4), (4180, 4420, -1, 9, 4), (3140, 3380, -1, 9, 4), (2600, 2760, -1, 8, 4), (5120, 5300, -1, 8, 4), (3330, 3460, 1, 8, 3), (4480, 4620, -1, 8, 4)],
        "brake_boards": [(725, -1), (1760, 1), (4825, -1), (5345, -1), (2890, -1)],
        "screens": [(420, 1, 13, 8), (830, 1, 13, 8), (1900, 1, 13, 8), (2190, 1, 11, 8), (3040, 1, 13, 8), (3870, -1, 11, 8), (5050, 1, 13, 8), (5700, -1, 11, 28)],
        "flag_rows": [(1260, 1500, -1, 2.5), (4260, 4500, 1, 2.5), (2560, 2760, 1, 2.5), (40, 220, -1, 2.5)], "villages": [(1300, 1390, 1, 14), (4440, 4540, 1, 14), (3170, 3260, 1, 14)], "drs": [(1180, 1), (4120, -1), (1200, -1)],
        "belts": {"none": 0.2, "scrim": 4, "TREE_OAK": 6, "TREE_ROWAN": 4, "TREE_BUSH": 3, "mound": 3, "cabins": 3}, "camps": 12, "fences": [(1100, 1720, -1), (1280, 1700, 1), (2420, 2860, -1), (4120, 4780, -1), (4160, 4700, 1), (5080, 5340, -1)],
        "bank": (13, 60), "height_smooth": 24, "cars": 1300, "parked": 0.6, "pitched_below": 260,
        "trees": {"detail": 60, "count": 4200, "space": 5.0, "canopy": 13, "loose": 0.008, "size": 1.0, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 3, "TREE_BUSH": 4}},
        "far": 8600, "far_look": {"wood": (44, 62, 34), "open": (96, 110, 58), "wood_slope": (0.05, 0.16)},
        "look": {"asphalt": (70, 70, 71), "wall": (24, 36, 74), "waves": ((190, 30, 44), (226, 228, 232)), "scrim": ((20, 34, 78), (240, 240, 238), (196, 30, 46)), "flags": [(230, 230, 228), (20, 40, 96), (200, 30, 46)], "seats": [(36, 60, 116), (190, 196, 204), (170, 38, 46)], "tiles": (116, 74, 56),
                 "house": (176, 116, 84), "house_b": (206, 196, 174), "bands": [(0, 1.8, (44, 92, 56)), (1.8, 2.0, (200, 200, 196)), (4.4, 7.6, (30, 50, 104)), (8.0, 9.0, (168, 36, 44))], "paint": ((34, 54, 108), (170, 176, 184)), "roof": (206, 210, 214)},
        "glass": {(-42, -50): 16.0}, "sights": [(lambda: pl.suite(0), 1230, -1, 16, 0, 17), (lambda: pl.suite(1), 1500, 1, 16, 0, 17), (lambda: pl.suite(2), 2520, 1, 16, 0, 17), (lambda: pl.suite(3), 2720, -1, 16, 0, 17), (lambda: pl.suite(0), 4200, -1, 16, 0, 17), (lambda: pl.suite(1), 4640, 1, 16, 0, 17), (lambda: pl.suite(2), 5300, -1, 16, 0, 17), (lambda: pl.suite(3), 450, 1, 16, 0, 17), (lambda: pl.suite(1), 1080, -1, 16, 0, 17), (lambda: pl.suite(2), 3300, 1, 16, 0, 17), (pl.hangar, 1350, -1, 60, 0.2, 30), (pl.hangar, 4350, -1, 46, -0.1, 30), (pl.hangar, 2620, -1, 40, 0, 30), (lambda: pl.crane(38), 850, 1, 11, 1.1, 6), (lambda: pl.crane(44), 1990, 1, 11, 1.1, 6), (lambda: pl.crane(38), 3000, 1, 11, 1.1, 6), (lambda: pl.crane(40), 3780, -1, 11, 2, 6), (lambda: pl.crane(46), 4860, 1, 11, 1.1, 6), (lambda: pl.crane(36), 5600, 1, 11, 2, 6), (lambda: pl.fan_village(0), 560, 1, 14, 0, 26), (lambda: pl.fan_village(1), 1000, -1, 14, 0, 26), (lambda: pl.fan_village(2), 1620, -1, 14, 0, 26), (lambda: pl.fan_village(3), 2300, 1, 14, 0, 26), (lambda: pl.fan_village(4), 2440, 1, 14, 0, 26), (lambda: pl.fan_village(5), 3020, 1, 14, 0, 26), (lambda: pl.fan_village(6), 3480, 1, 14, 0, 26), (lambda: pl.fan_village(7), 3930, 1, 14, 0, 26), (lambda: pl.fan_village(8), 4260, -1, 14, 0, 26), (lambda: pl.fan_village(9), 4700, -1, 14, 0, 26), (lambda: pl.fan_village(10), 5180, 1, 14, 0, 26), (lambda: pl.fan_village(11), 5420, 1, 14, 0, 26), (lambda: pl.cottages(0, 5, False), 900, -1, 60, 0.2, 36), (lambda: pl.cottages(1, 5, True), 1560, 1, 80, 0.2, 36), (lambda: pl.cottages(2, 5, False), 2560, 1, 70, 0.2, 36), (lambda: pl.cottages(3, 5, False), 3300, -1, 70, 0.2, 36), (lambda: pl.cottages(4, 5, True), 4060, 1, 60, 0.2, 36), (lambda: pl.cottages(5, 5, False), 4620, -1, 90, 0.2, 36), (lambda: pl.cottages(6, 5, True), 5250, -1, 80, 0.2, 36), (lambda: pl.turbine(70, 34, 3.0), 4540, 1, 300, 0.3, 8)],
        "landmarks": [], "tarmac": [], "gravel": [], "early": [pl.aldermoor],
        "structures": [(lambda: pl.road_bridge(15, 13), 1474, 0, 0, True), (lambda: pl.road_bridge(15, 12), 4358, 0, 0, True)],
        "banners": [bridge("bridge_1", 5213, "Bridge at the pit entry"), bridge("bridge_2", 1474, "Road bridge on the second straight", shell=4.1), bridge("bridge_3", 2570, "Bridge on the old main straight"), bridge("bridge_4", 4358, "Road bridge on the long straight", shell=4.1),
                    row("straight_1", 20, 220, -1, "Boards along the main straight"), row("turn_1", 290, 420, -1, "Boards outside turn 1"), row("turn_3", 720, 840, -1, "Boards outside turn 3"), row("turn_6", 1770, 1880, 1, "Boards outside turn 6"),
                    row("turn_7", 2040, 2200, -1, "Boards outside the long right"), row("turn_9", 2920, 3120, -1, "Boards outside turn 9"), row("turn_11", 3570, 3680, -1, "Boards in the fast esses"), row("turn_15", 4840, 5060, -1, "Boards outside turn 15"), row("turn_18", 5480, 5680, -1, "Boards outside the last corner"),
                    tower("tower_1", (330, -60), (150, 0), "Tower at turn 1"), tower("tower_2", (560, 445), (640, 300), "Tower at the hairpin")],
    },
    # A bowl on the edge of a huge city: two lakes, steep ground, houses on every hill, run against the clock.
    "track-lagoverde": {"paved_lane": True, "wall_main": (3990, 330), "retain_ground": (0, 1, 2, 5, 6), "retain_green": (0,), "roofs": "flat", "board_share": 0.0, "paints": BOARDS, "start_over": (lambda: ov.gantry(9.9, 11.0, 6.3, 9.0, "BOARD_YELLOW"), 4.75, 0.3, 24),
        "daylight": True, "uneven": 0.007, "turns": [306, 412, 596, 1376, 1562, 2054, 2200, 2296, 2436, 2718, 2932, 3220, 3350, 3480, 3614], "hills": 5, "names": 1, "avenues": {"kind": "TREE_ROWAN", "gap": 15, "count": 320},
        "aside": -2.9, "code": "interlagos", "origin": (-46.6997397, -23.7045716), "straight": ((-46.7001272, -23.703224), (-46.6993709, -23.7059045)), "height_limits": (680, 900), "near": 1150, "middle": (-250, -345), "blur": (735, 2.2),
        "lap": [138567241, 131439569, 189535473, 807691487, 138566995, 138567001, 138566996, 807691486, 138567000, 138566997, 138566994, 138567002, 190164735, 138566998, 138566993, 190164734, 138566999, 138567236, 189535472, 190164736, 138567242, 190164737, 138567239, 138567234, 190164733], "pit": [33779109],
        "name": "Lago Verde", "nation": "lozenge", "seed": 163, "width": 13.6, "radius": 900, "verge": 7, "start": -74, "grid": 20, "pit_straight": (-165, 165), "pit_ease": 40, "tightest": 18, "smooth": 5, "pit_window": (3960, 730),
        "banked": [(470, 740, 0.05), (3540, 3700, 0.045), (1950, 2170, 0.04)],
        "garages": {"level": 6, "side": -1, "style": "flat", "lean": 0.8, "front": 27.5, "depth": 21, "bays": 40, "bay": 7.0, "middle": 24, "wall": (-168, 178), "lane": 15.6, "floors": 2, "boxes": 13, "yard": 34, "roof_reach": 7, "tower": 0, "flat": 3},
        "remove": [(20, -50), (-100, -50), (100, -50), (150, -50), (-150, -45)],
        "tones": {"TREES_LEAF": (70, 96, 46), "GRASS_A": (90, 98, 48), "GRASS_B": (100, 96, 52)}, "dry": 0.8,
        "banks": [(1560, 1700, 1, 8, 3), (3420, 3560, 1, 8, 4), (2880, 3020, 1, 8, 3)],
        "humps": [], "screens": [(434, -1, 12, 40), (887, -1, 12, 11), (1295, -1, 12, 13)],
        "flag_rows": [], "villages": [(1100, 1190, 1, 14)], "belts": {"none": 6, "scrim": 0.6}, "camps": 0,
        "bank": (12, 48), "height_smooth": 17, "cars": 620, "parked": 0.6, "pitched_below": 130, "skyline": [(0, 360, 1450, 80, 80), (0, 360, 2100, 80, 120), (150, 330, 2900, 60, 190), (330, 510, 3200, 50, 160)],
        "trees": {"alone": 430, "known": 430, "detail": 55, "count": 4600, "space": 4.8, "canopy": 12, "loose": 0.006, "size": 0.95, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 2, "TREE_BUSH": 4, "PALM": 0.8}},
        "far": 8600, "far_look": {"wood": (58, 78, 44), "open": (134, 122, 110), "wood_slope": (0.12, 0.24)},
        "look": {"roof": (222, 222, 218), "tecpro": ((58, 64, 62), (26, 96, 58)), "tyres": ((52, 56, 56), (24, 92, 54)), "asphalt": (62, 60, 60), "wall": (30, 116, 62), "wall_line": (24, 98, 52), "wall_else": (206, 196, 160), "scrim": ((20, 116, 60), (244, 216, 60), (26, 62, 142)), "flags": [(24, 128, 66), (240, 206, 50), (36, 72, 150)], "seats": [(230, 180, 40), (36, 116, 66), (40, 78, 150)], "tiles": (158, 92, 62),
                 "house": (214, 196, 168), "house_b": (190, 116, 82), "dirt": (134, 84, 56), "soil": (124, 82, 54), "bands": [(0, 1.8, (34, 110, 62)), (1.8, 2.0, (204, 204, 200)), (4.4, 7.4, (34, 72, 140)), (7.8, 8.6, (216, 176, 50))], "paint": ((34, 72, 140), (214, 180, 60)), "water": (44, 62, 52)},
        "town_style": "brick", "stone": 0.6, "town": (560, 34), "infill": (38, 640, 9.0), "sights": [(lambda: pl.suite(1), 520, -1, 16, 0, 17), (lambda: pl.suite(2), 900, 1, 16, 0, 17), (lambda: pl.suite(3), 1240, 1, 16, 0, 17), (lambda: pl.suite(2), 3080, 1, 16, 0, 17), (lambda: pl.suite(1), 3500, -1, 16, 0, 17), (lambda: pl.crane(38), 420, 1, 11, 1.1, 6), (lambda: pl.fan_village(20), 440, -1, 14, 0, 26), (lambda: pl.fan_village(21), 1040, 1, 14, 0, 26), (lambda: pl.fan_village(22), 1260, -1, 14, 0, 26), (lambda: pl.fan_village(23), 1900, -1, 14, 0, 26), (lambda: pl.fan_village(24), 2420, -1, 14, 0, 26), (lambda: pl.fan_village(25), 2760, 1, 14, 0, 26), (lambda: pl.fan_village(26), 3380, -1, 14, 0, 26), (lambda: pl.fan_village(27), 3900, 1, 14, 0, 26)],
        "landmarks": [], "tarmac": [], "gravel": [], "early": [pk.retaining],
        "structures": [(lambda: ov.arched_bridge(33.6, 21.3, 6.0, 5.1, 4.4, 4.7, (-32.0, -10.5, 19.5)), 252, 0, 0, True), (lambda: ov.gantry(14.0, 11.4, 5.4, 8.1, lamps=True), 960, 0, 0, True), (lambda: ov.gantry(12.3, 5.6, 5.1, 7.5, legs=("left",)), 2540, 0, 0, True), (lambda: ov.gantry(16.2, 13.0, 5.7, 8.3, lamps=True), 3775, 0, 0, True), (lambda: pl.office_block(14, 14, 30, 7), 4285, -44, 0, True), (lambda: pl.office_block(38, 33, 27, 6, 4), 4236, -62, 0, False),
                       (lambda: pl.radio_mast(63, 7), 4067, 48, 0, False), (lambda: pl.radio_mast(42, 3), 100, 230, 0, False), (lambda: pl.radio_mast(58, 2.4), 25, 84, 0, False), (lambda: pl.radio_mast(34, 3), 272, 62, 0, False), (lambda: pl.radio_mast(34, 3), 792, 216, 0, False),
                       (lambda: pl.water_tower(48), 3661, 129, 0, False), (lambda: pl.tent_roof(44, 18), 1886, -99, 0, False), (lambda: pl.tent_roof(44, 18), 1925, -78, 0, False), (lambda: pl.tent_roof(68, 34), 1755, -108, 0, False), (lambda: pl.tent_roof(63, 9), 393, -66, 0, False)],
        "banners": [span("start", 24, (-9.7, 10.8), (6.35, 8.95), 0.27, "Gantry with the start lights", YELLOW, start=True), span("bridge_1", 252, (-7.0, 14.0), (12.0, 14.6), 2.41, "Footbridge over the main straight"), span("bridge_2", 960, (-11.2, 9.2), (5.5, 8.0), 0.27, "Bridge on the back straight", BLACK), span("bridge_3", 3775, (-12.6, 9.0), (5.75, 8.25), 0.27, "Bridge at the top of the climb", RED), span("bridge_4", 2540, (-12.1, 5.4), (5.2, 7.4), 0.27, "Bridge in the infield", BLACK),
                    rows("straight_1", "Boards along the main straight", GREEN, (20, 200, 1)), row("turn_1", 260, 370, 1, "Boards outside turn 1", tone=GREEN), row("turn_3", 580, 740, 1, "Boards outside turn 3", tone=NAVY), row("turn_4", 1330, 1450, 1, "Boards outside turn 4", tone=GREEN), row("turn_6", 1970, 2170, -1, "Boards outside turn 6", tone=NAVY),
                    row("turn_8", 2260, 2360, -1, "Boards outside turn 8", tone=GREEN), row("turn_10", 2670, 2780, -1, "Boards outside the slow right", tone=RED), row("turn_12", 3180, 3290, 1, "Boards outside turn 12", tone=GREEN), row("climb", 3700, 3900, 1, "Boards on the climb to the finish", tone=NAVY),
                    paint("ground_1", "Painted run-off at turn 1", YELLOW, 300, 1), paint("ground_2", "Painted run-off at turn 4", GREEN, 1370, 1), paint("ground_3", "Painted run-off after the long straight", NAVY, 1955, -1), paint("ground_4", "Painted run-off at turn 12", GREEN, 3200, 1),
                    foam("foam_1", "Foam blocks at turns 1 to 4", YELLOW, (300, -1, 5, 2), (420, 1, 5, 2), (1385, -1, 5, 2)), foam("foam_2", "Foam blocks in the infield", GREEN, (2060, 1, 5, 2), (2300, 1, 5, 1), (2720, 1, 5, 2), (3225, -1, 5, 2)),
                    tower("tower_1", (179, -165), (212, -75), "Tower at turn 2"), tower("tower_2", (-434, -711), (-320, -650), "Tower at turn 4")],
    },
    # Streets of a small town between a harbour and a cliff: rails everywhere, a tunnel, a hairpin below a hotel.
    "track-helene": {
        "daylight": True, "uneven": 0.008, "turns": [292, 570, 804, 978, 1190, 1298, 1392, 1474, 1690, 2112, 2152, 2404, 2530, 2588, 2720, 2772, 2862, 2984, 3060], "hills": 0, "names": 2, "avenues": {"kind": "PALM", "gap": 13, "count": 160}, "loops_off": [850261588, 1470365906, 1081401613, 1081401614, 1081401615, 1081401616, 1081401617, 1470365907, 1148199871, 1388331347],
        "code": "monaco", "origin": (7.4216384, 43.7338186), "straight": ((7.4218748, 43.7332072), (7.4213902, 43.7344302)), "height_limits": (0, 1300), "near": 1150, "middle": (220, 450), "lap": [1], "pit": [2],
        "name": "Port Helene", "pit_window": (3012, 118), "seed": 174, "width": 9.8, "radius": 900, "verge": 1.5, "start": 70, "grid": 20, "pit_straight": (-66, 80), "pit_ease": 26, "tightest": 7.0, "smooth": 4, "height_smooth": 8, "lap_fix": hairpin, "sea": 0.3,
        "above_sea": 5.0, "town_style": "riviera", "even_entry": True, "town": (520, 120), "bank": (7, 30),
        "garages": {"style": "flat", "lean": 0.4, "fins": False, "front": 19.5, "depth": 13, "bays": 24, "bay": 5.2, "middle": 10, "lane": 13.4, "floors": 3, "boxes": 13, "yard": 3, "roof_reach": 3, "tower": 0},
        "tones": {"TREES_LEAF": (74, 96, 50)}, "dry": 0.8, "hard_verge": 1.5, "stone": 0.72, "terraces": True,
        "tarmac": [], "gravel": [], "wall_within": 0, "rail_boards": 30, "camps": 0,
        "brake_boards": [(290, -1), (1165, -1), (2100, -1), (2440, 1)], "screens": [(330, -1, 8, 7), (2620, 1, 8, 7), (3020, -1, 8, 8)], "flag_rows": [(60, 230, -1, 1.5), (2220, 2380, -1, 1.5)],
        "tunnel": ((545, 887), (285, 615)), "tunnel_sides": (1, -1), "clearings": [((414, 684), 34), ((372, 78), 12)], "early": [pl.helene],
        "belts": {"none": 1}, "cars": 300, "parked": 0.7, "pitched_below": 0,
        "trees": {"detail": 45, "count": 1500, "space": 6.5, "canopy": 9, "loose": 0.012, "size": 0.75, "mix": {"TREE_OAK": 3, "TREE_ROWAN": 1.5, "TREE_BUSH": 5, "PALM": 2.5}},
        "far": 8600, "far_look": {"wood": (74, 86, 58), "open": (158, 146, 124), "wood_slope": (0.12, 0.3), "bare": (420, (150, 142, 130))},
        "look": {"asphalt": (80, 80, 81), "scrim": ((180, 32, 42), (240, 238, 232), (196, 164, 92)), "flags": [("h", [(206, 34, 48), (240, 238, 234)]), (206, 34, 48), (240, 238, 234)], "seats": [(40, 78, 130), (190, 40, 46), (206, 208, 210)], "tiles": (186, 104, 74), "house": (232, 210, 170), "house_b": (226, 178, 150), "water": (20, 74, 92), "asphalt": (92, 91, 90), "rock": (168, 158, 142)},
        "landmarks": [],
        "banners": [bridge("bridge_1", 150, "Bridge over the start straight"), bridge("bridge_2", 560, "Bridge on the climb"), bridge("bridge_3", 2290, "Bridge at the harbour"), bridge("bridge_4", 2560, "Bridge before the pool"),
                    row("straight_1", 20, 140, -1, "Boards along the start straight"), row("turn_1", 270, 330, -1, "Boards outside turn 1"), row("climb", 420, 640, 1, "Boards on the climb"), row("square", 880, 960, -1, "Boards on the square"), row("turn_5", 1150, 1220, -1, "Boards outside turn 5"),
                    row("hairpin", 1270, 1345, -1, "Boards outside the hairpin"), row("turn_8", 1440, 1505, -1, "Boards before the tunnel"), row("turn_10", 2090, 2190, -1, "Boards at the harbour chicane"), row("turn_12", 2380, 2450, 1, "Boards outside turn 12"), row("pool", 2640, 2740, -1, "Boards at the pool"), row("turn_18", 2990, 3060, -1, "Boards outside the slow right")],
    },
    # A flat park in a high valley: a very long straight, slow bends among full stands, and a road right through a stadium.
    "track-cobrizo": {"paved_lane": True, "kerbs_by_pit": True, 
        "daylight": True, "uneven": 0.006, "turns": [1087, 1172, 1228, 1950, 2030, 2180, 2455, 2530, 2735, 2930, 3015, 3740, 3830, 3945, 4030, 4150], "hills": 4, "names": 2, "avenues": {"kind": "TREE_ROWAN", "gap": 14, "count": 300},
        "code": "mexico", "stretch": 1.0549, "origin": (-99.0936552, 19.4061212), "shift": (0.04, 3.024), "straight": ((-99.0936587, 19.4060956), (-99.0847222, 19.4048767)), "height_limits": (2200, 2500), "near": 1200, "middle": (440, 360), "blur": (2225, 6.0),
        "lap": [772755821, 1313598528, 772754605, 772754608, 1128592398, 1128592396, 772755824, 823823141, 823823140], "pit": [638504647, 772763791],
        "name": "Valle Cobrizo", "nation": "eagle", "seed": 187, "width": 12.0, "radius": 1000, "verge": 7, "start": 60, "line": 106, "pole": -1, "grid": 20, "pit_straight": (-190, 205), "pit_ease": 60, "pit_window": (4095, 300), "tightest": 14, "smooth": 5,
        "garages": {"style": "balconies", "front": 37.4, "box": 28.6, "depth": 40, "bays": 46, "bay": 7.0, "middle": 24, "lane": 17.25, "floors": 3, "boxes": 13, "yard": 34, "tower": 0, "flat": 3},
        "tones": {"TREES_LEAF": (66, 88, 46), "GRASS_A": (84, 98, 50), "GRASS_B": (96, 100, 58)}, "dry": 0.6,
        "bank": (12, 50), "height_smooth": 40, "cars": 700, "parked": 0.6, "pitched_below": 0,
        "rows_on_rail": True, "grid_yellow": True, "end_blocks": True, "fence_light": True, "start_over": (lambda: ov.gantry(14.2, 13.8, 5.8, 8.0, "BOARD_GREEN"), 4.1, 0.7, 26), "paints": {**BOARDS, "MEMBRANE": (222, 146, 78), "COPPER_SHELL": (150, 104, 74), "GIRDER_BLUE": (28, 62, 150), "ROOF_RED": (182, 62, 48), "SIGNAL_YELLOW": (226, 184, 34), "STAR_ROOF": (226, 226, 222)}, "camps": 0, "belts": {"none": 6, "scrim": 0.6}, "board_share": 0.0, "rail_rest": 6, "wall_boards": 5, "fence_walls": True,
        "trees": {"alone": 430, "known": 430, "detail": 55, "count": 4600, "space": 5.0, "canopy": 13, "loose": 0.004, "size": 1.0, "full": 1.35, "mix": {"TREE_OAK": 5, "TREE_ROWAN": 3, "TREE_BUSH": 2}},
        "far": 9000, "far_look": {"wood": (58, 78, 44), "open": (138, 126, 112), "wood_slope": (0.12, 0.24)},
        "look": {"coats": {"leaf": (18, 74, 40), "mint": (72, 112, 82), "blue": (40, 66, 118)}, "asphalt": (78, 78, 79), "wall": (196, 196, 192), "scrim": ((18, 104, 66), (236, 234, 226), (186, 34, 44)), "flags": [(18, 112, 70), (238, 236, 230), (190, 32, 44)], "seats": [(120, 124, 128), (206, 40, 96), (30, 120, 80)], "tiles": (156, 98, 70), "house": (212, 200, 178), "house_b": (196, 126, 96), "water": (50, 68, 58)},
        "town_style": "brick", "town": (560, 34), "sights": [], "landmarks": [], "tarmac": [], "gravel": [], "early": [vl.build],
        "structures": [(lambda: ov.board_bridge(28.1, 31.4, 5.0, 9.0, (-18.5, 21.0), "BOARD_GREEN", 4.4, 9.0, (-19.0, 21.6)), 348, 0, 0, True), (lambda: ov.board_bridge(28.0, 28.0, 5.9, 9.5, (-12.5, 16.0), "BOARD_GREEN", 3.4, None, (-27.5, -13.0, 16.5, 27.5)), 756, 0, 0, True),
                       (lambda: ov.board_bridge(31.3, 30.6, 6.7, 10.9, (-16.0, 16.0), "BOARD_NAVY", 9.0, None, (-29.0, -16.0, 16.0, 29.0)), 1458, 0, 0, True), (lambda: ov.board_bridge(37.1, 29.8, 5.9, 10.1, (-16.5, 16.5), "BOARD_NAVY", 9.0, None, (-34.0, -17.0, 17.0, 28.0)), 1788, 0, 0, True), (lambda: ov.gantry(8.9, 10.4, 5.8, 8.3, "BOARD_RED"), 3516, 0, 0, True),
                       (lambda: vl.girder_bridge(206, 9.0, 6.6, 2.2, 74.0, (-17.0, 17.0)), 770, -2.6, 1.571, True),
                       (lambda: sc.big_wheel(20.5, 24), 1841, 63.8, 1.94, False), (lambda: pl.radio_mast(35, 3), 3731, 58.2, 0, False),
                       *[(lambda w=w, a=a, b=b: vl.screen_wall(w, a, b), m, off, np.radians(turn), False) for m, off, w, a, b, turn in
                         ((254, 22.5, 16, 4.6, 15.0, 24), (1052, 28.5, 16, 4.6, 15.0, -39), (1924, -43.7, 28, 8.9, 27.0, -110), (3772, 41.3, 14, 4.0, 21.5, 180), (1238, -59, 13, 6.0, 21.5, 139), (2196, -49, 13, 6.0, 21.5, 168), (1403, 105.4, 22, 14.0, 37.0, -12),
                          (555, 18.1, 7, 3.5, 7.5, 170), (598, 17.9, 7, 3.5, 7.5, 171), (649, 18.3, 7, 3.5, 7.5, 171), (1019, 15.3, 7, 4.0, 7.9, 175), (1692, 12.9, 7, 3.5, 7.4, 180), (1737, 13.3, 7, 3.5, 7.4, 180), (1866, -20.4, 7, 3.1, 7.0, 5), (4375, -28, 6, 2.3, 7.0, 0), (4451, -27.3, 6, 2.0, 6.7, 0), (27, -29.5, 6, 1.9, 6.5, 0), (103, -28.9, 6, 1.9, 6.5, 0))]],
        "banners": [span("start", 72, (-13.9, 13.5), (5.85, 7.95), 0.27, "Gantry with the start lights", GREEN, start=True), span("bridge_1", 348, (-18.3, 20.8), (5.05, 8.95), 2.38, "Footbridge after the start", GREEN), span("bridge_2", 756, (-12.3, 15.8), (5.95, 9.45), 1.88, "Footbridge before turn 1", GREEN),
                    span("bridge_3", 1458, (-15.8, 15.8), (6.8, 10.8), 4.68, "Footbridge on the second straight", NAVY), span("bridge_4", 1788, (-16.3, 16.3), (6.0, 10.0), 4.68, "Footbridge before turn 4", NAVY), span("bridge_5", 3516, (-8.7, 10.2), (5.85, 8.25), 0.27, "Gantry before the stadium", RED),
                    rows("straight_1", "Boards along the main straight", GREEN, (4160, 352, -1), (4256, 544, 1), (146, 172, 1)), rows("turn_1", "Boards before turn 1", YELLOW, (880, 1048, -1), (900, 1048, 1)), rows("turn_3", "Boards in turns 1 to 3", BLACK, (1056, 1560, -1), (1056, 1390, 1)),
                    rows("straight_2", "Boards on the second straight", PURPLE, (1568, 1972, -1), (1404, 1932, 1)), rows("turn_4", "Boards in turns 4 and 5", YELLOW, (1996, 2176, -1), (1948, 2108, 1)), rows("turn_6", "Boards outside turn 6", RED, (2188, 2364, -1), (2120, 2404, 1)),
                    rows("turn_7", "Boards before turn 7", SKY, (2376, 2540, -1), (2416, 2528, 1)), rows("turn_8", "Boards in turns 7 and 8", CRIMSON, (2560, 2764, -1), (2540, 2728, 1)), rows("turn_9", "Boards in turn 9", BLUE, (2776, 2892, -1), (2740, 2912, 1)), rows("turn_10", "Boards in turns 10 and 11", NAVY, (2904, 3096, -1), (2924, 3136, 1)),
                    rows("straight_3", "Boards before the stadium", RED, (3108, 3648, -1), (3148, 3640, 1)), rows("stadium_1", "Boards at the entry of the stadium", BLACK, (3660, 3924, -1), (3652, 3920, 1)), rows("stadium_2", "Boards inside the stadium", BLUE, (3936, 4032, -1), (3936, 4040, 1)), rows("last", "Boards in the last corner", MAROON, (4044, 4148, -1), (4044, 4244, 1)), {"slot": "pit_wall", "kind": "band", "place": "Boards along the pit wall", "size": 0.98, "tone": GREEN},
                    {"slot": "bridge_6", "kind": "hung", "place": "Bridges in the stadium", "tone": BLUE, "board": "BOARD_NAVY", "faces": [((-352.2, 132.6), (-327.1, 132.6), 6.1, 11.2), ((-320.2, 122.1), (-370.3, 122.1), 6.1, 11.2), ((-323.4, 168.3), (-348.5, 168.3), 5.3, 10.4)]},
                    paint("ground_1", "Painted verge after the start", GREEN, along=(196, 280, -1, 3.4, 3.3)), paint("ground_2", "Painted run-off at turn 1", YELLOW, 1075, -1), paint("ground_3", "Painted run-off at turn 3", BLACK, 1255, -1),
                    paint("ground_4", "Painted run-off at turn 4", PURPLE, 1940, 1), paint("ground_5", "Painted run-off at turn 6", RED, 2170, -1), paint("ground_6", "Painted run-off in the esses", BLUE, 2760, 1), paint("ground_7", "Painted ground in the stadium", BLACK, 3760, 1),
                    paint("ground_8", "Painted strip beside the way out of the pits", GREEN, along=(174, 190, 1, 3.05, 2.4)), paint("ground_9", "Painted strip before the finish line", MAROON, along=(4226, 4300, 1, 2.6, 3.0)),
                    foam("foam_1", "Foam blocks at turns 1 to 4", YELLOW, (1090, 1, 5, 2), (1180, 1, 5, 2), (1960, -1, 5, 2)), foam("foam_2", "Foam blocks in the stadium", BLUE, (3750, 1, 5, 2), (3830, -1, 5, 2), (3950, 1, 5, 1))],
    },
}
for spec in MORE.values():
    spec["raceways"] = "more.pkl"
