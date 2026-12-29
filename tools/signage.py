"""Bridges, boards, signs and pictures on the ground, measured on the real circuits; they replace the general ones in real_circuits.py.

Distances are metres from the middle of the road, negative on the left. All designs are our own.
"""


def gantry(slot, at, ends, board, panel, place, **more):
    return {"slot": slot, "kind": "gantry", "at": at, "ends": ends, "board": board, "panel": panel, "place": place, **more}


def ground(slot, first, last, side, place, **more):
    return {"slot": slot, "kind": "ground", "range": (first, last), "side": side, "place": place, **more}


def patch(slot, metre, near, far, long, place):
    return {"slot": slot, "kind": "ground", "patch": (metre, near, far, long), "place": place}


def brakes(rows, places, wide=1.5):
    """One line of boards per corner: the metre of each number and the distances where the boards stand."""
    return [(m, n, places, wide) for m, n in rows]


RIGHT, BOTH = (0, 1), (1, 1)


def alone(slot, at, tip, low, high, place):          # a white arm over the road at Azure Marina: 31 m, one leg on the right
    return gantry(slot, at, (tip, tip + 31.2), (tip + 0.3, tip + 24.0), (low, high), place, style="shell", deep=4.5, legs=RIGHT)


SIGNAGE = {
    "track-steinfeld": {
        "drop": ["bridge_*", "straight_1", "straight_2", "pit_wall"],
        "spec": {"line": 12.5, "pole": -1, "brake_boards": [], "drs": [], "drs_zones": {"start": [340, 1268, 3906], "detection": [76, 1128, 3664]},
                 "fences": [(380, 960, -1), (1250, 1850, -1), (2900, 3450, 1), (3890, 4304, -1), (0, 240, -1), (3890, 4060, 1), (190, 280, 1)]},
        "garages": {"wall": (-186, 285)},
        "banners": [
            gantry("start_gantry", 4232, (-13.3, 10.2), (-8.1, 7.9), (6.9, 9.0), "Start gantry", start=True, lights=0.7),
            gantry("bridge_1", 576, (-14.5, 14.8), (-13.8, 14.1), (4.3, 6.2), "Gantry on the climb"),
            gantry("bridge_5", 916, (-17.5, 15.9), (-16.7, 15.2), (5.5, 7.6), "Gantry before turn 3"),
            gantry("bridge_2", 1388, (-8.8, 13.2), (-8.8, 11.1), (3.6, 5.4), "Gantry after turn 3", legs=RIGHT),
            gantry("bridge_6", 1560, (-14.3, 14.2), (-13.4, 13.7), (3.0, 4.8), "Gantry on the second straight"),
            gantry("bridge_7", 1884, (-14.0, 15.3), (-13.3, 14.6), (3.8, 5.7), "Gantry before turn 4"),
            gantry("bridge_3", 2272, (-8.6, 13.4), (-8.6, 11.3), (4.9, 6.6), "Gantry after turn 4", legs=RIGHT),
            gantry("bridge_8", 2396, (-9.2, 12.8), (-9.2, 10.7), (5.1, 6.8), "Gantry before turn 6", legs=RIGHT),
            gantry("bridge_4", 3264, (-14.9, 14.4), (-14.2, 13.9), (4.4, 6.2), "Gantry on the run to the last two corners"),
            gantry("bridge_9", 3588, (-9.7, 12.3), (-9.7, 10.2), (4.3, 6.1), "Gantry between the last two corners", legs=RIGHT),
            {"slot": "straight_1", "kind": "row", "from": 3960, "to": 4303, "side": -1, "high": 1.8, "place": "High boards along the main straight"},
            {"slot": "straight_2", "kind": "row", "from": 0, "to": 200, "side": -1, "high": 1.8, "place": "High boards before turn 1"},
            {"slot": "pit_wall", "kind": "band", "size": 1.6, "place": "High boards along the pit wall"},
            ground("ground_1", 250, 380, -1, "Painted on the ground outside turn 1", look="car"),
            ground("ground_2", 1180, 1310, -1, "Painted on the ground outside turn 3"),
            ground("ground_3", 2550, 3400, 1, "Painted on the ground in the middle part"),
            ground("ground_4", 2450, 2620, 1, "Painted on the ground outside turn 6"),
            ground("ground_5", 3545, 3690, -1, "Painted on the ground outside the second last corner", look="car"),
            ground("ground_6", 3750, 3900, -1, "Painted on the ground outside the last corner"),
            {"slot": "blocks_1", "kind": "blocks", "place": "Foam blocks beside the first corners", "places": [(262, -13), (684, 11.1), (820, 11.5), (1168, 11.9), (1216, -14), (1284, -12)]},
            {"slot": "blocks_2", "kind": "blocks", "place": "Foam blocks beside the last corners", "places": [(2030, -14), (2468, -31.0), (2588, -21.1), (2832, 13), (3090, -13), (3576, -13), (3800, -13)]},
            {"slot": "markers", "kind": "markers", "place": "Distance boards before the corners", "places":
                brakes([(32, 200), (84, 150), (136, 100), (184, 50)], (-8.2,)) + brakes([(964, 200), (1016, 150), (1064, 100), (1116, 50)], (-8.8, 7.3)) +
                brakes([(1776, 200), (1828, 150), (1876, 100), (1928, 50)], (-8.6, 8.6)) + brakes([(3346, 200), (3396, 150), (3446, 100), (3494, 50)], (-8.9, 8.8))},
        ],
    },
    "track-rimal": {
        "drop": ["bridge_*", "straight_1", "straight_3", "pit_wall"],
        "spec": {"line": 0.0, "pole": -1, "brake_boards": [], "drs": [], "drs_zones": {"start": [756, 2616, 4952], "detection": [448, 2340, 4530]},
                 "fences": [(4900, 5420, -1), (0, 330, -1), (180, 330, 1), (4990, 5110, 1)]},
        "garages": {"wall": (-306, 155)},
        "banners": [
            gantry("start_gantry", 0, (-16.0, 12.6), (-12.7, 9.3), (6.9, 8.8), "Start gantry", style="bow", start=True),
            gantry("bridge_1", 904, (-20.4, 19.7), (-15.5, 19.5), (5.0, 6.9), "Bridge on the second straight"),
            gantry("bridge_2", 1404, (-8.1, 22.3), (-8.1, 19.9), (5.4, 7.3), "Bridge after turn 4", legs=RIGHT),
            gantry("bridge_3", 2106, (-14.2, 16.3), (-14.2, 13.8), (4.8, 6.7), "Bridge at the hairpin", legs=RIGHT),
            gantry("bridge_8", 2850, (-19.0, 16.7), (-14.9, 12.6), (6.9, 9.3), "Bow over the back straight", style="bow"),
            gantry("bridge_5", 3432, (-21.9, 5.5), (-19.8, 5.4), (5.1, 6.9), "Bridge before turn 12", legs=(1, 0)),
            gantry("bridge_4", 4008, (-8.0, 19.5), (-8.0, 17.1), (7.6, 9.6), "Bridge after turn 13", legs=RIGHT),
            gantry("bridge_6", 4560, (-13.7, 16.7), (-13.5, 16.5), (4.9, 6.8), "Bridge before the last corners"),
            gantry("bridge_7", 4884, (-20.2, 15.2), (-20.0, 15.0), (4.9, 6.9), "Bridge on the way back to the main straight"),
            {"slot": "straight_1", "kind": "row", "from": 0, "to": 236, "side": -1, "place": "Boards along the main straight"},
            {"slot": "straight_3", "kind": "row", "from": 4878, "to": 5419, "side": -1, "place": "Boards opposite the pits"},
            {"slot": "pit_wall", "kind": "band", "size": 1.25, "place": "Boards along the pit wall"},
            ground("ground_1", 470, 640, -1, "Painted on the ground outside turn 1", look="car"),
            ground("ground_2", 1270, 1430, -1, "Painted on the ground outside turn 4"),
            ground("ground_3", 2010, 2150, -1, "Painted on the ground outside the hairpin"),
            ground("ground_4", 2460, 2640, 1, "Painted on the ground outside turn 10", look="car"),
            ground("ground_5", 3190, 3370, 1, "Painted on the ground outside turn 11"),
            ground("ground_6", 3860, 4010, -1, "Painted on the ground outside turn 13", look="car"),
            ground("ground_7", 4660, 4840, -1, "Painted on the ground outside the last corner"),
            {"slot": "blocks_1", "kind": "blocks", "place": "Foam blocks beside the first corners", "places": [(500, -16), (640, 13), (908, -12.9), (908, 13.4), (1290, -15), (1456, -14.3), (1800, -14.8), (1800, 14.3), (1904, -12.1), (1908, 11.8), (1948, 11.8)]},
            {"slot": "blocks_2", "kind": "blocks", "place": "Foam blocks beside the last corners", "places": [(2500, 13), (2840, 11.4), (2936, -10.8), (3220, 14), (3900, -14), (4116, 15.1), (4690, -14)]},
            {"slot": "markers", "kind": "markers", "place": "Distance boards before the corners", "places":
                brakes([(308, 150), (356, 100), (408, 50)], (-9.6,)) + brakes([(1104, 150), (1156, 100), (1204, 50)], (-7.9, 10.0)) +
                brakes([(3018, 150), (3068, 100), (3118, 50)], (-8.0, 9.2)) + brakes([(4500, 150), (4548, 100), (4598, 50)], (-7.8, 11.0))},
        ],
    },
    "track-lagoon": {
        "drop": ["bridge_*", "straight_1", "straight_2", "pit_wall"],
        "spec": {"line": -57.0, "gantries": [], "brake_boards": [], "drs": [], "drs_zones": {"start": [1620, 2780], "detection": [1196, 2560]},
                 "fences": [(4990, 5296, -1), (0, 225, -1), (120, 240, 1), (2104, 2416, -1), (3092, 3296, -1), (1460, 1556, 1), (2796, 3076, 1), (4096, 4148, 1), (4540, 4616, 1)]},
        "garages": {"wall": (-236, 180)},
        "banners": [
            gantry("start_gantry", 5204, (-15.6, 12.1), (-12.8, 9.4), (8.3, 9.9), "Start gantry", style="shell", deep=2.7, start=True),
            alone("bridge_1", 390, -6.6, 6.5, 8.7, "Bridge before turn 2"),
            alone("bridge_2", 892, -12.5, 6.3, 8.5, "Bridge before the hairpin"),
            alone("bridge_3", 1524, -9.3, 6.3, 8.6, "Bridge at the start of the long straight"),
            alone("bridge_4", 2104, -12.3, 6.3, 8.6, "Bridge on the long straight"),
            gantry("bridge_5", 3044, (-15.5, 12.2), (-11.1, 10.9), (7.7, 9.3), "Bridge on the second straight", style="shell", deep=2.7),
            alone("bridge_6", 3900, -12.2, 5.9, 8.2, "Bridge at the marina"),
            gantry("bridge_8", 4564, (-22.0, 22.0), (-10.1, 10.1), (4.75, 6.9), "Footbridge at the hotel", style="deck", deep=6.2),
            alone("bridge_7", 4728, -15.2, 5.7, 7.9, "Bridge before the last corners"),
            gantry("display_1", 316, (-22.4, -9.8), (-21.8, -9.8), (4.0, 6.5), "Display after turn 1", legs=(1, 0)),
            gantry("display_2", 4996, (9.9, 22.4), (9.9, 21.9), (4.8, 7.4), "Display after the last corner", legs=RIGHT),
            {"slot": "signs", "kind": "sign", "place": "Arms beside the road", "places": [(140, -11.9, -17.2, 2.9), (824, 9.4, 14.7, 3.2), (1300, 6.5, 11.8, 2.8), (2208, -5.0, -10.3, 3.4), (2208, 12.8, 18.1, 3.0),
                (2852, 6.2, 11.5, 3.0), (2896, -8.9, -14.3, 3.1), (3172, 19.5, 24.8, 3.8), (3216, -5.3, -10.6, 3.1), (3232, 17.2, 22.5, 3.3), (5192, -7.9, -13.2, 3.1)]},
            {"slot": "straight_1", "kind": "row", "from": 4990, "to": 5295, "side": -1, "place": "Boards along the main straight"},
            {"slot": "straight_2", "kind": "row", "from": 0, "to": 150, "side": -1, "place": "Boards at the end of the main straight"},
            {"slot": "pit_wall", "kind": "band", "size": 1.3, "place": "Boards along the pit wall"},
            patch("ground_1", 192, 9.6, 14.6, 40, "Painted on the ground in turn 1"),
            ground("ground_2", 640, 760, 1, "Painted on the ground after the fast bends"),
            ground("ground_3", 1240, 1340, 1, "Painted on the ground outside the hairpin", look="car"),
            ground("ground_4", 2420, 2520, 1, "Painted on the ground at the end of the long straight", look="car"),
            ground("ground_5", 3420, 3600, 1, "Painted on the ground outside the long left"),
            ground("ground_6", 3900, 4240, -1, "Painted on the ground at the marina"),
            patch("ground_7", 4920, -9.4, -16.8, 25, "Painted on the ground outside the last corner"),
            {"slot": "blocks_1", "kind": "blocks", "place": "Foam blocks beside the first corners", "places": [(236, 13), (520, -13), (844, -11.9), (1290, 13), (1484, -15.9), (1596, 12.6), (1876, -12.7)]},
            {"slot": "blocks_2", "kind": "blocks", "place": "Foam blocks beside the last corners", "places": [(2470, 13), (2540, -13), (3480, 14), (3748, 12), (4040, -13), (4180, 13), (4856, 11.8), (4950, -13)]},
            {"slot": "markers", "kind": "markers", "place": "Distance boards before the corners", "places":
                brakes([(24, 150), (72, 100), (124, 50)], (-8.6,)) + brakes([(1000, 100), (1048, 50)], (8.9,)) + brakes([(2236, 200), (2284, 150), (2336, 100), (2384, 50)], (9.5,)) +
                brakes([(3264, 200), (3316, 150), (3364, 100), (3416, 50)], (16.7,)) + brakes([(4582, 100), (4632, 50)], (-7.6,))},
        ],
    },
}


def apply(real):
    for key, new in SIGNAGE.items():
        spec = real[key]
        gone = lambda slot: any(slot == d or d.endswith("*") and slot.startswith(d[:-1]) for d in new["drop"])
        spec["banners"] = [b for b in spec["banners"] if not gone(b["slot"])] + new["banners"]
        spec["garages"] = {**spec["garages"], **new["garages"]}
        spec.update(new["spec"])
