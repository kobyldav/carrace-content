"""Tensho Toge 16: light angular rear-drive coupe with pop-up lamps and two-tone paint. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lathe, mirror_unit, pipe, side_plate, wing, wiper

NAME, KEY, SOUND = "Tensho Toge 16", "tensho-toge-16", "four_race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.2
FZ, RZ = -1.20, 1.20
FR = RR = .300
FT, RT = .700, .702
FW, RW = .205, .205
WHEELS = ((FZ, FR, .322, .92), (RZ, RR, .322, .92))

SCREEN = outline([(-.4, .832), (.45, .828), (.670, .812), (.708, .822), (.680, .880), (.600, 1.010), (.530, 1.112), (.500, 1.140), (-.4, 1.162)], r=.016)
WINDOW = outline([(-.510, .792), (-.33, .905), (-.12, 1.055), (-.03, 1.112), (.10, 1.130), (.50, 1.140), (.92, 1.128), (1.10, 1.075), (1.56, .868), (1.555, .822), (.70, .800)], r=.014)
PILLARS = [outline([(.725, .72), (.830, .72), (.605, 1.25), (.500, 1.25)])]
SCREEN_BACK, SCREEN_LOW = .15, .80
REAR = outline([(-.4, 1.050), (.42, 1.065), (.492, 1.12), (.522, 1.40), (.528, 1.74), (.490, 1.800), (-.4, 1.812)], r=.03)
STRIPE_AT = (.585, .548, .505)


def shape():
    z = [-2.15, -1.95, -1.75, -1.50, -1.20, -.85, -.40, .10, .60, .95, 1.20, 1.55, 1.90, 2.25]
    lower = lines_body(
        z, (0, .12),
        ([.64, .68, .70, .71, .71, .71, .71, .71, .71, .71, .71, .70, .69, .66], [.12, .12, .12, .12, .12, .13, .13, .13, .13, .13, .13, .14, .16, .18]),
        ([.76, .775, .780, .784, .786, .784, .782, .782, .782, .784, .786, .782, .775, .76], [.16, .16, .16, .16, .16, .16, .16, .16, .16, .16, .17, .19, .21, .22]),
        ([.77, .788, .794, .798, .800, .800, .798, .798, .798, .800, .800, .796, .79, .775], [.30, .31, .32, .33, .34, .33, .32, .32, .32, .33, .34, .36, .37, .37]),
        ([.765, .786, .795, .800, .803, .803, .802, .802, .802, .803, .803, .800, .793, .775], [.45, .46, .47, .48, .50, .49, .48, .48, .48, .49, .51, .52, .53, .53]),
        ([.75, .775, .787, .794, .798, .799, .799, .799, .799, .799, .798, .794, .786, .768], [.535, .55, .565, .575, .590, .592, .594, .596, .60, .602, .604, .606, .608, .608]),
        ([.70, .735, .752, .760, .765, .768, .768, .768, .768, .766, .763, .756, .745, .725], [.555, .590, .620, .652, .692, .730, .758, .764, .768, .772, .776, .780, .782, .775]),
        ([.56, .58, .59, .60, .605, .61, .61, .61, .61, .61, .61, .60, .59, .58], [.562, .600, .635, .678, .735, .784, .812, .818, .822, .826, .830, .835, .838, .83]),
        ([.28, .29, .295, .30, .30, .30, .30, .30, .30, .30, .30, .30, .295, .29], [.567, .606, .643, .690, .750, .800, .826, .832, .836, .840, .844, .849, .852, .845]),
        (0, [.569, .608, .646, .694, .755, .806, .831, .836, .840, .844, .848, .853, .856, .849]))
    front = nose_face([(.12, -1.920), (.150, -1.955), (.185, -1.955), (.250, -1.915), (.330, -1.885), (.375, -1.890), (.392, -1.925), (.505, -1.940), (.548, -1.928), (.572, -1.895), (.592, -1.825), (.70, -1.60)], .19, 3.0, .81)
    rear = tail_face([(.10, 1.96), (.17, 2.04), (.30, 2.085), (.345, 2.115), (.500, 2.125), (.535, 2.100), (.555, 2.045), (.64, 2.035), (.80, 2.010), (.845, 2.000), (.90, 1.96), (1.0, 1.9)], .13, 3.4, .81)
    cabin = cabin_body([
        (-.88, .690, .735, .008, .765, .745), (-.665, .832, .715, .012, .760, .785), (-.40, .982, .650, .020, .752, .795), (-.10, 1.156, .562, .030, .745, .800), (.14, 1.194, .548, .034, .742, .802),
        (.50, 1.200, .546, .034, .738, .804), (.95, 1.176, .552, .032, .732, .808), (1.35, 1.072, .562, .026, .722, .814), (1.70, .950, .560, .018, .705, .82), (1.96, .858, .55, .012, .69, .82), (2.12, .74, .53, .01, .66, .80)],
        front=(.10, .6, .12), rear=(.95, .6, .05), rail=.26, crown=3.4, fair=.022)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .08, 0, 1)
    disc_ = lambda z: outline([(z + .372 * np.cos(a), .300 + .335 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)])
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.010, .010), nose_k=.010, tail_k=.012, cabin_k=.010, marks=[
        # Bolted flares round the arches.
        hollow(disc_(FZ), SIDE, -.026, lambda p: np.clip((np.abs(p[:, 0]) - .60) / .1, 0, 1), .018, .55), hollow(disc_(RZ), SIDE, -.026, lambda p: np.clip((np.abs(p[:, 0]) - .60) / .1, 0, 1), .018, .55),
        crest([(-1.70, .640), (-.60, .690), (.60, .705), (1.95, .725)], SIDE, .004, .10, .016, flank),
        ])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.24), (1.0, 1.35, 2.30), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .860) & (n[:, 1] > .2) & (v[:, 0] < .60) & (v[:, 2] > .8))
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    up = from_above(.4, .25)
    # Bumper: net with upright teeth in the middle, long lamps on both sides.
    s.inlet("grille", outline([(-.4, .488), (.268, .488), (.268, .412), (-.4, .412)], r=.004), FRONT, front, .045, "BLACK", "BODYPAINT_SECOND")
    s.patch("lamp_frame", outline([(.300, .496), (.90, .496), (.90, .404), (.300, .404)], r=.006), FRONT, lambda v, n: front(v, n) & (n[:, 2] < -.12), "TRIM_GLOSS")
    s.take("blink", "lamp_frame", outline([(.310, .486), (.470, .486), (.470, .414), (.310, .414)], r=.004), FRONT, None, "LIGHT_AMBER")
    s.take("clear", "lamp_frame", outline([(.478, .486), (.775, .486), (.775, .414), (.478, .414)], r=.004), FRONT, None, "LENS_WHITE")
    s.inlet("mouth", outline([(-.4, .345), (.400, .345), (.385, .245), (-.4, .245)], r=.010), FRONT, front, .050, "MESH", "BODYPAINT_SECOND")
    s.patch("wing_frame", outline([(-1.800, .642), (-1.560, .655), (-1.530, .598), (-1.90, .592)], r=.006), SIDE, lambda v, n: (v[:, 0] > .66) & (n[:, 1] < .97), "TRIM_GLOSS")
    s.take("wing_blink", "wing_frame", outline([(-1.790, .633), (-1.570, .646), (-1.545, .607), (-1.88, .601)], r=.004), SIDE, None, "LIGHT_AMBER")
    # Cooling grooves across the front of the lid.
    for k in range(3):
        s.inlet("groove%d" % k, outline([(-.4, -1.858 + .034 * k), (.272, -1.852 + .034 * k), (.272, -1.840 + .034 * k), (-.4, -1.846 + .034 * k)], r=.002), TOP, lambda v, n: up(v, n) & (v[:, 1] > .56), .016, "BLACK", "TRIM_GLOSS")
    s.lines([(outline([(-.4, -1.755), (.270, -1.750), (.285, -1.765), (.700, -1.735), (.735, -1.50), (.752, -1.20), (.757, -.85), (.752, -.64), (.62, -.64), (-.4, -.690)], open_end=True, r=.015), TOP, lambda v, n: up(v, n) & (v[:, 1] > .60))])
    s.inlet("scuttle", outline([(-.4, -.735), (.58, -.688), (.59, -.655), (-.4, -.700)], r=.006), TOP, up, .020, "BLACK", "TRIM_GLOSS")
    # Two-tone paint: dark below the crease with one white strip, dark flares.
    a, b, c = STRIPE_AT
    wheel_at = lambda z, r: outline([(z + r * np.cos(t), .300 + r * .92 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)])
    out = lambda v, n: (v[:, 0] > .55) & (n[:, 0] > -.1)
    for name, zz in (("flare_f", FZ), ("flare_r", RZ)):
        s.patch(name, wheel_at(zz, .388), SIDE, lambda v, n: out(v, n) & (n[:, 0] > .02), "BODYPAINT_SECOND")
    outer = lambda v, n: (v[:, 0] > .70) & (n[:, 0] > .05)
    s.patch("strip", outline([(-1.90, b), (2.02, b + .016), (2.02, c + .012), (-1.90, c)], r=.002), SIDE, outer, "BODYPAINT")
    s.patch("strip_front", outline([(.300, b), (1.0, b), (1.0, c), (.300, c)], r=.002), FRONT, lambda v, n: (v[:, 2] < -1.6) & (n[:, 2] < -.05), "BODYPAINT")
    s.patch("strip_back", outline([(-.4, b + .014), (1.0, b + .014), (1.0, c + .010), (-.4, c + .010)], r=.002), FRONT, lambda v, n: (v[:, 2] > 1.7) & (n[:, 2] > .05), "BODYPAINT")
    s.patch("dark", outline([(-2.5, a - .008), (-1.90, a - .006), (2.5, a + .022), (2.5, -.2), (-2.5, -.2)], r=.002), SIDE, None, "BODYPAINT_SECOND")
    door = outline([(-.580, .200), (-.600, .45), (-.602, .70), (-.590, .78), (-.40, 1.6), (.40, 1.6), (.705, .80), (.722, .66), (.715, .45), (.665, .200)], r=.03)
    s.gap(["paint", "side", "dark", "strip"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .815))
    s.lines([(outline([(-.80, .188), (.84, .188)], open_end=True), SIDE, right_side(.5, .2))], "dark")
    s.gap("paint", lambda p, q: np.maximum(np.abs(p - 1.62) - .062, np.abs(q - .690) - .050), SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.915) & (n[:, 2] > .03)
    s.patch("panel", outline([(-.4, .800), (.690, .796), (.712, .782), (.714, .640), (-.4, .640)], r=.008), FRONT, behind, "TRIM_GLOSS")
    for name, x0, x1, y0, y1, m in (("tail_light", .330, .575, .652, .786, "TAILLIGHT"), ("tail_amber", .585, .705, .722, .784, "LIGHT_AMBER"), ("tail_white", .585, .706, .652, .712, "LENS_WHITE")):
        s.take(name, "panel", outline([(x0, y1), (x1, y1), (x1, y0), (x0, y0)], r=.005), FRONT, None, m)
    s.inlet("plate_well", outline([(-.4, .786), (.290, .786), (.290, .650), (-.4, .650)], r=.006), FRONT, behind, .014, "TRIM", "TRIM", source="panel")
    s.lines([(outline([(-.4, 1.905), (.54, 1.890), (.590, 1.80), (.585, 1.30), (.540, 1.05), (-.4, 1.02)], open_end=True, r=.03), TOP, lambda v, n: (v[:, 1] > .83) & (n[:, 1] > .3) & (v[:, 2] > .9))])
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    at = lambda points, way, far=1.2: on_surface(field, points, way, 0, far)
    face = lambda x, y: float(at([(x, y, -2.6)], (0, 0, 1))[0][2])
    z = face(.1, .50)
    # Upright teeth of the grille.
    for x in np.linspace(.036, .252, 7):
        half.append(block((.010, .078, .022), "TRIM_GLOSS", .002, 1, (x, .450, face(x, .45) + .010)))
    whole.append(block((.53, .008, .016), "TRIM_GLOSS", .002, 1, (0, .450, z + .016)))
    # Raised lamps: box, bezel, glass and a curved lid.
    lamp_x, lamp_w = .4930, .345
    half.append(side_plate([(-1.795, .560), (-1.808, .752), (-1.700, .742), (-1.610, .712), (-1.530, .665), (-1.51, .610), (-1.55, .560)], lamp_x + lamp_w / 2, lamp_w, "BODYPAINT_SECOND", .008))
    half.append(side_plate([(-1.850, .748), (-1.852, .758), (-1.755, .766), (-1.680, .748), (-1.600, .716), (-1.508, .662), (-1.516, .654), (-1.606, .704), (-1.684, .736), (-1.755, .754)], lamp_x + lamp_w / 2 + .012, lamp_w + .024, "BODYPAINT", .003))
    c = (lamp_x, .668, -1.806)
    half.append(block((.278, .146, .016), "BLACK", .010, 2, (c[0], c[1], c[2] - .002)))
    half.append(block((.262, .132, .014), "CHROME", .012, 3, (c[0], c[1], c[2] - .008)))
    half.append(block((.246, .118, .012), "LIGHT_WHITE", .014, 3, (c[0], c[1], c[2] - .014)))
    for k in range(9):
        half.append(block((.0025, .108, .004), "LENS_WHITE", .001, 1, (c[0] - .10 + .025 * k, c[1], c[2] - .021)))
    ring = np.array([(c[0] + a, c[1] + b, c[2] - .010) for a, b in ((-.139, -.073), (.139, -.073), (.139, .073), (-.139, .073), (-.139, -.073))])
    half.append(sweep([(-.007, -.010), (.007, -.010), (.005, .008), (-.005, .008)], ring, "TRIM", up=(0, 0, -1), sharp=50))
    # Yellow fog lamps under the bumper.
    q = at([(.555, .305, -2.6)], (0, 0, 1))[0]
    half.append(placed(block((.165, .072, .060), "TRIM", .008, 2), q + [0, 0, .012], rotation(y=-8)))
    half.append(placed(block((.146, .054, .012), "LIGHT_AMBER", .008, 2), q + [0, 0, -.020], rotation(y=-8)))
    # Chin with a rolled edge, side sills.
    path = [tuple(p) for p in at([(x, .150, -2.6) for x in np.linspace(0, .74, 14)], (0, 0, 1))]
    q = np.vstack([np.array(path[:0:-1]) * [-1, 1, 1], path])
    whole.append(sweep([(-.028, -.030), (-.034, .012), (-.026, .024), (.014, .010), (.050, -.012), (.050, -.030)], q, "BODYPAINT_SECOND", up=(0, 1, 0), sharp=40))
    q = at([(1.2, .165, zz) for zz in np.linspace(-.790, .800, 18)], (-1, 0, 0), .7)
    half.append(sweep([(-.052, -.012), (-.050, .030), (.040, .022), (.052, -.006)], q, "BODYPAINT_SECOND", up=(0, 1, 0), sharp=35))
    half += mirror_unit((.835, .868, -.330), (.190, .108, .095), (.755, .812, -.36), shell="TRIM", arm="TRIM", toe=8)
    half += handle(field, .575, .712, material="TRIM", length=.13)
    whole += wiper(field, (-.42, -.62), (.14, -.47)) + wiper(field, (.12, -.62), (.60, -.43))
    whole += wiper(field, (0, 1.70), (.36, 1.62))
    whole.append(block((.46, .110, .006), "LABEL_WHITE", .003, 1, (0, .720, face(0, .3) * 0 + 2.022)))
    plate = at([(0, .300, -2.6)], (0, 0, 1))[0]
    whole.append(placed(block((.330, .115, .006), "LABEL_WHITE", .003, 1), (0, .335, plate[2] - .012), rotation(x=-6)))
    # Rubber lip on the edge of the hatch and a big round exhaust.
    whole.append(wing([(x, .888 - .010 * (x / .6) ** 2, 1.895, .125, 9) for x in np.linspace(-.61, .61, 11)], "TRIM", .16, .02))
    for x in (.18, .54):
        half.append(block((.030, .040, .060), "TRIM", .005, 1, (x, .866, 1.945)))
    whole += pipe((.500, .200, 2.150), .046, .26)
    whole.append(tube([(.50, .200, 2.10), (.48, .215, 1.80), (.46, .22, 1.55)], .036, "STEEL", 12))
    whole.append(block((1.16, .100, .03), "TRIM", .004, 1, (0, .170, 1.93)))
    whole.append(tube([(-.560, .822, -.640), (-.565, .87, -.610), (-.57, 1.14, -.42), (-.572, 1.42, -.24)], [.009, .005, .0025, .002], "TRIM", 6, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .206, FZ, FT, .128), (RR, RW, .206, RZ, RT, .122), "eight", lock=False, bolts_n=4, dishes=(.060, .075), caliper_material="CALIPER")


EYE = (-.33, 1.035, .300)
WHEEL_AT, WHEEL_TILT = (-.33, .800, -.110), 22


def cockpit(field):
    # Long flat dashboard with a square binnacle.
    dash = [(-.69, .800), (-.42, .838), (-.300, .846), (-.262, .836), (-.262, .765), (-.280, .705), (-.300, .690), (-.330, .610), (-.40, .57), (-.70, .55)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.67, 1.30), "floor": .17, "floor_x": .67, "belt": .790, "tunnel": (.105, .37), "back": 1.10, "face": -.262,
        "pillar": [(.705, .815, -.62), (.650, .900, -.48), (.590, 1.000, -.31), (.535, 1.090, -.155), (.515, 1.120, -.09)], "pedals": (.31, -.57),
        "dash": dash, "dash_width": .69,
        "cluster": (.828, -.270, .350, .108), "dials": [(-.058, .000, .046, "GAUGE_SPEED", "speed", 240, 240), (.046, .000, .046, "GAUGE_FACE", "rpm", 9000, 240), (-.138, -.012, .024, "GAUGE_SMALL", None)], "lcd": (.130, -.006, .050, .048), "ring": "TRIM_GLOSS", "cowl_power": 5,
        "vents": [(-.055, .800, -.258, .098, .044), (.055, .800, -.258, .098, .044), (-.585, .790, -.258, .088, .044), (.585, .790, -.258, .088, .044)], "vent_ring": "TRIM",
        "keys": (0, .742, -.264, 5, .030, 8), "knobs": [(-.060, .700, -.280, .014, 12), (0, .700, -.280, .014, 12), (.060, .700, -.280, .014, 12)],
        "strip": [(.735, .006, "STRIPE")], "strip_x": (.14, .55), "strip_z": -.266,
        "console": [(-.38, .520), (-.27, .475), (-.10, .450), (.14, .440), (.36, .440)], "shifter": (-.100, "ball"), "controls": [(-.210, -.03, "button"), (-.210, .03, "red")], "brake_lever": .12,
        "hip": (-.33, .345, .300), "racing_seats": True, "seat_back": "LEATHER", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "bench": (.350, .86), "door": (-.44, .52), "pillar_z": .60, "visor": (1.140, .020, 8), "mirror": ((0, 1.082, -.060), (.20, .050), (6, -14), (0, .05, -.02)),
        "wheel": "round", "wheel_radius": .176, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "195/50 R15  195/50 R15"), "gauge": textures.dial(9000, 1000, 250, 7700, "1/min x1000", digits=1000, name="TOGE 16", face=(14, 14, 15)), "gauge_speed": textures.dial(240, 20, 10, None, "km/h", face=(14, 14, 15)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(14, 14, 15)), "badge": textures.badge("TENSHO", "T", (170, 20, 26), (232, 232, 232), shape="round"), "script": textures.script("TOGE 16", (206, 208, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.80, .81, .80), .0, .16), "BODYPAINT_SECOND": ((.014, .014, .016), .0, .20), "RIM": ((.060, .060, .064), .75, .30), "STRIPE": ((.55, .02, .03), 0, .6), "CALIPER": ((.16, .16, .17), .6, .4), "BELT": ((.42, .02, .03), 0, .75), "STITCH": ((.50, .04, .05), 0, .8), "SEAT_ACCENT": ((.050, .050, .055), 0, .95), "SATIN_TRIM": ((.34, .34, .36), .9, .32)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.66, rear_wheel_inertia=.68, mass=1010, front_share=.530, cg_height=.460,
    body_inertia=[1180, 1260, 300], collision_size=[1.62, .60, 4.02], spring=[27000, 27000, 26500, 26500], damper=[2500, 2500, 2400, 2400], arb=[13500, 8000], static_camber=[-2.2, -.6], camber_gain=[-12, -2], roll_center=[.05, .24], torsional_stiffness=9500, unsprung_mass=[28, 44],
    gears=[3.587, 2.022, 1.384, 1.000, .861], final_drive=4.78, efficiency=.91, upshift_time=.17, downshift_time=.18, engine_inertia=.080, idle_rpm=900, redline_rpm=7700, rpm_points=[850, 2000, 3000, 4000, 5000, 5800, 6600, 7200, 7700, 7950], torque_points=[82, 118, 136, 148, 158, 166, 162, 155, 140, 100],
    clutch_capacity=300, engine_pumping_nm=21, drive="RWD", diff_power=.55, diff_coast=.35, diff_preload=55,
    brake_total=8300, brake_front=.62, asphalt_mu=1.10, curb_mu=.98, load_sensitivity=.080, reference_load=2500, front_lat_grip=1.03, rear_lat_grip=1.05, rear_long_grip=1.00, axle_peak_slip=[.148, .158], axle_slide=[.965, .985], peak_slip_ratio=.140, front_relaxation=.25, rear_relaxation=.28,
    steering_lock_deg=43, aero_body_area=.61, aero_front_area=.05, aero_rear_area=.07, aero_side_area=1.55)

EMBLEMS = [("BADGE_DECAL", (0, .590, -1.86), (0, .8, -.5), .050, 0), ("SCRIPT_DECAL", (.16, .700, 2.3), (0, .05, 1), .12, 0), ("SCRIPT_DECAL", (.86, .635, .98), (1, 0, 0), .10, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.135, -.05, .84), lid=(.72, -1.40, .50), lid2=(.80, -1.02, .46), nose=(.527, -2.2, .30), nose_way=(0, .1, -1), mouth=(.250, -2.2, .001), bumper=(.60, .250, -2.0, .001), arch=(.80, .66, -1.20, .22), behind=(.84, .660, -.70, .001), behind2=(.84, .39, -.72, .14),
    number=(.680, -.44, .15), door=(.690, .02, .52), top=(.75, -.06, .001), low=(.360, .05, .70), skirt=(.180, 0, .52), window=(.95, .30, .28, 0), roof=(1.20, .45, .44), rail=(.575, 1.150, .30, .48), flank=(.660, .90, .14), flank2=(.86, .82, .001), haunch=(.80, .720, 1.30, .26), corner=(.270, 1.72, .22),
    glass=(1.105, 1.10, .62), deck=(.960, 1.66, .60), tail=(.590, 2.3, .001), plate=(.600, 2.35, .001), tail_side=(.55, .400, 2.4, .24), wing=(.93, 1.95, .80), endplate=(.66, .965, 2.0, .001), mirror=(.850, .860, -.45, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lip", "chin beside the opening, both sides", "4:1", [((.56, .215, -2.3), (0, 0, -1), .18, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.84, .300, -1.70), (1, 0, -.2), .18, 0)], "both"),
    ("door-rear", "door, second row on the dark paint, both sides", "4:1", [((1, .450, .05), (1, 0, 0), .60, 0)], "both"),
    ("quarter", "side behind the wheel, both sides", "4:1", [((.86, .690, 1.80), (1, 0, 0), .20, 0)], "both"),
    ("tail-low", "rear bumper, middle", "8:1", [((0, .430, 2.4), (0, 0, 1), .56, 0)]),
    ("tail-under", "rear bumper, below, left of the exhaust", "8:1", [((-.18, .300, 2.4), (0, 0, 1), .50, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.56, .80, -1.00), (.1, 1, -.15), .20, 0)], "both"),
]
