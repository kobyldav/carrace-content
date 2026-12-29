"""Kestra C3 CS: compact four-seat coupe with a high-revving straight six and a manual gearbox. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Kestra C3 CS", "kestra-c3-cs", "six_race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.4
FZ, RZ = -1.365, 1.365
FR = RR = .332
FT, RT = .748, .742
FW, RW = .235, .265
WHEELS = ((FZ, FR, .354, .98), (RZ, RR, .354, .98))

SCREEN = outline([(-.4, .885), (.40, .880), (.64, .868), (.725, .875), (.690, .960), (.630, 1.085), (.570, 1.200), (.525, 1.268), (.490, 1.296), (.26, 1.312), (-.4, 1.318)], r=.018)
WINDOW = outline([(-.56, .885), (-.44, .985), (-.26, 1.100), (-.08, 1.205), (.08, 1.262), (.26, 1.292), (.50, 1.303), (.72, 1.296), (.95, 1.258), (1.17, 1.178), (1.33, 1.085), (1.405, 1.012), (1.39, .960), (1.0, .944), (.50, .920), (0, .900)], r=.014)
PILLARS = [outline([(.640, .8), (.790, .8), (.725, 1.5), (.590, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .28, .89
REAR = outline([(-.4, 1.02), (.42, 1.04), (.50, 1.10), (.52, 1.43), (.47, 1.57), (-.4, 1.63)], r=.05)


def shape():
    z = [-2.30, -2.08, -1.90, -1.65, -1.365, -.95, -.45, .10, .55, .95, 1.365, 1.75, 2.05, 2.50]
    lower = lines_body(
        z, (0, .13),
        ([.56, .62, .67, .70, .71, .73, .75, .76, .76, .74, .71, .69, .66, .62], [.13, .13, .13, .13, .14, .14, .14, .14, .14, .14, .15, .16, .18, .20]),
        ([.74, .80, .845, .868, .876, .865, .862, .862, .865, .872, .880, .872, .86, .82], [.18, .18, .18, .18, .19, .19, .19, .19, .19, .19, .20, .22, .24, .26]),
        ([.74, .80, .850, .878, .886, .868, .864, .864, .868, .876, .888, .880, .87, .83], [.32, .33, .34, .36, .39, .36, .35, .35, .35, .37, .41, .42, .42, .42]),
        ([.73, .79, .840, .876, .888, .872, .868, .868, .872, .880, .892, .882, .87, .83], [.46, .47, .49, .56, .655, .60, .56, .56, .57, .60, .675, .66, .62, .60]),
        ([.68, .73, .785, .835, .862, .862, .858, .858, .860, .866, .874, .866, .85, .82], [.52, .545, .585, .685, .765, .775, .785, .80, .815, .835, .865, .88, .88, .87]),
        ([.58, .63, .685, .735, .765, .785, .79, .79, .79, .795, .80, .80, .79, .77], [.56, .60, .655, .745, .808, .840, .868, .888, .900, .920, .945, .968, .975, .965]),
        ([.40, .42, .46, .50, .54, .58, .62, .64, .65, .65, .65, .64, .63, .62], [.585, .635, .695, .765, .815, .855, .882, .90, .912, .93, .955, .982, .992, .985]),
        ([.20, .21, .23, .25, .27, .29, .31, .32, .325, .325, .325, .32, .315, .31], [.60, .655, .718, .785, .835, .872, .895, .905, .917, .935, .96, .988, 1.0, .993]),
        (0, [.602, .658, .722, .790, .840, .877, .898, .907, .920, .937, .962, .990, 1.003, .995]))
    front = nose_face([(.10, -2.06), (.18, -2.095), (.34, -2.092), (.43, -2.085), (.475, -2.045), (.51, -2.028), (.62, -2.012), (.69, -1.945), (.75, -1.90), (.85, -1.86), (1.0, -1.82)], .37, 3.0, .88)
    rear = tail_face([(.10, 2.16), (.24, 2.27), (.40, 2.325), (.55, 2.335), (.625, 2.322), (.665, 2.275), (.80, 2.268), (.92, 2.262), (.99, 2.285), (1.1, 2.24)], .27, 3.0, .88)
    cabin = cabin_body([
        (-.92, .862, .710, .008, .775, .800), (-.68, .965, .685, .015, .772, .845), (-.36, 1.130, .635, .032, .768, .870), (-.06, 1.285, .575, .042, .765, .885), (.24, 1.360, .548, .052, .760, .895),
        (.58, 1.374, .540, .058, .755, .902), (.95, 1.345, .535, .056, .745, .915), (1.32, 1.245, .535, .050, .730, .935), (1.66, 1.080, .515, .030, .69, .950), (1.94, .940, .46, .02, .58, .90)],
        front=(.25, .7, .22), rear=(.90, .7, .14), rail=.36, crown=2.7, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .55) * 1.0
    dome = outline([(-.3, -1.74), (.07, -1.74), (.20, -1.65), (.30, -1.48), (.42, -1.03), (.46, -.70), (-.3, -.70)], r=.06)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.016, .016), nose_k=.022, tail_k=.026, cabin_k=.02, marks=[
        arch(FZ, FR, .390, .020, .05, flank), arch(RZ, RR, .390, .020, .05, flank),
        # Folds: the waist line under the windows, the bonnet edges that run to the grilles, the dome of the bonnet.
        crest([(-1.10, .800), (-.60, .808), (.30, .822), (1.00, .848), (1.60, .880), (2.20, .892)], SIDE, .010, .14, .045, flank),
        crest([(.30, -2.00), (.42, -1.70), (.52, -1.30), (.62, -.85)], TOP, .010, .12, .06, top),
        hollow(dome, TOP, -.016, lambda p: (p[:, 1] > .6) * np.clip((-.90 - p[:, 2]) / .08, 0, 1), .06, -.3)])


LAMP, LAMP_WAY = (0.6098, 0.6006, -1.9667), (0.3, 0.16, -0.94)
LAMP_LINE = [(0.263, -0.046), (0.206, 0.014), (0.149, 0.059), (-0.021, 0.067), (-0.123, 0.065), (-0.194, 0.056), (-0.240, 0.021), (-0.260, -0.040), (-0.151, -0.059), (-0.032, -0.058), (0.030, -0.045), (0.083, -0.046), (0.126, -0.066), (0.171, -0.052)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.02, 1.5, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .36)
    front = lambda v, n: (v[:, 2] < -1.60) & (n[:, 2] < .1)
    # A pair of upright grilles in the bonnet, the bumper with its framed mouth, a round intake and two black flaps.
    s.inlet("grille", outline([(.030, .615), (.048, .640), (.215, .642), (.272, .626), (.291, .600), (.262, .535), (.220, .503), (.062, .500), (.030, .535)], r=.012), FRONT, front, .045, "BLACK", "TRIM_GLOSS", lip=.013, lip_material="CHROME")
    s.inlet("mouth", outline([(-.4, .358), (.355, .356), (.390, .338), (.336, .228), (.310, .215), (-.4, .213)], r=.012), FRONT, front, .060, "MESH", "BODYPAINT")
    s.inlet("fog", lambda a, b: np.hypot(a - .578, b - .296) - .044, FRONT, front, .045, "MESH", "BODYPAINT")
    s.patch("lip", outline([(.385, .150), (.450, .214), (.762, .208), (.775, .186), (.768, .04), (.36, .04)], r=.006), FRONT, front, "CARBON_FIBER")
    s.lines([(outline([(.420, .165), (.468, .245), (.512, .372), (.545, .388), (.95, .384)], open_end=True, r=.02), FRONT, front), (outline([(-.4, .466), (.27, .473), (.55, .485), (.82, .496), (1.0, .478)], open_end=True), FRONT, lambda v, n: front(v, n) | ((v[:, 2] < -1.62) & (v[:, 0] > .6)))])
    up = from_above(.5, .25)
    s.lines([(outline([(.655, -1.86), (.722, -1.70), (.768, -1.45), (.778, -1.15), (.758, -.77), (.60, -.785), (-.4, -.865)], open_end=True, r=.02), TOP, up)])
    s.inlet("scuttle", outline([(-.4, -.965), (.24, -.945), (.25, -.900), (-.4, -.920)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    # Bare carbon roof between painted rails.
    s.patch("roof", outline([(-.4, -.30), (.455, -.30), (.468, .10), (.468, .92), (.44, 1.04), (-.4, 1.10)], r=.02), TOP, lambda v, n: v[:, 1] > 1.22, "CARBON_FIBER")
    # Gill in the front wing.
    s.inlet("gill", outline([(-1.02, .706), (-.755, .716), (-.742, .700), (-.762, .660), (-.985, .652)], r=.012), SIDE, right_side(.5, .1), .030, "BLACK", "TRIM_GLOSS", lip=.008, lip_material="CHROME")
    door = outline([(-.72, .29), (-.73, .45), (-.715, .70), (-.68, .86), (-.50, 1.6), (.55, 1.6), (.585, .93), (.60, .80), (.61, .62), (.585, .46), (.50, .30)], r=.05)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.284))
    side = right_side(.5, .1)
    s.lines([(outline([(1.70, .74), (1.80, .585), (2.6, .555)], open_end=True), SIDE, side)])
    s.lines([(outline([(-1.00, .262), (1.00, .285)], open_end=True), SIDE, right_side(.5, .2))])
    s.gap("paint", lambda a, b: np.hypot(a - 1.38, b - .845) - .078, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    lens = outline([(.400, .825), (.62, .835), (.80, .830), (.90, .80), (.90, .735), (.80, .705), (.60, .700), (.47, .715), (.415, .755)], r=.018)
    s.patch("lamp_rim", lens, FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.008)
    s.take("tail_white", "tail_light", outline([(.45, .772), (.66, .772), (.66, .744), (.46, .744)], r=.006), FRONT, None, "LENS_WHITE")
    s.patch("under", outline([(-.4, .375), (.36, .375), (.45, .345), (.70, .345), (.90, .39), (.98, .05), (-.4, .05)], r=.03), FRONT, behind, "TRIM")
    s.inlet("plate_well", outline([(-.4, .800), (.275, .800), (.290, .680), (-.4, .680)], r=.012), FRONT, behind, .018, "BODYPAINT", "BODYPAINT")
    boot = outline([(-.4, 1.72), (.50, 1.66), (.62, 1.72), (.665, 1.95), (.65, 2.35), (-.4, 2.40)], r=.04)
    s.lines([(boot, TOP, from_above(.85, .3)), (outline([(-.4, .640), (.80, .640), (.95, .66)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    half, whole = [], []
    from ..fittings import floor_plate
    half.append(floor_plate([(.355, -2.00), (.375, -2.072), (.50, -2.055), (.66, -1.985), (.775, -1.885), (.755, -1.78), (.50, -1.88)], .138, .012, "CARBON_FIBER", .004))
    # Upright bars in the grilles.
    for k in range(7):
        x = .070 + .0275 * k
        low, high = float(np.interp(x, [.045, .064, .212, .235, .264], [.540, .510, .514, .530, .594])), float(np.interp(x, [.045, .061, .221, .255, .264], [.613, .628, .631, .619, .604]))
        q = on_surface(field, [(x, y, -2.6) for y in np.linspace(low, high, 4)], (0, 0, 1), 0, 1.2) + [0, 0, .010]
        half.append(sweep([(-.0035, -.010), (.0035, -.010), (.0025, .008), (-.0025, .008)], q, "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    # Twin round lamps under one glass, with rings, and an amber corner.
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .020), (.82, .060), (0, .066))))
    from ..cabin import turned
    from ..fittings import axes_of
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r in ((.079, .010, .047), (-.056, .014, .046)):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [0, 0, .034], (.16, 0, -1), r * .78)
        half.append(placed(turned(lathe([(-.012, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "SATIN_TRIM", 30, axis=2)), q + [0, 0, .024], rotation(y=180 - 9)))
    # Clear corner with an amber bulb, set off by a bright edge.
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.150, .045), (-.146, .010), (-.128, -.045)], "SATIN_TRIM", size=.005, deep=.014))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.205, .004)], (.040, .046), deep=.020, lens="LIGHT_AMBER", r=.008)
    half += mirror_unit((.892, .978, -.430), (.190, .120, .085), (.755, .880, -.47), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    half += handle(field, .46, .826, length=.17)
    whole += wiper(field, (-.38, -.74), (.18, -.56)) + wiper(field, (.18, -.80), (.58, -.36))
    q = on_surface(field, [(1.2, y, z) for y in (.673, .694) for z in (-.99, -.765)], (-1, 0, 0), 0, .7)
    for k in range(2):
        half.append(sweep([(-.006, -.003), (.006, -.003), (.006, .003), (-.006, .003)], q[2 * k:2 * k + 2] - [[.004, 0, 0]] * 2, "CHROME", up=(0, 1, 0)))
    # Rub strip along the flank.
    q = on_surface(field, [(1.2, y, z) for z, y in zip(np.linspace(-.955, 1.00, 30), np.linspace(.517, .573, 30))], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.013, -.004), (.013, -.004), (.010, .006), (-.010, .006)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    for x in (.415, .535):
        half += pipe((x, .285, 2.300), .039, .18)
    a, b = tail_floor(1.72, 2.30, .155, .255, .34, (.10, .24))
    half, whole = half + a, whole + b
    # Number plate and a third brake light on the boot lid.
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .740, 2.272)))
    # Upswept lip.
    rows = []
    for x in np.linspace(-.60, .60, 25):
        c = on_surface(field, [(x, 1.6, 2.215 - .085 * (abs(x) / .6) ** 3)], (0, -1, 0), 0, 1.0)[0]
        fade = 1 - (abs(x) / .62) ** 6
        rows.append([c + [0, -.004, -.070], c + [0, .010 * fade, -.030], c + [0, .038 * fade, .042], c + [0, .034 * fade, .046], c + [0, -.004, .030]])
    whole.append(outward(sheet(np.array(rows), "BODYPAINT", sharp=40)))
    from ..solid import tube
    whole.append(tube([(0, 1.355, .92), (0, 1.40, 1.02)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .180), (RR, RW, .243, RZ, RT, .172), "mesh", lock=False, bolts_n=5, dishes=(.022, .040), caliper_material="CALIPER")


EYE = (-.36, 1.165, .350)
WHEEL_AT, WHEEL_TILT = (-.36, .925, -.110), 24


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.80, 1.36), "floor": .21, "floor_x": .73, "belt": .910, "tunnel": (.110, .45), "back": 1.20, "face": -.34,
        "pillar": [(.730, .880, -.66), (.680, .985, -.47), (.620, 1.110, -.27), (.565, 1.220, -.10), (.525, 1.285, .03)], "pedals": (.36, -.62),
        "dash": [(-.84, .905), (-.50, .955), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)], "dash_width": .75,
        "cluster": (.930, -.345, .370, .118), "dials": [(-.060, .002, .052, "GAUGE_SPEED", "speed", 300, 240), (.060, .002, .052, "GAUGE_FACE", "rpm", 9000, 240), (-.146, -.014, .027, "GAUGE_SMALL", None), (.146, -.014, .027, "GAUGE_SMALL", None)], "lcd": (0, -.040, .044, .028), "ring": "CHROME", "cowl_power": 2.4,
        "screen": (.0, .805, -.342, .170, .098, -10, 4), "vents": [(-.055, .888, -.328, .100, .052), (.055, .888, -.328, .100, .052), (-.64, .880, -.324, .090, .060), (.64, .880, -.324, .090, .060)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .728, -.408, 7, .022, 22), "knobs": [(-.050, .695, -.418, .016, 25), (0, .695, -.418, .016, 25), (.050, .695, -.418, .016, 25)],
        "strip": [(.850, .034, "SATIN_TRIM")], "strip_x": (.12, .58), "strip_z": -.346,
        "console": [(-.42, .665), (-.30, .615), (-.10, .585), (.15, .565), (.40, .565)], "shifter": (-.115, "ball"), "controls": [(-.235, -.04, "button"), (-.235, 0, "button"), (-.235, .04, "red")], "cups": .01, "armrest": (.30, .20), "brake_lever": .10,
        "hip": (-.36, .455, .345), "racing_seats": False, "seat_back": "LEATHER", "cloth": "ALCANTARA", "cloth_edge": "LEATHER", "bench": (.440, .92), "door": (-.48, .44), "pillar_z": .56, "visor": (1.296, .110, 10), "mirror": ((0, 1.225, -.030), (.23, .062), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .182, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "235/35 R19  265/30 R19"), "gauge": textures.dial(9000, 1000, 250, 8000, "x1000/min", digits=1000, name="C3 CS", face=(14, 14, 15)), "gauge_speed": textures.dial(300, 20, 10, None, "km/h", face=(14, 14, 15)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(14, 14, 15)), "badge": textures.badge("KESTRA", "K", (18, 60, 110), (212, 214, 218), shape="round"), "script": textures.script("C3 CS", (200, 203, 208), (256, 64))}
LOOK = {"BODYPAINT": ((.34, .365, .385), .35, .17), "RIM": ((.50, .50, .52), .90, .24), "STRIPE": ((.10, .22, .60), 0, .6), "CALIPER": ((.20, .20, .21), .7, .35), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.12, .12, .13), 0, .8), "SATIN_TRIM": ((.40, .40, .42), .9, .32), "DISPLAY": ((.01, .012, .015), 0, .2)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.05, rear_wheel_inertia=1.15, mass=1460, front_share=.505, cg_height=.480,
    body_inertia=[2080, 2220, 500], collision_size=[1.74, .65, 4.35], spring=[46000, 46000, 50000, 50000], damper=[4200, 4200, 4300, 4300], arb=[27000, 19000], static_camber=[-1.6, -1.7], camber_gain=[-15, -15], roll_center=[.05, .11], torsional_stiffness=18000, unsprung_mass=[36, 38],
    gears=[4.23, 2.53, 1.67, 1.23, 1.00, .83], final_drive=3.62, efficiency=.90, upshift_time=.19, downshift_time=.20, engine_inertia=.13, idle_rpm=900, redline_rpm=8000, rpm_points=[900, 2000, 3000, 4000, 4900, 6000, 7000, 7900, 8200], torque_points=[200, 275, 315, 345, 370, 358, 342, 315, 250],
    clutch_capacity=640, engine_pumping_nm=38, drive="RWD", diff_power=.46, diff_coast=.26, diff_preload=45,
    brake_total=12600, brake_front=.61, asphalt_mu=1.18, curb_mu=1.00, load_sensitivity=.09, reference_load=3700, front_lat_grip=1.02, rear_lat_grip=1.03, rear_long_grip=1.04, axle_peak_slip=[.130, .135], axle_slide=[.94, .965], peak_slip_ratio=.125, front_relaxation=.26, rear_relaxation=.28,
    steering_lock_deg=38, aero_body_area=.68, aero_front_area=.12, aero_rear_area=.18, aero_side_area=1.75)

EMBLEMS = [("BADGE_DECAL", (0, .715, -1.95), (0, .75, -.65), .065, 0), ("BADGE_DECAL", (0, .885, 2.35), (0, 0, 1), .060, 0), ("SCRIPT_DECAL", (.46, .885, 2.33), (0, 0, 1), .12, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.255, -.08, .84), lid=(.82, -1.40, .50), lid2=(.88, -1.10, .46), nose=(.415, -2.13, .50), nose_way=(0, .1, -1), mouth=(.180, -2.12, .20), bumper=(.63, .435, -1.98, .19), arch=(.86, .84, -1.36, .22), behind=(.87, .585, -.85, .19), behind2=(.87, .44, -.86, .18),
    number=(.670, -.52, .24), door=(.665, .02, .50), top=(.855, -.16, .48), low=(.335, -.06, .56), skirt=(.212, 0, .28), window=(1.080, .98, .20, -10), roof=(1.365, .45, .44), rail=(.575, 1.328, .30, .48), flank=(.70, .82, .17), flank2=(.86, .82, .18), haunch=(.84, .90, 1.68, .30), corner=(.66, 1.92, .22),
    glass=(1.255, 1.18, .64), deck=(.98, 1.95, .70), tail=(.925, 2.34, .001), plate=(.480, 2.36, .44), tail_side=(.66, .50, 2.3, .22), mirror=(.892, .978, -.51, .13)))
SPONSORS = [q for q in SPONSORS if q[0] != "tail"] + [
    ("tail", "number plate field", "4:1", [((0, .740, 2.36), (0, 0, 1), .40, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.56, .90, -1.32), (.1, 1, -.15), .20, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .455, .06), (1, 0, 0), .40, 0)], "both"),
]
