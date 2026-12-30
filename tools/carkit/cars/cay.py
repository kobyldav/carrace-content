"""Norden K4 Club: compact mid-engined coupe with a naturally aspirated flat six and a fixed wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Norden K4 Club", "norden-k4-club", "flat6"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 14.3
FZ, RZ = -1.242, 1.242
FR, RR = .340, .343
FT, RT = .762, .755
FW, RW = .245, .295
WHEELS = ((FZ, FR, .364, .96), (RZ, RR, .368, .97))

SCREEN = outline([(-.4, .884), (.42, .880), (.66, .864), (.722, .868), (.695, .930), (.630, 1.055), (.575, 1.142), (.545, 1.172), (.48, 1.192), (.24, 1.216), (-.4, 1.224)], r=.02)
WINDOW = outline([(-.500, .866), (-.40, .940), (-.224, 1.062), (-.10, 1.122), (.086, 1.168), (.30, 1.170), (.544, 1.125), (.70, 1.055), (.775, .990), (.765, .945), (.68, .912), (.35, .886), (0, .874)], r=.02)
PILLARS = [outline([(.435, .8), (.465, .8), (.585, 1.25), (.555, 1.25)])]
SCREEN_BACK, SCREEN_LOW = .30, .85
REAR = outline([(-.4, .82), (.36, .835), (.445, .92), (.460, 1.10), (.43, 1.32), (.35, 1.44), (-.4, 1.50)], r=.06)


def shape():
    z = [-2.45, -2.20, -1.95, -1.65, -1.242, -.85, -.45, .0, .45, .85, 1.242, 1.60, 1.90, 2.35]
    lower = lines_body(
        z, (0, .11),
        ([.54, .64, .70, .73, .75, .76, .76, .76, .76, .75, .73, .71, .68, .62], [.11, .11, .11, .11, .11, .12, .12, .12, .12, .12, .13, .15, .18, .22]),
        ([.68, .78, .848, .872, .882, .868, .860, .860, .868, .884, .898, .888, .85, .76], [.15, .15, .15, .15, .16, .16, .16, .16, .16, .17, .18, .20, .23, .27]),
        ([.70, .80, .865, .884, .892, .872, .858, .856, .868, .890, .908, .900, .86, .77], [.27, .29, .31, .34, .38, .35, .34, .34, .34, .36, .40, .42, .42, .42]),
        ([.68, .785, .852, .878, .890, .872, .862, .860, .870, .892, .910, .900, .858, .76], [.42, .46, .50, .55, .60, .58, .57, .57, .58, .60, .64, .63, .61, .58]),
        ([.62, .725, .800, .840, .862, .858, .855, .853, .858, .872, .888, .872, .82, .72], [.485, .545, .615, .705, .762, .748, .738, .738, .748, .775, .808, .795, .755, .70]),
        ([.56, .645, .710, .752, .782, .803, .815, .817, .815, .812, .815, .790, .73, .64], [.515, .590, .672, .778, .852, .860, .846, .843, .854, .880, .896, .870, .820, .755]),
        ([.42, .47, .515, .555, .59, .61, .63, .64, .64, .64, .625, .59, .54, .48], [.530, .598, .675, .772, .858, .882, .870, .868, .878, .905, .930, .908, .857, .785]),
        ([.21, .23, .25, .27, .29, .30, .31, .32, .32, .32, .31, .30, .28, .25], [.535, .603, .670, .761, .849, .886, .888, .888, .895, .924, .948, .928, .876, .800]),
        (0, [.537, .605, .669, .760, .849, .888, .892, .892, .900, .928, .952, .932, .880, .803]))
    front = nose_face([(.07, -2.150), (.11, -2.215), (.20, -2.232), (.30, -2.242), (.42, -2.248), (.50, -2.222), (.56, -2.165), (.64, -2.05), (.75, -1.85)], .32, 2.6, .885)
    rear = tail_face([(.12, 1.88), (.25, 2.04), (.40, 2.125), (.55, 2.150), (.66, 2.145), (.76, 2.135), (.84, 2.120), (.885, 2.06), (1.0, 1.9)], .42, 2.5, .90)
    cabin = cabin_body([
        (-1.08, .755, .77, .010, .82, .74), (-.74, .888, .735, .016, .82, .80), (-.45, 1.060, .655, .036, .815, .825), (-.16, 1.208, .580, .056, .81, .835), (.08, 1.253, .558, .070, .806, .84),
        (.30, 1.262, .550, .074, .80, .845), (.65, 1.238, .545, .072, .79, .855), (1.00, 1.164, .525, .060, .775, .865), (1.35, 1.056, .49, .040, .75, .87), (1.70, .945, .45, .02, .70, .86), (2.05, .84, .40, .01, .6, .80)],
        front=(.35, .7, .20), rear=(.65, .7, .22), rail=.40, crown=2.5, fair=.045)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    scoop = outline([(.49, .670), (.70, .690), (.785, .655), (.750, .52), (.64, .400), (.53, .330), (.43, .345)], r=.05)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.012, .014), nose_k=.050, tail_k=.045, cabin_k=.05, marks=[
        arch(FZ, FR, .384, .012, .06, flank), arch(RZ, RR, .388, .014, .06, flank),
        crest([(-1.95, .700), (-1.60, .735), (-1.20, .758), (-.80, .775)], TOP, .006, .10, .03, lambda p: (p[:, 1] > .6) * 1.0),
        # Funnel that leads air into the side intake.
        hollow(scoop, SIDE, .032, lambda p: smooth_step((.80 - p[:, 2]) / .28) * smooth_step((p[:, 1] - .31) / .12), .045, .6),
        crest([(-.75, .655), (.0, .668), (.50, .690)], SIDE, .005, .10, .03, flank)])


LAMP, LAMP_WAY = (.668, .668, -1.795), (.42, .46, -.78)
LAMP_LINE = [(.188, -.168), (.204, -.126), (.113, .016), (-.028, .158), (-.160, .178), (-.194, .138), (-.176, .059), (-.113, -.080), (-.014, -.156)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.40), (1.02, 1.40, 2.32), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .94) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.03), .36)
    front = lambda v, n: (v[:, 2] < -1.55) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    up = from_above(.4, .25)
    s.inlet("mouth", outline([(-.4, .332), (.285, .330), (.325, .315), (.392, .228), (.382, .202), (-.4, .196)], r=.014), FRONT, front, .080, "MESH", "TRIM_GLOSS")
    s.inlet("duct", outline([(.408, .335), (.455, .398), (.600, .426), (.795, .430), (.826, .395), (.812, .250), (.785, .226), (.505, .216), (.472, .236)], r=.018), FRONT, front, .065, "MESH", "TRIM_GLOSS", lip=.014, lip_material="TRIM_GLOSS")
    s.inlet("slit", outline([(-.4, .568), (.18, .572), (.385, .588), (.300, .562), (.15, .553), (-.4, .550)], r=.003), FRONT, front, .030, "BLACK", "TRIM_GLOSS")
    s.patch("marker", outline([(-1.715, .616), (-1.545, .620), (-1.562, .592), (-1.620, .576), (-1.700, .600)], r=.006), SIDE, lambda v, n: v[:, 0] > .6, "LENS_WHITE")
    s.patch("flap", outline([(-1.665, .05), (-1.660, .42), (-1.638, .44), (-1.56, .44), (-1.56, .05)], r=.006), SIDE, side, "TRIM")
    # Front lid between the wing crests.
    lid = outline([(-.4, -2.120), (.26, -2.095), (.42, -1.985), (.540, -1.72), (.640, -1.30), (.690, -.95), (.695, -.80), (.55, -.775), (-.4, -.86)], open_end=True, r=.05)
    s.lines([(lid, TOP, lambda v, n: up(v, n) & (v[:, 1] > .60))])
    s.inlet("scuttle", outline([(-.4, -.845), (.58, -.752), (.60, -.715), (-.4, -.805)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    door = outline([(-.690, .262), (-.700, .55), (-.740, .84), (-.55, 1.5), (.45, 1.5), (.640, .90), (.610, .80), (.535, .650), (.440, .380), (.30, .290), (.10, .262)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .925))
    s.inlet("intake", outline([(.560, .655), (.665, .648), (.660, .595), (.590, .495), (.520, .415), (.455, .362), (.446, .382), (.500, .520)], r=.012), SIDE, right_side(.6, -.6), .050, "BLACK", "TRIM_GLOSS")
    s.gap("paint", lambda a, b: np.hypot(a + .98, (b - .700) / .9) - .078, SIDE, .003, where=side)
    s.lines([(outline([(.67, .700), (.98, .715), (1.60, .700)], open_end=True, r=.02), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.55) & (n[:, 2] > -.1)
    # Tail: long lamps that run into the wings, dark lower part with a twin exhaust in the middle.
    s.patch("lamp_back", outline([(.350, .822), (.60, .815), (.80, .800), (.95, .790), (.95, .700), (.80, .690), (.62, .715), (.42, .760), (.345, .795)], r=.012), FRONT, lambda v, n: behind(v, n) & (v[:, 0] < .868), "TRIM_GLOSS")
    s.take("tail_light", "lamp_back", outline([(.365, .812), (.60, .804), (.95, .780), (.95, .745), (.70, .752), (.46, .772), (.365, .796)], r=.006), FRONT, None, "TAILLIGHT")
    s.take("tail_amber", "lamp_back", outline([(.64, .738), (.95, .732), (.95, .712), (.66, .724)], r=.004), FRONT, None, "LIGHT_AMBER")
    s.inlet("plate_well", outline([(-.4, .655), (.275, .655), (.300, .525), (-.4, .525)], r=.014), FRONT, behind, .016, "BODYPAINT", "BODYPAINT")
    s.inlet("vent_back", outline([(.600, .445), (.790, .470), (.800, .400), (.620, .370)], r=.012), FRONT, behind, .035, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .400), (.22, .400), (.36, .330), (.74, .300), (.98, .285), (.98, .02), (-.4, .02)], r=.03), FRONT, behind, "TRIM")
    s.lines([(outline([(-.4, .698), (.42, .698), (.62, .68), (.95, .665)], open_end=True, r=.02), FRONT, behind), (outline([(-.4, .77), (.42, .79), (.530, 1.05), (.545, 1.50), (.500, 1.78), (-.4, 1.84)], open_end=True, r=.06), TOP, lambda v, n: (v[:, 1] > .90) & (n[:, 1] > .3) & (v[:, 2] > .7))])
    for k in range(5):
        s.inlet("grate%d" % k, outline([(-.4, 1.585 + .036 * k), (.36 - .008 * k, 1.565 + .036 * k), (.36 - .008 * k, 1.583 + .036 * k), (-.4, 1.603 + .036 * k)], r=.003), TOP, lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .3), .018, "BLACK", "TRIM_GLOSS")
    return s


def fittings(field):
    from ..cabin import turned
    from ..fittings import axes_of
    from ..solid import tube
    half, whole = [], []
    at = lambda points, way, far=1.2: on_surface(field, points, way, 0, far)
    whole.append(splitter([(0, -2.300), (.40, -2.245), (.66, -2.135), (.83, -1.99), (.905, -1.84), (.918, -1.66)], .082, .018, -1.62, "TRIM"))
    half.append(side_plate([(-1.86, .098), (-1.625, .098), (-1.625, .190), (-1.74, .175)], .915, .012, "TRIM", .003))
    # Slats and radiators in the openings, light strips over the outer ones.
    whole += slats((-.34, .240, -2.165), (.34, .290, -2.165), 2, .020, "TRIM", 10)
    q = at([(x, y, -2.7) for x, y in ((.500, .386), (.58, .400), (.67, .408), (.755, .411))], (0, 0, 1))
    half.append(sweep([(-.013, .010), (-.013, -.004), (-.006, -.012), (.006, -.012), (.013, -.004), (.013, .010)], q, "LIGHT_WHITE", up=(0, 1, 0), sharp=50))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.94, .016), (.80, .040), (0, .050))))
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r in ((-.082, .072, .050), (-.030, -.066, .038)):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [-.012, 0, .040], (.25, 0, -1), r * .80)
        half.append(placed(turned(lathe([(-.010, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "SATIN_TRIM", 28, axis=2)), q + [-.012, 0, .030], rotation(y=180 - 14)))
    half.append(light_strip(field, LAMP, LAMP_WAY, [(a * .90, b * .86) for a, b in LAMP_LINE[7:] + LAMP_LINE[:2]], size=.007, deep=.014))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.075, -.078)], (.075, .048), deep=.016, lens="LIGHT_AMBER", r=.014)
    half += mirror_unit((.945, .945, -.440), (.205, .118, .120), (.810, .868, -.47), shell="BODYPAINT", arm="TRIM_GLOSS", toe=10)
    half += handle(field, .455, .715, length=.12)
    whole += wiper(field, (-.40, -.74), (.20, -.55)) + wiper(field, (.10, -.76), (.60, -.49))
    q = at([(1.3, .150, zz) for zz in np.linspace(-.830, .820, 22)], (-1, 0, 0), .9)
    half.append(sweep([(-.030, -.012), (-.016, .012), (.016, .008), (.034, -.006)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    # Fixed wing with turned-down tips on two uprights, over a raised lip.
    whole.append(wing([(x, .998 + .010 * (1 - (x / .66) ** 2), 1.835, .235, 7) for x in np.linspace(-.66, .66, 15)], "BODYPAINT", .11, .035))
    half.append(side_plate([(1.815, .980), (1.850, 1.012), (1.96, 1.022), (2.085, 1.048), (2.095, 1.020), (2.050, .950), (1.98, .935), (1.90, .945)], .676, .020, "BODYPAINT", .006))
    half.append(side_plate([(1.78, .880), (1.98, .850), (2.00, .90), (1.98, .950), (1.985, 1.012), (1.90, 1.006), (1.885, .945), (1.83, .910)], .400, .018, "TRIM_GLOSS", .004))
    whole.append(block((1.02, .016, .110), "BODYPAINT", .006, 3, (0, .876, 1.985), rotation(x=-12)))
    for x in (-.066, .066):
        whole += pipe((x, .285, 2.165), .048, .22)
    whole.append(block((.30, .120, .05), "TRIM_GLOSS", .04, 4, (0, .285, 2.098)))
    # Dark lower part of the bumper round the exhaust, down to the mouth of the diffuser.
    q = at([(x, .42, 2.7) for x in np.linspace(-.80, .80, 33)], (0, 0, -1)) * [1, 0, 1] + [0, .30, 0]
    q[:, 2] -= .012 + .070 * (np.abs(q[:, 0]) / .80) ** 5
    whole.append(sweep([(-.016, .115), (-.014, .02), (-.020, -.035), (-.050, -.082), (-.075, -.082), (-.045, -.03), (-.040, .115)], q, "TRIM", up=(0, 1, 0), sharp=30))
    whole.append(block((.46, .105, .006), "LABEL_WHITE", .003, 1, (0, .590, 2.142)))
    a, b = tail_floor(1.62, 1.985, .120, .225, .54, (.16, .32, .48))
    half, whole = half + a, whole + b
    whole.append(block((1.26, .220, .03), "TRIM", .004, 1, (0, .255, 1.86)))
    half.append(block((.110, .024, .010), "TAILLIGHT", .004, 1, at([(.70, .345, 2.7)], (0, 0, -1))[0] + [0, 0, .004], rotation(y=30)))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .262, FZ, FT, .190), (RR, RW, .262, RZ, RT, .188), "twin5", lock=False, bolts_n=5, dishes=(.026, .055), caliper_material="CALIPER")


EYE = (-.36, 1.070, .270)
WHEEL_AT, WHEEL_TILT = (-.36, .835, -.195), 24


def cockpit(field):
    z, y = -.080, -.090
    dash = [(-.84, .925), (-.50, .960), (-.37, .958), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.80, .94), "floor": .15, "floor_x": .72, "belt": .868, "tunnel": (.125, .42), "back": .88, "face": -.34 + z,
        "pillar": [(.745, .880, -.58), (.688, .965, -.42), (.624, 1.062, -.24), (.570, 1.135, -.10), (.532, 1.172, .01)], "pedals": (.29, -.70),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .76,
        "cluster": (.930 + y, -.345 + z, .400, .124), "dials": [(.0, .004, .058, "GAUGE_FACE", "rpm", 9000, 240), (-.118, 0, .048, "GAUGE_SPEED", "speed", 320, 240)], "lcd": (.116, 0, .072, .062), "ring": "SATIN_TRIM", "cowl_power": 2.0,
        "screen": (.0, .800 + y, -.352 + z, .170, .092, 0, 12), "vents": [(-.055, .905 + y, -.330 + z, .098, .034), (.055, .905 + y, -.330 + z, .098, .034), (-.64, .885 + y, -.324 + z, .090, .038), (.64, .885 + y, -.324 + z, .090, .038)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .725 + y, -.415 + z, 5, .030, 25),
        "strip": [(.842 + y, .012, "BODYPAINT")], "strip_x": (.14, .60), "strip_z": -.344 + z,
        "console": [(-.48, .610), (-.34, .545), (-.14, .510), (.08, .495), (.32, .490)], "shifter": (-.165, "ball"), "controls": [(-.280, -.03, "button"), (-.280, .03, "red"), (-.035, -.03, "button"), (-.035, .03, "button")],
        "hip": (-.36, .350, .270), "racing_seats": True, "seat_back": "CARBON_FIBER", "cloth": "SEAT_ACCENT", "cloth_edge": "ALCANTARA", "door": (-.50, .42), "pillar_z": .50, "visor": (1.178, .125, 10), "mirror": ((0, 1.140, -.030), (.21, .055), (6, -14), (0, .05, -.02)),
        "wheel": "round", "wheel_radius": .180, "grip": "ALCANTARA", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "245/35 R20  295/30 R20"), "gauge": textures.dial(9000, 1000, 250, 7900, "1/min x1000", digits=1000, name="K4", face=(200, 200, 196), ink=(16, 16, 18)) if "ink" in textures.dial.__code__.co_varnames else textures.dial(9000, 1000, 250, 7900, "1/min x1000", digits=1000, name="K4", face=(12, 12, 14)), "gauge_speed": textures.dial(320, 20, 10, None, "km/h", face=(12, 12, 14)), "badge": textures.badge("NORDEN", "N", (24, 26, 30), (222, 190, 96), shape="shield"), "script": textures.script("K4 CLUB", (18, 19, 21), (256, 64))}
LOOK = {"BODYPAINT": ((.010, .270, .480), .05, .15), "RIM": ((.050, .050, .054), .75, .28), "STRIPE": ((.02, .30, .50), 0, .6), "CALIPER": ((.78, .56, .01), .2, .35), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.02, .34, .56), 0, .8), "SEAT_ACCENT": ((.045, .046, .050), 0, .94), "SATIN_TRIM": ((.38, .38, .40), .9, .30)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.98, rear_wheel_inertia=1.12, mass=1415, front_share=.445, cg_height=.440,
    body_inertia=[1560, 1690, 440], collision_size=[1.78, .60, 4.32], spring=[52000, 52000, 66000, 66000], damper=[4300, 4300, 4900, 4900], arb=[30000, 19000], static_camber=[-1.9, -1.8], camber_gain=[-18, -17], roll_center=[.05, .09], torsional_stiffness=36000, unsprung_mass=[33, 37],
    gears=[3.31, 1.95, 1.41, 1.13, .95, .81], final_drive=3.89, efficiency=.92, upshift_time=.15, downshift_time=.16, engine_inertia=.10, idle_rpm=850, redline_rpm=7900, rpm_points=[850, 2000, 3000, 4000, 4750, 6000, 7000, 7500, 7900, 8200], torque_points=[215, 305, 352, 395, 418, 412, 385, 362, 322, 240],
    clutch_capacity=720, engine_pumping_nm=40, drive="RWD", diff_power=.38, diff_coast=.36, diff_preload=55,
    brake_total=14600, brake_front=.60, asphalt_mu=1.32, curb_mu=1.04, load_sensitivity=.088, reference_load=3470, front_lat_grip=1.02, rear_lat_grip=1.050, rear_long_grip=1.08, axle_peak_slip=[.118, .116], axle_slide=[.935, .940], peak_slip_ratio=.114, front_relaxation=.22, rear_relaxation=.24,
    steering_lock_deg=36, aero_body_area=.69, aero_front_area=.20, aero_rear_area=.36, aero_side_area=1.65)

EMBLEMS = [("BADGE_DECAL", (0, .640, -2.05), (0, .85, -.52), .062, 0), ("SCRIPT_DECAL", (0, .735, 2.4), (0, .05, 1), .24, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.172, -.10, .82), lid=(.74, -1.70, .44), lid2=(.86, -1.18, .50), nose=(.470, -2.4, .34), nose_way=(0, .2, -1), mouth=(.265, -2.4, .001), bumper=(.62, .470, -2.1, .20), arch=(.88, .78, -1.242, .20), behind=(.90, .610, -.80, .12), behind2=(.90, .380, -.79, .11),
    number=(.545, -.44, .22), door=(.590, .06, .48), top=(.770, -.10, .44), low=(.360, -.06, .54), skirt=(.205, 0, .60), window=(1.02, .64, .12, -18), roof=(1.27, .32, .42), rail=(.590, 1.20, .30, .40), flank=(.60, .92, .001), flank2=(.86, .82, .001), haunch=(.88, .86, 1.34, .26), corner=(.56, 1.80, .001),
    glass=(1.15, 1.02, .46), deck=(.95, 1.53, .001), tail=(.460, 2.3, .50), plate=(.590, 2.4, .38), tail_side=(.64, .560, 2.4, .20), wing=(1.04, 1.95, .70), endplate=(.72, .980, 1.96, .14), mirror=(.945, .945, -.545, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((1.0, .330, -1.76), (1, 0, -.35), .14, 0)], "both"),
    ("lid-side", "front wing beside the bonnet, both sides", "4:1", [((.74, .9, -1.20), (.2, 1, -.1), .20, 0)], "both"),
    ("lip", "bumper under the openings, both sides", "4:1", [((.55, .165, -2.4), (.2, 0, -1), .18, 0)], "both"),
    ("haunch-low", "rear wing above the sill, both sides", "4:1", [((1.1, .270, .74), (1, 0, 0), .20, 0)], "both"),
    ("rear-corner", "rear wing behind the wheel, both sides", "4:1", [((1.1, .560, 1.80), (1, 0, .3), .16, 0)], "both"),
    ("upright", "uprights of the rear wing, both sides", "1:1", [((.44, .915, 1.915), (1, 0, 0), .06, 0)], "both"),
]
