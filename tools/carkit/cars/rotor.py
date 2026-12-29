"""Hayate RE-7: light, low coupe with a twin-turbo rotary engine and pop-up lamps. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Hayate RE-7", "hayate-re-7", "rotary"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.0
FZ, RZ = -1.2125, 1.2125
FR = RR = .320
FT, RT = .735, .735
FW, RW = .235, .255
WHEELS = ((FZ, FR, .343, .96), (RZ, RR, .345, .97))

SCREEN = outline([(-.4, .800), (.42, .795), (.625, .778), (.682, .786), (.655, .850), (.590, .985), (.535, 1.085), (.500, 1.122), (.44, 1.146), (.22, 1.168), (-.4, 1.176)], r=.02)
WINDOW = outline([(-.345, .810), (-.115, .955), (.045, 1.055), (.165, 1.115), (.33, 1.146), (.50, 1.143), (.665, 1.098), (.775, 1.020), (.850, .925), (.845, .860), (.79, .828), (.30, .812)], r=.02)
PILLARS = [outline([(.715, .7), (.745, .7), (.690, 1.3), (.660, 1.3)])]
SCREEN_BACK, SCREEN_LOW = .45, .77
REAR = outline([(-.4, .82), (.36, .835), (.455, .92), (.485, 1.10), (.46, 1.30), (.38, 1.44), (-.4, 1.52)], r=.06)


def shape():
    z = [-2.30, -2.05, -1.85, -1.60, -1.2125, -.85, -.40, .10, .50, .85, 1.2125, 1.60, 1.85, 2.25]
    lower = lines_body(
        z, (0, .12),
        ([.52, .60, .66, .70, .72, .73, .74, .74, .74, .73, .71, .69, .66, .60], [.12, .12, .12, .12, .12, .13, .13, .13, .13, .13, .14, .16, .18, .21]),
        ([.66, .745, .800, .840, .856, .846, .838, .836, .838, .850, .870, .864, .84, .77], [.16, .16, .16, .16, .17, .17, .17, .17, .17, .18, .19, .21, .23, .26]),
        ([.67, .755, .812, .852, .868, .852, .842, .840, .843, .858, .880, .876, .855, .79], [.27, .28, .30, .33, .38, .34, .33, .33, .33, .35, .40, .42, .42, .42]),
        ([.66, .745, .802, .842, .862, .846, .838, .838, .842, .858, .882, .878, .855, .79], [.38, .40, .43, .50, .62, .56, .53, .53, .54, .58, .66, .64, .60, .57]),
        ([.60, .690, .745, .785, .812, .820, .822, .824, .828, .838, .850, .840, .81, .74], [.44, .485, .540, .628, .725, .728, .715, .715, .725, .755, .800, .795, .765, .72]),
        ([.50, .570, .625, .660, .690, .715, .735, .745, .750, .750, .745, .73, .70, .64], [.46, .515, .585, .676, .770, .790, .775, .775, .785, .815, .855, .855, .825, .78]),
        ([.36, .40, .44, .465, .49, .51, .52, .53, .54, .54, .53, .51, .49, .45], [.47, .530, .600, .690, .778, .812, .80, .80, .81, .835, .875, .880, .850, .80]),
        ([.18, .20, .22, .23, .24, .25, .26, .27, .27, .27, .27, .26, .25, .23], [.475, .538, .608, .696, .780, .815, .81, .81, .82, .845, .885, .890, .860, .81]),
        (0, [.477, .540, .610, .698, .782, .815, .81, .81, .82, .845, .888, .893, .863, .81]))
    front = nose_face([(.10, -1.93), (.18, -1.985), (.28, -2.000), (.38, -1.995), (.47, -1.965), (.53, -1.925), (.60, -1.84), (.72, -1.72)], .36, 2.5, .86)
    rear = tail_face([(.10, 1.86), (.24, 2.03), (.38, 2.125), (.50, 2.140), (.575, 2.120), (.62, 2.065), (.72, 2.055), (.80, 2.040), (.87, 1.99), (1.0, 1.90)], .30, 2.6, .86)
    cabin = cabin_body([
        (-.95, .660, .73, .010, .80, .690), (-.60, .765, .700, .016, .795, .750), (-.25, .965, .625, .036, .790, .780), (.06, 1.145, .555, .060, .785, .797), (.30, 1.222, .522, .080, .780, .808),
        (.60, 1.224, .514, .082, .770, .820), (.90, 1.180, .502, .074, .752, .838), (1.25, 1.045, .470, .052, .72, .858), (1.60, .900, .42, .02, .60, .850), (1.95, .800, .38, .01, .5, .79)],
        front=(.35, .7, .20), rear=(.65, .7, .22), rail=.40, crown=2.5, fair=.045)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    scoop = outline([(-1.90, .195), (-.42, .20), (-.52, .43), (-.80, .455)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.012, .014), nose_k=.055, tail_k=.045, cabin_k=.05, marks=[
        arch(FZ, FR, .366, .012, .06, flank), arch(RZ, RR, .368, .014, .06, flank),
        # Soft wedge behind the front wheel.
        hollow(outline([(-.79, .235), (-.60, .245), (-.35, .30), (-.30, .36), (-.55, .465), (-.79, .455)], r=.03), SIDE, .022, lambda p: smooth_step((-.28 - p[:, 2]) / .35), .035, .6)])


LAMP, LAMP_WAY = (.575, .478, -1.86), (.35, .30, -.89)
LAMP_LINE = [(.135, -.030), (.070, .030), (-.015, .062), (-.115, .062), (-.150, .045), (-.138, .002), (-.105, -.026), (.030, -.040)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.20), (1.0, 1.35, 2.30), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .86) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .34)
    front = lambda v, n: (v[:, 2] < -1.45) & (n[:, 2] < .1)
    s.inlet("mouth", outline([(-.4, .378), (.345, .378), (.368, .358), (.362, .290), (.30, .240), (.15, .215), (-.4, .206)], r=.02), FRONT, front, .100, "BLACK", "BODYPAINT")
    s.inlet("duct", outline([(.520, .372), (.705, .372), (.712, .348), (.692, .272), (.66, .248), (.53, .248), (.508, .275)], r=.02), FRONT, front, .070, "BLACK", "BODYPAINT")
    s.patch("lip", outline([(-.4, .172), (.45, .178), (1.0, .190), (1.0, .04), (-.4, .04)]), FRONT, front, "TRIM")
    up = from_above(.4, .25)
    lid = outline([(.462, -1.765), (.475, -1.64), (.500, -1.525), (.590, -1.492), (.725, -1.488), (.728, -1.535), (.685, -1.632), (.600, -1.725)], r=.03)
    s.lines([(outline([(-.4, -1.80), (.10, -1.80), (.45, -1.752), (.60, -1.63), (.705, -1.475), (.735, -1.16), (.738, -.70), (.720, -.50), (.55, -.585), (-.4, -.68)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (lid(v[:, 0], v[:, 2]) > 0))])
    s.inlet("scuttle", outline([(-.4, -.700), (.50, -.620), (.51, -.590), (-.4, -.668)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    s.gap("paint", lid, TOP, .0045, where=up)
    door = outline([(-.47, .25), (-.43, .45), (-.40, .70), (-.43, .79), (-.30, 1.4), (.70, 1.4), (.845, .86), (.870, .72), (.80, .52), (.60, .34), (.40, .26)], r=.06)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .93))
    side = right_side(.5, .1)
    s.gap("paint", lambda a, b: np.hypot((a - 1.62) / .75, b - .690) - .070, SIDE, .003, where=side)
    s.lines([(outline([(1.45, .585), (2.3, .575)], open_end=True), SIDE, side), (outline([(-1.95, .40), (-1.46, .47)], open_end=True), SIDE, side)])
    s.inlet("vent", outline([(-.755, .440), (-.640, .452), (-.630, .435), (-.655, .262), (-.740, .250), (-.765, .275)], r=.015), SIDE, side, .020, "BODYPAINT", "BODYPAINT")
    behind = lambda v, n: (v[:, 2] > 1.65) & (n[:, 2] > -.1)
    s.patch("band", outline([(-.4, .755), (.50, .752), (.660, .742), (.730, .715), (.745, .680), (.720, .640), (.62, .625), (-.4, .622)], r=.03), FRONT, behind, "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .315), (.42, .315), (.52, .270), (.98, .25), (.98, .05), (-.4, .05)], r=.03), FRONT, behind, "TRIM")
    s.inlet("plate_well", outline([(-.4, .545), (.270, .545), (.285, .410), (-.4, .410)], r=.012), FRONT, behind, .016, "BODYPAINT", "BODYPAINT")
    hatch = outline([(-.4, .70), (.50, .78), (.560, 1.10), (.555, 1.50), (.60, 1.80), (.62, 2.4), (-.4, 2.4)], r=.06)
    s.lines([(hatch, TOP, lambda v, n: (v[:, 1] > .79) & (n[:, 1] > .25) & (v[:, 2] < 1.72))])
    return s


def fittings(field):
    from ..cabin import turned
    from ..fittings import axes_of
    from ..solid import tube
    half, whole = [], []
    whole.append(splitter([(0, -2.050), (.30, -2.025), (.56, -1.930), (.76, -1.78), (.842, -1.64), (.862, -1.56)], .135, .016, -1.52, "TRIM"))
    # Bars deep in the mouth, two little struts under it.
    whole += slats((-.34, .285, -1.880), (.34, .350, -1.880), 3, .018, "TRIM", 10)
    half.append(side_plate([(-1.985, .212), (-1.905, .212), (-1.900, .268)], .155, .012, "BODYPAINT", .003))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.94, .014), (.80, .034), (0, .040))))
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r, lens in ((.022, .002, .034, None), (-.075, .022, .033, "LIGHT_AMBER")):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [0, 0, .026], (.22, 0, -1), r * .80)
        half.append(placed(turned(lathe([(-.008, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "SATIN_TRIM", 24, axis=2)), q + [0, 0, .018], rotation(y=180 - 12)))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.080, .034)], (.026, .024), deep=.012, lens="LIGHT_AMBER", r=.008)
    c = on_surface(field, [(1.2, .640, -.725), (1.2, .515, 1.86)], (-1, 0, 0), 0, .8)
    half.append(placed(block((.008, .030, .060), "LIGHT_AMBER", .003, 2), c[0]))
    half.append(placed(block((.010, .038, .075), "LIGHT_AMBER", .003, 2), c[1], rotation(y=-24)))
    half += mirror_unit((.850, .890, -.215), (.185, .100, .110), (.755, .815, -.29), shell="BODYPAINT", arm="BODYPAINT", toe=10)
    half += handle(field, .74, .775, length=.10)
    whole += wiper(field, (-.36, -.60), (.18, -.42)) + wiper(field, (.12, -.62), (.56, -.36))
    q = on_surface(field, [(1.2, .175, z) for z in np.linspace(-.82, .82, 22)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.028, -.012), (-.014, .012), (.016, .008), (.036, -.006)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    # Three round lamps a side in the dark band.
    for x, r, lens in ((.655, .047, "TAILLIGHT"), (.545, .047, "TAILLIGHT"), (.440, .042, "LIGHT_AMBER")):
        q = on_surface(field, [(x, .688, 2.6), (x + .02, .688, 2.6)], (0, 0, -1), 0, 1.0)
        yaw = rotation(y=float(np.degrees(np.arctan2(q[0][2] - q[1][2], .02))))
        half.append(placed(turned(lathe([(-.012, r), (.002, r), (.005, r * .94), (.003, r * .88)], "TRIM", 28, axis=2)), q[0], yaw))
        half.append(placed(turned(lathe([(.000, r * .90), (.006, r * .72), (.010, r * .40), (.011, 0)], lens, 28, axis=2)), q[0], yaw))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .478, 2.128)))
    half.append(block((.110, .030, .010), "TAILLIGHT", .004, 1, (.560, .345, 2.015), rotation(y=16)))
    whole += pipe((.400, .262, 2.120), .056, .22)
    whole.append(block((1.00, .160, .03), "TRIM", .004, 1, (0, .230, 1.90)))
    a, b = tail_floor(1.56, 2.02, .140, .255, .30, (.10, .21))
    half, whole = half + a, whole + b
    # Slim wing on two curved horns.
    whole.append(wing([(x, .955 + .018 * (1 - (x / .64) ** 2), 1.825, .150, 8) for x in np.linspace(-.64, .64, 13)], "BODYPAINT", .12, .02))
    half.append(side_plate([(1.570, .830), (1.660, .855), (1.750, .895), (1.810, .955), (1.870, 1.010), (1.950, 1.030), (2.020, 1.026), (2.005, .945), (1.970, .880), (1.920, .835), (1.82, .805)], .655, .040, "BODYPAINT", .014))
    whole.append(tube([(.0, 1.215, .55), (.0, 1.248, .60)], [.010, .004], "TRIM", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .222, FZ, FT, .160), (RR, RW, .222, RZ, RT, .160), "fork10", lock=False, bolts_n=5, dishes=(.024, .040), caliper_material="CALIPER")


EYE = (-.35, 1.030, .420)
WHEEL_AT, WHEEL_TILT = (-.35, .800, -.045), 24


def cockpit(field):
    z, y = .070, -.125
    dash = [(-.84, .905), (-.50, .955), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.66, 1.02), "floor": .16, "floor_x": .70, "belt": .805, "tunnel": (.125, .40), "back": .96, "face": -.34 + z,
        "pillar": [(.720, .795, -.42), (.665, .880, -.27), (.600, .985, -.09), (.545, 1.070, .06), (.505, 1.120, .17)], "pedals": (.29, -.56),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .73,
        "cluster": (.930 + y, -.345 + z, .390, .122), "dials": [(.0, .004, .056, "GAUGE_FACE", "rpm", 9000, 240), (-.116, 0, .046, "GAUGE_SPEED", "speed", 280, 240)], "lcd": (.114, 0, .066, .050), "ring": "CHROME", "cowl_power": 2.0,
        "vents": [(-.055, .888 + y, -.328 + z, .068, 0), (.055, .888 + y, -.328 + z, .068, 0), (-.62, .880 + y, -.324 + z, .066, 0), (.62, .880 + y, -.324 + z, .066, 0)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .805 + y, -.350 + z, 4, .034, 18), "knobs": [(-.050, .740 + y, -.408 + z, .016, 25), (0, .740 + y, -.408 + z, .016, 25), (.050, .740 + y, -.408 + z, .016, 25)],
        "strip": [(.842 + y, .010, "SATIN_TRIM")], "strip_x": (.14, .58), "strip_z": -.344 + z,
        "console": [(-.36, .560), (-.22, .505), (-.02, .480), (.20, .470), (.44, .470)], "shifter": (-.045, "ball"), "controls": [(-.160, -.03, "red"), (-.160, .03, "button")], "armrest": (.36, .16), "brake_lever": .18,
        "hip": (-.35, .325, .415), "racing_seats": True, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "SEAT_ACCENT", "door": (-.34, .56), "pillar_z": .66, "visor": (1.125, .270, 10), "mirror": ((0, 1.085, .110), (.21, .055), (6, -14), (0, .05, -.02)),
        "wheel": "round", "wheel_radius": .182, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "235/45 R17  255/40 R17"), "gauge": textures.dial(9000, 1000, 250, 8000, "x1000 r/min", digits=1000, name="RE-7", face=(14, 14, 15)), "gauge_speed": textures.dial(280, 20, 10, None, "km/h", face=(14, 14, 15)), "badge": textures.badge("HAYATE", "H", (24, 26, 30), (214, 216, 220), shape="round"), "script": textures.script("HAYATE", (205, 207, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.78, .47, .010), .05, .15), "RIM": ((.40, .40, .42), .9, .26), "STRIPE": ((.55, .02, .02), 0, .6), "CALIPER": ((.60, .015, .015), .2, .4), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.03, .03, .03), 0, .8), "SEAT_ACCENT": ((.34, .018, .015), 0, .9), "SATIN_TRIM": ((.36, .36, .38), .9, .32)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.92, rear_wheel_inertia=.98, mass=1345, front_share=.505, cg_height=.440,
    body_inertia=[1480, 1580, 400], collision_size=[1.72, .55, 4.05], spring=[44000, 44000, 40000, 40000], damper=[3700, 3700, 3500, 3500], arb=[24000, 13000], static_camber=[-1.5, -1.5], camber_gain=[-17, -16], roll_center=[.05, .08], torsional_stiffness=17000, unsprung_mass=[31, 33],
    gears=[3.483, 2.015, 1.391, 1.000, .762], final_drive=4.10, efficiency=.90, upshift_time=.19, downshift_time=.20, engine_inertia=.085, idle_rpm=850, redline_rpm=8000, rpm_points=[850, 2000, 3000, 4000, 5000, 6000, 6500, 7200, 8000, 8400], torque_points=[130, 215, 262, 285, 312, 308, 302, 268, 215, 160],
    turbos=[{"max_boost": .24, "wastegate": .24, "reference_rpm": 3300, "gamma": 2.6, "lag_up": .9900, "lag_down": .980}], clutch_capacity=620, engine_pumping_nm=22, drive="RWD", diff_power=.44, diff_coast=.24, diff_preload=40,
    brake_total=11800, brake_front=.61, asphalt_mu=1.21, curb_mu=1.01, load_sensitivity=.09, reference_load=3300, front_lat_grip=1.03, rear_lat_grip=1.045, rear_long_grip=1.05, axle_peak_slip=[.124, .130], axle_slide=[.945, .965], peak_slip_ratio=.120, front_relaxation=.24, rear_relaxation=.26,
    steering_lock_deg=38, aero_body_area=.60, aero_front_area=.14, aero_rear_area=.24, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .560, -2.1), (0, .6, -.8), .062, 0), ("SCRIPT_DECAL", (0, .690, 2.2), (0, 0, 1), .20, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.125, .10, .80), lid=(.72, -1.40, .44), lid2=(.82, -1.00, .50), nose=(.440, -2.1, .001), nose_way=(0, .3, -1), mouth=(.290, -2.1, .22), bumper=(.66, .375, -1.9, .001), arch=(.84, .78, -1.2125, .22), behind=(.86, .545, -.80, .14), behind2=(.86, .355, -.80, .001),
    number=(.630, -.20, .20), door=(.630, .24, .40), top=(.752, .33, .34), low=(.350, .05, .46), skirt=(.185, 0, .001), window=(1.040, .60, .12, -20), roof=(1.23, .45, .42), rail=(.555, 1.170, .42, .36), flank=(.60, .92, .001), flank2=(.86, .82, .001), haunch=(.84, .83, 1.40, .26), corner=(.46, 1.75, .24),
    glass=(1.13, .98, .50), deck=(.885, 1.62, .50), tail=(.790, 2.2, .30), plate=(.478, 2.25, .40), wing=(.99, 1.89, .60), endplate=(.70, .945, 1.90, .13), mirror=(.850, .890, -.305, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "nose under the badge", "8:1", [((0, .470, -2.2), (0, .1, -1), .34, 0)]),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.86, .310, -1.66), (1, 0, -.3), .16, 0)], "both"),
    ("lamp-lid", "lid of the lamp, both sides", "4:1", [((.59, .75, -1.60), (.15, 1, -.3), .14, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .500, .12), (1, 0, 0), .34, 0)], "both"),
    ("skirt", "sill, both sides", "8:1", [((1, .225, .05), (1, 0, 0), .42, 0)], "both"),
    ("tail-low", "rear bumper beside the plate, both sides", "4:1", [((.50, .460, 2.3), (.3, 0, 1), .18, 0)], "both"),
    ("wing-back", "rear edge of the wing", "8:1", [((0, 1.0, 2.1), (0, .4, 1), .001, 0)]),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
