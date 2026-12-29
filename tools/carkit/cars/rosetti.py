"""Rosetti R48 GT3: mid-engined V8 with a hooked nose and split side scoops. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Rosetti R48 GT3", "rosetti-r48-gt3", "v8turbo_flat"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12
FZ, RZ = -1.355, 1.355
FR, RR = .345, .355
FT, RT = .850, .835
FW, RW = .300, .330
WHEELS = ((FZ, FR, .370, 1.02), (RZ, RR, .382, 1.03))

SCREEN = outline([(-.4, .772), (.30, .774), (.62, .778), (.805, .788), (.775, .850), (.705, .970), (.638, 1.075), (.598, 1.108), (.40, 1.126), (-.4, 1.136)], r=.02)
WINDOW = outline([(-.79, .762), (-.60, .895), (-.41, 1.015), (-.20, 1.086), (0, 1.098), (.22, 1.075), (.55, 1.000), (.80, .915), (.74, .893), (.305, .868), (-.265, .795)], r=.018)
PILLARS = [outline([(.36, .7), (.40, .7), (.235, 1.3), (.195, 1.3)])]
SCREEN_BACK, SCREEN_LOW = -.1, .71
REAR = outline([(-.4, .56), (.36, .58), (.45, .64), (.44, 1.10), (.38, 1.28), (-.4, 1.34)], r=.05)


def shape():
    z = [-2.55, -2.35, -2.12, -1.75, -1.355, -.95, -.50, 0, .50, .90, 1.355, 1.78, 2.12, 2.42]
    lower = lines_body(
        z, (0, .10),
        ([.60, .68, .74, .78, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.84, .89, .935, .965, .97, .925, .925, .935, .950, .97, .985, .975, .935, .87], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.83, .885, .940, .970, .978, .915, .875, .868, .890, .945, .990, .982, .94, .87], [.26, .28, .31, .34, .37, .38, .37, .36, .37, .40, .44, .47, .49, .51]),
        ([.80, .860, .920, .960, .972, .905, .868, .866, .900, .955, .990, .978, .93, .85], [.32, .35, .40, .47, .56, .57, .56, .57, .59, .62, .65, .65, .63, .60]),
        ([.71, .770, .835, .895, .920, .880, .856, .858, .885, .925, .945, .930, .875, .80], [.375, .415, .475, .590, .705, .700, .690, .715, .760, .800, .820, .800, .75, .69]),
        ([.57, .62, .675, .735, .765, .775, .785, .790, .800, .820, .825, .800, .745, .68], [.415, .455, .515, .665, .800, .785, .750, .785, .855, .920, .945, .915, .84, .76]),
        ([.40, .43, .460, .495, .530, .570, .60, .62, .64, .65, .65, .62, .58, .53], [.440, .490, .565, .690, .800, .800, .775, .815, .885, .950, .965, .930, .86, .785]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.452, .510, .592, .705, .782, .800, .79, .825, .890, .945, .955, .920, .862, .795]),
        (0, [.455, .515, .600, .710, .780, .800, .795, .83, .89, .942, .950, .918, .862, .797]))
    front = nose_face([(.05, -2.24), (.14, -2.37), (.24, -2.425), (.34, -2.425), (.43, -2.395), (.50, -2.32), (.60, -2.12), (.78, -1.7)], .40, 2.4, .95)
    rear = tail_face([(.10, 1.92), (.25, 2.04), (.40, 2.12), (.55, 2.145), (.70, 2.165), (.79, 2.165), (.95, 2.0)], .34, 2.6, .95)
    cabin = cabin_body([
        (-1.58, .60, .78, .008, .83, .58), (-1.34, .765, .765, .010, .83, .70), (-.98, .935, .745, .028, .830, .765), (-.66, 1.110, .685, .055, .815, .790), (-.32, 1.182, .630, .075, .800, .810),
        (.02, 1.200, .600, .082, .785, .835), (.40, 1.168, .580, .080, .765, .860), (.80, 1.095, .560, .070, .740, .885), (1.20, 1.020, .520, .052, .68, .87), (1.60, .945, .44, .035, .58, .80), (2.10, .85, .32, .02, .44, .72)],
        front=(0, .7, .42), rear=(.55, .8, .26), rail=.15, fair=.035)
    # Behind the front wheel the door is pressed in; the haunch opens into a three-cornered scoop.
    press = outline([(-1.10, .24), (-1.05, .56), (-.75, .60), (-.25, .55), (.10, .42), (.22, .30), (-.10, .24)], r=.09)
    scoop = outline([(.16, .800), (.45, .885), (.80, .925), (.74, .840), (.56, .725), (.42, .650), (.30, .700)], r=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.06, tail_k=.035, cabin_k=.03, marks=[
        hollow(press, SIDE, .026, None, .26), hollow(scoop, SIDE, .055, lambda p: smooth_step((p[:, 2] - .12) / .42), .04), arch(FZ, FR, .40, .010, .09, flank), arch(RZ, RR, .41, .010, .09, flank),
        # Creases: beside the bonnet, along the door, and the hard edge of the tail over a panel set back.
        crest([(.44, -2.20), (.57, -1.85), (.665, -1.45), (.79, -1.02)], TOP, .012, .10, .045, lambda p: (p[:, 1] > .45) * 1.0),
        crest([(-.92, .600), (-.55, .640), (-.05, .665), (.38, .735)], SIDE, .012, .16, .05, flank),
        crest([(-1.2, .742), (.30, .742), (.62, .728), (.80, .690), (.92, .615)], FRONT, .024, .035, .035, lambda p: np.clip((p[:, 2] - 1.75) / .15, 0, 1)),
        hollow(outline([(-1.0, .708), (.55, .700), (.77, .664), (.83, .580), (.80, .350), (-1.0, .350)], r=.05), FRONT, .040, lambda p: np.clip((p[:, 2] - 1.80) / .1, 0, 1), .05, -1)])


LAMP, LAMP_WAY = (.690, .640, -1.86), (.42, .72, -.55)
LAMP_LINE = [(.322, -.262), (.312, -.160), (.257, -.085), (.159, -.018), (.021, .100), (-.088, .170), (-.208, .206), (-.214, .165), (-.140, .040), (-.055, -.066), (.029, -.160), (.137, -.215), (.246, -.248)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.65), (1.14, 1.3, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .55))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.015), .40)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # One wide mouth with two pillars, small ones outside.
    s.patch("lip", outline([(-.4, .175), (.70, .175), (.95, .165), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    s.inlet("mouth_mid", outline([(-.3, .372), (.196, .378), (.186, .240), (-.3, .240)], r=.014), FRONT, front, .09, lip=.010)
    s.inlet("mouth", outline([(.222, .379), (.40, .388), (.59, .396), (.690, .372), (.692, .312), (.640, .270), (.520, .246), (.212, .240)], r=.022), FRONT, front, .09, lip=.010)
    s.inlet("cheek", outline([(.722, .243), (.860, .245), (.875, .200), (.835, .150), (.716, .147), (.706, .190)], r=.018), FRONT, front, .035, "LAMP_DARK", lip=.008)
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.28), (.16, -2.27), (.40, -2.19), (.55, -2.02), (.655, -1.70), (.660, -1.36), (.60, -1.10), (-.4, -1.14)], r=.05)
    s.lines([(lid, TOP, up)])
    # Hot air leaves through a wedge on either side of the bonnet.
    s.inlet("duct", outline([(.225, -1.745), (.36, -1.725), (.50, -1.655), (.555, -1.545), (.500, -1.520), (.400, -1.575), (.285, -1.665)], r=.016), TOP, up, .05, "BLACK", "CARBON_FIBER", lip=.010, lip_material="CARBON_FIBER")
    for k, (x, z, t) in enumerate(((.425, -2.075, .25), (.490, -1.425, -.9))):
        s.inlet("pad%d" % k, lambda a, b, x=x, z=z, t=t: np.hypot(((a - x) * np.cos(t) + (b - z) * np.sin(t)) / .62, -(a - x) * np.sin(t) + (b - z) * np.cos(t)) - .058, TOP, up, .012, "TRIM", "TRIM_GLOSS")
    # A white band runs over the car from nose to tail, with a thin line beside it.
    for name, a, b in (("band", -.4, .150), ("line", .172, .186)):
        s.patch(name, outline([(a, -3), (b, -3), (b, 3), (a, 3)]), TOP, lambda v, n: (n[:, 1] > .30) & (v[:, 1] > np.where(v[:, 2] > 1, .80, .40)), "BODYPAINT_SECOND")
    door = outline([(-.78, .24), (-.84, .50), (-.82, .72), (-.72, .88), (-.45, 1.25), (.22, 1.25), (.265, .92), (.34, .72), (.31, .45), (.22, .24)], r=.07)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.075))
    # Scoop on the shoulder, divided by a blade.
    s.inlet("scoop", outline([(.405, .762), (.55, .822), (.70, .885), (.795, .900), (.740, .825), (.62, .742), (.47, .664), (.425, .700)], r=.018), SIDE, right_side(.6, -.6), .11, "BLACK", "CARBON_FIBER", lip=.010, lip_material="CARBON_FIBER")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .185), (.95, .205), (.95, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.965, .24), (-.900, .24), (-.860, .50), (-.900, .62), (-.965, .58)], r=.012), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.72, .64), (-1.90, .52), (-2.00, .40), (-2.06, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.74, .74), (1.88, .52), (1.94, .05)], open_end=True), SIDE, side), (outline([(.70, .90), (.86, .79), (1.02, .73)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .540), (.44, .540), (.52, .515), (.72, .500), (.78, .46), (.74, .385), (.50, .36), (-.4, .36)], r=.03), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.inlet("lamp_well", lambda a, b: np.hypot(a - .665, b - .595) - .078, FRONT, behind, .045, "BLACK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .315), (.55, .315), (.90, .345), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    deck = outline([(-.4, 1.40), (.40, 1.38), (.54, 1.42), (.62, 1.66), (.60, 1.96), (-.4, 2.02)], r=.04)
    s.lines([(deck, TOP, from_above(.6, .3))])
    s.inlet("engine", outline([(-.4, 1.48), (.30, 1.47), (.40, 1.52), (.41, 1.76), (.34, 1.82), (-.4, 1.85)], r=.03), TOP, from_above(.6, .3), .04, "MESH", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.50), (.45, -2.47), (.80, -2.33), (.955, -2.08), (.975, -1.82)], .098, .014, -1.60))
    half.append(side_plate([(-2.08, .098), (-1.82, .098), (-1.80, .22), (-1.90, .235), (-2.05, .17)], .980, .006, "CARBON_FIBER", .002))
    half.append(canard(field, [(-2.13, .33, .015), (-2.04, .345, .045), (-1.92, .375, .05), (-1.80, .42, .02)]))
    # Extra lamps in the bumper, four lenses each.
    half += lamp_blocks(field, (.785, .198, -2.22), (.35, 0, -1), [(-.030, .018), (.030, .018), (-.030, -.020), (.030, -.020)], (.034, .022), deep=.020)
    whole += slats((-.17, .270, -2.36), (.17, .350, -2.365), 3, .018, "TRIM_GLOSS", 8)
    half += [q for q in slats((.235, .270, -2.33), (.62, .355, -2.345), 3, .018, "TRIM_GLOSS", 8, bow=.12)]
    half.append(floor_plate([(1.005, -.88), (1.012, .72), (.985, .92), (.70, .92), (.70, -.88)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.52, .11), (.90, .11), (.90, .27), (.80, .285), (.66, .17)], 1.000, .007, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.75, .040), (0, .045))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.235, -.170), (.165, -.118), (.095, -.050)], (.040, .040), deep=.028, r=.016, turn=40)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(.290, -.215), (.278, -.140), (.200, -.066), (.100, .018), (-.005, .098), (-.100, .155), (-.185, .185)], size=.005, deep=.010))
    half += mirror_unit((1.040, .915, -.700), (.200, .110, .080), (.80, .835, -.76), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -1.02), (.05, -.40))
    half += pins(field, [(.38, -2.12), (.57, -1.22), (.48, 1.44), (.54, 1.92)])
    whole.append(tow_hook((-.60, .205, -2.37)))
    from ..solid import tube
    for x, h in ((-.20, .22), (.0, .14)):
        whole.append(tube([(x, 1.135, .42), (x, 1.135 + h, .47)], [.004, .0015], "TRIM", 6, smooth=False))
    # Low roof vent.
    whole.append(block((.26, .030, .16), "CARBON_FIBER", .012, 3, (0, 1.158, .10), rotation(x=3)))
    whole.append(block((.22, .018, .01), "BLACK", .004, 1, (0, 1.160, .022)))
    # Two blades across the scoop.
    for (y0, z0), (y1, z1) in (((.735, .462), (.838, .705)), ((.700, .53), (.795, .635))):
        q = on_surface(field, [(1.2, y0 + (y1 - y0) * t, z0 + (z1 - z0) * t) for t in (0, .33, .67, 1)], (-1, 0, 0), 0, .7)
        half.append(sweep([(-.030, -.005), (.030, -.005), (.030, .005), (-.030, .005)], q + [[.012, 0, 0]] * 4, "CARBON_FIBER", up=(0, 1, 0)))
    # Tail: one round lamp a side, twin pipes in the middle, tall fins.
    c = on_surface(field, [(.665, .595, 2.6)], (0, 0, -1), 0, 1.0)[0]
    for r0, r1, m, z in ((.070, .048, "TAILLIGHT", -.004), (.046, .030, "LAMP_DARK", -.010), (.028, 0, "LIGHT_AMBER", -.006)):
        p = lathe([(z - .02, r0), (z, r0 - .002), (z + .002, max(r1, 0))], m, 32, axis=2)
        from ..cabin import turned
        half.append(placed(turned(p), c, rotation(y=10)))
    for x in (-.065, .065):
        whole += pipe((x, .455, 2.165), .056, .16)
    whole.append(block((.30, .15, .05), "CARBON_FIBER", .04, 3, (0, .455, 2.08)))
    a, b = tail_floor(1.60, 2.20, .115, .31, .82, (.12, .28, .44, .62, .81))
    half, whole = half + a, whole + b
    whole += two_part_wing(.985, 1.165, 1.760, .235, .075, 7, 24, sag=-.004)
    half.append(side_plate([(1.700, 1.235), (1.735, 1.165), (1.83, 1.115), (2.00, 1.105), (2.065, 1.16), (2.065, 1.262), (1.72, 1.262)], .990, .010, "BODYPAINT", .003))
    neck = smooth_path([(1.90, .80, 0), (1.925, .93, 0), (1.86, 1.03, 0), (1.745, 1.11, 0), (1.725, 1.195, 0), (1.775, 1.242, 0), (1.835, 1.222, 0), (1.86, 1.180, 0)], 5)[:, :2]
    from ..field import spline
    wide = spline([(0, .060), (.3, .036), (.6, .024), (1, .018)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + off, (neck - off)[::-1]]), .45, .012, "CARBON_FIBER", .003))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .192), (RR, RW, .248, RZ, RT, .182), "fork10", dishes=(.035, .070))


EYE = (-.34, .975, .180)
WHEEL_AT, WHEEL_TILT = (-.34, .785, -.290), 19


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.02, 1.08), "floor": .16, "floor_x": .74, "belt": .855, "tunnel": (.13, .35), "hip": (-.34, .285, .195), "back": .72, "recline": 28,
        "dash": [(-1.03, .775), (-.70, .825), (-.56, .815), (-.52, .780), (-.54, .72), (-.60, .665), (-.68, .61), (-1.03, .59)], "dash_width": .78, "pod": (.850, -.510, .160, .085),
        "panel": (.02, .650, -.480, .250, .180, -10, 30), "hoop": .56, "roof": 1.072, "rail": .525, "pillar": [(.790, .800, -1.02), (.745, .885, -.88), (.690, .980, -.73), (.625, 1.075, -.56), (.585, 1.115, -.40)],
        "pedals": (.29, -.90), "mirror": ((0, 1.030, -.215), (.24, .055), (6, -14)), "switches": ["SWITCH_YELLOW", "SWITCH_RED", "SWITCH", "SWITCH_GREEN", "LABEL_WHITE", "SWITCH_BLUE"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (235, 235, 230)), "drilled": False, "badge": textures.badge("ROSETTI", "R", (190, 150, 20), (22, 22, 24)), "script": textures.script("ROSETTI R48", (215, 217, 222))}
LOOK = {"BODYPAINT": ((.52, .008, .010), .12, .18), "BODYPAINT_SECOND": ((.80, .80, .80), 0, .22), "RIM": ((.40, .40, .42), .9, .30), "LOCK": ((.55, .02, .02), .7, .3), "CAGE": ((.33, .33, .34), .3, .4), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.62, .015, .015), 0, .6), "CALIPER": ((.50, .015, .015), .1, .3), "BELT": ((.02, .02, .022), 0, .75), "STITCH": ((.62, .02, .02), 0, .8), "ALCANTARA": ((1.5, .22, .22), 0, .97, {"tex": "suede", "tile": .10})}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.25, rear_wheel_inertia=1.5, mass=1335, front_share=.415, cg_height=.410,
    body_inertia=[1600, 1720, 470], collision_size=[1.95, .55, 4.7], spring=[136000, 136000, 146000, 146000], damper=[7800, 7800, 8800, 8800], arb=[52000, 36000], static_camber=[-3.6, -2.6], camber_gain=[-19, -15], roll_center=[.03, .06], torsional_stiffness=40000, unsprung_mass=[31, 35],
    gears=[2.79, 2.07, 1.66, 1.38, 1.18, 1.02], final_drive=3.80, efficiency=.93, upshift_time=.05, downshift_time=.05, engine_inertia=.11, idle_rpm=1250, redline_rpm=7500, rpm_points=[1150, 2500, 3500, 4500, 5500, 6500, 7100, 7500, 7900], torque_points=[275, 440, 550, 570, 550, 490, 440, 390, 315],
    turbos=[{"max_boost": .32, "wastegate": .32, "reference_rpm": 2900, "gamma": 2.0, "lag_up": .983, "lag_down": .978}], clutch_capacity=980, engine_pumping_nm=42, drive="RWD", diff_power=.36, diff_coast=.28, diff_preload=70,
    brake_total=14300, brake_front=.585, asphalt_mu=1.55, curb_mu=1.14, load_sensitivity=.11, reference_load=3400, front_lat_grip=1.04, rear_lat_grip=1.07, rear_long_grip=1.13, axle_peak_slip=[.106, .104], axle_slide=[.91, .91], peak_slip_ratio=.108, front_relaxation=.20, rear_relaxation=.22,
    steering_lock_deg=30, aero_body_area=1.03, aero_front_area=1.36, aero_rear_area=1.92, aero_side_area=1.5)

EMBLEMS = [("BADGE_DECAL", (0, .475, -2.36), (0, .6, -.8), .058, 0), ("SCRIPT_DECAL", (0, .60, 2.28), (0, .05, 1), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.070, -.385, .90), lid=(.62, -1.86, .50), lid2=(.77, -1.27, .52), nose=(.440, -2.42, .58), nose_way=(0, .3, -.95), mouth=(.210, -2.40, .24), bumper=(.83, .345, -2.14, .16), arch=(.90, .80, -1.30, .24), behind=(.95, .70, -.92, .15), behind2=(.95, .655, -.70, .16),
    number=(.47, -.50, .30), door=(.40, -.02, .54), top=(.815, -.35, .52), low=(.268, -.12, .54), skirt=(.155, 0, .46), window=(1.005, .40, .15, -10), roof=(1.15, .28, .36), rail=(.585, 1.105, .02, .40), flank=(.56, .74, .17), flank2=(.68, .90, .15), haunch=(.93, .86, 1.36, .44), corner=(.47, 1.86, .22),
    glass=(1.05, .75, .60), deck=(.80, 1.95, .60), tail=(.668, 2.28, .46), plate=(.575, 2.27, .001), wing=(1.19, 1.87, .66), flap=(1.25, 2.01, .56), endplate=(.99, 1.19, 1.89, .28), mirror=(1.04, .915, -.76, .12)))
SPONSORS = [q for q in SPONSORS if q[0] != "bumper-rear"] + [
    ("light-pod", "front lip below the openings", "8:1", [((0, .148, -2.4), (0, 0, -1), .28, 0)]),
    ("bumper-rear", "rear bumper beside the exhaust, both sides", "4:1", [((.72, .335, 2.2), (.2, 0, 1), .16, 0)], "both"),
]
