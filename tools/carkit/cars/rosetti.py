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
WHEELS = ((FZ, FR, .380, 1.02), (RZ, RR, .393, 1.03))

SCREEN = outline([(-.4, .820), (.35, .825), (.62, .850), (.705, .885), (.660, .985), (.565, 1.080), (.47, 1.106), (.25, 1.122), (-.4, 1.126)], r=.05)
WINDOW = outline([(-.70, .862), (-.52, .955), (-.30, 1.045), (-.08, 1.088), (.16, 1.086), (.38, 1.045), (.60, .965), (.66, .925), (.55, .900), (.20, .880), (-.25, .862)], r=.018)
PILLARS = [outline([(.255, .7), (.290, .7), (.255, 1.3), (.220, 1.3)])]
SCREEN_BACK, SCREEN_LOW = .1, .78
REAR = outline([(-.4, .56), (.36, .58), (.45, .64), (.44, 1.10), (.38, 1.28), (-.4, 1.34)], r=.05)


def shape():
    lower = lower_body([
        (-2.55, .10, .60, .84, .16, .86, .28, .84, .38, .64, .47, .500),
        (-2.15, .10, .70, .93, .16, .95, .30, .93, .46, .68, .56, .590),
        (-1.75, .10, .76, .96, .16, .975, .34, .945, .56, .66, .650, .665),
        (-1.355, .10, .78, .97, .16, .975, .36, .945, .64, .64, .735, .730),
        (-.95, .10, .80, .92, .16, .905, .36, .895, .62, .70, .785, .785),
        (-.50, .10, .84, .93, .15, .870, .34, .865, .60, .775, .820, .840),
        (.0, .10, .86, .94, .15, .865, .33, .866, .60, .80, .840, .860),
        (.50, .10, .86, .96, .16, .895, .36, .900, .62, .81, .860, .875),
        (.90, .10, .84, .97, .18, .950, .40, .940, .66, .79, .870, .885),
        (1.355, .12, .80, .98, .22, .985, .44, .960, .68, .77, .855, .875),
        (1.80, .18, .76, .96, .30, .970, .48, .945, .66, .75, .805, .830),
        (2.38, .26, .70, .88, .38, .900, .50, .885, .62, .70, .725, .755)], crown=2.4)
    fender = tubes([(.60, .470, -2.20, .130), (.69, .560, -1.80, .180), (.735, .625, -1.38, .208), (.735, .640, -1.00, .190), (.71, .65, -.50, .15)])
    haunch = tubes([(.70, .70, .20, .13), (.740, .690, .75, .195), (.760, .680, 1.28, .232), (.750, .655, 1.75, .208), (.70, .60, 2.12, .165)])
    front = nose_face([(.05, -2.24), (.14, -2.36), (.26, -2.43), (.36, -2.445), (.45, -2.41), (.54, -2.28), (.70, -1.95), (.9, -1.6)], .50, 2.5, .95)
    rear = tail_face([(.10, 2.04), (.25, 2.16), (.40, 2.24), (.55, 2.265), (.70, 2.285), (.79, 2.28), (.95, 2.1)], .22, 2.6, .95)
    cabin = cabin_body([
        (-1.10, .670, .70, .010, .80, .660), (-.86, .810, .70, .020, .80, .75), (-.48, .990, .645, .055, .795, .845), (-.13, 1.118, .575, .072, .785, .870),
        (.12, 1.155, .550, .078, .775, .880), (.40, 1.142, .540, .080, .755, .885), (.80, 1.075, .525, .075, .715, .880), (1.25, .985, .50, .060, .650, .850), (1.70, .890, .43, .04, .56, .79), (2.15, .79, .32, .02, .42, .72)],
        front=(.12, .7, .50), rear=(.55, .8, .26), rail=.15)

    def before(p, d):
        # Hollow behind the front wheel that runs into the door, and the scoop shoulder on the haunch.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        a = smooth_step((z + 1.0) / .25) * (1 - smooth_step((z + .1) / .7))
        d = d + .040 * a * np.exp(-((y - .44 - .10 * (z + .9)) / .12) ** 2) * np.clip((x - .60) / .15, 0, 1)
        return d + .055 * smooth_step((z - .10) / .45) * (1 - smooth_step((z - .60) / .10)) * np.exp(-((y - .765) / .075) ** 2) * np.clip((x - .60) / .15, 0, 1)

    return whole_body(lower, [(fender, .055), (haunch, .075)], front, rear, cabin, WHEELS, lips=(.020, .018), before=before, nose_k=.07, tail_k=.035)


LAMP, LAMP_WAY = (.690, .640, -1.86), (.42, .72, -.55)
LAMP_LINE = [(-.045, -.250), (.015, -.255), (.060, -.150), (.100, .000), (.120, .130), (.085, .200), (.045, .180), (.010, .040), (-.030, -.120)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.65), (1.14, 1.3, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .55))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.015), .40)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # Two wide openings split by a pillar, small ones outside.
    s.patch("lip", outline([(-.4, .165), (.80, .165), (.95, .185), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    s.inlet("mouth_mid", outline([(-.3, .345), (.150, .345), (.135, .205), (-.3, .200)], r=.018), FRONT, front, .08, lip=.012)
    s.inlet("mouth", outline([(.200, .350), (.44, .372), (.560, .365), (.575, .310), (.500, .215), (.185, .205)], r=.022), FRONT, front, .08, lip=.012)
    s.inlet("cheek", outline([(.690, .300), (.830, .300), (.870, .270), (.840, .205), (.680, .205)], r=.018), FRONT, front, .035, "LAMP_DARK", lip=.010)
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.10), (.26, -2.08), (.40, -2.00), (.46, -1.70), (.53, -1.20), (.60, -.93), (-.4, -1.05)], r=.05)
    s.lines([(lid, TOP, up)])
    for k, (z, w) in enumerate(((-1.62, .30), (-1.38, .33))):
        s.inlet("duct%d" % k, outline([(.06, z), (w, z - .045), (w + .03, z + .03), (w, z + .095), (.06, z + .125)], r=.02), TOP, up, .055, "MESH" if k else "BLACK", "CARBON_FIBER", lip=.014, lip_material="CARBON_FIBER")
    for k in range(5):
        z = -1.52 + .075 * k
        s.inlet("gill%d" % k, outline([(.640, z), (.800, z + .020), (.800, z + .050), (.640, z + .030)], r=.006), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.78, .24), (-.84, .50), (-.82, .72), (-.72, .88), (-.45, 1.25), (.22, 1.25), (.265, .92), (.34, .72), (.31, .45), (.22, .24)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.075))
    # Scoop on the shoulder, divided by a blade.
    s.inlet("scoop", outline([(.42, .715), (.44, .815), (.56, .845), (.66, .835), (.655, .76), (.58, .70)], r=.022), SIDE, right_side(.6, -.6), .11, "BLACK", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    s.inlet("low_scoop", outline([(.62, .30), (.80, .30), (.84, .42), (.76, .47), (.66, .43)], r=.02), SIDE, right_side(.6, -.3), .06, "MESH", "CARBON_FIBER", lip=.010)
    s.patch("sill", outline([(-1.0, .04), (-1.0, .185), (.95, .205), (.95, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.965, .24), (-.900, .24), (-.860, .50), (-.900, .62), (-.965, .58)], r=.012), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.72, .64), (-1.90, .52), (-2.00, .40), (-2.06, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.74, .74), (1.88, .52), (1.94, .05)], open_end=True), SIDE, side), (outline([(.70, .90), (.86, .79), (1.02, .73)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .540), (.44, .540), (.52, .515), (.72, .500), (.78, .46), (.74, .385), (.50, .36), (-.4, .36)], r=.03), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.inlet("lamp_well", lambda a, b: np.hypot(a - .665, b - .640) - .088, FRONT, behind, .045, "BLACK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .315), (.55, .315), (.90, .345), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    deck = outline([(-.4, 1.40), (.40, 1.38), (.54, 1.42), (.62, 1.70), (.60, 2.06), (-.4, 2.13)], r=.04)
    s.lines([(deck, TOP, from_above(.6, .3))])
    s.inlet("engine", outline([(-.4, 1.48), (.30, 1.47), (.40, 1.52), (.42, 1.86), (.34, 1.92), (-.4, 1.95)], r=.03), TOP, from_above(.6, .3), .04, "MESH", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.53), (.45, -2.50), (.80, -2.36), (1.00, -2.08), (1.01, -1.82)], .098, .014, -1.60))
    half.append(side_plate([(-2.08, .098), (-1.82, .098), (-1.80, .22), (-1.90, .235), (-2.05, .17)], 1.010, .006, "CARBON_FIBER", .002))
    half.append(canard(field, [(-2.17, .40, .02), (-2.06, .43, .09), (-1.92, .49, .10), (-1.80, .57, .05)]))
    # Extra lamps in the bumper, four lenses each.
    half += lamp_blocks(field, (.765, .252, -2.25), (.35, 0, -1), [(-.035, .018), (.035, .018), (-.035, -.022), (.035, -.022)], (.040, .024), deep=.020)
    whole += slats((-.12, .235, -2.38), (.12, .315, -2.385), 3, .018, "TRIM_GLOSS", 8)
    half += [q for q in slats((.215, .235, -2.36), (.51, .325, -2.375), 3, .018, "TRIM_GLOSS", 8, bow=.10)]
    half.append(floor_plate([(1.005, -.88), (1.012, .72), (.985, .92), (.70, .92), (.70, -.88)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.52, .11), (.90, .11), (.90, .27), (.80, .285), (.66, .17)], 1.000, .007, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.75, .040), (0, .045))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.030, -.115), (.052, -.035), (.072, .045)], (.034, .040), deep=.026, r=.012, turn=-12)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.012, -.225), (.016, -.160), (.012, -.080), (.028, .010), (.050, .095), (.075, .165)], size=.004, deep=.010))
    half += mirror_unit((1.000, .985, -.610), (.200, .110, .075), (.76, .895, -.64), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -1.02), (.05, -.40))
    half += pins(field, [(.38, -1.99), (.53, -1.10), (.48, 1.44), (.54, 2.02)])
    whole.append(tow_hook((-.62, .275, -2.36)))
    from ..solid import tube
    for x, h in ((-.20, .22), (.0, .14)):
        whole.append(tube([(x, 1.135, .42), (x, 1.135 + h, .47)], [.004, .0015], "TRIM", 6, smooth=False))
    # Low roof vent.
    whole.append(block((.26, .030, .16), "CARBON_FIBER", .012, 3, (0, 1.158, .10), rotation(x=3)))
    whole.append(block((.22, .018, .01), "BLACK", .004, 1, (0, 1.160, .022)))
    # Blade across the scoop.
    q = on_surface(field, [(1.2, .775, z) for z in (.42, .54, .66, .78)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.030, -.003), (.030, -.003), (.030, .003), (-.030, .003)], q + [[.006, 0, 0]] * 4, "CARBON_FIBER", up=(0, 1, 0)))
    # Tail: one round lamp a side, twin pipes in the middle, tall fins.
    c = on_surface(field, [(.665, .640, 2.6)], (0, 0, -1), 0, 1.0)[0]
    for r0, r1, m, z in ((.074, .056, "TAILLIGHT", -.004), (.054, .036, "LAMP_DARK", -.010), (.034, 0, "LIGHT_AMBER", -.006)):
        p = lathe([(z - .02, r0), (z, r0 - .002), (z + .002, max(r1, 0))], m, 32, axis=2)
        from ..cabin import turned
        half.append(placed(turned(p), c, rotation(y=10)))
    for x in (-.065, .065):
        whole += pipe((x, .455, 2.285), .056, .16)
    whole.append(block((.30, .15, .05), "CARBON_FIBER", .04, 3, (0, .455, 2.20)))
    a, b = tail_floor(1.60, 2.29, .115, .31, .82, (.12, .28, .44, .62, .81))
    half, whole = half + a, whole + b
    whole += two_part_wing(.93, 1.200, 2.030, .285, .100, 6, 25, sag=-.004)
    half.append(side_plate([(1.98, 1.08), (2.30, 1.07), (2.46, 1.13), (2.46, 1.31), (2.32, 1.315), (2.00, 1.25)], .942, .010, "BODYPAINT", .003))
    neck = smooth_path([(2.00, .775, 0), (2.02, .95, 0), (1.95, 1.12, 0), (1.955, 1.255, 0), (2.03, 1.292, 0), (2.12, 1.262, 0), (2.16, 1.222, 0)], 5)[:, :2]
    from ..field import spline
    wide = spline([(0, .070), (.3, .040), (.6, .028), (1, .022)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + off, (neck - off)[::-1]]), .39, .012, "CARBON_FIBER", .003))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .192), (RR, RW, .248, RZ, RT, .182), "race5twin", dishes=(.035, .070))


EYE = (-.34, 1.000, .180)
WHEEL_AT, WHEEL_TILT = (-.34, .785, -.290), 19


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.02, 1.08), "floor": .16, "floor_x": .74, "belt": .855, "tunnel": (.13, .35), "hip": (-.34, .285, .195), "back": .72, "recline": 28,
        "dash": [(-1.03, .775), (-.70, .825), (-.56, .815), (-.52, .780), (-.54, .72), (-.60, .665), (-.68, .61), (-1.03, .59)], "dash_width": .78, "pod": (.850, -.510, .160, .085),
        "panel": (.02, .650, -.480, .250, .180, -10, 30), "hoop": .56, "roof": 1.072, "rail": .525, "pillar": [(.775, .825, -.82), (.715, .915, -.60), (.655, .99, -.41), (.595, 1.060, -.19), (.565, 1.088, -.04)],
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
    fz=FZ, rz=RZ, screen=(1.070, -.385, .90), lid=(.62, -1.86, .50), lid2=(.77, -1.11, .52), nose=(.420, -2.42, .62), nose_way=(0, .3, -.95), mouth=(.275, -2.40, .18), bumper=(.72, .375, -2.28, .20), arch=(.90, .80, -1.30, .24), behind=(.95, .70, -.92, .15), behind2=(.95, .655, -.70, .16),
    number=(.47, -.50, .30), door=(.40, -.02, .54), top=(.815, -.35, .52), low=(.268, -.12, .54), skirt=(.155, 0, .46), window=(1.005, .40, .15, -10), roof=(1.15, .28, .36), rail=(.585, 1.105, .02, .40), flank=(.56, .74, .17), flank2=(.68, .90, .15), haunch=(.93, .86, 1.36, .44), corner=(.60, 1.98, .24),
    glass=(1.05, .75, .60), deck=(.80, 2.03, .60), tail=(.685, 2.28, .66), plate=(.575, 2.27, .001), wing=(1.21, 2.17, .66), flap=(1.292, 2.338, .60), endplate=(.95, 1.19, 2.22, .36), mirror=(1.0, .985, -.68, .12)))
SPONSORS = [q for q in SPONSORS if q[0] != "bumper-rear"] + [
    ("light-pod", "front lip below the openings", "8:1", [((0, .140, -2.4), (0, 0, -1), .34, 0)]),
    ("bumper-rear", "rear bumper beside the exhaust, both sides", "4:1", [((.72, .335, 2.2), (.2, 0, 1), .16, 0)], "both"),
]
