"""Harlan LM6: mid-engined supercar with a drop-shaped cabin, flying buttresses and a twin-turbo V6. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, mirror_unit, pipe, side_plate, wing, wiper

NAME, KEY, SOUND = "Harlan LM6", "harlan-lm6", "v6turbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 14.8
FZ, RZ = -1.355, 1.355
FR, RR = .340, .3515
FT, RT = .845, .825
FW, RW = .245, .325
WHEELS = ((FZ, FR, .368, 1.04), (RZ, RR, .376, 1.04))

SCREEN = outline([(-.4, .722), (.35, .730), (.60, .752), (.672, .778), (.668, .802), (.605, .915), (.552, .992), (.505, 1.018), (.30, 1.036), (-.4, 1.040)], r=.02)
WINDOW = outline([(-.585, .775), (-.42, .920), (-.29, 1.000), (-.12, 1.012), (.05, .996), (.260, .905), (.250, .885), (.10, .796), (-.10, .782)], r=.02)
PILLARS = []
SCREEN_BACK, SCREEN_LOW = .05, .66
REAR = outline([(-.4, .60), (.30, .62), (.285, .90), (.235, 1.30), (.18, 1.36), (-.4, 1.38)], r=.03)


def buttress(p):
    """Thin bridge from the roof to the rear wing; air flows under it."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    top = 1.006 - .390 * (x - .46) - .060 * (z - .10)
    return smax(BRIDGE(x, z), np.abs(y - top + .022) * .92 - .022, .022)


BRIDGE = outline([(.36, .02), (.50, .03), (.70, .42), (.845, .70), (.92, .92), (.92, 1.40), (.78, 1.60), (.665, 1.42), (.52, 1.05), (.36, .84)], r=.05)


def shape():
    z = [-2.55, -2.27, -1.95, -1.65, -1.355, -1.0, -.60, -.10, .40, .85, 1.355, 1.80, 2.10, 2.45]
    lower = lines_body(
        z, (0, .09),
        ([.62, .68, .74, .78, .80, .80, .80, .80, .80, .80, .78, .76, .72, .68], [.09, .09, .09, .09, .09, .09, .09, .09, .09, .10, .12, .16, .22, .26]),
        ([.82, .885, .935, .962, .972, .965, .950, .945, .950, .965, .975, .965, .94, .90], [.13, .13, .13, .13, .13, .13, .13, .13, .13, .14, .16, .20, .26, .30]),
        ([.84, .905, .952, .975, .985, .975, .955, .935, .940, .985, 1.000, .990, .965, .92], [.24, .26, .31, .37, .42, .41, .36, .34, .36, .42, .46, .48, .49, .49]),
        ([.82, .885, .938, .965, .975, .960, .920, .850, .790, .965, .985, .980, .955, .91], [.34, .385, .475, .575, .655, .65, .60, .56, .58, .70, .71, .70, .69, .68]),
        ([.76, .815, .850, .865, .870, .860, .820, .770, .740, .885, .910, .910, .89, .85], [.385, .435, .565, .675, .742, .748, .735, .725, .745, .825, .840, .825, .80, .775]),
        ([.58, .61, .63, .64, .65, .67, .69, .68, .680, .75, .77, .78, .77, .74], [.398, .455, .590, .695, .752, .760, .750, .745, .755, .830, .850, .835, .81, .785]),
        ([.36, .38, .40, .42, .43, .46, .54, .56, .57, .60, .60, .60, .58, .56], [.405, .460, .575, .655, .700, .738, .75, .74, .70, .64, .645, .70, .755, .765]),
        (0, [.408, .463, .565, .635, .685, .735, .75, .74, .70, .63, .635, .69, .755, .77]))
    front = nose_face([(.09, -2.20), (.14, -2.225), (.18, -2.225), (.34, -2.195), (.375, -2.235), (.42, -2.245), (.46, -2.18), (.60, -2.01)], .32, 3.0, .92)
    rear = tail_face([(.10, 1.86), (.24, 1.98), (.34, 2.08), (.46, 2.15), (.60, 2.13), (.74, 2.16), (.78, 2.225), (.82, 2.22), (.95, 2.05)], .20, 3.0, .92)
    cabin = cabin_body([
        (-1.50, .60, .55, .01, .66, .60), (-1.22, .742, .60, .015, .69, .70), (-.95, .856, .60, .025, .70, .735), (-.60, .984, .565, .045, .70, .745), (-.25, 1.070, .525, .055, .70, .75), (.05, 1.089, .495, .055, .69, .75),
        (.40, 1.076, .455, .055, .65, .75), (.80, 1.030, .39, .05, .56, .73), (1.20, .975, .32, .045, .46, .70), (1.60, .905, .26, .04, .37, .69), (1.88, .845, .22, .03, .31, .70), (2.04, .760, .20, .02, .27, .66), (2.10, .52, .18, .01, .22, .505)],
        front=(-.10, .9, .80), rear=(3.0, .8, 0), rail=.30, crown=2.6, fair=.04)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .74) / .08, 0, 1)
    top = lambda p: (p[:, 1] > .40) * 1.0
    # The door is drawn in towards the intake in the rear wing; two ducts in the bonnet deepen forwards.
    door = outline([(-.70, .255), (.10, .365), (.475, .445), (.800, .870), (.55, .90), (-.70, .90)], r=.015)
    duct = outline([(.185, -1.935), (.520, -1.925), (.590, -1.78), (.640, -1.42), (.58, -1.25), (.44, -1.33), (.29, -1.56)], r=.02)
    def ducts(p):
        return -.085 * smooth_step(-duct(np.abs(p[:, 0]), p[:, 2]) / .030) * smooth_step((-p[:, 2] - 1.20) / .70) * (p[:, 1] > .38)
    return whole_body(lower, [(buttress, .035)], front, rear, cabin, WHEELS, lips=(.008, .008), nose_k=.018, tail_k=.020, cabin_k=.030, marks=[
        hollow(door, SIDE, .150, lambda p: smooth_step((p[:, 2] + .70) / 1.10), .030, .70), ducts,
        arch(FZ, FR, .392, .010, .050, flank), arch(RZ, RR, .400, .008, .050, flank),
        crest([(-2.20, .47), (-1.80, .66), (-1.355, .748), (-.90, .762)], SIDE, .006, .05, .05, flank)])


LAMP, LAMP_WAY = (.760, .600, -1.900), (.42, .55, -.72)
LAMP_LINE = [(.180, -.150), (.202, -.118), (.123, -.030), (-.018, .061), (-.143, .109), (-.232, .116), (-.243, .085), (-.189, .016), (-.052, -.074), (.070, -.127)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.42), (1.08, 1.22, 2.36), cell)
    s.houses(WHEELS, .605)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=from_above(.90, .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .36)
    front = lambda v, n: (v[:, 2] < -1.60) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > .2)
    s.inlet("mouth", outline([(-.4, .345), (.500, .345), (.545, .325), (.665, .180), (.660, .150), (-.4, .135)], r=.012), FRONT, front, .090, "MESH", "TRIM_GLOSS")
    # Dark blade under the mouth and the corners, a slot before the wheel.
    s.patch("lip", outline([(-.4, .125), (.665, .140), (.72, .205), (.90, .205), (1.05, .165), (1.05, .04), (-.4, .04)], r=.006), FRONT, front, "CARBON_FIBER")
    s.inlet("slot", outline([(.845, .400), (.872, .405), (.905, .215), (.880, .212)], r=.004), FRONT, front, .050, "BLACK", "BODYPAINT")
    up = from_above(.35, .25)
    s.inlet("vent", outline([(.195, -1.930), (.510, -1.918), (.555, -1.840), (.500, -1.862), (.215, -1.872)], r=.006), TOP, lambda v, n: up(v, n) | ((v[:, 1] > .4) & (n[:, 2] < 0)), .035, "BLACK", "BODYPAINT")
    s.lines([(outline([(-.4, -1.950), (.165, -1.935)], open_end=True), TOP, up), (outline([(.440, -1.25), (.440, -1.02)], open_end=True), TOP, up), (outline([(.560, -1.90), (.62, -1.85)], open_end=True), TOP, up)])
    door = outline([(-.760, .200), (-.800, .45), (-.770, .66), (-.62, .765), (-.36, 1.30), (.105, 1.30), (.300, .90), (.345, .66), (.290, .40), (.240, .200)], r=.04)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.03))
    s.inlet("intake", outline([(.770, .478), (.925, .500), (.905, .785), (.770, .785)], r=.015), FRONT, lambda v, n: (n[:, 2] < -.30) & (v[:, 2] > .38) & (v[:, 2] < .95), .050, "MESH", "BODYPAINT")
    # Dark sill that steps up before the rear wheel.
    s.patch("sill", outline([(-1.05, .205), (-.86, .215), (-.80, .250), (.480, .262), (.560, .205), (1.05, .215), (1.05, .04), (-1.05, .04)], r=.008), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.patch("marker", outline([(-1.775, .555), (-1.752, .560), (-1.735, .400), (-1.757, .398)], r=.003), SIDE, side, "LIGHT_AMBER")
    s.patch("marker_back", outline([(1.805, .60), (1.840, .60), (1.840, .46), (1.812, .46)], r=.004), SIDE, side, "TAILLIGHT")
    s.lines([(outline([(1.66, .10), (1.72, .40), (1.74, .60), (2.0, .73)], open_end=True, r=.03), SIDE, side)])
    # Tail: dark mesh between the lamps, tunnels of the diffuser.
    s.inlet("panel", outline([(-.4, .735), (.55, .735), (.60, .72), (.60, .600), (.54, .560), (-.4, .560)], r=.02), FRONT, behind, .035, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .395), (.42, .395), (.56, .330), (.84, .330), (.98, .290), (.98, .04), (-.4, .04)], r=.012), FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1), "CARBON_FIBER")
    s.inlet("tunnel", outline([(-.4, .345), (.36, .345), (.52, .295), (.60, .15), (-.4, .13)], r=.02), FRONT, behind, .10, "BLACK", "CARBON_FIBER", source="under")
    s.lines([(outline([(-.4, 1.95), (.60, 1.95), (.80, 1.80), (.905, 1.70)], open_end=True, r=.03), TOP, from_above(.60, .4))])
    return s


def lamp_ring(x, y, z, r):
    """Round tail lamp: a lit ring around an open pipe that lets air out."""
    from ..cabin import turned
    from ..fittings import lathe
    turn = rotation(y=10)
    at = (x, y, z)
    out = [placed(turned(lathe([(-.08, r + .012), (.004, r + .012), (.010, r + .005), (.004, r)], "TRIM_GLOSS", 32, axis=2)), at, turn)]
    out.append(placed(turned(lathe([(.002, r), (.012, r * .95), (.012, r * .78), (.002, r * .72)], "TAILLIGHT", 32, axis=2)), at, turn))
    return out + [placed(turned(lathe([(.004, r * .72), (-.03, r * .62), (-.05, r * .2), (-.05, 0)], "BLACK", 32, axis=2)), at, turn)]


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.262), (.46, -2.205), (.68, -2.095), (.84, -1.95), (.935, -1.76)], .098, .014, -1.70))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.94, .014), (.80, .034), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.105, .042), (.035, -.055)], (.095, .046), deep=.030, r=.010)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(a * .93, b * .90) for a, b in LAMP_LINE[5:] + LAMP_LINE[:2]], size=.007, deep=.010))
    # Mirrors on long thin arms.
    half += mirror_unit((1.000, .845, -.555), (.190, .100, .100), (.775, .772, -.66), shell="BODYPAINT", arm="TRIM_GLOSS", toe=8)
    whole += wiper(field, (-.06, -1.17), (.46, -.98))
    # Rear edge that doubles as a wing.
    whole.append(outward(sheet(np.array([[(x, .800, 2.050 - .16 * x * x), (x, .822, 2.150 - .16 * x * x), (x, .846, 2.262 - .20 * x * x), (x, .836, 2.268 - .20 * x * x), (x, .806, 2.170 - .18 * x * x), (x, .800, 2.050 - .16 * x * x)] for x in np.linspace(-.80, .80, 17)]), "BODYPAINT", sharp=40)))
    z = float(on_surface(field, [(.735, .655, 2.8)], (0, 0, -1), 0, 1.4)[0][2])
    half += lamp_ring(.735, .655, z + .030, .098)
    for x in (-.078, .078):
        whole += pipe((x, .500, 2.200), .062, .22)
    whole.append(block((.34, .15, .05), "TRIM_GLOSS", .05, 4, (0, .500, 2.110)))
    whole.append(block((.46, .100, .006), "LABEL_WHITE", .003, 1, (0, .652, 2.150)))
    a, b = tail_floor(1.66, 2.10, .110, .330, .58, (.14, .30, .46))
    half, whole = half + a, whole + b
    whole.append(block((1.30, .180, .03), "TRIM", .004, 1, (0, .230, 1.80)))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .266, FZ, FT, .197), (RR, RW, .266, RZ, RT, .180), "race5twin", dishes=(.030, .070), caliper_material="CALIPER")


EYE = (-.340, .928, .030)
WHEEL_AT, WHEEL_TILT = (-.340, .735, -.450), 24


def cockpit(field):
    z, y = -.333, -.190
    dash = [(-1.00, .925), (-.52, .950), (-.37, .955), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-1.00, .65)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.02, .50), "floor": .125, "floor_x": .70, "belt": .765, "tunnel": (.105, .335), "back": .46, "face": -.34 + z,
        "pillar": [(.690, .790, -.74), (.650, .865, -.58), (.605, .940, -.42), (.560, 1.000, -.27), (.530, 1.030, -.17)], "pedals": (.27, -.94),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .74,
        "cluster": (.930 + y, -.345 + z, .300, .108), "dials": [(-.090, 0, .046, "GAUGE_FACE", "rpm", 8000, 240)], "lcd": (.045, 0, .170, .084), "ring": "TRIM_GLOSS", "cowl_power": 6,
        "screen": (.02, .905 + y, -.318 + z, .190, .110, -8, 6), "vents": [(-.62, .880 + y, -.318 + z, .100, .034), (.62, .880 + y, -.318 + z, .100, .034)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .800 + y, -.350 + z, 5, .030, 18), "knobs": [(-.050, .750 + y, -.398 + z, .014, 25), (.050, .750 + y, -.398 + z, .014, 25)],
        "strip": [(.846 + y, .018, "CARBON_FIBER")], "strip_x": (.14, .58), "strip_z": -.336 + z,
        "console": [(-.74, .420), (-.62, .390), (-.42, .372), (-.14, .368), (.08, .368)], "shifter": (-.440, "selector"), "controls": [(-.300, -.03, "button"), (-.300, .03, "red")], "console_trim": "CARBON_FIBER",
        "hip": (-.340, .255, .005), "racing_seats": True, "seat_back": "CARBON_FIBER", "cloth": "SEAT_ACCENT", "cloth_edge": "ALCANTARA", "door": (-.74, .14), "pillar_z": .22, "visor": (1.045, -.170, 10), "mirror": ((0, 1.005, -.300), (.20, .050), (6, -14), (0, .04, -.02)),
        "wheel": "flat", "wheel_radius": .172, "grip": "ALCANTARA", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "245/35 R20  325/30 R20"), "gauge": textures.dial(8000, 1000, 250, 7000, "1/min x1000", digits=1000, name="LM6", face=(8, 9, 12)), "badge": textures.badge("HARLAN", "H", (14, 34, 84), (214, 216, 220), shape="round"), "script": textures.script("LM6", (205, 206, 210), (256, 64))}
LOOK = {"BODYPAINT": ((.012, .060, .330), .25, .16), "RIM": ((.30, .22, .11), .85, .30), "LOCK": ((.10, .10, .10), .8, .35), "CALIPER": ((.62, .20, .01), .1, .35), "BELT": ((.05, .05, .052), 0, .75), "STITCH": ((.10, .25, .62), 0, .8), "SEAT_ACCENT": ((.30, .29, .27), 0, .9), "SATIN_TRIM": ((.30, .30, .31), .9, .3)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.02, rear_wheel_inertia=1.40, mass=1525, front_share=.435, cg_height=.410,
    body_inertia=[1900, 2060, 480], collision_size=[1.96, .50, 4.44], spring=[82000, 82000, 98000, 98000], damper=[6200, 6200, 7000, 7000], arb=[34000, 27000], static_camber=[-1.8, -1.6], camber_gain=[-20, -20], roll_center=[.03, .06], torsional_stiffness=42000, unsprung_mass=[34, 40],
    gears=[3.10, 2.02, 1.46, 1.13, .92, .77, .64], final_drive=3.67, efficiency=.92, upshift_time=.06, downshift_time=.07, engine_inertia=.11, idle_rpm=900, redline_rpm=7000, rpm_points=[900, 2000, 3000, 3500, 4500, 5900, 6250, 7000, 7200], torque_points=[280, 420, 590, 670, 700, 746, 737, 610, 480],
    turbos=[{"max_boost": .16, "wastegate": .16, "reference_rpm": 3300, "gamma": 2.6, "lag_up": .990, "lag_down": .980}], clutch_capacity=1200, engine_pumping_nm=44, drive="RWD", diff_power=.42, diff_coast=.30, diff_preload=60,
    brake_total=17200, brake_front=.60, asphalt_mu=1.36, curb_mu=1.05, load_sensitivity=.085, reference_load=3740, front_lat_grip=1.00, rear_lat_grip=1.050, rear_long_grip=1.05, axle_peak_slip=[.118, .114], axle_slide=[.93, .93], peak_slip_ratio=.112, front_relaxation=.22, rear_relaxation=.23,
    steering_lock_deg=34, aero_body_area=.74, aero_front_area=.30, aero_rear_area=.46, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .640, -2.33), (0, .75, -.66), .110, 0), ("BADGE_DECAL", (0, .775, 2.4), (0, .1, 1), .055, 0), ("SCRIPT_DECAL", (.52, .775, 2.4), (0, .1, 1), .10, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.008, -.32, .76), lid=(.56, -2.02, .40), lid2=(.70, -1.52, .36), nose=(.392, -2.4, .001), nose_way=(0, .1, -1), mouth=(.245, -2.4, .30), bumper=(.72, .300, -2.2, .18), arch=(.90, .72, -1.355, .22), behind=(.93, .600, -.905, .001), behind2=(.95, .340, -.88, .11),
    number=(.565, -.45, .19), door=(.580, .00, .40), top=(.720, -.30, .001), low=(.335, -.42, .001), skirt=(.180, -.15, .56), window=(.945, .02, .24, 0), roof=(1.10, .10, .42), rail=(.500, 1.060, .10, .001), flank=(.56, .85, .001), flank2=(.850, .70, .001), haunch=(.90, .835, 1.355, .36), corner=(.42, 1.95, .001),
    glass=(1.05, .86, .30), deck=(.80, 1.85, .001), tail=(.780, 2.05, .001), plate=(.652, 2.4, .38), wing=(.83, 2.15, .70), endplate=(.92, .945, 1.86, .001), mirror=(1.000, .845, -.635, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((1.0, .300, -1.81), (1, 0, -.2), .13, 0)], "both"),
    ("buttress", "bridge between roof and rear wing, both sides", "4:1", [((.66, 1.2, .62), (.4, 1, 0), .24, 90)], "both"),
    ("haunch-side", "rear wing before the wheel, both sides", "4:1", [((1.1, .560, .86), (1, 0, 0), .16, 0)], "both"),
    ("haunch-low", "rear wing above the sill, both sides", "4:1", [((1.1, .330, .80), (1, 0, 0), .30, 0)], "both"),
    ("lid-side", "front wing beside the bonnet duct, both sides", "4:1", [((.72, .9, -1.30), (.1, 1, -.1), .22, 0)], "both"),
    ("tail-low", "tail under the lamps, both sides", "4:1", [((.72, .465, 2.6), (.1, 0, 1), .26, 0)], "both"),
    ("roof-front", "roof over the windscreen", "8:1", [((0, 1.3, -.16), (0, 1, -.1), .46, 0)]),
    ("wing-front", "front wing before the door, both sides", "4:1", [((1.1, .660, -.90), (1, .1, 0), .13, 0)], "both"),
    ("lamp-under", "nose beside the badge, both sides", "4:1", [((.50, .590, -2.26), (.1, .7, -.7), .20, 0)], "both"),
    ("door-sill", "door above the sill, both sides", "4:1", [((1.1, .300, .05), (1, 0, 0), .26, 0)], "both"),
]
