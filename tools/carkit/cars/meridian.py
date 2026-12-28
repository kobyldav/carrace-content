"""Meridian S65 GT3: mid-engined racer with a twin-turbo V8. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Meridian S65 GT3", "meridian-s65-gt3", "v8turbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12
FZ, RZ = -1.335, 1.335
FR, RR = .340, .355
FT, RT = .845, .825
FW, RW = .300, .330
WHEELS = ((FZ, FR, .378, 1.02), (RZ, RR, .392, 1.03))

SCREEN = outline([(-.4, .815), (.35, .820), (.62, .845), (.700, .880), (.655, .985), (.560, 1.085), (.47, 1.112), (.25, 1.128), (-.4, 1.132)], r=.05)
WINDOW = outline([(-.72, .850), (-.55, .945), (-.32, 1.045), (-.10, 1.092), (.14, 1.092), (.36, 1.050), (.52, .965), (.50, .900), (.30, .870), (-.20, .850)], r=.02)
PILLARS = [outline([(.215, .7), (.245, .7), (.275, 1.3), (.245, 1.3)])]
SCREEN_BACK, SCREEN_LOW = .1, .78
REAR = outline([(-.4, .50), (.34, .52), (.42, .58), (.40, .95), (.33, 1.12), (-.4, 1.16)], r=.04)


def shape():
    lower = lower_body([
        # z, bottom, half width, sill, waist, flank, shoulder, middle
        (-2.50, .10, .62, .86, .16, .88, .30, .86, .42, .66, .50, .515),
        (-2.10, .10, .70, .92, .16, .94, .32, .92, .48, .70, .570, .580),
        (-1.75, .10, .76, .96, .16, .97, .34, .94, .55, .70, .640, .640),
        (-1.335, .10, .78, .96, .16, .97, .36, .94, .62, .68, .720, .705),
        (-.95, .10, .80, .93, .16, .91, .36, .90, .62, .72, .775, .770),
        (-.50, .10, .84, .94, .15, .885, .34, .875, .60, .77, .805, .830),
        (.0, .10, .86, .95, .15, .875, .33, .870, .60, .80, .820, .850),
        (.50, .10, .86, .96, .16, .900, .36, .895, .62, .80, .840, .870),
        (.90, .10, .84, .97, .18, .955, .40, .940, .66, .78, .850, .880),
        (1.335, .12, .80, .97, .22, .985, .44, .960, .68, .76, .835, .870),
        (1.80, .18, .76, .95, .30, .970, .48, .940, .66, .74, .790, .820),
        (2.35, .26, .70, .88, .38, .900, .50, .880, .64, .70, .735, .755)], crown=2.2)
    fender = tubes([(.62, .505, -2.10, .150), (.70, .560, -1.75, .185), (.735, .600, -1.36, .205), (.735, .610, -.98, .190), (.70, .62, -.50, .15)])
    haunch = tubes([(.72, .64, .30, .15), (.745, .655, .80, .200), (.755, .660, 1.28, .228), (.745, .640, 1.75, .205), (.70, .60, 2.12, .165)])
    front = nose_face([(.05, -2.20), (.14, -2.30), (.26, -2.375), (.38, -2.40), (.48, -2.375), (.56, -2.26), (.70, -1.95), (.9, -1.6)], .52, 2.4, .95)
    rear = tail_face([(.10, 2.02), (.25, 2.12), (.40, 2.19), (.55, 2.225), (.68, 2.25), (.78, 2.24), (.95, 2.1)], .20, 2.6, .95)
    cabin = cabin_body([
        (-1.12, .665, .70, .010, .80, .650), (-.88, .800, .70, .020, .80, .74), (-.50, .985, .640, .055, .795, .835), (-.15, 1.125, .570, .072, .785, .860),
        (.12, 1.168, .545, .078, .775, .865), (.38, 1.160, .535, .080, .750, .865), (.72, 1.100, .500, .075, .690, .850), (1.15, .985, .440, .060, .600, .820), (1.60, .880, .36, .04, .50, .77), (2.05, .80, .28, .02, .40, .72)],
        front=(.12, .7, .50), rear=(.45, .8, .30), rail=.2)

    def before(p, d):
        # Deep channel from the door to the side intake.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        k = smooth_step((z + .45) / .85) * (1 - smooth_step((z - .62) / .12))
        middle = .60 + .10 * smooth_step((z + .4) / 1.0)
        return d + .085 * k * np.exp(-((y - middle) / .135) ** 2) * np.clip((x - .60) / .15, 0, 1)

    return whole_body(lower, [(fender, .06), (haunch, .08)], front, rear, cabin, WHEELS, lips=(.020, .018), before=before, nose_k=.08, tail_k=.035)


LAMP, LAMP_WAY = (.700, .575, -2.02), (.42, .55, -.72)
LAMP_LINE = [(-.155, -.035), (-.06, -.075), (.045, -.080), (.125, -.045), (.165, .035), (.150, .105), (.10, .115), (.045, .055), (-.05, .025), (-.14, .005)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.3, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .8) & (n[:, 1] > .2) & (v[:, 0] < .5))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .34)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # Nose: a low mouth that sweeps up into the outer inlets.
    s.patch("mask", outline([(-.4, .365), (.36, .345), (.50, .345), (.66, .455), (.80, .470), (.92, .40), (.96, .05), (-.4, .05)], r=.03), FRONT, front, "TRIM")
    s.inlet("mouth", outline([(-.4, .305), (.34, .290), (.43, .262), (.40, .170), (-.4, .160)], r=.02), FRONT, front, .07, source="mask")
    s.inlet("cheek", outline([(.535, .315), (.665, .420), (.80, .430), (.845, .365), (.83, .19), (.52, .175), (.49, .235)], r=.03), FRONT, front, .07, source="mask")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.02), (.30, -2.00), (.42, -1.93), (.47, -1.70), (.54, -1.20), (.60, -.92), (-.4, -1.04)], r=.04)
    s.lines([(lid, TOP, up)])
    s.patch("lid_dark", outline([(-.4, -1.50), (.34, -1.48), (.40, -1.42), (.49, -1.03), (.45, -.985), (-.4, -1.07)], r=.02), TOP, up, "CARBON_FIBER")
    s.inlet("radiator", outline([(-.4, -1.46), (.30, -1.44), (.345, -1.40), (.38, -1.20), (.34, -1.18), (-.4, -1.215)], r=.015), TOP, up, .06, "BLACK", "CARBON_FIBER", source="lid_dark")
    for k in range(4):
        z = -1.48 + .085 * k
        s.inlet("gill%d" % k, outline([(.625, z), (.790, z + .016), (.790, z + .050), (.625, z + .034)], r=.006), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.80, .24), (-.86, .50), (-.84, .72), (-.74, .87), (-.45, 1.25), (.20, 1.25), (.265, .90), (.33, .70), (.30, .45), (.20, .24)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.08))
    s.patch("channel", outline([(-.42, .585), (-.05, .700), (.33, .790), (.60, .800), (.64, .56), (.45, .48), (.1, .50)], r=.03), SIDE, right_side(.6, -.2), "BODYPAINT_SECOND")
    s.inlet("scoop", outline([(.42, .745), (.585, .775), (.625, .70), (.620, .555), (.52, .525), (.44, .60)], r=.03), SIDE, right_side(.6, -.6), .12, "MESH", "CARBON_FIBER", source="channel")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .185), (.95, .205), (.95, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.965, .24), (-.905, .24), (-.880, .52), (-.925, .60), (-.975, .58)], r=.012), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .60), (-1.86, .50), (-1.95, .40), (-2.02, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.72, .72), (1.86, .52), (1.92, .05)], open_end=True), SIDE, side), (outline([(.72, .86), (.80, .72), (.93, .60)], open_end=True), SIDE, side)])
    # Tail: open mesh with slim light arcs, high exhausts.
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .665), (.46, .665), (.70, .690), (.80, .655), (.82, .52), (.74, .43), (.50, .40), (-.4, .40)], r=.035), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .335), (.55, .335), (.90, .375), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "TRIM")
    deck = outline([(-.4, 1.27), (.36, 1.26), (.52, 1.30), (.60, 1.60), (.58, 2.02), (-.4, 2.08)], r=.04)
    s.lines([(deck, TOP, from_above(.6, .3))])
    for k in range(5):
        z = 1.33 + .105 * k
        s.inlet("deck%d" % k, outline([(.10, z), (.44, z - .01), (.45, z + .048), (.10, z + .058)], r=.012), TOP, from_above(.6, .3), .035, "BLACK", "TRIM_GLOSS")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.50), (.45, -2.46), (.80, -2.30), (.99, -2.02), (1.00, -1.80)], .098, .014, -1.60))
    half.append(side_plate([(-2.02, .098), (-1.80, .098), (-1.78, .20), (-1.98, .16)], 1.000, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.13, .33, .02), (-2.02, .36, .10), (-1.88, .42, .115), (-1.78, .49, .06)]), canard(field, [(-2.10, .475, .015), (-2.00, .50, .07), (-1.89, .545, .085), (-1.80, .60, .04)])]
    whole += slats((-.40, .19, -2.335), (.40, .275, -2.345), 3, .02, "TRIM_GLOSS", 10, bow=.10)
    # Front wheel wake: louvred plate behind the wheel.
    half.append(floor_plate([(1.00, -.86), (1.005, .70), (.98, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.58, .11), (.88, .11), (.88, .30), (.80, .30)], .992, .007, "CARBON_FIBER", .002))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.045, -.028), (.020, -.032), (.080, -.006)], (.036, .034), deep=.030, r=.015)
    half += [lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE[::1]), light_strip(field, LAMP, LAMP_WAY, [(-.13, -.022), (-.05, -.058), (.04, -.064), (.112, -.036), (.146, .03), (.134, .09)], size=.005)]
    half += mirror_unit((.985, .965, -.640), (.190, .105, .070), (.76, .885, -.66), shell="CARBON_FIBER", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -1.03), (.05, -.42))
    half += pins(field, [(.40, -1.93), (.52, -1.12), (.50, 1.36), (.50, 1.96)])
    whole.append(tow_hook((.30, .335, -2.41)))
    # Roof scoop and aerials.
    from ..field import mesh, smin as join, box, ellipsoid, moved
    from ..part import part
    pod = moved(ellipsoid((.150, .085, .46)), (0, 1.165, .42))
    v, f = mesh(lambda p: np.maximum(np.maximum(pod(p), field(p) - .20), .20 - p[:, 2]), (-.18, 1.08, .19), (.18, 1.28, .92), .009)
    whole.append(part(v, f, "CARBON_FIBER"))
    whole.append(block((.20, .045, .006), "BLACK", .010, 2, (0, 1.203, .196)))
    from ..solid import tube
    for x, h in ((-.16, .20), (.14, .12)):
        whole.append(tube([(x, 1.150, .30), (x, 1.150 + h, .34)], [.004, .0015], "TRIM", 6, smooth=False))
    # Tail: light arcs, exhausts, diffuser, bumper beam.
    arc = [(.50, .640), (.66, .662), (.765, .630), (.785, .540), (.715, .465)]
    q = on_surface(field, [(x, y, 2.6) for x, y in arc], (0, 0, -1), 0, 1.4) - [0, 0, .012]
    half.append(sweep([(-.007, -.010), (.007, -.010), (.007, .010), (-.007, .010)], smooth_path(q, 5), "TAILLIGHT", up=(0, 0, 1)))
    half.append(sweep([(-.012, -.016), (.012, -.016), (.012, -.006), (-.012, -.006)], smooth_path(q, 5), "TRIM_GLOSS", up=(0, 0, 1)))
    for x in (.115, .115 + .118):
        half += pipe((x, .565, 2.235), .048, .16)
    half.append(block((.27, .125, .05), "CARBON_FIBER", .03, 3, (.172, .565, 2.17)))
    whole += slats((-.72, .43, 2.17), (.72, .63, 2.19), 3, .02, "TRIM_GLOSS", -10, bow=-.12)
    a, b = tail_floor(1.62, 2.24, .115, .33, .80, (.10, .26, .42, .60, .79))
    half, whole = half + a, whole + b
    # Wing on two carbon pillars.
    whole += two_part_wing(.94, 1.205, 1.985, .290, .105, 5, 24)
    half.append(side_plate([(1.93, 1.10), (2.26, 1.09), (2.42, 1.15), (2.42, 1.31), (2.28, 1.31), (1.95, 1.255)], .952, .010, "CARBON_FIBER", .003))
    half.append(side_plate([(1.80, .770), (2.06, .760), (2.15, 1.00), (2.20, 1.200), (2.06, 1.215), (1.98, 1.00)], .42, .012, "CARBON_FIBER", .003))
    half.append(block((.05, .02, .16), "STEEL", .004, 1, (.415, 1.206, 2.12)))
    # Jack points and fuel filler.
    half += [placed(c_, (.80, .845, .92), rotation(x=-90, z=0)) for c_ in ()]
    return half, whole


def wheels():
    return wheel_set((FR, FW, .245, FZ, FT, .190), (RR, RW, .245, RZ, RT, .180), "race10", dishes=(.035, .070))


EYE = (-.335, 1.000, .150)
WHEEL_AT, WHEEL_TILT = (-.335, .775, -.320), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.05, .95), "floor": .16, "floor_x": .74, "belt": .845, "tunnel": (.12, .36), "hip": (-.335, .285, .165), "back": .66, "recline": 28,
        "dash": [(-1.05, .765), (-.72, .815), (-.60, .812), (-.565, .785), (-.575, .70), (-.62, .665), (-.70, .60), (-1.05, .58)], "dash_width": .78, "pod": (.835, -.545, .150, .080),
        "panel": (.03, .640, -.530, .230, .200, -8, 24), "hoop": .52, "roof": 1.080, "rail": .52, "pillar": [(.775, .815, -.84), (.715, .905, -.62), (.650, .99, -.42), (.590, 1.065, -.20), (.560, 1.095, -.05)],
        "pedals": (.29, -.92), "mirror": ((0, 1.035, -.235), (.23, .055), (6, -14)), "cage": "CAGE", "accent": "STRIPE"})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (240, 200, 30)), "drilled": False, "badge": textures.badge("MERIDIAN", "M", (235, 95, 10), (225, 226, 230), shape="round"), "script": textures.script("MERIDIAN S65", (235, 235, 238))}
LOOK = {"BODYPAINT": ((.83, .20, .015), .12, .20), "BODYPAINT_SECOND": ((.012, .012, .013), 0, .22), "RIM": ((.022, .022, .024), .7, .35), "LOCK": ((.10, .22, .60), .7, .3), "CAGE": ((.025, .025, .027), .2, .4), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.80, .20, .015), 0, .6), "BELT": ((.75, .16, .01), 0, .75), "STITCH": ((.80, .20, .015), 0, .8), "CALIPER": ((.03, .03, .032), .3, .4)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.25, rear_wheel_inertia=1.5, mass=1320, front_share=.425, cg_height=.415,
    body_inertia=[1640, 1760, 480], collision_size=[1.95, .55, 4.6], spring=[148000, 148000, 140000, 140000], damper=[8400, 8400, 8600, 8600], arb=[62000, 34000], static_camber=[-3.4, -2.4], camber_gain=[-18, -14], roll_center=[.03, .055], torsional_stiffness=42000, unsprung_mass=[31, 35],
    gears=[2.92, 2.12, 1.67, 1.37, 1.16, .99], final_drive=3.70, efficiency=.93, upshift_time=.05, downshift_time=.06, engine_inertia=.12, idle_rpm=1300, redline_rpm=7800, rpm_points=[1200, 2500, 3500, 4500, 5500, 6500, 7200, 7800, 8200], torque_points=[250, 400, 505, 530, 520, 475, 430, 375, 300],
    turbos=[{"max_boost": .35, "wastegate": .35, "reference_rpm": 3200, "gamma": 2.0, "lag_up": .985, "lag_down": .98}], clutch_capacity=950, engine_pumping_nm=44, drive="RWD", diff_power=.40, diff_coast=.34, diff_preload=90,
    brake_total=14200, brake_front=.60, asphalt_mu=1.56, curb_mu=1.12, load_sensitivity=.115, reference_load=3400, front_lat_grip=1.02, rear_lat_grip=1.07, rear_long_grip=1.12, axle_peak_slip=[.104, .100], axle_slide=[.90, .905], peak_slip_ratio=.105, front_relaxation=.22, rear_relaxation=.23,
    steering_lock_deg=30, aero_body_area=1.06, aero_front_area=1.42, aero_rear_area=2.02, aero_side_area=1.5)

EMBLEMS = [("BADGE_DECAL", (0, .52, -2.29), (0, .7, -.7), .060, 0), ("SCRIPT_DECAL", (.57, .728, 2.24), (.1, .1, 1), .20, 0)]
SPONSORS = [
    ("windscreen", "sun strip across the top of the windscreen", "8:1", [((0, 1.075, -.40), (0, .55, -.85), .90, 0)]),
    ("lid", "front lid, large field", "4:1", [((0, .66, -1.70), (0, 1, -.2), .60, 0)]),
    ("nose", "nose above the mouth", "8:1", [((0, .43, -2.36), (0, .3, -.95), .60, 0)]),
    ("mouth", "small plate in the mouth", "4:1", [((0, .23, -2.35), (0, 0, -1), .20, 0)]),
    ("lamp-inside", "between lid and lamp, both sides", "1:1", [((.50, .60, -1.96), (.1, .8, -.6), .11, 0)], "both"),
    ("arch-front", "front wing ahead of the wheel, both sides", "4:1", [((.93, .665, -1.70), (.9, .4, -.2), .16, 0)], "both"),
    ("bumper-low", "bumper corner, below, both sides", "4:1", [((.80, .135, -2.22), (.5, 0, -.9), .16, 0)], "both"),
    ("wing-front", "front wing above the wheel, both sides", "4:1", [((.90, .76, -1.30), (.70, .70, 0), .26, 0)], "both"),
    ("wing-back", "behind the front wheel, both sides", "1:1", [((.93, .67, -.90), (1, .3, 0), .13, 0)], "both"),
    ("door-number", "door, start number field, both sides", "1:1", [((.90, .46, -.55), (1, 0, 0), .30, 0)], "both"),
    ("door-large", "door, large field, both sides", "4:1", [((.90, .37, -.05), (1, 0, 0), .56, 0)], "both"),
    ("door-top", "door, below the window, both sides", "8:1", [((.88, .800, -.35), (1, .4, 0), .50, 0)], "both"),
    ("door-low", "door, lower edge, both sides", "8:1", [((.92, .245, -.12), (1, 0, 0), .52, 0)], "both"),
    ("skirt", "side skirt, both sides", "8:1", [((.95, .155, .0), (1, 0, 0), .46, 0)], "both"),
    ("channel", "dark channel before the intake, both sides", "4:1", [((.85, .63, .20), (1, 0, 0), .26, 14)], "both"),
    ("intake", "below the side intake, both sides", "1:1", [((.95, .40, .70), (1, 0, 0), .17, 0)], "both"),
    ("window", "rear side window, both sides", "4:1", [((.70, .99, .36), (1, .4, .1), .14, -14)], "both"),
    ("roof", "roof, front part", "4:1", [((0, 1.16, .05), (0, 1, 0), .40, 0)]),
    ("roof-side", "above the side window, both sides", "8:1", [((.585, 1.115, .02), (.8, .7, 0), .40, 0)], "both"),
    ("scoop", "sides of the roof scoop, both sides", "4:1", [((.13, 1.20, .42), (.9, .5, 0), .16, 0)], "both"),
    ("haunch-top", "rear wing above the wheel, both sides", "4:1", [((.93, .84, 1.30), (.75, .65, 0), .44, 0)], "both"),
    ("haunch-back", "rear wing behind the wheel, both sides", "4:1", [((.95, .60, 1.93), (1, .1, .2), .26, 0)], "both"),
    ("shoulder", "engine deck, outside, both sides", "4:1", [((.66, .86, 1.55), (.2, 1, 0), .15, 0)], "both"),
    ("deck", "engine deck, rear edge", "8:1", [((0, .82, 2.05), (0, .97, .2), .56, 0)]),
    ("tail", "tail above the mesh", "8:1", [((0, .73, 2.25), (0, .1, 1), .62, 0)]),
    ("bumper-rear", "rear bumper below the mesh", "8:1", [((0, .368, 2.20), (0, -.1, 1), .40, 0)]),
    ("wing-main", "rear wing, upper side", "4:1", [((0, 1.21, 2.13), (0, 1, -.1), .70, 0)]),
    ("wing-flap", "rear wing flap, seen from behind", "8:1", [((0, 1.291, 2.300), (0, -.86, .5), .60, 0)]),
    ("endplate", "end plates of the rear wing, both sides", "4:1", [((.96, 1.20, 2.19), (1, 0, 0), .36, 0)], "both"),
    ("mirror", "door mirrors, both sides", "4:1", [((.985, .965, -.70), (0, .1, -1), .11, 0)], "both"),
]
