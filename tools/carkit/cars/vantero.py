"""Vantero V10 GT3: a wedge full of hexagons with a high-revving V10. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Vantero V10 GT3", "vantero-v10-gt3", "v10race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12
FZ, RZ = -1.320, 1.325
FR, RR = .345, .355
FT, RT = .850, .835
FW, RW = .305, .330
WHEELS = ((FZ, FR, .380, 1.02), (RZ, RR, .393, 1.03))

SCREEN = outline([(-.4, .800), (.35, .806), (.63, .832), (.715, .870), (.660, .985), (.555, 1.085), (.45, 1.108), (.25, 1.120), (-.4, 1.124)], r=.035)
WINDOW = outline([(-.78, .845), (-.52, .975), (-.25, 1.070), (-.05, 1.098), (.18, 1.090), (.40, 1.035), (.62, .955), (.42, .895), (.05, .862), (-.35, .845)], r=.008)
PILLARS = [outline([(.150, .7), (.180, .7), (.245, 1.3), (.215, 1.3)])]
SCREEN_BACK, SCREEN_LOW = .1, .76
REAR = None


def shape():
    lower = lower_body([
        (-2.50, .10, .62, .88, .16, .89, .27, .87, .37, .72, .435, .450),
        (-2.10, .10, .70, .94, .16, .955, .30, .94, .46, .76, .555, .555),
        (-1.75, .10, .76, .97, .16, .975, .34, .955, .60, .77, .700, .655),
        (-1.32, .10, .78, .97, .16, .980, .36, .960, .70, .78, .808, .725),
        (-.90, .10, .80, .93, .16, .915, .34, .915, .66, .78, .822, .780),
        (-.50, .10, .84, .94, .15, .880, .31, .890, .62, .79, .822, .832),
        (.0, .10, .86, .95, .15, .875, .30, .895, .60, .80, .835, .850),
        (.50, .10, .86, .96, .16, .900, .33, .925, .63, .82, .870, .875),
        (.90, .10, .84, .97, .18, .950, .38, .955, .67, .83, .885, .890),
        (1.325, .12, .80, .98, .22, .985, .44, .970, .70, .83, .875, .885),
        (1.80, .18, .76, .97, .30, .975, .48, .955, .68, .81, .830, .850),
        (2.40, .26, .72, .90, .38, .915, .50, .900, .64, .77, .750, .775)], crown=2.6, edge=.75)
    front = nose_face([(.05, -2.20), (.14, -2.31), (.25, -2.385), (.33, -2.40), (.41, -2.37), (.50, -2.22), (.64, -1.90), (.9, -1.4)], .46, 2.3, .95)
    rear = tail_face([(.10, 2.00), (.25, 2.10), (.42, 2.17), (.58, 2.22), (.70, 2.25), (.80, 2.27), (.95, 2.1)], .16, 2.2, .95)
    cabin = cabin_body([
        (-1.22, .630, .72, .008, .82, .620), (-.95, .775, .71, .018, .815, .72), (-.52, .985, .645, .050, .80, .825), (-.15, 1.118, .570, .066, .79, .850),
        (.10, 1.158, .540, .072, .785, .860), (.38, 1.150, .530, .074, .785, .885), (.80, 1.085, .515, .068, .770, .890), (1.25, 1.000, .480, .050, .70, .870), (1.70, .915, .42, .03, .58, .82), (2.15, .83, .34, .02, .46, .76)],
        front=(.10, .75, .52), rear=(.60, .8, .18), rail=.6)

    def before(p, d):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        # Straight folds: a rising wedge line on the flank and a folded intake.
        line = .40 + .16 * (z + .9)
        k = smooth_step((z + .85) / .2) * (1 - smooth_step((z - .70) / .2)) * np.clip((x - .55) / .12, 0, 1)
        fold = np.clip(1 - np.abs(y - line) / .13, 0, 1)
        d = d + .042 * k * fold
        # Pointed wheel arches with flat tops.
        for c, r, h in ((FZ, .345, .018), (RZ, .355, .022)):
            hexagon = np.maximum(np.abs(z - c) * .92, np.maximum((y - r) * 1.0, np.abs(z - c) * .58 + (y - r) * .80))
            d = d - h * smooth_step((.52 - hexagon) / .05) * np.clip((x - .66) / .14, 0, 1)
        return d

    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(0, 0), before=before, nose_k=.035, tail_k=.02, cabin_k=.03)


LAMP, LAMP_WAY = (.660, .560, -1.985), (.32, .66, -.68)
LAMP_LINE = [(-.190, -.045), (-.02, -.085), (.170, -.030), (.215, .060), (.150, .085), (.010, .025), (-.150, -.010)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.16, 1.3, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.006), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # Wide dark band of hexagons with a Y between the openings.
    s.patch("band", outline([(-.4, .372), (.30, .372), (.50, .395), (.86, .425), (.93, .34), (.97, .05), (-.4, .05)], r=.008), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth_mid", outline([(-.3, .335), (.215, .335), (.290, .255), (.235, .175), (-.3, .170)], r=.006), FRONT, front, .06, source="band")
    s.inlet("mouth", outline([(.380, .355), (.800, .392), (.855, .325), (.830, .190), (.400, .175), (.335, .255)], r=.006), FRONT, front, .07, source="band")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.10), (.20, -2.06), (.33, -1.78), (.50, -1.36), (.63, -1.02), (.60, -.98), (-.4, -1.10)], r=.012)
    s.lines([(lid, TOP, up)])
    s.inlet("lid_vent", outline([(.13, -1.60), (.26, -1.68), (.43, -1.30), (.41, -1.16), (.17, -1.24)], r=.010), TOP, up, .06, "BLACK", "CARBON_FIBER", lip=.014, lip_material="CARBON_FIBER")
    for k in range(4):
        z = -1.46 + .095 * k
        s.inlet("gill%d" % k, outline([(.660, z), (.820, z + .030), (.835, z + .062), (.655, z + .040)], r=.004), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.80, .24), (-.88, .50), (-.88, .72), (-.80, .87), (-.45, 1.3), (.10, 1.3), (.170, .90), (.30, .70), (.27, .45), (.16, .24)], r=.02)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.085))
    s.inlet("scoop", outline([(.40, .640), (.62, .755), (.745, .740), (.760, .52), (.66, .40), (.48, .435)], r=.010), SIDE, right_side(.6, -.6), .12, "MESH", "CARBON_FIBER", lip=.016, lip_material="CARBON_FIBER")
    s.inlet("high_scoop", outline([(.50, .915), (.66, .955), (.86, .940), (.80, .885), (.60, .880)], r=.006), SIDE, lambda v, n: (v[:, 0] > .6) & (n[:, 0] > .05), .06, "BLACK", "CARBON_FIBER")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .185), (.95, .215), (.95, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.955, .24), (-.890, .24), (-.850, .50), (-.900, .64), (-.955, .58)], r=.008), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .62), (-1.84, .48), (-1.98, .38), (-2.04, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.72, .74), (1.84, .52), (1.92, .05)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .690), (.52, .690), (.86, .715), (.88, .640), (.70, .560), (.60, .42), (-.4, .40)], r=.010), FRONT, behind, .05, "MESH", "TRIM_GLOSS", lip=.014, lip_material="TRIM_GLOSS")
    s.patch("under", outline([(-.4, .330), (.60, .330), (.92, .400), (1.0, .05), (-.4, .05)], r=.008), FRONT, behind, "CARBON_FIBER")
    # Engine cover: louvres down the back.
    cover = outline([(-.4, .62), (.42, .60), (.50, .66), (.50, 1.60), (.44, 1.98), (-.4, 2.02)], r=.015)
    s.patch("cover", cover, TOP, from_above(.6, .3), "BODYPAINT_SECOND")
    for k in range(6):
        z = .74 + .185 * k
        w = .40 - .012 * k
        s.inlet("slat%d" % k, outline([(-.3, z), (w * .55, z), (w, z - .045), (w, z + .055), (w * .55, z + .100), (-.3, z + .100)], r=.008), TOP, from_above(.6, .3), .045, "BLACK", "TRIM_GLOSS", source="cover")
    s.lines([(outline([(.56, .80), (.60, 1.40), (.62, 2.10)], open_end=True), TOP, from_above(.6, .5))])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.49), (.50, -2.47), (.84, -2.33), (1.00, -2.06), (1.01, -1.80)], .098, .014, -1.58))
    half.append(side_plate([(-2.06, .098), (-1.80, .098), (-1.77, .24), (-1.88, .24), (-2.04, .16)], 1.010, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.10, .32, .02), (-1.98, .35, .10), (-1.86, .41, .11), (-1.76, .48, .05)])]
    whole += slats((-.22, .205, -2.33), (.22, .305, -2.335), 4, .016, "TRIM", 8)
    half += slats((.375, .215, -2.28), (.80, .335, -2.31), 4, .016, "TRIM", 8, bow=.16)
    half.append(floor_plate([(1.005, -.86), (1.012, .70), (.985, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.50, .11), (.88, .11), (.88, .33), (.80, .33)], 1.000, .007, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .016), (.72, .034), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.055, -.032), (.005, -.036), (.065, -.022), (.125, .012)], (.036, .026), deep=.022, r=.005)
    half += [light_strip(field, LAMP, LAMP_WAY, q, size=.0045, deep=.009) for q in ([(-.165, -.030), (-.095, -.030)], [(-.095, -.030), (-.040, -.062)], [(-.095, -.030), (-.020, .000)], [(.140, .055), (.190, .055)])]
    half += mirror_unit((1.000, .985, -.660), (.200, .105, .080), (.78, .880, -.70), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10, sweep_back=.55)
    whole += wiper(field, (.0, -1.06), (.05, -.44))
    half += pins(field, [(.24, -2.00), (.55, -1.08), (.44, .72), (.42, 1.94)])
    whole.append(tow_hook((.31, .262, -2.37)))
    # Roof snorkel with a sharp back.
    from ..field import mesh, prism
    from ..part import part
    prof = prism(outline([(.12, 1.10), (.115, 1.225), (.30, 1.235), (.95, 1.10), (.95, 1.02), (.12, 1.06)], r=.012), SIDE, -.17, .17, .02)
    v, f = mesh(prof, (-.19, 1.0, .09), (.19, 1.26, .98), .009)
    whole.append(part(v, f, "CARBON_FIBER"))
    whole.append(block((.28, .070, .008), "BLACK", .012, 2, (0, 1.182, .113)))
    from ..solid import tube
    whole.append(tube([(-.26, 1.130, .30), (-.26, 1.36, .35)], [.004, .0015], "TRIM", 6, smooth=False))
    # Tail lamps: three bent strokes.
    for x0, x1, x2, y in ((.60, .655, .71, .640), (.69, .745, .80, .650)):
        q = on_surface(field, [(x0, y + .025, 2.6), (x1, y + .025, 2.6), (x2, y - .020, 2.6)], (0, 0, -1), 0, 1.4) - [0, 0, .010]
        half.append(sweep([(-.007, -.010), (.007, -.010), (.007, .010), (-.007, .010)], q, "TAILLIGHT", up=(0, 0, 1)))
    for x in (.17, .29):
        half += pipe((x, .545, 2.235), .050, .16, squash=1.15)
    half.append(block((.29, .13, .05), "CARBON_FIBER", .02, 2, (.23, .545, 2.16)))
    a, b = tail_floor(1.58, 2.24, .115, .325, .82, (.12, .28, .44, .62, .81))
    half, whole = half + a, whole + b
    whole += two_part_wing(.95, 1.215, 1.985, .285, .110, 5, 25)
    half.append(side_plate([(1.94, 1.09), (2.28, 1.075), (2.44, 1.17), (2.40, 1.335), (2.26, 1.335), (1.96, 1.265)], .962, .010, "BODYPAINT", .003))
    half.append(side_plate([(1.86, .800), (2.04, .790), (2.00, 1.02), (2.12, 1.225), (2.02, 1.235), (1.90, 1.04)], .40, .012, "CARBON_FIBER", .003))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .192), (RR, RW, .248, RZ, RT, .182), "fork7", dishes=(.035, .070))


EYE = (-.345, .995, .130)
WHEEL_AT, WHEEL_TILT = (-.345, .775, -.345), 21


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.10, .95), "floor": .16, "floor_x": .75, "belt": .840, "tunnel": (.12, .37), "hip": (-.345, .280, .145), "back": .64, "recline": 29,
        "dash": [(-1.10, .745), (-.76, .805), (-.63, .800), (-.585, .770), (-.605, .70), (-.65, .650), (-.73, .59), (-1.10, .57)], "dash_width": .78, "pod": (.840, -.560, .165, .080),
        "panel": (.05, .655, -.525, .200, .230, -12, 22), "hoop": .50, "roof": 1.070, "rail": .515, "pillar": [(.790, .805, -.92), (.725, .905, -.66), (.655, .99, -.43), (.590, 1.065, -.20), (.555, 1.092, -.05)],
        "pedals": (.29, -.95), "mirror": ((0, 1.028, -.245), (.22, .055), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_YELLOW", "SWITCH_RED", "LABEL_WHITE", "SWITCH", "SWITCH_BLUE"], "door": "BODYPAINT_SECOND"})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (150, 220, 40)), "drilled": False, "grille": "hex", "badge": textures.badge("VANTERO", "V", (16, 16, 18), (205, 170, 60)), "script": textures.script("VANTERO", (18, 18, 20))}
LOOK = {"BODYPAINT": ((.10, .46, .020), .15, .18), "BODYPAINT_SECOND": ((.010, .010, .011), 0, .25), "RIM": ((.025, .025, .027), .7, .32), "LOCK": ((.12, .45, .03), .7, .3), "CAGE": ((.10, .11, .11), .2, .5), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.12, .45, .03), 0, .6), "CALIPER": ((.60, .48, .02), .1, .3), "BELT": ((.10, .36, .03), 0, .75), "STITCH": ((.12, .45, .03), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.3, rear_wheel_inertia=1.5, mass=1330, front_share=.42, cg_height=.420,
    body_inertia=[1660, 1790, 490], collision_size=[1.95, .55, 4.6], spring=[152000, 152000, 134000, 134000], damper=[8800, 8800, 8200, 8200], arb=[70000, 24000], static_camber=[-3.2, -2.3], camber_gain=[-17, -14], roll_center=[.035, .06], torsional_stiffness=36000, unsprung_mass=[32, 36],
    gears=[2.93, 2.19, 1.73, 1.42, 1.19, 1.02], final_drive=4.05, efficiency=.93, upshift_time=.05, downshift_time=.055, engine_inertia=.10, idle_rpm=1200, redline_rpm=8600, rpm_points=[1100, 2500, 3500, 4500, 5500, 6500, 7500, 8200, 8600, 9000], torque_points=[250, 370, 430, 485, 530, 548, 520, 478, 440, 360],
    clutch_capacity=860, engine_pumping_nm=62, drive="RWD", diff_power=.46, diff_coast=.40, diff_preload=110,
    brake_total=14300, brake_front=.60, asphalt_mu=1.55, curb_mu=1.08, load_sensitivity=.12, reference_load=3400, front_lat_grip=1.00, rear_lat_grip=1.075, rear_long_grip=1.12, axle_peak_slip=[.102, .098], axle_slide=[.89, .90], peak_slip_ratio=.104, front_relaxation=.23, rear_relaxation=.23,
    steering_lock_deg=30, aero_body_area=1.08, aero_front_area=1.38, aero_rear_area=2.10, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .455, -2.28), (0, .75, -.65), .062, 0), ("SCRIPT_DECAL", (0, .795, 2.24), (0, .6, .8), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.065, -.40, .90), lid=(.60, -1.80, .36), lid2=(.72, -1.02, .30), nose=(.400, -2.38, .52), nose_way=(0, .5, -.85), mouth=(.255, -2.36, .18), bumper=(.70, .145, -2.25, .20), arch=(.92, .78, -1.32, .24), behind=(.95, .715, -.88, .17), behind2=(.95, .665, -.70, .15),
    number=(.62, -.50, .26), door=(.38, -.10, .54), top=(.815, -.30, .56), low=(.255, -.14, .52), skirt=(.155, 0, .46), window=(1.010, .34, .15, -14), roof=(1.15, .02, .36), rail=(.580, 1.105, .02, .40), flank=(.30, .70, .13), flank2=(.80, .92, .17), haunch=(.95, .86, 1.33, .44), corner=(.58, 1.96, .24),
    deck=(.84, 1.96, .52), tail=(.745, 2.26, .66), plate=(.365, 2.17, .24), wing=(1.225, 2.12, .66), flap=(1.303, 2.298, .60), endplate=(.97, 1.20, 2.18, .34), mirror=(1.0, .985, -.74, .12)))
SPONSORS += [("scoop", "sides of the roof scoop, both sides", "4:1", [((.17, 1.165, .33), (1, 0, 0), .24, -6)], "both"), ("cover-side", "beside the engine cover, both sides", "8:1", [((.67, .91, 1.35), (.2, 1, 0), .30, 90)], "both")]
