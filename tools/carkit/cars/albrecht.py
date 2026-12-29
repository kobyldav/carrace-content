"""Albrecht GT3: a long bonnet, a big free-breathing V8 behind the front axle and the cabin far back. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Albrecht GT3", "albrecht-gt3", "v8race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12.5
FZ, RZ = -1.335, 1.335
FR, RR = .345, .355
FT, RT = .850, .830
FW, RW = .305, .330
WHEELS = ((FZ, FR, .366, 1.02), (RZ, RR, .378, 1.03))

SCREEN = outline([(-.4, .905), (.35, .900), (.64, .880), (.758, .866), (.735, .925), (.685, 1.020), (.630, 1.115), (.592, 1.160), (.42, 1.188), (-.4, 1.204)], r=.02)
WINDOW = outline([(-.27, .880), (-.08, 1.000), (.12, 1.100), (.34, 1.158), (.60, 1.168), (.88, 1.130), (1.12, 1.045), (1.25, .965), (1.12, .925), (.60, .895), (.10, .880)], r=.022)
PILLARS = [outline([(.775, .7), (.815, .7), (.715, 1.4), (.675, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .55, .82
REAR = outline([(-.4, 1.02), (.40, 1.04), (.47, 1.12), (.47, 1.55), (.41, 1.74), (-.4, 1.80)], r=.06)


def shape():
    z = [-2.55, -2.35, -2.12, -1.75, -1.335, -.95, -.50, 0, .50, .90, 1.335, 1.78, 2.12, 2.42]
    lower = lines_body(
        z, (0, .10),
        ([.60, .68, .74, .78, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.80, .86, .92, .955, .970, .950, .950, .950, .950, .965, .985, .97, .93, .87], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.80, .87, .925, .960, .978, .935, .922, .922, .930, .955, .990, .98, .94, .87], [.28, .30, .32, .35, .38, .35, .32, .32, .34, .38, .44, .48, .50, .52]),
        ([.77, .84, .90, .945, .974, .900, .868, .870, .888, .940, .988, .975, .93, .86], [.42, .44, .475, .545, .655, .57, .54, .54, .56, .61, .66, .65, .63, .61]),
        ([.66, .74, .81, .880, .925, .890, .858, .852, .866, .908, .938, .912, .855, .78], [.52, .545, .60, .695, .785, .755, .73, .735, .75, .775, .815, .795, .75, .70]),
        ([.54, .60, .66, .72, .770, .780, .775, .775, .780, .790, .800, .770, .710, .64], [.575, .605, .665, .775, .850, .848, .835, .845, .855, .865, .890, .865, .80, .74]),
        ([.38, .41, .45, .49, .53, .57, .60, .61, .62, .62, .62, .59, .54, .49], [.60, .635, .69, .795, .850, .862, .868, .88, .89, .895, .905, .885, .82, .76]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.612, .645, .705, .805, .856, .872, .884, .895, .90, .905, .91, .89, .828, .77]),
        (0, [.615, .648, .71, .81, .86, .875, .888, .90, .90, .905, .91, .892, .83, .772]))
    front = nose_face([(.05, -2.24), (.13, -2.35), (.22, -2.395), (.32, -2.385), (.45, -2.335), (.58, -2.275), (.66, -2.19), (.76, -2.05), (.95, -1.8)], .27, 2.3, .95)
    rear = tail_face([(.10, 1.98), (.25, 2.10), (.42, 2.18), (.58, 2.215), (.70, 2.215), (.78, 2.17), (.95, 2.0)], .40, 2.4, .95)
    cabin = cabin_body([
        (-.62, .80, .76, .010, .82, .72), (-.42, .905, .735, .015, .82, .80), (-.15, 1.070, .675, .030, .805, .850), (.10, 1.200, .615, .045, .792, .865), (.35, 1.252, .585, .055, .782, .870),
        (.62, 1.258, .570, .065, .775, .875), (.95, 1.222, .555, .065, .758, .875), (1.30, 1.125, .530, .055, .71, .87), (1.65, .990, .490, .035, .62, .84), (1.90, .885, .43, .02, .53, .78), (2.02, .80, .36, .01, .44, .70)],
        front=(.25, .7, .30), rear=(.95, .8, .26), rail=.12, fair=.035)
    press = outline([(-1.10, .50), (-1.10, .70), (.30, .74), (.92, .66), (.86, .52), (.72, .425), (.15, .285), (-.42, .240), (-.60, .300), (-.68, .440)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.80) / .15, 0, 1)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.07, tail_k=.045, cabin_k=.03, marks=[
        hollow(press, SIDE, .034, lambda p: 1 - smooth_step((p[:, 2] - .10) / .80), .075), arch(FZ, FR, .40, .012, .08, flank), arch(RZ, RR, .41, .012, .08, flank),
        # The slot behind the front wheel runs out along the door under a sharp fold.
        crest([(-.90, .668), (-.45, .690), (.05, .712), (.55, .715)], SIDE, .020, .08, .08, flank, fade=.45),
        # Two long folds make the power dome of the bonnet, a soft one runs over the wing.
        crest([(.30, -2.22), (.36, -1.80), (.43, -1.20), (.50, -.55)], TOP, .016, .12, .06, lambda p: (p[:, 1] > .60) * 1.0),
        crest([(.66, -1.95), (.74, -1.60), (.79, -1.25), (.79, -.80)], TOP, .008, .10, .08, lambda p: (p[:, 1] > .60) * 1.0),
        crest([(-1.2, .738), (.35, .738), (.66, .725), (.84, .675)], FRONT, .022, .035, .03, back)])


LAMP, LAMP_WAY = (.700, .665, -2.00), (.46, .42, -.78)
LAMP_LINE = [(.180, -.130), (.086, -.040), (-.072, .024), (-.205, .072), (-.268, .072), (-.248, -.010), (-.160, -.145), (-.058, -.200), (.120, -.228), (.172, -.195)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.35, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.030), .34)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # An oval grille with upright bars, below it a wide dark opening.
    s.inlet("mouth", outline([(-.4, .592), (.10, .590), (.27, .581), (.41, .560), (.50, .495), (.555, .420), (.550, .375), (.47, .345), (.20, .334), (-.4, .330)], r=.03), FRONT, front, .070, "MESH", "TRIM_GLOSS", lip=.012, lip_material="TRIM_GLOSS")
    s.patch("mask", outline([(-.4, .300), (.50, .286), (.615, .276), (.70, .232), (.775, .130), (.98, .130), (.98, .04), (-.4, .04)], r=.012), FRONT, front, "CARBON_FIBER")
    s.inlet("low", outline([(-.4, .272), (.40, .266), (.51, .252), (.60, .205), (.650, .142), (-.4, .142)], r=.012), FRONT, front, .07, "MESH", "TRIM_GLOSS", source="mask")
    s.lines([(outline([(.655, .330), (.70, .372), (.845, .368), (.900, .315), (.875, .262), (.765, .250), (.685, .276)], r=.03), FRONT, front)])
    # Yellow bands: over the bonnet and the roof, and low along the door.
    top = lambda v, n: (n[:, 1] > .30) & (v[:, 1] > .55)
    for name, a, b in (("band", 0, 1), ("line", -.030, -.016)):
        inner = np.array([(.225, -2.32), (.355, -2.12), (.465, -1.80), (.560, -1.40), (.600, -.90), (.585, -.30)])
        wide = np.array([.150, .150, .150, .140, .120, .100])
        near, far = (inner, inner + np.column_stack([wide, wide * 0])) if b == 1 else (inner + [a, 0], inner + [b, 0])
        s.patch(name, outline(np.vstack([near, far[::-1]]), r=.002), TOP, top, "BODYPAINT_SECOND")
        s.patch(name + "_roof", outline([(.335 + min(a, 0), .02), (.335 + (.125 if b == 1 else b), .02), (.335 + (.125 if b == 1 else b), 3), (.335 + min(a, 0), 3)]), TOP, lambda v, n: (n[:, 1] > .30) & (v[:, 1] > .865), "BODYPAINT_SECOND")
    flank = right_side(.6, .05)
    s.patch("sash", outline([(-1.0, .418), (-.40, .432), (.40, .468), (1.0, .505), (.90, .49), (.72, .412), (.15, .272), (-.42, .228), (-.62, .29), (-.70, .42)], r=.004), SIDE, flank, "BODYPAINT_SECOND")
    s.patch("sash_line", outline([(-.72, .438), (-.40, .450), (.40, .486), (.90, .520), (.90, .535), (.40, .502), (-.40, .466), (-.72, .454)], r=.002), SIDE, flank, "BODYPAINT_SECOND")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.275), (.30, -2.262), (.50, -2.13), (.655, -1.88), (.745, -1.50), (.735, -.90), (.70, -.46), (-.4, -.50)], r=.06)
    s.lines([(lid, TOP, up)])
    s.inlet("lid_vent", outline([(-.4, -1.865), (.215, -1.865), (.345, -1.700), (.325, -1.600), (-.4, -1.600)], r=.02), TOP, up, .06, "MESH", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    s.inlet("pad", lambda a, b: np.hypot((a - .545) * .8 + (b + 2.015) * .5, ((b + 2.015) * .8 - (a - .545) * .5) / .55) - .046, TOP, up, .012, "BLACK", "TRIM_GLOSS")

    for k in range(5):
        z = -1.50 + .080 * k
        s.inlet("gill%d" % k, outline([(.655, z), (.810, z + .022), (.810, z + .054), (.655, z + .032)], r=.006), TOP, lambda v, n: (v[:, 1] > .65) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.36, .275), (-.355, .50), (-.33, .76), (-.24, .90), (.0, 1.4), (.72, 1.4), (.80, 1.0), (.90, .84), (.90, .66), (.84, .52), (.66, .420), (.15, .295)], r=.07)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.145))
    s.patch("sill", outline([(-1.0, .04), (-1.0, .095), (1.0, .095), (1.0, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("slot", outline([(-.93, .560), (-.88, .640), (-.78, .674), (-.40, .690), (.04, .714), (-.26, .678), (-.58, .636), (-.82, .570)], r=.006), SIDE, right_side(.6, -.4), .05, "BLACK", "BODYPAINT")
    s.inlet("duct", outline([(.60, .292), (.70, .296), (.80, .240), (.880, .140), (.70, .135), (.64, .165)], r=.018), SIDE, right_side(.6, -.4), .08, "BLACK", "BODYPAINT")
    s.inlet("pipes", outline([(.10, .175), (.13, .232), (.30, .235), (.27, .170)], r=.02), SIDE, right_side(.6, -.4), .05, "BLACK", "BODYPAINT")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.72, .70), (-1.88, .54), (-1.98, .40), (-2.05, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.74, .78), (1.86, .54), (1.92, .05)], open_end=True), SIDE, side), (outline([(1.13, 1.00), (1.30, .97), (1.62, .90)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1)
    s.patch("lamp_band", outline([(.40, .672), (.62, .690), (.82, .700), (.84, .660), (.80, .630), (.60, .622), (.41, .628)], r=.012), FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_band", outline([(.40, .672), (.62, .690), (.82, .700), (.84, .660), (.80, .630), (.60, .622), (.41, .628)], r=.012), FRONT, None, "TAILLIGHT", grow=-.008)
    s.inlet("tail", outline([(-.4, .500), (.50, .500), (.70, .520), (.80, .48), (.78, .385), (-.4, .36)], r=.03), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .320), (.55, .320), (.90, .345), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    boot = outline([(-.4, 1.92), (.44, 1.86), (.52, 1.90), (.53, 2.02), (-.4, 2.10)], r=.03)
    s.lines([(boot, TOP, from_above(.6, .25))])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.51), (.45, -2.47), (.80, -2.34), (.965, -2.08), (.985, -1.80)], .098, .014, -1.60))
    half.append(side_plate([(-2.07, .098), (-1.82, .098), (-1.80, .25), (-1.92, .26), (-2.04, .18)], .985, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.13, .300, .015), (-1.965, .312, .055), (-1.80, .390, .06), (-1.735, .475, .03)]), canard(field, [(-2.205, .196, .015), (-2.10, .208, .06), (-1.86, .292, .07), (-1.755, .395, .035)])]
    # Upright bars that follow the nose, and our badge ring in front of them.
    for k in range(9):
        x = .060 + .058 * k
        top = float(np.interp(x, [0, .27, .41, .50, .55], [.584, .573, .550, .487, .42]))
        low = float(np.interp(x, [0, .20, .47, .55], [.338, .342, .352, .380]))
        q = on_surface(field, [(x, y, -2.8) for y in np.linspace(low, top, 5)], (0, 0, 1), 0, 1.2) + [0, 0, .012]
        half.append(sweep([(-.0045, -.016), (.0045, -.016), (.003, .010), (-.003, .010)], q, "SATIN_TRIM", up=(0, 0, -1), sharp=50))
    from ..cabin import turned
    ring = placed(turned(lathe([(-.03, .082), (.004, .082), (.010, .076), (.010, .070), (0, .068)], "CHROME", 36, axis=2)), (0, .462, -2.375), rotation(x=-14) @ rotation(y=180))
    whole.append(ring)
    whole.append(placed(block((.13, .13, .02), "TRIM_GLOSS", .06, 4), (0, .462, -2.365), rotation(x=-14)))
    half.append(floor_plate([(1.005, -.86), (1.012, .70), (.985, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))

    # Side pipes in the sill.
    for z in (.155, .240):
        half += pipe((.945, .203, z), .034, .10, turn=rotation(y=70))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.74, .045), (0, .050))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.080, -.135), (-.015, -.095), (-.110, -.040)], (.050, .046), deep=.032, r=.020)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.240, .052), (-.200, .054), (-.072, .004), (.070, -.055), (.150, -.135), (.148, -.182), (.105, -.206)], size=.007, deep=.010))
    half += mirror_unit((.985, .960, -.140), (.200, .115, .080), (.78, .885, -.13), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -.52), (.06, .06))
    half += pins(field, [(.28, -2.20), (.66, -1.72), (.66, -.62), (.44, 1.98)])
    whole.append(tow_hook((-.585, .318, -2.335)))
    from ..solid import tube
    for x, h in ((-.22, .22), (.05, .13)):
        whole.append(tube([(x, 1.245, .70), (x, 1.245 + h, .75)], [.004, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.30, .034, .20), "CARBON_FIBER", .014, 3, (0, 1.262, .52), rotation(x=1)))
    whole.append(block((.26, .020, .01), "BLACK", .004, 1, (0, 1.262, .418)))
    # Carrier plate across the lower bars.
    q = on_surface(field, [(0, .205, -2.8)], (0, 0, 1), 0, 1.2)[0]
    whole.append(block((.27, .076, .010), "TRIM_GLOSS", .004, 2, (0, .205, q[2] - .010)))
    # Small lip on the tail, diffuser, wing on tall pillars.
    a, b = tail_floor(1.58, 2.24, .115, .315, .80, (.12, .28, .44, .62, .79))
    half, whole = half + a, whole + b
    whole += two_part_wing(.955, 1.165, 1.985, .275, .085, 5, 24)
    half.append(side_plate([(1.915, 1.262), (1.925, 1.020), (2.10, 1.040), (2.375, 1.105), (2.375, 1.268)], .962, .010, "BODYPAINT_SECOND", .003))
    # Forked pillars.
    for shape in ([(1.885, .82), (1.935, .82), (2.020, 1.05), (2.020, 1.178), (1.985, 1.176), (1.975, 1.06)], [(1.945, .82), (2.000, .82), (2.055, .99), (2.215, 1.176), (2.165, 1.176), (2.015, 1.01)]):
        half.append(side_plate(shape, .40, .012, "CARBON_FIBER", .003))
    whole += slats((-.76, .385, 2.10), (.76, .48, 2.12), 3, .018, "TRIM_GLOSS", -10, bow=-.18)
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .195), (RR, RW, .248, RZ, RT, .182), "fork10", dishes=(.050, .060), hub="LOCK")


EYE = (-.355, 1.075, .625)
WHEEL_AT, WHEEL_TILT = (-.355, .850, .145), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.58, 1.62), "floor": .16, "floor_x": .74, "belt": .935, "tunnel": (.19, .44), "hip": (-.375, .335, .640), "back": 1.14, "recline": 25,
        "dash": [(-.58, .875), (-.24, .915), (-.11, .905), (-.075, .870), (-.085, .79), (-.13, .735), (-.20, .68), (-.58, .66)], "dash_width": .78, "pod": (.930, -.075, .165, .085),
        "panel": (.02, .705, -.045, .280, .190, -8, 34), "hoop": 1.02, "roof_cross": False, "roof": 1.150, "rail": .530, "pillar": [(.745, .885, -.34), (.700, .980, -.18), (.650, 1.065, -.03), (.600, 1.140, .11), (.570, 1.172, .26)],
        "pedals": (.31, -.46), "mirror": ((0, 1.105, .205), (.24, .058), (6, -14)), "switches": ["SWITCH_BLUE", "LABEL_WHITE", "SWITCH_RED", "SWITCH_YELLOW", "SWITCH", "SWITCH_GREEN"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (240, 205, 30)), "drilled": False, "grille": "square", "badge": textures.badge("ALBRECHT", "A", (24, 26, 30), (205, 208, 214), shape="round"), "script": textures.script("ALBRECHT GT3", (200, 203, 208))}
LOOK = {"BODYPAINT": ((.215, .205, .190), 0, .24), "BODYPAINT_SECOND": ((.62, .60, .02), .05, .24), "RIM": ((.028, .028, .03), .7, .32), "LOCK": ((.60, .58, .02), .6, .3), "CAGE": ((.10, .10, .11), .2, .5), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.65, .62, .02), 0, .6), "CALIPER": ((.62, .60, .02), .1, .3), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.65, .62, .02), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.3, rear_wheel_inertia=1.5, mass=1375, front_share=.475, cg_height=.425,
    body_inertia=[2000, 2130, 510], collision_size=[1.95, .6, 4.7], spring=[156000, 156000, 118000, 118000], damper=[8900, 8900, 7600, 7600], arb=[58000, 26000], static_camber=[-3.3, -2.2], camber_gain=[-17, -13], roll_center=[.035, .065], torsional_stiffness=33000, unsprung_mass=[33, 37],
    gears=[2.81, 2.09, 1.67, 1.37, 1.14, .97], final_drive=3.62, efficiency=.92, upshift_time=.055, downshift_time=.065, engine_inertia=.16, idle_rpm=1100, redline_rpm=7400, rpm_points=[1000, 2000, 3000, 4000, 5000, 6000, 6800, 7400, 7800], torque_points=[380, 490, 570, 625, 650, 625, 565, 495, 400],
    clutch_capacity=980, engine_pumping_nm=70, drive="RWD", diff_power=.44, diff_coast=.30, diff_preload=80,
    brake_total=14600, brake_front=.61, asphalt_mu=1.54, curb_mu=1.16, load_sensitivity=.11, reference_load=3500, front_lat_grip=1.00, rear_lat_grip=1.035, rear_long_grip=1.13, axle_peak_slip=[.110, .110], axle_slide=[.93, .94], peak_slip_ratio=.112, front_relaxation=.23, rear_relaxation=.24,
    steering_lock_deg=33, aero_body_area=1.12, aero_front_area=1.48, aero_rear_area=1.95, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .462, -2.45), (0, .24, -.97), .135, 0), ("SCRIPT_DECAL", (0, .760, 2.20), (0, .5, .85), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.140, .06, .84), lid=(.72, -2.06, .50), lid2=(.88, -1.12, .46), nose=(.625, -2.30, .30), nose_way=(0, .7, -.7), mouth=(.205, -2.46, .24), bumper=(.775, .312, -2.2, .16), arch=(.90, .80, -1.10, .22), behind=(.95, .765, -.66, .20), behind2=(.95, .54, -.56, .16),
    number=(.600, -.12, .24), door=(.585, .42, .46), top=(.905, .10, .50), low=(.180, -.40, .56), skirt=(.375, .30, .40), window=(1.045, .92, .16, -12), roof=(1.23, .80, .40), rail=(.590, 1.170, .42, .44), flank=(.60, .875, .08), flank2=(.80, .90, .14), haunch=(.93, .90, 1.32, .42), corner=(.47, 1.86, .15),
    glass=(1.12, 1.24, .58), deck=(.83, 2.06, .62), deck_shape="8:1", tail=(.575, 2.24, .66), plate=(.340, 2.2, .30), plate_shape="8:1", tail_side=(.70, .565, 2.1, .16), wing=(1.185, 2.12, .60), flap=(1.25, 2.27, .60), endplate=(.96, 1.16, 2.15, .36), mirror=(.985, .960, -.21, .12)))
