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
WHEELS = ((FZ, FR, .380, 1.02), (RZ, RR, .395, 1.03))

SCREEN = outline([(-.4, .930), (.35, .935), (.58, .955), (.655, .985), (.615, 1.080), (.530, 1.160), (.44, 1.178), (.25, 1.190), (-.4, 1.194)], r=.05)
WINDOW = outline([(-.20, .955), (-.08, 1.030), (.10, 1.110), (.30, 1.152), (.55, 1.152), (.80, 1.110), (1.05, 1.040), (1.13, .995), (1.05, .970), (.60, .955)], r=.022)
PILLARS = [outline([(.71, .7), (.75, .7), (.72, 1.4), (.68, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .55, .90
REAR = outline([(-.4, 1.10), (.38, 1.12), (.47, 1.20), (.49, 1.60), (.43, 1.80), (-.4, 1.86)], r=.06)


def shape():
    lower = lower_body([
        (-2.50, .10, .60, .84, .16, .87, .32, .86, .48, .64, .62, .650),
        (-2.10, .10, .70, .93, .16, .955, .34, .93, .54, .66, .70, .745),
        (-1.75, .10, .76, .96, .16, .975, .36, .945, .60, .66, .755, .805),
        (-1.335, .10, .78, .97, .16, .975, .38, .945, .66, .66, .805, .855),
        (-.90, .10, .80, .92, .16, .900, .36, .890, .64, .68, .835, .890),
        (-.40, .10, .84, .93, .15, .865, .35, .865, .62, .72, .870, .920),
        (.10, .10, .86, .94, .15, .860, .35, .860, .62, .76, .895, .940),
        (.50, .10, .86, .96, .16, .880, .36, .885, .64, .78, .915, .945),
        (.90, .10, .84, .97, .18, .945, .40, .935, .68, .78, .920, .940),
        (1.335, .12, .80, .98, .22, .985, .44, .955, .70, .76, .905, .925),
        (1.80, .18, .76, .95, .30, .960, .48, .925, .68, .72, .845, .880),
        (2.40, .26, .66, .86, .38, .875, .50, .845, .62, .64, .740, .790)], crown=2.0)
    fender = tubes([(.60, .560, -2.16, .150), (.69, .630, -1.78, .190), (.735, .675, -1.36, .212), (.735, .690, -.98, .190), (.70, .72, -.45, .14)])
    haunch = tubes([(.68, .74, .30, .14), (.725, .740, .80, .195), (.750, .735, 1.30, .235), (.730, .690, 1.76, .210), (.66, .62, 2.10, .165)])
    front = nose_face([(.05, -2.22), (.14, -2.33), (.26, -2.40), (.40, -2.425), (.54, -2.41), (.66, -2.32), (.78, -2.05), (.95, -1.6)], .56, 2.3, .95)
    rear = tail_face([(.10, 2.02), (.25, 2.14), (.40, 2.21), (.55, 2.24), (.70, 2.245), (.80, 2.21), (.95, 2.0)], .34, 2.4, .95)
    cabin = cabin_body([
        (-.62, .840, .70, .008, .78, .790), (-.38, .945, .68, .018, .78, .87), (-.10, 1.070, .625, .045, .775, .935), (.18, 1.185, .570, .066, .770, .955),
        (.45, 1.232, .550, .074, .765, .960), (.72, 1.222, .545, .076, .755, .960), (1.10, 1.150, .535, .072, .730, .945), (1.50, 1.045, .515, .058, .680, .900), (1.90, .925, .46, .04, .60, .83), (2.25, .80, .36, .02, .48, .75)],
        front=(.40, .7, .42), rear=(.90, .8, .26), rail=.1)

    def before(p, d):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        k = smooth_step((z + .95) / .2) * (1 - smooth_step((z + .1) / .8))
        d = d + .038 * k * np.exp(-((y - .50 - .06 * (z + .9)) / .12) ** 2) * np.clip((x - .60) / .15, 0, 1)
        # Two long power domes on the bonnet.
        dome = np.exp(-((x - .30) / .10) ** 2) * smooth_step((z + 2.1) / .5) * (1 - smooth_step((z + .75) / .3)) * np.clip((y - .6) / .1, 0, 1)
        return d - .020 * dome

    return whole_body(lower, [(fender, .06), (haunch, .08)], front, rear, cabin, WHEELS, lips=(.020, .018), before=before, nose_k=.09, tail_k=.07)


LAMP, LAMP_WAY = (.700, .665, -2.00), (.46, .42, -.78)
LAMP_LINE = [(-.120, -.070), (-.020, -.105), (.090, -.090), (.150, -.020), (.140, .070), (.060, .105), (-.060, .075), (-.125, .010)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.35, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.030), .34)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # One big mouth, wider at the bottom, with upright bars.
    s.inlet("mouth", outline([(-.4, .625), (.30, .610), (.44, .565), (.555, .40), (.560, .28), (.50, .215), (-.4, .205)], r=.05), FRONT, front, .075, "MESH", "TRIM_GLOSS", lip=.016, lip_material="CHROME")
    s.inlet("cheek", outline([(.665, .420), (.830, .470), (.880, .420), (.870, .215), (.640, .205), (.625, .30)], r=.025), FRONT, front, .055, "MESH", "TRIM_GLOSS", lip=.010)
    s.patch("lip", outline([(-.4, .160), (.80, .160), (.95, .185), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.20), (.30, -2.16), (.45, -2.02), (.53, -1.60), (.56, -1.00), (.60, -.44), (-.4, -.56)], r=.05)
    s.lines([(lid, TOP, up)])
    s.inlet("lid_vent", outline([(.20, -1.42), (.40, -1.45), (.43, -1.28), (.42, -1.02), (.24, -1.00)], r=.02), TOP, up, .06, "BLACK", "CARBON_FIBER", lip=.014, lip_material="CARBON_FIBER")
    s.inlet("scuttle", outline([(.18, -.78), (.46, -.75), (.48, -.68), (.18, -.71)], r=.01), TOP, up, .03, "BLACK", "TRIM_GLOSS")
    for k in range(5):
        z = -1.50 + .080 * k
        s.inlet("gill%d" % k, outline([(.655, z), (.810, z + .022), (.810, z + .054), (.655, z + .032)], r=.006), TOP, lambda v, n: (v[:, 1] > .65) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.36, .24), (-.40, .50), (-.38, .78), (-.28, .97), (.0, 1.35), (.66, 1.35), (.725, .98), (.80, .76), (.78, .46), (.68, .24)], r=.04)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.145))
    s.patch("sill", outline([(-1.0, .04), (-1.0, .185), (.95, .205), (.95, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.965, .24), (-.900, .24), (-.830, .46), (-.80, .66), (-.965, .64)], r=.018), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    for k in range(3):
        y = .70 - .055 * k
        s.inlet("blade%d" % k, outline([(-.74 + .02 * k, y), (-.48, y + .012), (-.48, y + .034), (-.74 + .02 * k, y + .022)], r=.006), SIDE, right_side(.6, .1), .022, "BLACK", "TRIM_GLOSS")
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
    whole.append(splitter([(0, -2.53), (.45, -2.49), (.80, -2.34), (1.00, -2.07), (1.01, -1.82)], .098, .014, -1.60))
    half.append(side_plate([(-2.07, .098), (-1.82, .098), (-1.80, .25), (-1.92, .26), (-2.04, .18)], 1.010, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.13, .50, .015), (-2.02, .53, .08), (-1.90, .575, .09), (-1.79, .64, .04)]), canard(field, [(-2.10, .30, .015), (-2.00, .33, .09), (-1.88, .39, .10), (-1.78, .46, .05)])]
    # Upright bars that follow the nose, and our badge ring in front of them.
    for k in range(9):
        x = .055 + .058 * k
        top = float(np.interp(x, [0, .30, .44, .555], [.605, .590, .545, .39]))
        low = float(np.interp(x, [0, .45, .56], [.225, .230, .29]))
        q = on_surface(field, [(x, y, -2.8) for y in np.linspace(low, top, 5)], (0, 0, 1), 0, 1.2) + [0, 0, .012]
        half.append(sweep([(-.007, -.014), (.007, -.014), (.005, .010), (-.005, .010)], q, "CHROME", up=(0, 0, -1), sharp=50))
    from ..cabin import turned
    ring = placed(turned(lathe([(-.03, .082), (.004, .082), (.010, .076), (.010, .070), (0, .068)], "CHROME", 36, axis=2)), (0, .42, -2.425), rotation(y=180))
    whole.append(ring)
    whole.append(placed(block((.13, .13, .02), "TRIM_GLOSS", .06, 4), (0, .42, -2.415)))
    half += lamp_blocks(field, (.755, .33, -2.2), (.35, .05, -1), [(-.045, .055), (.035, .065), (-.045, -.005), (.035, .0), (-.045, -.065), (.035, -.065)], (.050, .034), deep=.030)
    half.append(floor_plate([(1.005, -.86), (1.012, .70), (.985, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.55, .11), (.88, .11), (.88, .30), (.78, .30)], 1.000, .007, "CARBON_FIBER", .002))
    # Side pipes in the sill.
    for z in (-.10, .02):
        half += pipe((.945, .150, z), .034, .10, turn=rotation(y=78))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.74, .045), (0, .050))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.045, -.030), (.022, -.038), (.085, -.018)], (.042, .044), deep=.028, r=.014)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.100, .012), (-.050, .058), (.050, .084), (.120, .055), (.130, .0)], size=.006, deep=.010))
    half += mirror_unit((.985, 1.085, -.150), (.200, .120, .080), (.75, .985, -.16), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -.52), (.06, .06))
    half += pins(field, [(.38, -2.05), (.50, -1.60), (.54, -.60), (.44, 1.98)])
    whole.append(tow_hook((.60, .30, -2.232)))
    from ..solid import tube
    for x, h in ((-.22, .22), (.05, .13)):
        whole.append(tube([(x, 1.215, .70), (x, 1.215 + h, .75)], [.004, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.30, .034, .20), "CARBON_FIBER", .014, 3, (0, 1.236, .46), rotation(x=1)))
    whole.append(block((.26, .020, .01), "BLACK", .004, 1, (0, 1.240, .360)))
    # Carrier plate across the lower bars.
    q = on_surface(field, [(0, .262, -2.8)], (0, 0, 1), 0, 1.2)[0]
    whole.append(block((.27, .076, .010), "TRIM_GLOSS", .004, 2, (0, .262, q[2] - .010)))
    # Small lip on the tail, diffuser, wing on tall pillars.
    a, b = tail_floor(1.58, 2.24, .115, .315, .80, (.12, .28, .44, .62, .79))
    half, whole = half + a, whole + b
    whole += two_part_wing(.94, 1.250, 2.040, .280, .105, 5, 25)
    half.append(side_plate([(1.99, 1.11), (2.32, 1.10), (2.47, 1.17), (2.47, 1.36), (2.32, 1.365), (2.01, 1.30)], .952, .010, "BODYPAINT_SECOND", .003))
    half.append(side_plate([(1.90, .840), (2.12, .800), (2.13, 1.00), (2.22, 1.255), (2.10, 1.265), (2.00, 1.03)], .40, .012, "CARBON_FIBER", .003))
    whole += slats((-.76, .385, 2.10), (.76, .48, 2.12), 3, .018, "TRIM_GLOSS", -10, bow=-.18)
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .195), (RR, RW, .248, RZ, RT, .182), "race10", dishes=(.050, .060), hub="LOCK")


EYE = (-.355, 1.075, .625)
WHEEL_AT, WHEEL_TILT = (-.355, .850, .145), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.58, 1.62), "floor": .16, "floor_x": .74, "belt": .935, "tunnel": (.19, .44), "hip": (-.375, .335, .640), "back": 1.14, "recline": 25,
        "dash": [(-.58, .875), (-.24, .915), (-.11, .905), (-.075, .870), (-.085, .79), (-.13, .735), (-.20, .68), (-.58, .66)], "dash_width": .78, "pod": (.930, -.075, .165, .085),
        "panel": (.02, .705, -.045, .280, .190, -8, 34), "hoop": 1.02, "roof_cross": False, "roof": 1.150, "rail": .530, "pillar": [(.760, .930, -.36), (.705, 1.000, -.18), (.650, 1.070, .00), (.595, 1.140, .19), (.565, 1.165, .33)],
        "pedals": (.31, -.46), "mirror": ((0, 1.105, .205), (.24, .058), (6, -14)), "switches": ["SWITCH_BLUE", "LABEL_WHITE", "SWITCH_RED", "SWITCH_YELLOW", "SWITCH", "SWITCH_GREEN"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (240, 205, 30)), "drilled": False, "grille": "square", "badge": textures.badge("ALBRECHT", "A", (24, 26, 30), (205, 208, 214), shape="round"), "script": textures.script("ALBRECHT GT3", (200, 203, 208))}
LOOK = {"BODYPAINT": ((.36, .38, .40), .65, .24), "BODYPAINT_SECOND": ((.62, .60, .02), .05, .24), "RIM": ((.028, .028, .03), .7, .32), "LOCK": ((.60, .58, .02), .6, .3), "CAGE": ((.10, .10, .11), .2, .5), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.65, .62, .02), 0, .6), "CALIPER": ((.62, .60, .02), .1, .3), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.65, .62, .02), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.3, rear_wheel_inertia=1.5, mass=1375, front_share=.475, cg_height=.425,
    body_inertia=[2000, 2130, 510], collision_size=[1.95, .6, 4.7], spring=[156000, 156000, 118000, 118000], damper=[8900, 8900, 7600, 7600], arb=[58000, 26000], static_camber=[-3.3, -2.2], camber_gain=[-17, -13], roll_center=[.035, .065], torsional_stiffness=33000, unsprung_mass=[33, 37],
    gears=[2.81, 2.09, 1.67, 1.37, 1.14, .97], final_drive=3.62, efficiency=.92, upshift_time=.055, downshift_time=.065, engine_inertia=.16, idle_rpm=1100, redline_rpm=7400, rpm_points=[1000, 2000, 3000, 4000, 5000, 6000, 6800, 7400, 7800], torque_points=[380, 490, 570, 625, 650, 625, 565, 495, 400],
    clutch_capacity=980, engine_pumping_nm=70, drive="RWD", diff_power=.44, diff_coast=.30, diff_preload=80,
    brake_total=14600, brake_front=.61, asphalt_mu=1.54, curb_mu=1.16, load_sensitivity=.11, reference_load=3500, front_lat_grip=1.00, rear_lat_grip=1.035, rear_long_grip=1.13, axle_peak_slip=[.110, .110], axle_slide=[.93, .94], peak_slip_ratio=.112, front_relaxation=.23, rear_relaxation=.24,
    steering_lock_deg=33, aero_body_area=1.12, aero_front_area=1.48, aero_rear_area=1.95, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .42, -2.45), (0, 0, -1), .135, 0), ("SCRIPT_DECAL", (0, .760, 2.20), (0, .5, .85), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.140, .06, .84), lid=(.80, -1.72, .50), lid2=(.90, -.90, .40), nose=(.672, -2.34, .46), nose_way=(0, .7, -.7), mouth=(.262, -2.46, .24), bumper=(.60, .185, -2.34, .20), arch=(.90, .84, -1.30, .24), behind=(.95, .78, -.66, .20), behind2=(.95, .54, -.60, .18),
    number=(.62, -.10, .30), door=(.60, .42, .52), top=(.905, .10, .50), low=(.270, .18, .56), skirt=(.160, .300, .40), window=(1.045, .92, .16, -12), roof=(1.23, .80, .40), rail=(.590, 1.170, .42, .44), flank=(.44, .865, .09), flank2=(.80, .90, .14), haunch=(.93, .90, 1.32, .42), corner=(.60, 2.02, .17),
    glass=(1.12, 1.24, .58), deck=(.83, 2.06, .62), deck_shape="8:1", tail=(.575, 2.24, .66), plate=(.340, 2.2, .30), plate_shape="8:1", tail_side=(.70, .565, 2.1, .16), wing=(1.255, 2.18, .66), flap=(1.336, 2.352, .60), endplate=(.96, 1.235, 2.23, .34), mirror=(.985, 1.085, -.22, .12)))
