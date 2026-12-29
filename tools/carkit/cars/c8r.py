"""Stratton S8.R: mid-engined endurance racer with a naturally aspirated V8 and a hooked side intake. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Stratton S8.R", "stratton-s8-r", "v8race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12
FZ, RZ = -1.361, 1.361
FR, RR = .340, .355
FT, RT = .850, .840
FW, RW = .300, .310
WHEELS = ((FZ, FR, .366, 1.02), (RZ, RR, .382, 1.03))

SCREEN = outline([(-.4, .762), (.30, .772), (.44, .802), (.60, .808), (.745, .796), (.735, .820), (.665, .940), (.605, 1.030), (.565, 1.066), (.38, 1.086), (-.4, 1.094)], r=.02)
WINDOW = outline([(-.72, .762), (-.54, .905), (-.40, 1.000), (-.27, 1.048), (-.05, 1.060), (.15, 1.045), (.31, .985), (.355, .910), (.330, .866), (.10, .835), (-.25, .798)], r=.02)
PILLARS = []
SCREEN_BACK, SCREEN_LOW = -.1, .770
REAR = outline([(-.4, .62), (.34, .64), (.40, .70), (.39, 1.20), (.34, 1.36), (-.4, 1.42)], r=.05)
# The hooked blade behind the door.
HOOK = outline([(-.30, .768), (.10, .742), (.640, .690), (.735, .610), (.655, .500), (.500, .350), (.300, .250), (.110, .200), (.050, .200), (.275, .295), (.440, .420), (.495, .505), (.460, .605), (.42, .635), (.10, .683), (-.28, .738)], r=.012)


def shape():
    z = [-2.50, -2.30, -2.05, -1.70, -1.36, -.95, -.50, 0, .50, .90, 1.36, 1.80, 2.12, 2.42]
    lower = lines_body(
        z, (0, .10),
        ([.60, .68, .74, .78, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.84, .89, .935, .970, .985, .945, .930, .935, .950, .985, 1.000, .985, .945, .88], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.83, .885, .940, .975, .990, .935, .890, .885, .910, .970, 1.005, .990, .95, .88], [.26, .28, .31, .34, .37, .38, .37, .36, .37, .40, .44, .47, .49, .51]),
        ([.80, .860, .920, .968, .990, .930, .885, .880, .915, .975, 1.000, .985, .94, .87], [.33, .35, .42, .55, .665, .62, .58, .58, .59, .62, .65, .67, .66, .64]),
        ([.71, .770, .840, .912, .952, .905, .872, .868, .885, .930, .950, .935, .89, .82], [.385, .42, .515, .675, .772, .740, .735, .745, .775, .820, .838, .82, .79, .75]),
        ([.57, .62, .685, .750, .800, .785, .785, .785, .785, .790, .790, .770, .74, .69], [.420, .460, .580, .742, .826, .785, .765, .785, .845, .925, .945, .930, .90, .86]),
        ([.38, .41, .440, .475, .510, .555, .60, .61, .61, .61, .61, .59, .56, .52], [.435, .485, .590, .712, .768, .778, .780, .800, .86, .935, .960, .940, .91, .87]),
        ([.19, .20, .215, .230, .245, .270, .30, .31, .31, .31, .31, .30, .28, .26], [.442, .492, .585, .675, .720, .772, .785, .81, .87, .935, .955, .935, .905, .865]),
        (0, [.445, .495, .585, .665, .705, .764, .785, .81, .87, .935, .950, .930, .90, .86]))
    front = nose_face([(.05, -2.09), (.14, -2.18), (.24, -2.205), (.34, -2.215), (.405, -2.235), (.45, -2.185), (.55, -2.09), (.75, -2.02), (1.0, -1.95)], .40, 2.6, .95)
    rear = tail_face([(.10, 1.90), (.25, 2.04), (.40, 2.12), (.55, 2.135), (.70, 2.140), (.85, 2.165), (.90, 2.165), (1.02, 2.0)], .24, 2.6, .95)
    cabin = cabin_body([
        (-1.50, .60, .75, .008, .80, .58), (-1.26, .755, .735, .010, .80, .70), (-.92, .915, .710, .028, .800, .750), (-.60, 1.068, .650, .050, .790, .770), (-.26, 1.130, .590, .065, .775, .785),
        (.06, 1.145, .565, .072, .760, .800), (.40, 1.128, .550, .070, .740, .830), (.80, 1.075, .530, .062, .715, .865), (1.20, 1.018, .500, .050, .67, .87), (1.60, .965, .46, .035, .58, .84), (2.10, .905, .38, .02, .46, .80)],
        front=(0, .7, .42), rear=(.55, .8, .20), rail=.15, fair=.035)
    press = outline([(-1.05, .22), (-1.00, .52), (-.70, .62), (-.20, .640), (.33, .640), (.36, .52), (.22, .37), (-.02, .235)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.012, .012), nose_k=.040, tail_k=.030, cabin_k=.03, marks=[
        hollow(press, SIDE, .034, lambda p: smooth_step((p[:, 2] + 1.0) / .9), .10), hollow(HOOK, SIDE, .040, lambda p: smooth_step((p[:, 2] + .30) / .75), .020),
        arch(FZ, FR, .40, .010, .07, flank), arch(RZ, RR, .41, .010, .07, flank),
        # Edges from the nose over the bonnet to the windscreen, shoulder of the haunch.
        crest([(.18, -2.18), (.27, -1.80), (.37, -1.40), (.52, -1.00)], TOP, .012, .12, .030, lambda p: (p[:, 1] > .45) * 1.0),
        crest([(.79, .40), (.80, .90), (.79, 1.40), (.75, 2.05)], TOP, .012, .10, .05, lambda p: (p[:, 1] > .75) * np.clip((p[:, 2] - .35) / .3, 0, 1))])


LAMP, LAMP_WAY = (.690, .620, -1.80), (.38, .74, -.56)
LAMP_LINE = [(.341, -.130), (.289, -.090), (.154, .043), (-.007, .130), (-.130, .160), (-.262, .165), (-.255, .045), (-.131, -.052), (.061, -.119), (.231, -.139)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.45), (1.14, 1.25, 2.5), cell)
    s.houses(WHEELS, .605)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .55))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .40)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    s.patch("lip", outline([(-.4, .150), (.40, .150), (.70, .145), (.98, .13), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    # Wide mouth between two pods with driving lamps.
    s.inlet("mouth", outline([(-.4, .345), (.36, .352), (.500, .360), (.470, .300), (.330, .170), (-.4, .165)], r=.012), FRONT, front, .09, lip=.012)
    s.inlet("pod", outline([(.535, .372), (.830, .400), (.890, .355), (.905, .230), (.640, .200), (.560, .220)], r=.014), FRONT, front, .035, "LAMP_DARK", "CARBON_FIBER", lip=.016, lip_material="CARBON_FIBER")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.06), (.20, -2.06), (.42, -1.98), (.52, -1.80), (.560, -1.50), (.590, -1.20), (.56, -1.02), (-.4, -1.10)], r=.05)
    s.lines([(lid, TOP, up)])
    s.inlet("duct", outline([(-.05, -1.60), (.060, -1.60), (.050, -1.52), (-.05, -1.51)], r=.006), TOP, up, .05, "BLACK", "CARBON_FIBER")
    for k, (x, zz) in enumerate(((.33, -1.98), (.46, -1.22))):
        s.inlet("pad%d" % k, lambda a, b, x=x, zz=zz: np.hypot((a - x) / .62, b - zz) - .038, TOP, up, .012, "TRIM", "TRIM_GLOSS")
    # Dark band with thin lines that opens from the nose to the windscreen and runs on over the roof.
    high = lambda v, n: (n[:, 1] > .30) & (v[:, 1] > np.where(v[:, 2] > 1, .80, .44))
    s.patch("band", outline([(-.5, -2.12), (0, -2.12), (.120, -1.92), (.150, -1.70), (.235, -1.05), (.260, .30), (.250, 1.44), (-.5, 1.44)]), TOP, high, "BODYPAINT_SECOND")
    s.patch("line", outline([(.018, -3), (.034, -3), (.075, -1.0), (.080, 3), (.062, 3), (.055, -1.0)]), TOP, high, "BODYPAINT", source="band")
    door = outline([(-.74, .22), (-.80, .50), (-.78, .70), (-.66, .86), (-.42, 1.25), (.20, 1.25), (.395, .90), (.375, .78), (.36, .50), (.22, .22)], r=.05)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.06))
    s.patch("hook", HOOK, SIDE, right_side(.6, -.6), "CARBON_FIBER")
    s.inlet("scoop", outline([(.510, .650), (.630, .650), (.690, .610), (.610, .500), (.510, .400), (.535, .505)], r=.012), SIDE, right_side(.6, -.7), .10, "BLACK", "CARBON_FIBER", source="hook")
    # Second colour behind the hook down to the sill.
    s.patch("wedge", outline([(.10, .195), (.32, .262), (.510, .355), (.640, .480), (1.10, .480), (1.10, .10), (.10, .10)], r=.004), SIDE, right_side(.6, 0), "BODYPAINT_SECOND")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .170), (1.05, .190), (1.05, .04)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.inlet("wake", outline([(-.985, .24), (-.925, .24), (-.900, .46), (-.930, .60), (-.985, .56)], r=.012), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .62), (-1.86, .50), (-1.94, .38), (-1.98, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.74, .78), (1.88, .55), (1.94, .05)], open_end=True), SIDE, side), (outline([(.72, .92), (.88, .80), (1.02, .74)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .700), (.40, .700), (.47, .64), (.80, .60), (.83, .54), (.78, .44), (.50, .40), (-.4, .40)], r=.03), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.patch("lamp_rim", outline([(.470, .835), (.800, .820), (.880, .770), (.850, .690), (.560, .725), (.455, .770)], r=.012), FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", outline([(.490, .822), (.640, .815), (.610, .740), (.565, .738), (.478, .776)], r=.008), FRONT, None, "TAILLIGHT")
    s.take("tail_light2", "lamp_rim", outline([(.665, .813), (.795, .807), (.862, .766), (.838, .705), (.636, .730)], r=.008), FRONT, None, "TAILLIGHT")
    s.patch("under", outline([(-.4, .320), (.55, .320), (.90, .345), (1.02, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    deck = outline([(-.4, 1.46), (.40, 1.44), (.54, 1.48), (.62, 1.70), (.60, 2.00), (-.4, 2.06)], r=.04)
    s.lines([(deck, TOP, from_above(.6, .3))])
    s.inlet("engine", outline([(-.4, 1.54), (.30, 1.53), (.40, 1.58), (.41, 1.80), (.34, 1.86), (-.4, 1.89)], r=.03), TOP, from_above(.6, .3), .04, "MESH", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.315), (.45, -2.275), (.78, -2.130), (.950, -1.92), (1.000, -1.72)], .092, .014, -1.60))
    half.append(side_plate([(-2.00, .092), (-1.76, .092), (-1.74, .22), (-1.84, .235), (-1.97, .17)], 1.000, .006, "CARBON_FIBER", .002))
    half.append(canard(field, [(-2.02, .395, .010), (-1.95, .405, .040), (-1.86, .440, .05), (-1.76, .500, .02)]))
    half.append(canard(field, [(-2.07, .205, .010), (-1.98, .215, .045), (-1.88, .240, .05), (-1.77, .285, .02)]))
    # Small teeth under the middle of the splitter edge.
    for x in (-.18, -.06, .06, .18):
        whole.append(block((.008, .045, .12), "CARBON_FIBER", .002, 1, (x, .070, -2.23)))
    half += lamp_blocks(field, (.765, .305, -2.20), (.45, 0, -1), [(-.062, .034), (0, .034), (.062, .034), (-.062, -.028), (0, -.028), (.062, -.028)], (.046, .036), deep=.018)
    whole += slats((-.32, .200, -2.170), (.32, .325, -2.165), 5, .016, "TRIM_GLOSS", 8, bow=.02)
    half.append(floor_plate([(1.030, -.90), (1.036, .74), (1.005, .94), (.70, .94), (.70, -.90)], .108, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.52, .11), (.92, .11), (.92, .26), (.82, .275), (.66, .17)], 1.022, .007, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.75, .040), (0, .045))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, LAMP_EYES, (.044, .040), deep=.028, r=.012, turn=LAMP_TURN)
    half.append(light_strip(field, LAMP, LAMP_WAY, LAMP_DAY, size=.006, deep=.010))
    half += mirror_unit((1.030, .805, -.560), (.215, .105, .080), (.80, .775, -.64), shell="STRIPE", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -1.06), (.05, -.46))
    half += pins(field, [(.30, -2.02), (.53, -1.12), (.48, 1.50), (.54, 1.96)])
    whole.append(tow_hook((-.44, .165, -2.165)))
    from ..solid import tube
    for x, h in ((-.20, .22), (.0, .14)):
        whole.append(tube([(x, 1.120, .42), (x, 1.120 + h, .47)], [.004, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.24, .034, .20), "CARBON_FIBER", .012, 3, (0, 1.138, .24), rotation(x=5)))
    whole.append(block((.20, .020, .01), "BLACK", .004, 1, (0, 1.146, .138)))
    # Tail: pipes on both sides of the middle, tall fins.
    for x in (-.30, .30):
        whole += pipe((x, .500, 2.150), .052, .16)
        whole.append(block((.13, .13, .05), "CARBON_FIBER", .04, 3, (x, .500, 2.08)))
    a, b = tail_floor(1.60, 2.16, .115, .315, .84, (.12, .28, .44, .62, .82))
    half, whole = half + a, whole + b
    whole += two_part_wing(.955, 1.110, 2.050, .240, .080, 7, 24, sag=-.004)
    half.append(side_plate([(2.000, 1.180), (2.020, 1.075), (2.12, 1.040), (2.29, 1.035), (2.355, 1.09), (2.355, 1.210), (2.02, 1.210)], .960, .010, "STRIPE", .003))
    neck = smooth_path([(1.95, .83, 0), (2.05, .90, 0), (2.085, .98, 0), (2.03, 1.05, 0), (2.015, 1.140, 0), (2.065, 1.187, 0), (2.125, 1.167, 0), (2.15, 1.125, 0)], 5)[:, :2]
    from ..field import spline
    wide = spline([(0, .060), (.3, .036), (.6, .024), (1, .018)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + off, (neck - off)[::-1]]), .45, .012, "CARBON_FIBER", .003))
    return half, whole


LAMP_EYES, LAMP_TURN = [(.200, -.088), (.100, -.045), (-.010, .010)], 22
LAMP_DAY = [(.315, -.122), (.272, -.090), (.145, .030), (-.007, .114), (-.125, .142), (-.235, .148)]


def wheels():
    return wheel_set((FR, FW, .240, FZ, FT, .190), (RR, RW, .240, RZ, RT, .180), "fork7", dishes=(.035, .070))


EYE = (-.34, .925, .165)
WHEEL_AT, WHEEL_TILT = (-.34, .740, -.300), 19


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.98, 1.04), "floor": .15, "floor_x": .74, "belt": .825, "tunnel": (.13, .35), "hip": (-.34, .240, .180), "back": .70, "recline": 29,
        "dash": [(-1.00, .738), (-.70, .782), (-.57, .770), (-.53, .735), (-.55, .68), (-.61, .625), (-.69, .57), (-1.00, .55)], "dash_width": .76, "pod": (.805, -.520, .160, .085),
        "panel": (.02, .610, -.490, .250, .180, -10, 30), "hoop": .54, "roof": 1.026, "rail": .500, "pillar": [(.755, .770, -.92), (.725, .840, -.80), (.665, .945, -.62), (.605, 1.030, -.45), (.565, 1.066, -.33)],
        "pedals": (.28, -.88), "mirror": ((0, .990, -.215), (.24, .055), (6, -14)), "switches": ["SWITCH_YELLOW", "SWITCH_GREEN", "SWITCH_BLUE", "SWITCH_RED", "LABEL_WHITE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "300/680-18  SLICK", (230, 200, 40)), "drilled": False, "badge": textures.badge("STRATTON", "S", (150, 16, 18), (214, 216, 220)), "script": textures.script("STRATTON S8.R", (215, 217, 222))}
LOOK = {"BODYPAINT": ((.86, .56, .008), .0, .18), "BODYPAINT_SECOND": ((.095, .098, .105), .3, .28), "RIM": ((.030, .030, .032), .6, .32), "LOCK": ((.55, .02, .02), .7, .3), "CAGE": ((.40, .40, .41), .3, .4), "STRIPE": ((.62, .012, .014), 0, .28), "CALIPER": ((.10, .10, .105), .5, .4), "BELT": ((.55, .012, .015), 0, .75), "STITCH": ((.80, .55, .02), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.20, rear_wheel_inertia=1.45, mass=1320, front_share=.435, cg_height=.395,
    body_inertia=[1640, 1760, 465], collision_size=[1.98, .52, 4.5], spring=[142000, 142000, 150000, 150000], damper=[8000, 8000, 8900, 8900], arb=[50000, 38000], static_camber=[-3.5, -2.5], camber_gain=[-19, -15], roll_center=[.03, .06], torsional_stiffness=39000, unsprung_mass=[31, 35],
    gears=[2.62, 1.98, 1.60, 1.34, 1.15, 1.00], final_drive=3.72, efficiency=.93, upshift_time=.05, downshift_time=.05, engine_inertia=.095, idle_rpm=1300, redline_rpm=7600, rpm_points=[1150, 2500, 3500, 4500, 5500, 6300, 7000, 7400, 7600, 7900], torque_points=[290, 430, 510, 560, 585, 575, 520, 482, 455, 340],
    clutch_capacity=980, engine_pumping_nm=66, drive="RWD", diff_power=.34, diff_coast=.32, diff_preload=80,
    brake_total=14400, brake_front=.590, asphalt_mu=1.56, curb_mu=1.13, load_sensitivity=.108, reference_load=3360, front_lat_grip=1.04, rear_lat_grip=1.075, rear_long_grip=1.12, axle_peak_slip=[.107, .105], axle_slide=[.92, .92], peak_slip_ratio=.108, front_relaxation=.20, rear_relaxation=.22,
    steering_lock_deg=30, aero_body_area=.98, aero_front_area=1.28, aero_rear_area=1.84, aero_side_area=1.5)

EMBLEMS = [("BADGE_DECAL", (0, .60, -2.30), (0, .7, -.7), .080, 0), ("SCRIPT_DECAL", (0, .78, 2.4), (0, .05, 1), .34, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.040, -.385, .88), lid=(.62, -1.76, .001), lid2=(.77, -1.27, .40), nose=(.395, -2.42, .001), nose_way=(0, .3, -.95), mouth=(.255, -2.40, .001), bumper=(.83, .345, -2.14, .001), arch=(.90, .79, -1.30, .24), behind=(.95, .700, -.90, .15), behind2=(.95, .655, -.70, .001),
    number=(.480, -.48, .28), door=(.480, -.06, .40), top=(.715, -.52, .001), low=(.285, -.36, .54), skirt=(.138, -.05, .46), window=(.975, .12, .30, 0), roof=(1.15, .02, .40), rail=(.545, 1.085, .02, .40), flank=(.570, .85, .20), flank2=(.68, .90, .001), haunch=(.93, .86, 1.36, .44), corner=(.50, 1.83, .001),
    glass=(1.05, .85, .56), deck=(.90, 1.97, .60), tail=(.668, 2.28, .001), plate=(.575, 2.27, .001), wing=(1.135, 2.16, .66), flap=(1.20, 2.30, .56), endplate=(.96, 1.125, 2.18, .28), mirror=(1.030, .805, -.62, .12)))
SPONSORS = [q for q in SPONSORS if q[0] != "bumper-rear" and q[3][0][2] > .01] + [
    ("lid-side", "bonnet beside the band, both sides", "4:1", [((.36, 1.0, -1.72), (.1, 1, -.3), .24, 0)], "both"),
    ("chin", "nose above the mouth, both sides", "4:1", [((.42, .60, -2.25), (.1, .6, -.8), .20, 0)], "both"),
    ("wedge", "dark wedge before the rear wheel, both sides", "4:1", [((1.1, .330, .78), (1, 0, 0), .32, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "1:1", [((1.1, .400, -1.72), (1, 0, -.1), .13, 0)], "both"),
    ("door-top", "door under the mirror, both sides", "4:1", [((1.1, .705, -.47), (1, .1, 0), .20, 0)], "both"),
    ("shoulder", "top of the rear wing, both sides", "4:1", [((.68, 1.2, 1.15), (.1, 1, 0), .24, 90)], "both"),
    ("tail-low", "rear mesh, middle", "8:1", [((0, .620, 2.5), (0, 0, 1), .44, 0)]),
    ("bumper-rear", "rear bumper beside the exhaust, both sides", "4:1", [((.68, .365, 2.4), (.2, 0, 1), .001, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
