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
WHEELS = ((FZ, FR, .366, 1.02), (RZ, RR, .380, 1.03))

SCREEN = outline([(-.4, .752), (.30, .756), (.60, .763), (.765, .775), (.735, .830), (.665, .930), (.585, 1.030), (.545, 1.062), (.40, 1.078), (-.4, 1.088)], r=.02)
WINDOW = outline([(-.86, .745), (-.62, .875), (-.43, .967), (-.20, 1.052), (0, 1.070), (.17, 1.055), (.55, .985), (.94, .905), (.90, .882), (.40, .822), (-.22, .772)], r=.02)
PILLARS = [outline([(.385, .7), (.425, .7), (.175, 1.2), (.135, 1.2)])]
SCREEN_BACK, SCREEN_LOW = -.1, .70
REAR = outline([(-.4, .50), (.34, .52), (.42, .58), (.40, .95), (.33, 1.12), (-.4, 1.16)], r=.04)


def shape():
    z = [-2.50, -2.30, -2.10, -1.75, -1.335, -.95, -.50, 0, .50, .90, 1.335, 1.75, 2.10, 2.40]
    lower = lines_body(
        z, (0, .10),
        ([.62, .68, .74, .78, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.84, .89, .935, .965, .97, .935, .935, .95, .965, .975, .985, .975, .935, .87], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.83, .885, .935, .968, .975, .925, .885, .878, .905, .955, .990, .978, .93, .86], [.27, .29, .32, .34, .36, .36, .35, .34, .36, .39, .43, .46, .48, .50]),
        ([.80, .860, .912, .955, .965, .910, .872, .866, .900, .950, .985, .968, .915, .84], [.33, .36, .41, .47, .52, .54, .55, .55, .57, .59, .60, .60, .59, .58]),
        ([.71, .765, .825, .885, .905, .872, .846, .842, .865, .905, .930, .912, .86, .79], [.375, .415, .475, .575, .655, .675, .685, .695, .715, .735, .750, .740, .70, .66]),
        ([.57, .61, .665, .725, .745, .750, .760, .765, .765, .775, .785, .770, .73, .67], [.405, .455, .530, .645, .725, .735, .738, .755, .785, .825, .855, .840, .785, .73]),
        ([.38, .41, .440, .470, .500, .540, .58, .60, .60, .60, .60, .59, .56, .52], [.420, .490, .565, .655, .720, .755, .765, .785, .815, .855, .885, .870, .815, .76]),
        ([.19, .20, .215, .23, .24, .26, .28, .30, .30, .30, .30, .30, .28, .26], [.428, .522, .600, .675, .728, .765, .785, .805, .835, .870, .890, .875, .825, .77]),
        (0, [.430, .530, .607, .680, .732, .768, .79, .81, .84, .872, .890, .876, .828, .775]))
    front = nose_face([(.05, -2.20), (.14, -2.31), (.25, -2.365), (.34, -2.372), (.42, -2.345), (.50, -2.27), (.60, -2.05), (.75, -1.7)], .40, 2.3, .95)
    rear = tail_face([(.10, 2.02), (.25, 2.12), (.40, 2.19), (.55, 2.225), (.68, 2.25), (.78, 2.24), (.95, 2.1)], .30, 2.6, .95)
    cabin = cabin_body([
        (-1.62, .60, .76, .008, .80, .58), (-1.39, .742, .74, .010, .80, .69), (-1.00, .918, .705, .030, .805, .735), (-.62, 1.078, .640, .058, .800, .758), (-.28, 1.150, .595, .074, .790, .772),
        (.05, 1.166, .575, .080, .780, .790), (.40, 1.138, .558, .078, .755, .810), (.80, 1.068, .52, .068, .700, .835), (1.20, .990, .465, .052, .620, .835), (1.60, .918, .39, .035, .53, .80), (2.10, .835, .28, .02, .40, .70)],
        front=(0, .7, .46), rear=(.45, .8, .30), rail=.2)
    # The door runs inwards to the side intake, whose rear edge stands out like a blade.
    scoop = outline([(-.62, .560), (-.30, .672), (.25, .722), (.70, .752), (.815, .735), (.825, .640), (.745, .500), (.560, .365), (.30, .300), (-.10, .292), (-.45, .37)], r=.03)
    ramp = lambda p: smooth_step((p[:, 2] + .60) / 1.15)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.06, tail_k=.035, cabin_k=.03, marks=[
        hollow(scoop, SIDE, .105, ramp, .045), arch(FZ, FR, .40, .015, .065, flank), arch(RZ, RR, .41, .015, .065, flank),
        # Folds along the front wing, over the haunch and across the tail.
        crest([(.62, -2.02), (.735, -1.70), (.765, -1.335), (.745, -.90)], TOP, .012, .16, .06, lambda p: (p[:, 1] > .5) * 1.0),
        crest([(.70, .800), (1.00, .845), (1.335, .862), (1.80, .825), (2.10, .775)], SIDE, .012, .15, .06, flank)])


LAMP, LAMP_WAY = (.700, .530, -2.02), (.42, .55, -.72)
LAMP_LINE = [(.200, -.108), (.129, -.018), (.051, .040), (-.049, .082), (-.151, .108), (-.215, .112), (-.246, .077), (-.248, .005), (-.214, -.067), (-.170, -.125), (-.123, -.183), (-.088, -.190), (-.112, -.150), (-.133, -.109), (-.116, -.080), (-.060, -.080), (.042, -.099), (.120, -.118)][::-1]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.3, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .8) & (n[:, 1] > .2) & (v[:, 0] < .5))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.008), .42)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # Nose: a low mouth that sweeps up into the outer inlets.
    s.patch("mask", outline([(-.4, .238), (.262, .243), (.354, .301), (.454, .366), (.571, .431), (.681, .460), (.765, .462), (.788, .440), (.765, .395), (.752, .350), (.727, .306), (.712, .235), (.708, .150), (.72, .05), (-.4, .05)], r=.012), FRONT, front, "CARBON_FIBER")
    s.inlet("mouth", outline([(-.4, .222), (.27, .226), (.335, .205), (.300, .142), (-.4, .138)], r=.012), FRONT, front, .07, source="mask")
    s.inlet("cheek", outline([(.500, .290), (.620, .358), (.725, .385), (.735, .350), (.705, .290), (.685, .165), (.545, .145), (.52, .22)], r=.015), FRONT, front, .07, source="mask")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.315), (.22, -2.290), (.38, -2.225), (.455, -2.15), (.541, -1.99), (.600, -1.72), (.650, -1.48), (.74, -1.20), (.80, -1.05), (-.4, -1.05)], r=.03)
    s.lines([(lid, TOP, up), (outline([(-.4, .425), (.235, .420), (.320, .345), (.250, .262), (-.4, .258)], r=.02), FRONT, front, .003)])
    s.patch("lid_dark", outline([(-.4, -2.10), (.225, -2.085), (.275, -2.03), (.375, -1.80), (.470, -1.62), (.555, -1.40), (.66, -1.20), (.76, -1.05), (-.4, -1.05)], r=.015), TOP, up, "BODYPAINT_SECOND")
    s.inlet("radiator", outline([(.045, -1.86), (.335, -1.80), (.400, -1.60), (.385, -1.535), (.045, -1.60)], r=.015), TOP, up, .05, "BLACK", "CARBON_FIBER", source="lid_dark")
    s.patch("gill", outline([(.665, -1.62), (.655, -1.42), (.675, -1.17), (.745, -1.10), (.785, -1.29), (.815, -1.47), (.76, -1.56)], r=.015), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), "CARBON_FIBER")
    for k in range(4):
        z = -1.51 + .085 * k
        s.inlet("gill%d" % k, outline([(.680, z), (.775 - .010 * k, z + .016), (.775 - .010 * k, z + .050), (.680, z + .034)], r=.006), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .025, "BLACK", "TRIM_GLOSS", source="gill")
    s.patch("roof_dark", outline([(-.4, -.90), (.70, -.90), (.500, -.50), (.462, -.20), (.448, .05), (.425, .50), (-.4, .52)], r=.02), TOP, lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .3), "BODYPAINT_SECOND")
    door = outline([(-.80, .24), (-.86, .50), (-.84, .72), (-.74, .87), (-.45, 1.25), (.20, 1.25), (.265, .90), (.33, .70), (.30, .45), (.20, .24)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.08))
    s.patch("channel", outline([(-.30, .672), (.10, .700), (.44, .724), (.706, .742), (.800, .735), (.808, .660), (.735, .520), (.600, .400), (.380, .318), (.080, .298), (.150, .345), (.195, .468), (.090, .600), (-.05, .650)], r=.02), SIDE, right_side(.6, -.6), "BODYPAINT_SECOND")
    s.inlet("scoop", outline([(.405, .705), (.735, .725), (.785, .665), (.715, .528), (.560, .405), (.330, .335), (.400, .470)], r=.03), SIDE, right_side(.6, -.8), .10, "MESH", "CARBON_FIBER", source="channel")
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
    whole.append(splitter([(0, -2.535), (.45, -2.48), (.80, -2.27), (.99, -2.00), (1.00, -1.80)], .098, .014, -1.60))
    half.append(side_plate([(-2.02, .098), (-1.80, .098), (-1.78, .20), (-1.98, .16)], 1.000, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.24, .255, .02), (-2.05, .275, .115), (-1.84, .36, .115), (-1.71, .50, .05)]), canard(field, [(-2.18, .375, .015), (-2.00, .392, .10), (-1.84, .455, .095), (-1.73, .56, .04)])]
    whole += slats((-.30, .165, -2.330), (.30, .205, -2.335), 2, .02, "TRIM_GLOSS", 10, bow=.08)
    # Front wheel wake: louvred plate behind the wheel.
    half.append(floor_plate([(1.00, -.86), (1.005, .70), (.98, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(-.915, .11), (-.70, .11), (-.775, .36), (-.80, .52), (-.88, .52)], .955, .008, "CARBON_FIBER", .002))
    half.append(side_plate([(.58, .11), (.88, .11), (.88, .30), (.80, .30)], .992, .007, "CARBON_FIBER", .002))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.185, .060), (-.125, .045), (-.065, .022)], (.036, .034), deep=.030, r=.015)
    half += [lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE), light_strip(field, LAMP, LAMP_WAY, [(.10, -.105), (.02, -.080), (-.06, -.062), (-.13, -.062), (-.150, -.100), (-.112, -.165)], size=.006)]
    half += mirror_unit((.965, .850, -.760), (.190, .105, .080), (.76, .775, -.86), shell="CARBON_FIBER", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -1.34), (.16, -.76))
    half += pins(field, [(.42, -2.12), (.50, -1.62), (.50, 1.36), (.50, 1.96)])
    whole.append(tow_hook((.45, .275, -2.36)))
    # Roof scoop and aerials.
    from ..field import mesh, smin as join, box, ellipsoid, moved
    from ..part import part
    pod = moved(ellipsoid((.140, .105, .44)), (0, 1.085, .46))
    v, f = mesh(lambda p: np.maximum(np.maximum(pod(p), field(p) - .20), .20 - p[:, 2]), (-.18, 1.03, .19), (.18, 1.28, .92), .009)
    whole.append(part(v, f, "CARBON_FIBER"))
    whole.append(block((.17, .024, .006), "BLACK", .008, 2, (0, 1.180, .196)))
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
    whole += two_part_wing(.955, 1.105, 1.945, .300, .10, 4, 22)
    half.append(side_plate([(1.93, 1.065), (2.02, 1.005), (2.27, 1.005), (2.36, 1.06), (2.36, 1.178), (1.91, 1.170)], .965, .012, "CARBON_FIBER", .003))
    half.append(side_plate([(1.70, .800), (1.98, .790), (2.05, .95), (2.13, 1.105), (1.99, 1.115), (1.87, .96)], .44, .012, "CARBON_FIBER", .003))
    half.append(block((.05, .02, .16), "STEEL", .004, 1, (.435, 1.106, 2.06)))
    # Jack points and fuel filler.
    half += [placed(c_, (.80, .845, .92), rotation(x=-90, z=0)) for c_ in ()]
    return half, whole


def wheels():
    return wheel_set((FR, FW, .245, FZ, FT, .190), (RR, RW, .245, RZ, RT, .180), "race10", dishes=(.035, .070))


EYE = (-.335, .955, .165)
WHEEL_AT, WHEEL_TILT = (-.335, .775, -.320), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.05, .95), "floor": .16, "floor_x": .74, "belt": .845, "tunnel": (.12, .36), "hip": (-.335, .285, .165), "back": .66, "recline": 28,
        "dash": [(-1.05, .765), (-.72, .815), (-.60, .812), (-.565, .785), (-.575, .70), (-.62, .665), (-.70, .60), (-1.05, .58)], "dash_width": .78, "pod": (.835, -.545, .150, .080),
        "panel": (.03, .640, -.530, .230, .200, -8, 24), "hoop": .52, "roof": 1.080, "rail": .52, "pillar": [(.765, .770, -1.10), (.730, .850, -.93), (.665, .945, -.72), (.600, 1.030, -.52), (.565, 1.068, -.38)],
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

EMBLEMS = [("BADGE_DECAL", (0, .545, -2.29), (0, .7, -.7), .050, 0), ("SCRIPT_DECAL", (.57, .728, 2.24), (.1, .1, 1), .20, 0)]
SPONSORS = [
    ("windscreen", "sun strip across the top of the windscreen", "8:1", [((0, 1.050, -.70), (0, .55, -.85), .90, 0)]),
    ("lid", "front lid, large field", "4:1", [((0, .64, -1.98), (0, 1, -.2), .42, 0)]),
    ("nose", "nose above the mouth", "8:1", [((0, .345, -2.36), (0, .1, -1), .42, 0)]),
    ("mouth", "small plate in the mouth", "4:1", [((0, .180, -2.35), (0, 0, -1), .16, 0)]),
    ("lamp-inside", "between lid and lamp, both sides", "1:1", [((.46, .56, -2.14), (.1, .8, -.6), .09, 0)], "both"),
    ("arch-front", "front wing ahead of the wheel, both sides", "4:1", [((.86, .64, -1.68), (.8, .6, -.1), .15, 0)], "both"),
    ("bumper-low", "bumper corner, below, both sides", "4:1", [((.80, .135, -2.22), (.5, 0, -.9), .16, 0)], "both"),
    ("wing-front", "front wing above the wheel, both sides", "4:1", [((.80, .73, -1.32), (.62, .78, 0), .20, 0)], "both"),
    ("wing-back", "behind the front wheel, both sides", "1:1", [((.90, .60, -.72), (1, .2, 0), .11, 0)], "both"),
    ("door-number", "door, start number field, both sides", "1:1", [((.86, .50, -.44), (1, 0, 0), .24, 0)], "both"),
    ("door-large", "door, large field, both sides", "4:1", [((.90, .262, .18), (1, 0, 0), .40, 0)], "both"),
    ("door-top", "door, below the window, both sides", "8:1", [((.86, .735, -.28), (1, .4, 0), .42, 4)], "both"),
    ("door-low", "door, lower edge, both sides", "8:1", [((.92, .245, -.34), (1, 0, 0), .46, 0)], "both"),
    ("skirt", "side skirt, both sides", "8:1", [((.95, .155, .0), (1, 0, 0), .46, 0)], "both"),
    ("channel", "dark channel before the intake, both sides", "4:1", [((.80, .66, .16), (1, .2, 0), .20, 4)], "both"),
    ("intake", "below the side intake, both sides", "1:1", [((.95, .395, .80), (1, 0, 0), .12, 0)], "both"),
    ("window", "rear side window, both sides", "4:1", [((.62, .93, .56), (1, .5, .1), .16, -12)], "both"),
    ("roof", "roof, front part", "4:1", [((0, 1.16, -.10), (0, 1, 0), .40, 0)]),
    ("roof-side", "above the side window, both sides", "8:1", [((.57, 1.105, -.02), (.8, .7, 0), .36, 0)], "both"),
    ("scoop", "sides of the roof scoop, both sides", "4:1", [((.10, 1.185, .52), (.7, .7, 0), .14, 0)], "both"),
    ("haunch-top", "rear wing above the wheel, both sides", "4:1", [((.93, .84, 1.30), (.75, .65, 0), .44, 0)], "both"),
    ("haunch-back", "rear wing behind the wheel, both sides", "4:1", [((.95, .60, 1.87), (1, .1, .2), .20, 0)], "both"),
    ("shoulder", "engine deck, outside, both sides", "4:1", [((.66, .86, 1.55), (.2, 1, 0), .15, 0)], "both"),
    ("deck", "engine deck, rear edge", "8:1", [((0, .82, 2.05), (0, .97, .2), .56, 0)]),
    ("tail", "tail above the mesh", "8:1", [((0, .73, 2.25), (0, .1, 1), .62, 0)]),
    ("bumper-rear", "rear bumper below the mesh", "8:1", [((0, .368, 2.20), (0, -.1, 1), .40, 0)]),
    ("wing-main", "rear wing, upper side", "4:1", [((0, 1.12, 2.08), (0, 1, -.1), .70, 0)]),
    ("wing-flap", "rear wing flap, seen from behind", "8:1", [((0, 1.17, 2.28), (0, -.86, .5), .60, 0)]),
    ("endplate", "end plates of the rear wing, both sides", "4:1", [((.975, 1.09, 2.14), (1, 0, 0), .34, 0)], "both"),
    ("mirror", "door mirrors, both sides", "4:1", [((.965, .850, -.83), (0, .1, -1), .11, 0)], "both"),
]
