"""Harlan S500: big front-engined coupe with a supercharged V8 and stripes. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, handle, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Harlan S500", "harlan-s500", "v8super"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 16
FZ, RZ = -1.360, 1.360
FR = RR = .355
FT, RT = .795, .785
FW, RW = .295, .315
WHEELS = ((FZ, FR, .380, .99), (RZ, RR, .380, .99))

SCREEN = outline([(-.4, .985), (.45, .985), (.70, .985), (.775, 1.000), (.73, 1.090), (.665, 1.210), (.615, 1.285), (.575, 1.318), (.30, 1.340), (-.4, 1.346)], r=.018)
WINDOW = outline([(-.50, .995), (-.30, 1.115), (-.08, 1.235), (.08, 1.290), (.34, 1.310), (.62, 1.285), (.95, 1.205), (1.20, 1.118), (1.17, 1.088), (.95, 1.056), (.55, 1.022), (.10, 1.000)], r=.012)
PILLARS = [outline([(.590, .8), (.740, .8), (.700, 1.5), (.575, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .32, .95
REAR = outline([(-.4, .96), (.42, .98), (.51, 1.06), (.55, 1.46), (.50, 1.62), (-.4, 1.70)], r=.05)


def shape():
    z = [-2.55, -2.30, -2.10, -1.75, -1.36, -.95, -.45, .10, .55, .95, 1.36, 1.80, 2.15, 2.60]
    lower = lines_body(
        z, (0, .15),
        ([.60, .68, .74, .78, .78, .80, .82, .84, .84, .82, .78, .76, .72, .68], [.15, .15, .15, .15, .15, .15, .15, .15, .15, .15, .16, .17, .19, .21]),
        ([.82, .88, .915, .935, .940, .915, .905, .905, .905, .925, .940, .925, .91, .88], [.20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .22, .24, .25, .26]),
        ([.82, .885, .925, .945, .948, .918, .893, .888, .898, .935, .952, .938, .92, .89], [.34, .36, .38, .40, .42, .40, .39, .39, .39, .41, .44, .45, .45, .45]),
        ([.79, .87, .915, .945, .952, .918, .893, .888, .898, .938, .957, .942, .92, .885], [.50, .53, .56, .64, .71, .68, .66, .66, .67, .70, .755, .74, .72, .70]),
        ([.72, .80, .86, .915, .932, .912, .902, .902, .902, .922, .940, .925, .90, .86], [.60, .64, .685, .78, .845, .865, .880, .885, .895, .915, .945, .945, .93, .91]),
        ([.60, .67, .735, .785, .812, .825, .830, .830, .825, .820, .815, .80, .78, .74], [.645, .690, .740, .835, .903, .940, .965, .980, .992, 1.012, 1.035, 1.045, 1.035, 1.01]),
        ([.40, .44, .48, .52, .56, .60, .64, .67, .68, .68, .67, .65, .62, .60], [.68, .728, .787, .862, .912, .950, .972, .990, .998, 1.010, 1.035, 1.062, 1.058, 1.030]),
        ([.20, .22, .24, .26, .28, .30, .32, .335, .34, .34, .335, .325, .31, .30], [.695, .742, .820, .903, .950, .974, .990, 1.0, 1.008, 1.018, 1.041, 1.070, 1.068, 1.040]),
        (0, [.698, .745, .823, .907, .953, .977, .994, 1.003, 1.010, 1.020, 1.042, 1.071, 1.070, 1.042]))
    front = nose_face([(.10, -2.20), (.175, -2.318), (.22, -2.312), (.30, -2.275), (.45, -2.288), (.56, -2.302), (.690, -2.302), (.745, -2.258), (.79, -2.215), (.86, -2.15), (1.0, -2.08)], .42, 2.9, .92)
    rear = tail_face([(.10, 2.24), (.20, 2.38), (.32, 2.44), (.48, 2.468), (.62, 2.462), (.72, 2.390), (.84, 2.372), (.97, 2.395), (1.04, 2.415), (1.2, 2.37)], .33, 3.0, .92)
    cabin = cabin_body([
        (-.92, .940, .760, .008, .84, .870), (-.68, 1.050, .738, .015, .835, .935), (-.36, 1.225, .682, .032, .828, .965), (-.08, 1.348, .636, .040, .820, .980), (.22, 1.390, .612, .050, .812, .988),
        (.56, 1.388, .604, .054, .805, .996), (.95, 1.335, .588, .055, .788, 1.008), (1.35, 1.238, .562, .050, .748, 1.028), (1.74, 1.122, .530, .030, .68, 1.030), (2.02, 1.01, .46, .02, .58, .96)],
        front=(.25, .7, .24), rear=(.90, .7, .14), rail=.36, crown=2.7, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .60) * 1.0
    back = lambda p: np.clip((p[:, 2] - 1.85) / .15, 0, 1)
    press = outline([(-1.00, .44), (-.85, .72), (-.20, .74), (.55, .76), (.90, .66), (.80, .52), (.10, .42), (-.70, .38)], r=.08)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.016, .016), nose_k=.026, tail_k=.030, cabin_k=.02, marks=[
        hollow(press, SIDE, .017, None, .18), arch(FZ, FR, .418, .018, .055, flank), arch(RZ, RR, .418, .018, .055, flank),
        # Folds: the line through the door handle that climbs over the haunch, the one low on the door, the raised bonnet and the wings.
        crest([(-1.25, .880), (-.70, .862), (.30, .858), (.75, .890), (1.30, .960), (2.10, .985)], SIDE, .016, .16, .05, flank),
        crest([(-.90, .355), (-.20, .385), (.50, .450), (.95, .555)], SIDE, .014, .10, .06, flank),
        crest([(.33, -2.24), (.42, -1.95), (.50, -1.50), (.60, -.90)], TOP, .014, .12, .05, top),
        crest([(.78, -1.85), (.835, -1.45), (.845, -1.05), (.835, -.75)], TOP, .012, .10, .05, top),
        crest([(.55, .552), (.70, .580), (.83, .609), (.94, .636)], FRONT, .012, .07, .05, lambda p: np.clip((-1.6 - p[:, 2]) / .15, 0, 1)),
        crest([(-1.2, .640), (.55, .640), (.75, .650), (.88, .67)], FRONT, .010, .08, .05, back)])


LAMP, LAMP_WAY = (0.8103, 0.7158, -2.0374), (0.42, 0.28, -0.86)
LAMP_LINE = [(0.236, -0.020), (0.020, 0.030), (-0.246, 0.092), (-0.217, 0.030), (-0.151, -0.059), (0.000, -0.084), (0.128, -0.102), (0.165, -0.092)]
BARS = (.500, .585, .670)


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.55), (1.08, 1.5, 2.65), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.0) & (n[:, 1] > .2) & (v[:, 0] < .66))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # The big mouth: net above and below a broad bumper bar, a coloured lip under it. Slots with amber lamps and black blades round the ducts outside.
    s.patch("lip", outline([(-.4, .176), (.42, .178), (.50, .168), (.80, .180), (.885, .205), (.925, .28), (1.0, .32), (1.0, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    s.patch("mask", outline([(-.4, .706), (.22, .703), (.40, .692), (.460, .661), (.550, .560), (.507, .455), (.438, .292), (.430, .245), (-.4, .240)], r=.010), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .690), (.22, .687), (.385, .678), (.446, .648), (.524, .562), (.505, .527), (.31, .527), (-.4, .538)], r=.012), FRONT, front, .075, source="mask")
    s.inlet("mouth_low", outline([(-.4, .388), (.24, .388), (.466, .394), (.432, .262), (.30, .258), (-.4, .252)], r=.010), FRONT, front, .07, source="mask")
    s.patch("blade", outline([(.640, .386), (.585, .312), (.452, .288), (.430, .268), (.424, .205), (.49, .170), (.54, .222), (.80, .230), (.838, .260), (.878, .424), (.66, .394)], r=.004), FRONT, front, "TRIM_GLOSS")
    s.inlet("duct", outline([(.670, .385), (.858, .413), (.822, .268), (.628, .256)], r=.010), FRONT, front, .05, source="blade")
    s.patch("slot", outline([(.551, .457), (.784, .507), (.896, .526), (.880, .424), (.700, .398), (.527, .380)], r=.006), FRONT, front, "TRIM_GLOSS")
    s.patch("amber", outline([(.654, .453), (.817, .468), (.829, .433), (.637, .413)], r=.006), FRONT, front, "LIGHT_AMBER", source="slot")
    up = from_above(.5, .25)
    # Extractor in the raised bonnet with louvres.
    s.inlet("vent", outline([(-.4, -1.90), (.185, -1.88), (.215, -1.84), (.225, -1.29), (.195, -1.25), (-.4, -1.25)], r=.02), TOP, up, .035, "BLACK", "CARBON_FIBER", lip=.014, lip_material="CARBON_FIBER")
    behind = lambda v, n: (v[:, 2] > 2.05) & (n[:, 2] > -.1)
    s.patch("panel", outline([(-.4, .930), (.70, .930), (.765, .915), (.770, .785), (.74, .755), (-.4, .750)], r=.018), FRONT, behind, "TRIM_GLOSS")
    bars = lambda a, b: np.min([np.maximum(np.abs(a - x - .10 * (b - .84)) - .028, np.abs(b - .842) - .066) for x in BARS], axis=0)
    s.take("tail_light", "panel", bars, FRONT, None, "TAILLIGHT")
    s.patch("under", outline([(-.4, .440), (.42, .440), (.50, .405), (.76, .405), (.95, .46), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "TRIM_GLOSS")
    s.inlet("tunnel", outline([(-.4, .405), (.40, .405), (.455, .235), (-.4, .235)], r=.02), FRONT, behind, .07, "BLACK", "CARBON_FIBER", source="under")
    s.patch("sill", outline([(-1.0, .05), (-1.0, .232), (.98, .245), (.98, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    # Twin stripes nose to tail and a pair low on the doors.
    stripes = lambda a, b: np.abs(np.abs(a) - .118) - .098
    s.patch("stripe", stripes, TOP, lambda v, n: (n[:, 1] > .12) & (v[:, 1] > .5) & ((v[:, 2] < 2.1) | (v[:, 1] > .95)), "BODYPAINT_SECOND")
    s.patch("stripe_tail", stripes, FRONT, lambda v, n: ((n[:, 2] > .3) & (v[:, 1] > .93) & (v[:, 1] < 1.09)) | ((n[:, 2] < 0) & (v[:, 1] > .12) & (v[:, 1] < .30) & (v[:, 2] < -1.8)), "BODYPAINT_SECOND")
    course = lambda a, b: np.abs(b - np.interp(a, [-.95, -.72, 0, .9], [.284, .336, .352, .370]))
    low = lambda a, b: np.maximum(np.maximum(.006 - course(a, b), course(a, b) - .034), np.abs(a) - .955)
    s.patch("stripe_side", low, SIDE, right_side(.55, .3), "BODYPAINT_SECOND")
    both = ["paint", "stripe"]
    lid = outline([(-.4, -2.19), (.25, -2.187), (.547, -2.155), (.64, -2.08), (.70, -1.85), (.74, -1.40), (.785, -.84), (.75, -.76), (-.4, -.88)], r=.03)
    s.lines([(lid, TOP, up)], both)
    door = outline([(-.69, .30), (-.71, .55), (-.715, .80), (-.68, .95), (-.45, 1.6), (.55, 1.6), (.60, 1.04), (.625, .90), (.585, .63), (.54, .42), (.50, .30)], r=.05)
    s.gap(["paint", "side", "stripe_side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.285))
    side = right_side(.55, .1)
    s.lines([(outline([(-1.60, .735), (-1.76, .738)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1)), (outline([(1.72, .84), (1.82, .66), (2.7, .60)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.hypot(a - 1.36, b - .915) - .075, SIDE, .003, where=side)
    boot = outline([(-.4, 1.76), (.50, 1.68), (.62, 1.74), (.68, 2.10), (.66, 2.41), (-.4, 2.43)], r=.04)
    s.lines([(boot, TOP, from_above(.9, .3))], both)
    s.lines([(outline([(-.4, .700), (.80, .700), (.95, .72)], open_end=True), FRONT, behind)], ["paint", "stripe_tail"])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.375), (.40, -2.355), (.62, -2.265), (.84, -2.09), (.945, -1.92), (.955, -1.80)], .145, .014, -1.60))
    half.append(side_plate([(-1.98, .150), (-1.76, .150), (-1.74, .33), (-1.80, .32), (-1.92, .23)], .950, .008, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .015), (.74, .036), (0, .040))))
    # Projector outside, three slanted light bars inside.
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.075, .002)], (.056, .056), deep=.030, r=.027)
    for a, c in (((.196, -.024), (.122, -.086)), ((.142, -.012), (.070, -.075)), ((.088, -.002), (.020, -.066))):
        half.append(light_strip(field, LAMP, LAMP_WAY, [a, c], size=.0105, deep=.008))
    half += mirror_unit((.978, 1.062, -.385), (.215, .130, .090), (.80, .965, -.36), shell="TRIM_GLOSS", arm="TRIM_GLOSS", toe=9)
    half += handle(field, .44, .855, length=.18)
    whole += wiper(field, (-.42, -.71), (.20, -.55)) + wiper(field, (.18, -.77), (.62, -.34))
    whole += slats((-.185, .880, -1.83), (.185, .957, -1.31), 9, .046, "CARBON_FIBER", 14, thick=.006, bow=-.012)
    half += pins(field, [(.463, -2.06)])
    half.append(floor_plate([(.945, -.95), (.952, 0), (.945, .95), (.70, .95), (.70, -.95)], .168, .014, "TRIM_GLOSS", .004))
    # Bezels round the bars.
    for x in BARS:
        c = on_surface(field, [(x, .842, 2.8)], (0, 0, -1), 0, 1.0)[0]
        for y in (-.024, .020):
            half.append(block((.050, .004, .008), "TRIM_GLOSS", .001, 1, (x + .10 * y, .842 + y, c[2])))
    # Filler-like medallion between the lamps.
    from ..cabin import turned
    c = on_surface(field, [(0, .842, 2.8)], (0, 0, -1), 0, 1.0)[0]
    whole.append(placed(turned(lathe([(-.01, .070), (.008, .069), (.012, .063), (.009, .058), (.009, 0)], "CHROME", 36, axis=2)), c))
    for x in (.545, .665):
        half += pipe((x, .315, 2.375), .052, .18)
    a, b = tail_floor(1.75, 2.46, .155, .265, .46, (.10, .24, .38))
    half, whole = half + a, whole + b
    # One wing plane on short swan posts.
    whole += two_part_wing(.80, 1.190, 1.960, .260, .0, 8, 0, sag=.008, sweep_back=.05)
    half.append(side_plate([(1.93, 1.228), (1.965, 1.100), (2.03, 1.075), (2.19, 1.080), (2.225, 1.110), (2.275, 1.255), (2.12, 1.232)], .812, .010, "CARBON_FIBER", .003))
    half.append(side_plate([(1.93, 1.03), (2.12, 1.03), (2.13, 1.12), (2.17, 1.200), (2.02, 1.200), (1.98, 1.12)], .54, .016, "CARBON_FIBER", .004))
    from ..solid import tube
    whole.append(tube([(0, 1.365, .90), (0, 1.41, 1.01)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .257, FZ, FT, .205), (RR, RW, .257, RZ, RT, .190), "seven", lock=False, bolts_n=5, dishes=(.028, .050))


EYE = (-.38, 1.190, .400)
WHEEL_AT, WHEEL_TILT = (-.38, .955, -.080), 22


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.78, 1.48), "floor": .22, "floor_x": .78, "belt": 1.008, "tunnel": (.125, .47), "back": 1.24, "face": -.31,
        "pillar": [(.775, 1.000, -.64), (.735, 1.085, -.48), (.690, 1.175, -.31), (.645, 1.265, -.13), (.615, 1.318, .04)], "pedals": (.37, -.60),
        "dash": [(-.82, .965), (-.47, 1.010), (-.34, 1.008), (-.300, .980), (-.300, .885), (-.330, .855), (-.370, .845), (-.385, .75), (-.45, .69), (-.82, .67)], "dash_width": .80,
        "cluster": (.968, -.315, .360, .124), "dials": [(-.118, 0, .056, "GAUGE_SPEED", "speed", 340, 240), (.118, 0, .056, "GAUGE_FACE", "rpm", 9000, 240)], "lcd": (0, .004, .104, .066), "ring": "CHROME", "cowl_power": 4.5,
        "screen": (.0, .800, -.360, .200, .105, 0, 14), "vents": [(-.072, .928, -.284, .096, 0), (.072, .928, -.284, .096, 0), (-.70, .930, -.286, .096, 0), (.70, .930, -.286, .096, 0)], "vent_ring": "CHROME",
        "keys": (0, .715, -.405, 5, .040, 25), "knobs": [(-.095, .715, -.402, .015, 25), (.095, .715, -.402, .015, 25)],
        "strip": [(.930, .070, "CARBON_FIBER"), (.890, .005, "CHROME")], "strip_x": (.15, .62), "strip_z": -.300,
        "console": [(-.42, .680), (-.28, .645), (-.05, .625), (.20, .615), (.46, .610)], "shifter": (-.075, "selector"), "controls": [(-.235, -.060, "toggle"), (-.235, -.020, "toggle"), (-.235, .020, "toggle"), (-.235, .060, "toggle"), (.01, 0, "red")], "cups": .11, "armrest": (.33, .24),
        "hip": (-.38, .475, .385), "racing_seats": True, "seat_back": "LEATHER", "cloth": "ALCANTARA", "cloth_edge": "LEATHER", "bench": (.470, .98), "door": (-.44, .56), "pillar_z": .68, "visor": (1.312, .150, 10), "mirror": ((0, 1.250, .020), (.24, .064), (6, -14), (0, .06, -.02)),
        "wheel": "flat", "wheel_radius": .184, "grip": "ALCANTARA_RIM", "wheel_keys": [(.055, -.050, "SWITCH_RED")], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "295/35 R20  315/30 R20"), "gauge": textures.dial(9000, 1000, 250, 7500, "x1000 rpm", face=(12, 14, 20), digits=1000, name="S500", accent=(60, 140, 255)), "gauge_speed": textures.dial(340, 40, 10, None, "km/h", face=(12, 14, 20), accent=(60, 140, 255)), "badge": textures.badge("HARLAN", "H", (16, 40, 120), (214, 216, 220), shape="shield"), "script": textures.script("S500", (232, 233, 236), (256, 64))}
LOOK = {"BODYPAINT": ((.010, .055, .34), .20, .18), "BODYPAINT_SECOND": ((.78, .79, .80), 0, .22), "RIM": ((.022, .022, .024), .75, .30), "STRIPE": ((.70, .71, .73), 0, .5), "CALIPER": ((.55, .012, .012), .2, .3), "BELT": ((.02, .07, .34), 0, .75), "STITCH": ((.05, .16, .60), 0, .8), "NEEDLE": ((.80, .82, .85), 0, .5, {"glow": (.4, .42, .45)})}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.55, rear_wheel_inertia=1.65, mass=1960, front_share=.56, cg_height=.520,
    body_inertia=[3050, 3230, 720], collision_size=[1.88, .66, 4.70], spring=[68000, 68000, 60000, 60000], damper=[5900, 5900, 5300, 5300], arb=[36000, 22000], static_camber=[-1.8, -1.4], camber_gain=[-15, -12], roll_center=[.05, .10], torsional_stiffness=24000, unsprung_mass=[46, 48],
    gears=[3.14, 2.05, 1.43, 1.10, .87, .68], final_drive=3.73, efficiency=.88, upshift_time=.09, downshift_time=.11, engine_inertia=.24, idle_rpm=750, redline_rpm=7500, rpm_points=[750, 1500, 2500, 3500, 5000, 6000, 6800, 7500, 7700], torque_points=[430, 620, 740, 810, 847, 815, 750, 690, 560],
    clutch_capacity=1350, engine_pumping_nm=62, drive="RWD", diff_power=.48, diff_coast=.24, diff_preload=55,
    brake_total=17000, brake_front=.64, asphalt_mu=1.24, curb_mu=1.02, load_sensitivity=.10, reference_load=4900, front_lat_grip=1.00, rear_lat_grip=1.02, rear_long_grip=1.16, axle_peak_slip=[.135, .135], axle_slide=[.94, .96], peak_slip_ratio=.13, front_relaxation=.29, rear_relaxation=.30,
    steering_lock_deg=36, aero_body_area=.84, aero_front_area=.36, aero_rear_area=.62, aero_side_area=2.0)

EMBLEMS = [("BADGE_DECAL", (0, .612, -2.36), (0, .1, -1), .085, 0), ("BADGE_DECAL", (0, .842, 2.40), (0, 0, 1), .085, 0), ("SCRIPT_DECAL", (.90, .80, -.76), (1, .1, 0), .13, 0), ("SCRIPT_DECAL", (-.90, .80, -.76), (-1, .1, 0), .13, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.285, -.12, .94), lid=(.98, -1.06, .40), lid2=(1.0, -.92, .40), nose=(.785, -2.21, .40), nose_way=(0, .7, -.7), mouth=(.460, -2.35, .36), bumper=(.72, .560, -2.14, .18), arch=(.90, .90, -1.36, .24), behind=(.93, .72, -.86, .17), behind2=(.93, .60, -.86, .17),
    number=(.67, -.48, .28), door=(.66, .02, .54), top=(.930, -.10, .54), low=(.435, -.06, .60), skirt=(.204, 0, .34), window=(1.125, .88, .18, -14), roof=(1.37, .48, .44), rail=(.655, 1.330, .28, .50), flank=(.60, .78, .18), flank2=(.92, .84, .18), haunch=(.90, .95, 1.66, .34), corner=(.62, 2.00, .001),
    glass=(1.27, 1.10, .66), deck=(1.075, 1.835, .60), tail=(.985, 2.42, .60), plate=(.560, 2.46, .44), tail_side=(.66, .545, 2.4, .20), wing=(1.205, 2.09, .60), flap=(1.19, 2.10, .90), flap_way=(0, -.55, .83), endplate=(.83, 1.160, 2.12, .20), mirror=(.978, 1.062, -.465, .14)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("haunch-back", "wing-flap", "lid-top")] + [
    ("lid-side", "bonnet beside the vent, both sides", "4:1", [((.40, 1.0, -1.45), (.1, 1, -.1), .24, 0)], "both"),
    ("haunch-back", "rear bumper side, both sides", "4:1", [((1, .52, 2.10), (1, 0, .2), .28, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .531, .16), (1, 0, 0), .34, 0)], "both"),
]
