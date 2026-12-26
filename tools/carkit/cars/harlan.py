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

SCREEN = outline([(-.4, .985), (.40, .992), (.65, 1.015), (.725, 1.045), (.672, 1.175), (.600, 1.280), (.52, 1.308), (.28, 1.325), (-.4, 1.330)], r=.05)
WINDOW = outline([(-.46, 1.025), (-.32, 1.095), (-.10, 1.205), (.10, 1.275), (.34, 1.305), (.68, 1.292), (.95, 1.215), (1.17, 1.115), (1.13, 1.062), (.95, 1.045), (.45, 1.030)], r=.014)
PILLARS = [outline([(.635, .8), (.700, .8), (.690, 1.5), (.625, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .32, .95
REAR = outline([(-.4, .96), (.42, .98), (.51, 1.06), (.55, 1.46), (.50, 1.62), (-.4, 1.70)], r=.05)


def shape():
    lower = lower_body([
        (-2.45, .17, .66, .84, .21, .87, .36, .88, .56, .75, .77, .805),
        (-2.05, .16, .74, .91, .20, .930, .38, .925, .62, .775, .840, .885),
        (-1.72, .16, .74, .925, .20, .940, .40, .940, .66, .78, .875, .925),
        (-1.36, .16, .74, .93, .20, .945, .42, .940, .70, .78, .905, .955),
        (-.92, .16, .76, .895, .20, .895, .42, .890, .70, .785, .935, .985),
        (-.45, .16, .78, .890, .20, .880, .42, .880, .70, .80, .965, 1.010),
        (.10, .16, .80, .890, .20, .876, .42, .880, .70, .805, .985, 1.010),
        (.55, .16, .80, .900, .20, .886, .42, .896, .71, .805, .995, 1.010),
        (.95, .16, .78, .920, .21, .925, .44, .930, .74, .815, 1.008, 1.020),
        (1.36, .17, .74, .93, .22, .950, .46, .950, .76, .81, 1.015, 1.045),
        (1.80, .20, .72, .91, .28, .935, .48, .935, .75, .80, 1.010, 1.062),
        (2.65, .26, .70, .87, .34, .890, .52, .890, .72, .77, .985, 1.060)], crown=2.8, edge=.45)
    fender = tubes([(.67, .640, -2.05, .165), (.705, .700, -1.72, .195), (.715, .725, -1.34, .207), (.705, .75, -.95, .180), (.69, .79, -.45, .14)])
    haunch = tubes([(.70, .84, .50, .13), (.715, .810, .92, .182), (.725, .785, 1.34, .215), (.715, .760, 1.80, .197), (.68, .74, 2.20, .165)])
    front = nose_face([(.05, -2.18), (.16, -2.27), (.30, -2.305), (.46, -2.315), (.62, -2.32), (.74, -2.31), (.82, -2.22), (.92, -1.95), (1.1, -1.4)], .30, 2.6, .92)
    rear = tail_face([(.10, 2.30), (.25, 2.42), (.42, 2.49), (.58, 2.505), (.70, 2.470), (.80, 2.455), (.95, 2.475), (1.05, 2.50), (1.2, 2.4)], .15, 2.8, .92)
    cabin = cabin_body([
        (-.84, .945, .74, .008, .80, .880), (-.58, 1.070, .715, .020, .80, .960), (-.24, 1.235, .665, .045, .795, .992), (.08, 1.345, .620, .056, .788, 1.002),
        (.35, 1.378, .605, .062, .782, 1.008), (.65, 1.368, .600, .066, .775, 1.012), (1.05, 1.300, .585, .062, .755, 1.020), (1.45, 1.195, .560, .050, .720, 1.020), (1.80, 1.090, .53, .03, .68, 1.00), (2.10, .98, .46, .02, .58, .93)],
        front=(.30, .7, .30), rear=(.90, .7, .14), rail=.30, crown=2.6)

    def before(p, d):
        # Hard shoulder line that breaks at the door and rises over the rear wheel; a raised bonnet middle.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        side = np.clip((x - .6) / .1, 0, 1)
        k = smooth_step((z + .95) / .25) * (1 - smooth_step((z - .75) / .35)) * side
        d = d + .024 * k * np.clip(1 - np.abs(y - .60 - .05 * z) / .17, 0, 1) - .008 * k * np.exp(-((y - .845 - .03 * z) / .022) ** 2)
        edge = .40 + .11 * (z + 1.6)
        step = smooth_step((edge - x) / .05) * smooth_step((z + 2.25) / .35) * (1 - smooth_step((z + .85) / .25)) * np.clip((y - .65) / .08, 0, 1)
        return d - .020 * step

    return whole_body(lower, [(fender, .05), (haunch, .06)], front, rear, cabin, WHEELS, lips=(.014, .014), before=before, nose_k=.05, tail_k=.03)


LAMP, LAMP_WAY = (.700, .735, -2.085), (.42, .28, -.86)
LAMP_LINE = [(-.165, -.045), (-.030, -.012), (.090, .035), (.175, .062), (.180, .020), (.130, -.040), (.010, -.060), (-.150, -.075)]
BARS = (.500, .585, .670)


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.55), (1.08, 1.5, 2.65), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.0) & (n[:, 1] > .2) & (v[:, 0] < .66))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # A very large opening with a bumper bar, brake ducts outside.
    s.patch("mask", outline([(-.4, .770), (.46, .745), (.545, .690), (.555, .560), (.60, .420), (.64, .245), (-.4, .235)], r=.025), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .745), (.44, .722), (.520, .675), (.525, .560), (.505, .520), (-.4, .510)], r=.02), FRONT, front, .085, source="mask")
    s.inlet("mouth_low", outline([(-.4, .425), (.53, .425), (.590, .285), (.57, .265), (-.4, .260)], r=.015), FRONT, front, .075, source="mask")
    s.inlet("duct", outline([(.665, .500), (.840, .560), (.880, .540), (.870, .330), (.850, .275), (.690, .265), (.680, .38)], r=.016), FRONT, front, .06, "MESH", "TRIM_GLOSS", lip=.012, lip_material="CARBON_FIBER")
    s.patch("lip", outline([(-.4, .210), (.80, .210), (.95, .230), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    up = from_above(.5, .25)
    # Extractor in the bonnet with louvres.
    s.inlet("vent", outline([(-.4, -1.56), (.27, -1.54), (.305, -1.50), (.325, -1.12), (.29, -1.09), (-.4, -1.11)], r=.02), TOP, up, .045, "BLACK", "CARBON_FIBER", lip=.022, lip_material="CARBON_FIBER")
    for sgn, z in ((1, -.98), ):
        s.inlet("nostril", outline([(.44, z), (.57, z + .02), (.58, z + .055), (.45, z + .035)], r=.008), TOP, up, .03, "BLACK", "TRIM_GLOSS")
    behind = lambda v, n: (v[:, 2] > 2.05) & (n[:, 2] > -.1)
    s.patch("panel", outline([(-.4, .930), (.70, .930), (.765, .915), (.770, .785), (.74, .755), (-.4, .750)], r=.018), FRONT, behind, "TRIM_GLOSS")
    bars = lambda a, b: np.min([np.maximum(np.abs(a - x - .10 * (b - .84)) - .028, np.abs(b - .842) - .066) for x in BARS], axis=0)
    s.take("tail_light", "panel", bars, FRONT, None, "TAILLIGHT")
    s.patch("under", outline([(-.4, .440), (.42, .440), (.50, .405), (.76, .405), (.95, .46), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "TRIM_GLOSS")
    s.patch("sill", outline([(-1.0, .05), (-1.0, .232), (.98, .245), (.98, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    # Twin stripes nose to tail and a pair low on the doors.
    stripes = lambda a, b: np.abs(np.abs(a) - .175) - .125
    s.patch("stripe", stripes, TOP, lambda v, n: (n[:, 1] > .12) & (v[:, 1] > .5), "BODYPAINT_SECOND")
    s.patch("stripe_tail", stripes, FRONT, lambda v, n: (np.abs(n[:, 2]) > .3) & (v[:, 1] > .2) & (v[:, 1] < 1.08), "BODYPAINT_SECOND")
    low = lambda a, b: np.maximum(np.minimum(np.abs(b - .345) - .026, np.abs(b - .294) - .009), np.abs(a) - .955)
    s.patch("stripe_side", low, SIDE, right_side(.55, .3), "BODYPAINT_SECOND")
    both = ["paint", "stripe"]
    lid = outline([(-.4, -2.16), (.40, -2.13), (.54, -2.00), (.60, -1.60), (.68, -.86), (.70, -.68), (-.4, -.80)], r=.04)
    s.lines([(lid, TOP, up)], both)
    door = outline([(-.56, .28), (-.62, .52), (-.62, .82), (-.56, 1.03), (-.25, 1.45), (.60, 1.45), (.675, 1.05), (.735, .84), (.71, .52), (.60, .28)], r=.035)
    s.gap(["paint", "side", "stripe_side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.298))
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .80), (-1.86, .66), (-2.5, .60)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1)), (outline([(1.72, .84), (1.82, .66), (2.7, .60)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.hypot(a - 1.36, b - .915) - .075, SIDE, .003, where=side)
    boot = outline([(-.4, 1.76), (.50, 1.68), (.62, 1.74), (.68, 2.10), (.66, 2.41), (-.4, 2.43)], r=.04)
    s.lines([(boot, TOP, from_above(.9, .3))], both)
    s.lines([(outline([(-.4, .700), (.80, .700), (.95, .72)], open_end=True), FRONT, behind)], ["paint", "stripe_tail"])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.395), (.50, -2.375), (.80, -2.24), (.945, -2.04), (.955, -1.80)], .150, .014, -1.60))
    half.append(side_plate([(-2.05, .150), (-1.80, .150), (-1.78, .29), (-1.86, .32), (-1.98, .25)], .950, .008, "CARBON_FIBER", .002))
    # Honeycomb depth: bars behind the mesh edge, and our badge standing off centre in the grille.
    whole += slats((-.50, .560, -2.262), (.50, .700, -2.270), 4, .014, "TRIM_GLOSS", 0, bow=.03)
    whole += slats((-.52, .300, -2.235), (.52, .390, -2.255), 3, .014, "TRIM_GLOSS", 0, bow=.03)
    half += lamp_blocks(field, (.785, .425, -2.2), (.30, 0, -1), [(-.045, .012), (.030, .030)], (.050, .022), deep=.030, r=.006)
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .015), (.74, .036), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.085, -.040), (-.020, -.030)], (.050, .032), deep=.022, r=.010)
    for k in range(3):
        x = .050 + .038 * k
        half.append(light_strip(field, LAMP, LAMP_WAY, [(x - .012, -.034 + .012 * k), (x + .010, .008 + .012 * k)], size=.007, deep=.008))
    half += mirror_unit((.985, 1.090, -.400), (.215, .130, .090), (.80, 1.03, -.40), shell="TRIM_GLOSS", arm="TRIM_GLOSS", toe=9)
    half += handle(field, .50, .900, length=.18)
    whole += wiper(field, (-.42, -.71), (.20, -.55)) + wiper(field, (.18, -.77), (.62, -.34))
    whole += slats((-.29, .955, -1.505), (.29, .985, -1.150), 6, .050, "CARBON_FIBER", 12, thick=.006)
    half += pins(field, [(.40, -2.02)])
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
        half += pipe((x, .310, 2.520), .052, .18)
    a, b = tail_floor(1.75, 2.49, .165, .34, .46, (.10, .24, .38))
    half, whole = half + a, whole + b
    # One wing plane on short swan posts.
    whole += two_part_wing(.80, 1.275, 2.140, .270, .0, 8, 0, sag=.006, sweep_back=.04)
    half.append(side_plate([(2.12, 1.215), (2.42, 1.205), (2.46, 1.26), (2.45, 1.345), (2.20, 1.315), (2.13, 1.28)], .812, .010, "CARBON_FIBER", .003))
    half.append(side_plate([(2.12, 1.045), (2.33, 1.035), (2.31, 1.14), (2.36, 1.285), (2.20, 1.285), (2.14, 1.16)], .54, .016, "CARBON_FIBER", .004))
    from ..solid import tube
    whole.append(tube([(0, 1.365, .90), (0, 1.41, 1.01)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .257, FZ, FT, .205), (RR, RW, .257, RZ, RT, .190), "fork7", lock=False, bolts_n=5, dishes=(.028, .050))


EYE = (-.38, 1.190, .400)
WHEEL_AT, WHEEL_TILT = (-.38, .955, -.080), 22


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.78, 1.48), "floor": .22, "floor_x": .78, "belt": 1.008, "tunnel": (.125, .47), "back": 1.24, "face": -.31,
        "pillar": [(.775, 1.005, -.54), (.730, 1.080, -.38), (.688, 1.165, -.20), (.645, 1.255, .00), (.615, 1.312, .17)], "pedals": (.37, -.60),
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

EMBLEMS = [("BADGE_DECAL", (0, .842, 2.52), (0, 0, 1), .085, 0), ("SCRIPT_DECAL", (.90, .80, -.76), (1, .1, 0), .13, 0), ("SCRIPT_DECAL", (-.90, .80, -.76), (-1, .1, 0), .13, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.278, .00, .94), lid=(.90, -1.80, .50), lid2=(1.0, -.90, .50), nose=(.785, -2.27, .52), nose_way=(0, .7, -.7), mouth=(.468, -2.35, .32), bumper=(.78, .592, -2.14, .165), arch=(.90, .90, -1.36, .24), behind=(.93, .70, -.74, .20), behind2=(.93, .58, -.74, .18),
    number=(.66, -.34, .30), door=(.62, .24, .56), top=(.955, .02, .54), low=(.415, .05, .62), skirt=(.204, 0, .34), window=(1.135, .87, .18, -14), roof=(1.37, .48, .44), rail=(.655, 1.330, .32, .50), flank=(.56, .845, .15), flank2=(.92, .90, .18), haunch=(.90, .95, 1.66, .34), corner=(.62, 2.00, .001),
    glass=(1.27, 1.10, .66), deck=(1.075, 2.0, .60), tail=(.965, 2.49, .60), plate=(.580, 2.50, .44), tail_side=(.80, .575, 2.4, .20), wing=(1.285, 2.27, .60), flap=(1.27, 2.28, .90), flap_way=(0, -.55, .83), endplate=(.83, 1.270, 2.30, .20), mirror=(.985, 1.090, -.48, .14)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("haunch-back", "wing-flap", "lid-top")] + [
    ("lid-side", "bonnet beside the vent, both sides", "4:1", [((.46, 1.0, -1.32), (.1, 1, -.1), .20, 0)], "both"),
    ("haunch-back", "rear bumper side, both sides", "4:1", [((1, .52, 2.10), (1, 0, .2), .28, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .502, .22), (1, 0, 0), .34, 0)], "both"),
]
