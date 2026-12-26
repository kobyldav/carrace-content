"""Kaido GX-R: all-wheel drive coupe with a twin-turbo V6 and square shoulders. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Kaido GX-R", "kaido-gx-r", "v6turbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15
FZ, RZ = -1.390, 1.390
FR = RR = .356
FT, RT = .800, .800
FW, RW = .255, .285
WHEELS = ((FZ, FR, .378, .99), (RZ, RR, .378, .99))

SCREEN = outline([(-.4, .975), (.40, .982), (.66, 1.005), (.735, 1.035), (.680, 1.170), (.605, 1.275), (.52, 1.300), (.28, 1.315), (-.4, 1.320)], r=.05)
WINDOW = outline([(-.56, 1.010), (-.42, 1.090), (-.20, 1.205), (.02, 1.272), (.30, 1.288), (.62, 1.262), (.90, 1.190), (1.13, 1.090), (1.10, 1.050), (.95, 1.032), (.40, 1.015)], r=.012)
PILLARS = [outline([(.545, .8), (.600, .8), (.560, 1.5), (.505, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .25, .94
REAR = outline([(-.4, .86), (.42, .88), (.52, .96), (.56, 1.38), (.50, 1.54), (-.4, 1.62)], r=.05)


def shape():
    lower = lower_body([
        (-2.45, .15, .64, .82, .20, .85, .34, .85, .52, .68, .66, .690),
        (-2.05, .15, .72, .89, .20, .915, .36, .905, .58, .72, .755, .795),
        (-1.75, .15, .74, .915, .20, .935, .38, .925, .64, .74, .815, .850),
        (-1.39, .15, .74, .92, .20, .935, .40, .925, .70, .74, .870, .895),
        (-.95, .15, .76, .885, .20, .885, .40, .880, .70, .76, .905, .935),
        (-.45, .15, .78, .880, .19, .870, .40, .868, .70, .80, .945, .975),
        (.10, .15, .80, .880, .19, .866, .40, .866, .70, .805, .975, .995),
        (.55, .15, .80, .885, .19, .872, .40, .880, .70, .81, .995, 1.005),
        (.95, .15, .78, .910, .20, .915, .42, .920, .72, .83, 1.005, 1.020),
        (1.39, .16, .74, .920, .22, .940, .44, .935, .74, .83, 1.010, 1.040),
        (1.80, .20, .72, .905, .28, .925, .46, .915, .72, .80, .995, 1.045),
        (2.40, .26, .68, .86, .34, .880, .50, .870, .70, .76, .960, 1.025)], crown=2.6, edge=.35)
    fender = tubes([(.66, .600, -2.02, .165), (.700, .665, -1.70, .195), (.710, .700, -1.36, .205), (.70, .73, -1.00, .180), (.68, .78, -.50, .14)])
    haunch = tubes([(.70, .82, .45, .13), (.715, .800, .90, .180), (.725, .775, 1.36, .212), (.715, .745, 1.80, .195), (.67, .72, 2.10, .165)])
    front = nose_face([(.05, -2.24), (.16, -2.33), (.30, -2.365), (.46, -2.37), (.60, -2.345), (.70, -2.25), (.82, -2.0), (1.0, -1.5)], .40, 2.8, .92)
    rear = tail_face([(.10, 2.10), (.25, 2.20), (.42, 2.255), (.58, 2.27), (.75, 2.265), (.90, 2.255), (1.02, 2.26), (1.2, 2.1)], .20, 2.8, .92)
    cabin = cabin_body([
        (-.92, .905, .74, .008, .80, .870), (-.66, 1.040, .72, .020, .80, .955), (-.32, 1.205, .670, .045, .795, 1.005), (.0, 1.328, .625, .058, .788, 1.020),
        (.25, 1.366, .610, .066, .782, 1.028), (.55, 1.355, .605, .070, .772, 1.035), (.95, 1.285, .590, .066, .745, 1.040), (1.35, 1.175, .56, .050, .700, 1.030), (1.70, 1.065, .52, .03, .64, .99), (2.0, .96, .44, .02, .54, .92)],
        front=(.25, .7, .30), rear=(.80, .7, .16), rail=.35, crown=2.8)

    def before(p, d):
        # Folded flank: a crisp line along the door, bonnet with a raised middle.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        k = smooth_step((z + .95) / .25) * (1 - smooth_step((z - .75) / .35)) * np.clip((x - .6) / .1, 0, 1)
        d = d + .020 * k * np.clip(1 - np.abs(y - .56) / .16, 0, 1)
        edge = .42 + .10 * (z + 1.6)
        step = smooth_step((edge - x) / .035) * smooth_step((z + 2.25) / .4) * (1 - smooth_step((z + .85) / .3)) * np.clip((y - .65) / .08, 0, 1)
        return d - .014 * step

    return whole_body(lower, [(fender, .05), (haunch, .06)], front, rear, cabin, WHEELS, lips=(.013, .013), before=before, nose_k=.07, tail_k=.035)


LAMP, LAMP_WAY = (.700, .735, -1.965), (.45, .62, -.66)
LAMP_LINE = [(-.120, -.105), (-.020, -.125), (.075, -.090), (.120, .020), (.135, .150), (.080, .165), (.010, .060), (-.080, -.010)]
ROUND = [(.440, .800, .078), (.655, .800, .078)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.55), (1.08, 1.5, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.0) & (n[:, 1] > .2) & (v[:, 0] < .66))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # A trapezoid framed in black, with a cross member; fog lamp pockets outside.
    s.patch("mask", outline([(-.4, .665), (.36, .655), (.47, .605), (.52, .44), (.62, .265), (-.4, .245)], r=.02), FRONT, front, "CARBON_FIBER")
    s.inlet("mouth_top", outline([(-.4, .615), (.31, .605), (.40, .565), (.42, .505), (-.4, .495)], r=.015), FRONT, front, .06, source="mask")
    s.inlet("mouth", outline([(-.4, .425), (.435, .425), (.530, .285), (-.4, .275)], r=.015), FRONT, front, .07, source="mask")
    s.inlet("fog", outline([(.665, .440), (.835, .455), (.855, .420), (.850, .330), (.690, .325)], r=.012), FRONT, front, .04, "LAMP_DARK", "TRIM_GLOSS", lip=.010)
    s.patch("lip", outline([(-.4, .205), (.80, .205), (.95, .225), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    up = from_above(.5, .25)
    lid = outline([(-.4, -2.14), (.36, -2.10), (.50, -1.96), (.56, -1.50), (.66, -.86), (.69, -.74), (-.4, -.88)], r=.04)
    s.lines([(lid, TOP, up)])
    s.inlet("scoop", outline([(.36, -1.42), (.52, -1.36), (.53, -1.30), (.38, -1.35)], r=.008), TOP, up, .035, "BLACK", "TRIM_GLOSS")
    for k in range(4):
        z = -1.46 + .075 * k
        s.inlet("gill%d" % k, outline([(.690, z), (.800, z + .016), (.800, z + .044), (.690, z + .028)], r=.006), TOP, lambda v, n: (v[:, 1] > .75) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.66, .26), (-.72, .50), (-.72, .80), (-.65, 1.02), (-.35, 1.45), (.50, 1.45), (.575, 1.04), (.655, .82), (.63, .50), (.52, .26)], r=.035)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.282))
    # Slanted vent behind the front wheel.
    s.inlet("vent", outline([(-.90, .800), (-.780, .880), (-.755, .860), (-.80, .560), (-.840, .400), (-.880, .43)], r=.012), SIDE, right_side(.6, -.3), .04, "BLACK", "TRIM_GLOSS")
    s.patch("sill", outline([(-1.0, .05), (-1.0, .225), (.98, .235), (.98, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .78), (-1.80, .62), (-1.92, .54), (-2.5, .50)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1)), (outline([(1.72, .86), (1.80, .64), (2.5, .60)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.27), np.abs(b - .90)) - .070, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    for k, (x, y, r) in enumerate(ROUND):
        s.inlet("round%d" % k, lambda a, b, x=x, y=y, r=r: np.hypot(a - x, b - y) - r, FRONT, behind, .030, "LAMP_DARK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .455), (.38, .455), (.50, .415), (.74, .430), (.95, .47), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    boot = outline([(-.4, 1.68), (.50, 1.60), (.62, 1.66), (.66, 2.02), (.64, 2.40), (-.4, 2.45)], r=.04)
    s.lines([(boot, TOP, from_above(.9, .3))])
    s.lines([(outline([(-.4, .640), (.58, .640), (.66, .70)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.41), (.50, -2.385), (.80, -2.25), (.93, -2.05), (.94, -1.80)], .150, .014, -1.60))
    # Thin coloured line along the lower edge.
    edge = smooth_path([(0, .160, -2.418), (.50, .160, -2.393), (.80, .160, -2.258), (.936, .160, -2.055), (.946, .160, -1.80)], 6)
    half.append(sweep([(-.004, -.005), (.004, -.005), (.004, .005), (-.004, .005)], edge, "STRIPE", up=(0, 1, 0)))
    half.append(sweep([(-.004, -.005), (.004, -.005), (.004, .005), (-.004, .005)], [(.945, .165, -.95), (.950, .165, 0), (.945, .165, .95)], "STRIPE", up=(0, 1, 0)))
    from ..fittings import floor_plate
    half.append(floor_plate([(.940, -.95), (.946, 0), (.940, .95), (.70, .95), (.70, -.95)], .162, .014, "CARBON_FIBER", .004))
    half.append(side_plate([(-2.06, .150), (-1.80, .150), (-1.78, .27), (-1.92, .25)], .940, .008, "CARBON_FIBER", .002))
    whole += slats((-.36, .515, -2.33), (.36, .590, -2.325), 3, .018, "TRIM_GLOSS", 8, bow=.05)
    whole += slats((-.44, .295, -2.31), (.44, .400, -2.325), 3, .018, "TRIM_GLOSS", 8, bow=.06)
    half += lamp_blocks(field, (.765, .388, -2.2), (.25, 0, -1), [(-.048, .018), (.0, .020), (.048, .022), (-.044, -.018), (.0, -.017), (.046, -.016)], (.032, .020), deep=.018, r=.005)
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.74, .045), (0, .050))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.040, -.070), (.030, -.060), (.075, .030)], (.044, .040), deep=.026, r=.016)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.095, -.030), (-.040, .000), (.022, .042), (.060, .100), (.088, .145)], size=.005, deep=.010))
    half += mirror_unit((.960, 1.085, -.500), (.215, .125, .085), (.79, 1.02, -.50), shell="CARBON_FIBER", arm="TRIM_GLOSS", toe=9)
    half += handle(field, .40, .885, length=.17)
    whole += wiper(field, (-.42, -.80), (.22, -.62)) + wiper(field, (.18, -.86), (.64, -.42))
    # Four round lamps: ring and core.
    from ..cabin import turned
    for x, y, r in ROUND:
        c = on_surface(field, [(x, y, 2.7)], (0, 0, -1), 0, 1.0)[0]
        for prof, m in (([(-.030, r * .97), (-.006, r * .95), (-.003, r * .80), (-.010, r * .62)], "TAILLIGHT"), ([(-.022, r * .60), (-.012, r * .50), (-.010, 0)], "LIGHT_AMBER" if x > .6 else "TAILLIGHT")):
            half.append(placed(turned(lathe(prof, m, 30, axis=2)), c, rotation(y=6)))
    # Two big pipes a side with coloured tips, diffuser.
    for x in (.560, .685):
        half += pipe((x, .345, 2.290), .056, .18)
    half.append(block((.29, .15, .05), "TRIM_GLOSS", .05, 4, (.622, .345, 2.215)))
    a, b = tail_floor(1.72, 2.26, .165, .33, .46, (.10, .24, .38))
    half, whole = half + a, whole + b
    # Third lamp in the bumper and the big wing.
    whole.append(block((.05, .10, .02), "TAILLIGHT", .006, 2, (0, .390, 2.262)))
    whole += two_part_wing(.80, 1.330, 2.030, .240, .0, 6, 0, sag=.010, sweep_back=.05)
    half.append(side_plate([(2.02, 1.255), (2.32, 1.245), (2.36, 1.30), (2.34, 1.395), (2.10, 1.365), (2.03, 1.33)], .812, .010, "CARBON_FIBER", .003))
    half.append(side_plate([(2.00, 1.030), (2.19, 1.020), (2.17, 1.15), (2.25, 1.340), (2.09, 1.340), (2.02, 1.18)], .56, .020, "CARBON_FIBER", .005))
    from ..solid import tube
    whole.append(tube([(0, 1.355, .86), (0, 1.40, .97)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .258, FZ, FT, .200), (RR, RW, .258, RZ, RT, .190), "star10", lock=False, bolts_n=5, dishes=(.030, .045))


EYE = (-.37, 1.185, .345)
WHEEL_AT, WHEEL_TILT = (-.37, .950, -.130), 23


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.86, 1.40), "floor": .21, "floor_x": .78, "belt": 1.005, "tunnel": (.115, .46), "back": 1.18, "face": -.36,
        "pillar": [(.780, 1.000, -.62), (.735, 1.075, -.46), (.690, 1.160, -.28), (.645, 1.250, -.08), (.615, 1.305, .10)], "pedals": (.36, -.66),
        "dash": [(-.90, .955), (-.52, 1.000), (-.38, .995), (-.352, .965), (-.360, .89), (-.375, .83), (-.42, .80), (-.44, .72), (-.50, .68), (-.90, .66)], "dash_width": .80,
        "cluster": (.965, -.365, .350, .120), "dials": [(-.020, 0, .056, "GAUGE_FACE", "rpm", 9000, 240), (-.128, -.008, .040, "GAUGE_SPEED", "speed", 340, 240)], "lcd": (.098, 0, .110, .066), "cowl_power": 3.2,
        "screen": (.0, .925, -.338, .190, .110, -6, 6), "vents": [(-.065, .815, -.372, .110, .040), (.065, .815, -.372, .110, .040), (-.68, .905, -.350, .090, .055), (.68, .905, -.350, .090, .055)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .762, -.402, 7, .030, 20), "knobs": [(-.055, .722, -.418, .017, 25), (0, .722, -.418, .017, 25), (.055, .722, -.418, .017, 25)],
        "strip": [(.905, .050, "CARBON_FIBER"), (.876, .004, "STRIPE")], "strip_x": (.13, .60), "strip_z": -.354,
        "console": [(-.42, .690), (-.30, .640), (-.10, .610), (.20, .605), (.42, .600)], "shifter": (-.10, "lever"), "controls": [(-.225, -.045, "toggle"), (-.225, 0, "toggle"), (-.225, .045, "toggle"), (.02, -.05, "red")], "cups": .11, "armrest": (.30, .22),
        "hip": (-.37, .470, .335), "racing_seats": True, "seat_back": "CARBON_FIBER", "cloth": "ALCANTARA", "cloth_edge": "LEATHER", "bench": (.460, .93), "door": (-.52, .48), "pillar_z": .58, "visor": (1.300, .085, 10), "mirror": ((0, 1.240, -.040), (.24, .064), (6, -14), (0, .06, -.02)),
        "wheel": "flat", "wheel_radius": .182, "grip": "ALCANTARA_RIM", "wheel_keys": [(-.052, -.052, "SWITCH_RED")], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "255/40 R20  285/35 R20"), "gauge": textures.dial(9000, 1000, 250, 7000, "x1000 r/min", digits=1000, name="GX-R"), "gauge_speed": textures.dial(340, 40, 10, None, "km/h"), "badge": textures.badge("KAIDO", "K", (150, 12, 16), (210, 212, 216), shape="bar"), "script": textures.script("GX-R", (30, 31, 34), (256, 64))}
LOOK = {"BODYPAINT": ((.80, .81, .82), .10, .20), "RIM": ((.024, .024, .026), .75, .30), "STRIPE": ((.62, .012, .015), 0, .5), "CALIPER": ((.62, .30, .02), .2, .3), "EXHAUST_STEEL": ((.30, .27, .42), 1, .22), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.62, .02, .02), 0, .8), "SATIN_TRIM": ((.20, .20, .21), .8, .3)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.45, rear_wheel_inertia=1.55, mass=1800, front_share=.54, cg_height=.500,
    body_inertia=[2650, 2800, 660], collision_size=[1.86, .65, 4.65], spring=[82000, 82000, 76000, 76000], damper=[6600, 6600, 6400, 6400], arb=[38000, 34000], static_camber=[-1.8, -1.6], camber_gain=[-16, -14], roll_center=[.05, .09], torsional_stiffness=28000, unsprung_mass=[42, 44],
    gears=[4.06, 2.30, 1.59, 1.25, 1.00, .80], final_drive=3.70, efficiency=.89, upshift_time=.10, downshift_time=.11, engine_inertia=.19, idle_rpm=900, redline_rpm=7000, rpm_points=[850, 1800, 2600, 3600, 4600, 5600, 6400, 7000, 7300], torque_points=[300, 415, 505, 540, 540, 540, 520, 460, 370],
    turbos=[{"max_boost": .42, "wastegate": .42, "reference_rpm": 3400, "gamma": 2.6, "lag_up": .990, "lag_down": .982}], clutch_capacity=1100, engine_pumping_nm=48, drive="AWD", awd_front_share=.38, front_diff_lock=.12, rear_diff_lock=.55, diff_power=.45, diff_coast=.20, diff_preload=60,
    brake_total=15800, brake_front=.62, asphalt_mu=1.30, curb_mu=1.05, load_sensitivity=.10, reference_load=4500, front_lat_grip=1.02, rear_lat_grip=1.06, rear_long_grip=1.08, axle_peak_slip=[.125, .122], axle_slide=[.93, .94], peak_slip_ratio=.12, front_relaxation=.27, rear_relaxation=.27,
    steering_lock_deg=35, aero_body_area=.74, aero_front_area=.42, aero_rear_area=.80, aero_side_area=1.9)

EMBLEMS = [("BADGE_DECAL", (0, .638, -2.38), (0, .1, -1), .085, 0), ("SCRIPT_DECAL", (-.30, .905, 2.27), (0, 0, 1), .14, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.268, -.20, .96), lid=(.86, -1.55, .56), lid2=(.94, -1.02, .50), nose=(.735, -2.26, .52), nose_way=(0, .75, -.65), mouth=(.462, -2.40, .26), bumper=(.70, .560, -2.22, .20), arch=(.88, .89, -1.40, .22), behind=(.93, .955, -.80, .001), behind2=(.93, .70, -.66, .001),
    number=(.68, -.42, .30), door=(.62, .15, .54), top=(.945, -.10, .52), low=(.310, -.05, .62), skirt=(.205, 0, .46), window=(1.120, .80, .18, -12), roof=(1.36, .35, .44), rail=(.665, 1.310, .22, .50), flank=(.62, .82, .17), flank2=(.92, .86, .20), haunch=(.89, .97, 1.62, .34), corner=(.72, 2.00, .26),
    glass=(1.27, 1.02, .66), deck=(1.055, 1.85, .72), tail=(.945, 2.27, .74), plate=(.560, 2.27, .44), tail_side=(.78, .575, 2.2, .20), wing=(1.340, 2.15, .80), flap=(1.335, 2.20, .90), flap_way=(0, -.55, .83), endplate=(.82, 1.320, 2.20, .20), mirror=(.96, 1.085, -.58, .14)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("wing-back", "wing-back-low", "wing-flap")] + [
    ("wing-back", "front wing behind the vent, both sides", "8:1", [((.93, .925, -.93), (1, .3, 0), .22, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .465, -.05), (1, 0, 0), .40, 0)], "both"),
    ("haunch-low", "rear bumper side, both sides", "4:1", [((1, .52, 1.98), (1, 0, .2), .24, 0)], "both"),
]
