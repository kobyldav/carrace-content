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
WHEELS = ((FZ, FR, .380, .99), (RZ, RR, .382, .99))

SCREEN = outline([(-.4, .985), (.40, .985), (.68, .990), (.750, 1.000), (.722, 1.080), (.675, 1.210), (.632, 1.300), (.595, 1.333), (.30, 1.354), (-.4, 1.360)], r=.018)
WINDOW = outline([(-.45, .962), (-.25, 1.080), (-.02, 1.215), (.14, 1.300), (.40, 1.318), (.68, 1.292), (1.00, 1.212), (1.240, 1.072), (1.215, 1.045), (.65, 1.020), (.10, .988)], r=.012)
PILLARS = [outline([(.640, .8), (.700, .8), (.640, 1.5), (.580, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .25, .90
REAR = outline([(-.4, .88), (.42, .90), (.51, .98), (.52, 1.40), (.46, 1.56), (-.4, 1.62)], r=.05)


def shape():
    z = [-2.50, -2.30, -2.12, -1.75, -1.39, -.95, -.45, .10, .55, .95, 1.39, 1.80, 2.12, 2.42]
    lower = lines_body(
        z, (0, .15),
        ([.60, .68, .74, .78, .78, .80, .82, .84, .84, .82, .78, .76, .72, .68], [.15, .15, .15, .15, .15, .15, .15, .15, .15, .15, .16, .17, .19, .21]),
        ([.82, .87, .905, .925, .935, .915, .905, .905, .905, .920, .935, .925, .91, .88], [.20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .22, .24, .25, .26]),
        ([.82, .875, .910, .932, .940, .905, .885, .882, .885, .920, .942, .935, .92, .89], [.34, .35, .36, .38, .40, .38, .36, .36, .37, .40, .43, .43, .42, .42]),
        ([.80, .86, .900, .930, .944, .908, .880, .878, .885, .925, .947, .940, .925, .895], [.50, .52, .55, .62, .705, .65, .62, .62, .64, .67, .735, .72, .71, .70]),
        ([.72, .79, .84, .895, .922, .900, .872, .870, .880, .910, .928, .920, .90, .87], [.60, .63, .675, .765, .850, .845, .84, .85, .865, .875, .900, .90, .89, .88]),
        ([.62, .67, .71, .775, .812, .828, .835, .840, .845, .845, .840, .830, .81, .78], [.645, .685, .740, .840, .918, .942, .945, .965, .990, 1.005, 1.025, 1.045, 1.03, 1.01]),
        ([.42, .45, .48, .54, .58, .62, .66, .68, .69, .69, .68, .67, .64, .62], [.67, .71, .765, .865, .925, .965, .985, 1.0, 1.01, 1.02, 1.04, 1.055, 1.045, 1.03]),
        ([.21, .225, .24, .27, .29, .31, .33, .34, .345, .345, .34, .335, .32, .31], [.68, .72, .775, .865, .918, .967, .995, 1.01, 1.02, 1.03, 1.045, 1.06, 1.052, 1.035]),
        (0, [.68, .722, .777, .867, .918, .967, .996, 1.012, 1.022, 1.032, 1.047, 1.06, 1.053, 1.037]))
    front = nose_face([(.10, -2.18), (.20, -2.25), (.30, -2.225), (.45, -2.235), (.60, -2.250), (.68, -2.235), (.75, -2.18), (.88, -2.02), (1.0, -1.9)], .28, 2.2, .92)
    rear = tail_face([(.10, 2.18), (.25, 2.265), (.42, 2.29), (.60, 2.30), (.80, 2.295), (.92, 2.27), (1.02, 2.21), (1.15, 2.05)], .17, 2.8, .92)
    cabin = cabin_body([
        (-.98, .930, .760, .008, .84, .860), (-.74, 1.015, .735, .015, .838, .930), (-.40, 1.190, .685, .032, .830, .965), (-.05, 1.355, .645, .038, .822, .985), (.25, 1.396, .622, .046, .815, 1.000),
        (.60, 1.386, .610, .052, .805, 1.010), (1.00, 1.315, .590, .056, .785, 1.025), (1.40, 1.185, .560, .050, .745, 1.030), (1.75, 1.080, .530, .030, .68, 1.010), (2.00, .985, .46, .02, .58, .94)],
        front=(.25, .7, .24), rear=(.90, .7, .14), rail=.40, crown=2.8, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.85) / .15, 0, 1)
    top = lambda p: (p[:, 1] > .60) * 1.0
    press = outline([(-1.10, .40), (-.95, .62), (-.30, .66), (.60, .66), (.92, .56), (.70, .40), (-.50, .37)], r=.07)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.016, .016), nose_k=.030, tail_k=.030, cabin_k=.02, marks=[
        hollow(press, SIDE, .020, None, .16), arch(FZ, FR, .415, .016, .055, flank), arch(RZ, RR, .415, .016, .055, flank),
        # Folds: the shoulder that rises along the doors, the bonnet between the lamps, the wing behind them and the edge of the boot.
        crest([(-1.05, .885), (-.40, .925), (.40, .955), (1.10, .985), (1.90, .990)], SIDE, .010, .16, .05, flank),
        crest([(.40, -2.18), (.55, -1.95), (.655, -1.45), (.715, -.85)], TOP, .014, .10, .05, top),
        crest([(.80, -1.75), (.850, -1.35), (.855, -1.00), (.845, -.78)], TOP, .010, .09, .05, top),
        crest([(-1.2, .970), (.50, .970), (.70, .960), (.80, .945)], FRONT, .007, .07, .05, back),
        crest([(-.95, .350), (-.30, .338), (.50, .335), (.95, .365)], SIDE, .012, .10, .045, flank)])


LAMP, LAMP_WAY = (0.7496, 0.7350, -1.9312), (0.45, 0.62, -0.66)
LAMP_LINE = [(0.186, -0.078), (0.146, -0.023), (-0.037, 0.136), (-0.240, 0.232), (-0.350, 0.275), (-0.209, 0.061), (-0.092, -0.084), (-0.062, -0.118), (0.155, -0.116)]
ROUND = [(.435, .830, .070), (.660, .830, .082)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.55), (1.08, 1.5, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.0) & (n[:, 1] > .2) & (v[:, 0] < .66))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # A black trapezoid: net under the bonnet, a broad cross member, the big opening below it with red strakes. Lamp pockets outside.
    s.patch("lip", outline([(-.4, .262), (.60, .262), (.80, .235), (.90, .290), (1.0, .32), (1.0, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    s.patch("mask", outline([(-.4, .702), (.31, .700), (.405, .690), (.500, .575), (.520, .440), (.525, .255), (-.4, .255)], r=.008), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth_top", outline([(-.4, .686), (.355, .678), (.290, .612), (-.4, .620)], r=.008), FRONT, front, .05, source="mask", lip=.008, lip_material="CARBON_FIBER")
    s.inlet("mouth", outline([(-.4, .425), (.385, .420), (.385, .292), (-.4, .292)], r=.012), FRONT, front, .08, source="mask")
    s.patch("strake", outline([(.402, .422), (.442, .416), (.480, .312), (.514, .296), (.518, .264), (.432, .264), (.406, .320)], r=.004), FRONT, front, "STRIPE", source="mask")
    s.inlet("fog", outline([(.620, .462), (.845, .484), (.876, .452), (.888, .268), (.618, .275)], r=.012), FRONT, front, .045, "LAMP_DARK", "TRIM_GLOSS")
    s.patch("marker", outline([(-1.780, .690), (-1.640, .704), (-1.680, .664), (-1.745, .656)], r=.004), SIDE, lambda v, n: (v[:, 0] > .6) & (v[:, 2] < -1.5), "LAMP_DARK")
    # The roof floats: dark pillar between the windscreen and the door glass.
    s.patch("apillar", outline([(-.66, .955), (-.45, .950), (-.02, 1.205), (.16, 1.300), (.12, 1.332), (-.06, 1.318), (-.38, 1.150)], r=.01), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .25), "TRIM_GLOSS")
    up = from_above(.5, .25)
    lid = outline([(-.4, -2.130), (.40, -2.115), (.640, -2.055), (.660, -1.95), (.690, -1.45), (.735, -.84), (.70, -.78), (-.4, -.90)], r=.03)
    s.lines([(lid, TOP, up)])
    s.inlet("scoop", outline([(.335, -1.480), (.345, -1.370), (.358, -1.205), (.235, -1.185), (.222, -1.250), (.275, -1.460)], r=.010), TOP, up, .035, "BLACK", "TRIM_GLOSS")
    door = outline([(-.60, .350), (-.625, .60), (-.635, .80), (-.59, .95), (-.35, 1.6), (.62, 1.6), (.705, 1.04), (.755, .92), (.735, .56), (.60, .345)], r=.06)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.282))
    # Slanted vent behind the front wheel.
    s.inlet("vent", outline([(-.860, .800), (-.660, .826), (-.660, .802), (-.775, .780), (-.700, .600), (-.715, .600), (-.815, .745)], r=.003), SIDE, right_side(.6, -.3), .04, "BLACK", "TRIM_GLOSS")
    s.patch("sill", outline([(-1.0, .05), (-1.0, .270), (.98, .250), (.98, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.66, .74), (-1.80, .735)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1)), (outline([(1.72, .86), (1.80, .64), (2.5, .60)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.27), np.abs(b - .90)) - .070, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    for k, (x, y, r) in enumerate(ROUND):
        s.inlet("round%d" % k, lambda a, b, x=x, y=y, r=r: np.hypot(a - x, b - y) - r, FRONT, behind, .030, "LAMP_DARK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .455), (.38, .455), (.50, .415), (.74, .430), (.95, .47), (1.0, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    s.inlet("tunnel", outline([(-.4, .425), (.40, .425), (.455, .24), (-.4, .24)], r=.02), FRONT, behind, .07, "BLACK", "CARBON_FIBER", source="under")
    s.patch("under_edge", outline([(.66, .452), (.90, .495), (.95, .500), (.95, .480), (.90, .475), (.66, .432)], r=.003), FRONT, behind, "STRIPE")
    boot = outline([(-.4, 1.68), (.50, 1.60), (.62, 1.66), (.66, 2.02), (.64, 2.40), (-.4, 2.45)], r=.04)
    s.lines([(boot, TOP, from_above(.9, .3))])
    s.lines([(outline([(-.4, .640), (.58, .640), (.66, .70)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.285), (.45, -2.255), (.75, -2.10), (.925, -1.88), (.940, -1.70)], .150, .014, -1.55))
    # Thin coloured line along the lower edge.
    edge = smooth_path([(0, .160, -2.292), (.45, .160, -2.262), (.753, .160, -2.107), (.932, .160, -1.883), (.947, .160, -1.70)], 6)
    half.append(sweep([(-.004, -.005), (.004, -.005), (.004, .005), (-.004, .005)], edge, "STRIPE", up=(0, 1, 0)))
    half.append(sweep([(-.004, -.005), (.004, -.005), (.004, .005), (-.004, .005)], [(.945, .165, -.95), (.950, .165, 0), (.945, .165, .95)], "STRIPE", up=(0, 1, 0)))
    from ..fittings import floor_plate
    half.append(floor_plate([(.940, -.95), (.946, 0), (.940, .95), (.70, .95), (.70, -.95)], .162, .014, "CARBON_FIBER", .004))
    half.append(side_plate([(-1.90, .150), (-1.74, .150), (-1.73, .29), (-1.80, .27)], .940, .008, "CARBON_FIBER", .002))
    half += slats((.630, .300, -2.10), (.870, .360, -2.05), 2, .030, "TRIM_GLOSS", 10, bow=.10)
    half += lamp_blocks(field, (.755, .418, -2.05), (.35, 0, -1), [(-.085 + .034 * k, .0) for k in range(6)], (.024, .018), deep=.012, r=.007)
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.74, .045), (0, .050))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.110, -.072), (.040, -.070), (-.030, -.055)], (.042, .042), deep=.028, r=.019)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(.150, -.052), (.080, .010), (-.050, .085), (-.210, .170), (-.310, .235), (-.225, .120), (-.140, .030)], size=.007, deep=.010))
    half += mirror_unit((.965, 1.055, -.430), (.215, .130, .090), (.80, .965, -.40), shell="CARBON_FIBER", arm="TRIM_GLOSS", toe=9)
    half += handle(field, .61, .895, length=.17)
    whole += wiper(field, (-.42, -.80), (.22, -.62)) + wiper(field, (.18, -.86), (.64, -.42))
    # Four round lamps: ring and core.
    from ..cabin import turned
    for x, y, r in ROUND:
        c = on_surface(field, [(x, y, 2.7)], (0, 0, -1), 0, 1.0)[0]
        for prof, m in (([(-.030, r * .97), (-.006, r * .95), (-.003, r * .80), (-.010, r * .62)], "TAILLIGHT"), ([(-.022, r * .60), (-.012, r * .50), (-.010, 0)], "LIGHT_AMBER" if x > .6 else "TAILLIGHT")):
            half.append(placed(turned(lathe(prof, m, 30, axis=2)), c, rotation(y=6)))
    # Two big pipes a side with coloured tips, diffuser.
    for x in (.560, .685):
        half += pipe((x, .335, 2.265), .058, .18)
    half.append(block((.29, .15, .05), "TRIM_GLOSS", .05, 4, (.622, .335, 2.180)))
    a, b = tail_floor(1.72, 2.325, .155, .275, .46, (.10, .24, .38))
    half, whole = half + a, whole + b
    # Third lamp in the bumper and the big wing.
    whole.append(block((.05, .10, .02), "TAILLIGHT", .006, 2, (0, .345, 2.300)))
    whole += two_part_wing(.80, 1.362, 1.835, .250, .0, 5, 0, sag=.012, sweep_back=.05)
    half.append(side_plate([(1.870, 1.400), (1.885, 1.340), (1.960, 1.265), (2.110, 1.250), (2.190, 1.270), (2.175, 1.330), (2.200, 1.425), (2.10, 1.400)], .812, .010, "CARBON_FIBER", .003))
    half.append(side_plate([(1.660, 1.02), (1.860, 1.02), (1.850, 1.18), (1.960, 1.374), (1.820, 1.374), (1.720, 1.22)], .56, .020, "CARBON_FIBER", .005))
    from ..solid import tube
    whole.append(tube([(0, 1.355, .86), (0, 1.40, .97)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .258, FZ, FT, .200), (RR, RW, .258, RZ, RT, .190), "six", lock=False, bolts_n=5, dishes=(.030, .045))


EYE = (-.37, 1.185, .345)
WHEEL_AT, WHEEL_TILT = (-.37, .950, -.130), 23


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.86, 1.40), "floor": .21, "floor_x": .78, "belt": 1.005, "tunnel": (.115, .46), "back": 1.18, "face": -.36,
        "pillar": [(.755, 1.010, -.66), (.715, 1.095, -.49), (.675, 1.185, -.32), (.635, 1.275, -.14), (.610, 1.325, .04)], "pedals": (.36, -.66),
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

EMBLEMS = [("BADGE_DECAL", (0, .655, -2.35), (0, .1, -1), .075, 0), ("SCRIPT_DECAL", (-.30, .905, 2.27), (0, 0, 1), .14, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.285, -.10, .96), lid=(.86, -1.55, .56), lid2=(.94, -1.02, .50), nose=(.735, -2.20, .56), nose_way=(0, .75, -.65), mouth=(.522, -2.40, .34), bumper=(.72, .565, -2.05, .20), arch=(.88, .89, -1.40, .22), behind=(.93, .900, -.80, .001), behind2=(.93, .66, -.80, .001),
    number=(.68, -.42, .30), door=(.62, .15, .54), top=(.945, -.10, .52), low=(.385, .0, .52), skirt=(.205, 0, .46), window=(1.120, .80, .18, -12), roof=(1.36, .35, .44), rail=(.665, 1.310, .22, .50), flank=(.62, .82, .17), flank2=(.88, .90, .18), haunch=(.89, .97, 1.62, .34), corner=(.72, 2.00, .26),
    glass=(1.27, 1.02, .66), deck=(1.058, 2.02, .72), tail=(.925, 2.30, .70), plate=(.560, 2.27, .44), tail_side=(.70, .545, 2.25, .18), wing=(1.375, 1.95, .80), flap=(1.365, 2.10, .90), flap_way=(0, -.55, .83), endplate=(.82, 1.330, 2.04, .20), mirror=(.965, 1.055, -.51, .14)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("wing-back", "wing-back-low", "wing-flap")] + [
    ("wing-back", "front wing behind the vent, both sides", "8:1", [((.93, .925, -.93), (1, .3, 0), .22, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .492, .0), (1, 0, 0), .38, 0)], "both"),
    ("haunch-low", "rear bumper side, both sides", "4:1", [((1, .52, 1.98), (1, 0, .2), .24, 0)], "both"),
]
