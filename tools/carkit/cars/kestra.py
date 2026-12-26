"""Kestra C3 CS: compact four-seat coupe with a high-revving straight six and a manual gearbox. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Kestra C3 CS", "kestra-c3-cs", "six_race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.4
FZ, RZ = -1.365, 1.365
FR = RR = .332
FT, RT = .748, .742
FW, RW = .235, .265
WHEELS = ((FZ, FR, .354, .98), (RZ, RR, .354, .98))

SCREEN = outline([(-.4, .930), (.38, .937), (.61, .958), (.680, .990), (.632, 1.130), (.560, 1.255), (.48, 1.288), (.26, 1.305), (-.4, 1.310)], r=.05)
WINDOW = outline([(-.50, .972), (-.36, 1.040), (-.12, 1.160), (.08, 1.245), (.30, 1.292), (.66, 1.290), (.93, 1.222), (1.15, 1.120), (1.215, 1.060), (1.13, 1.035), (1.09, .995), (.95, .985), (.40, .978)], r=.012)
PILLARS = [outline([(.525, .8), (.585, .8), (.565, 1.5), (.505, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .28, .89
REAR = outline([(-.4, .98), (.42, 1.00), (.50, 1.06), (.52, 1.34), (.47, 1.46), (-.4, 1.52)], r=.05)


def shape():
    lower = lower_body([
        (-2.25, .17, .60, .76, .20, .790, .34, .790, .52, .67, .670, .700),
        (-1.95, .16, .66, .83, .19, .850, .36, .845, .58, .70, .745, .785),
        (-1.65, .16, .67, .845, .19, .865, .38, .860, .61, .71, .795, .835),
        (-1.365, .16, .68, .85, .19, .868, .40, .862, .64, .715, .828, .868),
        (-.95, .16, .70, .83, .19, .830, .40, .825, .66, .72, .862, .905),
        (-.50, .16, .72, .825, .19, .820, .40, .820, .67, .735, .890, .938),
        (.0, .16, .74, .825, .19, .820, .40, .822, .68, .745, .910, .945),
        (.50, .16, .74, .835, .19, .828, .40, .835, .69, .75, .925, .952),
        (.95, .16, .72, .850, .20, .855, .42, .860, .71, .755, .938, .958),
        (1.365, .16, .69, .86, .21, .872, .44, .868, .72, .75, .948, .978),
        (1.80, .19, .67, .845, .26, .860, .46, .855, .71, .74, .942, .988),
        (2.50, .24, .62, .79, .32, .800, .50, .800, .66, .71, .905, .968)], crown=2.8, edge=.35)
    fender = tubes([(.63, .590, -1.95, .155), (.66, .650, -1.66, .185), (.672, .675, -1.36, .200), (.665, .70, -1.00, .170), (.65, .74, -.50, .13)])
    haunch = tubes([(.655, .78, .50, .125), (.670, .755, .92, .172), (.685, .735, 1.36, .205), (.675, .715, 1.78, .188), (.63, .69, 2.10, .155)])
    front = nose_face([(.05, -2.02), (.16, -2.095), (.30, -2.125), (.42, -2.13), (.54, -2.11), (.64, -2.085), (.72, -2.02), (.80, -1.85), (.95, -1.4)], .34, 2.6, .86)
    rear = tail_face([(.10, 2.16), (.24, 2.28), (.40, 2.345), (.54, 2.355), (.66, 2.320), (.80, 2.315), (.92, 2.335), (.98, 2.35), (1.1, 2.2)], .20, 2.6, .86)
    cabin = cabin_body([
        (-.86, .875, .68, .008, .735, .830), (-.60, 1.000, .665, .020, .735, .905), (-.30, 1.165, .625, .040, .735, .935), (.0, 1.305, .585, .050, .730, .950),
        (.28, 1.362, .565, .056, .725, .958), (.65, 1.358, .560, .060, .718, .962), (1.00, 1.290, .550, .058, .700, .968), (1.30, 1.170, .530, .050, .680, .965), (1.58, 1.035, .50, .03, .65, .955), (1.85, .93, .44, .02, .55, .90)],
        front=(.26, .7, .30), rear=(.95, .6, .16), rail=.30, crown=2.6)

    def before(p, d):
        # Swage line along the flank, power dome on the bonnet, lip on the boot.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        side = np.clip((x - .55) / .1, 0, 1)
        k = smooth_step((z + 1.0) / .2) * (1 - smooth_step((z - .9) / .3)) * side
        d = d + .010 * k * smooth_step((.775 - y) / .02) * smooth_step((y - .50) / .25)
        dome = smooth_step((.34 + .08 * (z + 1.6) - x) / .07) * smooth_step((z + 2.02) / .4) * (1 - smooth_step((z + .95) / .3)) * np.clip((y - .6) / .08, 0, 1)
        return d - .020 * dome - .014 * smooth_step((z - 2.10) / .20) * np.clip((y - .85) / .06, 0, 1)

    return whole_body(lower, [(fender, .045), (haunch, .05)], front, rear, cabin, WHEELS, lips=(.013, .013), before=before, nose_k=.055, tail_k=.03)


LAMP, LAMP_WAY = (.560, .645, -1.975), (.30, .16, -.94)
LAMP_LINE = [(.185, .046), (-.040, .056), (-.165, .050), (-.215, .012), (-.190, -.030), (-.110, -.052), (-.010, -.066), (.080, -.052), (.155, -.062), (.200, -.030)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.02, 1.5, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .36)
    front = lambda v, n: (v[:, 2] < -1.60) & (n[:, 2] < .1)
    # A pair of six-sided grilles, our own shape.
    s.inlet("grille", outline([(.030, .640), (.055, .690), (.210, .688), (.262, .640), (.235, .585), (.055, .580)], r=.014), FRONT, front, .050, "BLACK", "TRIM_GLOSS", lip=.012, lip_material="CHROME")
    s.inlet("mouth", outline([(-.4, .455), (.38, .455), (.475, .430), (.455, .300), (.40, .270), (-.4, .265)], r=.03), FRONT, front, .070, "MESH", "TRIM_GLOSS", lip=.008)
    s.inlet("fog", outline([(.545, .430), (.70, .450), (.765, .420), (.755, .345), (.565, .320)], r=.025), FRONT, front, .050, "BLACK", "TRIM_GLOSS", lip=.008)
    s.patch("lip", outline([(-.4, .190), (.75, .190), (.90, .21), (.95, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    up = from_above(.5, .25)
    lid = outline([(-.4, -2.03), (.27, -2.03), (.42, -1.95), (.585, -1.80), (.63, -1.40), (.655, -.80), (.66, -.70), (-.4, -.84)], r=.03)
    s.lines([(lid, TOP, up)])
    s.inlet("scuttle", outline([(-.4, -.93), (.24, -.92), (.25, -.885), (-.4, -.895)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    # Gill in the front wing.
    s.inlet("gill", outline([(-.90, .735), (-.70, .745), (-.685, .725), (-.71, .660), (-.89, .650)], r=.012), SIDE, right_side(.5, .1), .030, "BLACK", "TRIM_GLOSS", lip=.008, lip_material="CHROME")
    door = outline([(-.60, .26), (-.66, .48), (-.66, .78), (-.58, .97), (-.28, 1.45), (.48, 1.45), (.555, 1.00), (.62, .80), (.60, .48), (.50, .26)], r=.035)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.284))
    side = right_side(.5, .1)
    s.lines([(outline([(-1.68, .64), (-1.80, .53), (-2.4, .50)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.70, .74), (1.80, .585), (2.6, .555)], open_end=True), SIDE, side)])
    s.lines([(outline([(-1.70, .235), (1.70, .245)], open_end=True), SIDE, right_side(.5, .2))])
    s.gap("paint", lambda a, b: np.hypot(a - 1.38, b - .845) - .078, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    lens = outline([(.400, .825), (.62, .835), (.80, .830), (.90, .80), (.90, .735), (.80, .705), (.60, .700), (.47, .715), (.415, .755)], r=.018)
    s.patch("lamp_rim", lens, FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.008)
    s.take("tail_white", "tail_light", outline([(.45, .772), (.66, .772), (.66, .744), (.46, .744)], r=.006), FRONT, None, "LENS_WHITE")
    s.patch("under", outline([(-.4, .375), (.36, .375), (.45, .345), (.70, .345), (.90, .39), (.98, .05), (-.4, .05)], r=.03), FRONT, behind, "TRIM")
    s.inlet("plate_well", outline([(-.4, .800), (.275, .800), (.290, .680), (-.4, .680)], r=.012), FRONT, behind, .018, "BODYPAINT", "BODYPAINT")
    boot = outline([(-.4, 1.60), (.48, 1.53), (.58, 1.58), (.62, 1.90), (.61, 2.28), (-.4, 2.30)], r=.04)
    s.lines([(boot, TOP, from_above(.85, .3)), (outline([(-.4, .640), (.80, .640), (.95, .66)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.165), (.45, -2.15), (.72, -2.04), (.870, -1.86), (.880, -1.72)], .148, .012, -1.55))
    # Upright bars in the grilles.
    for k in range(8):
        x = .062 + .0235 * k
        low, high = float(np.interp(x, [.03, .055, .235, .262], [.62, .588, .592, .62])), float(np.interp(x, [.03, .055, .21, .262], [.66, .682, .680, .645]))
        q = on_surface(field, [(x, y, -2.6) for y in np.linspace(low, high, 4)], (0, 0, 1), 0, 1.2) + [0, 0, .010]
        half.append(sweep([(-.0035, -.010), (.0035, -.010), (.0025, .008), (-.0025, .008)], q, "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    whole += slats((-.40, .315, -2.075), (.40, .410, -2.085), 3, .014, "TRIM_GLOSS", 5, bow=.03)
    c = on_surface(field, [(.660, .385, -2.6)], (0, 0, 1), 0, 1.2)[0]
    half += lamp_unit(c + [0, 0, .034], (.12, 0, -1), .038)
    # Twin round lamps under one glass, with rings, and an amber corner.
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .020), (.82, .060), (0, .066))))
    from ..cabin import turned
    for x, r in ((-.100, .046), (.030, .050)):
        q = on_surface(field, [(.560 + x * .95, .643, -2.6)], (0, 0, 1), 0, 1.2)[0]
        face = rotation(y=180 - 6)
        half += lamp_unit(q + [0, 0, .032], (.10, 0, -1), r * .80)
        half.append(placed(turned(lathe([(-.012, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "LIGHT_WHITE", 30, axis=2)), q + [0, 0, .020], face))
    half.append(light_strip(field, LAMP, LAMP_WAY, [(-.118, -.022), (-.150, -.006), (-.182, .010)], "LIGHT_AMBER", size=.016, deep=.012))
    half += mirror_unit((.910, 1.020, -.440), (.190, .120, .085), (.75, .965, -.44), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    half += handle(field, .40, .835, length=.17)
    whole += wiper(field, (-.38, -.74), (.18, -.56)) + wiper(field, (.18, -.80), (.58, -.36))
    q = on_surface(field, [(1.2, y, z) for y in (.675, .705) for z in (-.87, -.72)], (-1, 0, 0), 0, .7)
    for k in range(2):
        half.append(sweep([(-.006, -.003), (.006, -.003), (.006, .003), (-.006, .003)], q[2 * k:2 * k + 2] - [[.004, 0, 0]] * 2, "CHROME", up=(0, 1, 0)))
    for x in (.415, .535):
        half += pipe((x, .295, 2.340), .039, .18)
    a, b = tail_floor(1.72, 2.30, .165, .32, .34, (.10, .24))
    half, whole = half + a, whole + b
    # Number plate and a third brake light on the boot lid.
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .740, 2.312)))
    # Upswept lip.
    rows = []
    for x in np.linspace(-.60, .60, 25):
        c = on_surface(field, [(x, 1.6, 2.245 - .16 * (abs(x) / .6) ** 2.6)], (0, -1, 0), 0, 1.0)[0]
        fade = 1 - (abs(x) / .62) ** 6
        rows.append([c + [0, -.004, -.070], c + [0, .010 * fade, -.030], c + [0, .038 * fade, .042], c + [0, .034 * fade, .046], c + [0, -.004, .030]])
    whole.append(outward(sheet(np.array(rows), "BODYPAINT", sharp=40)))
    from ..solid import tube
    whole.append(tube([(0, 1.355, .92), (0, 1.40, 1.02)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .180), (RR, RW, .243, RZ, RT, .172), "mesh", lock=False, bolts_n=5, dishes=(.022, .040), caliper_material="CALIPER")


EYE = (-.36, 1.165, .350)
WHEEL_AT, WHEEL_TILT = (-.36, .925, -.110), 24


def cockpit(field):
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.80, 1.36), "floor": .21, "floor_x": .73, "belt": .955, "tunnel": (.110, .45), "back": 1.20, "face": -.34,
        "pillar": [(.725, .950, -.58), (.690, 1.025, -.43), (.655, 1.115, -.25), (.615, 1.215, -.06), (.582, 1.285, .12)], "pedals": (.36, -.62),
        "dash": [(-.84, .905), (-.50, .955), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)], "dash_width": .75,
        "cluster": (.930, -.345, .370, .118), "dials": [(-.060, .002, .052, "GAUGE_SPEED", "speed", 300, 240), (.060, .002, .052, "GAUGE_FACE", "rpm", 9000, 240), (-.146, -.014, .027, "GAUGE_SMALL", None), (.146, -.014, .027, "GAUGE_SMALL", None)], "lcd": (0, -.040, .044, .028), "ring": "CHROME", "cowl_power": 2.4,
        "screen": (.0, .805, -.342, .170, .098, -10, 4), "vents": [(-.055, .888, -.328, .100, .052), (.055, .888, -.328, .100, .052), (-.64, .880, -.324, .090, .060), (.64, .880, -.324, .090, .060)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .728, -.408, 7, .022, 22), "knobs": [(-.050, .695, -.418, .016, 25), (0, .695, -.418, .016, 25), (.050, .695, -.418, .016, 25)],
        "strip": [(.850, .034, "SATIN_TRIM")], "strip_x": (.12, .58), "strip_z": -.346,
        "console": [(-.42, .665), (-.30, .615), (-.10, .585), (.15, .565), (.40, .565)], "shifter": (-.115, "ball"), "controls": [(-.235, -.04, "button"), (-.235, 0, "button"), (-.235, .04, "red")], "cups": .01, "armrest": (.30, .20), "brake_lever": .10,
        "hip": (-.36, .455, .345), "racing_seats": False, "seat_back": "LEATHER", "cloth": "ALCANTARA", "cloth_edge": "LEATHER", "bench": (.440, .92), "door": (-.48, .44), "pillar_z": .56, "visor": (1.296, .110, 10), "mirror": ((0, 1.225, -.030), (.23, .062), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .182, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "235/35 R19  265/30 R19"), "gauge": textures.dial(9000, 1000, 250, 8000, "x1000/min", digits=1000, name="C3 CS", face=(14, 14, 15)), "gauge_speed": textures.dial(300, 20, 10, None, "km/h", face=(14, 14, 15)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(14, 14, 15)), "badge": textures.badge("KESTRA", "K", (18, 60, 110), (212, 214, 218), shape="round"), "script": textures.script("C3 CS", (200, 203, 208), (256, 64))}
LOOK = {"BODYPAINT": ((.018, .20, .38), .35, .17), "RIM": ((.50, .50, .52), .90, .24), "STRIPE": ((.10, .22, .60), 0, .6), "CALIPER": ((.20, .20, .21), .7, .35), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.12, .12, .13), 0, .8), "SATIN_TRIM": ((.40, .40, .42), .9, .32), "DISPLAY": ((.01, .012, .015), 0, .2)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.05, rear_wheel_inertia=1.15, mass=1460, front_share=.505, cg_height=.480,
    body_inertia=[2080, 2220, 500], collision_size=[1.74, .65, 4.35], spring=[46000, 46000, 50000, 50000], damper=[4200, 4200, 4300, 4300], arb=[27000, 19000], static_camber=[-1.6, -1.7], camber_gain=[-15, -15], roll_center=[.05, .11], torsional_stiffness=18000, unsprung_mass=[36, 38],
    gears=[4.23, 2.53, 1.67, 1.23, 1.00, .83], final_drive=3.62, efficiency=.90, upshift_time=.19, downshift_time=.20, engine_inertia=.13, idle_rpm=900, redline_rpm=8000, rpm_points=[900, 2000, 3000, 4000, 4900, 6000, 7000, 7900, 8200], torque_points=[200, 275, 315, 345, 370, 358, 342, 315, 250],
    clutch_capacity=640, engine_pumping_nm=38, drive="RWD", diff_power=.46, diff_coast=.26, diff_preload=45,
    brake_total=12600, brake_front=.61, asphalt_mu=1.18, curb_mu=1.00, load_sensitivity=.09, reference_load=3700, front_lat_grip=1.02, rear_lat_grip=1.03, rear_long_grip=1.04, axle_peak_slip=[.130, .135], axle_slide=[.94, .965], peak_slip_ratio=.125, front_relaxation=.26, rear_relaxation=.28,
    steering_lock_deg=38, aero_body_area=.68, aero_front_area=.12, aero_rear_area=.18, aero_side_area=1.75)

EMBLEMS = [("BADGE_DECAL", (0, .765, -1.98), (0, .75, -.65), .065, 0), ("BADGE_DECAL", (0, .885, 2.35), (0, 0, 1), .060, 0), ("SCRIPT_DECAL", (.46, .885, 2.33), (0, 0, 1), .12, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.255, -.05, .86), lid=(.86, -1.62, .52), lid2=(.93, -1.12, .50), nose=(.505, -2.13, .50), nose_way=(0, .1, -1), mouth=(.228, -2.12, .24), bumper=(.66, .488, -1.98, .15), arch=(.86, .84, -1.36, .22), behind=(.87, .55, -.78, .20), behind2=(.87, .44, -.78, .18),
    number=(.60, -.40, .29), door=(.62, .12, .50), top=(.900, -.10, .52), low=(.300, -.05, .62), skirt=(.212, 0, .28), window=(1.090, .84, .20, -10), roof=(1.355, .42, .44), rail=(.612, 1.318, .26, .50), flank=(.56, .760, .16), flank2=(.86, .85, .20), haunch=(.84, .90, 1.68, .30), corner=(.66, 1.92, .22),
    glass=(1.255, 1.08, .64), deck=(.98, 1.88, .70), tail=(.925, 2.34, .001), plate=(.480, 2.36, .44), tail_side=(.66, .50, 2.3, .22), mirror=(.91, 1.020, -.52, .13)))
SPONSORS = [q for q in SPONSORS if q[0] != "tail"] + [
    ("tail", "number plate field", "4:1", [((0, .740, 2.36), (0, 0, 1), .40, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.50, .90, -1.36), (.1, 1, -.15), .20, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .455, .12), (1, 0, 0), .38, 0)], "both"),
]
