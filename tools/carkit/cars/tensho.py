"""Tensho Sora 3.0: short two-seat coupe with a long bonnet, a double-bubble roof and a turbo straight six. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Tensho Sora 3.0", "tensho-sora", "sixturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.1
FZ, RZ = -1.235, 1.235
FR, RR = .334, .338
FT, RT = .792, .790
FW, RW = .255, .275
WHEELS = ((FZ, FR, .357, .99), (RZ, RR, .361, .99))

SCREEN = outline([(-.4, .935), (.38, .942), (.62, .965), (.690, .995), (.640, 1.105), (.560, 1.200), (.47, 1.226), (.25, 1.238), (-.4, 1.232)], r=.05)
WINDOW = outline([(-.42, .980), (-.28, 1.042), (-.06, 1.145), (.12, 1.202), (.34, 1.220), (.58, 1.202), (.80, 1.142), (.94, 1.075), (.93, 1.020), (.74, 1.000), (.30, .988)], r=.014)
PILLARS = [outline([(.615, .8), (.665, .8), (.640, 1.4), (.590, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .30, .90
REAR = outline([(-.4, .84), (.36, .86), (.45, .92), (.46, 1.24), (.40, 1.42), (-.4, 1.48)], r=.06)


def shape():
    lower = lower_body([
        (-2.30, .15, .62, .82, .19, .850, .33, .850, .50, .66, .640, .675),
        (-1.95, .15, .70, .89, .19, .915, .36, .900, .56, .70, .730, .775),
        (-1.60, .15, .73, .91, .19, .935, .38, .920, .62, .72, .795, .840),
        (-1.235, .15, .73, .915, .19, .935, .40, .920, .67, .725, .845, .888),
        (-.80, .15, .75, .87, .19, .870, .38, .860, .67, .735, .882, .930),
        (-.35, .15, .77, .855, .18, .840, .37, .840, .66, .765, .905, .955),
        (.10, .15, .78, .855, .18, .838, .37, .845, .66, .775, .925, .965),
        (.50, .15, .78, .880, .18, .862, .38, .880, .68, .780, .940, .970),
        (.85, .15, .75, .910, .20, .915, .42, .925, .72, .785, .945, .970),
        (1.235, .16, .72, .92, .22, .945, .44, .935, .74, .775, .940, .985),
        (1.65, .20, .70, .90, .28, .925, .46, .905, .71, .74, .925, .990),
        (2.35, .26, .64, .83, .34, .860, .50, .840, .66, .70, .885, .975)], crown=2.2)
    fender = tubes([(.65, .565, -1.90, .160), (.700, .640, -1.55, .195), (.715, .675, -1.22, .210), (.700, .70, -.85, .178), (.67, .75, -.40, .13)])
    haunch = tubes([(.68, .76, .35, .13), (.720, .755, .80, .192), (.738, .740, 1.22, .228), (.722, .715, 1.62, .203), (.66, .69, 1.92, .165)])
    front = nose_face([(.05, -2.04), (.15, -2.13), (.28, -2.17), (.42, -2.185), (.54, -2.17), (.63, -2.11), (.72, -1.95), (.85, -1.5)], .50, 2.4, .92)
    rear = tail_face([(.10, 1.98), (.25, 2.10), (.40, 2.165), (.56, 2.18), (.70, 2.155), (.84, 2.165), (.94, 2.20), (1.00, 2.215), (1.15, 2.1)], .34, 2.3, .92)
    cabin = cabin_body([
        (-.74, .895, .68, .008, .76, .840), (-.48, 1.020, .665, .020, .765, .915), (-.18, 1.165, .620, .042, .765, .942), (.10, 1.268, .575, .055, .758, .958),
        (.32, 1.296, .555, .062, .750, .966), (.58, 1.282, .545, .066, .738, .970), (.92, 1.208, .525, .062, .712, .970), (1.25, 1.108, .495, .050, .670, .958), (1.55, 1.010, .45, .03, .60, .94), (1.80, .93, .38, .02, .50, .89)],
        front=(.30, .7, .34), rear=(.80, .7, .22), rail=.12)

    def before(p, d):
        # Hollow in the roof, waist drawn in ahead of the rear wheel, ducktail.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        d = d + .024 * np.exp(-(x / .115) ** 2) * np.clip((y - 1.0) / .12, 0, 1) * smooth_step((z + .05) / .25) * (1 - smooth_step((z - 1.0) / .5))
        k = smooth_step((z + .85) / .3) * (1 - smooth_step((z - .45) / .5)) * np.clip((x - .6) / .1, 0, 1)
        d = d + .030 * k * np.exp(-((y - .48 - .10 * z) / .13) ** 2)
        dome = np.exp(-((x - .30) / .13) ** 2) * smooth_step((z + 1.9) / .5) * (1 - smooth_step((z + .9) / .3)) * np.clip((y - .6) / .1, 0, 1)
        return d - .014 * dome - .030 * smooth_step((z - 1.95) / .22) * np.clip((y - .86) / .06, 0, 1) * (1 - np.clip(np.abs(x) / .85, 0, 1) ** 4)

    return whole_body(lower, [(fender, .055), (haunch, .075)], front, rear, cabin, WHEELS, lips=(.013, .013), before=before, nose_k=.07, tail_k=.04)


LAMP, LAMP_WAY = (.660, .650, -1.780), (.42, .60, -.68)
LAMP_LINE = [(.200, -.110), (.110, -.045), (-.020, .040), (-.110, .120), (-.150, .110), (-.140, .010), (-.085, -.070), (.020, -.110), (.150, -.150)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.08, 1.4, 2.35), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .2) & (v[:, 0] < .56))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .38)
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # Three openings low down: a tall one in the middle, slanted ones outside.
    s.inlet("mouth", outline([(-.3, .480), (.165, .475), (.225, .430), (.265, .250), (-.3, .245)], r=.018), FRONT, front, .080, "MESH", "TRIM_GLOSS", lip=.010, lip_material="TRIM_GLOSS")
    s.inlet("cheek", outline([(.300, .440), (.420, .455), (.600, .395), (.715, .310), (.700, .255), (.335, .245)], r=.018), FRONT, front, .070, "MESH", "TRIM_GLOSS", lip=.010, lip_material="TRIM_GLOSS")
    s.inlet("curtain", outline([(.800, .455), (.838, .455), (.875, .270), (.845, .265)], r=.010), FRONT, front, .045, "BLACK", "TRIM_GLOSS")
    s.patch("lip", outline([(-.4, .195), (.75, .195), (.93, .220), (.98, .04), (-.4, .04)], r=.01), FRONT, front, "CARBON_FIBER")
    up = from_above(.45, .25)
    lid = outline([(-.4, -2.00), (.26, -1.98), (.44, -1.86), (.54, -1.52), (.64, -1.05), (.675, -.62), (-.4, -.74)], r=.05)
    s.lines([(lid, TOP, up)])
    s.inlet("slot", outline([(.655, -.98), (.690, -.99), (.735, -.80), (.715, -.79)], r=.006), TOP, lambda v, n: (v[:, 1] > .7) & (n[:, 1] > .3), .025, "BLACK", "TRIM_GLOSS")
    door = outline([(-.50, .25), (-.56, .48), (-.56, .76), (-.48, .97), (-.2, 1.40), (.575, 1.40), (.640, .99), (.715, .80), (.66, .50), (.52, .25)], r=.035)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.210))
    s.inlet("door_slot", outline([(.44, .800), (.585, .845), (.60, .830), (.555, .765), (.47, .745)], r=.010), SIDE, right_side(.5, 0), .022, "BLACK", "TRIM_GLOSS")
    s.patch("sill", outline([(-.88, .05), (-.88, .205), (.86, .225), (.86, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    side = right_side(.5, .1)
    s.lines([(outline([(-1.55, .72), (-1.66, .56), (-1.78, .40), (-1.84, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.60, .78), (1.70, .56), (1.76, .05)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.16), np.abs(b - .905)) - .060, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.60) & (n[:, 2] > -.1)
    lens = outline([(.385, .790), (.56, .815), (.76, .835), (.90, .835), (.90, .790), (.78, .745), (.58, .728), (.42, .735)], r=.014)
    s.patch("lamp_rim", lens, FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.010)
    s.inlet("tail_vent", outline([(.700, .560), (.735, .570), (.790, .330), (.750, .325)], r=.010), FRONT, behind, .040, "BLACK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .400), (.40, .400), (.52, .365), (.68, .345), (.90, .345), (.98, .05), (-.4, .05)], r=.03), FRONT, behind, "TRIM_GLOSS")
    boot = outline([(-.4, .92), (.44, .84), (.53, .92), (.58, 1.50), (.62, 1.96), (-.4, 2.10)], r=.05)
    s.lines([(boot, TOP, from_above(.88, .3)), (outline([(-.4, .660), (.52, .660), (.66, .72)], open_end=True), FRONT, behind)], ["paint"])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.235), (.48, -2.205), (.76, -2.03), (.93, -1.78), (.94, -1.62)], .146, .013, -1.42))
    half.append(side_plate([(-1.86, .146), (-1.62, .146), (-1.60, .25), (-1.72, .245)], .935, .008, "CARBON_FIBER", .002))
    from ..fittings import floor_plate
    half.append(floor_plate([(.915, -.82), (.905, 0), (.925, .82), (.70, .82), (.70, -.82)], .158, .013, "CARBON_FIBER", .004))
    whole += slats((-.19, .295, -2.115), (.19, .430, -2.125), 3, .016, "TRIM_GLOSS", 8, bow=.02)
    half += [q for q in slats((.345, .290, -2.03), (.62, .385, -2.05), 2, .016, "TRIM_GLOSS", 8, bow=.12)]
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.92, .016), (.72, .040), (0, .045))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.085, .040), (-.030, -.022), (.040, -.075)], (.040, .038), deep=.024, r=.014, turn=-30)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(.165, -.105), (.090, -.046), (-.020, .026), (-.105, .098)], size=.005, deep=.010))
    half += mirror_unit((.935, 1.035, -.330), (.200, .115, .085), (.765, .985, -.34), shell="BODYPAINT_SECOND", arm="TRIM_GLOSS", toe=9)
    half += handle(field, .50, .880, length=.16)
    whole += wiper(field, (-.38, -.62), (.20, -.45)) + wiper(field, (.18, -.68), (.58, -.26))
    for x in (.560, ):
        half += pipe((x, .300, 2.115), .055, .18)
        half.append(block((.15, .13, .04), "TRIM_GLOSS", .05, 4, (x, .300, 2.045)))
    a, b = tail_floor(1.55, 2.15, .155, .325, .44, (.10, .24, .38))
    half, whole = half + a, whole + b
    # Fog lamp like in single-seaters, in the diffuser.
    whole.append(block((.11, .065, .02), "TAILLIGHT", .012, 2, (0, .355, 2.172)))
    from ..solid import tube
    whole.append(tube([(0, 1.255, .72), (0, 1.300, .82)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .180), (RR, RW, .243, RZ, RT, .175), "race5twin", lock=False, bolts_n=5, dishes=(.026, .046))


EYE = (-.355, 1.105, .455)
WHEEL_AT, WHEEL_TILT = (-.355, .868, -.005), 23


def cockpit(field):
    z, y = .112, -.058
    dash = [(-.84, .905), (-.52, .955), (-.37, .958), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.84, .65)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.68, 1.36), "floor": .20, "floor_x": .74, "belt": .955, "tunnel": (.125, .45), "back": 1.12, "face": -.34 + z,
        "pillar": [(.735, .960, -.46), (.698, 1.020, -.33), (.660, 1.095, -.16), (.618, 1.170, .01), (.580, 1.220, .18)], "pedals": (.34, -.52),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .76,
        "cluster": (.930 + y, -.345 + z, .300, .112), "dials": [(0, 0, .053, "GAUGE_FACE", "rpm", 8000, 240)], "lcd": (.098, 0, .080, .060), "panes": [(-.098, 0, .080, .060, "SCREEN_CAR")], "ring": "TRIM_GLOSS", "cowl_power": 3.4,
        "screen": (.0, .992 + y, -.346 + z, .215, .095, -5, 8), "vents": [(-.066, .868 + y, -.334 + z, .112, .030), (.066, .868 + y, -.334 + z, .112, .030), (-.66, .895 + y, -.318 + z, .090, .034), (.66, .895 + y, -.318 + z, .090, .034)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .820 + y, -.350 + z, 8, .024, 12), "knobs": [(-.075, .755 + y, -.398 + z, .015, 25), (.075, .755 + y, -.398 + z, .015, 25)],
        "strip": [(.846 + y, .020, "SATIN_TRIM"), (.826 + y, .005, "STRIPE")], "strip_x": (.14, .60), "strip_z": -.336 + z,
        "console": [(-.30, .640), (-.18, .590), (.02, .565), (.30, .560), (.52, .560)], "shifter": (.00, "lever"), "controls": [(-.110, -.05, "button"), (-.110, 0, "button"), (-.110, .05, "red"), (.10, .05, "knob")], "cups": .24, "armrest": (.42, .20), "console_trim": "CARBON_FIBER",
        "hip": (-.355, .395, .450), "racing_seats": True, "seat_back": "LEATHER", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "door": (-.38, .50), "pillar_z": .60, "visor": (1.212, .190, 10), "mirror": ((0, 1.155, .075), (.22, .058), (6, -14), (0, .05, -.02)),
        "wheel": "flat", "wheel_radius": .180, "grip": "LEATHER", "wheel_keys": [(-.050, -.050, "SWITCH_RED")], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "255/35 R19  275/35 R19"), "gauge": textures.dial(8000, 1000, 250, 7000, "x1000 r/min", digits=1000, name="SORA"), "badge": textures.badge("TENSHO", "T", (20, 20, 22), (222, 222, 224), shape="round"), "script": textures.script("SORA", (30, 31, 34), (256, 64))}
LOOK = {"BODYPAINT": ((.72, .36, .010), .12, .18), "BODYPAINT_SECOND": ((.010, .010, .011), 0, .2), "RIM": ((.030, .030, .032), .8, .28), "STRIPE": ((.72, .36, .01), 0, .5), "CALIPER": ((.55, .012, .012), .2, .3), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.72, .36, .01), 0, .8), "SATIN_TRIM": ((.22, .22, .23), .85, .3), "SEAT_ACCENT": ((.055, .055, .058), 0, .95)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.10, rear_wheel_inertia=1.20, mass=1570, front_share=.505, cg_height=.460,
    body_inertia=[2020, 2150, 540], collision_size=[1.82, .62, 4.25], spring=[56000, 56000, 60000, 60000], damper=[4900, 4900, 5000, 5000], arb=[30000, 24000], static_camber=[-1.8, -1.8], camber_gain=[-16, -15], roll_center=[.05, .10], torsional_stiffness=39000, unsprung_mass=[38, 40],
    gears=[4.60, 2.85, 1.77, 1.28, 1.00, .79], final_drive=3.15, efficiency=.90, upshift_time=.10, downshift_time=.11, engine_inertia=.16, idle_rpm=750, redline_rpm=7000, rpm_points=[750, 1600, 2500, 3500, 4500, 5200, 6000, 6600, 7000, 7200], torque_points=[190, 330, 385, 400, 400, 395, 350, 310, 280, 220],
    turbos=[{"max_boost": .25, "wastegate": .25, "reference_rpm": 2400, "gamma": 2.2, "lag_up": .988, "lag_down": .980}], clutch_capacity=900, engine_pumping_nm=38, drive="RWD", diff_power=.52, diff_coast=.22, diff_preload=40,
    brake_total=13800, brake_front=.60, asphalt_mu=1.23, curb_mu=1.02, load_sensitivity=.09, reference_load=3900, front_lat_grip=1.03, rear_lat_grip=1.045, rear_long_grip=1.05, axle_peak_slip=[.125, .130], axle_slide=[.94, .955], peak_slip_ratio=.122, front_relaxation=.25, rear_relaxation=.27,
    steering_lock_deg=37, aero_body_area=.66, aero_front_area=.16, aero_rear_area=.26, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .640, -2.10), (0, .55, -.85), .085, 0), ("BADGE_DECAL", (0, .840, 2.18), (0, 0, 1), .070, 0), ("SCRIPT_DECAL", (-.30, .700, 2.17), (0, 0, 1), .13, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.180, .06, .84), lid=(.82, -1.50, .54), lid2=(.90, -1.02, .50), nose=(.545, -2.18, .46), nose_way=(0, .2, -1), mouth=(.221, -2.18, .19), bumper=(.62, .475, -1.98, .20), arch=(.89, .85, -1.22, .22), behind=(.90, .70, -.68, .19), behind2=(.90, .58, -.68, .19),
    number=(.60, -.28, .29), door=(.60, .20, .46), top=(.910, -.06, .48), low=(.295, .0, .60), skirt=(.196, 0, .26), window=(1.075, .77, .15, -14), roof=(1.27, .44, .001), rail=(.600, 1.245, .30, .40), flank=(.50, .760, .15), flank2=(.90, .84, .16), haunch=(.90, .92, 1.44, .28), corner=(.64, 1.80, .20),
    glass=(1.21, .96, .56), deck=(1.0, 1.72, .60), tail=(.915, 2.21, .001), plate=(.560, 2.19, .44), tail_side=(.60, .50, 2.1, .16), mirror=(.935, 1.035, -.41, .13)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("roof", "tail")] + [
    ("roof", "roof, on each bubble", "4:1", [((.29, 1.3, .40), (0, 1, 0), .34, 0)], "both"),
    ("tail", "tail below the lamps", "8:1", [((0, .725, 2.2), (0, 0, 1), .001, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.50, .90, -1.30), (.1, 1, -.15), .20, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .420, .10), (1, 0, 0), .36, 0)], "both"),
    ("lip", "front bumper, below the outer openings, both sides", "8:1", [((.50, .218, -2.1), (.2, 0, -1), .24, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[0] != "tail"]
