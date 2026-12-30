"""Harlan 67: long-bonnet fastback coupe with a big cast-iron V8, chrome bumpers and a wooden wheel. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Harlan 67", "harlan-67", "v8"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 21.0
FZ, RZ = -1.3715, 1.3715
FR = RR = .335
FT, RT = .737, .737
FW, RW = .205, .205
WHEELS = ((FZ, FR, .366, .97), (RZ, RR, .362, .97))

SCREEN = outline([(-.4, .962), (.45, .955), (.70, .940), (.768, .950), (.735, 1.020), (.670, 1.120), (.612, 1.205), (.580, 1.240), (.54, 1.254), (-.4, 1.272)], r=.018)
WINDOW = outline([(-.600, .935), (-.44, 1.040), (-.27, 1.150), (-.190, 1.196), (-.10, 1.214), (.45, 1.214), (.600, 1.196), (.655, 1.150), (.700, 1.02), (.690, .965), (.30, .942)], r=.016)
PILLARS = [outline([(-.395, .8), (-.370, .8), (-.370, 1.4), (-.395, 1.4)]), outline([(.545, .8), (.570, .8), (.570, 1.4), (.545, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .28, .93
REAR = outline([(-.4, .82), (.38, .84), (.46, .92), (.49, 1.40), (.505, 1.98), (.46, 2.06), (-.4, 2.10)], r=.04)


def shape():
    z = [-2.45, -2.20, -2.05, -1.75, -1.3715, -.95, -.45, .10, .55, .95, 1.3715, 1.80, 2.15, 2.60]
    lower = lines_body(
        z, (0, .20),
        ([.60, .66, .70, .72, .72, .74, .76, .76, .76, .76, .74, .72, .70, .66], [.25, .24, .23, .22, .20, .20, .20, .20, .20, .20, .21, .25, .29, .33]),
        ([.74, .79, .82, .835, .845, .835, .830, .830, .835, .845, .855, .850, .835, .80], [.30, .29, .28, .26, .24, .235, .235, .235, .235, .24, .25, .29, .33, .37]),
        ([.78, .83, .855, .875, .888, .875, .868, .868, .875, .890, .898, .890, .872, .84], [.44, .44, .44, .45, .46, .46, .46, .46, .46, .48, .50, .50, .51, .53]),
        ([.795, .842, .866, .885, .898, .892, .887, .887, .891, .903, .910, .900, .882, .85], [.68, .68, .685, .70, .725, .742, .752, .762, .775, .792, .80, .79, .77, .75]),
        ([.735, .785, .812, .832, .848, .845, .840, .838, .842, .852, .856, .842, .82, .79], [.765, .775, .795, .830, .865, .885, .897, .904, .914, .942, .962, .950, .925, .90]),
        ([.655, .70, .725, .745, .760, .760, .755, .752, .755, .765, .768, .752, .73, .70], [.790, .805, .830, .868, .900, .915, .922, .928, .940, .972, .992, .980, .955, .93]),
        ([.46, .48, .49, .51, .53, .55, .56, .57, .57, .57, .57, .56, .54, .52], [.785, .805, .838, .880, .915, .932, .938, .940, .95, .982, 1.000, .990, .965, .94]),
        ([.23, .23, .235, .24, .26, .28, .30, .31, .32, .32, .32, .31, .30, .28], [.790, .812, .850, .896, .934, .950, .950, .950, .955, .983, 1.002, .994, .968, .942]),
        (0, [.790, .812, .849, .894, .932, .948, .950, .950, .955, .983, 1.002, .995, .969, .943]))
    front = nose_face([(.22, -1.90), (.30, -1.965), (.40, -1.995), (.50, -2.010), (.57, -2.045), (.70, -2.110), (.775, -2.140), (.80, -2.130), (.86, -2.00)], .10, 2.6, .90)
    rear = tail_face([(.25, 2.10), (.35, 2.23), (.46, 2.33), (.56, 2.385), (.66, 2.405), (.78, 2.425), (.88, 2.450), (.93, 2.440), (1.02, 2.28)], .10, 3.0, .90)
    cabin = cabin_body([
        (-1.00, .855, .80, .010, .905, .83), (-.74, .960, .770, .014, .905, .845), (-.52, 1.090, .710, .024, .902, .850), (-.22, 1.272, .625, .040, .898, .855), (.05, 1.322, .595, .050, .895, .860),
        (.40, 1.325, .588, .055, .892, .865), (.80, 1.292, .578, .055, .890, .872), (1.20, 1.222, .562, .050, .885, .875), (1.60, 1.128, .546, .040, .86, .862), (2.00, 1.022, .53, .030, .80, .84), (2.25, .93, .51, .02, .70, .80)],
        front=(.18, .7, .20), rear=(1.1, .7, .18), rail=.30, crown=2.6, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .60) * 1.0
    scoop = outline([(.10, .455), (.62, .500), (.80, .505), (.80, .765), (.45, .742), (.05, .720), (-.30, .70), (-.30, .45)], r=.04)
    cove = outline([(-.4, .610), (.72, .625), (.74, .855), (-.4, .850)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.012, .010), nose_k=.030, tail_k=.022, cabin_k=.030, marks=[
        arch(FZ, FR, .392, .016, .05, flank), arch(RZ, RR, .388, .014, .05, flank),
        # Upper crease from the lamp to the scoop, lower one that rises into it.
        crest([(-2.1, .690), (-1.37, .725), (-.45, .752), (.55, .775), (.80, .785)], SIDE, .012, .10, .025, flank),
        crest([(-.55, .425), (-.10, .455), (.45, .492), (.66, .505)], SIDE, .014, .05, .03, flank, fade=.35),
        hollow(scoop, SIDE, .028, lambda p: smooth_step((p[:, 2] + .30) / .95) * (p[:, 2] < .80), .035, .5),
        # Hips over the rear wheels that run into the edge of the tail.
        crest([(.70, .93), (1.05, 1.005), (1.5, 1.012), (2.3, .955)], SIDE, .012, .08, .04, lambda p: flank(p) * smooth_step((p[:, 2] - .70) / .3)),
        # Power dome of the bonnet with a fold on each side.
        crest([(.22, -2.12), (.235, -1.75), (.27, -1.30), (.31, -.85)], TOP, .013, .10, .030, top),
        crest([(.70, -2.05), (.745, -1.60), (.752, -.90)], TOP, .008, .08, .030, top),
        hollow(cove, FRONT, .030, lambda p: (p[:, 2] > 2.0) * 1.0, .035, -.4)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.0, 1.42, 2.62), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .98) & (n[:, 1] > .2) & (v[:, 0] < .60))
    return s


def fittings(field):
    return [], []


def wheels():
    return wheel_set((FR, FW, .191, FZ, FT, .150), (RR, RW, .191, RZ, RT, .142), "holes5", lock=False, dishes=(.030, .095))


EYE = (-.340, .925, .045)
WHEEL_AT, WHEEL_TILT = (-.340, .725, -.410), 25


def cockpit(field):
    z, y = -.293, -.205
    dash = [(-.96, .925), (-.52, .955), (-.37, .958), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.96, .67)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.10, .52), "floor": .135, "floor_x": .74, "belt": .790, "tunnel": (.125, .400), "back": .50, "face": -.34 + z,
        "pillar": [(.700, .800, -.97), (.640, .860, -.82), (.565, .945, -.60), (.490, 1.020, -.41), (.455, 1.045, -.33)], "pedals": (.27, -.90),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .77, "dash_material": "SEAT_ACCENT",
        "cluster": (.930 + y, -.345 + z, .400, .116), "dials": [(-.120, .002, .049, "GAUGE_SPEED", "speed", 340, 240), (.010, .002, .049, "GAUGE_FACE", "rpm", 9000, 240), (.100, .026, .023, "GAUGE_SMALL", None), (.152, .026, .023, "GAUGE_SMALL", None), (.100, -.028, .023, "GAUGE_SMALL", None)], "lcd": (.152, -.028, .044, .034), "ring": "CHROME", "cowl_power": 8,
        "vents": [(-.066, .868 + y, -.334 + z, .090, .046), (.066, .868 + y, -.334 + z, .090, .046), (-.66, .880 + y, -.318 + z, .080, .046), (.62, .880 + y, -.318 + z, .110, .046)], "vent_ring": "TRIM",
        "keys": (0, .805 + y, -.350 + z, 6, .030, 18), "knobs": [(-.056, .752 + y, -.398 + z, .014, 25), (0, .752 + y, -.398 + z, .014, 25), (.056, .752 + y, -.398 + z, .014, 25)],
        "strip": [], "strip_x": (.14, .60), "strip_z": -.336 + z,
        "console": [(-.72, .470), (-.58, .440), (-.38, .425), (-.10, .420), (.12, .420)], "shifter": (-.385, "ball"), "controls": [(-.250, -.03, "button"), (-.250, .03, "red"), (-.17, 0, "knob")], "console_trim": "CHROME", "console_material": "SEAT_ACCENT", "brake_lever": -.02,
        "hip": (-.340, .240, .040), "racing_seats": False, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "SEAT_ACCENT", "seat_width": .235, "door_cloth": "SEAT_ACCENT", "door": (-.76, .20), "pillar_z": .14, "visor": (1.022, -.180, 8), "mirror": ((0, .985, -.300), (.20, .046), (6, -14), (0, .04, -.02)),
        "wheel": "round", "wheel_radius": .180, "grip": "LEATHER", "wheel_keys": [], "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "225/50 R15  345/35 R15"), "gauge": textures.dial(9000, 1000, 250, 7500, "giri x1000", digits=1000, name="V12"), "gauge_speed": textures.dial(340, 40, 10, None, "km/h"), "gauge_small": textures.dial(8, 2, 1, None, "", size=256, sweep=180), "badge": textures.badge("VANTERO", "V", (16, 16, 18), (222, 180, 60)), "script": textures.script("CUNEO", (20, 20, 22), (256, 64))}
LOOK = {"BODYPAINT": ((.80, .80, .79), .0, .16), "RIM": ((.62, .62, .63), .8, .28), "LOCK": ((.10, .10, .10), .8, .35), "STRIPE": ((.10, .10, .10), 0, .5), "CALIPER": ((.05, .05, .055), .4, .4), "BELT": ((.05, .05, .052), 0, .75), "STITCH": ((.30, .19, .10), 0, .8), "SEAT_ACCENT": ((.34, .20, .105), 0, .62)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.85, rear_wheel_inertia=1.45, mass=1580, front_share=.42, cg_height=.435,
    body_inertia=[1850, 2010, 480], collision_size=[1.96, .50, 4.06], spring=[45000, 45000, 60000, 60000], damper=[4100, 4100, 4900, 4900], arb=[24000, 18000], static_camber=[-1.0, -1.4], camber_gain=[-14, -14], roll_center=[.03, .07], torsional_stiffness=14000, unsprung_mass=[38, 50],
    gears=[2.232, 1.625, 1.086, .858, .707], final_drive=4.09, efficiency=.89, upshift_time=.28, downshift_time=.28, engine_inertia=.17, idle_rpm=1000, redline_rpm=7400, rpm_points=[1000, 2000, 3000, 4000, 5200, 6000, 7000, 7400, 7700], torque_points=[300, 385, 440, 480, 500, 490, 462, 430, 300],
    clutch_capacity=850, engine_pumping_nm=62, drive="RWD", diff_power=.45, diff_coast=.30, diff_preload=50,
    brake_total=12400, brake_front=.60, asphalt_mu=1.10, curb_mu=1.00, load_sensitivity=.085, reference_load=3800, front_lat_grip=1.00, rear_lat_grip=1.075, rear_long_grip=1.06, axle_peak_slip=[.132, .124], axle_slide=[.94, .93], peak_slip_ratio=.122, front_relaxation=.27, rear_relaxation=.27,
    steering_lock_deg=33, aero_body_area=.80, aero_front_area=.05, aero_rear_area=.30, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .50, -1.96), (0, .9, -.4), .070, 0), ("SCRIPT_DECAL", (.55, .594, 2.1), (0, 0, 1), .14, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.025, -.42, .74), lid=(.56, -1.62, .36), lid2=(.72, -1.36, .001), nose=(.410, -2.26, .001), nose_way=(0, .1, -1), mouth=(.343, -2.26, .001), bumper=(.70, .245, -2.1, .16), arch=(.80, .705, -1.22, .15), behind=(.93, .560, -.700, .14), behind2=(.93, .330, -.700, .001),
    number=(.600, -.500, .20), door=(.595, -.14, .36), top=(.745, -.30, .52), low=(.440, -.22, .50), skirt=(.250, 0, .56), window=(.905, .050, .14, -10), roof=(1.09, .02, .56), rail=(.555, 1.080, .10, .001), flank=(.44, .56, .16), flank2=(.850, .70, .001), haunch=(.90, .725, 1.27, .16), corner=(.33, 1.80, .001),
    glass=(1.05, .86, .001), deck=(.90, 1.76, .50), tail=(.780, 2.05, .001), plate=(.668, 2.05, .001), wing=(1.20, 1.50, .80), endplate=(.86, 1.125, 1.64, .001), mirror=(.905, .915, -.815, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "lamp cover, both sides", "4:1", [((.580, .79, -1.62), (0, 1, -.3), .24, 0)], "both"),
    ("wing-lid", "front wing behind the lamp cover, both sides", "4:1", [((.560, .90, -1.40), (0, 1, -.2), .26, 0)], "both"),
    ("lip", "front spoiler, middle", "8:1", [((0, .260, -2.3), (0, 0, -1), .46, 0)]),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.93, .310, -1.90), (1, 0, -.2), .20, 0)], "both"),
    ("wing-back", "rear edge of the wing", "8:1", [((0, 1.14, 1.9), (0, .3, 1), .001, 0)]),
    ("strut", "wing struts, both sides", "1:1", [((.60, .960, 1.54), (1, 0, 0), .13, 0)], "both"),
    ("deck-side", "rear wing behind the air box, both sides", "4:1", [((.62, 1.1, 1.15), (.1, 1, 0), .24, 90)], "both"),
    ("tail-low", "rear bumper, middle", "8:1", [((0, .545, 2.1), (0, 0, 1), .40, 0)]),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
