"""Kestra C4 GT3: a wide coupe racer with two tall nostrils and a twin-turbo straight six. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, wiper

NAME, KEY, SOUND = "Kestra C4 GT3", "kestra-c4-gt3", "sixturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12.5
FZ, RZ = -1.4585, 1.4585
FR, RR = .340, .355
FT, RT = .850, .842
FW, RW = .300, .325
WHEELS = ((FZ, FR, .366, 1.00), (RZ, RR, .382, 1.015))

SCREEN = outline([(-.4, .930), (.35, .926), (.62, .912), (.735, .895), (.715, .950), (.665, 1.040), (.610, 1.130), (.572, 1.182), (.42, 1.212), (-.4, 1.232)], r=.02)
WINDOW = outline([(-.50, .902), (-.30, 1.045), (-.08, 1.165), (.14, 1.215), (.42, 1.226), (.62, 1.214), (1.00, 1.125), (1.32, 1.045), (1.375, 1.010), (1.30, .985), (.95, .948), (.60, .922), (-.10, .905)], r=.022)
PILLARS = [outline([(.555, .7), (.600, .7), (.625, 1.4), (.580, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .32, .86
REAR = outline([(-.4, .90), (.40, .90), (.47, 1.00), (.46, 1.35), (.38, 1.70), (-.4, 1.76)], r=.06)


def shape():
    z = [-2.46, -2.25, -2.05, -1.80, -1.4585, -1.05, -.50, 0, .50, .95, 1.4585, 1.85, 2.15, 2.45]
    lower = lines_body(
        z, (0, .10),
        ([.68, .74, .78, .80, .80, .80, .84, .86, .86, .84, .80, .78, .75, .70], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.90, .95, .975, .985, .985, .955, .935, .930, .935, .960, .985, .97, .94, .90], [.16, .16, .16, .16, .16, .16, .16, .16, .17, .18, .22, .28, .34, .40]),
        ([.90, .945, .970, .985, .998, .945, .918, .912, .920, .955, 1.000, .985, .955, .92], [.27, .28, .30, .34, .38, .36, .34, .34, .36, .40, .45, .48, .50, .52]),
        ([.86, .910, .940, .965, .990, .925, .895, .888, .900, .945, 1.005, .990, .960, .92], [.40, .42, .46, .52, .640, .60, .59, .60, .62, .66, .71, .71, .70, .69]),
        ([.77, .82, .855, .895, .930, .895, .872, .866, .876, .910, .965, .950, .915, .87], [.49, .535, .590, .665, .752, .765, .775, .785, .800, .825, .860, .855, .840, .82]),
        ([.60, .655, .70, .750, .790, .805, .805, .800, .800, .800, .820, .805, .77, .72], [.525, .585, .665, .750, .815, .845, .868, .880, .895, .915, .945, .935, .915, .895]),
        ([.40, .43, .47, .52, .57, .60, .62, .63, .64, .64, .64, .62, .59, .55], [.545, .615, .700, .788, .850, .872, .890, .905, .920, .935, .958, .955, .940, .925]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.555, .625, .710, .800, .872, .892, .905, .915, .930, .945, .965, .965, .952, .940]),
        (0, [.555, .625, .705, .797, .876, .900, .912, .92, .932, .946, .967, .969, .956, .943]))
    front = nose_face([(.05, -2.20), (.12, -2.262), (.25, -2.280), (.44, -2.284), (.54, -2.272), (.60, -2.235), (.665, -2.12), (.72, -2.02), (.95, -1.6)], .26, 2.3, 1.0)
    rear = tail_face([(.10, 2.05), (.25, 2.16), (.42, 2.28), (.58, 2.345), (.68, 2.36), (.79, 2.335), (.87, 2.385), (.94, 2.395), (1.05, 2.2)], .20, 2.4, 1.0)
    cabin = cabin_body([
        (-.86, .84, .74, .010, .84, .74), (-.62, 1.000, .715, .018, .86, .800), (-.35, 1.160, .655, .032, .855, .838), (-.10, 1.262, .605, .045, .842, .850), (.15, 1.306, .580, .055, .832, .856),
        (.45, 1.314, .570, .062, .828, .864), (.80, 1.285, .556, .060, .82, .874), (1.15, 1.200, .535, .055, .80, .885), (1.50, 1.088, .500, .042, .74, .88), (1.82, .995, .45, .025, .64, .84), (2.05, .90, .38, .01, .52, .74)],
        front=(.25, .7, .30), rear=(.95, .8, .26), rail=.12, fair=.035)
    press = outline([(-1.10, .20), (-1.10, .50), (-.92, .62), (.10, .655), (.55, .655), (.66, .58), (.60, .42), (.15, .32), (-.42, .27), (-.85, .20)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.95) / .15, 0, 1)
    ahead = lambda p: np.clip((-1.62 - p[:, 2]) / .15, 0, 1)
    lid = lambda p: (p[:, 1] > .58) * 1.0
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.055, tail_k=.035, cabin_k=.045, marks=[
        hollow(press, SIDE, .030, lambda p: 1 - smooth_step((p[:, 2] - .20) / .70), .085), arch(FZ, FR, .405, .014, .08, flank), arch(RZ, RR, .425, .014, .08, flank),
        # Shoulder crease from the front wing to the rear lamp, a second one low on the door.
        crest([(-.80, .745), (-.40, .765), (.30, .785), (1.0, .815), (1.6, .845)], SIDE, .010, .07, .05, flank, fade=.45),
        crest([(-.55, .300), (.10, .335), (.60, .420), (.80, .520)], SIDE, .012, .07, .06, flank, fade=.3),
        # Two folds over the bonnet from the nostrils to the pillars, and one over each wing.
        crest([(.22, -2.18), (.27, -1.90), (.38, -1.45), (.56, -.88)], TOP, .013, .11, .05, lid),
        crest([(.76, -1.95), (.835, -1.65), (.850, -1.30), (.84, -.90)], TOP, .010, .10, .08, lid),
        # Frames of the nostrils stand proud; the bumper falls away below the lamps.
        crest([(.40, .47), (.60, .455), (.80, .450), (1.0, .470)], FRONT, .012, .07, .06, ahead),
        # Edge of the boot lid.
        crest([(-1.2, .925), (.35, .922), (.62, .900), (.88, .845)], FRONT, .018, .035, .03, back)])


LAMP, LAMP_WAY = (.700, .545, -1.90), (.42, .42, -.80)
LAMP_LINE = [(.215, -.082), (.171, -.040), (.075, .006), (-.030, .032), (-.130, .044), (-.230, .042), (-.195, -.020), (-.140, -.062), (-.048, -.098), (.069, -.112), (.160, -.105)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.4, 2.6), cell)
    s.houses(WHEELS, .62)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    return s


def fittings(field):
    return [], []


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .195), (RR, RW, .248, RZ, RT, .182), "fork10", dishes=(.050, .060), hub="LOCK")


EYE = (-.335, 1.015, .480)
WHEEL_AT, WHEEL_TILT = (-.335, .820, -.025), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.75, 1.42), "floor": .16, "floor_x": .74, "belt": .915, "tunnel": (.19, .44), "hip": (-.335, .275, .440), "back": .97, "recline": 27,
        "dash": [(-.76, .845), (-.41, .893), (-.28, .885), (-.245, .855), (-.255, .78), (-.30, .725), (-.37, .67), (-.76, .65)], "dash_width": .77, "pod": (.897, -.245, .160, .085),
        "panel": (.02, .690, -.215, .270, .190, -8, 34), "hoop": .84, "roof_cross": False, "roof": 1.128, "rail": .522, "pillar": [(.745, .865, -.53), (.700, .955, -.38), (.650, 1.042, -.22), (.600, 1.115, -.07), (.565, 1.148, .08)],
        "pedals": (.30, -.63), "mirror": ((0, 1.085, .040), (.24, .058), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_RED", "LABEL_WHITE", "SWITCH_YELLOW", "SWITCH_BLUE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (235, 120, 40)), "drilled": False, "badge": textures.badge("ASHCOMBE", "A", (8, 40, 30), (214, 216, 208), shape="round"), "script": textures.script("ASHCOMBE V8 GT3", (214, 216, 210))}
LOOK = {"BODYPAINT": ((.004, .115, .070), .35, .20), "BODYPAINT_SECOND": ((.012, .016, .020), .2, .24), "RIM": ((.028, .028, .03), .7, .32), "LOCK": ((.80, .20, .02), .6, .3), "CAGE": ((.40, .40, .41), .3, .4), "STRIPE": ((.82, .165, .010), 0, .28), "CALIPER": ((.80, .17, .01), .1, .3), "BELT": ((.012, .10, .06), 0, .75), "STITCH": ((.85, .22, .02), 0, .8)}

# A short, broad car with its engine behind the front axle and the gearbox at the back: it turns in sooner than the long-nosed Albrecht, and the turbos push hard from the middle of the revs.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.25, rear_wheel_inertia=1.48, mass=1345, front_share=.480, cg_height=.415,
    body_inertia=[1830, 1960, 495], collision_size=[1.96, .58, 4.45], spring=[162000, 162000, 126000, 126000], damper=[9100, 9100, 7900, 7900], arb=[54000, 28000], static_camber=[-3.4, -2.3], camber_gain=[-18, -14], roll_center=[.035, .068], torsional_stiffness=35000, unsprung_mass=[32, 36],
    gears=[2.72, 2.03, 1.62, 1.34, 1.13, .97], final_drive=3.55, efficiency=.92, upshift_time=.05, downshift_time=.055, engine_inertia=.135, idle_rpm=1150, redline_rpm=7000, rpm_points=[1000, 2000, 2800, 3600, 4500, 5400, 6200, 6800, 7000, 7400], torque_points=[300, 470, 640, 690, 690, 665, 600, 525, 490, 360],
    clutch_capacity=1050, engine_pumping_nm=52, drive="RWD", diff_power=.40, diff_coast=.34, diff_preload=90,
    brake_total=14500, brake_front=.605, asphalt_mu=1.545, curb_mu=1.17, load_sensitivity=.110, reference_load=3420, front_lat_grip=1.015, rear_lat_grip=1.045, rear_long_grip=1.13, axle_peak_slip=[.108, .108], axle_slide=[.93, .935], peak_slip_ratio=.110, front_relaxation=.215, rear_relaxation=.23,
    steering_lock_deg=32, aero_body_area=1.10, aero_front_area=1.42, aero_rear_area=1.90, aero_side_area=1.62)

EMBLEMS = [("BADGE_DECAL", (0, .665, -2.45), (0, .5, -.86), .090, 0), ("SCRIPT_DECAL", (0, .690, 2.40), (0, .1, 1), .34, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.118, -.13, .86), lid=(.72, -1.92, .001), lid2=(.88, -1.22, .001), nose=(.52, -2.4, .001), nose_way=(0, .5, -.86), mouth=(.215, -2.42, .30), bumper=(.42, -2.1, -2.2, .001), arch=(.90, .79, -1.62, .20), behind=(.95, .740, -.72, .18), behind2=(.95, .50, -.60, .001),
    number=(.560, -.33, .25), door=(.560, .19, .44), top=(.790, -.10, .34), low=(.400, -.16, .40), skirt=(.160, .30, .40), window=(1.030, .70, .16, -12), roof=(1.23, .62, .36), rail=(.590, 1.150, .22, .44), flank=(.60, .84, .16), flank2=(.80, .90, .001), haunch=(.93, .93, 1.352, .42), corner=(.58, 1.83, .001),
    glass=(1.10, 1.04, .56), deck=(.95, 1.80, .60), deck_shape="8:1", tail=(.600, 2.24, .50), plate=(.445, 2.2, .40), plate_shape="8:1", tail_side=(.70, .665, 2.1, .16), wing=(1.125, 2.11, .60), flap=(1.19, 2.25, .60), endplate=(.96, 1.095, 2.15, .34), mirror=(1.030, .930, -.40, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "bonnet beside the band, both sides", "4:1", [((.225, 1.0, -1.48), (0, 1, -.1), .19, 0)], "both"),
    ("chin", "nose above the mouth, both sides", "4:1", [((.40, .60, -2.45), (.1, .45, -.9), .22, 0)], "both"),
    ("cheek", "front bumper under the headlamp, both sides", "4:1", [((.74, .40, -2.45), (.35, .1, -1), .22, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "1:1", [((1.1, .620, -1.10), (1, .1, -.2), .001, 0)], "both"),
    ("shoulder", "top of the rear wing, both sides", "4:1", [((.655, 1.2, 1.62), (.1, 1, 0), .20, 90)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
