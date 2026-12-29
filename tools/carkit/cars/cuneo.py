"""Vantero Cuneo: flat-sided wedge with a V12 behind the seats, wide flares and a tall rear wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..field import common, prism
from ..fittings import block, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Vantero Cuneo", "vantero-cuneo", "v12"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 18.2
FZ, RZ = -1.25, 1.25
FR, RR = .303, .311
FT, RT = .768, .803
FW, RW = .225, .345
WHEELS = ((FZ, FR, .342, 1.00), (RZ, RR, .352, 1.04))

SCREEN = outline([(-.4, .722), (.30, .728), (.55, .752), (.700, .792), (.690, .812), (.460, 1.038), (.430, 1.050), (-.4, 1.056)], r=.014)
WINDOW = outline([(-1.00, .812), (-.36, 1.040), (-.30, 1.050), (.16, 1.050), (.20, 1.040), (.55, .835), (.53, .815), (.10, .808)], r=.012)
PILLARS = [outline([(-.52, .7), (-.485, .7), (-.225, 1.1), (-.26, 1.1)])]
SCREEN_BACK, SCREEN_LOW = -.10, .70
REAR = outline([(-.4, .275), (.36, .275), (.36, .52), (-.4, .52)], r=.02)

DUCT = [(.080, .640), (.397, .742), (.690, .728), (.632, .560)]


def shape():
    z = [-2.15, -2.00, -1.75, -1.50, -1.25, -1.00, -.60, -.20, .20, .60, .95, 1.25, 1.60, 1.95]
    lower = lines_body(
        z, (0, .11),
        ([.72, .74, .76, .77, .78, .78, .78, .78, .78, .78, .78, .77, .75, .72], [.11, .11, .11, .11, .11, .11, .11, .11, .11, .11, .12, .14, .18, .24]),
        ([.845, .875, .892, .885, .87, .86, .85, .85, .855, .86, .86, .86, .85, .84], [.15, .15, .15, .15, .15, .15, .15, .15, .15, .15, .16, .18, .23, .30]),
        ([.808, .828, .845, .857, .862, .866, .87, .875, .88, .885, .89, .895, .895, .88], [.40, .42, .43, .44, .45, .45, .45, .45, .46, .48, .50, .52, .54, .55]),
        ([.780, .805, .825, .835, .838, .838, .840, .845, .85, .855, .865, .875, .880, .865], [.41, .452, .505, .555, .595, .620, .630, .635, .640, .650, .680, .70, .70, .68]),
        ([.775, .77, .760, .753, .747, .742, .745, .755, .76, .765, .78, .795, .80, .78], [.425, .488, .600, .700, .768, .803, .803, .803, .803, .810, .830, .845, .838, .795]),
        ([.44, .44, .42, .40, .38, .36, .36, .36, .36, .36, .36, .36, .36, .36], [.424, .474, .566, .652, .728, .782, .80, .80, .80, .80, .81, .82, .81, .785]),
        ([.20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .20, .20], [.422, .470, .560, .646, .724, .780, .80, .80, .80, .80, .81, .82, .81, .785]),
        (0, [.420, .468, .558, .644, .722, .778, .80, .80, .80, .80, .81, .82, .81, .785]), tight=[0, .5, .5, .5, 0, .6, 0, 0, 0], fair=.03)
    front = nose_face([(.08, -2.10), (.115, -2.135), (.24, -2.115), (.285, -2.075), (.300, -2.055), (.385, -2.055), (.400, -2.10), (.428, -2.125), (.47, -2.02), (.6, -1.7)], .025, 3.0, .82)
    rear = tail_face([(.10, 1.60), (.30, 1.72), (.42, 1.80), (.50, 1.855), (.60, 1.880), (.78, 1.905), (.82, 1.885), (.95, 1.80)], .05, 3.0, .85)
    cabin = cabin_body([
        (-1.50, .600, .70, .005, .72, .66), (-1.25, .738, .69, .006, .742, .75), (-1.00, .828, .635, .010, .742, .792), (-.65, .950, .540, .016, .745, .803), (-.35, 1.052, .455, .018, .750, .806), (-.27, 1.066, .447, .018, .752, .806),
        (0, 1.074, .452, .020, .756, .806), (.18, 1.070, .455, .022, .758, .808), (.27, 1.045, .455, .022, .758, .808), (.60, .920, .455, .02, .75, .81), (.95, .78, .45, .01, .70, .79)],
        front=(-.25, .7, .16), rear=(.6, .8, .02), rail=.45, crown=3.4, bulge=.004, fair=.014)
    # Air boxes behind the side windows run into the tail.
    box = common(prism(outline([(.20, .55), (.245, .93), (.32, .990), (.84, .968), (1.40, .880), (2.0, .790), (2.0, .55)], r=.02), SIDE, -2, 2),
                 prism(outline([(.440, .5), (.462, .990), (.590, 1.004), (.775, .815), (.80, .5)], r=.016), FRONT, -3, 3), k=.012)
    flare_front = outline([(-1.76, 0), (-1.72, .32), (-1.59, .575), (-1.40, .694), (-1.12, .700), (-.930, .585), (-.815, .33), (-.775, 0)], r=.05)
    flare_rear = outline([(.745, 0), (.785, .36), (.925, .620), (1.09, .735), (1.42, .738), (1.60, .620), (1.74, .40), (1.80, 0)], r=.05)
    return whole_body(lower, [(box, .010)], front, rear, cabin, WHEELS, lips=(.004, .004), nose_k=.010, tail_k=.012, cabin_k=.010, marks=[
        hollow(flare_front, SIDE, -.062, None, .070, .55), hollow(flare_rear, SIDE, -.092, None, .085, .55),
        # The wedge pressed into the door that ends in the side duct.
        hollow(outline(DUCT, r=.012), SIDE, .070, lambda p: smooth_step((p[:, 2] - .10) / .45), .030, .66)])


LAMP, LAMP_WAY = (.615, .560, -1.855), (0, .92, -.39)
LAMP_LINE = [(.189, -.068), (.202, .102), (-.102, .131), (-.085, -.061)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.24), (1.08, 1.20, 2.05), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK, steep=-.1, band=.012, behind=lambda x: -1.325 + .72 * np.maximum(x - .30, 0))
    s.side_window(WINDOW, PILLARS, where=lambda v, n: np.maximum(glazing_side()(v, n), v[:, 0] - .790 + 1.2 * (v[:, 1] - .806)))
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .82) & (n[:, 1] > .2) & (v[:, 0] < .42))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.006), .30)
    front = lambda v, n: (v[:, 2] < -1.95) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    behind = lambda v, n: (v[:, 2] > 1.70) & (n[:, 2] > .2)
    up = from_above(.40, .25)
    s.inlet("band", outline([(-.4, .380), (.735, .380), (.735, .306), (-.4, .306)], r=.006), FRONT, front, .030, "TRIM", "TRIM_GLOSS")
    s.inlet("chin", outline([(-.4, .232), (.50, .232), (.56, .165), (-.4, .165)], r=.010), FRONT, front, .050, "MESH", "TRIM")
    # Lid between the lamps, covers of the driving lamps, front edge.
    s.lines([(outline([(-.4, -2.092), (.446, -2.090), (.335, -1.288), (-.4, -1.300)], r=.006), TOP, up), (outline([(.446, -2.090), (.85, -2.080)], open_end=True), TOP, up),
             (outline([(.412, -1.690), (.745, -1.682), (.752, -1.552), (.700, -1.532), (.415, -1.545)], r=.008), TOP, up)])
    s.inlet("scuttle", outline([(-.4, -1.285), (.315, -1.272), (.310, -1.255), (-.4, -1.268)], r=.004), TOP, up, .016, "BLACK", "TRIM_GLOSS")
    door = outline([(-.900, .795), (-.880, .745), (-.625, .385), (-.600, .372), (.060, .385), (.095, .400), (.430, .775), (.470, .82), (.10, 1.056), (-.30, 1.2), (-.9, 1.2)], r=.02)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .38) & (n[:, 0] > .05) & (v[:, 2] < .46) & (v[:, 1] < 1.053))
    s.inlet("duct", outline([(.375, .728), (.672, .716), (.622, .572), (.340, .610)], r=.012), SIDE, right_side(.6, -.6), .060, "BLACK", "BODYPAINT")
    s.inlet("louvre", outline([(.310, .962), (.800, .950), (.800, .868), (.480, .840)], r=.010), SIDE, right_side(.45, -.2), .030, "BLACK", "TRIM_GLOSS")
    s.inlet("air", outline([(.480, .60), (.600, .60), (.600, 1.10), (.480, 1.10)]), FRONT, lambda v, n: v[:, 1] > 5, .03, "BLACK", "TRIM_GLOSS")
    s.patch("mark", outline([(-1.775, .484), (-1.712, .478), (-1.712, .460), (-1.775, .464)], r=.003), SIDE, side, "LIGHT_AMBER")
    # Engine lid with louvres, boot lid.
    s.lines([(outline([(-.4, .56), (.42, .56), (.42, 1.22), (-.4, 1.22)], r=.02), TOP, from_above(.70, .3)), (outline([(-.4, 1.26), (.42, 1.26), (.62, 1.50), (.62, 1.86), (-.4, 1.86)], r=.02), TOP, from_above(.70, .3)),
             (outline([(1.62, .10), (1.66, .50), (2.05, .52)], open_end=True), SIDE, side)])
    for k in range(6):
        a = .62 + .092 * k
        s.inlet("slat%d" % k, outline([(-.4, a), (.36, a), (.36, a + .052), (-.4, a + .052)], r=.006), TOP, from_above(.70, .3), .020, "BLACK", "BODYPAINT")
    # Tail: lamps in six-sided frames, the plate between them, dark panel below.
    s.inlet("lamp_back", outline([(.360, .690), (.425, .750), (.735, .750), (.805, .685), (.750, .615), (.425, .615)], r=.010), FRONT, behind, .022, "TRIM_GLOSS", "TRIM_GLOSS")
    s.inlet("well", outline([(-.4, .735), (.300, .735), (.335, .690), (.335, .600), (-.4, .600)], r=.012), FRONT, behind, .030, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .520), (.52, .520), (.62, .420), (1.1, .400), (1.1, .04), (-.4, .04)], r=.02), FRONT, lambda v, n: (v[:, 2] > 1.55) & (n[:, 2] > -.1) & (v[:, 0] < .80), "TRIM")
    return s


def fittings(field):
    half, whole = [], []
    face = lambda x, y: float(on_surface(field, [(x, y, 2.6)], (0, 0, -1), 0, 1.4)[0][2])
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .016), (.88, .030), (0, .034))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.080, .025)], (.130, .070), deep=.026, r=.010)
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.045, .030)], (.070, .066), deep=.026, r=.006, lens="LIGHT_AMBER")
    # Slats and driving lamps in the dark band.
    whole += slats((-.72, .318, -2.074), (.72, .368, -2.074), 4, .012, "TRIM_GLOSS", 8, bow=.02)
    half.append(block((.150, .062, .024), "LIGHT_WHITE", .008, 2, (.470, .343, -2.082)))
    half.append(block((.162, .072, .018), "CHROME", .010, 2, (.470, .343, -2.078)))
    whole.append(splitter([(0, -2.150), (.60, -2.145), (.84, -2.115), (.895, -2.02), (.905, -1.72)], .112, .014, -1.60, "TRIM"))
    half += mirror_unit((.905, .915, -.735), (.185, .095, .080), (.752, .835, -.80), shell="TRIM", arm="TRIM", toe=10)
    whole += wiper(field, (-.02, -1.20), (.38, -.86)) + wiper(field, (-.06, -1.20), (-.46, -.90))
    # Bars over the air boxes.
    for y in (.872, .902, .932):
        a, b = .335 + (.96 - y) * 1.3, .795
        q = on_surface(field, [(1.2, y, zz) for zz in np.linspace(a, b, 6)], (-1, 0, 0), 0, 1.0) + [-.004, 0, 0]
        half.append(sweep([(-.004, -.014), (.004, -.010), (.004, .004), (-.004, .002)], q, "TRIM_GLOSS", up=(1, .6, 0), sharp=40))
    # Swept wing on two struts.
    whole.append(wing([(x, 1.085 + .012 * abs(x) / .8, 1.330 + .165 * (abs(x) / .82) ** 1.15, .330 - .050 * abs(x) / .82, 5) for x in np.linspace(-.82, .82, 17)], "BODYPAINT", .085, .04))
    half.append(side_plate([(1.490, 1.065), (1.780, 1.090), (1.800, 1.130), (1.780, 1.142), (1.500, 1.110)], .832, .018, "BODYPAINT", .005))
    half.append(side_plate([(1.375, .780), (1.660, .770), (1.640, 1.100), (1.450, 1.095)], .485, .030, "BODYPAINT", .008))
    # Lamps, plate, pipes.
    for x, w, m in ((.720, .088, "LIGHT_AMBER"), (.580, .160, "TAILLIGHT"), (.448, .084, "LENS_WHITE")):
        half.append(block((w, .098, .016), m, .005, 2, (x, .682, face(x, .682) - .014)))
    whole.append(block((.46, .100, .006), "LABEL_WHITE", .003, 1, (0, .668, face(0, .668) + .002)))
    whole.append(block((1.42, .060, .070), "BODYPAINT", .020, 3, (0, .545, face(0, .545) + .010)))
    for x in (.150, .260):
        half += pipe((x, .330, 1.900), .040, .24)
    whole.append(block((.70, .130, .16), "TRIM_GLOSS", .030, 3, (0, .330, 1.72)))
    a, b = tail_floor(1.50, 1.74, .125, .230, .60, (.18, .40))
    half, whole = half + a, whole + b
    return half, whole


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
    fz=FZ, rz=RZ, screen=(1.025, -.42, .74), lid=(.56, -1.62, .36), lid2=(.72, -1.36, .001), nose=(.410, -2.26, .001), nose_way=(0, .1, -1), mouth=(.343, -2.26, .001), bumper=(.70, .245, -2.1, .16), arch=(.90, .640, -1.25, .20), behind=(.93, .560, -.700, .14), behind2=(.93, .330, -.700, .001),
    number=(.600, -.500, .20), door=(.595, -.14, .36), top=(.745, -.30, .52), low=(.440, -.22, .50), skirt=(.250, 0, .56), window=(.905, .050, .14, -10), roof=(1.09, .02, .56), rail=(.555, 1.080, .10, .001), flank=(.44, .56, .16), flank2=(.850, .70, .001), haunch=(1.02, .670, 1.25, .26), corner=(.33, 1.80, .001),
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
